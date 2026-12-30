// Plan native CPU workers before sharing the remaining batch RAM with GPUs.
#pragma once

#include "host/CpuPlotMemory.hpp"
#include "host/BatchTiming.hpp"
#include "host/NumaTopology.hpp"

#include <compare>
#include <numeric>
#include <span>
#include <string>

namespace pos2gpu::cpu {

inline std::string ram_setting(uint64_t bytes)
{
    if (!bytes) return "min";
    if (bytes % (uint64_t{1} << 30) == 0) return std::to_string(bytes >> 30) + "G";
    if (bytes % (uint64_t{1} << 20) == 0) return std::to_string(bytes >> 20) + "M";
    return std::to_string(bytes);
}

inline std::string insufficient_batch_ram(unsigned k, uint64_t minimum, uint64_t limit, bool gpu_peer)
{
    const auto mib = std::to_string((minimum + (1u << 20) - 1) >> 20);
    auto detail = "one k" + std::to_string(k) + " CPU worker needs at least " + mib + " MiB";
    if (gpu_peer) return detail + " in addition to GPU reservations";
    if (limit && limit < minimum) return detail + ". If RAM is available, try --max-host-ram " + mib + "M";
    return detail + ". Free up RAM or reduce the reservation and retry";
}

inline unsigned automatic_workers(unsigned k, unsigned threads, bool gpu_peer, bool adaptive)
{
    // GPU compression needs CPU time too. The adaptive governor can park
    // surplus workers as it learns the GPU publication rate.
    if (gpu_peer && !adaptive) return 1;
    auto const limit = std::clamp(threads / 2, 1u, 4u);
    // Two independent tables can hide a worker's serial phases. At k28
    // leave eight lanes per worker before starting a third or fourth.
    if (!gpu_peer && plot_format::k28_layout(k)) return std::min(limit, std::max(2u, threads / 8));
    return limit;
}

struct BatchWorker {
    int node;
    unsigned lanes;
    std::vector<int> cpus;
    uint64_t bytes = 0;
};

struct BatchTeam {
    std::vector<BatchWorker> workers;
    uint64_t bytes = 0;
    unsigned lanes = 0;
};

// Score independent work in sixths of a lane (one to three passes).
// Prefer direct tables when the number of useful lanes is tied.
inline constexpr unsigned units_per_lane = 6;

inline auto worker_parallelism(unsigned k, unsigned strength, unsigned lanes, uint64_t bytes)
{
    auto const passes = generation_passes(k, strength, lanes, bytes);
    return std::pair{uint64_t(lanes) * units_per_lane / passes, bytes >= worker_peak(k, lanes, strength) ? lanes : 0u};
}

// In a finite queue the last worker can delay the batch. Use the same
// whole-member model as bench. We only compare relative times here, in
// units of one generation pass on one CPU lane.
struct BatchTiming {
    double finish = 0;
    uint64_t rate = 0;
    unsigned direct = 0;

    // Keep independent workers when they tie on all three measures.
    bool preferred_to(BatchTiming const& other) const
    {
        if (std::abs(finish - other.finish) > eta_resolution) return finish < other.finish;
        return rate != other.rate ? rate > other.rate : direct >= other.direct;
    }
};

inline BatchTiming batch_timing(unsigned k, unsigned strength, BatchTeam const& team, size_t jobs)
{
    BatchTiming result;
    std::vector<WorkerLive> workers;
    workers.reserve(team.workers.size());
    for (auto const& w : team.workers) {
        auto const [units, direct] = worker_parallelism(k, strength, w.lanes, w.bytes);
        result.rate += units;
        result.direct += direct;
        workers.push_back({double(units_per_lane) / units, 0, 1});
    }
    result.finish = estimate_eta_seconds(workers, jobs - workers.size(), 0).seconds;
    return result;
}

// Can this placement finish the queue by the given time? Equal shares
// can force an extra generation pass. Try only actual grant boundaries.
// For each worker keep an assignment if it beats every cheaper one.
inline bool reserve_batch_memory(unsigned k, unsigned strength, BatchTeam& team, uint64_t budget,
    size_t jobs, double deadline)
{
    struct Score {
        size_t completed;
        uint64_t rate;
        unsigned direct;
        auto operator<=>(Score const&) const = default;
    };
    struct Choice {
        Score score;
        uint64_t bytes, grant;
        size_t previous;
    };
    // Discard partial assignments which would still miss the target
    // with unlimited RAM on every later worker.
    std::vector<size_t> required(team.workers.size());
    auto outstanding = jobs;
    for (size_t i = team.workers.size(); i; --i) {
        required[i - 1] = outstanding;
        outstanding -= WorkerLive{1.0 / team.workers[i - 1].lanes}.queued_by(0, deadline, outstanding);
    }
    if (outstanding) return false;
    auto const minimum = minimum_streaming_bytes(k, strength);
    auto const extra = budget - minimum * team.workers.size();
    std::vector<std::vector<Choice>> plans(1, std::vector<Choice>(1));
    for (auto const& worker : team.workers) {
        // Leave a minimum grant for every worker still to come.
        auto const limit = extra + minimum * plans.size();
        auto const& prior = plans.back();
        std::vector<Choice> next;
        for (auto available = limit - prior.front().bytes; available >= minimum;) {
            auto const [lanes, bytes] = streaming_grant(k, strength, worker.lanes, available);
            auto const [units, direct] = worker_parallelism(k, strength, lanes, bytes);
            auto const done = WorkerLive{double(units_per_lane) / units}.queued_by(0, deadline, jobs);
            if (!done) break;
            for (size_t i = 0; i < prior.size() && prior[i].bytes <= limit - bytes; ++i) {
                auto const& p = prior[i];
                auto const count = p.score.completed + std::min(done, jobs - p.score.completed);
                if (count < required[plans.size() - 1]) continue;
                next.push_back({{count, p.score.rate + units, p.score.direct + direct}, p.bytes + bytes, bytes, i});
            }
            available = bytes - 1;
        }
        if (next.empty()) return false;
        std::sort(next.begin(), next.end(), [](auto const& a, auto const& b) {
            if (a.bytes != b.bytes) return a.bytes < b.bytes;
            if (a.score != b.score) return a.score > b.score;
            return a.grant < b.grant;
        });
        auto& kept = plans.emplace_back();
        for (auto const& candidate : next)
            if (kept.empty() || candidate.score > kept.back().score) kept.push_back(candidate);
    }
    if (plans.back().back().score.completed < jobs) return false;
    team.bytes = plans.back().back().bytes;
    auto index = plans.back().size() - 1;
    for (size_t i = team.workers.size(); i; --i) {
        auto const& best = plans[i][index];
        team.workers[i - 1].bytes = best.grant;
        index = best.previous;
    }
    return true;
}

inline BatchTeam split_batch_workers(unsigned k, unsigned strength, std::span<NumaNode const> nodes,
    std::span<unsigned const> limits, std::span<size_t const> order, unsigned threads, size_t jobs,
    uint64_t budget)
{
    BatchTeam team;
    if (nodes.size() != limits.size()) throw std::invalid_argument("CPU worker limits differ from the selected nodes");
    const auto minimum = minimum_streaming_bytes(k, strength);
    auto const count = std::min<uint64_t>({threads, jobs, budget / minimum});
    if (!count) return team;

    // First give each admitted worker one lane. Spread workers across
    // sockets before adding another worker on the same socket.
    std::vector<unsigned> counts(nodes.size());
    std::vector<size_t> owners;
    for (unsigned round = 0; owners.size() < count; ++round) {
        auto const before = owners.size();
        for (auto i : order) {
            if (owners.size() == count) break;
            if (round >= limits[i] || (!nodes[i].cpus.empty() && round >= nodes[i].cpus.size())) continue;
            owners.push_back(i);
            ++counts[i];
        }
        if (before == owners.size()) break;
    }
    std::vector<unsigned> next(nodes.size());
    for (auto i : owners) {
        auto const& node = nodes[i];
        auto& worker = team.workers.emplace_back(BatchWorker{node.node_id, 1, {}});
        for (size_t p = next[i]++; p < node.cpus.size(); p += counts[i]) worker.cpus.push_back(node.cpus[p]);
    }
    if (team.workers.empty()) return team;

    // First divide CPU permits fairly, including uneven sockets and a
    // partial last round. Each worker can then select its own table layout.
    unsigned assigned = unsigned(team.workers.size());
    auto const maximum = Layout(k, threads).lanes;
    for (unsigned width = 2; width <= maximum && assigned < threads; ++width) {
        auto const before = assigned;
        for (auto& worker : team.workers) {
            if (assigned == threads) break;
            if (!worker.cpus.empty() && width > worker.cpus.size()) continue;
            worker.lanes = width;
            ++assigned;
        }
        if (assigned == before) break;
    }

    team.lanes = assigned;
    for (auto& worker : team.workers) {
        worker.bytes = worker_peak(k, worker.lanes, strength);
        team.bytes += worker.bytes;
    }
    return team;
}

inline void spend_batch_memory(unsigned k, unsigned strength, BatchTeam& team, uint64_t budget)
{
    team.lanes = 0;
    // Spend the remainder without borrowing any other worker's grant.
    for (auto& worker : team.workers) {
        team.bytes -= worker.bytes;
        auto const [lanes, bytes] = streaming_grant(k, strength, worker.lanes, budget - team.bytes);
        worker.lanes = lanes;
        worker.bytes = bytes;
        team.bytes += bytes;
        team.lanes += lanes;
    }
}

inline void apply_batch_grants(unsigned k, unsigned strength, BatchTeam& team, uint64_t budget)
{
    if (team.bytes <= budget) return;
    auto const share = budget / team.workers.size();
    team.bytes = 0;
    for (auto& worker : team.workers) {
        worker.bytes = streaming_grant(k, strength, worker.lanes, share).second;
        team.bytes += worker.bytes;
    }
    spend_batch_memory(k, strength, team, budget);
}

inline std::string batch_replay_note(unsigned k, unsigned strength, BatchTeam const& team)
{
    size_t count = 0;
    unsigned low = UINT32_MAX, high = 0;
    for (auto const& worker : team.workers) {
        if (!replay::selected(k, strength, worker.bytes)) continue;
        auto const passes = replay::plan(worker.bytes, worker.lanes).passes;
        low = std::min(low, passes);
        high = std::max(high, passes);
        ++count;
    }
    if (!count) return {};
    std::string note = " (low-memory CPU";
    if (team.workers.size() > 1)
        note += " on " + std::to_string(count) + " of " + std::to_string(team.workers.size()) + " workers";
    note += ", " + std::to_string(low);
    if (low != high) note += " to " + std::to_string(high);
    return note + (high == 1 ? " pass)" : " passes)");
}

inline BatchTeam plan_batch_workers(unsigned k, unsigned strength, std::span<NumaNode const> nodes,
    std::span<unsigned const> limits, unsigned threads, size_t jobs, uint64_t budget, bool automatic = false,
    size_t max_workers = SIZE_MAX)
{
    // When the job or the RAM grant only fills part of a round, use
    // the widest eligible sockets first. Preserve ties and explicit order.
    std::vector<size_t> order(nodes.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if (automatic)
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return nodes[a].cpus.size() > nodes[b].cpus.size();
        });
    auto split = [&](size_t count) {
        return split_batch_workers(k, strength, nodes, limits, order, threads, count, budget);
    };
    auto best = split(std::min(jobs, max_workers));
    auto const count = best.workers.size();
    if (!automatic || count < 2) {
        apply_batch_grants(k, strength, best, budget);
        return best;
    }

    // Start with one worker. Once an earlier finish is known, discard
    // placements that could not improve it even with unlimited RAM.
    best = split(1);
    apply_batch_grants(k, strength, best, budget);
    auto time = batch_timing(k, strength, best, jobs);
    for (size_t n = 2; n <= count; ++n) {
        auto full = split(n);
        auto const ideal = batch_timing(k, strength, full, jobs);
        if (!ideal.preferred_to(time)) continue;
        if (full.bytes <= budget) {
            best = std::move(full);
            time = ideal;
            continue;
        }
        double deadline = time.finish + eta_resolution;
        while (deadline >= ideal.finish - eta_resolution) {
            auto trial = full;
            if (!reserve_batch_memory(k, strength, trial, budget, jobs, deadline)) break;
            spend_batch_memory(k, strength, trial, budget);
            auto const predicted = batch_timing(k, strength, trial, jobs);
            if (predicted.preferred_to(time)) {
                time = predicted;
                best = std::move(trial);
            }
            if (predicted.finish >= deadline) break;
            // Allow for rounding on both sides of the ETA search.
            deadline = predicted.finish - 2 * eta_resolution;
        }
    }
    return best;
}

// Bench sizes the queue once, including warmup. Even if more RAM or CPU
// time becomes available, do not add workers that the queue cannot feed.
// A CPU-only retry can still complete a short suffix after GPU setup fails.
inline size_t benchmark_cpu_limit(size_t jobs, size_t plots_per_worker, size_t gpu_count)
{
    if (!plots_per_worker || jobs == SIZE_MAX) return SIZE_MAX;
    auto const workers = std::max<size_t>(1, jobs / plots_per_worker);
    return workers - std::min(workers, gpu_count);
}

// Bench sizes the queue from the team, but auto chooses a team for a
// finite queue. Try the widest team whose own queue justifies it. Keep
// that limit at execution, even if the shorter queue would now favor
// more workers. A change in available RAM can still narrow the team.
inline BatchTeam plan_benchmark_workers(unsigned k, unsigned strength, std::span<NumaNode const> nodes,
    std::span<unsigned const> limits, unsigned threads, size_t jobs, uint64_t budget,
    BenchmarkOutput output, size_t gpu_count, bool automatic = true, uint64_t physical = UINT64_MAX)
{
    auto const slots = benchmark_cpu_limit(jobs, output.plots_per_worker, gpu_count);
    if (!output.ram_per_file && (!automatic || jobs != SIZE_MAX))
        return plan_batch_workers(k, strength, nodes, limits, threads, jobs, budget, automatic, slots);
    auto const requested = std::accumulate(limits.begin(), limits.end(), uint64_t{});
    auto const minimum = minimum_streaming_bytes(k, strength);
    auto const room = output.writer_limit - std::min(output.writer_limit, gpu_count);
    auto const maximum = std::min<uint64_t>({requested, threads, slots, room, budget / minimum});
    for (size_t count = maximum; count; --count) {
        auto const writers = count + gpu_count;
        auto const queue = output.queue_size(writers, jobs);
        auto const files = output.bytes(writers, queue);
        auto const usable = std::min(budget, physical - std::min(physical, files));
        if (count > usable / minimum) continue;
        auto team = plan_batch_workers(k, strength, nodes, limits, threads, queue, usable, automatic, count);
        if (jobs != SIZE_MAX || team.workers.size() == count) return team;
    }
    return {};
}

// Workers reach the memory gate in arbitrary order. Let them use newly
// available memory without taking a peer's planned reservation. When the
// budget contracts, allow one worker to make progress on a smaller layout.
inline uint64_t batch_worker_allowance(BatchWorker const& worker, uint64_t waiting, uint64_t budget, uint64_t committed)
{
    auto const spare = budget - std::min(budget, committed);
    // Charge actual grants to active workers and the planned grants to
    // everyone else. Extra memory can be spent by just one starter.
    return std::min(spare, worker.bytes + (spare - std::min(spare, waiting)));
}

} // namespace pos2gpu::cpu
