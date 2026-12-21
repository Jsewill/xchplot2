// Plan native CPU workers before sharing the remaining batch RAM with GPUs.
#pragma once

#include "host/CpuPlotMemory.hpp"
#include "host/NumaTopology.hpp"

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
    if (!gpu_peer && k == 28) return std::min(limit, std::max(2u, threads / 8));
    return limit;
}

struct BatchWorker {
    int node;
    unsigned lanes;
    std::vector<int> cpus;
};

struct BatchTeam {
    std::vector<BatchWorker> workers;
    uint64_t bytes = 0;
    unsigned lanes = 0;
    bool memory_limited = false;
};

inline BatchTeam split_batch_workers(unsigned k, unsigned strength, std::span<NumaNode const> nodes,
    std::span<unsigned const> limits, unsigned threads, size_t jobs, uint64_t budget)
{
    BatchTeam team;
    if (nodes.size() != limits.size()) throw std::invalid_argument("CPU worker limits differ from the selected nodes");
    // Prefer independent direct workers. When even one direct table
    // would leave CPUs idle, size one worker against the whole budget.
    const auto direct = worker_peak(k, 1, strength);
    const auto minimum = budget >= direct ? direct : minimum_streaming_bytes(k, strength);
    auto const count = std::min<uint64_t>({threads, jobs, budget / minimum});
    if (!count) return team;

    // First give each admitted worker one lane. Spread workers across
    // sockets before adding another worker on the same socket.
    std::vector<unsigned> counts(nodes.size());
    std::vector<size_t> owners;
    for (unsigned round = 0; owners.size() < count; ++round) {
        auto const before = owners.size();
        for (size_t i = 0; i < nodes.size() && owners.size() < count; ++i) {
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
    team.bytes = minimum * team.workers.size();

    if (team.workers.size() == 1) {
        auto& worker = team.workers.front();
        const auto width = worker.cpus.empty() ? threads : std::min(threads, unsigned(worker.cpus.size()));
        const auto limit = Layout(k, width).lanes;
        const auto grant = streaming_grant(k, strength, limit, budget);
        team.lanes = worker.lanes = grant.first;
        team.bytes = grant.second;
        team.memory_limited = grant.first < limit;
        return team;
    }

    // Raise the width fairly, including a partial final round. worker_peak
    // covers smaller teams too, even where table block sizes change.
    team.lanes = unsigned(team.workers.size());
    auto const maximum = Layout(k, threads).lanes;
    auto previous = minimum;
    for (unsigned width = 2; width <= maximum && team.lanes < threads; ++width) {
        auto const peak = worker_peak(k, width, strength);
        auto const extra = peak - previous;
        auto const before = team.lanes;
        for (auto& worker : team.workers) {
            if (team.lanes == threads) return team;
            if (!worker.cpus.empty() && width > worker.cpus.size()) continue;
            if (extra > budget - team.bytes) {
                team.memory_limited = true;
                return team;
            }
            worker.lanes = width;
            team.bytes += extra;
            ++team.lanes;
        }
        if (team.lanes == before) break;
        previous = peak;
    }
    return team;
}

inline BatchTeam plan_batch_workers(unsigned k, unsigned strength, std::span<NumaNode const> nodes,
    std::span<unsigned const> limits, unsigned threads, size_t jobs, uint64_t budget, bool automatic = false)
{
    auto best = split_batch_workers(k, strength, nodes, limits, threads, jobs, budget);
    // A second set of tables can leave both workers almost single-threaded.
    // In auto mode keep more workers on ties, but prefer using more CPUs.
    auto count = best.workers.size();
    bool limited = best.memory_limited;
    while (automatic && limited && count > 1) {
        auto trial = split_batch_workers(k, strength, nodes, limits, threads, --count, budget);
        limited = trial.memory_limited;
        if (trial.lanes > best.lanes) best = std::move(trial);
    }
    return best;
}

} // namespace pos2gpu::cpu
