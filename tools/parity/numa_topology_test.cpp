// numa_topology_test — the cpulist grammar behind CPU-node pinning.
//
// This is tested rather than eyeballed because its failure mode is silent: a
// misparsed list yields a plausible mask, and a plausible-but-wrong mask pins a
// worker to the wrong cores instead of erroring. The forms below are what
// /sys/devices/system/node/ actually emits — single ("0"), range ("0-31"), and
// the comma-mixed lists that multi-socket and hyperthread-interleaved hosts
// produce, which is precisely the shape no single-socket dev box can generate.

#include "host/NumaTopology.hpp"
#include "host/CpuTableStorage.hpp"
#include "host/CpuWorkerPlan.hpp"
#include "host/BatchWorkerRates.hpp"
#include "host/BatchCpuMemory.hpp"
#include "host/BatchGpuSelection.hpp"
#include "host/BatchOutputSlots.hpp"
#include "host/MatchSizing.hpp"

#include <cstdio>
#include <future>
#include <vector>

namespace {

bool check(bool cond, char const* what)
{
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", what);
    return cond;
}

bool eq(std::vector<int> const& got, std::vector<int> const& want)
{
    return got == want;
}

}  // namespace

int main()
{
    using pos2gpu::parse_cpu_list;
    bool all_ok = true;
    auto const unavailable_ram = [] { return std::nullopt; };

    {
        pos2gpu::BatchProgressDisplay display;
        auto first = display.begin_paint(1);
        display.painted_lines = 3;
        std::promise<void> waiting;
        auto final = std::async(std::launch::async, [&] {
            waiting.set_value();
            auto paint = display.begin_paint(3);
            return paint && display.painted_lines == 3;
        });
        waiting.get_future().wait();
        all_ok = check(first && final.wait_for(std::chrono::milliseconds(10)) == std::future_status::timeout,
                       "a new progress ticket waits for the current paint to finish") && all_ok;
        first = {};
        all_ok = check(final.get() && !display.begin_paint(2) && !display.begin_paint(3),
                       "a late or duplicate progress ticket cannot overwrite the final block") && all_ok;
    }

    {
        std::vector<pos2gpu::LiveWorker> workers(4);
        pos2gpu::CpuRateGovernor governor(workers, {0, 1}, {-1, -1, 0, 1});
        governor.retire(0);
        all_ok = check(governor.wait_active(2, {}) && workers[2].available, "first CPU may claim work") && all_ok;
        workers[2].written = 2;
        workers[2].first_done = 60;
        workers[2].last_done = 120;
        workers[3].work_start = 1;
        std::promise<void> waiting;
        std::atomic<bool> cancelled{false};
        auto parked = std::async(std::launch::async, [&] {
            bool first = true;
            return governor.wait_active(3, [&] {
                if (first) { first = false; waiting.set_value(); }
                return !cancelled.load();
            });
        });
        waiting.get_future().wait();
        all_ok = check(pos2gpu::worker_measured_s_per_plot(workers[2]) == 60 && !workers[3].available,
                       "a parked CPU with a start time cannot take the last row from a slower worker") && all_ok;
        governor.retire(1);
        if (parked.wait_for(std::chrono::seconds(3)) != std::future_status::ready) cancelled = true;
        all_ok = check(parked.get() && workers[3].available && !workers[1].available,
                       "the last GPU setup failure releases the adaptive CPU workers") && all_ok;
    }

    {
        using namespace pos2gpu;
        constexpr uint64_t gib = uint64_t{1} << 30;
        auto const host = gpu_worker_host_peak_bytes(28);
        GpuHostReservations gpus;
        gpus.host_reserve = gib / 2;
        gpus.admit(0, 3 * gib, 28, 2 * gib);
        gpus.admit(1, host + gib, 28);
        all_ok = check(gpus.physical == 2 * host + 3 * gib && gpus.minimum == host + 4 * gib,
                       "a shared device charges device RAM once and a discrete GPU respects its tier floor") && all_ok;
        auto const available = gpus.host_reserve + gpus.physical + 5 * gib;
        all_ok = check(cpu_budget_bytes(available, UINT64_MAX, gpus) == 4 * gib &&
                       !cpu_budget_bytes(available - 4 * gib, UINT64_MAX, gpus),
                       "CPU workers respect GPU memory plus both host reserves") && all_ok;
        BatchOptions opts;
        opts.has_max_host_ram = true;
        opts.max_host_ram = gpus.minimum + 3 * gib;
        auto const ceiling = cpu_budget_ceiling(opts, 28, 2, gpus);
        all_ok = check(ceiling == 3 * gib && cpu_budget_bytes(available, ceiling, gpus) == ceiling &&
                       cpu_budget_bytes(std::nullopt, ceiling, gpus) == ceiling,
                       "the explicit host limit applies with or without a memory reading") && all_ok;
        opts.max_host_ram = 0;
        all_ok = check(!cpu_budget_ceiling(opts, 28, 2, gpus) &&
                       cpu_budget_ceiling(opts, 28, 2, {}) == cpu::minimum_streaming_bytes(28, 2),
                       "the minimum setting funds a single producer") && all_ok;
        opts.benchmark_output = {3, gib};
        auto const free = gpus.host_reserve + 12 * gib;
        all_ok = check(gpus.budget(opts, 3, SIZE_MAX, 2 * gib, free) == 7 * gib &&
                       gpus.budget(opts, 3, 9, 2 * gib, free) == 7 * gib,
                       "GPU shares leave room for all three writers and the CPU working set") && all_ok;
        opts.benchmark_output.keep = true;
        all_ok = check(gpus.budget(opts, 3, SIZE_MAX, 2 * gib, free) == gib &&
                       gpus.budget(opts, 3, 10, 2 * gib, free) == 0,
                       "GPU shares honor the actual retained queue after a worker leaves") && all_ok;
        opts.max_host_ram = 3 * gib;
        all_ok = check(gpus.budget(opts, 3, 9, 2 * gib, free) == gib,
                       "the process cap excludes RAM-disk files even on a mixed team") && all_ok;
    }

    {
        using namespace pos2gpu;
        constexpr uint64_t gib = uint64_t{1} << 30;
        GpuHostReservations gpus;
        gpus.host_reserve = gib;
        BatchOptions opts;
        opts.benchmark_output = {3, gib, true};
        cpu::BatchTeam team;
        auto bind = [&](size_t jobs, std::span<int const> devices) {
            std::vector<LiveWorker> workers(1);
            bind_batch_workers(opts, 28, 2, jobs, gpus, team, devices, workers, [] { return 13 * gib; });
            return workers.front().gpu_host_share;
        };
        std::array devices{0};
        all_ok = check(bind(3, devices) == 9 * gib && bind(3, {}) == 9 * gib,
                       "one GPU reserves retained RAM-disk files even without a tier probe") && all_ok;
        gpus.admit(0, 3 * gib, 28);
        all_ok = check(bind(7, devices) == 5 * gib && bind(12, devices) == 0,
                       "the last GPU leaves space for the actual retained queue on retry") && all_ok;
        opts.benchmark_output.keep = false;
        all_ok = check(bind(7, devices) == 11 * gib, "a lone writer reuses one temporary file slot") && all_ok;
        opts.benchmark_output = {};
        all_ok = check(!bind(7, devices), "ordinary single-GPU jobs still use live memory readings") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        std::vector<pos2gpu::NumaNode> nodes{{3, {2, 4, 6, 8}}};
        std::vector<unsigned> limits{2};
        auto const one = worker_peak(22, 1, 2), two = worker_peak(22, 2, 2);
        auto team = plan_batch_workers(22, 2, nodes, limits, 4, 2, 2 * two, true);
        all_ok = check(team.workers.size() == 2 && team.bytes == 2 * two &&
                       team.workers[0].lanes == 2 && team.workers[1].lanes == 2 &&
                       eq(team.workers[0].cpus, {2, 6}) && eq(team.workers[1].cpus, {4, 8}),
                       "two workers split one node and charge their own tables") && all_ok;
        team = plan_batch_workers(22, 2, nodes, limits, 4, 2, 2 * two - 1);
        all_ok = check(team.workers.size() == 2 && team.bytes == one + two &&
                       team.workers[0].lanes == 2 && team.workers[1].lanes == 1,
                       "a partial round of lanes stays inside the RAM cap") && all_ok;
        team = plan_batch_workers(22, 2, nodes, limits, 4, 2, 2 * one, true);
        all_ok = check(team.workers.size() == 1 && team.lanes == 4 && team.bytes == worker_peak(22, 4, 2),
                       "auto avoids idling cores to fit a second set of tables") && all_ok;
        team = plan_batch_workers(22, 2, nodes, limits, 4, 2, 2 * one);
        all_ok = check(team.workers.size() == 2 && team.lanes == 2 && team.bytes == 2 * one,
                       "two requested workers can use one lane each") && all_ok;
        team = plan_batch_workers(22, 2, nodes, limits, 4, 1, UINT64_MAX);
        all_ok = check(team.workers.size() == 1 && team.workers.front().lanes == 4,
                       "one pending plot keeps the whole available node") && all_ok;
        auto const floor = minimum_streaming_bytes(28, 2);
        team = plan_batch_workers(28, 2, nodes, limits, 4, 2, floor);
        all_ok = check(team.workers.size() == 1 && team.bytes == floor && team.workers[0].lanes == 4 &&
                       plan_batch_workers(28, 2, nodes, limits, 4, 2, floor - 1).workers.empty(),
                       "a streaming k28 worker fits at the exact minimum") && all_ok;
        team = plan_batch_workers(28, 2, nodes, limits, 4, 2, 2 * floor);
        all_ok = check(batch_replay_note(28, 2, team) == " (low-memory CPU on 2 of 2 workers, 3 passes)",
                       "report the passes for simultaneous low-memory teams") && all_ok;
        all_ok = check(team.workers.size() == 2 && team.bytes == 2 * floor && team.lanes == 4 &&
                       team.workers[0].bytes == floor && team.workers[1].bytes == floor,
                       "explicit workers can share a pair of low-memory grants") && all_ok;
        auto single = plan_batch_workers(28, 2, nodes, limits, 4, 2, 2 * floor, true);
        all_ok = check(single.workers.size() == 1 && single.bytes == worker_peak(28, 4) && single.lanes == 4,
                       "auto avoids repeating the same generation work on one socket") && all_ok;
        nodes.push_back({5, {9}});
        limits.push_back(2);
        team = plan_batch_workers(28, 3, nodes, limits, 4, 10, UINT64_MAX);
        all_ok = check(team.workers.size() == 3 && team.workers[0].node == 3 &&
                       team.workers[1].node == 5 && team.workers[2].node == 3 &&
                       team.workers[0].lanes == 2 && team.workers[1].lanes == 1 && team.workers[2].lanes == 1 &&
                       team.bytes == worker_peak(28, 2, 3) + 2 * worker_peak(28, 1, 3),
                       "unequal sockets share the process CPU quota in round-robin order") && all_ok;
        std::swap(nodes[0], nodes[1]);
        team = plan_batch_workers(28, 2, nodes, limits, 4, 1, UINT64_MAX, true);
        all_ok = check(team.workers.size() == 1 && team.workers.front().node == 3 && team.lanes == 4,
                       "automatic placement keeps the widest CPU mask when one member remains") && all_ok;
        team = plan_batch_workers(28, 2, nodes, limits, 4, 10, 2 * floor, true);
        all_ok = check(team.workers.size() == 1 && team.workers.front().node == 3 && team.lanes == 4,
                       "a RAM-limited retry selects the wider socket") && all_ok;
        team = plan_batch_workers(28, 2, nodes, limits, 4, 1, UINT64_MAX);
        all_ok = check(team.workers.size() == 1 && team.workers.front().node == 5 && team.lanes == 1,
                       "an explicit count preserves the selected node order") && all_ok;
        nodes = {{0, {}}};
        limits = {4};
        team = plan_batch_workers(28, 2, nodes, limits, 3, 20, UINT64_MAX);
        all_ok = check(team.workers.size() == 3 && team.bytes == 3 * worker_peak(28, 1, 2) && team.workers[0].cpus.empty(),
                       "a host without NUMA masks still respects the thread limit") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        std::array<pos2gpu::NumaNode, 1> nodes{{{0, {}}}};
        auto bench = [&](unsigned threads, size_t per_worker, size_t gpus, size_t expected) {
            std::array limits{automatic_workers(18, threads, gpus != 0, true)};
            auto plan = [&](size_t jobs) {
                return plan_benchmark_workers(18, 2, nodes, limits, threads, jobs, UINT64_MAX, {per_worker}, gpus);
            };
            auto const preview = plan(SIZE_MAX);
            auto const run = plan((preview.workers.size() + gpus) * per_worker);
            return preview.workers.size() == expected && run.workers.size() == expected &&
                   preview.lanes == threads && run.lanes == threads && preview.bytes == run.bytes;
        };
        all_ok = check(bench(5, 1, 0, 1) && bench(5, 5, 0, 2),
                       "bench sizes the actual queue including warmup before splitting uneven CPU teams") && all_ok;
        all_ok = check(bench(4, 1, 1, 1) && bench(4, 2, 1, 2),
                       "bench includes GPU workers when pricing the shared queue") && all_ok;
        // Four workers favor three for their queue, but three workers'
        // shorter queue would let a fourth join again.
        all_ok = check(bench(9, 3, 0, 3) &&
                       plan_batch_workers(18, 2, nodes, std::array{4u}, 9, 9, UINT64_MAX, true).workers.size() == 4,
                       "bench keeps its previewed worker limit without capping ordinary batches") && all_ok;
        auto const floor = minimum_streaming_bytes(28, 2);
        for (size_t jobs : {SIZE_MAX, size_t{11}, size_t{2}}) {
            auto const team = plan_benchmark_workers(28, 2, nodes, std::array{2u}, 8, jobs, floor, {11}, 0);
            all_ok = check(team.workers.size() == 1 && team.bytes == floor && team.lanes == 8,
                           "a RAM-limited benchmark retains one worker even for a short CPU retry") && all_ok;
        }
        all_ok = check(plan_benchmark_workers(28, 2, nodes, std::array{2u}, 8, 2, floor, {11}, 1).workers.empty() &&
                       plan_benchmark_workers(28, 2, nodes, std::array{2u}, 8, 2, floor - 1, {11}, 0).workers.empty(),
                       "a short retry still respects the GPU slot and the CPU memory minimum") && all_ok;
        auto explicit_team = [&](size_t jobs, uint64_t budget, size_t gpus = 0) {
            return plan_batch_workers(28, 2, nodes, std::array{2u}, 8, jobs, budget, false,
                                      benchmark_cpu_limit(jobs, 2, gpus));
        };
        auto const preview = explicit_team(SIZE_MAX, floor);
        auto const run = explicit_team(preview.workers.size() * 2, UINT64_MAX);
        all_ok = check(preview.workers.size() == 1 && run.workers.size() == 1 && run.lanes == 8 &&
                       run.bytes == worker_peak(28, 8),
                       "returning RAM upgrades the worker without spending the measured plot on a second warmup") && all_ok;
        all_ok = check(explicit_team(4, 2 * floor).workers.size() == 2 &&
                       explicit_team(4, UINT64_MAX, 1).workers.size() == 1 &&
                       explicit_team(1, UINT64_MAX, 1).workers.empty() &&
                       explicit_team(1, UINT64_MAX).workers.size() == 1,
                       "explicit and max counts keep the available benchmark slots including CPU-only retries") && all_ok;

        constexpr uint64_t file = uint64_t{1} << 30;
        auto ram_team = [&](uint64_t physical, size_t jobs = SIZE_MAX, bool keep = false, size_t gpus = 0,
                            uint64_t cap = UINT64_MAX, bool automatic = false) {
            return plan_benchmark_workers(28, 2, nodes, std::array{64u}, 64, jobs, std::min(cap, physical),
                                           {2, file, keep}, gpus, automatic, physical);
        };
        auto const physical = (2144 * file) / 10;
        auto const directory = plan_benchmark_workers(28, 2, nodes, std::array{64u}, 64, SIZE_MAX, physical,
                                                       {2, file, false, 25}, 1, false, physical);
        all_ok = check(directory.workers.size() == 24,
                       "a smaller RAM disk limits the team even when host RAM is plentiful") && all_ok;
        auto const retry = plan_benchmark_workers(28, 2, nodes, std::array{4u}, 4, 8, floor + 8 * file,
                                                  {2, file, true, 1}, 0, false, floor + 8 * file);
        all_ok = check(retry.workers.size() == 1 && retry.bytes == floor,
                       "a one-worker retry still budgets all eight retained files") && all_ok;
        auto const writers = ram_team(physical);
        auto const count = writers.workers.size();
        all_ok = check(count == physical / (floor + file) && writers.bytes + count * file <= physical &&
                       ram_team(physical, 2 * count).workers.size() == count,
                       "concurrent output on a RAM disk fits beside all active workers") && all_ok;
        all_ok = check(ram_team(floor + file, SIZE_MAX, false, 0, floor).bytes == floor &&
                       ram_team(floor + file - 1, SIZE_MAX, false, 0, floor).workers.empty() &&
                       ram_team(floor + file, SIZE_MAX, false, 0, floor, true).bytes == floor,
                       "RAM-disk space comes from physical RAM, outside the user worker cap") && all_ok;
        all_ok = check(ram_team(floor + file, SIZE_MAX, true).workers.empty() &&
                       ram_team(floor + 2 * file, SIZE_MAX, true).bytes == floor &&
                       ram_team(floor + 2 * file, 4, true).workers.empty() &&
                       ram_team(floor + 2 * file, 4, false, 1).bytes == floor &&
                       ram_team(floor + 2 * file - 1, 4, false, 1).workers.empty(),
                       "keep charges the entire queue and each live GPU also writes a file") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        std::array<pos2gpu::NumaNode, 2> sockets{{{1, {0, 1, 2, 3}}, {2, {4, 5, 6, 7}}}};
        // An equal split just fits two two-pass teams. Skipping a pass
        // on both is less productive than removing two passes on one.
        auto const boundary = 2 * replay::two_pass.bytes();
        for (auto cap : {boundary - 1, boundary, boundary + 1}) {
            auto const short_queue = plan_batch_workers(28, 2, sockets, std::array{1u, 1u}, 8, 2, cap, true);
            all_ok = check(short_queue.workers.size() == 1 && short_queue.lanes == 4 &&
                           short_queue.bytes == worker_peak(28, 4, 2),
                           "the slow worker would delay the last member of a short queue") && all_ok;
            auto split = plan_batch_workers(28, 2, sockets, std::array{1u, 1u}, 8, 4, cap, true);
            all_ok = check(split.bytes <= cap && split.workers.size() == 2 && split.lanes == 8 &&
                           generation_passes(28, 2, 4, split.workers[0].bytes) == 1 &&
                           generation_passes(28, 2, 4, split.workers[1].bytes) == 3,
                           "a longer queue benefits from a one-pass and a three-pass team") && all_ok;
            if (split.workers.size() != 2) continue;
            std::vector<pos2gpu::LiveWorker> workers(3);
            workers[0].cpu_worker = split.workers[0];
            workers[1].cpu_worker = split.workers[1];
            std::array<double, 3> prior{};
            pos2gpu::seed_worker_rates(workers, prior, 28, 2, true);
            all_ok = check(prior == std::array{40.0, 120.0, 3.0},
                           "the tail guard accounts for different pass counts before the first sample") && all_ok;
            pos2gpu::seed_worker_rates(workers, prior, 28, 2, false);
            all_ok = check(prior == std::array{40.0, 40.0, 3.0},
                           "explicit worker counts preserve the usual per-worker priors") && all_ok;
        }
        auto const budget = uint64_t{8} << 30;
        auto team = plan_batch_workers(28, 2, sockets, std::array{1u, 1u}, 8, 3, budget, true);
        all_ok = check(team.workers.size() == 2 && team.bytes <= budget && team.lanes == 8 &&
                       team.workers.front().bytes == worker_grant(28, 2, 4, budget / 2).second,
                       "one dense worker per socket keeps both sockets busy under a shared cap") && all_ok;
        for (auto const& first : team.workers) {
            auto const& other = team.workers[first.node == 1 ? 1 : 0];
            pos2gpu::CpuMemoryGate gate(28, 2, budget, budget, team.bytes, {}, [&] { return team.lanes; }, 0, unavailable_ram);
            auto const a = gate.acquire(first, "", true, [] { return false; });
            pos2gpu::CpuMemoryLease hold(&gate, first, a);
            auto const b = gate.acquire(other, "", true, [] { return false; });
            pos2gpu::CpuMemoryLease both(&gate, other, b);
            all_ok = check(a.first == 4 && b.first == 4 && a.second + b.second == team.bytes,
                           "the first starter cannot consume the other socket's grant") && all_ok;
            auto const low = minimum_streaming_bytes(28, 2);
            all_ok = check(batch_worker_allowance(first, team.bytes, low, 0) == low &&
                           !batch_worker_allowance(other, team.bytes, low, low) &&
                           batch_worker_allowance(first, team.bytes, team.bytes + 123, 0) == first.bytes + 123,
                           "the gate shrinks under pressure and reuses new headroom") && all_ok;
        }
        // An increase can fund one upgrade. Charging that same surplus
        // twice would strand the third worker. Repeat after all leases end.
        auto const low = minimum_streaming_bytes(28, 2);
        auto const higher = replay::two_pass.bytes();
        auto const live = higher + 2 * low;
        pos2gpu::CpuMemoryGate gate(28, 2, live, live, 3 * low, {}, [] { return 12u; }, 0, unavailable_ram);
        for (int pass = 0; pass < 2; ++pass) {
            auto const worker = BatchWorker{0, 4, {}, low};
            auto acquire = [&] { return gate.acquire(worker, "", true, [] { return false; }); };
            auto const a = acquire();
            pos2gpu::CpuMemoryLease first(&gate, worker, a);
            auto const b = acquire();
            pos2gpu::CpuMemoryLease second(&gate, worker, b);
            auto const c = acquire();
            pos2gpu::CpuMemoryLease third(&gate, worker, c);
            all_ok = check(a.second == higher && b.second == low && c.second == low,
                           "new CPU headroom was spent more than once") && all_ok;
        }
        auto const remaining = BatchWorker{0, 4, {}, low};
        gate.retire(BatchWorker{1, 4, {}, low});
        auto const upgraded = gate.acquire(remaining, "", true, [] { return false; });
        pos2gpu::CpuMemoryLease upgraded_lease(&gate, remaining, upgraded);
        all_ok = check(upgraded.second == worker_peak(28, 4, 2),
                       "a retired worker releases its reservation for faster single-pass generation") && all_ok;
        for (unsigned k = 18; k <= 28; k += 2) {
            all_ok = check(member_bound(k) == pos2gpu::match_phase_capacity(k, 2),
                           "CPU and GPU allocate for the same maximum table") && all_ok;
        }
    }

    {
        using pos2gpu::batch_retry;
        pos2gpu::BatchOptions opts;
        opts.cpu_opt_in = true;
        pos2gpu::BatchResult result;
        auto const refused = std::make_exception_ptr(std::runtime_error("GPU setup failed"));
        std::array<std::exception_ptr, 3> failures{refused, {}, {}};
        auto retry = [&](size_t next, bool cancelled = false) {
            return batch_retry(opts, result, next, 4, cancelled, failures, 1).count;
        };
        all_ok = check(!retry(0),
                       "a surviving GPU keeps the original queue") && all_ok;
        result.workers.resize(2);
        auto const after_drain = batch_retry(opts, result, 2, 4, false, failures, 1);
        all_ok = check(after_drain.cpu_only && after_drain.count == 2 && !retry(2, true) &&
                       !batch_retry(opts, result, 2, 4, false, std::span(failures).last(1), 1).count,
                       "a drained mixed team hands its remaining rows to the CPU only once") && all_ok;
        result.plots_failed = 1;
        all_ok = check(!retry(2), "stop on error preserves the unclaimed suffix") && all_ok;
        result = {};
        pos2gpu::BatchGpuSelection selection{result.lost_gpu_devices};
        opts.device_ids = {pos2gpu::kCpuDeviceId};
        bool rejected = false;
        try { (void)pos2gpu::batch_gpu_candidates(opts, selection, [] { return std::vector<int>{}; }); }
        catch (std::invalid_argument const&) { rejected = true; }
        all_ok = check(rejected, "CPU IDs cannot enter the GPU queue without CPU placement") && all_ok;
        opts.device_ids.clear();
        failures[1] = refused;
        all_ok = check(retry(0) == 4 && retry(3) == 1,
                       "late GPU refusals after CPU retirement retry only unclaimed rows") && all_ok;
        all_ok = check(!retry(4) && !retry(5) && !retry(0, true) && !batch_retry(opts, result, 0, 4, false).count,
                       "drained, stopped and cancelled queues do not restart") && all_ok;
        failures[2] = refused;
        auto const setup = batch_retry(opts, result, 0, 4, false, failures);
        all_ok = check(setup.count == 4 && setup.cpu_only,
                       "selected CPUs omitted by GPU preflight can still take the whole queue") && all_ok;

        result.plots_written = 2;
        auto const prefix = batch_retry(opts, result, 2, 4, false, failures);
        opts.cpu_opt_in = false;
        auto const smaller = batch_retry(opts, result, 2, 4, false, failures);
        all_ok = check(prefix.cpu_only && prefix.count == 2 && !smaller.cpu_only && smaller.count == 2 &&
                       !batch_retry(opts, {}, 0, 2, false, failures).count && !retry(4),
                       "failed readmission keeps published rows and a fully drained peer needs no retry") && all_ok;
        opts.cpu_opt_in = true;
        result.plots_written = 0;
        opts.use_all_devices = true;
        auto const candidates = pos2gpu::batch_gpu_candidates(opts, selection, [] { return std::vector<int>{1, 2}; });
        all_ok = check(candidates == std::vector<int>{1, 2}, "two automatic GPUs passed discovery") && all_ok;
        // The host limit admitted only the first worker. The standby has
        // no timeline and cannot be recovered from the previous results.
        result.lost_gpu_devices.insert(1);
        opts.cpu_opt_in = false;
        auto const before_claim = batch_retry(opts, result, 0, 4, false);
        all_ok = check(before_claim.count == 4 && !before_claim.cpu_only &&
                       !batch_retry(opts, result, 0, 4, true).count,
                       "device loss before the first claim leaves the full queue for a standby GPU") && all_ok;
        opts.cpu_opt_in = true;
        result.workers.resize(1);
        result.workers[0].device_id = 1;
        result.plots_failed = 1;
        failures = {refused, {}, {}};
        all_ok = check(!retry(1) && !batch_retry(opts, result, 1, 4, false).count,
                       "a lost GPU stops the queue unless continuation was requested") && all_ok;
        opts.continue_on_error = true;
        auto const loss = batch_retry(opts, result, 1, 4, false);
        all_ok = check(loss.count == 3 && !loss.cpu_only && retry(3) == 1 &&
                       !retry(4) && !retry(1, true),
                       "after device loss only unclaimed rows move to surviving workers") && all_ok;
        auto const survivors = pos2gpu::batch_gpu_candidates(opts, selection, []() -> std::vector<int> {
            throw std::runtime_error("re-probed a lost GPU");
        });
        all_ok = check(survivors == std::vector<int>{2} &&
                       batch_retry(opts, {}, 0, loss.count, false, std::span(failures).first(1)).cpu_only,
                       "a surviving GPU remains eligible until it refuses setup") && all_ok;
        // A failed transfer has already retired its own row. A resume
        // can leave gaps between the manifest indices of later claims.
        struct Output { size_t index; };
        struct ClosedChannel {
            std::span<Output const> queued;
            bool pop(Output& out) {
                if (queued.empty()) return false;
                out = queued.front();
                queued = queued.subspan(1);
                return true;
            }
        };
        auto abandoned = [](std::span<Output const> queued, std::optional<size_t> producer, bool cancelled,
                            bool continue_on_error = true) {
            ClosedChannel channel{queued};
            std::vector<size_t> failed;
            pos2gpu::fail_abandoned_batch_outputs<Output>(channel, producer, continue_on_error, cancelled,
                [&](size_t index) { failed.push_back(index); });
            return failed;
        };
        std::array const queued{Output{5}, Output{9}};
        auto const failed = abandoned(std::span(queued).first(1), 9, false);
        all_ok = check(failed == std::vector<size_t>{5, 9} && result.plots_failed + failed.size() + retry(3) == 4,
                       "queued and blocked claims fail once before the CPU takes the unclaimed suffix") && all_ok;
        all_ok = check(abandoned(queued, {}, false) == failed && abandoned({}, 0, false) == std::vector<size_t>{0} &&
                       abandoned({}, {}, false).empty() && abandoned(queued, 12, true).empty() &&
                       abandoned(queued, 12, false, false).empty(),
                       "cancel and stop-on-first-error leave later publications unfinished") && all_ok;
        opts.cpu_opt_in = false;
        all_ok = check(retry(1) == 3 && !retry(1, true),
                       "after a GPU exits, offer the unclaimed suffix to surviving GPUs") && all_ok;
        result.lost_gpu_devices.clear();
        all_ok = check(!retry(1) && !batch_retry(opts, result, 1, 4, false).count,
                       "a GPU-only queue never retries a setup refusal on the CPU") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        auto const low = minimum_streaming_bytes(28, 2), higher = replay::two_pass.bytes();
        BatchWorker const first{0, 1, {}, low}, second{1, 1, {}, low};
        auto const budget = higher + low;
        pos2gpu::CpuMemoryGate gate(28, 2, budget, budget, 2 * low, {}, [] { return 2u; }, 2,
                                    [] { return uint64_t{16} << 30; });
        gate.retire_gpu();
        auto const a = gate.acquire(first, "", true, [] { return false; });
        gate.retire_gpu();
        {
            auto const b = gate.acquire(second, "", true, [] { return false; });
            pos2gpu::CpuMemoryLease both(&gate, second, b);
            all_ok = check(a.second == low && b.second == low,
                           "the mixed CPU limit holds until all GPUs and outstanding CPU leases finish") && all_ok;
            gate.release(a, first.bytes);
            auto const blocked = gate.acquire(first, "", true, [] { return false; });
            pos2gpu::CpuMemoryLease renewal(&gate, first, blocked);
            all_ok = check(!blocked.second, "overlapping CPU renewals cannot postpone the GPU budget refresh") && all_ok;
        }
        auto const upgraded = gate.acquire(first, "", true, [] { return false; });
        pos2gpu::CpuMemoryLease hold(&gate, first, upgraded);
        auto const other = gate.acquire(second, "", true, [] { return false; });
        pos2gpu::CpuMemoryLease both(&gate, second, other);
        all_ok = check(upgraded.second == higher && other.second == low,
                       "after the outstanding CPU plots finish, the released GPU share funds one upgrade") && all_ok;
    }

    {
        using namespace pos2gpu;
        auto const low = cpu::minimum_streaming_bytes(28, 2), higher = cpu::replay::two_pass.bytes();
        cpu::BatchWorker const worker{0, 1, {}, higher};
        std::optional<uint64_t> available;
        CpuMemoryGate gate(28, 2, INT64_MAX, higher, higher, {}, [] { return 1u; }, 0, [&] { return available; });
        auto acquire = [&] {
            auto const grant = gate.acquire(worker, "", true, [] { return false; });
            CpuMemoryLease hold(&gate, worker, grant);
            return grant.second;
        };
        all_ok = check(acquire() == higher, "an unavailable startup probe preserves the CPU cap") && all_ok;
        available = 0;
        all_ok = check(!acquire(), "an observed zero blocks admission even without an initial RAM reading") && all_ok;
        available = low;
        all_ok = check(!acquire(), "the first CPU-only reading still leaves physical headroom") && all_ok;
        available = uint64_t{16} << 30;
        all_ok = check(acquire() == higher, "a recovered RAM probe restores the CPU grant within its cap") && all_ok;
        available = low;
        all_ok = check(!acquire(), "the recovered CPU baseline tracks subsequent memory pressure") && all_ok;
        available = uint64_t{16} << 30;
        all_ok = check(acquire() == higher, "returned memory funds a new plot after the probe recovered") && all_ok;
    }

    {
        using namespace pos2gpu;
        auto const low = cpu::minimum_streaming_bytes(18, 2);
        auto& reserve = plot_runtime_options().reserve_ram;
        auto const previous = std::exchange(reserve, 3 * low);
        cpu::BatchTeam team{{{0, 1, {}, low}}, low, 1};
        std::array devices{cpu_device_id(0)};
        std::vector<LiveWorker> workers(devices.size());
        std::optional<uint64_t> available = 0;
        auto gate = bind_batch_workers({}, 18, 2, 1, {}, team, devices, workers, [&] { return available; });
        auto acquire = [&] {
            auto const& worker = workers.front().cpu_worker;
            auto const grant = gate->acquire(worker, "", true, [] { return false; });
            CpuMemoryLease hold(gate.get(), worker, grant);
            return grant.second;
        };
        available = 2 * low;
        all_ok = check(!acquire(), "a partial recovery from zero cannot spend --reserve-ram") && all_ok;
        available = reserve + low;
        all_ok = check(!acquire(), "a recovered CPU budget must also leave allocation headroom") && all_ok;
        available = reserve + 2 * low;
        all_ok = check(acquire() == low, "a CPU can start once both reserves and its tables fit") && all_ok;
        reserve = previous;
    }

    for (bool observed : {false, true}) {
        using namespace pos2gpu;
        auto const low = cpu::minimum_streaming_bytes(28, 2);
        GpuHostReservations gpus;
        gpus.host_reserve = low;
        gpus.admit(0, low, 28);
        cpu::BatchTeam team{{{0, 1, {}, low}}, low, 1};
        std::array devices{0, cpu_device_id(0)};
        std::vector<LiveWorker> workers(devices.size());
        std::optional<uint64_t> available;
        // A measured shortfall at binding must retain the GPU reservation
        // just as a missing startup reading does.
        if (observed) available = gpus.host_reserve;
        auto gate = bind_batch_workers({}, 28, 2, 2, gpus, team, devices, workers, [&] { return available; });
        auto acquire = [&] {
            auto const& worker = workers[1].cpu_worker;
            auto const grant = gate->acquire(worker, "", true, [] { return false; });
            CpuMemoryLease hold(gate.get(), worker, grant);
            return grant.second;
        };
        available = gpus.host_reserve + gpus.physical + low;
        all_ok = check(!acquire(), "a recovered RAM probe keeps GPU allocations and host headroom during setup") && all_ok;
        *available += low;
        all_ok = check(acquire() == low, "a recovered probe admits a CPU within its mixed-team share") && all_ok;
        *available -= low;
        gate->retire_gpu();
        all_ok = check(acquire() > low, "the same memory funds a larger CPU grant after the last GPU exits") && all_ok;
    }

    {
        using namespace pos2gpu;
        auto const low = cpu::minimum_streaming_bytes(28, 2), higher = cpu::replay::two_pass.bytes();
        BatchOptions opts;
        opts.has_max_host_ram = true;
        opts.max_host_ram = higher + low;
        GpuHostReservations gpus;
        gpus.admit(0, higher - low, 28);
        cpu::BatchTeam team{{{0, 1, {}, low}, {1, 1, {}, low}}, 2 * low, 2};
        std::array devices{0, cpu_device_id(0), cpu_device_id(1)};
        std::vector<LiveWorker> workers(devices.size());
        std::optional<uint64_t> available = uint64_t{16} << 30;
        auto gate = bind_batch_workers(opts, 28, 2, 3, gpus, team, devices, workers, [&] { return available; });
        all_ok = check(workers[0].gpu_host_share == higher - low &&
                       !workers[1].gpu_host_share && !workers[2].gpu_host_share,
                       "a mixed team binds only the remaining host allowance to its GPU") && all_ok;
        auto const& worker = workers[1].cpu_worker;
        auto acquire = [&] { return gate->acquire(worker, "", true, [] { return false; }); };
        gate->retire_gpu();
        available.reset();
        {
            auto const grant = acquire();
            CpuMemoryLease hold(gate.get(), worker, grant);
            all_ok = check(grant.second == low, "an unavailable RAM reading cannot release the GPU reservation") && all_ok;
        }
        available = 0;
        all_ok = check(!acquire().second, "GPU retirement cannot override host memory pressure") && all_ok;
        available = uint64_t{16} << 30;
        auto const grant = acquire();
        CpuMemoryLease hold(gate.get(), worker, grant);
        all_ok = check(grant.second == higher,
                       "released GPU RAM funds fewer passes within the cap and preserves the waiting CPU's share") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        auto const bytes = worker_peak(18, 1);
        BatchWorker const worker{0, 1, {}, bytes};
        // The GPU reservation consumed the sampled headroom before
        // either GPU failed setup. Keep it until both have unwound.
        pos2gpu::CpuMemoryGate gate(18, 2, 0, bytes, bytes, {}, [] { return 1u; }, 2, [=] { return 2 * bytes; });
        gate.retire_gpu();
        auto const blocked = gate.acquire(worker, "", true, [] { return false; });
        all_ok = check(gate.gpu_active() && !blocked.second,
                       "a GPU still starting retains the shared host reservation") && all_ok;
        std::promise<void> waiting;
        std::atomic<bool> cancelled{false};
        auto parked = std::async(std::launch::async, [&] {
            bool first = true;
            return gate.acquire(worker, "", true, [&] {
                if (first) { waiting.set_value(); first = false; }
                return !cancelled.load();
            });
        });
        auto const ready = waiting.get_future().wait_for(std::chrono::seconds(3)) == std::future_status::ready;
        gate.retire_gpu();
        if (parked.wait_for(std::chrono::seconds(3)) != std::future_status::ready) cancelled = true;
        auto const grant = parked.get();
        pos2gpu::CpuMemoryLease hold(&gate, worker, grant);
        all_ok = check(ready && !gate.gpu_active() && grant.first == 1 && grant.second == bytes,
                       "the last GPU setup failure lets a waiting CPU take the remaining work") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        auto const bytes = worker_peak(18, 1);
        BatchWorker const worker{0, 1, {}, bytes};
        pos2gpu::CpuMemoryGate gate(18, 2, 2 * bytes, 2 * bytes, 2 * bytes, {}, [] { return 1u; }, 0, unavailable_ram);
        auto const grant = gate.acquire(worker, "", true, {});
        std::promise<void> waiting;
        std::atomic<bool> cancelled{false};
        auto parked = std::async(std::launch::async, [&] {
            bool first = true;
            return gate.acquire(worker, "", true, [&] {
                if (first) { waiting.set_value(); first = false; return true; }
                return !cancelled.load();
            });
        });
        auto const ready = waiting.get_future().wait_for(std::chrono::seconds(3)) == std::future_status::ready;
        cancelled = true;
        gate.release(grant, worker.bytes);
        auto const stopped = parked.get();
        all_ok = check(ready && !stopped.first && !stopped.second,
                       "a cancelled CPU waiter does not take a lane released during shutdown") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        auto const bytes = worker_peak(22, 4, 2);
        BatchWorker const first{0, 4, {}, bytes}, second{1, 4, {}, bytes};
        unsigned quota = first.lanes + second.lanes;
        pos2gpu::CpuMemoryGate gate(22, 2, 2 * bytes, 2 * bytes, 2 * bytes, {}, [&] { return quota; }, 0, unavailable_ram);
        auto acquire = [&](BatchWorker const& worker) { return gate.acquire(worker, "", true, [] { return false; }); };
        {
            auto const a = acquire(first);
            pos2gpu::CpuMemoryLease hold(&gate, first, a);
            quota = 1;
            auto const blocked = acquire(second);
            all_ok = check(a.first == first.lanes && !blocked.first && !blocked.second,
                           "a reduced CPU quota blocks a new plot until active lanes return or the queue drains") && all_ok;
            quota = first.lanes + 1;
            auto const b = acquire(second);
            pos2gpu::CpuMemoryLease partial(&gate, second, b);
            all_ok = check(b.first == 1 && b.second == worker_peak(22, 1, 2),
                           "a partial CPU grant sizes the new plot for the remaining lane") && all_ok;
        }
        quota = first.lanes + second.lanes;
        auto const a = acquire(second);
        pos2gpu::CpuMemoryLease hold(&gate, second, a);
        auto const b = acquire(first);
        pos2gpu::CpuMemoryLease both(&gate, first, b);
        all_ok = check(a.first + b.first == quota && a.second + b.second == 2 * bytes,
                       "a restored quota can fund the whole team after a partial grant") && all_ok;
    }

    // The two forms this dev box emits — verified against its real sysfs.
    all_ok = check(eq(parse_cpu_list("0"), {0}), "cpulist: single id") && all_ok;
    all_ok = check(parse_cpu_list("0-31").size() == 32, "cpulist: 0-31 is 32 cpus")
             && all_ok;
    all_ok = check(eq(parse_cpu_list("0-3"), {0, 1, 2, 3}), "cpulist: range expands")
             && all_ok;

    // A two-socket host with hyperthread interleaving: node 0 owns the low half
    // of each thread group. This is the layout the feature exists for.
    all_ok = check(eq(parse_cpu_list("0-15,32-47"),
                      {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
                       32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47}),
                   "cpulist: dual-socket interleaved range list") && all_ok;
    all_ok = check(eq(parse_cpu_list("1,3,5"), {1, 3, 5}), "cpulist: comma singles")
             && all_ok;
    all_ok = check(eq(parse_cpu_list("4-4"), {4}), "cpulist: degenerate range")
             && all_ok;

    {
        auto siblings = [](int cpu) { return std::vector<int>{cpu % 4, cpu % 4 + 4}; };
        all_ok = check(eq(pos2gpu::physical_core_cpus({1, 2, 4, 5, 6}, siblings), {1, 2, 4}),
                       "cores: choose an allowed sibling, including a core missing its first CPU") && all_ok;
        all_ok = check(pos2gpu::physical_core_cpus({0, 1}, [](int) { return std::vector<int>{0}; }).empty(),
                       "cores: incomplete topology cannot narrow the inherited placement") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        // Skew every row into one region and one lane. A region is a
        // retirement boundary, not an independent limit on its row count.
        Layout layout(18, 3);
        detail::RowPool pool(layout);
        auto const available = pool.available();
        detail::Table<uint64_t> table(layout, layout.n, layout.storage_bins, Layout::regions);
        for (unsigned lane : {2u, 0u}) {
            for (unsigned i = 0; i < layout.n; ++i) table.append(pool, lane, 0, i);
            unsigned count = 0;
            table.visit(0, [&](auto block) {
                for (auto value : block) if (value != count++) all_ok = false;
            });
            all_ok = check(count == layout.n && table.size() == count && pool.available() < available,
                           "tables: one lane can borrow all the blocks it needs") && all_ok;
            table.reset(pool);
            all_ok = check(!table.size() && pool.available() == available,
                           "tables: reset returns every slab") && all_ok;
        }
        table.append(pool, 0, 0, 55);
        table.append(pool, 2, layout.storage_bins - 1, 77);
        table.release(pool, 0, 1);
        all_ok = check(!table.size(0) && table.size() == 1 && pool.available() == available - layout.slab_bytes,
                       "tables: retiring one region preserves other rows and their storage") && all_ok;
        table.reset(pool);
        std::vector<detail::RowPool::Slab> slabs;
        for (size_t i = 0; i < layout.slab_limit(); ++i) slabs.push_back(pool.take());
        bool rejected = false;
        try { pool.take(); } catch (std::length_error const&) { rejected = true; }
        all_ok = check(rejected && !pool.available(), "tables: enforce the shared row budget") && all_ok;
        pool.release(std::move(slabs.back()));
        all_ok = check(pool.available() == layout.slab_bytes && pool.take() && !pool.available(),
                       "tables: reuse returned storage at the limit") && all_ok;

        detail::RowPool replay(layout, 3);
        auto held = replay.take(), idle = replay.take(), surplus = replay.take();
        auto const address = idle.get();
        replay.release(std::move(idle));
        replay.release(std::move(surplus));
        replay.set_limit(2);
        auto reused = replay.take();
        all_ok = check(!replay.available() && reused.get() == address && held.get() != address,
                       "tables: the writer reclaims only surplus idle slabs") && all_ok;
        rejected = false;
        try { replay.set_limit(1); } catch (std::length_error const&) { rejected = true; }
        all_ok = check(rejected && !replay.available(), "tables: cannot retire a live slab") && all_ok;
        replay.release(std::move(held));
        replay.release(std::move(reused));
        replay.set_limit(0);
        all_ok = check(!replay.available(), "tables: return the last idle slab") && all_ok;
        replay.set_limit(3);
        all_ok = check(replay.available() == 3 * layout.slab_bytes && replay.take(),
                       "tables: the next pass can use the balance of the original grant") && all_ok;
    }

    {
        using namespace pos2gpu::cpu;
        using Ms = std::chrono::milliseconds;
        using pos2gpu::large_pages_available;
        std::istringstream fragmented("Node 0, zone DMA32 0 0 5000\nNode 0, zone Normal 7000 5000 1\n");
        std::istringstream ready("Node 0, zone Normal 0 0 1\nNode 1, zone Movable 0 0 0 1\n");
        std::istringstream unavailable;
        all_ok = check(!large_pages_available(fragmented, 4096, 16384, 32768) &&
            large_pages_available(ready, 4096, 16384, 49152) &&
            !large_pages_available(unavailable, 4096, 16384, 32768),
            "tables: request large pages only when sufficient contiguous blocks are free") && all_ok;
        all_ok = check(automatic_workers(28, 1, false, false) == 1 &&
            automatic_workers(28, 16, false, false) == 2 && automatic_workers(28, 24, false, false) == 3 &&
            automatic_workers(28, 32, false, false) == 4 && automatic_workers(22, 16, false, false) == 4 &&
            automatic_workers(28, 16, true, false) == 1 && automatic_workers(28, 16, true, true) == 4,
            "workers: reserve lanes for k28 tables without changing mixed CPU/GPU policy") && all_ok;
        auto const budget = worker_peak(28, 4, 2);
        const auto dense = worker_grant(28, 2, 4, budget - 1);
        const auto four_gib = uint64_t{4} << 30;
        all_ok = check(budget <= (uint64_t{5} << 30) && worker_grant(28, 2, 4, budget).second == budget &&
                       dense.first == 4 && dense.second == Layout::low_memory(4).peak_bytes() + worker_overhead &&
                       dense.second < four_gib && worker_grant(28, 2, 4, dense.second - 1).first < 4,
                       "workers: keep four lanes under pressure, trim below the dense grant") && all_ok;
        const auto team = plan_batch_workers(28, 2, std::array<pos2gpu::NumaNode, 1>{{{0, {}}}},
                                             std::array{2u}, 16, 10, four_gib, true);
        all_ok = check(team.workers.size() == 1 && team.lanes == 16 &&
                       team.bytes == worker_grant(28, 2, 16, four_gib).second && team.bytes <= four_gib,
                       "workers: a 4 GiB batch admits one dense k28 worker") && all_ok;
        const auto full = worker_grant(28, 2, 32, four_gib);
        all_ok = check(full.first == 24 && full.second <= four_gib &&
                       full.second == Layout::low_memory(24).peak_bytes() + worker_overhead &&
                       worker_grant(28, 2, 32, full.second - 1).first == 23 &&
                       worker_grant(28, 2, 32, worker_peak(28, 32)).first == 32,
                       "workers: give dense k28 up to 24 lanes and keep the full direct team when it fits") && all_ok;
        all_ok = check(worker_grant(28, 2, 16, minimum_worker_bytes(28, 2) - 1).second == minimum_worker_bytes(28, 2) &&
                       minimum_worker_bytes(22, 2) == worker_peak(22, 1, 2),
                       "workers: report the actual floor, leaving small k unchanged") && all_ok;
        const auto low = replay::three_pass.bytes(), middle = replay::two_pass.bytes(), high = replay::wide_two_pass.bytes();
        all_ok = check(low <= (uint64_t{3} << 30) && high <= (uint64_t{7} << 29) &&
                       low < middle && middle < high && high < replay::single_pass.bytes() &&
                       streaming_grant(28, 2, 32, low - 1) == std::pair{1u, low} &&
                       streaming_grant(28, 2, 32, low) == std::pair{replay::three_pass.lanes, low} &&
                       streaming_grant(28, 2, 32, middle - 1) == std::pair{replay::three_pass.lanes, low} &&
                       streaming_grant(28, 2, 32, middle) == std::pair{replay::two_pass.lanes, middle} &&
                       streaming_grant(28, 2, 32, high - 1) == std::pair{replay::two_pass.lanes, middle} &&
                       streaming_grant(28, 2, 32, high) == std::pair{replay::wide_two_pass.lanes, high} &&
                       streaming_grant(28, 2, 32, four_gib) == full,
                       "workers: choose a fitting replay width and keep a full dense team") && all_ok;
        bool workspace_fits = true, monotone = true;
        for (unsigned strength = 2; strength <= 17; ++strength) {
            const auto ordinary = minimum_worker_bytes(28, strength);
            const auto single = replay::single_pass.bytes();
            const auto narrow = replay::narrow_single_pass.bytes();
            all_ok = check(high < narrow && narrow < single && single < ordinary &&
                           minimum_single_pass_bytes(28, strength) == narrow &&
                           generation_passes(28, strength, 1, low) == 3 &&
                           generation_passes(28, strength, 8, middle) == 2 &&
                           generation_passes(28, strength, 16, single) == 1 &&
                           generation_passes(28, strength, 1, ordinary) == 1 &&
                           streaming_grant(28, strength, 16, narrow - 1).second == middle &&
                           streaming_grant(28, strength, 24, narrow - 1).second == high &&
                           streaming_grant(28, strength, 16, narrow) == std::pair{12u, narrow} &&
                           streaming_grant(28, strength, 24, single - 1) == std::pair{12u, narrow} &&
                           streaming_grant(28, strength, 16, single) == std::pair{16u, single} &&
                           streaming_grant(28, strength, 16, ordinary) == std::pair{16u, single} &&
                           streaming_grant(28, strength, 1, ordinary).second == ordinary,
                           "workers: prefer a wider single pass at the dense threshold") && all_ok;
            for (unsigned threads = 1; threads <= Layout::dense_lanes; ++threads) {
                unsigned previous = 0;
                for (auto grant : {low, middle, high, narrow, single}) {
                    const auto width = streaming_grant(28, strength, threads, grant).first;
                    const auto rate = width * 6 / generation_passes(28, strength, threads, grant);
                    monotone &= rate >= previous;
                    previous = rate;
                }
            }
            for (auto plan : {replay::three_pass, replay::two_pass, replay::wide_two_pass,
                              replay::narrow_single_pass, replay::single_pass}) {
                for (unsigned lanes = 1; lanes <= plan.lanes; ++lanes) {
                    const auto layout = Layout::low_memory(lanes);
                    workspace_fits &= layout.peak_bytes(strength) <= plan.workspace + layout.slab_limit() * layout.slab_bytes;
                }
            }
        }
        all_ok = check(workspace_fits, "replay grants cover dense directories and packing scratch") && all_ok;
        all_ok = check(monotone, "more RAM never reduces the planned replay rate") && all_ok;
        all_ok = check(streaming_grant(28, 2, 1, low).first == 1 &&
                       streaming_grant(28, 2, 4, high).first == 4 &&
                       minimum_streaming_bytes(22, 2) == minimum_worker_bytes(22, 2) &&
                       minimum_single_pass_bytes(22, 2) == minimum_worker_bytes(22, 2) &&
                       worker_grant(28, 2, 4, high).second > high,
                       "workers: respect CPU limits and keep raw and small-k admission unchanged") && all_ok;
        Layout normal(28, 12);
        normal.pages = TablePages::prefer_large;
        auto const grant = normal.peak_bytes();
        auto const wide = cache_layout(normal, 2, grant, 96u << 20);
        all_ok = check(cache_layout(normal, 2, grant, 32u << 20, 5u << 20).buckets == wide.buckets &&
            cache_layout(normal, 2, grant, 32u << 20, 4u << 20).buckets == normal.buckets &&
            cache_layout(normal, 2, wide.peak_bytes() - 1, 32u << 20, 5u << 20).buckets == normal.buckets,
            "tables: use spare L2 capacity within the original grant") && all_ok;
        all_ok = check(wide.buckets * 2 == normal.buckets && wide.lanes == normal.lanes &&
            wide.pages == normal.pages && wide.peak_bytes() <= grant,
            "tables: larger buckets fit both the shared cache and the worker grant") && all_ok;
        all_ok = check(cache_layout(normal, 2, grant, 0).buckets == normal.buckets &&
            cache_layout(normal, 2, grant, 32u << 20).buckets == normal.buckets &&
            cache_layout(normal, 2, wide.peak_bytes() - 1, 96u << 20).buckets == normal.buckets,
            "tables: keep the default layout when cache or RAM is insufficient") && all_ok;
        PlacementTrials trials(true, TablePages::prefer_small);
        auto sample = [&](PlacementTrials& trials, Placement expected, int ms) {
            all_ok = check(trials.next() == expected, "placement: expected trial order") && all_ok;
            auto const sequence = trials.sequence();
            trials.observe(sequence, Ms(ms));
            trials.observe(sequence, Ms(1));  // An overlapping member cannot fill the next trial.
        };
        Placement const cores{true}, pages{false, TablePages::prefer_small}, both{true, TablePages::prefer_small};
        sample(trials, {}, 20); sample(trials, cores, 15); sample(trials, cores, 15); sample(trials, {}, 20);
        sample(trials, cores, 15); sample(trials, both, 14); sample(trials, both, 14); sample(trials, cores, 15);
        sample(trials, both, 14); sample(trials, pages, 17);
        all_ok = check(trials.next() == both, "placement: choose reproducibly faster cores and pages") && all_ok;
        PlacementTrials losing(true, TablePages::system);
        sample(losing, {}, 15); sample(losing, cores, 18); sample(losing, {}, 15); sample(losing, {}, 16);
        sample(losing, {}, 15); sample(losing, cores, 18);
        all_ok = check(losing.next() == Placement{}, "placement: separated losses keep the inherited baseline") && all_ok;
        // Mature jobs can see a different competing workload with no change
        // in the thread grant. A late sample must not cross a trial boundary.
        for (int i = 0; i < 8; ++i) sample(losing, {}, 16);
        for (int ms : {17, 16, 100, 15, 18, 15, 17, 16}) sample(losing, {}, ms);
        for (int i = 0; i < 8; ++i) sample(losing, {}, 24);
        sample(losing, {}, 25); sample(losing, cores, 19); sample(losing, cores, 19); sample(losing, {}, 24);
        for (int i = 0; i < 8; ++i) sample(losing, cores, 19);
        for (int i = 0; i < 8; ++i) sample(losing, cores, 13);
        sample(losing, cores, 13); sample(losing, {}, 11); sample(losing, {}, 11); sample(losing, cores, 13);
        all_ok = check(losing.next() == Placement{}, "placement: reconsider the original mask after contention clears") && all_ok;
        PlacementTrials recovered(true, TablePages::prefer_small);
        sample(recovered, {}, 20); sample(recovered, cores, 25); sample(recovered, {}, 20);
        sample(recovered, pages, 18); sample(recovered, pages, 18); sample(recovered, {}, 20);
        sample(recovered, pages, 18); sample(recovered, both, 17); sample(recovered, both, 17); sample(recovered, pages, 18);
        const auto first_pass = recovered.sequence();
        for (unsigned i = 0; i < first_pass; ++i) sample(recovered, both, 17);
        sample(recovered, both, 17); sample(recovered, cores, 15); sample(recovered, cores, 14); sample(recovered, both, 16);
        all_ok = check(recovered.next() == cores, "placement: a deferred candidate can beat the confirmed winner") && all_ok;
        recovered.observe(recovered.sequence(), PlacementTrials::Clock::duration::max());
        all_ok = check(recovered.next() == Placement{}, "placement: return to inherited settings when the winning pin fails") && all_ok;
        PlacementTrials noisy(false, TablePages::prefer_small);
        for (int ms : {10, 6, 15, 10}) noisy.observe(noisy.sequence(), Ms(ms));
        all_ok = check(noisy.next() == Placement{}, "placement: one fast sample preserves the inherited default") && all_ok;
        PlacementTrials unsupported(true, TablePages::system);
        unsupported.observe(unsupported.sequence(), Ms(10));
        unsupported.observe(unsupported.sequence(), PlacementTrials::Clock::duration::max());
        unsupported.observe(unsupported.sequence(), Ms(1));
        unsupported.observe(unsupported.sequence(), Ms(10));
        all_ok = check(unsupported.next() == Placement{}, "placement: a failed pin cannot win") && all_ok;
        PlacementTrials large(false, TablePages::prefer_large);
        Placement const advised{false, TablePages::prefer_large};
        sample(large, advised, 20); sample(large, {}, 15); sample(large, {}, 14); sample(large, advised, 20);
        all_ok = check(large.next() == Placement{}, "pages: revert to system pages after two faster samples") && all_ok;
        for (auto policy : {TablePages::system, TablePages::prefer_small, TablePages::prefer_large}) {
            auto rows = table_rows<unsigned>(8192, policy);
            rows[0] = 11;
            rows[8191] = 31;
            auto const mapped = rows.get_deleter().bytes;
            all_ok = check(rows[0] == 11 && rows[8191] == 31 &&
                           (mapped ? mapped == 8192 * sizeof(unsigned) : policy == TablePages::system),
                           "pages: mapped and fallback rows retain their own allocation lifetime") && all_ok;
        }
    }

    // Ascending and deduplicated, whatever order sysfs used.
    all_ok = check(eq(parse_cpu_list("5,1,1,3"), {1, 3, 5}),
                   "cpulist: sorted and deduplicated") && all_ok;
    all_ok = check(eq(parse_cpu_list("2-4,3-5"), {2, 3, 4, 5}),
                   "cpulist: overlapping ranges merge") && all_ok;

    // format_cpu_list: the inverse, used to REPORT a pin the operator would
    // otherwise have to take on trust. It renders a mask read back out of the
    // kernel, so a wrong answer here misreports a correct pin (or vouches for a
    // broken one) in the one line written to reassure someone.
    {
        using pos2gpu::format_cpu_list;
        all_ok = check(format_cpu_list({}).empty(), "format: empty renders empty")
                 && all_ok;
        all_ok = check(format_cpu_list({4}) == "4", "format: single id, not 4-4")
                 && all_ok;
        all_ok = check(format_cpu_list({0, 1, 2, 3}) == "0-3",
                       "format: a run collapses") && all_ok;
        all_ok = check(format_cpu_list({1, 3, 5}) == "1,3,5",
                       "format: non-adjacent ids stay listed") && all_ok;
        // The case this exists for: one socket of a dual-socket box.
        std::vector<int> socket1;
        for (int c = 32; c <= 63; ++c) socket1.push_back(c);
        all_ok = check(format_cpu_list(socket1) == "32-63",
                       "format: a whole socket is one range") && all_ok;
        all_ok = check(format_cpu_list({5, 1, 3, 1}) == "1,3,5",
                       "format: unsorted/duplicated input normalises") && all_ok;

        // Round-trip against the parser on the shapes sysfs actually emits.
        // Either direction alone can be self-consistently wrong; together they
        // pin the grammar.
        for (char const* s : {"0", "0-31", "1,3,5", "0-15,32-47", "0-3,8,10-11"}) {
            auto const ids = parse_cpu_list(s);
            all_ok = check(format_cpu_list(ids) == s,
                           "format: round-trips its own cpulist") && all_ok;
            all_ok = check(eq(parse_cpu_list(format_cpu_list(ids)), ids),
                           "format: parse(format(x)) == x") && all_ok;
        }
    }

    // Absent sysfs reads as empty, which must mean "no cpus", never "cpu 0".
    // pin_thread_to_cpus treats empty as "do not pin" — a mask of exactly CPU 0
    // would instead confine the whole plotter to one core.
    all_ok = check(parse_cpu_list("").empty(), "cpulist: empty stays empty") && all_ok;
    all_ok = check(parse_cpu_list("\n").empty(), "cpulist: newline-only stays empty")
             && all_ok;
    all_ok = check(parse_cpu_list("garbage").empty(), "cpulist: unparsable yields nothing")
             && all_ok;
    all_ok = check(eq(parse_cpu_list("0,garbage,2"), {0, 2}),
                   "cpulist: a bad token drops itself, not its neighbours") && all_ok;
    all_ok = check(parse_cpu_list("9-1").empty(), "cpulist: inverted range rejected")
             && all_ok;

    // Never empty: callers do not branch on "this host has no NUMA", they pin to
    // the only node and find it is the whole machine.
    auto const nodes = pos2gpu::host_numa_nodes();
    all_ok = check(!nodes.empty(), "topology: always at least one node") && all_ok;
    std::printf("       (this host: %zu node%s", nodes.size(),
                nodes.size() == 1 ? "" : "s");
    for (auto const& n : nodes) std::printf(", node%d has %zu cpus", n.node_id, n.cpus.size());
    std::printf(")\n");

    // Pinning to nothing must decline rather than build an empty mask and hand
    // it to the kernel.
    all_ok = check(!pos2gpu::pin_thread_to_cpus({}), "pin: empty cpu list declines")
             && all_ok;

    // ScopedThreadAffinity must hand the thread back unchanged. Checked by
    // actually narrowing this thread to one CPU inside a scope and confirming
    // the mask widens again on the way out — the property run_batch's
    // single-worker fast path depends on, since it pins the CALLER's thread.
    {
        auto const before = pos2gpu::current_thread_cpus();
        if (before.size() < 2) {
            std::printf("SKIP scoped-affinity round trip (need >= 2 usable cpus)\n");
        } else {
            {
                pos2gpu::ScopedThreadAffinity guard;
                all_ok = check(pos2gpu::pin_thread_to_cpus({before[0]}),
                               "scoped: narrowed to one cpu inside the scope")
                         && all_ok;
                all_ok = check(pos2gpu::pin_thread_to_cpus(before) && !pos2gpu::pin_thread_to_cpus({before[1]}),
                               "scoped: a wider or disjoint node cannot escape the inherited CPU mask") && all_ok;
                auto const available = pos2gpu::available_numa_nodes();
                all_ok = check(available.size() == 1 && available.front().cpus == std::vector<int>{before[0]} &&
                               pos2gpu::available_cpu_threads() == 1,
                               "scoped: selectable nodes contain only the inherited CPU") && all_ok;
                all_ok = check(pos2gpu::current_thread_cpus().size() == 1,
                               "scoped: the narrowing actually took effect")
                         && all_ok;
                pos2gpu::cpu::ScopedPlotPlacement placement(18, 2, 8, UINT64_MAX, false);
                all_ok = check(placement.layout.lanes == 1, "placement: a larger worker grant respects the inherited mask") && all_ok;
                bool rejected = false;
                try {
                    pos2gpu::cpu::ScopedPlotPlacement short_grant(18, 2, 2, pos2gpu::cpu::Layout(18, 2).peak_bytes() - 1, true);
                } catch (std::length_error const&) { rejected = true; }
                all_ok = check(rejected, "placement: a narrower affinity cannot admit an undersized RAM grant") && all_ok;
            }
            all_ok = check(pos2gpu::current_thread_cpus() == before,
                           "scoped: mask restored exactly on scope exit") && all_ok;
        }
    }

    return all_ok ? 0 : 1;
}
