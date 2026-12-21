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
        nodes.push_back({5, {9}});
        limits.push_back(2);
        team = plan_batch_workers(28, 3, nodes, limits, 4, 10, UINT64_MAX);
        all_ok = check(team.workers.size() == 3 && team.workers[0].node == 3 &&
                       team.workers[1].node == 5 && team.workers[2].node == 3 &&
                       team.workers[0].lanes == 2 && team.workers[1].lanes == 1 && team.workers[2].lanes == 1 &&
                       team.bytes == worker_peak(28, 2, 3) + 2 * worker_peak(28, 1, 3),
                       "unequal sockets share the process CPU quota in round-robin order") && all_ok;
        nodes = {{0, {}}};
        limits = {4};
        team = plan_batch_workers(28, 2, nodes, limits, 3, 20, UINT64_MAX);
        all_ok = check(team.workers.size() == 3 && team.bytes == 3 * worker_peak(28, 1, 2) && team.workers[0].cpus.empty(),
                       "a host without NUMA masks still respects the thread limit") && all_ok;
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
    }

    {
        using namespace pos2gpu::cpu;
        using Ms = std::chrono::milliseconds;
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
        const auto small = uint64_t{4} << 30;
        all_ok = check(budget <= (uint64_t{5} << 30) && worker_grant(28, 2, 4, budget).second == budget &&
                       dense.first == 4 && dense.second == Layout::low_memory(4).peak_bytes() + worker_overhead &&
                       dense.second < small && worker_grant(28, 2, 4, dense.second - 1).first < 4,
                       "workers: keep four lanes under pressure, trim below the dense grant") && all_ok;
        const auto team = plan_batch_workers(28, 2, std::array<pos2gpu::NumaNode, 1>{{{0, {}}}},
                                             std::array{2u}, 16, 10, small, true);
        all_ok = check(team.workers.size() == 1 && team.lanes == 16 &&
                       team.bytes == worker_grant(28, 2, 16, small).second && team.bytes <= small,
                       "workers: a 4 GiB batch admits one dense k28 worker") && all_ok;
        const auto full = worker_grant(28, 2, 32, small);
        all_ok = check(full.first == 24 && full.second <= small &&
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
                       streaming_grant(28, 2, 32, small) == full,
                       "workers: choose a fitting replay width and keep a full dense team") && all_ok;
        for (unsigned strength = 2; strength <= 17; ++strength) {
            const auto ordinary = minimum_worker_bytes(28, strength);
            const auto single = replay::single_pass.bytes();
            all_ok = check(single < ordinary &&
                           streaming_grant(28, strength, 16, single - 1).second == middle &&
                           streaming_grant(28, strength, 24, single - 1).second == high &&
                           streaming_grant(28, strength, 16, single) == std::pair{16u, single} &&
                           streaming_grant(28, strength, 16, ordinary) == std::pair{16u, single} &&
                           streaming_grant(28, strength, 1, ordinary).second == ordinary,
                           "workers: prefer a wider single pass at the dense threshold") && all_ok;
        }
        all_ok = check(streaming_grant(28, 2, 1, low).first == 1 &&
                       streaming_grant(28, 2, 4, high).first == 4 &&
                       minimum_streaming_bytes(22, 2) == minimum_worker_bytes(22, 2) &&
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
