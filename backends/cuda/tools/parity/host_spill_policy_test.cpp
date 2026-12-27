// host_spill_policy_test — the host-RAM disk-offload budget policy.
//
// This decides which full-cap host tables get redirected to a temp dir and how
// many D2H drain slots survive. Get it wrong in one direction and a host that
// could have plotted refuses; get it wrong in the other and a plan routes a
// table on a tier that CPU-touches it, which the pipeline then throws on —
// or worse, would have silently produced a plot missing a table's worth of
// data if it did not.
//
// Reaching these branches for real needs a GPU, a k=28-sized host AND a
// specific free-RAM reading, so on any normal dev box most of them are simply
// unreachable by running the plotter. Here they are integers.
//
// Pure arithmetic — no CUDA, no device, no filesystem, no environment. Take any
// change to the policy through this file, not through a plot run.

#include "host/HostRamPolicy.hpp"
#include "host/GpuDrainTrial.hpp"
#include "host/PoolSizing.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, char const* what)
{
    std::printf("%-64s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

void check_eq(std::uint64_t got, std::uint64_t want, char const* what)
{
    bool const ok = (got == want);
    std::printf("%-64s %s", what, ok ? "PASS" : "FAIL");
    if (!ok) std::printf("  (got %llu want %llu)",
                         (unsigned long long)got, (unsigned long long)want);
    std::printf("\n");
    if (!ok) ++failures;
}

// The real k=28 shape, so the numbers below are the ones that ship.
// cap = (2^(k - nsb) + 2^(k - emb)) * 2^nsb with nsb = 2, emb = 8.
constexpr std::uint64_t kCap    = ((1ull << 26) + (1ull << 20)) * 4ull;
constexpr std::uint64_t kTable8 = 8ull * kCap;   // h_meta        ~2.031 GiB
constexpr std::uint64_t kTable4 = 4ull * kCap;   // h_t2_xbits    ~1.016 GiB

constexpr std::uint64_t kCompactNeed = 12ull * 1024 * 1024 * 1024;

// Baseline drain slots (GpuBufferPool::kNumPinnedBuffers). Hard-coded rather
// than included so this stays free of the GPU headers.
constexpr int kBaselineSlots = 3;

pos2gpu::HostRamSpillInputs base(std::uint64_t budget, bool compact = true)
{
    pos2gpu::HostRamSpillInputs in;
    in.host_required   = kCompactNeed;
    in.cap_entries     = kCap;
    in.budget          = budget;
    in.tier_compact    = compact;
    in.pinned_slots    = kBaselineSlots;
    in.baseline_slots  = kBaselineSlots;
    return in;
}

}  // namespace

int main()
{
    {
        auto in = base(kCompactNeed - 3 * kTable8, false);
        in.can_share_metadata = true;
        auto const single = pos2gpu::plan_host_ram_spill(in, true);
        check(single.meets_budget && single.pinned_slots == 1 && single.share_writer_slot &&
              !single.disk_extent && single.resident == in.budget,
              "packed: the last slot can share the retired metadata table");
        --in.budget;
        check(!pos2gpu::plan_host_ram_spill(in, true).meets_budget, "packed: one byte below the shared floor");
        in.forced_slots = true;
        in.pinned_slots = 2;
        auto const pair = pos2gpu::plan_host_ram_spill(in, true);
        check(!pair.meets_budget && !pair.share_writer_slot && pair.resident == kCompactNeed - kTable8,
              "packed: two forced slots keep their own storage");
    }
    {
        auto input = base(kCompactNeed - 1);
        auto const p = pos2gpu::plan_host_ram_spill(input, false);
        pos2gpu::GpuDrainTiming early;
        early.add(4, 2, 0, 0, 0.5);
        early.add(4, 2, 0, 0, 0.5);
        check(early.seconds_per_member(1, 0, 2) == 5.25, "release input before the writer finishes");
        check(early.seconds_per_member(2, 0, 2) == 5, "the last publication still counts");
        pos2gpu::GpuDrainTiming delayed;
        delayed.add(4, 2, 3);
        delayed.add(4, 2, 3);
        check(delayed.seconds_per_member(1, 0, 2) == 5, "one output slot overlaps generation before the handoff");
        delayed.add(4, 2, 1);
        check(delayed.seconds_per_member(1, 0, 2) == 5.5, "only the unhidden publication tail blocks generation");
        check(delayed.seconds_per_member(2, 0, 2) == 5, "a second output slot can hide the remaining wait");
        pos2gpu::GpuDrainTiming tail;
        for (size_t i = 1; i <= tail.capacity + 2; ++i) tail.add(1, double(i));
        check(tail.seconds_per_member(1, 0, 2) == 10.5, "a short tail uses the most recent publications after wraparound");
        pos2gpu::GpuDrainTrial trial;
        trial.track(input, p, 1);
        auto& row = trial.begin_work();
        for (; row < 8; ++row)
            trial.observe("drive-a", false, row == 5 ? 8 : 1, row == 3 ? 8 : 1, 0, 0, 0, 1ull << 40);
        check(!trial.begin_review("drive-b", false), "a new destination cannot consume the previous sample");
        check(trial.begin_review("drive-a", false), "review after eight comparable publications");
        check(!trial.begin_review("drive-a", false), "unchanged samples cannot trigger another filesystem probe");
        check(!trial.reconsider("drive-b", false, 100, UINT64_MAX, true, true, 0), "a different destination has its own writer");
        check(!trial.reconsider("drive-a", true, 100, UINT64_MAX, true, true, 0), "raw and encoded publication require separate samples");
        check(!trial.reconsider("drive-a", false, 100, UINT64_MAX, true, false, 0), "another volume cannot supply an unmeasured scratch rate");
        check(!trial.reconsider("drive-a", false, 1, UINT64_MAX, true, true, 0), "rebuilding cannot pay on the final member");
        check(trial.reconsider("drive-a", false, 100, UINT64_MAX, true, true, 0), "a measured improvement pays for a safe handoff");
        trial.start_next_layout();
        check(trial.sample_for("drive-a", false, 1) && !trial.sample_for("drive-a", true, 1) &&
              !trial.sample_for("drive-b", false, 1) && !trial.sample_for("drive-a", false, 2),
              "only the same destination, encoding and tier inherit the measured layout");
        check(!trial.tracking() && trial.resumed && !trial.work_started, "handoff releases the previous grant and samples");
        auto& replay_row = trial.begin_work();
        auto const claimed = replay_row++;
        check(trial.work_started && claimed == 8 && trial.local_index == replay_row,
              "synchronous replay takes the next pending row and prevents a setup retry");
        trial.track(input, p, 1);
        check(trial.tracking() && !trial.begin_review("drive-a", false), "a new allocation collects fresh timings");
        for (size_t i = 0; i < 8; ++i)
            trial.observe("drive-a", false, i == 5 ? 8 : 1, i == 3 ? 8 : 1, 1ull << 40, 0.1, 0.01, 1ull << 40);
        for (size_t i = 0; i < 8; ++i)
            trial.observe("drive-a", false, i == 5 ? 8 : 1, i == 3 ? 8 : 1, 0, 0, 0, 1ull << 40);
        check(!trial.reconsider("drive-a", false, 100, UINT64_MAX, true, false, 0),
              "scratch I/O older than the current measurement window cannot price an independent volume");
    }
    // Minimum admission runs one GPU, in selection order. Every table in
    // that tier's full plan must fit, even when a partial plan would use less.
    {
        auto mapped = base(0, false);
        mapped.tier_minimal = true;
        auto const stream = base(0);
        auto const plain = base(0, false);
        std::array plans{pos2gpu::plan_host_ram_spill(mapped), pos2gpu::plan_host_ram_spill(stream),
                         pos2gpu::plan_host_ram_spill(plain)};
        auto first = [&](uint64_t bytes, bool can_map) {
            return std::find_if(plans.begin(), plans.end(), [&](auto const& plan) {
                return plan.fits_temp_space(bytes, can_map);
            }) - plans.begin();
        };
        auto const stream_extent = plans[1].disk_extent;
        check_eq(first(plans[0].disk_extent, true), 0, "min device: first full mapped extent fits exactly");
        check(!plans[0].fits_temp_space(plans[0].disk_extent - 1, true), "min device: partial mapped layout cannot qualify");
        check_eq(first(stream_extent, false), 1, "min device: stream-only scratch admits the next GPU");
        check_eq(first(stream_extent - 1, false), 2, "min device: partial stream layout yields to the RAM-only GPU");
        check_eq(first(0, false), 2, "min device: RAM-only GPU needs no scratch");
    }

    // The group adapter uses the RAM-only one-output floor. Every tier keeps
    // its working tables and the complete fixed/runtime and writer allowances.
    {
        uint64_t const writer = (uint64_t(1) << (28 - 6)) * 32;
        constexpr unsigned tiny = pos2gpu::tiny_host_bytes_per_entry(kBaselineSlots);
        for (unsigned bytes_per_entry : {24u, 40u, 48u, tiny}) {
            pos2gpu::HostRamSpillInputs in{};
            in.cap_entries = kCap;
            in.host_required = kCap * bytes_per_entry + (uint64_t(1300) << 20) + writer;
            in.baseline_slots = 3;
            in.forced_slots = true;
            auto const retained_tables = kCap * (bytes_per_entry - 3 * sizeof(uint64_t));
            for (int outputs : {1, 2, 3}) {
                in.pinned_slots = outputs;
                in.budget = retained_tables + outputs * kTable8 + (uint64_t(1300) << 20) + writer;
                auto const plan = pos2gpu::plan_host_ram_spill(in, false);
                if (bytes_per_entry == tiny) {
                    auto const workspace = kTable8 + 2 * kTable4;
                    auto const match_output = kTable8 + kTable4 + kTable4;
                    check_eq(plan.resident, workspace + match_output + outputs * kTable8 + (uint64_t(1300) << 20) + writer,
                             "Tiny T2 covers every output slot while the writer is blocked");
                }
                check_eq(plan.resident, in.budget, "fixed output count preserves tier working tables and writer");
                check(plan.meets_budget && !plan.disk_extent, "group output budget never needs a disk route");
                --in.budget;
                check(!pos2gpu::plan_host_ram_spill(in, false).meets_budget,
                      "group output budget refuses one byte below its complete resident floor");
            }
        }
    }

    // Tighten the effective worker grant across both slot boundaries without disk.
    {
        auto in = base(kCompactNeed);
        auto ram = [&] { return pos2gpu::plan_host_ram_spill(in, /*allow_disk=*/false); };
        check_eq(ram().pinned_slots, kBaselineSlots, "RAM-only: keep all slots at the exact baseline");
        in.budget = kCompactNeed - 1;
        auto plan = ram();
        check(plan.meets_budget && !plan.disk_extent, "RAM-only: two slots fit without temporary storage");
        check_eq(plan.pinned_slots, 2, "RAM-only: retain the largest fitting ring");
        check_eq(plan.resident, kCompactNeed - kTable8, "RAM-only: exact two-slot peak");
        in.budget = kCompactNeed - kTable8 - 1;
        check_eq(ram().pinned_slots, 1, "RAM-only: reduce to one slot across the next boundary");
        in.budget = kCompactNeed - 2*kTable8;
        check(ram().meets_budget, "RAM-only: one slot fits its exact floor");
        --in.budget;
        check(!ram().meets_budget, "RAM-only: refuse below the one-slot floor");
        check_eq(ram().floor_bytes, kCompactNeed - 2*kTable8, "RAM-only: report the true minimum");
        in.forced_slots = true;
        in.pinned_slots = 2;
        check(!ram().meets_budget, "RAM-only: refuse an explicit two-slot ring rather than shrinking it");
        check_eq(ram().floor_bytes, kCompactNeed - kTable8, "RAM-only: forced depth defines the floor");

        in.forced_slots = false;
        in.pinned_slots = kBaselineSlots;
        in.budget = 0;
        auto const disk = pos2gpu::plan_host_ram_spill(in);
        auto const memory = ram();
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, 0), memory.resident, "missing scratch: reserve the RAM-only floor");
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, disk.disk_extent), disk.resident, "sufficient scratch: preserve the full spill floor");
        auto const space = disk.disk_extent - 1;
        auto const floor = pos2gpu::minimum_host_ram_for_temp_space(in, space);
        in.budget = floor;
        auto partial = pos2gpu::plan_host_ram_spill(in, space, true);
        check(ram().meets_budget || (partial.meets_budget && partial.disk_extent <= space), "limited scratch: admitted floor fits");
        --in.budget;
        partial = pos2gpu::plan_host_ram_spill(in, space, true);
        check(!ram().meets_budget && (!partial.meets_budget || partial.disk_extent > space), "limited scratch: a smaller grant cannot fit");

        in.forced_slots = true;
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, 2 * kTable8 + kTable4), kCompactNeed - kTable8,
                 "limited scratch: the three meta files leave the entire forced ring in RAM");

        in.tier_compact = false;
        in.tier_minimal = true;
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, UINT64_MAX, false), kCompactNeed,
                 "no writable mapping: Minimal's fixed ring and mapped tables remain in RAM");
        std::vector<pos2gpu::SpillSpaceRequest> const peers{{3, false}, {4, true}, {2, true}};
        check(pos2gpu::share_spill_space(peers, 0) == std::vector<uint64_t>{0, 0, 0},
              "full shared volume: no worker receives scratch");
        check(pos2gpu::share_spill_space(peers, 7) == std::vector<uint64_t>{1, 4, 2},
              "shared scratch: required extents precede optional overlap and never reuse space");
        check(pos2gpu::share_spill_space(peers, 12) == std::vector<uint64_t>{4, 5, 3},
              "shared scratch: keep room for every preferred plan when it fits");
    }
    using pos2gpu::plan_host_ram_spill;

    // ---- tier gating: routability is a property of the TIER, never the
    // budget. Routing a table the tier cannot service is the corruption case.
    {
        auto const p = plan_host_ram_spill(base(0, /*compact=*/false));
        check(!p.tables.any(), "non-compact: nothing routable even at min");
        check_eq(p.spilled_bytes, 0, "non-compact: nothing spilled");
        // Drain slots are still available on any tier.
        check_eq(p.pinned_slots, 1, "non-compact: drain still cut to 1 at min");

        auto const c = plan_host_ram_spill(base(0));
        check(c.tables.h_meta && c.tables.h_t2_xbits,
              "compact: both tables route at min");
    }

    // ---- a budget above the requirement must cost NOTHING ----
    {
        auto const r = plan_host_ram_spill(base(kCompactNeed + (1ull << 30)));
        check(!r.tables.any(), "fits: nothing routed");
        check_eq(r.pinned_slots, kBaselineSlots, "fits: all drain slots kept");
        check_eq(r.resident, kCompactNeed, "fits: peak unchanged");
        check_eq(r.traffic_written, 0, "fits: no disk traffic");
        check(r.meets_budget, "fits: budget met");
    }

    {
        auto const p = plan_host_ram_spill(base(kCompactNeed - 1));
        check(!p.tables.any() && p.pinned_slots == 2, "two RAM slots keep overlap without scratch");
        check_eq(p.resident, kCompactNeed - kTable8, "one slot of resident memory released");
        auto const second = plan_host_ram_spill(base(kCompactNeed - kTable8 - kTable4 - 1));
        check(!second.tables.any() && second.pinned_slots == 1 && second.meets_budget,
              "keep all tables resident when one output slot can overlap publication");
    }

    {
        auto in = base(kCompactNeed - 2 * kTable8, false);
        in.tier_minimal = true;
        auto const resident = plan_host_ram_spill(in);
        in.pinned_slots = 2;
        in.forced_slots = true;
        auto const mapped = plan_host_ram_spill(in);
        check(resident.meets_budget && resident.pinned_slots == 1 && !resident.reclaimable &&
              mapped.meets_budget && mapped.pinned_slots == 2 && mapped.reclaimable == kTable8,
              "minimal: keep a live table resident when automatic overlap would evict it");
    }

    // ---- "min" drives everything to the floor ----
    {
        auto const p = plan_host_ram_spill(base(0));
        check_eq(p.pinned_slots, 1, "min: drain driven to a single slot");
        check_eq(p.resident, p.floor_bytes, "min: peak equals the floor");
        check_eq(p.drain_freed, 2ull * kTable8, "min: two slots' worth freed");
        check_eq(p.floor_bytes,
                 kCompactNeed - kTable8 - kTable4 - 2ull * kTable8,
                 "min: floor is every table plus two slots");
    }

    // ---- an UNREACHABLE budget must not lie ----
    {
        auto const p = plan_host_ram_spill(base(1));   // 1 byte: impossible
        check(!p.meets_budget, "unreachable: reported as not met");
        check(p.tables.any(), "unreachable: still routes everything it can");
        check_eq(p.pinned_slots, 1, "unreachable: still cuts to one slot");
        check_eq(p.resident, p.floor_bytes,
                 "unreachable: peak is the floor, not zero");
    }

    // ---- forced slots outrank the policy, in BOTH directions ----
    {
        auto in = base(0);
        in.pinned_slots = 3;
        in.forced_slots = true;
        auto const p = plan_host_ram_spill(in);
        check_eq(p.pinned_slots, 3, "forced: 3 slots kept even at min");
        check_eq(p.drain_freed, 0, "forced: no drain credit when none given up");

        check_eq(p.resident, p.floor_bytes, "forced slots constrain the reachable floor");
        auto single = base(0);
        single.pinned_slots = 1;
        single.forced_slots = true;
        single.budget = single.host_required - 2 * 8 * single.cap_entries;
        auto const one = plan_host_ram_spill(single);
        check(one.meets_budget && !one.tables.any(), "a forced small ring fits before spill");
        check_eq(one.resident, single.budget, "forced small ring is credited once");

        // The wrap case: a forced count ABOVE the baseline must not turn into a
        // giant credit and report a peak of zero — the arithmetic failing in
        // the one direction that looks like success.
        auto in2 = base(0);
        in2.pinned_slots   = 5;
        in2.baseline_slots = 3;
        in2.forced_slots   = true;
        auto const q = plan_host_ram_spill(in2);
        check_eq(q.drain_freed, 0, "forced above baseline: credit floored at 0");
        check(q.resident > 0, "forced above baseline: peak did not wrap to 0");
    }

    // ---- traffic model: h_meta crosses the temp dir THREE times each way ----
    {
        auto const p = plan_host_ram_spill(base(0));
        check_eq(p.traffic_written, 2ull * kTable8 + 2ull * kTable4,
                 "traffic: writes: two full meta parks, half T3 and all xbits");
        check_eq(p.traffic_read, 2ull * kTable8 + 2ull * kTable4,
                 "traffic: reads: two full meta parks, half T3 and all xbits");
        check_eq(p.spilled_bytes, kTable8 + kTable4,
                 "spilled_bytes counts each table's extent once, not per pass");
    }

    // A Compact metadata buffer saves 64 host bytes but reserves 160 disk
    // bytes for its three roles. A 64-byte share can still stream X-bits.
    {
        auto in = base(352);
        in.host_required = 512;
        in.cap_entries = 8;
        auto const floor = pos2gpu::minimum_host_ram_for_temp_space(in, 64, false);
        auto const small = plan_host_ram_spill(in, 64, false);
        check_eq(floor, in.budget, "constrained Compact grant includes X-bits and a single drain");
        check(small.meets_budget && !small.tables.h_meta && small.tables.h_t2_xbits && small.pinned_slots == 1,
              "worker skips all three metadata extents and streams X-bits");
        check_eq(small.disk_extent, 32, "worker reserves the complete X-bits extent");
        --in.budget;
        check(!plan_host_ram_spill(in, 64, false).meets_budget, "worker refuses one byte below its constrained floor");
        in.budget = 448;
        check(!plan_host_ram_spill(in, 160, false).disk_extent, "worker prefers two RAM slots when every route fits");
        in.tier_compact = false;
        in.tier_minimal = true;
        in.budget = 352;
        auto const mapped = plan_host_ram_spill(in, 32, true);
        check(mapped.meets_budget && !mapped.mmap_h_meta && mapped.mmap_h_t2_xbits,
              "native Minimal can map just X-bits with a small backed extent");
        check(!plan_host_ram_spill(in, 32, false).meets_budget, "native Minimal needs writable mappings for either table");
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(in, 32, false), 384,
                 "native Minimal admission keeps both tables in RAM without writable mappings");
    }

    // The device-order preference can give five X-bits extents to the first
    // Compact metadata buffer, dropping a GPU even though all workers fit.
    {
        auto compact = base(320);
        compact.cap_entries = 8;
        compact.host_required = 512;
        auto minimal = compact;
        minimal.host_required = 544;
        minimal.budget = 352;
        minimal.tier_compact = false;
        minimal.tier_minimal = true;
        auto request = [](auto const& in, uint64_t space) {
            return pos2gpu::SpillSpaceRequest{plan_host_ram_spill(in, space, true).disk_extent, true, in};
        };
        auto const shares = pos2gpu::share_spill_space({request(compact, 160), request(minimal, 160)}, 160);
        check(shares == std::vector<uint64_t>{64, 96}, "mixed workers retain separate quotas for Compact X-bits and both Minimal mappings");
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(compact, shares[0]) +
                 pos2gpu::minimum_host_ram_for_temp_space(minimal, shares[1]), compact.budget + minimal.budget,
                 "both GPUs fit the host budget after ordinary floor redistribution");
        compact.budget = 288;
        minimal.budget = 416;
        auto optional = request(minimal, 160);
        optional.required = false;
        auto const mixed = pos2gpu::share_spill_space({request(compact, 160), optional}, 160);
        check_eq(pos2gpu::minimum_host_ram_for_temp_space(compact, mixed[0]) +
                 pos2gpu::minimum_host_ram_for_temp_space(minimal, mixed[1]), compact.budget + minimal.budget,
                 "a cheaper optional Minimal spill frees host RAM for a required Compact worker");
        compact.budget = 352;
        auto const one = request(compact, 160);
        auto const three = pos2gpu::share_spill_space({one, one, one}, 160, false);
        check(three.size() == 3 && three[0] + three[1] + three[2] <= 160, "Compact workers share the available scratch within its capacity");
        for (auto space : three)
            check(plan_host_ram_spill(compact, space, false).meets_budget, "each Compact worker meets its original grant");
    }

    // ---- disk_extent: what the temp dir must HOLD, not what RAM got back ----
    //
    // These two numbers diverge and the gap is the whole point. h_meta gives
    // back ONE table's worth of host RAM but occupies THREE files, because
    // Compact gives each role its own SpillBuffer. The T3 park holds half a table.
    {
        auto const p = plan_host_ram_spill(base(0));
        check_eq(p.disk_extent, 2ull * kTable8 + 2ull * kTable4,
                 "disk_extent: h_meta occupies 3 files, xbits 1");
        check(p.disk_extent > p.spilled_bytes,
              "disk_extent exceeds spilled_bytes — different questions");
        check_eq(p.disk_extent - p.spilled_bytes, kTable8 + kTable4,
                 "the gap is exactly the two extra h_meta role files");
    }

    // Minimal maps each table ONCE (a mapping is the buffer for every use), so
    // its disk footprint is 1x per table even though the table is the same
    // size. Same extent, different file count, because the ROUTE differs.
    {
        auto in = base(0);
        in.tier_compact = false;
        in.tier_minimal = true;
        auto const p = plan_host_ram_spill(in);
        check(p.mmap_h_meta && p.mmap_h_t2_xbits, "minimal: both mapped");
        check_eq(p.disk_extent, kTable8 + kTable4,
                 "minimal: one file per table, not three");
        check_eq(p.traffic_written, 0, "minimal: mappings make no modelled I/O");
    }

    // A tier that routes nothing needs no temp dir at all — the caller keys the
    // whole free-space check off disk_extent being non-zero, so a stray count
    // here would demand space for a spill that never happens.
    {
        auto in = base(0);
        in.tier_compact = false;
        in.tier_minimal = false;
        auto const p = plan_host_ram_spill(in);
        check_eq(p.disk_extent, 0, "plain/tiny: no tables routed, no disk used");
    }

    // ---- small k must not saturate into nonsense ----
    {
        auto in = base(0);
        in.cap_entries   = 1024;              // tiny tables
        in.host_required = 64ull << 20;       // 64 MiB
        auto const p = plan_host_ram_spill(in);
        check(p.resident <= in.host_required,
              "small k: peak never exceeds the requirement");
        check_eq(p.pinned_slots, 1, "small k: still drives the drain to 1");
    }

    std::printf(failures ? "\n%d FAILURE(S)\n" : "\nall good\n", failures);
    return failures ? 1 : 0;
}
