#include "host/HostRamPolicy.hpp"
#include "host/PoolSizing.hpp"

#include <algorithm>

namespace pos2gpu {
namespace {

// Full-table passes each spilled table makes over the temp dir in ONE plot,
// counted from the call sites in GpuPipeline.cpp. "Write once, read once" is
// wrong for everything except h_t3: the T1 and T2 sorts read the table as
// their partition source and then write the SORTED result back over it, which
// is two extra passes nobody was counting.
//
// h_t1_meta (Tiny only)                                        2 W + 3 R = 5
//   W  T1 match, append per sub-section pass
//   R  T1 sort, streaming-partition source tiles
//   W  T1 sort, per-bucket sorted result, in place
//   R  T2 match, L section (each section loaded once, cached)
//   R  T2 match, R bucket (each bucket visited exactly once)
//
// h_t2_meta (Tiny only)                                        2 W + 3 R = 5
//   Same five, one table later: T2 match / T2 sort / T3 match.
//
// h_t2_xbits, single-shot gather (Compact)                     1 W + 1 R = 2
// h_t2_xbits, tiled gather (Minimal)                           2 W + 2 R = 4
// h_t2_xbits (Tiny)                                            2 W + 3 R = 5
//   Compact releases it to the device before the per-bucket sort writes
//   anything back, so it really is write-once-read-once. Minimal adds the
//   tiled gather's rehydrate and sorted-tile write. Tiny keeps it live across
//   T3 match, whose L and R slices are the third read.
//
// h_t3 (Compact, Minimal, Tiny)                                1 W + 1 R = 2
//   Compact parks only its first pass. Minimal/Tiny park the whole table.
//
// These are the ONLY numbers here that can go stale silently, because they
// mirror control flow in another translation unit rather than deriving from
// it. host_spill_policy_test pins them; the SpillEngine's measured counters
// are the cross-check that says whether they are still true — and that check
// has already earned its keep. The first version of this table over-counted
// h_t2_xbits by a write in every tier and by a read in Tiny, purely from
// reading the call sites; the measured line disagreed within hours. Against
// the measured k=28 figures (--max-host-ram min) the corrected table is:
//
//   compact   formerly  6.09 GiB   measured  6.00 GiB with both T3 passes parked
//   minimal   modelled  8.13 GiB   measured  8.00 GiB
//   tiny      modelled 29.45 GiB   measured 29.00 GiB
//
// The residual is cap-versus-actual-count slack (cap is ~1.5% above 2^k), and
// it errs high, which is the safe direction for someone sizing a drive.
struct Passes { int writes; int reads; };

// Drain slots given up, floored at zero.
//
// `baseline_slots < pinned_slots` cannot happen through BatchPlotter —
// drain_slots_env() returns either 0 or a count already clamped to
// [1, kNumPinnedBuffers]. But this is a pure function with a public header and
// its own test binary, and the whole point of pulling it out of BatchPlotter
// was that a caller can now reach it without owning a GPU. An inverted pair
// would wrap on the cast to uint64_t, saturate the `est` subtraction, and
// report a modelled peak of ZERO for a plan that frees nothing — the budget
// arithmetic failing in the one direction that looks like success.
constexpr uint64_t slots_freed(int baseline, int kept)
{
    return baseline > kept ? uint64_t(baseline - kept) : uint64_t(0);
}

constexpr Passes kT1MetaPasses     {2, 3};
constexpr Passes kT2MetaPasses     {2, 3};
constexpr Passes kXbitsPassesTiny  {2, 3};
constexpr Passes kXbitsPassesTiled {2, 2};
constexpr Passes kXbitsPassesFlat  {1, 1};
constexpr Passes kT3Passes         {1, 1};

}  // namespace

uint64_t host_bytes_with_drain_slots(uint64_t baseline_bytes, uint64_t cap_entries,
                                   int baseline_slots, int pinned_slots)
{
    auto const credit = slots_freed(baseline_slots, pinned_slots) * cap_entries * sizeof(uint64_t);
    return baseline_bytes - std::min<uint64_t>(baseline_bytes, credit);
}

HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, bool allow_disk)
{
    HostRamSpillPlan out;

    uint64_t const table8 = uint64_t(8) * in.cap_entries;  // an 8-B/entry table
    uint64_t const table4 = uint64_t(4) * in.cap_entries;  // a 4-B/entry table
    uint64_t const B      = in.budget;                     // 0 == "min"

    uint64_t est = host_bytes_with_drain_slots(in.host_required, in.cap_entries,
                                              in.baseline_slots, in.pinned_slots);
    uint64_t routable_total = 0;

    // Route LARGEST-FIRST (every 8-B table before the 4-B one) and stop as
    // soon as the budget is met, so a run only pays for the I/O it needs.
    // "min" (B == 0) never stops.
    // `passes` is per-table temp-dir traffic, accumulated only for the tables
    // this plan actually routes — a table left pinned costs no disk I/O. The
    // mmap class is excluded (h_frags passes {0,0}): the kernel writes those
    // pages back on its own schedule, so a fixed per-plot figure would be a
    // guess dressed as a measurement.
    auto consider = [&](uint64_t table, bool available, bool& bit,
                        Passes passes, bool mmap_class = false) {
        if (!allow_disk || !available) return;
        routable_total += table;
        if (B == 0 || est > B) {
            bit = true;
            est -= std::min(table, est);
            out.spilled_bytes += table;
            if (mmap_class) out.reclaimable += table;
            out.traffic_written += uint64_t(passes.writes) * table;
            out.traffic_read    += uint64_t(passes.reads)  * table;
        }
    };

    Passes const xbits_passes =
        in.tier_tiny          ? kXbitsPassesTiny
      : in.tier_tiled_gather  ? kXbitsPassesTiled
                              : kXbitsPassesFlat;

    // Which tables are routable per tier, and why the rest are not, is
    // documented at the call site in BatchPlotter::run().
    consider(table8, in.tier_tiny,                        out.tables.h_t1_meta,
             kT1MetaPasses);
    bool const compact = in.tier_streams && !in.tier_tiled_gather && !in.tier_tiny;
    uint64_t const t3_bytes = compact ? compact_t3_park_entries(in.cap_entries) * sizeof(uint64_t) : table8;
    consider(t3_bytes, in.tier_streams,                   out.tables.h_t3,
             kT3Passes);
    consider(table8, in.tier_tiny,                        out.tables.h_t2_meta,
             kT2MetaPasses);
    consider(table8, in.tier_streams && !in.tier_tiny && !compact, out.tables.h_frags,
             Passes{0, 0}, /*mmap_class=*/true);
    consider(table4, in.tier_streams,                     out.tables.h_t2_xbits,
             xbits_passes);

    // Routing cold tables first preserves overlap between producing and writing
    // successive rows. A RAM-only plan skips those routes and reduces the ring.
    // At k=28 Compact, n=3 measured 1.29x baseline with full spill and 2.91x with one slot.
    out.pinned_slots = in.pinned_slots;
    if (!in.forced_slots) {
        while ((B == 0 || est > B) && out.pinned_slots > 1) {
            --out.pinned_slots;
            est -= std::min<uint64_t>(table8, est);
        }
    }
    out.drain_freed =
        slots_freed(in.baseline_slots, out.pinned_slots) * table8;

    // The floor spills every routable table and honors a forced drain count.
    int const minimum_slots = in.forced_slots ? in.pinned_slots : 1;
    uint64_t const reachable =
        routable_total + slots_freed(in.baseline_slots, minimum_slots) * table8;
    out.floor_bytes =
        in.host_required - std::min(reachable, in.host_required);

    out.resident     = est;
    out.meets_budget = !(B != 0 && est > B);
    return out;
}

uint64_t minimum_host_ram_for_temp_space(HostRamSpillInputs in, uint64_t temp_space, bool can_map)
{
    in.budget = 0;
    auto const memory = plan_host_ram_spill(in, /*allow_disk=*/false);
    if (!temp_space) return memory.resident;
    auto const full = plan_host_ram_spill(in);
    auto fits = [&](HostRamSpillPlan const& plan) {
        return plan.meets_budget && plan.spilled_bytes <= temp_space && (can_map || !plan.reclaimable);
    };
    if (fits(full)) return full.resident;

    // A larger grant routes the same table prefix or a shorter one. A directory
    // too small for every table can still support a grant below the RAM-only floor.
    auto low = full.resident, high = memory.resident;
    while (low < high) {
        in.budget = low + (high - low) / 2;
        auto const plan = plan_host_ram_spill(in);
        if (fits(plan)) high = in.budget;
        else low = in.budget + 1;
    }
    return low;
}

std::vector<uint64_t> share_spill_space(std::vector<SpillSpaceRequest> const& requests, uint64_t available)
{
    std::vector<uint64_t> limits(requests.size());
    if (limits.empty()) return limits;
    for (bool required : {true, false}) {
        for (size_t i = 0; i < requests.size(); ++i) {
            if (requests[i].required != required) continue;
            limits[i] = std::min(requests[i].bytes, available);
            available -= limits[i];
        }
    }
    // Spare capacity remains available to workers whose live host grant changes.
    auto const extra = available / limits.size();
    for (auto& limit : limits) limit += extra;
    return limits;
}

} // namespace pos2gpu
