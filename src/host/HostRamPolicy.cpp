// HostRamPolicy.cpp — see the header for why this is a separate, pure TU.

#include "host/HostRamPolicy.hpp"

#include <algorithm>

namespace pos2gpu {
namespace {

// Per-plot temp-dir passes over a routed table, by direction.
struct Passes { unsigned writes; unsigned reads; };

// How many FILES a routed table occupies. h_meta's three roles each get their
// own SpillBuffer, hence their own TempFile, each fallocate'd to the table's
// full extent — so it needs 3x its extent of free space even though routing it
// gives back only 1x of host RAM. See HostRamSpillPlan::disk_extent.
constexpr unsigned kMetaFiles  = 3;
constexpr unsigned kXbitsFiles = 1;

// h_meta is routed as THREE independent roles in Compact — the T1 meta park,
// the T2 meta park, and the T3 pairing accumulator — each of which is written
// once and read back once. So the table's cap-sized extent crosses the temp dir
// three times in each direction per plot, not once. Getting this wrong
// understates drive endurance, which is the number that decides whether this
// feature is safe to leave on for months.
constexpr Passes kMetaPasses  {3, 3};

// h_t2_xbits is appended during T2 match and read back once before the T2 sort
// gather. Compact's gather is single-shot, so there is no re-read.
constexpr Passes kXbitsPasses {1, 1};

// Slots given up, floored at zero. A kept count ABOVE the baseline would wrap
// on the cast to uint64_t, saturate the `est` subtraction, and report a
// modelled peak of ZERO for a plan that frees nothing — the budget arithmetic
// failing in the one direction that looks like success.
constexpr uint64_t slots_freed(int baseline, int kept)
{
    return baseline > kept ? uint64_t(baseline - kept) : uint64_t(0);
}

}  // namespace

HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, bool allow_disk)
{
    HostRamSpillPlan out;

    uint64_t const table8 = uint64_t(8) * in.cap_entries;  // h_meta
    uint64_t const table4 = uint64_t(4) * in.cap_entries;  // h_t2_xbits
    uint64_t const B      = in.budget;                     // 0 == "min"

    uint64_t already_freed = slots_freed(in.baseline_slots, in.pinned_slots) * table8;
    uint64_t est = in.host_required - std::min(in.host_required, already_freed);
    uint64_t routable_total = 0;

    // Route LARGEST-FIRST (the 8-B table before the 4-B one) and stop as soon
    // as the budget is met, so a run only pays for the I/O it actually needs.
    // "min" (B == 0) never stops.
    //
    // `passes` is per-table temp-dir traffic, accumulated only for the tables
    // this plan actually routes — a table left pinned costs no disk I/O.
    // `mmap_class` tables leave the UNSWAPPABLE class (the kernel writes those
    // pages back and evicts them under pressure) but stay resident while there
    // is no pressure, so they are counted in `reclaimable` and carry NO
    // modelled temp-dir traffic — the writeback schedule is the kernel's, and a
    // fixed per-plot figure would be a guess dressed as a measurement.
    auto consider = [&](uint64_t table, bool available, bool& bit,
                        Passes passes, unsigned files,
                        bool mmap_class = false) {
        if (!allow_disk || !available) return;
        routable_total += table;
        if (B == 0 || est > B) {
            bit = true;
            est -= std::min(table, est);
            out.spilled_bytes  += table;
            if (mmap_class) {
                out.reclaimable += table;
                // A mapping is backed by a file too, and map() fallocates it
                // before mapping (an unbacked mapped page raises SIGBUS on
                // write, not ENOSPC). So it consumes temp-dir space exactly
                // like an engine-routed table, even though it makes no
                // modelled traffic.
                out.disk_extent += uint64_t(files) * table;
            } else {
                out.traffic_written += uint64_t(passes.writes) * table;
                out.traffic_read    += uint64_t(passes.reads)  * table;
                out.disk_extent     += uint64_t(files) * table;
            }
        }
    };

    // Compact routes through the engine; Minimal takes the same tables as
    // mappings. They are mutually exclusive by construction — a tier is one or
    // the other — so the largest-first walk sees each table exactly once.
    //
    // The file counts differ by ROUTE, not by table. Compact's engine gives
    // h_meta one SpillBuffer per role — three files. Minimal maps it once, as
    // a single TempFile spanning the whole cap, because a mapping IS the
    // buffer for all of its uses. Same table, same extent, different footprint
    // on disk.
    consider(table8, in.tier_compact, out.tables.h_meta,
             kMetaPasses,  kMetaFiles);
    consider(table4, in.tier_compact, out.tables.h_t2_xbits,
             kXbitsPasses, kXbitsFiles);
    consider(table8, in.tier_minimal, out.mmap_h_meta,
             Passes{0, 0}, /*files=*/1, /*mmap_class=*/true);
    consider(table4, in.tier_minimal, out.mmap_h_t2_xbits,
             Passes{0, 0}, /*files=*/1, /*mmap_class=*/true);

    // Routing cold tables first preserves overlap between producing and writing
    // successive rows. A RAM-only plan skips those routes and reduces the ring.
    out.pinned_slots = in.pinned_slots;
    if (!in.forced_slots) {
        while ((B == 0 || est > B) && out.pinned_slots > 1) {
            --out.pinned_slots;
            est -= std::min<uint64_t>(table8, est);
        }
    }
    out.drain_freed =
        slots_freed(in.baseline_slots, out.pinned_slots) * table8;

    // The floor includes permitted table routes and respects a fixed drain count.
    uint64_t const reachable =
        routable_total + slots_freed(in.baseline_slots, in.forced_slots ? in.pinned_slots : 1) * table8;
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
        return plan.meets_budget && plan.disk_extent <= temp_space && (can_map || !plan.reclaimable);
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
