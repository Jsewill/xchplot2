// HostRamPolicy.cpp — see the header for why this is a separate, pure TU.

#include "host/HostRamPolicy.hpp"
#include "host/PoolSizing.hpp"

#include <algorithm>

namespace pos2gpu {
namespace {

// Slots given up, floored at zero. A kept count ABOVE the baseline would wrap
// on the cast to uint64_t, saturate the `est` subtraction, and report a
// modelled peak of ZERO for a plan that frees nothing — the budget arithmetic
// failing in the one direction that looks like success.
constexpr uint64_t slots_freed(int baseline, int kept)
{
    return baseline > kept ? uint64_t(baseline - kept) : uint64_t(0);
}

// Smallest additional extent that lowers the resident floor of this worker.
// A larger quota can fit the same table set or another full table quantum.
uint64_t next_spill_extent(HostRamSpillInputs const& host, uint64_t current, uint64_t limit, bool can_map)
{
    auto const floor = minimum_host_ram_for_temp_space(host, current, can_map);
    if (minimum_host_ram_for_temp_space(host, limit, can_map) >= floor) return 0;
    auto low = current + 1;
    while (low < limit) {
        auto const mid = low + (limit - low) / 2;
        if (minimum_host_ram_for_temp_space(host, mid, can_map) < floor) limit = mid;
        else low = mid + 1;
    }
    return low - current;
}

}  // namespace

HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, bool allow_disk)
{
    return plan_host_ram_spill(in, allow_disk ? UINT64_MAX : 0, true);
}

HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, uint64_t temp_space, bool can_map)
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
    // The reserved extents determine temp-dir traffic, accumulated only for the tables
    // this plan actually routes — a table left pinned costs no disk I/O.
    // `mmap_class` tables leave the UNSWAPPABLE class (the kernel writes those
    // pages back and evicts them under pressure) but stay resident while there
    // is no pressure, so they are counted in `reclaimable` and carry NO
    // modelled temp-dir traffic — the writeback schedule is the kernel's, and a
    // fixed per-plot figure would be a guess dressed as a measurement.
    auto consider = [&](uint64_t table, bool available, bool& bit,
                        uint64_t extents,
                        bool mmap_class = false) {
        if (!available || !temp_space || (mmap_class && !can_map) || extents > temp_space) return;
        temp_space -= extents;
        routable_total += table;
        if (B == 0 || est > B) {
            bit = true;
            est -= std::min(table, est);
            out.spilled_bytes  += table;
            out.disk_extent += extents;
            if (mmap_class) {
                out.reclaimable += table;
            } else {
                out.traffic_written += extents;
                out.traffic_read += extents;
            }
        }
    };

    // Compact routes through the engine; Minimal takes the same tables as
    // mappings. They are mutually exclusive by construction — a tier is one or
    // the other — so the largest-first walk sees each table exactly once.
    //
    // Budget the two full meta parks and the first T3 pass. Each file
    // is reserved at construction and read and written once per role.
    auto const compact_meta_extents = 2 * table8 + compact_t3_park_entries(in.cap_entries) * sizeof(uint64_t);
    consider(table8, in.tier_compact, out.tables.h_meta, compact_meta_extents);
    consider(table4, in.tier_compact, out.tables.h_t2_xbits, table4);
    consider(table8, in.tier_minimal, out.mmap_h_meta, table8, /*mmap_class=*/true);
    consider(table4, in.tier_minimal, out.mmap_h_t2_xbits, table4, /*mmap_class=*/true);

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
    return plan_host_ram_spill(in, temp_space, can_map).resident;
}

std::vector<uint64_t> share_spill_space(std::vector<SpillSpaceRequest> const& requests, uint64_t available, bool can_map)
{
    if (requests.empty()) return {};
    auto distribute = [&](std::vector<uint64_t>& limits, uint64_t remaining) {
        for (bool required : {true, false}) {
            for (size_t i = 0; i < requests.size(); ++i) {
                if (requests[i].required != required || limits[i] >= requests[i].bytes) continue;
                auto const extra = std::min(requests[i].bytes - limits[i], remaining);
                limits[i] += extra;
                remaining -= extra;
            }
        }
        // Spare capacity remains available to workers whose live host grant changes.
        auto const extra = remaining / limits.size();
        for (auto& limit : limits) limit += extra;
    };
    std::vector<uint64_t> preferred(requests.size());
    distribute(preferred, available);
    if (requests.size() == 1 || std::none_of(requests.begin(), requests.end(),
        [](auto const& request) { return request.required; })) return preferred;
    uint64_t host_budget = 0;
    for (auto const& request : requests)
        host_budget += std::min(request.host.budget, UINT64_MAX - host_budget);
    auto fits = [&](std::vector<uint64_t> const& quotas) {
        auto host_left = host_budget;
        for (size_t i = 0; i < requests.size(); ++i) {
            auto const floor = minimum_host_ram_for_temp_space(requests[i].host, quotas[i], can_map);
            if (floor > host_left) return false;
            host_left -= floor;
        }
        return true;
    };
    if (fits(preferred)) return preferred;

    // The first worker's preferred extents can cost a later GPU its slot.
    // All workers build the same k. Find the smallest additional extent that
    // releases another host table quantum. On a tie, prefer required spill
    // and then the original device order.
    // Reassign quotas only if all the original workers can then be placed.
    std::vector<uint64_t> limits(requests.size());
    while (available) {
        auto selected = requests.size();
        uint64_t smallest = UINT64_MAX;
        for (size_t i = 0; i < requests.size(); ++i) {
            // A worker can receive a tighter host grant at the next placement.
            // Its cheapest additional table can release RAM for a peer.
            auto const& request = requests[i];
            auto const extra = next_spill_extent(request.host, limits[i], limits[i] + available, can_map);
            if (!extra) continue;
            if (selected == requests.size() || extra < smallest ||
                (extra == smallest && request.required && !requests[selected].required)) {
                smallest = extra;
                selected = i;
            }
        }
        if (selected == requests.size()) break;
        limits[selected] += smallest;
        available -= smallest;
        if (fits(limits)) {
            distribute(limits, available);
            return limits;
        }
    }
    return preferred;
}

} // namespace pos2gpu
