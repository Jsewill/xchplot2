#include "host/HostRamPolicy.hpp"
#include "host/PoolSizing.hpp"

#include <algorithm>

namespace pos2gpu {
namespace {

// Full-table transfers per plot in GpuPipeline.cpp. Count both sides
// of a parked column. host_spill_policy_test checks the model against
// these access patterns. The capacities include the overflow allowance.
//
// Tiny and Pinned park each metadata column and the X-bits twice, first
// after matching and again after sorting. They read each column for the
// sort, then as the left section and right bucket in the next match.
// Compact and Minimal load X-bits once for the gather and keep the
// sorted column on the device. T3 is parked and read once (just the
// first pass in Compact).
struct Passes { int writes; int reads; };

// Drain slots given up, floored at zero.
//
// `baseline_slots < pinned_slots` cannot happen through BatchPlotter —
// the drain slot option selects automatic depth or a count in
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
constexpr Passes kXbitsPassesFlat  {1, 1};
constexpr Passes kT3Passes         {1, 1};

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

uint64_t host_bytes_with_drain_slots(uint64_t baseline_bytes, uint64_t cap_entries,
                                   int baseline_slots, int pinned_slots)
{
    auto const credit = slots_freed(baseline_slots, pinned_slots) * cap_entries * sizeof(uint64_t);
    return baseline_bytes - std::min<uint64_t>(baseline_bytes, credit);
}

HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, bool allow_disk)
{
    return plan_host_ram_spill(in, allow_disk ? UINT64_MAX : 0, true);
}

HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, uint64_t temp_space, bool can_map)
{
    if (in.resident_tables) temp_space = 0;
    using Tables = StreamingPinnedScratch::SpillPlan;
    struct Route { bool Tables::* table; uint64_t bytes; Passes passes; bool mapped = false; };
    auto const full = in.cap_entries * sizeof(uint64_t), half = full / 2;
    bool const compact = in.tier_streams && !in.tier_tiled_gather && !in.tier_tiny;
    auto const xbits = in.tier_tiny ? kXbitsPassesTiny : kXbitsPassesFlat;
    std::array const routes{
        Route{&Tables::h_t1_meta, in.tier_tiny ? full : 0, kT1MetaPasses},
        Route{&Tables::h_t3, !in.tier_streams || in.shared_t3 || in.reuse_fragment_storage ? 0 :
            compact ? compact_t3_park_entries(in.cap_entries) * sizeof(uint64_t) : full, kT3Passes},
        Route{&Tables::h_t2_meta, in.tier_tiny ? full : 0, kT2MetaPasses},
        Route{&Tables::h_frags, in.tier_streams && !in.tier_tiny && !compact && can_map &&
                                 !in.reuse_fragment_storage ? full : 0, {0, 0}, true},
        Route{&Tables::h_t2_xbits, in.tier_streams && !in.reuse_fragment_storage ? half : 0, xbits}
    };
    // A single writer can borrow the retired T1 table. Charge this as an
    // alternative to spilling, so the normal writer wins when both fit.
    bool const share = in.shared_t3 || (in.resident_tables && in.tier_streams);
    return choose_gpu_drain_layout<HostRamSpillInputs, HostRamSpillPlan>(in, temp_space, routes.size() + share,
        [&](unsigned mask, uint64_t space, HostRamSpillPlan& plan) {
            for (size_t i = 0; i < routes.size(); ++i) {
                if (!(mask & (1u << i))) continue;
                auto const& r = routes[i];
                if (!r.bytes || r.bytes > space) return false;
                space -= r.bytes;
                plan.tables.*r.table = true;
                plan.spilled_bytes += r.bytes;
                plan.traffic_written += r.passes.writes * r.bytes;
                plan.traffic_read += r.passes.reads * r.bytes;
                if (r.mapped) plan.reclaimable += r.bytes;
            }
            plan.released_bytes = plan.spilled_bytes;
            if (in.shared_t3) {
                // Spilling just one metadata table would require a dedicated
                // workspace of the same size, with extra I/O and no RAM gain.
                if (plan.tables.h_t1_meta != plan.tables.h_t2_meta) return false;
                if (plan.tables.h_t1_meta) plan.released_bytes -= full;
            }
            if (mask & (1u << routes.size())) {
                if (plan.pinned_slots != 1 || plan.tables.h_t1_meta) return false;
                plan.share_writer_slot = true;
                plan.released_bytes += full + in.writer_window_bytes;
            }
            return true;
        });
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
