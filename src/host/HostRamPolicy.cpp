// HostRamPolicy.cpp — see the header for why this is a separate, pure TU.

#include "host/HostRamPolicy.hpp"
#include "host/PoolSizing.hpp"

#include <algorithm>

namespace pos2gpu {
namespace {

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
    auto const full = in.cap_entries * sizeof(uint64_t), half = full / 2;
    // Compact uses two metadata files and parks the first T3 pass. Minimal
    // can map the same two host allocations, with one extent per allocation.
    auto const meta_extents = 2 * full + compact_t3_park_entries(in.cap_entries) * sizeof(uint64_t);
    return choose_gpu_drain_layout<HostRamSpillInputs, HostRamSpillPlan>(in, temp_space, 2,
        [&](unsigned mask, uint64_t space, HostRamSpillPlan& plan) {
            if (!mask) return true;
            if (!in.tier_compact && !(in.tier_minimal && can_map)) return false;
            bool const meta = mask & 1, xbits = mask & 2;
            plan.spilled_bytes = (meta ? full : 0) + (xbits ? half : 0);
            if (in.tier_compact) {
                plan.tables.h_meta = meta;
                plan.tables.h_t2_xbits = xbits;
                plan.disk_extent = (meta ? meta_extents : 0) + (xbits ? half : 0);
                plan.traffic_written = plan.traffic_read = plan.disk_extent;
            } else {
                plan.mmap_h_meta = meta;
                plan.mmap_h_t2_xbits = xbits;
                plan.reclaimable = plan.disk_extent = plan.spilled_bytes;
            }
            return plan.disk_extent <= space;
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
