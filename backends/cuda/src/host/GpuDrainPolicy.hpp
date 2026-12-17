#pragma once

#include "host/GpuDrainTiming.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>

namespace pos2gpu {

// Each backend supplies only the tables it can actually route. Try every legal
// subset (at most five tables) at every admitted depth (at most three slots).
// Scratch extents can differ from the amount of host RAM a table releases.
template<class Inputs, class Plan, class Routes>
Plan choose_gpu_drain_layout(Inputs const& in, uint64_t temp_space, unsigned tables, Routes routes)
{
    auto const slot_bytes = in.cap_entries * sizeof(uint64_t);
    auto const fewest = in.forced_slots ? in.pinned_slots : std::min(in.pinned_slots, 1);
    int const most = in.forced_slots ? in.pinned_slots :
        int(std::min<size_t>(in.pinned_slots, std::max<size_t>(1, in.pending)));
    uint64_t floor = in.host_required;
    Plan best{};
    // Keep the lowest reachable peak when a grant cannot be met. Among plans
    // that fit, prefer measured completion time. Until there are measurements
    // avoid spilling working tables just to get another output slot.
    using Score = std::tuple<uint64_t, bool, double, double, uint64_t, int, uint64_t>;
    Score best_score{UINT64_MAX, true, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::infinity(), UINT64_MAX, 0, UINT64_MAX};
    for (unsigned mask = 0; mask < (1u << tables); ++mask) {
        Plan routed{};
        if (!routes(mask, temp_space, routed)) continue;
        double const traffic = estimated_spill_traffic(routed);
        for (int slots = fewest; slots <= most; ++slots) {
            auto plan = routed;
            plan.pinned_slots = slots;
            plan.drain_freed = uint64_t(std::max(0, in.baseline_slots - slots)) * slot_bytes;
            auto const base = in.host_required - std::min(in.host_required, plan.drain_freed);
            plan.resident = base - std::min(base, plan.spilled_bytes);
            if (in.can_share_metadata && slots == 1 && !plan.spilled_bytes) {
                auto const shared = plan.resident - std::min(plan.resident, slot_bytes);
                floor = std::min(floor, shared);
                if (!in.budget || in.budget < plan.resident) {
                    plan.share_writer_slot = true;
                    plan.resident = shared;
                }
            }
            floor = std::min(floor, plan.resident);
            plan.meets_budget = !in.budget || plan.resident <= in.budget;
            uint64_t const excess = !in.budget ? plan.resident :
                plan.resident - std::min(plan.resident, in.budget);
            bool const measured = in.timing && in.timing->count >= 2 && in.timing->scratch_bytes_per_second > 0;
            double const seconds = measured ? estimated_drain_time(*in.timing, plan, in.pending) : 0;
            // For --max-host-ram min, walk all the way to the minimum depth
            // even in synthetic or very small shapes whose peak saturates at 0.
            // An extra output slot can evict mapped working pages. Until we
            // have timings, only favor overlap that fits alongside those pages.
            auto const available_for_mapping = in.budget - std::min(in.budget, plan.resident);
            auto const paging = in.budget && !measured ?
                plan.reclaimable - std::min(plan.reclaimable, available_for_mapping) : 0;
            bool const evicts_pages = paging != 0;
            Score const score{excess, evicts_pages, in.budget ? seconds : 0,
                in.budget ? traffic : -double(plan.spilled_bytes), paging, in.budget ? -slots : slots,
                plan.spilled_bytes};
            if (score < best_score) { best_score = score; best = plan; }
        }
    }
    best.floor_bytes = floor;
    return best;
}

} // namespace pos2gpu
