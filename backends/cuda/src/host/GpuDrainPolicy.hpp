#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>

namespace pos2gpu {

// The writer owns a slot until publication finishes. Replay the observed service
// times in order so an occasional slow publication and a persistently slow writer
// have different effects on the value of an additional slot.
struct GpuDrainTiming {
    struct Sample { double generate = 0, publish = 0, before_slot = 0; };
    static constexpr size_t capacity = 8;
    std::array<Sample, capacity> samples{};
    size_t count = 0, next = 0;
    double scratch_bytes_per_second = 0;
    double scratch_wait_fraction = 1;

    void add(double generate, double publish, double before_slot = 0)
    {
        if (!(generate > 0 && publish > 0)) return;
        samples[next] = {generate, publish, std::clamp(before_slot, 0.0, generate)};
        next = (next + 1) % capacity;
        count = std::min(count + 1, capacity);
    }

    double seconds_per_member(int slots, double scratch_seconds, size_t pending) const
    {
        if (!count || slots < 1) return 0;
        std::array<double, capacity> published{};
        size_t const rows = std::min(count, pending);
        size_t const first = (next + capacity - rows) % capacity;
        double generated = 0, written = 0;
        for (size_t i = 0; i < rows; ++i) {
            auto const& sample = samples[(first + i) % capacity];
            double const available = i < size_t(slots) ? 0 : published[i - slots];
            // Only the tail of generation needs the output slot. Even
            // the smallest ring can hide the previous publication.
            generated = std::max(generated, available - sample.before_slot) + sample.generate + scratch_seconds;
            written = std::max(generated, written) + sample.publish;
            published[i] = written;
        }
        return rows ? written / double(rows) : 0;
    }
};

template<class Plan>
double estimated_spill_traffic(Plan const& plan)
{
    // File-backed pages have unknown writeback traffic. Charge a round trip for
    // comparing plans while keeping them out of the reported DMA totals.
    return double(plan.traffic_written) + double(plan.traffic_read) + 2.0 * double(plan.reclaimable);
}

template<class Plan>
double estimated_drain_time(GpuDrainTiming const& timing, Plan const& plan, size_t pending)
{
    double const streamed = double(plan.traffic_written) + double(plan.traffic_read);
    double const seconds = (streamed * timing.scratch_wait_fraction + 2.0 * double(plan.reclaimable)) /
                           timing.scratch_bytes_per_second;
    return timing.seconds_per_member(plan.pinned_slots, seconds, pending);
}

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
