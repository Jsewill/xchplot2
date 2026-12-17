#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// Compression releases the input slot. Publication still occupies the
// writer, so replay both events when sizing the output ring.
struct GpuDrainTiming {
    struct Sample {
        double generate = 0, publish = 0, before_slot = 0, before_shared_slot = 0, hold = 0;
    };
    static constexpr size_t capacity = 8;
    std::array<Sample, capacity> samples{};
    size_t count = 0, next = 0;
    double scratch_bytes_per_second = 0;
    double scratch_wait_fraction = 1;

    void add(double generate, double publish, double before_slot = 0, double before_shared_slot = 0, double hold = -1)
    {
        if (!(generate > 0 && publish > 0)) return;
        samples[next] = {generate, publish, std::clamp(before_slot, 0.0, generate),
                         std::clamp(before_shared_slot, 0.0, generate), hold < 0 ? publish : std::min(hold, publish)};
        next = (next + 1) % capacity;
        count = std::min(count + 1, capacity);
    }

    double seconds_per_member(int slots, double scratch_seconds, size_t pending, bool shared_slot = false) const
    {
        if (!count || slots < 1) return 0;
        std::array<double, capacity> released{};
        size_t const rows = std::min(count, pending);
        size_t const first = (next + capacity - rows) % capacity;
        double generated = 0, written = 0;
        for (size_t i = 0; i < rows; ++i) {
            auto const& sample = samples[(first + i) % capacity];
            double const available = i < size_t(slots) ? 0 : released[i - slots];
            // A T1 table shared with the writer can hide only Xs. An
            // independent slot can hide almost all of matching as well.
            auto const lead = shared_slot ? sample.before_shared_slot : sample.before_slot;
            generated = std::max(generated, available - lead) + sample.generate + scratch_seconds;
            auto const writer_start = std::max(generated, written);
            released[i] = writer_start + sample.hold;
            written = writer_start + sample.publish;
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
    return timing.seconds_per_member(plan.pinned_slots, seconds, pending, plan.share_writer_slot);
}

} // namespace pos2gpu
