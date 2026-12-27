#pragma once

#include "host/HostRamPolicy.hpp"

#include <exception>
#include <mutex>
#include <optional>
#include <string>

namespace pos2gpu {

// One worker, one batch shape. Samples only belong to successfully published
// rows with the same destination and encoding. The producer can change layout
// at a drained boundary, before claiming the next row from the shared queue.
struct GpuDrainTrial {
    size_t local_index = 0;
    std::optional<GpuDrainTiming> next_layout, previous_sample;
    bool resumed = false, work_started = false;
    int tier = -1;

    // Setup can be retried only until a producer starts. A synchronous
    // replay inherits the same next unclaimed row as a replacement ring.
    size_t& begin_work()
    {
        work_started = true;
        return local_index;
    }

    // Called with the producer and writer stopped, before allocating another ring.
    void start_next_layout()
    {
        previous_sample = std::move(next_layout);
        next_layout.reset();
        grant.reset();
        timing = {};
        since_review = 0;
        destination.clear();
        resumed = true;
        work_started = false;
    }

    // A grant may no longer fit by the time both queues have drained. Try
    // a clean layout once, before the new producer has claimed any rows.
    template<class Start, class Stop>
    void readmit(Start start, Stop stop)
    {
        start_next_layout();
        try {
            start();
        } catch (std::exception const& error) {
            if (work_started || stop(error)) throw;
            start_next_layout();
            start();
        }
    }

    GpuDrainTiming const* sample_for(std::string const& directory, bool raw, int selected_tier) const
    {
        if (previous_sample && selected_tier == tier && directory == sample_destination && raw == sample_raw)
            return &*previous_sample;
        return nullptr;
    }

    void track(HostRamSpillInputs input, HostRamSpillPlan plan, int selected_tier)
    {
        if (!input.budget || input.forced_slots || input.pending <= GpuDrainTiming::capacity ||
            (!plan.spilled_bytes && plan.pinned_slots == input.baseline_slots)) return;
        input.timing = nullptr; // Stored grants own no pointers into an earlier allocation.
        grant = input;
        current = plan;
        tier = selected_tier;
    }
    bool tracking() const { return grant.has_value() && !next_layout; }

    void observe(std::string const& out_dir, bool raw, double generate, double publish,
                 uint64_t bytes, double busy, double stalled, uint64_t published_bytes,
                 double before_slot = 0, double before_shared_slot = 0, double hold = -1)
    {
        std::lock_guard lock(mutex);
        if (out_dir != destination || raw != raw_output) {
            timing = {};
            since_review = 0;
            destination = out_dir;
            raw_output = raw;
        }
        if (!(generate > stalled && publish > 0)) return;
        io[timing.next] = {bytes, published_bytes, busy, std::min(busy, stalled)};
        // The first scratch operation follows the T1 slot request.
        timing.add(generate - stalled, publish, before_slot - stalled, before_shared_slot, hold);
        ++since_review;
    }

    bool begin_review(std::string const& out_dir, bool raw)
    {
        std::lock_guard lock(mutex);
        if (timing.count < timing.capacity || since_review < timing.capacity ||
            destination != out_dir || raw != raw_output) return false;
        since_review = 0;
        return true;
    }

    bool reconsider(std::string const& out_dir, bool raw, size_t pending, uint64_t scratch_space,
                    bool can_map, bool shared_volume, double setup_seconds)
    {
        std::lock_guard lock(mutex);
        if (!grant || !pending || timing.count < timing.capacity || destination != out_dir || raw != raw_output)
            return false;
        auto sample = timing;
        // The durable writer includes compression, so its measured rate is a
        // conservative initial estimate only when scratch is on that volume.
        double scratch_bytes = 0, busy_seconds = 0, wait_seconds = 0;
        double writer_bytes = 0, writer_seconds = 0;
        for (size_t i = 0; i < timing.count; ++i) {
            auto const& measured = io[i];
            if (measured.bytes && measured.busy > 0) {
                scratch_bytes += double(measured.bytes);
                busy_seconds += measured.busy;
                wait_seconds += measured.wait;
            }
            writer_bytes += double(measured.published);
            writer_seconds += timing.samples[i].publish;
        }
        if (busy_seconds > 0) {
            sample.scratch_bytes_per_second = scratch_bytes / busy_seconds;
            sample.scratch_wait_fraction = wait_seconds / busy_seconds;
        } else if (shared_volume && writer_seconds > 0) {
            sample.scratch_bytes_per_second = writer_bytes / writer_seconds;
        }
        if (!(sample.scratch_bytes_per_second > 0)) return false;
        auto input = *grant;
        input.pending = pending;
        input.timing = &sample;
        auto const other = plan_host_ram_spill(input, scratch_space, can_map);
        if (!other.meets_budget) return false;
        auto const before = estimated_drain_time(sample, current, pending);
        auto const after = estimated_drain_time(sample, other, pending);
        // The pending handoffs must finish before their buffers can be freed.
        double const drain = current.pinned_slots * timing.samples[(timing.next + timing.capacity - 1) % timing.capacity].publish;
        if ((before - after) * double(pending) <= setup_seconds + drain) return false;
        sample_destination = out_dir;
        sample_raw = raw;
        next_layout = sample;
        return true;
    }

private:
    std::mutex mutex;
    std::optional<HostRamSpillInputs> grant;
    HostRamSpillPlan current{};
    std::string destination, sample_destination;
    bool raw_output = false, sample_raw = false;
    GpuDrainTiming timing;
    size_t since_review = 0;
    struct MemberIo { uint64_t bytes = 0, published = 0; double busy = 0, wait = 0; };
    std::array<MemberIo, GpuDrainTiming::capacity> io{};
};

} // namespace pos2gpu
