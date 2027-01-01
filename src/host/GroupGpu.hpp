// Reusable GPU producer for ordinary group construction.
#pragma once
#include "host/GroupPacked.hpp"
#include "host/GpuReplay.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace group_grow
{
namespace detail
{
// Automatic overlap must not evict the admitted fast match path merely to
// retain a prior output. If the serial grant already cannot admit that path,
// spending its unused headroom on output does not change match selection.
inline bool preserves_match_scratch(uint64_t serial_grant, uint64_t overlap_grant,
                                    uint64_t required) noexcept
{
    return serial_grant < required || overlap_grant >= required;
}

// One completed device output may be consumed while its producer computes the
// next member. Like BatchPlotter's SlotGate, completion (not dequeue) releases
// the slot. Kept host-only so thread, borrow and failure ownership are testable.
class OutputHandoff
{
public:
    ~OutputHandoff() { if (pending_.valid()) pending_.wait(); }

    void check_thread() const
    {
        if (std::this_thread::get_id() != thread_)
            throw std::logic_error("GPU producer must be used on its constructing thread");
    }
    void check_generation() const
    {
        check_thread();
        if (borrowed_.load(std::memory_order_acquire))
            throw std::logic_error("GPU producer output is still borrowed by a consumer");
    }
    std::atomic<bool>& borrowed() noexcept { return borrowed_; }
    bool pending() const { check_thread(); return pending_.valid(); }
    bool try_finish()
    {
        if (!pending()) return true;
        if (pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        finish();
        return true;
    }
    void finish()
    {
        check_thread();
        // The task has finished even when get throws. Release its state so a
        // drained callback failure does not permanently poison slot reuse.
        auto pending = std::exchange(pending_, {});
        if (pending.valid()) (void)pending.get();
    }
    template <typename Drain>
    std::shared_future<uint64_t> launch(Drain&& drain)
    {
        check_thread();
        if (pending_.valid())
            throw std::logic_error("GPU producer output slot is still being consumed");
        pending_ = std::async(std::launch::async, std::forward<Drain>(drain)).share();
        return pending_;
    }

private:
    std::thread::id thread_ = std::this_thread::get_id();
    std::atomic<bool> borrowed_{false};
    std::shared_future<uint64_t> pending_;
};

// Both backends poll on the generating thread. Only a completed transfer
// can hand its member to the hash worker before the T3 destination is needed.
template<class Producer, class Timings>
struct DeviceOutputContext
{
    Producer& producer;
    Timings& wall;
    std::function<void()>& before_wait;

    void release() { if (before_wait) std::exchange(before_wait, {})(); }

    static bool try_release(void* opaque)
    {
        auto& context = *static_cast<DeviceOutputContext*>(opaque);
        auto& handoff = context.producer.handoff;
        if (!handoff.pending()) return true;
        if (!handoff.try_finish()) return false;
        context.release();
        return true;
    }

    static std::span<uint64_t> acquire(void* opaque, uint64_t count)
    {
        auto& context = *static_cast<DeviceOutputContext*>(opaque);
        auto& impl = context.producer;
        if (count > impl.capacity)
            throw std::runtime_error("GPU producer fragment count exceeds the admitted bound");
        context.release();
        context.wall.slot_wait_ns += impl.finish_output(context.wall.member);
        return {impl.device_output, impl.capacity};
    }
};
} // namespace detail

// Only grouped generation can use the pool. Keep the streaming choices
// identical for per-device overrides, benchmarks and the command interface.
#ifdef XCHPLOT2_NATIVE_CUDA
inline constexpr std::string_view gpu_tier_names = "pool plain compact minimal tiny auto";
#else
inline constexpr std::string_view gpu_tier_names = "pool plain compact minimal tiny pinned auto";
#endif
inline constexpr auto streaming_tier_names = gpu_tier_names.substr(std::string_view("pool ").size());

inline constexpr bool valid_gpu_tier(std::string_view tier)
{
    if (tier.empty() || tier.find(' ') != tier.npos) return false;
    auto names = gpu_tier_names;
    for (;;) {
        auto const end = names.find(' ');
        if (names.substr(0, end) == tier) return true;
        if (end == names.npos) return false;
        names.remove_prefix(end + 1);
    }
}

struct GpuProducerOptions
{
    int device_id = -1; // Automatic GPU unless an ordinal was selected.
    // Explicit resource offer. Zero preserves ordinary free-VRAM admission.
    uint64_t max_vram_bytes = 0;
    // Application host compute allowance. Runtime/driver threads are outside
    // this cap; zero preserves the ordinary producer's host merge policy.
    unsigned host_threads = 0;
    // The scheduler can reduce the requested lane count before work is split.
    std::function<std::shared_ptr<void>(unsigned&)> reserve_host_threads;
    std::string tier = "auto";
    bool profile = false;
    // Internal opt-in from the growth command's generation-overlap policy.
    // Unsupported tiers or insufficient extra VRAM keep synchronous output.
    bool member_overlap = false;
    // Automatic overlap preserves the active matcher's scratch allocation.
    // Explicit overlap may spend this headroom on the independent output.
    bool preserve_match_scratch = true;
    // Pack compact consumers' output on the device when its final sort is
    // device-resident. The independent overlap slot is optional.
    bool compact_transfer = false;
    // Host room for the producer after reserving the caller's buffers.
    // Zero requests minimum staging for a fixed grant. Admission still
    // checks the complete peak, including the destination.
    uint64_t host_workspace_budget = UINT64_MAX;
    // Charge a raw lease by default. A controller or isolated producer
    // already budgets its destination and sets zero. A worker that packs
    // replay tiles itself supplies the size of its compact payload.
    uint64_t replay_output_bytes = UINT64_MAX;
    // A group builder can budget its destination separately and allocate
    // it on the first tile. A preallocated sink leaves this zero.
    uint64_t reserved_output_bytes = 0;
    // An accepted worker grant fixes the split between host and device.
    pos2gpu::replay::Plan replay{};
};

struct GpuProducerPreflight
{
    std::string tier;
    // Peaks before the consumer's destination. A tiled producer keeps
    // a transfer window, a borrowed producer keeps its final table.
    uint64_t borrowed_host_bytes = 0, tiled_host_bytes = 0;
    uint64_t device_bytes = 0;
    std::string physical_identity;
    // Native CUDA includes all match scratch in device_bytes.
    uint64_t match_bytes = 0, staged_match_bytes = 0;
    pos2gpu::replay::Plan replay{};
};

// Construct, generate and destroy on the same thread. Device generation is
// synchronous; the optional bounded output consumer may run on another thread.
class GpuProducer
{
public:
    // Borrows the producer's output slot. Keep this handle and the producer
    // alive until every reader (including engine futures) has finished. No
    // generation may start while a handle is alive; releasing a handle from
    // the consuming thread is allowed. A moved-from handle has an empty span.
    class BorrowedFragments
    {
    public:
        BorrowedFragments() = default;
        ~BorrowedFragments();
        BorrowedFragments(BorrowedFragments const&) = delete;
        BorrowedFragments& operator=(BorrowedFragments const&) = delete;
        BorrowedFragments(BorrowedFragments&& other) noexcept;
        BorrowedFragments& operator=(BorrowedFragments&& other) noexcept;
        std::span<uint64_t const> fragments() const noexcept { return fragments_; }

    private:
        friend class GpuProducer;
        BorrowedFragments(std::span<uint64_t const> fragments, std::atomic<bool>& borrowed);
        std::span<uint64_t const> fragments_;
        std::atomic<bool>* borrowed_ = nullptr;
    };

    GpuProducer(int k, int strength, GpuProducerOptions options = {});
    // Uses the production backend's sizing queries and current free memory.
    // Initializes the device runtime, but allocates no generation tables.
    static GpuProducerPreflight preflight(int k, int strength, GpuProducerOptions const& = {});
    // Ordered modes that can become the first fit as available VRAM changes.
    // A tier can have distinct memory layouts with different device and host floors.
    static std::vector<GpuProducerPreflight> preflight_tiers(int k, int strength, GpuProducerOptions const&);
    // Discrete optional paths available under a worker grant, including full
    // match scratch and the raw/compact output slots. No driver sizing queries.
    static unsigned worker_budget_class(int k, int strength, GpuProducerPreflight const&, uint64_t room);
    // Rebind cached and future scratch to this grant. False requires a new
    // producer because persistent device buffers must be dropped or acquired.
    bool apply_device_budget(uint64_t room, GpuProducerPreflight const& profile);
    // After a pre-output refusal, select a cheaper automatic streaming tier.
    // Its host peak must be admitted before generation is attempted again.
    bool use_lower_streaming_tier(uint64_t available);
    ~GpuProducer();
    GpuProducer(GpuProducer const&) = delete;
    GpuProducer& operator=(GpuProducer const&) = delete;

    // Constructor selects the production pool/streaming path and initializes
    // device state, but defers every pinned allocation until admitted generate().
    // Generation peak includes retained host buffers, runtime allowance, and
    // the returned vector. Count other resident members separately. Outside
    // generation, count retained_host_bytes() alongside every resident member.
    uint64_t host_generation_peak_bytes() const;
    // Same generation peak without an owning output copy. A packed
    // streaming producer can lend its retired metadata table directly.
    uint64_t host_borrowed_generation_peak_bytes() const;
    // Bounded output transfer; count the consumer's compact destination
    // separately. Existing host-sort scratch remains in the tier estimate.
    uint64_t host_tiled_generation_peak_bytes() const;
    uint64_t retained_host_bytes() const;
    // Reusable host output whose allocator guarantees physical residency.
    uint64_t locked_host_output_bytes() const;
    // Return idle host output buffers while retaining the device tables.
    void release_host_output();
    // Live persistent device tables and cached two-phase match scratch;
    // runtime/context and transient allocations use production VRAM admission.
    uint64_t device_resident_bytes() const;
    // Queue/runtime state can outlive a failed auto-backend attempt. CPU
    // fallback must continue to reserve this allowance after GPU initialization.
    static uint64_t runtime_host_allowance_bytes() noexcept;
    static std::string device_loss(std::exception_ptr, std::string_view backend);
    int device_id() const;
    std::string const& tier() const;
    pos2gpu::replay::Plan replay_plan() const;
    bool profile_enabled() const;
    BorrowedFragments generate_borrowed(std::array<uint8_t, 32> const& plot_id,
                                        std::function<void()> const& check_replay = {});
    // before_copy releases compute permits before waiting for the prior
    // consumer of the pinned slot. wait_for_output() drains the last callback.
    void generate_borrowed_into(std::array<uint8_t, 32> const& plot_id,
        std::function<void(std::span<uint64_t const>)> consume, std::function<void()> const& before_copy);
    // The grouped consumer reserves its full host slot before any generation
    // or hash work. An unavailable optional allocation preserves tiled output.
    bool try_prepare_borrowed_output();
    // Like the worker handoff, with a completion future for the compact owner.
    std::shared_future<uint64_t> generate_borrowed_into_async(std::array<uint8_t, 32> const& plot_id,
        std::function<void(std::span<uint64_t const>)> consume, std::function<void()> const& before_copy);
    // Tiles borrow alternating subwindows of the admitted pinned allocation
    // only until consume returns. The next device transfer can run concurrently.
    // The consumer must finish reading each tile synchronously; total_count is
    // constant and permits allocating a compact destination before appending.
    // Release a prior full-size slot first. Packed streaming tiers can
    // use retired metadata as the window after the last match.
    // Long replay passes check the current job's cancellation between
    // rebuilds, even when there is no output to consume yet.
    uint64_t generate_into(std::array<uint8_t, 32> const& plot_id,
        std::function<void(std::span<uint64_t const>, uint64_t total_count)> const& consume,
        std::function<void()> const& check_replay = {});
    bool member_overlap_available() const;
    // Requires member_overlap_available(). Owns one independent device output
    // slot and the existing transfer window. The next call may generate through
    // T3 match while this consumer runs, then waits for it before final sort
    // reuses the slot. Callbacks remain ordered, with one consumer active.
    // Capture consumer state by value and read it only after future.get(). A
    // callback must finish all tile reads and member/hash finalization before
    // returning. It must not call producer methods. The producer and captured
    // state remain alive until every returned future has completed.
    std::shared_future<uint64_t> generate_into_async(std::array<uint8_t, 32> const& plot_id,
        std::function<void(std::span<uint64_t const>, uint64_t total_count)> consume);
    bool compact_transfer_available() const;
    // Synchronously pack the final device sort before its buffers are reused.
    uint64_t generate_packed_into(std::array<uint8_t, 32> const& plot_id,
        std::function<void(PackedFragmentTile const&, uint64_t total_count)> const& consume);
    bool packed_overlap_available() const;
    // Same output ownership and ordering as generate_into_async. The prelude
    // follows completed device validation; payload tiles borrow packed words.
    // A compact receiver may hash the reconstructed fields as tiles arrive.
    // before_wait runs once on the producer thread when it reclaims the
    // slot or before it waits for the previous consumer, including on error.
    // Workers release CPU leases here. Local producers can start a ready hash.
    std::shared_future<uint64_t> generate_packed_into_async(std::array<uint8_t, 32> const& plot_id,
        std::function<void(PackedFragmentTile const&, uint64_t total_count)> consume,
        std::function<void()> before_wait = {});
    // Waits for the active output consumer and propagates its exception. Serial
    // generation calls also wait. Destruction waits without throwing.
    void wait_for_output();
    // Owns its fragments and survives reuse or destruction of the producer.
    std::vector<uint64_t> generate(std::array<uint8_t, 32> const& plot_id,
                                   std::function<void()> const& check_replay = {});

private:
    uint64_t generate_tiled_output(std::array<uint8_t, 32> const& plot_id,
        std::function<void(std::span<uint64_t const>, uint64_t)> const& consume,
        std::function<void(PackedFragmentTile const&, uint64_t)> const& consume_packed,
        std::function<void()> const& check_replay = {});
    std::shared_future<uint64_t> generate_output_async(std::array<uint8_t, 32> const& plot_id,
        std::function<void(std::span<uint64_t const>, uint64_t)> consume,
        std::function<void(PackedFragmentTile const&, uint64_t)> consume_packed, std::function<void()> before_wait = {});
    static std::vector<GpuProducerPreflight> preflight_profiles(int k, int strength,
        GpuProducerOptions const& options, bool current);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace group_grow
