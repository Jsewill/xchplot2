// Bounded handoff from a sorted GPU pipeline. No GPU runtime is needed here.
#pragma once

#include "gpu/AsyncErrorLog.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace pos2gpu {

// Consume sorted fragments in order. The pinned allocation belongs to the
// caller. One window can transfer while the consumer borrows the other.
// Each call gets the same total count, with one empty call for an empty
// output. Errors propagate to the caller. Pipeline results carry counts only.
// Host sorts still need their full merge buffer. Streaming must reach T3.
struct GpuFragmentSink {
    static constexpr size_t window_bytes = size_t(64) << 20;
    std::span<uint64_t> pinned_window;
    void* context = nullptr;
    void (*consume)(void* context, std::span<uint64_t const> tile,
                    uint64_t total_count) = nullptr;

    // A synchronous consumer of a complete device sort may use the retired
    // radix buffer as scratch. Source and scratch are valid until it returns.
    void (*consume_device)(void* context, std::span<uint64_t const> sorted,
                           std::span<uint64_t> scratch) = nullptr;

    void validate(bool allow_device_consumer = false) const
    {
        if (pinned_window.empty() || !pinned_window.data() || (!consume && !(allow_device_consumer && consume_device)))
            throw std::invalid_argument("GPU fragment sink requires a pinned window and consumer");
    }

    void drain_device(std::span<uint64_t> sorted, size_t count, std::span<uint64_t> alternate) const
    {
        validate(true);
        if (!consume_device || count > sorted.size())
            throw std::logic_error("invalid sorted device fragment handoff");
        auto const words = (pinned_window.size() + 1) / 2;
        // Native radix may finish in the full-capacity input with a short
        // alternate. Its unused tail then covers the same bounded workspace.
        if (alternate.size() < words) alternate = sorted.subspan(count);
        if (alternate.size() < words)
            throw std::logic_error("GPU compact workspace exceeds the retired sort storage");
        check_gpu_output();
        consume_device(context, sorted.first(count), alternate.first(words));
    }

    // A completed host merge owns these spans until the synchronous consumer
    // returns. Keep the same tile bound without copying into a DMA window.
    void drain_host(std::span<uint64_t const> fragments) const
    {
        validate();
        auto const count = fragments.size();
        do {
            check_gpu_output();
            auto const tile = fragments.first(std::min(fragments.size(), pinned_window.size()));
            consume(context, tile, count);
            fragments = fragments.subspan(tile.size());
        } while (!fragments.empty());
    }

    // The transfer operation fills a window slice from the given source offset
    // and finishes before returning. Kept host-only so the bounded handoff and
    // exception boundary can be checked without a GPU runtime.
    template <typename Transfer>
    void drain(uint64_t count, Transfer&& transfer) const
    {
        validate();
        if (count == 0)
        {
            consume(context, {}, 0);
            return;
        }
        for (uint64_t offset = 0; offset < count;)
        {
            auto const remaining = count - offset;
            auto const size = remaining < pinned_window.size() ? remaining : pinned_window.size();
            auto const tile = pinned_window.first(size);
            transfer(tile, offset);
            check_gpu_output();
            consume(context, tile, count);
            offset += size;
        }
    }

    // Submit returns an event with wait_and_throw(). Drain must complete every
    // submitted transfer, including one whose submission throws before returning
    // its event. These small operations keep the ownership protocol host-testable.
    // Only one copy is in flight: wait for this tile, submit the next into the
    // other window, then consume this tile before its window can be reused.
    template <typename Submit, typename Drain>
    void drain_overlapped(uint64_t count, Submit&& submit, Drain&& drain_pending) const
    {
        validate();
        try
        {
            if (pinned_window.size() < 2)
            {
                drain(count, [&](std::span<uint64_t> tile, uint64_t offset)
                { submit(tile, offset).wait_and_throw(); });
                return;
            }
            if (count == 0)
            {
                consume(context, {}, 0);
                return;
            }
            auto const first = pinned_window.size() / 2;
            std::array<std::span<uint64_t>, 2> const windows{
                pinned_window.first(first), pinned_window.subspan(first)};
            auto tile_at = [&](unsigned slot, uint64_t offset)
            {
                auto const remaining = count - offset;
                return windows[slot].first(remaining < windows[slot].size() ? remaining : windows[slot].size());
            };
            using Event = decltype(submit(std::span<uint64_t>{}, uint64_t{}));
            std::optional<Event> pending;
            uint64_t offset = 0;
            unsigned slot = 0;
            auto current = tile_at(slot, offset);
            pending.emplace(submit(current, offset));
            for (;;)
            {
                pending->wait_and_throw();
                check_gpu_output();
                pending.reset();
                offset += current.size();
                auto next = offset < count ? tile_at(slot ^ 1, offset) : std::span<uint64_t>{};
                if (!next.empty()) pending.emplace(submit(next, offset));
                consume(context, current, count);
                if (!pending) break;
                current = next;
                slot ^= 1;
            }
        }
        catch (...)
        {
            // Keep the original callback/submission/event error, but finish any
            // queued copy before its source or destination can leave this scope.
            try { drain_pending(); } catch (...) {}
            throw;
        }
    }
};

// Independent device destination for a pooled producer whose prior output is
// still being drained. acquire runs once before the first destination write. It
// must finish the destination's previous consumer before returning. The caller
// owns this non-aliasing device allocation and its VRAM admission. The pipeline
// finishes every write before returning counts, with no host fragments. A later
// pipeline may reuse its pool while the caller drains this destination.
struct GpuDeviceFragmentOutput {
    void* context = nullptr;
    std::span<uint64_t> (*acquire)(void* context, uint64_t count) = nullptr;
#ifdef XCHPLOT2_NATIVE_CUDA
    // Optional pinned word reserved for the generating thread alone.
    uint64_t* pinned_count = nullptr;
    // With compact output the final sort stays in the pool. Write the
    // prelude and payload straight into the independent destination.
    void (*pack)(int k, std::span<uint64_t const> sorted, std::span<uint64_t> storage, void* stream) = nullptr;
#endif
    // A completed transfer can start hashing early. Native CUDA can also
    // borrow the idle slot for sorting. T3 still calls acquire in either case.
    bool (*try_release)(void* context) = nullptr;

    void validate() const
    {
        if (!acquire)
            throw std::invalid_argument("GPU device output requires a destination callback");
    }
    std::span<uint64_t> storage(uint64_t count) const
    {
        validate();
        auto const result = acquire(context, count);
        if (!result.data() || result.size() < count)
            throw std::runtime_error("GPU device output destination is smaller than the fragment count");
        return result;
    }
    std::span<uint64_t> destination(uint64_t count) const { return storage(count).first(count); }
};

} // namespace pos2gpu
