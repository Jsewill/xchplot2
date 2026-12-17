#pragma once

#include "host/HostRamPolicy.hpp"
#include "host/TempFile.hpp"
#include "host/VramBudget.hpp"

#include <array>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace pos2gpu {

inline constexpr std::array native_tiers{StreamingTier::Plain, StreamingTier::Compact,
                                         StreamingTier::Minimal, StreamingTier::Tiny};

inline char const* native_tier_name(StreamingTier tier)
{
    switch (tier) {
    case StreamingTier::Plain: return "plain";
    case StreamingTier::Compact: return "compact";
    case StreamingTier::Minimal: return "minimal";
    case StreamingTier::Tiny: return "tiny";
    default: throw std::invalid_argument("unsupported native CUDA streaming tier");
    }
}

HostRamSpillInputs native_streaming_host_inputs(int k, StreamingTier tier, unsigned slots,
                                               bool force_slots, int strength = 2, resident::Workspace packed = {});

void release_native_pinned(void* ptr, std::uint64_t bytes) noexcept;

template<class T>
class NativePinnedBuffer {
    struct Deleter {
        std::uint64_t bytes = 0;
        void operator()(T* ptr) const noexcept { release_native_pinned(ptr, bytes); }
    };
    std::unique_ptr<T, Deleter> ptr_{nullptr, Deleter{}};
public:
    NativePinnedBuffer() = default;
    explicit NativePinnedBuffer(std::size_t count)
    {
        T* ptr;
        if constexpr (std::is_same_v<T, std::uint64_t>) ptr = streaming_alloc_pinned_uint64(count);
        else {
            static_assert(std::is_same_v<T, std::uint32_t>);
            ptr = streaming_alloc_pinned_uint32(count);
        }
        if (!ptr) throw std::runtime_error("Unable to allocate CUDA pinned host memory (" +
                                          std::to_string(count * sizeof(T)) + " bytes)");
        ptr_.get_deleter().bytes = count * sizeof(T);
        ptr_.reset(ptr);
    }
    T* get() const noexcept { return ptr_.get(); }
};

// Per-producer scratch. A packed producer can lend a retired table
// or exchange it with an equally sized, idle writer allocation.
class NativeStreamingWorkspace {
public:
    NativeStreamingWorkspace(int k, int strength, StreamingTier tier,
                             HostRamSpillPlan const& spill, std::uint64_t device_limit,
                             bool quiet = true, pos2gpu::resident::Workspace packed_workspace = {});
    StreamingPinnedScratch& scratch() noexcept { return scratch_; }

    void exchange_sorted_table(NativePinnedBuffer<std::uint64_t>& slot) noexcept
    {
        std::swap(stage_meta_, slot);
        scratch_.h_stage_meta = stage_meta_.get();
    }

private:
    NativePinnedBuffer<std::uint64_t> meta_, stage_meta_;
    NativePinnedBuffer<std::uint32_t> keys_, xbits_, stage_keys_, stage_xbits_;
    std::unique_ptr<TempFile> mapped_meta_, mapped_xbits_;
    StreamingPinnedScratch scratch_;
};

} // namespace pos2gpu
