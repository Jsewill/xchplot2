// MultiGpuShardBufferPool.hpp — per-shard device buffer cache that
// persists across plots in a batch run.
//
// The sharded pipeline allocates the same set of large device buffers
// for every plot — d_full_xs (~2 GB at k=28 for the replicated Xs),
// d_t1/t2/t3 staging (1–3 GB each), the sort-output buffers, etc.
// Without a pool, each plot pays the malloc + free cost; on real
// multi-GPU runs that's tens to hundreds of milliseconds per plot.
//
// This pool caches device allocations keyed by a string label. Each
// `ensure<T>(name, n)` returns a T* of capacity ≥ n, reusing the
// previous allocation if it's already large enough. On size growth
// the slot is freed and reallocated. The pool's destructor frees
// every cached allocation.
//
// Pools are owned by run_batch_sharded (one per shard) and threaded
// into MultiGpuShardContext. When a pool is attached, the pipeline
// routes its per-phase allocations through ensure<T>() instead of
// raw sycl::malloc_device. When it isn't (e.g. the parity tests),
// the pipeline falls back to per-plot malloc + free.
//
// Thread-safety: not thread-safe. Each shard owns its own pool; no
// cross-shard sharing.

#pragma once

#include "gpu/SyclAllocation.hpp"
#include "host/GpuBufferPool.hpp"   // host_pinned_reserve_check
#include "host/GpuCleanup.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include <sycl/sycl.hpp>

namespace pos2gpu {

// Transfers can be submitted on a queue other than the allocation's owner.
// Drain every participating queue before any in-flight storage leaves scope.
template<class Shards>
class DrainShardQueuesOnError {
    Shards const& shards_;
    int exceptions_ = std::uncaught_exceptions();
public:
    explicit DrainShardQueuesOnError(Shards const& shards) : shards_(shards) {}
    ~DrainShardQueuesOnError() {
        if (std::uncaught_exceptions() > exceptions_) {
            for (auto const& shard : shards_) try { shard.queue->wait(); } catch (...) {}
        }
    }
};

struct ShardUsmDeleter {
    sycl::queue* queue = nullptr;
    std::size_t bytes = 0;
    bool host = false;

    void operator()(void* ptr) const noexcept {
        if (queue) release_gpu_memory("shard USM", bytes, host ? &GpuCleanupCharges::host : &GpuCleanupCharges::device,
                                     [&] { sycl::free(ptr, *queue); });
    }
};

template<class T>
using ShardUsm = std::unique_ptr<T, ShardUsmDeleter>;

template<class T>
ShardUsm<T> allocate_shard_usm(std::uint64_t count, sycl::queue& queue, char const* label, bool host = false)
{
    using Element = std::conditional_t<std::is_void_v<T>, std::byte, T>;
    if (!count) return {};
    if (count > SIZE_MAX / sizeof(Element)) throw std::bad_array_new_length();
    auto const bytes = static_cast<std::size_t>(count) * sizeof(Element);
    if (host) host_pinned_reserve_check(bytes, label);
    auto* ptr = host ? sycl_backend::malloc_host(bytes, queue) : sycl_backend::malloc_device(bytes, queue);
    if (!ptr) throw std::runtime_error(std::string("cannot allocate ") + std::to_string(bytes) + " bytes for " + label);
    return ShardUsm<T>(static_cast<T*>(ptr), {&queue, bytes, host});
}

class ShardBufferPool {
public:
    ShardBufferPool() = default;
    explicit ShardBufferPool(sycl::queue* q) : q_(q) {}
    ShardBufferPool(ShardBufferPool const&) = delete;
    ShardBufferPool& operator=(ShardBufferPool const&) = delete;
    ShardBufferPool(ShardBufferPool&&) = default;
    ShardBufferPool& operator=(ShardBufferPool&&) = default;

    void attach(sycl::queue* q) noexcept { q_ = q; }

    // Returns a T* of capacity >= n, reusing a previous allocation
    // under the same label if it's already large enough. Capacity
    // growth triggers a free + alloc; downsizing is a no-op (we keep
    // the larger buffer for future plots).
    template <class T>
    T* ensure(std::string_view name, std::uint64_t n)
    {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(
            ensure_bytes(name, static_cast<std::size_t>(n) * sizeof(T)));
    }

    // Untyped variant for the match-prepare scratch (sycl::malloc_device
    // returns void*).
    void* ensure_bytes(std::string_view name, std::size_t bytes)
    {
        return ensure_slot(slots_, name, bytes, false);
    }

    // Pinned-host equivalent. The replicate-full step in each match
    // phase needs a multi-GB pinned host bounce buffer; without
    // pooling, every phase pays a fresh malloc_host (which page-locks
    // the range — non-trivial cost, especially on Linux). Pinned host
    // memory is process-wide regardless of which device queue did the
    // alloc, so a single per-pool host slot is sufficient.
    template <class T>
    T* ensure_host(std::string_view name, std::uint64_t n)
    {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(
            ensure_host_bytes(name, static_cast<std::size_t>(n) * sizeof(T)));
    }

    void* ensure_host_bytes(std::string_view name, std::size_t bytes)
    {
        return ensure_slot(host_slots_, name, bytes, true);
    }

    // Drop a single device slot, freeing its allocation. Called by
    // the orchestrator at phase boundaries to release replicated-input
    // buffers that are dead for the rest of the plot — the next
    // ensure() under the same label will re-allocate. Without this,
    // every slot lives for the whole plot and the peak VRAM at T3 has
    // to fit `full_xs` (T1 input) + `t2_full_mi/meta` (T2 input) +
    // `t3_full_*` (T3 input) all at once even though only the last is
    // in use; clearing the stale slots between phases drops the peak
    // by ~6 GB at k=28.
    void clear_slot(std::string_view name) noexcept
    {
        auto it = slots_.find(name);
        if (it == slots_.end()) return;
        slots_.erase(it);
    }

    void clear_host_slot(std::string_view name) noexcept
    {
        auto it = host_slots_.find(name);
        if (it == host_slots_.end()) return;
        host_slots_.erase(it);
    }

    // Release cached slots when abandoning a failed row.
    void clear() noexcept
    {
        slots_.clear();
        host_slots_.clear();
    }

    // Total bytes currently held by all cached slots — useful for
    // debug/log reporting. Includes both device and pinned-host slots.
    std::size_t total_bytes() const noexcept
    {
        std::size_t total = 0;
        for (auto const& [name, slot] : slots_)      if (slot) total += slot.get_deleter().bytes;
        for (auto const& [name, slot] : host_slots_) if (slot) total += slot.get_deleter().bytes;
        return total;
    }

private:
    using Slots = std::map<std::string, ShardUsm<void>, std::less<>>;
    void* ensure_slot(Slots& slots, std::string_view name, std::size_t bytes, bool host)
    {
        if (!bytes) return nullptr;
        auto it = slots.find(name);
        if (it == slots.end()) it = slots.try_emplace(std::string(name)).first;
        auto& buffer = it->second;
        if (!buffer || buffer.get_deleter().bytes < bytes) {
            if (auto* old = buffer.release())
                checked_gpu_free(buffer.get_deleter().bytes, host ? &GpuCleanupCharges::host : &GpuCleanupCharges::device,
                                 [&] { sycl::free(old, *q_); });
            buffer = allocate_shard_usm<void>(bytes, *q_, it->first.c_str(), host);
        }
        return buffer.get();
    }

    sycl::queue* q_ = nullptr;
    Slots slots_, host_slots_;
};

} // namespace pos2gpu
