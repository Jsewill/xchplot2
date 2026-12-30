// GpuPipeline.cu — orchestrates Xs → T1 → T2 → T3 on the device, with
// CUB radix sort between phases (each phase consumes sorted-by-match_info
// input). Final T3 output is sorted by proof_fragment (low 2k bits) to
// match pos2-chip Table3Constructor::post_construct_span.
//
// Two overloads live here:
//   run_gpu_pipeline(cfg)       — transient pool, one-shot.
//   run_gpu_pipeline(cfg, pool) — shared pool, batch-friendly. This is the
//                                 real implementation; the one-shot form
//                                 just wraps it in a temporary pool.

#include "host/PlotRuntimeOptions.hpp"
#include "host/GpuPipeline.hpp"
#include "gpu/CudaError.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"
#include "host/ReplayWindow.hpp"
#include "host/HostMatchOffsets.hpp"
#include "host/VramBudget.hpp"
#include "host/NativeStreamingWorkspace.hpp"
#include "host/CudaSpillHostOps.hpp"   // SpillHostOps over cudaHostAlloc/cudaMemcpy
#include "host/SpillEngine.hpp"        // SpillEngine / SpillBuffer — see header

#include "gpu/AesGpu.cuh"
#include "gpu/XsKernel.cuh"
#include "gpu/T1Kernel.cuh"
#include "gpu/T2Kernel.cuh"
#include "gpu/T3Kernel.cuh"

#include "gpu/StreamingPartition.cuh"
#include "gpu/RadixSort.cuh"
#include <cuda_runtime.h>
#include "host/GpuCleanup.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace pos2gpu {

namespace {

// Variadic so the preprocessor does not split on template-argument commas
// (e.g. cub::DeviceRadixSort::SortPairs<uint32_t, uint32_t>(...)).
#define CHECK(...) ::pos2gpu::check_cuda((__VA_ARGS__), #__VA_ARGS__)

// Fills vals[i] = i — used in place of the old extract_t2_keys, now
// that T2 match emits match_info directly as a SoA stream (no need to
// pull it out of a struct on host).
__global__ void init_u32_identity(uint32_t* __restrict__ vals, uint64_t count)
{
    uint64_t idx = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (idx >= count) return;
    vals[idx] = uint32_t(idx);
}

// Variant for cut #5 tile-sort: writes vals[i] = uint32_t(offset + i).
// Used to seed CUB SortPairs vals with global (not tile-relative)
// positions per tile, so the vals stream coming out of sort indexes
// directly into the cap-sized d_t1_meta / d_t2_meta for the gather.
__global__ void init_u32_identity_offset(uint32_t* __restrict__ vals,
                                          uint64_t count, uint32_t offset)
{
    uint64_t idx = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (idx >= count) return;
    vals[idx] = uint32_t(offset + uint32_t(idx));
}

// Keep X-bits attached to the match key. A stable radix sort needs
// only the key bits that were not consumed by the host partition.
__global__ void pack_match_keys(uint32_t const* keys, uint32_t const* xbits, uint64_t* packed, uint64_t count)
{
    uint64_t const i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (i < count) packed[i] = (uint64_t(keys[i]) << 32) | xbits[i];
}

__global__ void unpack_match_keys(uint64_t const* packed, uint32_t* keys, uint32_t* xbits, uint64_t count)
{
    uint64_t const i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (i < count) {
        keys[i] = uint32_t(packed[i] >> 32);
        xbits[i] = uint32_t(packed[i]);
    }
}

__global__ void gather_t2(uint64_t const* __restrict__ meta, uint32_t const* __restrict__ xbits,
                          uint32_t* __restrict__ indices, uint64_t* __restrict__ sorted_meta,
                          uint64_t count)
{
    uint64_t const p = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (p >= count) return;
    uint32_t const i = indices[p];
    sorted_meta[p] = meta[i];
    indices[p] = xbits[i];
}

// Gather-by-index helpers. Used to split the fused merge-permute into
// merge + per-column gather, letting the streaming path free the source
// column between gather passes and shrink the peak VRAM window.
__global__ void gather_u64(uint64_t const* __restrict__ src,
                           uint32_t const* __restrict__ indices,
                           uint64_t* __restrict__ dst, uint64_t count)
{
    uint64_t p = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (p >= count) return;
    dst[p] = src[indices[p]];
}

__global__ void gather_u32(uint32_t const* __restrict__ src,
                           uint32_t const* __restrict__ indices,
                           uint32_t* __restrict__ dst, uint64_t count)
{
    uint64_t p = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (p >= count) return;
    dst[p] = src[indices[p]];
}

// After the metadata gather each lane owns its last index. Replace it
// with the sorted X-bits, keeping the column on the device through T3.
__global__ void gather_xbits(uint32_t const* __restrict__ src,
                             uint32_t* __restrict__ indices, uint64_t count)
{
    uint64_t const i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (i < count) indices[i] = src[indices[i]];
}

// =====================================================================
// Streaming allocation tracker.
//
// Bound the live device allocations and physical pool reservation to the tier's
// admitted budget. Pinned host allocations have a separate lifetime and charge.
struct StreamingStats {
    cudaStream_t tile_download = nullptr;
    size_t cap  = 0;   // 0 = no cap
    size_t live = 0;
    size_t peak = 0;
    // Physical VRAM this plot may hold (0 = unbounded). `live`/`peak` count
    // the bytes we asked for; the stream-ordered pool *reserves* more than it
    // hands out, and it is the reservation that has to fit in the card. The
    // budget is therefore checked against the driver's own reservation
    // counter, never against `live`. See s_init_budget / s_malloc.
    uint64_t budget   = 0;
    size_t   raw_live = 0;   // bytes held via plain cudaMalloc (outside the pool)
    // True simultaneous high-water of physical VRAM this pipeline holds:
    // (pool reservation + exact allocations), sampled at each allocation. This
    // is the number that has to fit in the card. Note it is NOT
    // reserved_high + raw_peak — those two maxima occur at different moments,
    // and adding them overstates the peak.
    uint64_t phys_peak = 0;
    cudaMemPool_t pool = nullptr;    // null for private workers and devices without pool support
    struct Allocation { size_t bytes; bool async; };
    std::unordered_map<void*, Allocation> sizes;
    std::unordered_map<void*, size_t> host_ptrs;
    bool        verbose = false;
    char const* phase   = "(init)";

    // Use the two directions of the copy engine together when the input
    // and output tiles are disjoint. A tight device can still run serially.
    cudaStream_t download_stream(bool enable)
    {
        if (!enable) return nullptr;
        if (!tile_download) {
            auto const status = cudaStreamCreateWithFlags(&tile_download, cudaStreamNonBlocking);
            if (status == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
                tile_download = nullptr;
            } else CHECK(status);
        }
        return tile_download;
    }

    // Free any allocations still alive on destruction. If the streaming
    // pipeline throws partway (e.g. d_xs_temp OOM after d_xs already
    // succeeded), this dtor runs on unwind and releases the still-live
    // device buffers instead of leaking them across batch iterations.
    // Without this, an 8 GB card hitting OOM at k=28 leaked ~130 GB of
    // host-side pinned accounting per failed batch retry. Same for the
    // tracked pinned-host staging buffers.
    ~StreamingStats() {
        if (tile_download) {
            // The download can still be using both a host slot and a
            // device tile on an exceptional exit.
            auto const wait = cudaStreamSynchronize(tile_download);
            auto const close = cudaStreamDestroy(tile_download);
            if (wait != cudaSuccess || close != cudaSuccess)
                std::fprintf(stderr, "CUDA tile transfer cleanup failed: %s\n",
                             cuda_error_description(wait != cudaSuccess ? wait : close));
        }
        if (!sizes.empty() || !host_ptrs.empty()) {
            // cudaFree does not implicitly wait for cudaMallocAsync pointers.
            // Drain the last default-stream use before retiring these owners.
            auto const status = cudaStreamSynchronize(nullptr);
            if (status != cudaSuccess) std::fprintf(stderr, "CUDA streaming cleanup wait failed: %s (status %d)\n",
                cuda_error_description(status), static_cast<int>(status));
        }
        for (auto const& [ptr, allocation] : sizes)
            release_gpu_memory("CUDA streaming device buffer", allocation.bytes, &GpuCleanupCharges::device,
                [&] { CHECK(cudaFree(ptr)); });
        for (auto const& [ptr, bytes] : host_ptrs)
            release_gpu_memory("CUDA streaming pinned buffer", bytes, &GpuCleanupCharges::host,
                [&] { CHECK(cudaFreeHost(ptr)); });
    }

    template<class T>
    T* pinned(size_t count)
    {
        T* p = nullptr;
        auto const bytes = count * sizeof(T);
        CHECK(cudaMallocHost(&p, bytes));
        try { host_ptrs.emplace(p, bytes); }
        catch (...) {
            release_gpu_memory("CUDA streaming pinned buffer", bytes, &GpuCleanupCharges::host,
                [&] { CHECK(cudaFreeHost(p)); }, true);
            throw;
        }
        return p;
    }
};

// External scratch and caller-owned output are never registered here.
inline uint32_t* s_alloc_pinned_u32(StreamingStats& s, size_t count) { return s.pinned<uint32_t>(count); }
inline uint64_t* s_alloc_pinned_u64(StreamingStats& s, size_t count) { return s.pinned<uint64_t>(count); }

inline uint64_t read_match_count(uint64_t* device_count, cudaStream_t stream, uint64_t* pinned = nullptr)
{
    uint64_t local = 0;
    auto* const count = pinned ? pinned : &local;
    CHECK(cudaMemcpyAsync(count, device_count, sizeof(*count), cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    return *count;
}

inline void s_free_pinned(StreamingStats& s, void* p)
{
    if (!p) return;
    auto const allocation = s.host_ptrs.extract(p);
    if (allocation.empty()) throw std::logic_error("Unknown CUDA streaming host allocation");
    checked_gpu_free(allocation.mapped(), &GpuCleanupCharges::host, [&] { CHECK(cudaFreeHost(p)); });
}

// Each worker may run more than one adapter on this thread. Devices that
// lack stream-ordered allocation use exact cudaMalloc allocations throughout.
inline cudaMemPool_t s_device_pool()
{
    int device = 0;
    CHECK(cudaGetDevice(&device));
    thread_local std::unordered_map<int, cudaMemPool_t> pools;
    auto const found = pools.find(device);
    if (found != pools.end()) return found->second;

    int supported = 0;
    CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device));
    cudaMemPool_t pool = nullptr;
    if (supported) CHECK(cudaDeviceGetDefaultMemPool(&pool, device));
    pools.emplace(device, pool);
    return pool;
}

// The driver's own accounting for the stream-ordered pool.
//
//   used     = logical bytes handed out (what StreamingStats::peak tracks)
//   reserved = physical VRAM the pool actually took from the driver
//
// These diverge: the pool reserves in granular chunks and caches freed
// blocks, so `reserved` runs above `used`. `reserved` is the number a tier
// floor has to cover — and reading it here, from inside the process, makes
// the measurement immune to whatever else happens to be resident on the
// card. Deriving it from nvidia-smi free-VRAM deltas does not.
struct PoolHighWater { uint64_t reserved = 0; uint64_t used = 0; };

inline bool s_pool_highwater(cudaMemPool_t pool, PoolHighWater& out)
{
    if (!pool) return false;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh,
                                &out.reserved) != cudaSuccess) return false;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh,
                                &out.used) != cudaSuccess) return false;
    return true;
}

// Writing 0 to a high-water attribute resets it to the current value, so
// each plot reports its own peak rather than the batch's running maximum.
inline void s_pool_reset_highwater(cudaMemPool_t pool)
{
    uint64_t zero = 0;
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero);
    cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero);
}

// Physical VRAM the pool is holding from the driver right now.
inline uint64_t s_pool_reserved_now(cudaMemPool_t pool)
{
    uint64_t bytes = 0;
    if (pool) CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &bytes));
    return bytes;
}

// Headroom left unclaimed, for the CUDA context's own growth past this point
// (lazy module loads) and for allocator page rounding. Measured at ~23 MB on
// sm_89; the tier floors carry the same margin over their logical peaks.
constexpr uint64_t kStreamSafetyBytes = 128ULL << 20;

// The physical VRAM this plot may hold: what the driver says is free right now,
// plus idle pages in the pool, less the safety headroom. Other live pool
// allocations remain charged against available memory.
//
// Spare bytes above the tier's working set determine the pool's release
// threshold. The allocator also checks reservations before and after allocating.
inline uint64_t s_init_budget(StreamingStats& s, int k, int strength, StreamingTier tier, uint64_t expected_peak)
{
    size_t free_b = 0, total_b = 0;
    CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (!total_b || free_b > total_b)
        throw InsufficientVramError("CUDA returned an invalid free-device-memory counter");
    uint64_t reusable = 0;
    if (s.pool) {
        auto const reserved = s_pool_reserved_now(s.pool);
        uint64_t used = 0;
        CHECK(cudaMemPoolGetAttribute(s.pool, cudaMemPoolAttrUsedMemCurrent, &used));
        reusable = std::min<uint64_t>(reserved - std::min(reserved, used), total_b - free_b);
    }
    uint64_t have = free_b + reusable;
    if (s.cap) have = std::min(have, uint64_t(s.cap));
    uint64_t const buffer = vram_safety_margin();
    if (!vram_fits(have, expected_peak, buffer)) {
        auto const required = vram_peak_with_margin(expected_peak, buffer);
        std::string message = std::string("CUDA ") + native_tier_name(tier) + " tier for k=" +
            std::to_string(k) + " strength=" + std::to_string(strength) + " needs " + fmt_alloc_bytes(required) +
            " including the VRAM buffer of " + fmt_alloc_bytes(buffer) + ". The plotting budget is " +
            fmt_alloc_bytes(have) + ". CUDA reports " + fmt_alloc_bytes(free_b) + " free of " + fmt_alloc_bytes(total_b);
        if (reusable) message += ", with another " + fmt_alloc_bytes(reusable) + " reusable in its pool";
        StreamingAdmissionError error(message + ".");
        error.required_bytes = required;
        error.available_bytes = have;
        error.free_bytes = free_b;
        error.total_bytes = total_b;
        throw error;
    }
    s.cap = expected_peak + buffer;
    // Bound both live allocations and the CUDA pool's physical reservation.
    s.budget = s.cap - std::min(buffer, kStreamSafetyBytes);

    if (s.pool) {
        uint64_t spare = (s.budget > expected_peak) ? s.budget - expected_peak : 0;
        CHECK(cudaMemPoolSetAttribute(s.pool, cudaMemPoolAttrReleaseThreshold, &spare));
    }
    return vram_scratch_budget(have, expected_peak, buffer);
}

// Hand every block the pool is caching back to the driver. cudaFreeAsync
// is stream-ordered, so the frees have to have completed before the pool
// can release the pages. Trim at plot boundaries and before an exact retry.
inline void s_trim_async_pool(cudaMemPool_t pool)
{
    if (pool) {
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemPoolTrimTo(pool, 0));
    }
}

template <typename T>
inline void s_malloc(StreamingStats& s, T*& out, size_t bytes, char const* reason)
{
    // Zero-byte requests come from sizing queries that returned 0,
    // which downstream callers honour as "skip this alloc" only by
    // accident — cudaMalloc(0) is implementation-defined and on some
    // driver versions returns cudaErrorInvalidValue rather than a
    // valid empty pointer. Surface the actual upstream cause instead
    // of triggering the misleading "Card likely too small" path.
    if (bytes == 0) {
        throw std::runtime_error(
            std::string("internal: s_malloc('") + reason + "') called with "
            "bytes=0 — an upstream sizing query returned 0 (count=0). "
            "Run the parity tests on this device to localise the kernel "
            "that produced no output.");
    }
    if (s.cap && !vram_fits(s.cap, s.live, bytes)) {
        throw std::runtime_error(
            std::string("streaming VRAM cap: phase=") + s.phase +
            " alloc=" + reason +
            " live=" + fmt_alloc_bytes(s.live) +
            " + new=" + fmt_alloc_bytes(bytes) +
            " would exceed cap=" + fmt_alloc_bytes(s.cap));
    }
    void* p = nullptr;
    bool use_async = s.pool != nullptr;
    auto physical_live = [&] { return s_pool_reserved_now(s.pool) + s.raw_live; };

    // Would the pool still fit in our budget? Its reservation is what occupies
    // the card, and it runs well above what we asked for: the big-block tiers
    // churn unequal buffers (2080 MB, 1040 MB, ...), a cached block cannot
    // serve a differently-sized request, so the pool reserves fresh memory and
    // the dead cache compounds — 3174 MB over the logical peak on plain at
    // k=28, 3184 MB on compact, against 8 MB on minimal and 24 MB on tiny,
    // whose uniform slices it can recycle. That surplus cannot be capped by
    // the release threshold (it only fires at synchronize, after the peak is
    // already set) nor reliably reclaimed by trimming (pool backing is
    // released only when an entire chunk is free, so one live allocation pins
    // the chunk). So do not try to bound the pool — just decline to use it
    // once it no longer fits, and take the exact memory instead.
    if (use_async && !vram_fits(s.budget, physical_live(), bytes)) {
        s_trim_async_pool(s.pool);
        if (!vram_fits(s.budget, physical_live(), bytes)) {
            use_async = false;
        }
    }

    if (!vram_fits(s.budget, physical_live(), bytes))
        throw std::runtime_error("CUDA pool reservation plus allocation exceeds the tier budget");

    cudaError_t err = use_async
        ? cudaMallocFromPoolAsync(&p, bytes, s.pool, nullptr)
        : cudaMalloc(&p, bytes);

    if (err == cudaErrorMemoryAllocation && use_async) {
        // The pool has run out and will not surrender its cache. Hand the
        // pages back and take exactly what we need.
        cudaGetLastError();   // clear the failed-allocation error
        s_trim_async_pool(s.pool);
        err = cudaMalloc(&p, bytes);
        use_async = false;
    }
    if (s.verbose && !use_async && s.pool) {
        std::fprintf(stderr,
            "[stream %-8s] pool over budget — exact alloc: want=%.0f MB "
            " reserved=%.0f  raw=%.0f  budget=%.0f\n",
            s.phase, bytes / 1048576.0, s_pool_reserved_now(s.pool) / 1048576.0,
            s.raw_live / 1048576.0, s.budget / 1048576.0);
    }
    if (err != cudaSuccess) {
        throw CudaError(err, std::string(use_async ? "cudaMallocFromPoolAsync(" : "cudaMalloc(") + reason +
            "), phase=" + s.phase + " requested=" + fmt_alloc_bytes(bytes) + " live=" + fmt_alloc_bytes(s.live));
    }
    try { s.sizes.emplace(p, StreamingStats::Allocation{bytes, use_async}); }
    catch (...) {
        release_gpu_memory("CUDA streaming device buffer", bytes, &GpuCleanupCharges::device,
            [&] { CHECK(use_async ? cudaFreeAsync(p, nullptr) : cudaFree(p)); }, true);
        throw;
    }
    out = static_cast<T*>(p);
    if (!use_async) s.raw_live += bytes;
    s.phys_peak = std::max(s.phys_peak, physical_live());
    s.live += bytes;
    if (s.live > s.peak) s.peak = s.live;
    if (s.phys_peak > s.budget)
        throw std::runtime_error("CUDA allocation reservation exceeded the tier budget");
    if (s.verbose) {
        std::fprintf(stderr,
            "[stream %-8s] +%7.2f MB  %-20s  live=%8.2f  peak=%8.2f\n",
            s.phase, bytes / 1048576.0, reason,
            s.live / 1048576.0, s.peak / 1048576.0);
    }
}

template <typename T>
inline void s_free(StreamingStats& s, T*& ptr)
{
    if (!ptr) return;
    auto* raw = std::exchange(ptr, nullptr);
    auto const allocation = s.sizes.extract(raw);
    if (allocation.empty()) throw std::logic_error("Unknown CUDA streaming device allocation");
    auto const [freed, async] = allocation.mapped();
    checked_gpu_free(freed, &GpuCleanupCharges::device,
        [&] { CHECK(async ? cudaFreeAsync(raw, nullptr) : cudaFree(raw)); });
    if (!async) s.raw_live -= freed;
    s.live -= freed;
    if (s.verbose) {
        std::fprintf(stderr, "[stream %-8s] -%7.2f MB  %-20s  live=%8.2f  peak=%8.2f\n",
            s.phase, freed / 1048576.0, "(free)", s.live / 1048576.0, s.peak / 1048576.0);
    }
}

// Reorder metadata with the keys when both columns are still on the
// device. Allocate the second side for the actual count. On a full T1
// the index sort below can still fit when the larger CUB scratch cannot.
bool direct_streaming_t1(StreamingStats& stats, uint64_t peak, int k, uint64_t count,
                         uint32_t*& keys, uint64_t*& meta, uint32_t*& sorted_keys, uint64_t*& sorted_meta,
                         cudaStream_t stream)
{
    size_t bytes = 0;
    cub::DoubleBuffer<uint32_t> dk(keys, nullptr);
    cub::DoubleBuffer<uint64_t> dv(meta, nullptr);
    CHECK(radix_sort_pairs(nullptr, bytes, dk, dv, count, 0, k, stream));
    if (!vram_fits(peak, stats.live, bytes + count * (sizeof(uint32_t) + sizeof(uint64_t)))) return false;

    void* scratch = nullptr;
    s_malloc(stats, sorted_keys, count * sizeof(uint32_t), "T1 sorted keys");
    s_malloc(stats, sorted_meta, count * sizeof(uint64_t), "T1 sorted metadata");
    s_malloc(stats, scratch, bytes, "T1 sort scratch");
    dk = cub::DoubleBuffer<uint32_t>(keys, sorted_keys);
    dv = cub::DoubleBuffer<uint64_t>(meta, sorted_meta);
    CHECK(radix_sort_pairs(scratch, bytes, dk, dv, count, 0, k, stream));
    if (dk.Current() == keys) std::swap(keys, sorted_keys);
    if (dv.Current() == meta) std::swap(meta, sorted_meta);
    s_free(stats, scratch);
    s_free(stats, keys);
    s_free(stats, meta);
    return true;
}

// Sanity-check t1_count after T1 match. Healthy plots produce ~2^k
// entries; anything below total_xs/64 (= 2^(k-6)) — let alone literal
// zero — points at kernel correctness on the device, not a VRAM
// shortfall. Surfaces a clear diagnostic instead of letting downstream
// sort-scratch alloc fail with the misleading "Card likely too small"
// message — the same defensive check carried by main's GpuPipeline.cpp
// for parity across branches.
inline void validate_t1_count(uint64_t t1_count, int k)
{
    uint64_t const min_plausible = (1ULL << k) >> 6;
    if (t1_count >= min_plausible) return;

    throw std::runtime_error(
        "T1 match produced " + std::to_string(t1_count) + " entries "
        "(expected ~2^" + std::to_string(k) + " = " +
        std::to_string(1ULL << k) + " for k=" + std::to_string(k) +
        "). This indicates a kernel correctness issue on the device, "
        "not a VRAM shortfall. Build the parity tests via cmake and "
        "verify on this device: aes_parity, xs_parity, t1_parity, "
        "t2_parity, t3_parity.");
}

// =====================================================================
// Stable merge for the bounded-run radix fallback. Earlier runs win ties,
// preserving the same original row indices as a full-range CUB sort.
//
// Algorithm: per-thread binary merge-path (Odeh/Green/Bader). Each output
// position p independently locates the path partition (i, j) with
// i + j = p such that A[i-1] <= B[j] and B[j-1] < A[i], then emits
// A[i] or B[j] — whichever is smaller, with A winning ties.
//
// =====================================================================
template <typename K, typename V>
__global__ void merge_pairs_stable_2way(
    K const* __restrict__ A_keys, V const* __restrict__ A_vals, uint64_t nA,
    K const* __restrict__ B_keys, V const* __restrict__ B_vals, uint64_t nB,
    K* __restrict__ out_keys, V* __restrict__ out_vals, uint64_t total)
{
    uint64_t p = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (p >= total) return;

    // i in [max(0, p-nB), min(p, nA)]. Upper-biased midpoint so the loop
    // converges to `lo = i` (not lo = i+1), letting us index A[i-1]
    // unconditionally inside the body.
    uint64_t lo = (p > nB) ? (p - nB) : 0;
    uint64_t hi = (p < nA) ? p : nA;
    while (lo < hi) {
        uint64_t i = lo + (hi - lo + 1) / 2;  // i in [lo+1, hi]
        uint64_t j = p - i;
        K a_prev = A_keys[i - 1];
        K b_here = (j < nB) ? B_keys[j] : K(~K(0));
        if (a_prev > b_here) {
            hi = i - 1;       // consumed too many from A
        } else {
            lo = i;
        }
    }
    uint64_t i = lo;
    uint64_t j = p - i;

    bool take_a;
    if (i >= nA)      take_a = false;
    else if (j >= nB) take_a = true;
    else              take_a = A_keys[i] <= B_keys[j];  // A wins ties → stable

    if (take_a) {
        out_keys[p] = A_keys[i];
        out_vals[p] = A_vals[i];
    } else {
        out_keys[p] = B_keys[j];
        out_vals[p] = B_vals[j];
    }
}

// A successful sort either leaves Xs packed in rows, or parks match
// keys on the host and turns the old device key column into indices.
bool indexed_k28(StreamingStats& stats, uint64_t peak, uint32_t* keys, uint64_t* rows,
                  uint32_t* host_keys, uint32_t count, cudaStream_t stream)
{
    size_t bytes = 0;
    bool sorted = false;
    CHECK(launch_indexed_k28_sort(nullptr, bytes, nullptr, nullptr, nullptr, count, sorted, stream));
    if (!bytes || !vram_fits(peak, stats.live, bytes)) return false;
    void* temp = nullptr;
    s_malloc(stats, temp, bytes, "indexed sort scratch");
    CHECK(launch_indexed_k28_sort(temp, bytes, keys, rows, host_keys, count, sorted, stream));
    s_free(stats, temp);
    return sorted;
}

bool indexed_match(StreamingStats& stats, uint64_t peak, uint32_t*& keys, uint32_t*& indices,
                   uint32_t* host_keys, uint32_t count, cudaStream_t stream)
{
    if (count < 2 || !vram_fits(peak, stats.live, count * sizeof(uint64_t))) return false;
    uint64_t* rows = nullptr;
    s_malloc(stats, rows, count * sizeof(uint64_t), "indexed match rows");
    bool const done = indexed_k28(stats, peak, keys, rows, host_keys, count, stream);
    if (done) indices = std::exchange(keys, nullptr);
    s_free(stats, rows);
    return done;
}

// Keep sorted match_info and its original row indices in whichever columns
// CUB selected. A single stable full-range sort needs no merge. On toolkits
// where its queried scratch exceeds the tier's floor, sort bounded runs and
// merge them through the same four columns.
void sort_streaming_match_info(StreamingStats& stats, uint64_t tier_peak, int k, uint64_t count,
                              uint32_t*& match_info, uint32_t*& indices, unsigned bounded_runs,
                              cudaStream_t stream)
{
    auto scratch_bytes = [&](uint64_t rows) {
        cub::DoubleBuffer<uint32_t> keys(nullptr, nullptr), values(nullptr, nullptr);
        size_t bytes = 0;
        CHECK(radix_sort_pairs(nullptr, bytes, keys, values, rows, 0, k, stream));
        return bytes;
    };
    if (!count) return;
    auto const column_bytes = count * sizeof(uint32_t);
    auto bytes = scratch_bytes(count);
    uint64_t rows = count;
    if (!vram_fits(tier_peak, stats.live, 3 * column_bytes + bytes)) {
        rows = (count + bounded_runs - 1) / bounded_runs;
        bytes = scratch_bytes(rows);
    }

    uint32_t* other_keys = nullptr;
    uint32_t* other_indices = nullptr;
    void* scratch = nullptr;
    s_malloc(stats, other_keys, column_bytes, "alternate match_info");
    s_malloc(stats, indices, column_bytes, "match indices");
    s_malloc(stats, other_indices, column_bytes, "alternate match indices");
    s_malloc(stats, scratch, bytes, "match radix scratch");
    constexpr unsigned threads = 256;
    auto blocks = [](uint64_t n) { return unsigned((n + threads - 1) / threads); };
    init_u32_identity<<<blocks(count), threads, 0, stream>>>(indices, count);
    CHECK(cudaGetLastError());
    for (uint64_t start = 0; start < count; start += rows) {
        auto const n = std::min(rows, count - start);
        cub::DoubleBuffer<uint32_t> keys(match_info + start, other_keys + start);
        cub::DoubleBuffer<uint32_t> values(indices + start, other_indices + start);
        size_t available = bytes;
        CHECK(radix_sort_pairs(scratch, available, keys, values, n, 0, k, stream));
        if (rows == count) {
            if (keys.Current() != match_info) std::swap(match_info, other_keys);
            if (values.Current() != indices) std::swap(indices, other_indices);
        } else {
            if (keys.Current() != match_info + start)
                CHECK(cudaMemcpyAsync(match_info + start, keys.Current(), n * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream));
            if (values.Current() != indices + start)
                CHECK(cudaMemcpyAsync(indices + start, values.Current(), n * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream));
        }
    }
    s_free(stats, scratch);
    for (uint64_t width = rows; width < count; width *= 2) {
        for (uint64_t start = 0; start < count; start += 2 * width) {
            auto const mid = std::min(start + width, count);
            auto const end = std::min(mid + width, count);
            merge_pairs_stable_2way<<<blocks(end - start), threads, 0, stream>>>(
                match_info + start, indices + start, mid - start, match_info + mid, indices + mid, end - mid,
                other_keys + start, other_indices + start, end - start);
            CHECK(cudaGetLastError());
        }
        std::swap(match_info, other_keys);
        std::swap(indices, other_indices);
    }
    s_free(stats, other_keys);
    s_free(stats, other_indices);
}

} // namespace

namespace {
// Timing events remain owned if a kernel or copy fails partway through a plot.
struct CudaTimingEvents {
    std::vector<cudaEvent_t> events;

    cudaEvent_t event() {
        events.emplace_back(nullptr);
        CHECK(cudaEventCreate(&events.back()));
        return events.back();
    }
    ~CudaTimingEvents() {
        for (auto event : events) if (event) {
            auto const status = cudaEventDestroy(event);
            if (status != cudaSuccess)
                std::fprintf(stderr, "CUDA timing event cleanup failed: %s (status %d)\n",
                    cuda_error_description(status), static_cast<int>(status));
        }
    }
};
struct CudaCopy {
    cudaStream_t stream;
    void wait_and_throw() { CHECK(cudaStreamSynchronize(stream)); }
};
void drain_fragments(GpuFragmentSink const& sink, uint64_t const* source, uint64_t count, cudaStream_t stream)
{
    sink.drain_overlapped(count, [&](std::span<uint64_t> tile, uint64_t offset) {
        CHECK(cudaMemcpyAsync(tile.data(), source + offset, tile.size_bytes(), cudaMemcpyDeviceToHost, stream));
        return CudaCopy{stream};
    }, [&] { CHECK(cudaStreamSynchronize(stream)); });
}

template<class F>
__global__ void apply_rows(uint32_t n, F fn)
{
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) fn(i);
}

template<class Op>
__global__ void scatter_rows(uint32_t count, Op op)
{
    __shared__ uint32_t slots[16];
    auto const lane = threadIdx.x;
    auto const i = blockIdx.x * blockDim.x + lane;
    if (lane < 16) slots[lane] = 0;
    __syncthreads();
    uint32_t bin = 0, index = 0;
    if (i < count) {
        bin = op.bin(i);
        if constexpr (requires { op.weight(i); }) index = atomicAdd(slots + bin, op.weight(i));
        else index = atomicAdd(slots + bin, 1u);
    }
    __syncthreads();
    if (lane < 16) slots[lane] = atomicAdd(op.counts + lane, slots[lane]);
    __syncthreads();
    if (i < count) op.store(i, bin, slots[bin] + index);
}

template<class F>
__global__ void hash_replay_rows(uint32_t count, F fn)
{
    XCHPLOT2_AES_SMEM_DECL(tables);
    XCHPLOT2_AES_SMEM_LOAD(tables);
    __syncthreads();
    auto const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) fn(i, tables);
}

struct ReplayCounter {
    static POS2_DEVICE_INLINE uint32_t add_word(uint32_t* address, uint32_t value)
    {
        return atomicAdd(address, value);
    }
};

template<class Begin, class End>
struct ResidentDevice {
    using Counter = ReplayCounter;
    GpuPipelineConfig const& cfg;
    cudaStream_t stream;
    Begin& start;
    End& finish;
    uint64_t* counter;
    void* scratch;
    size_t bytes;
    size_t prefix;
    int phase = -1;
    resident::SharedWriter writer{};
    cudaStream_t download = nullptr;
    cudaEvent_t previous_copy = nullptr;

    void end() { finish(phase); phase = -1; }
    void begin(char const* name)
    {
        if (phase >= 0) end();
        if (plot_runtime_options().gpu_trace) std::fprintf(stderr, "[resident] %s\n", name);
        phase = start(name);
    }
    uint32_t target_bits() const { return 26 - cfg.strength; }
    void read(void* dst, void const* src, size_t n)
    {
        CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));
    }
    void write(void* dst, void const* src, size_t n)
    {
        CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
    }
    void copy(void* dst, void const* src, size_t n)
    {
        if (n) CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, stream));
    }
    void finish_download()
    {
        if (download) CHECK(cudaStreamSynchronize(download));
    }
    void download_band(void* dst, void const* src, size_t n)
    {
        if (!download) return copy(dst, src, n);
        // The previous download and this producer used disjoint buffers.
        // Finish both before handing over the next page or sorted band.
        CHECK(cudaStreamSynchronize(stream));
        finish_download();
        CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, download));
    }
    void zero(void* dst, size_t n) { CHECK(cudaMemsetAsync(dst, 0, n, stream)); }
    template<class F>
    void apply(uint32_t n, F fn)
    {
        if (!n) return;
        apply_rows<<<(n + 255) / 256, 256, 0, stream>>>(n, fn);
        CHECK(cudaGetLastError());
    }
    template<class F>
    void hash_rows(uint32_t count, F fn)
    {
        hash_replay_rows<<<(count + 255) / 256, 256, 0, stream>>>(count, fn);
        CHECK(cudaGetLastError());
    }
    template<class Op>
    void scatter(uint32_t count, Op op)
    {
        if (!count) return;
        scatter_rows<<<(count + 255) / 256, 256, 0, stream>>>(count, op);
        CHECK(cudaGetLastError());
    }
    void generate(uint32_t* keys, uint32_t* values, uint32_t start, uint32_t length)
    {
        CHECK(launch_xs_gen_range(cfg.plot_id.data(), cfg.k, false, start, start + length, keys, values, stream));
    }
    uint64_t* sort_words(uint64_t* in, uint64_t* out, uint32_t n, int bits)
    {
        size_t space = bytes - prefix;
        cub::DoubleBuffer<uint64_t> keys(in, out);
        CHECK(radix_sort_keys(static_cast<uint8_t*>(scratch) + prefix, space, keys,
                                             n, 0, bits, stream));
        return keys.Current();
    }
    void prepare_first(uint64_t* src, uint32_t count)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        select_match_index(p, bytes);
        size_t space = bytes;
        CHECK(launch_t1_match_prepare(p, reinterpret_cast<XsCandidateGpu*>(src), count,
                                      counter, scratch, &space, stream));
    }
    uint64_t first_range(uint64_t* src, uint64_t n, uint64_t* meta, uint32_t* mi, uint32_t cap,
                         uint32_t bucket, uint32_t width = 1, std::span<uint32_t const> left_xs = {},
                         bool reuse_targets = false)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        p.left_rows = uint32_t(left_xs.size());
        select_match_index(p, bytes);
        zero(counter, sizeof(*counter));
        CHECK(launch_t1_match_range(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(src), n,
                                    meta, mi, counter, cap, scratch, bucket, bucket + width, stream, left_xs.data(), reuse_targets));
        return read_match_count(counter, stream);
    }
    void xs(uint64_t* b, uint64_t* a, uint32_t cap)
    {
        auto* in = reinterpret_cast<uint32_t*>(b);
        auto* out = reinterpret_cast<uint32_t*>(a);
        uint64_t const n = 1u << cfg.k;
        CHECK(launch_xs_gen(cfg.plot_id.data(), cfg.k, false, in, in + cap, stream));
        if (previous_copy) CHECK(cudaStreamWaitEvent(stream, previous_copy, 0));
        cub::DoubleBuffer<uint32_t> keys(in, out), values(in + cap, out + cap);
        size_t space = bytes;
        CHECK(radix_sort_pairs(scratch, space, keys, values, n, 0, cfg.k, stream));
        CHECK(launch_xs_pack(keys.Current(), values.Current(), reinterpret_cast<XsCandidateGpu*>(keys.Alternate()), n, stream));
        if (keys.Alternate() != in) copy(b, a, n * sizeof(uint64_t));
    }
    uint64_t first(uint64_t* b, uint64_t* a, uint32_t* k, uint32_t cap)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        select_match_index(p, bytes);
        size_t space = bytes;
        CHECK(launch_t1_match(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(b), 1u << cfg.k,
                              a, k, counter, cap, scratch, &space, stream));
        auto const count = read_match_count(counter, stream);
        validate_t1_count(count, cfg.k);
        return count;
    }
    uint64_t first_by_section(uint64_t* b, uint64_t* a, uint32_t* k, uint32_t cap, uint32_t* counts)
    {
        // T2 already reads its metadata in four fixed sections. Emit T1
        // there and sort the low bits locally, avoiding a table-wide gather.
        auto p = make_t1_params(cfg.k, cfg.strength);
        select_match_index(p, bytes);
        if (p.k != 28 || p.strength != 2 || !p.exact_index) return 0;
        constexpr uint32_t sections = 4;
        auto const stride = cap / sections;
        auto const bits = p.k - p.num_section_bits;
        cub::DoubleBuffer<uint32_t> probe_keys(nullptr, nullptr);
        cub::DoubleBuffer<uint64_t> probe_values(nullptr, nullptr);
        size_t space = 0;
        CHECK(radix_sort_pairs(nullptr, space, probe_keys, probe_values, stride, 0, bits, stream));
        if (space > bytes) return 0;

        prepare_first(b, 1u << p.k);
        // T2 will clear its scatter counters after this sort. Xs in B
        // remain intact for an ordinary retry if a section is too large.
        auto* counters = reinterpret_cast<uint64_t*>(counts);
        std::array<uint64_t, sections> sizes;
        zero(counters, sizeof(sizes));
        CHECK(launch_t1_match_range(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(b),
                                    1u << p.k, a, k, counters, stride, scratch, 0,
                                    1u << (p.num_section_bits + p.num_match_key_bits),
                                    stream, nullptr, false, T1Output::by_section));
        read(sizes.data(), counters, sizeof(sizes));
        uint64_t total = 0;
        for (auto n : sizes) {
            if (n > stride) return 0;
            total += n;
        }
        validate_t1_count(total, cfg.k);

        begin("T1 sort");
        // B now holds a temporary section of metadata in the first
        // half and the contiguous key stream for T2 in the second.
        auto* packed = reinterpret_cast<uint32_t*>(b) + cap;
        auto* dest = packed;
        for (uint32_t i = 0; i < sections; ++i) {
            auto const n = sizes[i];
            if (!n) continue;
            auto* meta = a + i * stride;
            cub::DoubleBuffer<uint32_t> keys(k + i * stride, dest);
            cub::DoubleBuffer<uint64_t> values(meta, b);
            space = bytes;
            CHECK(radix_sort_pairs(scratch, space, keys, values, n, 0, bits, stream));
            if (keys.Current() != dest) copy(dest, keys.Current(), n * sizeof(uint32_t));
            if (values.Current() != meta) copy(meta, values.Current(), n * sizeof(uint64_t));
            dest += n;
        }
        copy(k, packed, total * sizeof(uint32_t));
        return total;
    }
    bool indexed(uint32_t* k, uint64_t* b, uint64_t n, std::span<uint64_t> alternate = {})
    {
        size_t space = bytes;
        bool sorted = false;
        CHECK(launch_indexed_k28_sort(scratch, space, k, b, nullptr, n, sorted, stream, alternate));
        return sorted;
    }
    void prepare(uint32_t* k, uint64_t n)
    {
        auto p = make_t2_params(cfg.k, cfg.strength);
        select_match_index(p, bytes);
        size_t space = bytes;
        CHECK(launch_t2_match_prepare(cfg.plot_id.data(), p, k, n, counter, scratch, &space, stream));
    }
    void begin_matches() { zero(counter, sizeof(*counter)); }
    uint64_t match_count() { return read_match_count(counter, stream); }
    void second(uint64_t* l, uint64_t lo, uint64_t* r, uint32_t* keys, uint64_t ro,
                    uint64_t* meta, uint32_t* mi, uint32_t* x, uint32_t cap, uint32_t first, uint32_t last,
                    uint32_t left_rows = 0, bool reuse_targets = false)
    {
        auto p = make_t2_params(cfg.k, cfg.strength);
        p.left_rows = left_rows;
        select_match_index(p, bytes);
        CHECK(launch_t2_match_section_pair_split_range(cfg.plot_id.data(), p, l, lo, r, keys, ro,
              meta, mi, x, counter, cap, scratch, first, last, stream, reuse_targets));
    }
    uint32_t* sort(uint32_t* in, uint32_t* out, uint32_t stride, uint32_t n)
    {
        size_t space = bytes - prefix;
        cub::DoubleBuffer<uint32_t> keys(in, out), values(in + stride, out + stride);
        CHECK(radix_sort_pairs(static_cast<uint8_t*>(scratch) + prefix, space, keys,
                                              values, n, 0, 24, stream));
        return keys.Current();
    }
    resident::SortedRight sort_packed(resident::Right right, uint64_t* raw, uint64_t* out,
                                      uint64_t* spare, uint32_t tile, uint32_t n)
    {
        // The high four key bits already selected this bin. Sort the
        // remaining 24 with the X bits attached and metadata alongside.
        cub::DoubleBuffer<uint64_t> probe_keys(nullptr, nullptr), probe_values(nullptr, nullptr);
        size_t space = 0;
        CHECK(radix_sort_pairs(nullptr, space, probe_keys, probe_values, n, 32, 56, stream));
        if (space > bytes - prefix) return {};
        cub::DoubleBuffer<uint64_t> keys(raw, out), values(raw + tile, spare);
        apply(n, resident::PackRight{right, raw, raw + tile});
        CHECK(radix_sort_pairs(static_cast<uint8_t*>(scratch) + prefix, space, keys, values, n, 32, 56, stream));
        // Unpack into the unused value buffer. The match can then write
        // to out regardless of which side holds the sorted keys.
        auto* sorted = reinterpret_cast<uint32_t*>(values.Alternate());
        unpack_match_keys<<<(n + 255) / 256, 256, 0, stream>>>(keys.Current(), sorted, sorted + tile, n);
        CHECK(cudaGetLastError());
        return {values.Current(), sorted + tile, sorted};
    }
    void third(uint64_t* l, uint32_t* lx, uint64_t lo, uint64_t* r, uint32_t* rx,
                   uint32_t* keys, uint64_t ro, uint64_t* out, uint32_t cap, uint32_t first, uint32_t last,
                    uint32_t left_rows = 0, bool reuse_targets = false)
    {
        auto p = make_t3_params(cfg.k, cfg.strength);
        p.left_rows = left_rows;
        select_match_index(p, bytes);
        CHECK(launch_t3_match_section_pair_split_range(cfg.plot_id.data(), p, l, lx, lo, r, rx, keys, ro,
            reinterpret_cast<T3PairingGpu*>(out), counter, cap, scratch, first, last, stream, reuse_targets));
    }
};

GpuPipelineResult run_gpu_pipeline_impl(GpuPipelineConfig const& cfg, GpuBufferPool& pool, int pinned_index,
    std::function<int()> const& acquire_pinned, GpuFragmentSink const* sink, GpuDeviceFragmentOutput const* output)
{
    if (cfg.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    validate_plot_parameters(cfg.k, cfg.strength);
    if (pool.k != cfg.k || pool.strength != cfg.strength
        || pool.testnet != cfg.testnet)
    {
        throw std::runtime_error(
            "GpuBufferPool was sized for different (k, strength, testnet)");
    }
    if (pinned_index < 0 || pinned_index >= GpuBufferPool::kNumPinnedBuffers) {
        throw std::runtime_error(
            "pinned_index must be in [0, GpuBufferPool::kNumPinnedBuffers)");
    }

    uint64_t const total_xs = pool.total_xs;
    uint64_t const cap      = pool.cap;

    constexpr int kThreads = 256;
    auto blocks = [&](uint64_t n) {
        return unsigned((n + kThreads - 1) / kThreads);
    };

    cudaStream_t stream = nullptr; // default stream

    auto* storage = static_cast<uint32_t*>(pool.d_storage);
    auto* pair_a = static_cast<uint32_t*>(pool.d_pair_a);
    auto* pair_b = static_cast<uint32_t*>(pool.d_pair_b);
    auto* d_frags_out = reinterpret_cast<uint64_t*>(pair_b);
    auto* d_count = pool.d_counter;
    auto* d_sort_scratch = pool.d_sort_scratch;
    uint64_t* h_pinned_t3 = nullptr;

    // ---- profiling: cudaEvent helpers ----
    struct PhaseTimer {
        cudaEvent_t start, stop;
        cudaStream_t stream;
        std::string label;
    };
    CudaTimingEvents timers;
    std::vector<PhaseTimer> phases;
    auto begin_phase = [&](char const* label, cudaStream_t phase_stream = nullptr) -> int {
        if (!cfg.profile) return -1;
        PhaseTimer pt;
        pt.label = label;
        pt.stream = phase_stream;
        pt.start = timers.event();
        pt.stop = timers.event();
        CHECK(cudaEventRecord(pt.start, pt.stream));
        phases.push_back(pt);
        return int(phases.size()) - 1;
    };
    auto end_phase = [&](int idx) {
        if (!cfg.profile || idx < 0) return;
        CHECK(cudaEventRecord(phases[idx].stop, phases[idx].stream));
    };
    auto report_phases = [&]() {
        if (!cfg.profile) return;
        std::fprintf(stderr, "=== gpu_pipeline phase breakdown ===\n");
        float total_ms = 0;
        for (auto& pt : phases) {
            float ms = 0;
            CHECK(cudaEventSynchronize(pt.stop));
            CHECK(cudaEventElapsedTime(&ms, pt.start, pt.stop));
            std::fprintf(stderr, "  %-30s %8.2f ms\n", pt.label.c_str(), ms);
            total_ms += ms;
        }
        std::fprintf(stderr, "  %-30s %8.2f ms\n", "TOTAL device time:", total_ms);
    };

    // A dedicated output can double as the alternate packed-key buffer.
    auto* const dedicated = static_cast<uint64_t*>(pool.d_frags_dedicated);
    // Only the radix sort needs B. Xs generation writes A and can already
    // start while the preceding member transfers from B to pinned memory.
    auto const previous_copy = pool.copy_stream && !dedicated
        ? static_cast<cudaEvent_t>(pool.e_d2h_done) : nullptr;
    auto* d_t3 = reinterpret_cast<T3PairingGpu*>(pair_a);
    uint64_t t1_count, t2_count, t3_count;
    bool packed = false;
    if (pool.storage_bytes == cap * sizeof(uint32_t)) {
        auto const prefix = resident_index_prefix(cfg.strength);
        auto const index_size = pool.sort_scratch_bytes - resident::scatter_bytes(4);
        ResidentDevice<decltype(begin_phase), decltype(end_phase)> device{
            cfg, stream, begin_phase, end_phase, d_count, d_sort_scratch, index_size, prefix};
        auto* counts = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_sort_scratch) + index_size);
        device.previous_copy = previous_copy;
        auto const rows = resident::match(device, d_frags_out, reinterpret_cast<uint64_t*>(pair_a),
                                          storage, cap, 1u << cfg.strength,
                                          static_cast<uint64_t*>(d_sort_scratch), counts);
        t1_count = rows.first;
        t2_count = rows.second;
        t3_count = rows.third;
    } else {
        auto* d_xs = reinterpret_cast<XsCandidateGpu*>(storage);
        auto* d_meta = reinterpret_cast<uint64_t*>(pair_a);
        auto* d_t1_mi = storage + 2 * cap;
        auto* d_t1_meta_sorted = reinterpret_cast<uint64_t*>(pair_b);
        auto* d_t1_mi_sorted = d_t1_mi;
        auto* d_t2_xbits = storage;
        auto* d_t2_mi = storage + cap;
        // ---------- Phase Xs ----------
        int const p_gen = begin_phase("Xs gen (g_x)");
        // Generation, radix sort and pack share the default stream. Both
        // CUB sides are already allocated and separate from the packed Xs.
        CHECK(launch_xs_gen(cfg.plot_id.data(), cfg.k, cfg.testnet, pair_a, pair_a + cap, stream));
        end_phase(p_gen);
        int const p_xs_sort = begin_phase("Xs sort");
        {
            if (previous_copy) CHECK(cudaStreamWaitEvent(stream, previous_copy, 0));
            cub::DoubleBuffer<uint32_t> keys(pair_a, pair_b);
            cub::DoubleBuffer<uint32_t> values(pair_a + cap, pair_b + cap);
            size_t sort_bytes = pool.sort_scratch_bytes;
            CHECK(radix_sort_pairs(d_sort_scratch, sort_bytes, keys, values,
                                                  total_xs, 0, cfg.k, stream));
            end_phase(p_xs_sort);
            int const p_pack = begin_phase("Xs pack");
            CHECK(launch_xs_pack(keys.Current(), values.Current(), d_xs, total_xs, stream));
            end_phase(p_pack);
        }

        // ---------- Phase T1 ----------
        auto t1p = make_t1_params(cfg.k, cfg.strength);
        select_match_index(t1p, std::max<size_t>(pool.sort_scratch_bytes, cap * sizeof(uint32_t)));
        size_t t1_temp_bytes = 0;
        CHECK(launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                              nullptr, nullptr, d_count, cap,
                              nullptr, &t1_temp_bytes));
        // Packed Xs and the T1 keys fill storage. B is idle until T1 sort
        // and can hold the index if the radix workspace is smaller.
        void* d_t1_index = d_sort_scratch;
        if (t1_temp_bytes > pool.sort_scratch_bytes) {
            if (t1_temp_bytes > cap * sizeof(uint32_t)) throw std::logic_error("CUDA T1 index exceeds pooled workspace");
            d_t1_index = pair_b;
        }
        int p_t1 = begin_phase("T1 match");
        CHECK(launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                              d_meta, d_t1_mi, d_count, cap,
                              d_t1_index, &t1_temp_bytes, stream));
        end_phase(p_t1);

        // A pageable read can hold up launches on the output thread while
        // it waits for the match. The count must be ready before the sort.
        auto* const pinned_count = output ? output->pinned_count : nullptr;
        t1_count = read_match_count(d_count, stream, pinned_count);
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        validate_t1_count(t1_count, cfg.k);
        // A compact transfer often completes during T1. Let the controller
        // start hashing it now, without waiting for a busy slot.
        if (output && output->pack && output->try_release) output->try_release(output->context);


        // Xs is dead. Its first column can hold alternate keys, the
        // second can hold CUB scratch, and B can receive metadata directly.
        int p_t1_sort = begin_phase("T1 sort");
        cub::DoubleBuffer<uint32_t> t1_keys(d_t1_mi, storage);
        cub::DoubleBuffer<uint64_t> t1_values(d_meta, d_t1_meta_sorted);
        size_t t1_bytes = 0;
        if (cfg.k == 28)
            CHECK(radix_sort_pairs(nullptr, t1_bytes, t1_keys, t1_values,
                                                  t1_count, 0, cfg.k, stream));
        if (t1_bytes && t1_bytes <= cap * sizeof(uint32_t)) {
            CHECK(radix_sort_pairs(storage + cap, t1_bytes, t1_keys, t1_values,
                                                  t1_count, 0, cfg.k, stream));
            d_t1_mi_sorted = t1_keys.Current();
            d_t2_xbits = t1_keys.Alternate();
            if (t1_values.Current() != d_t1_meta_sorted)
                CHECK(cudaMemcpyAsync(d_t1_meta_sorted, t1_values.Current(), t1_count * sizeof(uint64_t),
                                      cudaMemcpyDeviceToDevice, stream));
        } else {
            init_u32_identity<<<blocks(t1_count), kThreads, 0, stream>>>(storage, t1_count);
            CHECK(cudaGetLastError());
            cub::DoubleBuffer<uint32_t> dk(d_t1_mi, pair_b);
            cub::DoubleBuffer<uint32_t> dv(storage, storage + cap);
            size_t sort_bytes = pool.sort_scratch_bytes;
            CHECK(radix_sort_pairs(d_sort_scratch, sort_bytes, dk, dv,
                                                  t1_count, 0, cfg.k, stream));

            // B will receive metadata. Preserve the sorted keys first if CUB
            // left them in the alternate column in B.
            if (dk.Current() != d_t1_mi_sorted)
                CHECK(cudaMemcpyAsync(d_t1_mi_sorted, dk.Current(), t1_count * sizeof(uint32_t),
                                      cudaMemcpyDeviceToDevice, stream));
            gather_u64<<<blocks(t1_count), kThreads, 0, stream>>>(
                d_meta, dv.Current(), d_t1_meta_sorted, t1_count);
            CHECK(cudaGetLastError());
        }
        end_phase(p_t1_sort);

        // ---------- Phase T2 ----------
        auto t2p = make_t2_params(cfg.k, cfg.strength);
        select_match_index(t2p, pool.sort_scratch_bytes);
        size_t t2_temp_bytes = 0;
        CHECK(launch_t2_match(cfg.plot_id.data(), t2p, nullptr, nullptr, t1_count,
                              nullptr, nullptr, nullptr, d_count, cap,
                              nullptr, &t2_temp_bytes));
        int p_t2 = begin_phase("T2 match");
        CHECK(launch_t2_match(cfg.plot_id.data(), t2p, d_t1_meta_sorted, d_t1_mi_sorted, t1_count,
                              d_meta, d_t2_mi, d_t2_xbits, d_count, cap,
                              d_sort_scratch, &t2_temp_bytes, stream));
        end_phase(p_t2);

        t2_count = read_match_count(d_count, stream, pinned_count);
        if (t2_count > cap) throw std::runtime_error("T2 overflow");

        int p_t2_sort = begin_phase("T2 sort");
        uint32_t* d_t2_mi_sorted;
        uint32_t* d_t2_xbits_sorted;
        uint64_t* d_t2_meta_sorted;
        cub::DoubleBuffer<uint64_t> t2_keys(reinterpret_cast<uint64_t*>(pair_b), dedicated);
        cub::DoubleBuffer<uint64_t> t2_values(d_meta, reinterpret_cast<uint64_t*>(storage));
        size_t t2_bytes = 0;
        if (cfg.k == 28 && dedicated)
            CHECK(radix_sort_pairs(nullptr, t2_bytes, t2_keys, t2_values,
                                                  t2_count, 32, 32 + cfg.k, stream));
        // A grouped producer may still be draining the previous output.
        // Use the index sort in that case and keep generating until T3.
        packed = t2_bytes && t2_bytes <= cap * sizeof(uint32_t) &&
                 (!output || (output->try_release && output->try_release(output->context)));
        if (packed) {
            pack_match_keys<<<blocks(t2_count), kThreads, 0, stream>>>(
                d_t2_mi, d_t2_xbits, t2_keys.Current(), t2_count);
            CHECK(cudaGetLastError());
            CHECK(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(pool.e_d2h_done), 0));
            CHECK(radix_sort_pairs(storage + 2 * cap, t2_bytes, t2_keys, t2_values,
                                                  t2_count, 32, 32 + cfg.k, stream));
            d_t2_xbits_sorted = reinterpret_cast<uint32_t*>(t2_keys.Alternate());
            d_t2_mi_sorted = d_t2_xbits_sorted + cap;
            unpack_match_keys<<<blocks(t2_count), kThreads, 0, stream>>>(
                t2_keys.Current(), d_t2_mi_sorted, d_t2_xbits_sorted, t2_count);
            CHECK(cudaGetLastError());
            d_t2_meta_sorted = t2_values.Current();
            d_t3 = reinterpret_cast<T3PairingGpu*>(t2_values.Alternate());
        } else {
            // The index sort needs Xbits in the first storage column.
            if (d_t2_xbits != storage) {
                CHECK(cudaMemcpyAsync(storage, d_t2_xbits, t2_count * sizeof(uint32_t),
                                      cudaMemcpyDeviceToDevice, stream));
                d_t2_xbits = storage;
            }
            auto* const indices_in = storage + 2 * cap;
            auto* const indices_out = pair_b + cap;
            init_u32_identity<<<blocks(t2_count), kThreads, 0, stream>>>(indices_in, t2_count);
            CHECK(cudaGetLastError());
            cub::DoubleBuffer<uint32_t> dk(d_t2_mi, pair_b);
            cub::DoubleBuffer<uint32_t> dv(indices_in, indices_out);
            size_t sort_bytes = pool.sort_scratch_bytes;
            CHECK(radix_sort_pairs(d_sort_scratch, sort_bytes, dk, dv,
                                                  t2_count, 0, cfg.k, stream));

            // Keep keys and indices side by side in the selected radix buffer.
            // Each lane replaces its own index with Xbits. The two unused radix
            // columns are contiguous and receive the sorted metadata.
            d_t2_xbits_sorted = dv.Current();
            bool const in_b = d_t2_xbits_sorted == indices_out;
            d_t2_mi_sorted = in_b ? pair_b : d_t2_mi;
            if (d_t2_mi_sorted != dk.Current())
                CHECK(cudaMemcpyAsync(d_t2_mi_sorted, dk.Current(), t2_count * sizeof(uint32_t),
                                      cudaMemcpyDeviceToDevice, stream));
            d_t2_meta_sorted = reinterpret_cast<uint64_t*>(in_b ? d_t2_mi : pair_b);
            gather_t2<<<blocks(t2_count), kThreads, 0, stream>>>(
                d_meta, d_t2_xbits, d_t2_xbits_sorted, d_t2_meta_sorted, t2_count);
            CHECK(cudaGetLastError());
        }
        end_phase(p_t2_sort);

        // ---------- Phase T3 ----------
        // T3 indexes the sorted match_info column from T2.
        auto t3p = make_t3_params(cfg.k, cfg.strength);
        select_match_index(t3p, pool.sort_scratch_bytes);
        size_t t3_temp_bytes = 0;
        CHECK(launch_t3_match(cfg.plot_id.data(), t3p,
                              d_t2_meta_sorted, d_t2_xbits_sorted,
                              nullptr, t2_count,
                              d_t3, d_count, cap,
                              nullptr, &t3_temp_bytes));
        int p_t3 = begin_phase("T3 match + Feistel");
        CHECK(launch_t3_match(cfg.plot_id.data(), t3p,
                              d_t2_meta_sorted, d_t2_xbits_sorted,
                              d_t2_mi_sorted, t2_count,
                              d_t3, d_count, cap,
                              d_sort_scratch, &t3_temp_bytes, stream));
        end_phase(p_t3);

        t3_count = read_match_count(d_count, stream, pinned_count);
        if (t3_count > cap) throw std::runtime_error("T3 overflow");
    }

    // The final radix pass can leave sorted fragments in either buffer.
    uint64_t* d_frags_in = reinterpret_cast<uint64_t*>(d_t3);
    if (output) {
        // For compact output both sort buffers must be disjoint from the
        // destination. Pair B is free now that T3 has consumed its inputs.
        if (!output->pack) d_frags_out = output->destination(t3_count).data();
    } else if (dedicated) {
        d_frags_out = dedicated;
        if (!packed)
            CHECK(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(pool.e_d2h_done), 0));
    }
    uint64_t* d_frags_sorted = d_frags_out;
    int p_t3_sort = begin_phase("T3 sort");
    {
        cub::DoubleBuffer<uint64_t> dfrag(d_frags_in, d_frags_out);
        size_t sort_bytes = pool.sort_scratch_bytes;
        CHECK(radix_sort_keys(
            d_sort_scratch, sort_bytes,
            dfrag,
            t3_count, /*begin_bit=*/0, /*end_bit=*/2 * cfg.k, stream));
        d_frags_sorted = dfrag.Current();
    }
    end_phase(p_t3_sort);

    // ---------- Output ----------
    GpuPipelineResult result;
    result.t1_count = t1_count;
    result.t2_count = t2_count;
    result.t3_count = t3_count;

    if (output) {
        if (output->pack) {
            auto const destination = output->storage(t3_count);
            int const phase = begin_phase("Pack T3 fragments");
            output->pack(cfg.k, {d_frags_sorted, t3_count}, destination, stream);
            end_phase(phase);
        } else if (t3_count && d_frags_sorted != d_frags_out) {
            int const p_copy = begin_phase("D2D copy T3 fragments");
            CHECK(cudaMemcpyAsync(d_frags_out, d_frags_sorted, t3_count * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream));
            end_phase(p_copy);
        }
        CHECK(cudaStreamSynchronize(stream));
    } else if (sink && sink->consume_device) {
        CHECK(cudaStreamSynchronize(stream));
        auto* alternate = d_frags_sorted == d_frags_out ? d_frags_in : d_frags_out;
        sink->drain_device({d_frags_sorted, cap}, t3_count, {alternate, cap});
    } else if (sink) {
        int const p_drain = begin_phase("T3 host fragment sink");
        drain_fragments(*sink, d_frags_sorted, t3_count, stream);
        end_phase(p_drain);
    } else {
        try {
            h_pinned_t3 = pool.ensure_pinned(acquire_pinned ? acquire_pinned() : pinned_index);
        } catch (...) {
            // The final sort may still be using the pool during a failed handoff.
            CHECK(cudaStreamSynchronize(stream));
            throw;
        }
    }
    if (!output && !sink && t3_count > 0) {
        if (pool.copy_stream) {
            auto const sorted = static_cast<cudaEvent_t>(pool.e_t3_sorted);
            auto const e_d2h = static_cast<cudaEvent_t>(pool.e_d2h_done);
            auto const cs = static_cast<cudaStream_t>(pool.copy_stream);
            if (!dedicated) {
                // Both pairs have the same capacity. Keep the sorted one in
                // B for the copy engine without staging a full member.
                if (d_frags_sorted == pool.d_pair_a) std::swap(pool.d_pair_a, pool.d_pair_b);
            } else if (d_frags_sorted != dedicated) {
                int const p_evac = begin_phase("D2D stage T3 fragments");
                CHECK(cudaMemcpyAsync(dedicated, d_frags_sorted, sizeof(uint64_t) * t3_count,
                                      cudaMemcpyDeviceToDevice, stream));
                end_phase(p_evac);
                d_frags_sorted = dedicated;
            }
            CHECK(cudaEventRecord(sorted, stream));
            CHECK(cudaStreamWaitEvent(cs, sorted, 0));
            int const p_d2h = begin_phase("D2H copy T3 fragments (pinned)", cs);
            CHECK(cudaMemcpyAsync(h_pinned_t3, d_frags_sorted, sizeof(uint64_t) * t3_count,
                                  cudaMemcpyDeviceToHost, cs));
            try {
                end_phase(p_d2h);
                CHECK(cudaEventRecord(e_d2h, cs));
            } catch (...) {
                // Without a completion event, keep the slot until DMA ends.
                (void)cudaStreamSynchronize(cs);
                throw;
            }
            result.d2h_done_event = e_d2h;
            // The consumer waits for this event. Only profiling waits here.
        } else {
            int const p_d2h = begin_phase("D2H copy T3 fragments (pinned)");
            CHECK(cudaMemcpyAsync(h_pinned_t3, d_frags_sorted,
                                  sizeof(uint64_t) * t3_count,
                                  cudaMemcpyDeviceToHost, stream));
            end_phase(p_d2h);
            CHECK(cudaStreamSynchronize(stream));
        }
    }

    if (h_pinned_t3 && t3_count > 0) {
        // Borrow: caller (batch producer) promises to finish consuming this
        // pinned slot before reusing it for another plot.
        result.external_fragments_ptr   = h_pinned_t3;
        result.external_fragments_count = t3_count;
    }

    report_phases();
    return result;
}

} // namespace

void replay::generate(GpuPipelineConfig const& cfg, Plan plan, Receive const& receive,
                      std::function<void()> const& check)
{
    if (!plot_format::k28_layout(cfg.k) || cfg.testnet) throw std::invalid_argument("GPU replay requires k28");
    validate_plot_parameters(cfg.k, cfg.strength);
    StreamingStats stats;
    stats.cap = plot_runtime_options().max_vram;
    stats.verbose = plot_runtime_options().gpu_trace;
    s_init_budget(stats, cfg.k, cfg.strength, StreamingTier::Tiny, resident::replay::peak(cfg.strength, plan));
    resident::replay::Buffers buffers(cfg.strength, plan,
        [&](auto*& ptr, size_t n, char const* name) { s_malloc(stats, ptr, n, name); });
    cudaStream_t stream = nullptr;
    CudaTimingEvents timers;
    auto start = [&](char const* label) {
        stats.phase = label;
        if (!cfg.profile) return -1;
        CHECK(cudaEventRecord(timers.event(), stream));
        return int(timers.events.size()) - 1;
    };
    auto finish = [&](int phase) {
        if (phase < 0) return;
        auto const end = timers.event();
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, timers.events[phase], end));
        std::fprintf(stderr, "[phase-timing] %s=%.1fms\n", stats.phase, ms);
    };
    ResidentDevice<decltype(start), decltype(finish)> gpu{cfg, stream, start, finish, buffers.counter,
        buffers.index, buffers.index_size, std::max(resident_index_prefix(cfg.strength), resident::replay::sort_reuse(plan))};
    auto const validate = [&](uint64_t n) { validate_t1_count(n, cfg.k); };
    if (plan.windowed()) resident::replay::window::generate(gpu, buffers, receive, check, validate);
    else resident::replay::generate(gpu, buffers, receive, check, validate);
    CHECK(cudaStreamSynchronize(stream));
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   int pinned_index, std::function<void()> const& acquire_pinned)
{
    if (acquire_pinned)
        return run_gpu_pipeline_impl(cfg, pool, pinned_index,
            [&] { acquire_pinned(); return pinned_index; }, nullptr, nullptr);
    return run_gpu_pipeline_impl(cfg, pool, pinned_index, {}, nullptr, nullptr);
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   std::function<int()> const& acquire_pinned)
{
    return run_gpu_pipeline_impl(cfg, pool, 0, acquire_pinned, nullptr, nullptr);
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool, GpuFragmentSink const& sink)
{
    sink.validate(true);
    return run_gpu_pipeline_impl(cfg, pool, 0, {}, &sink, nullptr);
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool, GpuDeviceFragmentOutput const& output)
{
    output.validate();
    return run_gpu_pipeline_impl(cfg, pool, 0, {}, nullptr, &output);
}

void wait_pipeline_d2h(GpuPipelineResult const& result)
{
    if (!result.d2h_done_event) return;
    CHECK(cudaEventSynchronize(static_cast<cudaEvent_t>(result.d2h_done_event)));
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg)
{
    // One output slot suffices for a standalone plot and no following
    // generation can overlap its final copy.
    try {
        GpuBufferPool pool(cfg.k, cfg.strength, cfg.testnet, 0, 1, false);
        GpuPipelineResult r = run_gpu_pipeline(cfg, pool, /*pinned_index=*/0);
        // Overlapped D2H may still be in flight — drain before reading
        // the pinned slot (and before the pool dtor frees it).
        wait_pipeline_d2h(r);
        // Pool (and its pinned buffer) is about to be destroyed, so
        // materialise a self-contained copy before returning.
        if (r.external_fragments_ptr && r.external_fragments_count > 0) {
            r.t3_fragments_storage.assign(r.external_fragments_ptr,
                                          r.external_fragments_ptr + r.external_fragments_count);
        }
        r.external_fragments_ptr   = nullptr;
        r.external_fragments_count = 0;
        r.d2h_done_event           = nullptr;
        return r;
    } catch (InsufficientVramError const& e) {
        std::fprintf(stderr, "[xchplot2] %s — falling back to streaming pipeline\n", e.what());
        return run_gpu_pipeline_streaming(cfg);
    }
}

// =====================================================================
// Streaming pipeline — per-phase cudaMalloc / cudaFree, no persistent pool.
//
// Only buffers required for the CURRENT and NEXT phase are resident at any
// point. Tiled sorts + SoA emission drive the peak down under 8 GB at
// k=28, so an 8 GB card can run this path.
//
// The implementation body below accepts an optional caller-provided
// pinned D2H buffer — used by BatchPlotter to amortise cudaMallocHost
// across plots and double-buffer the D2H with the FSE consumer.
//
// StreamingStats owns partially filled device and pinned host allocations
// throughout the run, including failures from a downstream output consumer.

namespace { // anon: shared impl, not part of the public API.

GpuPipelineResult run_gpu_pipeline_streaming_impl(
    GpuPipelineConfig const& cfg,
    uint64_t* pinned_dst,                       // nullable
    size_t    pinned_capacity,                  // count, not bytes; ignored if pinned_dst null
    StreamingPinnedScratch const& scratch, GpuFragmentSink const* sink = nullptr,
    std::function<std::span<uint64_t>()> const& acquire_output = {});

} // namespace

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg)
{
    auto const room = query_device_memory().free_bytes;
    auto const margin = vram_safety_margin();
    size_t needed = 0;
    for (auto tier : native_tiers) {
        auto const layout = streaming_plan(cfg.k, tier, cfg.strength, room);
        needed = vram_peak_with_margin(layout.peak, margin);
        if (!vram_fits(room, layout.peak, margin)) continue;
        NativeStreamingWorkspace workspace(cfg.k, cfg.strength, tier, HostRamSpillPlan{}, room, true, layout.workspace);
        if (plot_runtime_options().gpu_trace)
            std::fprintf(stderr, "[xchplot2] streaming tier: %s (standalone)\n", native_tier_name(tier));
        return run_gpu_pipeline_streaming_impl(cfg, nullptr, 0, workspace.scratch());
    }
    throw InsufficientVramError("The smallest CUDA streaming tier needs " + fmt_alloc_bytes(needed) +
        " including the VRAM buffer. The plotting budget is " + fmt_alloc_bytes(room));
}

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             uint64_t* pinned_dst,
                                             size_t    pinned_capacity)
{
    if (!pinned_dst || pinned_capacity == 0) {
        throw std::runtime_error(
            "run_gpu_pipeline_streaming(cfg, pinned, cap): pinned buffer must be non-null");
    }
    return run_gpu_pipeline_streaming_impl(cfg, pinned_dst, pinned_capacity,
                                           StreamingPinnedScratch{});
}

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             StreamingPinnedScratch const& scratch,
                                             std::function<std::span<uint64_t>()> const& acquire_output)
{
    if (!acquire_output) throw std::invalid_argument("missing streaming output provider");
    return run_gpu_pipeline_streaming_impl(cfg, nullptr, 0, scratch, nullptr, acquire_output);
}

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             uint64_t* pinned_dst,
                                             size_t    pinned_capacity,
                                             StreamingPinnedScratch const& scratch)
{
    if (!pinned_dst || pinned_capacity == 0) {
        throw std::runtime_error(
            "run_gpu_pipeline_streaming(cfg, pinned, cap, scratch): pinned buffer must be non-null");
    }
    return run_gpu_pipeline_streaming_impl(cfg, pinned_dst, pinned_capacity, scratch);
}

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg, GpuFragmentSink const& sink,
                                             StreamingPinnedScratch const& scratch)
{
    sink.validate(true);
    return run_gpu_pipeline_streaming_impl(cfg, nullptr, 0, scratch, &sink);
}

namespace {

GpuPipelineResult run_gpu_pipeline_streaming_pass(
    GpuPipelineConfig const& cfg,
    uint64_t* pinned_dst,
    size_t    pinned_capacity,
    StreamingPinnedScratch const& scratch, GpuFragmentSink const* sink,
    std::function<std::span<uint64_t>()> const& acquire_output, uint64_t* retry_grant)
{
    if (cfg.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    validate_plot_parameters(cfg.k, cfg.strength);

    // At k28, sixteen partitions amortize transfer and launch overhead.
    // Even the larger T2 sort fits below Tiny's final tile peak.
    int const partition_bits = cfg.k == 28 ? 4 : std::clamp(cfg.k - 22, 4, 6);
    constexpr int num_section_bits = plot_format::section_bits;
    uint64_t const total_xs = 1ULL << cfg.k;
    uint64_t const cap = match_phase_capacity(cfg.k, num_section_bits);

    constexpr int kThreads = 256;
    auto blocks = [&](uint64_t n) {
        return unsigned((n + kThreads - 1) / kThreads);
    };

    cudaStream_t stream = nullptr;  // default stream

    // ---- Host-RAM disk-offload ----
    //
    // Declared at function scope so the engine outlives every SpillBuffer:
    // these are destroyed in reverse, so each buffer drains its own pending
    // I/O while the engine's worker pool is still alive.
    //
    // Compact only, and enforced rather than assumed. Minimal's tiled T1
    // gather and Tiny's T2 sort gather both touch h_t2_xbits from the CPU
    // (the latter at random positions), which a sequential device<->disk
    // SpillBuffer cannot serve. Silently ignoring the request there would
    // hand back a plot that is quietly missing a table's worth of data, so
    // it throws instead.
    bool const want_t2_xbits_spill =
        scratch.spill.h_t2_xbits;
    if (want_t2_xbits_spill) {
        if (scratch.tiny_mode)
            throw std::runtime_error(
                "spill(h_t2_xbits) is not supported in the Tiny tier: its T2 "
                "sort gather reads h_t2_xbits at random host positions");
        if (scratch.gather_tile_count >= 2)
            throw std::runtime_error(
                "spill(h_t2_xbits) is not supported with a tiled gather "
                "(Minimal): its T1 sort merge indexes h_t2_xbits on the host");
    }
    pos2gpu::CudaSpillHostOps            spill_ops{stream};
    std::unique_ptr<pos2gpu::SpillEngine> spill_engine;
    std::unique_ptr<pos2gpu::SpillBuffer> t2_xbits_spill;
    auto ensure_spill_engine = [&]() -> pos2gpu::SpillEngine& {
        if (!spill_engine)
            spill_engine = std::make_unique<pos2gpu::SpillEngine>(
                spill_ops, scratch.quiet);
        return *spill_engine;
    };
    if (want_t2_xbits_spill) {
        t2_xbits_spill = std::make_unique<pos2gpu::SpillBuffer>(
            ensure_spill_engine(), sizeof(uint32_t), cap);
        if (!scratch.quiet) {
            std::fprintf(stderr,
                "[spill] h_t2_xbits -> disk %s (shared staging %llu MiB in %d "
                "windows, cap %.2f GiB)\n",
                t2_xbits_spill->file.path().c_str(),
                (unsigned long long)(pos2gpu::SpillEngine::kNumWindows *
                    pos2gpu::SpillEngine::kStageBytes / 1048576),
                pos2gpu::SpillEngine::kNumWindows,
                cap * sizeof(uint32_t) / 1073741824.0);
        }
    }
    // Every tier guard that asks "do I have an h_t2_xbits slot?" must answer
    // yes when the table lives on disk, or the spill would silently demote the
    // tier to a different code path instead of relocating the buffer.
    bool const have_t2_xbits = (scratch.h_t2_xbits != nullptr) || t2_xbits_spill;

    // h_meta: one allocation, three lifetime-disjoint roles in Compact, so one
    // SpillBuffer PER ROLE rather than per allocation. Each is created at its
    // role's first write and released after its last read, which gives each a
    // fresh SpillCoverage — that is what makes a buffer whose contents are
    // rewritten three times per plot safe without any coverage-epoch machinery.
    bool const want_h_meta_spill =
        scratch.spill.h_meta;
    if (want_h_meta_spill) {
        if (scratch.tiny_mode)
            throw std::runtime_error(
                "spill(h_meta) is not supported in the Tiny tier: it feeds "
                "h_meta to the streaming partition as mapped host memory and CPU-merges "
                "through it");
        if (scratch.gather_tile_count >= 2)
            throw std::runtime_error(
                "spill(h_meta) is not supported with a tiled gather (Minimal): "
                "it also reuses h_meta for Xs staging and CPU-side merges");
    }
    std::unique_ptr<pos2gpu::SpillBuffer> t1_meta_spill;  // role 1: T1 meta park
    std::unique_ptr<pos2gpu::SpillBuffer> t2_meta_spill;  // role 2: T2 meta park
    std::unique_ptr<pos2gpu::SpillBuffer> t3_acc_spill;   // role 3: T3 accumulator
    bool const have_h_meta = (scratch.h_meta != nullptr) || want_h_meta_spill;
    if (want_h_meta_spill && !scratch.quiet) {
        std::fprintf(stderr,
            "[spill] h_meta -> disk (Compact metadata staging; "
            "capacity %.2f GiB)\n", cap * sizeof(uint64_t) / 1073741824.0);
    }

    StreamingStats stats;
    stats.cap = plot_runtime_options().max_vram;
    if (scratch.device_limit && (!stats.cap || scratch.device_limit < stats.cap))
        stats.cap = scratch.device_limit;
    stats.verbose = plot_runtime_options().gpu_trace;
    bool const staged = scratch.stop_after_t1_sort || scratch.start_at_t2_match ||
                        scratch.stop_after_t2_sort || scratch.start_at_t3_match;
    // Large k28 columns repeatedly force a pool trim before the next
    // allocation. On Linux the exact allocator avoids those global waits
    // and still charges each allocation against the same physical budget.
    bool use_pool = scratch.use_shared_device_pool && vram_safety_margin() > kStreamSafetyBytes;
#ifdef __linux__
    if (cfg.k == 28 && !staged) use_pool = false;
#endif
    stats.pool = use_pool ? s_device_pool() : nullptr;
    // A small live allocation can pin cached pages from the previous plot.
    // Release that cache before allocating the counter for this plot.
    if (stats.pool) {
        s_trim_async_pool(stats.pool);
        s_pool_reset_highwater(stats.pool);
    }
    auto const tier = scratch.tiny_mode ? StreamingTier::Tiny :
        scratch.gather_tile_count > 1 ? StreamingTier::Minimal :
        have_h_meta ? StreamingTier::Compact : StreamingTier::Plain;
    auto const packed = scratch.packed_workspace;
    if (packed && (cfg.k != 28 || staged || scratch.spill.any()))
        throw std::logic_error("packed k28 matching requires an unsplit, in-memory member");
    auto const expected = packed ? resident::device_bytes(tier, packed) : streaming_base_peak_bytes(cfg.k, tier, cfg.strength);
    auto const spare = s_init_budget(stats, cfg.k, cfg.strength, tier, expected);
    if (packed) {
        if (retry_grant) *retry_grant = 0;
        resident::Buffers buffers(tier, cfg.strength, packed, scratch.h_stage_meta,
            [&](auto*& ptr, size_t n, char const* name) { s_malloc(stats, ptr, n, name); });
        CudaTimingEvents timers;
        auto start = [&](char const* label) {
            stats.phase = label;
            if (!cfg.profile) return -1;
            CHECK(cudaEventRecord(timers.event(), stream));
            return int(timers.events.size()) - 1;
        };
        auto finish = [&](int phase) {
            if (phase < 0) return;
            auto const end = timers.event();
            CHECK(cudaEventRecord(end, stream));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, timers.events[phase], end));
            std::fprintf(stderr, "[phase-timing] %s=%.1fms\n", stats.phase, ms);
        };
        ResidentDevice<decltype(start), decltype(finish)> gpu{cfg, stream, start, finish, buffers.counter,
            buffers.index, buffers.index_size, resident_index_prefix(cfg.strength)};
        if (tier == StreamingTier::Minimal && !sink && !scratch.share_writer_slot && acquire_output)
            buffers.writer.acquire = &acquire_output;
        if (scratch.share_writer_slot) {
            pinned_dst = scratch.shared_output();
            pinned_capacity = cap;
            gpu.writer = {&acquire_output, pinned_dst};
        }
        gpu.download = stats.download_stream(scratch.tiny_mode || buffers.writer.acquire);
        auto const rows = buffers.run(gpu, tier, cfg.strength, scratch.h_meta, scratch.h_keys_merged,
                                      scratch.h_t2_xbits);
        validate_t1_count(rows.first, cfg.k);
        CHECK(cudaStreamSynchronize(stream));
        GpuPipelineResult result;
        result.t1_count = rows.first;
        result.t2_count = rows.second;
        result.t3_count = rows.third;
        if (!scratch.share_writer_slot && acquire_output) {
            auto const slot = buffers.writer.acquire ? buffers.writer.slot : acquire_output();
            if (slot.empty()) throw std::runtime_error("empty streaming output slot");
            pinned_dst = slot.data();
            pinned_capacity = slot.size();
        }
        if (sink && sink->consume_device && !scratch.tiny_mode)
            sink->drain_device({buffers.output, cap}, rows.third,
                               {buffers.alternate ? buffers.alternate : reinterpret_cast<uint64_t*>(buffers.work),
                                buffers.alternate ? cap : buffers.work_size / 8});
        else if (sink) {
            if (scratch.tiny_mode) sink->drain_host({buffers.output, size_t(rows.third)});
            else drain_fragments(*sink, buffers.output, rows.third, stream);
        } else {
            if (pinned_dst && pinned_capacity < rows.third) throw std::runtime_error("streaming output slot too small");
            if (!pinned_dst) result.t3_fragments_storage.resize(rows.third);
            auto* dst = pinned_dst ? pinned_dst : result.t3_fragments_storage.data();
            if (scratch.tiny_mode) {
                if (dst != buffers.output) std::copy_n(buffers.output, rows.third, dst);
            } else if (!buffers.writer.acquire) {
                gpu.read(dst, buffers.output, rows.third * sizeof(uint64_t));
            }
            if (pinned_dst) {
                result.external_fragments_ptr = pinned_dst;
                result.external_fragments_count = rows.third;
            }
        }
        CHECK(cudaStreamSynchronize(stream));
        if (stats.verbose) std::fprintf(stderr, "[streaming] k=28 strength=%d  peak device VRAM = %.2f MB\n",
                                       cfg.strength, stats.phys_peak / 1048576.0);
        return result;
    }
    // A staged handoff still needs its sorted keys on the host.
    uint64_t const resident_bytes = retry_grant && !staged && tier == StreamingTier::Compact
        ? compact_resident_bytes(cfg.k, cfg.strength, spare) : 0;
    bool const keep_keys = resident_bytes != 0;
    if (retry_grant) *retry_grant = resident_bytes;
    stats.cap += resident_bytes;
    stats.budget += resident_bytes;
    uint64_t match_extra = resident_bytes;
    auto const tier_peak = streaming_base_peak_bytes(cfg.k, tier, cfg.strength) + resident_bytes;

    // T2 and T3 can each use a whole 64 MiB k28 target index. When
    // that space is missing, free one tile instead of switching both
    // matches to prefix searches. The index includes bucket offsets.
    bool const tight_minimal = cfg.k == 28 && tier == StreamingTier::Minimal &&
        spare < (uint64_t{64} << 20);

    // Reserve Tiny's largest pair of slices first. Each phase may use
    // spare VRAM for a direct index, but the stages never coexist. Charge
    // only the largest shortfall, leaving the pool retention limit alone.
    auto allocate_index = [&](auto& params, void*& storage, size_t& bytes,
                              char const* name, uint64_t slices = 0) {
        auto const available = vram_scratch_budget(tier_peak, stats.live, slices);
        auto const prefix_bytes = bytes;
        uint64_t increase = 0;
        if (available >= prefix_bytes) {
            auto const buckets = uint64_t{1} << (params.num_section_bits + params.num_match_key_bits);
            auto const extra = streaming_match_extra_bytes(cfg.k, buckets, available, spare - resident_bytes);
            bytes = select_match_index(params, available + extra, slices ? prefix_bytes : match_index_budget);
            if (resident_bytes + extra > match_extra) increase = resident_bytes + extra - match_extra;
        }
        stats.cap += increase;
        stats.budget += increase;
        try {
            s_malloc(stats, storage, bytes, name);
            match_extra += increase;
        } catch (CudaError const& error) {
            // A competing allocation can consume the grant after admission.
            // Retry only a refused allocation, before any match has run.
            if (error.code != cudaErrorMemoryAllocation || storage || !params.exact_index ||
                bytes <= prefix_bytes) throw;
            (void)cudaGetLastError();
            stats.cap -= increase;
            stats.budget -= increase;
            params.exact_index = false;
            bytes = prefix_bytes;
            s_malloc(stats, storage, bytes, name);
        }
    };

    // --- pipeline-wide tiny allocations ---
    // d_counter: per-phase uint64 count output (reused).
    // The match kernels each need their own temp-storage buffer sized via
    // their size query; we allocate it per-phase rather than globally so
    // that the peak VRAM is the phase's alone.
    stats.phase = "init";
    uint64_t* d_counter = nullptr;
    s_malloc(stats, d_counter, sizeof(uint64_t), "d_counter");

    // Tiny holds sorted keys on the host. Find slice sizes there, then
    // upload only the offsets. Exact target offsets are built from each
    // right slice on the GPU, with no full-table key upload.
    auto prepare_slices = [&](auto& params, uint64_t rows, size_t left_bytes, size_t right_bytes,
                              void*& storage, size_t& bytes, char const* name) {
        uint32_t const keys = 1u << params.num_match_key_bits;
        uint32_t const buckets = keys << params.num_section_bits;
        auto lower_bounds = [&](int bits) {
            return host_match_offsets(scratch.h_keys_merged, rows, buckets << bits, params.num_match_target_bits - bits);
        };
        auto coarse = lower_bounds(0);
        uint64_t peak = 0;
        for (uint32_t b = 0; b < buckets; ++b) {
            uint32_t const left = b / keys * keys;
            uint32_t const right = matching_section_host(b / keys, params.num_section_bits) * keys + b % keys;
            auto const l = coarse[left + keys] - coarse[left];
            auto const r = coarse[right + 1] - coarse[right];
            peak = std::max(peak, l * left_bytes + r * right_bytes);
        }
        allocate_index(params, storage, bytes, name, peak);
        std::vector<uint64_t> fine;
        if (!params.exact_index) fine = lower_bounds(params.fine_bits);
        CHECK(cudaMemcpyAsync(storage, coarse.data(), coarse.size() * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, stream));
        if (!fine.empty())
            CHECK(cudaMemcpyAsync(static_cast<uint64_t*>(storage) + coarse.size(),
                                  fine.data(), fine.size() * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
        CHECK(cudaStreamSynchronize(stream));
        return coarse;
    };


    // A k28 Minimal gather shares the match budget with three live
    // 32-bit columns. An eighth of the metadata fits in the last 260 MiB.
    auto const gather_n = tier == StreamingTier::Minimal && cfg.k == 28
        ? std::max(8, scratch.gather_tile_count) : scratch.gather_tile_count;
    if (staged && (gather_n < 2 || !scratch.h_meta || !scratch.h_keys_merged || !scratch.h_t2_xbits ||
        scratch.spill.any() || (scratch.start_at_t2_match && scratch.start_at_t3_match) ||
        (scratch.stop_after_t1_sort && (scratch.start_at_t2_match || scratch.start_at_t3_match || scratch.stop_after_t2_sort)) ||
        (scratch.stop_after_t2_sort && scratch.start_at_t3_match)))
        throw std::invalid_argument("invalid native CUDA pipeline stage or missing boundary buffers");
    if (scratch.t1_count_in > cap || scratch.t2_count_in > cap)
        throw std::invalid_argument("pipeline boundary count exceeds its allocation");
    bool const peer = scratch.peer_device >= 0;
    if (peer && (!(scratch.stop_after_t2_sort || scratch.start_at_t3_match) ||
                 !scratch.peer_t2_meta || !scratch.peer_t2_xbits))
        throw std::invalid_argument("pipeline peer copy requires both receiver-device T2 columns");
    int current_device = -1;
    if (peer) CHECK(cudaGetDevice(&current_device));
    auto send_peer = [&](void* destination, void const* source, size_t bytes) {
        if (current_device == scratch.peer_device)
            CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, stream));
        else
            CHECK(cudaMemcpyPeerAsync(destination, scratch.peer_device, source, current_device, bytes, stream));
    };

    uint64_t t1_count = scratch.t1_count_in, t2_count = scratch.t2_count_in;
    uint64_t* d_t1_meta_sorted = nullptr;
    uint32_t* d_t1_keys_merged = nullptr;
    uint64_t* d_t2_meta_sorted = nullptr;
    uint32_t* d_t2_xbits_sorted = nullptr;
    uint32_t* d_t2_keys_merged = nullptr;
    auto finish_stage = [&] {
        CHECK(cudaStreamSynchronize(stream)); // receiver may reuse the boundary on another device
        s_free(stats, d_counter);
        GpuPipelineResult result;
        result.match_extra_bytes = match_extra;
        result.t1_count = t1_count;
        result.t2_count = t2_count;
        return result;
    };

    if (scratch.tiny_mode && (gather_n < 2 || !scratch.h_meta || !scratch.h_keys_merged || !scratch.h_t2_xbits))
        throw std::invalid_argument("Tiny requires tiled input and resident host columns");
    auto* stage_meta = scratch.h_stage_meta;
    // T1 and T2 consume the previous key column on the GPU before
    // copying new keys back on the same stream. Tiny still reads the
    // previous host keys during matching, so it has a separate column.
    auto* stage_keys = scratch.tiny_mode ? scratch.h_stage_keys : scratch.h_keys_merged;
    auto* stage_xbits = scratch.h_stage_xbits;
    if (scratch.tiny_mode) {
        // The packed Xs, partitioned T1, matching T2 and unsorted T3
        // columns are never live together. Reuse their pinned allocation.
        if (!stage_meta) stage_meta = stats.pinned<uint64_t>(cap);
        if (!stage_keys && !scratch.start_at_t3_match) stage_keys = stats.pinned<uint32_t>(cap);
        if (!stage_xbits && !scratch.stop_after_t1_sort && !scratch.start_at_t3_match)
            stage_xbits = stats.pinned<uint32_t>(cap);
    }

    if (!scratch.start_at_t3_match) {
    if (!scratch.start_at_t2_match) {
    // ---------- Phase Xs (inlined gen+sort+pack) ----------
    // launch_construct_xs bundles keys_a/b + vals_a/b inside a single
    // d_xs_temp blob (~4 GB at k=28), so keys_a + vals_a are kept alive
    // through pack even though they're dead after CUB sort. Inline the
    // three sub-kernels with separate s_malloc per buffer so we can:
    //
    //   1. alloc keys_a + vals_a
    //   2. launch_xs_gen -> keys_a, vals_a
    //   3. alloc keys_b + vals_b + cub_scratch
    //   4. cub::DeviceRadixSort::SortPairs: a -> b
    //   5. free keys_a + vals_a + cub_scratch    <- 2 GB freed
    //   6. alloc d_xs
    //   7. launch_xs_pack: keys_b, vals_b -> d_xs
    //   8. free keys_b + vals_b
    //
    // Phase peak at k=28 drops from d_xs (2048) + d_xs_temp (4096) =
    // 6144 MB to max(sort ~4080 MB, pack ~4080 MB) ≈ 4080 MB. Zero
    // extra PCIe cost (purely a lifetime rearrangement of on-device
    // buffers).
    stats.phase = "Xs";
    XsCandidateGpu* d_xs = nullptr;

    // Tiny keeps sorted Xs on the host until T1 has read its last section.
    XsCandidateGpu*       h_xs_pinned        = nullptr;
    std::vector<uint64_t> h_xs_section_starts;

    // Minimal can keep k28 on device. Other sizes, a skewed high
    // digit or a tight grant use the tiled path shared with Tiny.
    bool const tiled_xs = (scratch.gather_tile_count >= 2 &&
                           scratch.h_meta != nullptr);

    if (tiled_xs && !scratch.tiny_mode && cfg.k == 28) {
        uint32_t* keys = nullptr;
        uint64_t* rows = nullptr;
        s_malloc(stats, keys, total_xs * sizeof(uint32_t), "indexed Xs keys");
        s_malloc(stats, rows, total_xs * sizeof(uint64_t), "indexed Xs rows");
        CHECK(launch_xs_gen(cfg.plot_id.data(), cfg.k, cfg.testnet, keys, reinterpret_cast<uint32_t*>(rows), stream));
        if (indexed_k28(stats, tier_peak, keys, rows, nullptr, total_xs, stream))
            d_xs = reinterpret_cast<XsCandidateGpu*>(rows);
        else
            s_free(stats, rows);
        s_free(stats, keys);
    }
    if (tiled_xs && !d_xs) {
        int const N_xs = scratch.gather_tile_count;
        uint64_t const tile_cap_xs =
            (total_xs + uint64_t(N_xs) - 1) / uint64_t(N_xs);

        // Reuse scratch.h_meta (cap × u64 = 2 cap × u32) as the
        // h_xs_keys + h_xs_vals accumulators. h_xs_keys covers the
        // first cap u32 entries; h_xs_vals the next cap. total_xs <=
        // cap so both fit. h_meta gets overwritten by T1 match's cut
        // #4 D2H later — we don't preserve Xs data past this phase.
        uint32_t* h_xs_keys = reinterpret_cast<uint32_t*>(scratch.h_meta);
        uint32_t* h_xs_vals = h_xs_keys + cap;

        // Tiny tier (task #52): skip the cap × 2 × u32 = 1 GB at k=28
        // full-cap gen output. Per tile: launch_xs_gen_range writes
        // (keys_a, vals_a) for [tile_start, tile_end), CUB sort to
        // (keys_b, vals_b), D2H to host pinned. Buffers stay
        // tile-sized — Xs phase peak drops from 2566 MB to ~256 MB
        // at k=28, N=4 (4 × tile_cap_xs × u32 + CUB scratch).
        //
        // Higher tiers (Minimal, etc.) use the existing full-cap gen
        // path: launch_xs_gen produces 2 cap × u32 device buffers
        // once, then tiles only the sort. They have the VRAM headroom.
        bool const tiny_xs_gen = scratch.tiny_mode;

        uint32_t* d_xs_keys_full = nullptr;
        uint32_t* d_xs_vals_full = nullptr;
        if (!tiny_xs_gen) {
            s_malloc(stats, d_xs_keys_full, total_xs * sizeof(uint32_t), "d_xs_keys_full");
            s_malloc(stats, d_xs_vals_full, total_xs * sizeof(uint32_t), "d_xs_vals_full");

            CHECK(launch_xs_gen(cfg.plot_id.data(), cfg.k, cfg.testnet,
                                d_xs_keys_full, d_xs_vals_full));
        }

        size_t xs_cub_bytes = 0;
        {
            cub::DoubleBuffer<uint32_t> probe_keys(nullptr, nullptr);
            cub::DoubleBuffer<uint32_t> probe_vals(nullptr, nullptr);
            CHECK(radix_sort_pairs(
                nullptr, xs_cub_bytes,
                probe_keys, probe_vals,
                tile_cap_xs, /*begin_bit=*/0, /*end_bit=*/cfg.k));
        }

        // For Tiny we need TWO sort buffers per side (a + b) since CUB
        // DoubleBuffer needs distinct ping-pong buffers; the existing
        // non-tiny path uses (d_xs_keys_full + tile_start) as the "A"
        // side and d_xs_keys_alt as the "B" side.
        uint32_t* d_xs_keys_a      = nullptr;  // tiny: per-tile gen output
        uint32_t* d_xs_vals_a      = nullptr;
        uint32_t* d_xs_keys_alt    = nullptr;
        uint32_t* d_xs_vals_alt    = nullptr;
        void*     d_xs_cub_scratch = nullptr;
        if (tiny_xs_gen) {
            s_malloc(stats, d_xs_keys_a, tile_cap_xs * sizeof(uint32_t), "d_xs_keys_a_tile");
            s_malloc(stats, d_xs_vals_a, tile_cap_xs * sizeof(uint32_t), "d_xs_vals_a_tile");
        }
        s_malloc(stats, d_xs_keys_alt,    tile_cap_xs * sizeof(uint32_t), "d_xs_keys_alt");
        s_malloc(stats, d_xs_vals_alt,    tile_cap_xs * sizeof(uint32_t), "d_xs_vals_alt");
        s_malloc(stats, d_xs_cub_scratch, xs_cub_bytes,                   "d_xs_cub");

        std::vector<uint64_t> tile_ends_xs(N_xs + 1);
        tile_ends_xs[0] = 0;
        for (int t = 0; t < N_xs; ++t) {
            uint64_t const tile_start = tile_ends_xs[t];
            uint64_t const tile_end   = (tile_start + tile_cap_xs < total_xs)
                                          ? tile_start + tile_cap_xs : total_xs;
            tile_ends_xs[t + 1] = tile_end;
            uint64_t const tile_n = tile_end - tile_start;
            if (tile_n == 0) continue;

            uint32_t* keys_src = tiny_xs_gen ? d_xs_keys_a : (d_xs_keys_full + tile_start);
            uint32_t* vals_src = tiny_xs_gen ? d_xs_vals_a : (d_xs_vals_full + tile_start);

            if (tiny_xs_gen) {
                // Generate just this tile's range into the small
                // tile-sized a-buffers.
                CHECK(launch_xs_gen_range(
                    cfg.plot_id.data(), cfg.k, cfg.testnet,
                    tile_start, tile_end,
                    d_xs_keys_a, d_xs_vals_a));
            }

            cub::DoubleBuffer<uint32_t> dk(keys_src, d_xs_keys_alt);
            cub::DoubleBuffer<uint32_t> dv(vals_src, d_xs_vals_alt);
            CHECK(radix_sort_pairs(
                d_xs_cub_scratch, xs_cub_bytes,
                dk, dv,
                tile_n, /*begin_bit=*/0, /*end_bit=*/cfg.k));

            CHECK(cudaMemcpyAsync(h_xs_keys + tile_start, dk.Current(),
                                  tile_n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpyAsync(h_xs_vals + tile_start, dv.Current(),
                                  tile_n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));
        }
        CHECK(cudaStreamSynchronize(0));

        if (tiny_xs_gen) {
            s_free(stats, d_xs_vals_a);
            s_free(stats, d_xs_keys_a);
        }
        s_free(stats, d_xs_cub_scratch);
        s_free(stats, d_xs_vals_alt);
        s_free(stats, d_xs_keys_alt);
        if (!tiny_xs_gen) {
            s_free(stats, d_xs_vals_full);
            s_free(stats, d_xs_keys_full);
        }

        // Tiny keeps the packed rows separate while T1 overwrites h_meta.
        // Minimal can overwrite its tile input and finish the H2D before T1.
        auto* packed = reinterpret_cast<XsCandidateGpu*>(scratch.h_meta);
        if (scratch.tiny_mode) {
            h_xs_pinned = reinterpret_cast<XsCandidateGpu*>(stage_meta);
            packed = h_xs_pinned;
            h_xs_section_starts.resize((1u << num_section_bits) + 1);
        }
        detail::merge_xs_tiles(cfg, tile_ends_xs, h_xs_keys, h_xs_vals, packed, h_xs_section_starts);
        if (!scratch.tiny_mode) {
            s_malloc(stats, d_xs, total_xs * sizeof(XsCandidateGpu), "d_xs");
            CHECK(cudaMemcpyAsync(d_xs, packed, total_xs * sizeof(XsCandidateGpu),
                                  cudaMemcpyHostToDevice, stream));
            CHECK(cudaStreamSynchronize(stream));
        }
    } else if (!d_xs) {
        uint32_t* d_xs_keys_a = nullptr;
        uint32_t* d_xs_vals_a = nullptr;
        s_malloc(stats, d_xs_keys_a, total_xs * sizeof(uint32_t), "d_xs_keys_a");
        s_malloc(stats, d_xs_vals_a, total_xs * sizeof(uint32_t), "d_xs_vals_a");

        CHECK(launch_xs_gen(cfg.plot_id.data(), cfg.k, cfg.testnet,
                            d_xs_keys_a, d_xs_vals_a));

        uint32_t* d_xs_keys_b = nullptr;
        uint32_t* d_xs_vals_b = nullptr;
        s_malloc(stats, d_xs_keys_b, total_xs * sizeof(uint32_t), "d_xs_keys_b");
        s_malloc(stats, d_xs_vals_b, total_xs * sizeof(uint32_t), "d_xs_vals_b");

        size_t xs_cub_bytes = 0;
        {
            cub::DoubleBuffer<uint32_t> probe_keys(nullptr, nullptr);
            cub::DoubleBuffer<uint32_t> probe_vals(nullptr, nullptr);
            CHECK(radix_sort_pairs(
                nullptr, xs_cub_bytes,
                probe_keys, probe_vals,
                total_xs, /*begin_bit=*/0, /*end_bit=*/cfg.k));
        }
        void* d_xs_cub_scratch = nullptr;
        s_malloc(stats, d_xs_cub_scratch, xs_cub_bytes, "d_xs_cub");

        {
            cub::DoubleBuffer<uint32_t> dk(d_xs_keys_a, d_xs_keys_b);
            cub::DoubleBuffer<uint32_t> dv(d_xs_vals_a, d_xs_vals_b);
            CHECK(radix_sort_pairs(
                d_xs_cub_scratch, xs_cub_bytes,
                dk, dv,
                total_xs, /*begin_bit=*/0, /*end_bit=*/cfg.k));
            if (dk.Current() != d_xs_keys_b) {
                CHECK(cudaMemcpyAsync(d_xs_keys_b, dk.Current(),
                    total_xs * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
            }
            if (dv.Current() != d_xs_vals_b) {
                CHECK(cudaMemcpyAsync(d_xs_vals_b, dv.Current(),
                    total_xs * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
            }
        }

        s_free(stats, d_xs_cub_scratch);
        s_free(stats, d_xs_keys_a);
        s_free(stats, d_xs_vals_a);

        s_malloc(stats, d_xs, total_xs * sizeof(XsCandidateGpu), "d_xs");

        CHECK(launch_xs_pack(d_xs_keys_b, d_xs_vals_b, d_xs, total_xs));

        s_free(stats, d_xs_keys_b);
        s_free(stats, d_xs_vals_b);
    }

    // ---------- Phase T1 match ----------
    stats.phase = "T1 match";
    auto t1p = make_t1_params(cfg.k, cfg.strength);
    size_t t1_temp_bytes = 0;
    CHECK(launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                          nullptr, nullptr, d_counter, cap,
                          nullptr, &t1_temp_bytes));
    // SoA output: meta (uint64) + mi (uint32). Same 12 B/pair as the old
    // AoS struct, but the two streams can be freed independently — we
    // drop d_t1_mi as soon as CUB consumes it in the T1 sort phase.
    uint64_t* d_t1_meta = nullptr;
    uint32_t* d_t1_mi   = nullptr;
    void*     d_t1_match_temp = nullptr;

    // Cut #4 (minimal tier): T1 match sliced per section_l.
    // Without slicing, T1 match peaks at d_xs (cap × 8) + d_t1_meta
    // (cap × 8) + d_t1_mi (cap × 4) + temp ≈ 5280 MB at k=28 — the new
    // bottleneck after cuts #1+#2+#3 brought T1 sort, T2 sort, and T3
    // match below 4 GiB. Each section_l pass writes to cap/N device
    // staging buffers, D2H to scratch.h_meta + a per-plot h_t1_mi
    // accumulator. After all passes, d_xs is freed and d_t1_mi is
    // re-hydrated full-cap for the upcoming T1 sort. Peak: 2080
    // (d_xs) + 12 cap/N (stage) + temp ≈ 2940 MB at N=4. h_meta
    // already holds the unsorted meta when entering T1 sort, so the
    // existing parking step below becomes a no-op (gated on
    // d_t1_meta != nullptr).
    // Tiny stages a full L section and one bucket from its matching R
    // section. Each pass appends its T1 output to h_meta and h_t1_mi.
    bool const tiny_t1_match = (scratch.tiny_mode && h_xs_pinned != nullptr);

    if (tiny_t1_match) {
        uint32_t const num_sections   = 1u << t1p.num_section_bits;
        uint32_t const num_match_keys = 1u << t1p.num_match_key_bits;
        uint32_t const t1_num_buckets = num_sections * num_match_keys;
        // Per-bucket-pair staging cap = ceil(cap / num_buckets) × 5/4.
        // Saves the per-section-cap allocation (4× smaller staging).
        uint64_t const t1_bucket_pair_cap =
            ((cap + uint64_t(t1_num_buckets) - 1) / uint64_t(t1_num_buckets))
            * 5ULL / 4ULL;

        // Pre-compute per-section per-bucket entry boundaries in
        // h_xs_pinned. h_xs_pinned is sorted by match_info, so within
        // section s the bucket-ids are contiguous; binary-search the
        // boundary between bucket b-1 and bucket b. Offsets are
        // RELATIVE to h_xs_section_starts[s].
        int const t1_bucket_shift = t1p.num_match_target_bits;
        std::vector<std::vector<uint64_t>> section_bucket_starts(
            num_sections, std::vector<uint64_t>(num_match_keys + 1));
        for (uint32_t s = 0; s < num_sections; ++s) {
            uint64_t const s_off  = h_xs_section_starts[s];
            uint64_t const s_size = h_xs_section_starts[s + 1] - s_off;
            section_bucket_starts[s][0] = 0;
            section_bucket_starts[s][num_match_keys] = s_size;
            for (uint32_t b = 1; b < num_match_keys; ++b) {
                uint32_t const target_bucket = s * num_match_keys + b;
                uint64_t lo = 0, hi = s_size;
                while (lo < hi) {
                    uint64_t mid = lo + (hi - lo) / 2;
                    uint32_t const bm =
                        h_xs_pinned[s_off + mid].match_info >> t1_bucket_shift;
                    if (bm < target_bucket) lo = mid + 1;
                    else                    hi = mid;
                }
                section_bucket_starts[s][b] = lo;
            }
        }

        // Sub-tile size = max over all section pairs of
        // (L_section_size + max R bucket in matching R section).
        uint64_t max_pair = 0;
        for (uint32_t s = 0; s < num_sections; ++s) {
            uint64_t const sl_size =
                h_xs_section_starts[s + 1] - h_xs_section_starts[s];
            uint32_t const sr = matching_section_host(s, t1p.num_section_bits);
            uint64_t r_max_bucket = 0;
            for (uint32_t b = 0; b < num_match_keys; ++b) {
                uint64_t const b_size =
                    section_bucket_starts[sr][b + 1] -
                    section_bucket_starts[sr][b];
                if (b_size > r_max_bucket) r_max_bucket = b_size;
            }
            uint64_t const sub_pair = sl_size + r_max_bucket;
            if (sub_pair > max_pair) max_pair = sub_pair;
        }

        XsCandidateGpu* d_xs_tile = nullptr;
        uint64_t* d_t1_meta_stage = nullptr;
        uint32_t* d_t1_mi_stage   = nullptr;
        s_malloc(stats, d_xs_tile, max_pair * sizeof(XsCandidateGpu), "d_xs_tile_pinned");
        s_malloc(stats, d_t1_meta_stage, t1_bucket_pair_cap * sizeof(uint64_t), "d_t1_meta_stage");
        s_malloc(stats, d_t1_mi_stage,   t1_bucket_pair_cap * sizeof(uint32_t), "d_t1_mi_stage");
        allocate_index(t1p, d_t1_match_temp, t1_temp_bytes, "d_t1_match_temp");

        auto* const h_t1_mi = stage_keys;

        uint64_t host_offset = 0;
        for (uint32_t section_l = 0; section_l < num_sections; ++section_l) {
            uint32_t const section_r = matching_section_host(section_l, t1p.num_section_bits);
            uint64_t const l_off = h_xs_section_starts[section_l];
            uint64_t const l_n   = h_xs_section_starts[section_l + 1] - l_off;
            uint64_t const r_sec_off = h_xs_section_starts[section_r];
            if (!l_n || r_sec_off == h_xs_section_starts[section_r + 1]) continue;

            // Keep L at the edge selected by section order. Each R bucket
            // abuts L, so prepare sees the same contiguous, sorted rows.
            bool const l_first = section_l < section_r;
            auto* const d_xs_l = l_first ? d_xs_tile : d_xs_tile + (max_pair - l_n);
            CHECK(cudaMemcpyAsync(d_xs_l, h_xs_pinned + l_off, l_n * sizeof(XsCandidateGpu),
                                  cudaMemcpyHostToDevice, stream));

            for (uint32_t mk = 0; mk < num_match_keys; ++mk) {
                uint64_t const r_buck_off_in_sec = section_bucket_starts[section_r][mk];
                uint64_t const r_buck_n =
                    section_bucket_starts[section_r][mk + 1] - r_buck_off_in_sec;
                if (!r_buck_n) continue;
                uint64_t const r_buck_abs_off = r_sec_off + r_buck_off_in_sec;
                uint64_t const total_for_pass = l_n + r_buck_n;
                uint32_t const bucket_begin = section_l * num_match_keys + mk;
                uint32_t const bucket_end   = bucket_begin + 1;

                auto* const d_xs_r = l_first ? d_xs_l + l_n : d_xs_l - r_buck_n;
                auto* const d_xs_pair = l_first ? d_xs_l : d_xs_r;
                CHECK(cudaMemcpyAsync(d_xs_r, h_xs_pinned + r_buck_abs_off,
                                      r_buck_n * sizeof(XsCandidateGpu), cudaMemcpyHostToDevice, stream));

                CHECK(launch_t1_match_prepare(t1p, d_xs_pair, total_for_pass,
                                              d_counter, d_t1_match_temp,
                                              &t1_temp_bytes, stream));

                CHECK(launch_t1_match_range(
                    cfg.plot_id.data(), t1p, d_xs_pair, total_for_pass,
                    d_t1_meta_stage, d_t1_mi_stage, d_counter, t1_bucket_pair_cap,
                    d_t1_match_temp, bucket_begin, bucket_end, stream));

                uint64_t pass_count = 0;
                CHECK(cudaMemcpyAsync(&pass_count, d_counter, sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost, stream));
                CHECK(cudaStreamSynchronize(stream));
                if (pass_count > t1_bucket_pair_cap) {
                    throw std::runtime_error(
                        "T1 match (Tiny sub-section) section_l=" +
                        std::to_string(section_l) + " mk=" + std::to_string(mk) +
                        " produced " + std::to_string(pass_count) +
                        " pairs, staging holds " + std::to_string(t1_bucket_pair_cap));
                }
                if (pass_count > cap - host_offset)
                    throw std::runtime_error("T1 overflow during tiny match");
                CHECK(cudaMemcpyAsync(scratch.h_meta + host_offset, d_t1_meta_stage,
                                      pass_count * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost, stream));
                CHECK(cudaMemcpyAsync(h_t1_mi + host_offset, d_t1_mi_stage,
                                      pass_count * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, stream));
                CHECK(cudaStreamSynchronize(stream));
                host_offset += pass_count;
            }
        }
        t1_count = host_offset;
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        validate_t1_count(t1_count, cfg.k);

        s_free(stats, d_t1_match_temp);
        s_free(stats, d_t1_mi_stage);
        s_free(stats, d_t1_meta_stage);
        s_free(stats, d_xs_tile);
    }

    // Tiny already produced both columns on the host.
    bool const tiled_t1_match = (scratch.gather_tile_count >= 2 &&
                                 scratch.h_meta != nullptr &&
                                 !scratch.tiny_mode);
    if (!tiny_t1_match && tiled_t1_match) {
        uint32_t const num_sections   = 1u << t1p.num_section_bits;
        uint32_t const num_match_keys = 1u << t1p.num_match_key_bits;
        uint64_t const tile_cap_t1    = (cap + uint64_t(num_sections) - 1)
                                        / uint64_t(num_sections);

        uint64_t* d_t1_meta_stage = nullptr;
        uint32_t* d_t1_mi_stage   = nullptr;
        s_malloc(stats, d_t1_meta_stage,  tile_cap_t1 * sizeof(uint64_t), "d_t1_meta_stage");
        s_malloc(stats, d_t1_mi_stage,    tile_cap_t1 * sizeof(uint32_t), "d_t1_mi_stage");
        allocate_index(t1p, d_t1_match_temp, t1_temp_bytes, "d_t1_match_temp");

        auto* h_t1_mi = stage_keys ? stage_keys : s_alloc_pinned_u32(stats, cap);
        CHECK(launch_t1_match_prepare(t1p, d_xs, total_xs, d_counter,
                                      d_t1_match_temp, &t1_temp_bytes,
                                      stream));

        for (uint32_t section_l = 0; section_l < num_sections; ++section_l) {
            CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
            CHECK(launch_t1_match_range(
                cfg.plot_id.data(), t1p, d_xs, total_xs,
                d_t1_meta_stage, d_t1_mi_stage, d_counter, tile_cap_t1,
                d_t1_match_temp,
                /*bucket_begin=*/section_l * num_match_keys,
                /*bucket_end=*/(section_l + 1) * num_match_keys,
                stream));

            uint64_t pass_count = 0;
            CHECK(cudaMemcpyAsync(&pass_count, d_counter, sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            if (pass_count > tile_cap_t1) {
                throw std::runtime_error(
                    "T1 match pass overflow: section_l=" +
                    std::to_string(section_l) + " produced " +
                    std::to_string(pass_count) + " pairs, staging holds " +
                    std::to_string(tile_cap_t1));
            }
            if (pass_count > cap - t1_count) throw std::runtime_error("T1 overflow");
            CHECK(cudaMemcpyAsync(scratch.h_meta + t1_count, d_t1_meta_stage,
                                  pass_count * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaMemcpyAsync(h_t1_mi + t1_count, d_t1_mi_stage,
                                  pass_count * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            t1_count += pass_count;
        }
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        validate_t1_count(t1_count, cfg.k);

        s_free(stats, d_t1_match_temp);
        s_free(stats, d_t1_mi_stage);
        s_free(stats, d_t1_meta_stage);
        // d_xs fully consumed.
        s_free(stats, d_xs);

        // Re-hydrate d_t1_mi full-cap for the upcoming T1 sort.
        s_malloc(stats, d_t1_mi, cap * sizeof(uint32_t), "d_t1_mi");
        CHECK(cudaMemcpyAsync(d_t1_mi, h_t1_mi,
                              t1_count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (!stage_keys) s_free_pinned(stats, h_t1_mi);
        // d_t1_meta stays null — h_meta has the unsorted meta, the
        // existing park step below is gated on d_t1_meta and becomes
        // a no-op. Cut #1's gather phase H2Ds h_meta back into d_t1_meta
        // before the gather (line ~1110).
    } else if (!tiny_t1_match) {
        // Plain / Compact non-tiled path. Tiny already handled above.
        s_malloc(stats, d_t1_meta,        cap * sizeof(uint64_t), "d_t1_meta");
        s_malloc(stats, d_t1_mi,          cap * sizeof(uint32_t), "d_t1_mi");
        allocate_index(t1p, d_t1_match_temp, t1_temp_bytes, "d_t1_match_temp");

        CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
        CHECK(launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                              d_t1_meta, d_t1_mi, d_counter, cap,
                              d_t1_match_temp, &t1_temp_bytes, stream));

        CHECK(cudaMemcpy(&t1_count, d_counter, sizeof(uint64_t),
                         cudaMemcpyDeviceToHost));
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        validate_t1_count(t1_count, cfg.k);

        s_free(stats, d_t1_match_temp);
        // Xs fully consumed.
        s_free(stats, d_xs);
    }

    // Compact-streaming: park d_t1_meta on pinned host across T1 sort.
    // The sort only needs d_t1_mi as key; d_t1_meta is only consumed
    // by the final gather_u64 at the end of this phase. Parking drops
    // the T1 sort live set by ~2 GB at k=28. No-op when scratch.h_meta
    // is nullptr (plain streaming) OR when cut #4 (tiled_t1_match)
    // wrote h_meta directly per-pass (d_t1_meta is null), or Compact
    // has room to retain the column.
    if (have_h_meta && d_t1_meta && !keep_keys) {
        // Role 1 of 3: the T1 meta park. Released after the rehydrate below,
        // so its coverage never outlives the role.
        if (want_h_meta_spill) {
            t1_meta_spill = std::make_unique<pos2gpu::SpillBuffer>(
                ensure_spill_engine(), sizeof(uint64_t), cap);
            t1_meta_spill->write_from_device(d_t1_meta, 0, t1_count);
        } else {
            CHECK(cudaMemcpyAsync(scratch.h_meta, d_t1_meta,
                                  t1_count * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, stream));
        }
        s_free(stats, d_t1_meta);
        d_t1_meta = nullptr;
    }

    // ---------- Phase T1 sort ----------
    stats.phase = "T1 sort";
    uint32_t* d_t1_merged_vals  = nullptr;

    // Cut #5 (minimal tier): tile T1 sort with N=gather_tile_count and
    // accumulate sorted (keys, vals) runs into scratch.h_keys_merged
    // and scratch.h_t2_xbits on host. h_keys_merged's "park" lifetime
    // starts here directly (no D2H from a cap-sized device buffer
    // first). h_t2_xbits is dead until T2 sort gather (cut #2) so it
    // doubles as a temporary T1-vals accumulator across T1 sort and
    // gather. After all tiles, free per-tile + d_t1_mi, host-merge
    // (paired keys+vals, stable on key with vals tiebreak), allocate
    // d_t1_merged_vals + H2D from h_t2_xbits. d_t1_keys_merged stays
    // null — the existing T2-match rehydrate (h_keys_merged → device)
    // already covers the T2-match-side need. Drops the cap × u32 ×
    // 4 = 4180 MB peak to cap × u32 + 3 × cap/N × u32 = 1820 MB at
    // N=4 during the sort phase.
    // Partition by high bits before uploading each bucket. Sorting the
    // remaining bits with the metadata avoids a separate gather.
    if (scratch.tiny_mode) {
        int const num_top_bits = partition_bits;
        int const top_bit_offset = cfg.k - num_top_bits;
        size_t const num_buckets = size_t{1} << num_top_bits;
        auto* const h_part_vals = stage_meta;
        std::vector<uint32_t> h_bucket_starts(num_buckets + 1);
        detail::partition_match_rows(cfg, {stage_keys, size_t(t1_count)}, scratch.h_meta, nullptr,
            scratch.h_keys_merged, h_part_vals, nullptr, h_bucket_starts, top_bit_offset);

        // Find max bucket size for per-bucket buffer sizing.
        uint32_t max_bucket = 0;
        for (size_t b = 0; b < num_buckets; ++b) {
            uint32_t const bsz = h_bucket_starts[b + 1] - h_bucket_starts[b];
            if (bsz > max_bucket) max_bucket = bsz;
        }

        // Per-bucket device sort buffers. Sized at max bucket; reused
        // across all buckets (sequential per-bucket loop).
        uint32_t* d_bk_in  = nullptr;
        uint32_t* d_bk_out = nullptr;
        uint64_t* d_bv_in  = nullptr;
        uint64_t* d_bv_out = nullptr;
        s_malloc(stats, d_bk_in,  max_bucket * sizeof(uint32_t), "d_t1_bk_in");
        s_malloc(stats, d_bk_out, max_bucket * sizeof(uint32_t), "d_t1_bk_out");
        s_malloc(stats, d_bv_in,  max_bucket * sizeof(uint64_t), "d_t1_bv_in");
        s_malloc(stats, d_bv_out, max_bucket * sizeof(uint64_t), "d_t1_bv_out");

        size_t bucket_sort_bytes = 0;
        CHECK(radix_sort_pairs(
            nullptr, bucket_sort_bytes,
            d_bk_in, d_bk_out, d_bv_in, d_bv_out,
            max_bucket, /*begin_bit=*/0, /*end_bit=*/top_bit_offset, stream));
        void* d_bucket_sort_scratch = nullptr;
        if (bucket_sort_bytes) {
            s_malloc(stats, d_bucket_sort_scratch,
                     bucket_sort_bytes, "d_t1_bucket_sort_scratch");
        }

        auto const copy = stats.download_stream(cfg.k == 28);
        for (size_t b = 0; b < num_buckets; ++b) {
            uint32_t const bstart = h_bucket_starts[b];
            uint32_t const bsz    = h_bucket_starts[b + 1] - bstart;
            if (bsz == 0) continue;

            CHECK(cudaMemcpyAsync(d_bk_in, scratch.h_keys_merged + bstart,
                                  bsz * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream));
            CHECK(cudaMemcpyAsync(d_bv_in, h_part_vals + bstart,
                                  bsz * sizeof(uint64_t),
                                  cudaMemcpyHostToDevice, stream));

            if (copy) CHECK(cudaStreamSynchronize(copy));
            size_t bsb = bucket_sort_bytes;
            CHECK(radix_sort_pairs(
                d_bucket_sort_scratch, bsb,
                d_bk_in, d_bk_out, d_bv_in, d_bv_out,
                bsz, /*begin_bit=*/0, /*end_bit=*/top_bit_offset, stream));

            if (copy) CHECK(cudaStreamSynchronize(stream));
            // T1 no longer reads h_meta after partitioning.
            CHECK(cudaMemcpyAsync(scratch.h_keys_merged + bstart, d_bk_out,
                                  bsz * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, copy ? copy : stream));
            CHECK(cudaMemcpyAsync(scratch.h_meta + bstart, d_bv_out,
                                  bsz * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, copy ? copy : stream));
        }
        CHECK(cudaStreamSynchronize(stream));
        if (copy) CHECK(cudaStreamSynchronize(copy));

        if (d_bucket_sort_scratch) s_free(stats, d_bucket_sort_scratch);
        s_free(stats, d_bv_out);
        s_free(stats, d_bv_in);
        s_free(stats, d_bk_out);
        s_free(stats, d_bk_in);

        // scratch.h_meta and scratch.h_keys_merged now hold sorted
        // (meta, mi) on host pinned. d_t1_merged_vals stays nullptr
        // (no permutation needed — meta is sorted directly). The
        // gather phase below is gated on !scratch.tiny_mode and skipped.
    }

    bool const tiled_t1_sort = (scratch.gather_tile_count >= 2 &&
                                scratch.h_keys_merged != nullptr &&
                                scratch.h_t2_xbits != nullptr &&
                                !scratch.tiny_mode);

    bool const direct_t1 = cfg.k == 28 && !staged && !tiled_t1_sort && d_t1_meta &&
        (!have_h_meta || keep_keys) && direct_streaming_t1(stats, tier_peak, cfg.k, t1_count, d_t1_mi,
            d_t1_meta, d_t1_keys_merged, d_t1_meta_sorted, stream);
    bool const indexed_t1 = tiled_t1_sort && cfg.k == 28 &&
        indexed_match(stats, tier_peak, d_t1_mi, d_t1_merged_vals, scratch.h_keys_merged, t1_count, stream);
    if (tiled_t1_sort && !indexed_t1) {
        int const N_t1 = scratch.gather_tile_count;
        uint64_t const tile_cap_t1_sort =
            (t1_count + uint64_t(N_t1) - 1) / uint64_t(N_t1);

        size_t t1_sort_bytes = 0;
        {
            cub::DoubleBuffer<uint32_t> probe_keys(nullptr, nullptr);
            cub::DoubleBuffer<uint32_t> probe_vals(nullptr, nullptr);
            CHECK(radix_sort_pairs(
                nullptr, t1_sort_bytes,
                probe_keys, probe_vals,
                tile_cap_t1_sort, 0, cfg.k, stream));
        }

        uint32_t* d_keys_tile     = nullptr;
        uint32_t* d_vals_in_tile  = nullptr;
        uint32_t* d_vals_out_tile = nullptr;
        void*     d_sort_scratch  = nullptr;
        s_malloc(stats, d_keys_tile,     tile_cap_t1_sort * sizeof(uint32_t), "d_keys_tile_t1");
        s_malloc(stats, d_vals_in_tile,  tile_cap_t1_sort * sizeof(uint32_t), "d_vals_in_tile_t1");
        s_malloc(stats, d_vals_out_tile, tile_cap_t1_sort * sizeof(uint32_t), "d_vals_out_tile_t1");
        s_malloc(stats, d_sort_scratch,  t1_sort_bytes,                       "d_sort_scratch(t1)");

        std::vector<uint64_t> tile_ends_t1(N_t1 + 1);
        tile_ends_t1[0] = 0;
        for (int t = 0; t < N_t1; ++t) {
            uint64_t const tile_start = tile_ends_t1[t];
            uint64_t const tile_end   = (tile_start + tile_cap_t1_sort < t1_count)
                                          ? tile_start + tile_cap_t1_sort : t1_count;
            tile_ends_t1[t + 1] = tile_end;
            uint64_t const tile_n = tile_end - tile_start;
            if (tile_n == 0) continue;

            init_u32_identity_offset<<<blocks(tile_n), kThreads, 0, stream>>>(
                d_vals_in_tile, tile_n, uint32_t(tile_start));
            CHECK(cudaGetLastError());

            cub::DoubleBuffer<uint32_t> dk(d_t1_mi + tile_start, d_keys_tile);
            cub::DoubleBuffer<uint32_t> dv(d_vals_in_tile, d_vals_out_tile);
            CHECK(radix_sort_pairs(
                d_sort_scratch, t1_sort_bytes,
                dk, dv,
                tile_n, /*begin_bit=*/0, /*end_bit=*/cfg.k, stream));

            CHECK(cudaMemcpyAsync(scratch.h_keys_merged + tile_start, dk.Current(),
                                  tile_n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaMemcpyAsync(scratch.h_t2_xbits + tile_start, dv.Current(),
                                  tile_n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
        }
        CHECK(cudaStreamSynchronize(stream));

        s_free(stats, d_sort_scratch);
        s_free(stats, d_vals_out_tile);
        s_free(stats, d_vals_in_tile);
        s_free(stats, d_keys_tile);
        s_free(stats, d_t1_mi);

        detail::merge_pair_tiles(cfg, tile_ends_t1, scratch.h_keys_merged, scratch.h_t2_xbits);

        s_malloc(stats, d_t1_merged_vals, cap * sizeof(uint32_t), "d_t1_merged_vals");
        CHECK(cudaMemcpyAsync(d_t1_merged_vals, scratch.h_t2_xbits,
                              t1_count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
        // d_t1_keys_merged stays null — h_keys_merged already has the
        // sorted T1 mi stream. The existing T2 match rehydrate path
        // (further below) reads from h_keys_merged unchanged.
    } else if (!scratch.tiny_mode && !indexed_t1 && !direct_t1) {
        d_t1_keys_merged = std::exchange(d_t1_mi, nullptr);
        sort_streaming_match_info(stats, tier_peak, cfg.k, t1_count, d_t1_keys_merged, d_t1_merged_vals, 2, stream);
        if (scratch.h_keys_merged && !keep_keys) {
            CHECK(cudaMemcpyAsync(scratch.h_keys_merged, d_t1_keys_merged,
                                  t1_count * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
            s_free(stats, d_t1_keys_merged);
            d_t1_keys_merged = nullptr;
        }
    }

    // Reload parked T1 metadata only when the sort needed its space.
    // Tiny skips the JIT-H2D: scratch.h_meta already holds SORTED meta
    // (Phase 1.3c-ii streaming partition + per-bucket sort produced
    // sorted (key, meta) pairs in scratch.h_keys_merged + scratch.h_meta).
    if (have_h_meta && !scratch.tiny_mode && !d_t1_meta && !direct_t1) {
        s_malloc(stats, d_t1_meta, cap * sizeof(uint64_t), "d_t1_meta");
        if (t1_meta_spill) {
            // drain() first: the park above is a DEFERRED write, so reading
            // without it would race the engine's own staging window.
            t1_meta_spill->drain();
            t1_meta_spill->read_to_device(d_t1_meta, 0, t1_count);
            // Role 1 is over — release it here so its temp file and coverage
            // do not outlive the role they describe.
            t1_meta_spill.reset();
        } else {
            CHECK(cudaMemcpyAsync(d_t1_meta, scratch.h_meta,
                                  t1_count * sizeof(uint64_t),
                                  cudaMemcpyHostToDevice, stream));
        }
    }


    // Cut #1 (minimal tier): tile the gather output through scratch.h_meta.
    // The unsorted-meta park lifetime ended at the H2D above (d_t1_meta now
    // owns the data device-side), so h_meta is dead and reusable as a
    // sorted-meta accumulator. We gather to a cap/N device tile, D2H to
    // h_meta, then re-hydrate d_t1_meta_sorted full-cap from h_meta before
    // T2 match. Drops gather peak from 5200 to 3380 MiB at k=28 (8 cap
    // unsorted + 8/N cap tile + 4 cap merged_vals = 12 + 8/N cap).
    bool const tiled_gather_t1 = (gather_n >= 2 && scratch.h_meta != nullptr &&
                                  !scratch.tiny_mode);
    bool const tiny_skip_gather = scratch.tiny_mode;
    if (tiny_skip_gather) {
        // Tiny T1 sort produced SORTED (meta, mi) directly into
        // scratch.h_meta + scratch.h_keys_merged. Skip the gather AND
        // skip hydrating d_t1_meta_sorted on device — Tiny T2 match
        // below uses per-section / per-bucket slices from h_meta and
        // h_keys_merged. d_t1_meta_sorted stays nullptr; downstream
        // Tiny T2 match branch handles the nullptr case.
        //
        // d_t1_meta and d_t1_merged_vals were never allocated in Tiny —
        // no free needed here.
    } else if (tiled_gather_t1) {
        uint64_t const tile_cap = (cap + uint64_t(gather_n) - 1) / uint64_t(gather_n);
        uint64_t* d_t1_meta_tile = nullptr;
        s_malloc(stats, d_t1_meta_tile, tile_cap * sizeof(uint64_t), "d_t1_meta_tile");
        for (int t = 0; t < gather_n; ++t) {
            uint64_t const tile_start = uint64_t(t) * tile_cap;
            if (tile_start >= t1_count) break;
            uint64_t const tile_end = (tile_start + tile_cap < t1_count)
                                        ? tile_start + tile_cap : t1_count;
            uint64_t const tile_n = tile_end - tile_start;
            gather_u64<<<blocks(tile_n), kThreads, 0, stream>>>(
                d_t1_meta, d_t1_merged_vals + tile_start,
                d_t1_meta_tile, tile_n);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpyAsync(scratch.h_meta + tile_start, d_t1_meta_tile,
                                  tile_n * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, stream));
        }
        s_free(stats, d_t1_meta_tile);
        s_free(stats, d_t1_meta);
        s_free(stats, d_t1_merged_vals);

        if (!scratch.stop_after_t1_sort) {
            s_malloc(stats, d_t1_meta_sorted, cap * sizeof(uint64_t), "d_t1_meta_sorted");
            CHECK(cudaMemcpyAsync(d_t1_meta_sorted, scratch.h_meta, t1_count * sizeof(uint64_t),
                                  cudaMemcpyHostToDevice, stream));
        }
    } else if (!direct_t1) {
        s_malloc(stats, d_t1_meta_sorted, cap * sizeof(uint64_t), "d_t1_meta_sorted");
        gather_u64<<<blocks(t1_count), kThreads, 0, stream>>>(
            d_t1_meta, d_t1_merged_vals, d_t1_meta_sorted, t1_count);
        CHECK(cudaGetLastError());

        s_free(stats, d_t1_meta);
        s_free(stats, d_t1_merged_vals);
    }

    if (scratch.stop_after_t1_sort) return finish_stage();
    } else if (!scratch.tiny_mode) {
        // Minimal reads the sorted metadata from device memory. The T2
        // entry below already hydrates match_info in the same order.
        s_malloc(stats, d_t1_meta_sorted, cap * sizeof(uint64_t), "d_t1_meta_sorted(start_at_t2)");
        CHECK(cudaMemcpyAsync(d_t1_meta_sorted, scratch.h_meta, t1_count * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, stream));
    }

    // ---------- Phase T2 match ----------
    stats.phase = "T2 match";
    auto t2p = make_t2_params(cfg.k, cfg.strength);
    size_t t2_temp_bytes = 0;
    CHECK(launch_t2_match(cfg.plot_id.data(), t2p, nullptr, nullptr, t1_count,
                          nullptr, nullptr, nullptr, d_counter, cap,
                          nullptr, &t2_temp_bytes));

    // Compact-streaming: H2D d_t1_keys_merged back from pinned host
    // (we parked it across T1 sort's gather peak). Tiny T2 match below
    // uses host prepare + per-bucket-pair slices, doesn't need the
    // full-cap d_t1_keys_merged on device.
    if (scratch.h_keys_merged && !scratch.tiny_mode && !d_t1_keys_merged) {
        s_malloc(stats, d_t1_keys_merged, cap * sizeof(uint32_t), "d_t1_keys_merged");
        CHECK(cudaMemcpyAsync(d_t1_keys_merged, scratch.h_keys_merged,
                              t1_count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
    }

    // In compact mode the match output is accumulated into the pinned
    // host slots (scratch.h_meta / scratch.h_t2_xbits) across several
    // passes, so the full-cap d_t2_meta / d_t2_xbits are never
    // live on device — the gather-time JIT H2D blocks below allocate
    // them when needed. In plain mode the match allocates full-cap on
    // device directly (the gather path uses them without H2D).
    uint64_t* d_t2_meta  = nullptr;
    uint32_t* d_t2_mi    = nullptr;
    uint32_t* d_t2_xbits = nullptr;
    void*     d_t2_match_temp = nullptr;
    bool const t2_compact_path = (have_h_meta &&
                                  have_t2_xbits &&
                                  !scratch.tiny_mode);
    bool const tiny_t2_match = scratch.tiny_mode;

    if (tiny_t2_match) {
        // Keep one left section on the device and stream its right buckets.
        // The host output stays separate from T1 until the last bucket.
        uint32_t const num_sections_t2   = 1u << t2p.num_section_bits;
        uint32_t const num_match_keys_t2 = 1u << t2p.num_match_key_bits;
        uint32_t const t2_num_buckets    = num_sections_t2 * num_match_keys_t2;
        // Per-bucket-pair cap: one bucket_id per pass.
        uint64_t const t2_bucket_pair_cap =
            ((cap + uint64_t(t2_num_buckets) - 1) / uint64_t(t2_num_buckets))
            * 5ULL / 4ULL;

        uint64_t* d_t2_meta_stage  = nullptr;
        uint32_t* d_t2_mi_stage    = nullptr;
        uint32_t* d_t2_xbits_stage = nullptr;
        s_malloc(stats, d_t2_meta_stage,  t2_bucket_pair_cap * sizeof(uint64_t), "d_t2_meta_stage");
        s_malloc(stats, d_t2_mi_stage,    t2_bucket_pair_cap * sizeof(uint32_t), "d_t2_mi_stage");
        s_malloc(stats, d_t2_xbits_stage, t2_bucket_pair_cap * sizeof(uint32_t), "d_t2_xbits_stage");

        auto* const h_t2_meta = stage_meta;
        auto* const h_t2_mi = stage_keys;
        auto* const h_t2_xbits = stage_xbits;

        auto const h_t2_bucket_off = prepare_slices(
            t2p, t1_count, sizeof(uint64_t), 3 * sizeof(uint32_t),
            d_t2_match_temp, t2_temp_bytes, "d_t2_match_temp");

        // Per-section L cache + per-bucket R re-load.
        int32_t cur_section_l = -1;
        uint64_t cur_l_row_start = 0;
        uint64_t* d_t2_meta_l_slice = nullptr;
        auto release_l = [&]() {
            if (d_t2_meta_l_slice) {
                s_free(stats, d_t2_meta_l_slice);
                d_t2_meta_l_slice = nullptr;
            }
            cur_section_l = -1;
        };
        auto ensure_l = [&](uint32_t section_l) {
            if (static_cast<int32_t>(section_l) == cur_section_l) return;
            release_l();
            cur_l_row_start = h_t2_bucket_off[section_l * num_match_keys_t2];
            uint64_t const l_end = h_t2_bucket_off[(section_l + 1) * num_match_keys_t2];
            uint64_t const l_count = l_end - cur_l_row_start;
            if (l_count > 0) {
                s_malloc(stats, d_t2_meta_l_slice,
                         l_count * sizeof(uint64_t), "d_t2_meta_l_slice");
                CHECK(cudaMemcpyAsync(d_t2_meta_l_slice,
                                      scratch.h_meta + cur_l_row_start,
                                      l_count * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream));
                CHECK(cudaStreamSynchronize(stream));
            }
            cur_section_l = static_cast<int32_t>(section_l);
        };

        t2_count = 0;
        for (uint32_t bucket_id = 0; bucket_id < t2_num_buckets; ++bucket_id) {
            uint32_t const section_l = bucket_id / num_match_keys_t2;
            uint32_t const section_r = matching_section_host(section_l, t2p.num_section_bits);
            uint32_t const mk        = bucket_id % num_match_keys_t2;
            uint32_t const r_bucket_id = section_r * num_match_keys_t2 + mk;

            ensure_l(section_l);

            uint64_t const r_row_start = h_t2_bucket_off[r_bucket_id];
            uint64_t const r_row_end   = h_t2_bucket_off[r_bucket_id + 1];
            uint64_t const r_count     = r_row_end - r_row_start;

            uint64_t* d_t2_meta_r_bucket = nullptr;
            uint32_t* d_t2_mi_r_bucket   = nullptr;
            if (r_count > 0 && d_t2_meta_l_slice) {
                s_malloc(stats, d_t2_meta_r_bucket,
                         r_count * sizeof(uint64_t), "d_t2_meta_r_bucket");
                s_malloc(stats, d_t2_mi_r_bucket,
                         r_count * sizeof(uint32_t), "d_t2_mi_r_bucket");
                CHECK(cudaMemcpyAsync(d_t2_meta_r_bucket,
                                      scratch.h_meta + r_row_start,
                                      r_count * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream));
                CHECK(cudaMemcpyAsync(d_t2_mi_r_bucket,
                                      scratch.h_keys_merged + r_row_start,
                                      r_count * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice, stream));
                CHECK(cudaStreamSynchronize(stream));

                auto match = [&](bool direct, uint64_t limit) {
                    CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
                    CHECK(launch_t2_match_section_pair_split_range(
                        cfg.plot_id.data(), t2p, d_t2_meta_l_slice, cur_l_row_start,
                        d_t2_meta_r_bucket, d_t2_mi_r_bucket, r_row_start,
                        direct ? h_t2_meta + t2_count : d_t2_meta_stage,
                        direct ? h_t2_mi + t2_count : d_t2_mi_stage,
                        direct ? h_t2_xbits + t2_count : d_t2_xbits_stage,
                        d_counter, limit, d_t2_match_temp, bucket_id, bucket_id + 1, stream));
                    return read_match_count(d_counter, stream);
                };
                auto copy = [&](uint64_t count) {
                    CHECK(cudaMemcpyAsync(h_t2_meta + t2_count, d_t2_meta_stage,
                                          count * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
                    CHECK(cudaMemcpyAsync(h_t2_mi + t2_count, d_t2_mi_stage,
                                          count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                    CHECK(cudaMemcpyAsync(h_t2_xbits + t2_count, d_t2_xbits_stage,
                                          count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
                    CHECK(cudaStreamSynchronize(stream));
                };
                t2_count += collect_match_bucket(t2_bucket_pair_cap, cap - t2_count, match, copy);

                s_free(stats, d_t2_mi_r_bucket);
                s_free(stats, d_t2_meta_r_bucket);
            }
        }
        release_l();
        if (t2_count > cap) throw std::runtime_error("T2 overflow");

        s_free(stats, d_t2_match_temp);
        s_free(stats, d_t2_xbits_stage);
        s_free(stats, d_t2_mi_stage);
        s_free(stats, d_t2_meta_stage);

    } else if (t2_compact_path) {
        // Stages 2+3: N-tile T2 match into cap/N device staging, D2H
        // each pass into pinned host accumulators. Peak during match
        // drops from cap*(8+4+4) = 4160 MB at k=28 to
        // tile_cap*(8+4+4) = 4160/N MB, at the cost of N-1 extra PCIe
        // round-trips and a pinned match-key column.
        //
        // At k28 the default staging sizes are 1040 MiB for Compact
        // and 260 MiB for Minimal.
        //
        // Bucket count constraint: N must divide t2_num_buckets evenly
        // (equivalently, N ≤ t2_num_buckets and both powers of 2).
        // num_buckets = (1<<section_bits) * (1<<match_key_bits). At
        // strength=2 num_match_key_bits=2, so buckets = 16 regardless
        // of k. N=2 → 8 buckets/pass; N=8 → 2 buckets/pass; N=16 → 1.
        uint32_t const t2_num_buckets = (1u << t2p.num_section_bits)
                                      * (1u << t2p.num_match_key_bits);
        int const N = scratch.t2_tile_count;
        if (N < 2 || (N & (N - 1)) != 0) {
            throw std::runtime_error(
                "scratch.t2_tile_count must be a power of 2 ≥ 2 (got " +
                std::to_string(N) + ")");
        }
        if (static_cast<uint32_t>(N) > t2_num_buckets) {
            throw std::runtime_error(
                "scratch.t2_tile_count " + std::to_string(N) +
                " exceeds t2_num_buckets " + std::to_string(t2_num_buckets));
        }
        uint64_t const t2_tile_cap = (cap + uint64_t(N) - 1) / uint64_t(N);

        uint64_t* d_t2_meta_stage  = nullptr;
        uint32_t* d_t2_mi_stage    = nullptr;
        uint32_t* d_t2_xbits_stage = nullptr;
        // With the extra Compact column, retain the larger metadata
        // and park only keys and Xbits. The host key slot is idle
        // from T1 sort until T2 completes and needs no new allocation.
        bool const resident_meta = keep_keys && stage_keys &&
            vram_fits(tier_peak, stats.live, (cap + t2_tile_cap) * sizeof(uint64_t) + t2_temp_bytes);
        if (resident_meta)
            s_malloc(stats, d_t2_meta, cap * sizeof(uint64_t), "d_t2_meta");
        else
            s_malloc(stats, d_t2_meta_stage, t2_tile_cap * sizeof(uint64_t), "d_t2_meta_stage");
        s_malloc(stats, d_t2_xbits_stage, t2_tile_cap * sizeof(uint32_t), "d_t2_xbits_stage");
        // Four or more Compact passes leave enough space for the whole
        // key column alongside the two other tiles and the match index.
        bool const direct_keys = !resident_meta && tier == StreamingTier::Compact &&
            vram_fits(tier_peak, stats.live, cap * sizeof(uint32_t) + t2_temp_bytes);
        // The same pinned key column receives the indexed sort. Write
        // to it directly when the staging tile would displace the index.
        bool const host_keys = tight_minimal && stage_keys;
        if (direct_keys)
            s_malloc(stats, d_t2_mi, cap * sizeof(uint32_t), "d_t2_mi");
        else if (!host_keys)
            s_malloc(stats, d_t2_mi_stage, t2_tile_cap * sizeof(uint32_t), "d_t2_mi_stage");
        allocate_index(t2p, d_t2_match_temp, t2_temp_bytes, "d_t2_match_temp");

        // scratch.h_meta (cap * u64) doubles as the pinned accumulator
        // for T2 meta — its T1 meta park lifetime ended at T1 gather.
        uint64_t* const h_t2_meta  = scratch.h_meta;
        uint32_t* const h_t2_xbits = scratch.h_t2_xbits;
        // Role 2 of 3: the T2 meta park. Role 1's buffer was already released
        // at the T1 rehydrate, so this is a fresh SpillBuffer with fresh
        // coverage over the same logical allocation.
        if (want_h_meta_spill && !resident_meta) {
            t2_meta_spill = std::make_unique<pos2gpu::SpillBuffer>(
                ensure_spill_engine(), sizeof(uint64_t), cap);
        }
        uint32_t* h_t2_mi = direct_keys ? nullptr : stage_keys ? stage_keys : s_alloc_pinned_u32(stats, cap);
        if (!direct_keys && !h_t2_mi) throw std::runtime_error("pinned alloc for h_t2_mi failed");

        CHECK(launch_t2_match_prepare(cfg.plot_id.data(), t2p,
                                      d_t1_keys_merged, t1_count,
                                      d_counter,
                                      d_t2_match_temp, &t2_temp_bytes,
                                      stream));

        auto run_pass = [&](uint32_t b_begin, uint32_t b_end,
                            uint64_t host_offset) -> uint64_t {
            CHECK(launch_t2_match_range(cfg.plot_id.data(), t2p,
                                        d_t1_meta_sorted, d_t1_keys_merged, t1_count,
                                        resident_meta ? d_t2_meta + host_offset : d_t2_meta_stage,
                                        direct_keys ? d_t2_mi + host_offset :
                                        host_keys ? h_t2_mi + host_offset : d_t2_mi_stage,
                                        d_t2_xbits_stage, d_counter, std::min(t2_tile_cap, cap - host_offset),
                                        d_t2_match_temp,
                                        b_begin, b_end, stream));
            uint64_t pass_count = 0;
            CHECK(cudaMemcpyAsync(&pass_count, d_counter, sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            if (pass_count > t2_tile_cap) {
                throw std::runtime_error(
                    "T2 match pass overflow: bucket range [" +
                    std::to_string(b_begin) + "," + std::to_string(b_end) +
                    ") produced " + std::to_string(pass_count) +
                    " pairs, staging holds " + std::to_string(t2_tile_cap) +
                    " (consider lower N or fall back to compact tier)");
            }
            if (pass_count > cap - host_offset) throw std::runtime_error("T2 overflow");
            if (t2_meta_spill) {
                t2_meta_spill->write_from_device(d_t2_meta_stage,
                                                 host_offset, pass_count);
            } else if (!resident_meta) {
                CHECK(cudaMemcpyAsync(h_t2_meta + host_offset, d_t2_meta_stage,
                                      pass_count * sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost, stream));
            }
            if (!direct_keys && !host_keys)
                CHECK(cudaMemcpyAsync(h_t2_mi + host_offset, d_t2_mi_stage,
                                      pass_count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
            if (t2_xbits_spill) {
                // Straight from the staging buffer to the temp file, through
                // the engine's shared windows. Appends at this pass's entry
                // offset, so the on-disk layout matches the pinned one the
                // read below expects.
                t2_xbits_spill->write_from_device(d_t2_xbits_stage,
                                                  host_offset, pass_count);
            } else {
                CHECK(cudaMemcpyAsync(h_t2_xbits + host_offset, d_t2_xbits_stage,
                                      pass_count * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost, stream));
            }
            // Reset counter so the next pass writes at index 0 of the
            // tile-cap staging buffers.
            CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
            CHECK(cudaStreamSynchronize(stream));
            return pass_count;
        };

        // N evenly-spaced bucket ranges. host_offset accumulates so each
        // pass appends to the pinned host buffer behind the prior pass.
        t2_count = 0;
        for (int pass = 0; pass < N; ++pass) {
            uint32_t const b_begin = uint32_t(uint64_t(pass)     * t2_num_buckets / uint64_t(N));
            uint32_t const b_end   = uint32_t(uint64_t(pass + 1) * t2_num_buckets / uint64_t(N));
            t2_count += run_pass(b_begin, b_end, /*host_offset=*/t2_count);
        }
        if (t2_count > cap) throw std::runtime_error("T2 overflow");

        s_free(stats, d_t2_match_temp);
        s_free(stats, d_t2_meta_stage);
        s_free(stats, d_t2_mi_stage);
        s_free(stats, d_t2_xbits_stage);
        s_free(stats, d_t1_meta_sorted);
        s_free(stats, d_t1_keys_merged);

        if (!direct_keys) {
            s_malloc(stats, d_t2_mi, cap * sizeof(uint32_t), "d_t2_mi");
            CHECK(cudaMemcpyAsync(d_t2_mi, h_t2_mi, t2_count * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream));
            CHECK(cudaStreamSynchronize(stream));
        }
        if (!stage_keys) s_free_pinned(stats, h_t2_mi);
    } else if (!tiny_t2_match) {
        // Plain streaming: single-pass full-cap match. Unchanged behavior.
        s_malloc(stats, d_t2_meta,       cap * sizeof(uint64_t), "d_t2_meta");
        s_malloc(stats, d_t2_mi,         cap * sizeof(uint32_t), "d_t2_mi");
        s_malloc(stats, d_t2_xbits,      cap * sizeof(uint32_t), "d_t2_xbits");
        allocate_index(t2p, d_t2_match_temp, t2_temp_bytes, "d_t2_match_temp");

        CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
        CHECK(launch_t2_match(cfg.plot_id.data(), t2p,
                              d_t1_meta_sorted, d_t1_keys_merged, t1_count,
                              d_t2_meta, d_t2_mi, d_t2_xbits,
                              d_counter, cap,
                              d_t2_match_temp, &t2_temp_bytes, stream));

        CHECK(cudaMemcpy(&t2_count, d_counter, sizeof(uint64_t),
                         cudaMemcpyDeviceToHost));
        if (t2_count > cap) throw std::runtime_error("T2 overflow");

        s_free(stats, d_t2_match_temp);
        s_free(stats, d_t1_meta_sorted);
        s_free(stats, d_t1_keys_merged);
    }

    // ---------- Phase T2 sort ----------
    stats.phase = "T2 sort";

    if (scratch.tiny_mode) {
        // Matching has finished reading T1. Partition the new columns
        // directly into those retired buffers, preserving every row.
        unsigned const bits = partition_bits;
        unsigned const shift = cfg.k - bits;
        std::vector<uint32_t> starts((1u << bits) + 1);
        detail::partition_match_rows(cfg, {stage_keys, size_t(t2_count)}, stage_meta, stage_xbits,
            scratch.h_keys_merged, scratch.h_meta, scratch.h_t2_xbits, starts, shift);

        uint32_t largest = 0;
        for (size_t b = 1; b < starts.size(); ++b)
            largest = std::max(largest, starts[b] - starts[b - 1]);
        uint64_t *packed = nullptr, *alternate = nullptr, *meta = nullptr, *sorted = nullptr;
        s_malloc(stats, packed, largest * sizeof(uint64_t), "T2 packed keys");
        s_malloc(stats, alternate, largest * sizeof(uint64_t), "T2 key scratch");
        s_malloc(stats, meta, largest * sizeof(uint64_t), "T2 bucket metadata");
        s_malloc(stats, sorted, largest * sizeof(uint64_t), "T2 sorted metadata");
        size_t temp_bytes = 0;
        CHECK(radix_sort_pairs(nullptr, temp_bytes,
            packed, alternate, meta, sorted, largest, 32, 32 + shift, stream));
        void* temp = nullptr;
        s_malloc(stats, temp, temp_bytes, "T2 bucket sort");

        auto const copy = stats.download_stream(cfg.k == 28 && !peer);
        for (size_t b = 1; b < starts.size(); ++b) {
            auto const first = starts[b - 1];
            auto const count = starts[b] - first;
            if (!count) continue;
            auto const bytes = count * sizeof(uint32_t);
            // Upload to alternate and meta while packed and sorted drain.
            // Wait for that download before reusing either output.
            auto* keys = reinterpret_cast<uint32_t*>(alternate);
            auto* xbits = keys + count;
            CHECK(cudaMemcpyAsync(keys, scratch.h_keys_merged + first, bytes, cudaMemcpyHostToDevice, stream));
            CHECK(cudaMemcpyAsync(xbits, scratch.h_t2_xbits + first, bytes, cudaMemcpyHostToDevice, stream));
            CHECK(cudaMemcpyAsync(meta, scratch.h_meta + first, bytes * 2, cudaMemcpyHostToDevice, stream));
            if (copy) CHECK(cudaStreamSynchronize(copy));
            pack_match_keys<<<blocks(count), kThreads, 0, stream>>>(keys, xbits, packed, count);
            CHECK(cudaGetLastError());
            size_t bytes_available = temp_bytes;
            CHECK(radix_sort_pairs(temp, bytes_available,
                packed, alternate, meta, sorted, count, 32, 32 + shift, stream));
            keys = reinterpret_cast<uint32_t*>(packed);
            xbits = keys + count;
            unpack_match_keys<<<blocks(count), kThreads, 0, stream>>>(alternate, keys, xbits, count);
            CHECK(cudaGetLastError());
            if (copy) CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpyAsync(scratch.h_keys_merged + first, keys, bytes, cudaMemcpyDeviceToHost, copy ? copy : stream));
            if (peer) {
                send_peer(scratch.peer_t2_meta + first, sorted, bytes * 2);
                send_peer(scratch.peer_t2_xbits + first, xbits, bytes);
            } else {
                CHECK(cudaMemcpyAsync(scratch.h_meta + first, sorted, bytes * 2, cudaMemcpyDeviceToHost, copy ? copy : stream));
                CHECK(cudaMemcpyAsync(scratch.h_t2_xbits + first, xbits, bytes, cudaMemcpyDeviceToHost, copy ? copy : stream));
            }
        }
        CHECK(cudaStreamSynchronize(stream));
        if (copy) CHECK(cudaStreamSynchronize(copy));
        s_free(stats, temp);
        s_free(stats, sorted);
        s_free(stats, meta);
        s_free(stats, alternate);
        s_free(stats, packed);
    }

    uint32_t* d_merged_vals    = nullptr;   // merged sorted src indices.

    // Cut #5 (minimal tier): mirror of T1 sort cut #5 — tile T2 sort
    // with N=gather_tile_count, accumulate (sorted_keys, vals_perm)
    // into scratch.h_keys_merged and scratch.h_t2_xbits on host, host
    // paired merge, H2D vals back to d_merged_vals. d_t2_keys_merged
    // stays null (h_keys_merged has the data — existing T3-match
    // rehydrate path picks it up). Drops the cap × u32 × 4 = 4170 MB
    // sort peak to cap × u32 + 3 × cap/N × u32 = 1820 MB at N=4.
    bool const tiled_t2_sort = (scratch.gather_tile_count >= 2 &&
                                scratch.h_keys_merged != nullptr &&
                                scratch.h_t2_xbits != nullptr &&
                                !scratch.tiny_mode);

    bool const indexed_t2 = tiled_t2_sort && cfg.k == 28 &&
        indexed_match(stats, tier_peak, d_t2_mi, d_merged_vals, scratch.h_keys_merged, t2_count, stream);
    if (tiled_t2_sort && !indexed_t2) {
        int const N_t2 = scratch.gather_tile_count;
        uint64_t const tile_cap_t2_sort =
            (t2_count + uint64_t(N_t2) - 1) / uint64_t(N_t2);

        size_t t2_sort_bytes = 0;
        {
            cub::DoubleBuffer<uint32_t> probe_keys(nullptr, nullptr);
            cub::DoubleBuffer<uint32_t> probe_vals(nullptr, nullptr);
            CHECK(radix_sort_pairs(
                nullptr, t2_sort_bytes,
                probe_keys, probe_vals,
                tile_cap_t2_sort, 0, cfg.k, stream));
        }

        uint32_t* d_keys_tile     = nullptr;
        uint32_t* d_vals_in_tile  = nullptr;
        uint32_t* d_vals_out_tile = nullptr;
        void*     d_sort_scratch  = nullptr;
        s_malloc(stats, d_keys_tile,     tile_cap_t2_sort * sizeof(uint32_t), "d_keys_tile_t2");
        s_malloc(stats, d_vals_in_tile,  tile_cap_t2_sort * sizeof(uint32_t), "d_vals_in_tile_t2");
        s_malloc(stats, d_vals_out_tile, tile_cap_t2_sort * sizeof(uint32_t), "d_vals_out_tile_t2");
        s_malloc(stats, d_sort_scratch,  t2_sort_bytes,                       "d_sort_scratch(t2)");

        // Upload the x-bits before the first tile returns. Their host
        // column can then hold the permutation until the merge completes.
        s_malloc(stats, d_t2_xbits, cap * sizeof(uint32_t), "d_t2_xbits");
        CHECK(cudaMemcpyAsync(d_t2_xbits, scratch.h_t2_xbits, t2_count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
        auto* h_t2_sort_vals = scratch.h_t2_xbits;

        std::vector<uint64_t> tile_ends_t2(N_t2 + 1);
        tile_ends_t2[0] = 0;
        for (int t = 0; t < N_t2; ++t) {
            uint64_t const tile_start = tile_ends_t2[t];
            uint64_t const tile_end   = (tile_start + tile_cap_t2_sort < t2_count)
                                          ? tile_start + tile_cap_t2_sort : t2_count;
            tile_ends_t2[t + 1] = tile_end;
            uint64_t const tile_n = tile_end - tile_start;
            if (tile_n == 0) continue;

            init_u32_identity_offset<<<blocks(tile_n), kThreads, 0, stream>>>(
                d_vals_in_tile, tile_n, uint32_t(tile_start));
            CHECK(cudaGetLastError());

            cub::DoubleBuffer<uint32_t> dk(d_t2_mi + tile_start, d_keys_tile);
            cub::DoubleBuffer<uint32_t> dv(d_vals_in_tile, d_vals_out_tile);
            CHECK(radix_sort_pairs(
                d_sort_scratch, t2_sort_bytes,
                dk, dv,
                tile_n, /*begin_bit=*/0, /*end_bit=*/cfg.k, stream));

            CHECK(cudaMemcpyAsync(scratch.h_keys_merged + tile_start, dk.Current(),
                                  tile_n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaMemcpyAsync(h_t2_sort_vals + tile_start, dv.Current(),
                                  tile_n * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost, stream));
        }
        CHECK(cudaStreamSynchronize(stream));

        s_free(stats, d_sort_scratch);
        s_free(stats, d_vals_out_tile);
        s_free(stats, d_vals_in_tile);
        s_free(stats, d_keys_tile);
        s_free(stats, d_t2_mi);

        detail::merge_pair_tiles(cfg, tile_ends_t2, scratch.h_keys_merged, h_t2_sort_vals);

        s_malloc(stats, d_merged_vals, cap * sizeof(uint32_t), "d_merged_vals");
        CHECK(cudaMemcpyAsync(d_merged_vals, h_t2_sort_vals,
                              t2_count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
        // d_t2_keys_merged stays null — h_keys_merged has the sorted
        // T2 mi stream. Existing T3-match rehydrate reads h_keys_merged.
    } else if (!scratch.tiny_mode && !indexed_t2) {
        d_t2_keys_merged = std::exchange(d_t2_mi, nullptr);
        sort_streaming_match_info(stats, tier_peak, cfg.k, t2_count, d_t2_keys_merged, d_merged_vals, 4, stream);
    }

    // Compact: park sorted T2 keys if the gather needs their space
    // (no-op when cut #5 already wrote h_keys_merged directly — gated
    // on d_t2_keys_merged != nullptr).
    if (scratch.h_keys_merged && d_t2_keys_merged && !keep_keys) {
        CHECK(cudaMemcpyAsync(scratch.h_keys_merged, d_t2_keys_merged,
                              t2_count * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, stream));
        s_free(stats, d_t2_keys_merged);
        d_t2_keys_merged = nullptr;
    }

    // The tiled radix fallback uses the host X-bit slot for its row
    // permutation. In that case release the device X-bits before loading
    // metadata. An indexed sort leaves the original host column intact.
    bool const tiled_gather_t2 = (gather_n >= 2 &&
                                  scratch.h_meta != nullptr &&
                                  scratch.h_t2_xbits != nullptr &&
                                  !scratch.tiny_mode);


    if (tiled_gather_t2) {
        uint64_t const tile_cap_t2 = (cap + uint64_t(gather_n) - 1) / uint64_t(gather_n);

        bool const parked_xbits = d_t2_xbits != nullptr;
        if (parked_xbits) {
            uint32_t* d_t2_xbits_tile = nullptr;
            s_malloc(stats, d_t2_xbits_tile, tile_cap_t2 * sizeof(uint32_t), "d_t2_xbits_tile");
            for (int t = 0; t < gather_n; ++t) {
                uint64_t const tile_start = uint64_t(t) * tile_cap_t2;
                if (tile_start >= t2_count) break;
                uint64_t const tile_end = (tile_start + tile_cap_t2 < t2_count)
                                            ? tile_start + tile_cap_t2 : t2_count;
                uint64_t const tile_n = tile_end - tile_start;
                gather_u32<<<blocks(tile_n), kThreads, 0, stream>>>(
                    d_t2_xbits, d_merged_vals + tile_start,
                    d_t2_xbits_tile, tile_n);
                CHECK(cudaGetLastError());
                if (peer) send_peer(scratch.peer_t2_xbits + tile_start, d_t2_xbits_tile, tile_n * sizeof(uint32_t));
                else CHECK(cudaMemcpyAsync(scratch.h_t2_xbits + tile_start, d_t2_xbits_tile, tile_n * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost, stream));
            }
            s_free(stats, d_t2_xbits_tile);
            s_free(stats, d_t2_xbits);
        }

        // -- meta gather: hydrate d_t2_meta, gather per tile to host --
        s_malloc(stats, d_t2_meta, cap * sizeof(uint64_t), "d_t2_meta");
        CHECK(cudaMemcpyAsync(d_t2_meta, scratch.h_meta,
                              t2_count * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, stream));
        uint64_t* d_t2_meta_tile = nullptr;
        s_malloc(stats, d_t2_meta_tile, tile_cap_t2 * sizeof(uint64_t), "d_t2_meta_tile");
        for (int t = 0; t < gather_n; ++t) {
            uint64_t const tile_start = uint64_t(t) * tile_cap_t2;
            if (tile_start >= t2_count) break;
            uint64_t const tile_end = (tile_start + tile_cap_t2 < t2_count)
                                        ? tile_start + tile_cap_t2 : t2_count;
            uint64_t const tile_n = tile_end - tile_start;
            gather_u64<<<blocks(tile_n), kThreads, 0, stream>>>(
                d_t2_meta, d_merged_vals + tile_start,
                d_t2_meta_tile, tile_n);
            CHECK(cudaGetLastError());
            if (peer) send_peer(scratch.peer_t2_meta + tile_start, d_t2_meta_tile, tile_n * sizeof(uint64_t));
            else CHECK(cudaMemcpyAsync(scratch.h_meta + tile_start, d_t2_meta_tile, tile_n * sizeof(uint64_t),
                                       cudaMemcpyDeviceToHost, stream));
        }
        s_free(stats, d_t2_meta_tile);
        s_free(stats, d_t2_meta);

        if (!parked_xbits) {
            s_malloc(stats, d_t2_xbits, cap * sizeof(uint32_t), "d_t2_xbits");
            CHECK(cudaMemcpyAsync(d_t2_xbits, scratch.h_t2_xbits, t2_count * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream));
            d_t2_xbits_sorted = std::exchange(d_merged_vals, nullptr);
            gather_xbits<<<blocks(t2_count), kThreads, 0, stream>>>(d_t2_xbits, d_t2_xbits_sorted, t2_count);
            CHECK(cudaGetLastError());
            s_free(stats, d_t2_xbits);
            if (scratch.stop_after_t2_sort) {
                auto const bytes = t2_count * sizeof(uint32_t);
                if (peer) send_peer(scratch.peer_t2_xbits, d_t2_xbits_sorted, bytes);
                else CHECK(cudaMemcpyAsync(scratch.h_t2_xbits, d_t2_xbits_sorted, bytes,
                                           cudaMemcpyDeviceToHost, stream));
                s_free(stats, d_t2_xbits_sorted);
            }
        } else {
            s_free(stats, d_merged_vals);
        }

        if (scratch.t3_input_slice_count < 2) {
            s_malloc(stats, d_t2_meta_sorted, cap * sizeof(uint64_t), "d_t2_meta_sorted");
            CHECK(cudaMemcpyAsync(d_t2_meta_sorted, scratch.h_meta,
                                  t2_count * sizeof(uint64_t),
                                  cudaMemcpyHostToDevice, stream));
        }

        if (parked_xbits && !scratch.stop_after_t2_sort) {
            s_malloc(stats, d_t2_xbits_sorted, cap * sizeof(uint32_t), "d_t2_xbits_sorted");
            CHECK(cudaMemcpyAsync(d_t2_xbits_sorted, scratch.h_t2_xbits, t2_count * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream));
        }
    } else if (!scratch.tiny_mode && d_t2_meta && d_t2_xbits && d_merged_vals) {
        // Each lane overwrites its index with Xbits after reading both
        // source columns. No separate Xbits allocation or gather pass.
        s_malloc(stats, d_t2_meta_sorted, cap * sizeof(uint64_t), "d_t2_meta_sorted");
        d_t2_xbits_sorted = std::exchange(d_merged_vals, nullptr);
        gather_t2<<<blocks(t2_count), kThreads, 0, stream>>>(
            d_t2_meta, d_t2_xbits, d_t2_xbits_sorted, d_t2_meta_sorted, t2_count);
        CHECK(cudaGetLastError());
        s_free(stats, d_t2_meta);
        s_free(stats, d_t2_xbits);
    } else if (!scratch.tiny_mode) {
        // Compact-streaming: JIT H2D d_t2_meta back for gather_u64.
        if (have_h_meta && !d_t2_meta) {
            s_malloc(stats, d_t2_meta, cap * sizeof(uint64_t), "d_t2_meta");
            if (t2_meta_spill) {
                t2_meta_spill->drain();
                t2_meta_spill->read_to_device(d_t2_meta, 0, t2_count);
                t2_meta_spill.reset();   // role 2 over
            } else {
                CHECK(cudaMemcpyAsync(d_t2_meta, scratch.h_meta,
                                      t2_count * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream));
            }
        }

        s_malloc(stats, d_t2_meta_sorted, cap * sizeof(uint64_t), "d_t2_meta_sorted");
        gather_u64<<<blocks(t2_count), kThreads, 0, stream>>>(
            d_t2_meta, d_merged_vals, d_t2_meta_sorted, t2_count);
        CHECK(cudaGetLastError());
        s_free(stats, d_t2_meta);

        // Compact-streaming: JIT H2D d_t2_xbits back for gather_u32.
        if (t2_xbits_spill) {
            s_malloc(stats, d_t2_xbits, cap * sizeof(uint32_t), "d_t2_xbits");
            // drain() first: the T2-match appends above are DEFERRED writes,
            // so without this the read races its own data and SpillCoverage
            // would see the range as written while the bytes were still in a
            // staging window.
            t2_xbits_spill->drain();
            t2_xbits_spill->read_to_device(d_t2_xbits, 0, t2_count);
        } else if (scratch.h_t2_xbits) {
            s_malloc(stats, d_t2_xbits, cap * sizeof(uint32_t), "d_t2_xbits");
            CHECK(cudaMemcpyAsync(d_t2_xbits, scratch.h_t2_xbits,
                                  t2_count * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice, stream));
        }

        d_t2_xbits_sorted = std::exchange(d_merged_vals, nullptr);
        gather_xbits<<<blocks(t2_count), kThreads, 0, stream>>>(d_t2_xbits, d_t2_xbits_sorted, t2_count);
        CHECK(cudaGetLastError());
        s_free(stats, d_t2_xbits);
    }

    if (scratch.stop_after_t2_sort) return finish_stage();
    } // Xs/T1/T2 or middle stage

    auto const* t3_source_meta = peer ? scratch.peer_t2_meta : scratch.h_meta;
    auto const* t3_source_xbits = peer ? scratch.peer_t2_xbits : scratch.h_t2_xbits;
    auto const t3_copy_kind = peer ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    if (scratch.start_at_t3_match && !scratch.tiny_mode) {
        s_malloc(stats, d_t2_xbits_sorted, cap * sizeof(uint32_t), "d_t2_xbits_sorted(start_at_t3)");
        CHECK(cudaMemcpyAsync(d_t2_xbits_sorted, t3_source_xbits, t2_count * sizeof(uint32_t), t3_copy_kind, stream));
    }

    // ---------- Phase T3 match ----------
    stats.phase = "T3 match";
    auto t3p = make_t3_params(cfg.k, cfg.strength);
    size_t t3_temp_bytes = 0;
    CHECK(launch_t3_match(cfg.plot_id.data(), t3p,
                          d_t2_meta_sorted, d_t2_xbits_sorted,
                          nullptr, t2_count,
                          nullptr, d_counter, cap,
                          nullptr, &t3_temp_bytes));
    // Compact-streaming: H2D d_t2_keys_merged back for T3 match (its
    // consumer). Allocated here so d_t3 + d_t3_match_temp can pick the
    // freed region left by d_t2_meta during the meta gather above.
    // Tiny skips this — host prepare + per-bucket R slice carry mi
    // information without the full-cap device hydration.
    if (scratch.h_keys_merged && !scratch.tiny_mode && !d_t2_keys_merged) {
        s_malloc(stats, d_t2_keys_merged, cap * sizeof(uint32_t), "d_t2_keys_merged");
        CHECK(cudaMemcpyAsync(d_t2_keys_merged, scratch.h_keys_merged,
                              t2_count * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
    }

    T3PairingGpu* d_t3 = nullptr;
    void*         d_t3_match_temp = nullptr;
    uint64_t      t3_count        = 0;

    // Tiny T3 match (Phase 1.6c + 1.6d + 1.5c-a):
    //   - L (meta_l + xbits_l) cached per section_l on device.
    //   - R (meta_r + xbits_r + mi_r) per (section_l, mk) bucket slice.
    //   - Host-side prepare offsets from scratch.h_keys_merged (no
    //     d_t2_keys_merged GPU hydration).
    //   - Matches go directly into the mapped host fragment accumulator.
    //   - Uses launch_t3_match_section_pair_split_range (kernel from
    //     commit cca9287).
    bool const tiny_t3_match = scratch.tiny_mode;

    bool const t3_input_slice_path =
        !tiny_t3_match &&
        scratch.t3_input_slice_count >= 2 && scratch.h_meta != nullptr;

    bool const t3_stage_path =
        !tiny_t3_match && !t3_input_slice_path &&
        scratch.t3_tile_count >= 2 && have_h_meta && !keep_keys;

    bool const host_sort = scratch.tiny_mode || (scratch.gather_tile_count >= 2 && scratch.h_meta);
    // T2 metadata stays live during matching. Keep a separate pinned
    // accumulator for Tiny's mapped writes and for Minimal's
    // section transfers, then read it directly for the final sort.
    uint64_t* host_t3_input = nullptr;
    auto allocate_t3_accumulator = [&] {
        host_t3_input = stage_meta ? stage_meta : stats.pinned<uint64_t>(cap);
        return reinterpret_cast<T3PairingGpu*>(host_t3_input);
    };

    if (tiny_t3_match) {
        uint32_t const num_sections_t3   = 1u << t3p.num_section_bits;
        uint32_t const num_match_keys_t3 = 1u << t3p.num_match_key_bits;
        uint32_t const t3_num_buckets    = num_sections_t3 * num_match_keys_t3;

        auto const h_t3_bucket_off = prepare_slices(
            t3p, t2_count, 3 * sizeof(uint32_t), 4 * sizeof(uint32_t),
            d_t3_match_temp, t3_temp_bytes, "d_t3_match_temp");

        auto* const h_t3_acc = allocate_t3_accumulator();

        // Per-section L cache: meta_l + xbits_l.
        int32_t cur_section_l = -1;
        uint64_t cur_l_row_start = 0;
        uint64_t* d_t3_meta_l_slice = nullptr;
        uint32_t* d_t3_xbits_l_slice = nullptr;
        auto release_l = [&]() {
            if (d_t3_xbits_l_slice) { s_free(stats, d_t3_xbits_l_slice); d_t3_xbits_l_slice = nullptr; }
            if (d_t3_meta_l_slice)  { s_free(stats, d_t3_meta_l_slice);  d_t3_meta_l_slice  = nullptr; }
            cur_section_l = -1;
        };
        auto ensure_l = [&](uint32_t section_l) {
            if (static_cast<int32_t>(section_l) == cur_section_l) return;
            release_l();
            cur_l_row_start = h_t3_bucket_off[section_l * num_match_keys_t3];
            uint64_t const l_end = h_t3_bucket_off[(section_l + 1) * num_match_keys_t3];
            uint64_t const l_count = l_end - cur_l_row_start;
            if (l_count > 0) {
                s_malloc(stats, d_t3_meta_l_slice,
                         l_count * sizeof(uint64_t), "d_t3_meta_l_slice");
                s_malloc(stats, d_t3_xbits_l_slice,
                         l_count * sizeof(uint32_t), "d_t3_xbits_l_slice");
                CHECK(cudaMemcpyAsync(d_t3_meta_l_slice,
                                      t3_source_meta + cur_l_row_start,
                                      l_count * sizeof(uint64_t),
                                      t3_copy_kind, stream));
                CHECK(cudaMemcpyAsync(d_t3_xbits_l_slice,
                                      t3_source_xbits + cur_l_row_start,
                                      l_count * sizeof(uint32_t),
                                      t3_copy_kind, stream));
                CHECK(cudaStreamSynchronize(stream));
            }
            cur_section_l = static_cast<int32_t>(section_l);
        };

        // Per (section_l, mk) iteration. For each bucket_id, the kernel
        // reads L (full section) + R (one bucket) and writes matches
        // into the remaining mapped host output.
        for (uint32_t bucket_id = 0; bucket_id < t3_num_buckets; ++bucket_id) {
            uint32_t const section_l = bucket_id / num_match_keys_t3;
            uint32_t const section_r =
                matching_section_host(section_l, t3p.num_section_bits);
            uint32_t const mk        = bucket_id % num_match_keys_t3;
            uint32_t const r_bucket_id = section_r * num_match_keys_t3 + mk;

            ensure_l(section_l);

            uint64_t const r_row_start = h_t3_bucket_off[r_bucket_id];
            uint64_t const r_row_end   = h_t3_bucket_off[r_bucket_id + 1];
            uint64_t const r_count     = r_row_end - r_row_start;

            uint64_t* d_t3_meta_r_bucket  = nullptr;
            uint32_t* d_t3_xbits_r_bucket = nullptr;
            uint32_t* d_t3_mi_r_bucket    = nullptr;
            if (r_count > 0 && d_t3_meta_l_slice) {
                s_malloc(stats, d_t3_meta_r_bucket,
                         r_count * sizeof(uint64_t), "d_t3_meta_r_bucket");
                s_malloc(stats, d_t3_xbits_r_bucket,
                         r_count * sizeof(uint32_t), "d_t3_xbits_r_bucket");
                s_malloc(stats, d_t3_mi_r_bucket,
                         r_count * sizeof(uint32_t), "d_t3_mi_r_bucket");
                CHECK(cudaMemcpyAsync(d_t3_meta_r_bucket,
                                      t3_source_meta + r_row_start,
                                      r_count * sizeof(uint64_t),
                                      t3_copy_kind, stream));
                CHECK(cudaMemcpyAsync(d_t3_xbits_r_bucket,
                                      t3_source_xbits + r_row_start,
                                      r_count * sizeof(uint32_t),
                                      t3_copy_kind, stream));
                CHECK(cudaMemcpyAsync(d_t3_mi_r_bucket,
                                      scratch.h_keys_merged + r_row_start,
                                      r_count * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice, stream));
                CHECK(cudaStreamSynchronize(stream));

                uint64_t const remaining = cap - t3_count;
                // Even at capacity, count any further matches using a valid mapped pointer.
                auto* const output = remaining ? h_t3_acc + t3_count : h_t3_acc;
                CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
                CHECK(launch_t3_match_section_pair_split_range(
                    cfg.plot_id.data(), t3p,
                    d_t3_meta_l_slice, d_t3_xbits_l_slice, cur_l_row_start,
                    d_t3_meta_r_bucket, d_t3_xbits_r_bucket, d_t3_mi_r_bucket, r_row_start,
                    output, d_counter, remaining, d_t3_match_temp, bucket_id, bucket_id + 1, stream));
                auto const count = read_match_count(d_counter, stream);
                if (count > remaining) throw std::runtime_error("GPU match exceeds remaining plot capacity");
                t3_count += count;

                s_free(stats, d_t3_mi_r_bucket);
                s_free(stats, d_t3_xbits_r_bucket);
                s_free(stats, d_t3_meta_r_bucket);
            }
        }
        release_l();
        if (t3_count > cap) throw std::runtime_error("T3 overflow");

        s_free(stats, d_t3_match_temp);

        // d_t2_xbits_sorted may be still alive from the (Tiny-mode) T2
        // sort gather hydration above. Free it now (T3 match doesn't
        // need it).
        if (d_t2_xbits_sorted) {
            s_free(stats, d_t2_xbits_sorted);
            d_t2_xbits_sorted = nullptr;
        }

    } else if (t3_input_slice_path) {
        // Minimal keeps keys and x bits on the device. Copy each pair
        // of metadata sections once, then return matching fragments to
        // the pinned accumulator before reusing the output tile.
        uint32_t const t3_num_buckets = (1u << t3p.num_section_bits)
                                      * (1u << t3p.num_match_key_bits);
        uint32_t const num_sections   = 1u << t3p.num_section_bits;
        uint32_t const num_match_keys = 1u << t3p.num_match_key_bits;
        int const N = scratch.t3_input_slice_count;
        if (static_cast<uint32_t>(N) != num_sections) {
            throw std::runtime_error(
                "scratch.t3_input_slice_count must equal num_sections (= " +
                std::to_string(num_sections) + ") when active; got " +
                std::to_string(N));
        }

        // Per-section row capacity (worst-case section_count). Used as an
        // upper bound for the slice buffer; actual rows come from the
        // d_offsets D2H below. cap / num_sections gives the average
        // row size; max_pairs_per_section gives the formal upper bound,
        // and is what max_pairs_per_section() returns to the pool sizing.
        uint64_t const slice_row_cap =
            static_cast<uint64_t>(max_pairs_per_section(cfg.k, t3p.num_section_bits));
        uint64_t const slice_capacity = slice_row_cap * 2;  // section_l + section_r rows
        // Retain both input sections across tiles. Four output tiles
        // leave room for exact offsets even at the k28 admission floor.
        uint32_t const output_tiles = tight_minimal ? 4 : cfg.k == 28 ? 2 : 1;
        uint32_t const keys_per_tile = num_match_keys / output_tiles;
        uint64_t const passes = uint64_t(N) * output_tiles;
        uint64_t const t3_tile_cap = (cap + passes - 1) / passes;

        uint64_t*     d_t2_meta_slice = nullptr;
        T3PairingGpu* d_t3_stage      = nullptr;
        s_malloc(stats, d_t2_meta_slice, slice_capacity * sizeof(uint64_t), "d_t2_meta_slice");
        s_malloc(stats, d_t3_stage,      t3_tile_cap * sizeof(T3PairingGpu), "d_t3_stage");
        allocate_index(t3p, d_t3_match_temp, t3_temp_bytes, "d_t3_match_temp");

        // Per-plot pinned T3 accumulator. h_meta is in use as the T2
        // meta input source across the per-section_l loop and can't double
        // as the accumulator. Mirror the per-plot h_t2_mi pattern in
        // the T2-match compact path. Sized cap × T3PairingGpu (= cap × u64).
        auto* const h_t3_acc = allocate_t3_accumulator();

        CHECK(launch_t3_match_prepare(cfg.plot_id.data(), t3p,
                                      d_t2_keys_merged, t2_count,
                                      d_counter,
                                      d_t3_match_temp, &t3_temp_bytes,
                                      stream));

        // D2H d_offsets so the host loop can compute section_l/section_r
        // row spans. Offsets are uint64_t × (num_buckets + 1). Tiny — at
        // k=28 strength=2, num_buckets = 16, so 17 × 8 = 136 bytes.
        std::vector<uint64_t> h_offsets(t3_num_buckets + 1);
        CHECK(cudaMemcpyAsync(h_offsets.data(), d_t3_match_temp,
                              h_offsets.size() * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost, stream));
        CHECK(cudaStreamSynchronize(stream));

        if (h_offsets.front() != 0 || h_offsets.back() != t2_count ||
            !std::is_sorted(h_offsets.begin(), h_offsets.end()))
            throw std::runtime_error("Invalid T3 bucket offsets");

        // The right match increments the rotated section index. Walk
        // the resulting single cycle, keeping the right rows as the next
        // left rows. Alternate edges so a skewed pair still fits.
        uint32_t section_l = 0;
        uint64_t left = 0;
        for (uint32_t pass = 0; pass < num_sections; ++pass) {
            uint32_t const section_r =
                matching_section_host(section_l, t3p.num_section_bits);

            uint64_t const section_l_row_start = h_offsets[section_l * num_match_keys];
            uint64_t const section_l_row_end   = h_offsets[(section_l + 1) * num_match_keys];
            uint64_t const section_r_row_start = h_offsets[section_r * num_match_keys];
            uint64_t const section_r_row_end   = h_offsets[(section_r + 1) * num_match_keys];
            uint64_t const section_l_count     = section_l_row_end - section_l_row_start;
            uint64_t const section_r_count     = section_r_row_end - section_r_row_start;

            if (section_l_count + section_r_count > slice_capacity) {
                throw std::runtime_error(
                    "T3 input slice overflow: section_l=" + std::to_string(section_l) +
                    " needs " + std::to_string(section_l_count + section_r_count) +
                    " entries, slice_capacity=" + std::to_string(slice_capacity));
            }

            uint64_t const right = left ? 0 : slice_capacity - section_r_count;
            if (!pass && section_l_count)
                CHECK(cudaMemcpyAsync(d_t2_meta_slice, t3_source_meta + section_l_row_start,
                                      section_l_count * sizeof(uint64_t), t3_copy_kind, stream));
            if (section_r_count)
                CHECK(cudaMemcpyAsync(d_t2_meta_slice + right, t3_source_meta + section_r_row_start,
                                      section_r_count * sizeof(uint64_t), t3_copy_kind, stream));

            int64_t const meta_l_index_bias = int64_t(left) - int64_t(section_l_row_start);
            int64_t const meta_r_index_bias = int64_t(right) - int64_t(section_r_row_start);
            for (uint32_t tile = 0; tile < output_tiles; ++tile) {
                uint32_t const first = section_l * num_match_keys + tile * keys_per_tile;
                CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
                CHECK(launch_t3_match_section_pair_range(
                    cfg.plot_id.data(), t3p,
                    d_t2_meta_slice, d_t2_xbits_sorted, d_t2_keys_merged, t2_count,
                    d_t3_stage, d_counter, t3_tile_cap,
                    d_t3_match_temp,
                    first, first + keys_per_tile,
                    meta_l_index_bias, meta_r_index_bias,
                    stream));

                uint64_t pass_count = 0;
                CHECK(cudaMemcpyAsync(&pass_count, d_counter, sizeof(uint64_t),
                                      cudaMemcpyDeviceToHost, stream));
                CHECK(cudaStreamSynchronize(stream));
                if (pass_count > t3_tile_cap) {
                    throw std::runtime_error(
                        "T3 input-slice pass overflow: section_l=" +
                        std::to_string(section_l) + " produced " +
                        std::to_string(pass_count) + " pairs, staging holds " +
                        std::to_string(t3_tile_cap));
                }
                if (pass_count > cap - t3_count) throw std::runtime_error("T3 overflow");
                CHECK(cudaMemcpyAsync(h_t3_acc + t3_count, d_t3_stage,
                                      pass_count * sizeof(T3PairingGpu),
                                      cudaMemcpyDeviceToHost, stream));
                CHECK(cudaStreamSynchronize(stream));
                t3_count += pass_count;
            }
            section_l = section_r;
            left = right;
        }
        if (t3_count > cap) throw std::runtime_error("T3 overflow");

        // Matching is complete. Release its device storage before sorting.
        s_free(stats, d_t3_match_temp);
        s_free(stats, d_t3_stage);
        s_free(stats, d_t2_meta_slice);
        // d_t2_meta_sorted is null in this path (never allocated — data
        // stayed on h_meta), so no s_free needed.
        s_free(stats, d_t2_xbits_sorted);
        s_free(stats, d_t2_keys_merged);

    } else if (t3_stage_path) {
        // Compact/minimal-streaming T3 staging. The four T3-match input
        // buffers (d_t2_meta_sorted 2080 MB + d_t2_xbits_sorted 1040 MB
        // + d_t2_keys_merged 1040 MB at k=28) plus a full-cap d_t3
        // (2080 MB) is the new overall pipeline peak after T2-match was
        // tiled out — 6240 MiB at k=28, breaking compact's sub-6 GiB
        // target. Tiling T3 match output into cap/N device staging and
        // accumulating into h_meta (its T2-meta park lifetime ended at
        // the gather above) drops the d_t3 contribution from cap*8 to
        // cap*8/N: peak becomes 4160 + 2080/N MB. N=2 → 5200 MB at k=28.
        //
        // Once the last match finishes the full-cap sorted T2 metadata is
        // dead. Reuse it for T3 sort and park only the preceding passes.
        uint32_t const t3_num_buckets = (1u << t3p.num_section_bits)
                                      * (1u << t3p.num_match_key_bits);
        int const N = scratch.t3_tile_count;
        if ((N & (N - 1)) != 0) {
            throw std::runtime_error(
                "scratch.t3_tile_count must be a power of 2 (got " +
                std::to_string(N) + ")");
        }
        if (static_cast<uint32_t>(N) > t3_num_buckets) {
            throw std::runtime_error(
                "scratch.t3_tile_count " + std::to_string(N) +
                " exceeds t3_num_buckets " + std::to_string(t3_num_buckets));
        }
        uint64_t const t3_tile_cap = (cap + uint64_t(N) - 1) / uint64_t(N);

        T3PairingGpu* d_t3_stage = nullptr;
        s_malloc(stats, d_t3_stage,      t3_tile_cap * sizeof(T3PairingGpu), "d_t3_stage");
        allocate_index(t3p, d_t3_match_temp, t3_temp_bytes, "d_t3_match_temp");

        // h_meta (cap × u64) doubles as the pinned accumulator for T3
        // pairings — same size in bytes (T3PairingGpu == 8) and its T2
        // park lifetime ended at the meta gather above. Reinterpret-cast
        // is safe under [basic.lval]/11.5: byte arrays are valid storage
        // for any trivially-copyable POD of compatible alignment.
        T3PairingGpu* const h_t3 =
            reinterpret_cast<T3PairingGpu*>(scratch.h_meta);
        // Only the passes before the last need a spill extent. The preceding
        // T2 park was released when its metadata returned to the GPU.
        if (want_h_meta_spill) {
            t3_acc_spill = std::make_unique<pos2gpu::SpillBuffer>(
                ensure_spill_engine(), sizeof(T3PairingGpu),
                compact_t3_park_entries(cap, N));
        }

        CHECK(launch_t3_match_prepare(cfg.plot_id.data(), t3p,
                                      d_t2_keys_merged, t2_count,
                                      d_counter,
                                      d_t3_match_temp, &t3_temp_bytes,
                                      stream));

        uint64_t parked_count = 0;
        for (int pass = 0; pass < N; ++pass) {
            uint32_t const b_begin = uint32_t(uint64_t(pass)     * t3_num_buckets / uint64_t(N));
            uint32_t const b_end   = uint32_t(uint64_t(pass + 1) * t3_num_buckets / uint64_t(N));

            CHECK(launch_t3_match_range(cfg.plot_id.data(), t3p,
                                        d_t2_meta_sorted, d_t2_xbits_sorted,
                                        d_t2_keys_merged, t2_count,
                                        d_t3_stage, d_counter, t3_tile_cap,
                                        d_t3_match_temp,
                                        b_begin, b_end, stream));

            uint64_t pass_count = 0;
            CHECK(cudaMemcpyAsync(&pass_count, d_counter, sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            if (pass_count > t3_tile_cap) {
                throw std::runtime_error(
                    "T3 match pass overflow: bucket range [" +
                    std::to_string(b_begin) + "," + std::to_string(b_end) +
                    ") produced " + std::to_string(pass_count) +
                    " pairs, staging holds " + std::to_string(t3_tile_cap) +
                    " (consider lower t3_tile_count)");
            }
            if (pass_count > cap - t3_count) throw std::runtime_error("T3 overflow");
            if (pass + 1 == N) {
                static_assert(sizeof(T3PairingGpu) == sizeof(*d_t2_meta_sorted));
                parked_count = t3_count;
                d_t3 = reinterpret_cast<T3PairingGpu*>(std::exchange(d_t2_meta_sorted, nullptr));
                if (pass_count) {
                    CHECK(cudaMemcpyAsync(d_t3 + parked_count, d_t3_stage,
                                          pass_count * sizeof(*d_t3),
                                          cudaMemcpyDeviceToDevice, stream));
                }
            } else if (t3_acc_spill) {
                t3_acc_spill->write_from_device(d_t3_stage, t3_count, pass_count);
            } else {
                CHECK(cudaMemcpyAsync(h_t3 + t3_count, d_t3_stage,
                                      pass_count * sizeof(T3PairingGpu),
                                      cudaMemcpyDeviceToHost, stream));
            }
            if (pass + 1 < N) CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
            CHECK(cudaStreamSynchronize(stream));
            t3_count += pass_count;
        }
        s_free(stats, d_t3_match_temp);
        s_free(stats, d_t3_stage);
        s_free(stats, d_t2_xbits_sorted);
        s_free(stats, d_t2_keys_merged);

        if (t3_acc_spill) {
            t3_acc_spill->drain();
            if (parked_count) t3_acc_spill->read_to_device(d_t3, 0, parked_count);
            t3_acc_spill.reset();   // role 3 over; h_meta is now dead entirely
        } else if (parked_count) {
            CHECK(cudaMemcpyAsync(d_t3, h_t3,
                                  parked_count * sizeof(T3PairingGpu),
                                  cudaMemcpyHostToDevice, stream));
        }
        CHECK(cudaStreamSynchronize(stream));
    } else if (!tiny_t3_match) {
        s_malloc(stats, d_t3,            cap * sizeof(T3PairingGpu), "d_t3");
        allocate_index(t3p, d_t3_match_temp, t3_temp_bytes, "d_t3_match_temp");

        CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint64_t), stream));
        CHECK(launch_t3_match(cfg.plot_id.data(), t3p,
                              d_t2_meta_sorted, d_t2_xbits_sorted,
                              d_t2_keys_merged, t2_count,
                              d_t3, d_counter, cap,
                              d_t3_match_temp, &t3_temp_bytes, stream));

        CHECK(cudaMemcpy(&t3_count, d_counter, sizeof(uint64_t),
                         cudaMemcpyDeviceToHost));
        if (t3_count > cap) throw std::runtime_error("T3 overflow");

        s_free(stats, d_t3_match_temp);
        s_free(stats, d_t2_meta_sorted);
        s_free(stats, d_t2_xbits_sorted);
        s_free(stats, d_t2_keys_merged);
    }

    // ---------- Phase T3 sort ----------
    stats.phase = "T3 sort";
    if (host_t3_input && !host_sort) {
        // A staged producer can independently request a complete device sort.
        s_malloc(stats, d_t3, cap * sizeof(T3PairingGpu), "d_t3");
        CHECK(cudaMemcpyAsync(d_t3, host_t3_input, t3_count * sizeof(T3PairingGpu), cudaMemcpyHostToDevice, stream));
        CHECK(cudaStreamSynchronize(stream));
        if (!stage_meta) s_free_pinned(stats, host_t3_input);
    }
    uint64_t* d_frags_in  = reinterpret_cast<uint64_t*>(d_t3);
    // A retry must never acquire a second slot or replay a consumer.
    // Minimal and Tiny sort their final tiles directly into the slot.
    if (retry_grant) *retry_grant = 0;
    if (acquire_output) {
        auto const slot = acquire_output();
        if (slot.empty()) throw std::runtime_error("empty streaming output slot");
        pinned_dst = slot.data();
        pinned_capacity = slot.size();
    }
    uint64_t* const host_fragments = host_sort ? (pinned_dst ? pinned_dst : scratch.h_meta) : nullptr;
    if (pinned_dst && pinned_capacity < t3_count)
        throw std::runtime_error("run_gpu_pipeline_streaming: pinned_capacity " +
            std::to_string(pinned_capacity) + " < t3_count " + std::to_string(t3_count));

    uint64_t* sort_alternate = nullptr;
    if (host_sort && t3_count) {
        unsigned const tiles = scratch.tiny_mode ? 4 : scratch.gather_tile_count;
        std::vector<uint64_t> ends(tiles + 1);
        uint64_t const limit = (cap + tiles - 1) / tiles;
        bool const partitioned = scratch.reuse_fragment_storage &&
            detail::partition_fragments(cfg, host_t3_input, t3_count, scratch.h_meta, ends, limit);
        uint64_t const rows = partitioned ? limit : (t3_count + tiles - 1) / tiles;
        int const bits = 2 * cfg.k - (partitioned ? (tiles == 4 ? 2 : 1) : 0);
        uint64_t* input_tile = nullptr;
        uint64_t* alternate = nullptr;
        void* sort_scratch = nullptr;
        size_t bytes = 0;
        cub::DoubleBuffer<uint64_t> probe(nullptr, nullptr);
        CHECK(radix_sort_keys(nullptr, bytes, probe, rows, 0, bits, stream));
        if (host_t3_input)
            s_malloc(stats, input_tile, rows * sizeof(uint64_t), "T3 input tile");
        s_malloc(stats, alternate, rows * sizeof(uint64_t), "T3 alternate tile");
        s_malloc(stats, sort_scratch, bytes, "T3 tile radix scratch");

        // The next upload can reuse the side CUB left idle while the
        // copy engine drains the other side. Both tiles stay in budget.
        auto const copy = stats.download_stream(cfg.k == 28 && host_t3_input);
        for (unsigned t = 0; t < tiles; ++t) {
            auto const start = ends[t];
            auto const end = partitioned ? ends[t + 1] : std::min(start + rows, t3_count);
            ends[t + 1] = end;
            if (end == start) continue;
            uint64_t* input = input_tile;
            if (host_t3_input)
                CHECK(cudaMemcpyAsync(input, (partitioned ? scratch.h_meta : host_t3_input) + start,
                                      (end - start) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            else input = d_frags_in + start;
            if (copy) CHECK(cudaStreamSynchronize(copy));
            cub::DoubleBuffer<uint64_t> keys(input, alternate);
            CHECK(radix_sort_keys(sort_scratch, bytes, keys, end - start, 0, bits, stream));
            if (copy) CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpyAsync(host_fragments + start, keys.Current(), (end - start) * sizeof(uint64_t),
                                  cudaMemcpyDeviceToHost, copy ? copy : stream));
            if (copy && keys.Current() == input_tile) std::swap(input_tile, alternate);
        }
        CHECK(cudaStreamSynchronize(stream));
        if (copy) {
            CHECK(cudaStreamSynchronize(copy));
            CHECK(cudaStreamDestroy(std::exchange(stats.tile_download, nullptr)));
        }
        s_free(stats, input_tile);
        s_free(stats, alternate);
        s_free(stats, sort_scratch);
        s_free(stats, d_frags_in);
        // Fixed-size runs still need a merge. The last upload freed its accumulator.
        if (!partitioned) detail::merge_fragment_runs(cfg, host_fragments, ends, host_t3_input);
        if (!stage_meta) s_free_pinned(stats, host_t3_input);
    } else if (t3_count) {
        size_t bytes = 0;
        cub::DoubleBuffer<uint64_t> probe(nullptr, nullptr);
        CHECK(radix_sort_keys(nullptr, bytes, probe, t3_count, 0, 2 * cfg.k, stream));
        void* sort_scratch = nullptr;
        s_malloc(stats, sort_alternate, t3_count * sizeof(uint64_t), "T3 alternate output");
        s_malloc(stats, sort_scratch, bytes, "T3 radix scratch");
        cub::DoubleBuffer<uint64_t> keys(d_frags_in, sort_alternate);
        CHECK(radix_sort_keys(sort_scratch, bytes, keys, t3_count, 0, 2 * cfg.k, stream));
        if (keys.Current() != d_frags_in) std::swap(d_frags_in, sort_alternate);
        if (!sink || !sink->consume_device) s_free(stats, sort_alternate);
        s_free(stats, sort_scratch);
    }

    stats.phase = "D2H";
    GpuPipelineResult result;
    result.match_extra_bytes = match_extra;
    result.t1_count = t1_count;
    result.t2_count = t2_count;
    result.t3_count = t3_count;
    if (sink && sink->consume_device && !host_sort) {
        CHECK(cudaStreamSynchronize(stream));
        bool const in_original = d_frags_in == reinterpret_cast<uint64_t*>(d_t3);
        sink->drain_device({d_frags_in, in_original ? cap : t3_count}, t3_count,
                           {sort_alternate, in_original ? t3_count : cap});
        s_free(stats, sort_alternate);
    } else if (sink) {
        if (host_sort) sink->drain_host({host_fragments, size_t(t3_count)});
        else drain_fragments(*sink, d_frags_in, t3_count, stream);
    } else if (t3_count) {
        if (pinned_dst) {
            if (!host_sort) {
                CHECK(cudaMemcpyAsync(pinned_dst, d_frags_in, t3_count * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
                CHECK(cudaStreamSynchronize(stream));
            }
            result.external_fragments_ptr = pinned_dst;
            result.external_fragments_count = t3_count;
        } else if (host_sort) {
            result.t3_fragments_storage.assign(host_fragments, host_fragments + t3_count);
        } else {
            uint64_t* pinned = s_alloc_pinned_u64(stats, t3_count);
            if (!pinned) throw std::runtime_error("pinned alloc for final D2H failed");
            CHECK(cudaMemcpyAsync(pinned, d_frags_in, t3_count * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            result.t3_fragments_storage.assign(pinned, pinned + t3_count);
            s_free_pinned(stats, pinned);
        }
    }
    s_free(stats, d_frags_in);
    s_free(stats, d_counter);

    // Regression guard. The tier floors in BatchPlotter are (expected_peak +
    // margin); if the pipeline's working set outgrows the constant they were
    // derived from, every floor is quietly wrong again — which is the bug this
    // whole path exists to prevent. Fail loudly instead of shipping it.
    // Slack, because the declared peaks are round MB just under the measured
    // fractional ones (plain measures 7290.05 against a 7290 constant), and a
    // guard that cries wolf gets switched off. A real regression — a new buffer,
    // a wider stage — is tens or hundreds of MB, nowhere near this.
    constexpr uint64_t kAssertSlackBytes = 16ULL << 20;
    if ((scratch.check_vram || plot_runtime_options().check_vram) && scratch.expected_peak_bytes
        && stats.peak > scratch.expected_peak_bytes + match_extra + kAssertSlackBytes) {
        PoolHighWater hw;
        bool const have_hw = s_pool_highwater(stats.pool, hw);
        throw std::runtime_error(
            std::string("CUDA VRAM check failed: streaming tier outgrew its "
                        "declared peak — logical peak ") +
            fmt_alloc_bytes(stats.peak) + " > declared " +
            fmt_alloc_bytes(scratch.expected_peak_bytes + match_extra) +
            (have_hw ? " (pool reserved_high " + fmt_alloc_bytes(hw.reserved) + ")"
                     : "") +
            ". The tier floor is derived from the declared peak, so it is now "
            "too low for this plot.");
    }

    if (stats.verbose) {
        std::fprintf(stderr,
            "[streaming] k=%d strength=%d  peak device VRAM = %.2f MB\n",
            cfg.k, cfg.strength, stats.peak / 1048576.0);
        // The number that actually has to fit in the card: what the pool
        // physically reserved, plus anything allocated outside it. Compare this
        // — never stats.peak alone — against the tier's floor. stats.peak counts
        // logical bytes and cannot see the pool's reservation, which is exactly
        // how these tiers came to ship ~3 GB over their advertised floors.
        PoolHighWater hw;
        if (s_pool_highwater(stats.pool, hw)) {
            std::fprintf(stderr,
                "[streaming] pool: used_high = %.2f MB  reserved_high = %.2f MB"
                "  (surplus %.2f MB)\n",
                hw.used / 1048576.0, hw.reserved / 1048576.0,
                (hw.reserved - hw.used) / 1048576.0);
            std::fprintf(stderr,
                "[streaming] PHYSICAL high = %.2f MB  (logical %.2f, surplus"
                " %.2f)  budget = %.2f MB\n",
                stats.phys_peak / 1048576.0, stats.peak / 1048576.0,
                (stats.phys_peak > stats.peak
                     ? stats.phys_peak - stats.peak : 0) / 1048576.0,
                stats.budget / 1048576.0);
        }
    }
    if (spill_engine) {
        spill_engine->drain();
        result.spill_bytes = spill_engine->bytes_written.load() + spill_engine->bytes_read.load();
        result.spill_busy_seconds = spill_engine->busy_seconds;
        result.spill_wait_seconds = spill_engine->blocked_ns * 1e-9;
    }
    return result;
}

GpuPipelineResult run_gpu_pipeline_streaming_impl(
    GpuPipelineConfig const& cfg,
    uint64_t* pinned_dst,
    size_t    pinned_capacity,
    StreamingPinnedScratch const& scratch, GpuFragmentSink const* sink,
    std::function<std::span<uint64_t>()> const& acquire_output)
{
    // The device can become busy after admission. If the optional
    // Compact allocation is refused, release this attempt's buffers and
    // repeat with the normal table transfers before handing off any output.
    uint64_t grant = 0;
    try {
        return run_gpu_pipeline_streaming_pass(cfg, pinned_dst, pinned_capacity, scratch, sink, acquire_output, &grant);
    } catch (CudaError const& error) {
        if (!grant || error.code != cudaErrorMemoryAllocation) throw;
        (void)cudaGetLastError();
    }
    auto result = run_gpu_pipeline_streaming_pass(cfg, pinned_dst, pinned_capacity, scratch, sink, acquire_output, nullptr);
    result.match_extra_bytes = std::max(result.match_extra_bytes, grant);
    return result;
}

} // namespace (anon — streaming impl)

uint32_t* streaming_alloc_pinned_uint32(size_t count)
{
    uint32_t* p = nullptr;
    auto const status = cudaMallocHost(&p, count * sizeof(uint32_t));
    if (status == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
    CHECK(status);
    return p;
}

void streaming_free_pinned_uint32(uint32_t* ptr)
{
    if (ptr) cudaFreeHost(ptr);
}

size_t streaming_query_free_vram_bytes()
{
    return query_device_memory().free_bytes;
}

void streaming_release_cached_vram()
{
    s_trim_async_pool(s_device_pool());
}

bool streaming_device_memory_probe(int ordinal, size_t& free_b, size_t& total_b)
{
    // Inventory, worker admission and watchdog threads may already own another
    // adapter. Only publish a reading after restoring the original binding.
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || previous < 0) return false;
    bool const change = ordinal >= 0 && ordinal != previous;
    if (change && cudaSetDevice(ordinal) != cudaSuccess) return false;
    size_t free = 0, total = 0;
    auto const status = cudaMemGetInfo(&free, &total);
    if (change && cudaSetDevice(previous) != cudaSuccess) return false;
    if (status != cudaSuccess || !total || free > total) return false;
    free_b = free;
    total_b = total;
    return true;
}

uint64_t* streaming_alloc_pinned_uint64(size_t count)
{
    uint64_t* p = nullptr;
    auto const status = cudaMallocHost(&p, count * sizeof(uint64_t));
    if (status == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
    CHECK(status);
    return p;
}

void release_native_pinned(void* ptr, std::uint64_t bytes) noexcept
{
    if (!ptr) return;
    release_gpu_memory("native pinned memory", bytes, &GpuCleanupCharges::host, [&] {
        CHECK(cudaFreeHost(ptr));
    });
}

void streaming_free_pinned_uint64(uint64_t* ptr)
{
    if (ptr) CHECK(cudaFreeHost(ptr));
}

void bind_current_device(int device_id)
{
    if (device_id < 0) return;
    // cudaSetDevice binds the current HOST thread's CUDA context to the
    // given device. All subsequent cudaMalloc / kernel launches /
    // cudaMemcpyToSymbol calls from this thread route to that device.
    // Peer devices share no state by default — each worker effectively
    // gets its own __constant__ memory after re-running
    // initialize_aes_tables() on the new current device.
    cudaError_t const rc = cudaSetDevice(device_id);
    if (rc != cudaSuccess) {
        throw CudaError(rc, std::string("bind_current_device(") + std::to_string(device_id) + ")");
    }
}

int gpu_device_count()
{
    int n = 0;
    cudaError_t const rc = cudaGetDeviceCount(&n);
    if (rc != cudaSuccess) return 0;
    return n;
}

} // namespace pos2gpu
