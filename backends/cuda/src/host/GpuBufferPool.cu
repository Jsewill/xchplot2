// GpuBufferPool.cu — queries per-phase scratch sizes once and allocates
// worst-case-sized persistent buffers.

#include "host/GpuBufferPool.hpp"
#include "host/GpuCleanup.hpp"
#include "gpu/CudaError.hpp"
#include <utility>
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/VramBudget.hpp"

#include "host/PlotParameters.hpp"

#include "gpu/RadixSort.cuh"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#ifdef XCHPLOT2_CUDA_AJ
#include <cstdlib>
#include <memory>
#include <new>
#include <system_error>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace pos2gpu {

size_t streaming_plain_host_bytes(int k)   { return streaming_host_bytes(k, 24); }
size_t streaming_compact_host_bytes(int k) { return streaming_host_bytes(k, 40); }
size_t streaming_minimal_host_bytes(int k) { return streaming_host_bytes(k, 48); }
size_t streaming_tiny_host_bytes(int k)
{
    return streaming_host_bytes(k, tiny_host_bytes_per_entry(GpuBufferPool::kNumPinnedBuffers));
}

size_t streaming_host_reserve()
{
    auto const reserve = plot_runtime_options().reserve_ram;
    return reserve ? reserve : size_t(512) << 20;
}

size_t vram_safety_margin()
{
    return plot_runtime_options().vram_margin;
}

// Include exact bytes so a small request remains visible alongside MiB.
std::string fmt_alloc_bytes(size_t bytes)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%zu bytes (%.2f MiB)",
                  bytes, double(bytes) / (1024.0 * 1024.0));
    return std::string(buf);
}

namespace {

// Variadic so the preprocessor doesn't choke on template-argument commas
// in e.g. cub::DeviceRadixSort::SortPairs<uint32_t, uint32_t>(...).
#define POOL_CHECK(...) ::pos2gpu::check_cuda((__VA_ARGS__), #__VA_ARGS__)

// A different process may consume device memory after admission. Preserve the
// failed allocation's name, size and CUDA status for the streaming fallback.
template <typename T>
inline void pool_alloc(T*& out, size_t bytes, char const* what)
{
    auto const status = cudaMalloc(reinterpret_cast<void**>(&out), bytes);
    if (status != cudaSuccess)
        throw CudaError(status, std::string("cudaMalloc(") + what + ", " + fmt_alloc_bytes(bytes) + ")");
}

inline void pool_alloc_host(void** out, size_t bytes, char const* what)
{
    auto const status = cudaMallocHost(out, bytes);
    if (status != cudaSuccess)
        throw CudaError(status, std::string("cudaMallocHost(") + what + ", " + fmt_alloc_bytes(bytes) + ")");
}

#if defined(XCHPLOT2_CUDA_AJ) && defined(MADV_HUGEPAGE)
// One contiguous transfer slot. Keep its exact admitted size, including
// alignment, and join all first-touch helpers before registering it.
uint64_t* try_registered_landing(size_t bytes)
{
    constexpr size_t huge = 2u << 20;
    long const page = ::sysconf(_SC_PAGESIZE);
    if (!bytes || bytes % huge || page <= 0 || huge % size_t(page)) return nullptr;
    auto release = [](void* p) { std::free(p); };
    std::unique_ptr<void, decltype(release)> memory(std::aligned_alloc(huge, bytes), release);
    if (!memory || ::madvise(memory.get(), bytes, MADV_HUGEPAGE)) return nullptr;
    try {
        constexpr size_t lanes = 8;
        auto touch = [&](size_t lane) {
            auto* p = static_cast<volatile unsigned char*>(memory.get());
            size_t const blocks = bytes / huge;
            size_t const end = (blocks * (lane + 1) / lanes) * huge;
            for (size_t i = (blocks * lane / lanes) * huge; i < end; i += size_t(page))
                p[i] = 0;
        };
        std::jthread helpers[lanes - 1];
        for (size_t i = 1; i < lanes; ++i) helpers[i - 1] = std::jthread(touch, i);
        touch(0);
    } catch (std::system_error const&) { return nullptr; }
      catch (std::bad_alloc const&) { return nullptr; }

    auto const status = cudaHostRegister(memory.get(), bytes, cudaHostRegisterDefault);
    if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
        status == cudaErrorInvalidValue || status == cudaErrorOperatingSystem) {
        (void)cudaGetLastError();
        return nullptr;
    }
    POOL_CHECK(status); // Propagate unexpected failures, including device loss.
    return static_cast<uint64_t*>(memory.release());
}
#endif

} // namespace

GpuBufferPool::Sizing GpuBufferPool::sizing(int k, bool testnet, int strength)
{
    Sizing result;
    if (testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    validate_plot_parameters(k, strength);
    constexpr int num_section_bits = plot_format::section_bits;
    result.total_xs = 1ULL << k;
    result.cap      = match_phase_capacity(k, num_section_bits);

    result.storage_bytes = size_t(result.cap) * 3 * sizeof(uint32_t);
    result.pair_a_bytes = result.pair_b_bytes = size_t(result.cap) * sizeof(uint64_t);

    // Query CUB sort scratch sizes (largest across T1/T2/T3 sorts).
    // DoubleBuffer overloads: the pipeline ping-pongs the caller's own
    // key/val buffers, so CUB's scratch drops from ~cap·8 B (~2.1 GB at
    // k=28 with the pointer overloads, which internally allocate a full
    // alternate copy) to a few MB — lowering the pool's VRAM floor.
    size_t s_xs = 0, s_pairs = 0;
    {
        cub::DoubleBuffer<uint32_t> dk(nullptr, nullptr);
        cub::DoubleBuffer<uint32_t> dv(nullptr, nullptr);
        POOL_CHECK(radix_sort_pairs(
            nullptr, s_xs, dk, dv, result.total_xs, 0, k, nullptr));
        POOL_CHECK(radix_sort_pairs(
            nullptr, s_pairs, dk, dv, result.cap, 0, k, nullptr));
    }
    size_t s_keys = 0;
    {
        cub::DoubleBuffer<uint64_t> dk64(nullptr, nullptr);
        POOL_CHECK(radix_sort_keys(
            nullptr, s_keys, dk64, result.cap, 0, 2 * k, nullptr));
    }
    result.sort_scratch_bytes = std::max({s_xs, s_pairs, s_keys});

    // T2 has no spare column while matching. Preserve the index depth
    // previously obtained from two permutation columns, including both
    // end offsets when the highest strength needs a zero-bit index.
    int const bucket_bits = num_section_bits + strength;
    uint64_t const buckets = uint64_t{1} << bucket_bits;
    int const desired = streaming_match_index_bits(bucket_bits, k - bucket_bits);
    if (match_index_bytes(buckets, desired) > result.sort_scratch_bytes) {
        int const bits = match_index_bits(buckets, desired, result.pair_b_bytes);
        result.sort_scratch_bytes = std::max(result.sort_scratch_bytes, size_t(match_index_bytes(buckets, bits)));
    }

    result.pinned_bytes = result.cap * sizeof(uint64_t);

    return result;
}

resident::Plan streaming_plan(int k, StreamingTier tier, int strength, uint64_t available,
                              resident::Preference preference, uint64_t required_saving)
{
    auto const wide = streaming_base_peak_bytes(k, tier, strength);
    auto const margin = vram_safety_margin();
    using resident::Preference;
    if (k != 28) return {wide};
    if (preference == Preference::Automatic)
        preference = tier == StreamingTier::Plain ? Preference::Regular : Preference::Packed;
    if (preference == Preference::Regular && vram_fits(available, wide, margin)) return {wide};
    auto const sort = resident::whole_table(tier) ? GpuBufferPool::sizing(k, false, strength).sort_scratch_bytes : 0;
    return resident::plan(k, tier, strength, wide, available, margin, sort, true, preference, required_saving);
}

GpuBufferPool::Sizing GpuBufferPool::sizing_for_budget(int k, bool testnet, int strength, uint64_t available)
{
    auto result = sizing(k, testnet, strength);
    if (k == 28 && !vram_fits(available, result.device_bytes(), vram_safety_margin()))
        size_resident_pool(result, strength);
    return result;
}

GpuBufferPool::GpuBufferPool(int k_, int strength_, bool testnet_, uint64_t device_limit, int pinned_slots,
                             bool allow_overlap)
    : GpuPoolSizing(sizing(k_, testnet_, strength_)), k(k_), strength(strength_), testnet(testnet_)
{
    if (pinned_slots < 0 || pinned_slots > kNumPinnedBuffers)
        throw std::invalid_argument("pinned output slot count exceeds the pool ring");
    // Allocate the optional overlap buffer after the base pool.
    size_t const frags_overlap_bytes = static_cast<size_t>(cap) * sizeof(uint64_t);
    // Check free VRAM before attempting allocation so we can give a useful
    // diagnostic instead of a generic cudaErrorMemoryAllocation.
    //
    // required_device is the whole story: run_gpu_pipeline allocates nothing at
    // runtime — every device byte it touches comes from the buffers sized here —
    // so this sum IS the pooled path's device footprint, and the driver agrees
    // to within 8 MiB. The margin is therefore not covering unmodelled
    // allocations (there are none); it is headroom against other tenants on the
    // card grabbing VRAM after this gate has waved us through. It was 512 MiB,
    // which double-counted the ~390 MiB CUDA context that cudaMemGetInfo has
    // already excluded from free_b. See vram_safety_margin().
    {
        size_t required_device = device_bytes();
        size_t const margin = vram_safety_margin();
        required_device_bytes = required_device;
        size_t free_b = 0, total_b = 0;
        POOL_CHECK(cudaMemGetInfo(&free_b, &total_b));
        auto available = free_b;
        if (auto cap = plot_runtime_options().max_vram) available = std::min<uint64_t>(available, cap);
        if (device_limit) available = std::min<uint64_t>(available, device_limit);
        if (k == 28 && !vram_fits(available, required_device, margin)) {
            size_resident_pool(*this, strength);
            required_device = required_device_bytes = device_bytes();
        }
        if (!vram_fits(available, required_device, margin)) {
            auto const required = vram_peak_with_margin(required_device, margin);
            std::string message = "CUDA pool for k=" + std::to_string(k) + " strength=" +
                std::to_string(strength) + " needs " + fmt_alloc_bytes(required) + " including the VRAM margin. ";
            if (available < free_b)
                message += "The plotting limit is " + fmt_alloc_bytes(available) + ". ";
            message += "CUDA reports " + fmt_alloc_bytes(free_b) + " free of " + fmt_alloc_bytes(total_b);
            InsufficientVramError e(message);
            e.required_bytes = required;
            e.free_bytes = free_b;
            e.total_bytes = total_b;
            throw e;
        }
        // Overlap headroom: pool + dedicated frags + the same margin. A card
        // sitting on the pool's floor takes the aliased path instead — the
        // overlap is a speed-up bought with spare VRAM, never a requirement.
        overlap_d2h = allow_overlap &&
            vram_fits(available, required_device + frags_overlap_bytes, margin);
        frags_dedicated_bytes = overlap_d2h ? frags_overlap_bytes : 0;
    }

    if (plot_runtime_options().gpu_trace) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr,
            "[pool] k=%d strength=%d cap=%llu total_xs=%llu "
            "free=%.2fGB total=%.2fGB\n",
            k, strength, (unsigned long long)cap, (unsigned long long)total_xs,
            free_b/1e9, total_b/1e9);
        std::fprintf(stderr,
            "[pool] sizes: storage=%.2fGB pair_a=%.2fGB pair_b=%.2fGB "
            "sort_scratch=%.2fGB pinned=%.2fGB "
            "overlap_d2h=%s\n",
            storage_bytes/1e9, pair_a_bytes/1e9, pair_b_bytes/1e9,
            sort_scratch_bytes/1e9, pinned_bytes/1e9,
            overlap_d2h ? "yes" : "no");
        std::fprintf(stderr,
            "[pool] device: required=%.0f MiB frags=%.0f MiB margin=%.0f MiB "
            "=> declared %.0f MiB\n",
            required_device_bytes / double(1ULL << 20),
            frags_dedicated_bytes / double(1ULL << 20),
            vram_safety_margin()  / double(1ULL << 20),
            (required_device_bytes + frags_dedicated_bytes
                 + vram_safety_margin()) / double(1ULL << 20));
    }

    // Wrap allocations so a mid-sequence failure (e.g. d_pair_b OOM after
    // d_storage + d_pair_a have already succeeded) frees the pre-allocated
    // buffers instead of leaking ~10 GB of device VRAM and ~7 GB of host
    // pinned memory per failed pool ctor across a batch retry loop.
    try {
        try {
            pool_alloc(d_storage,      storage_bytes,      "d_storage");
            pool_alloc(d_pair_a,       pair_a_bytes,       "d_pair_a");
            pool_alloc(d_pair_b,       pair_b_bytes,       "d_pair_b");
            pool_alloc(d_sort_scratch, sort_scratch_bytes, "d_sort_scratch");
            pool_alloc(d_counter,      sizeof(uint64_t),   "d_counter");
        } catch (CudaError const& error) {
            if (error.code != cudaErrorMemoryAllocation) throw;
            (void)cudaGetLastError();
            InsufficientVramError exhausted(error.what());
            exhausted.required_bytes = vram_peak_with_margin(required_device_bytes, vram_safety_margin());
            release_allocations(true);
            POOL_CHECK(cudaMemGetInfo(&exhausted.free_bytes, &exhausted.total_bytes));
            throw exhausted;
        }
        for (int i = 0; i < pinned_slots; ++i) ensure_pinned(i);
        if (overlap_d2h) {
            auto const status = cudaMalloc(&d_frags_dedicated, frags_dedicated_bytes);
            if (status == cudaErrorMemoryAllocation) {
                // Another tenant consumed the optional headroom after sizing.
                // The base buffers already admit the complete serial pipeline.
                (void)cudaGetLastError();
                overlap_d2h = false;
                frags_dedicated_bytes = 0;
            } else {
                POOL_CHECK(status);
            }
        }
        if (overlap_d2h) {
            cudaStream_t cs = nullptr;
            POOL_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
            copy_stream = cs;
            for (auto* handle : {&e_t3_sorted, &e_evacuated, &e_d2h_done}) {
                cudaEvent_t event;
                POOL_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
                *handle = event;
            }
            if (plot_runtime_options().gpu_trace) {
                std::fprintf(stderr,
                    "[pool] D2H overlap enabled (dedicated frags %.2f GB)\n",
                    frags_dedicated_bytes / 1e9);
            }
        } else if (plot_runtime_options().gpu_trace) {
            std::fprintf(stderr,
                "[pool] D2H overlap disabled (%s)\n",
                !allow_overlap ? "disabled by caller"
                                 : "insufficient free VRAM headroom");
        }
    } catch (...) {
        release_allocations(true);
        throw;
    }
}

uint64_t* GpuBufferPool::ensure_pinned(int slot)
{
    if (slot < 0 || slot >= kNumPinnedBuffers) throw std::out_of_range("invalid pinned output slot");
    if (!h_pinned_t3[slot]) {
        void* pinned = nullptr;
        pool_alloc_host(&pinned, pinned_bytes, "h_pinned_t3");
        h_pinned_t3[slot] = static_cast<uint64_t*>(pinned);
    }
    return h_pinned_t3[slot];
}

uint64_t* GpuBufferPool::ensure_borrowed_pinned()
{
#if defined(XCHPLOT2_CUDA_AJ) && defined(MADV_HUGEPAGE)
    if (k == 28 && strength == 2 && !testnet && !h_pinned_t3[0]) {
        if (auto* slot = try_registered_landing(pinned_bytes)) {
            registered_borrowed_ = slot;
            h_pinned_t3[0] = slot;
            return slot;
        }
    }
#endif
    return ensure_pinned(0);
}

void GpuBufferPool::free_pinned(uint64_t* owned)
{
#ifdef XCHPLOT2_CUDA_AJ
    if (owned == registered_borrowed_) {
        registered_borrowed_ = nullptr;
        POOL_CHECK(cudaHostUnregister(owned));
        std::free(owned);
        return;
    }
#endif
    POOL_CHECK(cudaFreeHost(owned));
}

void GpuBufferPool::release_pinned(int slot)
{
    if (slot < 0 || slot >= kNumPinnedBuffers) throw std::out_of_range("invalid pinned output slot");
    if (auto* owned = std::exchange(h_pinned_t3[slot], nullptr))
        checked_gpu_free(pinned_bytes, &GpuCleanupCharges::host, [&] { free_pinned(owned); });
}

GpuBufferPool::~GpuBufferPool() { release_allocations(); }

void GpuBufferPool::release_allocations(bool partial) noexcept
{
    auto free_device = [&](auto*& allocation, size_t bytes) {
        if (auto* owned = std::exchange(allocation, nullptr))
            release_gpu_memory("CUDA pool device buffer", bytes, &GpuCleanupCharges::device,
                [&] { POOL_CHECK(cudaFree(owned)); }, partial);
    };
    free_device(d_storage, storage_bytes);
    free_device(d_pair_a, pair_a_bytes);
    free_device(d_pair_b, pair_b_bytes);
    free_device(d_sort_scratch, sort_scratch_bytes);
    free_device(d_counter, sizeof(uint64_t));
    free_device(d_frags_dedicated, frags_dedicated_bytes);
    for (auto& allocation : h_pinned_t3) {
        if (auto* owned = std::exchange(allocation, nullptr))
            release_gpu_memory("CUDA pool pinned output", pinned_bytes, &GpuCleanupCharges::host,
                [&] { free_pinned(owned); }, partial);
    }
    auto report = [](cudaError_t error) {
        if (error != cudaSuccess) std::fprintf(stderr, "CUDA pool handle cleanup failed: %s (status %d)\n",
            cuda_error_description(error), static_cast<int>(error));
    };
    for (auto* handle : {&e_t3_sorted, &e_evacuated, &e_d2h_done})
        if (auto* event = std::exchange(*handle, nullptr)) report(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
    if (auto* stream = std::exchange(copy_stream, nullptr)) report(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

} // namespace pos2gpu
