// GpuBufferPool.cu — queries per-phase scratch sizes once and allocates
// worst-case-sized persistent buffers.

#include "host/GpuBufferPool.hpp"
#include "host/GpuCleanup.hpp"
#include "gpu/CudaError.hpp"
#include <utility>
#include "host/PoolSizing.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/VramBudget.hpp"

#include "gpu/XsKernel.cuh"
#include "gpu/T1Kernel.cuh"
#include "gpu/T2Kernel.cuh"
#include "gpu/T3Kernel.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pos2gpu {

namespace {

// See the table and provenance in the header. Bytes that do NOT scale with cap:
// CUDA context, binary, writer heap.
constexpr size_t kHostFixedBytes = size_t(1300) << 20;

size_t streaming_host_bytes(int k, unsigned bytes_per_entry)
{
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    std::uint64_t const cap =
        std::uint64_t(max_pairs_per_section(k, num_section_bits))
        * (std::uint64_t{1} << num_section_bits);
    // Grouped writer boundaries, lengths, and bounded GSZ index.
    size_t const group_index_bytes = (size_t(1) << (k - 6)) * 32;
    return size_t(cap) * bytes_per_entry + kHostFixedBytes + group_index_bytes;
}

}  // namespace

size_t streaming_plain_host_bytes(int k)   { return streaming_host_bytes(k, 24); }
size_t streaming_compact_host_bytes(int k) { return streaming_host_bytes(k, 44); }
size_t streaming_minimal_host_bytes(int k) { return streaming_host_bytes(k, 48); }
size_t streaming_tiny_host_bytes(int k)    { return streaming_host_bytes(k, 52); }

size_t streaming_host_reserve()
{
    auto const reserve = plot_runtime_options().reserve_ram;
    return reserve ? reserve : size_t(512) << 20;
}

size_t vram_safety_margin()
{
    return plot_runtime_options().vram_margin;
}

namespace {

// Variadic so the preprocessor doesn't choke on template-argument commas
// in e.g. cub::DeviceRadixSort::SortPairs<uint32_t, uint32_t>(...).
#define POOL_CHECK(...) ::pos2gpu::check_cuda((__VA_ARGS__), #__VA_ARGS__)

// Format a byte count as "<N> bytes (<N.NN> MB)" for diagnostics. The
// raw byte count surfaces sub-MiB requests that would otherwise round
// to "0 MB"; the MB form keeps human readability for the > 1 MiB case.
inline std::string fmt_alloc_bytes(size_t bytes)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%zu bytes (%.2f MB)",
                  bytes, double(bytes) / (1024.0 * 1024.0));
    return std::string(buf);
}

// cudaMalloc wrapper that includes the requested byte count + the
// underlying CUDA error name/string in the diagnostic. The pool's
// preflight cudaMemGetInfo check fails most attempts cleanly with
// the "needs ~X.X GiB, only Y.Y GiB free" InsufficientVramError
// shape, but a later cudaMalloc can race with another GPU consumer
// (compositor spike, transient driver activity) and surface CUDA:2
// (cudaErrorMemoryAllocation) — without this wrapper the caller saw
// only "GpuBufferPool CUDA: out of memory" with no clue which alloc
// or how big. Mirrors main's d7d2748 sycl_alloc_device_or_throw fix.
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

} // namespace

GpuBufferPool::Sizing GpuBufferPool::sizing(int k, bool testnet)
{
    Sizing result;
    if (testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    if (k < 18 || k > 28 || (k & 1)) throw std::invalid_argument("k must be even in [18, 28]");
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    result.total_xs = 1ULL << k;
    result.cap      = max_pairs_per_section(k, num_section_bits) * (1ULL << num_section_bits);

    // d_storage must hold EITHER total_xs XsCandidateGpu (8 B each) OR
    // three cap-sized uint32 key/val arrays during sort (keys_out +
    // vals ping-pong pair; the key INPUT stream lives in d_pair_a's mi
    // column and ping-pongs against keys_out via cub::DoubleBuffer).
    // Cast everything to size_t so std::max's template deduction finds
    // one common type.
    result.storage_bytes = std::max(
        static_cast<size_t>(result.total_xs) * sizeof(XsCandidateGpu),
        static_cast<size_t>(result.cap) * 3 * sizeof(uint32_t));

    // d_pair_a holds the *match output* of the current phase: T1 SoA
    // (meta·8 B + mi·4 B = 12 B), T2 SoA (meta·8 B + mi·4 B + xbits·4 B =
    // 16 B), then T3 (T3PairingGpu, 8 B). Worst case is T2 at 16 B/entry.
    // It does NOT alias the Xs construction scratch — that's d_pair_b.
    result.pair_a_bytes = std::max({
        static_cast<size_t>(result.cap) * sizeof(T1PairingGpu),
        static_cast<size_t>(result.cap) * sizeof(T2PairingGpu),
        static_cast<size_t>(result.cap) * sizeof(T3PairingGpu),
        static_cast<size_t>(result.cap) * sizeof(uint64_t),
    });

    // d_pair_b holds the *sort output* of the current phase (sorted T1
    // meta, sorted T2 meta+xbits, T3 frags) AND the Xs construction
    // scratch (~4.4 GB at k=28: 4 × total_xs uint32s + radix temp). Sized
    // to the max of those — at k=28 the Xs scratch dominates by ~3 GB
    // over the largest sorted output (cap·12 B for T2's meta+xbits).
    uint8_t dummy_plot_id[32] = {};
    POOL_CHECK(launch_construct_xs(dummy_plot_id, k, testnet,
                                   nullptr, nullptr, &result.xs_temp_bytes));
    result.pair_b_bytes = std::max({
        static_cast<size_t>(result.cap) * sizeof(uint64_t),                          // sorted T1 meta
        static_cast<size_t>(result.cap) * (sizeof(uint64_t) + sizeof(uint32_t)),     // sorted T2 meta+xbits
        static_cast<size_t>(result.cap) * sizeof(uint64_t),                          // T3 frags out
        result.xs_temp_bytes,                                                        // Xs aliased scratch
    });

    // Query CUB sort scratch sizes (largest across T1/T2/T3 sorts).
    // DoubleBuffer overloads: the pipeline ping-pongs the caller's own
    // key/val buffers, so CUB's scratch drops from ~cap·8 B (~2.1 GB at
    // k=28 with the pointer overloads, which internally allocate a full
    // alternate copy) to a few MB — lowering the pool's VRAM floor.
    size_t s_pairs = 0;
    {
        cub::DoubleBuffer<uint32_t> dk(nullptr, nullptr);
        cub::DoubleBuffer<uint32_t> dv(nullptr, nullptr);
        POOL_CHECK(cub::DeviceRadixSort::SortPairs(
            nullptr, s_pairs, dk, dv, result.cap, 0, k, nullptr));
    }
    size_t s_keys = 0;
    {
        cub::DoubleBuffer<uint64_t> dk64(nullptr, nullptr);
        POOL_CHECK(cub::DeviceRadixSort::SortKeys(
            nullptr, s_keys, dk64, result.cap, 0, 2 * k, nullptr));
    }
    result.sort_scratch_bytes = std::max(s_pairs, s_keys);

    result.pinned_bytes = result.cap * sizeof(uint64_t);

    return result;
}

GpuBufferPool::GpuBufferPool(int k_, int strength_, bool testnet_, uint64_t device_limit, int pinned_slots,
                             bool allow_overlap)
    : GpuPoolSizing(sizing(k_, testnet_)), k(k_), strength(strength_), testnet(testnet_)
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
        size_t const required_device = device_bytes();
        size_t const margin = vram_safety_margin();
        required_device_bytes = required_device;
        size_t free_b = 0, total_b = 0;
        POOL_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if (auto cap = plot_runtime_options().max_vram) free_b = std::min(free_b, size_t(cap));
        if (device_limit) free_b = std::min<uint64_t>(free_b, device_limit);
        if (!vram_fits(free_b, required_device, margin)) {
            auto to_gib = [](size_t b) { return b / double(1ULL << 30); };
            InsufficientVramError e(
                "GpuBufferPool: insufficient device VRAM for k=" +
                std::to_string(k) + " strength=" + std::to_string(strength) +
                "; need ~" + std::to_string(to_gib(required_device + margin)).substr(0, 5) +
                " GiB (pool " + std::to_string(to_gib(required_device)).substr(0, 5) +
                " GiB + " + std::to_string(to_gib(margin)).substr(0, 4) +
                " GiB runtime), only " +
                std::to_string(to_gib(free_b)).substr(0, 5) +
                " GiB free of " + std::to_string(to_gib(total_b)).substr(0, 5) +
                " GiB total. Use a smaller k or a GPU with more VRAM.");
            e.required_bytes = required_device + margin;
            e.free_bytes     = free_b;
            e.total_bytes    = total_b;
            throw e;
        }
        // Overlap headroom: pool + dedicated frags + the same margin. A card
        // sitting on the pool's floor takes the aliased path instead — the
        // overlap is a speed-up bought with spare VRAM, never a requirement.
        overlap_d2h = allow_overlap &&
            vram_fits(free_b, required_device + frags_overlap_bytes, margin);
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
            "xs_temp(alias→pair_b)=%.2fGB sort_scratch=%.2fGB pinned=%.2fGB "
            "overlap_d2h=%s\n",
            storage_bytes/1e9, pair_a_bytes/1e9, pair_b_bytes/1e9,
            xs_temp_bytes/1e9, sort_scratch_bytes/1e9, pinned_bytes/1e9,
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
            exhausted.required_bytes = required_device_bytes + vram_safety_margin();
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
    if (!h_pinned_t3[slot])
        pool_alloc_host(reinterpret_cast<void**>(&h_pinned_t3[slot]), pinned_bytes, "h_pinned_t3");
    return h_pinned_t3[slot];
}

void GpuBufferPool::release_pinned(int slot)
{
    if (slot < 0 || slot >= kNumPinnedBuffers) throw std::out_of_range("invalid pinned output slot");
    if (auto* owned = std::exchange(h_pinned_t3[slot], nullptr))
        checked_gpu_free(pinned_bytes, &GpuCleanupCharges::host, [&] { POOL_CHECK(cudaFreeHost(owned)); });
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
                [&] { POOL_CHECK(cudaFreeHost(owned)); }, partial);
    }
    auto report = [](cudaError_t error) {
        if (error != cudaSuccess) std::fprintf(stderr, "CUDA pool handle cleanup failed: %s\n", cudaGetErrorString(error));
    };
    for (auto* handle : {&e_t3_sorted, &e_evacuated, &e_d2h_done})
        if (auto* event = std::exchange(*handle, nullptr)) report(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
    if (auto* stream = std::exchange(copy_stream, nullptr)) report(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

} // namespace pos2gpu
