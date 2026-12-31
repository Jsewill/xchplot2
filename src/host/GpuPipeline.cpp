// GpuPipeline.cpp — orchestrates Xs → T1 → T2 → T3 on the device, with
// stable radix sort between phases (each phase consumes sorted-by-match_info
// input). Final T3 output is sorted by proof_fragment (low 2k bits) to
// match pos2-chip Table3Constructor::post_construct_span.
//
// Two overloads live here:
//   run_gpu_pipeline(cfg)       — transient pool, one-shot.
//   run_gpu_pipeline(cfg, pool) — shared pool, batch-friendly. This is the
//                                 real implementation; the one-shot form
//                                 just wraps it in a temporary pool.

#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/GpuPipeline.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/VramBudget.hpp"
#include "host/HostPinnedPool.hpp"
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"
#include "host/BandTransfer.hpp"
#include "host/ReplayWindow.hpp"
#include "host/TempFile.hpp"   // P1 host-RAM disk-offload
#include "host/SpillCoverage.hpp"  // spill read guard — see header
#include "host/SpillEngine.hpp"   // SpillEngine / SpillBuffer — see header
#include "host/StreamingHostSort.hpp"
#include "host/HostMatchOffsets.hpp"
#include "host/GpuCleanup.hpp"
#include "host/HostGuard.hpp"      // pinned-host redzones — see header

#include "gpu/AesGpu.cuh"
#include "gpu/XsKernel.cuh"
#include "gpu/XsKernels.cuh"   // launch_xs_gen / launch_xs_pack (stage 4e)
#include "gpu/MatchCandidatesSycl.hpp"
#include "gpu/MatchKernelCommon.cuh"
#include "gpu/T1Kernel.cuh"
#include "gpu/T2Kernel.cuh"
#include "gpu/T3Kernel.cuh"
#include "gpu/PipelineKernels.cuh"
#include "gpu/Sort.cuh"
#include "gpu/StreamingPartition.cuh"
#include "gpu/SyclBackend.hpp"

#include <sycl/sycl.hpp>


#include <algorithm>
#include <array>
#include <chrono>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <set>          // SpillEngine's out-of-order completion set
#include <unordered_map>
#include <utility>
#include <vector>

namespace pos2gpu {

namespace {


// =====================================================================
// T1 sort: by match_info, low k bits, stable. Uses CUB SortPairs with
// (key=match_info, value=index) then permutes T1Pairings.
// =====================================================================
// T2 sort: same shape — sort indices by match_info.
// =====================================================================
// Streaming allocation tracker.
//
// Wraps cudaMalloc / cudaFree so we can: (a) account for live/peak VRAM
// used by the streaming pipeline, (b) honour a soft device-memory cap
// set via --max-vram (throws before the underlying cudaMalloc
// when an alloc would push live past the cap), and (c) emit a per-alloc
// trace under --gpu-trace on for manual audits.
//
// Pinned host allocations are NOT counted — the cap is specifically for
// device VRAM, and the pinned D2H staging buffer is host-resident.
// =====================================================================
struct StreamingStats {
    size_t cap  = 0;   // 0 = no cap
    size_t live = 0;
    size_t peak = 0;
    std::map<void*, size_t> sizes;
    // On discrete Level Zero the driver can retain freed USM allocations
    // across phases. Tiny, Pinned and Minimal share one device workspace so
    // that the retained bytes cannot accumulate above the admitted peak.
    unsigned char* workspace = nullptr;
    size_t workspace_bytes = 0;

    void* workspace_region(size_t bytes) const
    {
        // All live spans belong to this allocation. First-fit coalesces gaps
        // implicitly as each phase releases its columns.
        size_t offset = 0;
        for (auto const& [ptr, length] : sizes) {
            size_t const next = static_cast<unsigned char*>(ptr) - workspace;
            if (offset <= next && bytes <= next - offset) break;
            offset = (next + length + 255) & ~size_t(255);
        }
        return offset <= workspace_bytes && bytes <= workspace_bytes - offset ? workspace + offset : nullptr;
    }
    // Per-plot OWNED pinned-host allocations (h_xs, h_t1_meta when not
    // caller-provided, sort staging, ...). Tracked separately from the
    // device map: they don't count toward the VRAM cap, but they must
    // be released on a mid-plot throw all the same — under
    // --continue-on-error a failed plot would otherwise strand multiple
    // GB of pinned host memory per failure, starving peer workers.
    // Buffers owned by the caller (scratch fields / HostPinnedPool) are
    // never tracked here.
    std::unordered_map<void*, size_t> host_ptrs;
    bool        verbose = false;
    char const* phase   = "(init)";

    // Free any allocations still alive on destruction. If the streaming
    // pipeline throws partway (e.g. d_xs_temp OOM after d_xs already
    // succeeded), this dtor releases the still-live device and pinned-
    // host buffers instead of leaking them across batch iterations.
    ~StreamingStats() {
        if (workspace)
            release_gpu_memory("streaming device workspace", workspace_bytes, &GpuCleanupCharges::device,
                [&] { sycl::free(workspace, sycl_backend::queue()); });
        else
            for (auto const& [ptr, bytes] : sizes)
                release_gpu_memory("streaming device allocation", bytes, &GpuCleanupCharges::device,
                    [owned = ptr] { sycl::free(owned, sycl_backend::queue()); });
        for (auto const& [ptr, bytes] : host_ptrs)
            release_gpu_memory("streaming pinned allocation", bytes, &GpuCleanupCharges::host,
                [owned = ptr] { sycl::free(pos2gpu::host_guard_disarm(owned, "~StreamingStats"), sycl_backend::queue()); });
    }
};

template <typename T>
inline void s_malloc(StreamingStats& s, T*& out, size_t bytes, char const* reason)
{
    // Zero-byte requests come from sizing queries that returned 0,
    // which downstream callers honour as "skip this alloc" only by
    // accident (sycl::malloc_device(0) returns null on HIP). Surface
    // the actual upstream cause instead of triggering the misleading
    // "Card likely too small" path below.
    if (bytes == 0) {
        throw std::runtime_error(
            std::string("internal: s_malloc('") + reason + "') called with "
            "bytes=0 — an upstream sizing query returned 0 (count=0). On "
            "AMD/HIP this most often indicates a kernel correctness issue "
            "on an unvalidated device — either an AOT target outside the "
            "validated set (the gfx1013/RDNA1 community spoof is the known "
            "case) or AdaptiveCpp's generic SSCP JIT miscompiling a kernel "
            "for the actual gfx ISA. Run the parity tests on this device "
            "to localise: sycl_g_x_parity, sycl_sort_parity, "
            "sycl_bucket_offsets_parity, sycl_t1_parity.");
    }
    if (s.cap && !vram_fits(s.cap, s.live, bytes)) {
        throw std::runtime_error(
            std::string("streaming VRAM cap: phase=") + s.phase +
            " alloc=" + reason +
            " live=" + fmt_alloc_bytes(s.live) +
            " + new=" + fmt_alloc_bytes(bytes) +
            " would exceed cap=" + fmt_alloc_bytes(s.cap));
    }
    void* p = s.workspace ? s.workspace_region(bytes) : sycl_backend::malloc_device(bytes, sycl_backend::queue());
    if (s.workspace && !p)
        throw InsufficientVramError(std::string("streaming workspace exhausted at ") + s.phase + " allocating " +
                                    reason + " (" + fmt_alloc_bytes(bytes) + " in " + fmt_alloc_bytes(s.workspace_bytes) + ")");
    if (!p) {
        throw std::runtime_error(
            std::string("sycl::malloc_device(") + reason + "): null — phase=" +
            s.phase + " requested=" + fmt_alloc_bytes(bytes) +
            " live=" + fmt_alloc_bytes(s.live) +
            ". Card likely too small for this k via the streaming "
            "pipeline; try a smaller k or a card with more VRAM.");
    }
    try { s.sizes.emplace(p, bytes); }
    catch (...) {
        // A workspace slice is still owned by the enclosing allocation.
        if (!s.workspace)
            release_gpu_memory("streaming device allocation", bytes, &GpuCleanupCharges::device,
                [&] { sycl::free(p, sycl_backend::queue()); }, true);
        throw;
    }
    out = static_cast<T*>(p);
    s.live += bytes;
    if (s.live > s.peak) s.peak = s.live;
    if (s.verbose) {
        std::fprintf(stderr,
            "[stream %-8s] +%7.2f MB  %-20s  live=%8.2f  peak=%8.2f\n",
            s.phase, bytes / 1048576.0, reason,
            s.live / 1048576.0, s.peak / 1048576.0);
    }
}

// Only per-plot allocations belong to StreamingStats. Caller-owned scratch
// uses the same guard but is released by its caller after a successful return.
void* allocate_streaming_host(size_t bytes, char const* what, sycl::queue& q, StreamingStats* owner = nullptr)
{
    host_pinned_reserve_check(bytes, what);
    size_t const padded = bytes + 2 * host_guard_pad();
    void* base = sycl_backend::malloc_host(padded, q);
    if (!base) return nullptr;
    void* user = nullptr;
    try {
        user = host_guard_arm(base, bytes, what);
        if (owner) owner->host_ptrs.emplace(user, padded);
    } catch (...) {
        release_gpu_memory("streaming pinned allocation", padded, &GpuCleanupCharges::host, [&] {
            if (user) host_guard_disarm(user, what);
            sycl::free(base, q);
        }, true);
        throw;
    }
    return user;
}

inline void* s_malloc_host_raw(StreamingStats& s, size_t bytes,
                               char const* what, sycl::queue& q)
{
    void* p = allocate_streaming_host(bytes, what, q, &s);
    if (!p) {
        throw std::runtime_error(
            std::string("sycl::malloc_host(") + what + ") failed");
    }
    return p;
}

template <typename T>
inline T* s_malloc_host(StreamingStats& s, size_t bytes,
                        char const* what, sycl::queue& q)
{
    return static_cast<T*>(s_malloc_host_raw(s, bytes, what, q));
}

// Free a pinned-host pointer and drop it from leak tracking. Safe on
// pointers that were never tracked (erase is a no-op).
inline void s_free_host(StreamingStats& s, void* p, sycl::queue& q)
{
    if (!p) return;
    auto const owned = s.host_ptrs.extract(p);
    // Checks the redzones and hands back the real base to free. A no-op
    // returning `p` unchanged when the guard is off or never armed it.
    checked_gpu_free(owned ? owned.mapped() : 0, &GpuCleanupCharges::host,
        [&] { sycl::free(pos2gpu::host_guard_disarm(p, "s_free_host"), q); });
}

template <typename T>
inline void s_free(StreamingStats& s, T*& ptr)
{
    if (!ptr) return;
    void* raw = static_cast<void*>(std::exchange(ptr, nullptr));
    auto const owned = s.sizes.extract(raw);
    if (owned) {
        s.live -= owned.mapped();
        if (s.verbose) {
            std::fprintf(stderr,
                "[stream %-8s] -%7.2f MB  %-20s  live=%8.2f  peak=%8.2f\n",
                s.phase, owned.mapped() / 1048576.0, "(free)",
                s.live / 1048576.0, s.peak / 1048576.0);
        }
    }
    if (s.workspace) {
        // The next allocation may reuse this exact span. A completed queue
        // also surfaces lost-device errors before the address is recycled.
        auto& q = sycl_backend::queue();
        sycl_backend::finish_queue(q);
        check_gpu_output(s.phase);
        if (s.sizes.empty()) {
            auto* workspace = std::exchange(s.workspace, nullptr);
            checked_gpu_free(s.workspace_bytes, &GpuCleanupCharges::device, [&] { sycl::free(workspace, q); });
        }
        return;
    }
    checked_gpu_free(owned ? owned.mapped() : 0, &GpuCleanupCharges::device,
        [&] { sycl::free(raw, sycl_backend::queue()); });
}

// ---------------------------------------------------------------------
// Host-RAM disk-offload — the SYCL half of it.
//
// SpillEngine and SpillBuffer themselves live in host/SpillEngine.hpp, free of
// SYCL on purpose: they used to be anonymous-namespace structs in this file,
// which put the ticket protocol — the code most able to produce a silently
// wrong plot — beyond the reach of any test. See that header for the full
// argument and for the I/O semantics.
//
// Everything the engine needs from this translation unit is below: two pinned
// staging allocations and a blocking device<->host copy. spill_engine_test
// substitutes a std::memcpy implementation of the same three calls.
struct SyclSpillHostOps final : SpillHostOps {
    StreamingStats* stats = nullptr;
    sycl::queue*    q     = nullptr;

    SyclSpillHostOps(StreamingStats& s, sycl::queue& queue)
        : stats(&s), q(&queue) {}

    void* alloc_staging(std::size_t bytes, char const* what) override {
        return s_malloc_host_raw(*stats, bytes, what, *q);
    }
    void free_staging(void* p, bool partial) noexcept override {
        auto const owned = stats->host_ptrs.extract(p);
        release_gpu_memory("spill staging window", owned ? owned.mapped() : 0, &GpuCleanupCharges::host,
            [&] { sycl::free(pos2gpu::host_guard_disarm(p, "spill staging window"), *q); }, partial);
    }
    // .wait() is load-bearing, not defensive: the queue is out-of-order, and
    // the caller hands this window straight to an I/O thread.
    void copy_blocking(void* dst, void const* src, std::size_t bytes) override {
        // B580 (AdaptiveCpp 25.10, NEO 26.22) corrupts spill staging when
        // another D2H copy is in flight. Serialize at the shared boundary.
        if (q->get_device().get_backend() == sycl::backend::level_zero) {
            sycl_backend::finish_queue(*q);
            check_gpu_output(stats->phase);
        }
        auto event = q->memcpy(dst, src, bytes);
        sycl_backend::finish_copy(*q, event);
        check_gpu_output(stats->phase);
    }
};

// Should this "<table> -> disk" line be printed?
//
// Two filters, because the line has two problems. It is per PLOT, and a batch
// runs hundreds — so `announced` limits each table to its first plot. And it
// says the same thing every time: WHICH tables are on disk is a property of
// the tier and the budget, not of the plot, and BatchPlotter already prints
// exactly that once per slice as the authoritative budget line. These are a
// second, redundant copy, which is why suppressing them under -q loses
// nothing. Kept at all because they are the only place the resolved temp-dir
// path appears under an explicit --max-host-ram.
//
// `announced` is process-wide (each call site owns a function-local static) on
// purpose: multi-GPU workers would otherwise print N identical lines.
inline bool spill_announce(bool quiet, std::atomic<bool>& announced)
{
    return !quiet && !announced.exchange(true, std::memory_order_relaxed);
}

uint64_t read_match_count(sycl::queue& q, uint64_t const* device_count, char const* what)
{
    uint64_t count = 0;
    finish_match_readback(what, [&] {
        auto copy = q.memcpy(&count, device_count, sizeof(count));
        sycl_backend::finish_copy(q, copy);
    });
    return count;
}

// Sanity-check t1_count after T1 match. Healthy plots produce ~2^k
// entries; anything below total_xs/64 (= 2^(k-6)) — let alone literal
// zero — points at kernel correctness on the device, not a VRAM
// shortfall. Catching this here surfaces a clear diagnostic instead of
// letting downstream sort-scratch alloc fail with the misleading
// "Card likely too small" message. Two AMD/HIP cases produce 0 T1
// matches at k=28: the gfx1013/RDNA1 community spoof on a W5700, and
// AdaptiveCpp's generic SSCP JIT on the same RDNA1 silicon (the JIT
// path is theoretically more compatible than the AOT spoof but has
// been observed to miscompile the matcher). Only the OOM further down
// was visible before this check.
inline void validate_t1_count(uint64_t t1_count, int k, sycl::queue& q)
{
    uint64_t const min_plausible = (1ULL << k) >> 6;
    if (t1_count >= min_plausible) return;
    // The sliced path can finish more transfers after its final counter.
    finish_match_readback("T1 match count", [&] { sycl_backend::deliver_async_errors(q); });

    throw std::runtime_error(
        "T1 match produced " + std::to_string(t1_count) + " entries "
        "(expected ~2^" + std::to_string(k) + " = " +
        std::to_string(1ULL << k) + " for k=" + std::to_string(k) +
        "). No asynchronous backend errors were reported, so the kernels ran "
        "and returned wrong results — a device codegen issue, not a VRAM "
        "shortfall. On AMD/HIP this most often means the "
        "AdaptiveCpp target produced wrong output for the actual gfx "
        "ISA — either the gfx1013/RDNA1 community AOT spoof or the "
        "generic SSCP JIT path on an unvalidated card. Build the "
        "parity tests via cmake and verify on this device: "
        "sycl_g_x_parity, sycl_sort_parity, sycl_bucket_offsets_parity, "
        "sycl_t1_parity. The first three exercise individual kernels at "
        "small N; sycl_t1_parity runs the full T1 matcher against the "
        "pos2-chip CPU reference and is the closest reproducer of the "
        "k=28 failure. README's 'Community-tested, not parity-validated' "
        "caveat applies.");
}

} // namespace

GpuMatchPlan gpu_match_plan(int k, int strength, uint64_t capacity, std::string_view tier)
{
    auto& q = sycl_backend::queue();
    auto const device = q.get_device();
    auto const buckets = uint64_t{1} << (plot_format::section_bits + strength);
    GpuMatchPlan plan;
    bool const full_columns = k == 28 && (tier == "pool" || tier == "plain" || tier == "compact");
    plan.direct_sort = full_columns && supports_direct_match_sort(device);
    if (plan.direct_sort) plan.staging_words = capacity;
#ifdef XCHPLOT2_HAVE_CUB
    if (full_columns && device.get_backend() == sycl::backend::cuda) {
        plan.direct_sort = true;
        if (tier == "compact") plan.staging_words = capacity;
        if (tier == "pool") {
            // Xs leaves one column for T1 scratch. After packing the T2
            // keys we can reuse the Xbits column for the second sort.
            size_t bytes = 0;
            launch_sort_pairs_u32_u64(nullptr, bytes, nullptr, nullptr, nullptr, nullptr, capacity, 0, k, q);
            plan.direct_sort = bytes <= capacity * sizeof(uint32_t);
            if (plan.direct_sort) {
                launch_sort_match_columns_cub(nullptr, bytes, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, nullptr, capacity, capacity, k, q);
                if (bytes <= capacity * sizeof(uint32_t)) plan.staging_words = 2 * capacity;
            }
        }
    }
#endif
    plan.indexed = capacity <= UINT32_MAX && supports_match_targets(device, k);
    if (!plan.indexed) {
        plan.staging_words = 0;
        plan.match_bytes = twophase_scratch_bytes(capacity, buckets, uint64_t{1} << strength);
        return plan;
    }
    plan.match_bytes = match_target_bytes(k);
    if ((tier == "tiny" || tier == "pinned") && device.get_backend() == sycl::backend::level_zero)
        plan.staging_words = t3_bucket_stage_entries(capacity, buckets) * sizeof(T3PairingGpu) / sizeof(uint32_t);
    if (plan.staging_words) {
        // Compact borrows the idle target index for T1 radix scratch.
        // CUB can require slightly more space than the index itself.
        size_t bytes = 0;
        if (tier == "compact")
            launch_sort_pairs_u32_u64(nullptr, bytes, nullptr, nullptr, nullptr, nullptr, capacity, 0, k, q);
        auto const sort_words = (bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t);
        auto const words = std::max<uint64_t>(plan.match_bytes / sizeof(uint32_t), sort_words);
        plan.staged_bytes = (plan.staging_words + words) * sizeof(uint32_t);
    }
    return plan;
}

namespace {

// Plain and Compact already hold both radix columns on the device. Reuse
// them for any merges a tight scratch budget requires. Equal keys keep their
// original row order, exactly as in the pooled sort.
void sort_streaming_match_indices(StreamingStats& stats, sycl::queue& q,
    uint32_t*& keys, uint32_t*& sorted_keys, uint32_t*& sorted_indices,
    uint64_t count, int bits, size_t tier_peak)
{
    if (!count) {
        sorted_keys = std::exchange(keys, nullptr);
        return;
    }

    auto const column_bytes = count * sizeof(uint32_t);
    uint32_t* indices = nullptr;
    s_malloc(stats, indices, column_bytes, "d_match_indices");
    s_malloc(stats, sorted_keys, column_bytes, "d_sorted_match_keys");
    s_malloc(stats, sorted_indices, column_bytes, "d_sorted_match_indices");
    launch_init_u32_identity(indices, count, q);

    size_t scratch_bytes = 0;
    uint64_t width = count;
    for (;;) {
        launch_sort_pairs_u32_u32(nullptr, scratch_bytes, keys, sorted_keys, indices,
                                  sorted_indices, width, 0, bits, q);
        // A quarter-table sort fits the existing streaming tier floors.
        if (vram_fits(tier_peak, stats.live, scratch_bytes) || width <= (count + 3) / 4) break;
        width = (width + 1) / 2;
    }
    void* sort_scratch = nullptr;
    s_malloc(stats, sort_scratch, scratch_bytes, "d_sort_scratch(match)");
    for (uint64_t start = 0; start < count; start += width) {
        launch_sort_pairs_u32_u32(sort_scratch, scratch_bytes, keys + start, sorted_keys + start,
                                  indices + start, sorted_indices + start,
                                  std::min(width, count - start), 0, bits, q);
    }
    s_free(stats, sort_scratch);
    while (width < count) {
        for (uint64_t start = 0; start < count; start += 2 * width) {
            auto const left = std::min(width, count - start);
            auto const right = std::min(width, count - start - left);
            launch_merge_pairs_stable_2way_u32_u32(
                sorted_keys + start, sorted_indices + start, left,
                sorted_keys + start + left, sorted_indices + start + left, right,
                keys + start, indices + start, left + right, q);
        }
        std::swap(keys, sorted_keys);
        std::swap(indices, sorted_indices);
        width *= 2;
    }
    s_free(stats, keys);
    s_free(stats, indices);
}

bool host_accessible(sycl::queue& q, void const* ptr)
{
    if (!ptr) return false;
    auto const kind = sycl::get_pointer_type(ptr, q.get_context());
    return kind == sycl::usm::alloc::host || kind == sycl::usm::alloc::shared;
}

bool unified_writer(sycl::queue& q)
{
    auto const device = q.get_device();
    return device.get_info<sycl::info::device::host_unified_memory>() &&
           device.has(sycl::aspect::usm_host_allocations);
}

void drain_fragment_sink(sycl::queue& q, uint64_t const* source, uint64_t count,
                         bool source_on_host, GpuFragmentSink const& sink)
{
    sycl_backend::finish_queue(q);
    check_gpu_output("fragment writer transfer");
    // Metal allocates the sort columns in shared USM. Once the queue is
    // complete a synchronous consumer can read them in place. A unified
    // device alone does not guarantee that a particular buffer is mapped.
    if (source_on_host || (q.get_device().get_info<sycl::info::device::host_unified_memory>() &&
                           host_accessible(q, source)))
    {
        sink.drain_host({source, static_cast<size_t>(count)});
        return;
    }
    // The queue is out of order. Finish the source's final sort once, then
    // wait only on each transfer's event while CPU consumption uses the other
    // half of the same pinned allocation. At most one D2H copy is in flight,
    // preserving the Level Zero shared-copy boundary used by spill staging.
    sink.drain_overlapped(count, [&](std::span<uint64_t> tile, uint64_t offset)
    {
        struct Copy {
            sycl::queue& queue;
            sycl::event event;
            void wait_and_throw() { sycl_backend::finish_copy(queue, event); check_gpu_output("fragment writer transfer"); }
        };
        return Copy{q, q.memcpy(tile.data(), source + offset, tile.size_bytes())};
    }, [&] { sycl_backend::finish_queue(q); });
}

// A later submission can fail while earlier copies still own a buffer.
// Drain before freeing or recycling it on unwind. Only overlapping tile
// transfers need the explicit join on the successful path.
struct PendingTransfers {
    sycl::queue& q;
    bool overlap = false;
    int exceptions = std::uncaught_exceptions();

    void finish() const {
        if (overlap) sycl_backend::finish_queue(q);
    }
    ~PendingTransfers() {
        if (std::uncaught_exceptions() > exceptions) {
            try { sycl_backend::finish_queue(q); }
            catch (std::exception const& e) { record_async_error(e.what()); }
            catch (...) { record_async_error("GPU queue failed while draining pending transfers"); }
        }
    }
};

template<class T>
sycl::event copy_registered_table(sycl::queue& q, T* to, T const* from, size_t count, bool compute_copy)
{
#ifdef __linux__
    if (compute_copy && count)
        return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) { to[i[0]] = from[i[0]]; });
#else
    (void)compute_copy;
#endif
    return q.memcpy(to, from, count * sizeof(T));
}

// Only Navi 22 has a confirmed SDMA fault with large registered tables.
// A bounded writer slot on another adapter must not change its copy engine.
bool needs_compute_copy(sycl::device const& device)
{
#ifdef __linux__
    if (device.get_backend() == sycl::backend::hip) {
        auto const arch = device.get_info<sycl::info::device::version>();
        return arch == "gfx1031" || arch.starts_with("gfx1031:");
    }
#else
    (void)device;
#endif
    return false;
}

// Raw grouped and staged callers can supply a registered output slot directly.
// Use the same adapter limits as the writer, without allocating a second slot.
void copy_pinned_fragments(sycl::queue& q, uint64_t* dest, uint64_t const* source,
                           uint64_t count, int k, StreamingTier tier)
{
    auto const window = GpuWriterWindow::bytes_for(k, tier) / sizeof(uint64_t);
    if (!window) {
        q.memcpy(dest, source, count * sizeof(uint64_t));
        return;
    }
    sycl_backend::finish_queue(q);
    check_gpu_output("final fragment sort");
    bool const compute_copy = needs_compute_copy(q.get_device());
    for (uint64_t offset = 0; offset < count;) {
        auto const n = std::min<uint64_t>(window, count - offset);
        auto copy = copy_registered_table(q, dest + offset, source + offset, n, compute_copy);
        sycl_backend::finish_copy(q, copy);
        check_gpu_output("final fragment transfer to the writer");
        offset += n;
    }
}

// Pooled and streaming phases use the same wall clock. Guard scans and
// timings both need completed GPU writes, so drain only once at phase end.
struct PipelinePhases {
    using Clock = std::chrono::steady_clock;
    sycl::queue& queue;
    bool timing;
    char const* current_phase = "(pipeline start)";
    std::vector<std::pair<char const*, Clock::time_point>> starts;
    std::vector<std::pair<char const*, double>> records;

    int begin(char const* label) {
        current_phase = label;
        bool const trace = pos2gpu::plot_runtime_options().gpu_trace;
        if (trace) std::fprintf(stderr, "[gpu] starting %s\n", label);
        // A resident phase uses a nonnegative handle to request its
        // completion check, even when only tracing is enabled.
        if (!timing) return trace ? 0 : -1;
        queue.wait();
        starts.emplace_back(label, Clock::now());
        return static_cast<int>(starts.size() - 1);
    }

    void end(int index) {
        bool const guard = host_guard_on();
        if (index < 0 && !guard) return;
        sycl_backend::finish_queue(queue);
        check_gpu_output(current_phase);
        if (guard) host_guard_check(current_phase);
        if (!timing || index < 0) return;
        auto const& [name, start] = starts[index];
        records.emplace_back(name, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }

    void report() const {
        if (records.empty()) return;
        double total = 0.0;
        for (auto const& [_, ms] : records) total += ms;
        std::fprintf(stderr, "[phase-timing]");
        for (auto const& [name, ms] : records)
            std::fprintf(stderr, " %s=%.1fms(%.0f%%)", name, ms, total > 0.0 ? 100.0 * ms / total : 0.0);
        std::fprintf(stderr, " total=%.1fms\n", total);
    }
};

struct MatchWorkspace {
    uint32_t* targets = nullptr;
    uint32_t* staging = nullptr;
};

// One optional grant holds the exact index and, when space permits, a
// key column or a bucket of T3 fragments. Staging comes first to keep
// 64-bit fragments aligned. Retry the index alone if the larger grant fails.
MatchWorkspace optional_match_workspace(sycl::queue& q, GpuMatchPlan const& plan, size_t reusable)
{
    if (!plan.indexed) return {};
    // CUB can sort the packed T2 columns even at strengths where the
    // target index alone already fits in the pool's regular radix scratch.
    bool const reuse = reusable >= plan.match_bytes;
    if (plan.staged_bytes && (!reuse || q.get_device().get_backend() == sycl::backend::cuda)) {
        if (auto* storage = sycl_backend::acquire_match_targets(q, plan.staged_bytes / sizeof(uint32_t)))
            return {storage + plan.staging_words, storage};
    }
    if (reuse) return {};
    return {sycl_backend::acquire_match_targets(q, plan.match_bytes / sizeof(uint32_t))};
}

struct ReplayCounter {
    static POS2_DEVICE_INLINE uint32_t add_word(uint32_t* address, uint32_t value)
    {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> word(*address);
        return word.fetch_add(value);
    }
};

struct ResidentDevice {
    using Counter = ReplayCounter;
    GpuPipelineConfig const& cfg;
    sycl::queue& q;
    PipelinePhases& phases;
    uint64_t* counter;
    void* scratch;
    size_t bytes;
    size_t prefix;
    int phase = -1;
    resident::SharedWriter writer{};
    bool bounded_host = false;
    resident::BandTransfer transfer{};
    bool prefix_only = false;
    size_t sort_offset = prefix;
    bool retire_pass_queue = false;

    void end()
    {
        phases.end(phase);
        phase = -1;
        if (!retire_pass_queue) return;

        // HIP retains submission records for the life of the queue.
        // A single replay can rebuild the same tables many times. Retire
        // completed work at the pass boundary even with tracing off.
        sycl_backend::finish_queue(q);
        check_gpu_output(phases.current_phase);
        auto const device = q.get_device();
        auto next = sycl_backend::make_queue(q.get_context(), device,
            sycl_backend::queue_error_handler(device), sycl::property::queue::in_order{});
        {
            // Keep the references held by the phase timer and validator
            // stable. AdaptiveCpp can dispatch errors on queue destruction.
            std::lock_guard lock(sycl_backend::async_dispatch_mutex());
            std::swap(q, *next);
        }
        next.reset();
        check_gpu_output(phases.current_phase);
    }
    void begin(char const* name)
    {
        if (phase >= 0) phases.end(phase);
        phase = phases.begin(name);
    }
    uint32_t* storage_at(size_t offset) const
    {
        return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + offset);
    }
    uint32_t* targets() const { return prefix_only ? nullptr : storage_at(prefix); }

    // A replay can reuse the radix workspace for the prefix
    // directory. The probes must use the same depth as preparation.
    template<class Params>
    size_t configure_index(Params& params) const
    {
        auto const buckets = uint64_t{1} << (params.num_section_bits + params.num_match_key_bits);
        params.fine_bits = prefix_only ? match_index_bits(buckets, params.num_match_target_bits,
                                                          std::min<uint64_t>(bytes, match_index_budget)) : 0;
        return prefix_only ? bytes : prefix;
    }
    uint32_t target_bits() const { return 26 - cfg.strength; }
    void finish(sycl::event event, char const* operation)
    {
        // AdaptiveCpp events do not preserve the queue's error handler.
        // Deliver failures before another kernel consumes a partial table.
        sycl_backend::finish_copy(q, event);
        check_gpu_output(phases.current_phase, operation);
    }
    void read(void* dst, void const* src, size_t n)
    {
        finish_match_readback(phases.current_phase, [&] {
            auto copy = q.memcpy(dst, src, n);
            sycl_backend::finish_copy(q, copy);
        });
    }
    void write(void* dst, void const* src, size_t n) { finish(q.memcpy(dst, src, n), "copy"); }
    void copy(void* dst, void const* src, size_t n)
    {
        if (transfer.window) {
            // The private HIP replay queue is in order and drains at each
            // pass boundary. Device columns stay on that queue. Only host
            // transfers need the staging window and an immediate wait.
            if (retire_pass_queue && n && transfer.device(dst) && transfer.device(src)) {
                q.memcpy(dst, src, n);
                return;
            }
            transfer.copy(dst, src, n, [&](void* target, void const* from, size_t bytes) {
                write(target, from, bytes);
            });
            return;
        }
        // Bound individual Level Zero submissions to the same window as
        // the writer. A single multi-GiB host transfer can reset the engine.
        auto const window = bounded_host ? GpuFragmentSink::window_bytes : n;
        for (size_t i = 0; i < n; i += window)
            write(static_cast<uint8_t*>(dst) + i, static_cast<uint8_t const*>(src) + i, std::min(window, n - i));
    }
    void finish_download()
    {
        sycl_backend::finish_queue(q);
        check_gpu_output(phases.current_phase, "band download");
    }
    void download_band(void* dst, void const* src, size_t n)
    {
        if (bounded_host) return copy(dst, src, n);
        finish_download();
        q.memcpy(dst, src, n);
    }
    void zero(void* dst, size_t n) { finish(q.memset(dst, 0, n), "counter reset"); }
    template<class F>
    void apply(uint32_t count, F fn)
    {
        constexpr auto operation =
            std::is_same_v<F, resident::StoreFirst> ? "writing matched rows" :
            std::is_same_v<F, resident::StoreX> ? "writing X values" :
            std::is_same_v<F, resident::ParkLastX> ? "moving X values" :
            std::is_same_v<F, resident::BandOffsets> || std::is_same_v<F, resident::Offsets> ? "building offsets" :
            std::is_same_v<F, resident::Permute> ? "reordering rows" :
            std::is_same_v<F, resident::Restore> ? "restoring overflow rows" : "loading rows";
        if (transfer.window) {
            using namespace resident;
            if constexpr (std::is_same_v<F, Restore>) {
                transfer.restore(*this, fn, count);
                return;
            } else if constexpr (requires { fn.load(0, fn.input(0)); }) {
                std::optional<sycl::event> pending;
                auto wait = [&] { if (pending) finish(*pending, operation); };
                for (uint32_t i = 0; i < count; i += rows_per_run) {
                    auto input = fn.input(i);
                    if constexpr (std::is_same_v<F, LoadSlice>) {
                        if (!fn.meta) input.meta = nullptr;
                        input.low = nullptr;
                    } else if constexpr (std::is_same_v<F, LoadRight>) {
                        if (!fn.xs) input.xs = nullptr;
                    }
                    auto const run = transfer.stage(*this, input, wait);
                    pending = q.parallel_for(sycl::range<1>(rows_per_run),
                        [=](sycl::id<1> id) { fn.load(i + id[0], run); });
                }
                wait();
                return;
            } else if constexpr (requires { transfer.store(*this, fn, 0); }) {
                for (uint32_t i = 0; i < count; i += rows_per_run)
                    transfer.store(*this, fn, i / rows_per_run);
                return;
            }
        }
        uint32_t const rows = bounded_host ? GpuFragmentSink::window_bytes / 16 : count;
        for (uint32_t i = 0; i < count; i += rows)
            finish(q.parallel_for(sycl::range<1>(std::min(rows, count - i)),
                                  [=](sycl::id<1> id) { fn(i + id[0]); }), operation);
    }
    template<class F>
    void hash_rows(uint32_t count, F fn)
    {
        auto* tables = sycl_backend::aes_tables_device(q);
        constexpr uint32_t group = 256;
        finish(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> local{sycl::range<1>(4 * group), h};
            h.parallel_for(sycl::nd_range<1>{sycl::range<1>{(count + group - 1) / group * group},
                                            sycl::range<1>{group}}, [=](sycl::nd_item<1> item) {
                for (unsigned i = item.get_local_linear_id(); i < 4 * group; i += group) local[i] = tables[i];
                item.barrier(sycl::access::fence_space::local_space);
                auto const i = item.get_global_linear_id();
                if (i < count) fn(i, &local[0]);
            });
        }), "rebuilding match keys");
    }
    template<class Op>
    void scatter(uint32_t count, Op op)
    {
        if (!count) return;
        constexpr uint32_t group = 256;
        finish(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> slots{sycl::range<1>(16), h};
            h.parallel_for(sycl::nd_range<1>{sycl::range<1>{(count + group - 1) / group * group},
                                            sycl::range<1>{group}}, [=](sycl::nd_item<1> item) {
                auto const i = item.get_global_linear_id();
                auto const lane = item.get_local_linear_id();
                if (lane < 16) slots[lane] = 0;
                item.barrier(sycl::access::fence_space::local_space);
                uint32_t bin = 0, index = 0;
                if (i < count) {
                    bin = op.bin(i);
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> next(slots[bin]);
                    if constexpr (requires { op.weight(i); }) index = next.fetch_add(op.weight(i));
                    else index = next.fetch_add(1);
                }
                item.barrier(sycl::access::fence_space::local_space);
                if (lane < 16) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> next(op.counts[lane]);
                    slots[lane] = next.fetch_add(slots[lane]);
                }
                item.barrier(sycl::access::fence_space::local_space);
                if (i < count) op.store(i, bin, slots[bin] + index);
            });
        }), "scatter");
    }
    void generate(uint32_t* keys, uint32_t* values, uint32_t start, uint32_t length)
    {
        launch_xs_gen_range(make_keys(cfg.plot_id.data()), keys, values, start, start + length, cfg.k, 0, q);
    }
    uint64_t* sort_words(uint64_t* in, uint64_t* out, uint32_t n, int bits)
    {
        size_t space = bytes - sort_offset;
        launch_sort_fragment_buffers(storage_at(sort_offset), space, in, out, n, bits, q);
        return out;
    }
    void prepare_first(uint64_t* src, uint32_t count)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        size_t space = configure_index(p);
        launch_t1_match_prepare(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(src), count,
                                counter, scratch, &space, q);
    }
    uint64_t first_range(uint64_t* src, uint64_t n, uint64_t* meta, uint32_t* mi, uint32_t cap,
                         uint32_t bucket, uint32_t width = 1, std::span<uint32_t const> left_xs = {},
                         bool reuse_targets = false)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        p.left_rows = uint32_t(left_xs.size());
        configure_index(p);
        zero(counter, sizeof(*counter));
        launch_t1_match_range(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(src), n,
                              meta, mi, counter, cap, scratch, bucket, bucket + width, q, targets(), left_xs.data(), reuse_targets);
        return read_match_count(q, counter, "T1 match count");
    }
    void xs(uint64_t* b, uint64_t* a, uint32_t cap)
    {
        auto* in = reinterpret_cast<uint32_t*>(b);
        auto* out = reinterpret_cast<uint32_t*>(a);
        launch_construct_xs_columns(cfg.plot_id.data(), cfg.k, reinterpret_cast<XsCandidateGpu*>(b),
                                    in, out, in + cap, out + cap, scratch, bytes, q);
    }
    uint64_t first(uint64_t* b, uint64_t* a, uint32_t* k, uint32_t cap)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        size_t space = configure_index(p);
        launch_t1_match(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(b), 1u << cfg.k,
                        a, k, counter, cap, scratch, &space, q, targets());
        auto const count = read_match_count(q, counter, "T1 match count");
        validate_first(count);
        return count;
    }
    void validate_first(uint64_t n) const { validate_t1_count(n, cfg.k, q); }
    bool first_sections(uint64_t* b, uint64_t* a, uint32_t* k, uint32_t stride, uint64_t* counters)
    {
        auto p = make_t1_params(cfg.k, cfg.strength);
        if (p.k != 28 || p.strength != 2 || !targets() || q.get_device().get_backend() != sycl::backend::hip)
            return false;
        configure_index(p);
        auto const bits = p.k - p.num_section_bits;
        size_t space = 0;
        launch_sort_pairs_u32_u64(nullptr, space, nullptr, nullptr, nullptr, nullptr, stride, 0, bits, q);
        if (space > bytes) return false;
        prepare_first(b, 1u << p.k);
        zero(counters, plot_format::sections * sizeof(*counters));
        launch_t1_match_range(cfg.plot_id.data(), p, reinterpret_cast<XsCandidateGpu*>(b),
                              1u << p.k, a, k, counters, stride, scratch, 0,
                              1u << (p.num_section_bits + p.num_match_key_bits),
                              q, targets(), nullptr, false, MatchOutput::by_section);
        return true;
    }
    void sort_first(uint32_t* in, uint32_t* dest, uint64_t* meta, uint64_t* temp, uint64_t n)
    {
        size_t space = bytes;
        auto const bits = cfg.k - plot_format::section_bits;
        launch_sort_pairs_u32_u64(scratch, space, in, dest, meta, temp, n, 0, bits, q);
        copy(meta, temp, n * sizeof(uint64_t));
    }
    bool indexed(uint32_t* k, uint64_t* b, uint64_t n, std::span<uint64_t> alternate = {})
    {
        if (!alternate.empty() && bounded_host) return false;
        return try_sort_indexed_k28_sycl(scratch, bytes, k, b, n, q, alternate);
    }
    void prepare(uint32_t* k, uint64_t n)
    {
        auto p = make_t2_params(cfg.k, cfg.strength);
        size_t space = configure_index(p);
        launch_t2_match_prepare(cfg.plot_id.data(), p, k, n, counter, scratch, &space, q);
    }
    void begin_matches() { zero(counter, sizeof(*counter)); }
    uint64_t match_count() { return read_match_count(q, counter, "resident match count"); }
    void second(uint64_t* l, uint64_t lo, uint64_t* r, uint32_t* keys, uint64_t ro,
                    uint64_t* meta, uint32_t* mi, uint32_t* x, uint32_t cap, uint32_t first, uint32_t last,
                    uint32_t left_rows = 0, bool reuse_targets = false)
    {
        auto p = make_t2_params(cfg.k, cfg.strength);
        p.left_rows = left_rows;
        configure_index(p);
        launch_t2_match_section_pair_split_range(cfg.plot_id.data(), p, l, lo, r, keys, ro,
            meta, mi, x, counter, cap, scratch, first, last, q, targets(), reuse_targets);
    }
    uint32_t* sort(uint32_t* in, uint32_t* out, uint32_t stride, uint32_t n)
    {
        size_t space = bytes - sort_offset;
        launch_sort_pairs_u32_u32(storage_at(sort_offset), space, in, out, in + stride, out + stride, n, 0, 24, q);
        return out;
    }
    void third(uint64_t* l, uint32_t* lx, uint64_t lo, uint64_t* r, uint32_t* rx,
                   uint32_t* keys, uint64_t ro, uint64_t* out, uint32_t cap, uint32_t first, uint32_t last,
                    uint32_t left_rows = 0, bool reuse_targets = false)
    {
        auto p = make_t3_params(cfg.k, cfg.strength);
        p.left_rows = left_rows;
        configure_index(p);
        launch_t3_match_section_pair_split_range(cfg.plot_id.data(), p, l, lx, lo, r, rx, keys, ro,
            reinterpret_cast<T3PairingGpu*>(out), counter, cap, scratch, first, last, q, targets(), reuse_targets);
    }
};

// Without a spare full-size key column, a direct T2 radix pass would
// overwrite live input. Partition on the two high bits at emission so
// each smaller pass can borrow storage consumed by the preceding one.
struct T2Sections {
    sycl::queue& q;
    void* scratch;
    size_t bytes;
    uint64_t stride;
    uint64_t* meta;
    uint32_t* keys;
    uint32_t* xbits;
    std::array<uint64_t, plot_format::sections> counts{};

    bool try_match(uint8_t const* id, T2MatchParams const& params, uint64_t const* t1_meta,
                   uint32_t const* t1_keys, uint64_t rows, uint32_t* targets, uint64_t& total)
    {
        auto const layout = match_layout(params, params.strength);
        if (layout.temp_needed + sizeof(counts) > bytes) return false;
        auto const bits = params.k - params.num_section_bits;
        size_t space = 0;
        launch_sort_match_columns_sycl(nullptr, space, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, stride, 0, bits, q);
        if (space > bytes) return false;

        auto* counters = static_cast<uint64_t*>(scratch) + layout.temp_needed / sizeof(uint64_t);
        q.memset(counters, 0, sizeof(counts));
        space = layout.temp_needed;
        launch_t2_match_prepare(id, params, t1_keys, rows, counters, scratch, &space, q);
        launch_t2_match_section_pair_split_range(id, params, t1_meta, 0, t1_meta, t1_keys, 0,
            meta, keys, xbits, counters, stride, scratch, 0, layout.num_buckets,
            q, targets, false, MatchOutput::by_section);
        finish_match_readback("T2 section counts", [&] {
            auto copy = q.memcpy(counts.data(), counters, sizeof(counts));
            sycl_backend::finish_copy(q, copy);
        });
        // T1 remains intact until the first sort. A skewed distribution
        // can still use the full table through the ordinary matcher.
        total = 0;
        for (auto count : counts) {
            if (count > stride) return false;
            total += count;
        }
        return true;
    }

    void sort(int bits, uint64_t* out_meta, uint32_t* out_keys, uint32_t* out_xbits) const
    {
        uint64_t offset = 0;
        for (size_t section = 0; section < counts.size(); ++section) {
            auto const count = counts[section];
            if (!count) continue;
            auto const base = section * stride;
            // First borrow the unused tail of the key output. Later the
            // first input metadata slice is dead. Compact Xbits over the
            // consumed input keys only after this section has been sorted.
            auto* temp = section ? reinterpret_cast<uint32_t*>(meta) : out_keys + stride;
            size_t space = bytes;
            launch_sort_match_columns_sycl(scratch, space, keys + base, out_keys + offset,
                meta + base, out_meta + offset, xbits + base, temp, count, 0, bits, q);
            q.memcpy(out_xbits + offset, temp, count * sizeof(uint32_t));
            offset += count;
        }
    }
};

GpuPipelineResult run_gpu_pipeline_impl(GpuPipelineConfig const& cfg,
                                        GpuBufferPool& pool,
                                        int pinned_index,
                                        GpuFragmentSink const* sink,
                                        GpuDeviceFragmentOutput const* device_output,
                                        std::function<int()> const& acquire_pinned = {},
                                        GpuWriterWindow::Transfer const* previous = nullptr)
{

    sycl::queue& q = sycl_backend::queue();
    // Bound optional match scratch separately from the pool allocation.
    ActiveGpuOutput active(sycl_backend::backend_name(q.get_device().get_backend()));
    PendingTransfers const pending{q};
    sycl_backend::set_twophase_budget(q, cfg.twophase_budget_bytes);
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

    auto* storage = static_cast<uint32_t*>(pool.d_storage);
    auto* pair_b = static_cast<uint32_t*>(pool.d_pair_b);
    auto* d_frags_out = reinterpret_cast<uint64_t*>(pair_b);
    auto* d_count = pool.d_counter;
    auto* d_sort_scratch = pool.d_sort_scratch;
    PipelinePhases phases{q, cfg.profile || pos2gpu::plot_runtime_options().phase_timing};
    bool const draining = previous && previous->valid();
    T3PairingGpu* d_t3;
    uint64_t t1_count, t2_count, t3_count;
    if (pool.storage_bytes == cap * sizeof(uint32_t)) {
        if (draining) previous->wait();
        auto* a = static_cast<uint64_t*>(pool.ensure_pair_a());
        auto const index_size = pool.sort_scratch_bytes - resident::scatter_bytes(4);
        ResidentDevice device{cfg, q, phases, d_count, d_sort_scratch, index_size,
                              resident_index_prefix(cfg.strength)};
        auto* counts = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_sort_scratch) + index_size);
        auto const rows = resident::match(device, d_frags_out, a, storage, cap, 1u << cfg.strength,
                                          static_cast<uint64_t*>(d_sort_scratch), counts);
        t1_count = rows.first;
        t2_count = rows.second;
        t3_count = rows.third;
        d_t3 = reinterpret_cast<T3PairingGpu*>(a);
    } else {
        auto* d_xs = reinterpret_cast<XsCandidateGpu*>(storage);
        auto* d_t1_meta_sorted = reinterpret_cast<uint64_t*>(pair_b);
        // Direct T1 writes metadata to pair_b, so keep the input keys after
        // packed Xs. T2 can reuse that column for Xbits once T1 is sorted.
        auto const plan = gpu_match_plan(cfg.k, cfg.strength, cap, "pool");
        bool const direct_sort = plan.direct_sort;
        auto* d_t1_mi = direct_sort ? storage + 2 * cap : pair_b;
        auto* d_t1_mi_sorted = direct_sort ? storage : storage + 2 * cap;
        auto* d_t2_xbits = direct_sort ? storage + 2 * cap : storage;
        auto* d_t2_mi_sorted = pair_b;
        auto* d_t2_indices = pair_b + cap;
        auto* d_t2_meta_sorted = reinterpret_cast<uint64_t*>(direct_sort ? storage : storage + cap);
        auto* d_t2_xbits_sorted = d_t2_indices;

        // The T2 match fills the last live column. Its index and all radix
        // working storage are charged to the same separate allocation.
        size_t match_bytes = pool.sort_scratch_bytes;
        bool const wider_index = direct_sort && cfg.strength == 2;
        auto index_bits = [&](auto const& params) {
            auto const buckets = uint64_t{1} << (params.num_section_bits + params.num_match_key_bits);
            return pooled_match_index_bits(params.num_match_target_bits, buckets, pool.sort_scratch_bytes, wider_index);
        };


        // ---------- Phase Xs ----------
        int p_xs = phases.begin("Xs gen+sort");
        // A prior batch copy can still be reading B. Xs can use either
        // pair for its alternate columns. T1 is the first phase needing both.
        auto* alternate = draining ? static_cast<uint32_t*>(pool.ensure_pair_a()) : pair_b;
        launch_construct_xs_columns(cfg.plot_id.data(), cfg.k, d_xs, storage, alternate,
                                    storage + cap, alternate + cap, d_sort_scratch,
                                    pool.sort_scratch_bytes, q);
        if (draining) previous->wait(); // The writer observes errors for the affected member.
        auto* d_meta = static_cast<uint64_t*>(pool.ensure_pair_a());
        d_t3 = reinterpret_cast<T3PairingGpu*>(d_meta);
        phases.end(p_xs);

        // ---------- Phase T1 ----------
        auto t1p = make_t1_params(cfg.k, cfg.strength);
        t1p.fine_bits = index_bits(t1p);
        auto t2p = make_t2_params(cfg.k, cfg.strength);
        t2p.fine_bits = index_bits(t2p);
        // T2 and T3 share a layout. If all three fit, use radix scratch
        // and keep the candidate grant available for the normal comparison.
        auto const prefix = std::max(match_layout(t1p, 2).temp_needed, match_layout(t2p, cfg.strength).temp_needed);
        auto const match = optional_match_workspace(q, plan, vram_scratch_budget(match_bytes, prefix, 0));
        auto* const d_targets = match.targets;
        // The SYCL column sort needs a separate input key column. CUB
        // packs the two inputs first and uses the larger grant as an alternate.
        bool const cub = direct_sort && q.get_device().get_backend() == sycl::backend::cuda;
        auto* const staged_keys = cub ? nullptr : match.staging;
        auto* const d_t2_mi = staged_keys ? staged_keys : storage + cap;
        // Exact matching reads only the coarse offsets. Avoid building a second
        // full prefix index in the radix workspace on every table.
        if (d_targets) t1p.fine_bits = t2p.fine_bits = 0;
        bool const adaptive = cfg.k == 28 && !d_targets;
        int p_t1 = phases.begin("T1 match");
        launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                              d_meta, d_t1_mi, d_count, cap,
                              d_sort_scratch, &match_bytes, q, d_targets);
        phases.end(p_t1);

        t1_count = read_match_count(q, d_count, "T1 match count");
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        validate_t1_count(t1_count, cfg.k, q);


        // Packed Xs are now dead. Use their space for the sorted keys or
        // for the row permutation when metadata has to be gathered separately.
        int p_t1_sort = phases.begin("T1 sort");
        if (direct_sort) {
            size_t sort_bytes = cub ? cap * sizeof(uint32_t) : pool.sort_scratch_bytes;
            launch_sort_pairs_u32_u64(cub ? storage + cap : d_sort_scratch, sort_bytes, d_t1_mi, d_t1_mi_sorted,
                                      d_meta, d_t1_meta_sorted, t1_count, 0, cfg.k, q);
        } else {
            launch_init_u32_identity(storage, t1_count, q);
            size_t sort_bytes = pool.sort_scratch_bytes;
            launch_sort_pairs_u32_u32(d_sort_scratch, sort_bytes, d_t1_mi, d_t1_mi_sorted,
                                      storage, storage + cap, t1_count, 0, cfg.k, q);
            launch_gather_u64(d_meta, storage + cap, d_t1_meta_sorted, t1_count, q);
        }
        phases.end(p_t1_sort);

        // ---------- Phase T2 ----------
        bool const comparing_routes = adaptive && (pool.t2_route == MatchRoute::unmeasured ||
                                                    pool.t3_route == MatchRoute::unmeasured);
        int p_t2 = phases.begin("T2 match");
        T2Sections sections{q, d_sort_scratch, match_bytes, cap / plot_format::sections, d_meta, d_t2_mi, d_t2_xbits};
        bool const sectioned = direct_sort && d_targets && !staged_keys && cfg.k == 28 && cfg.strength == 2 &&
            q.get_device().get_backend() == sycl::backend::hip &&
            sections.try_match(cfg.plot_id.data(), t2p, d_t1_meta_sorted, d_t1_mi_sorted, t1_count, d_targets, t2_count);
        if (!sectioned) {
            launch_t2_match(cfg.plot_id.data(), t2p, d_t1_meta_sorted, d_t1_mi_sorted, t1_count,
                            d_meta, d_t2_mi, d_t2_xbits, d_count, cap,
                            d_sort_scratch, &match_bytes, q, adaptive ? &pool.t2_route : nullptr, d_targets);
        }
        phases.end(p_t2);

        if (!sectioned) t2_count = read_match_count(q, d_count, "T2 match count");
        if (t2_count > cap) throw std::runtime_error("T2 overflow");
        if (device_output && device_output->try_release) device_output->try_release(device_output->context);

        int p_t2_sort = phases.begin("T2 sort");
        if (sectioned) {
            d_t2_mi_sorted = storage;
            d_t2_xbits_sorted = storage + cap;
            d_t2_meta_sorted = reinterpret_cast<uint64_t*>(pair_b);
            sections.sort(cfg.k - t2p.num_section_bits, d_t2_meta_sorted, d_t2_mi_sorted, d_t2_xbits_sorted);
        } else if (staged_keys) {
            size_t sort_bytes = pool.sort_scratch_bytes;
            launch_sort_match_columns_sycl(d_sort_scratch, sort_bytes, d_t2_mi, d_t2_mi_sorted,
                                           d_meta, d_t2_meta_sorted, d_t2_xbits, d_t2_xbits_sorted,
                                           t2_count, 0, cfg.k, q);
    #ifdef XCHPLOT2_HAVE_CUB
        } else if (match.staging) {
            size_t sort_bytes = cap * sizeof(uint32_t);
            auto const sorted = launch_sort_match_columns_cub(d_t2_xbits, sort_bytes,
                d_t2_mi, d_t2_xbits, d_meta, d_t2_meta_sorted,
                pair_b, reinterpret_cast<uint64_t*>(match.staging), cap, t2_count, cfg.k, q);
            d_t2_mi_sorted = sorted.columns;
            d_t2_xbits_sorted = sorted.columns + cap;
            d_t2_meta_sorted = sorted.metadata;
            d_t3 = reinterpret_cast<T3PairingGpu*>(sorted.spare);
    #endif
        } else {
            // B holds both radix outputs. Each gather lane replaces its own
            // sorted index with Xbits. The dead radix inputs are adjacent and
            // hold sorted metadata without overlapping either gathered source.
            launch_init_u32_identity(d_t1_mi_sorted, t2_count, q);
            size_t sort_bytes = pool.sort_scratch_bytes;
            launch_sort_pairs_u32_u32(d_sort_scratch, sort_bytes, d_t2_mi, d_t2_mi_sorted,
                                      d_t1_mi_sorted, d_t2_indices, t2_count, 0, cfg.k, q);
            launch_permute_t2(d_meta, d_t2_xbits, d_t2_indices,
                              d_t2_meta_sorted, d_t2_xbits_sorted, t2_count, q);
        }
        phases.end(p_t2_sort);

        // ---------- Phase T3 ----------
        auto t3p = make_t3_params(cfg.k, cfg.strength);
        t3p.fine_bits = d_targets ? 0 : index_bits(t3p);
        int p_t3 = phases.begin("T3 match + Feistel");
        launch_t3_match(cfg.plot_id.data(), t3p, d_t2_meta_sorted, d_t2_xbits_sorted,
                        d_t2_mi_sorted, t2_count, d_t3, d_count, cap,
                        d_sort_scratch, &match_bytes, q, adaptive ? &pool.t3_route : nullptr, d_targets);
        phases.end(p_t3);

        t3_count = read_match_count(q, d_count, "T3 match count");
        if (t3_count > cap) throw std::runtime_error("T3 overflow");
        // The match count readback completes both trials. Only discard the
        // shared candidates when neither table can use them again in this pool.
        if (comparing_routes && pool.t2_route == MatchRoute::fused && pool.t3_route == MatchRoute::fused) {
            pool.match_trial_bytes = sycl_backend::twophase_bytes_held(q);
            sycl_backend::set_twophase_budget(q, 0);
            if (phases.timing)
                std::fprintf(stderr, "[pooled-match] released %.0f MiB of trial scratch\n",
                             pool.match_trial_bytes / double(1ULL << 20));
        }
        if (phases.timing && d_targets) {
            std::fprintf(stderr, "[pooled-match] direct lookup using optional match scratch\n");
        } else if (phases.timing && adaptive) {
            std::fprintf(stderr, "[pooled-match] preferred T2=%s T3=%s\n",
                         match_route_name(pool.t2_route), match_route_name(pool.t3_route));
        }
    }

    // Sort T3 by proof_fragment (low 2k bits). T3PairingGpu is just a
    // uint64_t, so reinterpret the retired metadata slot directly.
    uint64_t* d_frags_in = reinterpret_cast<uint64_t*>(d_t3);
    bool const keep_device_output = device_output || previous;
    uint64_t* h_pinned_t3 = nullptr;
    auto acquire_writer = [&] {
        int const wait = phases.begin("pinned output wait");
        try {
            h_pinned_t3 = pool.ensure_pinned(acquire_pinned ? acquire_pinned() : pinned_index);
        } catch (...) {
            // A stopped writer or failed allocation can leave the final sort
            // in flight. Finish it before the caller retries or frees the pool.
            sycl_backend::finish_queue(q);
            throw;
        }
        phases.end(wait);
    };
    // The prior consumer can run through all three matching tables. Acquire
    // its independent slot before the sort only when the GPU can write it.
    auto* direct = device_output ? device_output->destination(t3_count).data() : nullptr;
    if (!sink && !keep_device_output && unified_writer(q)) {
        acquire_writer();
        if (host_accessible(q, h_pinned_t3)) direct = h_pinned_t3;
    }
    int p_t3_sort = phases.begin("T3 sort");
    {
        size_t sort_bytes = pool.sort_scratch_bytes;
        // The independent slot needs only the last scatter. The asynchronous
        // writer still owns pair B, while a synchronous sink can use either.
        if (direct)
            launch_sort_keys_u64(d_sort_scratch, sort_bytes, d_frags_in, direct, t3_count, 0, 2 * cfg.k, q, d_frags_out);
        else if (previous)
            launch_sort_keys_u64(d_sort_scratch, sort_bytes, d_frags_in, d_frags_out, t3_count, 0, 2 * cfg.k, q);
        else
            launch_sort_fragment_buffers(d_sort_scratch, sort_bytes, d_frags_in, d_frags_out, t3_count, 2 * cfg.k, q);
    }
    phases.end(p_t3_sort);

    // ---------- D2H ----------
    if (!sink && !keep_device_output && !h_pinned_t3) acquire_writer();
    auto const output_phase = sink ? (sink->consume_device ? "T3 device fragment sink" : "T3 host fragment sink")
                                   : keep_device_output ? "T3 device output"
                                   : direct ? "host fragment handoff" : "D2H copy T3 fragments (pinned)";
    int const p_output = phases.begin(output_phase);
    GpuPipelineResult result;
    result.t1_count = t1_count;
    result.t2_count = t2_count;
    result.t3_count = t3_count;

    if (sink && sink->consume_device) {
        sycl_backend::finish_queue(q);
        sink->drain_device({d_frags_out, cap}, t3_count, {d_frags_in, cap});
    } else if (sink) {
        drain_fragment_sink(q, d_frags_out, t3_count, false, *sink);
    } else {
        if (!keep_device_output && !direct && t3_count)
            copy_pinned_fragments(q, h_pinned_t3, d_frags_out, t3_count, cfg.k, StreamingTier::Plain);
        // The async handler records errors instead of throwing. A failed
        // copy can leave a perfectly plausible previous plot in a reused slot.
        sycl_backend::finish_queue(q);
        check_gpu_output("final fragment transfer to the writer");
    }
    phases.end(p_output);

    if (!sink && !keep_device_output && t3_count > 0) {
        // Borrow: caller (batch producer) promises to finish consuming this
        // pinned slot before reusing it for another plot.
        result.external_fragments_ptr   = h_pinned_t3;
        result.external_fragments_count = t3_count;
    }

    // The final sort and handoff have finished using the match columns.
    if (!cfg.reuse_match_columns) pool.release_pair_a();

    phases.report();
    return result;
}

} // namespace

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   int pinned_index, std::function<void()> const& acquire_pinned)
{
    if (acquire_pinned)
        return run_gpu_pipeline_impl(cfg, pool, pinned_index, nullptr, nullptr,
            [&] { acquire_pinned(); return pinned_index; });
    return run_gpu_pipeline_impl(cfg, pool, pinned_index, nullptr, nullptr);
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   std::function<int()> const& acquire_pinned)
{
    return run_gpu_pipeline_impl(cfg, pool, 0, nullptr, nullptr, acquire_pinned);
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   GpuFragmentSink const& sink)
{
    sink.validate(true);
    return run_gpu_pipeline_impl(cfg, pool, 0, &sink, nullptr);
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   GpuDeviceFragmentOutput const& output)
{
    output.validate();
    return run_gpu_pipeline_impl(cfg, pool, 0, nullptr, &output);
}

size_t GpuWriterWindow::bytes_for(int k, StreamingTier tier)
{
#if defined(__linux__) || defined(_WIN32)
#ifdef _WIN32
    constexpr bool linux_host = false;
    // These tiers keep additional large HIP host allocations live. On Navi 22
    // two registered k28 writer slots can exhaust the driver's pinning budget.
    if (k != 28 || tier == StreamingTier::Plain || tier == StreamingTier::Compact) return 0;
#else
    constexpr bool linux_host = true;
    (void)tier;
#endif
    // A k26 payload can already exceed 512 MiB on Linux Navi 22.
    // AdaptiveCpp exposes HIP's gcnArchName as the SYCL device version.
    if (k == 28 || k == 26) {
        auto const device = sycl_backend::queue().get_device();
#ifdef __linux__
        // A single k28 drain into a multi-GiB pinned slot can reset the
        // discrete Level Zero engine. Use the bounded registered window and
        // let the CPU own the complete output slot.
        if (k == 28 && device.get_backend() == sycl::backend::level_zero &&
            !device.get_info<sycl::info::device::host_unified_memory>()) return GpuFragmentSink::window_bytes;
#endif
        if (device.get_backend() == sycl::backend::hip) {
            auto const arch = device.get_info<sycl::info::device::version>();
            if (bounded_hip_writer(arch, k, linux_host)) {
                // Use two 16 MiB chunks for the overlapped host copy.
                return GpuFragmentSink::window_bytes / 2;
            }
        }
    }
#else
    (void)k;
    (void)tier;
#endif
    return 0;
}

GpuWriterWindow::GpuWriterWindow(size_t bytes)
    : entries_(bytes / sizeof(uint64_t)),
      pinned_(bytes ? streaming_alloc_pinned_uint64(entries_) : nullptr, &streaming_free_pinned_uint64)
{
    if (bytes && !pinned_) throw std::runtime_error("could not allocate the GPU writer transfer window");
}

namespace {
size_t standalone_writer_window(int k, StreamingTier tier)
{
    if (auto const bytes = GpuWriterWindow::bytes_for(k, tier)) return bytes;
    if (!sycl_backend::queue().get_device().get_info<sycl::info::device::host_unified_memory>()) return 0;
    // A one-shot result must outlive the sort buffers. Append each shared
    // tile directly to its final vector instead of staging a full pinned
    // copy too. Keep a bounded transfer window for unmapped allocations.
    auto const cap = match_phase_capacity(k);
    return std::min<size_t>(GpuFragmentSink::window_bytes, cap * sizeof(uint64_t));
}

uint64_t standalone_device_budget(GpuPipelineConfig const& cfg, DeviceMemInfo const& memory, StreamingTier tier)
{
    if (!memory.shared_bytes) return memory.free_bytes;
    auto const host = streaming_tier_host_bytes(cfg.k, cfg.strength, tier) + standalone_writer_window(cfg.k, tier);
    return memory.device_budget(UINT64_MAX, host);
}

GpuPipelineResult generate_pageable_once(GpuPipelineConfig const& cfg, GpuBufferPool* pool,
                                          StreamingPinnedScratch const& scratch, size_t bytes)
{
    GpuWriterWindow window(bytes);
    std::vector<uint64_t> output;
    window.reserve_slot(output, cfg.k);
    auto result = window.generate(cfg, pool, scratch, [&]() -> auto& { return output; });
    result.external_fragments_ptr = nullptr;
    result.external_fragments_count = 0;
    result.t3_fragments_storage = std::move(output);
    return result;
}
}

GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg)
{
    // Default: build a transient pool and run through it. Pays the full
    // per-call allocator overhead (~2.4 s for k=28) — batch callers should
    // construct a pool once and reuse it via the 3-arg overload.
    //
    // On insufficient device VRAM the pool ctor throws
    // InsufficientVramError; catch it specifically and fall back to
    // streaming so users on small-VRAM cards get a working plot with no
    // flags. Other CUDA errors propagate.
    try {
        uint64_t device_budget = 0;
        auto admitted = cfg;
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
        if (sycl_backend::queue().get_device().get_backend() == sycl::backend::metal) {
            auto const memory = query_device_memory();
            device_budget = standalone_device_budget(cfg, memory, StreamingTier::Plain);
            auto const base = GpuBufferPool::sizing(cfg.k, cfg.testnet, cfg.strength).device_bytes();
            if (!vram_fits(device_budget, base, vram_safety_margin()))
                throw InsufficientVramError("Metal pool and host output exceed available unified RAM");
            admitted.twophase_budget_bytes = std::min(cfg.twophase_budget_bytes,
                vram_scratch_budget(device_budget, base, vram_safety_margin()));
        }
#endif
        GpuBufferPool pool(cfg.k, cfg.strength, cfg.testnet, device_budget);
        if (auto const bytes = standalone_writer_window(cfg.k, StreamingTier::Plain))
            return generate_pageable_once(admitted, &pool, {}, bytes);
        GpuPipelineResult r = run_gpu_pipeline(admitted, pool, /*pinned_index=*/0);
        // Pool (and its pinned buffer) is about to be destroyed, so
        // materialise a self-contained copy before returning.
        if (r.external_fragments_ptr && r.external_fragments_count > 0) {
            r.t3_fragments_storage.assign(r.external_fragments_ptr,
                                          r.external_fragments_ptr + r.external_fragments_count);
        }
        r.external_fragments_ptr   = nullptr;
        r.external_fragments_count = 0;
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
// Exception safety: StreamingStats releases still-live owned device and
// pinned-host allocations on a mid-pipeline throw. Caller-provided pinned
// scratch and HostPinnedPool slots remain with their existing owners.
// =====================================================================
namespace { // anon: shared impl, not part of the public API.

// The sliced matchers accumulate their columns on the host. Partition them
// there when possible to avoid scattering across PCIe, which can also reset
// the Level Zero engine. Each GPU sort then transfers one contiguous bucket.
void partition_match_table(GpuPipelineConfig const& cfg, StreamingStats& stats, sycl::queue& q,
    uint32_t const* h_keys, uint32_t const* d_keys, uint64_t const* meta, uint32_t const* xbits,
    uint32_t* part_keys, uint64_t* part_meta, uint32_t* part_xbits, uint32_t* starts,
    uint64_t count, int shift, int bits, SpillBuffer* meta_spill, SpillBuffer* xbits_spill)
{
    // Each reader drains the matcher's deferred writes. Both streams share
    // the same two windows and keep their slots until the whole tile is read.
    auto meta_reader = meta_spill ? meta_spill->tile_reader() : SpillTileReader{};
    auto xbits_reader = xbits_spill ? xbits_spill->tile_reader() : SpillTileReader{};
    if (h_keys) {
        sycl_backend::finish_queue(q);
        check_gpu_output(stats.phase);
        uint32_t const buckets = uint32_t{1} << bits;
        uint64_t tile_rows = count;
        if (meta_spill) tile_rows = std::min(tile_rows, meta_spill->win_entries());
        if (xbits_spill) tile_rows = std::min(tile_rows, xbits_spill->win_entries());
        auto load_tile = [&](uint64_t offset, uint64_t rows) {
            auto source = [&]<typename T>(T const* host, SpillTileReader const& reader, int slot) -> T const* {
                if (!reader.ctx) return host ? host + offset : nullptr;
                reader.submit(reader.ctx, slot, offset * sizeof(T), rows * sizeof(T));
                reader.wait(reader.ctx, slot);
                return reinterpret_cast<T const*>(reader.win[slot]);
            };
            return std::pair{source(meta, meta_reader, 0), source(xbits, xbits_reader, 1)};
        };
        detail::partition_match_rows(cfg, {h_keys, size_t(count)}, part_keys, part_meta, part_xbits,
            {starts, buckets + 1}, shift, tile_rows, load_tile);
        return;
    }

    auto partition = [&](void* scratch, size_t& bytes) {
        if (part_xbits)
            launch_streaming_partition_u32_u64_u32(scratch, bytes, d_keys, meta, xbits,
                part_keys, part_meta, part_xbits, starts, count, shift, bits, 0, q,
                meta_spill ? &meta_reader : nullptr, xbits_spill ? &xbits_reader : nullptr);
        else
            launch_streaming_partition_u32_u64(scratch, bytes, d_keys, meta,
                part_keys, part_meta, starts, count, shift, bits,
                meta_spill ? meta_spill->tile_count_for(count) : 0, q, meta_spill ? &meta_reader : nullptr);
    };
    size_t bytes = 0;
    partition(nullptr, bytes);
    void* scratch = nullptr;
    if (bytes) s_malloc(stats, scratch, bytes, part_xbits ? "d_t2_partition_scratch" : "d_t1_partition_scratch");
    partition(scratch, bytes);
    s_free(stats, scratch);
}

// The section copies only need the coarse subset of the match index.
static std::vector<uint64_t> prepare_host_match_offsets(uint32_t const* keys, uint64_t count,
    uint32_t buckets, int target_bits, int fine_bits, void* device_storage, uint64_t* counter, sycl::queue& q)
{
    auto const fine = host_match_offsets(keys, count, buckets << fine_bits, target_bits - fine_bits);
    std::vector<uint64_t> coarse(buckets + 1);
    for (uint32_t bucket = 0; bucket <= buckets; ++bucket) coarse[bucket] = fine[uint64_t(bucket) << fine_bits];
    auto* device = static_cast<uint64_t*>(device_storage);
    PendingTransfers transfers{q, true};
    q.memcpy(device, coarse.data(), coarse.size() * sizeof(uint64_t));
    q.memcpy(device + coarse.size(), fine.data(), fine.size() * sizeof(uint64_t));
    q.memset(counter, 0, sizeof(uint64_t));
    transfers.finish();
    check_gpu_output("Tiny match index upload");
    return coarse;
}

void append_writer_tile(std::vector<uint64_t>& output, std::span<uint64_t const> tile)
{
    if (tile.size() > output.capacity() - output.size())
        throw std::runtime_error("GPU fragments exceed the admitted writer slot");
    output.insert(output.end(), tile.begin(), tile.end());
}

// Tile drains and the optional host merge must use the same slot. Acquire
// once even for an empty output, and never clear it between sorted runs.
struct PageableWriterSlot {
    std::function<std::vector<uint64_t>&()> const& acquire;
    std::vector<uint64_t>* slot = nullptr;

    std::vector<uint64_t>& get() {
        if (!slot) {
            slot = &acquire();
            slot->clear();
        }
        return *slot;
    }
};

GpuPipelineResult run_gpu_pipeline_streaming_impl(
    GpuPipelineConfig const& cfg,
    uint64_t* pinned_dst,                       // nullable
    size_t    pinned_capacity,                  // count, not bytes; ignored if pinned_dst null
    StreamingPinnedScratch const& scratch,      // any field nullptr → per-plot malloc_host fallback
    GpuFragmentSink const* sink = nullptr,
    PageableWriterSlot* pageable_output = nullptr,
    std::function<std::span<uint64_t>()> const& acquire_output = {});

} // namespace

void StreamingPinnedScratch::set_tier(StreamingTier tier)
{
    plain_mode = tier == StreamingTier::Plain;
    pinned_mode = tier == StreamingTier::Pinned;
    tiny_mode = tier == StreamingTier::Tiny || pinned_mode;
    bool const tiled = tier == StreamingTier::Minimal || tiny_mode;
    t2_tile_count = tiled ? 8 : 2;
    gather_tile_count = tiled ? 4 : 1;
}

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg)
{
    StreamingPinnedScratch scratch{};
    auto const mem = query_device_memory();
    auto const tier = first_fitting_streaming_tier([&](StreamingTier candidate) {
        return vram_fits(standalone_device_budget(cfg, mem, candidate),
                         streaming_plan(cfg.k, candidate, cfg.strength, mem.free_bytes).peak, vram_safety_margin());
    });
    if (mem.shared_bytes) {
        scratch.max_device_bytes = standalone_device_budget(cfg, mem, tier);
        if (!scratch.max_device_bytes) throw InsufficientHostMemoryError("Metal host staging exceeds available unified RAM");
    }
    scratch.set_tier(tier);
    scratch.packed_workspace = streaming_plan(cfg.k, tier, cfg.strength, mem.free_bytes).workspace;
    scratch.twophase_budget_bytes = scratch.packed_workspace ? 0 : cfg.twophase_budget_bytes;
    if (auto const bytes = standalone_writer_window(cfg.k, tier))
        return generate_pageable_once(cfg, nullptr, scratch, bytes);
    return run_gpu_pipeline_streaming_impl(cfg, /*pinned_dst=*/nullptr,
                                                /*pinned_capacity=*/0,
                                                scratch);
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
    return run_gpu_pipeline_streaming_impl(cfg, nullptr, 0, scratch, nullptr, nullptr, acquire_output);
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

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             GpuFragmentSink const& sink,
                                             StreamingPinnedScratch const& scratch)
{
    sink.validate(true);
    if (scratch.stop_after_t1_sort || scratch.stop_after_t2_sort)
        throw std::invalid_argument("GPU fragment sink requires complete T3 output");
    return run_gpu_pipeline_streaming_impl(cfg, nullptr, 0, scratch, &sink);
}

void GpuWriterWindow::reserve_slot(std::vector<uint64_t>& slot, int k)
{
    size_t const capacity = match_phase_capacity(k);
    if (slot.capacity() < capacity) {
        host_allocation_reserve_check(capacity * sizeof(uint64_t), "GPU writer slot", "pageable");
        slot.reserve(capacity);
    }
}

GpuPipelineResult GpuWriterWindow::generate_pooled(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                                   std::function<int()> const& acquire,
                                                   std::span<std::vector<uint64_t>> pageable_slots, Transfer& transfer)
{
    // The next Xs can use A while the independent copy queue drains B.
    transfer = {};
    auto result = run_gpu_pipeline_impl(cfg, pool, 0, nullptr, nullptr, {}, &pending_);
    pending_ = {};
    int const index = acquire();
    auto* destination = entries_ ? nullptr : pool.ensure_pinned(index);
    auto* slot = entries_ ? &pageable_slots[index] : nullptr;
    if (slot) {
        reserve_slot(*slot, cfg.k);
        slot->clear();
    }
    auto* source = static_cast<uint64_t const*>(pool.d_pair_b);
    auto& q = sycl_backend::queue();
    auto drain = [window = std::span{pinned_.get(), entries_}, destination, slot, source, count = result.t3_count,
                  &q, scope = capture_async_errors()](sycl_backend::QueuePtr copy) -> std::span<uint64_t const> {
        ScopedAsyncErrors bind(scope);
        auto& queue = copy ? *copy : q;
        {
            PendingTransfers const pending{queue};
            if (slot) {
                GpuFragmentSink sink{window, slot, [](void* context, std::span<uint64_t const> tile, uint64_t) {
                    append_writer_tile(*static_cast<std::vector<uint64_t>*>(context), tile);
                }};
                drain_fragment_sink(queue, source, count, false, sink);
            } else if (count) {
                queue.memcpy(destination, source, count * sizeof(uint64_t));
            }
            sycl_backend::finish_queue(queue);
        }
        // A transient queue can also report an error on destruction.
        copy.reset();
        check_gpu_output("final fragment transfer to the writer");
        if (slot && slot->size() != count) throw std::runtime_error("incomplete GPU writer output");
        return {slot ? slot->data() : destination, size_t(count)};
    };
    try {
        auto copy = sycl_backend::make_queue(q.get_context(), q.get_device(),
            sycl_backend::queue_error_handler(q.get_device()), sycl::property::queue::in_order{});
        pending_ = std::async(std::launch::async, drain, std::move(copy)).share();
        transfer = pending_;
    } catch (std::exception const& e) {
        // Queue or thread creation is optional. A running transfer's
        // errors are delivered by the future and never retried here.
        if (is_gpu_device_loss(e.what())) throw;
        auto const fragments = drain(nullptr);
        result.external_fragments_ptr = fragments.data();
        result.external_fragments_count = fragments.size();
    }
    return result;
}

GpuPipelineResult GpuWriterWindow::generate(GpuPipelineConfig const& cfg, GpuBufferPool* pool,
                                            StreamingPinnedScratch const& scratch,
                                            std::function<std::vector<uint64_t>&()> const& acquire)
{
    if (pending_.valid()) {
        pending_.wait();
        pending_ = {};
    }
    PageableWriterSlot writer{acquire};
    GpuFragmentSink sink{{pinned_.get(), entries_}, &writer,
        [](void* opaque, std::span<uint64_t const> tile, uint64_t) {
            append_writer_tile(static_cast<PageableWriterSlot*>(opaque)->get(), tile);
        }};
    auto result = pool ? run_gpu_pipeline(cfg, *pool, sink) :
        run_gpu_pipeline_streaming_impl(cfg, nullptr, 0, scratch, &sink, &writer);
    auto& slot = writer.get();
    if (slot.size() != result.t3_count)
        throw std::runtime_error("incomplete GPU writer output");
    result.external_fragments_ptr = slot.data();
    result.external_fragments_count = slot.size();
    return result;
}

namespace {

GpuPipelineResult run_gpu_pipeline_streaming_impl(
    GpuPipelineConfig const& cfg,
    uint64_t* pinned_dst,
    size_t    pinned_capacity,
    StreamingPinnedScratch const& supplied,
    GpuFragmentSink const* sink,
    PageableWriterSlot* pageable_output,
    std::function<std::span<uint64_t>()> const& acquire_output)
{
    // Borrowed views belong to this invocation only. The caller retains
    // ownership of the complete T3 allocation, including on failure.
    auto scratch = supplied;
    sycl::queue& q = sycl_backend::queue();
    // Grant the T2/T3 two-phase match its VRAM budget for this queue before
    // any match runs. The streaming tiers are, by definition, the ones with
    // no VRAM to spare, and the scratch is not part of any tier's peak
    // model — see SyclBackend.hpp.
    ActiveGpuOutput active(sycl_backend::backend_name(q.get_device().get_backend()));
    sycl_backend::set_twophase_budget(q, scratch.twophase_budget_bytes);
    if (cfg.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    validate_plot_parameters(cfg.k, cfg.strength);

    constexpr int num_section_bits = plot_format::section_bits;
    uint64_t const total_xs = 1ULL << cfg.k;
    uint64_t const cap = match_phase_capacity(cfg.k, num_section_bits);

    constexpr int kThreads = 256;
    auto blocks = [&](uint64_t n) {
        return unsigned((n + kThreads - 1) / kThreads);
    };

    StreamingStats stats;
    PendingTransfers const pending{q};
    stats.cap = pos2gpu::plot_runtime_options().max_vram;
    stats.verbose = pos2gpu::plot_runtime_options().gpu_trace;

    // Apply the same admission and allocation limit to standalone and split
    // callers as batch plotting. Existing optional scratch is already resident.
    auto const tier = scratch.plain_mode ? StreamingTier::Plain
                    : scratch.pinned_mode ? StreamingTier::Pinned
                    : scratch.tiny_mode ? StreamingTier::Tiny
                    : scratch.gather_tile_count > 1 ? StreamingTier::Minimal : StreamingTier::Compact;
    auto const packed = scratch.packed_workspace;
    if (packed && (cfg.k != 28 || scratch.spill.any() || scratch.t3_sort_full_cap ||
        scratch.stop_after_t1_sort || scratch.start_at_t2_match || scratch.stop_after_t2_sort || scratch.start_at_t3_match))
        throw std::logic_error("packed k28 matching requires an unsplit, in-memory member");
    size_t base = packed ? resident::device_bytes(tier, packed) : streaming_tier_peak_bytes(cfg.k, tier, cfg.strength);
    if (scratch.t3_sort_full_cap) base = std::max(base, streaming_peak_bytes(cfg.k, cfg.strength));
    auto const mem = observed_device_memory();
    auto const held = sycl_backend::twophase_bytes_held(q);
    auto const reusable = std::min<size_t>(held, mem.total_bytes - std::min(mem.free_bytes, mem.total_bytes));
    size_t available = mem.free_bytes + reusable;
    if (stats.cap) available = std::min(available, stats.cap);
    if (scratch.max_device_bytes) available = std::min<uint64_t>(available, scratch.max_device_bytes);
    size_t const buffer = vram_safety_margin();
    if (!vram_fits(available, base, buffer)) {
        auto const required = vram_peak_with_margin(base, buffer);
        std::string message = std::string("SYCL ") + streaming_tier_name(tier) + " tier for k=" +
            std::to_string(cfg.k) + " strength=" + std::to_string(cfg.strength) + " needs " + fmt_alloc_bytes(required) +
            " including the VRAM buffer of " + fmt_alloc_bytes(buffer) + ". The plotting budget is " +
            fmt_alloc_bytes(available) + ". The device reports " + fmt_alloc_bytes(mem.free_bytes) +
            " free of " + fmt_alloc_bytes(mem.total_bytes);
        if (reusable) message += ", with another " + fmt_alloc_bytes(reusable) + " reusable in its match workspace";
        StreamingAdmissionError error(message + ".");
        error.required_bytes = required;
        error.free_bytes = mem.free_bytes;
        error.total_bytes = mem.total_bytes;
        error.available_bytes = available;
        throw error;
    }
    sycl_backend::set_twophase_budget(q, std::min<uint64_t>(
        scratch.twophase_budget_bytes, vram_scratch_budget(available, base, buffer)));
    size_t const limit = base + buffer;
    stats.cap = stats.cap ? std::min(stats.cap, limit) : limit;

    auto const device = q.get_device();
    if (packed) {
        sycl_backend::set_twophase_budget(q, 0);
        PipelinePhases phases{q, cfg.profile || plot_runtime_options().phase_timing};
        auto* keys = scratch.h_keys_merged;
        auto* x = scratch.h_t2_xbits;
        // Standalone calls do not have a batch or group workspace.
        if (!scratch.plain_mode) {
            if (!scratch.h_meta)
                scratch.h_meta = s_malloc_host<uint64_t>(stats, cap * sizeof(uint64_t) - packed.metadata_bytes(), "h_meta", q);
            if (!resident::whole_table(tier) && !packed.device_keys() && !keys)
                keys = s_malloc_host<uint32_t>(stats, packed.host_key_words() * sizeof(uint32_t), "h_keys", q);
            if (!resident::whole_table(tier) && packed.host_xbits() && !x)
                x = s_malloc_host<uint32_t>(stats, resident::aux_words * sizeof(uint32_t), "h_xbits", q);
            if (scratch.tiny_mode && !scratch.h_t2_meta)
                scratch.h_t2_meta = s_malloc_host<uint64_t>(stats, cap * sizeof(uint64_t), "h_t2_meta", q);
            if (!host_accessible(q, scratch.h_meta) || (keys && !host_accessible(q, keys)) ||
                (x && !host_accessible(q, x)) || (scratch.tiny_mode && !host_accessible(q, scratch.h_t2_meta)))
                throw std::logic_error("packed k28 matching requires device-accessible host tables");
        }
        resident::Buffers buffers(tier, cfg.strength, packed, scratch.h_t2_meta,
            [&](auto*& ptr, size_t n, char const* name) { s_malloc(stats, ptr, n, name); });
        ResidentDevice gpu{cfg, q, phases, buffers.counter, buffers.index, buffers.index_size, resident_index_prefix(cfg.strength)};
        gpu.bounded_host = tier != StreamingTier::Plain && q.get_device().get_backend() == sycl::backend::level_zero;
        if (auto const bytes = packed.transfer_bytes()) {
            // A pageable writer cannot consume its window until matching
            // finishes. Other consumers can have a prior member in flight.
            auto* window = pageable_output && sink && sink->pinned_window.size_bytes() >= bytes
                ? sink->pinned_window.data()
                : s_malloc_host<uint64_t>(stats, bytes, "h_band_transfer", q);
            gpu.transfer = {window, &stats.sizes, buffers.device_run};
            if (stats.verbose)
                std::fprintf(stderr, "[resident] staging host bands through %zu bytes\n", bytes);
        }
        if (tier == StreamingTier::Minimal && !sink && !scratch.share_writer_slot && acquire_output)
            buffers.writer.acquire = &acquire_output;
        if (scratch.share_writer_slot) {
            pinned_dst = scratch.shared_output();
            pinned_capacity = cap;
            gpu.writer = {&acquire_output, pinned_dst};
        }
        // A failed stage must still join the previous page's transfer
        // before the scratch or host tables can be released.
        PendingTransfers transfers{q, scratch.tiny_mode || buffers.writer.acquire};
        auto const rows = buffers.run(gpu, tier, cfg.strength, scratch.h_meta, keys, x);
        validate_t1_count(rows.first, cfg.k, q);
        sycl_backend::finish_queue(q);
        check_gpu_output("k28 band sort");
        GpuPipelineResult result;
        result.t1_count = rows.first;
        result.t2_count = rows.second;
        result.t3_count = rows.third;
        auto const handoff = phases.begin("fragment handoff");
        if (!scratch.share_writer_slot && acquire_output) {
            auto const slot = buffers.writer.acquire ? buffers.writer.slot : acquire_output();
            if (slot.empty()) throw std::runtime_error("empty streaming output slot");
            pinned_dst = slot.data();
            pinned_capacity = slot.size();
        }
        if (sink && sink->consume_device && !scratch.tiny_mode) {
            sink->drain_device({buffers.output, cap}, rows.third,
                               {buffers.alternate ? buffers.alternate : reinterpret_cast<uint64_t*>(buffers.work),
                                buffers.alternate ? cap : buffers.work_size / 8});
        } else if (sink) {
            drain_fragment_sink(q, buffers.output, rows.third, scratch.tiny_mode, *sink);
        } else {
            if (pinned_dst && pinned_capacity < rows.third) throw std::runtime_error("streaming output slot too small");
            if (!pinned_dst) result.t3_fragments_storage.resize(rows.third);
            auto* dst = pinned_dst ? pinned_dst : result.t3_fragments_storage.data();
            if (scratch.tiny_mode) {
                if (dst != buffers.output) std::copy_n(buffers.output, rows.third, dst);
            } else if (!buffers.writer.acquire) {
                copy_pinned_fragments(q, dst, buffers.output, rows.third, cfg.k, tier);
            }
            if (pinned_dst) {
                result.external_fragments_ptr = pinned_dst;
                result.external_fragments_count = rows.third;
            }
        }
        sycl_backend::finish_queue(q);
        check_gpu_output("final fragment transfer to the writer");
        phases.end(handoff);
        phases.report();
        if (stats.verbose) std::fprintf(stderr, "[streaming] k=28 strength=%d  peak device VRAM = %.2f MB\n",
                                       cfg.strength, stats.peak / 1048576.0);
        return result;
    }
    auto t3p = make_t3_params(cfg.k, cfg.strength);
    auto const plan = gpu_match_plan(cfg.k, cfg.strength, cap, streaming_tier_name(tier));
    bool const direct_sort = plan.direct_sort;
    auto const match = optional_match_workspace(q, plan, 0);
    auto* const compact_keys = tier == StreamingTier::Compact ? match.staging : nullptr;
    // A bucket of T3 fragments can be transferred in bulk on discrete Level Zero.
    auto const fragment_capacity = plan.staging_words * sizeof(uint32_t) / sizeof(T3PairingGpu);
    auto* const staged_fragments = scratch.tiny_mode ? reinterpret_cast<T3PairingGpu*>(match.staging) : nullptr;
    auto* const d_targets = match.targets;
    if (d_targets) t3p.fine_bits = 0;
    bool const use_host_keys = scratch.tiny_mode && sycl_backend::supports_host_partition(device, cfg.k);
    // T2's metadata slot is free until T2 matching. At that point both
    // slots are live, then T1's slot is free for the T2 partition, T3
    // output and final merge. Spilled layouts keep a separate workspace.
    // A tiled group consumes the final runs in T1's table synchronously.
    // T2's retired table holds the partition or merge in that case.
    bool const writer = pageable_output || pinned_dst || acquire_output;
    if (scratch.reuse_tiny_metadata && (!use_host_keys || (!writer && !sink) || !scratch.h_meta ||
        !scratch.h_t2_meta || scratch.h_meta == scratch.h_t2_meta || scratch.spill.h_t3 || scratch.reuse_fragment_storage))
        throw std::logic_error("Tiny metadata reuse needs distinct resident tables and a writer or fragment sink");
    auto* const t3_storage = scratch.reuse_tiny_metadata ? scratch.h_meta : scratch.h_t3;
    bool const borrow_t3 = writer || scratch.reuse_tiny_metadata;
    auto* const tiny_workspace = use_host_keys && borrow_t3 && !scratch.spill.h_t3 ? t3_storage : nullptr;
    auto* const early_workspace = scratch.reuse_tiny_metadata ? scratch.h_t2_meta : tiny_workspace;
    // The T3 buffer is idle until the sorted X-bits and keys are on
    // the device. T2 writes its keys into the second half and X-bits
    // into the first. Earlier phases can borrow both halves.
    bool const shared_columns = tier == StreamingTier::Minimal && scratch.reuse_fragment_storage &&
        scratch.pool && scratch.h_t3 && !scratch.h_keys_merged && !scratch.h_t2_xbits;
    if (shared_columns) {
        scratch.h_t2_xbits = reinterpret_cast<uint32_t*>(scratch.h_t3);
        scratch.h_keys_merged = scratch.h_t2_xbits + cap;
    }
    auto pooled_keys = [&](unsigned table) {
        if (tier == StreamingTier::Minimal && scratch.h_t3 && !scratch.spill.h_t3)
            return reinterpret_cast<uint32_t*>(scratch.h_t3) + (table - 1) * cap;
        // Compact only needs the merged T1 keys until their device
        // upload. T2 can stage its input here until the next upload.
        if (tier == StreamingTier::Compact && table == 2 && scratch.h_keys_merged)
            return scratch.h_keys_merged;
        return scratch.pool->acquire_as<uint32_t>(table == 1 ? "h_t1_mi" : "h_t2_mi", cap, q);
    };
    // Like native CUDA, use sixteen contiguous k28 runs when the keys
    // are already on the host. This keeps each scatter's active cache
    // lines hot and amortizes GPU launches. Device partitions also hold
    // a full key column, so keep their smaller per-bucket allocation.
    auto partition_bits = [&](uint32_t const* host_keys) {
        return host_keys && cfg.k == 28 ? 4 : std::clamp(cfg.k - 18, 4, 8);
    };
    // A staged caller can put T2 metadata and xbits in the consumer's
    // device memory. Check each live column after spill routing. The GPU
    // partition can read those device pointers; a CPU scatter cannot.
    auto can_partition_on_host = [&](void const* meta, void const* xbits = nullptr) {
        return use_host_keys && (!meta || host_accessible(q, meta)) && (!xbits || host_accessible(q, xbits));
    };
    if ((scratch.tiny_mode || scratch.gather_tile_count > 1) && !scratch.t3_sort_full_cap &&
        device.get_backend() == sycl::backend::level_zero &&
        !device.get_info<sycl::info::device::host_unified_memory>() &&
        base <= device.get_info<sycl::info::device::max_mem_alloc_size>()) {
        stats.workspace_bytes = base;
        stats.workspace = sycl_backend::try_allocation(q, sycl::usm::alloc::device, [&] { return sycl::malloc_device<unsigned char>(base, q); });
        if (!stats.workspace) {
            InsufficientVramError error("could not allocate streaming device workspace of " + fmt_alloc_bytes(base));
            error.required_bytes = base;
            error.free_bytes = available;
            throw error;
        }
    }

    // Large host-table transfers on Navi 22 can fault in the Linux SDMA
    // engine. Grouped and staged callers use the same USM tables even when
    // they supply their own output slot or fragment consumer.
    bool const compute_table_copy = (cfg.k == 26 || cfg.k == 28) && needs_compute_copy(device);
    bool const overlap_tiles = cfg.k == 28 && device.get_backend() == sycl::backend::cuda;
    auto copy_table = [&]<typename T>(T* to, T const* from, size_t count) {
        return copy_registered_table(q, to, from, count, compute_table_copy);
    };

    // Minimal has room for three full 32-bit columns. Attach the
    // original row during sorting instead of parking two sorted runs
    // on the host. A skewed high digit falls back with keys unchanged.
    bool const indexed = tier == StreamingTier::Minimal && cfg.k == 28 &&
                         supports_indexed_match_sort(device);
    auto sort_indexed = [&](uint32_t* keys, uint64_t* rows, uint64_t count) {
        size_t bytes = 0;
        launch_sort_pairs_u32_u32(nullptr, bytes, nullptr, nullptr, nullptr, nullptr, count, 0, cfg.k, q);
        void* temp = nullptr;
        s_malloc(stats, temp, bytes, "d_indexed_sort");
        bool const ok = try_sort_indexed_k28_sycl(temp, bytes, keys, rows, count, q);
        s_free(stats, temp);
        return ok;
    };
    auto park_match_keys = [&](uint32_t*& keys, uint32_t*& indices, uint32_t*& parked, uint64_t count) {
        if (!indexed || !count || !host_accessible(q, scratch.h_keys_merged)) return false;
        uint64_t* rows = nullptr;
        s_malloc(stats, rows, count * sizeof(uint64_t), "d_indexed_rows");
        bool const ok = sort_indexed(keys, rows, count);
        if (ok) {
            // Keep the indices in the original key allocation for the gather.
            // Reload sorted keys after the peak when the next match needs them.
            indices = std::exchange(keys, nullptr);
            parked = scratch.h_keys_merged;
            q.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> i) {
                auto const row = rows[i[0]];
                indices[i[0]] = static_cast<uint32_t>(row >> 32);
                parked[i[0]] = static_cast<uint32_t>(row);
            }).wait_and_throw();
        }
        s_free(stats, rows);
        return ok;
    };
    // Keep three full 32-bit columns on the device. The remaining
    // k28 Minimal workspace holds at most 325 MiB of staged rows.
    bool const narrow = tier == StreamingTier::Minimal && cfg.k == 28;
    auto gather_to_host = [&](uint64_t* host, uint64_t const* metadata, uint32_t const* indices,
                              uint64_t count, int tiles) {
        if (indexed && host_accessible(q, host)) {
            launch_gather_u64(metadata, indices, host, count, q);
            return;
        }
        if (narrow) tiles = std::max(tiles, 8);
        auto const width = (count + tiles - 1) / tiles;
        uint64_t* tile = nullptr;
        s_malloc(stats, tile, width * sizeof(uint64_t), "d_meta_sorted_tile");
        for (uint64_t off = 0; off < count; off += width) {
            auto const n = std::min(width, count - off);
            launch_gather_u64(metadata, indices + off, tile, n, q);
            copy_table(host + off, tile, n).wait();
        }
        s_free(stats, tile);
    };

    PipelinePhases phases{q, cfg.profile || pos2gpu::plot_runtime_options().phase_timing};

    // --- pipeline-wide tiny allocations ---
    // d_counter: per-phase uint64 count output (reused).
    // The match kernels each need their own temp-storage buffer sized via
    // their size query; we allocate it per-phase rather than globally so
    // that the peak VRAM is the phase's alone.
    stats.phase = "init";
    uint64_t* d_counter = nullptr;
    s_malloc(stats, d_counter, sizeof(uint64_t), "d_counter");

    // Phase 2 (pipeline-parallel) function-scope state. Originally
    // declared inside the Xs / T1 / T2 phase blocks; lifted here so
    // the start_at_t3_match entry can populate them and goto past the
    // first half. The first-half phase code below assigns to these as
    // it runs; the second-half (T3 match → end) code reads them.
    bool t1_match_sliced = !scratch.plain_mode && scratch.gather_tile_count > 1;
    bool h_meta_owned    = (!scratch.plain_mode && scratch.h_meta == nullptr);
    bool h_keys_owned    = (!scratch.plain_mode && scratch.h_keys_merged == nullptr);
    bool h_xbits_owned   = false;
    // h_t2_meta_owned tracks ownership of the (possibly distinct) T2
    // meta buffer. In tiny mode this is decoupled from h_meta_owned to
    // prevent the T1-input / T2-output buffer-reuse race; see
    // feedback_h_meta_buffer_reuse_bug memo.
    bool h_t2_meta_owned = false;

    uint64_t t1_count = 0;
    uint64_t t2_count = 0;

    uint64_t* h_t2_meta        = nullptr;
    uint32_t* h_t2_xbits       = nullptr;
    uint32_t* h_t2_keys_merged = nullptr;

    // Phase 2.2 split: lifted from inside the first-half scope so
    // start_at_t2_match can populate them and skip the Xs / T1 phases,
    // and stop_after_t1_sort can hand them back to the caller.
    uint64_t* h_t1_meta        = nullptr;
    uint32_t* h_t1_keys_merged = nullptr;
    // Host-RAM disk-offload: the shared background I/O engine (created
    // lazily on the first spilled table) plus one SpillBuffer per spilled
    // table. While a table's SpillBuffer is set its host pointer stays
    // null and every access routes through the SpillBuffer. Declared here
    // (function scope) so the engine outlives every SpillBuffer and the
    // h_t3 spill survives from T3 match into T3 sort. See SpillEngine.
    //
    // PER PLOT, and it should stay that way. Hoisting these to batch lifetime
    // — reuse the staging windows and the temp files across a slice instead of
    // building them per plot — looks like an obvious win and is not one.
    // MEASURED at k=28 Tiny (tmp/spill_setup_cost.cpp, since deleted):
    //
    //   4x (mkstemp + unlink + fallocate a cap-sized table + close)   2.5 ms
    //   64 MiB of staging, allocated and faulted in                  20.3 ms
    //   TOTAL per plot                                              ~22.5 ms
    //
    // That is 0.045% of a ~50 s plot, or 2.25 s across a 100-plot batch. The
    // fallocate figure also says the filesystem is not struggling to place
    // these files, which was the other half of the argument for reuse.
    //
    // What it would cost is not 0.045%. SpillCoverage is per SpillBuffer, so
    // today a fresh buffer per plot CANNOT carry stale coverage; reuse makes
    // an explicit per-plot reset load-bearing. Miss it once and a range plot N
    // never wrote reads back as plot N-1's bytes at that offset — real-looking
    // entries rather than the sparse hole's zeros, so the resulting plot is
    // full-size and wrong instead of short and wrong. That is strictly harder
    // to notice than the failure this guard was built for, bought for 45
    // milliseconds. Don't.
    //
    // DECLARATION ORDER IS LOAD-BEARING for the four lines below. These are
    // locals, so they are destroyed in reverse: each SpillBuffer first (its
    // destructor drains, which dereferences the engine), then the engine (its
    // destructor joins the I/O threads and frees the windows through the ops),
    // then the ops object itself. Reorder them and the drain or the window
    // free touches a dead object. Nothing in the type system holds this;
    // spill_engine_test pins it instead.
    SyclSpillHostOps             spill_ops{stats, q};
    std::unique_ptr<SpillEngine> spill_engine;
    std::chrono::steady_clock::time_point alternate_slot_request{};
    std::unique_ptr<SpillBuffer> t1_meta_spill;   // h_t1_meta (~2 GiB, tiny)
    std::unique_ptr<SpillBuffer> t3_spill;        // h_t3 (~2 GiB, compact/minimal/tiny)
    std::unique_ptr<SpillBuffer> t2_xbits_spill;  // h_t2_xbits (~1 GiB, compact/minimal/tiny)
    std::unique_ptr<SpillBuffer> t2_meta_spill;   // h_t2_meta (~2 GiB, tiny)
    // Lazily create the one shared engine the first time any table spills.
    auto ensure_spill_engine = [&]() -> SpillEngine& {
        if (!spill_engine)
            spill_engine = std::make_unique<SpillEngine>(spill_ops, scratch.quiet);
        return *spill_engine;
    };

    // Streaming columns shared across stage handoffs.
    uint32_t* h_keys            = nullptr;
    uint32_t* h_vals            = nullptr;
    uint32_t* d_t1_keys_merged  = nullptr;
    uint64_t* d_t1_meta_sorted  = nullptr;

    uint32_t* d_t2_keys_merged  = nullptr;
    uint64_t* d_t2_meta_sorted  = nullptr;
    uint32_t* d_t2_xbits_sorted = nullptr;
    uint64_t* d_t2_meta         = nullptr;
    uint32_t* d_t2_mi           = nullptr;
    uint32_t* d_t2_xbits        = nullptr;
    void*     d_sort_scratch    = nullptr;

    // Tiny and Pinned keep the sorted Xs and their section boundaries on
    // the host for T1's section and bucket transfers.
    XsCandidateGpu*       h_xs_pinned          = nullptr;
    std::vector<uint64_t> h_xs_section_starts;

    if (scratch.start_at_t3_match) {
        // Minimal and tiny modes both work for the second-half handoff:
        // - Tiny: T3 match reads all per-section streams (meta+xbits+
        //   mi) from host pinned. No device-side T2 buffers needed.
        // - Minimal: T3 match reads meta from host pinned slices but
        //   xbits + mi from full-cap device buffers. We rehydrate
        //   those from the caller-provided host buffers below.
        // Plain / compact don't support the split — they consume T2
        // outputs from device buffers that the first half doesn't
        // surface to host.
        if (scratch.gather_tile_count <= 1) {
            throw std::runtime_error(
                "start_at_t3_match requires minimal or tiny tier "
                "(gather_tile_count > 1); plain/compact don't surface "
                "T2 sorted outputs to host pinned.");
        }
        // Caller must provide the T2 boundary buffers. Prefer the
        // dedicated h_t2_meta field; fall back to h_meta for callers
        // that pre-date the buffer-reuse fix.
        uint64_t* const t2_meta_in = scratch.h_t2_meta
            ? scratch.h_t2_meta
            : scratch.h_meta;
        if (!t2_meta_in || !scratch.h_t2_xbits || !scratch.h_keys_merged) {
            throw std::runtime_error(
                "start_at_t3_match requires h_t2_meta (or h_meta), "
                "h_t2_xbits, and h_keys_merged populated by the caller");
        }
        t1_count         = scratch.t1_count_in;
        t2_count         = scratch.t2_count_in;
        h_t2_meta        = t2_meta_in;
        h_t2_xbits       = scratch.h_t2_xbits;
        h_t2_keys_merged = scratch.h_keys_merged;
        h_meta_owned     = false;
        h_t2_meta_owned  = false;
        h_xbits_owned    = false;
        h_keys_owned     = false;

        // Minimal mode: T3 match reads d_t2_xbits_sorted on device
        // for its full-cap random-access reads (it only slices the
        // meta side). Allocate and rehydrate from h_t2_xbits before
        // jumping to T3 match. d_t2_keys_merged is rehydrated by the
        // existing T3 match prep-stage code at line ~2360.
        if (!scratch.tiny_mode) {
            s_malloc(stats, d_t2_xbits_sorted, cap * sizeof(uint32_t),
                     "d_t2_xbits_sorted(start_at_t3)");
            copy_table(d_t2_xbits_sorted, h_t2_xbits, t2_count).wait();
        }
        goto t3_match_entry;
    }

    // Phase 2.2 split BEFORE T2 match: when start_at_t2_match is set,
    // skip the Xs / T1 work and feed T2 match from the caller's
    // h_meta + h_keys_merged. Variables that cross the Xs+T1 / T2 match
    // boundary (h_t1_meta, h_t1_keys_merged, d_t1_meta_sorted,
    // d_t1_keys_merged, h_keys,
    // h_vals) are lifted to function top so the if-skip below can
    // bypass their declarations without breaking T2 match references.
    if (scratch.start_at_t2_match) {
        if (scratch.start_at_t3_match) {
            throw std::runtime_error(
                "start_at_t2_match and start_at_t3_match are mutually exclusive");
        }
        if (scratch.gather_tile_count <= 1) {
            throw std::runtime_error(
                "start_at_t2_match requires minimal or tiny tier "
                "(gather_tile_count > 1); plain/compact path doesn't surface "
                "T1 sorted outputs to host pinned in a state the caller can "
                "hand off.");
        }
        if (!scratch.h_meta || !scratch.h_keys_merged) {
            throw std::runtime_error(
                "start_at_t2_match requires h_meta and h_keys_merged "
                "populated by the caller with sorted T1 outputs");
        }
        t1_count         = scratch.t1_count_in;
        h_t1_meta        = scratch.h_meta;
        h_t1_keys_merged = scratch.h_keys_merged;
        h_meta_owned     = false;
        h_keys_owned     = false;

        // Minimal mode: T2 match consumes d_t1_meta_sorted and
        // d_t1_keys_merged on device (full-cap), populated by T1 sort
        // in the normal flow. Skipping Xs+T1 means we must rehydrate
        // them here from the caller-provided host pinned buffers.
        // Tiny mode reads h_t1_meta + h_t1_keys_merged directly per
        // section inside T2 match and doesn't need the device buffers.
        if (!scratch.tiny_mode) {
            s_malloc(stats, d_t1_meta_sorted, cap * sizeof(uint64_t),
                     "d_t1_meta_sorted(start_at_t2)");
            copy_table(d_t1_meta_sorted, scratch.h_meta, t1_count).wait();
            s_malloc(stats, d_t1_keys_merged, cap * sizeof(uint32_t),
                     "d_t1_keys_merged(start_at_t2)");
            copy_table(d_t1_keys_merged, scratch.h_keys_merged, t1_count).wait();
        }
    }

    // Open a scope for the entire first-half (Xs+T1+T2) phase code so
    // the start_at_t3_match goto above can legally bypass any inner
    // declarations — only function-top state is in scope at the label.
    {
    // Phase 2.2 split: skip Xs / T1 / T1 sort when start_at_t2_match
    // is set. Closing brace lands just before T2 match phase, where
    // stop_after_t1_sort also exits if requested.
    if (!scratch.start_at_t2_match) {
    // ---------- Phase Xs (stage 4e: inlined gen+sort+pack) ----------
    // launch_construct_xs lumps keys_a/keys_b/vals_a/vals_b into a single
    // d_xs_temp blob (~4 GB at k=28). keys_a+vals_a are dead after the
    // CUB sort but can't be freed because they're interior slices of a
    // single allocation. Inline the three sub-kernels so we can:
    //   1. alloc cub_scratch + keys_a + vals_a
    //   2. gen fills keys_a, vals_a
    //   3. alloc keys_b + vals_b
    //   4. CUB sort keys_a/vals_a -> keys_b/vals_b; keys_a/vals_a now dead
    //   5. free cub_scratch + keys_a + vals_a       <- 2078 MB freed
    //   6. alloc d_xs
    //   7. pack keys_b/vals_b -> d_xs
    //   8. free keys_b + vals_b
    // Phase peak at k=28 drops from d_xs (2048) + d_xs_temp (4128) =
    // 6176 MB to max(sort 4126 MB, pack 4096 MB) = 4126 MB.
    stats.phase = "Xs";

    AesHashKeys const xs_keys = make_keys(cfg.plot_id.data());
    uint32_t    const xs_xor_const = cfg.testnet ? 0xA3B1C4D7u : 0u;

    XsCandidateGpu* d_xs = nullptr;
    uint32_t* d_xs_keys_b = nullptr;
    uint32_t* d_xs_vals_b = nullptr;

    bool const xs_sliced = !scratch.plain_mode && scratch.gather_tile_count > 1;

    uint32_t* d_t1_mi = nullptr;
    if (indexed) {
        // The packed row is already an XsCandidateGpu on these devices.
        // Reuse the sort input for the complete T1 key column. The
        // initial identity values can use the as-yet unwritten output.
        static_assert(sizeof(XsCandidateGpu) == sizeof(uint64_t));
        int p_xs = phases.begin("Xs gen+sort");
        s_malloc(stats, d_t1_mi, cap * sizeof(uint32_t), "d_t1_mi");
        s_malloc(stats, d_xs, total_xs * sizeof(XsCandidateGpu), "d_xs");
        launch_xs_gen(xs_keys, d_t1_mi, reinterpret_cast<uint32_t*>(d_xs),
                      total_xs, cfg.k, xs_xor_const, q);
        if (!sort_indexed(d_t1_mi, reinterpret_cast<uint64_t*>(d_xs), total_xs)) {
            s_free(stats, d_t1_mi);
            s_free(stats, d_xs);
        }
        phases.end(p_xs);
    }
    if (!xs_sliced) {
        // Compact / plain — full-cap gen+sort+pack (4128 MB sort peak).
        size_t xs_cub_bytes = 0;
        launch_sort_pairs_u32_u32(
            nullptr, xs_cub_bytes,
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            total_xs, /*begin_bit=*/0, /*end_bit=*/cfg.k, q);

        void*     d_xs_cub_scratch = nullptr;
        uint32_t* d_xs_keys_a      = nullptr;
        uint32_t* d_xs_vals_a      = nullptr;
        s_malloc(stats, d_xs_cub_scratch, xs_cub_bytes,                     "d_xs_cub");
        s_malloc(stats, d_xs_keys_a,      total_xs * sizeof(uint32_t),      "d_xs_keys_a");
        s_malloc(stats, d_xs_vals_a,      total_xs * sizeof(uint32_t),      "d_xs_vals_a");

        if (pos2gpu::plot_runtime_options().gpu_trace) {
            // Sentinel-fill keys_a / vals_a head/mid/tail with 0xCD.
            uint64_t const off_mid  = total_xs / 2;
            uint64_t const off_tail = (total_xs >= 16ULL) ? total_xs - 16ULL : 0ULL;
            q.memset(d_xs_keys_a,            0xCD, 64).wait();
            q.memset(d_xs_keys_a + off_mid,  0xCD, 64).wait();
            q.memset(d_xs_keys_a + off_tail, 0xCD, 64).wait();
            q.memset(d_xs_vals_a,            0xCD, 64).wait();
            q.memset(d_xs_vals_a + off_mid,  0xCD, 64).wait();
            q.memset(d_xs_vals_a + off_tail, 0xCD, 64).wait();

            // Trivial-kernel sanity: writes 0xDEADBEEF to keys_a[0..16]
            // with no LDS / no captured struct / no AES. If this
            // produces 0xCDCDCDCD post-launch, AdaptiveCpp's HIP
            // submission path is producing no-op stubs for ANY kernel
            // — the problem is below our level. If it produces
            // 0xDEADBEEF, simple kernels work and the issue is
            // specific to the cooperative-LDS / AES kernel pattern.
            {
                uint32_t* p = d_xs_keys_a;
                q.parallel_for(
                    sycl::nd_range<1>{256, 256},
                    [=](sycl::nd_item<1> it) {
                        size_t idx = it.get_global_id(0);
                        if (idx < 16) p[idx] = 0xDEADBEEFu;
                    }).wait();
                uint32_t check[16] = {};
                q.memcpy(check, d_xs_keys_a, 16 * sizeof(uint32_t)).wait();
                bool const ok = (check[0] == 0xDEADBEEFu);
                std::fprintf(stderr,
                    "[t1-debug] trivial kernel test: %s  (keys_a[0]=0x%08x)\n",
                    ok ? "PASS — simple kernels can write"
                       : "FAIL — kernel writes are not landing",
                    check[0]);
                // Restore sentinel since the trivial kernel overwrote
                // the head region.
                q.memset(d_xs_keys_a, 0xCD, 64).wait();
            }

            // Dump d_aes_tables[0..16]. Standard AES T0[0] = 0xC66363A5.
            // If we see 0xBE / 0xCD here, the T-table USM buffer was
            // never populated by aes_tables_device's q.memcpy — kernels
            // would then read garbage and produce nothing useful.
            {
                uint32_t* d_tables = sycl_backend::aes_tables_device(q);
                uint32_t aes_check[16] = {};
                q.memcpy(aes_check, d_tables, 16 * sizeof(uint32_t)).wait();
                std::fprintf(stderr,
                    "[t1-debug] d_aes_tables[0..16] (T0[a] = (2S[a],S[a],S[a],3S[a]) packed LE; T0[0] = 0xa56363c6):\n");
                for (int i = 0; i < 16; ++i) {
                    std::fprintf(stderr, "  [%2d] 0x%08x\n", i, aes_check[i]);
                }
            }
        }

        int p_xs = phases.begin("Xs gen+sort");
        launch_xs_gen(xs_keys, d_xs_keys_a, d_xs_vals_a, total_xs,
                      cfg.k, xs_xor_const, q);

        if (pos2gpu::plot_runtime_options().gpu_trace) {
            uint64_t const sn = (total_xs < 16ULL) ? total_xs : 16ULL;
            uint64_t const off_mid  = total_xs / 2;
            uint64_t const off_tail = (total_xs >= 16ULL) ? total_xs - 16ULL : 0ULL;
            uint32_t ka_h[16] = {}, va_h[16] = {};
            uint32_t ka_m[16] = {}, va_m[16] = {};
            uint32_t ka_t[16] = {}, va_t[16] = {};
            q.memcpy(ka_h, d_xs_keys_a,            sn * sizeof(uint32_t)).wait();
            q.memcpy(va_h, d_xs_vals_a,            sn * sizeof(uint32_t)).wait();
            q.memcpy(ka_m, d_xs_keys_a + off_mid,  sn * sizeof(uint32_t)).wait();
            q.memcpy(va_m, d_xs_vals_a + off_mid,  sn * sizeof(uint32_t)).wait();
            q.memcpy(ka_t, d_xs_keys_a + off_tail, sn * sizeof(uint32_t)).wait();
            q.memcpy(va_t, d_xs_vals_a + off_tail, sn * sizeof(uint32_t)).wait();
            std::fprintf(stderr,
                "[t1-debug] post-xs_gen   total_xs=%llu (head idx=0, mid idx=%llu, tail idx=%llu):\n",
                (unsigned long long)total_xs,
                (unsigned long long)off_mid, (unsigned long long)off_tail);
            for (uint64_t i = 0; i < sn; ++i) {
                std::fprintf(stderr,
                    "  H[%2llu] ka=0x%08x va=0x%08x  M[%2llu] ka=0x%08x va=0x%08x  T[%2llu] ka=0x%08x va=0x%08x\n",
                    (unsigned long long)i,            ka_h[i], va_h[i],
                    (unsigned long long)(off_mid + i),  ka_m[i], va_m[i],
                    (unsigned long long)(off_tail + i), ka_t[i], va_t[i]);
            }
        }

        s_malloc(stats, d_xs_keys_b, total_xs * sizeof(uint32_t), "d_xs_keys_b");
        s_malloc(stats, d_xs_vals_b, total_xs * sizeof(uint32_t), "d_xs_vals_b");

        launch_sort_pairs_u32_u32(
            d_xs_cub_scratch, xs_cub_bytes,
            d_xs_keys_a, d_xs_keys_b,
            d_xs_vals_a, d_xs_vals_b,
            total_xs, /*begin_bit=*/0, /*end_bit=*/cfg.k, q);
        phases.end(p_xs);

        s_free(stats, d_xs_cub_scratch);
        s_free(stats, d_xs_keys_a);
        s_free(stats, d_xs_vals_a);

        s_malloc(stats, d_xs, total_xs * sizeof(XsCandidateGpu), "d_xs");

        if (pos2gpu::plot_runtime_options().gpu_trace) {
            uint64_t const sn = (total_xs < 16ULL) ? total_xs : 16ULL;
            uint64_t const off_mid  = total_xs / 2;
            uint64_t const off_tail = (total_xs >= 16ULL) ? total_xs - 16ULL : 0ULL;
            uint32_t kb_h[16] = {}, vb_h[16] = {};
            uint32_t kb_m[16] = {}, vb_m[16] = {};
            uint32_t kb_t[16] = {}, vb_t[16] = {};
            q.memcpy(kb_h, d_xs_keys_b,            sn * sizeof(uint32_t)).wait();
            q.memcpy(vb_h, d_xs_vals_b,            sn * sizeof(uint32_t)).wait();
            q.memcpy(kb_m, d_xs_keys_b + off_mid,  sn * sizeof(uint32_t)).wait();
            q.memcpy(vb_m, d_xs_vals_b + off_mid,  sn * sizeof(uint32_t)).wait();
            q.memcpy(kb_t, d_xs_keys_b + off_tail, sn * sizeof(uint32_t)).wait();
            q.memcpy(vb_t, d_xs_vals_b + off_tail, sn * sizeof(uint32_t)).wait();
            std::fprintf(stderr,
                "[t1-debug] post-xs_sort  total_xs=%llu (head idx=0, mid idx=%llu, tail idx=%llu):\n",
                (unsigned long long)total_xs,
                (unsigned long long)off_mid, (unsigned long long)off_tail);
            for (uint64_t i = 0; i < sn; ++i) {
                std::fprintf(stderr,
                    "  H[%2llu] kb=0x%08x vb=0x%08x  M[%2llu] kb=0x%08x vb=0x%08x  T[%2llu] kb=0x%08x vb=0x%08x\n",
                    (unsigned long long)i,            kb_h[i], vb_h[i],
                    (unsigned long long)(off_mid + i),  kb_m[i], vb_m[i],
                    (unsigned long long)(off_tail + i), kb_t[i], vb_t[i]);
            }
        }

        int p_xs_pack = phases.begin("Xs pack");
        launch_xs_pack(d_xs_keys_b, d_xs_vals_b, d_xs, total_xs, q);
        phases.end(p_xs_pack);

        s_free(stats, d_xs_keys_b);
        s_free(stats, d_xs_vals_b);
    } else if (!d_xs) {
        // Sort two tiles for Minimal, four for Tiny/Pinned. Merge and pack
        // on the CPU: the GPU merge's per-element binary search makes random
        // PCIe reads from these host-resident runs.
        constexpr int kXsTinyTiles = 4;
        constexpr int kXsMinTiles  = 2;
        int const kXsTiles = scratch.tiny_mode ? kXsTinyTiles : kXsMinTiles;

        std::array<uint64_t, kXsTinyTiles + 1> xs_tile_offsets;
        uint64_t const xs_tile_max =
            (total_xs + uint64_t(kXsTiles) - 1) / uint64_t(kXsTiles);
        xs_tile_offsets[0] = 0;
        for (int t = 0; t < kXsTinyTiles; ++t) {
            xs_tile_offsets[t + 1] =
                std::min(xs_tile_offsets[t] + xs_tile_max, total_xs);
        }
        size_t xs_cub_tile_bytes = 0;
        launch_sort_pairs_u32_u32(
            nullptr, xs_cub_tile_bytes,
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            xs_tile_max, /*begin_bit=*/0, /*end_bit=*/cfg.k, q);

        void*     d_xs_cub_scratch  = nullptr;
        uint32_t* d_xs_keys_a_tile  = nullptr;
        uint32_t* d_xs_vals_a_tile  = nullptr;
        uint32_t* d_xs_keys_b_tile  = nullptr;
        uint32_t* d_xs_vals_b_tile  = nullptr;
        s_malloc(stats, d_xs_keys_a_tile, xs_tile_max * sizeof(uint32_t), "d_xs_keys_a_tile");
        s_malloc(stats, d_xs_vals_a_tile, xs_tile_max * sizeof(uint32_t), "d_xs_vals_a_tile");
        s_malloc(stats, d_xs_keys_b_tile, xs_tile_max * sizeof(uint32_t), "d_xs_keys_b_tile");
        s_malloc(stats, d_xs_vals_b_tile, xs_tile_max * sizeof(uint32_t), "d_xs_vals_b_tile");
        s_malloc(stats, d_xs_cub_scratch, xs_cub_tile_bytes,              "d_xs_cub");

        // Xs finishes before either MI stream is produced. Borrow the
        // existing slots so batch plotting retains no additional pinned RAM.
        uint32_t* h_xs_keys = scratch.pool
            ? pooled_keys(1)
            : s_malloc_host<uint32_t>(stats, total_xs * sizeof(uint32_t), "h_xs_keys", q);
        uint32_t* h_xs_vals = scratch.pool
            ? pooled_keys(2)
            : s_malloc_host<uint32_t>(stats, total_xs * sizeof(uint32_t), "h_xs_vals", q);

        int p_xs = phases.begin("Xs gen+sort");
        auto run_tile = [&](uint64_t pos_begin, uint64_t pos_end, uint64_t out_offset) {
            uint64_t tile_n = pos_end - pos_begin;
            if (tile_n == 0) return;
            launch_xs_gen_range(
                xs_keys, d_xs_keys_a_tile, d_xs_vals_a_tile,
                pos_begin, pos_end, cfg.k, xs_xor_const, q);
            launch_sort_pairs_u32_u32(
                d_xs_cub_scratch, xs_cub_tile_bytes,
                d_xs_keys_a_tile, d_xs_keys_b_tile,
                d_xs_vals_a_tile, d_xs_vals_b_tile,
                tile_n, /*begin_bit=*/0, /*end_bit=*/cfg.k, q);
            copy_table(h_xs_keys + out_offset, d_xs_keys_b_tile, tile_n).wait();
            copy_table(h_xs_vals + out_offset, d_xs_vals_b_tile, tile_n).wait();
        };
        for (int t = 0; t < kXsTiles; ++t) {
            run_tile(xs_tile_offsets[t], xs_tile_offsets[t + 1],
                     xs_tile_offsets[t]);
        }
        phases.end(p_xs);

        s_free(stats, d_xs_cub_scratch);
        s_free(stats, d_xs_vals_b_tile);
        s_free(stats, d_xs_keys_b_tile);
        s_free(stats, d_xs_vals_a_tile);
        s_free(stats, d_xs_keys_a_tile);

        // Minimal finishes the H2D before T1 writes its metadata. Tiny
        // needs storage separate from h_meta throughout T1 matching.
        static_assert(sizeof(XsCandidateGpu) == sizeof(uint64_t));
        auto* const xs_storage = scratch.tiny_mode ? early_workspace : scratch.h_meta;
        bool const h_xs_owned = !xs_storage;
        XsCandidateGpu* h_xs = h_xs_owned
            ? s_malloc_host<XsCandidateGpu>(stats, total_xs * sizeof(XsCandidateGpu), "h_xs", q)
            : reinterpret_cast<XsCandidateGpu*>(xs_storage);

        // Tiny also consumes the section offsets during tiled T1 match.
        h_xs_section_starts.resize((1u << num_section_bits) + 1);
        int p_xs_pack = phases.begin("Xs pack");
        detail::merge_xs_tiles(cfg, xs_tile_offsets, h_xs_keys, h_xs_vals, h_xs, h_xs_section_starts);
        phases.end(p_xs_pack);

        if (!scratch.pool) {
            s_free_host(stats, h_xs_keys, q);
            s_free_host(stats, h_xs_vals, q);
        }

        // Minimal consumes the full device array; Tiny/Pinned stage sections.
        if (scratch.tiny_mode) {
            h_xs_pinned = h_xs;
        } else {
            s_malloc(stats, d_xs, total_xs * sizeof(XsCandidateGpu), "d_xs");
            copy_table(d_xs, h_xs, total_xs).wait();
            if (h_xs_owned) s_free_host(stats, h_xs, q);
        }
    }

    // Xs uses the other metadata table. Let the writer finish before
    // T1 reuses its slot, then retain ownership through publication.
    if (scratch.share_writer_slot) {
        if (!scratch.reuse_tiny_metadata || !acquire_output)
            throw std::logic_error("shared output needs both metadata tables and a slot provider");
        auto const slot = acquire_output();
        if (slot.data() != scratch.h_meta || slot.size() < cap)
            throw std::logic_error("shared output must occupy the T1 metadata table");
        pinned_dst = slot.data();
        pinned_capacity = slot.size();
    } else if (use_host_keys && (acquire_output || pageable_output)) {
        alternate_slot_request = std::chrono::steady_clock::now();
    }

    // ---------- Phase T1 match ----------
    // A sliced match parks metadata after each section. Keep its keys
    // on the GPU if the initial sort supplied a full-capacity buffer.

    stats.phase = "T1 match";
    auto t1p = make_t1_params(cfg.k, cfg.strength);
    if (d_targets) t1p.fine_bits = 0;
    size_t t1_temp_bytes = 0;
    launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                          nullptr, nullptr, d_counter, cap,
                          nullptr, &t1_temp_bytes, q);

    uint64_t* d_t1_meta = nullptr;
    void*     d_t1_match_temp = nullptr;

    // h_t1_meta is now declared at function top (Phase 2.2 split prep)
    // so start_at_t2_match can populate it before this code runs.
    // h_t1_mi is owned by the plot or the caller's persistent pool.
    bool      h_t1_mi_owned = false;
    uint32_t* h_t1_mi = nullptr;

    // t1_count: declared at function top.

    if (!t1_match_sliced) {
        // Single-shot path (compact / plain): d_t1_meta + d_t1_mi
        // allocated full-cap on device.
        s_malloc(stats, d_t1_meta,        cap * sizeof(uint64_t), "d_t1_meta");
        s_malloc(stats, d_t1_mi,          cap * sizeof(uint32_t), "d_t1_mi");
        s_malloc(stats, d_t1_match_temp,  t1_temp_bytes,          "d_t1_match_temp");

        if (pos2gpu::plot_runtime_options().gpu_trace) {
            uint64_t const sample_n = (total_xs < 16ULL) ? total_xs : 16ULL;
            XsCandidateGpu sample[16] = {};
            q.memcpy(sample, d_xs, sample_n * sizeof(XsCandidateGpu)).wait();
            std::fprintf(stderr,
                "[t1-debug] plain pre-launch  k=%d total_xs=%llu cap=%llu  d_xs[0..%llu]:\n",
                cfg.k, (unsigned long long)total_xs,
                (unsigned long long)cap, (unsigned long long)sample_n);
            for (uint64_t i = 0; i < sample_n; ++i) {
                std::fprintf(stderr,
                    "  [%2llu] match_info=0x%08x x=0x%08x\n",
                    (unsigned long long)i, sample[i].match_info, sample[i].x);
            }
        }

        int p_t1 = phases.begin("T1 match");
        q.memset(d_counter, 0, sizeof(uint64_t)).wait();
        launch_t1_match(cfg.plot_id.data(), t1p, d_xs, total_xs,
                              d_t1_meta, d_t1_mi, d_counter, cap,
                              d_t1_match_temp, &t1_temp_bytes, q, d_targets);
        phases.end(p_t1);

        t1_count = read_match_count(q, d_counter, "T1 match count");
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        if (pos2gpu::plot_runtime_options().gpu_trace) {
            std::fprintf(stderr,
                "[t1-debug] plain post-launch t1_count=%llu\n",
                (unsigned long long)t1_count);
        }
        validate_t1_count(t1_count, cfg.k, q);

        s_free(stats, d_t1_match_temp);
        s_free(stats, d_xs);
    } else {
        // Sliced path (minimal): N=num_sections passes with cap/N
        // staging buffers. Output accumulates on host pinned, then
        // d_t1_mi + h_t1_meta receive their final populations after
        // d_xs is freed.
        uint32_t const t1_num_sections   = 1u << t1p.num_section_bits;
        uint32_t const t1_num_match_keys = 1u << t1p.num_match_key_bits;
        uint32_t const t1_num_buckets    = t1_num_sections * t1_num_match_keys;
        // When the Xs sort leaves a whole key column on the device,
        // stage half a section of metadata at a time. Keep the same
        // 25% headroom for uneven bucket populations.
        uint32_t const t1_parts = narrow && d_t1_mi ? 2 : 1;
        uint32_t const t1_passes = t1_num_sections * t1_parts;
        uint64_t const t1_section_cap =
            ((cap + t1_passes - 1) / t1_passes) * 5ULL / 4ULL;
        // Phase 1.6a — Tiny per-(section_l, match_key_r) sub-pass cap:
        // staging only needs to hold one bucket's match output, not the
        // full section's. Same 25% safety. Drops staging from ~247 MB
        // (165 d_t1_meta_stage + 82 d_t1_mi_stage) to ~62 MB at k=26.
        uint64_t const t1_bucket_pair_cap =
            ((cap + t1_num_buckets - 1) / t1_num_buckets) * 5ULL / 4ULL;
        uint64_t const t1_stage_cap =
            scratch.tiny_mode ? t1_bucket_pair_cap : t1_section_cap;

        s_malloc(stats, d_t1_match_temp, t1_temp_bytes, "d_t1_match_temp");

        // Tiny/Pinned prepare the sorted subspan for each right bucket.
        if (!scratch.tiny_mode) {
            // Compute bucket + fine-bucket offsets once; passes share them.
            // Also zeros d_counter.
            launch_t1_match_prepare(cfg.plot_id.data(), t1p, d_xs, total_xs,
                                    d_counter, d_t1_match_temp, &t1_temp_bytes, q);
        }

        // Host pinned full-cap accumulators for meta + mi.
        //
        // Host-RAM disk-offload: when the budget policy selected h_t1_meta
        // for spill (scratch.spill.h_t1_meta) and we own the buffer in tiny
        // mode, redirect h_t1_meta (~2 GiB at k=28) to a TempFile on
        // disk, streamed through the shared 64 MiB SpillEngine instead of a
        // full pinned alloc. h_t1_meta stays null; the SpillBuffer services
        // every access. Default takes the exact original pinned path below.
        if (h_meta_owned && scratch.tiny_mode) {
            bool const want_spill = scratch.spill.h_t1_meta;
            if (want_spill) {
                t1_meta_spill = std::make_unique<SpillBuffer>(
                    ensure_spill_engine(), sizeof(uint64_t), cap);
                h_t1_meta = nullptr;
                static std::atomic<bool> said{false};
                if (spill_announce(scratch.quiet, said))
                    std::fprintf(stderr,
                        "[spill] h_t1_meta -> disk %s (shared staging %llu MiB in %d windows, "
                        "overlap=%s, cap %.2f GiB spilled)\n",
                        t1_meta_spill->file.path().c_str(),
                        (unsigned long long)(SpillEngine::kNumWindows *
                            SpillEngine::kStageBytes / 1048576),
                        SpillEngine::kNumWindows,
                        spill_engine->overlap ? "on" : "off",
                        cap * sizeof(uint64_t) / 1073741824.0);
            }
        }
        if (!t1_meta_spill) {
            h_t1_meta = h_meta_owned
                ? s_malloc_host<uint64_t>(stats, cap * sizeof(uint64_t), "h_t1_meta", q)
                : scratch.h_meta;
            if (!h_t1_meta) throw std::runtime_error("sycl::malloc_host(h_t1_meta) failed");
        }
        if (!d_t1_mi) {
            h_t1_mi_owned = !scratch.pool;
            h_t1_mi = scratch.pool
                ? pooled_keys(1)
                : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_t1_mi", q);
        }

        // Per-pass staging device buffers (cap/N).
        uint64_t* d_t1_meta_stage = nullptr;
        uint32_t* d_t1_mi_stage   = nullptr;
        s_malloc(stats, d_t1_meta_stage, t1_stage_cap * sizeof(uint64_t), "d_t1_meta_stage");
        if (!d_t1_mi) s_malloc(stats, d_t1_mi_stage, t1_stage_cap * sizeof(uint32_t), "d_t1_mi_stage");

        if (pos2gpu::plot_runtime_options().gpu_trace) {
            uint64_t const sample_n = (total_xs < 16ULL) ? total_xs : 16ULL;
            XsCandidateGpu sample[16] = {};
            if (scratch.tiny_mode) std::copy_n(h_xs_pinned, sample_n, sample);
            else q.memcpy(sample, d_xs, sample_n * sizeof(XsCandidateGpu)).wait();
            std::fprintf(stderr,
                "[t1-debug] sliced pre-launch k=%d total_xs=%llu cap=%llu  xs[0..%llu]:\n",
                cfg.k, (unsigned long long)total_xs,
                (unsigned long long)cap, (unsigned long long)sample_n);
            for (uint64_t i = 0; i < sample_n; ++i) {
                std::fprintf(stderr,
                    "  [%2llu] match_info=0x%08x x=0x%08x\n",
                    (unsigned long long)i, sample[i].match_info, sample[i].x);
            }
        }

        // The tile holds a full L section and one bucket from its matching
        // R section. Find the right bucket boundaries in the sorted host Xs.
        std::vector<std::vector<uint64_t>> section_bucket_starts;
        XsCandidateGpu* d_xs_tile = nullptr;
        uint64_t        max_pair  = 0;
        if (scratch.tiny_mode) {
            int const t1_bucket_shift = t1p.num_match_target_bits;
            section_bucket_starts.assign(
                t1_num_sections, std::vector<uint64_t>(t1_num_match_keys + 1));
            for (uint32_t s = 0; s < t1_num_sections; ++s) {
                uint64_t const s_off  = h_xs_section_starts[s];
                uint64_t const s_size = h_xs_section_starts[s + 1] - s_off;
                section_bucket_starts[s][0] = 0;
                section_bucket_starts[s][t1_num_match_keys] = s_size;
                for (uint32_t b = 1; b < t1_num_match_keys; ++b) {
                    uint32_t const target_bucket = s * t1_num_match_keys + b;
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
            for (uint32_t s = 0; s < t1_num_sections; ++s) {
                uint64_t const sl_size =
                    h_xs_section_starts[s + 1] - h_xs_section_starts[s];
                uint32_t const sr = matching_section_r(s, t1p.num_section_bits);
                uint64_t r_max_bucket = 0;
                for (uint32_t b = 0; b < t1_num_match_keys; ++b) {
                    uint64_t const b_size =
                        section_bucket_starts[sr][b + 1] -
                        section_bucket_starts[sr][b];
                    if (b_size > r_max_bucket) r_max_bucket = b_size;
                }
                uint64_t const sub_pair = sl_size + r_max_bucket;
                if (sub_pair > max_pair) max_pair = sub_pair;
            }
            s_malloc(stats, d_xs_tile,
                     max_pair * sizeof(XsCandidateGpu), "d_xs_tile_pinned");
        }

        int p_t1 = phases.begin("T1 match");
        uint64_t host_offset = 0;
        // --gpu-trace on: one line per tiny sub-section pass with
        // both the INPUT slice (l_n / r_buck_n, computed on the host by
        // binary search over h_xs_pinned) and the OUTPUT pair count. A
        // corrupt tiny+spill plot loses exactly 1/16 of T1, i.e. one pass
        // of the sixteen; diffing this trace against a good run says which
        // pass, and — decisively — whether that pass was FED wrong (bad
        // slice bounds) or fed right and MATCHED wrong.
        bool const t1_pass_trace = pos2gpu::plot_runtime_options().gpu_trace;
        for (uint32_t pass = 0; pass < t1_passes; ++pass) {
            uint32_t const section_l = pass / t1_parts;
            if (scratch.tiny_mode) {
                uint32_t const section_r = matching_section_r(section_l, t1p.num_section_bits);
                uint64_t const l_off = h_xs_section_starts[section_l];
                uint64_t const l_n   = h_xs_section_starts[section_l + 1] - l_off;
                uint64_t const r_sec_off = h_xs_section_starts[section_r];
                if (!l_n || r_sec_off == h_xs_section_starts[section_r + 1]) continue;

                // Keep L at the edge selected by section order. Each R bucket
                // abuts L, so prepare sees the same contiguous, sorted rows.
                bool const l_first = section_l < section_r;
                auto* const d_xs_l = l_first ? d_xs_tile : d_xs_tile + (max_pair - l_n);
                copy_table(d_xs_l, h_xs_pinned + l_off, l_n).wait();

                for (uint32_t mk = 0; mk < t1_num_match_keys; ++mk) {
                    uint64_t const r_buck_off_in_sec =
                        section_bucket_starts[section_r][mk];
                    uint64_t const r_buck_n =
                        section_bucket_starts[section_r][mk + 1] -
                        r_buck_off_in_sec;
                    if (!r_buck_n) continue;
                    uint64_t const r_buck_abs_off = r_sec_off + r_buck_off_in_sec;
                    uint64_t const total_for_pass = l_n + r_buck_n;
                    uint32_t const bucket_begin =
                        section_l * t1_num_match_keys + mk;
                    uint32_t const bucket_end   = bucket_begin + 1;

                    auto* const d_xs_r = l_first ? d_xs_l + l_n : d_xs_l - r_buck_n;
                    auto* const d_xs_pair = l_first ? d_xs_l : d_xs_r;
                    copy_table(d_xs_r, h_xs_pinned + r_buck_abs_off, r_buck_n).wait();

                    launch_t1_match_prepare(
                        cfg.plot_id.data(), t1p, d_xs_pair, total_for_pass,
                        d_counter, d_t1_match_temp, &t1_temp_bytes, q);

                    launch_t1_match_range(
                        cfg.plot_id.data(), t1p, d_xs_pair, total_for_pass,
                        d_t1_meta_stage, d_t1_mi_stage, d_counter, t1_stage_cap,
                        d_t1_match_temp, bucket_begin, bucket_end, q, d_targets);

                    uint64_t const pass_count = read_match_count(q, d_counter, "T1 match count");
                    if (pass_count > t1_stage_cap) {
                        throw std::runtime_error(
                            "T1 match (sub-section) section_l=" +
                            std::to_string(section_l) +
                            " mk=" + std::to_string(mk) +
                            " produced " + std::to_string(pass_count) +
                            " pairs, staging holds " + std::to_string(t1_stage_cap) +
                            ". Increase t1_bucket_pair_cap safety factor.");
                    }
                    // Check the accumulation target BEFORE the copy: the
                    // per-pass caps sum to ~1.25×cap, so a skewed
                    // distribution can pass every per-pass check yet
                    // overrun the cap-sized host buffers — the post-loop
                    // "T1 overflow" throw would arrive after the heap
                    // corruption.
                    if (host_offset + pass_count > cap) {
                        throw std::runtime_error("T1 overflow (sliced accumulation)");
                    }
                    if (t1_pass_trace) {
                        std::fprintf(stderr,
                            "[t1-pass] s_l=%u mk=%u  l_off=%llu l_n=%llu  "
                            "r_off=%llu r_n=%llu  total=%llu  -> count=%llu "
                            "host_off=%llu\n",
                            section_l, mk,
                            (unsigned long long)l_off, (unsigned long long)l_n,
                            (unsigned long long)r_buck_abs_off,
                            (unsigned long long)r_buck_n,
                            (unsigned long long)total_for_pass,
                            (unsigned long long)pass_count,
                            (unsigned long long)host_offset);
                    }
                    // A pass fed a non-empty L section AND a non-empty R
                    // bucket cannot legitimately match nothing: the smallest
                    // k this tier supports puts thousands of entries on each
                    // side, so the expected yield is thousands and P(exactly
                    // zero) is not a number that occurs. A zero here means
                    // the pass was fed a tile that does not contain its R
                    // bucket — the failure that silently drops 1/16 of T1 and
                    // produces a ~78%-sized plot that still passes every
                    // structural check. Refuse to write that plot.
                    if (pass_count == 0) {
                        throw std::runtime_error(
                            "T1 match (tiny sub-section) section_l=" +
                            std::to_string(section_l) + " mk=" + std::to_string(mk) +
                            " matched ZERO pairs from l_n=" + std::to_string(l_n) +
                            " r_n=" + std::to_string(r_buck_n) + " (tile of " +
                            std::to_string(total_for_pass) + "). Both inputs are "
                            "non-empty, so this is not a real result — the "
                            "staged tile did not contain R bucket " +
                            std::to_string(section_r * t1_num_match_keys + mk) +
                            ". Continuing would drop 1/16 of T1 and write a "
                            "short, silently wrong plot.");
                    }
                    if (t1_meta_spill) {
                        t1_meta_spill->write_from_device(
                            d_t1_meta_stage, host_offset, pass_count);
                    } else {
                        copy_table(h_t1_meta + host_offset, d_t1_meta_stage, pass_count).wait();
                    }
                    copy_table(h_t1_mi   + host_offset, d_t1_mi_stage, pass_count).wait();
                    host_offset += pass_count;
                    q.memset(d_counter, 0, sizeof(uint64_t)).wait();
                }
            } else {
                uint32_t const bucket_begin = pass * (t1_num_match_keys / t1_parts);
                uint32_t const bucket_end   = bucket_begin + t1_num_match_keys / t1_parts;

                launch_t1_match_range(
                    cfg.plot_id.data(), t1p, d_xs, total_xs,
                    d_t1_meta_stage, d_t1_mi ? d_t1_mi + host_offset : d_t1_mi_stage,
                    d_counter, std::min(t1_stage_cap, cap - host_offset),
                    d_t1_match_temp, bucket_begin, bucket_end, q, d_targets);

                uint64_t const pass_count = read_match_count(q, d_counter, "T1 match count");
                if (pass_count > t1_stage_cap) {
                    throw std::runtime_error(
                        "T1 match (sliced) section_l=" + std::to_string(section_l) +
                        " produced " + std::to_string(pass_count) +
                        " pairs, staging holds " + std::to_string(t1_stage_cap) +
                        ". Increase t1_section_cap safety factor.");
                }
                // Same pre-copy bounds check as the tiny branch above:
                // per-section caps sum past cap, so guard before writing
                // into the cap-sized host buffers.
                if (host_offset + pass_count > cap) {
                    throw std::runtime_error("T1 overflow (sliced accumulation)");
                }
                copy_table(h_t1_meta + host_offset, d_t1_meta_stage, pass_count).wait();
                if (!d_t1_mi) copy_table(h_t1_mi + host_offset, d_t1_mi_stage, pass_count).wait();
                host_offset += pass_count;
                q.memset(d_counter, 0, sizeof(uint64_t)).wait();
            }
        }
        phases.end(p_t1);

        if (scratch.tiny_mode && d_xs_tile) {
            s_free(stats, d_xs_tile);
        }
        if (scratch.tiny_mode && h_xs_pinned) {
            if (!early_workspace) s_free_host(stats, h_xs_pinned, q);
            h_xs_pinned = nullptr;
        }

        t1_count = host_offset;
        if (t1_count > cap) throw std::runtime_error("T1 overflow");
        if (pos2gpu::plot_runtime_options().gpu_trace) {
            std::fprintf(stderr,
                "[t1-debug] sliced post-launch t1_count=%llu (sum across %u sections)\n",
                (unsigned long long)t1_count, t1_num_sections);
        }
        validate_t1_count(t1_count, cfg.k, q);

        s_free(stats, d_t1_meta_stage);
        s_free(stats, d_t1_mi_stage);
        s_free(stats, d_t1_match_temp);

        // Minimal held the full Xs array on the device until T1 finished.
        if (d_xs) {
            s_free(stats, d_xs);
        }

        if (!d_t1_mi && !can_partition_on_host(h_t1_meta)) {
            s_malloc(stats, d_t1_mi, cap * sizeof(uint32_t), "d_t1_mi");
            copy_table(d_t1_mi, h_t1_mi, t1_count).wait();
            if (h_t1_mi_owned) s_free_host(stats, h_t1_mi, q);
            h_t1_mi = nullptr;
        }
        // d_t1_meta stays nullptr — h_t1_meta has the data; the
        // existing T1-sort park block will see d_t1_meta == nullptr
        // and skip the d_t1_meta → h_t1_meta memcpy.
    }

    // Plain can hold both T1 tables. Compact has room for five columns
    // and can borrow the sixth from the match grant. The exact index is
    // idle until T2, so use it as radix scratch. Decide before parking any
    // inputs, and keep the original tier floor even for an unusually full T1.
    size_t direct_t1_bytes = 0;
    if (direct_sort && (scratch.plain_mode || match.staging))
        launch_sort_pairs_u32_u64(nullptr, direct_t1_bytes, nullptr, nullptr, nullptr, nullptr,
                                  t1_count, 0, cfg.k, q);
    bool const direct_t1 = direct_t1_bytes && (scratch.plain_mode ||
        (direct_t1_bytes <= plan.staged_bytes - plan.staging_words * sizeof(uint32_t) &&
         vram_fits(base, stats.live, t1_count * sizeof(uint64_t))));
    if (!scratch.plain_mode && !t1_match_sliced && !direct_t1) {
        h_t1_meta = h_meta_owned
            ? s_malloc_host<uint64_t>(stats, cap * sizeof(uint64_t), "h_t1_meta", q)
            : scratch.h_meta;
        if (!h_t1_meta) throw std::runtime_error("sycl::malloc_host(h_t1_meta) failed");
        copy_table(h_t1_meta, d_t1_meta, t1_count).wait();
        s_free(stats, d_t1_meta);
        d_t1_meta = nullptr;
    }

    // ---------- Phase T1 sort ----------
    stats.phase = "T1 sort";
    int p_t1_sort = phases.begin("T1 sort");

    if (direct_t1) {
        // Keep the sorted keys owned by the streaming allocator on both
        // paths. Compact copies the input locally instead of a round trip
        // to host memory for both keys and metadata.
        auto* keys = d_t1_mi;
        if (scratch.plain_mode) {
            s_malloc(stats, d_t1_keys_merged, cap * sizeof(uint32_t), "d_t1_keys_merged");
            s_malloc(stats, d_sort_scratch, direct_t1_bytes, "d_sort_scratch(t1)");
        } else {
            keys = match.staging;
            q.memcpy(keys, d_t1_mi, t1_count * sizeof(uint32_t)).wait();
            d_t1_keys_merged = std::exchange(d_t1_mi, nullptr);
        }
        s_malloc(stats, d_t1_meta_sorted, t1_count * sizeof(uint64_t), "d_t1_meta_sorted");
        launch_sort_pairs_u32_u64(scratch.plain_mode ? d_sort_scratch : d_targets, direct_t1_bytes,
                                  keys, d_t1_keys_merged, d_t1_meta, d_t1_meta_sorted,
                                  t1_count, 0, cfg.k, q);
        s_free(stats, d_sort_scratch);
        s_free(stats, d_t1_mi);
        s_free(stats, d_t1_meta);
        phases.end(p_t1_sort);
        goto t1_sort_done;
    }

    // ------------------------------------------------------------
    // Tiny and Pinned partition the host metadata into buckets and sort
    // each bucket on the GPU. T2 match reads the sorted keys and metadata
    // from the host or spill storage one section at a time.
    if (scratch.tiny_mode) {
        int  const num_top_bits   = partition_bits(h_t1_mi);
        int  const top_bit_offset = cfg.k - num_top_bits;
        size_t const num_buckets  = size_t{1} << num_top_bits;

        // Allocate h_t1_keys_merged using the same pool/scratch/
        // malloc_host pattern the merge phase uses below (so the
        // ownership flag h_keys_owned remains accurate). Streaming
        // partition writes its bucketed key output directly into
        // this buffer, and the per-bucket sort overwrites it with
        // sorted output — no extra copy.
        if (h_keys_owned) {
            h_t1_keys_merged = scratch.pool
                ? scratch.pool->acquire_as<uint32_t>("h_keys_merged", cap, q)
                : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t),
                                          "h_t1_keys_merged(pinned)", q);
            if (!h_t1_keys_merged) throw std::runtime_error(
                "sycl::malloc_host(h_t1_keys_merged, pinned mode) failed");
        } else {
            h_t1_keys_merged = scratch.h_keys_merged;
        }

        // Temp host arenas for partition output vals and bucket starts.
        uint64_t* h_part_vals = early_workspace ? early_workspace : s_malloc_host<uint64_t>(
            stats, cap * sizeof(uint64_t), "h_part_vals(pinned)", q);
        uint32_t* h_bucket_starts = s_malloc_host<uint32_t>(
            stats, (num_buckets + 1) * sizeof(uint32_t),
            "h_bucket_starts(pinned)", q);

        partition_match_table(cfg, stats, q, h_t1_mi, d_t1_mi, h_t1_meta, nullptr,
            h_t1_keys_merged, h_part_vals, nullptr, h_bucket_starts,
            t1_count, top_bit_offset, num_top_bits, t1_meta_spill.get(), nullptr);
        if (h_t1_mi_owned) s_free_host(stats, h_t1_mi, q);
        s_free(stats, d_t1_mi);

        // Find max bucket size for per-bucket device buffer sizing.
        uint32_t max_bucket = 0;
        for (size_t b = 0; b < num_buckets; ++b) {
            uint32_t const bsz = h_bucket_starts[b + 1] - h_bucket_starts[b];
            if (bsz > max_bucket) max_bucket = bsz;
        }

        // Per-bucket device scratch, sized at max bucket. Reused
        // across all buckets — the per-bucket sort is sequential.
        uint32_t* d_bk_in  = nullptr;
        uint32_t* d_bk_out = nullptr;
        uint64_t* d_bv_in  = nullptr;
        uint64_t* d_bv_out = nullptr;
        s_malloc(stats, d_bk_in,  max_bucket * sizeof(uint32_t), "d_t1_bk_in");
        s_malloc(stats, d_bk_out, max_bucket * sizeof(uint32_t), "d_t1_bk_out");
        s_malloc(stats, d_bv_in,  max_bucket * sizeof(uint64_t), "d_t1_bv_in");
        s_malloc(stats, d_bv_out, max_bucket * sizeof(uint64_t), "d_t1_bv_out");

        // Query sort scratch at the max bucket size.
        size_t bucket_sort_bytes = 0;
        launch_sort_pairs_u32_u64(
            nullptr, bucket_sort_bytes,
            d_bk_in, d_bk_out, d_bv_in, d_bv_out,
            max_bucket, 0, top_bit_offset, q);
        void* d_bucket_sort_scratch = nullptr;
        if (bucket_sort_bytes) {
            s_malloc(stats, d_bucket_sort_scratch,
                     bucket_sort_bytes, "d_t1_bucket_sort_scratch");
        }

        PendingTransfers const transfers{q, overlap_tiles && !t1_meta_spill};
        for (size_t b = 0; b < num_buckets; ++b) {
            uint32_t const bstart = h_bucket_starts[b];
            uint32_t const bsz    = h_bucket_starts[b + 1] - bstart;
            if (bsz == 0) continue;

            // Both copies feed launch_sort_pairs_u32_u64 below; on an
            // out-of-order queue waiting only the second lets the sort
            // race the first. See StreamingPartitionSycl.cpp:374.
            auto e_bk = copy_table(d_bk_in, h_t1_keys_merged + bstart, bsz);
            auto e_bv = copy_table(d_bv_in, h_part_vals + bstart, bsz);
            if (transfers.overlap) transfers.finish();
            else { e_bk.wait(); e_bv.wait(); }

            size_t bsb = bucket_sort_bytes;
            launch_sort_pairs_u32_u64(
                d_bucket_sort_scratch, bsb,
                d_bk_in, d_bk_out, d_bv_in, d_bv_out,
                bsz, 0, top_bit_offset, q);

            // Reuse the same host range now that its upload has completed.
            auto keys = copy_table(h_t1_keys_merged + bstart, d_bk_out, bsz);
            if (t1_meta_spill) {
                t1_meta_spill->write_from_device(d_bv_out, bstart, bsz);
            } else {
                auto meta = copy_table(h_t1_meta + bstart, d_bv_out, bsz);
                if (!transfers.overlap) meta.wait();
            }
            if (!transfers.overlap) keys.wait();
        }
        transfers.finish();

        if (d_bucket_sort_scratch) s_free(stats, d_bucket_sort_scratch);
        s_free(stats, d_bk_in);
        s_free(stats, d_bk_out);
        s_free(stats, d_bv_in);
        s_free(stats, d_bv_out);
        if (!early_workspace) s_free_host(stats, h_part_vals, q);
        s_free_host(stats, h_bucket_starts, q);

        phases.end(p_t1_sort);
        // h_t1_keys_merged and h_t1_meta are both sorted on host-pinned.
        // d_t1_keys_merged stays nullptr (parked on host) — same shape
        // tiny mode reaches after the 2-way merge + D2H park.
        goto t1_sort_done;
    }

    {  // The host-partitioned path above jumps past these device sort buffers.
    if (scratch.tiny_mode)
        throw std::runtime_error(
            "internal: tiny/pinned reached the non-tiny T1 sort path");

    uint32_t* d_t1_merged_vals = nullptr;
    if (!t1_match_sliced) {
        sort_streaming_match_indices(stats, q, d_t1_mi, d_t1_keys_merged, d_t1_merged_vals,
                                     t1_count, cfg.k, base);
    } else if (!park_match_keys(d_t1_mi, d_t1_merged_vals, h_t1_keys_merged, t1_count)) {
        uint64_t const t1_tile_n0 = t1_count / 2;
        uint64_t const t1_tile_n1 = t1_count - t1_tile_n0;
        uint64_t const t1_tile_max = t1_tile_n1;
        size_t t1_sort_bytes = 0;
        launch_sort_pairs_u32_u32(nullptr, t1_sort_bytes, nullptr, nullptr, nullptr, nullptr,
                                  t1_tile_max, 0, cfg.k, q);
        // Sliced — per-tile cap/2 output buffers, D2H to USM-host.
        uint32_t* d_keys_out_tile = nullptr;
        uint32_t* d_vals_in_tile  = nullptr;
        uint32_t* d_vals_out_tile = nullptr;
        s_malloc(stats, d_keys_out_tile, t1_tile_max * sizeof(uint32_t), "d_t1_keys_out_tile");
        s_malloc(stats, d_vals_in_tile,  t1_tile_max * sizeof(uint32_t), "d_t1_vals_in_tile");
        s_malloc(stats, d_vals_out_tile, t1_tile_max * sizeof(uint32_t), "d_t1_vals_out_tile");
        s_malloc(stats, d_sort_scratch,  t1_sort_bytes,                  "d_sort_scratch(t1)");

        // The MI input has been hydrated to device; its pinned slots are idle.
        h_keys = scratch.pool
            ? pooled_keys(1)
            : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_keys(t1)", q);
        h_vals = scratch.pool
            ? pooled_keys(2)
            : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_vals(t1)", q);

        auto run_tile = [&](uint64_t tile_off, uint64_t tile_n) {
            if (tile_n == 0) return;
            uint32_t const off32 = static_cast<uint32_t>(tile_off);
            uint32_t* d_vals_in_tile_local = d_vals_in_tile;
            q.parallel_for(
                sycl::range<1>{ static_cast<size_t>(tile_n) },
                [=](sycl::id<1> i) {
                    d_vals_in_tile_local[i] = off32 + uint32_t(i);
                }).wait();
            launch_sort_pairs_u32_u32(
                d_sort_scratch, t1_sort_bytes,
                d_t1_mi + tile_off, d_keys_out_tile,
                d_vals_in_tile,    d_vals_out_tile,
                tile_n, /*begin_bit=*/0, /*end_bit=*/cfg.k, q);
            copy_table(h_keys + tile_off, d_keys_out_tile, tile_n).wait();
            copy_table(h_vals + tile_off, d_vals_out_tile, tile_n).wait();
        };
        run_tile(0,            t1_tile_n0);
        run_tile(t1_tile_n0,   t1_tile_n1);

        s_free(stats, d_sort_scratch);
        s_free(stats, d_vals_out_tile);
        s_free(stats, d_vals_in_tile);
        s_free(stats, d_keys_out_tile);
        s_free(stats, d_t1_mi);
        s_malloc(stats, d_t1_merged_vals, cap * sizeof(uint32_t), "d_t1_merged_vals");
        s_malloc(stats, d_t1_keys_merged, cap * sizeof(uint32_t), "d_t1_keys_merged");
        // Merge the host-resident runs into device outputs. The kernel
        // waits before these input buffers can be released or reused.
        launch_merge_pairs_stable_2way_u32_u32(
            h_keys + 0,            h_vals + 0,            t1_tile_n0,
            h_keys + t1_tile_n0,   h_vals + t1_tile_n0,   t1_tile_n1,
            d_t1_keys_merged, d_t1_merged_vals, t1_count, q);
        if (!scratch.pool) {
            s_free_host(stats, h_keys, q);
            s_free_host(stats, h_vals, q);
        }
        h_keys = nullptr;
        h_vals = nullptr;
    }

    // Stage 4c (compact only): d_t1_keys_merged is not used by the
    // gather below (gather uses d_t1_merged_vals for indices); it is
    // only consumed by T2 match as the "d_sorted_mi" input. Park it on
    // pinned host across the gather peak so the 1040 MB doesn't coexist
    // with d_t1_merged_vals + d_t1_meta + d_t1_meta_sorted. H2D'd back
    // at T2 match entry.
    //
    // Plain mode keeps d_t1_keys_merged live across the gather peak.
    // h_keys_owned: declared at function top (non-const so start_at_t3_match can override).
    // h_keys_owned governs BOTH h_t1_keys_merged and h_t2_keys_merged
    // (they share scratch.h_keys_merged when caller provides; they're
    // also never live concurrently — h_t1 is freed before h_t2 is
    // allocated). Pool integration must NOT modify h_keys_owned, since
    // doing so breaks the downstream h_t2_keys_merged allocation logic
    // at the `h_t2_keys_merged = h_keys_owned ? malloc_host : scratch`
    // site. Instead, frees of both buffers are additionally gated on
    // scratch.pool == nullptr.
    // h_t1_keys_merged is now declared at function top (Phase 2.2 split
    // prep) so start_at_t2_match can populate it before this code runs.
    if (!scratch.plain_mode && d_t1_keys_merged) {
        if (h_keys_owned) {
            h_t1_keys_merged = scratch.pool
                ? scratch.pool->acquire_as<uint32_t>("h_keys_merged", cap, q)
                : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t),
                                          "h_t1_keys_merged", q);
            if (!h_t1_keys_merged) throw std::runtime_error(
                "sycl::malloc_host(h_t1_keys_merged) failed");
        } else {
            h_t1_keys_merged = scratch.h_keys_merged;
        }
        copy_table(h_t1_keys_merged, d_t1_keys_merged, t1_count).wait();
        s_free(stats, d_t1_keys_merged);
        d_t1_keys_merged = nullptr;
    }

    // Stage 4b (compact only): JIT H2D d_t1_meta back onto the device
    // for the gather, then free it immediately. Peak during this window:
    //   d_t1_keys_merged (1040) + d_t1_merged_vals (1040)
    //   + d_t1_meta (2080 H2D) + d_t1_meta_sorted (2080 populated)
    //   = 6240 MB — same as T2 sort's gather peak, and no longer the
    // overall bottleneck on its own.
    //
    // Plain mode: d_t1_meta is already live (never parked).
    int const t1_gather_N = scratch.plain_mode ? 1 : scratch.gather_tile_count;

    if (!scratch.plain_mode) {
        s_malloc(stats, d_t1_meta, cap * sizeof(uint64_t), "d_t1_meta");
        copy_table(d_t1_meta, h_t1_meta, t1_count).wait();
        // With gather_tile_count > 1 we reuse h_t1_meta to stage the
        // sorted output (overwriting the unsorted data we just
        // rehydrated from); defer the free until after the H2D rebuild.
        if (t1_gather_N <= 1) {
            if (h_meta_owned) s_free_host(stats, h_t1_meta, q);
            h_t1_meta = nullptr;
        }
    }

    // d_t1_meta_sorted is now declared at function top (Phase 2.2 split prep).
    if (t1_gather_N <= 1) {
        s_malloc(stats, d_t1_meta_sorted, cap * sizeof(uint64_t), "d_t1_meta_sorted");
        launch_gather_u64(d_t1_meta, d_t1_merged_vals, d_t1_meta_sorted, t1_count, q);
        phases.end(p_t1_sort);
        s_free(stats, d_t1_meta);
        s_free(stats, d_t1_merged_vals);
    } else {
        gather_to_host(h_t1_meta, d_t1_meta, d_t1_merged_vals, t1_count, t1_gather_N);
        s_free(stats, d_t1_meta);
        if (d_t1_merged_vals) s_free(stats, d_t1_merged_vals);
        // A split hands the sorted host buffer to the next device. Only
        // re-upload it here when this device will also match T2.
        if (!scratch.stop_after_t1_sort) {
            s_malloc(stats, d_t1_meta_sorted, cap * sizeof(uint64_t), "d_t1_meta_sorted");
            copy_table(d_t1_meta_sorted, h_t1_meta, t1_count).wait();
        }
        phases.end(p_t1_sort);
        if (!scratch.stop_after_t1_sort) {
            if (h_meta_owned) s_free_host(stats, h_t1_meta, q);
            h_t1_meta = nullptr;
        }
    }

    }  // end block-scope wrapper for non-pinned T1 sort path.

    // Pinned-mode T1 sort joins back here. h_t1_keys_merged and
    // h_t1_meta are both sorted on host-pinned at this point; the
    // d_t1_keys_merged rehydration below is a no-op for tiny / pinned
    // (the consumer-side T2 match block does its own brief rehydrate
    // and free).
    t1_sort_done:;

    // Stage 4c (compact only): H2D d_t1_keys_merged back now that T2
    // match (its consumer) is about to start. Pinned host freed after
    // H2D. Plain mode: d_t1_keys_merged is already live.
    //
    // Tiny tier: skip the rehydration. h_t1_keys_merged stays alive
    // across T2 match; the split kernel reads section_r's mi slice each
    // pass. The T2 prepare step needs mi on device for histogram counts;
    // the tiny T2 match block briefly rehydrates for prepare and frees.
    //
    // stop_after_t1_sort: also skip — sorted T1 match_info is the
    // caller's return state, host pinned must survive.
    if (!direct_t1 && !scratch.plain_mode && !scratch.tiny_mode && !scratch.stop_after_t1_sort) {
        s_malloc(stats, d_t1_keys_merged, cap * sizeof(uint32_t), "d_t1_keys_merged");
        copy_table(d_t1_keys_merged, h_t1_keys_merged, t1_count).wait();
        if (h_keys_owned && !scratch.pool) s_free_host(stats, h_t1_keys_merged, q);
        h_t1_keys_merged = nullptr;
    }
    }  // end of Xs+T1 if-skip (when start_at_t2_match is set, skip to here)

    // The next stage consumes the caller's sorted h_meta and h_keys_merged.
    if (scratch.stop_after_t1_sort) {
        if (scratch.gather_tile_count <= 1) {
            throw std::runtime_error(
                "stop_after_t1_sort requires minimal or tiny tier "
                "(gather_tile_count > 1); plain/compact path never parks "
                "T1 sorted outputs to host pinned.");
        }
        if (!scratch.h_meta || !scratch.h_keys_merged) {
            throw std::runtime_error(
                "stop_after_t1_sort requires caller-provided h_meta and "
                "h_keys_merged so the sorted T1 outputs survive return");
        }
        if (!h_t1_meta || !h_t1_keys_merged) {
            throw std::runtime_error(
                "stop_after_t1_sort: T1 boundary buffers not populated "
                "(internal pipeline error)");
        }
        sycl_backend::finish_queue(q);
        check_gpu_output(stats.phase);
        phases.report();
        GpuPipelineResult result;
        result.t1_count = t1_count;
        result.t2_count = 0;
        result.t3_count = 0;
        return result;
    }

    // ---------- Phase T2 match ----------
    // Plain mode: single-pass full-cap N=1 match. Device live set
    // during match is T1 sorted (3.07 GB at k=28) + full-cap T2 output
    // (4.16 GB) ≈ 7.23 GB. No PCIe round-trips.
    //
    // Compact accumulates two bucket ranges. T1's optional key column
    // is now idle, so keep the T2 keys there across both the match and
    // the gather. Without that grant, use the existing pinned slots.
    //
    // Per-pass compact safety: we expect each half to produce ≤ cap/2
    // pairs because the match output is roughly uniform across bucket
    // ids. cap itself has a built-in safety margin (see
    // extra_margin_bits in PoolSizing), and typical actual utilisation
    // is well under 100 %. If a pass ever exceeds staging capacity we
    // throw rather than silently dropping pairs.
    stats.phase = "T2 match";
    auto t2p = make_t2_params(cfg.k, cfg.strength);
    if (d_targets) t2p.fine_bits = 0;

    // Shared outputs. In plain mode d_t2_meta / d_t2_xbits / d_t2_mi
    // all become live full-cap buffers here; the T2 sort / gather
    // sections below skip the JIT H2D re-hydrations. In compact mode
    // the last metadata tile can stay on the device until the gather.
    // Earlier metadata and X-bits are staged on the host.
    // d_t2_meta / d_t2_mi / d_t2_xbits / t2_count / h_t2_meta /
    // h_t2_xbits / h_xbits_owned are declared at function top so the
    // start_at_t3_match entry can populate them and skip this phase.
    uint32_t* h_t2_mi = nullptr;
    uint64_t* last_meta = nullptr;
    uint64_t last_offset = 0;
    // Between T2 and T3 the exact index is idle. Reuse it for radix
    // scratch so the optional grant only needs one extra column of keys.
    size_t column_sort_bytes = 0;
    if (scratch.plain_mode && match.staging)
        launch_sort_match_columns_sycl(nullptr, column_sort_bytes, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, nullptr, cap, 0, cfg.k, q);
    bool const direct_t2 = column_sort_bytes && column_sort_bytes <= match_target_bytes(cfg.k);
    if (scratch.plain_mode) {
        // Plain: one-shot launch_t2_match into full-cap device buffers.
        size_t t2_temp_bytes = 0;
        launch_t2_match(cfg.plot_id.data(), t2p, nullptr, nullptr, t1_count,
                        nullptr, nullptr, nullptr, d_counter, cap,
                        nullptr, &t2_temp_bytes, q);

        void* d_t2_match_temp = nullptr;
        s_malloc(stats, d_t2_meta,       cap * sizeof(uint64_t), "d_t2_meta");
        if (direct_t2) d_t2_mi = match.staging;
        else s_malloc(stats, d_t2_mi, cap * sizeof(uint32_t), "d_t2_mi");
        s_malloc(stats, d_t2_xbits,      cap * sizeof(uint32_t), "d_t2_xbits");
        s_malloc(stats, d_t2_match_temp, t2_temp_bytes,          "d_t2_match_temp");

        q.memset(d_counter, 0, sizeof(uint64_t)).wait();
        int p_t2 = phases.begin("T2 match");
        launch_t2_match(cfg.plot_id.data(), t2p,
                        d_t1_meta_sorted, d_t1_keys_merged, t1_count,
                        d_t2_meta, d_t2_mi, d_t2_xbits,
                        d_counter, cap,
                        d_t2_match_temp, &t2_temp_bytes, q, nullptr, d_targets);
        phases.end(p_t2);

        t2_count = read_match_count(q, d_counter, "T2 match count");
        if (t2_count > cap) throw std::runtime_error("T2 overflow");

        s_free(stats, d_t2_match_temp);
        s_free(stats, d_t1_meta_sorted);
        s_free(stats, d_t1_keys_merged);
    } else {
        // Compact: N-tile cap/N staging with pinned-host accumulators.
        // At k28 Minimal, stage a sixteenth of the output instead of
        // an eighth. Each pass has the same skew allowance as T1.
        uint32_t const t2_num_buckets =
            (1u << t2p.num_section_bits) * (1u << t2p.num_match_key_bits);
        int N = scratch.t2_tile_count;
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
        if (narrow) N = std::max(16, N);
        uint64_t const t2_tile_cap = (cap + uint64_t(N) - 1) / uint64_t(N);
        // Phase 1.6b — Tiny per-bucket-pair cap: one bucket_id per pass.
        // Halves staging vs the t2_tile_cap that the t2_tile_count=8
        // Tiny default produced.
        uint64_t const t2_bucket_pair_cap =
            ((cap + uint64_t(t2_num_buckets) - 1) / uint64_t(t2_num_buckets)) * 5ULL / 4ULL;
        uint64_t t2_stage_cap =
            scratch.tiny_mode ? t2_bucket_pair_cap : narrow ? t2_tile_cap * 5 / 4 : t2_tile_cap;

        size_t t2_temp_bytes = 0;
        launch_t2_match_prepare(cfg.plot_id.data(), t2p, nullptr, t1_count,
                                d_counter, nullptr, &t2_temp_bytes, q);

        // Tile-cap device staging (reused across all passes).
        uint64_t* d_t2_meta_stage  = nullptr;
        uint32_t* d_t2_mi_stage    = nullptr;
        uint32_t* d_t2_xbits_stage = nullptr;
        void*     d_t2_match_temp  = nullptr;
        auto allocate_t2_stage = [&] {
            s_malloc(stats, d_t2_meta_stage,  t2_stage_cap * sizeof(uint64_t), "d_t2_meta_stage");
            if (!compact_keys)
                s_malloc(stats, d_t2_mi_stage, t2_stage_cap * sizeof(uint32_t), "d_t2_mi_stage");
            s_malloc(stats, d_t2_xbits_stage, t2_stage_cap * sizeof(uint32_t), "d_t2_xbits_stage");
        };
        allocate_t2_stage();
        s_malloc(stats, d_t2_match_temp,  t2_temp_bytes,                  "d_t2_match_temp");

        // Full-cap pinned host that will hold the concatenated T2 output.
        // Stage 4f: reuse the caller-provided scratch for h_meta / h_xbits
        // (amortised across batch).
        auto alloc_pinned_or_throw = [&](size_t bytes, char const* what) {
            return s_malloc_host_raw(stats, bytes, what, q);
        };
        // In tiny mode, h_t2_meta MUST be distinct from h_t1_meta (=
        // scratch.h_meta when caller provides). Otherwise the per-pass
        // T2 match D2H corrupts unread h_t1_meta sections at small k.
        // Caller can pre-provide scratch.h_t2_meta to avoid the per-
        // plot malloc; otherwise we allocate fresh per plot.
        if (scratch.tiny_mode) {
            if (scratch.spill.h_t2_meta) {
                // Each phase accesses a bounded range of the spilled table.
                //   T2 match       -> write_from_device (append)
                //   T2 sort part.  -> tile_reader (source stream)
                //   T2 sort buckets-> write_from_device (overwrite, sorted)
                //   T3 match       -> read_to_device (L section + R bucket)
                // h_t2_meta stays null so a missed site is a null deref at the
                // first plot, not a silent read of a stale pinned buffer.
                t2_meta_spill = std::make_unique<SpillBuffer>(
                    ensure_spill_engine(), sizeof(uint64_t), cap);
                h_t2_meta       = nullptr;
                h_t2_meta_owned = false;
                static std::atomic<bool> said{false};
                if (spill_announce(scratch.quiet, said))
                    std::fprintf(stderr,
                        "[spill] h_t2_meta -> disk %s (shared 64 MiB staging, %.2f GiB spilled)\n",
                        t2_meta_spill->file.path().c_str(),
                        double(cap) * sizeof(uint64_t) / 1073741824.0);
            } else if (scratch.h_t2_meta) {
                h_t2_meta = scratch.h_t2_meta;
                h_t2_meta_owned = false;
            } else {
                h_t2_meta = static_cast<uint64_t*>(
                    alloc_pinned_or_throw(cap * sizeof(uint64_t), "h_t2_meta(tiny)"));
                h_t2_meta_owned = true;
            }
        } else if (scratch.h_t2_meta && scratch.h_t2_meta != scratch.h_meta) {
            // Caller provided a distinct h_t2_meta buffer. Honour that —
            // required by the pipeline-parallel orchestrator's T2-boundary
            // protocol so the start_at_t3_match consumer can read T2 meta
            // from its dedicated buffer (the consumer prefers h_t2_meta
            // over h_meta). Without this, minimal-mode producers wrote
            // T2 meta into h_meta and left h_t2_meta untouched, causing
            // start_at_t3_match to read uninitialized memory and the
            // T3-match kernel to wedge or produce garbage.
            h_t2_meta = scratch.h_t2_meta;
            h_t2_meta_owned = false;
        } else {
            // Compact mode without a dedicated h_t2_meta buffer: T2 match
            // reads d_t1_meta_sorted on device, not h_t1_meta on host —
            // sharing scratch.h_meta with the T2 output buffer is safe.
            h_t2_meta = h_meta_owned
                ? static_cast<uint64_t*>(alloc_pinned_or_throw(cap * sizeof(uint64_t), "h_t2_meta"))
                : scratch.h_meta;
            h_t2_meta_owned = h_meta_owned;
        }
        // The batch host-RAM model includes these named key slots. They
        // remain allocated across plots when the caller provides a pool.
        if (!compact_keys) {
            h_t2_mi = scratch.pool
                ? pooled_keys(2)
                : static_cast<uint32_t*>(alloc_pinned_or_throw(cap * sizeof(uint32_t), "h_t2_mi"));
        }
        h_xbits_owned = (scratch.h_t2_xbits == nullptr);
        if (scratch.spill.h_t2_xbits) {
            // Spill uses the shared windows. The T2 partition reads xbits
            // independently of metadata and T3 reads the sorted ranges.
            t2_xbits_spill = std::make_unique<SpillBuffer>(
                ensure_spill_engine(), sizeof(uint32_t), cap);
            h_t2_xbits    = nullptr;
            h_xbits_owned = false;
            static std::atomic<bool> said{false};
            if (spill_announce(scratch.quiet, said))
                std::fprintf(stderr,
                    "[spill] h_t2_xbits -> disk %s (shared 64 MiB staging, %.2f GiB spilled)\n",
                    t2_xbits_spill->file.path().c_str(),
                    double(cap) * sizeof(uint32_t) / 1073741824.0);
        } else {
            h_t2_xbits = h_xbits_owned
                ? static_cast<uint32_t*>(alloc_pinned_or_throw(cap * sizeof(uint32_t), "h_t2_xbits"))
                : scratch.h_t2_xbits;
        }

        uint32_t const num_sections_t2 = 1u << t2p.num_section_bits;
        uint32_t const num_match_keys_t2 = 1u << t2p.num_match_key_bits;
        uint32_t const num_buckets_t2 = num_sections_t2 * num_match_keys_t2;
        std::vector<uint64_t> h_t2_bucket_offsets;
        if (scratch.tiny_mode) {
            h_t2_bucket_offsets = prepare_host_match_offsets(h_t1_keys_merged, t1_count, num_buckets_t2,
                t2p.num_match_target_bits, t2p.fine_bits, d_t2_match_temp, d_counter, q);
        } else {
            launch_t2_match_prepare(cfg.plot_id.data(), t2p, d_t1_keys_merged, t1_count,
                                    d_counter, d_t2_match_temp, &t2_temp_bytes, q);
        }

        // Per-section state (tiny only): re-allocate slices when the
        // pass crosses into a new section_l. Slices stay on device for
        // all passes within a section.
        //
        // Phase 1.6b — Tiny sub-section attack on T2: only L slice is
        // cached per section_l now. R is loaded per (section_l, mk)
        // bucket-pair sub-pass since the kernel iterates one bucket_id
        // at a time. Saves R-section co-resident bytes:
        //   meta_r:  128 → 32 MB at k=26 (-96 MB)
        //   mi_r:     64 → 16 MB at k=26 (-48 MB)
        // Combined with smaller per-bucket-pair staging cap below,
        // T2 match phase live drops ~452 → ~264 MB at k=26.
        int32_t  cur_section_l = -1;
        uint64_t cur_section_l_row_start = 0;
        uint64_t* d_t2_meta_l_slice = nullptr;
        // Per-pass R bucket slices (Tiny only). Allocated ONCE at the
        // max bucket size and reused across all buckets — a
        // malloc_device/free pair per bucket is an implicitly-
        // synchronizing driver call, and at hundreds of buckets ×
        // 2 allocs it added seconds per plot on the tiny tier.
        uint64_t* d_t2_meta_r_slice = nullptr;
        uint32_t* d_t2_mi_r_slice   = nullptr;
        uint64_t cur_r_slice_row_start = 0;
        if (scratch.tiny_mode) {
            uint64_t t2_max_r_count = 0;
            for (uint32_t b = 0; b < num_buckets_t2; ++b) {
                t2_max_r_count = std::max(
                    t2_max_r_count,
                    h_t2_bucket_offsets[b + 1] - h_t2_bucket_offsets[b]);
            }
            if (t2_max_r_count > 0) {
                s_malloc(stats, d_t2_meta_r_slice,
                         t2_max_r_count * sizeof(uint64_t), "d_t2_meta_r_bucket");
                s_malloc(stats, d_t2_mi_r_slice,
                         t2_max_r_count * sizeof(uint32_t), "d_t2_mi_r_bucket");
            }
        }

        auto release_t2_slices = [&]() {
            if (d_t2_mi_r_slice)   { s_free(stats, d_t2_mi_r_slice);   d_t2_mi_r_slice   = nullptr; }
            if (d_t2_meta_r_slice) { s_free(stats, d_t2_meta_r_slice); d_t2_meta_r_slice = nullptr; }
            if (d_t2_meta_l_slice) { s_free(stats, d_t2_meta_l_slice); d_t2_meta_l_slice = nullptr; }
            cur_section_l = -1;
        };

        // Tiny: ensure L is loaded for the section_l of the bucket about
        // to be processed. L stays on device until section_l changes.
        // R is NOT loaded here — load_t2_r_bucket handles each pass's R.
        auto ensure_t2_l_slice = [&](uint32_t section_l) {
            if (static_cast<int32_t>(section_l) == cur_section_l) return;
            if (d_t2_meta_l_slice) { s_free(stats, d_t2_meta_l_slice); d_t2_meta_l_slice = nullptr; }

            cur_section_l_row_start = h_t2_bucket_offsets[section_l * num_match_keys_t2];
            uint64_t section_l_row_end =
                h_t2_bucket_offsets[(section_l + 1) * num_match_keys_t2];
            uint64_t section_l_count = section_l_row_end - cur_section_l_row_start;

            if (section_l_count > 0) {
                s_malloc(stats, d_t2_meta_l_slice, section_l_count * sizeof(uint64_t), "d_t2_meta_l_slice");
                if (t1_meta_spill) {
                    t1_meta_spill->read_to_device(
                        d_t2_meta_l_slice, cur_section_l_row_start, section_l_count);
                } else {
                    copy_table(d_t2_meta_l_slice, h_t1_meta + cur_section_l_row_start,
                               section_l_count).wait();
                }
            }
            cur_section_l = static_cast<int32_t>(section_l);
        };

        // Tiny: load one R bucket's worth of meta+mi from host pinned
        // into the persistent max-sized slice buffers (no per-bucket
        // allocation). r_bucket_id = section_r * num_match_keys_t2 +
        // match_key_r. Returns the row start in the original t1 stream
        // (used as the kernel's section_r_row_start = base offset for
        // r-index math).
        auto load_t2_r_bucket = [&](uint32_t r_bucket_id) -> uint64_t {
            uint64_t const r_start = h_t2_bucket_offsets[r_bucket_id];
            uint64_t const r_end   = h_t2_bucket_offsets[r_bucket_id + 1];
            uint64_t const r_count = r_end - r_start;
            cur_r_slice_row_start = r_start;
            if (r_count == 0) return r_start;
            if (t1_meta_spill) {
                t1_meta_spill->read_to_device(d_t2_meta_r_slice, r_start, r_count);
            } else {
                copy_table(d_t2_meta_r_slice, h_t1_meta + r_start, r_count).wait();
            }
            copy_table(d_t2_mi_r_slice, h_t1_keys_merged + r_start, r_count).wait();
            return r_start;
        };

        auto run_pass_and_stage = [&](uint32_t bucket_begin, uint32_t bucket_end,
                                      uint64_t host_offset) -> uint64_t
        {
            // Phase 1.6b — Tiny path is now per-bucket-pair, see the
            // dedicated loop below. This lambda is only called from the
            // non-tiny path.
            launch_t2_match_range(cfg.plot_id.data(), t2p,
                                  d_t1_meta_sorted, d_t1_keys_merged, t1_count,
                                  d_t2_meta_stage, compact_keys ? compact_keys + host_offset : d_t2_mi_stage,
                                  d_t2_xbits_stage, d_counter, std::min(t2_stage_cap, cap - host_offset), d_t2_match_temp,
                                  bucket_begin, bucket_end, q, nullptr, d_targets);
            uint64_t const pass_count = read_match_count(q, d_counter, "T2 match count");
            if (pass_count > t2_stage_cap) {
                throw std::runtime_error(
                    "T2 match pass overflow: bucket range [" +
                    std::to_string(bucket_begin) + "," + std::to_string(bucket_end) +
                    ") produced " + std::to_string(pass_count) +
                    " pairs, staging holds " + std::to_string(t2_stage_cap) +
                    " (consider lower N or fall back to compact tier).");
            }
            // Pre-copy bounds check: per-pass caps can sum past cap, and
            // the post-loop "T2 overflow" throw would arrive only after
            // the cap-sized host buffers were already overrun.
            if (host_offset + pass_count > cap) {
                throw std::runtime_error("T2 overflow (staged accumulation)");
            }
            // Retain the last tile only if a full radix sort still fits.
            // A larger than usual result must not force extra merge passes.
            bool retain = false;
            if (tier == StreamingTier::Compact && bucket_end == num_buckets_t2 && pass_count) {
                auto const count = host_offset + pass_count;
                size_t bytes = 0;
                launch_sort_pairs_u32_u32(nullptr, bytes, nullptr, nullptr, nullptr, nullptr, count, 0, cfg.k, q);
                auto const live = (cap + 3 * count) * sizeof(uint32_t) +
                                  t2_stage_cap * sizeof(uint64_t) + sizeof(*d_counter);
                retain = vram_fits(base, live, bytes);
            }
            if (retain) {
                last_meta = std::exchange(d_t2_meta_stage, nullptr);
                last_offset = host_offset;
            } else {
                copy_table(h_t2_meta + host_offset, d_t2_meta_stage, pass_count);
            }
            if (!compact_keys) copy_table(h_t2_mi + host_offset, d_t2_mi_stage, pass_count);
            if (t2_xbits_spill)  // compact/minimal spill (h_t2_meta stays pinned/aliased here)
                t2_xbits_spill->write_from_device(d_t2_xbits_stage, host_offset, pass_count);
            else
                copy_table(h_t2_xbits + host_offset, d_t2_xbits_stage, pass_count);
            q.wait();
            q.memset(d_counter, 0, sizeof(uint64_t)).wait();
            return pass_count;
        };

        int p_t2 = phases.begin("T2 match");
        t2_count = 0;
        if (scratch.tiny_mode) {
            // Per-bucket-pair sub-section attack. For each bucket_id,
            // ensure L is loaded for its section_l (cached across the
            // section's num_match_keys_t2 passes), copy only the matching
            // R bucket into the persistent max-sized R slice, run the
            // kernel for just this one bucket_id, accumulate, repeat.
            for (uint32_t bucket_id = 0; bucket_id < num_buckets_t2; ++bucket_id) {
                uint32_t const section_l = bucket_id / num_match_keys_t2;
                uint32_t const section_r = matching_section_r(section_l, t2p.num_section_bits);
                uint32_t const mk        = bucket_id % num_match_keys_t2;
                uint32_t const r_bucket_id = section_r * num_match_keys_t2 + mk;
                if (h_t2_bucket_offsets[r_bucket_id] == h_t2_bucket_offsets[r_bucket_id + 1]) continue;

                ensure_t2_l_slice(section_l);
                uint64_t const r_row_start = load_t2_r_bucket(r_bucket_id);

                if (d_t2_meta_l_slice) {
                    uint64_t pass_count = 0;
                    for (;;) {
                        launch_t2_match_section_pair_split_range(
                            cfg.plot_id.data(), t2p,
                            d_t2_meta_l_slice, cur_section_l_row_start,
                            d_t2_meta_r_slice, d_t2_mi_r_slice, r_row_start,
                            d_t2_meta_stage, d_t2_mi_stage, d_t2_xbits_stage,
                            d_counter, t2_stage_cap, d_t2_match_temp,
                            bucket_id, bucket_id + 1, q, d_targets);
                        pass_count = read_match_count(q, d_counter, "T2 match count");
                        if (pass_count > cap - t2_count) throw std::runtime_error("T2 overflow (staged accumulation)");
                        if (pass_count <= t2_stage_cap) break;
                        // At high strength a bucket may average only a few rows.
                        // Replay a skewed bucket before appending any of its output.
                        s_free(stats, d_t2_meta_stage);
                        s_free(stats, d_t2_mi_stage);
                        s_free(stats, d_t2_xbits_stage);
                        t2_stage_cap = std::min(cap - t2_count, std::max(2 * t2_stage_cap, pass_count));
                        allocate_t2_stage();
                        q.memset(d_counter, 0, sizeof(uint64_t)).wait();
                    }
                    // Append this pass's triple. meta/xbits may be on disk
                    // (A2) — write_from_device waits its own D2H into the
                    // staging window before returning, so the stage buffers
                    // are free for the next pass either way. The host keys
                    // stay contiguous for T2 sort.
                    if (t2_meta_spill)
                        t2_meta_spill->write_from_device(d_t2_meta_stage, t2_count, pass_count);
                    else
                        copy_table(h_t2_meta + t2_count, d_t2_meta_stage, pass_count);
                    copy_table(h_t2_mi + t2_count, d_t2_mi_stage, pass_count);
                    if (t2_xbits_spill)
                        t2_xbits_spill->write_from_device(d_t2_xbits_stage, t2_count, pass_count);
                    else
                        copy_table(h_t2_xbits + t2_count, d_t2_xbits_stage, pass_count);
                    q.wait();
                    q.memset(d_counter, 0, sizeof(uint64_t)).wait();
                    t2_count += pass_count;
                }
            }
            release_t2_slices();
        } else {
            // N evenly-spaced bucket ranges. host_offset accumulates so
            // each pass appends to the pinned host buffer behind the
            // prior pass.
            for (int pass = 0; pass < N; ++pass) {
                uint32_t const bucket_begin =
                    uint32_t(uint64_t(pass)     * num_buckets_t2 / uint64_t(N));
                uint32_t const bucket_end =
                    uint32_t(uint64_t(pass + 1) * num_buckets_t2 / uint64_t(N));
                t2_count += run_pass_and_stage(bucket_begin, bucket_end,
                                               /*host_offset=*/t2_count);
            }
        }
        phases.end(p_t2);

        if (t2_count > cap) throw std::runtime_error("T2 overflow");

        // Free device staging + T1 sorted + match temp before
        // re-allocating the full-cap d_t2_mi that T2 sort expects.
        s_free(stats, d_t2_match_temp);
        s_free(stats, d_t2_meta_stage);
        s_free(stats, d_t2_mi_stage);
        s_free(stats, d_t2_xbits_stage);
        // Tiny: d_t1_meta_sorted and d_t1_keys_merged are null (parked
        // on host pinned). Free the host buffers; T2 sort below will
        // build its inputs from h_t2_meta/h_t2_mi/h_t2_xbits.
        if (scratch.tiny_mode) {
            if (h_meta_owned) s_free_host(stats, h_t1_meta, q);
            t1_meta_spill.reset();  // P1: free staging window + close/unlink temp file
            h_t1_meta = nullptr;
            if (h_keys_owned && !scratch.pool) s_free_host(stats, h_t1_keys_merged, q);
            h_t1_keys_merged = nullptr;
        } else {
            s_free(stats, d_t1_meta_sorted);
            s_free(stats, d_t1_keys_merged);
        }

        if (!can_partition_on_host(h_t2_meta, h_t2_xbits)) {
            s_malloc(stats, d_t2_mi, cap * sizeof(uint32_t), "d_t2_mi");
            copy_table(d_t2_mi, compact_keys ? compact_keys : h_t2_mi, t2_count);
            q.wait();
            if (h_t2_mi && !scratch.pool) s_free_host(stats, h_t2_mi, q);
            h_t2_mi = nullptr;
        }
    }

    // ---------- Phase T2 sort ----------
    stats.phase = "T2 sort";
    int p_t2_sort = phases.begin("T2 sort");

    if (direct_t2) {
        s_malloc(stats, d_t2_keys_merged, cap * sizeof(uint32_t), "d_t2_keys_merged");
        s_malloc(stats, d_t2_meta_sorted, cap * sizeof(uint64_t), "d_t2_meta_sorted");
        s_malloc(stats, d_t2_xbits_sorted, cap * sizeof(uint32_t), "d_t2_xbits_sorted");
        launch_sort_match_columns_sycl(d_targets, column_sort_bytes, d_t2_mi, d_t2_keys_merged,
                                       d_t2_meta, d_t2_meta_sorted, d_t2_xbits, d_t2_xbits_sorted,
                                       t2_count, 0, cfg.k, q);
        s_free(stats, d_t2_meta);
        s_free(stats, d_t2_xbits);
        d_t2_mi = nullptr; // Borrowed from the match grant.
        phases.end(p_t2_sort);
        goto t2_sort_done;
    }

    // ------------------------------------------------------------
    // Tiny and Pinned partition keys, metadata and xbits together. Sort
    // each bucket's keys on the GPU and gather both value columns with
    // the same permutation. T3 match consumes the sorted host/spill ranges.
    if (scratch.tiny_mode) {
        int  const t2p_num_top_bits = partition_bits(h_t2_mi);
        int  const t2p_top_bit_offset = cfg.k - t2p_num_top_bits;
        size_t const t2p_num_buckets  = size_t{1} << t2p_num_top_bits;

        // Allocate h_t2_keys_merged via the same pool/scratch/
        // malloc_host pattern the existing code uses below — sorted
        // keys land here directly via streaming partition + per-
        // bucket sort.
        if (h_keys_owned) {
            h_t2_keys_merged = scratch.pool
                ? scratch.pool->acquire_as<uint32_t>("h_keys_merged", cap, q)
                : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t),
                                          "h_t2_keys_merged(pinned)", q);
            if (!h_t2_keys_merged) throw std::runtime_error(
                "sycl::malloc_host(h_t2_keys_merged, pinned) failed");
        } else {
            h_t2_keys_merged = scratch.h_keys_merged;
        }

        // Temp host arenas for partition output (meta + xbits will
        // be re-emitted into h_t2_meta + h_t2_xbits during per-
        // bucket sort, overwriting the original unsorted contents).
        uint64_t* h_part_meta = tiny_workspace ? tiny_workspace : s_malloc_host<uint64_t>(
            stats, cap * sizeof(uint64_t), "h_part_meta(pinned T2)", q);
        // T1's match keys are retired. T2 reads a distinct h_t2_mi slot.
        bool const reuse_keys = tiny_workspace && scratch.pool;
        uint32_t* h_part_xbits = reuse_keys
            ? pooled_keys(1)
            : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_part_xbits(pinned T2)", q);
        uint32_t* h_bucket_starts = s_malloc_host<uint32_t>(
            stats, (t2p_num_buckets + 1) * sizeof(uint32_t),
            "h_bucket_starts(pinned T2)", q);

        partition_match_table(cfg, stats, q, h_t2_mi, d_t2_mi, h_t2_meta, h_t2_xbits,
            h_t2_keys_merged, h_part_meta, h_part_xbits, h_bucket_starts,
            t2_count, t2p_top_bit_offset, t2p_num_top_bits, t2_meta_spill.get(), t2_xbits_spill.get());
        if (!scratch.pool) s_free_host(stats, h_t2_mi, q);
        s_free(stats, d_t2_mi);

        // Max bucket size for per-bucket scratch sizing.
        uint32_t max_bucket = 0;
        for (size_t b = 0; b < t2p_num_buckets; ++b) {
            uint32_t const bsz = h_bucket_starts[b + 1] - h_bucket_starts[b];
            if (bsz > max_bucket) max_bucket = bsz;
        }

        // Per-bucket device scratch (reused across buckets).
        uint32_t* d_bk_in       = nullptr;
        uint32_t* d_bk_out      = nullptr;
        uint32_t* d_bidx_in     = nullptr;
        uint32_t* d_bidx_out    = nullptr;
        uint64_t* d_bmeta       = nullptr;
        uint64_t* d_bmeta_out   = nullptr;
        uint32_t* d_bxbits      = nullptr;
        s_malloc(stats, d_bk_in,      max_bucket * sizeof(uint32_t), "d_t2_bk_in");
        s_malloc(stats, d_bk_out,     max_bucket * sizeof(uint32_t), "d_t2_bk_out");
        s_malloc(stats, d_bidx_in,    max_bucket * sizeof(uint32_t), "d_t2_bidx_in");
        s_malloc(stats, d_bidx_out,   max_bucket * sizeof(uint32_t), "d_t2_bidx_out");
        s_malloc(stats, d_bmeta,      max_bucket * sizeof(uint64_t), "d_t2_bmeta");
        s_malloc(stats, d_bmeta_out,  max_bucket * sizeof(uint64_t), "d_t2_bmeta_out");
        s_malloc(stats, d_bxbits,     max_bucket * sizeof(uint32_t), "d_t2_bxbits");

        size_t bucket_sort_bytes = 0;
        launch_sort_pairs_u32_u32(
            nullptr, bucket_sort_bytes,
            d_bk_in, d_bk_out, d_bidx_in, d_bidx_out,
            max_bucket, 0, t2p_top_bit_offset, q);
        void* d_bucket_sort_scratch = nullptr;
        if (bucket_sort_bytes) {
            s_malloc(stats, d_bucket_sort_scratch,
                     bucket_sort_bytes, "d_t2_bucket_sort_scratch");
        }

        PendingTransfers const transfers{q, overlap_tiles && !t2_meta_spill && !t2_xbits_spill};
        for (size_t b = 0; b < t2p_num_buckets; ++b) {
            uint32_t const bstart = h_bucket_starts[b];
            uint32_t const bsz    = h_bucket_starts[b + 1] - bstart;
            if (bsz == 0) continue;

            // H2D bucket's triple (keys, meta, xbits) — bucketed,
            // not yet sorted within bucket.
            // All three feed kernels below (d_bk_in -> sort, d_bmeta and
            // d_bxbits -> the gathers). Out-of-order queue: wait each.
            auto e_bk    = copy_table(d_bk_in,  h_t2_keys_merged + bstart, bsz);
            auto e_bmeta = copy_table(d_bmeta,  h_part_meta + bstart, bsz);
            auto e_bxb   = copy_table(d_bxbits, h_part_xbits + bstart, bsz);
            if (transfers.overlap) transfers.finish();
            else { e_bk.wait(); e_bmeta.wait(); e_bxb.wait(); }

            // Init identity idx so we can recover the sort
            // permutation as d_bidx_out after sorting (keys, idx).
            launch_init_u32_identity(d_bidx_in, bsz, q);

            size_t bsb = bucket_sort_bytes;
            launch_sort_pairs_u32_u32(
                d_bucket_sort_scratch, bsb,
                d_bk_in, d_bk_out, d_bidx_in, d_bidx_out,
                bsz, 0, t2p_top_bit_offset, q);

            // Each lane can replace its sorted index with the gathered Xbits.
            auto* const d_bxbits_out = d_bidx_out;
            launch_permute_t2(d_bmeta, d_bxbits, d_bidx_out, d_bmeta_out, d_bxbits_out, bsz, q);

            // Spill writes wait for their staging window. In-memory
            // downloads can join the next upload before the next sort.
            auto e_kb = copy_table(h_t2_keys_merged + bstart, d_bk_out, bsz);
            sycl::event e_mb, e_xb;
            if (t2_meta_spill)
                t2_meta_spill->write_from_device(d_bmeta_out, bstart, bsz);
            else
                e_mb = copy_table(h_t2_meta + bstart, d_bmeta_out, bsz);
            if (t2_xbits_spill)
                t2_xbits_spill->write_from_device(d_bxbits_out, bstart, bsz);
            else
                e_xb = copy_table(h_t2_xbits + bstart, d_bxbits_out, bsz);
            if (!transfers.overlap) {
                e_kb.wait();
                if (!t2_meta_spill)  e_mb.wait();
                if (!t2_xbits_spill) e_xb.wait();
            }
        }
        transfers.finish();

        if (d_bucket_sort_scratch) s_free(stats, d_bucket_sort_scratch);
        s_free(stats, d_bk_in);
        s_free(stats, d_bk_out);
        s_free(stats, d_bidx_in);
        s_free(stats, d_bidx_out);
        s_free(stats, d_bmeta);
        s_free(stats, d_bmeta_out);
        s_free(stats, d_bxbits);
        if (!tiny_workspace) s_free_host(stats, h_part_meta, q);
        if (!reuse_keys) s_free_host(stats, h_part_xbits, q);
        s_free_host(stats, h_bucket_starts, q);

        phases.end(p_t2_sort);
        goto t2_sort_done;
    }

    {  // The host-partitioned path above jumps past these device sort buffers.
    uint32_t* d_merged_vals = nullptr;
    if (!t1_match_sliced) {
        sort_streaming_match_indices(stats, q, d_t2_mi, d_t2_keys_merged, d_merged_vals,
                                     t2_count, cfg.k, base);
    } else if (!park_match_keys(d_t2_mi, d_merged_vals, h_t2_keys_merged, t2_count)) {
        // The fallback merge needs both halves for the sorted runs.
        // Preserve the X-bits on the device until the merge finishes.
        // One full column plus the four-way sort fits the same grant.
        if (shared_columns) {
            s_malloc(stats, d_t2_xbits, cap * sizeof(uint32_t), "d_t2_xbits(merge)");
            copy_table(d_t2_xbits, h_t2_xbits, t2_count).wait();
        }
        constexpr int kNumT2Tiles = 4;
        uint64_t t2_tile_n  [kNumT2Tiles];
        uint64_t t2_tile_off[kNumT2Tiles + 1];
        uint64_t const t2_base_tile = t2_count / kNumT2Tiles;
        uint64_t       t2_rem       = t2_count % kNumT2Tiles;
        t2_tile_off[0] = 0;
        for (int t = 0; t < kNumT2Tiles; ++t) {
            t2_tile_n[t]     = t2_base_tile + (t2_rem > 0 ? 1 : 0);
            if (t2_rem > 0) --t2_rem;
            t2_tile_off[t+1] = t2_tile_off[t] + t2_tile_n[t];
        }
        auto const t2_tile_max = t2_tile_n[0];
        size_t t2_sort_bytes = 0;
        launch_sort_pairs_u32_u32(
            nullptr, t2_sort_bytes,
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            t2_tile_max, 0, cfg.k, q);

        // Sliced — per-tile cap/N output, D2H to USM-host h_keys/h_vals.
        uint32_t* d_keys_out_tile = nullptr;
        uint32_t* d_vals_in_tile  = nullptr;
        uint32_t* d_vals_out_tile = nullptr;
        s_malloc(stats, d_keys_out_tile, t2_tile_max * sizeof(uint32_t), "d_t2_keys_out_tile");
        s_malloc(stats, d_vals_in_tile,  t2_tile_max * sizeof(uint32_t), "d_t2_vals_in_tile");
        s_malloc(stats, d_vals_out_tile, t2_tile_max * sizeof(uint32_t), "d_t2_vals_out_tile");
        s_malloc(stats, d_sort_scratch,  t2_sort_bytes,                  "d_sort_scratch(t2)");

        // The MI input has been hydrated to device; its pinned slots are idle.
        h_keys = scratch.pool
            ? pooled_keys(1)
            : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_keys(t2)", q);
        h_vals = scratch.pool
            ? pooled_keys(2)
            : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_vals(t2)", q);

        for (int t = 0; t < kNumT2Tiles; ++t) {
            uint64_t const tile_n = t2_tile_n[t];
            if (tile_n == 0) continue;
            uint64_t const tile_off = t2_tile_off[t];
            uint32_t const off32    = static_cast<uint32_t>(tile_off);
            uint32_t* d_vals_in_tile_local = d_vals_in_tile;
            q.parallel_for(
                sycl::range<1>{ static_cast<size_t>(tile_n) },
                [=](sycl::id<1> i) {
                    d_vals_in_tile_local[i] = off32 + uint32_t(i);
                }).wait();
            launch_sort_pairs_u32_u32(
                d_sort_scratch, t2_sort_bytes,
                d_t2_mi + tile_off, d_keys_out_tile,
                d_vals_in_tile,    d_vals_out_tile,
                tile_n, 0, cfg.k, q);
            copy_table(h_keys + tile_off, d_keys_out_tile, tile_n).wait();
            copy_table(h_vals + tile_off, d_vals_out_tile, tile_n).wait();
        }

        s_free(stats, d_sort_scratch);
        s_free(stats, d_vals_out_tile);
        s_free(stats, d_vals_in_tile);
        s_free(stats, d_keys_out_tile);
        s_free(stats, d_t2_mi);

        uint64_t const ab_count = t2_tile_n[0] + t2_tile_n[1];
        uint64_t const cd_count = t2_tile_n[2] + t2_tile_n[3];
        uint32_t* d_AB_keys = nullptr;
        uint32_t* d_AB_vals = nullptr;
        uint32_t* d_CD_keys = nullptr;
        uint32_t* d_CD_vals = nullptr;
        // Each merge finishes reading its two host tiles before returning.
        // Park its output in those consumed ranges and keep the other pair intact.
        s_malloc(stats, d_AB_keys, ab_count * sizeof(uint32_t), "d_t2_AB_keys");
        s_malloc(stats, d_AB_vals, ab_count * sizeof(uint32_t), "d_t2_AB_vals");
        if (ab_count > 0) {
            launch_merge_pairs_stable_2way_u32_u32(
                h_keys + t2_tile_off[0], h_vals + t2_tile_off[0], t2_tile_n[0],
                h_keys + t2_tile_off[1], h_vals + t2_tile_off[1], t2_tile_n[1],
                d_AB_keys, d_AB_vals, ab_count, q);
            auto e_abk = copy_table(h_keys, d_AB_keys, ab_count);
            auto e_abv = copy_table(h_vals, d_AB_vals, ab_count);
            e_abk.wait();
            e_abv.wait();
        }
        s_free(stats, d_AB_vals);
        s_free(stats, d_AB_keys);

        s_malloc(stats, d_CD_keys, cd_count * sizeof(uint32_t), "d_t2_CD_keys");
        s_malloc(stats, d_CD_vals, cd_count * sizeof(uint32_t), "d_t2_CD_vals");
        if (cd_count > 0) {
            launch_merge_pairs_stable_2way_u32_u32(
                h_keys + t2_tile_off[2], h_vals + t2_tile_off[2], t2_tile_n[2],
                h_keys + t2_tile_off[3], h_vals + t2_tile_off[3], t2_tile_n[3],
                d_CD_keys, d_CD_vals, cd_count, q);
            auto e_cdk = copy_table(h_keys + ab_count, d_CD_keys, cd_count);
            auto e_cdv = copy_table(h_vals + ab_count, d_CD_vals, cd_count);
            e_cdk.wait();
            e_cdv.wait();
        }
        s_free(stats, d_CD_vals);
        s_free(stats, d_CD_keys);
        s_malloc(stats, d_merged_vals, cap * sizeof(uint32_t), "d_merged_vals");
        s_malloc(stats, d_t2_keys_merged, cap * sizeof(uint32_t), "d_t2_keys_merged");
        launch_merge_pairs_stable_2way_u32_u32(
            h_keys, h_vals, ab_count,
            h_keys + ab_count, h_vals + ab_count, cd_count,
            d_t2_keys_merged, d_merged_vals, t2_count, q);
        if (shared_columns) {
            copy_table(h_t2_xbits, d_t2_xbits, t2_count).wait();
            s_free(stats, d_t2_xbits);
        }
        if (!scratch.pool) {
            s_free_host(stats, h_keys, q);
            s_free_host(stats, h_vals, q);
        }
        h_keys = nullptr;
        h_vals = nullptr;
    }

    // Gather only needs row indices. Park the sorted keys outside the
    // tier's live set until T3. Plain can keep its allocation throughout.
    if (!scratch.plain_mode && d_t2_keys_merged) {
        if (!compact_keys) {
            h_t2_keys_merged = scratch.h_keys_merged;
            if (h_keys_owned)
                h_t2_keys_merged = scratch.pool
                    ? scratch.pool->acquire_as<uint32_t>("h_keys_merged", cap, q)
                    : s_malloc_host<uint32_t>(stats, cap * sizeof(uint32_t), "h_t2_keys_merged", q);
            if (!h_t2_keys_merged) throw std::runtime_error("sycl::malloc_host(h_t2_keys_merged) failed");
        }
        copy_table(compact_keys ? compact_keys : h_t2_keys_merged, d_t2_keys_merged, t2_count).wait();
        s_free(stats, d_t2_keys_merged);
        d_t2_keys_merged = nullptr;
    }

    // Plain already has both payload columns. Compact and Minimal
    // load one at a time so the unsorted columns never overlap.
    int const t2_gather_N = scratch.plain_mode ? 1 : scratch.gather_tile_count;
    if (!scratch.plain_mode) {
        s_malloc(stats, d_t2_meta, cap * sizeof(uint64_t), "d_t2_meta");
        if (last_meta) {
            if (last_offset) copy_table(d_t2_meta, h_t2_meta, last_offset).wait();
            if (last_offset < t2_count)
                q.memcpy(d_t2_meta + last_offset, last_meta, (t2_count - last_offset) * sizeof(uint64_t)).wait_and_throw();
            s_free(stats, last_meta);
        } else {
            copy_table(d_t2_meta, h_t2_meta, t2_count).wait();
        }
        if (t2_gather_N <= 1) {
            if (h_t2_meta_owned) s_free_host(stats, h_t2_meta, q);
            h_t2_meta = nullptr;
        }
    }
    if (t2_gather_N <= 1) {
        s_malloc(stats, d_t2_meta_sorted, cap * sizeof(uint64_t), "d_t2_meta_sorted");
        launch_gather_u64(d_t2_meta, d_merged_vals, d_t2_meta_sorted, t2_count, q);
    } else {
        // Minimal parks the sorted metadata on the host for T3's slices.
        gather_to_host(h_t2_meta, d_t2_meta, d_merged_vals, t2_count, t2_gather_N);
    }
    s_free(stats, d_t2_meta);

    if (!scratch.plain_mode) {
        s_malloc(stats, d_t2_xbits, cap * sizeof(uint32_t), "d_t2_xbits");
        if (t2_xbits_spill) {
            t2_xbits_spill->read_to_device(d_t2_xbits, 0, t2_count);
            if (!scratch.stop_after_t2_sort) t2_xbits_spill.reset();
        } else {
            copy_table(d_t2_xbits, h_t2_xbits, t2_count).wait();
            if (h_xbits_owned && !scratch.stop_after_t2_sort) s_free_host(stats, h_t2_xbits, q);
        }
        if (!scratch.stop_after_t2_sort) h_t2_xbits = nullptr;
    }
    // Each lane consumes exactly its own last index. Replace that word
    // with the sorted X-bits and keep the column on the GPU through T3.
    d_t2_xbits_sorted = std::exchange(d_merged_vals, nullptr);
    launch_gather_u32(d_t2_xbits, d_t2_xbits_sorted, d_t2_xbits_sorted, t2_count, q);
    s_free(stats, d_t2_xbits);
    if (scratch.stop_after_t2_sort && h_t2_xbits) {
        copy_table(h_t2_xbits, d_t2_xbits_sorted, t2_count).wait();
        s_free(stats, d_t2_xbits_sorted);
    }
    phases.end(p_t2_sort);
    }  // close non-pinned T2 sort scope-wrapper.

    t2_sort_done:;
    }  // end of first-half (Xs+T1+T2) scope.

    // Phase 2 (pipeline-parallel) first-half cut: when
    // stop_after_t2_sort is set, return immediately. The sorted T2
    // outputs are in h_t2_meta / h_t2_xbits / h_t2_keys_merged on host
    // pinned; the caller owns those buffers and must hand them to the
    // second-half entry point on the receiving GPU. Requires
    // gather_tile_count > 1 (minimal/tiny path), since the compact
    // path frees h_t2_meta during T2 sort gather.
    if (scratch.stop_after_t2_sort) {
        if (scratch.gather_tile_count <= 1) {
            throw std::runtime_error(
                "StreamingPinnedScratch::stop_after_t2_sort requires "
                "gather_tile_count > 1 (minimal or tiny tier); "
                "compact path frees h_t2_meta during T2 sort gather.");
        }
        // The T2 boundary hands raw pinned pointers to the receiving GPU's
        // half of the pipeline. A spilled table has no such pointer — it is
        // a TempFile owned by a SpillBuffer that dies with this call — so
        // the two features are mutually exclusive by construction. Say so:
        // the alternative is a null deref inside the receiver, a long way
        // from the option that caused it.
        if (t2_meta_spill || t2_xbits_spill) {
            throw std::runtime_error(
                "stop_after_t2_sort is incompatible with the host-RAM "
                "disk-offload of h_t2_meta / h_t2_xbits: the pipeline-"
                "parallel T2 boundary passes pinned host pointers to the "
                "receiving GPU, and a spilled table has none. Raise "
                "--max-host-ram, or drop --pipeline-plot.");
        }
        // d_t2_keys_merged was parked on host already (line ~2055)
        // for non-plain modes. Verify h_t2_meta and h_t2_xbits are
        // also alive — they should be in minimal/tiny mode.
        if (!h_t2_meta || !h_t2_xbits || !h_t2_keys_merged) {
            throw std::runtime_error(
                "stop_after_t2_sort: T2 boundary buffers not populated "
                "(h_t2_meta / h_t2_xbits / h_t2_keys_merged). Internal "
                "logic error.");
        }
        s_free(stats, d_counter);

        // Phase 2-A defense: drain the queue before handing the boundary
        // buffers to the receiver. The T2-sort gather phase issues D2H
        // copies into h_t2_meta / h_t2_xbits / h_t2_keys_merged with
        // intermediate q.wait()s inside, but a final wait here is a
        // cheap, explicit guarantee that *every* host-pinned write is
        // drained before the orchestrator's SlotChannel.send() makes the
        // slot visible to the second-half thread on dev_second. Without
        // this, any straggling async copy could race the receiver's
        // first H2D / read on the same buffer.
        sycl_backend::finish_queue(q);
        check_gpu_output(stats.phase);

        phases.report();
        if (stats.verbose) {
            std::fprintf(stderr,
                "[streaming first-half] k=%d strength=%d  peak device VRAM = %.2f MB\n",
                cfg.k, cfg.strength, stats.peak / (1024.0 * 1024.0));
        }

        GpuPipelineResult result;
        result.t1_count = t1_count;
        result.t2_count = t2_count;
        result.t3_count = 0;  // T3 not run in first half
        // Caller takes ownership of h_t2_meta / h_t2_xbits /
        // h_t2_keys_merged; we do NOT free them here.
        return result;
    }

t3_match_entry:
    // ---------- Phase T3 match ----------
    // Plain mode: one-shot launch_t3_match writing directly into
    // full-cap d_t3. No pinned-host staging, no round-trips — saves
    // the per-plot sycl::malloc_host(2 GB) (~500 ms on NVIDIA) plus
    // the two D2H halves + H2D re-hydration. Match live set:
    //   d_t2_keys_merged (1040) + d_t2_meta_sorted (2080)
    //   + d_t2_xbits_sorted (1040) + d_t3 (2080) + temp
    //   = ~6240 MB — fits under plain's 7290 MB T2-match floor.
    //
    // Without the optional key column, Compact parks only the first pass.
    // After the last match, the full T2 metadata column can hold the T3 sort input.
    stats.phase = "T3 match";
    size_t t3_temp_bytes = 0;
    launch_t3_match_prepare(cfg.plot_id.data(), t3p, nullptr, t2_count,
                            d_counter, nullptr, &t3_temp_bytes, q);

    // Restore the parked keys. Compact may still have them in its optional column.
    //
    // Tiny tier: skip the rehydration. h_t2_keys_merged stays alive
    // across T3 match; the split kernel reads section_r's mi slice
    // each pass (d_t2_keys_merged is only used as the binary-search
    // and r-stream input, both indexed within section_r's row range).
    if (compact_keys) {
        d_t2_keys_merged = compact_keys;
    } else if (!scratch.plain_mode && !scratch.tiny_mode) {
        s_malloc(stats, d_t2_keys_merged, cap * sizeof(uint32_t), "d_t2_keys_merged");
        copy_table(d_t2_keys_merged, h_t2_keys_merged, t2_count).wait();
        if (h_t2_keys_merged && h_keys_owned && !scratch.pool) s_free_host(stats, h_t2_keys_merged, q);
        h_t2_keys_merged = nullptr;
    }

    T3PairingGpu* d_t3    = nullptr;
    uint64_t      t3_count = 0;
    // Staged matches leave T3 on the host or in the selected spill file.
    // Only a full-device sort needs the whole column uploaded together.
    bool const t3_use_full_cap = !t1_match_sliced ||
        (scratch.t3_sort_full_cap && !scratch.tiny_mode);
    uint64_t* host_t3_input = nullptr;
    bool owns_host_t3_input = false;

    if (scratch.plain_mode || compact_keys) {
        // The optional Compact column holds sorted T2 keys outside the tier
        // floor. Use the released space to produce T3 directly in one pass.
        void* d_t3_match_temp = nullptr;
        s_malloc(stats, d_t3,            cap * sizeof(T3PairingGpu), "d_t3");
        s_malloc(stats, d_t3_match_temp, t3_temp_bytes,              "d_t3_match_temp");

        q.memset(d_counter, 0, sizeof(uint64_t)).wait();
        int p_t3 = phases.begin("T3 match + Feistel");
        launch_t3_match(cfg.plot_id.data(), t3p,
                        d_t2_meta_sorted, d_t2_xbits_sorted,
                        d_t2_keys_merged, t2_count,
                        d_t3, d_counter, cap,
                        d_t3_match_temp, &t3_temp_bytes, q, nullptr, d_targets);
        phases.end(p_t3);

        t3_count = read_match_count(q, d_counter, "T3 match count");
        if (t3_count > cap) throw std::runtime_error("T3 overflow");

        s_free(stats, d_t3_match_temp);
        s_free(stats, d_t2_meta_sorted);
        s_free(stats, d_t2_xbits_sorted);
        if (!compact_keys) s_free(stats, d_t2_keys_merged);
    } else if (scratch.gather_tile_count > 1) {
        // Minimal (sliced T3 match — site 4). d_t2_meta_sorted is NOT
        // on device in this path; the sorted meta is parked on
        // h_t2_meta (from the T2 sort tiled gather). For each section_l
        // we H2D the matching pair of sections (l + r) into small
        // device slices, run the kernel against those slices, D2H the
        // stage output to h_t3, then free the slices. At k28 each
        // pair of sections serves four consecutive ranges of keys.
        //
        // Tiny mode: also park d_t2_xbits_sorted and d_t2_keys_merged
        // on host pinned (they were never rehydrated above). Per
        // section, allocate xbits + mi slices alongside meta slices and
        // call the fully-sliced split kernel. Drops T3 match peak by
        // an additional ~2080 MB at k=28.
        uint32_t const num_sections   = 1u << t3p.num_section_bits;
        uint32_t const num_match_keys = 1u << t3p.num_match_key_bits;
        uint32_t const num_buckets_t3 = num_sections * num_match_keys;
        // Per-pass output capacity sized at cap/N × 1.5 (50% safety
        // margin over the expected uniform-distribution average).
        // T3 input is already plot-id-shaped meta — its per-section
        // populations skew further from uniform than T1's xbit-derived
        // sections, so it gets the larger margin (T1 stays at 25%).
        // The +20% bump in d_t3_stage VRAM is the price of letting the
        // sliced/minimal path tolerate skewed plot_id seeds at small k
        // and unblocks pipeline-parallel + minimal-tier composition.
        uint64_t const t3_section_cap =
            ((cap + num_sections - 1) / num_sections) * 3ULL / 2ULL;

        // Reuse both metadata slices across smaller output ranges.
        // No section crosses the bus again when its output is split.
        uint32_t const parts = narrow ? 4 : 1;
        uint32_t const keys_per_part = num_match_keys / parts;
        uint64_t const stage_cap = t3_section_cap / parts;
        T3PairingGpu* d_t3_stage = nullptr;
        void* d_t3_match_temp = nullptr;
        if (!scratch.tiny_mode)
            s_malloc(stats, d_t3_stage, stage_cap * sizeof(T3PairingGpu), "d_t3_stage");
        s_malloc(stats, d_t3_match_temp, t3_temp_bytes, "d_t3_match_temp");

        bool const h_t3_owned   = (t3_storage == nullptr);
        // Host-RAM disk-offload: when the budget policy selected h_t3 and we
        // own it, redirect this ~2 GiB table to a TempFile via the shared
        // SpillEngine. h_t3 stays null; t3_spill services every access.
        bool const h_t3_spilled = h_t3_owned && scratch.spill.h_t3;
        T3PairingGpu* h_t3 = nullptr;
        if (h_t3_spilled) {
            t3_spill = std::make_unique<SpillBuffer>(
                ensure_spill_engine(), sizeof(T3PairingGpu), cap);
            static std::atomic<bool> said{false};
            if (spill_announce(scratch.quiet, said))
                std::fprintf(stderr,
                    "[spill] h_t3 -> disk %s (shared 64 MiB staging, %.2f GiB spilled)\n",
                    t3_spill->file.path().c_str(),
                    cap * sizeof(T3PairingGpu) / 1073741824.0);
        } else if (h_t3_owned) {
            h_t3 = scratch.pool
                ? scratch.pool->acquire_as<T3PairingGpu>("h_t3", cap, q)
                : s_malloc_host<T3PairingGpu>(stats, cap * sizeof(T3PairingGpu),
                                              "h_t3", q);
        } else {
            h_t3 = reinterpret_cast<T3PairingGpu*>(t3_storage);
        }
        if (!h_t3 && !t3_spill) throw std::runtime_error("sycl::malloc_host(h_t3) failed");

        // Tiny and Pinned can append to the accumulator when this queue can
        // write its host USM. Spill and other caller buffers need the host stage.
        bool const direct_t3 = scratch.tiny_mode && h_t3 && device.has(sycl::aspect::usm_host_allocations) &&
            sycl::get_pointer_type(h_t3, q.get_context()) == sycl::usm::alloc::host;

        std::vector<uint64_t> h_t3_offsets;
        if (scratch.tiny_mode) {
            h_t3_offsets = prepare_host_match_offsets(h_t2_keys_merged, t2_count, num_buckets_t3,
                t3p.num_match_target_bits, t3p.fine_bits, d_t3_match_temp, d_counter, q);
        } else {
            launch_t3_match_prepare(cfg.plot_id.data(), t3p, d_t2_keys_merged, t2_count,
                                    d_counter, d_t3_match_temp, &t3_temp_bytes, q);
            h_t3_offsets.resize(num_buckets_t3 + 1);
            finish_match_readback("T3 bucket offsets", [&] {
                auto copy = q.memcpy(h_t3_offsets.data(), d_t3_match_temp, h_t3_offsets.size() * sizeof(uint64_t));
                sycl_backend::finish_copy(q, copy);
            });
        }

        if (h_t3_offsets.front() != 0 || h_t3_offsets.back() != t2_count ||
            !std::is_sorted(h_t3_offsets.begin(), h_t3_offsets.end()))
            throw std::runtime_error("Invalid T3 bucket offsets");

        int p_t3 = phases.begin("T3 match + Feistel");
        uint64_t host_offset = 0;

        // Phase 1.6c — Tiny T3 sub-section attack: iterate one
        // bucket_id = (section_l, match_key_r) at a time. L slices
        // (meta_l + xbits_l) are cached per section_l, R slices
        // (meta_r + xbits_r + mi_r) are re-loaded per pass at
        // R-bucket granularity. Saves R-section co-resident bytes:
        //   meta_r:    128 → 32 MB at k=26 (-96 MB)
        //   xbits_r:    64 → 16 MB at k=26 (-48 MB)
        //   mi_r:       64 → 16 MB at k=26 (-48 MB)
        // T3 match phase live drops 448 → ~256 MB at k=26.
        if (scratch.tiny_mode) {
            // Per-section_l L cache.
            int32_t cur_section_l = -1;
            uint64_t  cur_l_row_start = 0;
            uint64_t* d_meta_l_slice  = nullptr;
            uint32_t* d_xbits_l_slice = nullptr;
            auto release_l = [&]() {
                if (d_xbits_l_slice) { s_free(stats, d_xbits_l_slice); d_xbits_l_slice = nullptr; }
                if (d_meta_l_slice)  { s_free(stats, d_meta_l_slice);  d_meta_l_slice  = nullptr; }
                cur_section_l = -1;
            };
            auto ensure_l = [&](uint32_t section_l) {
                if (static_cast<int32_t>(section_l) == cur_section_l) return;
                release_l();
                cur_l_row_start = h_t3_offsets[section_l * num_match_keys];
                uint64_t const l_end = h_t3_offsets[(section_l + 1) * num_match_keys];
                uint64_t const l_count = l_end - cur_l_row_start;
                if (l_count > 0) {
                    s_malloc(stats, d_meta_l_slice,
                             l_count * sizeof(uint64_t), "d_t3_meta_l_slice");
                    s_malloc(stats, d_xbits_l_slice,
                             l_count * sizeof(uint32_t), "d_t3_xbits_l_slice");
                    // A2: read_to_device drains any deferred pwrite, checks
                    // the range was actually written, then double-buffers
                    // pread -> H2D. Each L section is fetched once and cached
                    // across this section's match keys, so the disk pays for
                    // the whole table once here, not once per pass.
                    if (t2_meta_spill)
                        t2_meta_spill->read_to_device(d_meta_l_slice,
                                                      cur_l_row_start, l_count);
                    else
                        copy_table(d_meta_l_slice, h_t2_meta + cur_l_row_start, l_count).wait();
                    if (t2_xbits_spill)
                        t2_xbits_spill->read_to_device(d_xbits_l_slice,
                                                       cur_l_row_start, l_count);
                    else
                        copy_table(d_xbits_l_slice, h_t2_xbits + cur_l_row_start, l_count).wait();
                }
                cur_section_l = static_cast<int32_t>(section_l);
            };

            // Persistent max-sized R-bucket slices, reused across all
            // buckets — same allocation-churn fix as the tiny T2 loop
            // above (per-bucket malloc_device is an implicitly-
            // synchronizing driver call; ×3 allocs × num_buckets it
            // added seconds per plot).
            uint64_t t3_max_r_count = 0;
            for (uint32_t b = 0; b < num_buckets_t3; ++b) {
                t3_max_r_count = std::max(
                    t3_max_r_count, h_t3_offsets[b + 1] - h_t3_offsets[b]);
            }
            uint64_t* d_meta_r_slice  = nullptr;
            uint32_t* d_xbits_r_slice = nullptr;
            uint32_t* d_mi_r_slice    = nullptr;
            if (t3_max_r_count > 0) {
                s_malloc(stats, d_meta_r_slice,
                         t3_max_r_count * sizeof(uint64_t), "d_t3_meta_r_bucket");
                s_malloc(stats, d_xbits_r_slice,
                         t3_max_r_count * sizeof(uint32_t), "d_t3_xbits_r_bucket");
                s_malloc(stats, d_mi_r_slice,
                         t3_max_r_count * sizeof(uint32_t), "d_t3_mi_r_bucket");
            }

            for (uint32_t bucket_id = 0; bucket_id < num_buckets_t3; ++bucket_id) {
                uint32_t const section_l   = bucket_id / num_match_keys;
                uint32_t const section_r   = matching_section_r(section_l, t3p.num_section_bits);
                uint32_t const mk          = bucket_id % num_match_keys;
                uint32_t const r_bucket_id = section_r * num_match_keys + mk;

                uint64_t const l_count =
                    h_t3_offsets[section_l * num_match_keys + num_match_keys] -
                    h_t3_offsets[section_l * num_match_keys];
                if (l_count == 0) continue;
                ensure_l(section_l);

                uint64_t const r_row_start = h_t3_offsets[r_bucket_id];
                uint64_t const r_row_end   = h_t3_offsets[r_bucket_id + 1];
                uint64_t const r_count     = r_row_end - r_row_start;

                if (r_count > 0) {
                    // R buckets are re-fetched per pass by design (that is the
                    // 1.6c memory win). Each R bucket is visited exactly once
                    // across the whole loop, so this too costs one pass over
                    // the table, not num_match_keys passes.
                    if (t2_meta_spill)
                        t2_meta_spill->read_to_device(d_meta_r_slice,
                                                      r_row_start, r_count);
                    else
                        copy_table(d_meta_r_slice, h_t2_meta + r_row_start, r_count).wait();
                    if (t2_xbits_spill)
                        t2_xbits_spill->read_to_device(d_xbits_r_slice,
                                                       r_row_start, r_count);
                    else
                        copy_table(d_xbits_r_slice, h_t2_xbits + r_row_start, r_count).wait();
                    copy_table(d_mi_r_slice, h_t2_keys_merged + r_row_start, r_count).wait();

                    uint64_t const remaining = cap - host_offset;
                    auto match_bucket = [&](T3PairingGpu* output, uint64_t capacity) {
                        launch_t3_match_section_pair_split_range(
                            cfg.plot_id.data(), t3p,
                            d_meta_l_slice, d_xbits_l_slice, cur_l_row_start,
                            d_meta_r_slice, d_xbits_r_slice, d_mi_r_slice, r_row_start,
                            output, d_counter, std::min(capacity, remaining),
                            d_t3_match_temp, bucket_id, bucket_id + 1, q, d_targets);
                        return read_match_count(q, d_counter, "T3 match count");
                    };
                    // The kernel counts even the pairs beyond its output limit.
                    // Retry an unusually large bucket before committing any of it.
                    bool staged = staged_fragments != nullptr;
                    uint64_t pass_count = staged ? match_bucket(staged_fragments, fragment_capacity) : 0;
                    if (staged && pass_count > fragment_capacity &&
                        pass_count <= std::min(t3_section_cap, remaining)) {
                        q.memset(d_counter, 0, sizeof(uint64_t)).wait();
                        staged = false;
                    }
                    if (!staged) {
                        if (!direct_t3 && !d_t3_stage)
                            d_t3_stage = s_malloc_host<T3PairingGpu>(
                                stats, t3_section_cap * sizeof(T3PairingGpu), "d_t3_stage(pinned T3)", q);
                        // A full accumulator still needs a valid address for a count-only launch.
                        auto* output = direct_t3 ? h_t3 + (remaining ? host_offset : 0) : d_t3_stage;
                        pass_count = match_bucket(output, t3_section_cap);
                    }
                    if (pass_count > t3_section_cap) {
                        throw std::runtime_error(
                            "T3 match (sub-section) bucket_id=" +
                            std::to_string(bucket_id) +
                            " produced " + std::to_string(pass_count) +
                            " pairs, bucket limit is " + std::to_string(t3_section_cap));
                    }
                    if (pass_count > remaining) {
                        throw std::runtime_error("T3 overflow (sub-section accumulation)");
                    }
                    if (staged && t3_spill)
                        t3_spill->write_from_device(staged_fragments, host_offset, pass_count);
                    else if (staged)
                        copy_table(h_t3 + host_offset, staged_fragments, pass_count).wait();
                    else if (t3_spill)
                        t3_spill->write_from_host(d_t3_stage, host_offset, pass_count);
                    else if (!direct_t3)
                        std::copy_n(d_t3_stage, pass_count, h_t3 + host_offset);
                    host_offset += pass_count;
                    q.memset(d_counter, 0, sizeof(uint64_t)).wait();
                }
            }
            if (d_mi_r_slice)    s_free(stats, d_mi_r_slice);
            if (d_xbits_r_slice) s_free(stats, d_xbits_r_slice);
            if (d_meta_r_slice)  s_free(stats, d_meta_r_slice);
            release_l();
        } else {
            // Matching increments the rotated section number modulo the
            // number of sections. Follow that cycle so the previous right
            // slice becomes the next left, loading only one new slice.
            auto section_size = [&](uint32_t section) {
                return h_t3_offsets[(section + 1) * num_match_keys] - h_t3_offsets[section * num_match_keys];
            };
            uint64_t capacity = 0;
            for (uint32_t s = 0; s < num_sections; ++s) {
                auto const r = matching_section_r(s, t3p.num_section_bits);
                capacity = std::max(capacity, section_size(s) + section_size(r));
            }
            // Alternate ends of one allocation. Unequal section sizes
            // cannot strand free space on the wrong side of the live slice.
            uint64_t* slices = nullptr;
            if (capacity) s_malloc(stats, slices, capacity * sizeof(uint64_t), "d_t3_meta_slices");
            uint32_t section_l = 0;
            uint64_t left = 0;
            if (section_size(section_l)) copy_table(slices, h_t2_meta, section_size(section_l)).wait();
            for (uint32_t pass = 0; pass < num_sections; ++pass) {
                uint32_t const section_r = matching_section_r(section_l, t3p.num_section_bits);
                uint64_t const section_l_row_start = h_t3_offsets[section_l * num_match_keys];
                uint64_t const section_r_row_start = h_t3_offsets[section_r * num_match_keys];
                uint64_t const right = left ? 0 : capacity - section_size(section_r);
                if (section_size(section_r))
                    copy_table(slices + right, h_t2_meta + section_r_row_start, section_size(section_r)).wait();
                if (!section_size(section_l) || !section_size(section_r)) {
                    left = right;
                    section_l = section_r;
                    continue;
                }

                for (uint32_t part = 0; part < parts; ++part) {
                    uint32_t const bucket_begin = section_l * num_match_keys + part * keys_per_part;
                    uint32_t const bucket_end = bucket_begin + keys_per_part;
                    launch_t3_match_section_pair_range(
                        cfg.plot_id.data(), t3p,
                        slices + left, section_l_row_start,
                        slices + right, section_r_row_start,
                        d_t2_xbits_sorted, d_t2_keys_merged, t2_count,
                        d_t3_stage, d_counter, stage_cap,
                        d_t3_match_temp, bucket_begin, bucket_end, q, d_targets);

                    uint64_t const pass_count = read_match_count(q, d_counter, "T3 match count");
                    if (pass_count > stage_cap) {
                        throw std::runtime_error(
                            "T3 match (sliced) section_l=" + std::to_string(section_l) +
                            " produced " + std::to_string(pass_count) +
                            " pairs, staging holds " + std::to_string(stage_cap) +
                            " (50% over uniform average).");
                    }
                    if (host_offset + pass_count > cap) {
                        throw std::runtime_error("T3 overflow (staged accumulation)");
                    }
                    if (t3_spill)
                        t3_spill->write_from_device(d_t3_stage, host_offset, pass_count);
                    else
                        copy_table(h_t3 + host_offset, d_t3_stage, pass_count).wait();
                    host_offset += pass_count;
                    q.memset(d_counter, 0, sizeof(uint64_t)).wait();
                }

                left = right;
                section_l = section_r;
            }
            s_free(stats, slices);
        }
        phases.end(p_t3);

        t3_count = host_offset;
        if (t3_count > cap) throw std::runtime_error("T3 overflow");

        // d_t2_meta_sorted is null in this path (never allocated) — skip
        // its s_free. Free everything else that was alive across T3 match.
        s_free(stats, d_t3_match_temp);
        if (scratch.tiny_mode) {
            s_free_host(stats, d_t3_stage, q);
            d_t3_stage = nullptr;
        } else {
            s_free(stats, d_t3_stage);
        }
        // Tiny: d_t2_xbits_sorted and d_t2_keys_merged are null (parked
        // on host pinned). Free the host buffers instead.
        if (scratch.tiny_mode) {
            // Tiny holds h_t2_xbits across T3 match — pinned, or (A2) on
            // disk. Either way this is its last reader; release the backing
            // now rather than at function exit, so the T3 sort below runs
            // without it. reset() drains the engine before unlinking.
            if (t2_xbits_spill) t2_xbits_spill.reset();
            else if (h_xbits_owned) s_free_host(stats, h_t2_xbits, q);
            h_t2_xbits = nullptr;
            if (h_keys_owned && !scratch.pool) s_free_host(stats, h_t2_keys_merged, q);
            h_t2_keys_merged = nullptr;
        } else {
            s_free(stats, d_t2_xbits_sorted);
            s_free(stats, d_t2_keys_merged);
        }

        // h_t2_meta was kept alive across T3 match for slicing; free now
        // that all section pairs have been H2D'd.
        if (t2_meta_spill) t2_meta_spill.reset();
        else if (h_t2_meta_owned) s_free_host(stats, h_t2_meta, q);
        h_t2_meta = nullptr;

        host_t3_input = reinterpret_cast<uint64_t*>(h_t3);
        owns_host_t3_input = h_t3_owned && !scratch.pool && !t3_spill;
    } else {
        uint64_t const t3_half_cap = compact_t3_park_entries(cap);

        T3PairingGpu* d_t3_stage    = nullptr;
        void*         d_t3_match_temp = nullptr;
        s_malloc(stats, d_t3_stage,      t3_half_cap * sizeof(T3PairingGpu), "d_t3_stage");
        s_malloc(stats, d_t3_match_temp, t3_temp_bytes,                     "d_t3_match_temp");

        // Only the first pass needs host or spill storage.
        bool const h_t3_owned   = (scratch.h_t3 == nullptr);
        bool const h_t3_spilled = h_t3_owned && scratch.spill.h_t3;
        T3PairingGpu* h_t3 = nullptr;
        if (h_t3_spilled) {
            t3_spill = std::make_unique<SpillBuffer>(
                ensure_spill_engine(), sizeof(T3PairingGpu), t3_half_cap);
            static std::atomic<bool> said{false};
            if (spill_announce(scratch.quiet, said))
                std::fprintf(stderr,
                    "[spill] h_t3 -> disk %s (shared 64 MiB staging, %.2f GiB spilled)\n",
                    t3_spill->file.path().c_str(),
                    t3_half_cap * sizeof(T3PairingGpu) / 1073741824.0);
        } else if (h_t3_owned) {
            h_t3 = scratch.pool
                ? scratch.pool->acquire_as<T3PairingGpu>("h_t3", t3_half_cap, q)
                : s_malloc_host<T3PairingGpu>(stats, t3_half_cap * sizeof(T3PairingGpu),
                                              "h_t3", q);
        } else {
            h_t3 = reinterpret_cast<T3PairingGpu*>(scratch.h_t3);
        }
        if (!h_t3 && !t3_spill) throw std::runtime_error("sycl::malloc_host(h_t3) failed");

        // Compute bucket + fine-bucket offsets once; both match passes
        // share them. Also zeroes d_counter.
        launch_t3_match_prepare(cfg.plot_id.data(), t3p,
                                d_t2_keys_merged, t2_count,
                                d_counter, d_t3_match_temp, &t3_temp_bytes, q);

        uint32_t const t3_num_buckets =
            (1u << t3p.num_section_bits) * (1u << t3p.num_match_key_bits);
        uint32_t const t3_bucket_mid = t3_num_buckets / 2;

        auto run_t3_pass = [&](uint32_t bucket_begin, uint32_t bucket_end) -> uint64_t
        {
            launch_t3_match_range(cfg.plot_id.data(), t3p,
                                  d_t2_meta_sorted, d_t2_xbits_sorted,
                                  d_t2_keys_merged, t2_count,
                                  d_t3_stage, d_counter, t3_half_cap,
                                  d_t3_match_temp, bucket_begin, bucket_end, q, nullptr, d_targets);
            uint64_t const pass_count = read_match_count(q, d_counter, "T3 match count");
            if (pass_count > t3_half_cap) {
                throw std::runtime_error(
                    "T3 match pass overflow: bucket range [" +
                    std::to_string(bucket_begin) + "," + std::to_string(bucket_end) +
                    ") produced " + std::to_string(pass_count) +
                    " pairs, staging holds " + std::to_string(t3_half_cap) +
                    ". Lower N or widen staging.");
            }
            return pass_count;
        };

        int p_t3 = phases.begin("T3 match + Feistel");
        uint64_t const prefix = run_t3_pass(0, t3_bucket_mid);
        if (t3_spill) t3_spill->write_from_device(d_t3_stage, 0, prefix);
        else if (prefix) copy_table(h_t3, d_t3_stage, prefix).wait();
        q.memset(d_counter, 0, sizeof(uint64_t)).wait();
        uint64_t const tail = run_t3_pass(t3_bucket_mid, t3_num_buckets);
        phases.end(p_t3);

        if (tail > cap - prefix) throw std::runtime_error("T3 overflow (staged accumulation)");
        t3_count = prefix + tail;
        static_assert(sizeof(T3PairingGpu) == sizeof(*d_t2_meta_sorted));
        d_t3 = reinterpret_cast<T3PairingGpu*>(std::exchange(d_t2_meta_sorted, nullptr));
        if (tail) q.memcpy(d_t3 + prefix, d_t3_stage, tail * sizeof(*d_t3)).wait_and_throw();
        s_free(stats, d_t3_match_temp);
        s_free(stats, d_t3_stage);
        s_free(stats, d_t2_xbits_sorted);
        s_free(stats, d_t2_keys_merged);

        if (t3_spill) {
            t3_spill->read_to_device(d_t3, 0, prefix);
            t3_spill.reset();
        } else {
            if (prefix) copy_table(d_t3, h_t3, prefix).wait();
            if (h_t3_owned && !scratch.pool) s_free_host(stats, h_t3, q);
        }
    }

    if (t3_use_full_cap && !d_t3) {
        s_malloc(stats, d_t3, cap * sizeof(T3PairingGpu), "d_t3");
        if (t3_spill) {
            t3_spill->read_to_device(d_t3, 0, t3_count);
            t3_spill.reset();
        } else {
            copy_table(reinterpret_cast<uint64_t*>(d_t3), host_t3_input, t3_count).wait();
            if (owns_host_t3_input) s_free_host(stats, host_t3_input, q);
        }
    }

    // ---------- Phase T3 sort ----------
    // Plain and Compact sort on the device. A tiled sort merges its runs
    // on the host; keep that result at its destination through the writer.
    stats.phase = "T3 sort";
    auto* d_frags_in = reinterpret_cast<uint64_t*>(d_t3);
    uint64_t* d_frags_out = nullptr;
    uint64_t* h_frags = nullptr;
    uint64_t* owned_frags = nullptr;
    std::unique_ptr<pos2gpu::TempFile> frags_spill_file;
    bool merged_in_pageable_output = false;

    if (scratch.share_writer_slot) {
        alternate_slot_request = std::chrono::steady_clock::now();
    } else if (acquire_output) {
        auto const slot = acquire_output();
        if (slot.empty()) throw std::runtime_error("empty streaming output slot");
        pinned_dst = slot.data();
        pinned_capacity = slot.size();
    }
    if (pinned_dst && pinned_capacity < t3_count) {
        throw std::runtime_error("run_gpu_pipeline_streaming: pinned_capacity " +
            std::to_string(pinned_capacity) + " < t3_count " + std::to_string(t3_count));
    }

    bool const direct_writer = t3_use_full_cap && !sink && pinned_dst &&
                               unified_writer(q) && host_accessible(q, pinned_dst);
    if (t3_use_full_cap) {
        size_t t3_sort_bytes = 0;
        launch_sort_keys_u64(
            nullptr, t3_sort_bytes,
            static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
            cap, 0, 2 * cfg.k, q);

        s_malloc(stats, d_frags_out,    cap * sizeof(uint64_t), "d_frags_out");
        s_malloc(stats, d_sort_scratch, t3_sort_bytes,          "d_sort_scratch(t3)");

        int p_t3_sort = phases.begin("T3 sort");
        if (direct_writer)
            launch_sort_keys_u64(d_sort_scratch, t3_sort_bytes, d_frags_in, pinned_dst,
                                 t3_count, 0, 2 * cfg.k, q, d_frags_out);
        else
            launch_sort_fragment_buffers(d_sort_scratch, t3_sort_bytes,
                                         d_frags_in, d_frags_out, t3_count, 2 * cfg.k, q);
        phases.end(p_t3_sort);

        // The original T3 allocation can now be the result. Release
        // the spare buffer by its current role, not its original name.
        if (!sink || !sink->consume_device) s_free(stats, d_frags_in);
        s_free(stats, d_sort_scratch);
    } else {
        // Prefer independent key ranges. Keep fixed-size runs for skew or spill.
        constexpr int max_tiles = 4;
        int tiles = max_tiles;
        if (scratch.reuse_fragment_storage) {
            if ((!pageable_output && !pinned_dst && !host_t3_input) || !scratch.h_meta || scratch.spill.h_frags)
                throw std::logic_error("fragment merge requires the reserved metadata and output buffers");
            // Two half-table sorts remove a merge pass. Only enlarge the
            // tiles inside a vacant, already admitted device workspace.
            if (stats.workspace && stats.sizes.empty()) {
                auto const half = (cap + 1) / 2;
                size_t bytes = 0;
                launch_sort_keys_u64(nullptr, bytes, static_cast<uint64_t*>(nullptr),
                                     static_cast<uint64_t*>(nullptr), half, 0, 2 * cfg.k, q);
                auto const aligned = (half * sizeof(uint64_t) + 255) & ~size_t(255);
                if (vram_fits(stats.workspace_bytes, aligned * 2, bytes)) tiles = 2;
            }
        }
        uint64_t const tile_max = (cap + tiles - 1) / tiles;
        std::array<uint64_t, max_tiles + 1> t3_offsets{};
        auto* const bands = scratch.reuse_fragment_storage ? scratch.h_meta :
                            scratch.reuse_tiny_metadata ? scratch.h_t2_meta : nullptr;
        auto const runs = std::span(t3_offsets).first(tiles + 1);
        bool partitioned = false;
        if (bands && !t3_spill) {
            int p_partition = phases.begin("T3 partition");
            partitioned = detail::partition_fragments(cfg, host_t3_input, t3_count, bands, runs, tile_max);
            phases.end(p_partition);
        }
        int const sort_bits = 2 * cfg.k - (partitioned ? (tiles == 4 ? 2 : 1) : 0);
        if (!partitioned) {
            for (int i = 0; i < tiles; ++i)
                t3_offsets[i + 1] = std::min(t3_offsets[i] + tile_max, t3_count);
        }

        size_t t3_tile_sort_bytes = 0;
        launch_sort_keys_u64(
            nullptr, t3_tile_sort_bytes,
            static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
            tile_max, 0, sort_bits, q);

        uint64_t* d_frags_out_tile     = nullptr;
        uint64_t* d_frags_in_tile      = nullptr;
        void*     d_sort_scratch_tile  = nullptr;
        s_malloc(stats, d_frags_out_tile,    tile_max * sizeof(uint64_t), "d_frags_out_tile");
        s_malloc(stats, d_frags_in_tile,     tile_max * sizeof(uint64_t), "d_frags_in_tile");
        s_malloc(stats, d_sort_scratch_tile, t3_tile_sort_bytes,          "d_sort_scratch(t3_tile)");

        if (!scratch.tiny_mode && scratch.spill.h_frags) {
            // ~2 GiB pageable, file-backed merge target. Device transfers
            // use the existing spill windows; only CPU code touches the
            // mapping, whose pages remain reclaimable under pressure.
            frags_spill_file = std::make_unique<pos2gpu::TempFile>();
            h_frags = static_cast<uint64_t*>(
                frags_spill_file->map(cap * sizeof(uint64_t)));
            static std::atomic<bool> said{false};
            if (spill_announce(scratch.quiet, said))
                std::fprintf(stderr,
                    "[spill] h_frags -> mmap %s (pageable, %.2f GiB file-backed)\n",
                    frags_spill_file->path().c_str(),
                    double(cap) * sizeof(uint64_t) / 1073741824.0);
        } else if (pageable_output) {
            // The writer's admitted slot can hold all sorted runs. Its
            // bounded device-transfer window also works on affected HIP cards.
            merged_in_pageable_output = true;
        } else if (pinned_dst) {
            h_frags = pinned_dst;
        } else if (host_t3_input) {
            // Each tile has finished uploading before its sorted run replaces it.
            h_frags = host_t3_input;
        } else {
            owned_frags = s_malloc_host<uint64_t>(stats, cap * sizeof(uint64_t), "h_frags", q);
            h_frags = owned_frags;
        }

        PendingTransfers const transfers{q, overlap_tiles && !t3_spill && !merged_in_pageable_output && !frags_spill_file};
        bool const direct_tiles = !transfers.overlap && !merged_in_pageable_output && !frags_spill_file &&
                                  unified_writer(q) && host_accessible(q, h_frags);
        int p_t3_sort = phases.begin("T3 sort");
        for (int t = 0; t < tiles; ++t) {
            uint64_t const tile_off = t3_offsets[t];
            uint64_t const tile_n   = t3_offsets[t + 1] - tile_off;
            if (tile_n == 0) continue;

            if (t3_spill) {
                t3_spill->read_to_device(d_frags_in_tile, tile_off, tile_n);
            } else {
                auto upload = copy_table(d_frags_in_tile, (partitioned ? bands : host_t3_input) + tile_off, tile_n);
                if (transfers.overlap) transfers.finish();
                else upload.wait();
            }
            if (direct_tiles) {
                // This run has finished uploading. The final pass can now
                // replace it in shared memory without touching the next run.
                launch_sort_keys_u64(d_sort_scratch_tile, t3_tile_sort_bytes, d_frags_in_tile,
                                     h_frags + tile_off, tile_n, 0, sort_bits, q, d_frags_out_tile);
                continue;
            }
            // The next upload always targets the spare buffer, even when
            // the sort finished in its original input and swapped the roles.
            launch_sort_fragment_buffers(
                d_sort_scratch_tile, t3_tile_sort_bytes,
                d_frags_in_tile, d_frags_out_tile,
                tile_n, sort_bits, q);
            if (transfers.overlap) {
                transfers.finish();
                q.memcpy(h_frags + tile_off, d_frags_out_tile, tile_n * sizeof(uint64_t));
            } else if (merged_in_pageable_output)
                drain_fragment_sink(q, d_frags_out_tile, tile_n, false, *sink);
            else if (scratch.share_writer_slot && GpuWriterWindow::bytes_for(cfg.k, tier))
                copy_pinned_fragments(q, h_frags + tile_off, d_frags_out_tile, tile_n, cfg.k, tier);
            else if (frags_spill_file)
                ensure_spill_engine().copy_to_mapped(
                    h_frags + tile_off, d_frags_out_tile,
                    tile_n * sizeof(uint64_t));
            else
                copy_table(h_frags + tile_off, d_frags_out_tile, tile_n).wait();
        }
        if (direct_tiles) {
            sycl_backend::finish_queue(q);
            check_gpu_output("shared fragment runs");
        } else transfers.finish();
        phases.end(p_t3_sort);

        if (merged_in_pageable_output) {
            auto& output = pageable_output->get();
            if (output.size() != t3_count)
                throw std::runtime_error("incomplete GPU fragment runs before host merge");
            h_frags = output.data();
        }
        s_free(stats, d_frags_out_tile);
        s_free(stats, d_frags_in_tile);
        s_free(stats, d_sort_scratch_tile);
        t3_spill.reset();
        if (owns_host_t3_input) {
            if (h_frags == host_t3_input) owned_frags = host_t3_input;
            else s_free_host(stats, host_t3_input, q);
        }

        if (!partitioned) {
            int p_t3_merge = phases.begin("T3 merge");
            auto* workspace = bands ? bands : tiny_workspace;
            detail::merge_fragment_runs(cfg, h_frags, workspace, runs);
            phases.end(p_t3_merge);
        }
    }

    // Tiled callers may have merged directly in the writer's slot or in a
    // file-backed mapping. A unified writer already has the final scatter.
    stats.phase = !t3_use_full_cap || direct_writer ? "host fragment handoff" :
                  !sink ? "D2H copy T3 fragments (pinned)" :
                  sink->consume_device ? "T3 device fragment sink" : "T3 host fragment sink";
    GpuPipelineResult result;
    result.alternate_slot_request = alternate_slot_request;
    result.t1_count = t1_count;
    result.t2_count = t2_count;
    result.t3_count = t3_count;

    int p_d2h = phases.begin(stats.phase);
    if (sink && sink->consume_device && t3_use_full_cap) {
        sycl_backend::finish_queue(q);
        sink->drain_device({d_frags_out, cap}, t3_count, {d_frags_in, cap});
        s_free(stats, d_frags_in);
    } else if (sink) {
        if (!merged_in_pageable_output) {
            auto* source = t3_use_full_cap ? d_frags_out : h_frags;
            drain_fragment_sink(q, source, t3_count, !t3_use_full_cap, *sink);
        }
    } else if (t3_count > 0) {
        if (pinned_dst) {
            if (t3_use_full_cap && !direct_writer)
                copy_pinned_fragments(q, pinned_dst, d_frags_out, t3_count, cfg.k, tier);
            else if (!t3_use_full_cap && h_frags != pinned_dst)
                std::copy_n(h_frags, t3_count, pinned_dst);
            result.external_fragments_ptr = pinned_dst;
            result.external_fragments_count = t3_count;
        } else if (!t3_use_full_cap) {
            result.t3_fragments_storage.assign(h_frags, h_frags + t3_count);
        } else {
            uint64_t* h_pinned = s_malloc_host<uint64_t>(
                stats, sizeof(uint64_t) * t3_count, "h_pinned(d2h)", q);
            copy_pinned_fragments(q, h_pinned, d_frags_out, t3_count, cfg.k, tier);
            q.wait();
            result.t3_fragments_storage.assign(h_pinned, h_pinned + t3_count);
            s_free_host(stats, h_pinned, q);
        }
    }
    if (!sink) {
        sycl_backend::finish_queue(q);
        check_gpu_output("final fragment transfer to the writer");
    }
    phases.end(p_d2h);

    if (owned_frags) s_free_host(stats, owned_frags, q);
    s_free(stats, d_frags_out);
    s_free(stats, d_counter);

    if (stats.verbose) {
        std::fprintf(stderr,
            "[streaming] k=%d strength=%d  peak device VRAM = %.2f MB\n",
            cfg.k, cfg.strength, stats.peak / 1048576.0);
    }
    phases.report();
    if (spill_engine) {
        spill_engine->drain();
        result.spill_bytes = spill_engine->bytes_written.load() + spill_engine->bytes_read.load();
        result.spill_busy_seconds = spill_engine->busy_seconds;
        result.spill_wait_seconds = spill_engine->blocked_ns * 1e-9;
    }
    return result;
}

} // namespace (anon — streaming impl)

void replay::generate(GpuPipelineConfig const& cfg, Plan plan, Receive const& receive,
                      std::function<void()> const& check)
{
    if (!plot_format::k28_layout(cfg.k) || cfg.testnet) throw std::invalid_argument("GPU replay requires k28");
    validate_plot_parameters(cfg.k, cfg.strength);
    auto& worker = sycl_backend::queue();
    auto const device = worker.get_device();
    ActiveGpuOutput active(sycl_backend::backend_name(device.get_backend()));
    sycl_backend::set_twophase_budget(worker, 0);
    StreamingStats stats;
    stats.cap = resident::replay::peak(cfg.strength, plan);
    stats.verbose = plot_runtime_options().gpu_trace;
    auto const mem = query_device_memory();
    if (!vram_fits(mem.free_bytes, stats.cap, vram_safety_margin()))
        throw InsufficientVramError("Not enough free VRAM for k28 replay with the safety buffer");
    resident::replay::Buffers buffers(cfg.strength, plan,
        [&](auto*& ptr, size_t n, char const* name) { s_malloc(stats, ptr, n, name); });
    // Repeated replay submissions on the shared HIP queue retain host
    // memory across plots. Give each plot its own ordered queue in the
    // same context so the runtime can retire its work before the next one.
    sycl_backend::QueuePtr ordered;
    if (device.get_backend() == sycl::backend::hip)
        ordered = sycl_backend::make_queue(worker.get_context(), device, sycl_backend::queue_error_handler(device),
                                           sycl::property::queue::in_order{});
    auto& q = ordered ? *ordered : worker;
    PipelinePhases phases{q, cfg.profile || plot_runtime_options().phase_timing};
    ResidentDevice gpu{cfg, q, phases, buffers.counter, buffers.index, buffers.index_size, resident_index_prefix(cfg.strength)};
    gpu.retire_pass_queue = ordered && (plan.pass_count() > 1 || plan.sliced() || plan.windowed());
    gpu.prefix_only = plan.prefix_only;
    gpu.sort_offset = std::max(gpu.prefix, resident::replay::sort_reuse(plan));
    // Keep the same host-access boundary as ordinary Tiny. Replay kernels
    // only use device pointers, so staging requires no extra device run.
    if (plan.stage_host) {
        auto* window = s_malloc_host<uint64_t>(stats, resident::run_window_bytes, "h_replay_transfer", q);
        gpu.transfer = {window, &stats.sizes, nullptr};
    }
    auto const validate = [&](uint64_t n) { validate_t1_count(n, cfg.k, q); };
    {
        PendingTransfers const pending{q};
        if (plan.windowed()) resident::replay::window::generate(gpu, buffers, receive, check, validate);
        else resident::replay::generate(gpu, buffers, receive, check, validate);
        sycl_backend::finish_queue(q);
    }
    ordered.reset(); // Queue destruction can deliver asynchronous errors.
    check_gpu_output("k28 replay");
    phases.report();
}

uint64_t* streaming_alloc_pinned_uint64(size_t count)
{
    // The host RAM reserve check throws. A driver refusal can still
    // return null for callers that support a fallback.
    return static_cast<uint64_t*>(
        allocate_streaming_host(count * sizeof(uint64_t), "streaming pinned u64", sycl_backend::queue()));
}

uint32_t* streaming_alloc_pinned_uint32(size_t count)
{
    return static_cast<uint32_t*>(
        allocate_streaming_host(count * sizeof(uint32_t), "streaming pinned u32", sycl_backend::queue()));
}

uint64_t twophase_bytes_held()
{
    return sycl_backend::twophase_bytes_held(sycl_backend::queue());
}

void streaming_free_pinned_uint32(uint32_t* ptr)
{
    if (ptr) sycl::free(pos2gpu::host_guard_disarm(ptr, "free pinned u32"),
                        sycl_backend::queue());
}

void streaming_free_pinned_uint64(uint64_t* ptr)
{
    if (ptr) sycl::free(pos2gpu::host_guard_disarm(ptr, "free pinned u64"),
                        sycl_backend::queue());
}

void streaming_host_guard_check(char const* where)
{
    pos2gpu::host_guard_check(where);
}

void bind_current_device(int device_id)
{
    sycl_backend::set_current_device_id(device_id);
}

int gpu_device_count()
{
    try {
        return sycl_backend::get_gpu_device_count();
    } catch (...) {
        return 0;
    }
}

} // namespace pos2gpu
