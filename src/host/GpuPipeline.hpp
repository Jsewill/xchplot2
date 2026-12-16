// GpuPipeline.hpp — host-only API for running the full Xs → T1 → T2 → T3
// pipeline on the GPU. Returns the sorted ProofFragment stream that
// PlotFile::writeData expects.
//
// Two entry points:
//   run_gpu_pipeline(cfg)        — allocates all device buffers per call.
//                                  Simplest for one-shot plotting.
//   run_gpu_pipeline(cfg, pool)  — reuses caller-owned buffers. Use for
//                                  batch plotting to amortise the ~2.4 s
//                                  of cudaMalloc / cudaMallocHost overhead
//                                  across all plots.
//
// Implementation in src/host/GpuPipeline.cu (CUDA TU). This header is
// intentionally CUDA-free so plain .cpp consumers (GpuPlotter.cpp,
// xchplot2/main.cpp) can include it without dragging in nvcc.

#pragma once

#include "gpu/AsyncErrorLog.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pos2gpu {

struct GpuBufferPool;
enum class StreamingTier;
class  HostPinnedPool;

// Optional match allocations for the currently bound device. Workers
// need the same thresholds as the kernels when their VRAM grant changes.
struct GpuMatchPlan {
    uint64_t match_bytes = 0;
    uint64_t staged_bytes = 0;
    uint64_t staging_words = 0;
    bool direct_sort = false;
    bool indexed = false;
};

GpuMatchPlan gpu_match_plan(int k, int strength, uint64_t capacity, std::string_view tier);

struct GpuPipelineConfig {
    std::array<uint8_t, 32> plot_id{};
    int k = 28;
    int strength = 2;
    bool testnet = false;
    bool profile = false;   // print per-phase cudaEvent timing breakdown to stderr
    // Optional application host-compute cap for streaming host sorts.
    // Zero uses the phase's default parallelism.
    unsigned host_threads = 0;
    // Group construction shares these permits with active destination writers.
    // The scheduler can reduce the requested lane count before work is split.
    std::function<std::shared_ptr<void>(unsigned&)> reserve_host_threads;

    // Optional device memory for a direct target index or two-phase
    // candidates. The caller grants at most (free - peak - safety margin).
    // With a zero grant, the matcher uses only the tier's own workspace.
    uint64_t twophase_budget_bytes = 0;
};

// T3 fragment ownership depends on which overload produced this result.
//   run_gpu_pipeline(cfg)                        — t3_fragments_storage owns.
//   run_gpu_pipeline(cfg, pool, pinned_index)    — external_fragments_ptr
//       borrows pool.h_pinned_t3[pinned_index]; valid until producer reuses
//       that pinned slot for a subsequent plot.
// Consumers should prefer fragments() which hides the distinction.
struct GpuPipelineResult {
    std::vector<uint64_t> t3_fragments_storage;          // one-shot path
    uint64_t const*       external_fragments_ptr   = nullptr;  // pool path
    size_t                external_fragments_count = 0;

    std::span<uint64_t const> fragments() const noexcept
    {
        if (!t3_fragments_storage.empty()) {
            return {t3_fragments_storage.data(), t3_fragments_storage.size()};
        }
        return {external_fragments_ptr, external_fragments_count};
    }

    uint64_t t1_count = 0;
    uint64_t t2_count = 0;
    uint64_t t3_count = 0;

    // Time and traffic in the spill engine during this generation.
    uint64_t spill_bytes = 0;
    double spill_busy_seconds = 0, spill_wait_seconds = 0;
    // When a Tiny or Pinned batch could use the other writer layout,
    // record where that layout would have requested its output slot.
    std::chrono::steady_clock::time_point alternate_slot_request{};
};

// A match count or bucket offset is used to size buffers and index them.
// Finish its transfer and dispatch pending backend errors before using it.
template<class Finish>
void finish_match_readback(char const* what, Finish finish)
{
    finish();
    if (auto const n = async_error_count()) {
        auto message = std::string(what) + " readback failed after " + std::to_string(n) +
            " asynchronous backend error(s). First error: " + first_async_error();
        auto const loss = async_device_loss();
        if (!loss.empty()) {
            message += "\nDevice loss: " + loss;
            if (lost_gpu_backend(loss) == "level_zero")
                message += "\nOn Linux, check the xe or i915 kernel log for an engine reset.";
        }
        throw std::runtime_error(message);
    }
}

// Bounded handoff for CPU consumers of sorted GPU fragments.
// The caller owns a pinned transfer allocation and consumes each tile
// synchronously before its window is reused. Device drains split the allocation
// into alternating windows so the next transfer can overlap CPU consumption.
// Tiles arrive in canonical fragment order;
// total_count is constant across callbacks, including an empty callback when no
// fragments were produced. Exceptions from consume propagate to the caller.
// Sink overloads return counts only: result.fragments() is empty. Existing
// host-sort tiers still need their full-size merge buffer internally. Streaming
// sink calls must not stop at an intermediate table boundary.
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
// still being drained. acquire runs once immediately before final T3 sort; it
// must finish the destination's previous consumer before returning. The caller
// owns this non-aliasing device allocation and its VRAM admission. The pipeline
// finishes every write before returning counts, with no host fragments. A later
// pipeline may reuse its pool while the caller drains this destination.
struct GpuDeviceFragmentOutput {
    void* context = nullptr;
    std::span<uint64_t> (*acquire)(void* context, uint64_t count) = nullptr;

    void validate() const
    {
        if (!acquire)
            throw std::invalid_argument("GPU device output requires a destination callback");
    }
    std::span<uint64_t> destination(uint64_t count) const
    {
        validate();
        auto const result = acquire(context, count);
        if (!result.data() || result.size() < count)
            throw std::runtime_error("GPU device output destination is smaller than the fragment count");
        return result.first(count);
    }
};

// One-shot path: a transient pool with an owned result. Only the output
// vector needs to survive after the pool and any transfer window retire.
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg);

// Batch path: runs the pipeline writing into pool.h_pinned_t3[pinned_index]
// and returns a borrowing result. The consumer must process the fragments
// before the producer reuses the same pinned_index for a future plot.
//
// `pool` must have been sized with the same (k, strength, testnet) as cfg —
// otherwise throws.
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   int pinned_index,
                                   std::function<void()> const& acquire_pinned = {});
// Acquire a pool slot just before the final sort on unified devices or
// before the subsequent transfer when the device needs a separate copy.
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   std::function<int()> const& acquire_pinned);
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   GpuFragmentSink const& sink);
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   GpuDeviceFragmentOutput const& output);

// Streaming path: per-phase cudaMalloc / cudaFree instead of a persistent
// pool. Targets GPUs where the full pool (~15 GB at k=28) will not fit.
//
// Two overloads:
//   run_gpu_pipeline_streaming(cfg)
//     Allocates an internal pinned staging buffer for the final D2H,
//     copies fragments into an owning std::vector, frees the pinned
//     buffer. Self-contained result. Simplest for one-shot callers.
//
//   run_gpu_pipeline_streaming(cfg, pinned_dst, pinned_capacity)
//     Caller supplies a pinned host buffer (size ≥ cap × sizeof(uint64_t))
//     that the pipeline uses as the D2H target. Result borrows into
//     pinned_dst via external_fragments_ptr; caller must not overwrite
//     pinned_dst while the consumer is still reading it. Use this from
//     BatchPlotter's streaming fallback to amortise the ~600 ms
//     cudaMallocHost cost across plots and double-buffer D2H with the
//     FSE consumer thread the same way the pool path does.
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg);
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             uint64_t* pinned_dst,
                                             size_t    pinned_capacity);

// Caller-provided pinned-host scratch buffers for the streaming path.
// Allocate once per batch in BatchPlotter, reuse across all plots —
// avoids paying the ~300–600 ms sycl::malloc_host cost per plot per
// buffer on NVIDIA (measured as the dominant per-plot overhead in
// stages 4b-4e streaming runs). Lifetime analysis shows that phases
// using these buffers do not overlap, so two pairs can share a single
// allocation each:
//   h_meta        (cap × u64): Minimal Xs pack → T1 meta park → T2 meta park
//   h_keys_merged (cap × u32): T1 keys_merged park → T2 keys_merged park
//   h_t2_xbits    (cap × u32): T2 xbits park (distinct)
//   h_t3          (u64): T3 staging, half-cap in Compact and full-cap in Minimal/Tiny
//
// Any field left nullptr makes the streaming pipeline allocate-on-
// demand for that buffer (one-shot `test` mode). A fully-populated
// StreamingPinnedScratch saves all 6 sycl::malloc_host calls per plot.
struct StreamingPinnedScratch {
    void set_tier(StreamingTier tier);
    uint64_t* h_meta         = nullptr;
    uint32_t* h_keys_merged  = nullptr;
    uint32_t* h_t2_xbits     = nullptr;
    uint64_t* h_t3           = nullptr;  // reinterpreted as T3PairingGpu*

    // Optional T2-sorted-meta buffer (distinct from h_meta). When the
    // caller provides h_meta as a single buffer, the streaming pipeline
    // historically reused it for both T1 sorted meta (input) and T2
    // sorted meta (output). In tiny mode, T2 match's per-pass loop
    // reads h_t1_meta WHILE D2H'ing T2 output to the same buffer; at
    // small k the cumulative D2H extent reaches the next section's
    // input range and corrupts the read. h_t2_meta lets the caller
    // provide a separate destination so T1 input and T2 output never
    // alias. nullptr falls back to a per-plot allocation in tiny mode
    // (so the bug is fixed for all callers, with the per-plot alloc
    // overhead avoidable by setting this field). Compact / plain
    // modes are unaffected — they don't read h_t1_meta during T2 match.
    uint64_t* h_t2_meta      = nullptr;

    // Plain mode: skip all parks and use single-pass T2 match. Higher
    // peak (~7.3 GB at k=28) than compact (~5.2 GB) but ~400 ms/plot
    // faster because there are no PCIe round-trips for T1 meta / T1
    // keys_merged / T2 meta / T2 xbits / T2 keys_merged parks. The
    // BatchPlotter picks this tier when free VRAM fits the plain peak
    // but not the pool (12-14 GB cards). When true, the h_* pointers
    // above are ignored — plain mode does not park anything.
    bool plain_mode          = false;

    // Base number of T2 output tiles. Compact uses two. Minimal uses
    // at least sixteen at k28, with extra capacity for uneven buckets.
    // Must be a power of 2 in [2, t2_num_buckets] — at k=28 strength=2
    // that's [2, 16]. BatchPlotter's tier selection sets it.
    int t2_tile_count        = 2;

    // A full metadata gather needs input and output (8 bytes each)
    // plus row indices (4 bytes). Minimal gathers directly to host
    // memory or in tiles (at least eight at k28). T2 then replaces
    // the indices with sorted X-bits. Plain and Compact use one tile.
    int gather_tile_count    = 1;

    // Tiny tier (host-park-everything-across-T3-match). Builds on
    // minimal: same N=4 sort-gather tiling and N=8 T2-match staging,
    // PLUS d_t2_xbits_sorted and d_t2_keys_merged stay parked on host
    // pinned memory across T3 match. T3 match runs per-section with
    // fully-sliced reads (meta + xbits + mi all sliced) via
    // launch_t3_match_section_pair_split_range. Drops T3 match peak
    // from minimal's ~3380 MB to ~1300 MB at k=28 — fits 2 GB cards.
    // Cost: two extra cap-sized PCIe round-trips (D2H xbits/keys after
    // sort, and per-section H2D slices into T3 match) on top of
    // minimal's already-elevated PCIe traffic. Requires plain_mode==
    // false and gather_tile_count > 1 (i.e., the minimal-path
    // prerequisites). Tiny and Pinned both use this path.
    bool tiny_mode           = false;

    // The manual Pinned tier uses the Tiny pipeline. Keep its identity for
    // reporting and its distinct device working-set allowance.
    bool pinned_mode         = false;

    // Phase 2 (pipeline-parallel pooled VRAM) split fields. The
    // streaming pipeline normally runs Xs → T1 → T2 → T3 → write end-
    // to-end. To split the work across two GPUs, the first GPU runs
    // through T2 sort and parks the sorted T2 output on host pinned;
    // the second GPU starts at T3 match using those host buffers as
    // input.
    //
    // stop_after_t2_sort: when true, the streaming pipeline runs the
    //   first half (Xs / T1 / T2) and returns immediately after T2
    //   sort completes. The result struct's t2_count is the surviving
    //   count of T2 entries; t1_count is also populated. t3_count is
    //   0 and result.fragments() returns an empty span. The caller
    //   takes ownership of h_meta / h_t2_xbits / h_keys_merged (they
    //   hold the sorted T2 outputs). The h_t3 scratch is unused in
    //   this mode. Implies plain_mode==false (the first-half/second-
    //   half handoff requires the host-pinned park machinery).
    //
    // start_at_t3_match: when true, the streaming pipeline skips the
    //   Xs / T1 / T2 phases entirely and starts at T3 match. The
    //   caller MUST populate t2_count_in (count of valid entries in
    //   the T2 buffers) and provide h_meta / h_t2_xbits /
    //   h_keys_merged with that many sorted T2 entries. The caller
    //   retains ownership of those buffers; this entry point will not
    //   free them.
    //
    // The two flags are mutually exclusive — set exactly one for
    // Phase 2 splits, or leave both false for the existing
    // single-GPU full-pipeline behaviour.
    bool     stop_after_t2_sort = false;
    bool     start_at_t3_match  = false;
    uint64_t t2_count_in        = 0;
    uint64_t t1_count_in        = 0;

    // Phase 2.2 split BEFORE T2 match (in addition to the existing
    // T2-sort pair around the T2 boundary).
    //
    // stop_after_t1_sort: when true, run Xs / T1 / T1 sort, then return
    //   immediately. result.t1_count is set; t2_count and t3_count are
    //   0. Caller-provided h_meta and h_keys_merged hold sorted T1
    //   metadata and match_info; caller retains ownership.
    //
    // start_at_t2_match: when true, skip Xs / T1 entirely and start at
    //   T2 match. Caller MUST populate t1_count_in plus h_meta (sorted
    //   T1 meta) and h_keys_merged (sorted T1 match_info). Caller
    //   retains ownership of those buffers.
    //
    // Both flags require minimal or tiny tier (gather_tile_count > 1).
    // Tiny: T2 match reads h_t1_meta + h_t1_keys_merged directly per
    //   section, no device-side rehydration needed.
    // Minimal: T2 match consumes d_t1_meta_sorted + d_t1_keys_merged
    //   on device. The start_at_t2_match prelude allocates and H2Ds
    //   them from caller's h_meta + h_keys_merged.
    // Plain/compact don't surface T1 sorted outputs to host pinned in
    // a state the caller can hand off; not supported by this boundary.
    //
    // Mutual exclusion: at most one stop_after_* and one start_at_*
    // per call. start_at_t2_match cannot combine with start_at_t3_match.
    bool     stop_after_t1_sort = false;
    bool     start_at_t2_match  = false;

    // Phase 2.5a: skip the minimal-tier T3 sort tile-merge when the
    // device has VRAM headroom. The default minimal/tiny T3 sort
    // splits the cap-sized fragment array into two half-cap tiles,
    // sorts each on device, D2H's both to host pinned, std::inplace_
    // merges on CPU (single-threaded, 1-3 s for 268M u64 at k=28),
    // then H2D's the merged result back to d_frags_out. This bounds
    // T3 sort peak to ~3.15 GB at k=28 — good for sub-5 GB cards,
    // bad for everyone else.
    //
    // When this flag is set, T3 sort takes the !t1_match_sliced
    // "fast path" instead: full-cap d_t3 input + full-cap d_frags_out
    // output + CUB sort scratch (peak ~4.2 GB at k=28), single CUB
    // launch, no host merge. Drops T3 sort wall from ~3-6 s back to
    // ~200-500 ms in pipelined-batch mode (the host merge was the
    // dominant overhead under PCIe contention).
    //
    // Only honoured when the caller has confirmed the device fits;
    // the streaming pipeline does not auto-detect — set it from
    // BatchPlotter / orchestrator based on per-device VRAM.
    bool     t3_sort_full_cap   = false;

    // The caller owns a full-cap h_meta and a separate output or T3 slot.
    // Minimal can omit h_keys_merged and h_t2_xbits when a full h_t3
    // and pool are supplied. It borrows both halves of h_t3 until T3.
    // After T3 reads the last metadata slice, merge between those buffers.
    bool reuse_fragment_storage = false;
    // Zero for the ordinary layout. Otherwise the k28 matcher owns this
    // many device bytes for the shared target index and radix scratch.
    size_t packed_workspace_bytes = 0;

    // Tiny/Pinned with two resident metadata tables.
    // Borrow T2 before matching and T1 after its last read, including for T3.
    bool reuse_tiny_metadata = false;
    // Under RAM pressure the sole writer owns T1's column until the
    // next member finishes Xs. The retired T2 column holds merge scratch.
    bool share_writer_slot = false;

    // Optional host-pinned pool for amortising per-plot malloc_host
    // calls across a batch. When non-null, the streaming pipeline
    // reuses the h_t1_mi / h_t2_mi slots for Xs and sliced-sort inputs,
    // and caches merged keys through pool->acquire(name, ...).
    // The pool keeps the buffers alive across plots; the pipeline
    // does NOT free pool-owned buffers at function exit. nullptr
    // preserves the historical per-plot malloc_host + free behaviour.
    HostPinnedPool* pool = nullptr;

    // A grouped producer's current device grant, including the safety margin.
    // Zero uses the ordinary live device and process limits.
    uint64_t max_device_bytes = 0;

    // Same grant as GpuPipelineConfig. Streaming shares one allocation
    // across match stages. Zero keeps the prefix path available at the floor.
    uint64_t twophase_budget_bytes = 0;

    // Host-RAM disk-offload plan: which cold, spillable tables to redirect
    // to a TempFile-backed disk home (streamed through the shared
    // SpillEngine's 64 MiB of pinned staging) instead of a full pinned
    // allocation. BatchPlotter selects these tables and the output depth
    // together, within the worker's host RAM and scratch grants.
    // With every flag clear, all eligible tables stay in RAM.
    // Two redirect classes:
    //   - DMA tables (SpillBuffer, device<->disk via the shared 64 MiB
    //     staging): h_t1_meta, h_t3, h_t2_xbits. The full buffer never
    //     resides in host RAM, so the RSS win is real even without
    //     memory pressure.
    //   - CPU-touched tables (mmap'd TempFile, pageable drop-in):
    //     h_frags. Device transfers also use the shared staging windows;
    //     the mapping stays CPU-only and reclaimable under pressure.
    // Some large tables are deliberately NOT routable because a device
    // KERNEL accesses them through a USM-host pointer, which a disk file
    // or mmap cannot satisfy: h_keys_merged and the partition's h_part_*
    // arenas (the streaming-partition kernel WRITES them via zero-copy
    // device-side scatter, so they must stay host-USM).
    //
    // The partition's SOURCE streams are a different matter and are routable:
    // launch_streaming_partition_u32_u64_u32 takes a SpillTileReader per value
    // stream, so Tiny's Phase-1.5b T2 sort can pull h_t2_meta / h_t2_xbits
    // tile-by-tile off disk instead of reading them USM-host. That is what
    // makes h_t2_meta routable in Tiny and lifts h_t2_xbits's Compact/Minimal-
    // only restriction. In Compact/Minimal h_t2_meta still ALIASES h_meta, so
    // it stays un-routable there — spilling it would strand the alias.
    struct SpillPlan {
        bool h_t1_meta  = false;  // ~cap·8 B, tiny tier only            (DMA)
        bool h_t3       = false;  // ~cap·4 B in Compact, cap·8 B in Minimal/Tiny
        bool h_t2_xbits = false;  // ~cap·4 B, compact / minimal / tiny  (DMA)
        bool h_t2_meta  = false;  // ~cap·8 B, tiny tier only            (DMA)
        bool h_frags    = false;  // ~cap·8 B, Minimal only (mmap)
        bool any() const {
            return h_t1_meta || h_t3 || h_t2_xbits || h_t2_meta || h_frags;
        }
    };
    SpillPlan spill;

    // Suppress the pipeline's own [spill] chatter (BatchOptions::quiet). The
    // spill is the only thing in here that logs per plot, and on a long batch
    // that is several hundred lines nobody asked for. Note the authoritative
    // announcement is BatchPlotter's one-per-slice budget line, which names
    // every table being routed — these are a redundant second copy, so
    // dropping them costs no information. Default false = log, matching the
    // pre-spill behaviour of every other caller.
    bool quiet = false;
};

// Batch generation needs its output slot only after T3 matching.
// The previous writer owns the slot until acquire_output returns.
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             StreamingPinnedScratch const& scratch,
                                             std::function<std::span<uint64_t>()> const& acquire_output);

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             uint64_t* pinned_dst,
                                             size_t    pinned_capacity,
                                             StreamingPinnedScratch const& scratch);
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             GpuFragmentSink const& sink,
                                             StreamingPinnedScratch const& scratch);

// Device bytes the T2/T3 two-phase candidate scratch is currently holding on
// the calling thread's queue — 0 when the grant was too small and the match
// took the single-kernel path. The VRAM watchdog in BatchPlotter uses this to
// separate the tier's modelled footprint from the optional scratch sitting on
// top of it, so it can tell "the tier is over budget" (a bug) apart from "we
// deliberately spent spare VRAM on the fast path" (working as intended).
uint64_t twophase_bytes_held();

// Allocate / free host-pinned memory — thin wrappers around
// cudaMallocHost / cudaFreeHost, exposed so plain .cpp consumers (which
// do not have cuda_runtime.h on the include path) can own the pinned
// buffers the streaming overload expects. Returns nullptr on failure.
uint64_t* streaming_alloc_pinned_uint64(size_t count);
void      streaming_free_pinned_uint64(uint64_t* ptr);

uint32_t* streaming_alloc_pinned_uint32(size_t count);
void      streaming_free_pinned_uint32(uint32_t* ptr);

// A batch uses either pinned slots (zero window bytes) or pageable
// slots with one pinned transfer window shared across the producer.
class GpuWriterWindow {
public:
    using Transfer = std::shared_future<std::span<uint64_t const>>;
    static size_t bytes_for(int k, StreamingTier tier);
    static void reserve_slot(std::vector<uint64_t>& slot, int k);
    explicit GpuWriterWindow(size_t bytes);
    ~GpuWriterWindow() { if (pending_.valid()) pending_.wait(); }
    // Acquire a reserved slot on the first output tile. The previous
    // member's writer can finish while the GPU builds the next tables.
    GpuPipelineResult generate(GpuPipelineConfig const&, GpuBufferPool*,
                               StreamingPinnedScratch const&, std::function<std::vector<uint64_t>&()> const& acquire);
    // The writer must get() the transfer before publishing. The next
    // member waits for the same transfer before reusing its source.
    GpuPipelineResult generate_pooled(GpuPipelineConfig const&, GpuBufferPool&,
                                     std::function<int()> const& acquire,
                                     std::span<std::vector<uint64_t>> pageable_slots, Transfer& transfer);
private:
    size_t entries_;
    std::unique_ptr<uint64_t, decltype(&streaming_free_pinned_uint64)> pinned_;
    Transfer pending_;
};

// Verify the --host-guard redzones on every live pinned-host
// allocation, reporting any damage to stderr with the buffer name and the
// overrun distance. No-op unless the guard is enabled. The pipeline calls
// this at each phase boundary; consumers that hold pinned buffers across
// plots (the D2H drain slots) can call it at plot boundaries too, which
// covers the window after the pipeline's last phase.
void streaming_host_guard_check(char const* where);

// Multi-GPU device binding. bind_current_device() sets a thread-local
// target device id that sycl_backend::queue() reads when lazily
// constructing the worker thread's queue. Must be called on the worker
// thread BEFORE any kernel launch on that thread — ideally as the very
// first statement of the worker lambda.
//
// device_id < 0 → use the default SYCL gpu_selector_v (single-device,
// pre-multi-GPU behavior). Calling with -1 from the main thread is a
// no-op and is always safe.
//
// gpu_device_count() returns the number of SYCL GPU devices the runtime
// can enumerate, or 0 on error. BatchPlotter uses it to expand
// `--devices all` into an explicit id list.
//
// Declared here (instead of in SyclBackend.hpp) so plain .cpp consumers
// like BatchPlotter.cpp can call them without pulling <sycl/sycl.hpp>
// onto their include path.
void bind_current_device(int device_id);
int  gpu_device_count();

} // namespace pos2gpu
