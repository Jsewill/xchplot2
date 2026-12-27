// BatchPlotter.cu — implementation of staggered multi-plot pipeline.

#include "host/PlotRuntimeOptions.hpp"
#include "host/BatchPlotter.hpp"
#include "host/BatchPendingPlots.hpp"
#include "host/BatchBackend.hpp"
#include "host/BatchProgress.hpp"
#include "host/BatchOutputSlots.hpp"
#include "host/BatchWorkerRates.hpp"
#include "host/BatchCpuMemory.hpp"
#include "host/BatchGpuSelection.hpp"
#include "host/BatchGpuReplay.hpp"
#include "host/BatchVram.hpp"
#include "host/Cancel.hpp"
#include "host/GroupDashboard.hpp"
#include "host/WindowsFile.hpp"
#include "host/CpuWorkerPlan.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/ResidentSizing.hpp"
#include "host/VramBudget.hpp"
#include "host/GpuPipeline.hpp"
#include "host/GpuDrainTrial.hpp"
#include "host/HostCgroup.hpp"
#include "host/HostPinnedPool.hpp"
#include "host/MatchSizing.hpp"
#include "host/PlotParameters.hpp"
#include "host/PoolSizing.hpp"
#include "host/HostRamPolicy.hpp"  // plan_host_ram_spill — the spill budget policy
#include "host/MultiGpuPlotPipeline.hpp"        // --shard-plot path (Phase 2.2+)
#include "host/MultiGpuPipelineParallel.hpp"   // --pipeline-plot path (Phase 2.1d)
#include "host/MultiGpuShardBufferPool.hpp"  // batch-amortised buffer reuse
#include "host/PlotFileWriterParallel.hpp"
#include "host/TempFile.hpp"  // resolve_dir / dir_is_ram_backed — spill temp-dir guard
#include "gpu/GpuDeviceList.hpp"
#include "gpu/DeviceIds.hpp"  // kCpuDeviceId for the --cpu device-list mixin
#include "host/NumaTopology.hpp"  // CPU-node enumeration + per-worker pinning
#include "gpu/Sort.cuh"
#include "gpu/SyclBackend.hpp"  // sycl_backend::queue, set_current_device_id

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>  // isatty — in-place progress line only on a TTY
#endif

namespace pos2gpu {

bool batch_device_lost(std::exception const& error)
{
    if (auto const* output = dynamic_cast<GpuOutputError const*>(&error))
        return !output->device_loss.empty() || !async_device_loss().empty();
    std::string_view message(error.what());
    return (dynamic_cast<sycl::exception const*>(&error) || dynamic_cast<InsufficientVramError const*>(&error)) &&
        is_gpu_device_loss(message);
}

namespace {

namespace io = group_grow::file_io;
struct WorkItem {
    BatchEntry        entry;
    GpuPipelineResult result;
    GpuWriterWindow::Transfer transfer;
    double generate_seconds = 0;
    double slot_wait_seconds = 0;
    double before_slot_seconds = 0;
    double before_shared_slot_seconds = 0;
    size_t            index = 0;
};

// Bounded SPSC queue + end-of-stream signal.
//
// The queue bounds completed plots waiting for the writer. BatchOutputSlots
// owns the separate acknowledgment that allows their storage to be reused.
class Channel {
public:
    explicit Channel(std::size_t capacity) : capacity_(capacity) {}

    // Returns false when the channel was closed while waiting — the
    // item was NOT enqueued and will never reach the consumer. Callers
    // must check the result: silently dropping a finished plot here
    // would under-count failures, and a consumer that dies with the
    // queue full would otherwise leave the producer blocked forever.
    [[nodiscard]] bool push(WorkItem item) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_not_full_.wait(lock, [&]{ return q_.size() < capacity_ || closed_; });
        if (closed_) return false;
        q_.push(std::move(item));
        cv_not_empty_.notify_one();
        return true;
    }
    // Returns false when the channel is closed AND empty.
    bool pop(WorkItem& out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_not_empty_.wait(lock, [&]{ return !q_.empty() || closed_; });
        if (!q_.empty()) {
            out = std::move(q_.front());
            q_.pop();
            cv_not_full_.notify_one();
            return true;
        }
        return false;
    }
    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }
private:
    std::mutex                mu_;
    std::condition_variable   cv_not_empty_, cv_not_full_;
    std::queue<WorkItem>      q_;
    std::size_t               capacity_;
    bool                      closed_ = false;
};


HostRamSpillInputs tier_host_inputs(int k, int strength, StreamingTier tier, size_t writer_window, resident::Workspace packed = {})
{
    HostRamSpillInputs inputs;
    inputs.host_required = streaming_tier_host_bytes(k, strength, tier);
    // Each pageable writer slot replaces one full-size pinned drain slot.
    // Only the one window shared by the producer is additional resident RAM.
    inputs.host_required += writer_window;
    inputs.cap_entries = match_phase_capacity(k);
    inputs.tier_tiny = tier == StreamingTier::Tiny || tier == StreamingTier::Pinned;
    inputs.tier_streams = tier != StreamingTier::Plain;
    inputs.tier_tiled_gather = tier == StreamingTier::Minimal || inputs.tier_tiny;
    if (packed) {
        inputs.resident_tables = true;
        // Matching can borrow the pageable writer's window before handoff.
        // A shared output slot still needs one registered run.
        inputs.writer_window_bytes = writer_window - std::min(writer_window, packed.transfer_bytes());
        inputs.host_required = streaming_plain_host_bytes(k) + inputs.writer_window_bytes +
            resident::staging_bytes(tier, packed);
        inputs.shared_t3 = inputs.tier_tiny;
        // The HIP pageable path copies every fragment a second time.
        // Prefer a retired registered table when timings do not decide.
        inputs.prefer_shared_output = writer_window &&
            sycl_backend::queue().get_device().get_backend() == sycl::backend::hip;
    } else if (inputs.tier_tiled_gather && k == 28 &&
        sycl_backend::supports_host_partition(sycl_backend::queue().get_device(), k)) {
        // Minimal borrows T3 for the temporary and merged keys and
        // X-bits, then merges in retired metadata. Tiny and Pinned
        // use the idle metadata columns for Xs, partitioning, T3 and merge,
        // and the retired T1 key buffer for the X-bits partition.
        inputs.shared_t3 = inputs.tier_tiny;
        inputs.reuse_fragment_storage = !inputs.tier_tiny;
        inputs.host_required -= streaming_table_reuse_bytes(inputs.cap_entries, inputs.shared_t3);
    }
    auto const slots = plot_runtime_options().drain_slots;
    inputs.baseline_slots = GpuBufferPool::kNumPinnedBuffers;
    inputs.pinned_slots = slots ? slots : inputs.baseline_slots;
    inputs.forced_slots = slots != 0;
    return inputs;
}

resident::Plan batch_layout(int k, int strength, StreamingTier tier, uint64_t room, uint64_t host_budget)
{
    return batch_streaming_plan(k, tier, strength, room, host_budget, [&](resident::Workspace packed, bool disk) {
        auto const host = tier_host_inputs(k, strength, tier, GpuWriterWindow::bytes_for(k, tier), packed);
        return plan_host_ram_spill(host, disk).resident;
    });
}

replay::Plan prefer_replay(BatchOptions const& opts, int k, int strength, std::optional<StreamingTier> requested,
                           uint64_t host, DeviceMemInfo const& mem)
{
    auto const device = sycl_backend::queue().get_device();
    if (!plot_format::k28_layout(k) || mem.shared_bytes || !supports_indexed_match_sort(device)) return {};
    bool const stage_host = device.get_backend() == sycl::backend::level_zero ||
                            GpuWriterWindow::bytes_for(k, StreamingTier::Tiny);
    auto const margin = vram_safety_margin();
    return resident::replay::prefer(k, strength, requested, host, mem.free_bytes, margin,
        plot_runtime_options().drain_slots, [&](StreamingTier tier) {
            auto const layout = batch_layout(k, strength, tier, mem.free_bytes, host);
            if (!vram_fits(mem.free_bytes, layout.peak, margin)) return false;
            auto input = tier_host_inputs(k, strength, tier, GpuWriterWindow::bytes_for(k, tier), layout.workspace);
            input.budget = host;
            input.pending = 1;
            return plan_host_ram_spill(input, /*allow_disk=*/false).meets_budget;
        }, stage_host, opts.has_max_host_ram && !opts.auto_host_ram_spill);
}

StreamingTier batch_streaming_tier(int k, int strength, DeviceMemInfo const& memory,
                                   uint64_t worker_ram, bool allow_disk)
{
    return first_fitting_streaming_tier([&](StreamingTier tier) {
        auto const layout = batch_layout(k, strength, tier, memory.free_bytes, worker_ram);
        if (!vram_fits(memory.free_bytes, layout.peak, vram_safety_margin())) return false;
        if (!memory.shared_bytes && !layout.workspace) return true;
        auto const host = tier_host_inputs(k, strength, tier, GpuWriterWindow::bytes_for(k, tier), layout.workspace);
        auto const minimum = plan_host_ram_spill(host, allow_disk).resident;
        if (minimum > worker_ram) return false;
        return vram_fits(memory.device_budget(worker_ram, minimum), layout.peak, vram_safety_margin());
    });
}

struct SpillDirectory {
    std::string path, error, mapping_error;
    uint64_t available = 0;

    uint64_t worker_space(LiveWorker const& worker, size_t temp_workers) const
    {
        // A new spill after placement cannot preempt its peers.
        return worker.gpu_temp_share == UINT64_MAX ? available / temp_workers :
            std::min(available, worker.gpu_temp_share);
    }

    std::string problem(HostRamSpillPlan const& plan, uint64_t share, bool minimum) const
    {
        auto const need = plan.spilled_bytes;
        if (!need) return {};
        if (!error.empty()) return error;
        if (plan.fits_temp_space(std::min(available, share), mapping_error.empty())) return {};
        if (plan.reclaimable && !mapping_error.empty()) {
            if (minimum) return mapping_error +
                " Alternatively, use a numeric --max-host-ram to keep the final merge in RAM if it fits.";
            return mapping_error;
        }
        if (need > available)
            return "The spill temp dir '" + path + "' needs " + fmt_alloc_bytes(need) + " of free space and has " +
                   fmt_alloc_bytes(available) + ". Set --temp-dir to a directory with more room.";
        return "The spill plan needs " + fmt_alloc_bytes(need) + " but this worker's share of '" + path +
               "' is " + fmt_alloc_bytes(share) + ". Set --temp-dir to a directory with more room.";
    }
};

SpillDirectory inspect_spill_directory(bool check_mapping, std::string const& log_prefix = {})
{
    SpillDirectory result;
    try {
        result.path = TempFile::resolve_dir("");
    } catch (std::filesystem::filesystem_error const& e) {
        result.error = std::string(e.what()) + ". Set --temp-dir to an existing, writable directory on disk.";
        return result;
    }
    if (TempFile::dir_is_ram_backed(result.path)) {
        if (!plot_runtime_options().allow_ram_temp) {
            result.error = "The spill temp dir '" + result.path +
                "' is on a RAM-backed filesystem. Set --temp-dir to a directory on disk to enable offload.";
            return result;
        }
        if (!log_prefix.empty()) std::fprintf(stderr, "%s WARNING: using RAM-backed spill temp dir '%s' (--allow-ram-temp)\n",
                                               log_prefix.c_str(), result.path.c_str());
    }
    std::error_code error;
    auto const bytes = TempFile::free_space(result.path, error);
    if (!error && !bytes) return result;
    if (auto problem = TempFile::dir_problem(result.path); !problem.empty()) {
        result.error = "Cannot write a spill file in '" + result.path + "': " + problem +
                       ". Set --temp-dir to an existing, writable directory on disk.";
        return result;
    }
    result.available = error ? UINT64_MAX : bytes;
    if (check_mapping) {
        if (auto problem = TempFile::dir_problem(result.path, true); !problem.empty())
            result.mapping_error = "Cannot map a spill file in '" + result.path + "': " + problem +
                                   ". Select a --temp-dir that supports writable file mapping.";
    }
    return result;
}

} // namespace

BatchResult BatchSlice::run_once(GpuDrainTrial& trial)
{
    using Clock = std::chrono::steady_clock;
    auto const setup_start = Clock::now();
    auto pending = [&] {
        size_t const next = shared_idx ? shared_idx->load(std::memory_order_relaxed) : trial.local_index;
        return entries.size() - std::min(entries.size(), next);
    };
    auto synchronous = [&](replay::Plan plan) { return run_synchronous(plan, trial); };
    if (is_cpu_device(device_id) && !pos2gpu::plot_runtime_options().sycl_cpu_test) return synchronous({});

    if (device_id >= 0 || is_cpu_device(device_id)) bind_current_device(device_id);

    bool const verbose = opts.verbose;

    BatchResult res;

    // This worker receives one contiguous run with the same valid pool shape.
    int  pool_k        = entries[0].k;
    int  pool_strength = entries[0].strength;
    bool pool_testnet  = entries[0].testnet;

    // Allocate the pool once; destructor frees at function exit. This is
    // the whole point of the batch path — eliminate the per-plot ~2.4 s
    // allocator cost (dominated by cudaMallocHost(2 GB)).
    //
    // On insufficient device VRAM (small card), the pool ctor throws
    // InsufficientVramError. Fall back to the streaming pipeline per
    // plot — slower (no buffer amortisation across plots, no
    // producer/consumer overlap between GPU D2H and consumer I/O on
    // pinned double-buffered pool slots), but it fits inside the card's
    // VRAM and is still overlapped via the Channel between the producer
    // thread's streaming call and the consumer thread's FSE compression
    // + plot-file write.
    // Optional target index or candidate columns, granted after tier selection.
    uint64_t twophase_budget_bytes = 0;

    // Modelled device footprint of whichever path we end up on — the tier's
    // peak for streaming, the pool's full sizing for the pool path. The VRAM
    // watchdog checks the real peak against this, plus the scratch we granted,
    // plus the margin.
    uint64_t declared_base_bytes = 0;

    // Start sampling BEFORE anything is allocated, so the baseline is genuinely
    // "free VRAM before we touched the card" and the peak covers the pool
    // allocation itself.
    sycl_backend::set_twophase_budget(sycl_backend::queue(), 0);
    bool const check_vram = plot_runtime_options().check_vram;
    if (check_vram && is_cpu_device(device_id))
        throw InsufficientVramError("--check-vram on requires dedicated GPU memory. The SYCL CPU worker uses host RAM.");
    // Use unclamped physical space for both readings. An allocatable
    // ceiling can hide the first part of the drop on a discrete GPU.
    auto physical = [](int id, size_t& free, size_t& total) {
        return device_memory_probe(id, free, total, /*physical_space=*/true);
    };
    VramWatchdog vram(device_id, check_vram, physical, physical);

    // Free VRAM before we allocate anything. Both grants below are computed
    // against this, never against free-after-allocation — see the note in the
    // pool branch about d_pair_a being allocated lazily.
    DeviceMemInfo const mem_before_pool = query_device_memory();

    std::unique_ptr<GpuBufferPool> pool_ptr;
    // Streaming-fallback pinned buffers — double-buffered the same way the
    // pool does, so producer's D2H of plot N+1 can run concurrently with
    // the consumer reading plot N. cudaMallocHost is ~600 ms, so doing it
    // once instead of per plot is a significant win on long batches.
    uint64_t* stream_pinned[GpuBufferPool::kNumPinnedBuffers] = {};
    size_t    stream_pinned_cap = 0;
    auto writer_window_bytes = GpuWriterWindow::bytes_for(pool_k, StreamingTier::Plain);
    std::array<std::vector<uint64_t>, GpuBufferPool::kNumPinnedBuffers> pageable_slots;
    // On a stopped writer, finish any outstanding copy before releasing
    // the slot, the transfer window, the error registration or the pool.
    std::optional<ActiveGpuOutput> copying;
    std::optional<GpuWriterWindow> writer_window;
    // B1 (host-RAM disk-offload): how many of those rotating slots this run
    // actually uses. The slots buy ONE thing — overlapping plot K's D2H with
    // the file writer draining K-1/K-2. They are not a correctness
    // requirement: slot_gate (below) already blocks reuse until the consumer
    // has finished with a slot, so a single slot is correct, merely less
    // overlapped. Each slot given up hands back cap * 8 B of pinned host
    // memory (2.03 GiB at k=28). The pool chooses its slot at D2H,
    // so one slot can still overlap device generation with the prior write.
    //
    // The win lands even for a one-plot run, unlike the pool path's lazy
    // ensure_pinned(): the streaming branch allocates every slot UP FRONT
    // (see the loop below), which is why compact measured the same host peak
    // at n=1 and n=3.
    //
    // The budget policy selects the ring and scratch layout together.
    int num_pinned_slots = GpuBufferPool::kNumPinnedBuffers;
    int const forced_drain_slots = pos2gpu::plot_runtime_options().drain_slots;      // 0 when unset
    if (forced_drain_slots) num_pinned_slots = forced_drain_slots;
    // Stage 4f: amortised streaming-path pinned-host scratch. Populated
    // in the streaming-fallback branch below; nullptr fields when the
    // pool path is active (pool_ptr != null).
    StreamingPinnedScratch stream_scratch{};
    // The pipeline's [spill] lines are per plot; -q silences them. The budget
    // line below still prints (it is one per slice and names every routed
    // table), so -q loses no information about what the spill is doing.
    stream_scratch.quiet = opts.quiet;
    // Phase 2-26: per-batch host-pinned pool for the per-plot allocs
    // that stream_scratch fields don't already amortise (h_t1_mi,
    // h_t2_mi, and h_keys_merged when stream_scratch.h_keys_merged is
    // null). The MI slots also cover the nonoverlapping Xs and sliced-sort
    // inputs. Wired into stream_scratch.pool below in the streaming-
    // fallback branch only — the GpuBufferPool path doesn't hit the
    // streaming code at all.
    HostPinnedPool stream_pool;

    // Release even a partially allocated ring or scratch set on admission failure.
    struct StreamBuffersGuard {
        uint64_t** pinned;
        StreamingPinnedScratch* scratch;
        ~StreamBuffersGuard() {
            for (int s = 0; s < GpuBufferPool::kNumPinnedBuffers; ++s) {
                if (pinned[s]) streaming_free_pinned_uint64(pinned[s]);
                pinned[s] = nullptr;
            }
            if (scratch->h_meta)        streaming_free_pinned_uint64(scratch->h_meta);
            if (scratch->h_keys_merged) streaming_free_pinned_uint32(scratch->h_keys_merged);
            if (scratch->h_t2_xbits)    streaming_free_pinned_uint32(scratch->h_t2_xbits);
            if (scratch->h_t2_meta)     streaming_free_pinned_uint64(scratch->h_t2_meta);
            if (scratch->h_t3)          streaming_free_pinned_uint64(scratch->h_t3);
            scratch->h_meta = nullptr;
            scratch->h_keys_merged = nullptr;
            scratch->h_t2_xbits = nullptr;
            scratch->h_t2_meta = nullptr;
            scratch->h_t3 = nullptr;
        }
    } stream_buffers_guard{stream_pinned, &stream_scratch};

    size_t host_free = 0, host_total = 0;
    bool const have_host = device_memory_probe(kCpuDeviceId, host_free, host_total);
    auto const host_reserve = host_memory_reserve();
    auto worker_ram = std::min<uint64_t>(have_host ? host_free - std::min(host_free, host_reserve) : UINT64_MAX,
                                                live.workers[worker_id].gpu_host_share.value_or(UINT64_MAX));
    if (mem_before_pool.shared_bytes && opts.has_max_host_ram && opts.max_host_ram)
        worker_ram = std::min(worker_ram, opts.max_host_ram);
    if (!worker_ram) {
        if (have_host && host_free <= host_reserve)
            throw InsufficientHostMemoryError(log_prefix + " cannot start GPU plotting. Available host RAM is " +
                fmt_alloc_bytes(host_free) + " and the system reserve is " + fmt_alloc_bytes(host_reserve) +
                ". Free more RAM and retry.");
        throw InsufficientHostMemoryError(log_prefix + " has no host RAM left for staging after other workers' reservations. "
            "Free more RAM or run fewer plotting workers and retry.");
    }
    bool pool_host_limited = false;
    auto const requested_tier = requested_streaming_tier(opts, device_id);
    auto const replay_budget = opts.has_max_host_ram ? std::min(worker_ram, opts.max_host_ram) : worker_ram;
    if (auto plan = prefer_replay(opts, pool_k, pool_strength, requested_tier, replay_budget, mem_before_pool))
        return replay::run(vram, synchronous, plan, pool_strength, log_prefix, opts);
    try {
        if (requested_tier) {
            throw InsufficientVramError("--tier override forced streaming");
        }
        // The persistent pool retains the same fragment drain ring as Plain.
        // Choose its depth before allocating any device or pinned buffers.
        auto pool_host = tier_host_inputs(pool_k, pool_strength, StreamingTier::Plain, writer_window_bytes);
        auto const pool_bytes = mem_before_pool.shared_bytes ?
            GpuBufferPool::sizing(pool_k, pool_testnet, pool_strength).device_bytes() : 0;
        auto const usable_host = mem_before_pool.host_budget(worker_ram, vram_peak_with_margin(pool_bytes, vram_safety_margin()));
        pool_host.budget = opts.has_max_host_ram ? std::min(opts.max_host_ram, usable_host) : usable_host;
        pool_host.pending = pending();
        auto const ring = plan_host_ram_spill(pool_host);
        if (!ring.meets_budget || ring.resident > usable_host) {
            pool_host_limited = true;
            throw InsufficientVramError("persistent pool exceeds the host RAM budget");
        }
        auto const device_budget = mem_before_pool.device_budget(worker_ram, ring.resident);
        pool_ptr = std::make_unique<GpuBufferPool>(
            pool_k, pool_strength, pool_testnet, mem_before_pool.shared_bytes ? device_budget : 0);
        num_pinned_slots = ring.pinned_slots;

        // The pool's full device footprint — the same sum its own VRAM gate
        // checks. Note this is NOT what is resident right now: d_pair_a
        // (4.36 GB at k=28) is allocated lazily on first use, so querying free
        // VRAM straight after the constructor overstates the headroom by more
        // than 4 GB. Grant the two-phase scratch against the pool's full
        // requirement, exactly as the streaming path grants against the tier's
        // modelled peak.
        declared_base_bytes = pool_ptr->storage_bytes
                            + pool_ptr->pair_a_bytes
                            + pool_ptr->pair_b_bytes
                            + pool_ptr->sort_scratch_bytes + sizeof(uint64_t);
        twophase_budget_bytes = vram_scratch_budget(
            device_budget, declared_base_bytes, vram_safety_margin());
        // The pool fit — record it, same reason as the streaming tier below.
        // Pool-vs-streaming is the LARGER of the two differences a two-pass
        // caller can accidentally straddle, so it has to be distinguishable
        // from a tier name, not folded into one.
        res.pipeline = "pool";
    } catch (InsufficientVramError const& e) {
        if (requested_tier) {
            if (opts.verbose)
                std::fprintf(stderr, "%s --tier override — using "
                                     "streaming pipeline per plot\n",
                                     log_prefix.c_str());
        } else if (pool_host_limited) {
            if (opts.verbose) std::fprintf(stderr, "%s persistent pool exceeds available host RAM; checking streaming tiers\n", log_prefix.c_str());
        } else if (e.from_allocation) {
            // The gate said yes and the driver said no. Worth its own line:
            // the free-VRAM figure the gate trusted was wrong, which on a
            // backend without a real free-memory query (Level Zero before the
            // Sysman probe) is expected, and elsewhere means another process
            // took VRAM in between. Quoting a "free" number here would be
            // quoting the very figure that just proved untrue.
            std::fprintf(stderr,
                "%s pool allocation of %.2f GiB failed despite the gate "
                "allowing it — using streaming pipeline per plot. (%s)\n",
                log_prefix.c_str(),
                e.required_bytes / double(1ULL << 30), e.what());
        } else if (opts.verbose) {
            std::fprintf(stderr, "%s %s — using streaming pipeline per plot\n", log_prefix.c_str(), e.what());
        }
        // Prefer the largest tier that fits with its buffer. Pinned is an
        // explicit peer of Tiny; every selection, including overrides, must fit.
        {
            auto const mem            = query_device_memory();
            size_t const margin       = vram_safety_margin();
            auto to_gib = [](size_t b) { return b / double(1ULL << 30); };

            using Tier = StreamingTier;
            uint64_t const host_cap = opts.has_max_host_ram ? std::min(opts.max_host_ram, worker_ram) : worker_ram;
            auto const auto_tier = batch_streaming_tier(pool_k, pool_strength, mem, host_cap ? host_cap : worker_ram,
                                                        opts.has_max_host_ram || opts.auto_host_ram_spill);
            auto const tier = requested_tier.value_or(auto_tier);
            writer_window_bytes = GpuWriterWindow::bytes_for(pool_k, tier);

            auto const layout = batch_layout(pool_k, pool_strength, tier, mem.free_bytes, host_cap);
            stream_scratch.packed_workspace = layout.workspace;
            size_t const required = layout.peak;
            auto const usable_host = mem.host_budget(worker_ram, vram_peak_with_margin(required, margin));
            if (!usable_host) throw InsufficientHostMemoryError(log_prefix + " no unified RAM left for host staging after reserving the GPU tier");
            auto const budget_limit = std::min<uint64_t>(opts.max_host_ram, usable_host);

            bool const auto_picked = !requested_tier;
            if (!vram_fits(mem.free_bytes, required, margin)) {
                auto const needed = vram_peak_with_margin(required, margin);
                InsufficientVramError e(
                    log_prefix + " tier " + streaming_tier_name(tier) + " needs " +
                    fmt_alloc_bytes(needed) + " including the VRAM buffer. The plotting budget is " +
                    fmt_alloc_bytes(mem.free_bytes));
                e.required_bytes = needed;
                e.free_bytes = mem.free_bytes;
                e.total_bytes = mem.total_bytes;
                throw e;
            }

            // The packed and wide layouts of the same tier can have different
            // host requirements. Use the admitted layout for both the worker
            // and its diagnostics, including comparisons with other tiers.
            auto const inputs_for = [&](Tier which) {
                auto const plan = which == tier ? layout :
                    batch_layout(pool_k, pool_strength, which, mem.free_bytes, host_cap);
                return tier_host_inputs(pool_k, pool_strength, which, GpuWriterWindow::bytes_for(pool_k, which),
                                        plan.workspace);
            };
            auto const configured_host_need = [](HostRamSpillInputs const& pin) {
                return host_bytes_with_drain_slots(pin.host_required, pin.cap_entries, pin.baseline_slots, pin.pinned_slots);
            };
            auto host_inputs = inputs_for(tier);
            uint64_t const host_required = configured_host_need(host_inputs);
            stream_scratch.reuse_fragment_storage = host_inputs.reuse_fragment_storage;
            stream_scratch.reuse_tiny_metadata = host_inputs.shared_t3;
            host_inputs.budget = opts.has_max_host_ram && opts.max_host_ram ? budget_limit : usable_host;
            host_inputs.pending = pending();
            if (host_inputs.pending) {
                auto const& next = entries[entries.size() - host_inputs.pending];
                host_inputs.timing = trial.sample_for(next.out_dir, next.raw, int(tier));
            }
            auto const ram_only = plan_host_ram_spill(host_inputs, /*allow_disk=*/false);
            uint64_t resident_host = ram_only.resident;

            // A forced tier that costs MORE host RAM than the auto-pick is
            // worth saying out loud: --tier tiny is the obvious reach for "use
            // less memory", and it is the single worst choice for host RAM.
            if (!auto_picked && have_host) {
                size_t const auto_host = configured_host_need(inputs_for(auto_tier));
                if (tier != auto_tier && host_required > auto_host) {
                    std::fprintf(stderr,
                        "%s --tier %s needs ~%.2f GiB of HOST RAM; %s also fits "
                        "this GPU and needs ~%.2f GiB. Lower tiers buy VRAM WITH "
                        "host memory — they do not reduce memory overall.\n",
                        log_prefix.c_str(),
                        streaming_tier_name(tier), to_gib(host_required),
                        streaming_tier_name(auto_tier), to_gib(auto_host));
                }
            }

            // Host-RAM disk-offload budget policy (the arithmetic is
            // HostRamPolicy.hpp). Turn the guard's "refuse"
            // (below) into "spill enough, then proceed": redirect the large
            // eligible pinned tables to a TempFile-backed home
            // until the modelled resident host peak fits under the budget.
            // The chosen set is threaded to the streaming pipeline via
            // stream_scratch.spill; the matching scratch fields are left null
            // in the allocation block further down so the pipeline OWNS and
            // spills them.
            //
            // Prefer fewer output slots over extra spills until measurements
            // show an additional slot pays for the traffic. --no-auto-spill
            // keeps automatic work in RAM.
            bool        spill_auto  = false;
            bool        do_spill    = opts.has_max_host_ram;
            uint64_t    budget      = budget_limit;   // 0 == "min"
            std::string spill_problem;
            uint64_t    auto_floor_bytes = 0;
            bool        auto_unreachable = false;

            // A single plot has no subsequent producer to overlap with its writer.
            // Longer batches can trade output slots for scratch traffic.
            if (!do_spill && opts.auto_host_ram_spill && usable_host < host_required
                && (entries.size() > 1 || !ram_only.meets_budget)) {
                budget     = usable_host;
                do_spill   = true;
                spill_auto = true;
            }

            if (do_spill) {
                uint64_t const B = budget;   // 0 == "min"

                // Routable tables for this tier. Only those whose spill path
                // is implemented AND safe for the tier are listed (see
                // GpuPipeline.cpp):
                //   h_t1_meta  (8 B, Tiny only,            DMA/SpillBuffer)
                //   h_t3       (4 B in Compact, 8 B in Minimal/Tiny unless shared, DMA)
                //   h_t2_meta  (8 B, Tiny only,            DMA/SpillBuffer)
                //   h_frags    (8 B, Minimal only, mmap/pageable)
                //   h_t2_xbits (4 B, Compact/Minimal/Tiny, DMA/SpillBuffer)
                //
                // Deliberately NOT routable (device KERNELS read/write them
                // through USM-host pointers, so they must stay device-
                // accessible pinned memory — a disk file or mmap would
                // corrupt or crash the kernel access):
                //   h_keys_merged — the streaming-partition kernel writes it.
                //   h_t2_meta in Compact/Minimal — it ALIASES h_meta there, so
                //                   routing it would strand the alias. Tiny
                //                   gives it its own buffer, which is what
                //                   makes it routable in that tier (A2).
                //
                // A2 lifted the Tiny restriction on h_t2_meta / h_t2_xbits:
                // the T2-sort partition used to read both USM-host, and now
                // pulls each through its own SpillTileReader.

                // The arithmetic itself lives in HostRamPolicy.cpp, as a pure
                // function, so host_spill_policy_test can reach every branch
                // without a GPU or a k=28-sized host. Everything below is
                // reporting and the two ways this can fail.
                //
                // `resident` tracks the UNSWAPPABLE class only — pinned plus
                // anonymous. That is the budget the knob enforces, because it
                // is the class that can get the process OOM-killed.
                //
                // The mmap class does NOT belong in it. h_frags spills to a
                // MAP_SHARED file: its dirty pages are written back and
                // evicted under memory pressure instead of killing anything,
                // so routing it genuinely removes those bytes from the
                // dangerous class. But they stay RESIDENT while there is no
                // pressure, so they still show up in RSS — which is the number
                // the user actually watches. Track them separately and report
                // both, or a user who measures 7.26 GiB against a modelled
                // "5.33 GiB" concludes the tool lied to them.
                host_inputs.budget = B;
                auto sp = plan_host_ram_spill(host_inputs);

                if (!sp.meets_budget || sp.resident > usable_host) {
                    // AUTO cannot reach the host's own free RAM even with
                    // everything routed. Do not throw here — the user never
                    // asked for a spill, so the honest error is the host-RAM
                    // one below, carrying the floor we could have reached.
                    if (spill_auto) {
                        do_spill         = false;
                        auto_unreachable = true;
                        auto_floor_bytes = sp.floor_bytes;
                    } else {
                        auto const worker_budget = B ? B : usable_host;
                        std::string message = log_prefix + " tier " + streaming_tier_name(tier) + " at k=" +
                            std::to_string(pool_k) + " needs at least " + fmt_alloc_bytes(sp.floor_bytes) +
                            " of host RAM" + (host_inputs.resident_tables
                                ? ". This GPU layout must keep its working tables in RAM."
                                : " with every routable table spilled.") +
                            " The host RAM budget for this worker is " +
                            fmt_alloc_bytes(worker_budget) + " after reservations (--max-host-ram";
                        if (!opts.max_host_ram) message += " min";
                        else if (opts.max_host_ram != worker_budget) message += " " + fmt_alloc_bytes(opts.max_host_ram);
                        message += "). ";
                        if (opts.max_host_ram && opts.max_host_ram < sp.floor_bytes) {
                            message += "Raise --max-host-ram";
                            if (usable_host < sp.floor_bytes) message += " and free host RAM";
                        } else {
                            message += "Free host RAM";
                        }
                        throw std::runtime_error(message + " or choose a tier that uses less host RAM.");
                    }
                }

                std::string spill_dir;
                if (do_spill && sp.tables.any()) {
                    auto const storage = inspect_spill_directory(sp.reclaimable != 0, log_prefix);
                    spill_dir = storage.path;
                    auto const& worker = live.workers[worker_id];
                    auto const share = storage.worker_space(worker, live.gpu_temp_workers);
                    bool const strict_minimum = !spill_auto && !opts.max_host_ram;
                    spill_problem = storage.problem(sp, share, strict_minimum);
                    if (!spill_problem.empty()) {
                        if (strict_minimum) throw std::runtime_error(log_prefix + " " + spill_problem);
                        sp = plan_host_ram_spill(host_inputs, share, storage.mapping_error.empty());
                        if (!sp.meets_budget || sp.resident > usable_host) {
                            do_spill = false;
                            spill_problem += " With this scratch allowance, the tier needs at least " +
                                fmt_alloc_bytes(sp.floor_bytes) + " of host RAM.";
                        } else {
                            do_spill = sp.tables.any();
                        }
                    }
                }

                if (sp.meets_budget && sp.resident <= usable_host)
                    trial.track(host_inputs, do_spill ? sp : ram_only, int(tier));
                if (do_spill) {
                    auto const& plan = sp.tables;
                    resident_host = sp.resident;
                    num_pinned_slots = sp.pinned_slots;
                    stream_scratch.spill = plan;
                    stream_scratch.share_writer_slot = sp.share_writer_slot;
                    auto const budget_label = B ? fmt_alloc_bytes(B) : "min";
                    std::string spilled;
                    if (plan.h_t1_meta)  spilled += " h_t1_meta";
                    if (plan.h_t3)       spilled += " h_t3";
                    if (plan.h_t2_meta)  spilled += " h_t2_meta";
                    if (plan.h_frags)    spilled += " h_frags";
                    if (plan.h_t2_xbits) spilled += " h_t2_xbits";
                    if (spilled.empty()) spilled = " (none)";
                    // Only mention RSS when the two figures actually differ —
                    // otherwise the extra clause is noise on every line.
                    char rss_note[128] = "";
                    if (sp.reclaimable) {
                        std::snprintf(rss_note, sizeof(rss_note),
                            " (~%.2f GiB RSS; %.2f GiB of that is file-backed and "
                            "reclaimable under pressure)",
                            to_gib(sp.resident + sp.reclaimable), to_gib(sp.reclaimable));
                    }
                    std::fprintf(stderr,
                        "%s %shost-RAM budget %s (tier %s, k=%d): D2H drain %d->%d "
                        "slot%s (-%.2f GiB), spilling%s -> modelled unswappable "
                        "host peak ~%.2f GiB%s (routable floor ~%.2f GiB); "
                        "~%.1f GiB/plot of temp-dir traffic, ~%.1f GiB of it "
                        "writes\n",
                        log_prefix.c_str(), spill_auto ? "automatic " : "", budget_label.c_str(), streaming_tier_name(tier), pool_k,
                        GpuBufferPool::kNumPinnedBuffers, num_pinned_slots,
                        num_pinned_slots == 1 ? "" : "s", to_gib(sp.drain_freed),
                        spilled.c_str(),
                        to_gib(sp.resident), rss_note, to_gib(sp.floor_bytes),
                        to_gib(sp.traffic_written + sp.traffic_read),
                        to_gib(sp.traffic_written));

                    // AUTO was not asked for, so it must announce itself. A
                    // user who never passed a flag still needs to know why
                    // this run touches the disk and got slower.
                    if (spill_auto && plan.any()) {
                        std::fprintf(stderr,
                            "%s tier %s needs ~%.2f GiB of host RAM but only "
                            "~%.2f GiB is available: automatically spilling the "
                            "cold tables to '%s' to plot anyway. Expect ~%.1f GiB of temp-dir "
                            "traffic per plot (~%.1f GiB of it WRITES — size "
                            "the drive's endurance from that). Pass "
                            "--max-host-ram to control this, --temp-dir to "
                            "move it, or --no-auto-spill to keep automatic plotting in RAM.\n",
                            log_prefix.c_str(), streaming_tier_name(tier),
                            to_gib(host_required), to_gib(budget),
                            spill_dir.c_str(),
                            to_gib(sp.traffic_written + sp.traffic_read),
                            to_gib(sp.traffic_written));
                    }
                }
            }

            // The host-RAM guard. Reached only when no spill is in play —
            // either none was needed, or the rescue above was unavailable.
            if (!do_spill) {
                num_pinned_slots = ram_only.pinned_slots;
                stream_scratch.share_writer_slot = ram_only.share_writer_slot;
            }
            if (!do_spill && !ram_only.meets_budget) {
                std::string why;
                if (host_inputs.resident_tables) {
                    why = " This GPU layout must keep its working tables in RAM.";
                } else if (!spill_problem.empty()) {
                    why = " " + spill_problem;
                } else if (auto_unreachable) {
                    why = " Automatic disk-offload cannot close this gap. With every routable "
                          "table spilled at the minimum allowed D2H drain depth, tier " + std::string(streaming_tier_name(tier)) +
                          " still needs " + fmt_alloc_bytes(auto_floor_bytes) + ".";
                } else if (!opts.auto_host_ram_spill) {
                    why = " Automatic disk-offload is disabled by --no-auto-spill.";
                }
                auto const worker_budget = opts.has_max_host_ram && opts.max_host_ram ? budget_limit : usable_host;
                auto const ram_floor = [&](Tier which) {
                    return plan_host_ram_spill(inputs_for(which), /*allow_disk=*/false).floor_bytes;
                };
                std::string message =
                    log_prefix + " tier " + streaming_tier_name(tier) + " at k=" + std::to_string(pool_k) +
                    " needs " + fmt_alloc_bytes(ram_only.resident) + " of host RAM. The host RAM budget for this worker is " +
                    fmt_alloc_bytes(worker_budget) + " after reservations.";
                if (have_host)
                    message += " The host reports " + fmt_alloc_bytes(host_free) + " available of " + fmt_alloc_bytes(host_total) +
                               " with a reserve of " + fmt_alloc_bytes(host_reserve) + ".";
                throw std::runtime_error(message + " With " + std::to_string(ram_only.pinned_slots) +
                    (ram_only.pinned_slots == 1 ? " output slot, " : " output slots, ") +
                    "Plain needs " + fmt_alloc_bytes(ram_floor(Tier::Plain)) + " and Tiny needs " +
                    fmt_alloc_bytes(ram_floor(Tier::Tiny)) + "." + why +
                    (opts.has_max_host_ram && opts.max_host_ram && opts.max_host_ram < ram_only.floor_bytes
                        ? (host_inputs.resident_tables ? " Raise --max-host-ram." :
                                                        " Raise --max-host-ram or provide working spill storage.")
                        : " Free host RAM or adjust --reserve-ram."));
            }

            // Two-phase match candidate scratch (see SyclBackend.hpp): grant
            // what is left after the tier's modelled peak and the margin.
            // Because the grant is free - peak - margin, the invariant
            // peak + scratch + margin <= free holds for any tier and any k —
            // the scratch can never be the thing that pushes a tier past the
            // VRAM budget it was picked for. When the remainder is too small
            // the match falls back to the single-kernel path: correct for any
            // input, allocates nothing, and merely slower.
            auto const device_budget = mem.device_budget(worker_ram, resident_host);
            if (mem.shared_bytes) stream_scratch.max_device_bytes = device_budget;
            twophase_budget_bytes = layout.workspace ? 0 : vram_scratch_budget(device_budget, required, margin);
            stream_scratch.twophase_budget_bytes = twophase_budget_bytes;
            declared_base_bytes = required;

            stream_scratch.set_tier(tier);

            // Record what was actually picked, so a two-pass caller can tell
            // whether its two passes are comparable. See WorkerTimeline.
            res.pipeline = streaming_tier_name(tier);

            if (opts.verbose) {
                std::fprintf(stderr,
                    "%s streaming tier: %s "
                    "(%.2f GiB plotting budget, %.2f GiB peak, %.2f GiB plain floor, %d output slot%s)\n",
                    log_prefix.c_str(),
                    streaming_tier_name(tier),
                    to_gib(mem.free_bytes),
                    to_gib(required),
                    to_gib(streaming_plan(pool_k, Tier::Plain, pool_strength, 0).peak + margin),
                    num_pinned_slots, num_pinned_slots == 1 ? "" : "s");
            }
        }
        stream_pinned_cap = size_t(match_phase_capacity(pool_k));

        // The host-RAM pre-flight used to live here, modelling which buffers
        // each tier allocates. It undercounted by 27% — it missed h_t1_mi,
        // h_t2_mi and others — which is the failure mode any such model has.
        // It now sits with the tier pick above (measured per-tier estimates),
        // and host_pinned_reserve_check() guards each allocation for real.

        // Only the slots this run will actually rotate through (B1: one under
        // a host-RAM budget). The rest stay null; every free path below is
        // null-guarded and the array is zero-initialised.
        if (stream_scratch.share_writer_slot && verbose)
            std::fprintf(stderr, "%s sharing a metadata buffer with the output writer\n", log_prefix.c_str());
        for (int s = 0; !writer_window_bytes && !stream_scratch.share_writer_slot && s < num_pinned_slots; ++s) {
            stream_pinned[s] = streaming_alloc_pinned_uint64(stream_pinned_cap);
            if (!stream_pinned[s]) throw std::runtime_error(
                log_prefix + " streaming-fallback: pinned D2H buffer allocation failed");
        }

        // Stage 4f (compact tier only): amortise streaming-path
        // pinned-host scratch across all plots in the batch. Lifetime
        // analysis (see StreamingPinnedScratch doc) lets four shared
        // buffers cover all six internal park/staging roles. At k=28:
        // h_meta 2080 MB + h_keys_merged 1040 MB + h_t2_xbits 1040 MB
        // + h_t3 1040 MiB, retained across the batch.
        //
        // Plain tier does not park anything, so these pinned-host
        // scratch buffers are not needed.
        // Wire the per-batch pool so per-plot allocs not covered by
        // stream_scratch fields (h_t1_mi, h_t2_mi, h_keys_merged when
        // not pre-allocated below) amortise across the batch instead
        // of round-tripping malloc_host on every plot.
        stream_scratch.pool = &stream_pool;
        if (!stream_scratch.plain_mode) {
            // Host-RAM disk-offload: for a table the budget policy
            // (stream_scratch.spill, set above) selected for spill, do not
            // pre-allocate its shared pinned buffer. Leaving it null
            // makes the streaming pipeline OWN the table and redirect it to
            // a TempFile via the shared SpillEngine instead of a full
            // pinned alloc.
            //   - h_meta backs h_t1_meta; spillable in tiny only (T2 meta
            //     uses the separate h_t2_meta below, so nulling is safe).
            //   - h_t3 is spillable in compact / minimal / tiny.
            bool const spill_t1meta = stream_scratch.spill.h_t1_meta;
            bool const spill_t3 = stream_scratch.spill.h_t3;
            // Only a separate X-bit column can spill. T2 metadata
            // shares h_meta except in Tiny and Pinned.
            bool const spill_t2xbits = stream_scratch.spill.h_t2_xbits;
            bool const spill_t2meta  = stream_scratch.tiny_mode &&
                                       stream_scratch.spill.h_t2_meta;
            stream_scratch.spill.h_t2_meta = spill_t2meta;
            if (spill_t1meta || spill_t2meta) stream_scratch.reuse_tiny_metadata = false;
            auto const packed = stream_scratch.packed_workspace;
            bool const separate_keys = packed ? stream_scratch.gather_tile_count > 1 : !stream_scratch.reuse_fragment_storage;
            bool const allocate_t3 = !packed && !spill_t3 && !stream_scratch.reuse_tiny_metadata;
            if (!spill_t1meta) {
                stream_scratch.h_meta = streaming_alloc_pinned_uint64(stream_pinned_cap - packed.device_meta_rows());
            }
            if (separate_keys) {
                if (!packed.device_keys())
                    stream_scratch.h_keys_merged = streaming_alloc_pinned_uint32(packed ? packed.host_key_words() : stream_pinned_cap);
                if (!spill_t2xbits && packed.host_xbits())
                    stream_scratch.h_t2_xbits = streaming_alloc_pinned_uint32(packed ? resident::aux_words : stream_pinned_cap);
            }
            if (allocate_t3) {
                auto const entries = stream_scratch.gather_tile_count > 1 || stream_scratch.tiny_mode
                    ? stream_pinned_cap : compact_t3_park_entries(stream_pinned_cap);
                stream_scratch.h_t3 = streaming_alloc_pinned_uint64(entries);
            }
            // Tiny tier needs a separate h_t2_meta to avoid the
            // h_t1_meta/h_t2_meta buffer-reuse race in T2 match's
            // per-pass loop. Compact / minimal modes don't trip the
            // race (they read d_t1_meta_sorted on device, not h_t1_meta
            // on host) so leave h_t2_meta null and the streaming
            // pipeline reuses h_meta as before.
            if (stream_scratch.tiny_mode && !spill_t2meta) {
                stream_scratch.h_t2_meta = streaming_alloc_pinned_uint64(stream_pinned_cap);
            }
            if ((!spill_t1meta && !stream_scratch.h_meta) ||
                (separate_keys && !packed.device_keys() && !stream_scratch.h_keys_merged) ||
                (separate_keys && packed.host_xbits() && !spill_t2xbits && !stream_scratch.h_t2_xbits) ||
                (allocate_t3 && !stream_scratch.h_t3) ||
                (stream_scratch.tiny_mode && !spill_t2meta && !stream_scratch.h_t2_meta))
            {
                throw std::runtime_error(
                    log_prefix + " streaming-fallback: pinned-host scratch allocation failed");
            }
        }
    }
    if (writer_window_bytes && !stream_scratch.share_writer_slot) {
        writer_window.emplace(writer_window_bytes);
        GpuWriterWindow::reserve_slot(pageable_slots.front(), pool_k);
        if (verbose) std::fprintf(stderr, "%s pageable writer: %s%d slot%s, %zu MiB pinned transfer window\n",
            log_prefix.c_str(), forced_drain_slots ? "" : "up to ", num_pinned_slots,
            num_pinned_slots == 1 ? "" : "s", writer_window_bytes >> 20);
    }
    bool const pinned_pool = pool_ptr && !writer_window;
    if (pool_ptr && entries.size() > 1) {
        auto const backend = sycl_backend::queue().get_device().get_backend();
        if (writer_window || (pool_k == 28 && backend == sycl::backend::cuda)) {
            copying.emplace(sycl_backend::backend_name(backend));
            if (pinned_pool) writer_window.emplace(0);
        }
    }
    bool const reuse_idle_slots = (pinned_pool || writer_window) && !forced_drain_slots;
    if (verbose && pool_ptr) {
        double const gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr,
            "%s pool: storage=%.2f GiB pair_a=%.2f GiB pair_b=%.2f GiB "
            "sort_scratch=%.2f GiB %s=%s%dx%.2f GiB\n",
            log_prefix.c_str(),
            pool_ptr->storage_bytes * gib,
            pool_ptr->pair_a_bytes  * gib,
            pool_ptr->pair_b_bytes  * gib,
            pool_ptr->sort_scratch_bytes * gib,
            pinned_pool ? "pinned" : "pageable", reuse_idle_slots ? "up to " : "",
            num_pinned_slots, pool_ptr->pinned_bytes * gib);
    }

    // A one-slot ring still needs a queue that can accept the completed plot.
    bool const observe_layout = trial.tracking();
    bool const time_producer = observe_layout || opts.measure_stages;
    double const setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    Channel chan(static_cast<std::size_t>(
        std::max(1, num_pinned_slots - 1)));
    BatchOutputSlots slot_gate(num_pinned_slots, reuse_idle_slots);
    std::atomic<bool>     consumer_failed{false};
    std::exception_ptr    consumer_err;

    unsigned const host_threads = std::max(1u, available_cpu_threads());
    std::atomic<size_t> plots_failed_consumer{0};
    std::atomic<bool> device_lost{false};
    auto stop_consumer = [&](bool stop_all = true) {
        if (stop_all) stop_claiming();
        consumer_failed = true;
        chan.close();
        slot_gate.abort();
    };

    // Consumer: takes finished GpuPipelineResults and writes plot files.
    // Under continue_on_error, per-plot exceptions (e.g. ENOSPC for a
    // specific plot) are logged and the loop continues rather than
    // tearing down the batch. Only a complete file becomes visible, and
    // its publication barrier must finish before we report it as written.
    std::thread consumer([&, scope = capture_async_errors()] {
        ScopedAsyncErrors bind(scope);
        try {
            WorkItem item;
            while (chan.pop(item)) {
                auto const full_path = output_filename(item.entry);
                bool consumed = false;
                Clock::time_point released;
                auto release_input = [&] {
                    if (observe_layout) released = Clock::now();
                    slot_gate.signal_consumed();
                    consumed = true;
                };
                bool transferring = item.transfer.valid();
                try {
                    PlotStageTimes sample;
                    auto* stages = opts.measure_stages ? &sample : nullptr;
                    auto const waiting = stages && transferring ? Clock::now() : Clock::time_point{};
                    auto const fragments = transferring ? item.transfer.get() : item.result.fragments();
                    if (stages && transferring)
                        sample.transfer_wait = std::chrono::duration<double>(Clock::now() - waiting).count();
                    transferring = false;
                    sample.generation = item.generate_seconds;
                    sample.slot_wait = item.slot_wait_seconds;
                    auto const writing = observe_layout ? Clock::now() : Clock::time_point{};
                    std::filesystem::create_directories(private_storage_path(io::native_path(item.entry.out_dir), true));

                    std::uint64_t const plot_bytes = write_plot_file_parallel(
                        full_path,
                        fragments,
                        item.entry, 0, {}, opts.on_plot_visible, stages, release_input);

                    double const completion_offset = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start).count();
                    std::size_t const done_now = record_plot_completion(
                        res, plot_bytes, completion_offset, live, worker_id, item.entry, opts, stages);
                    if (observe_layout)
                        trial.observe(item.entry.out_dir, item.entry.raw, item.generate_seconds,
                            std::chrono::duration<double>(Clock::now() - writing).count(),
                            item.result.spill_bytes, item.result.spill_busy_seconds, item.result.spill_wait_seconds,
                            plot_bytes, item.before_slot_seconds, item.before_shared_slot_seconds,
                            std::chrono::duration<double>(released - writing).count());
                    if (verbose) {
                        std::fprintf(stderr, "%s consumer wrote plot %zu: %s\n",
                                     log_prefix.c_str(),
                                     item.index, full_path.c_str());
                    }
                    if (opts.progress) {
                        emit_progress_line(
                            progress_prefix, opts, live, done_now,
                            std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t_start).count());
                    }
                } catch (PlotInterrupted const&) {
                    live_retire_in_flight(live.workers[worker_id]);
                } catch (std::exception const& e) {
                    ++plots_failed_consumer;
                    live_fail(live, worker_id, progress_prefix, opts, t_start);
                    std::fprintf(stderr,
                        "%s plot %zu FAILED (%s %s): %s\n",
                        log_prefix.c_str(),
                        item.index, transferring ? "GPU transfer to" : "write", full_path.c_str(), e.what());
                    // The shared queue may report an asynchronous fault after
                    // transfer, including at the writer's publication check.
                    if (!is_cpu_device(device_id) && batch_device_lost(e)) device_lost = true;
                    if (!opts.continue_on_error || device_lost) {
                        stop_consumer(!opts.continue_on_error);
                        return;
                    }
                }
                // A failed transfer or compression can skip the callback.
                if (!consumed) release_input();
            }
        } catch (...) {
            consumer_err = std::current_exception();
            stop_consumer();
        }
    });

    // Starting the writer is part of setup. If it fails, this layout
    // has no claims and the queue can still admit another worker.
    res.work_start_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    std::size_t& local_idx = trial.begin_work();
    if (!trial.resumed) live_work_start(live, worker_id, res.work_start_seconds);
    size_t producer_failed = 0;
    std::optional<size_t> unqueued;

    // Producer (this thread): drives the GPU pipeline, hands off to consumer.
    try {
        std::size_t matching_end = 0;
        while (true) {
            if (consumer_failed) break;

            // Tail guard (default on): a slower card stops pulling once the faster
            // cards can drain what's left before it finishes one more plot, so it
            // never grabs a tail job a faster peer would clear sooner. A no-op for
            // the fastest worker (nobody strictly faster) and for single-worker
            // runs (no shared queue). See tail_guard_should_retire.
            if (shared_idx) {
                std::string why;
                if (tail_guard_should_retire(live, worker_id, *shared_idx, entries.size(), t_start, &why)) {
                    if (opts.verbose)
                        std::fprintf(stderr, "%s %s\n",
                                     log_prefix.c_str(), why.c_str());
                    break;
                }
            }

            // The next row still belongs to the queue. Reconfigure only if
            // the predicted saving pays for draining and rebuilding this worker.
            auto const left = pending();
            auto const first = entries.size() - left;
            if (observe_layout && left > 1 && trial.begin_review(entries[first].out_dir, entries[first].raw)) {
                auto const& next = entries[first];
                // A different output directory or encoding needs its own samples.
                // Cache the end of this run so long manifests are scanned once.
                if (matching_end <= first) {
                    matching_end = first + 1;
                    while (matching_end < entries.size() && entries[matching_end].out_dir == next.out_dir &&
                           entries[matching_end].raw == next.raw) ++matching_end;
                }
                size_t on_worker = matching_end - first;
                if (shared_idx) {
                    auto rate = [&](size_t i) {
                        auto const measured = worker_measured_s_per_plot(live.workers[i]);
                        auto const seconds = measured > 0 ? measured : live.worker_prior_s[i];
                        return seconds > 0 ? 1.0 / seconds : 0.0;
                    };
                    double const own = rate(worker_id);
                    double peers = 0;
                    for (size_t i = 0; i < live.workers.size(); ++i)
                        if (i != size_t(worker_id) && live.workers[i].available.load(std::memory_order_relaxed))
                            peers += rate(i);
                    if (own > 0 && peers > 0) on_worker = size_t(double(on_worker) * (own / (own + peers)));
                }
                if (on_worker > 1) {
                    auto const storage = inspect_spill_directory(true);
                    auto const space = storage.worker_space(live.workers[worker_id], live.gpu_temp_workers);
                    io::Stat scratch{}, destination{};
                    bool const shared_volume = storage.error.empty() && !io::inspect_path(storage.path, &scratch) &&
                        !io::inspect_path(next.out_dir, &destination) && scratch.st_dev == destination.st_dev;
                    if (trial.reconsider(next.out_dir, next.raw, on_worker, space, storage.mapping_error.empty(),
                                         shared_volume, setup_seconds)) {
                        if (verbose) std::fprintf(stderr, "%s adjusting output slots and scratch after measured generation and publication times\n",
                            log_prefix.c_str());
                        break;
                    }
                }
            }

            std::size_t const i = shared_idx
                ? shared_idx->fetch_add(1, std::memory_order_relaxed)
                : local_idx++;
            if (i >= entries.size()) break;

            auto const index = entries.indices[i];
            if (cancel_requested()) {
                std::fprintf(stderr,
                    "%s cancel received — stopping before plot %zu\n",
                    log_prefix.c_str(), index);
                break;
            }

            // Claim after the cancel check: an entry we bail out before touching
            // was never in flight, and leaving a phantom there would have the ETA
            // wait on a plot nobody is making.
            live_claim(live, worker_id, t_start, opts, progress_prefix);

            WorkItem item;
            int slot = 0;
            auto t_plot = std::chrono::steady_clock::now();
            try {
                if (skip_existing(i, res)) continue;
                GpuPipelineConfig cfg;
                cfg.plot_id  = entries[i].plot_id;
                cfg.k        = entries[i].k;
                cfg.strength = entries[i].strength;
                cfg.testnet  = entries[i].testnet;
                cfg.profile  = false;
                cfg.host_threads = host_threads;
                // Pool path reads the two-phase grant from cfg; the streaming path
                // reads it from stream_scratch. Both are set above.
                cfg.twophase_budget_bytes = twophase_budget_bytes;

                item.entry  = entries[i];
                item.index  = index;
                auto const generating = time_producer ? Clock::now() : Clock::time_point{};
                Clock::duration output_wait{};
                auto acquire_slot = [&] {
                    auto const waiting = time_producer ? Clock::now() : Clock::time_point{};
                    slot = slot_gate.acquire([&](int next) {
                        try {
                            if (pinned_pool) return pool_ptr->ensure_pinned(next, true) != nullptr;
                            GpuWriterWindow::reserve_slot(pageable_slots[next], cfg.k);
                            return true;
                        }
                        catch (InsufficientHostMemoryError const&) { return false; }
                        catch (std::bad_alloc const&) { return false; }
                    });
                    if (time_producer) {
                        item.before_slot_seconds = std::chrono::duration<double>(waiting - generating).count();
                        output_wait = Clock::now() - waiting;
                        item.slot_wait_seconds = std::chrono::duration<double>(output_wait).count();
                    }
                    return slot;
                };
                if (copying) {
                    item.result = writer_window->generate_pooled(cfg, *pool_ptr, acquire_slot, pageable_slots, item.transfer);
                } else if (pinned_pool) {
                    // The previous writer owns the slot until the final
                    // scatter or copy needs it.
                    item.result = run_gpu_pipeline(cfg, *pool_ptr, acquire_slot);
                } else if (writer_window) {
                    item.result = writer_window->generate(cfg, pool_ptr.get(), stream_scratch, [&]() -> auto& {
                        acquire_slot();
                        if (!reuse_idle_slots) GpuWriterWindow::reserve_slot(pageable_slots[slot], cfg.k);
                        return pageable_slots[slot];
                    });
                } else {
                    item.result = run_gpu_pipeline_streaming(cfg, stream_scratch, [&] {
                        auto const next = acquire_slot();
                        // The final sorted table and a free registered
                        // output slot have the same size and allocator.
                        if (!stream_scratch.share_writer_slot && stream_scratch.packed_workspace && stream_scratch.tiny_mode)
                            std::swap(stream_scratch.h_t2_meta, stream_pinned[next]);
                        return std::span<uint64_t>(stream_scratch.share_writer_slot
                            ? stream_scratch.shared_output() : stream_pinned[next], stream_pinned_cap);
                    });
                    // The writer owns the sorted T2 table. Give the next
                    // Xs partition the other table without copying the output.
                    if (stream_scratch.share_writer_slot && stream_scratch.packed_workspace && stream_scratch.tiny_mode &&
                        !stream_scratch.packed_workspace.device_meta_pages)
                        std::swap(stream_scratch.h_meta, stream_scratch.h_t2_meta);
                }
                if (time_producer) {
                    item.generate_seconds = std::chrono::duration<double>(Clock::now() - generating - output_wait).count();
                    auto const alternate = item.result.alternate_slot_request;
                    if (stream_scratch.packed_workspace && stream_scratch.share_writer_slot)
                        item.before_shared_slot_seconds = item.before_slot_seconds;
                    if (alternate != Clock::time_point{}) {
                        // Shared storage is needed before T1, so only the
                        // later, independent handoff can include a slot wait.
                        if (stream_scratch.share_writer_slot) {
                            item.before_shared_slot_seconds = item.before_slot_seconds;
                            item.before_slot_seconds = std::chrono::duration<double>(alternate - generating - output_wait).count();
                        } else {
                            item.before_shared_slot_seconds = std::chrono::duration<double>(alternate - generating).count();
                        }
                    }
                }
            } catch (BatchOutputSlots::Stopped const&) {
                unqueued = index;
                break;
            } catch (std::exception const& e) {
                // A reset can reach the driver before the queue reports it.
                // Cancellation during that wait must not hide a lost device.
                bool const lost = !is_cpu_device(device_id) && batch_device_lost(e);
                if (cancel_requested() && !lost) {
                    live_retire_in_flight(live.workers[worker_id]);
                    break;
                }
                ++producer_failed;
                live_fail(live, worker_id, progress_prefix, opts, t_start);
                std::fprintf(stderr,
                    "%s plot %zu FAILED (%s): %s\n",
                    log_prefix.c_str(), index, is_cpu_device(device_id) ? "SYCL CPU" : "GPU", e.what());
                if (lost) device_lost = true;
                if (!opts.continue_on_error) stop_claiming();
                if (!opts.continue_on_error || device_lost) break;
                continue;
            }

            if (verbose) {
                auto ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_plot).count();
                std::fprintf(stderr,
                    "%s producer finished %s for plot %zu in %.2f ms "
                    "(T1=%lu T2=%lu T3=%lu)\n",
                    log_prefix.c_str(), is_cpu_device(device_id) ? "SYCL CPU" : "GPU", index, ms,
                    (unsigned long)item.result.t1_count,
                    (unsigned long)item.result.t2_count,
                    (unsigned long)item.result.t3_count);
            }

            if (!chan.push(std::move(item))) {
                unqueued = index;
                break;
            }
            slot_gate.pushed(slot);
        }
    } catch (...) {
        chan.close();
        consumer.join();
        throw;
    }

    chan.close();
    consumer.join();

    if (verbose && pinned_pool) {
        int used = 0;
        for (auto* pinned : pool_ptr->h_pinned_t3) if (pinned) ++used;
        std::fprintf(stderr, "%s pool used %d of %d pinned output slot%s\n",
            log_prefix.c_str(), used, num_pinned_slots, num_pinned_slots == 1 ? "" : "s");
    }
    if (verbose && pool_ptr && (pool_ptr->t2_route != MatchRoute::unmeasured ||
                                pool_ptr->t3_route != MatchRoute::unmeasured)) {
        std::fprintf(stderr, "%s preferred matching algorithms: T2=%s T3=%s\n",
            log_prefix.c_str(), match_route_name(pool_ptr->t2_route), match_route_name(pool_ptr->t3_route));
    }
    if (consumer_failed && consumer_err) std::rethrow_exception(consumer_err);

    // Pinned buffers + streaming scratch are freed by
    // stream_buffers_guard on every exit path (including the rethrows
    // above and the producer's catch).

    // Compare a completed slice with its allowance. An allocation or write
    // failure already carries the cause and must keep its own exit status.
    if (declared_base_bytes && !producer_failed && !plots_failed_consumer.load() && !cancel_requested()) {
        // The sample includes the pool trial even when both tables
        // selected the fused kernel and returned its scratch.
        auto const scratch = std::max(twophase_bytes_held(), pool_ptr ? pool_ptr->match_trial_bytes : 0);
        auto const peak = vram.report(log_prefix, res.pipeline, declared_base_bytes, scratch, vram_safety_margin(), opts.verbose);
        // An overestimate can keep a usable tier out of reach. A sample
        // can also miss a short-lived allocation. Never fail this case.
        if (peak && declared_base_bytes > peak * 3 / 2)
            std::fprintf(stderr, "%s vram: WARNING: the %.0f MiB model is much higher than the %.0f MiB sampled drop. "
                "Other workloads and the sampling interval can affect this reading. Repeat on an idle GPU before "
                "reducing the estimate.\n", log_prefix.c_str(), declared_base_bytes / 1048576.0, peak / 1048576.0);
    }

    res.plots_failed  = producer_failed + plots_failed_consumer.load();
    if (consumer_failed) {
        fail_abandoned_batch_outputs<WorkItem>(chan, unqueued, opts.continue_on_error, cancel_requested(), [&](size_t index) {
            ++res.plots_failed;
            live_fail(live, worker_id, progress_prefix, opts, t_start);
            std::fprintf(stderr, "%s plot %zu FAILED: writer stopped before publication\n", log_prefix.c_str(), index);
        });
    }
    if (device_lost) res.lost_gpu_devices.insert(device_id);
    res.total_wall_seconds = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t_start).count();
    return res;
}

// Split the input and table work across the selected GPUs, gather the sorted
// fragments, then publish each plot while the next one is generated.
//
// Caller invariants (enforced in run_batch before this is called):
//   - opts.shard_plot is true
//   - device_ids.size() > 1
//   - entries is non-empty
BatchResult run_batch_sharded(PendingPlots entries, BatchOptions const& opts, std::vector<int> const& device_ids,
    std::chrono::steady_clock::time_point t_start, size_t total, BatchResult const& prior, size_t& claimed)
{
    BatchResult res;

    // Per-shard SYCL queues — one sycl::queue per target device.
    //
    // Earlier this loop went through the sycl_backend::queue() factory
    // which is a thread_local unique_ptr. From a single thread (which
    // is how the pipeline drives all shards today), the first call
    // wins: every shard pointer aliased the same queue, all bound to
    // whichever device the first call landed on. On the dev box that
    // looked fine because there was only one GPU; on real multi-GPU
    // hosts every shard's work piled onto device 0, OOMing the T2
    // phase at k>=28 even though the second card was idle.
    //
    // Construct the queues directly here, one owned by this function
    // (storage keeps them alive across pipeline.run() calls). Each
    // queue runs the SyclBackend selftest before pipeline use so a
    // miscompiled kernel on any of the shards surfaces here, not deep
    // in the streaming pipeline.
    auto const& gpu_devs = sycl_backend::usable_gpu_devices();
    std::vector<sycl_backend::QueuePtr> shard_queue_storage;
    shard_queue_storage.reserve(device_ids.size());
    std::vector<sycl::queue*> shard_queues;
    shard_queues.reserve(device_ids.size());
    for (int dev_id : device_ids) {
        if (is_cpu_device(dev_id)) {
            throw std::runtime_error(
                "run_batch_sharded: --cpu in --shard-plot is not "
                "supported (CPU device can't host the per-shard SYCL "
                "queues used by MultiGpuPlotPipeline).");
        }
        if (dev_id < 0 || dev_id >= static_cast<int>(gpu_devs.size())) {
            throw std::runtime_error(
                "run_batch_sharded: device id "
                + std::to_string(dev_id) + " out of range (found "
                + std::to_string(gpu_devs.size())
                + " usable GPU device(s))");
        }
        auto const& device = gpu_devs[static_cast<std::size_t>(dev_id)];
        if (auto reason = sycl_backend::plotting_error(device)) throw std::runtime_error(reason);
        if (device.get_backend() == sycl::backend::ocl) {
            size_t free = 0, total = 0;
            if (!device_memory_probe(dev_id, free, total))
                throw std::runtime_error("OpenCL plotting requires a matching free-memory counter");
        }
        auto q = sycl_backend::make_queue(device, sycl_backend::queue_error_handler(device));
        sycl_backend::validate_kernel_dispatch(*q);
        shard_queues.push_back(q.get());
        shard_queue_storage.push_back(std::move(q));
    }
    // Per-shard buffer pools: persist across plots in this batch so
    // the largest replicated allocations (full Xs, full T1/T2/T3
    // streams) avoid the malloc/free round-trip per plot. Pools live
    // on the stack here; their dtor frees device memory at function
    // return.
    std::vector<ShardBufferPool> shard_pools(device_ids.size());
    for (std::size_t k = 0; k < device_ids.size(); ++k) {
        shard_pools[k].attach(shard_queues[k]);
    }

    std::vector<MultiGpuShardContext> shard_ctx;
    shard_ctx.reserve(device_ids.size());
    for (std::size_t k = 0; k < device_ids.size(); ++k) {
        MultiGpuShardContext c{};
        c.queue     = shard_queues[k];
        c.device_id = device_ids[k];
        c.pool      = &shard_pools[k];
        shard_ctx.push_back(c);
    }

    // Producer/consumer overlap between the GPU pipeline and the plot
    // file writer. The producer (this thread) drives MultiGpuPlotPipeline
    // through every phase including the fragment D2H, then hands the
    // pipeline + target path off to the consumer thread, which calls
    // write_plot_file_parallel. While the consumer is FSE-encoding +
    // writing plot N, the producer is already running the GPU pipeline
    // for plot N+1 on the same shards. The pipeline pointer is moved
    // into the WriteJob so the pinned fragments stay alive until all
    // compression tasks join. Release them before the potentially slow
    // disk write, on the consumer thread.
    //
    // Channel depth=1: the queue holds at most one waiting job, plus
    // one in-flight at the consumer. Producer blocks on push when the
    // queue is full so we never accumulate finished plots in pinned
    // host memory. With sharded GPU compute ~10 s/plot at k=28 and
    // file write ~1 s/plot, the producer is the slow side and never
    // sees the back-pressure path in practice.
    struct WriteJob {
        std::unique_ptr<MultiGpuPlotPipeline> pipeline;
        std::string                           full_path;
        BatchEntry                            entry;
        size_t                                index;
    };

    std::mutex                   q_mu;
    std::condition_variable      cv_not_empty;
    std::condition_variable      cv_not_full;
    std::queue<WriteJob>         q;
    bool                         producer_done   = false;
    std::atomic<bool>            consumer_failed{false};
    std::atomic<std::size_t>     plots_failed_consumer{0};
    // One logical worker can have a previous row waiting for the writer.
    BatchProgress                live(1, total, prior, entries.size());

    std::thread consumer([&] {
        for (;;) {
            WriteJob job;
            {
                std::unique_lock<std::mutex> lock(q_mu);
                cv_not_empty.wait(lock, [&] {
                    return !q.empty() || producer_done;
                });
                if (q.empty()) return;  // drained + producer_done
                job = std::move(q.front());
                q.pop();
                cv_not_full.notify_one();
            }
            try {
                std::uint64_t const plot_bytes = write_plot_file_parallel(
                    job.full_path,
                    job.pipeline->fragments(),
                    job.entry, 0, {}, opts.on_plot_visible, nullptr, [&] { job.pipeline.reset(); });
                double const completion_offset = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::size_t const done_now = record_plot_completion(
                    res, plot_bytes, completion_offset, live, 0, job.entry, opts);
                if (opts.progress) {
                    emit_progress_line(
                        "[shard-plot]", opts, live, done_now,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_start).count());
                }
            } catch (PlotInterrupted const&) {
                live_retire_in_flight(live.workers[0]);
            } catch (std::exception const& e) {
                live_fail(live, 0, "[shard-plot]", opts, t_start);
                std::fprintf(stderr,
                    "[shard-plot] plot %zu FAILED writing '%s': %s\n",
                    job.index, job.entry.out_name.c_str(), e.what());
                ++plots_failed_consumer;
                if (!opts.continue_on_error) {
                    { std::lock_guard lock(q_mu); consumer_failed.store(true, std::memory_order_release); }
                    // Wake a producer that may be blocked on cv_not_full
                    // so it can observe consumer_failed and exit cleanly.
                    cv_not_full.notify_all();
                    return;
                }
            }
        }
    });

    std::size_t plots_failed_producer = 0;
    // Everything above — per-shard SYCL queues, shard pools, shard contexts — is
    // per-batch setup, not per-plot cost. Record where it ended: under --warmup 0
    // this is the bench's epoch, and leaving it at 0 amortised the whole
    // multi-GPU setup across every plot and quietly understated the rig.
    res.work_start_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    live_work_start(live, 0, res.work_start_seconds);

    for (auto index : entries.indices) {
        auto const& entry = entries.manifest[index];
        if (consumer_failed.load(std::memory_order_acquire) || cancel_requested()) {
            break;
        }
        ++claimed;
        live_claim(live, 0, t_start, opts, "[shard-plot]");
        try {
            if (skip_batch_output(entry, index, opts, res, live, t_start, "[shard-plot]")) continue;
            // Resolve target path before running so an out_dir failure
            // surfaces before the (~minutes) plot work.
            auto full_path = output_filename(entry);
            std::filesystem::create_directories(private_storage_path(io::native_path(entry.out_dir), true));

            auto pipeline = std::make_unique<MultiGpuPlotPipeline>(
                entry, opts, shard_ctx);
            pipeline->run();

            WriteJob job;
            job.pipeline   = std::move(pipeline);
            job.full_path  = std::move(full_path);
            job.entry      = entry;
            job.index      = index;

            {
                std::unique_lock<std::mutex> lock(q_mu);
                cv_not_full.wait(lock, [&] {
                    return q.size() < 1
                        || consumer_failed.load(std::memory_order_acquire);
                });
                if (consumer_failed.load(std::memory_order_acquire)) {
                    break;
                }
                q.push(std::move(job));
                cv_not_empty.notify_one();
            }
        } catch (PlotInterrupted const&) {
            // Leave this row for resume while the writer drains earlier plots.
            live_retire_in_flight(live.workers[0]);
            break;
        } catch (std::exception const& e) {
            std::fprintf(stderr,
                "[shard-plot] plot %zu FAILED (%s): %s\n",
                index, entry.out_name.c_str(), e.what());
            ++plots_failed_producer;
            live_fail(live, 0, "[shard-plot]", opts, t_start);
            if (batch_device_lost(e)) {
                // All the devices form one worker for this explicit strategy.
                res.lost_gpu_devices.insert(device_ids.begin(), device_ids.end());
                break;
            }
            if (!opts.continue_on_error) {
                break;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(q_mu);
        producer_done = true;
        cv_not_empty.notify_all();
    }
    consumer.join();

    res.plots_failed  = plots_failed_producer + plots_failed_consumer.load();
    res.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    return res;
}

uint64_t gpu_worker_budget(BatchOptions const& opts, uint64_t cpu_bytes)
{
    auto const available = host_free_bytes_now();
    uint64_t budget = available ? *available - std::min<uint64_t>(*available, host_memory_reserve()) : UINT64_MAX;
    if (opts.has_max_host_ram && opts.max_host_ram) budget = std::min(budget, opts.max_host_ram);
    return budget - std::min(budget, cpu_bytes);
}

static std::vector<int> admit_gpu_host_floors(std::vector<int> const& device_ids,
    std::map<int, uint64_t> const& host_floors, std::map<int, uint64_t> const& device_ram, BatchOptions const& opts, int k,
    GpuHostReservations& gpus, std::vector<std::string>* rejected)
{
    if (host_floors.empty()) return device_ids;
    auto budget = gpu_worker_budget(opts);
    bool const minimum = opts.has_max_host_ram && !opts.max_host_ram;
    std::vector<int> admitted;
    bool const fallback = !opts.cpu_selected() && std::none_of(device_ids.begin(), device_ids.end(),
        [&](int id) { return !host_floors.contains(id) || host_floors.at(id) <= budget; });
    for (int id : device_ids) {
        auto it = host_floors.find(id);
        if (it == host_floors.end()) { admitted.push_back(id); continue; }
        // A GPU-only request with no fit runs its first device alone for
        // the detailed allocation error.
        if ((fallback && id == device_ids.front()) || (it->second <= budget && (!minimum || gpus.floors.empty()))) {
            gpus.admit(id, it->second, k, device_ram.at(id));
            budget -= std::min(budget, it->second);
            admitted.push_back(id);
        } else if (rejected) {
            rejected->push_back(device_label(id) + ": selected tier needs at least " +
                std::to_string(it->second) + " host bytes; remaining budget " + std::to_string(budget) +
                (minimum ? " (--max-host-ram min admits one GPU)" : ""));
        }
    }
    return admitted;
}

std::vector<int> admit_batch_devices(BatchOptions const& opts, int k, int strength,
    std::string* gate_note, std::vector<std::string>* rejected,
    GpuHostReservations& gpus, cpu::BatchTeam& cpus, size_t jobs,
    BatchGpuSelection& selection, bool probe_single_gpu)
{
    validate_plot_parameters(k, strength);
    auto device_ids = batch_gpu_candidates(opts, selection, sycl_backend::auto_dispatchable_indices);
    if (opts.devices_specified && !opts.use_all_devices && opts.device_ids.empty() && !opts.cpu_selected())
        throw std::invalid_argument("no local devices selected");

    // Zero-config (no --devices and not --devices all) historically means "the
    // one default GPU, on the single-worker fast path" — signalled by leaving the
    // list empty. `--cpu` can join CPU workers to that implicit selection, and
    // appending them to an empty list would run CPU-ONLY, silently dropping the
    // default GPU. So when CPU workers join an implicit selection, materialise
    // the default GPU (device 0) so it shares the work queue.
    //
    // `--devices cpu` ALSO arrives here with an empty device_ids — CPU nodes are
    // tracked separately from GPU ids — but it is an EXPLICIT CPU-only request,
    // not zero-config. devices_specified tells the two apart, so we do not bolt
    // a GPU onto a run that named CPU and only CPU.
    bool const gpu_implicit = device_ids.empty() && !opts.use_all_devices
                              && !opts.devices_specified;
    if (gpu_implicit && selection.lost.empty()) {
        auto const id = sycl_backend::default_dispatch_index();
        if (id >= 0) device_ids.push_back(id);
    }
    auto const strategy = resolve_batch_strategy(opts);
    if (strategy == BatchStrategy::ShardPlot && device_ids.size() > 1) {
        auto const& tuning = plot_runtime_options();
        if (opts.has_max_host_ram || tuning.max_vram || tuning.vram_margin_specified ||
            tuning.vram_margin != tuning.default_vram_margin || tuning.check_vram)
            throw std::invalid_argument("shard mode has no per-device memory model for --max-host-ram, "
                "--max-vram, --vram-margin or --check-vram on; use --strategy work-queue for these controls");
    }
    if (strategy == BatchStrategy::PipelinePlot && plot_runtime_options().check_vram)
        throw std::invalid_argument("pipeline mode does not support --check-vram on; use --strategy work-queue "
            "for measured peak checks or --check-vram off for pipeline plotting");

    std::set<int> gpu_ids;
    std::set<std::string> physical_gpus;
    for (int id : device_ids) {
        if (is_cpu_device(id)) continue;
        if (!gpu_ids.insert(id).second)
            throw std::invalid_argument("duplicate GPU id would share an unreserved VRAM budget");
        if (device_ids.size() > 1) {
            auto const physical = gpu_physical_identity(id);
            if (!physical.empty() && !physical_gpus.insert(physical).second)
                throw std::invalid_argument("selected GPU ids share the same physical adapter: " + physical);
        }
    }

    // Validate the selection before committing to it, but only when something
    // else could carry the run — with a single worker there is nothing to fall
    // back to, and the original failure is a better message than "dropped".
    std::map<int, uint64_t> host_floors, device_ram;
    std::map<int, HostRamSpillInputs> disk_floor_inputs;
    if (strategy == BatchStrategy::WorkQueue && !device_ids.empty() &&
        (probe_single_gpu || device_ids.size() > 1 || opts.cpu_selected())) {
        std::optional<SpillDirectory> minimum_storage;
        bool checked_mapping = false;
        auto minimum_spill_problem = [&](HostRamSpillPlan const& plan) {
            if (!minimum_storage || (plan.reclaimable && !checked_mapping)) {
                checked_mapping = plan.reclaimable != 0;
                minimum_storage = inspect_spill_directory(checked_mapping);
            }
            return minimum_storage->problem(plan, UINT64_MAX, true);
        };
        auto budget = [&](int id, StreamingTier) -> std::pair<size_t, size_t> {
            sycl_backend::set_current_device_id(id);
            auto const mem = query_device_memory(); // creates the queue and checks dispatch
            if (plot_runtime_options().check_vram) {
                size_t free = 0, total = 0;
                if (!device_memory_probe(id, free, total, true))
                    throw std::runtime_error("no dedicated-memory measurement for --check-vram on");
            }
            auto const requested = requested_streaming_tier(opts, id);
            bool const allow_disk = opts.has_max_host_ram || opts.auto_host_ram_spill;
            uint64_t const worker_ram = opts.has_max_host_ram && opts.max_host_ram ? opts.max_host_ram : UINT64_MAX;
            if (auto plan = prefer_replay(opts, k, strength, requested, worker_ram, mem)) {
                device_ram[id] = 0;
                host_floors[id] = plan.host_budget();
                return {mem.free_bytes, resident::replay::peak(strength, plan)};
            }
            size_t const pool_bytes = requested ? 0 : GpuBufferPool::sizing_for_budget(k, false, strength, mem.free_bytes).device_bytes();
            auto pool_budget = mem.free_bytes;
            if (!requested && mem.shared_bytes) {
                auto const plain = tier_host_inputs(k, strength, StreamingTier::Plain, GpuWriterWindow::bytes_for(k, StreamingTier::Plain));
                pool_budget = mem.device_budget(worker_ram, plan_host_ram_spill(plain, false).resident);
            }
            bool const pool_fits = !requested && vram_fits(pool_budget, pool_bytes, vram_safety_margin());
            auto const chosen = requested ? *requested : pool_fits ? StreamingTier::Plain :
                batch_streaming_tier(k, strength, mem, worker_ram, allow_disk);
            auto const layout = batch_layout(k, strength, chosen, mem.free_bytes,
                                             opts.has_max_host_ram ? opts.max_host_ram : worker_ram);
            auto pin = tier_host_inputs(k, strength, chosen, GpuWriterWindow::bytes_for(k, chosen), layout.workspace);
            auto const minimum = plan_host_ram_spill(pin, allow_disk);
            auto const peak = pool_fits ? pool_bytes : layout.peak;
            device_ram[id] = mem.shared_bytes ? vram_peak_with_margin(peak, vram_safety_margin()) : 0;
            host_floors[id] = minimum.resident + device_ram.at(id);
            auto const device_budget = mem.device_budget(worker_ram, minimum.resident);
            if (minimum.spilled_bytes && opts.has_max_host_ram && !opts.max_host_ram) {
                // A min job runs on one GPU. Its complete layout must work
                // before it takes that slot from another selected device.
                if (vram_fits(device_budget, peak, vram_safety_margin())) {
                    auto const problem = minimum_spill_problem(minimum);
                    if (!problem.empty()) throw std::runtime_error(problem);
                }
            } else if (minimum.spilled_bytes) {
                disk_floor_inputs.emplace(id, pin);
            }
            return {device_budget, peak};
        };
        std::vector<std::string> dropped;
        device_ids = usable_batch_devices(opts, device_ids, budget, &dropped, &selection.lost);
        if (rejected) *rejected = dropped;
        if (device_ids.empty() && !opts.cpu_selected() && !dropped.empty()) {
            std::string msg = "no selected device passed plotting admission:";
            for (auto const& d : dropped) msg += "\n  - " + d;
            throw BatchGpuUnavailable(msg);
        }
    }
    // Which CPU nodes are in. `cpu` / `all` take every node the host has, as
    // `gpu` takes every card; `cpu0` names one, as `gpu0` does. An unselected
    // CPU yields an empty list, and everything below is then a no-op.
    std::vector<NumaNode> cpu_nodes;
    if (opts.cpu_selected()) {
        auto const topo = available_numa_nodes();
        if (opts.use_all_cpu_nodes || opts.cpu_node_ids.empty()) {
            cpu_nodes = topo;
        } else {
            for (int want : opts.cpu_node_ids) {
                auto const it = std::find_if(
                    topo.begin(), topo.end(),
                    [&](NumaNode const& n) { return n.node_id == want; });
                if (it != topo.end()) {
                    cpu_nodes.push_back(*it);
                } else if (gate_note) {
                    // Naming a node the host does not have is a typo worth
                    // saying out loud — silently plotting on fewer nodes than
                    // asked is the kind of thing nobody notices until the
                    // throughput number is unexplainable.
                    *gate_note = "no NUMA node " + std::to_string(want) +
                                 " available to this process — ignoring cpu" +
                                 std::to_string(want);
                }
            }
        }
    }

    // A change to the admitted GPU set also changes CPU headroom.
    auto const candidates = device_ids;
    auto const hardware_rejections = rejected ? rejected->size() : 0;
    auto const node_note = gate_note ? *gate_note : std::string{};
    auto place_workers = [&] {
        gpus = {};
        gpus.host_reserve = host_memory_reserve();
        if (rejected) rejected->resize(hardware_rejections);
        if (gate_note) *gate_note = node_note;
        device_ids = admit_gpu_host_floors(candidates, host_floors, device_ram, opts, k, gpus, rejected);
        return cpu_workers_that_fit(opts, k, strength, gpus, cpu_nodes, jobs, cpus, gate_note);
    };
    int cpu_count = place_workers();

    // Multiple workers share both a host budget and one temp directory. Probe
    // scratch only when a selected plan needs it. A lone GPU checks its own plan.
    std::map<int, uint64_t> temp_limits;
    for (auto const& [id, input] : disk_floor_inputs) temp_limits.emplace(id, UINT64_MAX);
    if (!disk_floor_inputs.empty() && gpus.floors.size() + cpu_count > 1) {
        auto const shares = gpus.shares(device_ids, gpu_worker_budget(opts, cpus.bytes));
        std::vector<int> users;
        std::vector<SpillSpaceRequest> requests;
        bool check_mapping = false;
        bool needs_disk = false;
        for (int id : device_ids) {
            auto const found = disk_floor_inputs.find(id);
            if (found == disk_floor_inputs.end() || !shares.contains(id)) continue;
            auto input = found->second;
            input.budget = shares.at(id) - std::min(shares.at(id), device_ram.at(id));
            auto const memory = plan_host_ram_spill(input, /*allow_disk=*/false);
            bool const required = memory.floor_bytes > input.budget;
            auto const plan = opts.has_max_host_ram || jobs > 1 || required ? plan_host_ram_spill(input) : memory;
            users.push_back(id);
            requests.push_back({plan.spilled_bytes, required, input});
            // Rebalancing can make a mapped table useful even if the first grant did not need it.
            check_mapping |= plan_host_ram_spill(found->second).reclaimable != 0;
            needs_disk |= required || (gpus.floors.size() > 1 && plan.spilled_bytes);
        }
        if (needs_disk) {
            auto const storage = inspect_spill_directory(check_mapping);
            bool const can_map = storage.mapping_error.empty();
            for (auto& request : requests) {
                if (request.bytes && (!can_map || request.bytes > storage.available))
                    request.bytes = plan_host_ram_spill(request.host, storage.available, can_map).spilled_bytes;
            }
            auto const limits = share_spill_space(requests, storage.available, can_map);
            // A GPU that missed initial placement may later replace one whose
            // scratch is unavailable. Its host floor must be feasible without it.
            for (auto& [id, limit] : temp_limits) limit = 0;
            for (size_t i = 0; i < users.size(); ++i) temp_limits.at(users[i]) = limits[i];
            bool changed = false;
            for (auto const& [id, input] : disk_floor_inputs) {
                auto const floor = device_ram.at(id) + minimum_host_ram_for_temp_space(input, temp_limits.at(id), can_map);
                if (floor != host_floors.at(id)) {
                    host_floors[id] = floor;
                    changed = true;
                }
            }
            if (changed) cpu_count = place_workers();
        }
    }
    gpus.temp_limits = std::move(temp_limits);

    for (auto const& worker : cpus.workers) device_ids.push_back(cpu_device_id(worker.node));
    return device_ids;
}

} // namespace pos2gpu
