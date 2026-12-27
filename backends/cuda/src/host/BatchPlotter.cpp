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
#include "host/NativeStreamingWorkspace.hpp"
#include "host/HostMemory.hpp"
#include "host/PlotParameters.hpp"
#include "host/HostRamPolicy.hpp"  // plan_host_ram_spill — the spill budget policy
#include "host/MultiGpuPlotPipeline.hpp"        // --shard-plot path (Phase 2.2+)
#include "host/MultiGpuPipelineParallel.hpp"   // --pipeline-plot path (Phase 2.1d)
#include "host/PlotFileWriterParallel.hpp"
#include "host/TempFile.hpp"  // resolve_dir / dir_is_ram_backed — spill temp-dir guard
#include "gpu/GpuDeviceList.hpp"
#include "gpu/CudaDeviceList.hpp"
#include "gpu/CudaError.hpp"
#include "gpu/DeviceIds.hpp"  // kCpuDeviceId for the --cpu device-list mixin
#include "host/NumaTopology.hpp"  // CPU-node enumeration + per-worker pinning

// Deliberately no pos2-chip includes here — see PlotFileWriterParallel.cpp.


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
#include <sstream>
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

void initialize_aes_tables();

bool batch_device_lost(std::exception const& error)
{
    auto const* cuda = dynamic_cast<CudaError const*>(&error);
    return cuda && cuda->device_lost();
}

namespace {

namespace io = group_grow::file_io;
struct WorkItem {
    BatchEntry        entry;
    GpuPipelineResult result;
    double generate_seconds = 0;
    double slot_wait_seconds = 0;
    double before_slot_seconds = 0;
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


HostRamSpillInputs tier_host_inputs(int k, StreamingTier tier, int strength, resident::Workspace packed = {})
{
    auto const slots = plot_runtime_options().drain_slots;
    auto host = native_streaming_host_inputs(k, tier, slots ? slots : GpuBufferPool::kNumPinnedBuffers,
                                             slots != 0, strength, packed);
    host.can_share_metadata = packed && tier != StreamingTier::Plain;
    return host;
}

resident::Plan batch_layout(int k, int strength, StreamingTier tier, uint64_t room, uint64_t host_budget)
{
    return batch_streaming_plan(k, tier, strength, room, host_budget, [&](resident::Workspace packed, bool disk) {
        return plan_host_ram_spill(tier_host_inputs(k, tier, strength, packed), disk).resident;
    });
}

replay::Plan prefer_replay(BatchOptions const& opts, int k, int strength, std::optional<StreamingTier> requested,
                           uint64_t host, DeviceMemInfo const& mem)
{
    auto const margin = vram_safety_margin();
    return resident::replay::prefer(k, strength, requested, host, mem.free_bytes, margin,
        plot_runtime_options().drain_slots, [&](StreamingTier tier) {
            auto const layout = batch_layout(k, strength, tier, mem.free_bytes, host);
            if (!vram_fits(mem.free_bytes, layout.peak, margin)) return false;
            auto input = tier_host_inputs(k, tier, strength, layout.workspace);
            input.budget = host;
            input.pending = 1;
            return plan_host_ram_spill(input, /*allow_disk=*/false).meets_budget;
        }, false, opts.has_max_host_ram && !opts.auto_host_ram_spill);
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
        auto const need = plan.disk_extent;
        if (!need) return {};
        if (!error.empty()) return error;
        if (plan.fits_temp_space(std::min(available, share), mapping_error.empty())) return {};
        if (plan.reclaimable && !mapping_error.empty()) {
            if (minimum) return mapping_error +
                " Alternatively, use a numeric --max-host-ram to keep these tables in RAM if they fit.";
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
    if (is_cpu_device(device_id)) return synchronous({});

    if (device_id < 0) device_id = default_gpu_device();
    if (device_id < 0) throw std::runtime_error("No usable CUDA GPU found. Use --devices cpu for CPU plotting.");
    bind_current_device(device_id);
    initialize_aes_tables();
    bool const verbose = opts.verbose;
    BatchResult res;
    auto const k = entries[0].k;
    auto const strength = entries[0].strength;
    bool const testnet = entries[0].testnet;
    auto const& tuning = plot_runtime_options();
    bool const check_vram = tuning.check_vram;
    VramWatchdog vram(device_id, check_vram, dedicated_device_memory, watchdog_device_memory);
    auto const device = query_device_memory();
    if (!device.total_bytes) throw std::runtime_error("Cannot read the selected CUDA device's memory budget");
    auto const host = host_free_bytes_now();
    auto const available = std::min<uint64_t>(
        host ? *host - std::min<uint64_t>(*host, streaming_host_reserve()) : UINT64_MAX,
        live.workers[worker_id].gpu_host_share.value_or(UINT64_MAX));
    if (!available) throw std::runtime_error(log_prefix + " no host RAM available after reservations");
    uint64_t const budget = opts.has_max_host_ram ? std::min(opts.max_host_ram, available) : available;
    auto const requested = requested_streaming_tier(opts, device_id);
    if (auto plan = prefer_replay(opts, k, strength, requested, budget, device))
        return replay::run(vram, synchronous, plan, strength, log_prefix, opts);
    auto const margin = vram_safety_margin();
    std::unique_ptr<GpuBufferPool> pool_ptr;
    std::unique_ptr<NativeStreamingWorkspace> workspace;
    std::vector<NativePinnedBuffer<uint64_t>> stream_pinned;
    bool share_writer_slot = false;
    size_t const stream_pinned_cap = match_phase_capacity(k);
    int num_pinned_slots = 0;
    uint64_t model = 0, match_extra = 0;

    auto pool_inputs = tier_host_inputs(k, StreamingTier::Plain, strength);
    pool_inputs.budget = budget;
    pool_inputs.pending = pending();
    auto const ring = plan_host_ram_spill(pool_inputs);
    if (!requested && ring.meets_budget && ring.resident <= available &&
        vram_fits(device.free_bytes, GpuBufferPool::sizing_for_budget(k, testnet, strength, device.free_bytes).device_bytes(), margin)) {
        try {
            // Keep the first host slot mandatory during admission; additional
            // automatic slots are allocated only if the writer falls behind.
            int const initial_slots = tuning.drain_slots ? ring.pinned_slots : 1;
            pool_ptr = std::make_unique<GpuBufferPool>(k, strength, testnet, device.free_bytes, initial_slots);
            num_pinned_slots = ring.pinned_slots;
            model = pool_ptr->required_device_bytes + pool_ptr->frags_dedicated_bytes;
            res.pipeline = "pooled";
        } catch (InsufficientVramError const&) {
            // Another process can consume VRAM between the measurement and allocation.
        }
    }
    if (!pool_ptr) {
        auto const free = query_device_memory().free_bytes;
        std::string reasons;
        uint64_t smallest_host_need = UINT64_MAX;
        for (auto tier : native_tiers) {
            if (requested && *requested != tier) continue;
            auto const layout = batch_layout(k, strength, tier, free, budget);
            auto const peak = layout.peak;
            auto input = tier_host_inputs(k, tier, strength, layout.workspace);
            input.budget = budget;
            input.pending = pending();
            if (input.pending) {
                auto const& next = entries[entries.size() - input.pending];
                input.timing = trial.sample_for(next.out_dir, next.raw, int(tier));
            }
            auto const ram_only = plan_host_ram_spill(input, /*allow_disk=*/false);
            auto const try_disk = opts.has_max_host_ram ||
                (opts.auto_host_ram_spill && (entries.size() > 1 || !ram_only.meets_budget));
            auto plan = try_disk ? plan_host_ram_spill(input) : ram_only;
            std::string reason;
            if (!vram_fits(free, peak, margin))
                reason = "needs " + fmt_alloc_bytes(vram_peak_with_margin(peak, margin)) + " of VRAM";
            else if (!plan.meets_budget || plan.resident > available) {
                reason = "needs " + fmt_alloc_bytes(plan.resident) + " of host RAM";
                smallest_host_need = std::min(smallest_host_need, plan.resident);
            } else if (plan.disk_extent) {
                auto const storage = inspect_spill_directory(plan.reclaimable != 0, log_prefix);
                auto const& worker = live.workers[worker_id];
                auto const share = storage.worker_space(worker, live.gpu_temp_workers);
                reason = storage.problem(plan, share, opts.has_max_host_ram && !opts.max_host_ram);
                // A numeric cap constrains the resident peak. Only "min" requests
                // every routable table on disk even when a smaller ring could fit.
                if (!reason.empty() && (!opts.has_max_host_ram || opts.max_host_ram)) {
                    plan = plan_host_ram_spill(input, share, storage.mapping_error.empty());
                    if (plan.meets_budget && plan.resident <= available) {
                        reason.clear();
                    } else {
                        reason += " With this scratch allowance, this tier needs at least " + fmt_alloc_bytes(plan.floor_bytes) +
                                  " of host RAM.";
                        smallest_host_need = std::min(smallest_host_need, plan.floor_bytes);
                    }
                }
            }
            if (!reason.empty()) {
                reasons += std::string("\n  ") + native_tier_name(tier) + ": " + reason;
                continue;
            }
            workspace = std::make_unique<NativeStreamingWorkspace>(k, strength, tier, plan, free, opts.quiet, layout.workspace);
            workspace->scratch().check_vram = check_vram;
            if (try_disk) trial.track(input, plan, int(tier));
            num_pinned_slots = plan.pinned_slots;
            share_writer_slot = plan.share_writer_slot;
            workspace->scratch().share_writer_slot = share_writer_slot;
            if (share_writer_slot && verbose)
                std::fprintf(stderr, "%s sharing a metadata buffer with the output writer\n", log_prefix.c_str());
            for (int i = 0; !share_writer_slot && i < num_pinned_slots; ++i)
                stream_pinned.emplace_back(stream_pinned_cap);
            model = peak;
            res.pipeline = native_tier_name(tier);
            if (plan.disk_extent && !opts.quiet)
                std::fprintf(stderr, "%s %s spill: %llu MiB temporary space, %llu MiB resident host RAM\n",
                    log_prefix.c_str(), native_tier_name(tier), (unsigned long long)(plan.disk_extent >> 20),
                    (unsigned long long)(plan.resident >> 20));
            break;
        }
        if (!workspace) {
            // A zero planner budget requests maximum spill. The worker still has
            // its measured headroom and its share of the batch's RAM.
            auto const worker_budget = budget ? budget : available;
            bool const cap_limits = worker_budget < available;
            std::string message = log_prefix + " no CUDA streaming tier fits. The VRAM plotting budget is " +
                                  fmt_alloc_bytes(free) + ".";
            if (worker_budget == UINT64_MAX)
                message += " Host RAM availability for this worker is unknown";
            else
                message += " The host RAM budget for this worker is " + fmt_alloc_bytes(worker_budget) +
                           " after reservations";
            if (opts.has_max_host_ram) {
                if (!opts.max_host_ram) message += " (--max-host-ram min)";
                else if (opts.max_host_ram == worker_budget) message += " (--max-host-ram)";
                else message += " (--max-host-ram " + fmt_alloc_bytes(opts.max_host_ram) + ")";
            }
            message += ".";
            if (cap_limits && available != UINT64_MAX)
                message += " Before the cap, this worker has " + fmt_alloc_bytes(available) + " available.";
            if (smallest_host_need != UINT64_MAX) {
                if (opts.has_max_host_ram && opts.max_host_ram && opts.max_host_ram < smallest_host_need)
                    message += " Raise --max-host-ram to allow more host RAM.";
                if (smallest_host_need > available) message += " Increase the host RAM available to this worker.";
            }
            throw InsufficientVramError(message + reasons);
        }
    }
    bool const reuse_idle_slots = pool_ptr && !tuning.drain_slots;
    if (!opts.quiet && !pool_ptr)
        std::fprintf(stderr, "%s streaming tier: %s (%llu MiB device model, %d output slot%s)\n",
            log_prefix.c_str(), res.pipeline.c_str(), (unsigned long long)(model >> 20),
            num_pinned_slots, num_pinned_slots == 1 ? "" : "s");
    else if (verbose && pool_ptr)
        std::fprintf(stderr, "%s pooled pipeline (%s%d pinned output slot%s)\n",
            log_prefix.c_str(), reuse_idle_slots ? "up to " : "", num_pinned_slots, num_pinned_slots == 1 ? "" : "s");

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
    auto stop_consumer = [&](bool stop_team = true) {
        if (stop_team) stop_claiming();
        consumer_failed = true;
        chan.close();
        slot_gate.abort();
    };

    // Consumer: takes finished GpuPipelineResults and writes plot files.
    // Under continue_on_error, per-plot exceptions (e.g. ENOSPC for a
    // specific plot) are logged and the loop continues rather than
    // tearing down the batch. Only a complete file becomes visible, and
    // its publication barrier must finish before we report it as written.
    std::thread consumer([&] {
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
                try {
                    PlotStageTimes sample;
                    auto* stages = opts.measure_stages ? &sample : nullptr;
                    sample.generation = item.generate_seconds;
                    sample.slot_wait = item.slot_wait_seconds;
                    auto const writing = observe_layout ? Clock::now() : Clock::time_point{};
                    std::filesystem::create_directories(private_storage_path(io::native_path(item.entry.out_dir), true));

                    // Keep the slot until its D2H and all writer reads finish.
                    bool const timed_copy = stages && item.result.d2h_done_event;
                    auto const waiting = timed_copy ? Clock::now() : Clock::time_point{};
                    wait_pipeline_d2h(item.result);
                    if (timed_copy)
                        sample.transfer_wait = std::chrono::duration<double>(Clock::now() - waiting).count();
                    std::uint64_t const plot_bytes = write_plot_file_parallel(
                        full_path,
                        item.result.fragments(),
                        item.entry, 0, {}, opts.on_plot_visible, stages, release_input);

                    double const completion_offset = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start).count();
                    std::size_t const done_now = record_plot_completion(
                        res, plot_bytes, completion_offset, live, worker_id, item.entry, opts, stages);
                    if (observe_layout)
                        trial.observe(item.entry.out_dir, item.entry.raw, item.generate_seconds,
                            std::chrono::duration<double>(Clock::now() - writing).count(),
                            item.result.spill_bytes, item.result.spill_busy_seconds, item.result.spill_wait_seconds,
                            plot_bytes, item.before_slot_seconds, share_writer_slot ? item.before_slot_seconds : 0,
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
                        "%s plot %zu FAILED (write %s): %s\n",
                        log_prefix.c_str(),
                        item.index, full_path.c_str(), e.what());
                    if (batch_device_lost(e)) device_lost = true;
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
                cfg.profile  = tuning.phase_timing;
                cfg.host_threads = host_threads;

                item.entry  = entries[i];
                item.index  = index;
                auto const generating = time_producer ? Clock::now() : Clock::time_point{};
                Clock::duration output_wait{};
                auto acquire_slot = [&] {
                    auto const waiting = time_producer ? Clock::now() : Clock::time_point{};
                    slot = slot_gate.acquire([&](int next) {
                        try { return pool_ptr->ensure_pinned(next) != nullptr; }
                        catch (CudaError const& e) {
                            if (e.code != cudaErrorMemoryAllocation) throw;
                            (void)cudaGetLastError();
                            return false;
                        }
                        catch (std::bad_alloc const&) { return false; }
                    });
                    if (time_producer) {
                        item.before_slot_seconds = std::chrono::duration<double>(waiting - generating).count();
                        output_wait = Clock::now() - waiting;
                        item.slot_wait_seconds = std::chrono::duration<double>(output_wait).count();
                    }
                    return slot;
                };
                if (pool_ptr) {
                    // Device tables are independent of the previous writer's
                    // host slot until this member submits its final D2H.
                    item.result = run_gpu_pipeline(cfg, *pool_ptr, acquire_slot);
                } else {
                    auto& scratch = workspace->scratch();
                    item.result = run_gpu_pipeline_streaming(cfg, scratch, [&] {
                        auto const next = acquire_slot();
                        if (!share_writer_slot && scratch.packed_workspace && scratch.tiny_mode)
                            workspace->exchange_sorted_table(stream_pinned[next]);
                        return std::span<uint64_t>(share_writer_slot ? scratch.shared_output()
                                                                    : stream_pinned[next].get(), stream_pinned_cap);
                    });
                    // Tiny sorted directly into the retired T2 table. The
                    // next Xs partition can use the other table immediately.
                    if (share_writer_slot && scratch.tiny_mode && !scratch.packed_workspace.device_meta_pages)
                        std::swap(scratch.h_meta, scratch.h_stage_meta);
                    match_extra = std::max(match_extra, item.result.match_extra_bytes);
                }
                if (time_producer)
                    item.generate_seconds = std::chrono::duration<double>(Clock::now() - generating - output_wait).count();
            } catch (BatchOutputSlots::Stopped const&) {
                unqueued = index;
                break;
            } catch (std::exception const& e) {
                bool const lost = batch_device_lost(e);
                if (cancel_requested() && !lost) {
                    live_retire_in_flight(live.workers[worker_id]);
                    break;
                }
                ++producer_failed;
                live_fail(live, worker_id, progress_prefix, opts, t_start);
                std::fprintf(stderr,
                    "%s plot %zu FAILED (%s): %s\n",
                    log_prefix.c_str(), index, "CUDA", e.what());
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
                    log_prefix.c_str(), "CUDA", index, ms,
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

    if (verbose && pool_ptr) {
        int used = 0;
        for (auto* pinned : pool_ptr->h_pinned_t3) if (pinned) ++used;
        std::fprintf(stderr, "%s pool used %d of %d pinned output slot%s\n",
            log_prefix.c_str(), used, num_pinned_slots, num_pinned_slots == 1 ? "" : "s");
    }
    if (consumer_failed && consumer_err) std::rethrow_exception(consumer_err);

    if (!producer_failed && !plots_failed_consumer.load() && !cancel_requested())
        vram.report(log_prefix, res.pipeline, model, match_extra, margin, verbose);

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

    // Keep the fragments through compression, then release them before
    // the disk write while the next member is computed.
    struct WriteJob {
        GpuPipelineResult output;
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
                    job.output.fragments(),
                    job.entry, 0, {}, opts.on_plot_visible, nullptr, [&] { job.output = {}; });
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
    // The command’s initial admission and worker setup is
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

            GpuPipelineConfig config;
            config.plot_id = entry.plot_id;
            config.k = entry.k;
            config.strength = entry.strength;
            config.testnet = entry.testnet;
            config.profile = plot_runtime_options().phase_timing;
            WriteJob job;
            job.output = run_cuda_sharded(config, device_ids, !opts.prefer_peer_copy);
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
    uint64_t budget = available ? *available - std::min<uint64_t>(*available, streaming_host_reserve()) : UINT64_MAX;
    if (opts.has_max_host_ram && opts.max_host_ram) budget = std::min(budget, opts.max_host_ram);
    return budget - std::min(budget, cpu_bytes);
}

static std::vector<int> admit_gpu_host_floors(std::vector<int> const& device_ids,
    std::map<int, uint64_t> const& host_floors, BatchOptions const& opts, int k,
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
            gpus.admit(id, it->second, k);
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
    auto device_ids = batch_gpu_candidates(opts, selection, [] {
        std::vector<int> ids;
        for (auto const& gpu : list_gpu_devices()) if (gpu.auto_dispatchable) ids.push_back(int(gpu.id));
        return ids;
    });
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
        auto const id = default_gpu_device();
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
    std::map<int, uint64_t> host_floors;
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
            bind_current_device(id);
            auto const mem = query_device_memory(); // creates the queue and checks dispatch
            if (plot_runtime_options().check_vram) {
                size_t free = 0, total = 0;
                if (!dedicated_device_memory(id, free, total))
                    throw std::runtime_error("no dedicated-memory measurement for --check-vram on");
            }
            auto const requested = requested_streaming_tier(opts, id);
            size_t const pool_bytes = requested ? 0 : GpuBufferPool::sizing_for_budget(k, false, strength, mem.free_bytes).device_bytes();
            bool const pool_fits = !requested && vram_fits(mem.free_bytes, pool_bytes, vram_safety_margin());
            bool const strict_minimum = opts.has_max_host_ram && !opts.max_host_ram;
            auto const host_cap = opts.has_max_host_ram ? opts.max_host_ram : UINT64_MAX;
            if (auto plan = prefer_replay(opts, k, strength, requested, host_cap, mem)) {
                host_floors[id] = plan.host_budget();
                return {mem.free_bytes, resident::replay::peak(strength, plan)};
            }
            std::string spill_problem;
            auto const fit = std::find_if(native_tiers.begin(), native_tiers.end(), [&](StreamingTier t) {
                if (requested && *requested != t) return false;
                auto const layout = batch_layout(k, strength, t, mem.free_bytes, host_cap);
                if (!vram_fits(mem.free_bytes, layout.peak, vram_safety_margin())) return false;
                // A min job runs on one GPU. Its complete layout must work
                // before it takes that slot from another selected device.
                if (!strict_minimum || pool_fits) return true;
                auto const plan = plan_host_ram_spill(tier_host_inputs(k, t, strength, layout.workspace));
                if (!plan.disk_extent) return true;
                auto const problem = minimum_spill_problem(plan);
                if (spill_problem.empty()) spill_problem = problem;
                return problem.empty();
            });
            if (fit == native_tiers.end() && !spill_problem.empty()) throw std::runtime_error(spill_problem);
            auto const chosen = requested.value_or(pool_fits ? StreamingTier::Plain :
                fit != native_tiers.end() ? *fit : StreamingTier::Tiny);
            auto const layout = batch_layout(k, strength, chosen, mem.free_bytes, host_cap);
            auto pin = tier_host_inputs(k, chosen, strength, layout.workspace);
            bool const allow_disk = opts.has_max_host_ram || opts.auto_host_ram_spill;
            auto const minimum = plan_host_ram_spill(pin, allow_disk);
            host_floors[id] = minimum.resident;
            if (minimum.disk_extent && !strict_minimum)
                disk_floor_inputs.emplace(id, pin);
            return {mem.free_bytes, pool_fits ? pool_bytes : layout.peak};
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
        gpus.host_reserve = streaming_host_reserve();
        if (rejected) rejected->resize(hardware_rejections);
        if (gate_note) *gate_note = node_note;
        device_ids = admit_gpu_host_floors(candidates, host_floors, opts, k, gpus, rejected);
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
            input.budget = shares.at(id);
            auto const memory = plan_host_ram_spill(input, /*allow_disk=*/false);
            bool const required = memory.floor_bytes > input.budget;
            auto const plan = opts.has_max_host_ram || jobs > 1 || required ? plan_host_ram_spill(input) : memory;
            users.push_back(id);
            requests.push_back({plan.disk_extent, required, input});
            // Rebalancing can make a mapped table useful even if the first grant did not need it.
            check_mapping |= plan_host_ram_spill(found->second).reclaimable != 0;
            needs_disk |= required || (gpus.floors.size() > 1 && plan.disk_extent);
        }
        if (needs_disk) {
            auto const storage = inspect_spill_directory(check_mapping);
            bool const can_map = storage.mapping_error.empty();
            for (auto& request : requests) {
                if (request.bytes && (!can_map || request.bytes > storage.available))
                    request.bytes = plan_host_ram_spill(request.host, storage.available, can_map).disk_extent;
            }
            auto const limits = share_spill_space(requests, storage.available, can_map);
            // A GPU that missed initial placement may later replace one whose
            // scratch is unavailable. Its host floor must be feasible without it.
            for (auto& [id, limit] : temp_limits) limit = 0;
            for (size_t i = 0; i < users.size(); ++i) temp_limits.at(users[i]) = limits[i];
            bool changed = false;
            for (auto const& [id, input] : disk_floor_inputs) {
                auto const floor = minimum_host_ram_for_temp_space(input, temp_limits.at(id), can_map);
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
