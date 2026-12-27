// Run consecutive plots across two or three GPU stages with a bounded writer.
#pragma once
#include "host/BatchBackend.hpp"
#include "host/BatchProgress.hpp"
#include "host/Cancel.hpp"
#include "host/MultiGpuPipelineParallel.hpp"
#include "host/NumaTopology.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/WindowsFile.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace pos2gpu {

inline BatchResult run_batch_pipeline_plot(PendingPlots entries,
    BatchOptions const& opts, std::vector<int> const& device_ids, std::chrono::steady_clock::time_point t_start,
    size_t total, BatchResult const& prior)
{
    BatchResult res{};
    if (opts.has_max_host_ram)
        throw std::invalid_argument("pipeline mode does not support --max-host-ram spill budgets; use work-queue mode");
    if (device_ids.size() != 2 && device_ids.size() != 3) {
        throw std::runtime_error(
            "run_batch_pipeline_plot: --pipeline-plot requires 2 or 3 device "
            "ids (got " + std::to_string(device_ids.size()) + ")");
    }
    for (int id : device_ids) {
        if (id < 0) throw std::runtime_error(
            "run_batch_pipeline_plot: device ids must be non-negative");
    }
    if (!opts.pipeline_tiers.empty() &&
        opts.pipeline_tiers.size() != device_ids.size())
    {
        throw std::runtime_error(
            "run_batch_pipeline_plot: pipeline_tiers must be empty or match "
            "device_ids size (got " +
            std::to_string(opts.pipeline_tiers.size()) + " tiers vs " +
            std::to_string(device_ids.size()) + " devices)");
    }

    // This shape has a uniform k and strength. Its final short run may need
    // fewer slots than the configured depth.
    int const depth = int(std::min(entries.size(), size_t(opts.pipeline_depth > 0 ? opts.pipeline_depth : 2)));
    auto const& resolved_tiers = opts.pipeline_tiers;
    PipelineDeviceAssignment assign;
    try {
        assign = select_pipeline_devices(device_ids, entries[0].k, entries[0].strength, depth, resolved_tiers);
    } catch (std::exception const& e) {
        // A different shape may fit a tight budget. It cannot repair a
        // failed device, so preserve the backend's terminal error.
        if (cancel_requested() || batch_device_lost(e)) throw;
        throw BatchGpuUnavailable(e.what());
    }
    auto const& staged_devices    = assign.dev_ids;
    auto const& stage_vram_bytes  = assign.dev_vram_bytes;
    bool const reordered          = assign.reordered;

    if (opts.verbose) {
        std::fprintf(stderr, "[pipeline-plot] %zu plots:", entries.size());
        for (std::size_t s = 0; s < staged_devices.size(); ++s) {
            double const gb = static_cast<double>(stage_vram_bytes[s]) / 1.0e9;
            std::fprintf(stderr, " stage %zu on gpu%d (%.1f GB)%s",
                         s + 1, staged_devices[s], gb,
                         (s + 1 == staged_devices.size()) ? "" : " →");
        }
        std::fprintf(stderr, "%s (depth=%d)\n",
                     reordered ? " [reordered by VRAM]" : "", depth);
    }

    // Convert BatchEntry sequence to GpuPipelineConfig sequence.
    std::vector<GpuPipelineConfig> cfgs;
    cfgs.reserve(entries.size());
    unsigned const host_threads = std::max(1u, available_cpu_threads());
    for (auto index : entries.indices) {
        auto const& e = entries.manifest[index];
        GpuPipelineConfig cfg;
        cfg.k        = e.k;
        cfg.strength = e.strength;
        cfg.testnet  = e.testnet;
        cfg.plot_id  = e.plot_id;
        cfg.host_threads = host_threads;
        cfgs.push_back(cfg);
    }

    // The final stage moves each result to a bounded writer queue.
    // Encoding and publication can overlap the next GPU stages.
    struct WriteJob {
        int                                idx;
        PipelineParallelSplitResult        result;
    };
    std::mutex              q_mtx;
    std::condition_variable q_cv;
    std::queue<WriteJob>    q;
    std::atomic<bool>       q_done{false};
    std::atomic<bool>       writer_abort{false};
    std::atomic<bool>       stop_claiming{false};

    std::atomic<std::size_t> plots_failed_ct{0};
    // One logical worker, with multiple rows in the stages and writer.
    BatchProgress live(1, total, prior, entries.size());

    auto writer_fn = [&]() {
        while (true) {
            WriteJob job;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&] {
                    return !q.empty() || q_done.load();
                });
                if (q.empty()) return;  // q_done && drained → exit
                job = std::move(q.front());
                q.pop();
                q_cv.notify_all();
            }
            // Drop pending work if a prior write failed and the
            // batch is in "stop on first failure" mode.
            if (writer_abort.load()) continue;

            auto const& entry = entries[static_cast<std::size_t>(job.idx)];
            try {
                if (skip_batch_output(entry, entries.indices[job.idx], opts, res, live, t_start, "[pipeline-plot]")) continue;
                auto const full_path = output_filename(entry);
                std::filesystem::create_directories(private_storage_path(group_grow::file_io::native_path(entry.out_dir), true));

                auto const fragment_count = job.result.fragments().size();
                std::uint64_t const plot_bytes = write_plot_file_parallel(
                    full_path,
                    job.result.fragments(),
                    entry, 0, {}, opts.on_plot_visible, nullptr, [&] { job.result = {}; });
                double const completion_offset = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::size_t const done_now = record_plot_completion(
                    res, plot_bytes, completion_offset, live, 0, entry, opts);
                if (opts.progress) {
                    emit_progress_line(
                        "[pipeline-plot]", opts, live, done_now,
                        std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t_start).count());
                }
                if (opts.verbose) {
                    std::fprintf(stderr,
                        "[pipeline-plot] wrote %s (%zu fragments)\n",
                        full_path.c_str(), fragment_count);
                }
            } catch (PlotInterrupted const&) {
                // The handoff has not completed. Leave this row for resume
                // and drain any plots the pipeline has already produced.
                live_retire_in_flight(live.workers[0]);
                stop_claiming.store(true);
            } catch (std::exception const& e) {
                std::fprintf(stderr,
                    "[pipeline-plot] plot %zu FAILED (%s): %s\n",
                    entries.indices[job.idx], entry.out_name.c_str(), e.what());
                ++plots_failed_ct;
                live_fail(live, 0, "[pipeline-plot]", opts, t_start);
                if (!opts.continue_on_error) {
                    { std::lock_guard lock(q_mtx); writer_abort.store(true); }
                    stop_claiming.store(true);
                    q_cv.notify_all();
                }
            }
        }
    };

    std::thread writer(writer_fn);

    double writer_wait_seconds = 0;
    auto on_plot_complete =
        [&](int cfg_idx, PipelineParallelSplitResult result) {
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                if (q.size() >= static_cast<size_t>(depth)) {
                    auto const wait = std::chrono::steady_clock::now();
                    q_cv.wait(lk, [&] { return q.size() < static_cast<size_t>(depth) || writer_abort.load(); });
                    writer_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - wait).count();
                }
                if (writer_abort.load()) return;
                q.push(WriteJob{cfg_idx, std::move(result)});
            }
            q_cv.notify_one();
        };

    // Start this shape's measurement after all GPU stages are ready.
    bool ready = false;
    auto on_ready = [&]() {
        ready = true;
        res.work_start_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        live_work_start(live, 0, res.work_start_seconds);
    };

    std::vector<PipelineStageStats> stage_stats;

    auto on_plot_error = [&](int cfg_idx, std::exception const& e) {
        if (cancel_requested()) return;
        std::fprintf(stderr, "[pipeline-plot] plot %zu FAILED (GPU): %s\n", entries.indices[cfg_idx], e.what());
        ++plots_failed_ct;
        live_fail(live, 0, "[pipeline-plot]", opts, t_start);
        if (!opts.continue_on_error) stop_claiming.store(true);
    };
    auto finish_writer = [&] {
        { std::lock_guard lock(q_mtx); q_done.store(true); }
        q_cv.notify_all();
        writer.join();
    };
    try {
        run_pipeline_parallel_batch(
            cfgs, staged_devices, depth, resolved_tiers, on_plot_complete,
            on_ready, &stage_stats, on_plot_error, [&] { return stop_claiming.load(); },
            [&] { live_claim(live, 0, t_start, opts, "[pipeline-plot]"); });
    } catch (...) {
        // Make sure the writer thread can exit even if the
        // orchestrator throws — otherwise we leak the std::thread.
        finish_writer();
        throw;
    }

    finish_writer();

    res.plots_failed  = plots_failed_ct.load();
    // Both backends report a rejected stage budget or boundary allocation
    // through on_plot_error before any stage can claim a row.
    res.gpu_admission_failed = !ready && res.plots_failed;
    res.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();

    // A failed or cancelled shape can have stage work after the last
    // successful write. In that case include the drain in the denominator.
    bool const published = res.plots_written == cfgs.size() && !res.completion_seconds.empty();
    double const elapsed = (published ? res.completion_seconds.back() : res.total_wall_seconds) - res.work_start_seconds;
    if (opts.verbose && ready && !stage_stats.empty() && elapsed > 0) {
        std::fprintf(stderr, "[pipeline-plot] %.2f s from ready to %s, stages overlap:\n",
                     elapsed, published ? "publication" : "shutdown");
        for (auto const& stage : stage_stats) {
            std::fprintf(stderr,
                "[pipeline-plot]   stage %d  gpu%d  %s  %zu plot%s  working %.2f s (%.0f%%)  waiting for %s %.2f s\n",
                stage.stage + 1, stage.device_id, stage.tier == PipelineStageTier::Minimal ? "Minimal" : "Tiny",
                stage.plots, stage.plots == 1 ? "" : "s", stage.busy_seconds, 100.0 * stage.busy_seconds / elapsed,
                stage.stage ? "input" : "a free slot", stage.wait_seconds);
        }
        std::fprintf(stderr, "[pipeline-plot]   handoff to writer %.2f s, including %.2f s waiting for queue space\n",
                     stage_stats.back().handoff_seconds, writer_wait_seconds);
    }
    res.record_single_worker(device_ids.front(), "pipeline-plot", staged_devices);
    return res;
}

} // namespace pos2gpu
