// Resume, assign contiguous shapes and account for every batch row.
#include "host/BatchBackend.hpp"
#include "host/BatchCpuMemory.hpp"
#include "host/BatchGpuSelection.hpp"
#include "host/BatchGpuReplay.hpp"
#include "host/CpuPlotter.hpp"
#include "host/GpuDrainTrial.hpp"
#include "host/BatchPipelinePlot.hpp"
#include "host/BatchProgress.hpp"
#include "host/Cancel.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"
#include "host/JoiningThread.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "gpu/DeviceIds.hpp"
#include "gpu/GpuDeviceList.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#if defined(__linux__)
#include <cerrno>
#include <cstring>
#include <sys/resource.h>
#endif
#include <cstdio>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace pos2gpu {
namespace {
namespace io = group_grow::file_io;

// A finished name can survive a failed publication barrier in the running
// filesystem. Credit the same file that passed the header and index checks.
struct SyncedDirectory {
    io::Stat identity{};
    std::exception_ptr error;
    bool filesystem_synced = false;
};
using SyncedDirectories = std::map<std::filesystem::path, SyncedDirectory>;
void confirm_existing_plot(std::string const& filename, io::Stat const& observed, bool raw, SyncedDirectories* directories = nullptr,
    group_grow::publication::ManifestIndexes* indexes = nullptr)
{
    auto const path = io::native_path(filename);
    auto const use = io::FileUse::ordinary;
    auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    [[maybe_unused]] bool opaque_legacy = false;
#ifdef _WIN32
    bool const public_parent_synced = false;
#else
    io::Stat synced{};
    if (directories) {
        auto [item, first] = directories->try_emplace(parent);
        if (first) {
            try { io::sync_directory(parent, "plot publication directory", 0, &item->second.identity); }
            catch (...) { item->second.error = std::current_exception(); }
        }
        if (item->second.error) std::rethrow_exception(item->second.error);
        synced = item->second.identity;
    }
    else io::sync_directory(parent, "plot publication directory", 0, &synced);
    bool const public_parent_synced = true;
#endif
    if (!raw) try { group_grow::publication::sync_private_parent(path, indexes, public_parent_synced); }
    catch (group_grow::publication::UnreadableLegacyWork const&) {
#if defined(__linux__) || defined(_WIN32)
        // Both grouped and ordinary writers can publish the same final
        // bytes. Only a verified, read-only skip can confirm publication
        // without opening a foreign legacy source directory.
        group_grow::publication::check_other_indexes(path, parent / group_grow::farm_metadata_detail::group_work_directory, indexes);
        io::Stat pending{};
        if (!io::inspect_link(filename + ".partial", &pending, use) || (errno != ENOENT && errno != ENAMETOOLONG)) throw;
        opaque_legacy = true;
#else
        throw;
#endif
    }
#ifdef _WIN32
    (void)directories;
    auto open = [&](int access) {
        int const fd = io::open_file(path, access | io::close_on_exec | io::no_follow, 0600, use);
        if (fd < 0) throw std::filesystem::filesystem_error("open published plot for sync", path, {errno, std::generic_category()});
        group_grow::farm::inventory_detail::Handle file(fd);
        io::Stat held{};
        if (io::inspect_fd(fd, &held, use) || !io::same_file(observed, held))
            throw std::runtime_error("Plot changed during resume: " + filename);
        return file;
    };
    auto file = open(io::read_only);
    // Both Windows rename paths are write-through. Local NTFS explicitly flushes
    // rename metadata on the fallback's FILE_FLAG_WRITE_THROUGH handle.
    // On ReFS the fallback also relies on flushing the renamed file itself.
    if (!io::ntfs(io::handle(file.fd))) {
        file = open(io::read_write);
        io::sync_and_close(std::exchange(file.fd, -1), path, "published plot", use);
    }
#else
#ifdef __linux__
    if (opaque_legacy && (!directories || !directories->at(parent).filesystem_synced)) {
        group_grow::farm::inventory_detail::Handle directory(io::open_file(parent, io::read_only | io::directory | io::close_on_exec));
        io::Stat held{};
        if (io::inspect_fd(directory.fd, &held) || !io::same_file(synced, held))
            throw std::runtime_error("Plot directory changed before publication sync: " + filename);
        if (::syncfs(directory.fd))
            throw std::filesystem::filesystem_error("sync filesystem for legacy group publication", path, {errno, std::generic_category()});
        if (directories) directories->at(parent).filesystem_synced = true;
    }
#endif
    io::Stat current_parent{};
    if (io::inspect_path(parent, &current_parent) || !io::same_file(synced, current_parent))
        throw std::runtime_error("Plot publication directory changed during resume: " + filename);
#endif
    io::Stat current{};
    if (io::inspect_link(path, &current, use) || !io::same_file(observed, current) ||
        observed.st_size != current.st_size || !io::same_time(io::modified_time(observed), io::modified_time(current)) ||
        !io::same_time(io::changed_time(observed), io::changed_time(current)))
        throw std::runtime_error("Plot changed during resume: " + filename);
}

// Linux children inherit the worker thread's nice level. Let GPU compression
// and submission preempt CPU generation when both are ready. The shared writer
// pool is warmed before lowering this worker, since restoring nice would need
// privileges. Windows child threads do not inherit this scheduling priority.
void yield_to_gpu_workers(char const* who)
{
#if defined(__linux__)
    // The calling thread can already have a nonzero nice value. Add the
    // delta to its actual priority before applying the Linux ceiling.
    constexpr int nice_delta = 10;
    errno = 0;
    int const cur = ::getpriority(PRIO_PROCESS, 0);
    if (cur == -1 && errno != 0) {  // -1 is also a legal nice value, hence errno
        std::fprintf(stderr,
            "%s warning: could not read scheduling priority (%s); leaving the "
            "CPU worker at normal priority.\n", who, std::strerror(errno));
        return;
    }
    int const target = std::min(19, cur + nice_delta);  // 19 = the nice ceiling
    errno = 0;
    if (::setpriority(PRIO_PROCESS, 0, target) != 0 && errno != 0) {
        std::fprintf(stderr,
            "%s warning: could not lower scheduling priority to nice %d (%s). "
            "The CPU worker will compete with the GPU workers for the host.\n",
            who, target, std::strerror(errno));
    }
#else
    (void)who;
#endif
}

} // namespace

bool skip_batch_output(BatchEntry const& entry, size_t index, BatchOptions const& opts, BatchResult& result,
    BatchProgress& live, std::chrono::steady_clock::time_point start, std::string const& prefix,
    int slot, char const* worker_prefix)
{
    if (!opts.skip_existing) return false;
    auto const path = output_filename(entry);
    io::Stat observed{};
    if (!plot_file_matches(path, entry, &observed)) return false;
    confirm_existing_plot(path, observed, entry.raw);
    if (opts.on_plot_ready) opts.on_plot_ready(entry);
    if (opts.verbose) std::fprintf(stderr, "%s skipping plot %zu: %s (already exists)\n",
        worker_prefix ? worker_prefix : prefix.c_str(), index, path.c_str());
    ++result.plots_skipped;
    auto const done = live_skip(live, slot);
    emit_progress_line(prefix, opts, live, done, std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count());
    return true;
}

BatchSlice::BatchSlice(PendingPlots rows, BatchOptions const& options, int device, int slot, BatchProgress& progress,
                       std::atomic<size_t>* cursor, std::chrono::steady_clock::time_point epoch)
    : entries(rows), opts(options), device_id(device), worker_id(slot), live(progress), shared_idx(cursor), t_start(epoch),
      log_prefix([&]() -> std::string {
          auto const& label = progress.workers[slot].label;
          if (!label.empty()) return "[batch:" + label + "]";
          if (is_cpu_device(device)) return "[batch:cpu]";
          return device < 0 ? "[batch]" : "[batch:gpu" + std::to_string(device) + "]";
      }()),
      progress_prefix(progress.workers.size() > 1 ? "[batch]" : log_prefix)
{}

void BatchSlice::stop_claiming() const
{
    if (shared_idx) shared_idx->store(entries.size(), std::memory_order_relaxed);
    live.rate_changed.notify_all();
}

bool BatchSlice::skip_existing(size_t i, BatchResult& result) const
{
    return skip_batch_output(entries[i], entries.indices[i], opts, result, live, t_start,
                             progress_prefix, worker_id, log_prefix.c_str());
}

// CPU and replay workers finish each member before claiming another.
// A replay GPU already owns its reservation through the batch worker plan.
BatchResult BatchSlice::run_synchronous(replay::Plan replaying, GpuDrainTrial& trial)
{
    BatchResult res;
    res.pipeline = replaying ? replaying.pipeline() : "cpu";

    // Pin before allocating tables or creating lanes so first-touch memory
    // and workers stay on the selected node. Restore the caller's mask on exit.
    ScopedThreadAffinity affinity_restore;
    auto const& worker = live.workers[worker_id].cpu_worker;
    if (!replaying && !worker.cpus.empty() && worker.cpus != current_thread_cpus()) {
        if (!pin_thread_to_cpus(worker.cpus)) {
            std::fprintf(stderr, "%s could not pin to NUMA node %d — keeping the assigned lane limit\n",
                         log_prefix.c_str(), worker.node);
        } else if (opts.verbose) {
            auto const got = current_thread_cpus();
            std::fprintf(stderr, "%s pinned to NUMA node %d (cpus %s)\n", log_prefix.c_str(), worker.node,
                         got.empty() ? "unreadable" : format_cpu_list(got).c_str());
        }
    }

    // Only lower priority when sharing the CPU with a GPU. A lone CPU
    // worker may be the caller's thread and cannot undo a nice increase.
    if (!replaying && live.cpu_gate->gpu_active()) {
        yield_to_gpu_workers(log_prefix.c_str());
    }

    res.work_start_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    std::size_t& local_idx = trial.begin_work();
    if (!trial.resumed) live_work_start(live, worker_id, res.work_start_seconds);
    while (true) {
        // Never claim a row until we can fund it. While parked, give up
        // waiting as soon as the rest of the team has drained the queue.
        auto const still_wanted = [&]() -> bool {
            if (cancel_requested()) return false;
            return (shared_idx ? shared_idx->load(std::memory_order_relaxed) : local_idx) < entries.size();
        };
        if (!still_wanted()) break;

        // Park before acquiring RAM so active workers can still use it.
        if (!replaying && live.cpu_rate_gov &&
            !live.cpu_rate_gov->wait_active(worker_id, still_wanted)) {
            break;  // the batch is over, or cancelled — this worker retires
        }

        std::string why;
        if (shared_idx && tail_guard_should_retire(live, worker_id, *shared_idx, entries.size(), t_start, &why)) {
            if (opts.verbose) std::fprintf(stderr, "%s %s\n", log_prefix.c_str(), why.c_str());
            break;
        }
        auto const [lanes, bytes] = replaying
            ? std::pair<unsigned, uint64_t>{std::clamp(available_cpu_threads(), 1u, 16u), 0}
            : live.cpu_gate->acquire(worker, log_prefix.c_str(), opts.quiet, still_wanted,
                                     shared_idx ? &live.workers[worker_id].available : nullptr);
        CpuMemoryLease lease(live.cpu_gate.get(), worker, {lanes, bytes});
        if (!lanes || !still_wanted()) break;
        if (!replaying && shared_idx && !resume_cpu_claim(live, worker_id, *shared_idx, entries.size(), t_start, &why)) {
            if (opts.verbose) std::fprintf(stderr, "%s %s\n", log_prefix.c_str(), why.c_str());
            break;
        }

        std::size_t const i = shared_idx
            ? shared_idx->fetch_add(1, std::memory_order_relaxed)
            : local_idx++;
        if (i >= entries.size()) break;
        auto const index = entries.indices[i];
        live_claim(live, worker_id, t_start, opts, progress_prefix);
        try {
            if (skip_existing(i, res)) continue;
            PlotStageTimes sample;
            auto* stages = opts.measure_stages ? &sample : nullptr;
            WorkerTimeline::CpuGrant grant{lanes, bytes};
            std::uint64_t const plot_bytes = replaying
                ? replay::plot(output_filename(entries[i]), entries[i], opts, replaying, lanes, stages)
                : run_one_plot_cpu(entries[i], opts, lanes, bytes, stages, &grant.used);
            double const completion_offset = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            std::size_t const done_now = record_plot_completion(
                res, plot_bytes, completion_offset, live, worker_id, entries[i], opts, stages);
            if (!replaying) {
                if (res.plots_written == 1) res.cpu_grant = grant;
                else if (res.cpu_grant != grant) res.cpu_grant = {};
            }
            if (opts.verbose) {
                std::fprintf(stderr,
                    "%s plot %zu done: %s\n",
                    log_prefix.c_str(),
                    index, entries[i].out_name.c_str());
            }
            if (opts.progress) {
                emit_progress_line(
                    progress_prefix, opts, live, done_now,
                    std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start).count());
            }
        } catch (std::exception const& ex) {
            auto const lost = replaying && batch_device_lost(ex);
            if (cancel_requested() && !lost) {
                live_retire_in_flight(live.workers[worker_id]);
                break;
            }
            std::fprintf(stderr,
                "%s plot %zu FAILED: %s\n",
                log_prefix.c_str(), index, ex.what());
            ++res.plots_failed;
            live_fail(live, worker_id, progress_prefix, opts, t_start);
            if (lost) res.lost_gpu_devices.insert(device_id);
            if (!opts.continue_on_error) stop_claiming();
            if (lost || !opts.continue_on_error) break;
        }
        if (cancel_requested()) break;
    }
    res.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    return res;
}

BatchResult BatchSlice::run(std::exception_ptr& refusal)
{
    GpuDrainTrial trial;
    BatchResult result;
    try {
        result = run_once(trial);
    } catch (std::exception const& error) {
        if (trial.work_started || is_cpu_device(device_id) || !batch_device_lost(error)) throw;
        // No row has been claimed. Exclude this GPU before admitting
        // another worker, including a standby that did not fit earlier.
        result.lost_gpu_devices.insert(device_id);
        std::fprintf(stderr, "%s device lost during setup: %s\n", log_prefix.c_str(), error.what());
        return result;
    }
    while (trial.next_layout && !cancel_requested() && result.lost_gpu_devices.empty() &&
           (!result.plots_failed || opts.continue_on_error)) {
        auto const next = shared_idx ? shared_idx->load(std::memory_order_relaxed) : trial.local_index;
        if (next >= entries.size()) break;
        BatchResult rest;
        try {
            trial.readmit([&] { rest = run_once(trial); }, [](std::exception const& error) {
                return cancel_requested() || batch_device_lost(error);
            });
        } catch (std::exception const& error) {
            if (trial.work_started) throw;
            if (batch_device_lost(error)) result.lost_gpu_devices.insert(device_id);
            if (!cancel_requested()) {
                // Both writers have drained. Keep the published prefix and
                // leave the unclaimed rows to peers or a smaller team.
                refusal = std::make_exception_ptr(BatchGpuUnavailable(error.what()));
                std::fprintf(stderr, "%s cannot restart this worker: %s\n", log_prefix.c_str(), error.what());
            }
            break;
        }
        result.plots_written += rest.plots_written;
        result.plots_skipped += rest.plots_skipped;
        result.plots_failed += rest.plots_failed;
        result.bytes_written += rest.bytes_written;
        result.total_wall_seconds = rest.total_wall_seconds;
        if (!rest.completion_seconds.empty() && result.pipeline != rest.pipeline) result.pipeline.clear();
        result.completion_seconds.insert(result.completion_seconds.end(), rest.completion_seconds.begin(), rest.completion_seconds.end());
        result.stages.insert(result.stages.end(), rest.stages.begin(), rest.stages.end());
        result.lost_gpu_devices.merge(rest.lost_gpu_devices);
        result.gpu_admission_failed |= rest.gpu_admission_failed;
    }
    return result;
}

std::vector<std::string> worker_labels(std::vector<int> const& device_ids)
{
    // device_label() alone is ambiguous the moment a device repeats — and with
    // N CPU workers it does, so a 4-worker bench would print four lines all
    // called "cpu" and a log would interleave four "[batch:cpu]" prefixes with
    // no way to tell which worker stalled. Suffix repeats with #ordinal; leave
    // unique devices exactly as they were, so single-CPU logs do not churn.
    std::vector<std::string> labels;
    labels.reserve(device_ids.size());
    for (std::size_t i = 0; i < device_ids.size(); ++i) {
        std::string base = device_label(device_ids[i]);
        std::size_t const total = static_cast<std::size_t>(
            std::count(device_ids.begin(), device_ids.end(), device_ids[i]));
        if (total > 1) {
            std::size_t const ordinal = static_cast<std::size_t>(
                std::count(device_ids.begin(), device_ids.begin() + static_cast<long>(i),
                           device_ids[i]));
            base += "#" + std::to_string(ordinal);
        }
        labels.push_back(std::move(base));
    }
    return labels;
}

std::vector<int> usable_batch_devices(BatchOptions const& opts, std::vector<int> const& device_ids,
                                      std::function<std::pair<size_t, size_t>(int, StreamingTier)> const& budget,
                                      std::vector<std::string>* dropped, std::set<int>* lost)
{
    std::vector<int> keep;
    keep.reserve(device_ids.size());
    for (int id : device_ids) {
        if (id < 0) { keep.push_back(id); continue; }  // CPU nodes + default GPU
        std::string err;
        bool terminal = false;
        auto check = [&] {
            try {
                auto const tier = requested_streaming_tier(opts, id).value_or(StreamingTier::Tiny);
                auto const [free, peak] = budget(id, tier);
                if (!vram_fits(free, peak, vram_safety_margin()))
                    err = "tier needs " + std::to_string(vram_peak_with_margin(peak, vram_safety_margin())) +
                          " bytes including margin, only " + std::to_string(free) + " bytes available";
            } catch (std::exception const& e) {
                // The asynchronous error log belongs to the probing thread.
                terminal = batch_device_lost(e);
                err = *e.what() ? e.what() : "GPU probe failed";
            } catch (...) {
                err = "unknown exception";
            }
        };
        std::thread probe;
        try { probe = std::thread(check); }
        catch (std::system_error const& error) {
            if (error.code() != std::errc::resource_unavailable_try_again) throw;
            err = "Cannot start the GPU check. Free some threads or raise the process limit and retry.";
        }
        if (probe.joinable()) probe.join();
        if (err.empty()) { keep.push_back(id); continue; }
        if (terminal && lost) lost->insert(id);
        if (dropped) {
            // First line only — the selftest failure is a paragraph of advice.
            auto const nl = err.find('\n');
            dropped->push_back(device_label(id) + ": " +
                               (nl == std::string::npos ? err : err.substr(0, nl)));
        }
    }
    return keep;
}

bool batch_gpu_unavailable(std::exception const& error)
{
    return dynamic_cast<BatchGpuUnavailable const*>(&error) || batch_device_lost(error);
}

std::vector<int> resolve_batch_devices(BatchOptions const& opts, int k, int strength,
    std::string* gate_note, std::vector<std::string>* rejected, bool probe_single_gpu)
{
    GpuHostReservations gpus;
    cpu::BatchTeam cpus;
    std::optional<BatchOptions> bound;
    if (!opts.pci_device_tiers.empty()) {
        bound = opts;
        bind_batch_pci_devices(*bound, list_gpu_devices());
    }
    std::set<int> lost;
    BatchGpuSelection selection{lost};
    return admit_batch_devices(bound ? *bound : opts, k, strength, gate_note, rejected,
                                 gpus, cpus, SIZE_MAX, selection, probe_single_gpu);
}

std::size_t batch_worker_count(BatchOptions const& opts, int k, int strength)
{
    auto const device_ids = resolve_batch_devices(opts, k, strength);
    auto const strategy   = resolve_batch_strategy(opts);
    if (strategy == BatchStrategy::ShardPlot && device_ids.size() > 1) {
        return 1;  // devices form one team; one plot in flight
    }
    if (strategy == BatchStrategy::PipelinePlot) return 1;
    if (device_ids.size() <= 1) return 1;
    return device_ids.size();
}

static BatchResult run_batch_queue(std::vector<BatchEntry> const& entries, BatchOptions const& opts);

BatchResult run_batch(std::vector<BatchEntry> const& entries,
                      BatchOptions const& opts)
{
    if (entries.empty()) return BatchResult{};
    if (opts.has_max_host_ram && opts.cpu_selected() && plot_runtime_options().sycl_cpu_test)
        throw std::invalid_argument("--sycl-cpu-test allocates SYCL device buffers in host RAM. "
            "Use the native CPU plotter to enforce --max-host-ram.");
    if (group_grow::DashboardTerminal::available(opts.tui)) {
        auto screen = opts.dashboard ? opts.dashboard : std::make_shared<group_grow::DashboardTerminal>(false,
                group_grow::DashboardTerminal::PoolPicker::Dashboard, group_grow::resolve_dashboard_appearance(opts.appearance), opts.tui);
        auto& terminal = *screen;
        auto run_opts=opts; run_opts.dashboard = screen; run_opts.tui=group_grow::DashboardStart::off; run_opts.progress=true;
        if (!terminal.can_display()) return run_batch(entries,run_opts);
        std::mutex mutex;
        group_grow::DashboardFrame frame; frame.title="local plotting";
        frame.sharing = group_grow::DashboardFrame::Sharing::local;
        frame.summary="Waiting for first publication";
        frame.add(group_grow::DashboardFrame::overview,std::to_string(entries.size())+" plots requested");
        frame.add(group_grow::DashboardFrame::workers,"Local workers","Initializing");
        run_opts.display_progress = [&](group_grow::DashboardFrame next) {
            std::lock_guard lock(mutex); frame=std::move(next); return terminal.active();
        };
        if (opts.on_plot_ready && !opts.dashboard) run_opts.on_plot_ready = [&](BatchEntry const& entry) {
            terminal.output([&] { opts.on_plot_ready(entry); });
        };
        struct DashboardRenderer {
            std::atomic<bool> stop{false};
            std::thread worker;
            ~DashboardRenderer() {
                stop.store(true);
                if (worker.joinable()) worker.join();
            }
        } renderer;
        auto draw = [&] {
            auto const started = std::chrono::steady_clock::now();
            auto next=std::chrono::steady_clock::now();
            while (!renderer.stop.load()) {
                bool keys=terminal.foreground_keys(); auto now=std::chrono::steady_clock::now();
                if (terminal.active() && (keys || now>=next)) {
                    group_grow::DashboardFrame current;
                    { std::lock_guard lock(mutex); current=frame; }
                    current.elapsed_seconds = std::chrono::duration_cast<std::chrono::seconds>(now - started).count();
                    terminal.draw(current); next=now+std::chrono::seconds(1);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            terminal.suspend();
        };
        try { renderer.worker = std::thread(draw); }
        catch (std::system_error const& error) {
            if (error.code() != std::errc::resource_unavailable_try_again) throw;
            terminal.disable();
            run_opts.display_progress = {};
            if (!opts.quiet)
                std::fprintf(stderr, "[batch] Cannot start the dashboard thread. Continuing with text progress.\n");
        }
        return run_batch(entries,run_opts);
    }

    if (!opts.display_progress) return run_batch_queue(entries, opts);
    // A display failure must not retire an already published plot twice.
    // Use the same fallback on the initial frame, resume and worker threads.
    std::atomic<bool> failed{false};
    auto monitored = opts;
    monitored.display_progress = [&](group_grow::DashboardFrame frame) {
        if (failed.load()) return false;
        try { return opts.display_progress(std::move(frame)); }
        catch (std::exception const& error) {
            if (!failed.exchange(true))
                std::fprintf(stderr, "[batch] Cannot update the dashboard. Continuing with text progress: %s\n", error.what());
            return false;
        }
    };
    return run_batch_queue(entries, monitored);
}

static BatchResult run_batch_shape(PendingPlots entries, BatchOptions const& opts,
    std::chrono::steady_clock::time_point t_start, size_t total, BatchResult const& prior,
    BatchGpuSelection& selection, BatchRetry& retry);

static BatchResult run_batch_queue(std::vector<BatchEntry> const& entries, BatchOptions const& opts)
{
    // Batches (including benchmark passes) report the completed prefix on
    // interruption. No rows have reached output admission at this point.
    try { check_unique_batch_outputs(entries); }
    catch (PlotInterrupted const&) { return {}; }
    for (auto const& entry : entries) {
        if (cancel_requested()) return {};
        validate_batch_entry(entry);
        if (entry.grouped)
            throw std::invalid_argument("grouped manifests require the group construction runner");
        group_grow::require_unmanaged_group_output(io::native_path(output_filename(entry)), &entry);
    }

    auto const t_start = std::chrono::steady_clock::now();
    BatchResult result;
    // A resume may finish during the audit, before any worker starts.
    auto finish = [&] {
        if (result.workers.size() == 1) {
            result.work_start_seconds = result.workers.front().work_start_seconds;
            result.pipeline = result.workers.front().pipeline;
            result.cpu_grant = result.workers.front().cpu_grant;
        }
        result.total_wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return std::move(result);
    };
    std::vector<size_t> indices;
    indices.reserve(entries.size());
    auto report_failure = [&](size_t i, std::exception const& error, BatchProgress* audit = nullptr) {
        std::fprintf(stderr, "[batch] plot %zu FAILED (%s): %s\n", i, entries[i].out_name.c_str(), error.what());
        if (audit) live_fail(*audit, 0, "[batch]", opts, t_start);
        else if (opts.progress) {
            BatchProgress progress(1, entries.size(), result);
            live_fail(progress, 0, "[batch]", opts, t_start);
        }
        ++result.plots_failed;
    };
    {
        // Discover every name before syncing their directories. Checking a
        // name first seen after a shared barrier requires a new barrier.
        std::vector<std::pair<size_t, io::Stat>> existing;
        std::exception_ptr discovery_error;
        size_t unreadable = 0;
        BatchProgress audit(1, entries.size(), result);
        for (size_t i = 0; i < entries.size() && !cancel_requested(); ++i) {
            io::Stat observed{};
            bool matches;
            try { matches = opts.skip_existing && plot_file_matches(output_filename(entries[i]), entries[i], &observed); }
            catch (PlotInterrupted const&) { return finish(); }
            catch (std::exception const& error) {
                if (!opts.continue_on_error) {
                    // Confirm the already discovered prefix at its usual
                    // directory barrier before reporting this row.
                    unreadable = i;
                    discovery_error = std::current_exception();
                    break;
                }
                report_failure(i, error, &audit);
                continue;
            }
            if (matches)
                existing.emplace_back(i, observed);
            else {
                // A public-name reservation for a possible read-only skip
                // cannot authorize a write beside an opaque legacy workspace.
                auto const target = io::native_path(output_filename(entries[i]));
                if (!group_grow::publication::traditional_sibling(target, ".partial"))
                    (void)group_grow::publication::work_directory(target);
                indices.push_back(i);
            }
        }
        SyncedDirectories directories;
        group_grow::publication::ManifestIndexes indexes;
        for (auto const& [i, observed] : existing) {
            if (cancel_requested()) break;
            auto const& entry = entries[i];
            auto const path = output_filename(entry);
            try {
                confirm_existing_plot(path, observed, entry.raw, &directories, &indexes);
                if (opts.on_plot_ready) opts.on_plot_ready(entry);
            } catch (PlotInterrupted const&) {
                return finish();
            } catch (std::exception const& error) {
                report_failure(i, error, &audit);
                if (!opts.continue_on_error) return finish();
                continue;
            }
            if (opts.verbose) std::fprintf(stderr, "[batch] skipping plot %zu: %s (already exists)\n", i, path.c_str());
            ++result.plots_skipped;
            auto const done = live_skip(audit, 0);
            emit_progress_line("[batch]", opts, audit, done, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        }
        if (discovery_error) {
            try { std::rethrow_exception(discovery_error); }
            catch (std::exception const& error) { report_failure(unreadable, error, &audit); }
            return finish();
        }
    }
    if (indices.empty() || cancel_requested()) return finish();

    // Linux threads inherit their creator's nice value. Start the shared
    // writer pool here before a lower-priority CPU worker can create it.
    warm_writer_pool();

    std::optional<BatchOptions> bound;
    if (!opts.pci_device_tiers.empty()) {
        bound = opts;
        bind_batch_pci_devices(*bound, list_gpu_devices());
    }
    preflight_disk_space({entries, indices}, opts);
    std::map<int, std::vector<size_t>> worker_slots;
    std::span<size_t const> pending(indices);
    BatchGpuSelection selection{result.lost_gpu_devices};
    BatchRetry retry;
    while (!pending.empty() && !cancel_requested()) {
        // A retry is the unclaimed suffix of the shape just checked.
        size_t count = retry.count;
        if (!count) {
            auto const& first = entries[pending.front()];
            for (auto i : pending) {
                if (cancel_requested()) return finish();
                auto const& entry = entries[i];
                if (entry.k != first.k || entry.strength != first.strength) break;
                try {
                    check_plot_destination(output_filename(entry), entry);
                } catch (std::exception const& e) {
                    // Finish the valid prefix first. Report the occupied row when
                    // it reaches the front, in the same order as a writer failure.
                    if (!count) report_failure(i, e);
                    break;
                }
                ++count;
            }
            if (!count) {
                if (!opts.continue_on_error) break;
                pending = pending.subspan(1);
                continue;
            }
        }
        if (cancel_requested()) return finish();
        // Changing shape requires new buffer pools and fresh host/device admission.
        // Drain this run and its writers before claiming the next manifest entry.
        BatchResult part;
        try {
            part = run_batch_shape({entries, pending.first(count)}, bound ? *bound : opts, t_start, entries.size(),
                                   result, selection, retry);
            count -= retry.count;
        } catch (BatchAdmissionError const& e) {
            if (cancel_requested()) break;
            if (!opts.continue_on_error) throw;
            if (dynamic_cast<BatchGpuUnavailable const*>(&e)) result.gpu_admission_failed = true;
            for (auto i : pending.first(count)) {
                if (cancel_requested()) break;
                report_failure(i, e);
            }
            pending = pending.subspan(count);
            continue;
        }
        if (count == entries.size()) {
            part.lost_gpu_devices.merge(result.lost_gpu_devices);
            return part;
        }
        result.lost_gpu_devices.merge(part.lost_gpu_devices);
        result.gpu_admission_failed |= part.gpu_admission_failed;
        result.plots_written += part.plots_written;
        result.plots_skipped += part.plots_skipped;
        result.plots_failed += part.plots_failed;
        result.bytes_written += part.bytes_written;
        result.completion_seconds.insert(result.completion_seconds.end(), part.completion_seconds.begin(), part.completion_seconds.end());
        // CPU workers can share a NUMA node. Match their ordinals within the
        // device so sequential shape changes do not inflate the worker count.
        std::map<int, size_t> next_slot;
        for (auto& worker : part.workers) {
            auto& slots = worker_slots[worker.device_id];
            auto const ordinal = next_slot[worker.device_id]++;
            if (ordinal == slots.size()) {
                slots.push_back(result.workers.size());
                result.workers.push_back(std::move(worker));
            } else {
                auto& timeline = result.workers[slots[ordinal]];
                if (timeline.completion_seconds.empty()) timeline = std::move(worker);
                else if (!worker.completion_seconds.empty()) {
                    if (timeline.pipeline != worker.pipeline) timeline.pipeline.clear();
                    if (timeline.team_devices != worker.team_devices || timeline.team_strategy != worker.team_strategy) {
                        timeline.team_devices.clear();
                        timeline.team_strategy.clear();
                    }
                    if (timeline.cpu_grant != worker.cpu_grant) timeline.cpu_grant = {};
                    timeline.completion_seconds.insert(timeline.completion_seconds.end(),
                        worker.completion_seconds.begin(), worker.completion_seconds.end());
                    timeline.stages.insert(timeline.stages.end(), worker.stages.begin(), worker.stages.end());
                }
            }
        }
        if (part.plots_failed && !opts.continue_on_error) break;
        pending = pending.subspan(count);
    }
    return finish();
}

static BatchResult run_batch_shape(PendingPlots entries, BatchOptions const& requested,
    std::chrono::steady_clock::time_point t_start, size_t total, BatchResult const& prior,
    BatchGpuSelection& selection, BatchRetry& retry)
{
    auto opts = requested;
    auto const attempt = std::exchange(retry, {});
    if (attempt.cpu_only) {
        opts.device_ids.clear();
        opts.devices_specified = true;
        opts.use_all_devices = false;
    }
    int const pool_k = entries[0].k, pool_strength = entries[0].strength;

    // Resolve the target device list (see resolve_batch_devices):
    //   use_all_devices  → enumerate at runtime, one worker per GPU
    //   device_ids       → use these explicit ids
    //   (neither)        → empty list → single-device default selector
    //   cpu_workers      → orthogonal: append that many kCpuDeviceId
    //                      entries so the CPU runs as N more workers.
    //                      Mixes with the above (--cpu alone → CPU only;
    //                      --cpu --devices all → all GPUs + CPU; etc.).
    //                      The count is capped at what host RAM holds.
    std::string gate_note;
    std::vector<std::string> rejected;
    GpuHostReservations gpus;
    cpu::BatchTeam cpus;
    // A single-worker retry changes concurrency, not the number of
    // files retained by a RAM-disk benchmark with --keep.
    size_t admission_count = entries.size();
    if (attempt.single_worker) {
        if (opts.benchmark_output.ram_per_file) opts.benchmark_output.writer_limit = 1;
        else admission_count = 1;
    }
    std::vector<int> device_ids =
        admit_batch_devices(opts, pool_k, pool_strength, &gate_note, &rejected, gpus, cpus,
                            admission_count, selection);
    if (device_ids.empty() && !prior.lost_gpu_devices.empty() && !opts.cpu_selected())
        throw BatchGpuUnavailable("No selected GPU remains after a device failure. Check devices -v and resume with a working device.");
    for (auto const& reason : rejected)
        std::fprintf(stderr, "[batch] device dropped — %s\n", reason.c_str());
    std::string resolved_reason;
    BatchStrategy const resolved_strategy = resolve_batch_strategy(opts, &resolved_reason);
    if (!gate_note.empty() && !opts.quiet) {
        // Once per distinct message. bench drives two passes (warmup + measured)
        // through run_batch back to back, and the CPU auto/gate line is identical
        // across them — no reason to print it twice. (run_batch is a sequential
        // top-level entry point, so this un-synchronised static is safe.)
        static std::string last_cpu_note;
        if (gate_note != last_cpu_note) {
            last_cpu_note = gate_note;
            std::fprintf(stderr, "[batch] cpu: %s\n", gate_note.c_str());
        }
    }

    // The gate can take the count to zero. If the CPU was asked for and none
    // fit AND no GPU was selected, say so — the fast path below would otherwise
    // read the empty list as "no device selected", fall back to an unrequested GPU.
    //
    // This used to exclude `auto`, on the reasoning that auto resolving to zero
    // was not a failure but the tool declining to add CPU workers nobody had
    // asked for. That reasoning died with the opt-in: auto is now only reached
    // once something HAS asked for the CPU, so `--devices cpu` on a host too
    // tight to fit one is a request that cannot be honoured, not a default
    // quietly declining. Ask the SELECTION, not the count.
    //
    // A run that also named GPUs still falls through to them with the gate note
    // — device_ids is non-empty, so the throw does not fire.
    std::size_t const cpu_workers_placed = static_cast<std::size_t>(
        std::count_if(device_ids.begin(), device_ids.end(),
                      [](int id) { return is_cpu_device(id); }));
    if (opts.cpu_selected() && cpu_workers_placed == 0 && device_ids.empty()) {
        throw BatchAdmissionError("run_batch: no selected CPU or GPU worker is available. " + gate_note);
    }

    if (opts.use_all_devices && device_ids.empty())
        throw BatchGpuUnavailable("no GPU with plotting support and a usable memory reading for --devices gpu/all. Check the devices -v report");

    if (!opts.quiet || opts.display_progress) {
        std::string producers;
        std::set<int> seen;
        for (auto id : device_ids) {
            if (!seen.insert(id).second) continue;
            if (!producers.empty()) producers += ", ";
            producers += is_cpu_device(id) ? device_label(id) : gpu_display_label(id);
        }
        if (producers.empty()) producers = "default GPU";
        producers = group_grow::DashboardTerminal::label(producers);
        if (!opts.quiet) {
            auto print = [&] { std::fprintf(stderr, "[batch] Selected producers: %s\n", producers.c_str()); };
            if (opts.dashboard) opts.dashboard->while_hidden(print);
            else print();
        }
        if (requested.display_progress) {
            using Frame = group_grow::DashboardFrame;
            opts.display_progress = [display=requested.display_progress, producers](Frame frame) {
                frame.add(Frame::overview, "Selected producers", producers);
                frame.add(Frame::resources, "Selected producers", producers);
                return display(std::move(frame));
            };
            Frame frame; frame.title = "local plotting"; frame.sharing = Frame::Sharing::local;
            frame.summary = "Preparing to generate";
            // Show previously completed shapes until the first new claim.
            auto const retired = prior.plots_written + prior.plots_skipped + prior.plots_failed;
            auto summary = std::to_string(prior.plots_written) + " newly written   " + std::to_string(prior.plots_skipped) + " existing";
            if (prior.plots_failed) summary += "   " + std::to_string(prior.plots_failed) + " failed";
            frame.add(Frame::overview, std::to_string(retired) + " / " + std::to_string(total) + " queue entries finished", summary);
            frame.add(Frame::overview, "Estimated remaining  Pending");
            opts.display_progress(std::move(frame));
        }
    }
    if (opts.verbose) {
        char const* name = "work-queue";
        switch (resolved_strategy) {
            case BatchStrategy::Auto:         name = "auto(?)"; break;
            case BatchStrategy::WorkQueue:    name = "work-queue"; break;
            case BatchStrategy::PipelinePlot: name = "pipeline-plot"; break;
            case BatchStrategy::ShardPlot:    name = "shard-plot"; break;
        }
        std::fprintf(stderr, "[strategy] picked %s — %s\n",
                     name, resolved_reason.c_str());
    }

    // Single-plot-multi-GPU dispatch (shard-plot strategy). Each plot
    // runs across all selected devices as a "team" instead of
    // distributing plots between independent workers. Niche on
    // PCIe-only — see README. N=1 falls through to single-GPU path.
    if (resolved_strategy == BatchStrategy::ShardPlot && device_ids.size() > 1) {
        size_t claimed = 0;
        BatchResult r = run_batch_sharded(entries, opts, device_ids, t_start, total, prior, claimed);
        retry = batch_retry(opts, r, claimed, entries.size(), cancel_requested());
        r.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        r.record_single_worker(device_ids.front(), "shard-plot", device_ids);
        return r;
    }

    if (resolved_strategy == BatchStrategy::PipelinePlot) {
        BatchResult r = run_batch_pipeline_plot(entries, opts, device_ids, t_start, total, prior);
        r.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        return r;
    }

    std::atomic<std::size_t> next_idx{0};
    if (device_ids.size() <= 1) {
        int const dev = device_ids.empty() ? kDefaultGpuId : device_ids[0];
        BatchProgress live(1, total, prior, entries.size());
        live.cpu_gate = bind_cpu_workers(opts, pool_k, pool_strength, gpus, cpus, device_ids, live.workers);
        // Track untouched rows across replay and drain layout changes even
        // when there is no CPU to take over after GPU loss.
        auto* cursor = is_cpu_device(dev) ? nullptr : &next_idx;
        std::exception_ptr refusal;
        BatchResult r;
        try {
            r = run_single_batch_worker(dev, prior, [&] {
                return BatchSlice(entries, opts, dev, 0, live, cursor, t_start).run(refusal);
            });
        }
        catch (std::exception const& e) {
            // CPU workers may have been trimmed to fund this GPU. Until a
            // row is claimed they can be re-admitted with its budget released.
            if (is_cpu_device(dev) || live.workers[0].work_start.load()) throw;
            if (!opts.cpu_selected()) throw BatchGpuUnavailable(e.what());
            std::fprintf(stderr, "[batch] device dropped — %s: %s\n", device_label(dev).c_str(), e.what());
            retry = {entries.size(), true};
            return {};
        }
        if (cursor) retry = batch_retry(opts, r, next_idx.load(), entries.size(), cancel_requested(),
                                         std::span(&refusal, 1));
        r.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        if (r.lost_gpu_devices.empty() || live.workers[0].work_start.load()) r.record_single_worker(dev);
        return r;
    }

    // Multi-device: workers race to pull plots from a single shared
    // queue (atomic counter into `entries`) so a fast GPU keeps pulling
    // work while a slow CPU only handles what it can finish in the same
    // wall. Each worker still constructs its own GpuBufferPool /
    // producer-consumer channel / writer thread on its target device —
    // zero cross-worker shared state beyond `next_idx`, stderr, and
    // the filesystem.
    size_t const N = device_ids.size();
    auto const labels = worker_labels(device_ids);
    if (opts.verbose) {
        std::string devs;
        for (size_t i = 0; i < N; ++i) {
            if (i) devs += ", ";
            devs += labels[i];
        }
        std::fprintf(stderr,
            "[batch] multi-device: %zu plots across %zu workers "
            "(work-queue: pulled by speed, not split evenly) — devices: %s\n",
            entries.size(), N, devs.c_str());
    }

    // Shared progress state for --progress on multi-device runs. The emitted
    // "N/M done" line is aggregate across workers — not the per-worker slice it'd
    // otherwise reflect — and the ETA reads each worker's OWN rate and in-flight
    // count out of here, because a work-queue's last plots are held by specific
    // workers and no batch-wide mean can price that drain.
    BatchProgress live(N, total, prior, entries.size());
    for (size_t i = 0; i < N; ++i) live.workers[i].label = labels[i];

    live.cpu_gate = bind_cpu_workers(opts, pool_k, pool_strength, gpus, cpus, device_ids, live.workers);
    seed_worker_rates(live.workers, live.worker_prior_s, pool_k, pool_strength, opts.cpu_workers == kCpuWorkersAuto);
    // Reserve each GPU's selected tier before dividing spare RAM. Equal total
    // shares can starve one tier while its lighter peer has unused headroom.
    auto const shares = gpus.shares(device_ids, gpus.budget(opts, N, entries.size(), cpus.bytes));
    for (size_t i = 0; i < N; ++i) {
        auto it = shares.find(device_ids[i]);
        if (it != shares.end()) live.workers[i].gpu_host_share = it->second;
        auto const temp = gpus.temp_limits.find(device_ids[i]);
        if (temp != gpus.temp_limits.end()) live.workers[i].gpu_temp_share = temp->second;
    }
    live.gpu_temp_workers = std::max<size_t>(1, std::count_if(device_ids.begin(), device_ids.end(),
        [&](int id) { return gpus.temp_limits.contains(id); }));

    // Adaptive CPU throttle: only when opted in, and only on a mixed GPU+CPU team
    // — it reads GPU rate to gate CPU workers, so it needs both present. The spawn
    // count comes from the batch plan. The governor decides how many
    // of those workers actually run.
    if (pos2gpu::plot_runtime_options().adaptive_cpu && live.cpu_gate && live.cpu_gate->gpu_active()) {
        std::vector<std::size_t> gpu_slots;
        std::vector<int>         cpu_ordinal(N, -1);
        int cpu_seen = 0;
        for (std::size_t i = 0; i < N; ++i) {
            if (is_cpu_device(device_ids[i])) cpu_ordinal[i] = cpu_seen++;
            else                              gpu_slots.push_back(i);
        }
        if (!gpu_slots.empty() && cpu_seen > 0) {
            live.cpu_rate_gov = std::make_unique<CpuRateGovernor>(
                live.workers, std::move(gpu_slots), std::move(cpu_ordinal));
        }
    }

    std::vector<BatchResult>         per_worker(N);
    std::vector<std::exception_ptr>  per_worker_exc(N);
    std::vector<std::exception_ptr>  admission_refusals(N);
    // Admit the first row only after the whole team exists. If creating a
    // thread throws, the startup lock releases before the workers join.
    std::mutex startup_mutex;
    bool team_ready = false;
    std::vector<JoiningThread> workers;
    workers.reserve(N);
    std::unique_lock startup_lock(startup_mutex);
    auto work = [&](size_t i) {
        {
            std::lock_guard lock(startup_mutex);
            if (!team_ready) return;
        }
        try {
            BatchSlice slice(entries, opts, device_ids[i], static_cast<int>(i), live, &next_idx, t_start);
            per_worker[i] = slice.run(admission_refusals[i]);
        } catch (std::exception const& e) {
            // Memory, scratch availability or device initialization may
            // change after preflight. Setup owns no rows to retry.
            if (!is_cpu_device(device_ids[i]) && live.workers[i].work_start.load() == 0) {
                admission_refusals[i] = std::make_exception_ptr(BatchGpuUnavailable(e.what()));
                std::fprintf(stderr, "[batch] device dropped — %s: %s\n", labels[i].c_str(), e.what());
            } else {
                per_worker_exc[i] = std::current_exception();
                request_cancel();
            }
        } catch (...) {
            per_worker_exc[i] = std::current_exception();
            // Tell peer workers to drain after their current plot
            // and stop pulling new ones. Without this, an ENOSPC
            // on one disk (or any other worker-side failure) keeps
            // peers plotting until the manifest is exhausted, only
            // to surface the failure at join time. Cooperative
            // cancel saves the wasted work + the partial cleanup.
            request_cancel();
        }
        // The writer has joined. Cancellation or a stopped writer can leave
        // queued rows for resume while other workers are still draining.
        live.workers[i].in_flight.store(0, std::memory_order_relaxed);
        if (is_cpu_device(device_ids[i])) live.cpu_gate->retire(live.workers[i].cpu_worker);
        else if (live.cpu_gate) live.cpu_gate->retire_gpu();
        if (live.cpu_rate_gov) live.cpu_rate_gov->retire(i);
        else live.workers[i].available.store(false, std::memory_order_relaxed);
        live.rate_changed.notify_all();
    };
    try {
        for (size_t i = 0; i < N; ++i) workers.emplace_back(work, i);
    } catch (std::system_error const& error) {
        if (error.code() != std::errc::resource_unavailable_try_again) throw;
        if (!opts.cpu_selected() || attempt.single_worker)
            throw BatchAdmissionError("Cannot start the selected plotting workers. Free some threads or raise the process limit and retry.");
        // The startup barrier still holds every worker. Join them without
        // claiming any row, then admit one CPU worker on the caller thread.
        retry = {.count = entries.size(), .cpu_only = true, .single_worker = true};
        if (!opts.quiet)
            std::fprintf(stderr, "[batch] Thread limit reached. Continuing with one CPU worker.\n");
        return {};
    }
    team_ready = true;
    startup_lock.unlock();
    for (auto& t : workers) t.join();

    // Propagate the first worker exception after every worker has
    // joined — prevents a fast failure from leaving peer workers still
    // running and printing to a half-torn-down pipeline.
    for (auto& ep : per_worker_exc) {
        if (ep) std::rethrow_exception(ep);
    }
    if (!opts.cpu_selected() && !next_idx.load() &&
        std::all_of(admission_refusals.begin(), admission_refusals.end(), [](auto const& ep) { return bool(ep); })) {
        std::rethrow_exception(admission_refusals.front());
    }

    BatchResult agg;
    agg.workers.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        BatchResult const& r = per_worker[i];
        agg.lost_gpu_devices.insert(r.lost_gpu_devices.begin(), r.lost_gpu_devices.end());
        if ((admission_refusals[i] || !r.lost_gpu_devices.empty()) && !live.workers[i].work_start.load()) continue;
        agg.plots_written += r.plots_written;
        agg.plots_skipped += r.plots_skipped;
        agg.plots_failed  += r.plots_failed;
        agg.bytes_written += r.bytes_written;
        agg.completion_seconds.insert(
            agg.completion_seconds.end(),
            r.completion_seconds.begin(), r.completion_seconds.end());

        // Keep each worker's timeline intact alongside the merged one. Who
        // finished what is not recoverable once the lists are merged, and a
        // work-queue gives no worker a predictable share — so any per-worker
        // question (its own steady-state, its warmup, whether it idled while a
        // peer drained the queue) can only be answered from here.
        WorkerTimeline w;
        w.device_id          = device_ids[i];
        w.work_start_seconds = r.work_start_seconds;
        w.completion_seconds = r.completion_seconds;  // already ascending
        w.stages             = r.stages;
        w.pipeline           = r.pipeline;
        w.cpu_grant          = r.cpu_grant;
        agg.workers.push_back(std::move(w));
    }
    retry = batch_retry(opts, agg, next_idx.load(), entries.size(), cancel_requested(),
                        admission_refusals, cpu_workers_placed);
    if (retry.cpu_only && retry.count == entries.size()) return {};
    std::sort(agg.completion_seconds.begin(), agg.completion_seconds.end());
    agg.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    return agg;
}

} // namespace pos2gpu
