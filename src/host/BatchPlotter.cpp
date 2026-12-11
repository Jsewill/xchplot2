// BatchPlotter.cu — implementation of staggered multi-plot pipeline.

#include "host/PlotRuntimeOptions.hpp"
#include "host/BatchPlotter.hpp"
#include "host/BatchGpuSelection.hpp"
#include "host/Cancel.hpp"
#include "host/GroupDashboard.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupPublication.hpp"
#include "host/WindowsFile.hpp"
#include "host/CpuPlotter.hpp"
#include "host/CpuPlotMemory.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/VramBudget.hpp"
#include "host/GpuPipeline.hpp"
#include "host/GpuDrainTrial.hpp"
#include "host/HostCgroup.hpp"
#include "host/HostPinnedPool.hpp"
#include "host/PlotParameters.hpp"
#include "host/PoolSizing.hpp"
#include "host/HostRamPolicy.hpp"  // plan_host_ram_spill — the spill budget policy
#include "host/MultiGpuPlotPipeline.hpp"        // --shard-plot path (Phase 2.2+)
#include "host/MultiGpuPipelineParallel.hpp"   // --pipeline-plot path (Phase 2.1d)
#include "host/MultiGpuShardBufferPool.hpp"  // batch-amortised buffer reuse
#include "host/PlotFileWriterParallel.hpp"
#include "host/TempFile.hpp"  // resolve_dir / dir_is_ram_backed — spill temp-dir guard
#include "gpu/SyclDeviceList.hpp"
#include "gpu/DeviceIds.hpp"  // kCpuDeviceId for the --cpu device-list mixin
#include "host/NumaTopology.hpp"  // CPU-node enumeration + per-worker pinning
#include "gpu/SyclBackend.hpp"  // sycl_backend::queue, set_current_device_id
#include "host/JoiningThread.hpp"

#ifdef __linux__
#include <sys/resource.h>  // setpriority / PRIO_PROCESS — see nice_current_thread
#include <cerrno>
#include <cstring>         // std::strerror
#elif defined(__APPLE__)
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
#include <psapi.h>
#include <io.h>
#else
#include <unistd.h>  // isatty — in-place progress line only on a TTY
#endif

namespace pos2gpu {

namespace {

namespace io = group_grow::file_io;
std::string output_filename(BatchEntry const& entry)
{
    return io::path_text(io::native_path(entry.out_dir) / io::native_path(entry.out_name));
}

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

struct WorkItem {
    BatchEntry        entry;
    GpuPipelineResult result;
    double generate_seconds = 0;
    size_t            index = 0;
};

// Workers claim positions in the pending queue. Log and callback identities
// always refer to the original manifest, including on a partial resume.
struct PendingPlots {
    std::span<BatchEntry const> manifest;
    std::span<size_t const> indices;
    BatchEntry const& operator[](size_t i) const { return manifest[indices[i]]; }
    size_t size() const { return indices.size(); }
};

class BatchAdmissionError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class BatchGpuUnavailable : public BatchAdmissionError {
public:
    using BatchAdmissionError::BatchAdmissionError;
};

bool batch_device_lost(std::exception const& error)
{
    std::string_view message(error.what());
    if (message.starts_with("GPU output reported an asynchronous backend error: "))
        return is_gpu_device_loss(message) || !async_device_loss().empty();
    return (dynamic_cast<sycl::exception const*>(&error) || dynamic_cast<InsufficientVramError const*>(&error)) &&
        is_gpu_device_loss(message);
}

// Rough per-plot upper-bound estimate for the disk preflight. The actual
// compressed plot file is smaller (FSE over proof-fragment stubs); this
// uncompressed ceiling is deliberately pessimistic so we only WARN when
// the disk is genuinely too small, not for boundary cases.
//
// Formula: 2^k fragments × (proof_fragment_bits) / 8, where
// proof_fragment_bits ≈ k + (k - MINUS_STUB_BITS) + overhead, ≈ 2k bytes*bits.
uint64_t approx_plot_bytes_upper_bound(int k)
{
    if (k <= 0 || k > 32) return 0;
    uint64_t const fragments = uint64_t(1) << k;
    uint64_t const bits_per  = uint64_t(2 * k);  // k stub + k-2 xbits, rounded up
    return (fragments * bits_per) / 8;
}

// Print a warning if the available free space on each unique output
// directory looks insufficient for the plots targeted there. Purely
// advisory — the atomic .partial write handles actual ENOSPC cleanly.
void preflight_disk_space(PendingPlots entries,
                          BatchOptions const& opts)
{
    struct Estimate { size_t count = 0; uint64_t bytes = 0, largest = 0; };
    std::map<std::string, Estimate> per_dir;
    for (auto index : entries.indices) {
        auto const& e = entries.manifest[index];
        uint64_t const est = approx_plot_bytes_upper_bound(e.k);
        auto& slot = per_dir[e.out_dir.empty() ? std::string(".") : e.out_dir];
        ++slot.count;
        slot.bytes += est;
        slot.largest = std::max(slot.largest, est);
    }

    constexpr double GB = 1.0 / (1024.0 * 1024.0 * 1024.0);
    for (auto const& [dir, tally] : per_dir) {
        std::error_code ec;
        auto const directory = private_storage_path(io::native_path(dir), true);
        std::filesystem::create_directories(directory, ec);  // space() needs it to exist
        auto const info = std::filesystem::space(directory, ec);
        if (ec) {
            if (opts.verbose) {
                std::fprintf(stderr,
                    "[batch] preflight: cannot stat free space on %s (%s) — "
                    "skipping check\n", dir.c_str(), ec.message().c_str());
            }
            continue;
        }
        size_t const count = opts.temporary_output_writers ? std::min(tally.count, opts.temporary_output_writers) : tally.count;
        uint64_t const bytes = count < tally.count && tally.largest <= tally.bytes / count ? tally.largest * count : tally.bytes;
        double const need_gb = bytes * GB;
        double const free_gb = info.available * GB;
        if (info.available < bytes) {
            std::fprintf(stderr,
                "[batch] WARNING: %s has %.1f GB free but %zu plot(s) may need "
                "up to ~%.1f GB (uncompressed upper bound). The batch will "
                "still run; .partial writes are atomic so mid-plot ENOSPC is "
                "recoverable, but consider freeing space or reducing count.\n",
                dir.c_str(), free_gb, count, need_gb);
        } else if (opts.verbose) {
            std::fprintf(stderr,
                "[batch] preflight: %s has %.1f GB free, %zu plot(s) need "
                "up to ~%.1f GB\n",
                dir.c_str(), free_gb, count, need_gb);
        }
    }
}

constexpr double kTibBytes = 1024.0 * 1024.0 * 1024.0 * 1024.0;

// Live, lock-free progress for the ETA. A work-queue's remaining plots are held
// by SPECIFIC workers running at their OWN rates, so no batch-wide mean can
// price the drain — the estimator needs each worker's rate and its own in-flight
// count. See estimate_eta_seconds() in BenchStats.hpp for the model.
//
// Every strategy publishes here, single-worker ones into a one-slot table, so
// emit_progress_line has exactly one shape to reason about.
// This process's resident set. Pairs with the free-memory probe — see
// CpuMemoryGate, which needs the SUM of the two.
std::uint64_t self_rss_bytes()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (!::GetProcessMemoryInfo(::GetCurrentProcess(), &counters, sizeof(counters))) return 0;
    return static_cast<std::uint64_t>(counters.WorkingSetSize);
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        return 0;
    return info.resident_size;
#elif defined(__linux__)
    std::FILE* fp = std::fopen("/proc/self/statm", "re");
    if (!fp) return 0;
    unsigned long long total_pages = 0;
    unsigned long long rss_pages   = 0;
    int const got = std::fscanf(fp, "%llu %llu", &total_pages, &rss_pages);
    std::fclose(fp);
    if (got != 2) return 0;
    long const page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) return 0;
    return static_cast<std::uint64_t>(rss_pages) *
           static_cast<std::uint64_t>(page);
#else
    return 0;  // gate degrades to the start-of-batch answer — see budget_now()
#endif
}

std::optional<std::uint64_t> host_free_bytes_now()
{
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (!device_memory_probe(kCpuDeviceId, free_b, total_b)) return {};
    return static_cast<std::uint64_t>(free_b);
}

// ---------------------------------------------------------------------------
// Admission control for CPU workers.
//
// The start-of-batch gate answers "how many workers can this host fund?" exactly
// once, before any of them exist. That is the right question at t=0 and the wrong
// one an hour in: a batch runs for hours, and the box it runs on is usually
// somebody's actual computer. If a compile, a browser, or a second plotter takes
// 40 GB while we are running, the count decided at t=0 is now a lie — and the OOM
// killer is what notices, taking the GPU workers' in-flight plots down with the
// CPU's.
//
// So ask again at every plot boundary. That is the one place it can be asked
// after the CPU generator and writer have released the preceding member’s buffers.
//
// What does NOT work is to simply probe MemAvailable and compare:
//
//   * The herd. N workers finishing at the same moment all probe, all see the
//     same free memory, and all conclude there is room for one more — because
//     none of them has allocated yet. A probe can see an allocation; it cannot
//     see a decision.
//
//   * The self-measurement. Our workers’ table allocations can account for most of what
//     MemAvailable is missing, so a controller that re-reads it mid-run reads its
//     own footprint as external pressure and shrinks the pool it just created.
//
// Both vanish once the two quantities are measured separately:
//
//   OUR usage      a reservation counter, incremented on ADMISSION. Exact, and it
//                  counts decisions rather than allocations, so no herd can form.
//
//   EXTERNAL usage (MemAvailable + our own RSS) is invariant under our own
//                  allocations: touching a page drops MemAvailable and raises
//                  VmRSS by the same amount, so the sum does not move. The drop in
//                  that SUM since batch start is therefore what the REST of the
//                  box has taken — blind to what we are doing, which is exactly
//                  what a controller of our own size needs it to be.
//
// (The GPU workers' host memory is handled by the same invariance: their pinned
// pools raise our RSS and lower MemAvailable together, so they never look like
// external pressure — and their share was already subtracted from the budget.)
class CpuMemoryGate {
public:
    enum class Verdict { Admitted, Denied };

    CpuMemoryGate(std::uint64_t per_worker, std::uint64_t physical_at_start, std::uint64_t ceiling,
                  std::optional<std::uint64_t> available)
        : per_worker_(per_worker)
        , physical_at_start_(physical_at_start)
        , ceiling_(ceiling)
        // Both halves probed at the same instant, or their sum means nothing.
    {
        auto const rss = self_rss_bytes();
        if (available && rss) baseline_sum_ = *available + rss;
    }

    // Waits until this worker's next plot can be funded.
    //
    // `still_wanted` is what keeps a waiter from outliving the work: a worker
    // blocked in here cannot see the queue drain or a cancel arrive, so on a
    // GPU+CPU rig the GPUs would finish the batch and then hang forever joining a
    // CPU worker that is still waiting for memory to make a plot nobody needs.
    //
    // Two ways to be woken, and they are not the same:
    //
    //   a peer finishing   — notifies, and is GUARANTEED to free per_worker bytes.
    //   the box relenting  — sends no notification at all. So poll for it, on a
    //                        1 s tick. This is the case the whole gate exists for,
    //                        and an earlier version of this function got it badly
    //                        wrong: it treated "no peer of ours holds memory" as
    //                        "nothing can ever free memory" and killed the batch
    //                        on the spot. The rest of the box is not ours to
    //                        account for — it takes memory without asking and
    //                        gives it back without telling us.
    //
    // Give up only after the box has been too small for a plot CONTINUOUSLY for
    // the grace period (five minutes) with nobody of ours
    // holding anything — that is a box that has genuinely shrunk, not a compile
    // that will end.
    Verdict acquire(char const* who, bool quiet,
                    std::function<bool()> const& still_wanted)
    {
        using clock = std::chrono::steady_clock;
        std::unique_lock<std::mutex> lk(m_);
        bool                          announced = false;
        std::optional<clock::time_point> starved_since;

        for (;;) {
            std::int64_t const budget = budget_now_locked();
            if (static_cast<std::int64_t>(committed_ + per_worker_) <= budget) {
                committed_ += per_worker_;
                ++holders_;
                if (announced && !quiet) {
                    std::fprintf(stderr, "%s resumed — memory came back\n", who);
                }
                return Verdict::Admitted;
            }

            // Nothing left to plot (or we are being cancelled)? Then stop waiting
            // for the memory to plot it with.
            if (still_wanted && !still_wanted()) return Verdict::Denied;

            if (!announced && !quiet) {
                announced = true;
                std::int64_t const spare =
                    budget - static_cast<std::int64_t>(committed_);
                std::fprintf(stderr,
                    "%s waiting for memory: its next plot needs %.1f GiB, the host "
                    "has %.1f GiB to spare",
                    who, gib(per_worker_),
                    spare > 0 ? gib(static_cast<std::uint64_t>(spare)) : 0.0);
                if (holders_ > 0) {
                    std::fprintf(stderr,
                        " (%d peer%s plotting — each one finishing frees %.1f GiB)\n",
                        holders_, holders_ == 1 ? "" : "s", gib(per_worker_));
                } else {
                    std::fprintf(stderr,
                        " and no peer of ours is holding any. Waiting up to %lld s "
                        "for the rest of the box to give it back.\n",
                        static_cast<long long>(grace_.count()));
                }
            }

            auto const now = clock::now();
            if (holders_ == 0) {
                if (!starved_since) {
                    starved_since = now;
                } else if (now - *starved_since > grace_) {
                    return Verdict::Denied;   // the box really has shrunk
                }
            } else {
                starved_since.reset();  // a peer is running; it WILL free memory
            }

            cv_.wait_for(lk, std::chrono::seconds(1));
        }
    }

    void release()
    {
        {
            std::lock_guard<std::mutex> lk(m_);
            committed_ = committed_ > per_worker_ ? committed_ - per_worker_ : 0;
            if (holders_ > 0) --holders_;
        }
        cv_.notify_all();  // a waiter can now re-ask
    }

    std::uint64_t per_worker() const { return per_worker_; }

    // Only meaningful for the error message on a Denied verdict.
    double budget_gib_now()
    {
        std::lock_guard<std::mutex> lk(m_);
        std::int64_t const b = budget_now_locked();
        return b > 0 ? gib(static_cast<std::uint64_t>(b)) : 0.0;
    }

private:
    static double gib(std::uint64_t b)
    {
        return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
    }

    std::int64_t budget_now_locked() const
    {
        auto const free_now = host_free_bytes_now();
        std::uint64_t const rss_now  = self_rss_bytes();
        if (!baseline_sum_ || !free_now || rss_now == 0) {
            // No probe (not Linux, or /proc unreadable). Fall back to the answer
            // the start-of-batch gate already gave — never to "unlimited".
            return static_cast<std::int64_t>(std::min(ceiling_, physical_at_start_));
        }
        if (!*free_now) return 0;
        // External allocations consume physical headroom before they touch an
        // explicit process ceiling, including a one-worker "min" allowance.
        return static_cast<std::int64_t>(cpu::live_worker_budget(physical_at_start_, ceiling_, *baseline_sum_, *free_now + rss_now));
    }

    // How long the box may stay too small for a single plot, with nobody of ours
    // holding memory, before we accept that it is not going to relent.
    static std::chrono::seconds grace_seconds()
    {
        return std::chrono::seconds(300);
    }

    std::uint64_t const        per_worker_;
    std::uint64_t const        physical_at_start_;
    std::uint64_t const        ceiling_;
    std::optional<std::uint64_t> baseline_sum_;
    std::chrono::seconds const grace_ = grace_seconds();
    std::uint64_t              committed_ = 0;  // bytes promised to admitted workers
    int                        holders_   = 0;  // CPU workers currently plotting
    mutable std::mutex         m_;
    std::condition_variable    cv_;
};

// Releases on every path out of the loop body — including the throw.
class CpuMemoryLease {
public:
    CpuMemoryLease() = default;
    explicit CpuMemoryLease(CpuMemoryGate* g) : gate_(g) {}
    CpuMemoryLease(CpuMemoryLease&& o) noexcept : gate_(o.gate_) { o.gate_ = nullptr; }
    CpuMemoryLease& operator=(CpuMemoryLease&& o) noexcept
    {
        if (this != &o) { reset(); gate_ = o.gate_; o.gate_ = nullptr; }
        return *this;
    }
    CpuMemoryLease(CpuMemoryLease const&)            = delete;
    CpuMemoryLease& operator=(CpuMemoryLease const&) = delete;
    ~CpuMemoryLease() { reset(); }

    void reset()
    {
        if (gate_) { gate_->release(); gate_ = nullptr; }
    }

private:
    CpuMemoryGate* gate_ = nullptr;
};

// Cold estimates are per member of this batch. T1 traverses four keys,
// and T2/T3 each traverse 2^strength keys over 2^k rows.
inline double plot_work_scale(int k, int strength)
{
    return std::ldexp((4.0 + 2.0 * std::ldexp(1.0, strength)) / 12.0, k - 28);
}

inline double cpu_plot_seconds_prior(double scale)
{
    return 40.0 * scale;
}
inline constexpr double kGpuPlotSecondsPrior = 3.0;

// Defined below, next to cpu_worker_auto_count; CpuRateGovernor needs it here.
int cpu_target_for_gpu_rate(double s_gpu_seconds);

struct LiveWorker {
    std::atomic<bool> available{true};
    std::atomic<std::size_t> written{0};
    std::atomic<std::size_t> in_flight{0};  // pulled off the queue, not retired
    std::atomic<double>      busy_since{0.0};
    std::atomic<double>      work_start{0.0};
    std::atomic<double>      first_done{0.0};
    std::atomic<double>      last_done{0.0};
    std::optional<uint64_t>  gpu_host_share;
    uint64_t gpu_temp_share = UINT64_MAX;

    // What to call this worker in a log line — "gpu0", "cpu#1". Written by
    // run_batch before any worker thread exists, read-only thereafter (the
    // vector is sized once and never resized, so no reallocation can race a
    // reader). Empty on the single-worker fast path, which keeps its historical
    // device-derived prefix.
    std::string label;
};

// A worker's measured seconds-per-plot from its own completions, anchored on its
// first (cold) plot the way the ETA and the governor do — 0 until it has two, so
// a single cold plot cannot fake a rate. The tail guard falls back to the seeded
// prior while this is 0.
inline double worker_measured_s_per_plot(LiveWorker const& w)
{
    std::size_t const n = w.written.load(std::memory_order_relaxed);
    if (n < 2) return 0.0;
    double const first = w.first_done.load(std::memory_order_relaxed);
    double const last  = w.last_done.load(std::memory_order_relaxed);
    if (last <= first) return 0.0;
    return (last - first) / static_cast<double>(n - 1);
}

// Adaptive admission for CPU workers, complementing CpuMemoryGate.
//
// CpuMemoryGate answers "does the host have RAM for one more plot?" — a question
// about the box. This answers "does the GPU's measured speed justify one more CPU
// worker?" — a question about the peer. cpu_worker_auto_count picks 1 beside a GPU
// because at t=0 it cannot know the GPU's speed; here, a few plots in, we can.
//
// The pattern mirrors the memory gate: spawn the RAM-capped knee of CPU workers,
// then keep only cpu_target_for_gpu_rate(measured) of them ACTIVE. A surplus
// worker parks in wait_active() holding no RAM and (having never claimed a plot)
// no cores, ready to step in if the GPU turns out slow. Two deliberate choices
// keep the bimodal rate noise (the very thing that defeated the crossover sweep)
// from thrashing workers:
//
//   * MEASURE FIRST. Until the GPUs have a few WARM plots (rate anchored on each
//     one's first completion, cold plot excluded — as the ETA does), hold at the
//     floor of 1. A cold first plot must not fake a slow reading and over-spawn on
//     a fast card.
//   * MONOTONIC UP. The active count only ever rises — we raise it once we learn
//     the GPU is slow, and never kill an already-running worker on a later wobble.
//
// Bound to BatchProgress::workers (constructed first). No notification path: a
// parked worker re-checks on a 1 s tick, which is immaterial against ~seconds per
// plot and needs no producer to remember to wake it.
class CpuRateGovernor {
public:
    // gpu_slots / cpu_ordinal index into the same `workers` vector: gpu_slots are
    // the GPU workers whose rate we read; cpu_ordinal[i] is worker i's 0-based
    // rank among CPU workers, or -1 if it is not one.
    CpuRateGovernor(std::vector<LiveWorker> const& workers,
                    std::vector<std::size_t>       gpu_slots,
                    std::vector<int>               cpu_ordinal)
        : workers_(workers)
        , gpu_slots_(std::move(gpu_slots))
        , cpu_ordinal_(std::move(cpu_ordinal))
    {}

    // Blocks until worker `worker_id`'s CPU ordinal is within the active count the
    // GPU's rate currently allows. Returns false (→ the worker retires) when the
    // work is gone, so a parked worker can never outlive the batch and hang join.
    bool wait_active(int worker_id, std::function<bool()> const& still_wanted)
    {
        int const ord = (worker_id >= 0 &&
                         worker_id < static_cast<int>(cpu_ordinal_.size()))
                            ? cpu_ordinal_[static_cast<std::size_t>(worker_id)]
                            : -1;
        if (ord < 0) return true;  // not a CPU worker — nothing to govern

        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            if (still_wanted && !still_wanted()) return false;
            if (ord < target_locked()) return true;
            cv_.wait_for(lk, std::chrono::seconds(1));  // re-check as rate settles
        }
    }

private:
    // How many CPU workers the GPUs' current rate justifies. Only ever grows.
    int target_locked()
    {
        std::size_t gpu_done = 0;
        double      sum_s    = 0.0;
        int         rated    = 0;
        for (std::size_t slot : gpu_slots_) {
            LiveWorker const& w = workers_[slot];
            std::size_t const n = w.written.load(std::memory_order_relaxed);
            gpu_done += n;
            if (n >= 2) {
                double const first = w.first_done.load(std::memory_order_relaxed);
                double const last  = w.last_done.load(std::memory_order_relaxed);
                if (last > first) {
                    sum_s += (last - first) / static_cast<double>(n - 1);
                    ++rated;
                }
            }
        }
        // Still measuring: hold at whatever we have committed (the floor at start).
        if (gpu_done < kMeasurePlots || rated == 0) return committed_target_;

        int const want = cpu_target_for_gpu_rate(sum_s / rated);  // mean per-GPU
        if (want > committed_target_) committed_target_ = want;   // monotonic up
        return committed_target_;
    }

    // Warm GPU plots (across all GPUs) required before the rate is trusted. The
    // first is cold and excluded from the rate, so this leaves ~kMeasurePlots-1
    // warm intervals to average — enough to shrug off a single slow plot.
    static constexpr std::size_t kMeasurePlots = 6;

    std::vector<LiveWorker> const& workers_;
    std::vector<std::size_t> const gpu_slots_;
    std::vector<int> const         cpu_ordinal_;
    std::mutex                     m_;
    std::condition_variable        cv_;
    int                            committed_target_ = 1;  // opt-in floor
};

struct BatchProgress {
    std::vector<LiveWorker>    workers;
    // Retired = written + skipped + failed. It doubles as the ticket counter for the
    // display: each emitting thread prints the value its own fetch_add returned,
    // so two threads can never race to the same total and print it twice. (That
    // is what summing the per-worker counters at print time would allow.)
    //
    // It does NOT by itself stop the line ticking backwards — minting ordered
    // tickets says nothing about the order threads then reach the terminal in.
    // painted_ticket below is what enforces that.
    std::atomic<std::size_t>   retired{0};
    std::atomic<std::size_t>   written{0};
    std::atomic<std::size_t>   skipped{0};
    std::atomic<std::uint64_t> bytes{0};
    std::size_t                total = 0;

    // Lines the multi-worker progress block last painted, so the next paint
    // knows how far back up to move. Per-batch rather than a file-scope static
    // because a bench run calls run_batch twice in one process (e2e, then
    // --compute-only) and the second pass must not try to scroll back over the
    // first's block. Zero = nothing painted yet, so don't move at all.
    //
    // mutable because emitting progress does not change the BATCH — every other
    // field here is read-only to the emitter, and widening its reference to
    // non-const to carry a cursor position would lose that guarantee.
    mutable std::atomic<int>   painted_lines{0};

    // Highest ticket already on screen. Tickets are unique and ordered, but the
    // fetch_add that mints them does NOT order the printing that follows: the
    // thread holding N can reach the terminal before the thread holding N-1.
    // The comment above once claimed the ticket alone stopped the line ticking
    // backwards; it stops two threads printing the SAME total, which is not the
    // same thing. Whoever loses that race must not paint — with one line it
    // showed a stale count, and with the multi-line block it skips the cursor-up
    // (its `painted_lines` was already consumed) and leaves a second, stale
    // block below the final one.
    mutable std::atomic<std::size_t> painted_ticket{0};

    // Is any worker in this batch a GPU?
    //
    // The CPU worker nices itself down so it stops starving the GPU workers,
    // and that is a one-way door for an unprivileged process — so it must fire
    // only when there is somebody to yield TO. `workers.size() > 1` used to be
    // exactly that test, on the reasoning that there was at most one CPU worker
    // and therefore any peer was a GPU. --cpu-workers makes that false: two CPU
    // workers and no GPU is now a legal batch, and nicing all of them equally
    // yields to nobody while permanently out-ranking them under the writer pool.
    size_t gpu_temp_workers = 1;
    bool gpu_peer_present = false;

    // Admission control for the CPU workers, re-asked at every plot boundary.
    // Null when the batch has no CPU worker. See CpuMemoryGate.
    std::unique_ptr<CpuMemoryGate> cpu_gate;

    // Adaptive CPU-worker throttle, keyed on the GPU's measured rate. Null unless
    // --adaptive-cpu is enabled for a mixed CPU/GPU batch.
    std::unique_ptr<CpuRateGovernor> cpu_rate_gov;

    // Per-worker seconds/plot prior for the tail guard, used until each worker has
    // measured its own rate. Seeded by device class in run_batch (CPU slow, GPU
    // fast); 0 in an unseeded slot, which makes the guard fall back to measured-
    // only for it. Sized with the worker count so the guard can index it freely.
    std::vector<double> worker_prior_s;
    std::mutex rate_mutex;
    std::condition_variable rate_changed;

    BatchProgress(std::size_t worker_count, std::size_t total_entries, BatchResult const& prior)
        : workers(worker_count), retired(prior.plots_written + prior.plots_skipped + prior.plots_failed),
          written(prior.plots_written), skipped(prior.plots_skipped), bytes(prior.bytes_written), total(total_entries),
          worker_prior_s(worker_count, 0.0) {}
};

// Estimate whether faster peers can clear the unclaimed members within one
// member time on this worker. Count peers with at least a 10% time advantage.
// When the estimate depends on unmeasured peers, a positive probe_seconds
// lets the caller wait for completions before making the decision.
bool tail_guard_estimate(BatchProgress const& live, int worker_id, std::size_t remaining,
                         double now, double& probe_seconds, std::string* why)
{
    if (remaining == 0) return false;  // queue already dry — the pull loop breaks
    if (worker_id < 0 ||
        static_cast<std::size_t>(worker_id) >= live.workers.size()) return false;
    if (live.worker_prior_s.size() != live.workers.size()) return false;
    std::size_t const self = static_cast<std::size_t>(worker_id);

    auto model = [&](std::size_t i, double measured) {
        auto const& w = live.workers[i];
        return pos2gpu::WorkerLive{measured > 0.0 ? measured : live.worker_prior_s[i],
            w.last_done.load(std::memory_order_relaxed), w.in_flight.load(std::memory_order_acquire),
            w.busy_since.load(std::memory_order_relaxed)};
    };
    auto const current = model(self, worker_measured_s_per_plot(live.workers[self]));
    double const t_self = current.s_per_plot;
    if (t_self <= 0.0) return false;  // no estimate for this worker — do not guard
    double const deadline = current.available_at(now) + t_self;

    std::size_t covered = 0, measured_covered = 0;
    bool awaiting_admission = false;
    double rate_faster = 0.0;  // plots/sec of workers meaningfully faster than self
    int    n_faster    = 0;
    std::string faster_label;  // the sole faster worker's label, when there is one
    for (std::size_t i = 0; i < live.workers.size(); ++i) {
        if (i == self || !live.workers[i].available.load(std::memory_order_relaxed)) continue;
        double const measured = worker_measured_s_per_plot(live.workers[i]);
        auto const peer = model(i, measured);
        if (peer.s_per_plot > 0.0 && peer.s_per_plot < 0.9 * t_self) {
            auto const plots = peer.queued_by(now, deadline, remaining);
            if (!plots) continue;
            covered += std::min(plots, remaining - covered);
            if (measured > 0.0) measured_covered += std::min(plots, remaining - measured_covered);
            rate_faster += 1.0 / peer.s_per_plot;
            if (!live.workers[i].work_start.load(std::memory_order_relaxed)) awaiting_admission = true;
            if (++n_faster == 1) faster_label = live.workers[i].label;
        }
    }
    if (covered < remaining) return false;

    // An optimistic peer estimate may park a worker before either has run.
    // Give peers time to establish a rate while the queue can still feed both.
    if (measured_covered < remaining && (awaiting_admission || remaining > size_t(n_faster)))
        probe_seconds = 2.0 * n_faster / rate_faster;

    if (why) {
        // Name the faster worker when there is one; agree the verb with the count.
        std::string who;
        char const* verb;
        if (n_faster == 1) {
            who  = faster_label.empty() ? "the faster worker" : faster_label;
            verb = "clears";
        } else {
            who  = "the " + std::to_string(n_faster) + " faster workers";
            verb = "clear";
        }
        char buf[224];
        std::snprintf(buf, sizeof(buf),
            "standing down — %s %s the remaining %zu plot%s faster than one more "
            "would here (~%.2f s)",
            who.c_str(), verb, remaining, remaining == 1 ? "" : "s", deadline - now);
        *why = buf;
    }
    return true;
}

bool tail_guard_should_retire(BatchProgress& live, int worker_id, std::atomic<std::size_t> const& next,
                              std::size_t total, std::chrono::steady_clock::time_point epoch, std::string* why)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (;;) {
        const auto claimed = std::min(total, next.load(std::memory_order_relaxed));
        double probe = 0;
        double const now = std::chrono::duration<double>(Clock::now() - epoch).count();
        if (!tail_guard_estimate(live, worker_id, total - claimed, now, probe, why)) return false;
        if (!probe || cancel_requested()) return true;
        // Wake for completions, and periodically for cancellation or a skipped
        // entry. If peers miss the predicted probe time, allow this worker to run.
        const double left = probe - std::chrono::duration<double>(Clock::now() - start).count();
        if (left <= 0) return false;
        std::unique_lock lock(live.rate_mutex);
        live.rate_changed.wait_for(lock, std::chrono::duration<double>(std::min(left, 0.1)));
    }
}

std::string format_duration_hms(double seconds)
{
    if (seconds < 0.0) seconds = 0.0;
    int const total_s = static_cast<int>(seconds);
    int const h = total_s / 3600;
    int const m = (total_s % 3600) / 60;
    int const s = total_s % 60;
    char buf[32];
    if (h > 0) {
        std::snprintf(buf, sizeof(buf), "%dh%02dm%02ds", h, m, s);
    } else if (m > 0) {
        std::snprintf(buf, sizeof(buf), "%dm%02ds", m, s);
    } else {
        std::snprintf(buf, sizeof(buf), "%ds", s);
    }
    return buf;
}

// Width of the per-worker share bar in the multi-worker progress block. Small
// on purpose: it shares an 80-column line with the label, count, and rate.
inline constexpr std::size_t kProgressBarCells = 10;

// done_now is the emitting thread's own `retired` ticket, not a re-read of the
// counter — see BatchProgress.
void emit_progress_line(std::string const& log_prefix,
                        BatchOptions const& opts,
                        BatchProgress const& live,
                        std::size_t done_now,
                        double elapsed_s)
{
    if (!opts.progress || done_now == 0 || elapsed_s <= 0.0) return;

    // Claim the screen for this ticket, or drop out. Only strictly-increasing
    // tickets paint, so a thread overtaken between its fetch_add and here says
    // nothing rather than repainting the past. The final ticket is the batch's
    // highest by construction, so it can never be the one dropped.
    {
        std::size_t seen = live.painted_ticket.load(std::memory_order_relaxed);
        do {
            if (done_now <= seen) return;
        } while (!live.painted_ticket.compare_exchange_weak(
                     seen, done_now, std::memory_order_relaxed));
    }

    std::size_t const total   = live.total;
    std::size_t const written = live.written.load(std::memory_order_relaxed);
    std::size_t const skipped = live.skipped.load(std::memory_order_relaxed);

    // Per-worker view for the ETA. Each worker's rate is taken from its OWN
    // completions, anchored on its first — exactly as the bench's steady-state
    // does — so its cold plot stops dragging the estimate from the second plot
    // onward. With a single completion there is nothing to measure between, so
    // fall back to that plot's full cold duration: runs long, for one plot.
    std::vector<pos2gpu::WorkerLive> model;
    model.reserve(live.workers.size());
    std::size_t in_flight_total = 0;
    for (auto const& w : live.workers) {
        std::size_t const n  = w.written.load(std::memory_order_relaxed);
        std::size_t const nf = w.in_flight.load(std::memory_order_acquire);
        in_flight_total += nf;

        pos2gpu::WorkerLive m;
        m.in_flight = nf;
        m.busy_since = w.busy_since.load(std::memory_order_relaxed);
        m.last_done = w.last_done.load(std::memory_order_relaxed);
        if (n >= 2) {
            double const first = w.first_done.load(std::memory_order_relaxed);
            m.s_per_plot = (m.last_done - first) / static_cast<double>(n - 1);
        } else if (n == 1) {
            m.s_per_plot =
                m.last_done - w.work_start.load(std::memory_order_relaxed);
        }
        model.push_back(m);
    }

    // Read the retired counter rather than recomputing written + skipped: a
    // FAILED entry is retired too — off the queue, never to be plotted — and
    // counting it as still-queued would have the ETA wait on it.
    std::size_t const retired = live.retired.load(std::memory_order_relaxed);
    std::size_t const unclaimed =
        total > retired + in_flight_total ? total - retired - in_flight_total : 0;

    double const avg =
        written > 0 ? elapsed_s / static_cast<double>(written) : 0.0;
    pos2gpu::EtaEstimate const eta =
        pos2gpu::estimate_eta_seconds(model, unclaimed, elapsed_s);
    double const rate_tib_s =
        static_cast<double>(live.bytes.load(std::memory_order_relaxed))
        / elapsed_s / kTibBytes;

    if (opts.display_progress) {
        using Frame = group_grow::DashboardFrame;
        Frame view; view.title=log_prefix+"   local plotting"; view.sharing = Frame::Sharing::local;
        double last_write = 0;
        for (auto const& w : model) last_write = std::max(last_write, w.last_done);
        view.summary=std::to_string(written)+" newly written   "+std::to_string(skipped)+" existing   "+
            (written ? group_grow::dashboard_number(last_write / written)+" s/new plot" : "Waiting for first new plot");
        view.add(Frame::overview,std::to_string(retired)+" / "+std::to_string(total)+" queue entries finished");
        view.add(Frame::overview,std::string(eta.lower_bound ? "Estimated remaining at least  " : "Estimated remaining  ")+format_duration_hms(eta.seconds));
        for (auto const& w : live.workers)
            view.add(Frame::workers,w.label.empty() ? log_prefix : w.label,
                std::to_string(w.written.load())+" written   "+std::to_string(w.in_flight.load())+" in flight");
        auto const rss = self_rss_bytes();
        view.add(Frame::resources,"Process memory",rss ? std::to_string(rss/(1u<<20))+" MiB resident" : "Resident memory unknown");
        view.add(Frame::resources,"Output rate",group_grow::dashboard_number(rate_tib_s*3600)+" TiB/hour since start");
        view.add(Frame::decisions,"Work queue",std::to_string(unclaimed)+" queued entries   "+std::to_string(in_flight_total)+" already assigned");
        view.add(Frame::farm, "Harvester lookups", "This plot or batch job does not monitor a harvester log.", Frame::Section::farm_status);
        if (opts.display_progress(std::move(view))) return;
    }

    // On a TTY, rewrite one line in place ("\r" + clear-to-EOL); keep
    // one-line-per-plot when redirected to a file/pipe or when verbose
    // logging would interleave and garble the in-place line.
#ifdef _WIN32
    static bool const stderr_tty = ::_isatty(::_fileno(stderr)) != 0;
#else
    static bool const stderr_tty = ::isatty(::fileno(stderr)) != 0;
#endif
    bool const in_place = stderr_tty && !opts.verbose && !group_grow::DashboardTerminal::plain_terminal();

    // Only surfaces on a resume (--skip-existing). Without it the line counts
    // skipped entries as done in "N/M" while excluding them from every rate
    // beside it, and there is nothing on screen to explain the gap.
    char skip_note[40] = {0};
    if (skipped > 0) {
        std::snprintf(skip_note, sizeof(skip_note), "%zu skipped, ", skipped);
    }

    // "batch ETA", not "fully plotted in": this is the time left to finish the
    // plots in THIS run, whereas `bench` closes with a "fully plotted in ~3d
    // 20h" line meaning the time to fill the destination disk. The same phrase
    // for both had a 95%-done progress line reading "fully plotted in ~35s".
    //
    // ">=" when a worker is holding a plot we have no rate for: the batch cannot
    // end before that plot does and we cannot say when that is, so the number is
    // a floor. Saying "~" there is how a slow CPU's first plot gets quietly
    // written out of the estimate.
    //
    // "%.3g", not "%.6f", for TiB/s: at k=18 the true rate is 5.6e-7 TiB/s, which
    // %.6f rounds to a printed "0.000000" while the TiB/hour field beside it
    // (already %.3g) shows three real digits — the same line contradicting itself.
    char head[512];
    std::snprintf(head, sizeof(head),
        "%s progress: plot %zu/%zu done "
        "(%.1f%%, %s%.2f s/plot avg, %.3g TiB/s, batch ETA %s%s)",
        log_prefix.c_str(),
        done_now, total,
        100.0 * double(done_now) / double(total),
        skip_note,
        avg, rate_tib_s,
        eta.lower_bound ? ">=" : "~",
        format_duration_hms(eta.seconds).c_str());

    // One worker, or nowhere to rewind to (a pipe, or verbose logging that would
    // land between the block and its next repaint): the historical single line.
    // The per-worker rates are not lost in that case — print_run_summary prints
    // them once the batch ends, which is what a redirected run is read for.
    if (!in_place || live.workers.size() < 2) {
        std::fprintf(stderr, "%s%s%s",
                     in_place ? "\r\033[K" : "", head,
                     (!in_place || done_now >= total) ? "\n" : "");
        if (in_place) std::fflush(stderr);
        return;
    }

    // Multi-worker on a TTY: the aggregate header, then a line per worker.
    //
    // The header keeps the aggregate prefix and the aggregate average, and the
    // per-worker numbers live on their own labelled lines — never side by side.
    // That is the whole point of the split: a real run printed "[batch:cpu] 6.88
    // s/plot avg" for a CPU actually running at 63.7 (see progress_prefix), and
    // a per-worker label next to a batch-wide number is how that reads.
    //
    // Rates come from `model` — the same ones the ETA is priced from, so the
    // block and the ETA beside it cannot disagree.
    //
    // The whole block goes out as ONE write. N workers means N+1 lines, and the
    // cursor-up that precedes them only lands correctly if nothing interleaves
    // between it and the repaint; separate fprintf calls per line would let a
    // peer's completion land mid-block and scroll the rest into the wrong rows.
    std::size_t max_written = 1;
    for (auto const& w : live.workers) {
        max_written = std::max(max_written, w.written.load(std::memory_order_relaxed));
    }

    int const lines = 1 + static_cast<int>(live.workers.size());
    // Leave the finished block on screen: zero means the next paint (a late
    // failure, say) starts a fresh one below rather than scribbling over it.
    int const prev = live.painted_lines.exchange(
        done_now >= total ? 0 : lines, std::memory_order_relaxed);

    std::string out;
    out.reserve(static_cast<std::size_t>(lines) * 96);
    if (prev > 0) out += "\033[" + std::to_string(prev) + "A";
    out += "\r\033[K";
    out += head;
    out += "\n";

    for (std::size_t i = 0; i < live.workers.size(); ++i) {
        auto const& w = live.workers[i];
        std::size_t const n = w.written.load(std::memory_order_relaxed);

        // Share of the batch so far, against the busiest worker. This is the
        // work-queue's split made visible: on a mixed rig the bars are supposed
        // to come out lopsided, because that is the queue paying each worker by
        // what it can actually do.
        char bar[kProgressBarCells + 1];
        std::size_t const filled = max_written > 0
            ? (n * kProgressBarCells + max_written / 2) / max_written : 0;
        for (std::size_t c = 0; c < kProgressBarCells; ++c) {
            bar[c] = c < filled ? '#' : '-';
        }
        bar[kProgressBarCells] = '\0';

        char rate[24];
        if (model[i].s_per_plot > 0.0) {
            std::snprintf(rate, sizeof(rate), "%7.2f s/plot", model[i].s_per_plot);
        } else {
            // No completion yet, so no rate. The ETA refuses to invent one for
            // this worker (EtaEstimate::lower_bound); neither does the display.
            // Six spaces + the dash to occupy the same seven columns "%7.2f"
            // would — it is three BYTES, so a width field here would pad it by
            // display width and break the column.
            std::snprintf(rate, sizeof(rate), "      — s/plot");
        }

        char line[256];
        std::snprintf(line, sizeof(line), "%s   %-6s %4zu plot%s  %s  %s",
                      log_prefix.c_str(),
                      w.label.empty() ? "?" : w.label.c_str(),
                      n, n == 1 ? " " : "s", rate, bar);
        out += "\r\033[K";
        out += line;
        out += "\n";
    }

    std::fwrite(out.data(), 1, out.size(), stderr);
    std::fflush(stderr);
}

// Linux children inherit the worker thread's nice level. Let GPU compression
// and submission preempt CPU generation when both are ready. The shared writer
// pool is warmed before lowering this worker, since restoring nice would need
// privileges. Windows child threads do not inherit this scheduling priority.
// How many nice levels to drop the CPU worker BELOW its peers. A delta, not an
// absolute — see nice_current_thread. 0 disables the whole mechanism.
int cpu_worker_nice_delta()
{
    return 10;  // ~9x less CFS weight than its peers under contention
}

void nice_current_thread(int nice_delta, char const* who)
{
    if (nice_delta <= 0) return;
#if defined(__linux__)
    // PRIO_PROCESS with who=0 acts on the CALLING THREAD on Linux — the kernel
    // resolves who==0 to `current`, which is the task, i.e. the thread — despite
    // the POSIX wording that says process.
    //
    // setpriority() takes an ABSOLUTE nice value, not a delta, so read where we
    // actually are and add. The process baseline is NOT reliably 0: this dev box
    // runs ananicy-cpp, which renices by rule, and every thread starts at nice
    // -4. Writing the delta straight through as an absolute would have dropped
    // the worker 14 levels instead of 10 — a ~28x CFS weight ratio against its
    // peers rather than the ~9x the default is tuned for. Same code, two very
    // different machines.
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
    (void)nice_delta;
    (void)who;
#endif
}

// Where this worker's per-plot cost starts. Device bind, pool construction and
// the tier probe sit before it and are per-batch setup, not per-plot cost.
void live_work_start(BatchProgress& live, int slot, double at_s)
{
    live.workers[static_cast<std::size_t>(slot)].work_start.store(
        at_s, std::memory_order_relaxed);
    live.rate_changed.notify_all();
}

// A worker pulled an entry off the queue. It now owes a retirement — a plot or a
// skip — and the ETA prices it as work in flight until then. Getting this wrong
// in either direction is what makes a drain ETA lie, so it is paired strictly
// with live_skip / record_plot_completion below.
void live_claim(BatchProgress& live, int slot, std::chrono::steady_clock::time_point epoch)
{
    auto& worker = live.workers[static_cast<std::size_t>(slot)];
    auto claimed = worker.in_flight.load(std::memory_order_relaxed);
    do {
        // Publish the new start with its first claim, even when the writer
        // retires the previous plot while this producer takes the next one.
        if (!claimed) worker.busy_since.store(std::chrono::duration<double>(
            std::chrono::steady_clock::now() - epoch).count(), std::memory_order_relaxed);
    } while (!worker.in_flight.compare_exchange_weak(claimed, claimed + 1,
        std::memory_order_release, std::memory_order_relaxed));
}

// Take one plot out of flight, SATURATING AT ZERO.
//
// Not defensive padding — it is load-bearing. run_batch_sharded and
// run_batch_pipeline_plot deliberately never live_claim(): each publishes as a
// single worker, and a one-train ETA prices an in-flight plot and a queued one
// identically, so tracking in-flight there buys nothing. That reasoning is
// sound. What it missed is that they still RETIRE — and an unmatched fetch_sub
// on an unsigned counter does not land on -1, it lands on 2^64-1.
//
// It did exactly that. in_flight wrapped to SIZE_MAX, `retired + in_flight`
// wrapped back to 0, so `unclaimed` pinned to the full batch size and never
// moved, and estimate_eta_seconds priced ~1.8e19 committed plots. --pipeline-plot
// printed "batch ETA ~14m08s" on a three-second run — and still said 14m08s at
// 100% done. Neither strategy runs on a single-GPU box, which is why it survived.
//
// Saturating here rather than forcing a claim on both paths keeps the invariant
// that matters (a retire never invents work) true for any future caller that
// legitimately does not model in-flight, instead of relying on every one of them
// to remember.
void live_retire_in_flight(LiveWorker& w)
{
    std::size_t cur = w.in_flight.load(std::memory_order_relaxed);
    while (cur > 0 &&
           !w.in_flight.compare_exchange_weak(cur, cur - 1,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed)) {
        // cur is reloaded by compare_exchange_weak on failure.
    }
}

// ...retired without plotting: the entry was already on disk. Costs no time, so
// it must leave in_flight (or the ETA prices a plot that will never run) but
// must not touch `written` (or it dilutes every rate beside it).
std::size_t live_skip(BatchProgress& live, int slot)
{
    live_retire_in_flight(live.workers[static_cast<std::size_t>(slot)]);
    live.skipped.fetch_add(1, std::memory_order_relaxed);
    return live.retired.fetch_add(1, std::memory_order_relaxed) + 1;
}

// ...retired by failing. It is off the queue and will never be plotted, so it
// must leave in_flight (or the ETA waits forever on a plot nobody is making) and
// must not land in `written` (or it credits the rate with a plot that produced
// nothing). Exactly one of live_skip / live_fail / record_plot_completion pairs
// with each live_claim — on the paths that claim at all; see
// live_retire_in_flight for the two that do not.
void live_fail(BatchProgress& live, int slot, std::string const& prefix, BatchOptions const& opts,
               std::chrono::steady_clock::time_point start)
{
    live_retire_in_flight(live.workers[static_cast<std::size_t>(slot)]);
    auto const done = live.retired.fetch_add(1, std::memory_order_relaxed) + 1;
    if (opts.progress) emit_progress_line(prefix, opts, live, done,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

// ...retired by producing a plot. Returns this thread's display ticket.
std::size_t record_plot_completion(BatchResult& res,
                                   std::uint64_t plot_bytes,
                                   double completion_offset_s,
                                   BatchProgress& live,
                                   int slot,
                                   BatchEntry const& entry,
                                   BatchOptions const& opts)
{
    res.bytes_written += plot_bytes;
    res.completion_seconds.push_back(completion_offset_s);

    LiveWorker& w = live.workers[static_cast<std::size_t>(slot)];
    std::size_t const n = w.written.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1) w.first_done.store(completion_offset_s, std::memory_order_relaxed);
    w.last_done.store(completion_offset_s, std::memory_order_relaxed);
    live.rate_changed.notify_all();
    live_retire_in_flight(w);

    live.bytes.fetch_add(plot_bytes, std::memory_order_relaxed);
    live.written.fetch_add(1, std::memory_order_relaxed);
    if (opts.on_plot_ready) opts.on_plot_ready(entry);
    return live.retired.fetch_add(1, std::memory_order_relaxed) + 1;
}

// Bounded SPSC queue + end-of-stream signal.
//
// Depth = num_pinned_slots - 1 (floored at 1) so the producer never
// overtakes the consumer by more than (N - 1) plots, where N is the run's
// slot count — kNumPinnedBuffers normally, 1 under a --max-host-ram budget
// (see resolve_drain_slots). The pinned slot the producer writes is
// slot (i % N); with depth (N-1) the consumer is guaranteed to have popped
// plot (i - N) before the producer overwrites its slot. At N = 1 the depth
// floor makes that guarantee vacuous, which is fine: the SlotGate below,
// not the depth, is what actually makes reuse safe.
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

// Consumption acknowledgment for the rotating pinned slots.
//
// The Channel's depth alone is NOT enough to make slot reuse safe: a
// depth of (num_pinned_slots - 1) only guarantees the consumer has
// POPPED plot (i - N) before the producer starts plot i — the consumer
// may still be reading that slot's fragments inside
// write_plot_file_parallel (FSE compression + disk write borrow the
// pinned memory via external_fragments_ptr). Whenever the file write
// is slower than one GPU pass (slow disk, NFS), the producer's D2H
// for plot i would land on top of the in-flight read and silently
// corrupt the written plot.
//
// The consumer therefore signals here after it has FINISHED with each
// item (write complete or failed — either way the slot is no longer
// read), and the producer waits until the previous occupant of its
// target slot has been signalled before running the GPU pipeline into
// that slot.
class SlotGate {
public:
    // Consumer: item fully processed; its pinned slot is reusable.
    void signal_consumed() {
        { std::lock_guard<std::mutex> lock(mu_); ++consumed_; }
        cv_.notify_all();
    }
    // Consumer failed: wake any waiting producer so it can observe the
    // failure instead of blocking forever on an ack that never comes.
    void abort() {
        { std::lock_guard<std::mutex> lock(mu_); aborted_ = true; }
        cv_.notify_all();
    }
    // Producer: block until at least `need` items have been consumed
    // (or the consumer aborted). Returns false on abort.
    bool wait_consumed(std::size_t need) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&]{ return consumed_ >= need || aborted_; });
        return !aborted_;
    }
private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::size_t             consumed_ = 0;
    bool                    aborted_  = false;
};

} // namespace

namespace {

// Per-worker pipeline. Extracted from run_batch so the multi-device
// fan-out can spawn N of these concurrently — one thread per device,
// each with its own pool / channel / consumer. The outer run_batch
// partitions by pool shape after the manifest disk-space preflight; this
// helper assumes both have already been done on `entries`.
//
// device_id sentinels (see src/gpu/DeviceIds.hpp):
//   kDefaultGpuId (-1) → keep the default SYCL gpu_selector_v
//                        (single-device default; zero-config users
//                        see unchanged behavior).
//   kCpuDeviceId  (-2) → CPU worker via sycl::cpu_selector_v
//                        (--cpu / --devices cpu; AdaptiveCpp OMP
//                        backend, much slower than GPU).
//   0..N-1            → explicit GPU index from get_devices(gpu).
// worker_id  < 0 → single-device path; currently unused beyond
//                  documenting intent but reserved for a future per-
//                  worker log prefix (see fprintf calls below — one
//                  line per call means ordering is already atomic
//                  per-line, so interleaving across workers is
//                  acceptable for v1 without prefix disambiguation).
// shared_idx (default null) lets multiple workers race for the next plot
// out of a single shared `entries` list. When set, every worker calls
// shared_idx->fetch_add(1) and exits when the result >= entries.size() —
// dynamic load balancing, so a fast GPU worker keeps pulling plots while
// a slow CPU worker handles only what it can finish in the same wall.
// When null (single-device path), the worker iterates 0..entries.size()-1
// in order — original behaviour.
namespace {

// Polls the driver's own free-VRAM counter for the life of a batch slice and
// records the largest sampled decrease in free memory, including allocations
// outside the s_malloc trace.
//
// This exists because the tier peak models are calibrated against that trace,
// and the trace cannot see a raw sycl::malloc_device by construction. A
// 3128 MiB T2/T3 candidate scratch therefore shipped completely invisible to
// every model in the ladder: the picker told a 7.6 GB Tesla P4 that minimal
// needed 3.67 GiB when it really needed 7.74, and the card OOM'd on every tier
// but tiny. No amount of care with s_malloc would have caught that. Watching
// the number the driver reports is the only check that cannot be fooled by an
// allocation someone forgot to account for.
//
// Most counters are adapter-wide. Other processes can inflate or hide the
// delta, and short-lived allocations between polls can be missed. Windows
// HIP reports a process counter. Only a requested assertion fails the run.
class VramWatchdog {
public:
    VramWatchdog(int ordinal, bool strict) : ordinal_(ordinal)
    {
        size_t f = 0;
        size_t t = 0;
        // physical_space=true: this measures a DELTA from an idle baseline,
        // and the allocatable clamp saturates at the top, so a clamped baseline
        // under-reports the peak by the physical-minus-allocatable gap (83 MiB
        // on an Arc B580). Under-reporting is the unsafe direction for a check
        // whose job is catching a tier that uses more than it declared.
        if (!device_memory_probe(ordinal_, f, t, /*physical_space=*/true)) {
            if (strict) {
                if (is_cpu_device(ordinal_))
                    throw InsufficientVramError("--check-vram on requires dedicated GPU memory. "
                        "The SYCL CPU worker uses host RAM.");
                throw InsufficientVramError("--check-vram on requires a measurable dedicated GPU memory counter. "
                    "Use --check-vram off for a throughput run on this device.");
            }
            return;
        }
        baseline_free_ = f;
        min_free_.store(f, std::memory_order_relaxed);
        started_ = true;
        th_ = std::thread([this] {
            while (!stop_.load(std::memory_order_relaxed)) {
                size_t f = 0;
                size_t t = 0;
                if (device_memory_probe(ordinal_, f, t,
                                        /*physical_space=*/true)) {
                    size_t cur = min_free_.load(std::memory_order_relaxed);
                    while (f < cur &&
                           !min_free_.compare_exchange_weak(
                               cur, f, std::memory_order_relaxed)) {
                        // cur is reloaded by compare_exchange_weak
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    ~VramWatchdog() { stop(); }

    VramWatchdog(VramWatchdog const&)            = delete;
    VramWatchdog& operator=(VramWatchdog const&) = delete;

    void stop()
    {
        if (!started_) return;
        stop_.store(true, std::memory_order_relaxed);
        if (th_.joinable()) th_.join();
        started_ = false;
    }

    bool     available() const { return baseline_free_ > 0; }
    uint64_t baseline()  const { return baseline_free_; }
    uint64_t peak() const
    {
        size_t const lo = min_free_.load(std::memory_order_relaxed);
        return (baseline_free_ > lo) ? (baseline_free_ - lo) : 0;
    }

private:
    int                 ordinal_;
    std::atomic<bool>   stop_{false};
    std::atomic<size_t> min_free_{0};
    size_t              baseline_free_ = 0;
    bool                started_       = false;
    std::thread         th_;
};

// Per-device and all-GPU choices override the command-wide tier. "auto" at
// any level restores automatic admission for that device.
std::optional<StreamingTier> requested_streaming_tier(BatchOptions const& opts, int id)
{
    auto const it = opts.per_device_tier.find(id);
    auto const& name = it != opts.per_device_tier.end() ? it->second :
                       !opts.all_gpus_tier.empty() ? opts.all_gpus_tier : opts.streaming_tier;
    if (name == "plain")   return StreamingTier::Plain;
    if (name == "compact") return StreamingTier::Compact;
    if (name == "minimal") return StreamingTier::Minimal;
    if (name == "tiny")    return StreamingTier::Tiny;
    if (name == "pinned")  return StreamingTier::Pinned;
    return {};
}

HostRamSpillInputs tier_host_inputs(int k, int strength, StreamingTier tier, size_t writer_window)
{
    HostRamSpillInputs inputs;
    inputs.host_required = streaming_tier_host_bytes(k, strength, tier);
    // Each pageable writer slot replaces one full-size pinned drain slot.
    // Only the one window shared by the producer is additional resident RAM.
    inputs.host_required += writer_window;
    inputs.cap_entries = match_phase_capacity(k, k < 28 ? 2 : k - 26);
    inputs.tier_tiny = tier == StreamingTier::Tiny || tier == StreamingTier::Pinned;
    inputs.tier_streams = tier != StreamingTier::Plain;
    inputs.tier_tiled_gather = tier == StreamingTier::Minimal || inputs.tier_tiny;
    auto const slots = plot_runtime_options().drain_slots;
    inputs.baseline_slots = GpuBufferPool::kNumPinnedBuffers;
    inputs.pinned_slots = slots ? slots : inputs.baseline_slots;
    inputs.forced_slots = slots != 0;
    return inputs;
}

StreamingTier batch_streaming_tier(int k, int strength, DeviceMemInfo const& memory, uint64_t worker_ram, bool allow_disk)
{
    if (!memory.shared_bytes) return automatic_streaming_tier(k, strength, memory.free_bytes);
    return first_fitting_streaming_tier([&](StreamingTier tier) {
        auto const host = tier_host_inputs(k, strength, tier, GpuWriterWindow::bytes_for(k, tier));
        auto const device = memory.device_budget(worker_ram, plan_host_ram_spill(host, allow_disk).resident);
        return vram_fits(device, streaming_tier_peak_bytes(k, tier, strength), vram_safety_margin());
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

// run_epoch (default null) is the steady_clock origin every worker in a
// multi-device run must share. Completion offsets from a per-worker origin
// cannot be compared across workers — a GPU slice takes its origin after pool
// construction and pinned-host allocation, seconds behind a CPU slice's — so
// merging them yields a timeline that never happened. Null → take a local
// origin (single-worker paths, where nothing is compared across workers).
BatchResult run_batch_slice_once(PendingPlots entries, BatchOptions const& opts, int device_id, int worker_id,
                                 BatchProgress& live, std::atomic<std::size_t>* shared_idx,
                                 std::chrono::steady_clock::time_point const* run_epoch, GpuDrainTrial& trial)
{
    using Clock = std::chrono::steady_clock;
    auto const setup_start = Clock::now();
    auto pending = [&] {
        size_t const next = shared_idx ? shared_idx->load(std::memory_order_relaxed) : trial.local_index;
        return entries.size() - std::min(entries.size(), next);
    };
    // Per-worker log prefix. Multi-GPU runs interleave stderr from N
    // workers, so prefix every line with which device it came from to
    // keep the log readable. Single-default-device path keeps the
    // historical "[batch]" prefix unchanged for zero log-diff churn
    // on the common case.
    //
    // run_batch fills in a label per worker (see worker_labels) because the
    // device id alone stopped being unique once N CPU workers could share one:
    // four of them all printing "[batch:cpu]" is a log you cannot read. Fall
    // back to the device-derived form when there is no label — that is the
    // single-worker fast path, where the id IS unique.
    std::string const log_prefix = [&]() -> std::string {
        auto const& lbl = live.workers[static_cast<std::size_t>(worker_id)].label;
        if (!lbl.empty()) return "[batch:" + lbl + "]";
        return is_cpu_device(device_id) ? std::string("[batch:cpu]") :
               (device_id <  0)            ? std::string("[batch]")     :
               ("[batch:gpu" + std::to_string(device_id) + "]");
    }();

    // ...but the progress line is the one thing here that is NOT this worker's.
    // Its counters are the whole batch's, so "s/plot avg" is the average across
    // every worker. Wearing a per-worker prefix, it read as that worker's rate: a
    // real 2-worker run signed off with "[batch:cpu] ... 6.88 s/plot avg" while
    // that CPU was plodding at 63.7 s/plot and the GPU was carrying the batch.
    // Aggregate numbers get an aggregate prefix; per-worker rates live in bench's
    // per-worker block. Single-worker keeps its prefix — there the batch IS the
    // worker, and the two agree.
    std::string const progress_prefix =
        live.workers.size() > 1 ? std::string("[batch]") : log_prefix;

    auto stop_claiming = [&] {
        if (shared_idx) shared_idx->store(entries.size(), std::memory_order_relaxed);
        live.rate_changed.notify_all();
    };

    // Another process may publish a pending row after the initial resume
    // scan. This new name needs its own barrier when a worker claims it.
    auto skip_existing = [&](size_t i, BatchResult& result, std::chrono::steady_clock::time_point start) {
        if (!opts.skip_existing) return false;
        auto const path = output_filename(entries[i]);
        io::Stat observed{};
        if (!plot_file_matches(path, entries[i], &observed)) return false;
        confirm_existing_plot(path, observed, entries[i].raw);
        if (opts.verbose) std::fprintf(stderr, "%s skipping plot %zu: %s (already exists)\n",
            log_prefix.c_str(), entries.indices[i], path.c_str());
        ++result.plots_skipped;
        if (opts.on_plot_ready) opts.on_plot_ready(entries[i]);
        auto const done = live_skip(live, worker_id);
        emit_progress_line(progress_prefix, opts, live, done, std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count());
        return true;
    };

    // CPU workers claim from the same queue as GPUs. Each has its own table
    // allocation and shares the compression pool with the other workers.
    if (is_cpu_device(device_id) && !pos2gpu::plot_runtime_options().sycl_cpu_test) {
        BatchResult res;
        res.pipeline = "cpu";  // no tier to pick; see WorkerTimeline::pipeline

        // Pin before allocating tables or creating lanes so first-touch memory
        // and workers stay on the selected node. Restore the caller's mask on exit.
        ScopedThreadAffinity affinity_restore;
        auto const nodes = available_numa_nodes();
        if (nodes.size() > 1) {
            int const want = cpu_numa_node(device_id);
            for (auto const& n : nodes) {
                if (n.node_id != want) continue;
                if (!pin_thread_to_cpus(n.cpus)) {
                    std::fprintf(stderr,
                        "%s could not pin to NUMA node %d — running unpinned "
                        "(slower on a multi-socket host, but not wrong)\n",
                        log_prefix.c_str(), want);
                } else if (opts.verbose) {
                    // Report the effective set, including any enclosing CPU affinity restriction.
                    auto const got = current_thread_cpus();
                    std::fprintf(stderr, "%s pinned to NUMA node %d (cpus %s)\n",
                                 log_prefix.c_str(), want,
                                 got.empty() ? "unreadable"
                                             : format_cpu_list(got).c_str());
                }
                break;
            }
        }

        // Yield to the GPU workers. Only when there ARE any:
        //
        //  * With the CPU as the sole worker, this slice runs on the MAIN thread
        //    (run_batch's single-worker fast path calls run_batch_slice inline),
        //    and nicing is irreversible for an unprivileged process — we would
        //    permanently de-prioritise the whole process to yield to nobody.
        //
        //  * With N CPU workers and no GPU, nicing all of them equally yields to
        //    nobody either — it just parks every plotter below the writer pool's
        //    threads, which are the one thing that must NOT outrank them.
        //
        // So the test is "is there a GPU peer", not "is there a peer".
        if (live.gpu_peer_present) {
            nice_current_thread(cpu_worker_nice_delta(), log_prefix.c_str());
        }

        auto const t_start = run_epoch ? *run_epoch
                                       : std::chrono::steady_clock::now();
        res.work_start_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        live_work_start(live, worker_id, res.work_start_seconds);
        std::size_t local_idx = 0;
        while (true) {
            // Fund the next plot BEFORE claiming it.
            //
            // The order matters: a worker that gave up AFTER pulling an index off
            // the shared counter would strand that plot — the queue is a
            // fetch_add, there is nowhere to put one back — and the batch would
            // quietly finish short. Ask for the memory first; if the answer is no,
            // this worker simply never claims the work, and its peers take it.
            //
            // Declared inside the loop so every exit path — break, continue,
            // throw, or a normal iteration — hands the reservation back.
            // Stop waiting the moment the work is gone. A worker parked in a gate
            // cannot see the queue drain or a cancel land, and on a GPU+CPU rig
            // that is a hang: the GPUs finish the batch and run_batch joins a CPU
            // worker still waiting to fund (or be admitted for) a plot nobody
            // needs any more. Shared by both admission gates below.
            auto const still_wanted = [&]() -> bool {
                if (cancel_requested()) return false;
                return (shared_idx ? shared_idx->load(std::memory_order_relaxed) : local_idx) < entries.size();
            };
            if (!still_wanted()) break;

            // Adaptive admission, ahead of the memory gate: park this worker until
            // the GPU's measured rate justifies its ordinal (--adaptive-cpu).
            // A no-op when the governor is unset (the default) or the worker is
            // already within target. Parking here holds no memory, so it never
            // deadlocks the memory gate.
            if (live.cpu_rate_gov &&
                !live.cpu_rate_gov->wait_active(worker_id, still_wanted)) {
                break;  // the batch is over, or cancelled — this worker retires
            }

            // Decide whether to take another member before reserving its RAM.
            if (shared_idx) {
                std::string why;
                if (tail_guard_should_retire(live, worker_id, *shared_idx, entries.size(), t_start, &why)) {
                    if (opts.verbose)
                        std::fprintf(stderr, "%s %s\n",
                                     log_prefix.c_str(), why.c_str());
                    break;
                }
            }

            CpuMemoryLease lease;
            if (live.cpu_gate) {
                if (live.cpu_gate->acquire(log_prefix.c_str(), opts.quiet,
                                           still_wanted) ==
                    CpuMemoryGate::Verdict::Admitted) {
                    lease = CpuMemoryLease(live.cpu_gate.get());
                } else if (!still_wanted()) {
                    break;  // the batch is over, or cancelled — nothing to fund
                } else {
                    // Denied: the box has been too small for a single plot,
                    // continuously, for the whole grace period, with no peer of
                    // ours holding anything it could give back.
                    if (live.gpu_peer_present) {
                        // The GPUs are fine and still have a queue to drain. Leave
                        // quietly rather than taking the whole batch down.
                        std::fprintf(stderr,
                            "%s retiring: the host no longer has room for a %.1f "
                            "GiB plot (%.1f GiB free to us). The GPU workers "
                            "continue.\n",
                            log_prefix.c_str(),
                            static_cast<double>(live.cpu_gate->per_worker()) /
                                (1024.0 * 1024.0 * 1024.0),
                            live.cpu_gate->budget_gib_now());
                        break;
                    }
                    // Nothing else can make progress. Say so instead of spinning.
                    throw std::runtime_error(
                        "CPU worker: the host no longer has room for a plot at "
                        "this k — something else on this machine took the memory "
                        "since the batch started, and there is no GPU worker to "
                        "fall back on. Lower --cpu-workers, lower -k, or free "
                        "memory.");
                }
            }

            std::size_t const i = shared_idx
                ? shared_idx->fetch_add(1, std::memory_order_relaxed)
                : local_idx++;
            if (i >= entries.size()) break;
            auto const index = entries.indices[i];
            live_claim(live, worker_id, t_start);
            try {
                if (skip_existing(i, res, t_start)) continue;
                std::uint64_t const plot_bytes =
                    run_one_plot_cpu(entries[i], opts);
                ++res.plots_written;
                double const completion_offset = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                std::size_t const done_now = record_plot_completion(
                    res, plot_bytes, completion_offset, live, worker_id, entries[i], opts);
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
                if (cancel_requested()) break;
                std::fprintf(stderr,
                    "%s plot %zu FAILED: %s\n",
                    log_prefix.c_str(), index, ex.what());
                ++res.plots_failed;
                live_fail(live, worker_id, progress_prefix, opts, t_start);
                if (!opts.continue_on_error) {
                    stop_claiming();
                    break;
                }
            }
            if (cancel_requested()) break;
        }
        res.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        return res;
    }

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
    // Device bytes the T2/T3 two-phase match may spend on its candidate
    // scratch, granted below once we know which path (pool or streaming tier)
    // we are on. See SyclBackend.hpp for what this is guarding against.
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
    VramWatchdog vram(device_id, check_vram);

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
    std::optional<GpuWriterWindow> writer_window;
    std::array<std::vector<uint64_t>, GpuBufferPool::kNumPinnedBuffers> pageable_slots;
    // B1 (host-RAM disk-offload): how many of those rotating slots this run
    // actually uses. The slots buy ONE thing — overlapping plot K's D2H with
    // the file writer draining K-1/K-2. They are not a correctness
    // requirement: slot_gate (below) already blocks reuse until the consumer
    // has finished with a slot, so a single slot is correct, merely less
    // overlapped. Each slot given up hands back cap * 8 B of pinned host
    // memory (2.03 GiB at k=28).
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
            auto const auto_tier = batch_streaming_tier(pool_k, pool_strength, mem, worker_ram,
                                                        opts.has_max_host_ram || opts.auto_host_ram_spill);
            auto const tier = requested_tier.value_or(auto_tier);
            writer_window_bytes = GpuWriterWindow::bytes_for(pool_k, tier);

            size_t const required = streaming_tier_peak_bytes(pool_k, tier, pool_strength);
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

            // Host RAM. Everything above sized the DEVICE peak; this is the
            // other half of the budget, and it moves the OPPOSITE way — see
            // the measured table in GpuBufferPool.hpp. A card small enough to
            // need Tiny usually sits in a box that can least afford Tiny's
            // 19.6 GiB of host staging, so weighing only VRAM is how a 14 GiB
            // machine ends up inviting the OOM killer instead of being told no.
            //
            // These are estimates. host_pinned_reserve_check() at each
            // allocation is the mechanism that actually keeps the host alive;
            // this exists to fail before the setup cost rather than during it.
            auto const configured_host_need = [&](Tier which) {
                auto const pin = tier_host_inputs(pool_k, pool_strength, which,
                                                  GpuWriterWindow::bytes_for(pool_k, which));
                return host_bytes_with_drain_slots(pin.host_required, pin.cap_entries, pin.baseline_slots, pin.pinned_slots);
            };
            uint64_t const host_required = configured_host_need(tier);
            auto host_inputs = tier_host_inputs(pool_k, pool_strength, tier, writer_window_bytes);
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
                size_t const auto_host = configured_host_need(auto_tier);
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
            // An explicit cap permits disk to preserve writer overlap. Automatic
            // spill uses measured headroom, with a RAM-only ring for a single
            // pending row when it fits. --no-auto-spill keeps automatic work in RAM.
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
                //   h_t3       (4 B in Compact, 8 B in Minimal/Tiny, DMA)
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
                            " of host RAM with every routable table spilled. The host RAM budget for this worker is " +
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
            if (!do_spill) num_pinned_slots = ram_only.pinned_slots;
            if (!do_spill && !ram_only.meets_budget) {
                std::string why;
                if (!spill_problem.empty()) {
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
                    auto const pin = tier_host_inputs(pool_k, pool_strength, which, GpuWriterWindow::bytes_for(pool_k, which));
                    return plan_host_ram_spill(pin, /*allow_disk=*/false).floor_bytes;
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
                        ? " Raise --max-host-ram or provide working spill storage."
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
            twophase_budget_bytes = vram_scratch_budget(device_budget, required, margin);
            stream_scratch.twophase_budget_bytes = twophase_budget_bytes;
            declared_base_bytes = required;

            stream_scratch.set_tier(tier);

            // Record what was actually picked, so a two-pass caller can tell
            // whether its two passes are comparable. See WorkerTimeline.
            res.pipeline = streaming_tier_name(tier);

            if (opts.verbose) {
                std::fprintf(stderr,
                    "%s streaming tier: %s "
                    "(%.2f GiB plotting budget, %.2f GiB peak, %.2f GiB plain floor, %d output slots)\n",
                    log_prefix.c_str(),
                    streaming_tier_name(tier),
                    to_gib(mem.free_bytes),
                    to_gib(required),
                    to_gib(streaming_plain_peak_bytes(pool_k, pool_strength) + margin), num_pinned_slots);
            }
        }
        // Size the pinned buffers using the same cap formula as the pool.
        int const num_section_bits = (pool_k < 28) ? 2 : (pool_k - 26);
        int const extra_margin_bits = 8 - ((28 - pool_k) / 2);
        uint64_t const per_section =
            (1ULL << (pool_k - num_section_bits)) +
            (1ULL << (pool_k - extra_margin_bits));
        uint64_t const cap = per_section * (1ULL << num_section_bits);
        stream_pinned_cap = size_t(cap);

        // The host-RAM pre-flight used to live here, modelling which buffers
        // each tier allocates. It undercounted by 27% — it missed h_t1_mi,
        // h_t2_mi and others — which is the failure mode any such model has.
        // It now sits with the tier pick above (measured per-tier estimates),
        // and host_pinned_reserve_check() guards each allocation for real.

        // Only the slots this run will actually rotate through (B1: one under
        // a host-RAM budget). The rest stay null; every free path below is
        // null-guarded and the array is zero-initialised.
        for (int s = 0; !writer_window_bytes && s < num_pinned_slots; ++s) {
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
            // h_t2_xbits routes in every streaming tier since A2 taught the
            // T2-sort partition to pull its source streams off disk; h_t2_meta
            // routes in Tiny only (elsewhere it aliases h_meta).
            bool const spill_t2xbits = stream_scratch.spill.h_t2_xbits;
            bool const spill_t2meta  = stream_scratch.tiny_mode &&
                                       stream_scratch.spill.h_t2_meta;
            stream_scratch.spill.h_t2_meta = spill_t2meta;
            if (!spill_t1meta) {
                stream_scratch.h_meta    = streaming_alloc_pinned_uint64(stream_pinned_cap);
            }
            stream_scratch.h_keys_merged = streaming_alloc_pinned_uint32(stream_pinned_cap);
            if (!spill_t2xbits) {
                stream_scratch.h_t2_xbits = streaming_alloc_pinned_uint32(stream_pinned_cap);
            }
            if (!spill_t3) {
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
            if ((!spill_t1meta && !stream_scratch.h_meta) || !stream_scratch.h_keys_merged ||
                (!spill_t2xbits && !stream_scratch.h_t2_xbits) ||
                (!spill_t3 && !stream_scratch.h_t3) ||
                (stream_scratch.tiny_mode && !spill_t2meta && !stream_scratch.h_t2_meta))
            {
                throw std::runtime_error(
                    log_prefix + " streaming-fallback: pinned-host scratch allocation failed");
            }
        }
    }
    if (writer_window_bytes) {
        writer_window.emplace(writer_window_bytes);
        if (verbose) std::fprintf(stderr, "%s pageable writer: %d slots, %zu MiB pinned transfer window\n",
            log_prefix.c_str(), num_pinned_slots, writer_window_bytes >> 20);
    }
    if (verbose && pool_ptr) {
        double const gib = 1.0 / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr,
            "%s pool: storage=%.2f GiB pair_a=%.2f GiB pair_b=%.2f GiB "
            "sort_scratch=%.2f GiB %s=%dx%.2f GiB\n",
            log_prefix.c_str(),
            pool_ptr->storage_bytes * gib,
            pool_ptr->pair_a_bytes  * gib,
            pool_ptr->pair_b_bytes  * gib,
            pool_ptr->sort_scratch_bytes * gib,
            writer_window ? "pageable" : "pinned", num_pinned_slots, pool_ptr->pinned_bytes * gib);
    }

    // Depth = num_pinned_slots - 1. See Channel's comment block above.
    // Floored at 1: with a single slot (B1) the arithmetic depth is 0, and a
    // zero-capacity Channel can never accept a push — the producer would
    // block forever on the first plot. Depth 1 is safe because slot_gate,
    // not the channel depth, is what actually serialises slot reuse.
    bool const observe_layout = trial.tracking();
    double const setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
    Channel chan(static_cast<std::size_t>(
        std::max(1, num_pinned_slots - 1)));
    // Slot-reuse acknowledgment — see SlotGate's comment block. The
    // channel depth bounds queue growth; the gate is what actually
    // makes pinned-slot reuse safe when the consumer is slower than
    // the producer.
    SlotGate slot_gate;
    std::atomic<bool>     consumer_failed{false};
    std::atomic<size_t>   plots_done{0};
    std::exception_ptr    consumer_err;

    // Everything above — device bind, pool construction, pinned-host
    // allocation, the tier probe — is per-batch setup, not per-plot cost. With
    // a run epoch it stays in the timeline (so this worker's offsets are
    // comparable with its peers'), and work_start_seconds below records where
    // it ended so the bench can exclude it.
    auto t_start = run_epoch ? *run_epoch : std::chrono::steady_clock::now();
    res.work_start_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    trial.work_started = true;
    if (!trial.resumed) live_work_start(live, worker_id, res.work_start_seconds);

    std::atomic<size_t> plots_failed_consumer{0};
    bool device_lost{false};
    auto stop_consumer = [&] {
        stop_claiming();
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
                try {
                    auto const writing = observe_layout ? Clock::now() : Clock::time_point{};
                    std::filesystem::create_directories(private_storage_path(io::native_path(item.entry.out_dir), true));

                    // The slot gate keeps this fragment view valid through
                    // compression and publication for either kind of slot.
                    std::uint64_t const plot_bytes = write_plot_file_parallel(
                        full_path,
                        item.result.fragments(),
                        item.entry, 0, {}, opts.on_plot_visible);

                    ++plots_done;
                    double const completion_offset = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_start).count();
                    std::size_t const done_now = record_plot_completion(
                        res, plot_bytes, completion_offset, live, worker_id, item.entry, opts);
                    if (observe_layout)
                        trial.observe(item.entry.out_dir, item.entry.raw, item.generate_seconds,
                            std::chrono::duration<double>(Clock::now() - writing).count(),
                            item.result.spill_bytes, item.result.spill_busy_seconds, item.result.spill_wait_seconds, plot_bytes);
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
                } catch (std::exception const& e) {
                    ++plots_failed_consumer;
                    live_fail(live, worker_id, progress_prefix, opts, t_start);
                    std::fprintf(stderr,
                        "%s plot %zu FAILED (write %s): %s\n",
                        log_prefix.c_str(),
                        item.index, full_path.c_str(), e.what());
                    if (!opts.continue_on_error) {
                        stop_consumer();
                        return;
                    }
                }
                // Success or logged failure: either way we're done
                // reading this item's pinned slot — let the producer
                // reuse it.
                slot_gate.signal_consumed();
            }
        } catch (...) {
            consumer_err = std::current_exception();
            stop_consumer();
        }
    });

    size_t producer_failed = 0;

    // Producer (this thread): drives the GPU pipeline, hands off to consumer.
    // local_count rotates this worker's own pinned-buffer slots (channel
    // depth = kNumPinnedBuffers); it must NOT use the global plot index
    // when shared_idx is in play, because peer workers also hold slots in
    // their own pools.
    try {
        std::size_t& local_idx = trial.local_index;
        std::size_t local_count = 0;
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
            live_claim(live, worker_id, t_start);

            WorkItem item;
            auto t_plot = std::chrono::steady_clock::now();
            try {
                if (skip_existing(i, res, t_start)) continue;
                GpuPipelineConfig cfg;
                cfg.plot_id  = entries[i].plot_id;
                cfg.k        = entries[i].k;
                cfg.strength = entries[i].strength;
                cfg.testnet  = entries[i].testnet;
                cfg.profile  = false;
                // Pool path reads the two-phase grant from cfg; the streaming path
                // reads it from stream_scratch. Both are set above.
                cfg.twophase_budget_bytes = twophase_budget_bytes;

                item.entry  = entries[i];
                item.index  = index;
                int const slot = static_cast<int>(
                    local_count % std::size_t(num_pinned_slots));
                // Slot-reuse gate: the previous occupant of this slot was
                // push number (local_count - num_pinned_slots); wait until
                // the consumer has fully finished it (not merely popped it)
                // before the pipeline's D2H writes into the slot.
                if (local_count >= std::size_t(num_pinned_slots)) {
                    std::size_t const need =
                        local_count - std::size_t(num_pinned_slots) + 1;
                    if (!slot_gate.wait_consumed(need)) break;  // consumer died
                }
                auto const generating = observe_layout ? Clock::now() : Clock::time_point{};
                if (writer_window) {
                    item.result = writer_window->generate(cfg, pool_ptr.get(), stream_scratch, pageable_slots[slot]);
                } else if (pool_ptr) {
                    // Pool path: rotate pinned slot per plot. The channel
                    // bounds queue depth; the slot_gate wait above is what
                    // guarantees the consumer is done reading this slot.
                    item.result = run_gpu_pipeline(cfg, *pool_ptr, slot);
                } else {
                    // Streaming path with externally-owned pinned: same
                    // rotation + gate invariant.
                    item.result = run_gpu_pipeline_streaming(
                        cfg, stream_pinned[slot], stream_pinned_cap,
                        stream_scratch);
                }
                if (observe_layout)
                    item.generate_seconds = std::chrono::duration<double>(Clock::now() - generating).count();
            } catch (std::exception const& e) {
                if (cancel_requested()) break;
                ++producer_failed;
                live_fail(live, worker_id, progress_prefix, opts, t_start);
                std::fprintf(stderr,
                    "%s plot %zu FAILED (%s): %s\n",
                    log_prefix.c_str(), index, is_cpu_device(device_id) ? "SYCL CPU" : "GPU", e.what());
                if (!is_cpu_device(device_id) && batch_device_lost(e)) device_lost = true;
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
                // An earlier row stopped the writer. This row was never published.
                break;
            }
            ++local_count;
        }
    } catch (...) {
        chan.close();
        consumer.join();
        throw;
    }

    chan.close();
    consumer.join();

    if (consumer_failed && consumer_err) std::rethrow_exception(consumer_err);

    // Pinned buffers + streaming scratch are freed by
    // stream_buffers_guard on every exit path (including the rethrows
    // above and the producer's catch).

    // Compare a completed slice with its allowance. An allocation or write
    // failure already carries the cause and must keep its own exit status.
    vram.stop();
    if (vram.available() && declared_base_bytes > 0 && !producer_failed && !plots_failed_consumer.load()
        && !cancel_requested()) {
        uint64_t const held     = twophase_bytes_held();
        uint64_t const declared = declared_base_bytes + held + vram_safety_margin();
        uint64_t const peak     = vram.peak();
        auto to_mib = [](uint64_t b) { return b / double(1ULL << 20); };

        if (opts.verbose) {
            std::fprintf(stderr,
                "%s vram: peak %.0f MiB of %.0f free "
                "(model %.0f + two-phase %.0f + margin %.0f = %.0f declared; "
                "driver free-memory delta, min free %.0f MiB)\n",
                log_prefix.c_str(),
                to_mib(peak), to_mib(vram.baseline()),
                to_mib(declared_base_bytes), to_mib(held),
                to_mib(vram_safety_margin()), to_mib(declared),
                to_mib(vram.baseline() - peak));
        }
        // The watchdog above only catches a model that under-declares — the OOM
        // direction. Over-declaring is silent and still wrong: the picker then
        // refuses the tier to cards that could run it. Pinned sat at an anchor
        // of 2200 MB against a true peak of 1128 for exactly this reason (the
        // number was a ratio against another anchor, never a measurement), and
        // nothing complained while it demanded 2.7 GB for a tier that fits in
        // 1.7 GB. Warn, never fail: an over-declared model costs throughput, not
        // correctness, and a legitimately idle-heavy phase could trip a strict
        // bound.
        if (peak > 0 && declared_base_bytes > peak * 3 / 2) {
            std::fprintf(stderr,
                "%s vram: WARNING — model declares %.0f MiB but the sampled "
                "driver free-memory delta was %.0f MiB. An over-declared "
                "model can deny this path to cards that can run it. Repeat on "
                "an idle GPU before reducing the model; other processes and "
                "the polling interval can affect this measurement.\n",
                log_prefix.c_str(),
                to_mib(declared_base_bytes), to_mib(peak));
        }

        // The buffer is already in declared. A second tolerance would admit
        // regressions that overflow a card sized to exactly model + buffer.
        auto const result = check_sampled_vram_peak(peak, declared, check_vram);
        if (result != VramPeakResult::WithinBudget) {
            std::fprintf(stderr,
                "%s vram: %s — driver free memory fell by %.0f MiB, above the %.0f MiB "
                "allowance (baseline %.0f MiB, minimum %.0f MiB). "
                "Other applications can affect adapter-wide readings. "
                "Repeat on an idle GPU with --check-vram on to check the allocation model.\n",
                log_prefix.c_str(), result == VramPeakResult::Failure ? "ERROR" : "WARNING", to_mib(peak),
                to_mib(declared), to_mib(vram.baseline()),
                to_mib(vram.baseline() - peak));
            if (result == VramPeakResult::Failure) {
                throw std::runtime_error(
                    "VRAM assertion failed: driver free-memory delta " +
                    std::to_string(uint64_t(to_mib(peak))) + " MiB > declared " +
                    std::to_string(uint64_t(to_mib(declared))) + " MiB");
            }
        }
    }

    res.plots_written = plots_done.load();
    res.plots_failed  = producer_failed + plots_failed_consumer.load();
    if (device_lost) res.lost_gpu_devices.insert(device_id);
    res.total_wall_seconds = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t_start).count();
    return res;
}

BatchResult run_batch_slice(PendingPlots entries,
                            BatchOptions const& opts,
                            int                 device_id,
                            int                 worker_id,
                            BatchProgress&      live,
                            std::atomic<std::size_t>* shared_idx = nullptr,
                            std::chrono::steady_clock::time_point const*
                                run_epoch = nullptr)
{
    GpuDrainTrial trial;
    auto const start = run_epoch ? *run_epoch : std::chrono::steady_clock::now();
    auto result = run_batch_slice_once(entries, opts, device_id, worker_id, live, shared_idx, &start, trial);
    while (trial.next_layout && !cancel_requested() && result.lost_gpu_devices.empty() &&
           (!result.plots_failed || opts.continue_on_error)) {
        auto const next = shared_idx ? shared_idx->load(std::memory_order_relaxed) : trial.local_index;
        if (next >= entries.size()) break;
        trial.start_next_layout();
        BatchResult rest;
        try {
            rest = run_batch_slice_once(entries, opts, device_id, worker_id, live, shared_idx, &start, trial);
        } catch (std::exception const&) {
            // Scratch or available RAM changed during the handoff. No row has
            // been claimed during setup. Try a fresh uncalibrated admission once.
            if (trial.work_started || cancel_requested()) throw;
            trial.previous_sample.reset();
            rest = run_batch_slice_once(entries, opts, device_id, worker_id, live, shared_idx, &start, trial);
        }
        result.plots_written += rest.plots_written;
        result.plots_skipped += rest.plots_skipped;
        result.plots_failed += rest.plots_failed;
        result.bytes_written += rest.bytes_written;
        result.total_wall_seconds = rest.total_wall_seconds;
        if (!rest.completion_seconds.empty() && result.pipeline != rest.pipeline) result.pipeline.clear();
        result.completion_seconds.insert(result.completion_seconds.end(), rest.completion_seconds.begin(), rest.completion_seconds.end());
        result.lost_gpu_devices.merge(rest.lost_gpu_devices);
        result.gpu_admission_failed |= rest.gpu_admission_failed;
    }
    return result;
}

// Split the input and table work across the selected GPUs, gather the sorted
// fragments, then publish each plot while the next one is generated.
//
// Caller invariants (enforced in run_batch before this is called):
//   - opts.shard_plot is true
//   - device_ids.size() > 1
//   - entries is non-empty
BatchResult run_batch_sharded(PendingPlots entries,
                              BatchOptions const& opts,
                              std::vector<int> const& device_ids, std::chrono::steady_clock::time_point t_start,
                              size_t total, BatchResult const& prior)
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
    // into the WriteJob so the pinned-host fragments buffer (h_fragments_)
    // stays alive until write_plot_file_parallel returns; the pipeline's
    // destructor then frees it on the consumer thread, off the producer's
    // critical path.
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
    std::atomic<std::size_t>     plots_written_consumer{0};
    std::atomic<std::size_t>     plots_failed_consumer{0};
    // The team plots one at a time, so it publishes as a single worker. No
    // live_claim(): with one worker an in-flight plot and a queued one land at
    // the same instant (base + k*s), so the claim would change nothing.
    BatchProgress                live(1, total, prior);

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
                    job.entry, 0, {}, opts.on_plot_visible);
                ++plots_written_consumer;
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
            // job (incl. pipeline) destructs here; h_fragments_ is freed
            // off the producer's critical path.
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
        try {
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

    res.plots_written = plots_written_consumer.load();
    res.plots_failed  = plots_failed_producer + plots_failed_consumer.load();
    res.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    return res;
}

BatchResult run_batch_pipeline_plot(PendingPlots entries,
                                    BatchOptions const& opts,
                                    std::vector<int> const& device_ids, std::chrono::steady_clock::time_point t_start,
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
    auto const assign = select_pipeline_devices(device_ids, entries[0].k, entries[0].strength, depth, resolved_tiers);
    auto const& staged_devices    = assign.dev_ids;
    auto const& stage_vram_bytes  = assign.dev_vram_bytes;
    bool const reordered          = assign.reordered;

    if (opts.verbose) {
        std::fprintf(stderr, "[pipeline-plot] %zu plots:", entries.size());
        for (std::size_t s = 0; s < staged_devices.size(); ++s) {
            double const gb = static_cast<double>(stage_vram_bytes[s]) / 1.0e9;
            std::fprintf(stderr, " stage%zu on dev %d (%.1f GB)%s",
                         s + 1, staged_devices[s], gb,
                         (s + 1 == staged_devices.size()) ? "" : " →");
        }
        std::fprintf(stderr, "%s (depth=%d)\n",
                     reordered ? " [reordered by VRAM]" : "", depth);
    }

    // Convert BatchEntry sequence to GpuPipelineConfig sequence.
    std::vector<GpuPipelineConfig> cfgs;
    cfgs.reserve(entries.size());
    for (auto index : entries.indices) {
        auto const& e = entries.manifest[index];
        GpuPipelineConfig cfg;
        cfg.k        = e.k;
        cfg.strength = e.strength;
        cfg.testnet  = e.testnet;
        cfg.plot_id  = e.plot_id;
        cfgs.push_back(cfg);
    }

    // Phase 2.1f: concurrent plot writer. The orchestrator fires
    // on_plot_complete from the final-stage worker thread as soon as
    // each plot's fragments are ready. We push (idx, result) onto a
    // queue; a writer thread drains the queue and runs FSE+disk
    // write in parallel with subsequent plots' GPU pipelines.
    //
    // Steady-state effect: per-plot wall = max(GPU pipeline, FSE+disk)
    // instead of sum(GPU, FSE+disk). For k=28 the post-batch sequential
    // writes were ~8 s/plot; overlapping cuts the 10-plot total by a
    // similar amount.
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

    std::atomic<std::size_t> plots_written_ct{0};
    std::atomic<std::size_t> plots_failed_ct{0};
    // The stages plot one at a time, so the rig publishes as a single worker —
    // see the note in run_batch_sharded for why no live_claim() is needed.
    BatchProgress live(1, total, prior);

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
                auto const full_path = output_filename(entry);
                std::filesystem::create_directories(private_storage_path(io::native_path(entry.out_dir), true));

                auto frags = job.result.fragments();
                std::uint64_t const plot_bytes = write_plot_file_parallel(
                    full_path,
                    frags,
                    entry, 0, {}, opts.on_plot_visible);
                ++plots_written_ct;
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
                        "[pipeline-plot] wrote %s (%llu fragments)\n",
                        full_path.c_str(),
                        static_cast<unsigned long long>(frags.size()));
                }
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

    auto on_plot_complete =
        [&](int cfg_idx, PipelineParallelSplitResult result) {
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&] { return q.size() < static_cast<size_t>(depth) || writer_abort.load(); });
                if (writer_abort.load()) return;
                q.push(WriteJob{cfg_idx, std::move(result)});
            }
            q_cv.notify_one();
        };

    // The measurement epoch is the instant the rig can actually plot — after
    // every stage has bound its device and built its pool. Those are constructed
    // on the stage threads INSIDE run_pipeline_parallel_batch, so this used to
    // be stamped before the call and silently amortised the rig's whole setup
    // across every plot under --warmup 0. The orchestrator now fires on_ready
    // from the last stage to come up, which is what WorkerTimeline's contract
    // ("after its device init and pool construction") always said this was.
    auto on_ready = [&]() {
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
            on_ready, &stage_stats, on_plot_error, [&] { return stop_claiming.load(); });
    } catch (...) {
        // Make sure the writer thread can exit even if the
        // orchestrator throws — otherwise we leak the std::thread.
        finish_writer();
        throw;
    }

    finish_writer();

    res.plots_written = plots_written_ct.load();
    res.plots_failed  = plots_failed_ct.load();
    res.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();

    // Name the bottleneck. An aggregate s/plot tells a --pipeline-plot user
    // nothing they can act on: their only lever is WHICH phase runs on WHICH
    // device, and a pipeline retires plots at the rate of its slowest stage. So
    // report where each stage's wall actually went. The bottleneck is the stage
    // that is busy nearly all the time and waiting on nobody; every other stage
    // is either backpressured by it (blocked, sitting above it) or starved by it
    // (waiting, sitting below it).
    if (opts.verbose && !stage_stats.empty() && res.total_wall_seconds > 0.0) {
        double busiest = 0.0;
        for (auto const& s : stage_stats) busiest = std::max(busiest, s.busy_seconds);

        std::fprintf(stderr,
            "[pipeline-plot] stage walls over %.1fs (the rig runs at the speed "
            "of its slowest stage):\n", res.total_wall_seconds);
        for (auto const& s : stage_stats) {
            bool const is_bottleneck = (s.busy_seconds >= busiest - 1e-9);
            char const* note =
                is_bottleneck                              ? "  <-- BOTTLENECK" :
                (s.blocked_seconds > s.starved_seconds)    ? "  (backpressured — the stage below it is slower)" :
                (s.starved_seconds > 0.0)                  ? "  (starved — the stage above it cannot feed it)" :
                                                             "";
            std::fprintf(stderr,
                "[pipeline-plot]   stage %d (gpu%d): busy %.1fs (%.0f%%), "
                "starved %.1fs, blocked %.1fs, %zu plots%s\n",
                s.stage, s.device_id,
                s.busy_seconds,
                100.0 * s.busy_seconds / res.total_wall_seconds,
                s.starved_seconds, s.blocked_seconds, s.plots, note);
        }
        if (busiest > 0.0) {
            std::fprintf(stderr,
                "[pipeline-plot] move work off the bottleneck stage, or give it "
                "the faster device — nothing else changes the rig's rate.\n");
        }
    }
    return res;
}

} // namespace

// ---------------------------------------------------------------------------
// The --cpu-workers RAM gate.
//
// Each concurrent CPU member needs its own bounded table layout. Reserve the
// GPU workers' host memory and the host reserve before admitting CPU workers.

namespace {

// Host RSS one GPU worker adds — its pinned pool, fragment buffers, FSE
// scratch, CUDA context and the binary itself. Not device VRAM: this is the
// host memory a GPU worker takes AWAY from the CPU workers.
//
//   k=22    345 668 kB      (model says 350 396 — +1.4%)
//   k=26  1 583 524 kB
//   k=28  5 529 348 kB      (5.27 GiB)
//
// Fits A·2^k + B to within 1.4% across all three, with A = 20.07 B/entry and
// B = 262 MB (context + binary + pool, none of which scale with k).
//
// Measured on a 24 GB card. Streaming tiers can need more host RAM; admission
// reserves at least the reachable host floor for each selected device.
std::uint64_t gpu_worker_host_peak_bytes(int k)
{
    constexpr double kBytesPerEntry = 20.07;
    constexpr double kFixedBytes    = 262.0 * 1024.0 * 1024.0;
    double const entries = static_cast<double>(std::uint64_t{1} << k);
    // Add the grouped writer's boundaries, sizes, and bounded GSZ index to
    // the historical raw-writer measurement (32 bytes per 2^(k-6) chunks).
    return static_cast<std::uint64_t>(kBytesPerEntry * entries + kFixedBytes + entries / 2);
}

// Slack between "the kernel says this much is available" and "starting another
// 12 GiB allocation right now is a good idea". MemAvailable already excludes
// what the kernel wants to keep and already counts reclaimable page cache, so
// this is not a second guess at the same thing — it is headroom for everything
// on the box that is not us.
constexpr std::uint64_t kHostSlackBytes = 1ULL << 30;  // 1 GiB

// Host RAM the user wants left alone — --reserve-ram.
//
// The gate's job is to stop the CPU workers OOMing the box. But "the box has
// 73 GiB free" and "you may take 73 GiB" are different claims: plenty of people
// plot on the machine they also work on, and would rather keep 16 GB for the
// thing they are actually doing than discover, an hour in, that their editor got
// swapped out. This is how they say so, and it comes off the top of the budget
// for both the start-of-batch count and the live gate.
std::uint64_t host_reserve_bytes()
{
    return pos2gpu::plot_runtime_options().reserve_ram;
}

struct GpuHostReservations {
    std::map<int, uint64_t> floors, temp_limits;
    uint64_t minimum = 0, physical = 0;
    void admit(int id, uint64_t floor, uint64_t shared_device, int k) {
        floors.emplace(id, floor);
        minimum += floor;
        physical += shared_device + std::max(floor - shared_device, gpu_worker_host_peak_bytes(k));
    }
    std::map<int, uint64_t> shares(std::vector<int> const& devices, uint64_t budget) const {
        std::map<int, uint64_t> result;
        auto remaining = budget;
        for (int id : devices) {
            auto floor = floors.find(id);
            if (floor == floors.end()) continue;
            auto share = floor->second;
            if (budget >= minimum) share += (budget - minimum) / floors.size();
            else if (share > remaining) share = 0;
            result.emplace(id, share);
            remaining -= share;
        }
        return result;
    }
};

// How many bytes the CPU workers may collectively hold, at batch start.
//
// One expression, two users: the start-of-batch gate divides it by the per-worker
// peak to pick N, and CpuMemoryGate carries it as the baseline it tracks external
// pressure against. If they disagreed about what "budget" means, the live gate
// would spend the batch either denying workers the static gate had already
// approved, or approving ones it had not.
std::uint64_t cpu_budget_ceiling(BatchOptions const& opts, int k, int strength, GpuHostReservations const& gpus)
{
    if (!opts.has_max_host_ram) return INT64_MAX;
    // "min" requests the lowest footprint. Native generation needs one in-memory member.
    if (!opts.max_host_ram) return gpus.floors.empty() ? cpu_worker_peak_bytes(k, strength) : 0;
    return opts.max_host_ram - std::min(opts.max_host_ram, gpus.minimum);
}

std::uint64_t cpu_budget_bytes(std::optional<uint64_t> available, uint64_t ceiling, GpuHostReservations const& gpus)
{
    if (!available) return ceiling;
    uint64_t const held = gpus.floors.empty() ? host_reserve_bytes() : host_memory_reserve();
    auto usable = *available - std::min(*available, held);
    auto const reserve = std::min(kHostSlackBytes, usable / 8) + gpus.physical;
    return std::min(ceiling, usable - std::min(usable, reserve));
}


// The default was calibrated with the reference producer on a 5950X. Limit
// concurrency beside a GPU because its compression and submission use host
// cores too. Explicit worker settings remain available for other systems.
int cpu_worker_auto_count(int node_cores, bool gpu_peer)
{
    int const cores = node_cores > 0 ? node_cores : 8;
    int const knee  = std::min(4, std::max(1, cores / 2));
    // Beside a GPU the safe pick is 1 (see the table above) — UNLESS the adaptive
    // governor is on, in which case we spawn the knee and let CpuRateGovernor
    // throttle the ACTIVE count down from it by the GPU's measured rate.
    if (gpu_peer) return pos2gpu::plot_runtime_options().adaptive_cpu ? knee : 1;
    return knee;
}

// Adaptive CPU-worker target from the GPU's MEASURED plot rate.
//
// cpu_worker_auto_count cannot know the GPU's speed — it sees only cores and RAM
// — so beside a GPU it plays safe and picks 1. But the right count is a steep
// function of how fast the GPU actually is, and that becomes knowable a few plots
// in. This maps a measured GPU s/plot to the worker count that maximised rig
// throughput in the 2026-07-17 k=28 bench-A/B sweeps (RTX 4090 + 5950X):
//
//   s_gpu (s/plot)   n*   evidence
//   2.56 (native)    ~0   1 was a wash, 4 ran 2.39x slower whole-run
//   6.86 (1005 MHz)  1    gains 13.3 / 11.2 / 10.7 — decreasing in n
//   9.45-9.50        4    two runs agree: native 510 MHz + bracket-validated 705
//
// The 6.9-9.5 gap is UNMEASURED: the throttled 4090's rate proved too bimodal to
// pin the crossover. The ramp across it is a monotone interpolation between the
// two solid endpoints — and as an adaptive input (re-evaluated against the live
// rate, not frozen at t=0) it is a forgiving place for a guess. The floor is 1,
// never 0: --cpu is opt-in, so resolving a request to zero would ignore it, and 1
// is a wash at worst on a card this fast. The ceiling is 4 (measured); RAM trims
// it further at the call site, so this need not know the host's memory.
int cpu_target_for_gpu_rate(double s_gpu_seconds)
{
    if (s_gpu_seconds <= 0.0) return 1;   // no rate yet — the safe opt-in floor
    if (s_gpu_seconds < 7.0)  return 1;   // fast GPU: 6.86 measured n*=1
    if (s_gpu_seconds < 8.0)  return 2;   // crossover ramp (interpolated)
    if (s_gpu_seconds < 9.0)  return 3;   // crossover ramp (interpolated)
    return 4;                             // slow GPU: 9.45-9.50 measured n*=4
}

// How many CPU workers actually fit, resolving the cpu_workers request against
// host RAM. `asked` is PER NODE; the return is the HOST-WIDE TOTAL across
// `nodes` of them, because RAM is a host resource and gating per node would let
// a 4-socket box authorise 4x what /proc/meminfo actually has.
//   kCpuWorkersAuto (-1): the knee per node, then trimmed to what RAM holds.
//   kCpuWorkersMax  (-2): as many as RAM holds, no knee cap.
//   0                   : none.
//   N > 0               : up to N per node, within host RAM and CPU quota.
//
int cpu_workers_that_fit(BatchOptions const& opts, int k, int strength, GpuHostReservations const& gpus,
                         std::vector<NumaNode> const& nodes, std::vector<int>& node_limits,
                         std::string* note)
{
    int const asked = opts.cpu_workers;
    if (asked == 0 || nodes.empty()) return 0;  // --cpu-workers 0, or no CPU selected

    bool const is_auto = (asked == kCpuWorkersAuto);
    bool const is_max  = (asked == kCpuWorkersMax);
    if (asked < 0 && !is_auto && !is_max) return 0;  // unknown sentinel: be safe

    int const host_cores = int(std::max(1u, available_cpu_threads()));
    // A node only reports an empty cpu list when the kernel has no NUMA sysfs at
    // all (host_numa_nodes then synthesises one node meaning "the machine"). A
    // single-node CONFIG_NUMA host — the common case — DOES list its cpus, so
    // this fallback is for the sysfs-less host, not the single-socket one.
    auto node_cores = [&](NumaNode const& n) {
        return n.cpus.empty() ? host_cores : std::min(host_cores, static_cast<int>(n.cpus.size()));
    };

    // Only `auto` is GPU-aware. `max` and an exact N are the caller saying what
    // they want; this is the one setting that asked US to choose, so it is the
    // only one entitled to change its mind about the answer.
    auto const gpu_count = gpus.floors.size();
    bool const gpu_peer = gpu_count > 0;
    int knee = 0;
    uint64_t total = 0;
    for (auto const& node : nodes) {
        auto const cores = node_cores(node);
        auto const automatic = cpu_worker_auto_count(cores, gpu_peer);
        knee += automatic;
        node_limits.push_back(is_auto ? automatic : is_max ? cores : asked);
        total += unsigned(node_limits.back());
    }
    auto const concurrency = is_auto || is_max ? unsigned(host_cores) :
        group_grow::profile_detail::cgroup_cpu_limit(INT_MAX);
    int const target = int(std::min<uint64_t>(total, concurrency));
    knee = std::min(knee, target);

    auto gib = [](std::uint64_t b) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f",
                      static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
        return std::string(buf);
    };

    std::uint64_t const per_worker = cpu_worker_peak_bytes(k, strength);
    auto const available = host_free_bytes_now();
    auto const free_now = available.value_or(0);
    if (!available && !opts.has_max_host_ram) {
        // The probe failed (no /proc/meminfo? a kernel older than 3.14?). Do not
        // silently drop the CPU over a failure to READ memory — grant the knee
        // (auto/max) or the exact N, and say so.
        int const n = (is_auto || is_max) ? knee : target;
        if (note) {
            *note = "could not read host memory — running " + std::to_string(n) +
                    " CPU worker(s) ungated (each needs ~" +
                    std::to_string(per_worker >> 30) + " GiB at k=" +
                    std::to_string(k) + ")";
        }
        return n;
    }

    auto const ceiling = cpu_budget_ceiling(opts, k, strength, gpus);
    auto const budget = cpu_budget_bytes(available, ceiling, gpus);
    int const ram_fits = int(std::min<uint64_t>(budget / per_worker, INT_MAX));
    int const fits = std::min(target, ram_fits);

    if (note) {
        auto reserves = [&](std::string& s) {
            if (opts.has_max_host_ram) s += ", --max-host-ram " + (opts.max_host_ram ? std::to_string(opts.max_host_ram) + " bytes" : "min");
            if (gpu_count > 0) {
                s += ", " + std::to_string(gpu_count) + " GPU worker" +
                     (gpu_count == 1 ? " reserves " : "s reserve ") +
                     gib(gpus.physical) + " GiB";
            }
            if (std::uint64_t const held = host_reserve_bytes(); held > 0) {
                s += ", " + gib(held) + " GiB kept back (--reserve-ram)";
            }
        };

        if ((is_auto || is_max) && fits > 0) {
            // A new opt-OUT default, so say what it picked and why, once.
            *note = (is_max ? "filling RAM: " : "auto: ") + std::to_string(fits) +
                    " CPU worker" + (fits == 1 ? "" : "s") + " (each " +
                    gib(per_worker) + " GiB at k=" + std::to_string(k) +
                    ", host has " + gib(free_now) + " GiB available";
            reserves(*note);
            *note += ")";
            if (is_auto && ram_fits < knee) {
                *note += " — RAM holds " + std::to_string(fits) + " of the ~" +
                         std::to_string(knee) + " that help here";
            }
            // Why this is not the ~4 the CPU-only tuning would predict. Said
            // here rather than left to the release notes because the number
            // visibly disagrees with the knee documented on --cpu-workers, and
            // a user who reads both without this deserves to think it is a bug.
            if (is_auto && gpu_peer && pos2gpu::plot_runtime_options().adaptive_cpu) {
                *note += " — spawned beside a GPU for the adaptive governor to "
                         "throttle: only as many run as the GPU's measured plot "
                         "rate justifies (1 on a fast card, up to the knee on a "
                         "slow one)";
            } else if (is_auto && gpu_peer) {
                *note += " — held to 1 per node beside a GPU: the CPU-only knee "
                         "(~4) measures what extra workers add, not what they "
                         "cost the GPU's FSE consumer (4 of them ran 2.39x "
                         "slower than the GPU alone on a 4090)";
            }
            *note += is_auto && gpu_peer
                         ? ". --cpu-workers N to override, 0 to disable"
                         : ". --cpu-workers 0 to disable";
        // Auto used to stay silent here, because auto was the DEFAULT and
        // declining to add CPU workers nobody asked for is not news. Under the
        // opt-in it is: reaching auto at all means the CPU was requested, so
        // resolving to zero is a request going unhonoured and has to be said —
        // not least because the "nothing to plot on" throw quotes this note.
        } else if ((is_max || is_auto) && fits == 0) {
            *note = "no CPU worker fits: each needs " + gib(per_worker) +
                    " GiB at k=" + std::to_string(k) + ", host has " +
                    gib(free_now) + " GiB available";
            reserves(*note);
        // `target`, not `asked`: both sides must be host-wide totals. asked is
        // per node, so on a 2-node box `--cpu-workers 4` that trimmed to 5 would
        // compare 5 < 4, call it a success, and never mention losing 3 workers.
        } else if (!is_auto && !is_max && fits < target) {
            *note = "asked for " + std::to_string(target) + " CPU worker" +
                    (target == 1 ? "" : "s") +
                    (nodes.size() > 1 ? " (" + std::to_string(asked) + " on each of " +
                                            std::to_string(nodes.size()) + " nodes)"
                                      : "") +
                    " but " +
                    (fits == 0 ? std::string("none fit")
                               : "only " + std::to_string(fits) +
                                     (fits == 1 ? " fits" : " fit")) +
                    ": each needs " + gib(per_worker) + " GiB at k=" +
                    std::to_string(k) + ", host has " + gib(free_now) +
                    " GiB available";
            reserves(*note);
        }
        if (total > concurrency) {
            if (!note->empty()) *note += "; ";
            *note += "process CPU capacity limits the job to " + std::to_string(concurrency) + " CPU worker(s)";
        }
    }
    return fits;
}

}  // namespace

std::uint64_t cpu_worker_peak_bytes(int k, int strength)
{
    validate_plot_parameters(k, strength);
    // Workers may narrow the inherited affinity to a selected NUMA node.
    return cpu::worker_peak(unsigned(k), std::max(1u, available_cpu_threads()), unsigned(strength));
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

static uint64_t gpu_worker_budget(BatchOptions const& opts, uint64_t cpu_bytes = 0)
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
            gpus.admit(id, it->second, device_ram.at(id), k);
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

static std::vector<int> resolve_batch_devices(BatchOptions const& opts,
                                       int                 k,
                                       int                 strength,
                                       std::string*        gate_note,
                                       std::vector<std::string>* rejected,
                                       GpuHostReservations& gpus, bool multiple_rows = true,
                                       BatchResult const& prior = {})
{
    validate_plot_parameters(k, strength);
    auto device_ids = batch_gpu_candidates(opts, prior, sycl_backend::auto_dispatchable_indices);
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
    if (gpu_implicit && prior.lost_gpu_devices.empty()) {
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
        (device_ids.size() > 1 || opts.cpu_selected())) {
        std::optional<SpillDirectory> minimum_storage;
        bool checked_mapping = false;
        auto minimum_spill_problem = [&](HostRamSpillPlan const& plan) {
            if (!minimum_storage || (plan.reclaimable && !checked_mapping)) {
                checked_mapping = plan.reclaimable != 0;
                minimum_storage = inspect_spill_directory(checked_mapping);
            }
            return minimum_storage->problem(plan, UINT64_MAX, true);
        };
        auto budget = [&](int id, StreamingTier tier) {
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
            size_t const pool_bytes = requested ? 0 : GpuBufferPool::sizing(k, false, strength).device_bytes();
            auto pool_budget = mem.free_bytes;
            if (!requested && mem.shared_bytes) {
                auto const plain = tier_host_inputs(k, strength, StreamingTier::Plain, GpuWriterWindow::bytes_for(k, StreamingTier::Plain));
                pool_budget = mem.device_budget(worker_ram, plan_host_ram_spill(plain, false).resident);
            }
            bool const pool_fits = !requested && vram_fits(pool_budget, pool_bytes, vram_safety_margin());
            auto const chosen = requested ? *requested : pool_fits ? StreamingTier::Plain :
                batch_streaming_tier(k, strength, mem, worker_ram, allow_disk);
            auto pin = tier_host_inputs(k, strength, chosen, GpuWriterWindow::bytes_for(k, chosen));
            auto const minimum = plan_host_ram_spill(pin, allow_disk);
            auto const peak = pool_fits ? pool_bytes : streaming_tier_peak_bytes(k, mem.shared_bytes ? chosen : tier, strength);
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
            return std::pair{device_budget, peak};
        };
        std::vector<std::string> dropped;
        device_ids = usable_batch_devices(opts, device_ids, budget, &dropped);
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

    // Every CPU worker is one more CPU-node id in the list — the work-queue needs
    // no idea several of them share a socket, because what they share (cores,
    // memory bandwidth) is not something it arbitrates. Resolved per node
    // (auto/max/exact) and RAM-trimmed host-wide.
    auto const candidates = device_ids;
    auto const hardware_rejections = rejected ? rejected->size() : 0;
    auto const node_note = gate_note ? *gate_note : std::string{};
    std::vector<int> node_limits;
    auto place_workers = [&] {
        gpus = {};
        if (rejected) rejected->resize(hardware_rejections);
        if (gate_note) *gate_note = node_note;
        device_ids = admit_gpu_host_floors(candidates, host_floors, device_ram, opts, k, gpus, rejected);
        node_limits.clear();
        return cpu_workers_that_fit(opts, k, strength, gpus, cpu_nodes, node_limits, gate_note);
    };
    int cpu_count = place_workers();

    // Multiple workers share both a host budget and one temp directory. Probe
    // scratch only when a selected plan needs it. A lone GPU checks its own plan.
    std::map<int, uint64_t> temp_limits;
    for (auto const& [id, input] : disk_floor_inputs) temp_limits.emplace(id, UINT64_MAX);
    if (!disk_floor_inputs.empty() && gpus.floors.size() + cpu_count > 1) {
        auto const shares = gpus.shares(device_ids, gpu_worker_budget(opts, cpu_count * cpu_worker_peak_bytes(k, strength)));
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
            auto const plan = opts.has_max_host_ram || multiple_rows || required ? plan_host_ram_spill(input) : memory;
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

    // Round-robin across the selected nodes rather than filling one at a time:
    // the RAM trim is host-wide, so when it cuts the total the survivors should
    // still be spread over the sockets instead of piling onto node 0 — which is
    // the arrangement the pinning exists to avoid.
    int placed = 0;
    for (int round = 0; placed < cpu_count; ++round) {
        for (size_t i = 0; i < cpu_nodes.size() && placed < cpu_count; ++i) {
            if (round >= node_limits[i]) continue;
            device_ids.push_back(cpu_device_id(cpu_nodes[i].node_id));
            ++placed;
        }
    }
    return device_ids;
}

std::vector<int> resolve_batch_devices(BatchOptions const& opts, int k, int strength,
    std::string* gate_note, std::vector<std::string>* rejected)
{
    GpuHostReservations gpus;
    if (opts.pci_device_tiers.empty()) return resolve_batch_devices(opts, k, strength, gate_note, rejected, gpus);
    auto bound = opts;
    bind_batch_pci_devices(bound, list_gpu_devices());
    return resolve_batch_devices(bound, k, strength, gate_note, rejected, gpus);
}

// Drop selected GPUs that cannot actually run kernels, so one bad device does
// not take down a run the host's other devices could have finished.
//
// sycl_backend::queue() already answers "can this device work at all" — it
// constructs the queue and runs validate_kernel_dispatch on it — but it answers
// fatally, and the throw propagates out of whichever worker touched the device
// first. Observed on a host with an AMD APU and a discrete Intel card: the Arc
// failed to build a code object, and the run died instead of continuing on the
// other device. The same applies to a card whose kernels complete without
// writing, and to a driver that hangs and resets mid-probe.
//
// Each probe runs on its own thread: queue() and the AES-table cache are
// thread_local and keyed off the thread's device id, so probing inline would
// bind this thread to the last device probed and leave a queue behind on it.
//
// Only explicit ids are probed. kDefaultGpuId means "whatever the default
// selector picks", and there is nothing to fall back TO if it fails, so its
// failure should stay fatal and keep its original message.
std::vector<int> usable_batch_devices(BatchOptions const& opts, std::vector<int> const& device_ids,
                                      std::function<std::pair<size_t, size_t>(int, StreamingTier)> const& budget,
                                      std::vector<std::string>* dropped)
{
    std::vector<int> keep;
    keep.reserve(device_ids.size());
    for (int id : device_ids) {
        if (id < 0) { keep.push_back(id); continue; }  // CPU nodes + default GPU
        std::string err;
        std::thread probe([&] {
            try {
                auto const tier = requested_streaming_tier(opts, id).value_or(StreamingTier::Tiny);
                auto const [free, peak] = budget(id, tier);
                if (!vram_fits(free, peak, vram_safety_margin()))
                    err = "tier needs " + std::to_string(vram_peak_with_margin(peak, vram_safety_margin())) +
                          " bytes including margin, only " + std::to_string(free) + " bytes available";
            } catch (std::exception const& e) {
                err = e.what();
            } catch (...) {
                err = "unknown exception";
            }
        });
        probe.join();
        if (err.empty()) { keep.push_back(id); continue; }
        if (dropped) {
            // First line only — the selftest failure is a paragraph of advice.
            auto const nl = err.find('\n');
            dropped->push_back(device_label(id) + ": " +
                               (nl == std::string::npos ? err : err.substr(0, nl)));
        }
    }
    return keep;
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

bool batch_gpu_unavailable(std::exception const& error)
{
    return dynamic_cast<BatchGpuUnavailable const*>(&error) || batch_device_lost(error);
}

static BatchResult run_batch_shape(PendingPlots entries, BatchOptions const& opts,
    std::chrono::steady_clock::time_point t_start, size_t total, BatchResult const& prior);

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
        renderer.worker = std::thread([&] {
            auto next=std::chrono::steady_clock::now();
            while (!renderer.stop.load()) {
                bool keys=terminal.foreground_keys(); auto now=std::chrono::steady_clock::now();
                if (terminal.active() && (keys || now>=next)) {
                    group_grow::DashboardFrame current;
                    { std::lock_guard lock(mutex); current=frame; }
                    terminal.draw(current); next=now+std::chrono::seconds(1);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            terminal.suspend();
        });
        return run_batch(entries,run_opts);
    }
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
        for (size_t i = 0; i < entries.size() && !cancel_requested(); ++i) {
            io::Stat observed{};
            if (opts.skip_existing && plot_file_matches(output_filename(entries[i]), entries[i], &observed))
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
        BatchProgress audit(1, entries.size(), result);
        SyncedDirectories directories;
        group_grow::publication::ManifestIndexes indexes;
        for (auto const& [i, observed] : existing) {
            if (cancel_requested()) break;
            auto const& entry = entries[i];
            auto const path = output_filename(entry);
            try { confirm_existing_plot(path, observed, entry.raw, &directories, &indexes); }
            catch (std::exception const& error) {
                report_failure(i, error, &audit);
                if (!opts.continue_on_error) return result;
                continue;
            }
            if (opts.verbose) std::fprintf(stderr, "[batch] skipping plot %zu: %s (already exists)\n", i, path.c_str());
            ++result.plots_skipped;
            if (opts.on_plot_ready) opts.on_plot_ready(entry);
            auto const done = live_skip(audit, 0);
            emit_progress_line("[batch]", opts, audit, done, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        }
    }
    if (indices.empty() || cancel_requested()) return result;

    // Pin WHO builds the shared FSE pool: this thread, before any worker exists.
    //
    // The pool is a function-local static built on first use, and on Linux its
    // 32 workers inherit the nice value of the thread that constructs them. The
    // CPU worker is niced down (nice_current_thread) and — since the writer swap
    // — also writes through this pool, so if it got there first every GPU
    // worker's FSE would be born niced too. That is irreversible for an
    // unprivileged process. Constructing the pool here, on the un-niced caller,
    // makes the race unlosable rather than merely unlikely.
    //
    // Free: the pool would be constructed by the first write regardless.
    warm_writer_pool();

    std::optional<BatchOptions> bound;
    if (!opts.pci_device_tiers.empty()) {
        bound = opts;
        bind_batch_pci_devices(*bound, list_gpu_devices());
    }
    preflight_disk_space({entries, indices}, opts);
    std::map<int, std::vector<size_t>> worker_slots;
    std::span<size_t const> pending(indices);
    while (!pending.empty() && !cancel_requested()) {
        auto const& first = entries[pending.front()];
        size_t count = 0;
        for (auto i : pending) {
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
        // Changing shape requires new buffer pools and fresh host/device admission.
        // Drain this run and its writers before claiming the next manifest entry.
        BatchResult part;
        try {
            part = run_batch_shape({entries, pending.first(count)}, bound ? *bound : opts, t_start, entries.size(), result);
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
        if (count == entries.size()) return part;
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
                    timeline.completion_seconds.insert(timeline.completion_seconds.end(),
                        worker.completion_seconds.begin(), worker.completion_seconds.end());
                }
            }
        }
        if (part.plots_failed && !opts.continue_on_error) break;
        pending = pending.subspan(count);
    }
    result.total_wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (result.workers.size() == 1) {
        result.work_start_seconds = result.workers.front().work_start_seconds;
        result.pipeline = result.workers.front().pipeline;
    }
    return result;
}

static BatchResult run_batch_shape(PendingPlots entries, BatchOptions const& requested,
    std::chrono::steady_clock::time_point t_start, size_t total, BatchResult const& prior)
{
    auto opts = requested;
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
    std::vector<int> device_ids =
        resolve_batch_devices(opts, pool_k, pool_strength, &gate_note, &rejected, gpus, entries.size() > 1, prior);
    if (device_ids.empty() && !prior.lost_gpu_devices.empty() && !opts.cpu_selected()) return {};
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
    // read the empty list as "no device selected", fall back to the default SYCL
    // selector, and either plot on an unrequested GPU or fail obscurely.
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
        throw BatchAdmissionError(
            "run_batch: no CPU worker fits in host RAM and no GPU was admitted"
            " — nothing to plot on. " + gate_note);
    }

    if (opts.use_all_devices && device_ids.empty())
        throw BatchGpuUnavailable("no GPU with plotting support and a usable memory reading for --devices gpu/all; see xchplot2 devices -v");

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

    // Single-worker strategies below run one plot at a time, so their whole
    // timeline belongs to one worker: publish it as such. Nothing is compared
    // across workers when there is only one, so their own steady_clock origin
    // is fine as the epoch — only the work-queue fan-out needs a shared one.
    auto as_single_worker = [](BatchResult& r, int dev) {
        WorkerTimeline w;
        w.device_id            = dev;
        w.work_start_seconds   = r.work_start_seconds;
        w.completion_seconds   = r.completion_seconds;
        w.pipeline             = r.pipeline;
        r.workers.assign(1, std::move(w));
    };

    // Single-plot-multi-GPU dispatch (shard-plot strategy). Each plot
    // runs across all selected devices as a "team" instead of
    // distributing plots between independent workers. Niche on
    // PCIe-only — see README. N=1 falls through to single-GPU path.
    if (resolved_strategy == BatchStrategy::ShardPlot && device_ids.size() > 1) {
        BatchResult r = run_batch_sharded(entries, opts, device_ids, t_start, total, prior);
        r.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        as_single_worker(r, device_ids[0]);  // the team plots as one worker
        return r;
    }

    if (resolved_strategy == BatchStrategy::PipelinePlot) {
        BatchResult r = run_batch_pipeline_plot(entries, opts, device_ids, t_start, total, prior);
        r.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        as_single_worker(r, device_ids.empty() ? kDefaultGpuId : device_ids[0]);
        return r;
    }

    // Fast path: zero-config default or one explicit id. Runs on the
    // caller thread — identical control flow to pre-multi-GPU except
    // for the optional thread-local device bind at the top of the
    // slice.
    // The live memory gate, shared by every CPU worker. Re-asks at each plot
    // boundary what the start-of-batch gate could only ask once — see
    // CpuMemoryGate. Only built when there is a CPU worker to gate, and skipped
    // whenever a CPU worker can take a member.
    auto make_cpu_gate = [&]()
        -> std::unique_ptr<CpuMemoryGate> {
        if (cpu_workers_placed == 0) return nullptr;
        auto const ceiling = std::min<uint64_t>(INT64_MAX, cpu_budget_ceiling(opts, pool_k, pool_strength, gpus));
        auto const available = host_free_bytes_now();
        auto const physical = cpu_budget_bytes(available, INT64_MAX, gpus);
        return std::make_unique<CpuMemoryGate>(cpu_worker_peak_bytes(pool_k, pool_strength), physical, ceiling, available);
    };
    auto run_selected_cpus = [&] {
        auto cpu_opts = requested;
        cpu_opts.device_ids.clear();
        cpu_opts.devices_specified = true;
        cpu_opts.use_all_devices = false;
        return run_batch_shape(entries, cpu_opts, t_start, total, prior);
    };

    if (device_ids.size() <= 1) {
        int const dev = device_ids.empty() ? kDefaultGpuId : device_ids[0];
        BatchProgress live(1, total, prior);
        live.cpu_gate = make_cpu_gate();
        BatchResult r;
        try { r = run_batch_slice(entries, opts, dev, 0, live, nullptr, &t_start); }
        catch (std::exception const& e) {
            // CPU workers may have been trimmed to fund this GPU. Until a
            // row is claimed they can be re-admitted with its budget released.
            if (is_cpu_device(dev) || live.workers[0].work_start.load()) throw;
            if (!opts.cpu_selected()) throw BatchGpuUnavailable(e.what());
            std::fprintf(stderr, "[batch] device dropped — %s: %s\n", device_label(dev).c_str(), e.what());
            return run_selected_cpus();
        }
        r.total_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        as_single_worker(r, dev);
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

    std::atomic<std::size_t> next_idx{0};
    // Shared progress state for --progress on multi-device runs. The emitted
    // "N/M done" line is aggregate across workers — not the per-worker slice it'd
    // otherwise reflect — and the ETA reads each worker's OWN rate and in-flight
    // count out of here, because a work-queue's last plots are held by specific
    // workers and no batch-wide mean can price that drain.
    BatchProgress live(N, total, prior);
    for (size_t i = 0; i < N; ++i) live.workers[i].label = labels[i];

    // Only a GPU peer is worth yielding to — see the nice call in the CPU branch
    // of run_batch_slice. Everything in this list that is not the CPU is a GPU
    // (the default-selector sentinel never reaches the multi-device path).
    live.gpu_peer_present =
        std::any_of(device_ids.begin(), device_ids.end(),
                    [](int id) { return !is_cpu_device(id); });

    const double scale = plot_work_scale(entries[0].k, entries[0].strength);
    for (std::size_t i = 0; i < N && i < live.worker_prior_s.size(); ++i) {
        live.worker_prior_s[i] = is_cpu_device(device_ids[i])
                                     ? cpu_plot_seconds_prior(scale)
                                     : kGpuPlotSecondsPrior * scale;
    }

    live.cpu_gate = make_cpu_gate();
    // Reserve each GPU's selected tier before dividing spare RAM. Equal total
    // shares can starve one tier while its lighter peer has unused headroom.
    auto const cpu_bytes = cpu_workers_placed * cpu_worker_peak_bytes(pool_k, pool_strength);
    auto const shares = gpus.shares(device_ids, gpu_worker_budget(opts, cpu_bytes));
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
    // count stayed the knee (cpu_worker_auto_count under adaptive); the governor
    // decides how many of those workers actually run.
    if (pos2gpu::plot_runtime_options().adaptive_cpu && live.gpu_peer_present) {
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
    for (size_t i = 0; i < N; ++i) {
        workers.emplace_back([&, i]() {
            {
                std::lock_guard lock(startup_mutex);
                if (!team_ready) return;
            }
            try {
                per_worker[i] = run_batch_slice(
                    entries, opts, device_ids[i],
                    static_cast<int>(i), live, &next_idx, &t_start);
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
            live.workers[i].available.store(false, std::memory_order_relaxed);
            live.rate_changed.notify_all();
        });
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
    if (std::all_of(admission_refusals.begin(), admission_refusals.end(),
                    [](auto const& ep) { return bool(ep); })) {
        if (opts.cpu_selected() && !cpu_workers_placed) return run_selected_cpus();
        std::rethrow_exception(admission_refusals.front());
    }

    BatchResult agg;
    agg.workers.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        if (admission_refusals[i]) continue;
        BatchResult const& r = per_worker[i];
        agg.lost_gpu_devices.insert(r.lost_gpu_devices.begin(), r.lost_gpu_devices.end());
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
        w.pipeline           = r.pipeline;
        agg.workers.push_back(std::move(w));
    }
    std::sort(agg.completion_seconds.begin(), agg.completion_seconds.end());
    agg.total_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_start).count();
    return agg;
}

} // namespace pos2gpu
