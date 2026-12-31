// Shared CPU admission for SYCL and native CUDA batches.
#pragma once
#include "gpu/DeviceIds.hpp"
#include "host/BatchPlotter.hpp"
#include "host/BatchWorkerRates.hpp"
#include "host/CpuWorkerPlan.hpp"
#include "host/HostMemory.hpp"
#include "host/PlotRuntimeOptions.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#ifdef __linux__
#include <unistd.h>
#endif

namespace pos2gpu {

inline std::uint64_t self_rss_bytes()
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
    return 0;  // Keep the start-of-batch budget when RSS is unavailable.
#endif
}

inline std::optional<std::uint64_t> host_free_bytes_now()
{
    auto const memory = group_grow::profile_detail::memory_bound();
    return memory.observed ? std::optional(memory.available) : std::nullopt;
}

// Pinned buffers, fragments and FSE scratch measured at k22, k26 and
// k28 on a discrete GPU. The fixed part includes the context and binary.
// Grouped publication also needs boundaries, sizes and an index per chunk.
inline uint64_t gpu_worker_host_peak_bytes(int k)
{
    constexpr double bytes_per_entry = 20.07;
    constexpr uint64_t fixed_bytes = uint64_t{262} << 20;
    auto const entries = uint64_t{1} << k;
    return uint64_t(bytes_per_entry * entries) + fixed_bytes + 32 * plot_format::chunk_count(k);
}

struct GpuHostReservations {
    std::map<int, uint64_t> floors, temp_limits;
    uint64_t host_reserve = 0;
    uint64_t minimum = 0, physical = 0;
    void admit(int id, uint64_t floor, int k, uint64_t shared_device = 0) {
        floors.emplace(id, floor);
        minimum += floor;
        // On a shared adapter, charge the device allocation once, in
        // addition to the host working set or the higher tier floor.
        physical += std::max(floor, shared_device + gpu_worker_host_peak_bytes(k));
    }
    uint64_t budget(BatchOptions const& opts, size_t writers, size_t jobs, uint64_t assigned,
                    std::optional<uint64_t> available = host_free_bytes_now()) const {
        auto room = available.value_or(UINT64_MAX);
        if (available) {
            room -= std::min(room, host_reserve);
            room -= std::min(room, opts.benchmark_output.bytes(writers, jobs));
        }
        if (opts.has_max_host_ram && opts.max_host_ram) room = std::min(room, opts.max_host_ram);
        return room - std::min(room, assigned);
    }
    std::map<int, uint64_t> shares(std::span<int const> devices, uint64_t budget) const {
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

inline std::vector<int> admit_gpu_host_floors(std::vector<int> const& device_ids,
    std::map<int, uint64_t> const& host_floors, BatchOptions const& opts, int k, size_t jobs,
    GpuHostReservations& gpus, std::vector<std::string>* rejected,
    std::map<int, uint64_t> const& device_ram = {})
{
    if (host_floors.empty()) return device_ids;
    auto const available = host_free_bytes_now();
    auto const first = gpus.budget(opts, 1, jobs, 0, available);
    bool const minimum = opts.has_max_host_ram && !opts.max_host_ram;
    std::vector<int> admitted;
    bool const fallback = !opts.cpu_selected() && std::none_of(device_ids.begin(), device_ids.end(),
        [&](int id) { return !host_floors.contains(id) || host_floors.at(id) <= first; });
    for (int id : device_ids) {
        auto it = host_floors.find(id);
        if (it == host_floors.end()) { admitted.push_back(id); continue; }
        auto const writers = admitted.size() + 1;
        auto const budget = gpus.budget(opts, writers, jobs, gpus.minimum, available);
        // A GPU-only request with no fit runs its first device alone for
        // the detailed allocation error.
        if (writers > opts.benchmark_output.writer_limit) {
            if (rejected) rejected->push_back(device_label(id) + ": insufficient room for another RAM-disk output");
        } else if ((fallback && id == device_ids.front()) || (it->second <= budget && (!minimum || gpus.floors.empty()))) {
            gpus.admit(id, it->second, k, device_ram.empty() ? 0 : device_ram.at(id));
            admitted.push_back(id);
        } else if (rejected) {
            rejected->push_back(device_label(id) + ": selected tier needs at least " +
                std::to_string(it->second) + " host bytes; remaining budget " + std::to_string(budget) +
                (minimum ? " (--max-host-ram min admits one GPU)" : ""));
        }
    }
    return admitted;
}

inline uint64_t cpu_budget_ceiling(BatchOptions const& opts, int k, int strength, GpuHostReservations const& gpus)
{
    if (!opts.has_max_host_ram) return INT64_MAX;
    // "min" admits just one producer at its smallest supported layout.
    if (!opts.max_host_ram) return gpus.floors.empty() ? cpu::minimum_streaming_bytes(k, strength) : 0;
    return opts.max_host_ram - std::min(opts.max_host_ram, gpus.minimum);
}

inline uint64_t cpu_budget_bytes(std::optional<uint64_t> available, uint64_t ceiling, uint64_t held, uint64_t gpu_physical)
{
    if (!available) return ceiling;
    auto usable = *available - std::min(*available, held);
    // Leave the smaller of 1 GiB and one eighth of usable RAM for
    // changes between the available-memory sample and allocation.
    auto const reserve = std::min(uint64_t{1} << 30, usable / 8) + gpu_physical;
    return std::min(ceiling, usable - std::min(usable, reserve));
}

inline uint64_t cpu_budget_bytes(std::optional<uint64_t> available, uint64_t ceiling, GpuHostReservations const& gpus)
{
    auto const held = gpus.floors.empty() ? plot_runtime_options().reserve_ram : gpus.host_reserve;
    return cpu_budget_bytes(available, ceiling, held, gpus.physical);
}

// The request is per node. CPU quotas and RAM apply across all nodes.
inline int cpu_workers_that_fit(BatchOptions const& opts, int k, int strength, GpuHostReservations const& gpus,
    std::vector<NumaNode> const& nodes, size_t jobs, cpu::BatchTeam& team, std::string* note)
{
    team = {};
    int const asked = opts.cpu_workers;
    if (asked == 0 || nodes.empty()) return 0;  // --cpu-workers 0, or no CPU selected

    bool const is_auto = (asked == kCpuWorkersAuto);
    bool const is_max  = (asked == kCpuWorkersMax);
    if (asked < 0 && !is_auto && !is_max) return 0;  // unknown sentinel: be safe

    unsigned const host_cores = std::max(1u, available_cpu_threads());
    auto const gpu_count = gpus.floors.size();
    bool const gpu_peer = gpu_count > 0;
    std::vector<unsigned> node_limits;
    unsigned automatic_limit = 0;
    uint64_t total = 0;
    for (auto const& node : nodes) {
        auto const cores = node.cpus.empty() ? host_cores : std::min(host_cores, unsigned(node.cpus.size()));
        unsigned const automatic = cpu::automatic_workers(k, cores, gpu_peer, plot_runtime_options().adaptive_cpu);
        automatic_limit += automatic;
        node_limits.push_back(is_auto ? automatic : is_max ? cores : std::min(cores, unsigned(asked)));
        total += node_limits.back();
    }
    auto const concurrency = host_cores;
    auto const& output = opts.benchmark_output;
    auto const slots = cpu::benchmark_cpu_limit(jobs, output.plots_per_worker, gpu_count);
    if (!output.plots_per_worker && opts.has_max_host_ram && !opts.max_host_ram) jobs = std::min<size_t>(jobs, 1);
    auto const available = host_free_bytes_now();
    if (!available && !opts.has_max_host_ram && is_max) jobs = std::min<size_t>(jobs, automatic_limit);
    auto const target = std::min<uint64_t>({total, concurrency, jobs, slots});
    auto const ceiling = cpu_budget_ceiling(opts, k, strength, gpus);
    auto const physical = cpu_budget_bytes(available, INT64_MAX, gpus);
    auto const budget = std::min(physical, ceiling);
    if (output.plots_per_worker)
        team = cpu::plan_benchmark_workers(k, strength, nodes, node_limits, host_cores, jobs, budget,
                                           output, gpu_count, is_auto, physical);
    else
        team = cpu::plan_batch_workers(k, strength, nodes, node_limits, host_cores, jobs, budget, is_auto, slots);
    auto const fits = team.workers.size();
    auto const minimum = cpu::minimum_streaming_bytes(k, strength);

    auto gib = [](std::uint64_t b) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f",
                      static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
        return std::string(buf);
    };

    if (note) {
        auto const host = available ? ", host has " + gib(*available) + " GiB available" : ", available host RAM unknown";
        auto const writers = gpu_count + (slots ? std::max<size_t>(fits, 1) : 0);
        auto const files = output.bytes(writers, jobs);
        auto reserves = [&](std::string& s) {
            if (opts.has_max_host_ram) s += ", --max-host-ram " + cpu::ram_setting(opts.max_host_ram);
            if (gpu_count > 0) {
                s += ", " + std::to_string(gpu_count) + " GPU worker" +
                     (gpu_count == 1 ? " reserves " : "s reserve ") +
                     gib(gpus.physical) + " GiB";
            }
            if (std::uint64_t const held = plot_runtime_options().reserve_ram; held > 0) {
                s += ", " + gib(held) + " GiB kept back (--reserve-ram)";
            }
            if (files) {
                auto const size = files < (uint64_t{1} << 30) ?
                    std::to_string(files >> 20) + " MiB" : gib(files) + " GiB";
                s += ", " + size + " estimated for RAM-disk output";
            }
        };

        std::string detail;
        if (fits) {
            auto const lanes = team.lanes;
            detail = std::to_string(fits) + " CPU worker" + (fits == 1 ? "" : "s") +
                " sharing " + std::to_string(lanes) + " CPU lane" + (lanes == 1 ? "" : "s") +
                ", " + gib(team.bytes) + " GiB total at k=" + std::to_string(k);
            detail += cpu::batch_replay_note(k, strength, team);
            if (fits < target) {
                if (writers == output.writer_limit)
                    detail += " (room for " + std::to_string(writers) + " RAM-disk output" +
                        (writers == 1 ? "" : "s") + " at once)";
                else if (is_auto && fits < std::min(budget, physical - std::min(physical, files)) / minimum)
                    detail += " (auto expects this job to finish sooner with fewer workers)";
                else
                    detail += " (RAM fits " + std::to_string(fits) + " of " + std::to_string(target) + " workers)";
            }
            if (is_auto && gpu_peer && pos2gpu::plot_runtime_options().adaptive_cpu)
                detail += " — active count follows GPU throughput";
        } else if (!slots) {
            detail = "the benchmark queue is already covered by GPU workers";
        } else {
            detail = cpu::insufficient_batch_ram(k, minimum, opts.has_max_host_ram ? opts.max_host_ram : 0, gpu_peer);
            if (files && budget >= minimum)
                detail += ". Use -o with a disk directory to leave more RAM for plotting";
        }
        if (!note->empty()) *note += "; ";
        *note += detail + host;
        reserves(*note);
        if (total > concurrency)
            *note += "; process CPU capacity limits the job to " + std::to_string(concurrency) + " CPU worker(s)";
    }
    return fits;
}

// Reserve lanes and bytes together so concurrent starters cannot spend the
// same headroom. Changes in available memory plus our RSS measure external
// pressure without charging our own allocations twice. The startup plan
// reserves the GPU share and each CPU worker's planned table layout.
class CpuMemoryGate {
public:
    using AvailableMemory = std::function<std::optional<uint64_t>()>;

    CpuMemoryGate(unsigned k, unsigned strength, std::uint64_t physical_at_start, std::uint64_t ceiling,
                  uint64_t planned, std::optional<std::uint64_t> available, std::function<unsigned()> cpu_limit,
                  size_t gpu_workers = 0, AvailableMemory available_now = host_free_bytes_now,
                  GpuHostReservations const& gpus = {})
        : k_(k), strength_(strength), minimum_(cpu::minimum_streaming_bytes(k, strength))
        , cpu_limit_(std::move(cpu_limit)), available_now_(std::move(available_now))
        , gpu_workers_(gpu_workers), gpu_host_reserve_(gpus.host_reserve), gpu_physical_(gpus.physical)
        , physical_at_start_(physical_at_start)
        , cpu_only_ceiling_(ceiling), ceiling_(gpu_workers ? std::min(planned, ceiling) : ceiling), waiting_(planned)
    {
        if (available) {
            baseline_available_ = *available;
            baseline_rss_ = self_rss_bytes();
            // RAM can fall between planning and binding. A grant clamped
            // to zero loses the shortfall against the host and GPU reserves.
            refresh_budget_ = physical_at_start_ < minimum_;
        } else if (!gpu_workers_) {
            // Establish the CPU-only baseline when the probe recovers.
            refresh_budget_ = true;
        }
    }

    // Wait before claiming a member. Poll for returning memory and stop
    // when the queue drains, even if another worker holds the last grant.
    std::pair<unsigned, uint64_t> acquire(cpu::BatchWorker const& worker, char const* who, bool quiet,
                                          std::function<bool()> const& still_wanted,
                                          std::atomic<bool>* available = nullptr)
    {
        using clock = std::chrono::steady_clock;
        std::unique_lock<std::mutex> lk(m_);
        bool                          announced = false;
        std::optional<clock::time_point> starved_since;
        auto wait = [&] {
            // A worker parked on RAM or a reduced CPU quota cannot take
            // the tail from another worker, even if it has a measured rate.
            if (available) available->store(false, std::memory_order_relaxed);
            cv_.wait_for(lk, std::chrono::seconds(1));
            return !still_wanted || still_wanted();
        };

        for (;;) {
            // A reduced quota applies to the whole team. Also let the
            // current CPU plots finish before sampling a CPU-only baseline.
            auto const limit = cpu_limit_();
            auto const free_now = active_lanes_ < limit ? available_now_() : std::nullopt;
            if (active_lanes_ >= limit || (drain_for_refresh_ && free_now)) {
                if (still_wanted && !still_wanted()) return {};
                starved_since.reset();
                if (!wait()) return {};
                continue;
            }
            auto const lanes = std::min(worker.lanes, limit - active_lanes_);
            auto const budget = budget_now_locked(free_now);
            auto const spare = cpu::batch_worker_allowance(worker, waiting_, budget, committed_);
            auto const grant = cpu::streaming_grant(k_, strength_, lanes, spare);
            if (grant.second <= spare) {
                active_lanes_ += grant.first;
                committed_ += grant.second;
                waiting_ -= worker.bytes;
                ++holders_;
                if (announced && !quiet) {
                    std::fprintf(stderr, "%s resumed — memory came back\n", who);
                }
                return grant;
            }

            // Nothing left to plot (or we are being cancelled)? Then stop waiting
            // for the memory to plot it with.
            if (still_wanted && !still_wanted()) return {};

            if (!announced && !quiet) {
                announced = true;
                std::fprintf(stderr,
                    "%s waiting for memory: its next plot needs %.1f GiB, this worker "
                    "has %.1f GiB to spare",
                    who, gib(minimum_), gib(spare));
                if (holders_ > 0) {
                    std::fprintf(stderr,
                        " (%d peer%s plotting)\n", holders_, holders_ == 1 ? "" : "s");
                } else {
                    std::fprintf(stderr,
                        " and no other CPU worker is active. Waiting up to %lld s "
                        "for memory to become available.\n",
                        static_cast<long long>(grace_.count()));
                }
            }

            auto const now = clock::now();
            if (holders_ == 0) {
                if (!starved_since) {
                    starved_since = now;
                } else if (now - *starved_since > grace_) {
                    if (!gpu_workers_)
                        throw std::runtime_error("CPU worker: insufficient host RAM for one CPU lane after waiting five minutes. "
                                                 "Free memory and resume the batch.");
                    std::fprintf(stderr,
                        "%s retiring: one CPU lane needs %.1f GiB (%.1f GiB available). GPU workers continue.\n",
                        who, gib(minimum_), gib(budget));
                    return {};
                }
            } else {
                starved_since.reset();  // a peer is running; it WILL free memory
            }

            if (!wait()) return {};
        }
    }

    void release(std::pair<unsigned, uint64_t> grant, uint64_t reservation)
    {
        {
            std::lock_guard<std::mutex> lk(m_);
            active_lanes_ -= grant.first;
            committed_ -= grant.second;
            waiting_ += reservation;
            if (holders_ > 0) --holders_;
            // After the first completion, prevent overlapping renewals
            // from postponing the new baseline for the entire job.
            drain_for_refresh_ = refresh_budget_ && holders_ > 0;
        }
        cv_.notify_all();  // a waiter can now re-ask
    }

    // A worker leaving the queue has already returned its lease. Its
    // reservation can now save passes on the remaining workers' plots.
    void retire(cpu::BatchWorker const& worker)
    {
        {
            std::lock_guard<std::mutex> lk(m_);
            waiting_ -= worker.bytes;
        }
        cv_.notify_all();
    }

    // Setup failures also retire a GPU. Keep the shared reservation until
    // the last GPU and its writer have both left the queue.
    void retire_gpu()
    {
        {
            std::lock_guard lock(m_);
            if (--gpu_workers_) return;
            refresh_budget_ = true;
        }
        cv_.notify_all();
    }

    bool gpu_active() const
    {
        std::lock_guard lock(m_);
        return gpu_workers_ != 0;
    }

private:
    static double gib(std::uint64_t b)
    {
        return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0);
    }

    uint64_t budget_now_locked(std::optional<uint64_t> free_now)
    {
        // Only a missing observation permits using the original allowance.
        if (!free_now) return std::min(ceiling_, physical_at_start_);
        if (!*free_now) return 0;
        auto const rss_now = self_rss_bytes();
        // Reprice a short or missed startup reading, or sample actual free
        // memory after GPU teardown. Wait for CPU leases to end so their
        // working sets cannot be charged twice.
        if (refresh_budget_ && !holders_) {
            if (gpu_workers_) {
                // GPU setup may already have spent some of its reservation.
                // Credit only observed RSS growth up to that reservation.
                auto const growth = baseline_rss_ ? rss_now - std::min(rss_now, baseline_rss_) : 0;
                physical_at_start_ = cpu_budget_bytes(*free_now + std::min(growth, gpu_physical_),
                                                      INT64_MAX, gpu_host_reserve_, gpu_physical_);
            } else {
                physical_at_start_ = cpu_budget_bytes(free_now, INT64_MAX, {});
            }
            if (physical_at_start_ < minimum_) return std::min(physical_at_start_, ceiling_);
            baseline_available_ = *free_now;
            baseline_rss_ = rss_now;
            if (!gpu_workers_) ceiling_ = cpu_only_ceiling_;
            refresh_budget_ = false;
        }
        if (!baseline_rss_ || !rss_now) {
            // Without an RSS baseline we cannot tell which GPU buffers
            // have been allocated. Keep their share until the last GPU exits.
            auto const cap = std::min(ceiling_, physical_at_start_);
            if (gpu_workers_) return cpu_budget_bytes(free_now, cap, gpu_host_reserve_, gpu_physical_);
            return cpu_budget_bytes(free_now, cap, {});
        }
        // External allocations consume physical headroom before they touch an
        // explicit process ceiling, including a one-worker "min" allowance.
        return cpu::live_worker_budget(physical_at_start_, ceiling_, baseline_available_ + baseline_rss_, *free_now + rss_now);
    }

    // Only count continuous pressure with no active CPU workers.
    static std::chrono::seconds grace_seconds()
    {
        return std::chrono::seconds(300);
    }

    unsigned const             k_, strength_;
    std::uint64_t const        minimum_;
    std::function<unsigned()>  cpu_limit_;
    AvailableMemory            available_now_;
    unsigned                   active_lanes_ = 0;
    size_t                     gpu_workers_;
    uint64_t const             gpu_host_reserve_, gpu_physical_;
    bool                       refresh_budget_ = false;
    bool                       drain_for_refresh_ = false;
    std::uint64_t              physical_at_start_;
    std::uint64_t const        cpu_only_ceiling_;
    std::uint64_t              ceiling_;
    std::uint64_t              waiting_;  // planned bytes for workers without a grant
    std::uint64_t              baseline_available_ = 0, baseline_rss_ = 0;
    std::chrono::seconds const grace_ = grace_seconds();
    std::uint64_t              committed_ = 0;  // bytes promised to admitted workers
    int                        holders_   = 0;  // CPU workers currently plotting
    mutable std::mutex         m_;
    std::condition_variable    cv_;
};

// Releases on every path out of the loop body — including the throw.
class CpuMemoryLease {
public:
    CpuMemoryLease(CpuMemoryGate* gate, cpu::BatchWorker const& worker, std::pair<unsigned, uint64_t> grant)
        : grant_(grant), reservation_(worker.bytes), gate_(gate) {}
    CpuMemoryLease(CpuMemoryLease const&) = delete;
    CpuMemoryLease& operator=(CpuMemoryLease const&) = delete;
    ~CpuMemoryLease() { if (grant_.second) gate_->release(grant_, reservation_); }

private:
    std::pair<unsigned, uint64_t> grant_;
    uint64_t reservation_;
    CpuMemoryGate* gate_ = nullptr;
};

// Bind the placement used to divide RAM before starting any worker.
// The gate holds CPUs to their planned share while GPUs own the rest.
inline std::unique_ptr<CpuMemoryGate> bind_batch_workers(BatchOptions const& opts, int k, int strength, size_t jobs,
    GpuHostReservations const& gpus, cpu::BatchTeam& cpus, std::span<int const> devices, std::span<LiveWorker> workers,
    CpuMemoryGate::AvailableMemory available_now = host_free_bytes_now)
{
    if (workers.size() == 1 && cpus.workers.empty()) {
        // A lone GPU can skip tier probing. It still shares physical RAM
        // with the output, including files retained after a team shrinks.
        if (opts.benchmark_output.ram_per_file)
            workers.front().gpu_host_share = gpus.budget(opts, 1, jobs, 0, available_now());
        return nullptr;
    }
    auto const available = available_now();
    if (!gpus.floors.empty()) {
        // Reserve each GPU's selected tier before dividing spare RAM.
        auto const shares = gpus.shares(devices, gpus.budget(opts, workers.size(), jobs, cpus.bytes, available));
        for (size_t i = 0; i < devices.size(); ++i) {
            auto const it = shares.find(devices[i]);
            if (it != shares.end()) workers[i].gpu_host_share = it->second;
        }
    }
    if (cpus.workers.empty()) return nullptr;
    // Do not let the first worker spend memory set aside for future files.
    auto const ceiling = std::min<uint64_t>(opts.benchmark_output.ram_per_file ? cpus.bytes : INT64_MAX,
                                            cpu_budget_ceiling(opts, k, strength, {}));
    auto const physical = cpu_budget_bytes(available, INT64_MAX, gpus);
    size_t index = 0;
    for (size_t i = 0; i < devices.size(); ++i)
        if (is_cpu_device(devices[i])) workers[i].cpu_worker = std::move(cpus.workers.at(index++));
    // Each worker pins itself to a subset of the original affinity. Recheck
    // the shared quota against the planned team width.
    return std::make_unique<CpuMemoryGate>(k, strength, physical, ceiling, cpus.bytes, available,
        [lanes = cpus.lanes] { return group_grow::profile_detail::cgroup_cpu_limit(lanes); }, devices.size() - index,
        std::move(available_now), gpus);
}

} // namespace pos2gpu
