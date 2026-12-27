// Batch worker progress and adaptive CPU admission. Keep the policy usable
// without device initialization so a failed GPU can be retired during setup.
#pragma once

#include "host/CpuWorkerPlan.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pos2gpu {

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
inline int cpu_target_for_gpu_rate(double s_gpu_seconds)
{
    if (s_gpu_seconds <= 0.0) return 1;   // no rate yet — the safe opt-in floor
    if (s_gpu_seconds < 7.0)  return 1;   // fast GPU: 6.86 measured n*=1
    if (s_gpu_seconds < 8.0)  return 2;   // crossover ramp (interpolated)
    if (s_gpu_seconds < 9.0)  return 3;   // crossover ramp (interpolated)
    return 4;                             // slow GPU: 9.45-9.50 measured n*=4
}

struct LiveWorker {
    std::atomic<bool> available{true};
    std::atomic<std::size_t> written{0};
    std::atomic<std::size_t> in_flight{0};  // pulled off the queue, not retired
    std::atomic<double>      busy_since{0.0};
    std::atomic<double>      work_start{0.0};
    std::atomic<double>      first_done{0.0};
    std::atomic<double>      last_done{0.0};
    cpu::BatchWorker         cpu_worker{};
    std::optional<uint64_t>  gpu_host_share;
    uint64_t gpu_temp_share = UINT64_MAX;

    // What to call this worker in a log line — "gpu0", "cpu#1". Written by
    // run_batch before any worker thread exists, read-only thereafter (the
    // vector is sized once and never resized, so no reallocation can race a
    // reader). Empty on the single-worker fast path, which keeps its historical
    // device-derived prefix.
    std::string label;
};

// Keep the ticket check, dashboard update and terminal write in order.
// A worker overtaken before it starts painting must leave the cursor alone.
class BatchProgressDisplay {
public:
    std::unique_lock<std::mutex> begin_paint(std::optional<std::size_t> ticket)
    {
        std::unique_lock lock(mutex_);
        // A dashboard refresh when a worker claims a row does not consume
        // a retirement ticket or change the terminal cursor.
        if (ticket) {
            if (*ticket <= painted_ticket_) return {};
            painted_ticket_ = *ticket;
        }
        return lock;
    }

    int painted_lines = 0;  // Cursor rewind for the next multi-worker block.

private:
    std::mutex mutex_;
    std::size_t painted_ticket_ = 0;
};

// Seed the tail guard until each worker has completed two plots. T1
// traverses four keys, T2/T3 each traverse 2^strength keys over 2^k rows.
// Auto can place workers with unequal lane counts and generation passes.
// Keep the existing prior for the fastest CPU and scale its peers by the
// same relative rates used to plan the last completion.
inline void seed_worker_rates(std::vector<LiveWorker> const& workers, std::span<double> prior,
                              unsigned k, unsigned strength, bool automatic)
{
    double const scale = std::ldexp((4.0 + 2.0 * std::ldexp(1.0, strength)) / 12.0, int(k) - 28);
    double fastest = 0;
    for (size_t i = 0; i < workers.size(); ++i) {
        auto const& w = workers[i].cpu_worker;
        if (!w.lanes) continue;
        prior[i] = automatic ? double(cpu::worker_parallelism(k, strength, w.lanes, w.bytes).first) : 1.0;
        fastest = std::max(fastest, prior[i]);
    }
    for (size_t i = 0; i < workers.size(); ++i)
        prior[i] = workers[i].cpu_worker.lanes ? 40.0 * scale * fastest / prior[i] : 3.0 * scale;
}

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
// A parked worker rechecks the rate once per second. A departing GPU wakes
// the waiters immediately so they can finish any remaining rows.
class CpuRateGovernor {
public:
    // gpu_slots / cpu_ordinal index into the same `workers` vector: gpu_slots are
    // the GPU workers whose rate we read; cpu_ordinal[i] is worker i's 0-based
    // rank among CPU workers, or -1 if it is not one.
    CpuRateGovernor(std::vector<LiveWorker>& workers,
                    std::vector<std::size_t>       gpu_slots,
                    std::vector<int>               cpu_ordinal)
        : workers_(workers)
        , gpu_slots_(std::move(gpu_slots))
        , cpu_ordinal_(std::move(cpu_ordinal))
    {
        // A parked CPU cannot take work from a peer at the end of the queue.
        for (std::size_t i = 0; i < workers_.size(); ++i)
            if (cpu_ordinal_[i] >= 0) workers_[i].available.store(false, std::memory_order_relaxed);
    }

    void retire(std::size_t slot)
    {
        {
            std::lock_guard lock(m_);
            workers_[slot].available.store(false, std::memory_order_relaxed);
        }
        cv_.notify_all();
    }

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
            if (ord < target_locked()) {
                workers_[worker_id].available.store(true, std::memory_order_relaxed);
                return true;
            }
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
        bool        gpu_live = false;
        for (std::size_t slot : gpu_slots_) {
            LiveWorker const& w = workers_[slot];
            if (!w.available.load(std::memory_order_relaxed)) continue;
            gpu_live = true;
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
        if (!gpu_live) return static_cast<int>(cpu_ordinal_.size());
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

    std::vector<LiveWorker>&       workers_;
    std::vector<std::size_t> const gpu_slots_;
    std::vector<int> const         cpu_ordinal_;
    std::mutex                     m_;
    std::condition_variable        cv_;
    int                            committed_target_ = 1;  // opt-in floor
};

} // namespace pos2gpu
