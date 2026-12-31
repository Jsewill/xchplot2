// Batch admission, worker timelines and live progress. The CLI derives
// benchmark rates from completed timelines in tools/xchplot2/bench_stats.hpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pos2gpu {

// RAM disks share physical memory with the plotters, but their files
// are outside the process cap. Only --keep retains the whole queue.
struct BenchmarkOutput {
    size_t plots_per_worker = 0;
    uint64_t ram_per_file = 0;
    bool keep = false;
    size_t writer_limit = SIZE_MAX;

    size_t queue_size(size_t writers, size_t jobs) const
    {
        if (jobs != SIZE_MAX || !plots_per_worker) return jobs;
        if (writers > SIZE_MAX / plots_per_worker)
            throw std::invalid_argument("benchmark queue size exceeds the supported range");
        return writers * plots_per_worker;
    }

    uint64_t bytes(size_t writers, size_t jobs) const
    {
        if (!ram_per_file) return 0;
        auto const queue = queue_size(writers, jobs);
        auto const files = keep ? queue : std::min(writers, queue);
        return files > UINT64_MAX / ram_per_file ? UINT64_MAX : files * ram_per_file;
    }
};

// CPU and replay workers write their own files. A GPU with a dedicated
// consumer can generate the next member during the previous write.
struct PlotStageTimes {
    double generation = 0, sort = 0, compression = 0, publication = 0, slot_wait = 0, transfer_wait = 0;
    double writer() const { return sort + compression + publication; }
    double seconds_per_plot(bool sequential) const {
        return sequential ? generation + writer() : std::max(generation, writer());
    }
};

// Placement and thread limits can reduce either team after admission.
struct CpuLaneCounts {
    unsigned generation = 0, sort = 0;
    auto operator<=>(CpuLaneCounts const&) const = default;
};

// One worker's timeline. Offsets are seconds from the RUN's epoch, shared by
// every worker in the batch (run_batch hands the same steady_clock origin to
// each slice). Offsets taken from a per-worker epoch cannot be compared across
// workers and must never be passed here — that skew is invisible in the output
// and silently corrupts every cross-worker window below.
struct WorkerTimeline {
    int device_id = -1;  // kDefaultGpuId / kCpuDeviceId / 0..N-1
    // When this worker began its first plot — i.e. after its device init and
    // pool construction. Only consulted with --warmup 0; otherwise a warmup
    // completion is the epoch and init is excluded by construction.
    double work_start_seconds = 0.0;
    std::vector<double> completion_seconds;  // ascending, one per finished plot
    // The recorded pipeline can be a pool ("pool" or "pooled"), a streaming
    // tier, a replay layout or "cpu". Empty when a strategy did not record one.
    //
    // This exists so a caller that runs two passes can tell whether it compared
    // like with like. The tier is chosen per worker from free VRAM at the
    // moment that worker starts, so two passes of the same binary on the same
    // idle card can legitimately run different pipelines — and their wall times
    // are then not comparable, however carefully everything else was matched.
    // bench's --compute-only A/B is exactly that shape.
    std::string pipeline;
    std::vector<PlotStageTimes> stages = {};  // Same order as completion_seconds when requested.
    // A cooperative team publishes one timeline. Keep device_id as its
    // scheduling key and list the GPUs that actually shared the work.
    // The strategy alone does not identify a repeatable streaming tier.
    std::vector<int> team_devices = {};
    std::string team_strategy = {};
    // Keep the public "cpu" pipeline even when a change in the CPU
    // grant changes the table layout or number of generation passes.
    struct CpuGrant {
        unsigned lanes = 0;
        std::uint64_t bytes = 0;
        CpuLaneCounts used{lanes, lanes};
        auto operator<=>(CpuGrant const&) const = default;
    };
    CpuGrant cpu_grant{};  // Empty for an unknown or varying grant.

    bool replays() const
    {
        return pipeline == "tiny-replay" || pipeline.starts_with("tiny-replay-");
    }
    bool synchronous() const { return pipeline == "cpu" || replays(); }
};

// Each worker must finish its in-flight plots. Only unclaimed plots can
// move to the next free worker. The last completion sets the live ETA,
// even when the worker left holding the last plot is much slower.
struct WorkerLive {
    double      s_per_plot = 0.0;  // observed; <= 0 means "no estimate yet"
    double      last_done  = 0.0;  // run-epoch seconds of its latest completion
    std::size_t in_flight  = 0;    // pulled off the queue, not yet retired
    double      busy_since = 0.0;  // when an idle worker claimed its first outstanding plot
    bool        available  = true; // can still claim queued plots

    double available_at(double now) const
    {
        if (!in_flight) return now;
        double const base = std::max({last_done, busy_since, now - s_per_plot});
        return base + static_cast<double>(in_flight) * s_per_plot;
    }

    // Only whole, previously unclaimed plots completed by the deadline count.
    std::size_t queued_by(double now, double deadline, std::size_t limit) const
    {
        if (!available || !(s_per_plot > 0.0) || !limit) return 0;
        double const count = std::floor((deadline - available_at(now)) / s_per_plot);
        if (count <= 0.0) return 0;
        return count >= static_cast<double>(limit) ? limit : static_cast<std::size_t>(count);
    }
};

inline constexpr double eta_resolution = 1e-6;

struct EtaEstimate {
    double seconds = 0.0;
    // An unrated worker holds a plot. Once the remaining work is assigned,
    // the measured workers' commitments give a floor for the drain.
    bool lower_bound = false;
    // A resume can retire existing files before any worker has a rate.
    // Once every file is accounted for, zero is a valid time remaining.
    bool valid = false;
};

// Time from `now` (run-epoch seconds) until the last worker retires the last
// plot. Zero when there is nothing left to do.
inline EtaEstimate estimate_eta_seconds(std::vector<WorkerLive> const& live,
                                        std::size_t unclaimed,
                                        double now)
{
    EtaEstimate out;

    double finish = now;
    double hi = std::numeric_limits<double>::max();
    bool unrated_available = false;
    for (auto const& l : live) {
        if (!(l.s_per_plot > 0.0)) {
            if (l.in_flight > 0) out.lower_bound = true;
            unrated_available |= l.available;
            continue;
        }
        double const available = l.available_at(now);
        finish = std::max(finish, available);
        if (l.available)
            hi = std::min(hi, available + static_cast<double>(unclaimed) * l.s_per_plot);
    }
    if (unclaimed == 0) {
        out.seconds = std::max(0.0, finish - now);
        out.valid = !out.lower_bound || out.seconds > 0.0;
        return out;
    }
    // A first plot can delay the drain, but its worker might also finish
    // soon and help clear the queue. Wait for a rate before claiming a floor.
    if (out.lower_bound && unrated_available) return {};
    if (hi == std::numeric_limits<double>::max()) return out;

    // Queued work: handing each entry to the earliest-free worker means the LAST
    // queued entry lands at the `unclaimed`-th smallest free slot across all
    // workers, where worker i's free slots are base_i + (committed_i + j)*s_i for
    // j >= 1. Binary-search for that instant rather than simulating the handout
    // one entry at a time: a manifest can hold 100k entries and this runs once
    // per completion, so the simulation would be quadratic in the batch size.
    auto free_slots_by = [&](double t) -> std::size_t {
        std::size_t n = 0;
        for (auto const& w : live) {
            n += w.queued_by(now, t, unclaimed - n);
            if (n == unclaimed) break;
        }
        return n;
    };

    // Upper bound: whichever single worker could absorb every queued entry
    // soonest on its own necessarily has them all done by then.
    double lo = now;
    for (int it = 0; it < 100 && (hi - lo) > eta_resolution; ++it) {
        double const mid = lo + 0.5 * (hi - lo);
        if (free_slots_by(mid) >= unclaimed) hi = mid;
        else                                 lo = mid;
    }
    out.seconds = std::max(0.0, std::max(finish, hi) - now);
    out.valid = true;
    return out;
}

} // namespace pos2gpu
