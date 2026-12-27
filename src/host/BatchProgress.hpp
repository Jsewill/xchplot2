// Shared progress, timing and claim accounting for the batch strategies.
#pragma once
#include "host/BatchCpuMemory.hpp"
#include "host/BatchPlotter.hpp"
#include "host/BatchWorkerRates.hpp"
#include "host/Cancel.hpp"
#include "host/GroupDashboard.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace pos2gpu {

inline constexpr double kTibBytes = 1024.0 * 1024.0 * 1024.0 * 1024.0;

struct BatchProgress {
    std::vector<LiveWorker>    workers;
    // Retired = written + skipped + failed. It doubles as the ticket counter for the
    // display: each emitting thread prints the value its own fetch_add returned,
    // so two threads can never race to the same total and print it twice. (That
    // is what summing the per-worker counters at print time would allow.)
    //
    // It does NOT by itself stop the line ticking backwards — minting ordered
    // tickets says nothing about the order threads then reach the terminal in.
    // The display holds its own lock through the entire paint.
    std::atomic<std::size_t>   retired{0};
    std::atomic<std::size_t>   written{0};
    std::atomic<std::size_t>   skipped{0};
    std::atomic<std::size_t>   failed{0};
    std::atomic<std::uint64_t> bytes{0};
    std::size_t                total = 0;
    bool                       has_later_shapes;
    double                     prior_write = 0;  // Last publication before this shape's workers started.

    // Each bench pass starts with its own cursor and ticket sequence.
    mutable BatchProgressDisplay display;

    size_t gpu_temp_workers = 1;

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

    BatchProgress(std::size_t worker_count, std::size_t total_entries, BatchResult const& prior,
                  std::size_t shape_entries = 0)
        : workers(worker_count), retired(prior.plots_written + prior.plots_skipped + prior.plots_failed),
          written(prior.plots_written), skipped(prior.plots_skipped), failed(prior.plots_failed),
          bytes(prior.bytes_written), total(total_entries),
          has_later_shapes(shape_entries && retired.load(std::memory_order_relaxed) + shape_entries < total),
          prior_write(prior.completion_seconds.empty() ? 0.0 : prior.completion_seconds.back()),
          worker_prior_s(worker_count, 0.0) {}
};

// Estimate whether faster peers can clear the unclaimed members within one
// member time on this worker. Count peers with at least a 10% time advantage.
// When the estimate depends on unmeasured peers, a positive probe_seconds
// lets the caller wait for completions before making the decision.
inline bool tail_guard_estimate(BatchProgress const& live, int worker_id, std::size_t remaining,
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

inline bool tail_guard_should_retire(BatchProgress& live, int worker_id, std::atomic<std::size_t> const& next,
                                     std::size_t total, std::chrono::steady_clock::time_point epoch, std::string* why,
                                     bool can_probe = true)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    std::unique_lock lock(live.rate_mutex);
    for (;;) {
        const auto claimed = std::min(total, next.load(std::memory_order_relaxed));
        double probe = 0;
        double const now = std::chrono::duration<double>(Clock::now() - epoch).count();
        if (!tail_guard_estimate(live, worker_id, total - claimed, now, probe, why)) return false;
        if (probe && !can_probe) return false;
        if (!probe || cancel_requested()) {
            // Decide and withdraw together. A slow final write can reverse
            // the ranking while this worker drains its writer. Peers must
            // no longer count on it to pick up the remaining rows.
            live.workers[worker_id].available.store(false, std::memory_order_relaxed);
            live.rate_changed.notify_all();
            return true;
        }
        // Wake for completions, and periodically for cancellation or a skipped
        // entry. If peers miss the predicted probe time, allow this worker to run.
        const double left = probe - std::chrono::duration<double>(Clock::now() - start).count();
        if (left <= 0) return false;
        live.rate_changed.wait_for(lock, std::chrono::duration<double>(std::min(left, 0.1)));
    }
}

// Recheck a previously parked CPU against the queue that is left. A live
// memory grant must never be held while waiting to measure another worker.
inline bool resume_cpu_claim(BatchProgress& live, int worker_id, std::atomic<std::size_t> const& next,
                             std::size_t total, std::chrono::steady_clock::time_point epoch, std::string* why)
{
    auto& available = live.workers[worker_id].available;
    if (available.load(std::memory_order_relaxed)) return true;
    if (tail_guard_should_retire(live, worker_id, next, total, epoch, why, false)) return false;
    available.store(true, std::memory_order_relaxed);
    return true;
}

inline std::string format_duration_hms(double seconds)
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

// Retirements use the emitting thread's own ticket. Claims update the
// dashboard only, including while it is detached.
inline void emit_progress_line(std::string const& log_prefix,
                        BatchOptions const& opts,
                        BatchProgress const& live,
                        std::optional<std::size_t> ticket,
                        double elapsed_s)
{
    if (!opts.progress || (!ticket && !opts.display_progress) || elapsed_s <= 0.0) return;

    auto paint = live.display.begin_paint(ticket);
    if (!paint) return;

    std::size_t const total   = live.total;
    std::size_t const written = live.written.load(std::memory_order_relaxed);
    std::size_t const skipped = live.skipped.load(std::memory_order_relaxed);
    std::size_t const failed  = live.failed.load(std::memory_order_relaxed);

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
        m.available = w.available.load(std::memory_order_relaxed);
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
    // A later k or strength gets fresh worker admission and has no measured rate yet.
    auto const eta = live.has_later_shapes ? pos2gpu::EtaEstimate{} :
        pos2gpu::estimate_eta_seconds(model, unclaimed, elapsed_s);
    double const rate_tib_s =
        static_cast<double>(live.bytes.load(std::memory_order_relaxed))
        / elapsed_s / kTibBytes;

    if (opts.display_progress) {
        using Frame = group_grow::DashboardFrame;
        Frame view; view.title=log_prefix+"   local plotting"; view.sharing = Frame::Sharing::local;
        double last_write = live.prior_write;
        for (auto const& w : model) last_write = std::max(last_write, w.last_done);
        view.summary=std::to_string(written)+" newly written   "+std::to_string(skipped)+" existing";
        if (failed) view.summary += "   "+std::to_string(failed)+" failed";
        if (in_flight_total) view.summary += "   "+std::to_string(in_flight_total)+" in flight";
        if (written) view.summary += "   "+group_grow::dashboard_number(last_write / written)+" s/new plot";
        else if (retired < total && !in_flight_total) view.summary += "   Waiting for first new plot";
        view.add(Frame::overview,std::to_string(retired)+" / "+std::to_string(total)+" queue entries finished");
        if (eta.valid)
            view.add(Frame::overview,std::string(eta.lower_bound ? "Estimated remaining at least  " : "Estimated remaining  ")+format_duration_hms(eta.seconds));
        else view.add(Frame::overview,"Estimated remaining  Pending");
        for (auto const& w : live.workers)
            view.add(Frame::workers,w.label.empty() ? log_prefix : w.label,
                std::to_string(w.written.load())+" written   "+std::to_string(w.in_flight.load())+" in flight");
        auto const rss = self_rss_bytes();
        view.add(Frame::resources,"Process memory",rss ? std::to_string(rss/(1u<<20))+" MiB resident" : "Resident memory unknown");
        if (written) view.add(Frame::resources,"Output rate",group_grow::dashboard_number(rate_tib_s*3600)+" TiB/hour since start");
        view.add(Frame::decisions, "Work queue", std::to_string(unclaimed) +
            (unclaimed == 1 ? " queued entry   " : " queued entries   ") +
            std::to_string(in_flight_total) + " already assigned");
        view.add(Frame::farm, "Harvester lookups", "This plot or batch job does not monitor a harvester log.", Frame::Section::farm_status);
        if (opts.display_progress(std::move(view))) return;
    }
    if (!ticket) return;
    auto const done_now = *ticket;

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
    char fail_note[40] = {0};
    if (failed) std::snprintf(fail_note, sizeof(fail_note), "%zu failed, ", failed);

    // "batch ETA", not "fully plotted in": this is the time left to finish the
    // plots in THIS run, whereas `bench` closes with a "fully plotted in ~3d
    // 20h" line meaning the time to fill the destination disk. The same phrase
    // for both had a 95%-done progress line reading "fully plotted in ~35s".
    //
    // ">=" covers measured commitments while an unrated worker drains.
    // The ETA stays pending if that worker can still take queued plots.
    //
    // "%.3g", not "%.6f", for TiB/s: at k=18 the true rate is 5.6e-7 TiB/s, which
    // %.6f rounds to a printed "0.000000" while the TiB/hour field beside it
    // (already %.3g) shows three real digits — the same line contradicting itself.
    char rates[128] = {0};
    if (written)
        std::snprintf(rates, sizeof(rates), "%.2f s/plot avg, %.3g TiB/s, ", avg, rate_tib_s);
    auto const remaining = eta.valid ? (eta.lower_bound ? ">=" : "~") + format_duration_hms(eta.seconds) : "pending";
    char head[512];
    std::snprintf(head, sizeof(head),
        "%s progress: plot %zu/%zu done "
        "(%.1f%%, %s%s%sbatch ETA %s)",
        log_prefix.c_str(),
        done_now, total,
        100.0 * double(done_now) / double(total),
        skip_note, fail_note, rates, remaining.c_str());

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
    int const prev = std::exchange(live.display.painted_lines, done_now >= total ? 0 : lines);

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

// Where this worker's per-plot cost starts. Device bind, pool construction and
// the tier probe sit before it and are per-batch setup, not per-plot cost.
inline void live_work_start(BatchProgress& live, int slot, double at_s)
{
    live.workers[static_cast<std::size_t>(slot)].work_start.store(
        at_s, std::memory_order_relaxed);
    live.rate_changed.notify_all();
}

// A worker pulled an entry off the queue. It now owes a retirement — a plot or a
// skip — and the ETA prices it as work in flight until then. Getting this wrong
// in either direction is what makes a drain ETA lie, so it is paired strictly
// with live_skip, live_fail or record_plot_completion below.
inline void live_claim(BatchProgress& live, int slot, std::chrono::steady_clock::time_point epoch,
                       BatchOptions const& opts, std::string const& prefix)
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
    if (opts.display_progress)
        emit_progress_line(prefix, opts, live, std::nullopt,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - epoch).count());
}

// An existing output found by the initial resume scan, or a row rejected
// before device admission, retires without ever going into flight.
inline void live_retire_in_flight(LiveWorker& w)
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
inline std::size_t live_skip(BatchProgress& live, int slot)
{
    live_retire_in_flight(live.workers[static_cast<std::size_t>(slot)]);
    live.skipped.fetch_add(1, std::memory_order_relaxed);
    return live.retired.fetch_add(1, std::memory_order_relaxed) + 1;
}

// ...retired by failing. It is off the queue and will never be plotted, so it
// must leave in_flight (or the ETA waits forever on a plot nobody is making) and
// must not land in `written` (or it credits the rate with a plot that produced
// nothing). Exactly one of live_skip / live_fail / record_plot_completion pairs
// with each live_claim.
inline void live_fail(BatchProgress& live, int slot, std::string const& prefix, BatchOptions const& opts,
                      std::chrono::steady_clock::time_point start)
{
    live_retire_in_flight(live.workers[static_cast<std::size_t>(slot)]);
    live.failed.fetch_add(1, std::memory_order_relaxed);
    auto const done = live.retired.fetch_add(1, std::memory_order_relaxed) + 1;
    if (opts.progress) emit_progress_line(prefix, opts, live, done,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

// ...retired by producing a plot. Returns this thread's display ticket.
inline std::size_t record_plot_completion(BatchResult& res,
                                          std::uint64_t plot_bytes,
                                          double completion_offset_s,
                                          BatchProgress& live,
                                          int slot,
                                          BatchEntry const& entry,
                                          BatchOptions const& opts,
                                          PlotStageTimes const* stages = nullptr)
{
    // The writer captured the publication time before the handoff. If the
    // handoff fails, the caller retires this claim exactly once via live_fail.
    if (opts.on_plot_ready) opts.on_plot_ready(entry);
    res.completion_seconds.push_back(completion_offset_s);
    if (stages) {
        try { res.stages.push_back(*stages); }
        catch (...) { res.completion_seconds.pop_back(); throw; }
    }
    ++res.plots_written;
    res.bytes_written += plot_bytes;

    LiveWorker& w = live.workers[static_cast<std::size_t>(slot)];
    std::size_t const n = w.written.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n == 1) w.first_done.store(completion_offset_s, std::memory_order_relaxed);
    w.last_done.store(completion_offset_s, std::memory_order_relaxed);
    live.rate_changed.notify_all();
    live_retire_in_flight(w);

    live.bytes.fetch_add(plot_bytes, std::memory_order_relaxed);
    live.written.fetch_add(1, std::memory_order_relaxed);
    return live.retired.fetch_add(1, std::memory_order_relaxed) + 1;
}

} // namespace pos2gpu
