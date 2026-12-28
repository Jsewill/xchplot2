#pragma once
#include "host/ComputeAddress.hpp"
#include "host/ComputeNetwork.hpp"
#include "host/ShellArgument.hpp"
#include "host/GroupFillForecast.hpp"
#include "host/GroupScratchBudget.hpp"
#include "host/GroupFarmService.hpp"
#include "host/ComputePoolChoice.hpp"
#include "host/DashboardPreferences.hpp"
#include "host/GroupDashboardStyle.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace group_grow
{
struct DashboardFrame
{
    enum class Section : uint8_t
    {
        general, pools, workers, local, waiting, active, choices, published,
        lookups, farm_io, farm_reader, farm_plan, farm_status,
        processor, graphics, storage, network, power
    };
    struct Row
    {
        std::string value, detail;
        Section section = Section::general;
    };
    enum View : size_t
    {
        overview,
        resources,
        workers,
        decisions,
        farm,
        stages,
        count
    };
    enum class Sharing : uint8_t
    {
        unknown,
        local,
        enrolled
    };
    enum class Role : uint8_t { general, fill, worker, broker };
    enum class ResourceKind : uint8_t { process_cpu, host_ram, disk_write, network_receive, gpu_activity };
    static constexpr size_t resource_samples = 30, resource_devices = 4;
    struct ResourceSample
    {
        uint64_t at_ms; // Monotonic time since the owner's first observation.
        std::optional<double> value;
        bool operator==(ResourceSample const&) const = default;
    };
    struct ResourceSeries
    {
        ResourceKind kind;
        std::string target; // Matches the resource row, including its device or interface.
        std::optional<double> scale; // Cores, available bytes, bytes/second, or percent, as for value.
        std::vector<ResourceSample> samples;
        bool operator==(ResourceSeries const&) const = default;
    };
    std::vector<ResourceSeries> resource_history;
    // The local machine-readable display reuses exactly the same observations
    // as the human display. No identities or endpoints go into these totals.
    struct Contribution
    {
        std::string name, device;
        uint64_t members, received, failures;
        std::optional<double> seconds_per_member, estimated_seconds_saved;
    };
    struct Publication
    {
        uint64_t members, files;
        bool stale;
        std::optional<double> seconds_per_member;
    };
    bool collect_details = false;
    std::vector<Contribution> contributions;
    std::optional<Publication> publication;
    struct Scratch
    {
        uint64_t written, limit, remaining;
        bool daily;
    };
    std::optional<Scratch> scratch;
    struct FarmObservation
    {
        std::string source, scope;
        FarmingServiceWindow window;
        std::optional<uint64_t> deadline_ns;
        std::optional<size_t> fallback_row; // Index in rows[farm], when that text row is present.
        std::chrono::steady_clock::time_point sampled_at{}; // Owner's origin for forecast_in_ms.
        enum Priority { normal, partial, slow, overdue };
        static constexpr std::array priorities{overdue, slow, partial, normal};
        Priority priority() const
        {
            if (window.missed_deadline) return overdue;
            if (window.lookup_pressure.value_or(false)) return slow;
            return window.incomplete ? partial : normal;
        }
    };
    static constexpr size_t farm_source_limit = 256; // Same owner-side bound as the Farm text view.
    std::vector<FarmObservation> farm_observations;
    size_t omitted_farm_observations = 0;
    using Pool = pool::JobPool;
    std::vector<Pool> job_pools;
    struct PoolPerformance
    {
        uint64_t members = 0, recent_members = 0;
        std::optional<uint64_t> last_delivery_age_ms;
        std::optional<double> seconds_per_member(uint64_t window_ms) const
        {
            if (window_ms < 1000 || !recent_members) return {};
            return double(window_ms) / 1000 / recent_members;
        }
        bool operator==(PoolPerformance const&) const = default;
    };
    struct PoolGeneration
    {
        static constexpr uint64_t window_seconds = 60;
        uint64_t window_ms = 0;
        PoolPerformance all;
        std::map<std::string, PoolPerformance> pools;
        bool complete = true; // Every accepted pooled member has a named pool reading.
        std::optional<PoolPerformance> for_pool(std::string const& id) const
        {
            if (auto it = pools.find(id); it != pools.end()) return it->second;
            if (complete) return PoolPerformance{};
            return {};
        }
        bool operator==(PoolGeneration const&) const = default;
    };
    std::optional<PoolGeneration> pool_generation;
    static constexpr std::string_view replot_heading = "Replot";
    static constexpr auto last_known_members = "Last known members";
    struct Panel
    {
        std::string heading;
        std::array<Row, 4> rows;
    };
    struct Ledger
    {
        std::string path, state;
        bool inspected = false;
        std::optional<uint64_t> files, members, missing_files, missing_members, planned_files, planned_members;
        // Only the owner routes publications. An attached view has no lane bindings.
        std::optional<size_t> lane;
        std::string_view action() const
        {
            if (state == "unavailable" || state == "offline" || state == "waiting-for-drives")
                return "Check that the original drive is mounted and readable at this path.";
            if (state == "unresponsive-owner" || state == "owner-unconfirmed")
                return "A writer lock is held. Check the original controller and its write errors. Keep the locks, plots and recovery files.";
            if (state == "stale-owner")
                return "The previous writer did not confirm shutdown. Check the original controller and run status DIR --inspect before continuing.";
            if (state == "observations-unavailable" || state == "owner-unavailable")
                return "Run status DIR --inspect on the plotting machine to check the saved job and writer.";
            if (state == "inspection-incomplete")
                return "Run status --inspect on this destination to see what could not be read. Keep the saved job and plots in place.";
            if (state == "publication-pending")
                return "A saved change needs recovery. Reconnect the original drives and resume the job with fill -r DIR.";
            if (state == "legacy-checkpoint-blocked")
                return "Keep the scratch files. Use status --inspect to identify the original build needed to finish this group.";
            if (state == "misplaced-outputs")
                return "A group is on another drive. Run status --inspect to locate it before moving or rebuilding anything.";
            if (state == "pacing" || state == "waiting-scratch" || state == "waiting-memory") return {};
            if (missing_files.value_or(0) && (state == "detached" || state == "retired" || state == "retiring"))
                return "Restore any needed historical plots from backup. Retirement permanently removes this destination from the job.";
            if (inspected && missing_files.value_or(0))
                return "Check the original drive first. To restore the files, pause this destination, wait for its writer to stop, restore them and resume. An ordinary fill can also rebuild missing groups from the saved job.";
            if (state == "missing-outputs" || missing_files.value_or(0))
                return "Run status --inspect on this destination to identify missing groups.";
            return {};
        }
        static std::string state_label(std::string const& state)
        {
            if (state.empty()) return "Unreported";
            if (state == "observations-unavailable") return "No saved counts";
            if (state == "missing-outputs") return "Missing groups";
            if (state == "waiting-memory") return "Waiting for RAM";
            if (state == "waiting-scratch") return "Waiting for scratch allowance";
            if (state == "waiting-for-drives") return "Waiting for drives";
            if (state == "stale-owner") return "Writer stopped unexpectedly";
            auto text = state;
            std::replace(text.begin(), text.end(), '-', ' ');
            if (text[0] >= 'a' && text[0] <= 'z') text[0] = char(text[0] - 'a' + 'A');
            return text;
        }
        std::string state_label() const { return state_label(state); }
        std::string_view basis() const
        {
            return inspected ? "Disk" : (files || members) ? "Saved" : (planned_files || planned_members) ? "Plan" : "-";
        }
        bool needs_attention() const { return !action().empty(); }
        std::string_view mark() const
        {
            if (needs_attention()) return "!";
            if (state == "complete") return "+";
            if (state == "active" || state == "running" || state == "replotting") return ">";
            if (state == "paused" || state == "draining" || state == "retiring" || state == "retired" || state == "detached" ||
                state == "pacing" || state == "waiting-scratch" || state == "waiting-memory" || state == "coordinator-stopping")
                return "=";
            return ".";
        }
        static constexpr std::string_view legend = "! Check  = Held  + Done  > Active  . Other";
    };
    Sharing sharing = Sharing::unknown;
    Role role = Role::general;
    std::string title, summary, state, latest_output;
    std::array<Row, 3> metrics;
    std::array<Panel, 2> panels;
    std::optional<std::pair<uint64_t, uint64_t>> progress;
    std::optional<std::pair<uint64_t, uint64_t>> member_limit_progress;
    std::optional<uint64_t> elapsed_seconds;
    // Stage readings precede this row. Activity from here is newest first.
    std::optional<uint64_t> activity_start;
    std::vector<Ledger> ledger;
    size_t omitted_destinations = 0;
    static constexpr size_t row_limit = 256;
    // The plotting process and heartbeat have a bounded row budget. A
    // read-only observer can use its already admitted inventory instead.
    void add_destination(Ledger destination, size_t limit = row_limit)
    {
        if (ledger.size() < limit) ledger.push_back(std::move(destination));
        else
        {
            ++omitted_destinations;
            if (!destination.needs_attention()) return;
            auto const healthy = std::find_if(ledger.rbegin(), ledger.rend(),
                [](auto const& drive) { return !drive.needs_attention(); });
            if (healthy != ledger.rend()) *healthy = std::move(destination);
        }
    }
    void prioritize_destinations()
    {
        std::stable_partition(ledger.begin(), ledger.end(), [](auto const& d) { return d.needs_attention(); });
    }
    std::array<std::vector<Row>, count> rows;
    std::array<size_t, count> omitted{};
    void add(View tab, std::string value, std::string detail = {}, Section section = Section::general,
        size_t limit = row_limit)
    {
        if (rows[tab].size() < limit) rows[tab].push_back({std::move(value), std::move(detail), section});
        else
        {
            ++omitted[tab];
            if (section != Section::waiting) return;
            auto const other = std::find_if(rows[tab].rbegin(), rows[tab].rend(),
                [](auto const& row) { return row.section != Section::waiting; });
            if (other != rows[tab].rend()) *other = {std::move(value), std::move(detail), section};
        }
    }
    // Both lists take scheduling history from the same newest-first queue.
    // An attached page may carry just a prefix of the timed activity.
    bool timed_decision(Row const& decision, size_t& next) const
    {
        if (!activity_start || (decision.section != Section::choices && decision.section != Section::published)) return false;
        auto const& events = rows[stages];
        while (next < events.size() && events[next].section == Section::general) ++next;
        if (next >= events.size() || events[next].section != decision.section) return false;
        ++next;
        return true;
    }
};

inline std::string dashboard_number(double value, unsigned precision = 2)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(int(precision)) << value;
    return out.str();
}

inline std::string dashboard_farm_time(uint64_t ns)
{
    if (ns == 0) return "0 ms";
    if (ns < 1'000'000) return "<1 ms";
    if (ns < 1'000'000'000) return dashboard_number(double(ns) / 1e6, ns < 10'000'000 && ns % 1'000'000 ? 1 : 0) + " ms";
    return dashboard_number(double(ns) / 1e9, ns % 1'000'000'000 ? 2 : 0) + " s";
}

inline std::string dashboard_farm_estimate(long double seconds)
{
    auto const ns = seconds * 1e9L;
    if (!(ns >= 0 && ns < std::ldexp(1.0L, 64))) return "Unknown";
    return dashboard_farm_time(uint64_t(ns));
}

inline std::string_view dashboard_farm_status(FarmingServiceWindow const& w)
{
    if (w.missed_deadline) return "Over deadline";
    if (w.lookup_pressure.value_or(false)) return "Slow lookups";
    if (w.incomplete) return "Partial log";
    if (w.filtered_plots) return "Filter passed";
    if (w.forecast_plots) return w.forecast_in_ms == 0 ? "Forecast due" : "Filter forecast";
    if (w.completions) return w.deadline_known ? "Within deadline" : "Timing observed";
    return w.log_observed ? "No completions" : "No recent data";
}

inline bool dashboard_farm_count_known(FarmingServiceWindow const& w)
{
    return w.completions || ((w.log_observed || w.filtered_plots) && !w.incomplete);
}

inline std::string dashboard_plot_count(uint64_t plots)
{
    return std::to_string(plots) + (plots == 1 ? " plot" : " plots");
}

inline std::string dashboard_filter_forecast(FarmingServiceWindow const& w)
{
    auto text = "at least " + dashboard_plot_count(w.forecast_plots) + " at signage point " + std::to_string(w.forecast_point) + ", ";
    if (!w.forecast_in_ms) return text + "arrival time unknown";
    auto const ms = *w.forecast_in_ms;
    if (!ms) return text + "due now";
    if (ms >= 60000) return text + "in about " + dashboard_number(double(ms) / 60000, 1) + " min";
    if (ms < 1000) return text + "in " + std::to_string(ms) + " ms";
    return text + "in " + dashboard_number(double(ms) / 1000, ms % 1000 ? 1 : 0) + " s";
}

// Derive this page from the same frame on the owner and on attached
// terminals. Never infer a current problem from a historical event.
inline std::vector<DashboardFrame::Row> dashboard_actions(DashboardFrame const& frame)
{
    using Frame = DashboardFrame;
    std::vector<Frame::Row> result;
    for (auto const& drive : frame.ledger)
        if (auto action = drive.action(); !action.empty())
            result.push_back({drive.path + "   " + drive.state_label(), std::string(action)});
    for (auto priority : Frame::FarmObservation::priorities) for (auto const& source : frame.farm_observations)
    {
        if (priority == Frame::FarmObservation::normal || source.priority() != priority) continue;
        auto const& w = source.window;
        std::string next = priority == Frame::FarmObservation::partial ?
            "Check that the harvester log is readable and still receiving entries." :
            "Check lookup times in Farm observations. If delays continue, pause plotting on the affected drives.";
        if (!source.scope.empty()) next += "   " + source.scope;
        result.push_back({source.source + "   " + std::string(dashboard_farm_status(w)), std::move(next)});
    }
    for (auto view : {Frame::overview, Frame::workers, Frame::decisions})
        for (auto const& row : frame.rows[view])
            if (row.section == Frame::Section::waiting) result.push_back(row);
    // Lead with the reason for the current stop. A secondary warning
    // (such as a gap in an unrelated log) should not hide the next step.
    auto const admission = frame.state + ".";
    auto const current = std::find_if(result.begin(), result.end(), [&](auto const& row) {
        return row.section == Frame::Section::waiting && (row.value == frame.state || row.value == frame.summary ||
            (!frame.state.empty() && row.detail.starts_with(admission)));
    });
    if (current != result.end()) std::rotate(result.begin(), current, current + 1);
    if (frame.omitted_destinations || frame.omitted_farm_observations || frame.omitted[Frame::workers] ||
        frame.omitted[Frame::decisions] || frame.omitted[Frame::overview])
    {
        std::string detail = "Some checks may be missing.";
        if (frame.omitted_destinations)
            detail += " Run status DIR --inspect to check all destinations.";
        if (frame.omitted_farm_observations)
            detail += " Check the harvester logs for sources outside the lookup table.";
        if (frame.omitted[Frame::workers] || frame.omitted[Frame::decisions] || frame.omitted[Frame::overview])
            detail += " Check the plotting terminal for current waits.";
        result.push_back({"Partial snapshot", std::move(detail)});
    }
    return result;
}

inline std::string dashboard_farm_late(FarmingServiceWindow const& w)
{
    if (!w.completions || (!w.deadline_known && !w.missed_deadline)) return "-";
    return (w.deadline_known ? "" : ">=") + std::to_string(w.missed_deadline);
}

inline std::string dashboard_farm_summary(std::span<DashboardFrame::FarmObservation const> sources)
{
    unsigned overdue = 0, slow = 0, measured = 0, gaps = 0, unavailable = 0, passed = 0, predicted = 0;
    for (auto const& source : sources)
    {
        auto const& w = source.window;
        overdue += w.missed_deadline != 0;
        slow += w.lookup_pressure.value_or(false);
        measured += w.completions != 0;
        gaps += w.incomplete;
        passed += w.filtered_plots != 0;
        predicted += w.forecast_plots != 0;
        unavailable += !w.completions && !w.log_observed && !w.incomplete && !w.filtered_plots && !w.forecast_plots;
    }
    auto count = [](unsigned n) { return std::to_string(n) + (n == 1 ? " source" : " sources"); };
    auto result = overdue ? count(overdue) + " over deadline" : slow ? count(slow) + " with slow lookups" :
        measured ? count(measured) + " reported lookups" : passed || predicted ? std::string{} :
        unavailable == sources.size() ? std::string("No recent harvester data") : std::string("No lookup completions recorded");
    if (passed) result += (result.empty() ? "" : " / ") + count(passed) + " with a filter pass";
    if (predicted) result += (result.empty() ? "" : " / ") + count(predicted) + " with a PoS2 filter forecast";
    if (gaps) result += " / " + std::to_string(gaps) + (gaps == 1 ? " partial log" : " partial logs");
    if (unavailable && unavailable < sources.size()) result += " / " + std::to_string(unavailable) + " without data";
    return result;
}

inline std::string dashboard_group_prefix(std::optional<uint64_t> ordinal)
{
    return ordinal ? "Group " + std::to_string(*ordinal + 1) + "   " : "";
}

inline std::string dashboard_clock(uint64_t seconds)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setfill('0');
    if (seconds >= 3600) out << seconds / 3600 << ':' << std::setw(2);
    out << seconds / 60 % 60 << ':' << std::setw(2) << seconds % 60;
    return out.str();
}

inline std::string dashboard_pace(double seconds)
{
    return (seconds < 0.01 ? "<0.01" : dashboard_number(seconds, seconds < 10 ? 2 : 1)) + std::string(" s/member");
}

inline std::string dashboard_pool_pace(DashboardFrame::PoolPerformance const& reading, uint64_t window_ms)
{
    if (auto seconds = reading.seconds_per_member(window_ms))
        return dashboard_pace(*seconds);
    if (!reading.members) return "No deliveries yet";
    return reading.recent_members ? "Measuring" : "No recent deliveries";
}

inline std::string dashboard_delivery_age(uint64_t ms)
{
    if (ms < 1000) return "Just now";
    if (ms < 60'000) return std::to_string(ms / 1000) + " s ago";
    return dashboard_clock(ms / 1000) + " ago";
}

inline std::string dashboard_bytes(uint64_t bytes)
{
    constexpr std::array units{"B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"};
    uint64_t scale = 1;
    size_t unit = 0;
    while (bytes / scale >= 1024 && unit + 1 < units.size()) { scale *= 1024; ++unit; }
    auto value = bytes % scale ? dashboard_number(double(bytes) / double(scale), bytes / scale < 10 ? 2 : 1) :
        std::to_string(bytes / scale);
    return value + " " + units[unit];
}

inline std::string dashboard_reading(DashboardFrame::ResourceKind kind, double value)
{
    using enum DashboardFrame::ResourceKind;
    switch (kind)
    {
        case process_cpu: return dashboard_number(value, 1) + (value == 1 ? " core" : " cores");
        case host_ram: return dashboard_number(value / (1ULL << 30), 1) + " GiB";
        case disk_write: return dashboard_number(value / (1ULL << 20), 1) + " MiB/s";
        case network_receive: return dashboard_number(value * 8 / 1e9, 2) + " Gb/s";
        case gpu_activity: return dashboard_number(value, 0) + "%";
    }
    return {};
}

inline std::string dashboard_latest(DashboardFrame::ResourceSeries const& series)
{
    if (series.samples.empty() || !series.samples.back().value) return "Unmeasured";
    using enum DashboardFrame::ResourceKind;
    auto label = series.kind == disk_write ? " written" : series.kind == network_receive ? " received" :
        series.kind == host_ram ? " available" : series.kind == gpu_activity ? " busy" : " active";
    return dashboard_reading(series.kind, *series.samples.back().value) + label;
}

struct DashboardGraph
{
    double ceiling = 0;
    std::vector<std::string> rows;
    std::string scale_label(DashboardFrame::ResourceSeries const& series) const
    {
        if (std::none_of(series.samples.begin(), series.samples.end(), [](auto const& p) { return p.value.has_value(); }))
            return "Awaiting sample";
        bool const known = series.scale && *series.scale > 0 && ceiling <= *series.scale;
        auto const label = !known ? "Peak " : series.kind == DashboardFrame::ResourceKind::process_cpu ? "Budget " : "Scale ";
        return label + dashboard_reading(series.kind, ceiling);
    }
    DashboardGraph(DashboardFrame::ResourceSeries const& series, unsigned width, unsigned height, uint64_t from, uint64_t to) :
        ceiling(series.scale.value_or(0)), rows(height, std::string(width, ' '))
    {
        if (!width || !height || to < from) return;
        auto const& points = series.samples;
        for (auto const& p : points) if (p.value) ceiling = std::max(ceiling, *p.value);
        std::array<uint64_t, DashboardFrame::resource_samples> intervals;
        size_t count = 0;
        for (size_t i = 1; i < points.size() && count < intervals.size(); ++i)
            if (points[i].at_ms > points[i - 1].at_ms) intervals[count++] = points[i].at_ms - points[i - 1].at_ms;
        uint64_t max_gap = 2000;
        if (count >= 3)
        {
            auto median = intervals.begin() + (count - 1) / 2;
            std::nth_element(intervals.begin(), median, intervals.begin() + count);
            max_gap = 2 * std::min(*median, UINT64_MAX / 2);
        }
        auto column = [&](uint64_t time) {
            if (from == to) return width - 1;
            return unsigned(std::lround(double(std::clamp(time, from, to) - from) / double(to - from) * (width - 1)));
        };
        auto draw = [&](unsigned x, double value) {
            unsigned units = ceiling > 0 ? unsigned(std::lround(std::clamp(value / ceiling, 0., 1.) * height * 8)) : 0;
            for (unsigned y = height; y > 0; --y)
            {
                auto block = std::min(units, 8u);
                rows[y - 1][x] = block ? char('0' + block) : y == height ? '_' : ' ';
                units -= block;
            }
        };
        for (size_t i = 0; i < points.size(); ++i)
        {
            auto const& p = points[i];
            if (!p.value || p.at_ms < from || p.at_ms > to) continue;
            auto x = column(p.at_ms);
            // Connect adjacent observations at the series' measured cadence. Leave missing intervals blank.
            if (i && points[i - 1].value && points[i - 1].at_ms >= from && p.at_ms >= points[i - 1].at_ms &&
                p.at_ms - points[i - 1].at_ms <= max_gap)
            {
                auto previous = column(points[i - 1].at_ms);
                for (auto j = previous + 1; j < x; ++j)
                    draw(j, *points[i - 1].value + (*p.value - *points[i - 1].value) * (j - previous) / (x - previous));
            }
            draw(x, *p.value);
        }
    }
};

// Graph one device per category. Reserve a place for the selected
// device, even when the terminal cannot fit all five categories.
inline std::vector<DashboardFrame::ResourceSeries const*> dashboard_series(DashboardFrame const& frame,
    DashboardFrame::ResourceSeries const* selected, unsigned limit)
{
    using Series = DashboardFrame::ResourceSeries;
    using enum DashboardFrame::ResourceKind;
    auto reading = [](Series const& s) { return s.samples.empty() ? std::optional<double>{} : s.samples.back().value; };
    std::vector<Series const*> result;
    if (!limit) return result;
    bool reserve = selected != nullptr;
    for (auto kind : {process_cpu, gpu_activity, disk_write, network_receive, host_ram})
    {
        if (selected && selected->kind == kind)
        {
            result.push_back(selected);
            reserve = false;
            continue;
        }
        if (result.size() + reserve >= limit) continue;
        Series const* best = nullptr;
        for (auto const& s : frame.resource_history)
            if (s.kind == kind && (!best || reading(s) > reading(*best))) best = &s;
        if (best) result.push_back(best);
    }
    return result;
}

class DashboardPoolHistory
{
  public:
    static uint64_t first_second(uint64_t ms)
    {
        auto const seconds = ms / 1000;
        return seconds - std::min(seconds, DashboardFrame::PoolGeneration::window_seconds - 1);
    }
    struct Deliveries
    {
        uint64_t members = 0, last_ms = 0;
        // Bucket by owner time so a burst of parallel completions stays bounded.
        std::deque<std::pair<uint64_t, uint64_t>> recent;
        void add(uint64_t ms, uint64_t count)
        {
            auto const second = ms / 1000;
            while (!recent.empty() && second - recent.front().first >= DashboardFrame::PoolGeneration::window_seconds) recent.pop_front();
            if (recent.empty() || recent.back().first != second) recent.emplace_back(second, 0);
            recent.back().second += count;
            members += count; last_ms = ms;
        }
        DashboardFrame::PoolPerformance reading(uint64_t ms, uint64_t first_second) const
        {
            DashboardFrame::PoolPerformance result;
            result.members = members;
            if (members) result.last_delivery_age_ms = ms - last_ms;
            for (auto [second, count] : recent) if (second >= first_second) result.recent_members += count;
            return result;
        }
    };
  private:
    Deliveries all_;
    std::map<std::string, Deliveries> pools_;
    bool complete_ = true;
  public:
    bool empty() const { return !all_.members; }
    void delivered(std::string const& id, uint64_t members, uint64_t ms)
    {
        if (!members) return;
        all_.add(ms, members);
        if (id.size() == 64 && (pools_.size() < DashboardFrame::Pool::limit || pools_.contains(id)))
            pools_[id].add(ms, members);
        else complete_ = false;
    }
    DashboardFrame::PoolGeneration snapshot(uint64_t ms) const
    {
        DashboardFrame::PoolGeneration sample;
        auto const first = first_second(ms);
        sample.window_ms = ms - first * 1000;
        sample.all = all_.reading(ms, first);
        for (auto const& [id, history] : pools_) sample.pools.emplace(id, history.reading(ms, first));
        sample.complete = complete_;
        return sample;
    }
};

class DashboardJob
{
  public:
    enum class Wait { pace, scratch, memory, drives, all_drives, inventory };
    struct Construction
    {
        std::string method, producer, scratch;
        uint64_t batch = 0, members = 0, workspace_bytes = 0;
        std::string summary() const
        {
            auto const where = method == "external" ? "Scratch assembly" : method == "merged" ? "Merge on destination" :
                method == "staged" ? "Stage on destination" : "RAM batch";
            return std::string(where) + ", up to " + std::to_string(batch) + (batch == 1 ? " member" : " members") +
                (method == "incremental" ? "" : " per batch");
        }
        std::string detail() const
        {
            auto text = summary() + "   Group limit " + std::to_string(members) +
                "   Workspace " + dashboard_bytes(workspace_bytes) + "   Producer " + producer;
            if (!scratch.empty()) text += "   Scratch " + scratch;
            return text;
        }
    };
    struct CompletionComparison
    {
        uint64_t published, remaining;
        double issued_seconds, predicted_seconds;
        std::optional<double> actual_seconds;
        std::string description(std::string const& label) const
        {
            auto text = label + " " + dashboard_number(predicted_seconds) + " s for the final " + std::to_string(remaining) +
                (remaining == 1 ? " member" : " members") + (published ? " after " + std::to_string(published) +
                (published == 1 ? " member reached disk" : " members reached disk") : " before the first new publication");
            if (actual_seconds)
            {
                auto const difference = *actual_seconds - predicted_seconds;
                text += ". Actual " + dashboard_number(*actual_seconds) + " s (" + dashboard_number(std::abs(difference)) +
                    (difference < 0 ? " s earlier)" : " s later)");
            }
            return text;
        }
        void json(std::ostream& out) const
        {
            out << "{\"durable_members_at_prediction\":" << published << ",\"remaining_members\":" << remaining
                << ",\"issued_seconds\":" << issued_seconds << ",\"predicted_remaining_seconds\":" << predicted_seconds
                << ",\"actual_remaining_seconds\":" << *actual_seconds
                << ",\"actual_minus_predicted_seconds\":" << *actual_seconds - predicted_seconds << '}';
        }
    };
    struct Farm
    {
        std::vector<DashboardFrame::Ledger> destinations;
        size_t omitted = 0;
        std::optional<uint64_t> member_limit;
        uint64_t observed_files = 0, observed_members = 0;
        // An unfinished group can already have a verified, publicly readable prefix.
        std::map<size_t, std::pair<uint64_t, uint64_t>> visible_prefixes;
        std::vector<DashboardFrame::Row> plan;
        bool counts_stale = false;
    };
    // Publication is a throughput metric. Replot completion additionally
    // requires farming confirmation and retirement of the assigned sources.
    struct Replot
    {
        uint64_t completed = 0, planned = 0, awaiting = 0, retiring = 0;
        uint64_t early_bytes = 0, early_limit = 0;
        std::vector<DashboardFrame::Ledger> destinations;
        size_t omitted = 0;
        std::string farming_policy;
        void describe(DashboardFrame& frame) const
        {
            auto const files = std::to_string(completed) + " / " + std::to_string(planned);
            auto const pending = std::to_string(awaiting);
            auto const cleanup = std::to_string(retiring);
            auto const allowance = early_limit ? dashboard_bytes(early_bytes) + " / " + dashboard_bytes(early_limit) : "Off";
            frame.ledger = destinations;
            frame.omitted_destinations = omitted;
            if (!farming_policy.empty())
                frame.add(DashboardFrame::farm, "Farming policy", farming_policy, DashboardFrame::Section::farm_plan);
            frame.summary = files + (planned == 1 ? " replacement completed" : " replacements completed");
            if (frame.role == DashboardFrame::Role::fill)
            {
                auto& panel = frame.panels[1];
                panel.heading = DashboardFrame::replot_heading;
                panel.rows[0] = {"Completed", files};
                panel.rows[1] = {"Awaiting farm", pending};
                panel.rows[2] = {"Retiring sources", cleanup};
                panel.rows[3] = {"Delete ahead", allowance};
            }
            else
            {
                frame.metrics[0] = {"Groups completed", files};
                frame.metrics[1] = {"Awaiting farm", pending};
                frame.metrics[2] = {"Delete ahead", allowance};
            }
            frame.add(DashboardFrame::farm, "Replacement groups", files + " complete. " + pending +
                " published and waiting for farming confirmation. " + cleanup +
                " confirmed with source retirement or final recording still pending.", DashboardFrame::Section::farm_status);
            frame.add(DashboardFrame::farm, "Delete ahead   " + allowance, early_limit ?
                "Space charged for old plots before their replacements are confirmed, across all drives. Confirmation releases the charge." :
                "Each old plot stays until its replacement is ready.", DashboardFrame::Section::farm_status);
        }
    };
  private:
    using Clock = std::chrono::steady_clock;
    struct Delivery
    {
        std::string worker, instance, local_device;
        uint64_t members = 0, bytes = 0;
        double last_seconds = 0;
        uint64_t last_units = 0, last_bytes = 0, worker_ns = 0, send_ns = 0, receiver_ns = 0;
        uint32_t ingress = 0;
        uint64_t failures = 0;
        std::string last_failure, last_host;
        DashboardPoolHistory::Deliveries eligible;
        bool hired = false;
        std::weak_ptr<uint64_t const> hired_member;
    };
    mutable std::mutex mutex_;
    Clock::time_point const started_;
    Clock::time_point first_publication_{}, last_publication_{};
    // The user sees wall time and the actual rate to disk. Estimates of
    // plotting work exclude time the controller deliberately parked.
    struct Publication { Clock::time_point at, active; uint64_t members; };
    std::deque<Publication> publications_;
    Clock::duration parked_{};
    std::optional<Clock::time_point> parked_since_;
    Clock::time_point plotting_time(Clock::time_point now) const
    { return parked_since_.value_or(now) - parked_; }
    void set_parked(bool waiting)
    {
        if (waiting == parked_since_.has_value()) return;
        if (waiting) parked_since_ = Clock::now();
        else { parked_ += Clock::now() - *parked_since_; parked_since_.reset(); }
    }
    std::string latest_output_, latest_delivery_;
    struct Event { Clock::time_point at; std::string action, detail; };
    std::deque<Event> events_;
    void event(std::string action, std::string detail)
    {
        if (events_.size() == 12) events_.pop_front();
        events_.push_back({Clock::now(), std::move(action), std::move(detail)});
    }
    std::deque<Delivery> deliveries_;
    DashboardPoolHistory pool_history_;
    struct Decision : DashboardFrame::Row
    {
        Clock::time_point at = Clock::now();
        Decision(std::string value, std::string detail, DashboardFrame::Section section) :
            Row{std::move(value), std::move(detail), section} {}
    };
    std::deque<Decision> decisions_;
    std::vector<DashboardFrame::Row> admission_rows_;
    DashboardFrame::Row pool_wait_;
    std::string pacing_;
    Wait wait_ = Wait::pace;
    std::map<std::string, DashboardFrame::Row> local_gpu_status_;
    std::optional<unsigned> registered_;
    std::string roster_state_;
    // An executor without a private device roster still reports local deliveries.
    // An explicitly empty roster means the devices have been handed off.
    std::optional<std::string> local_producers_;
    struct Grant
    {
        Construction construction;
        Clock::time_point since;
        double expected;
        std::optional<uint64_t> ordinal;
    };
    std::map<std::string, Grant> grants_;
    struct AdmissionWait
    {
        Clock::time_point since;
        std::string resource, holder;
    };
    std::map<std::string, AdmissionWait> waiting_;
    uint64_t decision_count_ = 0;
    uint64_t fresh_ = 0, inherited_ = 0, files_ = 0, first_fresh_ = 0;
    std::optional<uint64_t> fresh_bytes_ = 0;
    // Contiguous ordinals need a single range. A missing sealed group can
    // publish after both its neighbours. Only a range's last file may grow.
    struct PublishedRange { uint64_t last, members_in_last; };
    std::map<size_t, std::map<uint64_t, PublishedRange>> lane_publications_;
    Farm farm_;
    std::optional<Replot> replot_;
    DashboardFrame::Row replot_activity_;
    bool fill_exact_ = false;
    bool compare_completion_ = true;
    std::optional<CompletionComparison> plan_comparison_, schedule_comparison_;
    uint64_t named_target_ = 0;
    std::optional<FillCompletionForecast> fill_forecast_;
    uint64_t forecast_start_members_ = 0;
    Clock::time_point forecast_start_{}, schedule_at_{};
    uint64_t scheduled_members_ = 0, scheduled_at_members_ = 0;
    double scheduled_seconds_ = 0, schedule_bound_ = 0;
    char const* schedule_resource_ = "unmeasured";
    FillService schedule_service_;
    Clock::time_point roster_start_ = started_;
    DashboardPoolHistory::Deliveries eligible_;
    std::string schedule_missing_;
    size_t schedule_unmeasured_ = 0;
    bool storage_unmeasured_ = false;
    bool fill_pool_changed_ = false;

    void observe_schedule(uint64_t expected, uint64_t remaining, double seconds, bool complete_extent)
    {
        if (!compare_completion_) return;
        // Freeze the first complete prediction under this plan and supply.
        // Later admissions shorten the horizon; replacing it would measure
        // only the last writer and hide an expensive early assignment.
        for (auto sample : {&plan_comparison_, &schedule_comparison_})
            if (*sample && (*sample)->remaining - std::min((*sample)->remaining, fresh_ - (*sample)->published) != expected)
                sample->reset();
        if (!schedule_comparison_ && complete_extent && remaining && remaining == expected &&
            seconds > 0 && std::isfinite(seconds))
            schedule_comparison_ = CompletionComparison{fresh_, remaining,
                std::chrono::duration<double>(schedule_at_ - started_).count(), seconds, {}};
    }

    FillCompletionForecast remaining_fill(Clock::time_point now) const
    {
        auto result = *fill_forecast_;
        auto const active = plotting_time(now);
        if (fill_pool_changed_)
        {
            result.limiting_resource = "unmeasured";
            result.service = {};
        }
        result.seconds.reset(); result.low.reset(); result.high.reset(); result.lower_bound.reset();
        result.source = "unmeasured";
        result.members = result.members.after(fresh_ - forecast_start_members_);
        if (!fill_pool_changed_ || !result.members.expected) result.use_history();
        if (result.members.waiting || !result.members.expected) return result;
        if (fresh_ > forecast_start_members_)
        {
            auto const count = fresh_ - forecast_start_members_;
            auto const end = publications_.back().active;
            auto const whole = std::chrono::duration<double>(end - forecast_start_).count() / count;
            FillRate rate{whole, whole, 1};
            // Average complete windows. Individual intervals can approach zero
            // when independent HDDs publish at the same instant.
            auto first = std::find_if(publications_.begin(), publications_.end(),
                [&](auto const& point) { return point.members > forecast_start_members_; });
            if (first != publications_.end() && publications_.end() - first >= 3)
            {
                auto middle = first + (publications_.end() - first) / 2;
                if (middle->members < fresh_)
                {
                    auto const recent = std::chrono::duration<double>(end - middle->active).count() /
                        (fresh_ - middle->members);
                    rate = {std::min(whole, recent), std::max(whole, recent), 2};
                }
            }
            result.low.reset(); result.high.reset();
            result.project(rate, "live-publications");
        }
        if (result.seconds)
        {
            auto const since = fresh_ > forecast_start_members_ ? publications_.back().active : forecast_start_;
            auto const age = std::chrono::duration<double>(active - since).count();
            if (result.high) result.high = std::max(0., *result.high - age);
            if (result.low) result.low = std::max(0., *result.low - age);
            if (age < *result.seconds) *result.seconds -= age;
            else
            {
                result.source = "awaiting-publication"; result.seconds.reset(); result.low.reset();
                if (result.high == 0) result.high.reset();
            }
        }
        bool const covers_all = scheduled_members_ == result.members.expected;
        if (scheduled_at_members_ == fresh_ && schedule_at_ != Clock::time_point{} &&
            (covers_all || (result.members.open && scheduled_members_ && scheduled_members_ < result.members.expected)))
        {
            auto const age = std::chrono::duration<double>(active - schedule_at_).count();
            result.schedule_observed = true; result.unmeasured_lanes = schedule_unmeasured_;
            result.scheduled_members = scheduled_members_;
            result.shared_storage_unmeasured = storage_unmeasured_;
            result.unmeasured_costs = schedule_missing_;
            result.conditional_pool = false;
            if (schedule_bound_ > age) result.lower_bound = schedule_bound_ - age;
            if (covers_all)
            {
                result.limiting_resource = schedule_resource_;
                result.service = {};
                if (scheduled_seconds_ > age)
                    result.service.observe(schedule_service_, scheduled_seconds_ / scheduled_members_);
            }
            else
            {
                if (!result.unmeasured_costs.empty()) result.unmeasured_costs += ", ";
                result.unmeasured_costs += "later groups outside the current schedule";
            }
            if (covers_all && scheduled_seconds_ > age)
            {
                result.seconds = scheduled_seconds_ - age;
                result.source = "live-schedule";
                if (result.low) result.low = std::min(*result.low, *result.seconds);
                if (result.high) result.high = std::max(*result.high, *result.seconds);
            }
        }
        return result;
    }

    void reset_contributions()
    {
        roster_start_ = Clock::now();
        eligible_ = {};
        for (auto& item : deliveries_) item.eligible = {};
    }
    bool local_withdrawn() const { return local_producers_ && local_producers_->empty(); }
    void reset_supply_estimates()
    {
        schedule_comparison_.reset(); plan_comparison_.reset();
        reset_contributions();
        schedule_at_ = {};
        schedule_service_ = {};
        if (!fill_forecast_) return;
        // A change of producers ends the timing window, not the durable work.
        fill_forecast_->members = fill_forecast_->members.after(fresh_ - forecast_start_members_);
        forecast_start_members_ = fresh_; forecast_start_ = plotting_time(roster_start_);
        fill_pool_changed_ = true;
    }
    Delivery& worker_record(std::string const& id, std::string const& instance, std::string local_device)
    {
        auto const at = std::find_if(deliveries_.begin(), deliveries_.end(), [&](auto const& d)
            { return d.worker == id && d.instance == instance && d.local_device == local_device; });
        if (at != deliveries_.end()) return *at;
        if (deliveries_.size() == 128)
        {
            if (deliveries_.front().eligible.members) reset_contributions();
            deliveries_.pop_front();
        }
        return deliveries_.emplace_back(Delivery{id, instance, std::move(local_device)});
    }

    size_t active_hired_workers() const
    {
        return std::count_if(deliveries_.begin(), deliveries_.end(),
            [](auto const& d) { return !d.hired_member.expired(); });
    }

  public:
    // A saved job can supply its daily allowance before the reporter or
    // writers start. They all share this budget for the rest of the run.
    std::shared_ptr<ScratchWriteBudget> scratch_writes;
    explicit DashboardJob(Clock::time_point started = Clock::now(), std::shared_ptr<ScratchWriteBudget> budget = {})
        : started_(started), scratch_writes(budget ? std::move(budget) : std::make_shared<ScratchWriteBudget>(UINT64_MAX)) {}
    struct Route
    {
        std::string id, instance, host, gpu, endpoint;
        unsigned cpu_slots, gpu_slots;
        std::optional<uint32_t> cpu_packed_batch = {}, gpu_packed_batch = {};
        bool operator==(Route const&) const = default;
    };
    struct Progress
    {
        uint64_t fresh, inherited, files;
        double first_seconds, last_seconds, elapsed_seconds;
        uint64_t first_fresh, delivery_routes;
        std::optional<uint64_t> fresh_bytes;
        uint64_t least_delivered = 0, most_delivered = 0;
        std::string producer_scope;
    };
    using LaneFile = std::pair<size_t, uint64_t>;
    void rebind_output(std::string const& previous, std::string const& current)
    {
        std::lock_guard lock(mutex_);
        if (latest_output_ == previous) latest_output_ = current;
    }
    void plan_fill(FillCompletionForecast forecast) { plan_fill(std::move(forecast), {}); }
    void plan_fill(FillCompletionForecast forecast, Farm farm)
    {
        for (size_t i = 0; i < farm.destinations.size(); ++i)
            if (!farm.destinations[i].lane) farm.destinations[i].lane = i;
        std::lock_guard lock(mutex_);
        farm_ = std::move(farm);
        schedule_comparison_.reset();
        // Reopening after a resource wait is still the same timed job.
        compare_completion_ = compare_completion_ && !forecast.paced;
        fill_exact_ = !forecast.members.open && !forecast.members.waiting;
        fill_forecast_ = std::move(forecast); forecast_start_members_ = fresh_;
        forecast_start_ = fresh_ ? plotting_time(Clock::now()) : started_; schedule_at_ = {}; fill_pool_changed_ = false;
        plan_comparison_.reset();
        auto const now = Clock::now();
        auto const plan = remaining_fill(now);
        if (compare_completion_ && !plan.conditional_pool && !plan.members.waiting && plan.seconds && *plan.seconds > 0 && std::isfinite(*plan.seconds))
            plan_comparison_ = CompletionComparison{fresh_, plan.members.expected,
                std::chrono::duration<double>(now - started_).count(), *plan.seconds, {}};
    }
    void named_target(uint64_t members)
    {
        std::lock_guard lock(mutex_);
        named_target_ = members;
    }
    void replot_progress(Replot snapshot)
    {
        std::lock_guard lock(mutex_);
        replot_ = std::move(snapshot);
    }
    void replot_activity(DashboardFrame::Row activity)
    {
        std::lock_guard lock(mutex_);
        replot_activity_ = std::move(activity);
    }
    void schedule_fill(uint64_t remaining, double seconds, double lower_bound, char const* resource,
                       size_t unmeasured, bool storage_unmeasured, std::string missing, bool open_extent,
                       FillService service = {})
    {
        std::lock_guard lock(mutex_);
        schedule_at_ = plotting_time(Clock::now());
        if (!fill_forecast_)
        {
            if (named_target_)
            {
                auto const new_target = named_target_ - std::min(named_target_, inherited_);
                observe_schedule(new_target - std::min(new_target, fresh_), remaining, seconds, !open_extent);
            }
            return;
        }
        scheduled_at_members_ = fresh_; scheduled_members_ = remaining;
        scheduled_seconds_ = seconds; schedule_bound_ = lower_bound; schedule_resource_ = resource;
        schedule_service_ = !unmeasured && !storage_unmeasured && seconds > 0 ? service : FillService{};
        schedule_unmeasured_ = unmeasured; storage_unmeasured_ = storage_unmeasured;
        schedule_missing_ = std::move(missing);
        auto& target = fill_forecast_->members;
        auto const published = fresh_ - forecast_start_members_;
        if (target.open && !target.waiting && remaining && remaining <= UINT64_MAX - published)
        {
            auto const revised = remaining + published;
            if ((!open_extent || revised > target.expected) && revised >= target.minimum &&
                (!target.maximum || revised <= *target.maximum)) target.expected = revised;
        }
        observe_schedule(target.after(published).expected, remaining, seconds, !open_extent && !target.waiting);
    }
    void completed_fill()
    {
        std::lock_guard lock(mutex_);
        for (auto sample : {&plan_comparison_, &schedule_comparison_})
        {
            if (!*sample) continue;
            auto& prediction = **sample;
            if (fresh_ - prediction.published == prediction.remaining)
                prediction.actual_seconds = std::chrono::duration<double>(last_publication_ - started_).count() - prediction.issued_seconds;
            else sample->reset();
        }
        if (fill_forecast_) fill_forecast_->members = {};
        schedule_service_ = {};
        forecast_start_members_ = fresh_; schedule_at_ = {};
    }
    std::optional<CompletionComparison> completed_plan() const
    {
        std::lock_guard lock(mutex_);
        if (plan_comparison_ && plan_comparison_->actual_seconds) return plan_comparison_;
        return {};
    }
    std::optional<CompletionComparison> completed_schedule() const
    {
        std::lock_guard lock(mutex_);
        if (schedule_comparison_ && schedule_comparison_->actual_seconds) return schedule_comparison_;
        return {};
    }
    std::optional<FillCompletionForecast> fill_prediction() const
    {
        std::lock_guard lock(mutex_);
        if (fill_forecast_) return remaining_fill(Clock::now());
        return {};
    }
    void scratch_resources(DashboardFrame& frame, bool automatic) const
    {
        auto const devices = scratch_writes->writes();
        uint64_t written = 0;
        for (auto const& device : devices) written += std::min(device.second, UINT64_MAX - written);
        frame.scratch = DashboardFrame::Scratch{
            written, scratch_writes->limit, scratch_writes->remaining(), scratch_writes->daily()};
        if (devices.empty()) return;
        std::optional<uint64_t> published_bytes;
        long double remaining_share = 0;
        {
            std::lock_guard lock(mutex_);
            if (publications_.size() >= 2 && fresh_bytes_ && *fresh_bytes_)
            {
                published_bytes = fresh_bytes_;
                if (fill_forecast_)
                {
                    auto const eta = remaining_fill(Clock::now());
                    if (!eta.conditional_pool && !eta.members.waiting)
                        remaining_share = static_cast<long double>(eta.members.expected) / fresh_;
                }
            }
        }
        auto forecast = [&](uint64_t bytes)
        {
            auto const more = bytes * remaining_share;
            if (!(more >= 1 && more < std::ldexp(1.0L, 64))) return std::string{};
            return "   About " + dashboard_bytes(uint64_t(more)) + " more at this rate.";
        };
        // Show the job-wide projection even when a long list of devices
        // would use every remaining row. Physical drive writes may differ.
        auto detail = dashboard_bytes(written) + " written this run." + forecast(written);
        if (published_bytes) detail += "   " + dashboard_number(double(written) / *published_bytes, 2) +
            " scratch bytes per published byte so far.";
        if (frame.scratch->limit != UINT64_MAX && written * remaining_share > frame.scratch->remaining)
        {
            detail += scratch_writes->daily() ?
                " Above the current allowance. Earlier writes stop counting after 24 hours." :
                " Above the remaining allowance for this run.";
            detail += automatic ? " Auto can use incremental construction for new groups." :
                " If this job pauses, check the allowance before resuming.";
        }
        frame.add(DashboardFrame::resources, "Scratch use", std::move(detail), DashboardFrame::Section::storage);
        for (auto const& [directory, bytes] : devices)
            frame.add(DashboardFrame::resources, "Scratch writes", dashboard_bytes(bytes) + " written." +
                forecast(bytes) + "   Filesystem at " + directory, DashboardFrame::Section::storage);
    }
    // A coordinator can audit the same sealed group again after an internal reload.
    // Return whether the command has learned of a new file or a longer membership.
    bool published(uint64_t members, uint64_t inherited, std::optional<LaneFile> file = {},
                   std::string path = {}, std::optional<std::string> restored_state = {}, uint64_t bytes = 0)
    {
        if (!members) return false;
        std::lock_guard lock(mutex_);
        inherited = std::min(members, inherited);
        auto const published_members = members;
        bool new_file = true;
        if (file)
        {
            auto& ranges = lane_publications_[file->first];
            auto const ordinal = file->second;
            auto next = ranges.upper_bound(ordinal);
            auto previous = next == ranges.begin() ? ranges.end() : std::prev(next);
            if (previous != ranges.end() && ordinal <= previous->second.last)
            {
                auto& range = previous->second;
                auto const credited = ordinal == range.last ? std::min(members, range.members_in_last) : members;
                // Replaying a known file changes nothing. Rebuilding one
                // must repair the current inventory, even if the session
                // already counted the same file before a drive disappeared.
                if (credited == members && (!restored_state || path.empty())) return false;
                new_file = false;
                if (ordinal == range.last) range.members_in_last = std::max(range.members_in_last, members);
                members -= credited;
                inherited -= std::min(inherited, credited);
            }
            else
            {
                if (previous != ranges.end() && ordinal - previous->second.last == 1)
                    previous->second = {ordinal, members};
                else previous = ranges.emplace_hint(next, ordinal, PublishedRange{ordinal, members});
                if (next != ranges.end() && next->first - ordinal == 1)
                {
                    previous->second = next->second;
                    ranges.erase(next);
                }
            }
        }
        if (!path.empty())
        {
            latest_output_ = std::move(path);
            event(restored_state ? "Restored group" : "Published group",
                  (file ? dashboard_group_prefix(file->second) : "") + latest_output_);
            if (file && fill_forecast_)
            {
                bool new_visible_file = new_file || restored_state;
                uint64_t new_visible_members = restored_state ? published_members : members;
                auto prefix = farm_.visible_prefixes.find(file->first);
                if (prefix != farm_.visible_prefixes.end() && prefix->second.first == file->second)
                {
                    new_visible_file = false;
                    if (new_file || restored_state) new_visible_members -= std::min(new_visible_members, prefix->second.second);
                    farm_.visible_prefixes.erase(prefix);
                }
                farm_.observed_files += new_visible_file;
                farm_.observed_members += new_visible_members;
                if (restored_state && !new_file)
                {
                    // The fresh counter advances only for previously unseen
                    // members. Retire the rest of this repair separately.
                    fill_forecast_->members = fill_forecast_->members.after(published_members - members);
                    schedule_at_ = {};
                    plan_comparison_.reset(); schedule_comparison_.reset();
                }
                // Display order can put an offline or rebuilding drive ahead of
                // an earlier lane. Never credit an omitted drive to its stand-in.
                auto& drives = farm_.destinations;
                auto const matched = std::find_if(drives.begin(), drives.end(),
                    [&](auto const& drive) { return drive.lane == file->first; });
                if (matched != drives.end())
                {
                    auto& d = *matched;
                    if (d.files && new_visible_file) ++*d.files;
                    if (d.members) *d.members += new_visible_members;
                    if (restored_state)
                    {
                        d.state = std::move(*restored_state);
                        if (d.missing_files && *d.missing_files) --*d.missing_files;
                        if (d.missing_members) *d.missing_members -= std::min(*d.missing_members, published_members);
                    }
                }
            }
        }
        if (!members) return false;
        if (new_file) ++files_;
        inherited_ += inherited;
        if (members == inherited) return true;
        fresh_ += members - inherited;
        // A grown or resumed prefix has no exact byte split. Keep counting
        // new members, but don't charge the old bytes to this invocation.
        if (!new_file || inherited || !bytes || (fresh_bytes_ && bytes > UINT64_MAX - *fresh_bytes_))
            fresh_bytes_.reset();
        else if (fresh_bytes_) *fresh_bytes_ += bytes;
        last_publication_ = Clock::now();
        if (first_publication_ == Clock::time_point{}) { first_publication_ = last_publication_; first_fresh_ = fresh_; }
        publications_.push_back({last_publication_, plotting_time(last_publication_), fresh_});
        if (publications_.size() > 32) publications_.pop_front();
        return true;
    }
    Progress progress(bool identify_producers = false) const
    {
        std::lock_guard lock(mutex_);
        Progress result{fresh_, inherited_, files_,
                fresh_ ? std::chrono::duration<double>(first_publication_ - started_).count() : 0,
                fresh_ ? std::chrono::duration<double>(last_publication_ - started_).count() : 0,
                std::chrono::duration<double>(Clock::now() - started_).count(), first_fresh_,
                0, fresh_bytes_};
        // A restart, a late delivery or speculative work can make the delivery
        // window differ from the published members. Never scale those shares.
        bool comparable = fresh_ >= 4 && eligible_.members == fresh_ && compare_completion_;
        uint64_t least = fresh_, most = 0;
        for (auto const& d : deliveries_) if (d.members)
        {
            ++result.delivery_routes;
            comparable &= d.eligible.members == d.members;
            least = std::min(least, d.members);
            most = std::max(most, d.members);
        }
        if (comparable && most)
        {
            result.least_delivered = least;
            result.most_delivered = most;
            // Only the final calibration needs the contributing routes.
            // Arrival order can vary between runs on identical hardware.
            if (identify_producers)
            {
                std::vector<std::string> routes;
                for (auto const& d : deliveries_) if (d.members)
                {
                    std::ostringstream key;
                    // Only stable identifiers belong in calibration. The
                    // controller discards runs with a live roster change.
                    key << std::quoted(d.worker) << ' ' << std::quoted(d.local_device);
                    routes.push_back(key.str());
                }
                std::sort(routes.begin(), routes.end());
                for (auto const& route : routes) result.producer_scope += '\n' + route;
            }
        }
        return result;
    }
    void inherited_snapshot(uint64_t files, uint64_t members)
    {
        std::lock_guard lock(mutex_);
        inherited_ += members;
        files_ += files;
    }
    void local_producers(std::string names)
    {
        std::lock_guard lock(mutex_);
        if (local_producers_ == names) return;
        if (local_producers_ || eligible_.members || schedule_at_ != Clock::time_point{}) reset_supply_estimates();
        if (local_producers_ || names.empty()) local_gpu_status_.clear();
        local_producers_ = std::move(names);
    }
    void granted(std::string target, Construction construction, double expected_seconds, std::optional<uint64_t> ordinal = {})
    {
        std::lock_guard lock(mutex_);
        waiting_.erase(target);
        event("Construction admitted", dashboard_group_prefix(ordinal) + construction.detail() + "   " + target);
        if (grants_.size() < 256 || grants_.contains(target))
            grants_.insert_or_assign(std::move(target), Grant{std::move(construction), Clock::now(), expected_seconds, ordinal});
    }
    std::string change_construction(std::string const& target, std::string_view method)
    {
        std::lock_guard lock(mutex_);
        auto const it = grants_.find(target);
        if (it == grants_.end() || it->second.construction.method == method) return {};
        auto& construction = it->second.construction;
        construction.method = method;
        if (method != "external") construction.scratch.clear();
        auto text = construction.detail();
        event("Construction changed", text + "   " + target);
        return text;
    }
    void waiting(std::string target, std::string resource, std::string holder)
    {
        std::lock_guard lock(mutex_);
        if (auto it = waiting_.find(target); it != waiting_.end())
        {
            it->second.resource = std::move(resource);
            it->second.holder = std::move(holder);
        }
        else if (waiting_.size() < 256)
            waiting_.emplace(std::move(target), AdmissionWait{Clock::now(), std::move(resource), std::move(holder)});
    }
    void released(std::string const& target, std::string const& published_path)
    {
        std::lock_guard lock(mutex_);
        waiting_.erase(target);
        auto const it = grants_.find(target);
        if (it == grants_.end()) return;
        if (!published_path.empty())
        {
            auto const actual = std::chrono::duration<double>(Clock::now() - it->second.since).count();
            if (decisions_.size() == 32) decisions_.pop_front();
            ++decision_count_;
            std::string detail = dashboard_group_prefix(it->second.ordinal) + dashboard_number(actual) + " s from grant to publication";
            if (it->second.expected > 0) detail += "   forecast " + dashboard_number(it->second.expected) + " s";
            decisions_.push_back({"Published", detail + "   " + published_path, DashboardFrame::Section::published});
        }
        grants_.erase(it);
    }
    void pacing(std::string status, Wait wait = Wait::pace)
    {
        std::lock_guard lock(mutex_);
        set_parked(!status.empty());
        // Neither forecast includes time parked for a rate or resource.
        // Clearing the countdown cannot restore comparability.
        if (!status.empty())
        {
            compare_completion_ = false;
            plan_comparison_.reset(); schedule_comparison_.reset();
        }
        pacing_ = std::move(status);
        wait_ = wait;
        if (wait == Wait::all_drives)
        {
            // Clearing the wait can precede the next drive audit in plan_fill.
            farm_.counts_stale = true;
            for (auto& drive : farm_.destinations)
                if (drive.state != "detached")
                {
                    drive.inspected = false;
                    drive.state = "offline";
                }
        }
    }
    void finish_admissions()
    {
        std::lock_guard lock(mutex_);
        grants_.clear();
        waiting_.clear();
        set_parked(false);
        pacing_.clear();
    }
    // A fill can release its executor to wait for resources or change pools.
    // Delivered work belongs to the job, capacity belongs to the old executor.
    void reset_producers()
    {
        std::lock_guard lock(mutex_);
        local_producers_.reset();
        local_gpu_status_.clear();
        previous_routes_.clear();
        registered_.reset();
        roster_complete_ = false;
        last_slots_ = last_k_ = last_strength_ = 0;
        roster_state_.clear();
        admission_rows_.clear();
        pool_wait_ = {};
        reset_supply_estimates();
    }
    // The receiver owns this activity until it accepts the member or exits.
    // A cancelled order cannot leave the farm showing a busy provider.
    std::shared_ptr<uint64_t const> hired_member(std::string const& order, uint64_t member)
    {
        std::lock_guard lock(mutex_);
        auto& record = worker_record(order, "market", {});
        record.hired = true;
        auto active = std::make_shared<uint64_t const>(member);
        record.hired_member = active;
        return active;
    }
    std::optional<std::string> delivery(std::string const& id, std::string const& instance, uint64_t members,
                                        uint64_t bytes, uint64_t ns, uint64_t worker_ns, uint64_t send_ns,
                                        uint64_t receiver_ns, uint32_t ingress, std::string local_device = {},
                                        std::optional<std::string> const& broker_pool_id = {}, bool hired = false)
    {
        std::lock_guard lock(mutex_);
        if (broker_pool_id) pool_history_.delivered(*broker_pool_id, members,
            uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started_).count()));
        auto& record = worker_record(id, instance, std::move(local_device));
        record.hired = hired;
        bool const first = !record.members;
        record.members += members;
        record.bytes += bytes;
        record.last_seconds = double(ns) / 1e9;
        record.last_units = members;
        record.last_bytes = bytes;
        record.worker_ns = worker_ns;
        record.send_ns = send_ns;
        record.receiver_ns = receiver_ns;
        record.ingress = ingress;
        auto const route = std::find_if(previous_routes_.begin(), previous_routes_.end(),
                                        [&](auto const& r) { return r.id == id && r.instance == instance; });
        // A worker can finish an assignment after leaving. Keep the delivery
        // in job totals, but never price it as capacity of the new roster.
        bool const eligible = !record.local_device.empty() ? !local_withdrawn() && !local_gpu_status_.contains(record.local_device) :
            roster_complete_ && route != previous_routes_.end() && (route->cpu_slots || route->gpu_slots);
        if (members && !hired && eligible)
        {
            auto const ms = uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - roster_start_).count());
            record.eligible.add(ms, members);
            eligible_.add(ms, members);
        }
        if (route != previous_routes_.end() && !route->host.empty()) record.last_host = route->host;
        auto const source = hired ? "Hired " + id : !record.local_device.empty() ? "Local " + record.local_device :
            route == previous_routes_.end() || route->host.empty() ? id : route->host;
        latest_delivery_ = source + "   " + std::to_string(members) + (members == 1 ? " member" : " members");
        event("Accepted delivery", latest_delivery_);
        if (first) return source;
        return {};
    }
    std::string roster(uint8_t k, uint8_t strength, unsigned slots, bool sampled, bool observed, bool complete,
                       std::vector<Route> const& routes, std::optional<unsigned> registered = {},
                       std::vector<DashboardFrame::Row> admission = {}, DashboardFrame::Row wait = {})
    {
        std::lock_guard lock(mutex_);
        std::string change;
        bool changed_supply = last_k_ && (roster_complete_ != (observed && complete) ||
            k != last_k_ || strength != last_strength_);
        if (observed && complete && roster_complete_ && k == last_k_ && strength == last_strength_)
        {
            unsigned joined = 0, left = 0;
            auto has = [](auto const& list, Route const& candidate) {
                return std::any_of(list.begin(), list.end(), [&](auto const& r) {
                    return r.id == candidate.id && r.instance == candidate.instance;
                });
            };
            std::string first;
            for (auto const& route : routes)
                if (!has(previous_routes_, route))
                {
                    if (!joined++) first = route.host.empty() ? route.id : route.host;
                }
            for (auto const& route : previous_routes_)
                if (!has(routes, route)) ++left;
            changed_supply = joined || left || slots != last_slots_ || std::any_of(routes.begin(), routes.end(),
                [&](auto const& route) { return std::find(previous_routes_.begin(), previous_routes_.end(), route) == previous_routes_.end(); });
            if (joined)
                change = (joined == 1 ? first : std::to_string(joined) + " workers") + " now eligible for new work";
            if (left)
                change += (change.empty() ? "" : ". ") + std::to_string(left) +
                          (left == 1 ? " worker left the eligible pool" : " workers left the eligible pool");
        }
        if (changed_supply) reset_supply_estimates();
        bool const new_registration = change.empty() && registered && registered_ && *registered > *registered_;
        if (!wait.value.empty() && (new_registration || wait.value != pool_wait_.value || wait.detail != pool_wait_.detail))
        {
            if (new_registration) change = "Worker registered";
            if (!change.empty()) change += ". ";
            change += wait.value + ". " + wait.detail;
        }
        else if (new_registration) change = "Worker registered. Waiting for an eligible assignment.";
        pool_wait_ = std::move(wait);
        registered_ = registered;
        admission_rows_ = std::move(admission);
        previous_routes_ = routes;
        last_slots_ = slots;
        roster_complete_ = observed && complete;
        last_k_ = k;
        last_strength_ = strength;
        roster_state_ = std::to_string(slots) + (slots == 1 ? " eligible slot for k" : " eligible slots for k") + std::to_string(k) + " strength " +
                        std::to_string(strength);
        if (!sampled)
            roster_state_ = "Broker capacity unavailable. Waiting for a fresh observation.";
        else if (!observed)
            roster_state_ += "   roster unavailable";
        else if (!complete)
            roster_state_ += "   partial roster";
        if (!change.empty())
        {
            ++decision_count_;
            if (decisions_.size() == 32) decisions_.pop_front();
            decisions_.push_back({"Worker availability", change + "   Existing grants finish. The owner re-evaluates remaining work.", DashboardFrame::Section::choices});
        }
        return change;
    }
    // The progress reporter starts the generation clock when it requests a
    // member. Waiting for a pool slot need not mean any worker is plotting.
    std::string generation_wait() const
    {
        std::lock_guard lock(mutex_);
        if (pool_wait_.value.empty() || active_hired_workers()) return {};
        return pool_wait_.value;
    }
    void failed_delivery(std::string const& id, std::string const& instance, std::string_view cause)
    {
        std::lock_guard lock(mutex_);
        auto& record = worker_record(id, instance, {});
        ++record.failures;
        record.last_failure = cause;
    }
    void local_gpu_health(std::string const& device, std::string const& cause, bool waiting_for_memory)
    {
        std::lock_guard lock(mutex_);
        if (local_withdrawn()) return;
        // Changing the reason for an unavailable GPU leaves the same producers.
        if (local_gpu_status_.contains(device) != (!cause.empty() || waiting_for_memory)) reset_supply_estimates();
        if (!cause.empty()) local_gpu_status_[device] = {"GPU recovering", cause};
        else if (waiting_for_memory) local_gpu_status_[device] = {"Waiting for GPU memory", {}};
        else local_gpu_status_.erase(device);
    }
    void decision(std::string chosen, std::string why)
    {
        std::lock_guard lock(mutex_);
        if (!decisions_.empty() && decisions_.back().value == chosen && decisions_.back().detail == why) return;
        ++decision_count_;
        if (decisions_.size() == 32) decisions_.pop_front();
        decisions_.push_back({std::move(chosen), std::move(why), DashboardFrame::Section::choices});
    }
    void fill(DashboardFrame& frame, bool shared, uint64_t target = 0, bool exact_target = false,
              std::span<DashboardFrame::Row const> phase_readings = {}, bool generation_only = false) const
    {
        std::lock_guard lock(mutex_);
        frame.sharing = shared ? DashboardFrame::Sharing::enrolled : DashboardFrame::Sharing::local;
        auto const now = Clock::now();
        auto const elapsed = std::chrono::duration<double>(now - started_).count();
        auto const last = std::chrono::duration<double>(last_publication_ - started_).count();
        if (shared || !pool_history_.empty()) frame.pool_generation = pool_history_.snapshot(
            uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now - started_).count()));
        else frame.pool_generation.reset();
        frame.role = DashboardFrame::Role::fill;
        frame.elapsed_seconds = uint64_t(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::seconds>(now - started_).count()));
        frame.latest_output = latest_output_;
        frame.ledger = farm_.destinations;
        frame.omitted_destinations = farm_.omitted;
        // The current audit excludes missing and unavailable groups. The
        // session counters also remember publications before a drive loss.
        bool const audited = fill_forecast_ && !farm_.destinations.empty();
        auto const durable = audited ? farm_.observed_members : fresh_ + inherited_;
        auto const files = audited ? farm_.observed_files : files_;
        auto const inherited = std::max(durable, fresh_ + inherited_) - fresh_;
        bool const changed = durable < fresh_ + inherited_;
        auto const limit = fill_forecast_ ? farm_.member_limit : target ? std::optional{target} : std::nullopt;
        if (fill_forecast_) exact_target = fill_exact_;
        if (frame.collect_details)
            frame.publication = DashboardFrame::Publication{durable, files, farm_.counts_stale,
                fresh_ ? std::optional<double>(last / fresh_) : std::nullopt};
        frame.metrics[0] = {"Per new member", fresh_ ? dashboard_pace(last / fresh_) : "Awaiting publication"};
        frame.metrics[1] = {farm_.counts_stale ? DashboardFrame::last_known_members : "Members on disk", std::to_string(durable)};
        frame.progress.reset(); frame.member_limit_progress.reset();
        if (!farm_.counts_stale && limit && *limit && durable <= *limit)
        {
            frame.metrics[1].detail += (exact_target ? " / " : "   up to ") + std::to_string(*limit);
            (exact_target ? frame.progress : frame.member_limit_progress).emplace(durable, *limit);
        }
        frame.metrics[2] = {farm_.counts_stale ? "Last known groups" : "Groups published", std::to_string(files)};
        if (!farm_.counts_stale && fill_forecast_ && exact_target && !farm_.destinations.empty() && !farm_.omitted)
        {
            std::optional<uint64_t> planned = 0;
            for (auto const& drive : farm_.destinations)
            {
                if (!drive.planned_files || *drive.planned_files > UINT64_MAX - *planned) { planned.reset(); break; }
                *planned += *drive.planned_files;
            }
            if (planned && *planned && files <= *planned) frame.metrics[2].detail += " / " + std::to_string(*planned);
        }
        auto& compute = frame.panels[0]; compute.heading = "Compute";
        auto const hired_active = active_hired_workers();
        if (hired_active) compute.rows[0] = {"Hired workers", std::to_string(hired_active) + " active"};
        else if (shared && roster_complete_ && previous_routes_.size() == 1)
        {
            auto const& route = previous_routes_.front();
            compute.rows[0] = {"Eligible worker", route.host.empty() ? route.id : route.host};
        }
        else compute.rows[0] = {"Source", !shared ? "Local plotting" : roster_complete_ ?
            std::to_string(previous_routes_.size()) + " eligible workers" : "Awaiting full worker roster"};
        if (!shared && !hired_active && local_producers_ && !local_producers_->empty()) compute.rows[0] = {"Local producers", *local_producers_};
        else if (!shared && !hired_active && !grants_.empty()) compute.rows[0] = {"Producer", grants_.begin()->second.construction.producer};
        if (!shared && latest_delivery_.empty()) compute.rows[1] = {"Worker pool", "Not in use"};
        else compute.rows[1] = {"Last delivery", latest_delivery_.empty() ? "None yet" : latest_delivery_};
        compute.rows[2] = {"Construction", grants_.size() == 1 ? grants_.begin()->second.construction.summary() :
            std::to_string(grants_.size()) + " active groups"};
        if (!waiting_.empty()) compute.rows[2].detail += "   " + std::to_string(waiting_.size()) + " waiting";
        if (shared) compute.rows[3] = {hired_active ? "Volunteer pool" : "Pool capacity", !pool_wait_.value.empty() ? pool_wait_.value :
            roster_state_.empty() ? "Awaiting capacity observation" : roster_state_};
        else if (!local_gpu_status_.empty())
            compute.rows[3] = {local_gpu_status_.begin()->first, local_gpu_status_.begin()->second.value};
        if (local_producers_ && !local_producers_->empty())
        {
            frame.add(DashboardFrame::resources, "Local producers", *local_producers_);
            frame.add(DashboardFrame::workers, "Local producers", *local_producers_, DashboardFrame::Section::local);
        }
        auto& destination = frame.panels[1]; destination.heading = "Destination";
        auto const count = farm_.destinations.size() + farm_.omitted;
        if (count) destination.rows[0] = {"Storage", count == 1 && !farm_.destinations.empty() ?
            farm_.destinations.front().path : std::to_string(count) + " destinations"};
        else if (!grants_.empty()) destination.rows[0] = {"Output", grants_.begin()->first};
        if (count == 1 && !farm_.destinations.empty()) destination.rows[1] = {"State", farm_.destinations.front().state_label()};
        else if (count)
        {
            auto const inspected = std::count_if(farm_.destinations.begin(), farm_.destinations.end(),
                [](auto const& drive) { return drive.inspected; });
            destination.rows[1] = {"Inspected", (farm_.omitted ? "At least " : "") + std::to_string(inspected) + " / " + std::to_string(count)};
        }
        if (!waiting_.empty() && !count) destination.rows[1] = {"Waiting for", waiting_.begin()->second.resource};
        destination.rows[2] = {changed ? "This run" : "Members", std::to_string(fresh_) + " new   " + std::to_string(inherited) + " inherited"};
        destination.rows[3] = {"Last new publication", fresh_ ?
            dashboard_number(std::chrono::duration<double>(now - last_publication_).count(), 1) + " s ago" : "None this run"};
        if (!replot_activity_.value.empty() && (pacing_.empty() || replot_activity_.section != DashboardFrame::Section::waiting))
        {
            auto const& step = replot_activity_;
            if (frame.state.empty() || step.section == DashboardFrame::Section::waiting) frame.state = step.value;
            frame.add(DashboardFrame::overview, step.value, step.detail);
            frame.add(DashboardFrame::decisions, step.value, step.detail, step.section);
        }
        frame.add(DashboardFrame::stages, "Publish", std::to_string(files) + (files == 1 ? " group" : " groups") +
            (farm_.counts_stale ? " at last check" : " on disk"));
        for (auto const& row : phase_readings) frame.add(DashboardFrame::stages, row.value, row.detail);
        frame.activity_start = frame.rows[DashboardFrame::stages].size();
        auto event_it = events_.rbegin();
        auto decision_it = decisions_.rbegin();
        while (event_it != events_.rend() || decision_it != decisions_.rend())
        {
            bool const scheduling = decision_it != decisions_.rend() && (event_it == events_.rend() || decision_it->at >= event_it->at);
            auto const at = scheduling ? decision_it->at : event_it->at;
            frame.add(DashboardFrame::stages, scheduling ? decision_it->value : event_it->action,
                dashboard_clock(uint64_t(std::chrono::duration_cast<std::chrono::seconds>(at - started_).count())) +
                " from start   " + (scheduling ? decision_it->detail : event_it->detail),
                scheduling ? decision_it->section : DashboardFrame::Section::general);
            if (scheduling) ++decision_it;
            else ++event_it;
        }
        // Generation includes time spent acquiring a worker. Report the pool's
        // admission observation without attributing occupied slots to this job.
        if (generation_only && hired_active) frame.state = "Hired work in progress";
        else if (generation_only && shared && !pool_wait_.value.empty()) frame.state = pool_wait_.value;
        else if (frame.state.empty() && !grants_.empty()) frame.state = "Constructing";
        frame.summary = std::to_string(fresh_) + (fresh_ == 1 ? " new durable member   " : " new durable members   ") +
                        (fresh_ ? dashboard_pace(last / fresh_) + " through last publication"
                                : "Waiting for first new publication");
        frame.add(DashboardFrame::overview,
                  (farm_.counts_stale ? "At last check   " : "") + std::to_string(files) + (files == 1 ? " published file   " : " published files   ") +
                  std::to_string(inherited) + (inherited == 1 ? " inherited member" : " inherited members") +
                  (changed ? " this run" : ""));
        frame.add(DashboardFrame::overview,
                  "Elapsed  " + dashboard_number(elapsed, 1) + " s" +
                      (fresh_ ? "    Last new publication  " + dashboard_number(last, 1) + " s" : ""),
                  fresh_
                      ? "First new publication at " +
                            dashboard_number(std::chrono::duration<double>(first_publication_ - started_).count(), 1) +
                            " s"
                      : "");
        auto release = [&](Grant const& grant) {
            if (!grant.expected) return std::string("Release time unmeasured");
            auto const remaining = grant.expected - std::chrono::duration<double>(now - grant.since).count();
            return remaining > 0 ? "Estimated release in " + dashboard_number(remaining, 1) + " s"
                                 : std::string("Past estimated release");
        };
        if (!waiting_.empty())
        {
            auto const& [target, wait] =
                *std::min_element(waiting_.begin(), waiting_.end(),
                                  [](auto const& a, auto const& b) { return a.second.since < b.second.since; });
            if (frame.state.empty()) frame.state = "Waiting for " + wait.resource;
            auto describe_wait = [&](AdmissionWait const& entry) {
                std::string detail = "Waiting for " + entry.resource + ". ";
                if (auto held = grants_.find(entry.holder); held != grants_.end())
                    detail += "In use by " + held->first + ". " + release(held->second) + ". ";
                detail += "The scheduler checks again automatically.";
                return detail;
            };
            frame.add(DashboardFrame::overview,
                      "Longest wait   " + wait.resource + "   " +
                          dashboard_number(std::chrono::duration<double>(now - wait.since).count(), 1) + " s",
                      target + "   " + describe_wait(wait));
            frame.add(DashboardFrame::decisions, target, describe_wait(wait), DashboardFrame::Section::waiting);
            for (auto const& [other, entry] : waiting_)
                if (other != target) frame.add(DashboardFrame::decisions, other, describe_wait(entry), DashboardFrame::Section::waiting);
        }
        if (frame.state.empty()) frame.state = "Running";
        // Comparisons are job notes, independent of the timed scheduling history.
        if (plan_comparison_)
            frame.add(DashboardFrame::decisions, "Initial fill estimate", plan_comparison_->description("Previous fills predicted"));
        if (schedule_comparison_)
            frame.add(DashboardFrame::decisions, "Final publication forecast", schedule_comparison_->description("Scheduler predicted"));
        size_t shown_grants = 0;
        for (auto const& [target, grant] : grants_)
        {
            if (shown_grants++ == 32)
            {
                frame.add(DashboardFrame::decisions, std::to_string(grants_.size() - 32) + " more active grants", {}, DashboardFrame::Section::active);
                break;
            }
            auto const details = grant.construction.detail();
            if (shown_grants == 1)
                frame.add(DashboardFrame::overview, "Group construction", details + "   Output " + target);
            frame.add(DashboardFrame::resources, "Group construction", details + "   Output " + target);
            frame.add(DashboardFrame::decisions, target, details + "   active for " +
                dashboard_number(std::chrono::duration<double>(now - grant.since).count(), 1) + " s. " +
                release(grant), DashboardFrame::Section::active);
        }
        if (fill_forecast_)
        {
            auto const forecast = remaining_fill(now);
            if (forecast.members.waiting) frame.summary = "Waiting for a destination or policy change";
            else if (forecast.seconds)
            {
                std::ostringstream estimate;
                estimate << "Estimated " << std::fixed << std::setprecision(*forecast.seconds < 60 ? 0 : 1);
                FillComparison::Range{*forecast.seconds, *forecast.seconds}.elapsed(estimate, 1);
                frame.summary = estimate.str() + (forecast.paced ? " if pacing allows" : " to final publication");
            }
            else if (forecast.members.expected) frame.summary = fresh_ ? "Awaiting next publication" : "Awaiting first publication";
            std::string detail = forecast.evidence_description();
            std::string_view limit = forecast.limiting_resource;
            if (!shared && !hired_active && limit == "generation and delivery") limit = "local generation";
            if (forecast.schedule_observed && forecast.scheduled_members < forecast.members.expected)
                detail += " The current schedule covers " + std::to_string(forecast.scheduled_members) + " members.";
            if (forecast.members.expected && limit != "unknown" && limit != "unmeasured")
                detail += " Limited by " + std::string(limit) + ".";
            if (forecast.conditional_pool && !fresh_) detail += " Plotting checks the current pool capacity.";
            if (forecast.unmeasured_lanes) detail += " Destinations with unmeasured costs: " + std::to_string(forecast.unmeasured_lanes) + ".";
            if (forecast.shared_storage_unmeasured) detail += " Shared storage bandwidth is unmeasured.";
            if (!forecast.unmeasured_costs.empty()) detail += " Still unmeasured: " + forecast.unmeasured_costs + ".";
            if (pacing_.empty())
            {
                if (auto date = forecast.finish_time(); !date.empty()) detail += " Estimated finish " + date + " local time.";
                frame.add(DashboardFrame::overview, forecast.description(), std::move(detail));
                if (auto advice = forecast.advice(limit); forecast.members.expected && !advice.empty())
                    frame.add(DashboardFrame::overview, "Limiting resource   " + std::string(limit), std::move(advice),
                        DashboardFrame::Section::active);
                if (forecast.schedule_observed && scheduled_members_ && std::isfinite(scheduled_seconds_) &&
                    forecast.members.expected == forecast.scheduled_members &&
                    forecast.service.samples && forecast.service.consistent && !forecast.service.partial)
                {
                    auto const minimum = forecast.service.baseline.low;
                    auto const scheduled = scheduled_seconds_ / scheduled_members_;
                    auto explanation = "At the last scheduling decision, " + std::to_string(scheduled_members_) +
                        " members remained. Modeled seconds per member for overlapping stages";
                    for (size_t i = 0; i < schedule_service_.seconds.size(); ++i)
                        if (auto seconds = schedule_service_.seconds[i]; seconds > 0 && seconds <= scheduled)
                        {
                            auto const label = std::string(FillService::names[i]);
                            explanation += "   " + label + " " + dashboard_number(seconds, 3);
                            // Show the share of scheduled time needed by each
                            // overlapping stage, not a device activity reading.
                            auto const share = seconds / scheduled;
                            auto const cells = size_t(std::lround(share * 10));
                            auto const bar = "[" + std::string(cells, '#') + std::string(10 - cells, '-') + "]";
                            auto info = "The schedule needs " + dashboard_number(seconds, 3) + " s/member for " +
                                label + " out of " + dashboard_number(scheduled, 3) +
                                " s/member. Stages overlap. These estimates do not measure device utilization.";
                            if (seconds == minimum) info += " This stage sets the modeled minimum.";
                            frame.add(DashboardFrame::resources, "Model   " + bar + "   " + dashboard_number(100 * share, 0) +
                                "%   " + label, std::move(info));
                        }
                    explanation += ". The slowest stage sets the minimum. Queues and finishing work can add time. "
                        "See Resources for the share of scheduled time each stage needs.";
                    frame.add(DashboardFrame::overview, "Schedule   " + dashboard_number(scheduled, 3) +
                        " s/member   modeled minimum " + dashboard_number(minimum, 3) + "   " +
                        dashboard_number(100 * minimum / scheduled, 0) + "% of modeled peak rate", std::move(explanation));
                }
            }
        }
        if (replot_) replot_->describe(frame);
        else for (auto const& row : farm_.plan)
            frame.add(DashboardFrame::farm, row.value, row.detail, DashboardFrame::Section::farm_plan);
        if (!pacing_.empty())
        {
            frame.state = wait_ == Wait::pace ? "Pacing" : "Waiting";
            frame.summary = pacing_;
            frame.add(DashboardFrame::overview, pacing_,
                wait_ == Wait::inventory ?
                "Check read access to the saved plot directories. Fill retries automatically every 30 seconds. Ctrl-C in the plotting terminal stops safely." :
                wait_ == Wait::drives || wait_ == Wait::all_drives ?
                "Reconnect the original drives. Check the Farm view for paths. Fill resumes automatically. Ctrl-C in the plotting terminal stops safely." :
                wait_ == Wait::memory ?
                "Free host RAM or let other work finish. Fill retries for up to five minutes. Ctrl-C in the plotting terminal stops safely." :
                wait_ == Wait::scratch ?
                "The rolling scratch allowance renews automatically. Ctrl-C in the plotting terminal stops safely. Keep the same daily limit on resume." :
                "The next group starts automatically. To remove the limit, stop safely and resume with --pace unlimited.",
                DashboardFrame::Section::waiting);
        }
        if (publications_.size() > 1)
        {
            auto const& first = publications_.front();
            auto const count = fresh_ - first.members;
            auto const rate = std::chrono::duration<double>(last_publication_ - first.at).count() / count;
            frame.add(DashboardFrame::overview, "Recent  " + dashboard_pace(rate) + " across " +
                std::to_string(count) + (count == 1 ? " member" : " members"), {}, DashboardFrame::Section::published);
            if (publications_.size() >= 3)
            {
                std::vector<double> intervals;
                for (size_t i = 1; i < publications_.size(); ++i)
                {
                    auto const& next = publications_[i];
                    auto const& previous = publications_[i - 1];
                    intervals.push_back(std::chrono::duration<double>(next.at - previous.at).count() /
                        (next.members - previous.members));
                }
                auto const [low, high] = std::minmax_element(intervals.begin(), intervals.end());
                auto const remaining = target > fresh_ + inherited_ ? target - fresh_ - inherited_ : 0;
                frame.add(DashboardFrame::overview,
                          "Publication intervals  " + dashboard_number(*low) + " to " + dashboard_number(*high) +
                              " s/member",
                          std::to_string(intervals.size()) +
                              " observed intervals. Concurrent files can publish close together." +
                              (remaining ? " At those rates the remaining " + std::to_string(remaining) +
                                               " members take " + dashboard_number(remaining * *low, 0) + " to " +
                                               dashboard_number(remaining * *high, 0) + " s."
                                         : ""));
            }
            if (!fill_forecast_ && target > fresh_ + inherited_)
                frame.add(DashboardFrame::overview, "Estimated remaining at recent rate  " +
                                                        dashboard_number((target - fresh_ - inherited_) * rate, 0) +
                                                        " s");
        }
        if (target) frame.add(DashboardFrame::overview, "Target  " + std::to_string(target) + " members");
        if (shared)
            frame.add(DashboardFrame::workers, "Pool capacity",
                      roster_state_.empty() ? "Waiting for a broker capacity observation" : roster_state_, DashboardFrame::Section::pools);
        else
            frame.add(DashboardFrame::workers, "Local plotting", "This job is using local resources", DashboardFrame::Section::local);
        if (shared)
        {
            if (!pool_wait_.value.empty())
            {
                if (!hired_active) frame.add(DashboardFrame::overview, pool_wait_.value, pool_wait_.detail);
                frame.add(DashboardFrame::workers, hired_active ? "Volunteer pool   " + pool_wait_.value : pool_wait_.value,
                    pool_wait_.detail, DashboardFrame::Section::waiting);
            }
            for (auto const& row : admission_rows_)
                frame.add(DashboardFrame::workers, row.value, row.detail, DashboardFrame::Section::pools);
        }
        for (auto const& [device, status] : local_gpu_status_)
            frame.add(DashboardFrame::workers, "Local " + device,
                      status.value + (status.detail.empty() ? "" : "   " + status.detail), DashboardFrame::Section::waiting);
        auto const ms = uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now - roster_start_).count());
        auto const first = DashboardPoolHistory::first_second(ms);
        auto const window = ms - first * 1000;
        auto const recent = eligible_.reading(ms, first).recent_members;
        bool const measured = pacing_.empty() && schedule_at_ != Clock::time_point{} && scheduled_at_members_ == fresh_ &&
            scheduled_seconds_ > std::chrono::duration<double>(plotting_time(now) - schedule_at_).count() &&
            scheduled_members_ && scheduled_seconds_ / scheduled_members_ >= schedule_service_.floor();
        auto worker_row = [&](Route const* route, Delivery const* d) {
            bool const local = d && !d->local_device.empty();
            bool const hired = d && d->hired;
            auto const name = hired ? "Hired " + d->worker : local ? "Local " + d->local_device : route && !route->host.empty() ? route->host :
                d && !d->last_host.empty() ? d->last_host : (route ? route->id : d->worker).substr(0, 12);
            std::string detail;
            if (d && d->members) detail = std::to_string(d->members) + " delivered   ";
            if (local && local_withdrawn()) detail += "Not taking new work for this job. ";
            if (hired)
            {
                if (auto member = d->hired_member.lock())
                    detail += "Working on member " + std::to_string(*member) + ". Proof checks precede acceptance. ";
                else if (!d->members) return;
            }
            auto const reading = d ? d->eligible.reading(ms, first) : DashboardFrame::PoolPerformance{};
            std::optional<double> delay;
            if (reading.seconds_per_member(window))
            {
                detail += dashboard_pool_pace(reading, window) + "   ";
                if (measured) delay = schedule_service_.delay_without(reading.recent_members, recent, scheduled_members_);
                if (delay) detail += *delay > 0 ?
                    "Est. " + (*delay < 0.1 ? std::string("<0.1") : dashboard_number(*delay, 1)) + " s saved   " :
                    "No modeled gain   ";
            }
            if (route)
            {
                auto const gpu = route->gpu.empty() ? "GPU" : route->gpu;
                if (route->cpu_slots && route->gpu_slots)
                    detail += "Shared limits   CPU up to " + std::to_string(route->cpu_slots) +
                        "   " + gpu + " up to " + std::to_string(route->gpu_slots) + ". ";
                else
                {
                    auto const slots = route->gpu_slots ? route->gpu_slots : route->cpu_slots;
                    detail += std::to_string(slots) + (slots == 1 ? " eligible slot" : " eligible slots") +
                        "   " + (route->gpu_slots ? gpu : "CPU") + ". ";
                }
            }
            if (d && d->failures) detail += std::to_string(d->failures) +
                (d->failures == 1 ? " failed assignment. " : " failed assignments. ") + d->last_failure + ". ";
            if (d && d->members)
            {
                detail += "Last batch " + dashboard_number(d->last_seconds) + " s for " + std::to_string(d->last_units) +
                    (d->last_units == 1 ? " member." : " members.");
                if (local) detail += " Owner elapsed includes admission and in-process delivery.";
                else if (hired) detail += " Includes transfer, proof checks and acceptance. Total validated " +
                    dashboard_bytes(d->bytes) + ". Check market status for receipts and settlement.";
                else
                {
                    detail += " Payload " + dashboard_bytes(d->last_bytes) + ". Worker " +
                        dashboard_number(double(d->worker_ns) / 1e9) + " s, send " + dashboard_number(double(d->send_ns) / 1e9) +
                        " s, receiver " + dashboard_number(double(d->receiver_ns) / 1e9) + " s (may overlap)." +
                        (d->ingress ? " Owner interface index " + std::to_string(d->ingress) + "." : "") +
                        " Total validated " + dashboard_bytes(d->bytes) + ".";
                }
            }
            if (route && !d) detail += "Eligible. Waiting for an assignment or a first delivery. ";
            if (reading.recent_members && recent)
            {
                detail += " Share of eligible deliveries over the last " + dashboard_number(double(window) / 1000, 1) +
                    " s was " + dashboard_number(100. * reading.recent_members / recent, 1) + "%.";
                if (delay) detail += " Estimated savings compare the modeled minimum for " +
                    std::to_string(scheduled_members_) + " scheduled members with and without this worker, holding other rates fixed.";
            }
            if (!local && !hired)
            {
                if (route) detail += " Endpoint " + route->endpoint + ".";
                else detail += " Currently outside the observed eligible roster.";
                detail += " Worker ID " + (route ? route->id : d->worker) + ". Instance " + (route ? route->instance : d->instance) + ".";
            }
            if (frame.collect_details && frame.contributions.size() < DashboardFrame::row_limit)
            {
                auto const device = local ? d->local_device : hired ? std::string("Paid worker") :
                    route && !route->gpu.empty() ? route->gpu : route && !route->gpu_slots ? std::string("CPU") : std::string{};
                frame.contributions.push_back({name, device, d ? d->members : 0, d ? d->bytes : 0, d ? d->failures : 0,
                    reading.seconds_per_member(window), delay});
            }
            frame.add(DashboardFrame::workers, name, std::move(detail), local ? DashboardFrame::Section::local : DashboardFrame::Section::workers);
        };
        for (auto const& r : previous_routes_)
        {
            auto const d = std::find_if(deliveries_.begin(), deliveries_.end(), [&](auto const& entry) {
                return entry.local_device.empty() && entry.worker == r.id && entry.instance == r.instance;
            });
            worker_row(&r, d == deliveries_.end() ? nullptr : &*d);
        }
        for (auto const& d : deliveries_)
            if (!d.local_device.empty() || std::none_of(previous_routes_.begin(), previous_routes_.end(),
                             [&](auto const& r) { return r.id == d.worker && r.instance == d.instance; }))
                worker_row(nullptr, &d);
        if (decisions_.empty() && waiting_.empty() && grants_.empty())
            frame.add(DashboardFrame::decisions, "Construction", "Waiting for a construction decision");
        for (auto it = decisions_.rbegin(); it != decisions_.rend(); ++it)
            frame.add(DashboardFrame::decisions, it->value, it->detail, it->section);
        if (decision_count_ > decisions_.size())
            frame.add(DashboardFrame::decisions,
                      std::to_string(decision_count_ - decisions_.size()) + " earlier decisions outside this window");
        if (!decisions_.empty())
            frame.add(DashboardFrame::overview, "Latest update  " + decisions_.back().value,
                      decisions_.back().detail);
    }

  private:
    std::vector<Route> previous_routes_;
    unsigned last_slots_ = 0;
    bool roster_complete_ = false;
    uint8_t last_k_ = 0, last_strength_ = 0;
};

// This terminal is an observer. Only stdin belonging to the same foreground
// terminal supplies keys. In particular a piped plan or password is never read.
struct DashboardPairing
{
    std::string id, reference, name, purpose;
    bool needs_code = true;
};
struct DashboardPairingDecision
{
    std::string id;
    bool approve;
    std::string code;
};

class DashboardTerminal
{
  public:
    using PoolPicker = pool::PoolPicker;
  private:
    mutable std::mutex mutex_;
    bool enabled_ = false, input_ = false, screen_ = false, stdout_on_screen_ = false, help_ = false, adding_ = false, details_ = false,
         filtering_ = false;
    bool json_output_, dismissed_ = false, blank_line_ = true;
    using ColorDepth = dashboard_style::Depth;
    ColorDepth colors_ = ColorDepth::basic;
    DashboardAppearance appearance_;
    std::optional<DashboardAppearance> appearance_before_;
    std::optional<DashboardTheme> painted_theme_;
    dashboard_style::Ink ink_;
    bool theme_field_ = false;
    std::string appearance_notice_;
    DashboardFrame::Role role_ = DashboardFrame::Role::general;
    size_t broker_routes_ = 0;
    int broker_change_ = 0;
    bool broker_setup_ = false;
    bool farm_observations_ = false, farm_page_chosen_ = false;
    size_t other_farm_row_ = 0;
    std::string other_farm_filter_;
    std::vector<std::string> last_lines_;
    std::string last_path_;
    std::array<std::string, DashboardFrame::count> filters_;
    std::string previous_filter_;
    struct RowDetails
    {
        DashboardFrame::Row text;
        std::string_view title, field;
        size_t tab, row, count;
        bool event;
        std::optional<DashboardFrame::Ledger> drive;
        std::optional<DashboardFrame::ResourceSeries> history;
        std::optional<DashboardFrame::Pool> pool;
        std::optional<DashboardFrame::FarmObservation> observation;
        std::optional<DashboardFrame::PoolPerformance> pool_reading;
        uint64_t pool_window_ms = 0;
        std::string_view stage_note{};
        std::string pool_id{};
    };
    std::optional<RowDetails> selected_details_;
    bool return_to_detail_row_ = false, selection_missing_ = false;
    size_t detail_page_ = 1;
    static std::vector<DashboardFrame::Row> detail_fields(RowDetails const& opened)
    {
        std::vector<DashboardFrame::Row> fields;
        auto add = [&](std::string label, std::string value) { fields.push_back({std::move(label), std::move(value)}); };
        auto group = [&](std::string label) { add(std::move(label), {}); };
        if (opened.drive)
        {
            auto const& drive = *opened.drive;
            auto counts = [](std::optional<uint64_t> files, std::optional<uint64_t> members) {
                if (!files && !members) return std::string("Unobserved");
                auto number = [](std::optional<uint64_t> n) { return n ? std::to_string(*n) : std::string("Unknown"); };
                return number(files) + (files == 1 ? " group / " : " groups / ") + number(members) + (members == 1 ? " member" : " members");
            };
            add("State", drive.state_label());
            add(drive.inspected ? "On disk" : "Saved progress", counts(drive.files, drive.members));
            add(drive.inspected ? "Confirmed missing" : "Missing (saved)", counts(drive.missing_files, drive.missing_members));
            add("Planned", counts(drive.planned_files, drive.planned_members));
            auto const action = drive.action();
            if (!action.empty()) add("Next step", std::string(action));
        }
        else if (opened.observation)
        {
            auto const& source = *opened.observation;
            auto const& w = source.window;
            if (!source.scope.empty()) add("Scope", source.scope);
            add("Source status", std::string(dashboard_farm_status(w)));
            if (w.filtered_plots) add("Observed filter pass", dashboard_plot_count(w.filtered_plots));
            if (w.forecast_plots) add("PoS2 filter forecast", dashboard_filter_forecast(w));
            add("Window", "30 s");
            bool const observed_log = w.log_observed || w.filtered_plots;
            bool const quiet_window = dashboard_farm_count_known(w) && !w.completions;
            add("Completed lookups", w.completions || quiet_window ? std::to_string(w.completions) : "Unobserved");
            if (w.completions)
            {
                add("Latest completion", (w.age_ms >= 1000 ? dashboard_number(double(w.age_ms)/1000, 2) + " s" : std::to_string(w.age_ms) + " ms") + " ago");
                group("Completed lookup times");
                add("Median", dashboard_farm_time(w.p50_ns));
                add("95th percentile", dashboard_farm_time(w.p95_ns));
                add("Slowest", dashboard_farm_time(w.max_ns));
            }
            group("Deadline observations");
            add("Configured deadline", source.deadline_ns && *source.deadline_ns ? dashboard_farm_time(*source.deadline_ns) : "Unreported");
            if (w.completions && w.deadline_known) add("Observed overruns", std::to_string(w.missed_deadline));
            else if (w.missed_deadline) add("Observed overruns", "At least " + std::to_string(w.missed_deadline) + " (some deadlines unknown)");
            else add("Observed overruns", w.completions ? "Unknown (some deadlines unavailable)" :
                quiet_window ? "No completed lookups to assess" : "Unobserved");
            add("Controller feedback", !w.lookup_pressure ? "Unavailable" : *w.lookup_pressure ? "Elevated lookup pressure" : "No lookup pressure observed");
            if (w.completions && w.counts_known)
            {
                group("Eligible plot observations");
                add("Eligible completions", std::to_string(w.eligible_completions));
                add("Empty completions", std::to_string(w.zero_eligible_completions));
                add("Loaded plots", std::to_string(w.loaded_plots));
            }
            group("Coverage");
            add("Completion records", w.incomplete ? "Partial (a gap was observed)" : w.completions ?
                "No gap reported in the observed window" : quiet_window ? "No completions observed" : "No recent records");
            add("Harvester log", observed_log ? "Observed in this window" : "No recent log observation");
            if (w.completions && !w.counts_known) add("Eligibility counts", "Unavailable for some completions");
            if (w.started_before_window) add("Started before window", std::to_string(w.started_before_window));
            if (!w.log_observed && !w.completions && !w.incomplete && !w.filtered_plots && !w.forecast_plots)
                add("Next check", "Confirm the harvester is writing to this log and the plotting host can read its latest entries.");
        }
        else if (opened.pool)
        {
            auto const& pool = *opened.pool;
            if (opened.pool_reading)
            {
                auto const& r = *opened.pool_reading;
                add("Members delivered", std::to_string(r.members) + " accepted by this fill in this run");
                add("Recent delivery pace", dashboard_pool_pace(r, opened.pool_window_ms));
                add("Measurement window", std::to_string(r.recent_members) + " members in " +
                    dashboard_number(double(opened.pool_window_ms)/1000, 1) + " s of wall time");
                if (r.last_delivery_age_ms) add("Last delivery", dashboard_delivery_age(*r.last_delivery_age_ms));
            }
            else add("Deliveries to this fill", "No measurement available for this pool");
            group("Connection and setup");
            if (!pool.policy.empty()) add("Enrollment", pool.policy);
            add("LAN discovery", pool.advertised ? "Advertised" : "No advertisement observed");
            if (pool.pairing) add("Broker pairing", *pool.pairing ? "Available" : "Closed");
            add("Worker setup", "Press a to see how to join this pool.");
            if (!pool.endpoint.empty()) add("Broker", pool.endpoint);
            add("Pool ID", pool.id);
        }
        else
        {
            if (opened.history)
            {
                auto const& h = *opened.history;
                auto const& samples = h.samples;
                auto const last = samples.empty() ? std::nullopt : samples.back().value;
                add("Latest sample", last ? dashboard_reading(h.kind, *last) : "Unmeasured");
                if (!samples.empty())
                {
                    auto count = std::count_if(samples.begin(), samples.end(), [](auto const& sample) { return sample.value.has_value(); });
                    add("Measured samples", std::to_string(count) + " of " + std::to_string(samples.size()));
                    if (samples.back().at_ms > samples.front().at_ms)
                        add("History span", dashboard_number(double(samples.back().at_ms - samples.front().at_ms)/1000, 1) + " s");
                    if (count > 1)
                    {
                        double low = std::numeric_limits<double>::max(), high = 0;
                        for (auto const& sample : samples) if (sample.value)
                        {
                            low = std::min(low, *sample.value);
                            high = std::max(high, *sample.value);
                        }
                        add("Observed range", dashboard_reading(h.kind, low) + " to " + dashboard_reading(h.kind, high));
                    }
                }
            }
            if (!opened.text.detail.empty()) add(std::string(opened.field), opened.text.detail);
            if (!opened.stage_note.empty()) add("What this counts", std::string(opened.stage_note));
        }
        return fields;
    }
    size_t tab_ = 0, row_ = 0, scroll_ = 0;
    std::pair<unsigned, unsigned> dimensions_{};
    DashboardFrame attached_frame_;
    std::vector<DashboardPairing> pairings_;
    std::string pairing_status_, selected_pairing_, displayed_pairing_, review_pairing_, entered_code_;
    std::optional<DashboardPairingDecision> pairing_decision_;
    std::string pairing_pool_id_, broker_policy_;
    std::optional<std::string> policy_change_;
    bool displayed_policy_ = false, declining_ = false, needs_code_ = true, choosing_policy_ = false;
    PoolPicker pool_picker_;
    bool pool_browser_available_ = false, browsing_pools_ = false, standalone_picker_ = false;
    bool pool_identity_ = false, background_command_ = false, pools_from_view_ = false;
    std::vector<pool::PoolChoice> pools_;
    std::string setup_pool_id_;
    std::string pool_cursor_, displayed_pool_, pool_status_, pool_notice_;
    std::optional<pool::PoolChoice> chosen_pool_, pool_action_;
    std::string pool_action_status_, pool_selection_limit_, pool_program_ = "xchplot2", pool_options_;
    bool can_change_pool_ = false, changing_pool_ = false;
    std::string pool_command(std::string const& action) const
    { return pool_program_ + " compute " + action + pool_options_; }
    bool may_select(pool::PoolChoice const& choice) const
    { return can_change_pool_ && !changing_pool_ && (choice.selectable() || choice.plotting_source); }
    void select_for_plotting(pool::PoolChoice const& choice)
    {
        if (!may_select(choice)) return;
        changing_pool_ = true; pool_action_ = choice;
        pool_action_status_ = "Updating plotting selection for " + choice.name + "…";
    }
    // Plot activity combines stages and decisions. Its second navigation
    // slot can display derived actions without changing the owner feed.
    struct Page { std::string_view name; DashboardFrame::View view; bool actions = false; };
    std::span<Page const> pages() const
    {
        using enum DashboardFrame::View;
        static constexpr Page fill_pages[]{{"Operations", overview}, {"Resources", resources}, {"Workers", workers},
                                           {"Plot activity", decisions}, {"Farm", farm}, {"Actions", stages, true}};
        static constexpr Page worker_pages[]{{"Operations", overview}, {"Activity", stages}};
        static constexpr Page broker_pages[]{{"Overview", overview}, {"Workers", workers}, {"Tasks", stages}};
        if (role_ == DashboardFrame::Role::worker) return worker_pages;
        if (role_ == DashboardFrame::Role::broker) return broker_pages;
        return fill_pages;
    }
    bool fill_controls() const { return role_ == DashboardFrame::Role::general || role_ == DashboardFrame::Role::fill; }
#ifdef _WIN32
    HANDLE output_ = INVALID_HANDLE_VALUE;
    HANDLE console_input_ = INVALID_HANDLE_VALUE;
    DWORD old_mode_ = 0, old_input_mode_ = 0;
    int repeated_key_ = 0;
    WORD repeats_left_ = 0;
#else
    termios old_input_{};
    unsigned escape_ = 0;
    int queued_key_ = -1;
    std::chrono::steady_clock::time_point escape_time_{};
#endif
    void leave()
    {
        if (screen_)
        {
            std::cerr << "\033[?25h\033[?1049l" << std::flush;
            screen_ = false;
        }
        if (!last_path_.empty())
        {
            std::cout << last_path_ << '\n' << std::flush;
            last_path_.clear();
        }
    }
    void present(std::vector<std::string> lines)
    {
        if (screen_ && lines == last_lines_) return;
        std::ostringstream out;
        if (!screen_) out << "\033[?1049h\033[?25l";
        if (!screen_ || last_lines_.empty())
        {
            out << "\033[H\033[J";
            for (size_t i = 0; i < lines.size(); ++i)
                out << (i ? "\r\n" : "") << lines[i];
        }
        else
        {
            for (size_t i = 0; i < lines.size(); ++i)
                if (i >= last_lines_.size() || lines[i] != last_lines_[i])
                    out << "\033[" << i + 1 << ";1H" << lines[i];
            if (lines.size() < last_lines_.size()) out << "\033[" << lines.size() + 1 << ";1H\033[J";
        }
        std::cerr << out.str() << std::flush;
        screen_ = true;
        last_lines_ = std::move(lines);
    }
    static bool foreground_input()
    {
#ifdef _WIN32
        DWORD mode;
        return ::GetConsoleMode(::GetStdHandle(STD_INPUT_HANDLE), &mode) &&
               ::GetConsoleMode(::GetStdHandle(STD_ERROR_HANDLE), &mode);
#else
        struct stat input{}, output{};
        return ::tcgetpgrp(STDIN_FILENO) == ::getpgrp() && !::fstat(STDIN_FILENO, &input) &&
               !::fstat(STDERR_FILENO, &output) && S_ISCHR(output.st_mode) && input.st_rdev == output.st_rdev;
#endif
    }
    static bool shared_stdout()
    {
#ifdef _WIN32
        DWORD mode;
        return ::GetConsoleMode(::GetStdHandle(STD_OUTPUT_HANDLE), &mode);
#else
        struct stat dst{}, out{};
        return ::isatty(STDOUT_FILENO) && !::fstat(STDERR_FILENO, &dst) &&
               !::fstat(STDOUT_FILENO, &out) && dst.st_rdev == out.st_rdev;
#endif
    }
#if defined(SIGUSR1) && !defined(_WIN32)
    static_assert(std::atomic<unsigned>::is_always_lock_free);
    inline static std::atomic<unsigned> reopen_signals_{0};
    unsigned signal_at_detach_ = 0;
    static bool listen_for_reopen()
    {
        // Install only for an interactive job. Signal handling never performs terminal I/O.
        static bool const installed = [] {
            struct sigaction prior{}, action{};
            if (::sigaction(SIGUSR1, nullptr, &prior) || (prior.sa_handler != SIG_DFL && prior.sa_handler != SIG_IGN)) return false;
            action.sa_handler = [](int) { reopen_signals_.fetch_add(1, std::memory_order_relaxed); };
            sigemptyset(&action.sa_mask);
            action.sa_flags = SA_RESTART;
            return ::sigaction(SIGUSR1, &action, nullptr) == 0;
        }();
        return installed;
    }
#endif
    void claim_terminal()
    {
#ifdef _WIN32
        if (!::_isatty(::_fileno(stderr))) return;
        stdout_on_screen_ = shared_stdout();
        if (json_output_ && stdout_on_screen_) return;
        output_ = ::GetStdHandle(STD_ERROR_HANDLE);
        enabled_ = ::GetConsoleMode(output_, &old_mode_) &&
                   ::SetConsoleMode(output_, old_mode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        console_input_ = ::GetStdHandle(STD_INPUT_HANDLE);
        input_ = enabled_ && ::GetConsoleMode(console_input_, &old_input_mode_) &&
                 ::SetConsoleMode(console_input_, old_input_mode_ & ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT |
                     (standalone_picker_ ? ENABLE_PROCESSED_INPUT : 0)));
#else
        if (!::isatty(STDERR_FILENO)) return;
        stdout_on_screen_ = shared_stdout();
        if (json_output_ && stdout_on_screen_) return;
        enabled_ = true;
        if (foreground_input() && !::tcgetattr(STDIN_FILENO, &old_input_))
        {
            auto mode = old_input_;
            mode.c_lflag &= ~(ICANON | ECHO);
            if (standalone_picker_) mode.c_lflag &= ~ISIG;
            mode.c_cc[VMIN] = 0;
            mode.c_cc[VTIME] = 0;
            input_ = ::tcsetattr(STDIN_FILENO, TCSANOW, &mode) == 0;
        }
#endif
    }
    void stop()
    {
        leave();
#ifdef _WIN32
        if (input_) ::SetConsoleMode(console_input_, old_input_mode_);
        if (enabled_) ::SetConsoleMode(output_, old_mode_);
        repeats_left_ = 0;
#else
        if (input_) ::tcsetattr(STDIN_FILENO, TCSANOW, &old_input_);
        escape_ = 0; queued_key_ = -1;
#endif
        enabled_ = input_ = false;
    }
    bool reopen()
    {
        claim_terminal();
        if (!input_) { stop(); return false; }
#ifdef _WIN32
        repeats_left_ = 0;
#endif
        dismissed_ = false;
        return true;
    }
    // Strip terminal controls in paths, worker names and status reasons. Keep
    // complete UTF-8 characters and use a conservative byte-width limit.
    static std::string printable(std::string_view source, size_t width)
    {
        std::string out;
        for (size_t i = 0; i < source.size() && out.size() < width;)
        {
            unsigned char c = source[i];
            size_t len = c < 128                  ? 1
                         : c >= 0xc2 && c <= 0xdf ? 2
                         : c >= 0xe0 && c <= 0xef ? 3
                         : c >= 0xf0 && c <= 0xf4 ? 4
                                                  : 0;
            if (len && i + len <= source.size() && c >= 32 && c != 127 &&
                !(c == 0xc2 && uint8_t(source[i + 1]) <= 0x9f) &&
                std::all_of(source.begin() + i + 1, source.begin() + i + len,
                            [](unsigned char b) { return (b & 0xc0) == 0x80; }))
            {
                if (len > width - out.size()) break;
                out.append(source.substr(i, len));
                i += len;
            }
            else
            {
                out += '?';
                ++i;
            }
        }
        return out;
    }
    static void wrap_lines(std::string_view text, size_t columns, size_t limit, std::vector<std::string>& lines)
    {
        if (!columns || lines.size() >= limit) return;
        auto const room = limit - lines.size();
        auto const clean = printable(text, room > text.size() / columns ? text.size() : room * columns);
        std::string_view rest(clean);
        while (!rest.empty() && lines.size() < limit)
        {
            auto length = std::min(columns, rest.size());
            if (length < rest.size())
            {
                auto const space = rest.rfind(' ', length);
                if (space != rest.npos && space) length = space;
                else while (length && (uint8_t(rest[length]) & 0xc0) == 0x80) --length;
            }
            if (length) lines.emplace_back(rest.substr(0, length));
            else
            {
                // A complete multibyte character can be wider than a tiny pane.
                lines.emplace_back("?");
                do { ++length; } while (length < rest.size() && (uint8_t(rest[length]) & 0xc0) == 0x80);
            }
            rest.remove_prefix(length);
            while (rest.starts_with(' ')) rest.remove_prefix(1);
        }
    }
    std::pair<unsigned, unsigned> size() const
    {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if (::GetConsoleScreenBufferInfo(output_, &info))
            return {unsigned(info.srWindow.Right - info.srWindow.Left + 1),
                    unsigned(info.srWindow.Bottom - info.srWindow.Top + 1)};
#else
        winsize info{};
        if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &info) == 0 && info.ws_col && info.ws_row)
            return {info.ws_col, info.ws_row};
#endif
        return {80, 24};
    }

  public:
    static std::string label(std::string_view value) { return printable(value, 240); }
    static bool plain_terminal()
    {
        auto const* term = std::getenv("TERM");
        return term && std::string_view(term) == "dumb";
    }
    static bool available(DashboardStart start, bool json = false)
    {
        return start == DashboardStart::open || (start == DashboardStart::on_request &&
            !plain_terminal() && foreground_input() && !(json && shared_stdout()));
    }
    explicit DashboardTerminal(bool json, PoolPicker mode = PoolPicker::Dashboard, DashboardAppearance appearance = {},
        DashboardStart start = DashboardStart::open) :
        json_output_(json), appearance_(appearance), pool_picker_(mode), browsing_pools_(mode != PoolPicker::Dashboard), standalone_picker_(browsing_pools_)
    {
        if (plain_terminal() || !available(start, json)) return;
        auto const no_color = std::getenv("NO_COLOR");
        auto const env = [](char const* name) -> std::string_view {
            auto value = std::getenv(name); return value ? value : "";
        };
        auto term = env("TERM"), color_term = env("COLORTERM");
        if (no_color && *no_color) colors_ = ColorDepth::plain;
        else if (color_term == "truecolor" || color_term == "24bit" || term.ends_with("-direct") ||
                 term == "xterm-kitty" || term == "xterm-ghostty" || !env("WT_SESSION").empty())
            colors_ = ColorDepth::rgb;
        else if (term.find("256color") != term.npos) colors_ = ColorDepth::indexed;
        if (start == DashboardStart::on_request)
        {
            // Keep ordinary output and the terminal's original input mode until requested.
            dismissed_ = true;
#ifdef _WIN32
            console_input_ = ::GetStdHandle(STD_INPUT_HANDLE);
            output_ = ::GetStdHandle(STD_ERROR_HANDLE);
#endif
            std::cerr << "Press Enter on an empty line to open the dashboard.";
#if defined(SIGUSR1) && !defined(_WIN32)
            signal_at_detach_ = reopen_signals_.load(std::memory_order_relaxed);
            if (listen_for_reopen()) std::cerr << " To open it here from another terminal, run kill -USR1 " << ::getpid();
#endif
            std::cerr << '\n' << std::flush;
        }
        else claim_terminal();
    }
    ~DashboardTerminal() { stop(); }
    bool active()
    {
        std::lock_guard lock(mutex_);
        return enabled_;
    }
    bool on_screen()
    {
        std::lock_guard lock(mutex_);
        return screen_;
    }
    bool can_display()
    {
        std::lock_guard lock(mutex_);
        return enabled_ || dismissed_;
    }
    bool owns_stdout()
    {
        std::lock_guard lock(mutex_);
        return enabled_ && stdout_on_screen_;
    }
    bool interactive()
    {
        std::lock_guard lock(mutex_);
        return input_;
    }
    void broker_routes(size_t count)
    {
        std::lock_guard lock(mutex_);
        broker_routes_ = count;
    }
    int take_broker_change()
    {
        std::lock_guard lock(mutex_);
        return std::exchange(broker_change_, 0);
    }
    DashboardAppearance appearance() const
    {
        std::lock_guard lock(mutex_);
        return appearance_;
    }
    void enable_pool_browser(std::string restriction, std::string program, std::string options)
    {
        std::lock_guard lock(mutex_); pool_browser_available_ = true;
        pool_selection_limit_ = std::move(restriction); can_change_pool_ = pool_selection_limit_.empty();
        pool_program_ = std::move(program); pool_options_ = std::move(options);
        // A dashboard can outlive the plotting session that supplied its signer.
        pairing_pool_id_.clear(); broker_policy_.clear(); pairing_status_.clear(); pairings_.clear();
        displayed_policy_ = choosing_policy_ = false;
        selected_pairing_.clear(); displayed_pairing_.clear(); review_pairing_.clear(); entered_code_.clear();
        policy_change_.reset(); pairing_decision_.reset();
    }
    bool browsing_pools()
    {
        std::lock_guard lock(mutex_);
        // A saved enrollment can appear before its LAN announcement. Keep
        // listening while its setup instructions are open in a running fill.
        return browsing_pools_ || (!standalone_picker_ && help_ && adding_ && chosen_pool_);
    }
    bool pool_choices(std::vector<pool::PoolChoice> rows, std::string status)
    {
        std::lock_guard lock(mutex_);
        bool changed = pools_ != rows || status != pool_status_ || size() != dimensions_;
        if (pools_ != rows)
        {
            auto cursor = std::find_if(rows.begin(), rows.end(), [&](auto const& p) { return p.id == pool_cursor_; });
            if (chosen_pool_ && !standalone_picker_ && !changing_pool_)
            {
                if (cursor != rows.end() && cursor->id == chosen_pool_->id) chosen_pool_ = *cursor;
                else { chosen_pool_.reset(); browsing_pools_ = true; scroll_ = 0; }
            }
            if (cursor == rows.end() && !pool_cursor_.empty())
            { pool_cursor_.clear(); pool_notice_ = "The selected pool disappeared. Choose another pool."; }
            if (pool_cursor_.empty() && pool_notice_.empty() && !rows.empty())
            {
                auto preferred = std::find_if(rows.begin(), rows.end(), [](auto const& row) { return row.worker_default; });
                pool_cursor_ = preferred == rows.end() ? rows.front().id : preferred->id;
            }
            pools_ = std::move(rows);
        }
        pool_status_ = std::move(status); return changed;
    }
    std::optional<pool::PoolChoice> chosen_pool()
    {
        std::lock_guard lock(mutex_); return chosen_pool_;
    }
    std::optional<pool::PoolChoice> take_pool_action()
    {
        std::lock_guard lock(mutex_); return std::exchange(pool_action_, std::nullopt);
    }
    void pool_action_status(std::string status, bool finished = false, pool::PoolChoice const* changed = nullptr)
    {
        std::lock_guard lock(mutex_); pool_action_status_ = std::move(status);
        if (finished) changing_pool_ = false;
        if (!changed) return;
        for (auto& row : pools_) if (row.id == changed->id)
        {
            row.plotting_source = !changed->plotting_source; row.enrolled = true; row.fill_only = false;
        }
        if (chosen_pool_ && chosen_pool_->id == changed->id)
        {
            chosen_pool_.reset();
            if (pools_from_view_ && help_ && adding_) browsing_pools_ = true;
        }
    }
    void pairing_requests(std::string const& pool_id, std::vector<DashboardPairing> requests, std::string status, std::string policy = {})
    {
        std::lock_guard lock(mutex_);
        pairing_pool_id_ = pool_id;
        pairings_ = std::move(requests);
        pairing_status_ = std::move(status);
        broker_policy_ = std::move(policy);
    }
    std::optional<std::string> take_broker_policy()
    {
        std::lock_guard lock(mutex_);
        return std::exchange(policy_change_, std::nullopt);
    }
    std::optional<DashboardPairingDecision> take_pairing_decision()
    {
        std::lock_guard lock(mutex_);
        return std::exchange(pairing_decision_, std::nullopt);
    }
    // Warnings and final reports belong on the normal screen.
    void suspend()
    {
        std::lock_guard lock(mutex_);
        leave();
    }
    // Restore input and ordinary path output if no renderer could start.
    void disable()
    {
        std::lock_guard lock(mutex_);
        stop();
        dismissed_ = false;
    }
    template <class Print> void while_hidden(Print print)
    {
        std::lock_guard lock(mutex_);
        if (!enabled_) print();
    }
    template <class Print> void output(Print print)
    {
        std::lock_guard lock(mutex_);
        leave();
        print();
    }
    void output_path(std::string const& path, bool existing = false, std::string_view previous = {})
    {
        std::lock_guard lock(mutex_);
        if (!enabled_ || !stdout_on_screen_) std::cout << path << '\n' << std::flush;
        else if (!existing || (!previous.empty() && last_path_ == previous)) last_path_ = path;
    }
    bool keys() { return read_keys(false); }
    bool foreground_keys() { return read_keys(true); }
  private:
    bool read_keys(bool running_job)
    {
        std::lock_guard lock(mutex_);
#ifdef _WIN32
        if (console_input_ != ::GetStdHandle(STD_INPUT_HANDLE) || output_ != ::GetStdHandle(STD_ERROR_HANDLE)) return false;
#endif
        if (!input_ && !(running_job && dismissed_ && foreground_input())) return false;
#if defined(SIGUSR1) && !defined(_WIN32)
        bool const signal_ready = running_job && listen_for_reopen();
        if (dismissed_ && signal_ready && reopen_signals_.load(std::memory_order_relaxed) != signal_at_detach_)
        {
            // A partly typed line in ordinary output must not become dashboard commands.
            ::tcflush(STDIN_FILENO, TCIFLUSH);
            return reopen();
        }
#endif
        bool changed = false;
        enum { up = 256, down, left, right, page_up, page_down };
        for (unsigned i = 0; i < 32; ++i)
        {
            int c;
#ifdef _WIN32
            if (!repeats_left_)
            {
                // A pending release or resize is not a pending character.
                // Consume only queued records, including non-key events.
                DWORD pending = 0, read = 0;
                INPUT_RECORD record{};
                if (!::GetNumberOfConsoleInputEvents(console_input_, &pending) || !pending ||
                    !::ReadConsoleInputA(console_input_, &record, 1, &read) || !read) break;
                if (record.EventType != KEY_EVENT || !record.Event.KeyEvent.bKeyDown) continue;
                auto const& key = record.Event.KeyEvent;
                switch (key.wVirtualKeyCode)
                {
                    case VK_UP: repeated_key_ = up; break;
                    case VK_DOWN: repeated_key_ = down; break;
                    case VK_LEFT: repeated_key_ = left; break;
                    case VK_RIGHT: repeated_key_ = right; break;
                    case VK_PRIOR: repeated_key_ = page_up; break;
                    case VK_NEXT: repeated_key_ = page_down; break;
                    default: repeated_key_ = uint8_t(key.uChar.AsciiChar); break;
                }
                if (!repeated_key_) continue;
                repeats_left_ = std::max<WORD>(1, key.wRepeatCount);
            }
            --repeats_left_;
            c = repeated_key_;
#else
            pollfd fd{STDIN_FILENO, POLLIN, 0};
            unsigned char byte;
            c = std::exchange(queued_key_, -1);
            if (c < 0 && ::poll(&fd, 1, 0) > 0 && (fd.revents & POLLIN) && ::read(STDIN_FILENO, &byte, 1) == 1) c = byte;
            if (c < 0)
            {
                if (escape_ != 1 || std::chrono::steady_clock::now() - escape_time_ < std::chrono::milliseconds(60)) break;
                c = 27; escape_ = 0;
            }
            else if (escape_ == 1 && (c == '[' || c == 'O')) { escape_ = 2; continue; }
            else if (escape_ == 1) { queued_key_ = c; c = 27; escape_ = 0; }
            else if (escape_ >= 2)
            {
                if (c >= 0x20 && c < 0x40)
                {
                    escape_ = escape_ == 2 && c == '5' ? 3 : escape_ == 2 && c == '6' ? 4 : 5;
                    continue;
                }
                c = c == '~' && escape_ == 3 ? page_up : c == '~' && escape_ == 4 ? page_down :
                    c == 'A' ? up : c == 'B' ? down : c == 'D' || c == 'Z' ? left : c == 'C' ? right : 0;
                escape_ = 0;
            }
            else if (c == 27) { escape_ = 1; escape_time_ = std::chrono::steady_clock::now(); continue; }
#endif
            if (dismissed_)
            {
                // Enter works in the original line mode. Pasted commands and other complete lines are ignored.
                if (c == '\r' || c == '\n')
                {
                    if (std::exchange(blank_line_, true)) return reopen();
                }
                else blank_line_ = false;
                continue;
            }
            if (c >= up && c <= right)
            {
                // Navigation keys must not become printable filter or pairing-code text.
                if (filtering_ || (!review_pairing_.empty() && needs_code_ && !declining_)) continue;
                c = c == up ? 'k' : c == down ? 'j' : c == left ? 'h' : 'l';
            }
            if (std::exchange(selection_missing_, false)) changed = true;
            if ((c == page_down || c == page_up || (details_ && c == ' ')) && !appearance_before_)
            {
                if (details_)
                {
                    if (c == page_up) scroll_ -= std::min(scroll_, detail_page_);
                    else scroll_ += detail_page_;
                    changed = true;
                }
                continue;
            }
            changed = true;
            if (appearance_before_)
            {
                if (c == 27 || c == 'q')
                {
                    appearance_ = *appearance_before_;
                    appearance_before_.reset();
                }
                else if (c == '\r' || c == '\n' || c == 't') appearance_before_.reset();
                else if (c == 's')
                {
                    appearance_notice_ = save_dashboard_appearance(appearance_);
                    if (appearance_notice_.empty())
                    {
                        appearance_before_ = appearance_;
                        appearance_notice_ = "Saved as your default.";
                    }
                }
                else if (c == 'j' || c == 'k' || c == '\t') theme_field_ = !theme_field_;
                else if (c == 'i' || c == 'e') appearance_.layout = c == 'i' ? DashboardLayout::instrument : DashboardLayout::explorer;
                else if (c >= '1' && c <= '6') { theme_field_ = true; appearance_.theme = DashboardTheme(c - '1'); }
                else if (c == 'h' || c == 'l')
                {
                    if (theme_field_)
                    {
                        auto const n = int(dashboard_theme_names.size());
                        appearance_.theme = DashboardTheme((int(appearance_.theme) + (c == 'l' ? 1 : n - 1)) % n);
                    }
                    else appearance_.layout = appearance_.layout == DashboardLayout::instrument ? DashboardLayout::explorer : DashboardLayout::instrument;
                }
                if (c != 's') appearance_notice_.clear();
                continue;
            }
            if (c == 't' && !filtering_ && review_pairing_.empty() && !choosing_policy_)
            {
                appearance_before_ = appearance_; theme_field_ = false; appearance_notice_.clear();
                continue;
            }
            if (browsing_pools_)
            {
                auto cursor = std::find_if(pools_.begin(), pools_.end(), [&](auto const& p) { return p.id == pool_cursor_; });
                if (c == 'q' || c == 'Q' || c == 27 || c == 3 || c == 4)
                {
                    browsing_pools_ = false;
                    if (standalone_picker_) stop();
                    else if (pools_from_view_) { help_ = adding_ = pools_from_view_ = false; }
                }
                else if (!pools_.empty() && (c == 'j' || c == 'k'))
                {
                    if (cursor == pools_.end()) cursor = pools_.begin();
                    else if (c == 'j' && std::next(cursor) != pools_.end()) ++cursor;
                    else if (c == 'k' && cursor != pools_.begin()) --cursor;
                    pool_cursor_ = cursor->id; pool_notice_.clear();
                }
                else if (c == 'i' && cursor != pools_.end()) pool_identity_ = !pool_identity_;
                else if (c == 's' && !standalone_picker_ && cursor != pools_.end() && cursor->id == displayed_pool_)
                    select_for_plotting(*cursor);
                else if ((c == '\r' || c == '\n') && cursor != pools_.end() && cursor->id == displayed_pool_)
                {
                    if (standalone_picker_ && pool_picker_ != PoolPicker::List && pool_picker_ != PoolPicker::Remove && !cursor->selectable())
                        pool_notice_ = "Ask the broker operator for an invitation file.";
                    else
                    {
                        chosen_pool_ = *cursor; browsing_pools_ = false;
                        if (standalone_picker_) stop();
                    }
                }
                break;
            }
            if (c == 27)
            {
                if (filtering_) { filters_[tab_] = std::move(previous_filter_); filtering_ = false; }
                else if (!review_pairing_.empty()) { review_pairing_.clear(); entered_code_.clear(); }
                else if (choosing_policy_) choosing_policy_ = false;
                else if (chosen_pool_)
                {
                    chosen_pool_.reset();
                    if (pools_from_view_) { browsing_pools_ = true; pool_notice_.clear(); }
                }
                else { return_to_detail_row_ = details_; help_ = details_ = false; }
                scroll_ = 0;
                break;
            }
            if (c == 'b' && pool_browser_available_ && !filtering_ && !details_ && review_pairing_.empty() && !choosing_policy_ &&
                (!help_ || adding_))
            {
                if (!help_) { pools_from_view_ = true; help_ = adding_ = true; }
                browsing_pools_ = true; pool_identity_ = false; pool_notice_.clear(); displayed_pool_.clear(); chosen_pool_.reset(); scroll_ = 0; break;
            }
            if (help_ && adding_ && c == 'm' && !choosing_policy_ && review_pairing_.empty())
            { background_command_ = !background_command_; scroll_ = 0; break; }
            if (help_ && adding_ && chosen_pool_ && c == 's')
            {
                select_for_plotting(*chosen_pool_); break;
            }
            if (help_ && adding_ && chosen_pool_ && (c == '\r' || c == '\n' || c == 'a'))
            {
                chosen_pool_.reset(); scroll_ = 0;
                if (pools_from_view_) { browsing_pools_ = true; pool_notice_.clear(); }
                break;
            }
            if (help_ && adding_ && choosing_policy_)
            {
                if (c == 'j') { ++scroll_; break; }
                if (c == 'k') { if (scroll_) --scroll_; break; }
                if (c == 'o') policy_change_ = "open";
                else if (c == 'a') policy_change_ = "approve";
                else if (c == 'c') policy_change_ = "code";
                else if (c == 'i') policy_change_ = "invite";
                choosing_policy_ = false; scroll_ = 0; break;
            }
            if (help_ && adding_ && !review_pairing_.empty())
            {
                if (declining_ || !needs_code_)
                {
                    if (c == 'y') pairing_decision_ = DashboardPairingDecision{review_pairing_, !declining_, {}};
                    review_pairing_.clear(); break;
                }
                if (c == 7) { review_pairing_.clear(); entered_code_.clear(); break; }
                if (c == 21) entered_code_.clear();
                else if ((c == 8 || c == 127) && !entered_code_.empty()) entered_code_.pop_back();
                else if (c == '\r' || c == '\n')
                {
                    if (entered_code_.size() == 16)
                    {
                        pairing_decision_ = DashboardPairingDecision{review_pairing_, true, std::move(entered_code_)};
                        entered_code_.clear(); review_pairing_.clear();
                    }
                    break;
                }
                else
                {
                    if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
                    if (c > 0 && c <= 127 && entered_code_.size() < 16 &&
                        std::string_view("0123456789ABCDEFGHJKMNPQRSTVWXYZ").find(char(c)) != std::string_view::npos)
                        entered_code_.push_back(char(c));
                }
                continue;
            }
            if (help_ && adding_ && displayed_policy_ && c == 'p')
            { choosing_policy_ = true; scroll_ = 0; break; }
            if (help_ && adding_ && !displayed_pairing_.empty())
            {
                auto selected = std::find_if(pairings_.begin(), pairings_.end(), [&](auto const& p) { return p.id == displayed_pairing_; });
                if (c == '\r' || c == '\n' || c == 'd')
                {
                    if (selected != pairings_.end()) { review_pairing_ = selected->id; needs_code_ = selected->needs_code; }
                    declining_ = c == 'd'; entered_code_.clear(); scroll_ = 0;
                    break;
                }
                if (selected != pairings_.end() && (c == 'j' || c == 'k'))
                {
                    if (c == 'j' && std::next(selected) != pairings_.end()) ++selected;
                    if (c == 'k' && selected != pairings_.begin()) --selected;
                    selected_pairing_ = selected->id;
                    break;
                }
            }
            if (filtering_)
            {
                auto& filter = filters_[tab_];
                if (c == '\r' || c == '\n')
                {
                    filtering_ = false;
                    // Draw the accepted results before a queued Enter opens their selected row.
                    break;
                }
                else if (c == 21)
                    filter.clear();
                else if ((c == 8 || c == 127) && !filter.empty())
                {
                    auto end = filter.size() - 1;
                    while (end && (uint8_t(filter[end]) & 0xc0) == 0x80)
                        --end;
                    filter.resize(end);
                }
                else if (c >= 32 && c != 127 && c <= 255 && filter.size() < 80)
                    filter.push_back(char(c));
                row_ = 0;
                continue;
            }
            if (c == '/')
            {
                previous_filter_ = std::move(filters_[tab_]);
                filters_[tab_].clear();
                filtering_ = true;
                help_ = details_ = false;
                row_ = 0;
                continue;
            }
            if (role_ == DashboardFrame::Role::broker && broker_routes_ > 1 && !details_ && !help_ && (c == '[' || c == ']'))
            {
                broker_change_ = c == '[' ? -1 : 1;
                selected_details_.reset();
                row_ = scroll_ = 0;
                break;
            }
            if (fill_controls() && tab_ == DashboardFrame::farm && !help_ && !details_ && (c == 'd' || c == 'o'))
            {
                farm_page_chosen_ = true;
                if (farm_observations_ != (c == 'o'))
                {
                    farm_observations_ = c == 'o';
                    std::swap(row_, other_farm_row_);
                    filters_[tab_].swap(other_farm_filter_);
                    scroll_ = 0;
                    selected_details_.reset();
                    break;
                }
                continue;
            }
            if (c == 'q' || c == 'Q')
            {
                dismissed_ = running_job;
                blank_line_ = true;
#if defined(SIGUSR1) && !defined(_WIN32)
                signal_at_detach_ = reopen_signals_.load(std::memory_order_relaxed);
#endif
                stop();
                if (dismissed_)
                {
                    std::cerr << "Press Enter here to reopen the dashboard.";
#if defined(SIGUSR1) && !defined(_WIN32)
                    if (signal_ready) std::cerr << " To reopen it from another terminal, run\n  kill -USR1 " << ::getpid();
#endif
                    std::cerr << '\n' << std::flush;
                }
                break;
            }
            if (c == '?' || (c == 'a' && (fill_controls() || broker_setup_)))
            {
                bool const add = c == 'a';
                help_ = !help_ || adding_ != add;
                adding_ = add;
                pools_from_view_ = false;
                chosen_pool_.reset();
                setup_pool_id_ = add && selected_details_ && selected_details_->tab == tab_ ? selected_details_->pool_id : std::string{};
                review_pairing_.clear();
                details_ = false;
                scroll_ = 0;
                break;
            }
            if (c == '\r' || c == '\n')
            {
                if (help_)
                    help_ = false;
                else if (details_)
                {
                    details_ = false;
                    return_to_detail_row_ = true;
                    scroll_ = 0;
                    break;
                }
                else if (selected_details_ || tab_ == DashboardFrame::overview)
                {
                    details_ = true;
                    if (selected_details_ && (selected_details_->tab != tab_ || selected_details_->row != row_)) selected_details_.reset();
                }
                scroll_ = 0;
                continue;
            }
            if ((details_ || help_) && (c == 'j' || c == 'k'))
            {
                if (c == 'j')
                    ++scroll_;
                else if (scroll_)
                    --scroll_;
                continue;
            }
            if (c == 'j')
            {
                ++row_; // Clamped to the filtered items on redraw.
                details_ = false;
                continue;
            }
            if (c == 'k')
            {
                if (row_) --row_;
                details_ = false;
                continue;
            }
            auto const page_count = pages().size();
            if (c >= '1' && size_t(c - '1') < page_count)
                tab_ = size_t(c - '1');
            else if (c == '\t' || c == 'l')
                tab_ = (tab_ + 1) % page_count;
            else if (c == 'h')
                tab_ = (tab_ + page_count - 1) % page_count;
            else
                continue;
            row_ = scroll_ = 0;
            details_ = help_ = false;
            selected_details_.reset();
            break;
        }
        return changed;
    }
  public:
    void observe(DashboardFrame frame)
    {
        attached_frame_ = std::move(frame);
        draw(attached_frame_, true);
    }
    void navigate()
    {
        bool changed = keys();
        {
            std::lock_guard lock(mutex_);
            changed = enabled_ && (changed || size() != dimensions_);
        }
        if (changed) draw(attached_frame_, true);
    }
    void draw(DashboardFrame const& frame, bool attached = false)
    {
        std::lock_guard lock(mutex_);
        if (!enabled_) return;
        auto [cols, rows] = size();
        if (dimensions_ != std::pair{cols, rows}) last_lines_.clear();
        dimensions_ = {cols, rows};
        unsigned const terminal_width = std::clamp(cols, 2u, 240u) - 1, height = std::clamp(rows, 2u, 100u);
        unsigned width = terminal_width, origin = 0;
        role_ = frame.role;
        bool const worker_view = role_ == DashboardFrame::Role::worker, broker_view = role_ == DashboardFrame::Role::broker;
        broker_setup_ = broker_view && !frame.job_pools.empty();
        if (broker_view && !broker_setup_ && adding_) help_ = adding_ = false;
        auto const navigation = pages();
        if (tab_ >= navigation.size()) { tab_ = row_ = scroll_ = 0; details_ = false; }
        auto const view = navigation[tab_].view;
        bool const actions = navigation[tab_].actions;
        bool const home = view == DashboardFrame::overview && frame.role == DashboardFrame::Role::fill;
        bool const review = view == DashboardFrame::overview && frame.role == DashboardFrame::Role::general;
        auto const problems = (actions || (home && !details_ && !help_)) ? dashboard_actions(frame) : std::vector<DashboardFrame::Row>{};
        auto const& page_rows = actions ? problems : frame.rows[view];
        if (view == DashboardFrame::farm && !farm_page_chosen_ &&
            (!frame.ledger.empty() || !frame.rows[view].empty() || !frame.farm_observations.empty()))
        {
            farm_observations_ = frame.ledger.empty();
            farm_page_chosen_ = true;
        }
        bool const farm_readings = view == DashboardFrame::farm && farm_observations_;
        bool const plot_activity = view == DashboardFrame::decisions;
        using dashboard_style::Tone;
        using enum dashboard_style::Tone;
        bool const explorer = appearance_.layout == DashboardLayout::explorer;
        auto const theme = appearance_.theme == DashboardTheme::automatic ?
            (explorer ? DashboardTheme::amber : DashboardTheme::mint) : appearance_.theme;
        bool const color = colors_ != ColorDepth::plain && theme != DashboardTheme::mono;
        if (painted_theme_ != theme)
        {
            ink_ = dashboard_style::make_ink(theme, colors_);
            painted_theme_ = theme;
        }
        auto const& ink = ink_;
        std::vector<std::string> lines;
        lines.reserve(height);
        unsigned used = 0;
        bool drawing_footer = false;
        unsigned sidebar_top = 0;
        std::vector<std::pair<std::string, Tone>> directory;
        std::string const surface(terminal_width, ' ');
        auto begin_line = [&](std::ostringstream& out, Tone background) {
            if (color) out << ink[background];
            out << "\033[2K";
            // Painting the cells also works on terminals whose erase command uses the default background.
            if (color) out << surface << "\033[1G";
            if (!origin) return;
            size_t const index = used - sidebar_top;
            Tone const tone = index < directory.size() ? directory[index].second : keys_color;
            if (color) out << ink[tone] << std::string(origin - 1, ' ') << "\033[1G";
            if (index < directory.size()) out << printable(directory[index].first, origin - 2);
            out << "\033[" << origin << 'G';
            if (color) out << ink[rule];
            out << (color ? "│" : "|");
            if (color) out << ink[background];
        };
        auto line = [&](std::string_view text, Tone tone = plain) {
            if (used >= height - (drawing_footer ? 0u : 1u)) return;
            std::ostringstream out;
            begin_line(out, tone);
            out << printable(text, width);
            if (color) out << "\033[0m";
            lines.push_back(std::move(out).str());
            ++used;
        };
        struct Cell { unsigned col; std::string_view value; Tone tone = plain; bool graph = false; };
        // Position columns with the terminal's own cursor. UTF-8 input is
        // sanitized before any trusted styling or positioning sequence.
        auto paint_cells = [&](auto const& cells, Tone background, unsigned selection_width = 0, unsigned panel_column = 0) {
            if (used >= height - (drawing_footer ? 0u : 1u)) return;
            std::ostringstream out;
            begin_line(out, background);
            if (color && panel_column && panel_column < width)
                out << ink[keys_color] << "\033[" << origin + panel_column + 1 << 'G' << std::string(width - panel_column, ' ') << "\033[" << origin + 1 << 'G';
            if (color && selection_width) out << ink[selected] << std::string(selection_width, ' ') << "\033[" << origin + 1 << 'G';
            for (auto it = cells.begin(); it != cells.end() && it->col < width; ++it)
            {
                auto const next = it + 1;
                auto end = next == cells.end() ? width : std::min(width, next->col);
                if (end <= it->col) continue;
                if (it->col) out << "\033[" << origin + it->col + 1 << 'G';
                if (color) out << ink[it->tone];
                if (color && it->tone == rule && !it->graph)
                {
                    for (size_t i = 0; i < std::min<size_t>(end - it->col, it->value.size()); ++i) out << "─";
                }
                else if (!it->graph) out << printable(it->value, end - it->col);
                else
                {
                    constexpr std::array<std::string_view, 9> blocks{" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
                    for (char sample : it->value.substr(0, end - it->col))
                        if (sample >= '1' && sample <= '8') out << blocks[sample - '0'];
                        else out << (sample == '_' ? '_' : ' ');
                }
            }
            if (color) out << "\033[0m";
            lines.push_back(std::move(out).str());
            ++used;
        };
        auto cells = [&](std::initializer_list<Cell> parts, Tone background = plain) { paint_cells(parts, background); };
        unsigned pad = width >= 72 ? 2u : width >= 24 ? 1u : 0u;
        unsigned inside = width - 2 * pad;
        auto right = [&](std::string_view value, unsigned earliest) {
            return width - pad > value.size() ? std::max(earliest, width - pad - unsigned(value.size())) : earliest;
        };
        auto compact = [&](std::string_view value, unsigned columns) {
            auto clean = printable(value, 4096);
            if (clean.size() <= columns || columns < 8) return printable(clean, columns);
            auto const front = (columns - 3) / 2, back = columns - front - 3;
            auto tail = clean.size() - back;
            while (tail < clean.size() && (uint8_t(clean[tail]) & 0xc0) == 0x80) ++tail;
            return printable(clean, front) + "..." + clean.substr(tail);
        };
        auto excerpt = [&](std::string_view value, unsigned columns) {
            if (value.size() <= columns || columns < 5) return printable(value, columns);
            auto text = printable(value, columns - 3);
            auto const boundary = text.find_last_of(' ');
            if (boundary != text.npos && text.size() - boundary <= 7 && boundary > columns / 2) text.resize(boundary);
            while (text.ends_with(' ')) text.pop_back();
            return text + "...";
        };
        // Stop at a complete reading when the explanation will not fit.
        // The side panel and details keep the full context and intervals.
        auto compact_reading = [&](std::string_view value, unsigned columns) {
            if (value.size() <= columns) return std::string(value);
            auto const available = value.substr(0, columns + 3);
            auto end = available.rfind(". ", columns);
            auto const field = available.rfind("   ", columns);
            if (field != value.npos && (end == value.npos || field > end)) end = field;
            if (end != value.npos && end >= 6) return std::string(value.substr(0, end));
            return excerpt(value, columns);
        };
        auto section = [&](std::string_view name, std::string_view detail = {}) {
            auto const gap = pad + unsigned(name.size()) + 1;
            auto const edge = detail.empty() ? width - pad : right(detail, gap + 1);
            std::string divider(edge > gap + 3 ? edge - gap - 1 : 0, '-');
            cells({{pad, name, heading}, {gap, divider, rule}, {edge, detail, muted}});
        };
        using Series = DashboardFrame::ResourceSeries;
        auto history_for = [&](std::string const& name) -> Series const* {
            auto it = std::find_if(frame.resource_history.begin(), frame.resource_history.end(),
                [&](auto const& series) { return series.target == name; });
            return it == frame.resource_history.end() ? nullptr : &*it;
        };
        auto charts = [&](std::span<Series const* const> series, unsigned graph_height) {
            if (series.empty() || !graph_height) return;
            unsigned const span = inside / unsigned(series.size());
            if (span < 12) return;
            uint64_t first = UINT64_MAX, last = 0;
            for (auto s : series) if (!s->samples.empty())
            {
                first = std::min(first, s->samples.front().at_ms);
                last = std::max(last, s->samples.back().at_ms);
            }
            std::vector<DashboardGraph> plots;
            std::vector<std::string> names, readings, scales;
            for (auto s : series)
            {
                plots.emplace_back(*s, span - 2, graph_height, first, last);
                names.push_back(compact(s->target, span - 2));
                auto reading = dashboard_latest(*s);
                if (reading.size() > span - 2 && !s->samples.empty() && s->samples.back().value)
                    reading = dashboard_reading(s->kind, *s->samples.back().value) +
                        (s->kind == DashboardFrame::ResourceKind::network_receive ? " RX" :
                         s->kind == DashboardFrame::ResourceKind::disk_write ? " write" :
                         s->kind == DashboardFrame::ResourceKind::host_ram ? " free" : "");
                readings.push_back(std::move(reading));
                auto scale = plots.back().scale_label(*s);
                if (first < last)
                {
                    auto window = dashboard_number(double(last - first) / 1000, 0) + " s   ";
                    if (window.size() + scale.size() <= span - 2) scale = window + scale;
                }
                scales.push_back(std::move(scale));
            }
            std::vector<Cell> columns;
            for (unsigned y = 0; y < graph_height + 3; ++y)
            {
                columns.clear();
                for (size_t i = 0; i < series.size(); ++i)
                {
                    unsigned const left = pad + span * unsigned(i);
                    if (!y) columns.push_back({left, names[i], keys_color});
                    else if (y == 1) columns.push_back({left, readings[i], panel_value});
                    else if (y == graph_height + 2) columns.push_back({left, scales[i], keys_color});
                    else columns.push_back({left, plots[i].rows[y - 2], i % 2 ? alternate_graph : filled_graph, true});
                }
                paint_cells(columns, keys_color);
            }
        };
        auto footer = [&](std::string_view keys) {
            while (used + 1 < height) line("");
            origin = 0; width = terminal_width;
            drawing_footer = true;
            if (!color) { cells({{pad, keys}}, keys_color); return; }
            std::vector<Cell> hints;
            for (size_t offset = 0; offset < keys.size();)
            {
                size_t const end = keys.find("  ", offset);
                auto const hint = keys.substr(offset, end - offset);
                auto const key = hint.starts_with("q ") ? hint : hint.substr(0, hint.find(' '));
                unsigned const start = pad + unsigned(offset);
                hints.push_back({start, key, panel_accent});
                if (key.size() < hint.size()) hints.push_back({start + unsigned(key.size()), hint.substr(key.size()), panel_value});
                if (end == keys.npos) break;
                offset = keys.find_first_not_of(' ', end);
            }
            paint_cells(hints, keys_color);
        };
        auto navigation_footer = [&](std::initializer_list<std::string_view> hints) {
            std::string exit_key = attached ? "q Close" : "q Detach";
            for (auto hint : hints)
                if (hint.size() + 2 + exit_key.size() <= terminal_width - pad)
                {
                    footer(std::string(hint) + "  " + exit_key);
                    return;
                }
            footer(exit_key);
        };
        auto menu_title = [&](std::string_view title) {
            if (inside < title.size() + 12) cells({{pad, title, panel_accent}}, keys_color);
            else cells({{pad, "xchplot2", panel_accent}, {pad + 11, title, panel_value}}, keys_color);
        };
        if (appearance_before_)
        {
            menu_title("Appearance");
            if (height >= 22) line("");
            section("Layout", width >= 44 ? "i  Instrument    e  Explorer" : "i / e");
            auto option = [&](bool active, std::string_view name, std::string_view description) {
                auto const text = std::string(active ? "> " : "  ") + std::string(name);
                if (width >= 61)
                    cells({{pad, text, active ? panel_accent : plain}, {pad + 21, excerpt(description, inside - 21), active ? panel_value : muted}},
                        active ? keys_color : plain);
                else cells({{pad, text, active ? selected : plain}});
            };
            option(!explorer, "Instrument panel", "Compare devices side by side with tabs across the top.");
            option(explorer, "Farm explorer", "Use a sidebar and focus on one device at a time.");
            if (height >= 20) line("");
            section("Colors", "1-6  Choose");
            constexpr std::array theme_labels{"1  Automatic", "2  Mint", "3  Amber", "4  Light", "5  Terminal", "6  Monochrome"};
            constexpr std::array descriptions{"Mint for Instrument panel, amber for Farm explorer.",
                "Mint and blue on dark slate.", "Amber and lavender on dark plum.",
                "Teal and blue on a light background.", "Use this terminal's colors.", "Plain text and selection markers."};
            if (height >= 16)
                for (size_t i = 0; i < theme_labels.size(); ++i)
                    option(size_t(appearance_.theme) == i, theme_labels[i], descriptions[i]);
            else line(theme_labels[size_t(appearance_.theme)], selected);
            if (height >= 19 && used + 2 < height)
            {
                line("");
                cells({{pad, theme_field_ ? "Changing colors" : "Changing layout", panel_value},
                       {pad + 19, "Up/Down field   Left/Right choice", keys_color}}, keys_color);
            }
            if (color && height >= used + 6 && inside >= 50)
            {
                line("");
                section("Preview");
                cells({{pad, " Active tab ", banner}, {pad + 14, "> Selection ", selected},
                    {pad + 28, "Running", panel_accent}, {pad + 39, "Check drive", panel_warning}}, keys_color);
            }
            if (colors_ == ColorDepth::plain && used + 1 < height)
                line("NO_COLOR is active. Layout and selection markers are available.", muted);
            if (!appearance_notice_.empty() && used + 1 < height) line(appearance_notice_, emphasis);
            footer(inside >= 58 ? "Enter Use for this session   s Save as default   Esc Back" :
                inside >= 36 ? "Enter Use  s Save default  Esc Back" : "Enter Use  s Save  Esc Back");
            present(std::move(lines));
            return;
        }
        if (browsing_pools_)
        {
            std::string_view title, action, effect;
            switch (pool_picker_)
            {
                case PoolPicker::List: title = "Find a compute pool"; action = "Print pool ID"; break;
                case PoolPicker::Lend: title = "Lend this machine"; action = "Start lending"; effect = "Run the worker here until Ctrl-C."; break;
                case PoolPicker::LendAtLogin: title = "Lend in the background"; action = "Lend at login"; effect = "Start the worker now and at login. Stop with xchplot2 compute leave."; break;
                case PoolPicker::Plot: title = "Add a pool for plotting"; action = "Use for plotting"; effect = "New plotting work can use this pool's workers."; break;
                case PoolPicker::Remove: title = "Remove a plotting pool"; action = "Remove pool"; effect = "Stop assigning new work to this pool. Accepted work finishes."; break;
                case PoolPicker::Dashboard: title = "Manage plotting pools"; action = "Details"; break;
            }
            menu_title(title);
            if (height >= 18) line("");
            auto const selected_pool = std::find_if(pools_.begin(), pools_.end(), [&](auto const& p) { return p.id == pool_cursor_; });
            std::vector<std::string> detail;
            auto describe = [&](std::string_view text) { wrap_lines(text, inside, height, detail); };
            bool const plotting_pools = pool_picker_ == PoolPicker::Dashboard;
            if (plotting_pools && !pool_selection_limit_.empty()) describe(pool_selection_limit_);
            if (plotting_pools && !pool_action_status_.empty()) describe(pool_action_status_);
            if (!pools_.empty() && !pool_status_.empty()) describe(pool_status_);
            if (!pool_notice_.empty()) describe(pool_notice_);
            if (selected_pool != pools_.end())
            {
                auto const& p = *selected_pool;
                if (plotting_pools)
                {
                    if (inside < 78) describe(std::string("Access  ") + p.access_label());
                    if (may_select(p)) describe(p.plotting_source ? "Press s to stop assigning new work. Accepted work finishes." :
                        "Press s to use this pool for plotting on this machine.");
                    else if (!p.selectable()) describe("Open Details for the private invitation command.");
                }
                bool const joining = pool_picker_ == PoolPicker::Lend || pool_picker_ == PoolPicker::LendAtLogin || pool_picker_ == PoolPicker::Plot;
                if (joining && !p.selectable())
                {
                    action = "How to join"; effect = "A new enrollment needs a private invitation.";
                    if (!pool_notice_.empty()) describe(pool_command(pool_picker_ == PoolPicker::Plot ? "plotting add-pool --invitation FILE" :
                        pool_picker_ == PoolPicker::LendAtLogin ? "join FILE --background" : "join FILE --tui"));
                }
                else if (joining && !p.enrolled && p.join_policy == "approve") { action = "Request access"; describe("The broker operator must approve this machine."); }
                else if (joining && !p.enrolled && p.join_policy == "code") { action = "Request code"; describe("Give the pairing code to the broker operator."); }
                else if (joining && !p.enrolled && p.join_policy == "varies by broker")
                {
                    action = "Request to join";
                    describe("Depending on which broker answers, you may need approval or a pairing code.");
                }
                else if (pool_picker_ == PoolPicker::Plot && p.plotting_source && !p.fill_only) { action = "Keep pool"; effect = "Already used for plotting."; }
                if (pool_notice_.empty() && !effect.empty()) describe(effect);
                if (p.worker_default) describe("Default pool for lending from this machine.");
                if (p.fill_only) describe("Used for fills and eligible automatic replots.");
                else if (p.plotting_source && !plotting_pools && pool_picker_ != PoolPicker::Remove && pool_picker_ != PoolPicker::Plot) describe("Used for plotting on this machine.");
                if (pool_identity_)
                {
                    describe("Full pool ID"); describe(p.id);
                    if (!p.endpoint.empty()) describe(std::string(p.advertised() ? "Announced broker  " : "Saved broker  ") + p.endpoint);
                    else if (!p.advertised()) describe("Saved enrollment. No broker address reported.");
                }
                else if (inside < 78) describe(std::string(p.advertised() ? "LAN announcement" : "Saved enrollment") + "  " + p.id.substr(0, 12));
            }
            else if (pools_.empty()) describe(pool_status_);
            if (plotting_pools && can_change_pool_ && (pool_identity_ ||
                std::none_of(pools_.begin(), pools_.end(), [](auto const& p) { return p.advertised(); })))
            {
                describe("To add an unlisted broker, run this on the plotting machine");
                describe(pool_command("plotting add-pool --broker HOST:PORT"));
            }
            bool const show_id = inside >= 56, show_source = inside >= 78;
            unsigned const access_col = pad + (show_id ? inside * 36 / 100 : inside / 2);
            auto pool_row = [&](std::string_view name, std::string_view access, std::string_view source, std::string_view id, Tone tone) {
                std::vector<Cell> fields{{pad, name, tone}, {access_col, access, tone}};
                if (show_source) fields.push_back({pad + inside * 58 / 100, source, tone});
                if (show_id) fields.push_back({width - pad - 13, id, tone});
                paint_cells(fields, tone == selected ? selected : plain);
            };
            if (!pools_.empty() && height >= 9)
                pool_row("Pool", plotting_pools ? "Plotting" : "Access", plotting_pools ? "Access" : "Found via", "Pool ID", heading);
            auto const index = selected_pool == pools_.end() ? size_t(0) : size_t(selected_pool - pools_.begin());
            size_t const room = height > used + 1 ? std::max<size_t>(1, height - used - 1 -
                std::min<size_t>(detail.size(), height - used - 2)) : 0;
            auto const first = room && index >= room ? index - room + 1 : 0;
            displayed_pool_.clear();
            for (size_t i = first; i < pools_.size() && i - first < room; ++i)
            {
                auto const& pool = pools_[i];
                bool const current = pool.id == pool_cursor_;
                auto const tone = current ? Tone::selected : plain;
                auto const name = std::string(current ? "> " : "  ") + pool.name;
                if (plotting_pools)
                    pool_row(name, pool.plotting_source ? "Selected" : "Not selected", pool.access_label(), pool.id.substr(0, 12), tone);
                else pool_row(name, pool.access_label(), pool.advertised() ? "LAN announcement" : "Saved enrollment", pool.id.substr(0, 12), tone);
                if (current) displayed_pool_ = pool.id;
            }
            if (!detail.empty() && !pools_.empty() && height > used + detail.size() + 2)
            {
                line("");
                if (height > used + detail.size() + 2)
                    section(pool_identity_ ? "Pool identity" : "Next step", selected_pool == pools_.end() || inside < 36 ? "" :
                        compact(selected_pool->name, inside - 18));
            }
            for (auto const& row : detail) if (used + 1 < height) cells({{pad, row, panel_value}}, keys_color);
            std::string keys = selected_pool == pools_.end() ? "" : "Enter " + std::string(action) + "  ";
            if (plotting_pools && selected_pool != pools_.end() && may_select(*selected_pool))
            {
                std::string label = selected_pool->plotting_source ? "s Stop using" :
                    selected_pool->enrolled || selected_pool->join_policy == "open" ? "s Use pool" : "s Request access";
                keys = label + "  " + (width >= 45 ? keys : "");
            }
            std::string const back = standalone_picker_ ? "q Cancel" : "q Back";
            if (selected_pool == pools_.end()) footer(width >= 38 ? "Up/Down Select  t Appearance  " + back : back);
            else for (std::string_view hints : {"Up/Down Select  i ID/address  t Appearance  Esc or ", "j/k Select  i ID/address  ", "i ID/address  ", "i ID  ", ""})
                if (keys.size() + hints.size() + back.size() <= width - pad || hints.empty())
                { footer(keys + std::string(hints) + back); break; }
            present(std::move(lines));
            return;
        }
        std::vector<std::string> overlay;
        std::vector<Tone> overlay_tones;
        std::vector<size_t> detail_groups;
        auto wrap = [&](std::string_view text, Tone tone = plain) {
            wrap_lines(text, inside, details_ ? 4096 : 256, overlay);
            overlay_tones.resize(overlay.size(), tone);
        };
        auto const state = excerpt(frame.state, inside / 2);
        std::string_view const warning = !fill_controls() ? "" : width >= 60 ? "NOT FOR MAINNET" : "TEST ONLY";
        unsigned const warning_col = pad + 11, title_col = warning_col + (warning.empty() ? 0 : unsigned(warning.size()) + 3);
        unsigned const state_col = state.empty() || inside < 28 ? width : right(state, warning.empty() ? warning_col : title_col);
        unsigned const title_width = state_col > title_col + 2 ? state_col - title_col - 2 : 0;
        auto const command = std::string_view(frame.title).substr(0, frame.title.find(' '));
        auto const title = title_width >= command.size() + 6 ? excerpt(frame.title, title_width) :
            command.size() <= title_width ? std::string(command) : std::string{};
        bool const check_drives = frame.role == DashboardFrame::Role::general &&
            std::any_of(frame.ledger.begin(), frame.ledger.end(), [](auto const& d) { return d.needs_attention(); });
        auto const state_tone = check_drives || !problems.empty() || std::any_of(frame.rows[DashboardFrame::overview].begin(),
            frame.rows[DashboardFrame::overview].end(), [](auto const& r) { return r.section == DashboardFrame::Section::waiting; }) ?
            panel_warning : panel_accent;
        cells({{pad, "xchplot2", panel_accent}, {warning_col, warning, panel_warning},
            {title_col, title, panel_value}, {state_col, state, state_tone}}, keys_color);
        std::array<std::string, DashboardFrame::count> labels;
        std::vector<Cell> tabs;
        unsigned column = pad;
        auto name = [&](size_t i) { return navigation[i].name; };
        for (size_t i = 0; i < navigation.size(); ++i)
        {
            auto& label = labels[i];
            label = " " + std::to_string(i + 1) + " ";
            if (i == tab_ && !color) label += '[';
            label += name(i);
            if (i == tab_ && !color) label += ']';
            label += ' ';
            tabs.push_back({column, label, i == tab_ ? banner : muted});
            column += unsigned(label.size()) + 1;
        }
        bool const side_navigation = explorer && width >= 68 && height >= 12;
        if (!side_navigation)
        {
            auto compact_navigation = [&] {
                auto const start = pad + unsigned(labels[tab_].size()) + 2;
                cells({{pad, labels[tab_], banner}, {start, start + 14 <= width ? "Tab  Next view" : "Tab", muted}});
            };
            if (column <= width + 1) paint_cells(tabs, plain);
            else if (width >= 64)
            {
                column = pad; tabs.clear();
                for (size_t i = 0; i < navigation.size(); ++i)
                {
                    labels[i] = labels[i].substr(1, labels[i].size() - 2);
                    tabs.push_back({column, labels[i], i == tab_ ? banner : muted});
                    column += unsigned(labels[i].size()) + 1;
                }
                if (column <= width + 1) paint_cells(tabs, plain);
                else compact_navigation();
            }
            else compact_navigation();
        }
        bool const pool_performance = view == DashboardFrame::workers && fill_controls() && frame.pool_generation.has_value();
        if (!details_ && !pool_performance && view != DashboardFrame::overview &&
            !frame.metrics[0].detail.empty() && width >= 24 && height >= 18)
        {
            std::array<std::string, 3> readings;
            std::vector<Cell> strip;
            auto const count = width >= 69 ? 3u : width >= 45 ? 2u : 1u;
            for (unsigned i = 0; i < count; ++i)
            {
                if (frame.metrics[i].value.empty()) continue;
                if (frame.role == DashboardFrame::Role::fill && i == 1 && frame.member_limit_progress)
                    readings[i] = std::to_string(frame.member_limit_progress->first) + " on disk (limit " +
                        std::to_string(frame.member_limit_progress->second) + ")";
                else if (i && frame.metrics[1].value == DashboardFrame::last_known_members)
                    readings[i] = frame.metrics[i].detail + (i == 1 ? " members last seen" : " groups last seen");
                else if (frame.role == DashboardFrame::Role::fill)
                    readings[i] = i == 2 ? "Groups   " + frame.metrics[i].detail :
                        frame.metrics[i].detail + (i == 1 ? " on disk" : "");
                else readings[i] = frame.metrics[i].value + "  " + frame.metrics[i].detail;
                readings[i] = excerpt(readings[i], inside / count - 2);
                strip.push_back({pad + i * inside / count, readings[i], panel_value});
            }
            paint_cells(strip, keys_color);
        }
        if (side_navigation)
        {
            sidebar_top = used;
            origin = width >= 100 ? 22 : 20;
            width -= origin; pad = width >= 72 ? 2 : 1; inside = width - pad * 2;
            directory.emplace_back(" BROWSE", panel_value);
            for (size_t i = 0; i < navigation.size(); ++i)
            {
                auto label = std::string(i == tab_ ? "> " : "  ") + std::to_string(i + 1) + " " + std::string(name(i));
                directory.emplace_back(std::move(label), i == tab_ ? banner : keys_color);
            }
            if (height >= 18)
            {
                directory.emplace_back("", keys_color);
                directory.emplace_back(broker_view ? " POOL" : worker_view ? " WORKER" : " THIS VIEW", panel_value);
                if (help_ && adding_) directory.emplace_back(" Worker setup", keys_color);
                else if (view == DashboardFrame::farm)
                {
                    directory.emplace_back(farm_readings ? "  d Destinations" : "> d Destinations", farm_readings ? keys_color : panel_value);
                    directory.emplace_back(farm_readings ? "> o Observations" : "  o Observations", farm_readings ? panel_value : keys_color);
                }
                else
                {
                    constexpr std::array<std::string_view, DashboardFrame::count> topics{
                        " Job overview", " Hardware readings", " Pool directory", " In progress", " Destinations", " Work progress"};
                    directory.emplace_back(broker_view ? (tab_ == 0 ? " Broker activity" : tab_ == 1 ? " Registered workers" : " Current tasks") :
                        worker_view ? (tab_ == 1 ? " Deliveries" : " Worker activity") :
                        actions ? " Checks and waits" : topics[view], keys_color);
                }
                directory.emplace_back("", keys_color);
                directory.emplace_back(" t Appearance", keys_color);
                if (fill_controls() || broker_setup_) directory.emplace_back(" a Worker setup", keys_color);
                if (pool_browser_available_ && !attached) directory.emplace_back(" b Find pools", keys_color);
                if (broker_view && broker_routes_ > 1) directory.emplace_back(" [ ] Switch broker", keys_color);
            }
        }
        displayed_pairing_.clear(); displayed_policy_ = false;
        auto const signing_pool = attached || pairing_pool_id_.empty() ? frame.job_pools.end() :
            std::find_if(frame.job_pools.begin(), frame.job_pools.end(), [&](auto const& p) { return p.id == pairing_pool_id_; });
        bool const operations = view == DashboardFrame::overview && !filtering_ && filters_[tab_].empty() &&
            !frame.metrics.front().value.empty() && height >= 8;
        bool const fill_home = operations && frame.role == DashboardFrame::Role::fill;
        auto cards = [&](std::span<DashboardFrame::Row const> data, std::optional<size_t> first_row, bool metrics = false) {
            if (data.empty() || inside < 5 * data.size()) return;
            unsigned const span = inside / unsigned(data.size());
            std::vector<std::string> labels;
            std::vector<std::vector<std::string>> readings(data.size());
            for (size_t i = 0; i < data.size(); ++i)
            {
                labels.push_back((first_row && row_ == *first_row + i ? "> " : "") + data[i].value);
                wrap_lines(data[i].detail, span - 2, 4, readings[i]);
                if (readings[i].size() == 4)
                {
                    readings[i].resize(3);
                    readings[i].back() = excerpt(readings[i].back() + "...", span - 2);
                }
            }
            size_t depth = 1;
            for (auto const& reading : readings) depth = std::max(depth, reading.size());
            if (color && first_row && row_ >= *first_row && row_ - *first_row < data.size())
            {
                auto const slot = row_ - *first_row;
                auto extend = [span](std::string& cell) { if (cell.size() < span - 1) cell.resize(span - 1, ' '); };
                extend(labels[slot]);
                readings[slot].resize(depth);
                for (auto& part : readings[slot]) extend(part);
            }
            for (size_t y = 0; y <= depth; ++y)
            {
                std::vector<Cell> columns;
                for (size_t i = 0; i < data.size(); ++i)
                {
                    auto text = !y ? std::string_view(labels[i]) : y <= readings[i].size() ?
                        std::string_view(readings[i][y - 1]) : std::string_view{};
                    bool const focused = first_row && row_ == *first_row + i;
                    auto const tone = metrics ? (y ? panel_accent : keys_color) :
                        focused ? selected : y ? panel_value : panel_accent;
                    columns.push_back({pad + unsigned(i) * span, text, tone});
                }
                paint_cells(columns, keys_color);
            }
        };
        auto stacked_panel = [&](DashboardFrame::Panel const& panel)
        {
            if (panel.heading.empty() || used + 4 >= height) return;
            section(panel.heading);
            for (auto const& r : panel.rows) if (!r.value.empty() && used + 3 < height)
            {
                if (inside < 3) return;
                auto val = compact(r.detail, inside - std::min<unsigned>(inside / 2, unsigned(r.value.size())) - 1);
                cells({{pad, r.value, muted}, {right(val, pad + 1), val, emphasis}});
            }
        };
        if (!help_ && !details_)
        {
            if (operations)
            {
                auto const& a = frame.panels[0]; auto const& b = frame.panels[1];
                bool const replot = b.heading == DashboardFrame::replot_heading;
                bool const spacious = height >= 28;
                bool const attention_needed = fill_home && !problems.empty();
                bool const wait_summary = attention_needed && problems.front().value == frame.summary;
                // A pacing countdown sits at the end of the message. Give it
                // a line of its own when it won't fit beside the heading.
                bool const inline_summary = height >= 14 && inside >= 54 &&
                    (!wait_summary || frame.summary.size() <= inside - 20);
                if (height >= 20) line("");
                if (height >= 14) section(broker_view ? "POOL PERFORMANCE" : worker_view ? "WORKER ACTIVITY" :
                    fill_home ? "FILL PROGRESS" : "AT A GLANCE",
                    inline_summary ? excerpt(frame.summary, inside - 20) : "");
                if (!inline_summary && !frame.summary.empty() && used + 5 < height)
                {
                    if (wait_summary && height >= 12)
                    {
                        std::vector<std::string> countdown;
                        wrap_lines(frame.summary, inside, 3, countdown);
                        for (auto const& part : countdown) cells({{pad, part, emphasis}});
                    }
                    else cells({{pad, excerpt(frame.summary, inside), emphasis}});
                }
                if (inside >= 54)
                    cards(frame.metrics, {}, true);
                else
                    for (auto const& metric : frame.metrics) if (!metric.value.empty())
                        cells({{pad, metric.value, keys_color}, {std::max(width / 2, pad + unsigned(metric.value.size()) + 1),
                            metric.detail, panel_accent}}, keys_color);
                auto const& progress = frame.progress ? frame.progress : frame.member_limit_progress;
                if (progress && progress->second && height >= 12 && inside >= 24)
                {
                    auto const [done, total] = *progress;
                    long double const ratio = static_cast<long double>(std::min(done, total)) / total;
                    auto const pct = std::to_string(unsigned(ratio * 100)) + (!frame.progress ? "% of member limit" :
                        replot ? "% on disk" : "% complete");
                    unsigned const length = inside - unsigned(pct.size()) - 2;
                    unsigned const completed = unsigned(ratio * length);
                    std::string bar_done(completed, color ? ' ' : '#'), bar_left(length - completed, color ? ' ' : '-');
                    if (spacious) line("");
                    cells({{pad, bar_done, filled}, {pad + completed, bar_left, track}, {pad + length + 2, pct, emphasis}});
                }
                if (frame.elapsed_seconds && height >= 16)
                {
                    auto const elapsed = dashboard_clock(*frame.elapsed_seconds) + " elapsed";
                    auto const start = pad + unsigned(elapsed.size()) + 4;
                    auto const edge = right("Enter  Run details", start);
                    auto const& rows = frame.rows[DashboardFrame::overview];
                    auto const recent = std::find_if(rows.begin(), rows.end(),
                        [](auto const& row) { return row.section == DashboardFrame::Section::published; });
                    std::string_view pace;
                    if (recent != rows.end() && start + recent->value.size() + 2 <= edge) pace = recent->value;
                    cells({{pad, elapsed, muted}, {start, pace, plain}, {edge, fill_home ? "Enter  Run details" : "", muted}});
                }
                if (attention_needed && used + 3 < height)
                {
                    if (spacious) line("");
                    auto const& issue = problems.front();
                    std::string const link = "6 Actions (" + std::to_string(problems.size()) + ")";
                    unsigned const limit = inside > link.size() + 4 ? inside - unsigned(link.size()) - 3 : inside;
                    cells({{pad, wait_summary ? "Next step" : compact(issue.value, limit), panel_warning},
                        {pad + limit + 3, link, panel_value}}, keys_color);
                    std::vector<std::string> message;
                    unsigned const room = std::min(spacious ? 4u : height >= 20 ? 3u : 2u, height - 2 - used);
                    wrap_lines(issue.detail, inside, room + 1, message);
                    if (message.size() > room)
                    {
                        message.resize(room);
                        message.back() = excerpt(message.back() + "...", inside);
                    }
                    for (auto const& part : message) cells({{pad, part, panel_value}}, keys_color);
                }
                auto show_panels = [&] {
                    if (a.heading.empty() || used + 3 >= height) return;
                    if (height >= 20 && used + 7 < height) line("");
                    if (inside < 62)
                    {
                        stacked_panel(replot ? b : a);
                        stacked_panel(replot ? a : b);
                        return;
                    }
                    unsigned const gap = inside >= 98 ? 5u : 3u, half = (inside - gap) / 2, split = pad + half + gap;
                    auto rule_for = [&](std::string const& label) {
                        return std::string(half > label.size() + 1 && !label.empty() ? half - label.size() - 1 : 0, '-');
                    };
                    cells({{pad, a.heading, heading}, {pad + unsigned(a.heading.size()) + 1, rule_for(a.heading), rule},
                        {split, b.heading, heading}, {split + unsigned(b.heading.size()) + 1, rule_for(b.heading), rule}});
                    auto label_width = [&](auto const& panel) {
                        unsigned longest = 0;
                        for (auto const& row : panel.rows) longest = std::max(longest, unsigned(row.value.size()));
                        return std::min(half * 3 / 5, longest + 3);
                    };
                    auto const l = label_width(a), r = label_width(b);
                    for (size_t i = 0; i < a.rows.size(); ++i)
                    {
                        auto const& lhs = a.rows[i]; auto const& rhs = b.rows[i];
                        if (lhs.value.empty() && rhs.value.empty()) continue;
                        cells({{pad, excerpt(lhs.value, l - 1), muted}, {pad + l, compact(lhs.detail, half - l), emphasis},
                            {split, excerpt(rhs.value, r - 1), muted}, {split + r, compact(rhs.detail, half - r), emphasis}});
                    }
                };
                // A replot can have published every group and still be waiting to retire the old plots.
                if (replot) show_panels();
                auto const& stages = frame.rows[DashboardFrame::stages];
                auto const current = std::min<uint64_t>({frame.activity_start.value_or(0), stages.size(), 4});
                if (fill_home && current && inside >= 40 && height >= used + (replot ? 7 : 12))
                {
                    if (height >= 21) line("");
                    section("IN PROGRESS", "4  Plot activity");
                    size_t const per_row = inside >= 72 ? 4 : 2;
                    for (size_t i = 0; i < current; i += per_row)
                        cards(std::span(stages).subspan(i, std::min<size_t>(per_row, current - i)), {});
                }
                if (!replot && height >= 16) show_panels();
                if (fill_home && inside >= 34 && used + 5 < height)
                    for (auto const& item : frame.rows[DashboardFrame::overview])
                        if (item.section == DashboardFrame::Section::active)
                        {
                            line("");
                            cells({{pad, item.value, heading}});
                            cells({{pad, excerpt(item.detail, inside), plain}});
                            break;
                        }
            }
            else if (view == DashboardFrame::overview && !frame.summary.empty()) line(frame.summary, emphasis);
            auto const& path = last_path_.empty() ? frame.latest_output : last_path_;
            if (view == DashboardFrame::overview && !path.empty() && used + 3 < height)
            {
                constexpr unsigned label_width = 16;
                if (height >= 22 && used + 3 < height) line("");
                std::string_view output(path);
                auto slash = output.find_last_of("/\\");
                if (slash != output.npos) output.remove_prefix(slash + 1);
                auto shortened = compact(output, inside > label_width ? std::min(inside - label_width, 72u) : 1u);
                cells({{pad, "Latest output", muted}, {pad + label_width, shortened, muted}});
            }
            if (fill_home && !frame.resource_history.empty() && inside >= 54 && used + 8 < height)
            {
                line("");
                section("HARDWARE", inside >= 70 ? "Whole device except plotter CPU     2  Resources" : "2  Resources");
                charts(dashboard_series(frame, nullptr, inside / 27), height > used + 8 ? 3 : 2);
            }
            if (operations && review && !page_rows.empty() && used + 9 < height)
            {
                line("");
                section("Job review", "Up/Down  Select");
            }
            if (operations && !fill_controls() && used + 3 < height)
            {
                line("");
                section(broker_view ? "Pool status" : "Status and recent activity", broker_view ? "3  Tasks" : "2  Activity");
            }
            if (view != DashboardFrame::overview)
            {
                constexpr std::array titles{"", "Hardware and storage", "Workers and pools", "Plot activity", "Farm ledger", "Worker activity"};
                if (height >= 16) line("");
                std::string context;
                auto const total = page_rows.size() + (plot_activity ? frame.rows[DashboardFrame::stages].size() : 0) +
                    (view == DashboardFrame::farm ? frame.ledger.size() : 0);
                if (farm_readings && !frame.farm_observations.empty())
                    context = "Last 30 s";
                else if (view != DashboardFrame::farm && !plot_activity && view != DashboardFrame::workers && total > height / 2 && filters_[tab_].empty())
                    context = "Row " + std::to_string(std::min(row_, total - 1) + 1) + " of " + std::to_string(total);
                else if (view == DashboardFrame::farm && !farm_readings && !frame.ledger.empty())
                {
                    auto drives = frame.ledger.size() + frame.omitted_destinations;
                    context = std::to_string(drives) + (drives == 1 ? " destination" : " destinations");
                }
                if (!farm_readings && frame.elapsed_seconds && (context.empty() || width >= 72))
                    context += (context.empty() ? "" : "   ") + dashboard_clock(*frame.elapsed_seconds) + " elapsed";
                section(broker_view ? (view == DashboardFrame::workers ? "Registered workers" : "Current tasks") :
                    worker_view ? "Worker activity" : actions ? "Checks and waits" : farm_readings ? "Farm observations" : titles[view], context);
                if (pool_performance && !filtering_ && filters_[tab_].empty() && used + 5 < height)
                {
                    auto const& generation = *frame.pool_generation;
                    auto const pace = dashboard_pool_pace(generation.all, generation.window_ms);
                    auto const count = std::to_string(generation.all.members);
                    auto const span = generation.window_ms < 1000 ? "under 1 s" :
                        std::to_string(generation.window_ms / 1000) + " s";
                    if (inside >= 70)
                    {
                        std::array<DashboardFrame::Row, 3> values{{
                            {"Delivered to this fill", count + (generation.all.members == 1 ? " member" : " members")},
                            {"Recent pace", pace}, {"Window", span}}};
                        cards(values, {}, true);
                    }
                    else
                    {
                        cells({{pad, count + (generation.all.members == 1 ? " member delivered to this fill" : " members delivered to this fill"), panel_value}});
                        cells({{pad, pace + "   (" + span + ")", emphasis}});
                    }
                    if (!generation.complete && used + 4 < height)
                        cells({{pad, "Some deliveries have no pool attribution.", muted}});
                }
                if (view == DashboardFrame::farm)
                {
                    if (!side_navigation || height < 18)
                    {
                        std::string drives = inside >= 34 ? "d Destinations" : "d Drives";
                        std::string readings = "o Observations";
                        if (!color) (farm_readings ? readings : drives).insert(0, "> ");
                        cells({{pad, drives, farm_readings ? muted : selected},
                            {pad + unsigned(drives.size()) + 2, readings, farm_readings ? selected : muted}});
                    }
                    if (!farm_readings && !details_ && !filtering_ && filters_[tab_].empty() &&
                        frame.ledger.size() > 1 && inside >= 56 && height >= 22)
                    {
                        unsigned const prefix = unsigned(std::max<size_t>(5, std::to_string(frame.ledger.size()).size() + 1));
                        bool const numbered = frame.ledger.size() <= (inside / 7) * 2;
                        unsigned const per_line = numbered ? inside / 7 : (inside - prefix) / 9 * 8;
                        if (used + 11 < height)
                        {
                            // Follow the selected drive on large farms, leaving
                            // room for its name, counts and any recovery action.
                            size_t const page = per_line * std::min<unsigned>(6, height - used - 11);
                            auto const first_drive = std::min(row_, frame.ledger.size() - 1) / page * page;
                            auto const last_drive = std::min(frame.ledger.size(), first_drive + page);
                            auto const checks = std::count_if(frame.ledger.begin(), frame.ledger.end(),
                                [](auto const& d) { return d.needs_attention(); });
                            auto const done = std::count_if(frame.ledger.begin(), frame.ledger.end(),
                                [](auto const& d) { return d.state == "complete"; });
                            std::string summary = std::to_string(done) + " done   " + std::to_string(checks) + " to check";
                            if (frame.omitted_destinations) summary += " in view";
                            auto legend = DashboardFrame::Ledger::legend;
                            while (!legend.empty() && pad + 15 + legend.size() + summary.size() > width)
                            {
                                auto const last = legend.rfind("  ");
                                legend = last == legend.npos ? std::string_view{} : legend.substr(0, last);
                            }
                            cells({{pad, "Drive map", heading}, {pad + 12, legend, muted},
                                {right(summary, pad + 15 + unsigned(legend.size())), summary, checks ? attention : emphasis}});
                            std::vector<Cell> marks;
                            std::vector<std::string> labels;
                            for (size_t start = first_drive; start < last_drive; start += per_line)
                            {
                                auto first = std::to_string(start + 1);
                                marks.clear(); labels.clear();
                                if (!numbered) marks.push_back({pad, first, muted});
                                else labels.reserve(per_line);
                                for (unsigned i = 0; i < per_line && start + i < last_drive; ++i)
                                {
                                    auto mark = frame.ledger[start + i].mark();
                                    bool const focused = row_ == start + i;
                                    if (numbered)
                                    {
                                        auto id = std::to_string(start + i + 1);
                                        labels.push_back((focused ? "[" : " ") + std::string(2 - id.size(), ' ') + id + " " +
                                            std::string(mark) + (focused ? "]" : " "));
                                        marks.push_back({pad + i * 7, labels.back(), focused ? banner : mark == "!" ? panel_warning :
                                            mark == ">" ? panel_accent : mark == "+" ? alternate_graph : keys_color});
                                    }
                                    else marks.push_back({pad + prefix + i + i / 8, mark, focused ? banner : mark == "!" ? attention :
                                        mark == ">" || mark == "+" ? heading : muted});
                                }
                                paint_cells(marks, plain);
                            }
                        }
                    }
                    if (!frame.farm_observations.empty() && !filtering_ && filters_[tab_].empty() && height >= 14)
                    {
                        auto summary = dashboard_farm_summary(frame.farm_observations);
                        if (!farm_readings) summary = "Harvester activity   " + summary;
                        auto const tone = std::any_of(frame.farm_observations.begin(), frame.farm_observations.end(),
                            [](auto const& s) { return s.priority() != DashboardFrame::FarmObservation::normal; }) ? attention : emphasis;
                        std::vector<std::string> summary_lines;
                        wrap_lines(summary, inside, 3, summary_lines);
                        for (auto const& part : summary_lines) cells({{pad, part, tone}});
                    }
                }
                if (height >= 20 && (view != DashboardFrame::farm || height >= 26)) line("");
            }
            if (signing_pool != frame.job_pools.end() && !pairings_.empty())
                line(std::to_string(pairings_.size()) + " pending compute pairing   " + (view == DashboardFrame::workers ? "1 then a Review" : "a Review"));
            auto const omitted = (actions || (view == DashboardFrame::farm && !farm_readings) ? 0 : frame.omitted[view]) +
                (plot_activity ? frame.omitted[DashboardFrame::stages] : 0);
            if (omitted) line(std::to_string(omitted) + " additional rows beyond this view");
        }
        if (help_ && !adding_)
        {
            section("Dashboard help");
            wrap(broker_view ? "1 Overview   2 Workers   3 Tasks" : worker_view ? "1 Operations   2 Activity" :
                "1 Operations   2 Resources   3 Workers   4 Plot activity   5 Farm   6 Actions");
            detail_groups.push_back(overlay.size());
            wrap("Navigate", heading);
            wrap("Tab / Right / Left    Switch views");
            wrap("Up / Down or j/k      Select a row or scroll its details");
            wrap("Enter                 Show the full row and its action");
            wrap("/                     Find text in names, paths and details");
            wrap("Enter applies a filter. Esc cancels an edit. Use / then Enter to show all rows.", muted);
            detail_groups.push_back(overlay.size());
            wrap("Shortcuts", heading);
            if (fill_controls()) wrap("Farm   d Destinations   o Farm observations");
            if (pool_browser_available_ && !attached) wrap("b                     Find pools to use for plotting");
            if (broker_view && broker_routes_ > 1) wrap("[ / ]                 Switch to the previous or next broker");
            wrap("t                     Change layout or colors");
            if (fill_controls()) wrap(can_change_pool_ && !attached ? "a                     Add a worker or review pairing requests" :
                "a                     Worker and pairing instructions");
            if (broker_setup_) wrap("a                     How to add a worker to this pool");
            detail_groups.push_back(overlay.size());
            if (fill_controls())
            {
                wrap("Plot compatibility", heading);
                wrap("This format is for testnet11. PoS2 requires a v2 Plot NFT, even for self-pooling. Check current.version with chia plotnft inspect -i ID.");
                detail_groups.push_back(overlay.size());
            }
            wrap("Leave this view", heading);
            wrap("Esc                   Return from details or help");
            wrap(attached ? "q or Ctrl-C           Close this observer" : worker_view ?
                "q hides the dashboard. Enter reopens it. Ctrl-C stops lending." : "q hides the dashboard. Enter reopens it. Ctrl-C stops plotting.");
        }
        else if (help_)
        {
            auto const* choice = !attached && chosen_pool_ ? &*chosen_pool_ : nullptr;
            auto const& setup_id = choice ? choice->id : setup_pool_id_;
            auto selected_pool = std::find_if(frame.job_pools.begin(), frame.job_pools.end(),
                [&](auto const& p) { return p.id == setup_id; });
            if (setup_id.empty()) selected_pool = frame.job_pools.size() == 1 ? frame.job_pools.begin() : signing_pool;
            pool::JobPool browsed;
            auto const* target = selected_pool == frame.job_pools.end() ? nullptr : &*selected_pool;
            // A saved address can be older than this fill's live broker.
            if (choice && (!target || choice->advertised() || target->endpoint.empty()))
            {
                browsed = {choice->id, choice->name, choice->endpoint, choice->broker_policy, choice->advertised()};
                target = &browsed;
            }
            bool const local_only = !target && frame.sharing == DashboardFrame::Sharing::local && frame.job_pools.empty();
            // Browsing another pool must not expose the session signer's controls.
            bool const signs = selected_pool != frame.job_pools.end() && selected_pool == signing_pool;
            bool const can_pair = !choice && signs;
            displayed_policy_ = can_pair && !broker_policy_.empty();
            if (!displayed_policy_) choosing_policy_ = false;
            if (!can_pair || pairings_.empty()) { review_pairing_.clear(); entered_code_.clear(); }
            bool const invitation = target && (target->policy == "invite" || target->pairing == false || (signs && broker_policy_ == "invite"));
            auto const title = choosing_policy_ ? "Choose how machines join" : !review_pairing_.empty() ? "Review this machine" :
                choice ? "Manage this pool" : "Add a worker";
            section(title, target ? target->name : "");
            if (!attached && !pool_action_status_.empty()) wrap(pool_action_status_, emphasis);
            if (choosing_policy_)
            {
                wrap("Current broker policy   " + broker_policy_);
                wrap("Choose the minimum for new enrollments. A machine can require a stricter policy.");
                wrap("o  Open       Join automatically when both machines allow it.");
                wrap("a  Approve    The broker operator reviews each request.");
                wrap("c  Code       The operator enters the requesting machine's code.");
                wrap("i  Invite     Transfer a private invitation file.");
            }
            else if (can_pair && !pairings_.empty())
            {
                auto id = review_pairing_.empty() ? selected_pairing_ : review_pairing_;
                auto selected = std::find_if(pairings_.begin(), pairings_.end(), [&](auto const& p) { return p.id == id; });
                if (selected == pairings_.end())
                {
                    review_pairing_.clear();
                    selected = pairings_.begin();
                }
                selected_pairing_ = displayed_pairing_ = selected->id;
                wrap("Enrollment request   " + selected->name + " (" + selected->purpose + ")", heading);
                wrap("Request " + selected->reference + "   " + std::to_string(selected - pairings_.begin() + 1) + " of " + std::to_string(pairings_.size()));
                if (review_pairing_.empty()) wrap("Press Enter to review this machine.");
                else if (declining_) wrap("Decline this request?");
                else if (!needs_code_) wrap("Approve this machine?");
                else
                {
                    wrap("Enter the pairing code shown on the requesting machine");
                    std::string code;
                    for (auto c : entered_code_) { if (code.size() == 4 || code.size() == 9 || code.size() == 14) code += '-'; code += c; }
                    wrap("Code  " + code + "_");
                }
            }
            if (can_pair && !pairing_status_.empty()) wrap(pairing_status_, emphasis);
            if (!target && !setup_id.empty())
                wrap("This pool is no longer in the active list. Return to Workers to choose another pool.");
            else if (review_pairing_.empty() && !choosing_policy_)
            {
                if (choice)
                {
                    wrap("Plotting on this machine", heading);
                    if (!pool_selection_limit_.empty()) wrap(pool_selection_limit_, emphasis);
                    else if (can_change_pool_ && (choice->selectable() || choice->plotting_source))
                    {
                        if (choice->fill_only)
                            wrap(choice->plotting_source ? "s  Stop using this pool for ordinary fills" : "s  Use this pool for all plotting jobs", emphasis);
                        else wrap(choice->plotting_source ? "s  Stop using this pool for plotting" : "s  Use this pool for plotting", emphasis);
                    }
                    else if (!choice->enrolled && !choice->can_join)
                        wrap(pool_command("plotting add-pool --invitation FILE"), panel_value);
                    else if (!choice->plotting_source)
                        wrap(pool_command("plotting add-pool " + choice->id), panel_value);
                    if (choice->worker_default) wrap("Default lending pool on this machine.", muted);
                }
                if (!local_only)
                {
                    detail_groups.push_back(overlay.size());
                    wrap("On the lending machine", heading);
                    std::string command = "xchplot2 compute join";
                    auto const mode = background_command_ ? " --background" : " --tui";
                    std::string broker = "HOST:PORT";
                    if (target && !target->endpoint.empty())
                    {
                        try
                        {
                            auto const route = pool::parse_endpoint(target->endpoint);
                            if (pool::worker_route_host(route.host))
                                broker = route.host.find(':') == route.host.npos ? route.host + ":" + std::to_string(route.port) :
                                    pos2gpu::shell_argument(target->endpoint);
                            else broker = "HOST:" + std::to_string(route.port);
                        }
                        catch (std::runtime_error const&) { /* Old or incomplete reported route. */ }
                    }
                    if (invitation) command += " FILE";
                    else if (target)
                    {
                        // New direct enrollment pins the full ID. Discovery also accepts a unique prefix.
                        auto prefix = target->id.substr(0, 12);
                        auto same_prefix = [&](auto const& p) { return p.id != target->id && p.id.starts_with(prefix); };
                        bool const unique = target->advertised && std::none_of(frame.job_pools.begin(), frame.job_pools.end(), same_prefix) &&
                            std::none_of(pools_.begin(), pools_.end(), same_prefix);
                        command += " --pool " + (unique ? prefix : target->id);
                    }
                    if (target && !target->advertised) command += " --broker " + broker;
                    if (background_command_ && !target && !invitation) command += " --tui";
                    wrap(command + mode, panel_value);
                    if (invitation)
                    {
                        wrap("Ask the broker operator for a private invitation. Replace FILE with its path.");
                        if (target) wrap("Already enrolled on the worker? Replace FILE with --pool " + target->id);
                    }
                    else if (target)
                    {
                        if (target->policy == "open") wrap("New workers join automatically when their policy is open.");
                        else if (target->policy == "approve") wrap("The broker operator approves each new worker.");
                        else if (target->policy == "code") wrap("Give the code on the worker's screen to the broker operator.");
                        else if (target->policy == "varies by broker") wrap("Enrollment depends on which broker answers.");
                    }
                    else wrap(frame.job_pools.size() > 1 ? "Choose one of this fill's pools for lending." : "Choose this plotting machine's pool.");
                    if (target && target->advertised)
                    {
                        // Seeing an announcement here does not mean it reached the worker.
                        wrap("If the worker cannot find this pool, connect directly", muted);
                        wrap(command + " --broker " + broker + mode, panel_value);
                    }
                    if (target && broker.starts_with("HOST:"))
                        wrap(broker == "HOST:PORT" ? "Replace HOST:PORT with the broker address and TCP port reachable from the worker." :
                            "Replace HOST with the broker address reachable from the worker.");
                    wrap(background_command_ ? "Starts now and at login. Stop with xchplot2 compute leave." :
                         "Runs here until Ctrl-C. Press q to keep lending without the dashboard.", muted);
                    wrap(background_command_ ? "m  Show foreground command" : "m  Show background command", emphasis);
                }
                else wrap("This fill uses local compute.");
                if (!choice)
                {
                    if (!local_only)
                    {
                        detail_groups.push_back(overlay.size());
                        wrap(broker_view ? "On the broker" : "On the plotting machine", heading);
                    }
                    if (setup_id.empty() && frame.job_pools.size() > 1) wrap("In Workers, select a pool and press a for its command.");
                    if (!attached && pool_browser_available_) wrap("b  Choose pools for plotting", emphasis);
                    if (displayed_policy_) wrap("p  Change enrollment policy   " + broker_policy_);
                    if (invitation)
                    {
                        wrap("Create FILE on the pool's signing machine, then transfer it privately to the worker.");
                        wrap(can_pair ? pool_command("invite FILE --name NAME") : "xchplot2 compute invite FILE --name NAME", panel_value);
                    }
                    if (local_only && !(can_change_pool_ && !attached))
                        wrap("Start a persistent pool with " + pool_command("create") + ".");
                    else if (!local_only && !invitation && !can_pair)
                        wrap("Review pending machines on the pool's signing machine with xchplot2 compute approve.");
                    else if (!local_only && !invitation && pairings_.empty()) wrap("New requests that need approval appear here.");
                }
            }
        }
        else if (fill_home)
        {
            if (details_)
            {
                section("Run details");
                auto const& last = last_path_.empty() ? frame.latest_output : last_path_;
                wrap(frame.state, emphasis);
                if (!frame.summary.empty()) wrap(frame.summary);
                for (auto const& panel : frame.panels) if (!panel.heading.empty())
                {
                    detail_groups.push_back(overlay.size());
                    wrap(panel.heading, heading);
                    for (auto const& r : panel.rows) if (!r.value.empty()) wrap(r.value + "   " + r.detail);
                }
                if (!last.empty()) { detail_groups.push_back(overlay.size()); wrap("Latest output", heading); wrap(last); }
                for (auto const& item : frame.rows[DashboardFrame::overview])
                {
                    detail_groups.push_back(overlay.size());
                    wrap(item.value, heading);
                    if (!item.detail.empty()) wrap(item.detail);
                }
            }
        }
        else
        {
            auto const& query = filters_[tab_];
            enum class Band { processor, graphics, storage, network, power, live, waiting, active, activity, choices, observations, pools, capacity, workers, local, drives,
                farm_lookups, farm_lookup_notes, farm_io, farm_reader, farm_plan, farm_status, farm_service };
            struct Item
            {
                DashboardFrame::Row const* row;
                DashboardFrame::Ledger const* drive;
                Band band;
                std::string_view pool_id;
                DashboardFrame::FarmObservation const* observation;
                std::optional<DashboardFrame::PoolPerformance> delivery;
            };
            std::vector<Item> items;
            std::vector<DashboardFrame::Row> destinations;
            std::vector<DashboardFrame::Row> farm_sources;
            std::map<std::string_view, size_t> source_counts;
            std::vector<bool> displayed_lookup_rows;
            std::vector<DashboardFrame::Row> job_pools;
            auto matches = [&](std::string const& value) {
                auto folded = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : int(c); };
                return std::search(value.begin(), value.end(), query.begin(), query.end(),
                                   [&](char x, char y) { return folded(x) == folded(y); }) != value.end();
            };
            auto add = [&](DashboardFrame::Row const& item, Band band, DashboardFrame::Ledger const* drive = nullptr,
                           std::string_view pool_id = {}, DashboardFrame::FarmObservation const* observation = nullptr,
                           std::optional<DashboardFrame::PoolPerformance> delivery = {}) {
                bool found = query.empty() || matches(item.value) || matches(item.detail);
                if (!found && observation)
                {
                    RowDetails record{};
                    record.observation = *observation;
                    auto fields = detail_fields(record);
                    found = std::any_of(fields.begin(), fields.end(), [&](auto const& field) {
                        return matches(field.value + " " + field.detail);
                    });
                }
                if (found) items.push_back({&item, drive, band, pool_id, observation, delivery});
            };
            auto number = [](std::optional<uint64_t> n) { return n ? std::to_string(*n) : std::string("-"); };
            auto groups = [&](std::optional<uint64_t> files, std::optional<uint64_t> members) {
                if (!files && !members) return std::string("Unobserved");
                return number(files) + (files == 1 ? " group / " : " groups / ") +
                    number(members) + (members == 1 ? " member" : " members");
            };
            if (view == DashboardFrame::farm && !farm_readings)
            {
                destinations.reserve(frame.ledger.size());
                for (auto const& d : frame.ledger)
                {
                    std::string counts;
                    if (!query.empty())
                    {
                        if (d.files || d.members) counts = (d.inspected ? "Present  " : "Saved  ") + groups(d.files, d.members) + ".";
                        if (d.missing_files.value_or(0) || d.missing_members.value_or(0))
                            counts += " Missing  " + groups(d.missing_files, d.missing_members) + ".";
                        if (d.planned_files || d.planned_members) counts += " Plan  " + groups(d.planned_files, d.planned_members) + ".";
                        if (auto action = d.action(); !action.empty()) { counts += ' '; counts += action; }
                    }
                    destinations.push_back({d.path + "   " + d.state_label(), std::move(counts)});
                    add(destinations.back(), Band::drives, &d);
                }
                if (auto const count = frame.omitted_destinations; count && !details_)
                    cells({{pad, std::to_string(count) + (inside < 42 ? " more   " : count == 1 ? " more drive   " : " more drives   ") +
                        (attached ? "status DIR --inspect" : "status DIR --tui"), attention}});
            }
            if (farm_readings)
            {
                displayed_lookup_rows.resize(frame.rows[view].size());
                farm_sources.reserve(frame.farm_observations.size());
                for (auto const& source : frame.farm_observations)
                {
                    ++source_counts[source.source];
                    if (source.fallback_row && *source.fallback_row < displayed_lookup_rows.size())
                        displayed_lookup_rows[*source.fallback_row] = true;
                    auto const& w = source.window;
                    std::string description(dashboard_farm_status(w));
                    if (!source.scope.empty()) description += "   " + source.scope;
                    if (dashboard_farm_count_known(w))
                        description += "   " + std::to_string(w.completions) + " completed lookups in 30 s";
                    if (w.completions) description += "   95% within " + dashboard_farm_time(w.p95_ns);
                    if (source.deadline_ns) description += "   Deadline " + dashboard_farm_time(*source.deadline_ns);
                    if (w.incomplete) description += "   Partial log";
                    farm_sources.push_back({source.source, std::move(description), DashboardFrame::Section::lookups});
                    add(farm_sources.back(), Band::farm_lookups, nullptr, {}, &source);
                }
                if (auto const count = frame.omitted_farm_observations; count && !details_)
                    cells({{pad, std::to_string(count) + (count == 1 ? " source" : " sources") + " outside the lookup table", attention}});
            }
            if (plot_activity)
            {
                auto const& stages = frame.rows[DashboardFrame::stages];
                auto const boundary = frame.activity_start.value_or(stages.size());
                for (size_t i = 0; i < stages.size(); ++i)
                    add(stages[i], i >= boundary ? Band::activity : i < 4 ? Band::live : Band::active);
                for (auto tab : {DashboardFrame::overview, DashboardFrame::workers})
                    for (auto const& row : frame.rows[tab])
                        if (row.section == DashboardFrame::Section::waiting) add(row, Band::waiting);
            }
            if (view == DashboardFrame::workers && fill_controls())
            {
                auto const& generation = frame.pool_generation;
                job_pools.reserve(frame.job_pools.size() + (generation ? generation->pools.size() : 0));
                auto pool_row = [&](std::string name, std::string const& id, std::string detail) {
                    auto const delivery = generation ? generation->for_pool(id) : std::nullopt;
                    if (delivery) detail += "   " + std::to_string(delivery->members) + " delivered. " +
                        dashboard_pool_pace(*delivery, generation->window_ms) + ".";
                    detail += "   Pool " + id;
                    job_pools.push_back({std::move(name), std::move(detail)});
                    add(job_pools.back(), Band::pools, nullptr, id, nullptr, delivery);
                };
                for (auto const& p : frame.job_pools)
                {
                    std::string detail = p.advertised ? "Announcing on LAN" : "Selected for plotting";
                    if (!p.policy.empty()) detail += "   Enrollment " + p.policy;
                    if (!p.endpoint.empty()) detail += "   " + p.endpoint;
                    pool_row(p.name.empty() ? p.id.substr(0, 12) : p.name, p.id, std::move(detail));
                }
                if (generation) for (auto const& [id, delivery] : generation->pools)
                    if (delivery.members && std::none_of(frame.job_pools.begin(), frame.job_pools.end(),
                        [&](auto const& pool) { return pool.id == id; }))
                        pool_row(id.substr(0, 12), id, "Delivered earlier in this run. Absent from the current pool list.");
            }
            size_t next_decision = frame.activity_start.value_or(0);
            for (size_t index = 0; index < page_rows.size(); ++index)
            {
                auto const& item = page_rows[index];
                Band band = Band::observations;
                using Section = DashboardFrame::Section;
                if (item.section == Section::waiting) band = Band::waiting;
                else if (item.section == Section::active) band = Band::active;
                else if (item.section == Section::choices || item.section == Section::published) band = Band::choices;
                else if (item.section == Section::pools) band = Band::capacity;
                else if (item.section == Section::workers) band = Band::workers;
                else if (item.section == Section::local) band = Band::local;
                if (view == DashboardFrame::resources)
                {
                    switch (item.section)
                    {
                    case Section::processor: band = Band::processor; break;
                    case Section::graphics: band = Band::graphics; break;
                    case Section::storage: band = Band::storage; break;
                    case Section::network: band = Band::network; break;
                    case Section::power: band = Band::power; break;
                    default: break;
                    }
                }
                if (view == DashboardFrame::farm)
                {
                    if (!farm_readings) continue;
                    if (item.section == Section::lookups && displayed_lookup_rows[index]) continue;
                    switch (item.section)
                    {
                    case Section::lookups: band = Band::farm_lookup_notes; break;
                    case Section::farm_io: band = Band::farm_io; break;
                    case Section::farm_reader: band = Band::farm_reader; break;
                    case Section::farm_plan: band = Band::farm_plan; break;
                    case Section::farm_status: band = Band::farm_status; break;
                    default: band = Band::farm_service; break;
                    }
                }
                if (!actions && view == DashboardFrame::stages && frame.activity_start)
                    band = index < *frame.activity_start ? Band::live : Band::activity;
                if (!plot_activity || !frame.timed_decision(item, next_decision)) add(item, band);
            }
            if (plot_activity || view == DashboardFrame::workers || view == DashboardFrame::farm || view == DashboardFrame::resources)
                std::stable_sort(items.begin(), items.end(), [](auto const& a, auto const& b) {
                    if (a.observation && b.observation)
                        return a.observation->priority() > b.observation->priority();
                    return a.band < b.band;
                });
            if (filtering_ || !query.empty())
            {
                auto const matches = details_ ? std::string{} :
                    std::to_string(items.size()) + (items.size() == 1 ? " match" : " matches");
                section("Filter  " + query + (filtering_ ? "_" : ""), matches);
            }
            auto context = [&](Item const& item) -> std::pair<std::string_view, std::string_view> {
                if (actions) return {"Action details", "Reason and next step"};
                if (review) return {"Selection", "Details"};
                if (item.drive) return {"Destination details", "Destination"};
                if (view == DashboardFrame::farm)
                {
                    if (item.band == Band::farm_io) return {"Plotting I/O", "Current limits"};
                    if (item.band == Band::farm_reader) return {"Farm reader", "Reported reading"};
                    if (item.band == Band::farm_plan) return {"Farm plan", "Estimate or setting"};
                    if (item.band == Band::farm_status) return {"Farm status", "Reported state"};
                    return {"Farm observation", "Reported observation"};
                }
                if (view == DashboardFrame::resources) return {"Resource reading", "Reported reading"};
                if (view == DashboardFrame::workers)
                {
                    if (item.band == Band::pools) return {"Pool details", "Deliveries and membership"};
                    if (item.band == Band::capacity) return {"Worker capacity", "Availability"};
                    if (item.band == Band::waiting) return {"Waiting for compute", "Reason and next step"};
                    if (item.band == Band::local) return {"Local compute", "Reported work"};
                    return {"Worker details", "Availability and work"};
                }
                if (broker_view) return view == DashboardFrame::stages ?
                    std::pair<std::string_view, std::string_view>{"Task details", "State and assignment"} :
                    std::pair<std::string_view, std::string_view>{"Pool status", "Reported state"};
                if (worker_view) return {"Worker activity", "Reported activity"};
                if (item.band == Band::waiting) return {"Current wait", "Reason and next step"};
                if (item.band == Band::active) return {"Active group", "Construction and timing"};
                if (item.band == Band::live) return {"Plotting stage", "Reported progress"};
                if (item.row->section == DashboardFrame::Section::published) return {"Publication details", "Publication record"};
                if (item.band == Band::activity || item.band == Band::choices) return {"Plot activity", "Recorded event"};
                return {"Job observation", "Reported observation"};
            };
            auto is_event = [&](Item const& item) {
                return item.band == Band::activity || item.band == Band::choices || (worker_view && view == DashboardFrame::stages);
            };
            if (return_to_detail_row_)
            {
                return_to_detail_row_ = false;
                if (selected_details_ && selected_details_->tab == tab_)
                {
                    auto const& opened = *selected_details_;
                    auto const same = [&](Item const& item) {
                        if (opened.drive) return item.drive && opened.drive->path == item.drive->path;
                        if (opened.observation) return item.observation && opened.observation->source == item.observation->source && opened.observation->scope == item.observation->scope;
                        if (opened.pool) return opened.pool->id == item.pool_id;
                        return opened.text.value == item.row->value && opened.text.section == item.row->section &&
                            (!opened.event || opened.text.detail == item.row->detail);
                    };
                    if (row_ >= items.size() || !same(items[row_]))
                    {
                        auto it = std::find_if(items.begin(), items.end(), same);
                        if (it != items.end()) row_ = size_t(it - items.begin());
                        else selection_missing_ = true;
                    }
                }
            }
            if (selection_missing_ && !details_) cells({{pad, "The previous selection is no longer in this list.", muted}});
            if (!details_ || !selected_details_) row_ = items.empty() ? 0 : std::min(row_, items.size() - 1);
            // Use the last row actually displayed; arrivals and withdrawals cannot change an open record.
            if (!details_ || !selected_details_)
            {
                if (items.empty()) selected_details_.reset();
                else
                {
                    auto const& item = items[row_];
                    auto const [title, field] = context(item);
                    auto history = view == DashboardFrame::resources ? history_for(item.row->value) : nullptr;
                    auto& snap = selected_details_.emplace(RowDetails{*item.row, title, field, tab_, row_, items.size(), is_event(item), {}, {}, {}, {},
                        item.delivery, frame.pool_generation ? frame.pool_generation->window_ms : 0});
                    if (item.drive) { snap.drive = *item.drive; snap.text.value = item.drive->path; }
                    if (item.observation) { snap.observation = *item.observation; snap.text.value = item.observation->source; }
                    if (history) snap.history = *history;
                    if (plot_activity && item.band == Band::live)
                    {
                        constexpr std::array notes{
                            "Workers and local devices produce members. A member can be ready before its group is written.",
                            "Data received from workers in this session. Local generation needs no network transfer.",
                            "Members assembled into groups, including resumed work. The group may still be open.",
                            "Groups written to disk. During replotting, check Operations for farming confirmation and retirement of old plots."};
                        auto const& stages = frame.rows[DashboardFrame::stages];
                        for (size_t i = 0; i < notes.size() && i < stages.size(); ++i)
                            if (item.row == &stages[i]) snap.stage_note = notes[i];
                    }
                    if (!item.pool_id.empty())
                    {
                        snap.pool_id = item.pool_id;
                        auto found = std::find_if(frame.job_pools.begin(), frame.job_pools.end(), [&](auto const& pool) { return pool.id == item.pool_id; });
                        if (found != frame.job_pools.end()) snap.pool = *found;
                    }
                }
            }
            if (details_ && selected_details_)
            {
                auto const& opened = *selected_details_;
                std::string const position = std::to_string(opened.row + 1) + " of " + std::to_string(opened.count);
                wrap(opened.text.value, panel_value);
                auto const subject_lines = overlay.size();
                wrap("Captured on open", muted);
                auto const fields = detail_fields(opened);
                if (!fields.empty() && !fields.front().detail.empty()) detail_groups.push_back(overlay.size());
                for (auto const& field : fields)
                {
                    if (field.detail.empty())
                    {
                        detail_groups.push_back(overlay.size());
                        wrap(field.value, heading);
                        continue;
                    }
                    if (fields.size() == 1 || inside < 32 || field.value.size() + 2 >= inside / 2)
                    {
                        wrap(field.value, heading);
                        wrap(field.detail);
                    }
                    else
                    {
                        // Align the first value and its continuation in the same terminal column.
                        unsigned const column = std::min<unsigned>(22, inside / 3);
                        auto const label_width = std::max<unsigned>(column, unsigned(field.value.size()) + 2);
                        std::vector<std::string> value;
                        wrap_lines(field.detail, inside - label_width, 4096, value);
                        for (size_t i = 0; i < value.size(); ++i)
                        {
                            auto label = i ? std::string{} : field.value;
                            label.resize(label_width, ' ');
                            overlay.push_back(label + value[i]); overlay_tones.push_back(plain);
                        }
                    }
                }
                if (fields.empty()) wrap("No additional detail was reported.", muted);
                if (opened.history && inside >= 20)
                {
                    auto const& history = *opened.history;
                    if (history.samples.size() > 1 && history.samples.back().at_ms > history.samples.front().at_ms &&
                        std::any_of(history.samples.begin(), history.samples.end(), [](auto const& sample) { return sample.value.has_value(); }))
                    {
                        DashboardGraph graph(history, inside, height >= 26 ? 4 : 2, history.samples.front().at_ms, history.samples.back().at_ms);
                        detail_groups.push_back(overlay.size());
                        wrap("Recent samples", heading);
                        for (auto& row : graph.rows) { overlay.push_back(std::move(row)); overlay_tones.push_back(filled_graph); }
                        wrap(graph.scale_label(history), muted);
                    }
                }
                auto const room = height > used + 2 ? height - used - 2 : 0;
                if (scroll_ >= subject_lines && overlay.size() >= subject_lines + room)
                {
                    if (opened.title.size() + opened.text.value.size() + 2 <= inside) section(opened.title, opened.text.value);
                    else section(compact(opened.text.value, inside));
                }
                else section(opened.title, position);
            }
            else if (items.empty())
            {
                if (!query.empty()) line("No matching rows. Press / then Enter to clear the filter.");
                else
                {
                    constexpr std::array empty{"", "No resource readings available", "No worker observations available",
                        "No plotting activity recorded", "No destination observations available", "No work observed"};
                    if (view == DashboardFrame::farm)
                        line(farm_readings ? "No farm observations reported for this job." : "No destinations reported. Press o for observations.", muted);
                    else if (actions)
                    {
                        cells({{pad, "No current issues reported.", panel_accent}}, keys_color);
                        if (inside >= 34 && used + 7 < height)
                        {
                            line("");
                            section("What to check");
                            for (auto const& [label, detail] : std::array<std::pair<std::string_view, std::string_view>, 3>{{
                                {"2  Resources", "Check CPU, GPU, storage and network readings."},
                                {"4  Plot activity", "See work in progress and scheduling decisions."},
                                {"5  Farm", "Check destinations and harvester observations."}}})
                            {
                                if (inside >= 67) cells({{pad, label, emphasis}, {pad + 21, detail, muted}});
                                else { cells({{pad, label, emphasis}}); cells({{pad, excerpt(detail, inside), muted}}); }
                            }
                        }
                    }
                    else cells({{pad, worker_view ? "Waiting for worker activity" : empty[view], muted}});
                }
            }
            else
            {
                auto const& current = items[row_];
                bool const spacious = height >= 17 && width >= 56 && !filtering_ && query.empty();
                if (view == DashboardFrame::resources && !frame.resource_history.empty() && query.empty() && !filtering_ &&
                    inside >= 34 && height >= used + 13)
                {
                    auto const* featured = history_for(current.row->value);
                    auto const across = explorer && featured ? 1u : std::max(1u, inside / 25);
                    auto const overview = dashboard_series(frame, featured, across);
                    charts(overview, height >= 32 ? (explorer ? 4 : 3) : 2);
                    if (height >= used + 10) line("");
                }
                size_t card_count = 0;
                if (spacious && current.drive)
                {
                    auto const& d = *current.drive;
                    auto const status = excerpt(d.state_label(), inside / 3);
                    auto const path = compact(d.path, inside - unsigned(status.size()) - 2);
                    cells({{pad, path, emphasis}, {right(status, pad), status, d.needs_attention() ? attention : heading}});
                    std::array<DashboardFrame::Row, 3> values{{
                        {d.inspected ? "On disk" : "Saved progress", groups(d.files, d.members)},
                        {"Missing", groups(d.missing_files, d.missing_members)},
                        {"Planned", groups(d.planned_files, d.planned_members)}}};
                    cards(values, {});
                    if (auto action = d.action(); height >= 22 && !action.empty())
                        cells({{pad, excerpt(action, inside), attention}});
                    line("");
                }
                if (spacious && !explorer && !actions && (plot_activity || view == DashboardFrame::stages) && frame.activity_start && *frame.activity_start)
                {
                    card_count = std::min({size_t(*frame.activity_start), items.size(), size_t(4)});
                    if (card_count)
                    {
                        if (plot_activity) section("In progress");
                        size_t const per_row = inside >= 64 ? 4 : 2;
                        for (size_t i = 0; i < card_count; i += per_row)
                            cards(std::span(frame.rows[DashboardFrame::stages]).subspan(i, std::min(per_row, card_count - i)), i);
                        line("");
                    }
                }
                bool const facts = review || actions || view == DashboardFrame::resources ||
                    view == DashboardFrame::workers || view == DashboardFrame::decisions;
                bool const sidebar = facts && width >= 110 && height >= 14;
                unsigned const left = sidebar ? width * (plot_activity && width >= 132 ? 70 : 63) / 100 : width;
                // Keep the reason for a wait visible even beside the explorer at 80 columns.
                unsigned const reading_col = left >= (actions ? 72u : 56u) ? pad + (left - 2 * pad) * 40 / 100 :
                    pad + (left - 2 * pad) / 2;
                std::vector<std::string> detail_lines;
                size_t detail_value_end = 0;
                auto preview_fields = [&](unsigned columns, size_t limit) {
                    auto const& opened = *selected_details_;
                    if (opened.pool)
                    {
                        auto const& pool = *opened.pool;
                        if (opened.pool_reading)
                        {
                            auto const& reading = *opened.pool_reading;
                            if (reading.last_delivery_age_ms) wrap_lines("Last delivery  " + dashboard_delivery_age(*reading.last_delivery_age_ms), columns, limit, detail_lines);
                            wrap_lines(std::to_string(reading.recent_members) + " members in the recent window", columns, limit, detail_lines);
                        }
                        if (!pool.policy.empty()) wrap_lines("Enrollment  " + pool.policy, columns, limit, detail_lines);
                        wrap_lines("a  Worker setup", columns, limit, detail_lines);
                        if (!pool.endpoint.empty()) wrap_lines("Broker  " + pool.endpoint, columns, limit, detail_lines);
                    }
                    else if (!opened.text.detail.empty()) wrap_lines(opened.text.detail, columns, limit, detail_lines);
                    else wrap_lines("No additional detail reported.", columns, limit, detail_lines);
                    if (!opened.stage_note.empty() && detail_lines.size() + 1 < limit)
                    {
                        detail_lines.emplace_back();
                        wrap_lines(opened.stage_note, columns, limit, detail_lines);
                    }
                };
                if (sidebar)
                {
                    unsigned const columns = width - left - pad - 3;
                    wrap_lines(selected_details_->text.value, columns, height, detail_lines);
                    detail_value_end = detail_lines.size();
                    detail_lines.emplace_back();
                    preview_fields(columns, height);
                }
                unsigned const top = used;
                auto table_line = [&](std::initializer_list<Cell> body, bool focused = false) {
                    std::vector<Cell> columns(body);
                    if (sidebar)
                    {
                        unsigned const y = used - top;
                        columns.push_back({left, color ? "" : "|", rule});
                        if (y == 0)
                        {
                            columns.push_back({left + 3, selected_details_->title, panel_accent});
                            if (left + 24 + selected_details_->title.size() < width)
                                columns.push_back({width - pad - 13, "Enter Details", keys_color});
                        }
                        else if (y - 1 < detail_lines.size()) columns.push_back({left + 3, detail_lines[y - 1],
                            y - 1 < detail_value_end ? panel_value : keys_color});
                    }
                    paint_cells(columns, plain, focused ? left : 0, sidebar ? left + 1 : 0);
                };
                bool const stacked_pools = left < 50;
                auto pool_line = [&](Item const* item, bool focused) {
                    auto const tone = !item ? heading : focused ? selected : plain;
                    auto const count_col = pad + (left - 2 * pad) * (stacked_pools ? 63 : 43) / 100;
                    auto const label = item ? (focused ? "> " : "  ") +
                        compact(item->row->value, count_col > pad + 3 ? count_col - pad - 3 : 1) : "Pool";
                    auto const members = !item ? "Members" : item->delivery ? std::to_string(item->delivery->members) : "-";
                    if (stacked_pools) { table_line({{pad, label, tone}, {count_col, members, tone}}, focused); return; }
                    auto const pace_col = pad + (left - 2 * pad) * 62 / 100;
                    auto const pace = !item ? "Recent pace" : !item->delivery ? "Unavailable" :
                        !item->delivery->members ? "Awaiting first" : !item->delivery->recent_members ? "None recently" :
                        dashboard_pool_pace(*item->delivery, frame.pool_generation->window_ms);
                    if (left < 87)
                        table_line({{pad, label, tone}, {count_col, members, tone}, {pace_col, pace, tone}}, focused);
                    else
                    {
                        auto const last = !item ? "Last delivery" : item->delivery && item->delivery->last_delivery_age_ms ?
                            dashboard_delivery_age(*item->delivery->last_delivery_age_ms) : "-";
                        table_line({{pad, label, tone}, {count_col, members, tone}, {pace_col, pace, tone},
                            {left - pad - 13, last, tone}}, focused);
                    }
                };
                bool const show_share = view == DashboardFrame::farm && width >= 124 &&
                    std::any_of(frame.ledger.begin(), frame.ledger.end(), [](auto const& d) {
                        return d.files && d.planned_files.value_or(0);
                    });
                auto drive_line = [&](DashboardFrame::Ledger const* d, bool focused) {
                    bool const wide = width >= 104;
                    unsigned const cols = show_share ? width - 19 : width;
                    unsigned const state_col = wide ? cols / 3 : cols * 4 / 10;
                    auto const tone = !d ? heading : focused ? selected : plain;
                    auto const path = d ? (focused ? "> " : "  ") + compact(d->path, state_col - pad - 3) : "Destination";
                    auto const state = d ? d->state_label() : "State";
                    auto const mark = d ? d->mark() : std::string_view{};
                    auto const status_tone = !d || focused ? tone : mark == "!" ? attention :
                        mark == ">" || mark == "+" ? heading : muted;
                    auto const files = d ? number(d->files) : "Groups";
                    auto const missing = d ? number(d->missing_files) : "Missing";
                    auto const missing_tone = d && d->missing_files.value_or(0) && !focused ? attention : tone;
                    auto const basis = d ? d->basis() : "Basis";
                    if (!wide)
                    {
                        table_line({{pad, path, tone}, {state_col, state, status_tone}, {width * 7 / 10, files, tone},
                            {width * 8 / 10, missing, missing_tone}, {width * 9 / 10, basis, tone}}, focused);
                        return;
                    }
                    // This compares file counts, not confirmed replacements or bytes of used space.
                    std::string bar, rest, percent;
                    if (show_share && d && d->files && d->planned_files.value_or(0))
                    {
                        auto const ratio = static_cast<long double>(*d->files) / *d->planned_files;
                        unsigned const done = unsigned(std::min(ratio, 1.L) * 10);
                        bar.assign(done, color ? '5' : '#');
                        rest.assign(10 - done, color ? '2' : '-');
                        percent = ratio > 1 ? ">100%" : ratio > 0 && ratio < 0.01L ? "<1%" :
                            std::to_string(unsigned(ratio * 100)) + "%";
                    }
                    else if (show_share) bar = d ? "-" : "Groups vs plan";
                    auto const gauge = !percent.empty();
                    table_line({{pad, path, tone}, {state_col, state, status_tone}, {cols * 53 / 100, files, tone},
                        {cols * 63 / 100, d ? number(d->members) : "Members", tone}, {cols * 74 / 100, missing, missing_tone},
                        {cols * 84 / 100, d ? number(d->planned_files) : "Planned", tone}, {cols * 94 / 100, basis, tone},
                        {cols, bar, gauge ? filled_graph : tone, gauge && color},
                        {cols + unsigned(bar.size()), rest, rule, color},
                        {width - pad - unsigned(percent.size()), percent, tone}}, focused);
                };
                // Shorten common parts of log paths for the table. Details and search keep the full source.
                std::string_view common_dir, common_leaf;
                if (farm_readings && frame.farm_observations.size() > 1)
                {
                    common_dir = frame.farm_observations.front().source;
                    for (auto const& source : frame.farm_observations)
                    {
                        auto const end = std::mismatch(common_dir.begin(), common_dir.end(), source.source.begin(), source.source.end()).first;
                        common_dir = common_dir.substr(0, size_t(end - common_dir.begin()));
                    }
                    common_dir = common_dir.substr(0, common_dir.find_last_of("/\\") + 1);
                    std::string_view first = frame.farm_observations.front().source;
                    if (auto const pos = first.find_last_of("/\\"); pos != first.npos)
                    {
                        auto const leaf = first.substr(pos);
                        if (std::all_of(frame.farm_observations.begin(), frame.farm_observations.end(), [&](auto const& s) {
                            return s.source.size() > common_dir.size() + leaf.size() && s.source.ends_with(leaf);
                        })) common_leaf = leaf;
                    }
                }
                bool const stacked_lookups = inside < 57;
                unsigned const status_col = inside >= 32 ? width - pad - 15 : width / 2;
                unsigned const age_width = inside >= 102 ? 13 : 0, count_width = inside >= 75 ? 9 : 0;
                unsigned const first_reading = stacked_lookups ? status_col : status_col - age_width - 6 - 10 - 11 - count_width;
                auto lookup_line = [&](DashboardFrame::FarmObservation const* source, bool focused) {
                    auto const tone = !source ? heading : focused ? selected : plain;
                    auto const status = source ? dashboard_farm_status(source->window) : std::string_view{"Status"};
                    auto const status_tone = !source || focused ? tone : source->priority() != DashboardFrame::FarmObservation::normal ? attention :
                        source->window.completions || source->window.filtered_plots || source->window.forecast_plots ? emphasis : muted;
                    auto const path = source ? std::string_view(source->source).substr(common_dir.size(),
                        source->source.size() - common_dir.size() - common_leaf.size()) : std::string_view{"Harvester log"};
                    auto const label = source ? std::string(focused ? "> " : "  ") +
                        compact(path, first_reading > pad + 3 ? first_reading - pad - 3 : 1) : std::string(path);
                    std::vector<Cell> readings{{pad, label, tone}};
                    std::string age, late, deadline, p95, count;
                    if (!stacked_lookups)
                    {
                        if (count_width)
                        {
                            count = !source ? "Lookups" : dashboard_farm_count_known(source->window) ?
                                std::to_string(source->window.completions) : "-";
                            readings.push_back({first_reading, count, tone});
                        }
                        p95 = !source ? "95% within" : source->window.completions ? dashboard_farm_time(source->window.p95_ns) : "-";
                        deadline = !source ? "Deadline" : source->deadline_ns ? dashboard_farm_time(*source->deadline_ns) : "-";
                        late = source ? dashboard_farm_late(source->window) : "Late";
                        auto const timing_col = first_reading + count_width;
                        readings.push_back({timing_col, p95, tone});
                        readings.push_back({timing_col + 11, deadline, tone});
                        readings.push_back({timing_col + 21, late, source && !focused && source->window.missed_deadline ? attention : tone});
                        if (age_width)
                        {
                            age = !source ? "Last lookup" : source->window.completions ?
                                dashboard_number(source->window.age_ms / 1000., source->window.age_ms % 1000 ? 1 : 0) + " s ago" : "-";
                            readings.push_back({status_col - age_width, age, tone});
                        }
                    }
                    readings.push_back({status_col, status, status_tone});
                    paint_cells(readings, plain, focused ? width : 0);
                };
                auto table_head = [&](Band band) {
                    if (band == Band::pools && pool_performance) { pool_line(nullptr, false); return; }
                    if (band == Band::drives && width >= 70) { drive_line(nullptr, false); return; }
                    if (band == Band::farm_lookups) { lookup_line(nullptr, false); return; }
                    std::string_view label = name(tab_), reading = "Observation";
                    if (broker_view) { label = view == DashboardFrame::workers ? "Worker" : "Task"; reading = "Status"; }
                    else if (actions) { label = band == Band::waiting ? "Waiting" : "Check"; reading = "Reason and next step"; }
                    else if (view == DashboardFrame::resources)
                    {
                        label = band == Band::processor ? "CPU and memory" : band == Band::graphics ? "Graphics" :
                            band == Band::storage ? "Storage" : band == Band::network ? "Network" :
                            band == Band::power ? "Power and energy" : "Plotting";
                        reading = band == Band::graphics ? "Device-wide readings" : band == Band::network ? "All interface traffic" :
                            band == Band::power ? "Device-wide estimates" : "Reading or limit";
                    }
                    else if (band == Band::pools) { label = "Pools"; reading = "Enrollment and capacity"; }
                    else if (band == Band::capacity) { label = "Availability"; reading = "Capacity across pools"; }
                    else if (band == Band::workers) { label = "Remote workers"; reading = "Availability and work"; }
                    else if (band == Band::local) { label = "This machine"; reading = "Local work"; }
                    else if (band == Band::waiting) { label = view == DashboardFrame::workers ? "Needs attention" : "Waiting"; reading = "Reason and next step"; }
                    else if (band == Band::active) { label = "Active work"; reading = "Construction and timing"; }
                    else if (band == Band::choices) { label = "Scheduling history"; reading = "Reason"; }
                    else if (band == Band::live) { label = "In progress"; reading = "Current work"; }
                    else if (band == Band::drives) { label = "Destinations"; reading = "State"; }
                    else if (band == Band::farm_lookup_notes) { label = "Other harvester logs"; reading = "Recorded observation"; }
                    else if (band == Band::farm_io) { label = "Plotting I/O"; reading = "Current limits"; }
                    else if (band == Band::farm_reader) { label = "Farm readers"; reading = "Readiness or calibration"; }
                    else if (band == Band::farm_plan) { label = "Plan and limits"; reading = "Estimate or setting"; }
                    else if (band == Band::farm_status) { label = "Job status"; reading = "Reported state"; }
                    else if (band == Band::farm_service) { label = "Farm notes"; reading = "Reported observation"; }
                    else if (band == Band::activity) { label = "Recent activity"; reading = "Newest first"; }
                    else if (plot_activity) { label = "Job notes"; reading = "Reason or next action"; }
                    table_line({{pad, label, heading}, {reading_col, reading, heading}});
                };
                struct ListLine { size_t item; bool header, extra = false; };
                std::vector<ListLine> entries;
                size_t selected_line = 0;
                for (size_t i = card_count; i < items.size(); ++i)
                {
                    if (view != DashboardFrame::overview && (i == card_count || items[i - 1].band != items[i].band))
                        entries.push_back({i, true});
                    if (row_ == i) selected_line = entries.size();
                    entries.push_back({i, false});
                    if (auto source = items[i].observation; source && (stacked_lookups || source_counts.at(source->source) > 1))
                        entries.push_back({i, false, true});
                    if (pool_performance && stacked_pools && items[i].band == Band::pools) entries.push_back({i, false, true});
                }
                bool const preview = !sidebar && (facts || (farm_readings && !current.observation)) &&
                    height >= 17 && width >= 33 && used + 5 < height;
                unsigned const footer_rows = preview ? 5 : 1;
                unsigned const room = height > used + footer_rows ? height - used - footer_rows : 0;
                auto const selected_end = selected_line + ((view == DashboardFrame::farm || pool_performance) && room >= 3 &&
                    selected_line + 1 < entries.size() && entries[selected_line + 1].extra ? 1 : 0);
                size_t first = room && selected_end >= room ? selected_end - room + 1 : 0;
                if (view != DashboardFrame::overview && room >= 3 && first && !entries[first].header)
                {
                    // Keep the current section labeled when the list scrolls past its header.
                    ++first;
                    if (entries[first].extra) ++first;
                    if (!entries[first].header) table_head(items[entries[first].item].band);
                }
                for (size_t n = first; n < entries.size() && used - top < room; ++n)
                {
                    auto const [i, header, extra] = entries[n];
                    if (header) { table_head(items[i].band); continue; }
                    auto const& item = *items[i].row;
                    auto const* d = items[i].drive;
                    bool const focused = row_ == i;
                    auto const prefix = focused ? "> " : "  ";
                    Tone const tone = focused ? selected : plain;
                    if (pool_performance && items[i].band == Band::pools)
                    {
                        if (!extra) pool_line(&items[i], focused);
                        else table_line({{pad + 2, items[i].delivery ?
                            dashboard_pool_pace(*items[i].delivery, frame.pool_generation->window_ms) : "Pace unavailable", focused ? selected : muted}}, focused);
                    }
                    else if (auto const* source = items[i].observation)
                    {
                        if (!extra) lookup_line(source, focused);
                        else if (stacked_lookups)
                        {
                            auto const timing = source->window.completions ? dashboard_farm_time(source->window.p95_ns) : "-";
                            auto const deadline = source->deadline_ns ? dashboard_farm_time(*source->deadline_ns) : "-";
                            auto const summary = (inside >= 40 ? "95% within " : "P95 ") + timing +
                                "   Deadline " + deadline + "   Late " + dashboard_farm_late(source->window);
                            table_line({{pad + 2, summary, focused ? selected : muted}}, focused);
                        }
                        else table_line({{pad + 2, source->scope, focused ? selected : muted}}, focused);
                    }
                    else if (d && width >= 70) drive_line(d, focused);
                    else if (view == DashboardFrame::overview && fill_controls())
                        table_line({{pad, prefix + item.value, tone}}, focused);
                    else if (item.detail.empty() && !d)
                        table_line({{pad, prefix + compact(item.value, left - pad - std::min(2u, left - pad)), tone}}, focused);
                    else
                    {
                        auto const label_width = reading_col > pad + 3 ? reading_col - pad - 3 : 1;
                        auto const label = d ? compact(d->path, label_width) : items[i].band == Band::waiting ?
                            excerpt(item.value, label_width) : compact(item.value, label_width);
                        auto const limit = left - reading_col - pad;
                        auto const reading = d ? excerpt(d->state_label(), limit) :
                            view == DashboardFrame::resources || view == DashboardFrame::workers ?
                                compact_reading(item.detail, limit) : excerpt(item.detail, limit);
                        auto const marked = (d && d->needs_attention()) || items[i].band == Band::waiting;
                        table_line({{pad, prefix + label, tone}, {reading_col, reading, focused ? selected : marked ? attention : muted}}, focused);
                    }
                }
                if (farm_readings && current.observation && used + 4 < height)
                {
                    line("");
                    section("Selected source", "Enter  Details");
                    cells({{pad, compact(current.observation->source, inside), emphasis}});
                    if (!current.observation->scope.empty()) cells({{pad, excerpt(current.observation->scope, inside), muted}});
                    if (used + 2 < height)
                        cells({{pad, "Late = over deadline.   - = unavailable.", muted}});
                }
                while (sidebar && used + 1 < height && used - top < detail_lines.size() + 1) table_line({});
                if (preview && used + 3 < height)
                {
                    line("");
                    section(selected_details_->title, "Enter  Full record");
                    preview_fields(inside, std::min(3u, height - used - 1));
                    for (auto const& s : detail_lines) cells({{pad, s, muted}});
                }
                if (card_count && card_count == items.size() && used + 2 < height)
                    cells({{pad, worker_view ? "Waiting for worker activity" : "No recent activity", muted}});
            }
        }
        if (help_ || details_)
        {
            auto room = height > used + 1 ? height - used - 1 : 0;
            if (details_) detail_page_ = std::max<size_t>(1, room);
            scroll_ = std::min(scroll_, overlay.size() > room ? overlay.size() - room : 0);
            bool const space_groups = height > 24 && overlay.size() + detail_groups.size() <= room;
            auto next_group = detail_groups.begin();
            for (size_t i = scroll_; i < overlay.size() && used + 1 < height; ++i)
            {
                if (space_groups && next_group != detail_groups.end() && *next_group == i)
                {
                    line("");
                    ++next_group;
                }
                auto const tone = overlay_tones[i];
                if (tone == heading && overlay[i].size() + 8 < inside) section(overlay[i]);
                else cells({{pad, overlay[i], tone, tone == filled_graph}}, tone == panel_value || tone == filled_graph ? keys_color : plain);
            }
            if (input_ && help_ && adding_ && choosing_policy_)
                footer(terminal_width >= 45 ? "o Open  a Approve  c Code  i Invite  Esc Back" : "o Open  a Approve  c Code  i Invite");
            else if (input_ && help_ && adding_ && !displayed_pairing_.empty())
                footer(review_pairing_.empty() ? (terminal_width >= 46 ? "Enter Review  d Decline  Up/Down Select  Esc Back" : "Enter Review  d Decline  Esc Back") :
                     declining_ ? "y Decline  Esc Back" : !needs_code_ ? "y Approve  Esc Back" : "Enter Submit  Ctrl-U Clear  Ctrl-G Back");
            else if (input_ && help_ && adding_ && chosen_pool_)
            {
                std::string keys;
                if (can_change_pool_ && (chosen_pool_->selectable() || chosen_pool_->plotting_source))
                    keys = chosen_pool_->plotting_source ? "s Stop using  " : "s Use pool  ";
                navigation_footer({keys + "b Pools  m Command  Enter Back", keys + "b Pools  Esc Back", "Esc Back"});
            }
            else if (input_ && help_ && adding_ && !attached && pool_browser_available_)
                navigation_footer({!displayed_policy_ ? "b Pools  m Command  Up/Down Scroll  Esc Back" :
                    "b Pools  p Policy  m Command  Up/Down Scroll  Esc Back", "b Pools  Esc Back", "Esc Back"});
            else if (details_ && input_ && room && overlay.size() > room)
            {
                auto range = "Lines " + std::to_string(scroll_ + 1) + "-" + std::to_string(scroll_ + room) + " of " + std::to_string(overlay.size());
                auto const wide = range + "  Up/Down Scroll  PgUp/PgDn Page  Enter/Esc Back";
                auto const compact = range + "  PgUp/PgDn  Esc Back";
                if (wide.size() + pad < terminal_width) footer(wide);
                else if (compact.size() + pad < terminal_width) footer(compact);
                else if (range.size() + 11 + pad < terminal_width) footer(range + "  Esc Back");
                else footer("Esc Back");
            }
            else if (input_ && details_) navigation_footer({"Enter or Esc  Back to list", "Esc Back"});
            else if (input_) navigation_footer({"Up/Down Scroll  Enter Back  Esc Back", "Enter Back", "Esc Back"});
        }
        else if (filtering_)
            footer(width >= 35 ? "Enter Apply  Esc Cancel  Ctrl-U Clear" : "Enter Apply  Esc Cancel");
        else if (input_ && broker_view && broker_routes_ > 1)
            navigation_footer({broker_setup_ ? "[ ] Switch broker  Tab Views  Enter Details  a Add worker  t Appearance  ? Help" :
                "[ ] Switch broker  Tab Views  Enter Details  t Appearance  ? Help",
                broker_setup_ ? "[ ] Broker  Tab Views  a Add worker" : "[ ] Switch broker  Tab Views", "[ ] Broker"});
        else if (input_ && broker_view)
            navigation_footer({broker_setup_ ? "1 Overview  2 Workers  3 Tasks  Enter Details  a Add worker  / Filter  t Appearance  ? Help" :
                "1 Overview  2 Workers  3 Tasks  Enter Details  / Filter  t Appearance  ? Help",
                broker_setup_ ? "Tab Views  Enter Details  a Add worker" : "Tab Views  Enter Details  ? Help",
                broker_setup_ ? "Tab Views  a Add worker" : "Tab Views  ? Help", "? Help"});
        else if (input_ && worker_view)
            navigation_footer({"1 Operations  2 Activity  Enter Details  / Filter  t Appearance  ? Help", "Tab Views  Enter Details  t Appearance  ? Help", "t Appearance  ? Help", "? Help"});
        else if (input_ && pool_browser_available_ && !attached && (fill_home || view == DashboardFrame::workers))
            navigation_footer({"1-6 Views  Enter Details  b Find pools  a Worker setup  / Filter  t Appearance  ? Help",
                "Tab Views  Enter Details  b Find pools  a Worker setup  ? Help", "Enter Details  b Pools  a Worker setup  ? Help",
                "Enter Details  ? Help", "? Help"});
        else if (input_ && fill_home)
            navigation_footer({"1-6 Views  Enter Run details  / Filter  a Worker setup  t Appearance  ? Help",
                "Tab Views  Enter Details  a Worker setup  t Appearance  ? Help", "Enter Details  ? Help", "? Help"});
        else if (input_ && view == DashboardFrame::farm)
            navigation_footer({"d Destinations   o Observations   Up/Down Select   Enter Details   / Filter   ? Help",
                "d Destinations  o Observations  Enter Details  / Filter", "d Drives  o Observations  Enter Details", "Enter Details  / Filter", "? Help"});
        else if (input_)
            navigation_footer({"1-6 Views  Arrows Browse  Enter Details  / Filter  a Worker setup  t Appearance  ? Help",
                "Tab Views  Enter Details  a Worker setup  t Appearance  ? Help", "Tab Views  Enter Details  / Filter",
                "Enter Details  / Filter", "? Help"});
        present(std::move(lines));
    }
};
} // namespace group_grow
