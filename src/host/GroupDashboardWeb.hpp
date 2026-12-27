// A local view of the same read-only frames as "status --tui". No server,
// JavaScript, external assets or job-control endpoints.
#pragma once
#include "host/GroupDashboard.hpp"
#include "host/GroupFile.hpp"
#include "host/GroupNativeIdentity.hpp"
#include "host/Random.hpp"
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <vector>

namespace group_grow
{
class DashboardWeb
{
    using Frame = DashboardFrame;
    std::filesystem::path directory_, page_, pending_;
    file_io::Stat root_{}, written_{};
    bool published_ = false;

    static std::string text(std::string_view value)
    {
        std::string escaped;
        for (unsigned char c : value)
        {
            if (c == '&') escaped += "&amp;";
            else if (c == '<') escaped += "&lt;";
            else if (c == '>') escaped += "&gt;";
            else if (c == '"') escaped += "&quot;";
            else escaped += c < 32 || c == 127 ? ' ' : char(c);
        }
        return escaped;
    }
    // A returning drive can occupy an offline member's old path. Give
    // the mounted drive the path fragment even when warnings move first.
    static std::vector<std::string> drive_ids(Frame const& frame)
    {
        std::vector<std::string> ids(frame.ledger.size());
        std::map<std::string_view, size_t> seen;
        for (bool offline : {false, true}) for (size_t i = 0; i < frame.ledger.size(); ++i)
        {
            auto const& drive = frame.ledger[i];
            if ((drive.state == "unavailable" || drive.state == "offline") != offline) continue;
            auto const& path = drive.path;
            ids[i] = "drive-" + file_io::identity_hex({reinterpret_cast<uint8_t const*>(path.data()), path.size()});
            if (auto count = ++seen[path]; count > 1) ids[i] += "-" + std::to_string(count);
        }
        return ids;
    }
    static bool same(std::filesystem::path const& path, file_io::Stat const& saved)
    {
        file_io::Stat now{};
        return !file_io::inspect_link(path, &now, file_io::FileUse::ordinary) &&
            now.st_dev == saved.st_dev && now.st_ino == saved.st_ino &&
#ifdef _WIN32
            now.st_ino_high == saved.st_ino_high &&
#endif
            now.st_mode == saved.st_mode;
    }
    static void resources(std::ostream& out, Frame const& frame)
    {
        uint64_t first = UINT64_MAX, last = 0;
        for (auto const& series : frame.resource_history) if (!series.samples.empty())
        {
            first = std::min(first, series.samples.front().at_ms);
            last = std::max(last, series.samples.back().at_ms);
        }
        if (first > last) return;
        out << "<section id=\"trends\"><h2>Resource history</h2><small>";
        if (first == last) out << "First reading";
        else out << dashboard_number(double(last - first) / 1000, 1) << " seconds · Gaps indicate missing readings";
        out << "</small><div class=\"grid\">";
        for (auto const& series : frame.resource_history)
        {
            if (series.samples.empty()) continue;
            out << "<figure><figcaption>" << text(series.target) << "<strong>"
                << text(dashboard_latest(series)) << "</strong></figcaption>";
            // Use the same sampling, gap and scale rules as the terminal.
            DashboardGraph graph(series, 80, 4, first, last);
            if (std::any_of(series.samples.begin(), series.samples.end(), [](auto const& p) { return p.value.has_value(); }))
            {
                out << "<svg aria-hidden=\"true\" viewBox=\"0 0 80 33\"><path d=\"";
                for (size_t x = 0; x < graph.rows.back().size(); ++x)
                {
                    if (graph.rows.back()[x] == ' ') continue;
                    unsigned height = 0;
                    for (auto const& row : graph.rows) if (row[x] >= '1' && row[x] <= '8') height += row[x] - '0';
                    out << 'M' << x << " 33v-" << height + 1;
                }
                out << "\"/></svg><small>" << text(graph.scale_label(series)) << "</small>";
            }
            out << "</figure>";
        }
        out << "</div></section>";
    }
    static void lookups(std::ostream& out, Frame const& frame)
    {
        if (frame.farm_observations.empty() && !frame.omitted_farm_observations) return;
        out << "<section id=\"lookups\"><h2>Harvester lookups</h2>";
        if (auto const count = frame.omitted_farm_observations)
            out << "<p class=\"warning\">" << count << (count == 1 ? " source" : " sources") << " outside the lookup table.</p>";
        if (frame.farm_observations.empty()) { out << "</section>"; return; }
        out << "<p>"
            << text(dashboard_farm_summary(frame.farm_observations)) << "</p>"
            << "<small>Last 30 seconds · p95 is the time 95% of lookups finished within. A dash means unknown.</small>"
            << "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Harvester lookups\">"
               "<table><thead><tr><th>Source</th><th>Status</th><th>Completed</th>"
               "<th>p95</th><th>Longest</th><th>Late</th></tr></thead><tbody>";
        for (auto priority : Frame::FarmObservation::priorities) for (auto const& source : frame.farm_observations)
        {
            auto const& w = source.window;
            if (source.priority() != priority) continue;
            out << (priority == Frame::FarmObservation::normal ? "<tr>" : "<tr class=\"warning\">") << "<th scope=\"row\">" << text(source.source)
                << "<small>" << text(source.scope) << "</small></th><td>" << text(dashboard_farm_status(w));
            if (w.filtered_plots) out << "<small>" << dashboard_plot_count(w.filtered_plots) << " passed the filter</small>";
            if (w.forecast_plots) out << "<small>" << text(dashboard_filter_forecast(w)) << "</small>";
            out << "</td><td>" << (dashboard_farm_count_known(w) ? std::to_string(w.completions) : "-")
                << "</td><td>" << (w.completions ? text(dashboard_farm_time(w.p95_ns)) : "-")
                << "</td><td>" << (w.completions ? text(dashboard_farm_time(w.max_ns)) : "-")
                << "</td><td>" << text(dashboard_farm_late(w)) << "</td></tr>";
        }
        out << "</tbody></table></div></section>";
    }
  public:
    static constexpr auto refresh_interval = std::chrono::seconds(4);

    static std::string render(Frame const& frame)
    {
        std::ostringstream out;
        out << R"(<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta http-equiv="refresh" content="5"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>xchplot2 · Farm status</title><style>
:root{color-scheme:dark;background:#101922;color:#dce6ec;font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
body{margin:auto;max-width:72rem;padding:2rem 5%;overflow-wrap:anywhere}
header,section,article{background:#182634;border:1px solid #304555;border-radius:.8rem;padding:1rem 1.25rem;margin:0 0 1rem}
header{border-top:3px solid #5ed9bf}h1,h2,p,dl{margin:0}h1{font-size:1.6rem}h2{font-size:1.1rem;color:#75dec8}
small,dd{color:#b3c8d6}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(15rem,100%),1fr));gap:1rem}
nav{display:flex;flex-wrap:wrap;gap:.4rem 1rem;margin-bottom:1rem}a{color:#83e4d1;text-underline-offset:.2rem}
nav.drives{gap:.35rem;margin-top:.75rem}.drives a{background:#101922;border-radius:.35rem;padding:.5rem;font-variant-numeric:tabular-nums}
tr:target{outline:2px solid #5ed9bf;outline-offset:-2px}
section:target{border-color:#5ed9bf}figure{margin:1rem 0 0}svg{width:100%;height:auto;display:block;background:#101922;stroke:#5ed9bf}
.scroll{overflow:auto}table small{display:block}th[scope=row]{min-width:9rem}td:nth-child(2){min-width:7rem}
th:not(:first-child),td:not(:nth-child(2)){white-space:nowrap}
strong{font-size:1.3rem;display:block}dt{font-weight:600;margin-top:.7rem}dd{margin:0}
table{border-collapse:collapse;width:100%;text-align:left}th,td{padding:.5rem;border-bottom:1px solid #304555}
th{font-weight:500}.warning{color:#ffd18a}progress{width:100%;accent-color:#5ed9bf}
</style><body><header><small>xchplot2 &nbsp; / &nbsp; Read-only · Refreshes every 5 seconds)";
        if (auto updated = local_display_time(std::time(nullptr)); !updated.empty())
            out << " · Page updated " << updated;
        out << "</small><p class=\"warning\">Testing only. This plot format will not be valid on Chia mainnet.</p>"
            << "<h1>" << text(frame.state.empty() ? frame.summary : frame.state) << "</h1>";
        if (!frame.state.empty()) out << "<p>" << text(frame.summary) << "</p>";
        out << "<small>" << text(frame.title) << "</small>";
        if (auto const& progress = frame.progress ? frame.progress : frame.member_limit_progress; progress && progress->second)
            out << "<p>" << progress->first << " of " << progress->second
                << (!frame.progress ? " member limit" : frame.panels[1].heading == Frame::replot_heading ? " members on disk" : " members complete") << "</p>"
                << "<progress aria-label=\"Members\" value=\"" << progress->first << "\" max=\""
                << progress->second << "\"></progress>";
        out << "</header><main><div class=\"grid\">";
        for (auto const& metric : frame.metrics)
            if (!metric.value.empty()) out << "<article><small>" << text(metric.value) << "</small><strong>"
                << text(metric.detail) << "</strong></article>";
        out << "</div>";
        out << "<nav aria-label=\"Job sections\">";
        auto has = [&](Frame::View tab) {
            return !frame.rows[tab].empty() || frame.omitted[tab] || (tab == Frame::overview && !frame.latest_output.empty());
        };
        auto const actions = dashboard_actions(frame);
        if (!actions.empty()) out << "<a class=\"warning\" href=\"#actions\">Actions (" << actions.size() << ")</a>";
        if (has(Frame::overview)) out << "<a href=\"#operations\">Operations</a>";
        if (!frame.ledger.empty()) out << "<a href=\"#drives\">Drives</a>";
        if (!frame.farm_observations.empty() || frame.omitted_farm_observations) out << "<a href=\"#lookups\">Lookups</a>";
        if (has(Frame::workers)) out << "<a href=\"#workers\">Workers</a>";
        if (has(Frame::stages)) out << "<a href=\"#activity\">Plot activity</a>";
        if (has(Frame::decisions)) out << "<a href=\"#scheduling\">Scheduling</a>";
        if (!frame.resource_history.empty()) out << "<a href=\"#trends\">Trends</a>";
        if (has(Frame::resources)) out << "<a href=\"#resources\">Resources</a>";
        if (has(Frame::farm)) out << "<a href=\"#farm\">Farm details</a>";
        out << "</nav>";
        auto rows = [&](Frame::View tab, char const* id, char const* heading)
        {
            if (!has(tab)) return;
            out << "<section id=\"" << id << "\"><h2>" << heading << "</h2><dl>";
            for (auto const& row : frame.rows[tab])
                out << "<dt>" << text(row.value) << "</dt><dd>" << text(row.detail) << "</dd>";
            if (tab == Frame::overview && !frame.latest_output.empty())
                out << "<dt>Latest output</dt><dd>" << text(frame.latest_output) << "</dd>";
            out << "</dl>";
            if (frame.omitted[tab]) out << "<small>" << frame.omitted[tab] << " more rows in the job</small>";
            out << "</section>";
        };
        if (!actions.empty())
        {
            out << "<section id=\"actions\"><h2 class=\"warning\">Checks and waits</h2><dl>";
            for (auto const& action : actions)
                out << "<dt>" << text(action.value) << "</dt><dd>" << text(action.detail) << "</dd>";
            out << "</dl></section>";
        }
        for (auto const& panel : frame.panels) if (!panel.heading.empty())
        {
            out << "<section><h2>" << text(panel.heading) << "</h2><dl class=\"grid\">";
            for (auto const& row : panel.rows)
                if (!row.value.empty()) out << "<div><dt>" << text(row.value) << "</dt><dd>" << text(row.detail) << "</dd></div>";
            out << "</dl></section>";
        }
        rows(Frame::overview, "operations", "Operations");
        resources(out, frame);
        lookups(out, frame);
        if (!frame.ledger.empty())
        {
            auto const ids = drive_ids(frame);
            out << "<section id=\"drives\"><h2>Drives</h2>";
            if (frame.ledger.size() > 1)
            {
                out << "<small>" << text(Frame::Ledger::legend) << "</small><nav class=\"drives\" aria-label=\"Drive map\">";
                size_t index = 0;
                for (auto const& drive : frame.ledger)
                {
                    ++index;
                    out << "<a href=\"#" << ids[index - 1] << "\" aria-label=\"Drive " << index << ", "
                        << text(drive.path) << ", " << text(drive.state_label()) << "\""
                        << (drive.needs_attention() ? " class=\"warning\"" : "") << ">" << text(drive.mark()) << " " << index << "</a>";
                }
                out << "</nav>";
            }
            out << "<small>Basis shows the source of the counts. A dash means unknown.</small>"
                   "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"Drive counts\">"
                   "<table><thead><tr><th>Destination</th><th>Status</th>"
                   "<th>Basis</th><th>Groups</th><th>Members</th></tr></thead><tbody>";
            auto counts = [&](auto present, auto missing, auto planned) {
                out << "<td>" << (present ? std::to_string(*present) : "—");
                if (missing.value_or(0)) out << "<small class=\"warning\">" << *missing << " missing</small>";
                if (planned) out << "<small>" << *planned << " planned</small>";
                out << "</td>";
            };
            size_t index = 0;
            for (auto const& drive : frame.ledger)
            {
                ++index;
                out << "<tr id=\"" << ids[index - 1] << "\" tabindex=\"-1\"" << (drive.needs_attention() ? " class=\"warning\"" : "")
                    << "><th scope=\"row\">" << index << " · " << text(drive.path) << "</th><td>" << text(drive.state_label())
                    << "</td><td>" << drive.basis() << "</td>";
                counts(drive.files, drive.missing_files, drive.planned_files);
                counts(drive.members, drive.missing_members, drive.planned_members);
                out << "</tr>";
            }
            out << "</tbody></table></div>";
            if (frame.omitted_destinations) out << "<small>" << frame.omitted_destinations << " more destinations. Run status --inspect for details.</small>";
            out << "</section>";
        }
        rows(Frame::workers, "workers", "Workers");
        rows(Frame::stages, "activity", "Plot activity");
        rows(Frame::decisions, "scheduling", "Scheduling");
        rows(Frame::resources, "resources", "Resources");
        rows(Frame::farm, "farm", "Farm details");
        out << "</main></body></html>\n";
        return out.str();
    }

    explicit DashboardWeb(std::filesystem::path const& parent = {})
    {
        std::array<uint8_t, 12> bytes{};
        pos2gpu::read_random_bytes(bytes.data(), bytes.size());
        auto const name = "xchplot2-status-" + file_io::identity_hex(bytes);
        file_io::Stat location{};
        if (!parent.empty() && (file_io::inspect_link(parent, &location, file_io::FileUse::ordinary) ||
            !file_io::is_directory(location.st_mode)))
            throw std::runtime_error("Choose an existing private directory for --web-dir. Check the mount and permissions.");
        directory_ = std::filesystem::absolute(parent.empty() ? std::filesystem::temp_directory_path() : parent) / name;
        page_ = directory_ / "index.html"; pending_ = directory_ / "index.tmp";
        if (file_io::make_directory(directory_) || file_io::inspect_link(directory_, &root_, file_io::FileUse::ordinary)
            || !file_io::is_directory(root_.st_mode))
            throw std::runtime_error("Cannot create a private temporary folder for --web. Use status --tui instead.");
    }
    DashboardWeb(DashboardWeb const&) = delete;
    ~DashboardWeb()
    {
        try
        {
            if (!same(directory_, root_)) return;
            if (published_ && same(page_, written_)) file_io::unlink_file(page_);
            file_io::remove_directory(directory_);
        }
        catch (...) {} // Never recursively remove a replaced or non-empty directory.
    }
    void observe(Frame const& frame)
    {
        if (!same(directory_, root_) || (published_ && !same(page_, written_)))
            throw std::runtime_error("The private status page moved or was replaced. Restart status --web.");
        auto const html = render(frame);
        int const fd = file_io::open_file(pending_, file_io::create | file_io::exclusive | file_io::read_write |
            file_io::no_follow | file_io::close_on_exec, 0600, file_io::FileUse::ordinary);
        if (fd < 0) throw std::runtime_error("Cannot create the next status page. Check temporary storage or use --tui.");
        file_io::Stat next{};
        size_t offset = 0;
        while (offset < html.size())
        {
            auto const n = file_io::write_file(fd, html.data() + offset, html.size() - offset);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            offset += size_t(n);
        }
        auto const inspected = file_io::inspect_fd(fd, &next, file_io::FileUse::ordinary);
        if (file_io::close_file(fd) || offset != html.size() || inspected ||
            file_io::publish_temporary_file(pending_, page_, published_))
        {
            if (!inspected && same(directory_, root_) && same(pending_, next)) file_io::unlink_file(pending_);
            throw std::runtime_error("Cannot refresh the status page. Check temporary storage or use --tui.");
        }
        if (!published_)
            std::cerr << "[status] Open " << file_io::path_text(page_) << " in a local browser. Ctrl-C stops monitoring and removes the page.\n";
        written_ = next;
        published_ = true;
    }
};
}
