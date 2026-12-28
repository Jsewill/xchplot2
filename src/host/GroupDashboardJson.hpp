// Local progress records. Keep stdout for the normal command result. A lost
// sample is harmless, the next record is self-contained and never a command.
#pragma once
#include "host/GroupDashboard.hpp"
#include "host/Json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <locale>
#include <sstream>

namespace group_grow
{
struct DashboardCounters
{
    uint64_t generated, assembled, received;
    std::string waiting;
};

inline void write_dashboard_json(std::ostream& out, DashboardFrame const& frame, DashboardCounters const* counters,
    std::string_view job_id)
{
    using Frame = DashboardFrame;
    auto text = [&](std::string_view s, size_t limit = 1024) {
        // An observation may include a very long path or a driver message.
        // Display labels have no authority over job identity or destinations.
        if (s.size() > limit)
        {
            size_t stop = limit - 3;
            while (stop && (static_cast<unsigned char>(s[stop]) & 0xc0) == 0x80) --stop;
            pos2gpu::write_json_text(out, std::string(s.substr(0, stop)) + "...");
        }
        else pos2gpu::write_json_text(out, s);
    };
    auto number = [&](auto value) {
        if (value && std::isfinite(double(*value))) out << *value;
        else out << "null";
    };
    auto list = [&](auto const& items, size_t limit, auto item) {
        size_t i = 0;
        out << '[';
        for (auto const& value : items)
        {
            if (i == limit) break;
            if (i++) out << ',';
            item(value);
        }
        out << ']';
    };
    out << "{\"dashboard\":1,\"state\":"; text(frame.state);
    if (!job_id.empty()) { out << ",\"jobId\":"; text(job_id); }
    out << ",\"summary\":"; text(frame.summary);
    out << ",\"elapsed\":"; number(frame.elapsed_seconds);
    if (frame.publication)
    {
        auto const& p = *frame.publication;
        out << ",\"members\":" << p.members << ",\"files\":" << p.files
            << ",\"stale\":" << (p.stale ? "true" : "false") << ",\"secondsPerMember\":";
        number(p.seconds_per_member);
    }
    if (auto const& limit = frame.progress ? frame.progress : frame.member_limit_progress)
        out << ",\"target\":" << limit->second << ",\"exact\":" << (frame.progress ? "true" : "false");
    if (frame.scratch)
    {
        auto const& s = *frame.scratch;
        out << ",\"scratch\":{\"written\":" << s.written << ",\"daily\":" << (s.daily ? "true" : "false");
        if (s.limit != UINT64_MAX)
            out << ",\"limit\":" << s.limit << ",\"remaining\":" << s.remaining;
        out << '}';
    }
    if (counters)
    {
        out << ",\"generated\":" << counters->generated << ",\"assembled\":" << counters->assembled
            << ",\"received\":" << counters->received << ",\"waiting\":";
        text(counters->waiting);
    }
    out << ",\"workers\":";
    list(frame.contributions, Frame::row_limit, [&](Frame::Contribution const& worker) {
        out << "{\"name\":"; text(worker.name);
        out << ",\"device\":"; text(worker.device);
        out << ",\"members\":" << worker.members << ",\"bytes\":" << worker.received
            << ",\"failures\":" << worker.failures << ",\"rate\":";
        number(worker.seconds_per_member);
        out << ",\"saved\":"; number(worker.estimated_seconds_saved);
        out << '}';
    });
    constexpr size_t destinations = 24;
    out << ",\"destinations\":";
    list(frame.ledger, destinations, [&](Frame::Ledger const& drive) {
        // Only saved status identifies a destination for controls. A dashboard
        // can be attached to an owner with a partial, reordered inventory.
        std::string_view label = drive.path;
        label = label.substr(0, label.find_last_not_of("/\\") + 1);
        label.remove_prefix(label.find_last_of("/\\") + 1);
        out << "{\"label\":"; text(label.empty() || !pos2gpu::valid_utf8(label) ? "Drive" : label, 96);
        out << ",\"state\":"; text(drive.state);
        out << ",\"attention\":" << (drive.needs_attention() ? "true" : "false") << ",\"files\":";
        number(drive.files);
        out << ",\"members\":"; number(drive.members);
        out << ",\"plannedMembers\":"; number(drive.planned_members);
        out << ",\"plannedFiles\":"; number(drive.planned_files);
        if (auto action = drive.action(); !action.empty()) { out << ",\"action\":"; text(action); }
        out << '}';
    });
    out << ",\"omittedDestinations\":" <<
        frame.omitted_destinations + (frame.ledger.size() - std::min(frame.ledger.size(), destinations));
    out << ",\"resources\":";
    list(frame.resource_history, 2 + 3 * Frame::resource_devices, [&](Frame::ResourceSeries const& series) {
        static constexpr std::string_view names[]{"cpu", "ram", "write", "receive", "gpu"};
        out << "{\"kind\":"; text(names[size_t(series.kind)]);
        out << ",\"name\":"; text(series.target);
        out << ",\"scale\":"; number(series.scale);
        out << ",\"points\":";
        list(series.samples, Frame::resource_samples, [&](auto const& point) {
            out << '[' << point.at_ms << ',';
            number(point.value);
            out << ']';
        });
        out << '}';
    });
    out << ",\"lookups\":";
    list(frame.farm_observations, Frame::farm_source_limit, [&](Frame::FarmObservation const& item) {
        auto const& w = item.window;
        out << "{\"source\":"; text(item.source);
        out << ",\"state\":"; text(dashboard_farm_status(w));
        out << ",\"count\":";
        if (dashboard_farm_count_known(w)) out << w.completions; else out << "null";
        if (w.completions) out << ",\"p95\":" << w.p95_ns << ",\"slowest\":" << w.max_ns;
        out << ",\"deadline\":"; number(item.deadline_ns);
        out << '}';
    });
    auto row = [&](Frame::Row const& r) {
        out << "{\"label\":"; text(r.value);
        out << ",\"detail\":"; text(r.detail);
        out << '}';
    };
    out << ",\"metrics\":"; list(frame.metrics, frame.metrics.size(), row);
    out << ",\"views\":{";
    static constexpr std::array<std::string_view, Frame::count> labels{
        "overview", "resources", "workers", "decisions", "farm", "stages"
    };
    for (size_t i = 0; i < Frame::count; ++i)
    {
        if (i) out << ',';
        text(labels[i]); out << ':';
        list(frame.rows[i], 40, row);
    }
    out << "}}";
}

inline void dashboard_record(DashboardFrame const& frame, DashboardCounters const* counters = nullptr,
    std::string_view job_id = {})
{
    // RFC 7464 framing lets observers resynchronize even when unrelated
    // diagnostics were written to stderr between samples.
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << '\x1e';
    write_dashboard_json(out, frame, counters, job_id);
    out << '\n';
    auto const record = out.view();
    if (!out || record.size() > 2 * 1024 * 1024 + 2) return;
    // As in BatchProgress, write the complete frame under one stdio lock.
    std::fwrite(record.data(), 1, record.size(), stderr);
    std::fflush(stderr);
}
} // namespace group_grow
