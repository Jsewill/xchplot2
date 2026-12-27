// Read-only attachment to a proven local farming owner. This transient page
// contains display rows and the current compute selection. An observer never
// reopens the plotting data or receives the owner's TLS credentials.
#pragma once
#include "host/GroupDashboard.hpp"
#include "host/GroupFarmOwner.hpp"
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#ifdef __linux__
#include <dirent.h>
#include <sys/file.h>
#include <sys/mman.h>
#elif defined(_WIN32)
#include "host/WindowsFile.hpp"
#endif

namespace group_grow
{
namespace dashboard_feed_detail
{
inline constexpr size_t legacy_views = 5;
static_assert(DashboardFrame::farm + 1 == legacy_views && DashboardFrame::stages == legacy_views);
inline constexpr std::array<char, 8> operations_id{'X','C','H','O','P','S','0','1'};
struct OperationsHeader
{
    std::array<char, 8> id = operations_id;
    uint32_t bytes = 0, stages = 0, destinations = 0;
    uint8_t role = 0, progress = 0;
    uint16_t reserved = 0;
    uint64_t completed = 0, target = 0;
};
static_assert(sizeof(OperationsHeader) == 40);
inline constexpr size_t legacy_panel_rows = 2;
// OPS01 readers stop at OperationsHeader::bytes and keep their original
// two-row panel indices. The optional trailer carries the additional rows.
struct PanelDetails
{
    std::array<char, 8> id{'X','C','H','P','N','L','0','1'};
    uint64_t elapsed = UINT64_MAX;
    std::array<uint16_t, 8> lengths{};
};
static_assert(sizeof(PanelDetails) == 32);
// This optional trailer follows any panel details. Older readers stop before it.
struct ActivityBoundary
{
    std::array<char, 8> id{'X','C','H','A','C','T','0','1'};
    uint64_t start = 0;
};
static_assert(sizeof(ActivityBoundary) == 16);
// Optional suffix after the activity boundary. Previous Operations readers
// still consume the original rows and stop before these owner measurements.
struct GenerationCounts { uint64_t members, recent, age_ms; };
struct GenerationHeader
{
    std::array<char, 8> id{'X','C','H','G','E','N','0','1'};
    uint64_t window_ms = 0;
    GenerationCounts all{};
    uint32_t pools = 0, complete = 0;
};
static_assert(sizeof(GenerationHeader) == 48 && sizeof(GenerationCounts) == 24);
inline constexpr size_t generation_pool_bytes = 64 + sizeof(GenerationCounts);
inline size_t write_pool_generation(std::span<char> space, DashboardFrame::PoolGeneration const& sample)
{
    GenerationHeader h;
    if (space.size() < sizeof(h)) return 0;
    auto counts = [](auto const& r) { return GenerationCounts{r.members, r.recent_members, r.last_delivery_age_ms.value_or(UINT64_MAX)}; };
    h.window_ms = sample.window_ms; h.all = counts(sample.all); h.complete = sample.complete;
    size_t used = sizeof(h);
    for (auto const& [id, reading] : sample.pools)
    {
        if (!farming_update_digest(id) || h.pools == DashboardFrame::Pool::limit || generation_pool_bytes > space.size() - used)
        { h.complete = false; continue; }
        auto const c = counts(reading);
        std::memcpy(space.data() + used, id.data(), 64);
        std::memcpy(space.data() + used + 64, &c, sizeof(c));
        used += generation_pool_bytes; ++h.pools;
    }
    std::memcpy(space.data(), &h, sizeof(h)); return used;
}
inline void read_pool_generation(std::span<char const> data, DashboardFrame& frame)
{
    GenerationHeader h;
    if (data.size() < sizeof(h) || std::memcmp(data.data(), h.id.data(), h.id.size())) return;
    std::memcpy(&h, data.data(), sizeof(h)); data = data.subspan(sizeof(h));
    if (h.complete > 1 || h.pools > DashboardFrame::Pool::limit || h.pools * generation_pool_bytes > data.size() ||
        h.window_ms > DashboardFrame::PoolGeneration::window_seconds * 1000) return;
    auto valid = [](auto c) { return c.recent <= c.members && (c.age_ms != UINT64_MAX) == (c.members != 0); };
    auto reading = [](auto c) {
        return DashboardFrame::PoolPerformance{c.members, c.recent, c.members ? std::optional{c.age_ms} : std::nullopt};
    };
    if (!valid(h.all)) return;
    DashboardFrame::PoolGeneration sample{h.window_ms, reading(h.all), {}, bool(h.complete)};
    auto remaining = h.all;
    for (uint32_t p = 0; p < h.pools; ++p)
    {
        std::string id(data.data(), 64);
        GenerationCounts c; std::memcpy(&c, data.data() + 64, sizeof(c)); data = data.subspan(generation_pool_bytes);
        if (!valid(c) || !c.members || c.members > remaining.members || c.recent > remaining.recent ||
            !farming_update_digest(id) || !sample.pools.emplace(std::move(id), reading(c)).second) return;
        remaining.members -= c.members; remaining.recent -= c.recent;
    }
    if (sample.complete && (remaining.members || remaining.recent)) return;
    frame.pool_generation = std::move(sample);
}
static_assert(std::tuple_size_v<decltype(DashboardFrame::panels)> == 2 &&
    std::tuple_size_v<decltype(DashboardFrame::Panel::rows)> == 4);
enum class Field : uint8_t { state, output, metric, panel, panel_row, stage, destination };
inline constexpr std::array numbers{&DashboardFrame::Ledger::files, &DashboardFrame::Ledger::members,
    &DashboardFrame::Ledger::missing_files, &DashboardFrame::Ledger::missing_members,
    &DashboardFrame::Ledger::planned_files, &DashboardFrame::Ledger::planned_members};
inline uint32_t total(size_t stored, size_t omitted)
{
    auto const count = std::min<size_t>(stored, UINT32_MAX);
    return uint32_t(count + std::min<size_t>(omitted, UINT32_MAX - count));
}

// Each record has a field, index, option bits, two 16-bit text lengths, then
// the text and any present ledger counts. An empty count differs from zero.
inline size_t write_operations(std::span<char> data, DashboardFrame const& frame)
{
    OperationsHeader header;
    if (data.size() < sizeof(header)) return 0;
    ActivityBoundary boundary;
    auto const& stages = frame.rows[DashboardFrame::stages];
    size_t const boundary_bytes = frame.activity_start && *frame.activity_start <= stages.size() &&
        sizeof(boundary) <= data.size() - sizeof(header) ? sizeof(boundary) : 0;
    PanelDetails details;
    details.elapsed = frame.elapsed_seconds.value_or(UINT64_MAX);
    std::array<std::string_view, 8> text{};
    size_t detail_bytes = sizeof(details), part = 0;
    for (auto const& panel : frame.panels)
        for (size_t j = legacy_panel_rows; j < panel.rows.size(); ++j)
        {
            auto const& row = panel.rows[j];
            if (row.value.size() <= UINT16_MAX && row.detail.size() <= UINT16_MAX &&
                detail_bytes + row.value.size() + row.detail.size() <= data.size() / 2)
            {
                text[part] = row.value; text[part + 1] = row.detail;
                details.lengths[part] = uint16_t(row.value.size()); details.lengths[part + 1] = uint16_t(row.detail.size());
                detail_bytes += row.value.size() + row.detail.size();
            }
            part += 2;
        }
    auto const space = data.size() - sizeof(header) - boundary_bytes;
    auto const budget = std::min(data.size() / 4, space);
    auto const generation_bytes = frame.pool_generation && budget >= sizeof(GenerationHeader) ? sizeof(GenerationHeader) +
        std::min({frame.pool_generation->pools.size(), DashboardFrame::Pool::limit, (budget - sizeof(GenerationHeader)) / generation_pool_bytes}) *
        generation_pool_bytes : 0;
    if (detail_bytes > space - generation_bytes || (!frame.elapsed_seconds && detail_bytes == sizeof(details))) detail_bytes = 0;
    auto const legacy_bytes = data.size() - detail_bytes - boundary_bytes - generation_bytes;
    size_t used = sizeof(header);
    auto append = [&](Field field, size_t index, std::string const& value, std::string const& detail,
                      DashboardFrame::Ledger const* drive = nullptr)
    {
        if (value.size() > UINT16_MAX || detail.size() > UINT16_MAX) return false;
        uint8_t flags = drive && drive->inspected ? 0x40 : 0;
        size_t bytes = 7 + value.size() + detail.size();
        if (drive) for (size_t i = 0; i < numbers.size(); ++i) if (drive->*numbers[i])
        { flags |= uint8_t(1u << i); bytes += sizeof(uint64_t); }
        if (bytes > legacy_bytes - used) return false;
        auto* out = data.data() + used;
        out[0] = char(field); out[1] = char(index); out[2] = char(flags);
        auto const a = uint16_t(value.size()), b = uint16_t(detail.size());
        std::memcpy(out + 3, &a, 2); std::memcpy(out + 5, &b, 2);
        std::memcpy(out + 7, value.data(), a); std::memcpy(out + 7 + a, detail.data(), b);
        out += 7 + a + b;
        if (drive) for (auto member : numbers) if (auto const& number = drive->*member)
        { std::memcpy(out, &*number, sizeof(*number)); out += sizeof(*number); }
        used += bytes; return true;
    };
    header.role = uint8_t(frame.role);
    if (frame.progress) { header.progress = 1; header.completed = frame.progress->first; header.target = frame.progress->second; }
    else if (frame.member_limit_progress)
    {
        // Older readers only interpret these numbers when progress is set.
        header.completed = frame.member_limit_progress->first; header.target = frame.member_limit_progress->second;
    }
    if (!frame.state.empty()) append(Field::state, 0, frame.state, {});
    if (!frame.latest_output.empty()) append(Field::output, 0, frame.latest_output, {});
    for (size_t i = 0; i < frame.metrics.size(); ++i)
        if (auto const& row = frame.metrics[i]; !row.value.empty() || !row.detail.empty()) append(Field::metric, i, row.value, row.detail);
    for (size_t i = 0; i < frame.panels.size(); ++i)
    {
        auto const& panel = frame.panels[i];
        if (!panel.heading.empty()) append(Field::panel, i, panel.heading, {});
        for (size_t j = 0; j < legacy_panel_rows; ++j)
            if (auto const& row = panel.rows[j]; !row.value.empty() || !row.detail.empty())
                append(Field::panel_row, i * legacy_panel_rows + j, row.value, row.detail);
    }
    header.stages = total(stages.size(), frame.omitted[DashboardFrame::stages]);
    header.destinations = total(frame.ledger.size(), frame.omitted_destinations);
    bool stage_full = false, ledger_full = false;
    for (size_t i = 0; i < 256 && (i < stages.size() || i < frame.ledger.size()); ++i)
    {
        if (!stage_full && i < stages.size())
            stage_full = !append(Field::stage, 0, stages[i].value, stages[i].detail);
        if (!ledger_full && i < frame.ledger.size())
            ledger_full = !append(Field::destination, 0, frame.ledger[i].path, frame.ledger[i].state, &frame.ledger[i]);
    }
    if (used == sizeof(header) && !header.role && !header.progress && !header.target && !header.stages && !header.destinations &&
        !detail_bytes && !boundary_bytes && !generation_bytes) return 0;
    header.bytes = uint32_t(used); std::memcpy(data.data(), &header, sizeof(header));
    if (detail_bytes)
    {
        std::memcpy(data.data() + used, &details, sizeof(details)); used += sizeof(details);
        for (auto value : text) if (!value.empty())
        { std::memcpy(data.data() + used, value.data(), value.size()); used += value.size(); }
    }
    if (boundary_bytes)
    {
        boundary.start = *frame.activity_start;
        std::memcpy(data.data() + used, &boundary, sizeof(boundary)); used += sizeof(boundary);
    }
    if (generation_bytes) used += write_pool_generation(data.subspan(used, generation_bytes), *frame.pool_generation);
    return used;
}

inline bool read_operations(std::span<char const> data, DashboardFrame& frame)
{
    OperationsHeader header;
    if (data.size() < sizeof(header)) return false;
    std::memcpy(&header, data.data(), sizeof(header));
    if (header.id != operations_id || header.bytes < sizeof(header) || header.bytes > data.size() ||
        header.reserved || header.role > uint8_t(DashboardFrame::Role::broker) || header.progress > 1) return false;
    auto tail = data.subspan(header.bytes);
    data = data.first(header.bytes).subspan(sizeof(header));
    DashboardFrame extra; extra.role = DashboardFrame::Role(header.role);
    if (header.progress) extra.progress.emplace(header.completed, header.target);
    else if (header.target) extra.member_limit_progress.emplace(header.completed, header.target);
    while (!data.empty())
    {
        if (data.size() < 7) return false;
        auto const field = Field(uint8_t(data[0])); size_t const index = uint8_t(data[1]); auto const flags = uint8_t(data[2]);
        uint16_t a, b; std::memcpy(&a, data.data() + 3, 2); std::memcpy(&b, data.data() + 5, 2);
        if (7u + a + b > data.size() || (field != Field::destination && flags) || (flags & 0x80)) return false;
        std::string value(data.data() + 7, a), detail(data.data() + 7 + a, b);
        data = data.subspan(7u + a + b);
        switch (field)
        {
        case Field::state: case Field::output:
            if (index || b) return false;
            (field == Field::state ? extra.state : extra.latest_output) = std::move(value); break;
        case Field::metric:
            if (index >= extra.metrics.size()) return false;
            extra.metrics[index] = {std::move(value), std::move(detail)}; break;
        case Field::panel:
            if (index >= extra.panels.size() || b) return false;
            extra.panels[index].heading = std::move(value); break;
        case Field::panel_row:
        {
            auto const n = legacy_panel_rows;
            if (index / n >= extra.panels.size()) return false;
            extra.panels[index / n].rows[index % n] = {std::move(value), std::move(detail)}; break;
        }
        case Field::stage:
            if (index || extra.rows[DashboardFrame::stages].size() >= std::min<uint32_t>(256, header.stages)) return false;
            extra.add(DashboardFrame::stages, std::move(value), std::move(detail)); break;
        case Field::destination:
        {
            if (index || extra.ledger.size() >= std::min<uint32_t>(256, header.destinations)) return false;
            DashboardFrame::Ledger drive; drive.path = std::move(value); drive.state = std::move(detail); drive.inspected = flags & 0x40;
            for (size_t i = 0; i < numbers.size(); ++i) if (flags & (1u << i))
            {
                if (data.size() < sizeof(uint64_t)) return false;
                uint64_t number; std::memcpy(&number, data.data(), sizeof(number)); data = data.subspan(sizeof(number));
                drive.*numbers[i] = number;
            }
            extra.add_destination(std::move(drive)); break;
        }
        default: return false;
        }
    }
    PanelDetails details;
    if (tail.size() >= details.id.size() && !std::memcmp(tail.data(), details.id.data(), details.id.size()))
    {
        if (tail.size() < sizeof(details)) return false;
        std::memcpy(&details, tail.data(), sizeof(details)); tail = tail.subspan(sizeof(details));
        if (details.elapsed != UINT64_MAX) extra.elapsed_seconds = details.elapsed;
        size_t part = 0;
        for (auto& panel : extra.panels)
            for (size_t j = legacy_panel_rows; j < panel.rows.size(); ++j)
                for (auto* value : {&panel.rows[j].value, &panel.rows[j].detail})
                {
                    auto const n = details.lengths[part++];
                    if (n > tail.size()) return false;
                    value->assign(tail.data(), n); tail = tail.subspan(n);
                }
    }
    ActivityBoundary boundary;
    if (tail.size() >= boundary.id.size() && !std::memcmp(tail.data(), boundary.id.data(), boundary.id.size()))
    {
        if (tail.size() < sizeof(boundary)) return false;
        std::memcpy(&boundary, tail.data(), sizeof(boundary));
        if (boundary.start > header.stages) return false;
        // A full page may carry only a prefix of the live readings.
        extra.activity_start = std::min<uint64_t>(boundary.start, extra.rows[DashboardFrame::stages].size());
        tail = tail.subspan(sizeof(boundary));
    }
    read_pool_generation(tail, extra);
    extra.omitted[DashboardFrame::stages] = header.stages - extra.rows[DashboardFrame::stages].size();
    extra.omitted_destinations = header.destinations - extra.ledger.size();
    frame = std::move(extra); return true;
}

// Measured samples and sparse row sections occupy the end of the optional
// display area. Older readers keep their existing rows and fixed compute slot.
struct ObservationsFooter
{
    std::array<char, 8> id{'X','C','H','O','B','S','0','1'};
    uint16_t bytes = 0, runs = 0, series = 0, pools = 0;
};
struct SeriesHeader
{
    double scale;
    uint32_t known;
    uint16_t name;
    uint8_t kind, count;
};
struct SectionRun { uint8_t tab, first, last, section; };
struct PoolHeader { uint16_t endpoint; uint8_t name, policy, flags, reserved; };
static_assert(sizeof(ObservationsFooter) == 16 && sizeof(SeriesHeader) == 16 && sizeof(SectionRun) == 4);
inline constexpr size_t max_series = 2 + 3 * DashboardFrame::resource_devices;
static_assert(DashboardFrame::resource_samples < 32);

// This optional record precedes OBS01. Previous readers still find the same
// resources and sections at the end of the page, and the original farm rows.
struct FarmFooter
{
    std::array<char, 8> id{'X','C','H','F','R','M','0','1'};
    uint32_t omitted = 0;
    uint16_t bytes = 0, sources = 0, runs = 0, reserved = 0;
};
inline constexpr std::array farm_fields{&FarmingServiceWindow::completions, &FarmingServiceWindow::eligible_completions,
    &FarmingServiceWindow::zero_eligible_completions, &FarmingServiceWindow::loaded_plots, &FarmingServiceWindow::p50_ns,
    &FarmingServiceWindow::p95_ns, &FarmingServiceWindow::max_ns, &FarmingServiceWindow::missed_deadline,
    &FarmingServiceWindow::age_ms, &FarmingServiceWindow::started_before_window};
struct FarmHeader
{
    uint64_t deadline;
    uint16_t source, scope, fallback, flags;
};
static_assert(sizeof(FarmHeader) == 16 && sizeof(FarmFooter) == 20);
// Optional activity precedes FRM01, so its sources, latency and fallback rows
// stay readable on older dashboards. Each index refers to a serialized source.
struct FarmActivity
{
    uint64_t source, filtered, filter_ms, forecast, point, in_ms, forecast_ms;
};
struct FarmActivityFooter
{
    std::array<char, 8> id{'X','C','H','F','L','T','0','1'};
    uint64_t count = 0;
};
static_assert(sizeof(FarmActivity) == 56 && sizeof(FarmActivityFooter) == 16);
inline size_t write_farm_observations(std::span<char> space, DashboardFrame const& frame,
                                      std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now())
{
    using Section = DashboardFrame::Section;
    FarmFooter footer;
    if (space.size() < sizeof(footer) || space.size() > UINT16_MAX) return 0;
    auto data = space.first(space.size() - sizeof(footer));
    auto put = [&](void const* src, size_t bytes) { std::memcpy(data.data(), src, bytes); data = data.subspan(bytes); };
    auto const& rows = frame.rows[DashboardFrame::farm];
    for (size_t first = 0; first < std::min<size_t>(rows.size(), 256) && data.size() >= sizeof(SectionRun);)
    {
        size_t last = first;
        while (last + 1 < std::min<size_t>(rows.size(), 256) && rows[last + 1].section == rows[first].section) ++last;
        if (rows[first].section >= Section::lookups && rows[first].section <= Section::farm_status)
        {
            SectionRun r{DashboardFrame::farm, uint8_t(first), uint8_t(last), uint8_t(rows[first].section)};
            put(&r, sizeof(r)); ++footer.runs;
        }
        first = last + 1;
    }
    auto remaining_ms = [now](auto expires) -> uint64_t {
        return expires > now ? std::chrono::ceil<std::chrono::milliseconds>(expires - now).count() : 0;
    };
    // Reserve room for slow readers and gaps before quiet sources can fill
    // the page. Write the selected records in owner order, including the
    // original text-row references and the corresponding activity indices.
    auto const count = std::min(frame.farm_observations.size(), DashboardFrame::farm_source_limit);
    std::array<bool, DashboardFrame::farm_source_limit> selected{};
    size_t remaining = data.size();
    bool has_activity = false;
    for (auto priority : DashboardFrame::FarmObservation::priorities) for (size_t i = 0; i < count; ++i)
    {
        auto const& o = frame.farm_observations[i];
        auto const& w = o.window;
        if (o.priority() != priority || o.source.empty() ||
            o.source.size() > UINT16_MAX || o.scope.size() > UINT16_MAX) continue;
        auto const active = (w.filtered_plots && w.filter_expires > now) || (w.forecast_plots && w.forecast_expires > now);
        auto const extra = active ? sizeof(FarmActivity) + (has_activity ? 0 : sizeof(FarmActivityFooter)) : 0;
        auto const numbers = w.completions ? farm_fields.size() * sizeof(uint64_t) : 0;
        auto const bytes = sizeof(FarmHeader) + numbers + o.source.size() + o.scope.size() + extra;
        if (bytes > remaining) continue;
        selected[i] = true;
        remaining -= bytes;
        has_activity |= active;
    }
    std::vector<FarmActivity> activity;
    for (size_t i = 0; i < count; ++i)
    {
        if (!selected[i]) continue;
        auto const& o = frame.farm_observations[i];
        auto const& w = o.window;
        FarmActivity a{}; a.source = footer.sources;
        if (w.filtered_plots && (a.filter_ms = remaining_ms(w.filter_expires))) a.filtered = w.filtered_plots;
        if (w.forecast_plots && (a.forecast_ms = remaining_ms(w.forecast_expires)))
        {
            a.forecast = w.forecast_plots; a.point = w.forecast_point;
            auto const age = o.sampled_at != std::chrono::steady_clock::time_point{} && now > o.sampled_at ?
                uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now - o.sampled_at).count()) : 0;
            a.in_ms = w.forecast_in_ms ? *w.forecast_in_ms - std::min(*w.forecast_in_ms, age) : UINT64_MAX;
        }
        if (a.filtered || a.forecast) activity.push_back(a);
        FarmHeader h{o.deadline_ns.value_or(0), uint16_t(o.source.size()), uint16_t(o.scope.size()),
            o.fallback_row && *o.fallback_row < rows.size() && *o.fallback_row < 256 &&
                rows[*o.fallback_row].section == Section::lookups ? uint16_t(*o.fallback_row) : uint16_t(UINT16_MAX),
            uint16_t(w.counts_known | (w.deadline_known << 1) | (w.incomplete << 2) | (w.log_observed << 3) |
                (w.lookup_pressure ? (*w.lookup_pressure ? 48 : 16) : 0) | (w.completions ? 64 : 0))};
        put(&h, sizeof(h)); put(o.source.data(), o.source.size()); put(o.scope.data(), o.scope.size());
        if (w.completions) for (auto field : farm_fields) put(&(w.*field), sizeof(uint64_t));
        ++footer.sources;
    }
    footer.omitted = total(frame.farm_observations.size() - footer.sources, frame.omitted_farm_observations);
    if (!footer.sources && !footer.runs && !footer.omitted) return 0;
    footer.bytes = uint16_t(space.size() - data.size());
    auto end = space.last(footer.bytes);
    std::memmove(end.data(), space.data(), end.size() - sizeof(footer));
    std::memcpy(end.last(sizeof(footer)).data(), &footer, sizeof(footer));
    if (activity.empty()) return footer.bytes;
    FarmActivityFooter af; af.count = activity.size();
    auto const bytes = activity.size() * sizeof(FarmActivity);
    auto trailer = space.first(space.size() - footer.bytes).last(bytes + sizeof(af));
    std::memcpy(trailer.data(), activity.data(), bytes);
    std::memcpy(trailer.data() + bytes, &af, sizeof(af));
    return footer.bytes + trailer.size();
}
inline bool read_farm_observations(std::span<char const> space, DashboardFrame& frame, uint64_t age_ms = 0)
{
    using Section = DashboardFrame::Section;
    FarmFooter f;
    if (space.size() < sizeof(f) || std::memcmp(space.last(sizeof(f)).data(), f.id.data(), f.id.size())) return false;
    std::memcpy(&f, space.last(sizeof(f)).data(), sizeof(f));
    if (f.bytes > space.size() || f.bytes < sizeof(f) || f.reserved || f.sources > DashboardFrame::farm_source_limit ||
        f.runs > 256 || size_t(f.runs) * sizeof(SectionRun) > f.bytes - sizeof(f)) return false;
    auto data = space.last(f.bytes).first(f.bytes - sizeof(f));
    auto const runs = data.first(f.runs * sizeof(SectionRun)); data = data.subspan(runs.size());
    std::vector<DashboardFrame::FarmObservation> sources;
    for (unsigned i = 0; i < f.sources; ++i)
    {
        FarmHeader h;
        if (data.size() < sizeof(h)) return false;
        std::memcpy(&h, data.data(), sizeof(h)); data = data.subspan(sizeof(h));
        auto const numbers = (h.flags & 64) ? farm_fields.size() * sizeof(uint64_t) : 0;
        if (!h.source || size_t(h.source) + h.scope + numbers > data.size() || h.flags > 127 || (h.flags & 48) == 32 ||
            (h.fallback != UINT16_MAX && h.fallback >= 256)) return false;
        DashboardFrame::FarmObservation o{{data.data(), h.source}, {data.data() + h.source, h.scope}, {}, {}};
        if (h.fallback != UINT16_MAX) o.fallback_row = h.fallback;
        data = data.subspan(size_t(h.source) + h.scope);
        auto& w = o.window;
        if (numbers) for (auto field : farm_fields)
        { std::memcpy(&(w.*field), data.data(), sizeof(uint64_t)); data = data.subspan(sizeof(uint64_t)); }
        w.counts_known = h.flags & 1; w.deadline_known = h.flags & 2; w.incomplete = h.flags & 4; w.log_observed = h.flags & 8;
        if (h.flags & 16) w.lookup_pressure = bool(h.flags & 32);
        if (h.deadline) o.deadline_ns = h.deadline;
        if (w.eligible_completions > w.completions || w.zero_eligible_completions > w.completions - w.eligible_completions ||
            w.missed_deadline > w.completions || w.started_before_window > w.completions || w.p50_ns > w.p95_ns ||
            w.p95_ns > w.max_ns) return false;
        sources.push_back(std::move(o));
    }
    if (!data.empty()) return false;
    auto& rows = frame.rows[DashboardFrame::farm];
    for (size_t i = 0; i < runs.size(); i += sizeof(SectionRun))
    {
        SectionRun r; std::memcpy(&r, runs.data() + i, sizeof(r));
        if (r.tab != DashboardFrame::farm || r.first > r.last ||
            r.section < uint8_t(Section::lookups) || r.section > uint8_t(Section::farm_status)) return false;
    }
    for (size_t i = 0; i < runs.size(); i += sizeof(SectionRun))
    {
        SectionRun r; std::memcpy(&r, runs.data() + i, sizeof(r));
        for (size_t j = r.first; j <= r.last && j < rows.size(); ++j) rows[j].section = Section(r.section);
    }
    for (auto& o : sources)
        if (o.fallback_row && (*o.fallback_row >= rows.size() || rows[*o.fallback_row].section != Section::lookups))
            o.fallback_row.reset();
    auto prior = space.first(space.size() - f.bytes);
    FarmActivityFooter af;
    if (prior.size() >= sizeof(af) && !std::memcmp(prior.last(sizeof(af)).data(), af.id.data(), af.id.size()))
    {
        std::memcpy(&af, prior.last(sizeof(af)).data(), sizeof(af));
        prior = prior.first(prior.size() - sizeof(af));
        if (af.count <= sources.size() && af.count <= prior.size() / sizeof(FarmActivity))
        {
            auto records = prior.last(af.count * sizeof(FarmActivity));
            std::vector<FarmActivity> activity(af.count);
            if (!activity.empty()) std::memcpy(activity.data(), records.data(), records.size());
            bool valid = true;
            for (size_t i = 0; i < activity.size(); ++i)
            {
                auto const& a = activity[i];
                if (a.source >= sources.size() || (i && a.source <= activity[i-1].source) ||
                    (!a.filtered && !a.forecast) || bool(a.filtered) != bool(a.filter_ms) ||
                    bool(a.forecast) != bool(a.forecast_ms) || (!a.forecast && (a.point || a.in_ms))) valid = false;
            }
            if (valid) for (auto const& a : activity)
            {
                auto& w = sources[a.source].window;
                if (age_ms < a.filter_ms) w.filtered_plots = a.filtered;
                if (age_ms < a.forecast_ms)
                {
                    w.forecast_plots = a.forecast; w.forecast_point = a.point;
                    if (a.in_ms != UINT64_MAX) w.forecast_in_ms = a.in_ms - std::min(a.in_ms, age_ms);
                }
            }
        }
    }
    frame.farm_observations = std::move(sources); frame.omitted_farm_observations = f.omitted;
    return true;
}

// The feed has seven nonzero section codes per view. Resources previously
// used none. Keep the existing range so older viewers retain the graphs,
// pool directory and rows, and keep the shared waiting code unchanged.
using Section = DashboardFrame::Section;
inline constexpr std::array resource_sections{
    Section::general, Section::processor, Section::graphics, Section::storage,
    Section::waiting, Section::network, Section::power, Section::general};
static_assert(resource_sections.size() == uint8_t(Section::published) + 1);

inline size_t write_observations(std::span<char> space, DashboardFrame const& frame)
{
    ObservationsFooter footer;
    if (space.size() < sizeof(footer) || space.size() > UINT16_MAX) return 0;
    auto data = space.first(space.size() - sizeof(footer));
    auto put = [&](void const* value, size_t size)
    { std::memcpy(data.data(), value, size); data = data.subspan(size); };
    // A wait without its section looks like an ordinary reading to Actions.
    // Reserve those runs before writing optional pools, graphs and labels.
    size_t wait_bytes = 0;
    for (auto const& rows : frame.rows)
        for (size_t i = 0; i < std::min<size_t>(rows.size(), 256); ++i)
            if (rows[i].section == Section::waiting && (!i || rows[i - 1].section != Section::waiting))
                wait_bytes += sizeof(SectionRun);
    for (auto const& p : frame.job_pools)
    {
        if (footer.pools == DashboardFrame::Pool::limit) break;
        if (!farming_update_digest(p.id) || p.name.size() > 64 || p.policy.size() > 16 || p.endpoint.size() > 320 ||
            sizeof(PoolHeader) + p.id.size() + p.name.size() + p.policy.size() + p.endpoint.size() + wait_bytes > data.size()) continue;
        PoolHeader h{uint16_t(p.endpoint.size()), uint8_t(p.name.size()), uint8_t(p.policy.size()),
            uint8_t(unsigned(p.advertised) | (p.pairing ? (*p.pairing ? 6 : 2) : 0)), 0};
        put(&h, sizeof(h));
        for (auto const* s : {&p.id, &p.name, &p.endpoint, &p.policy}) put(s->data(), s->size());
        ++footer.pools;
    }
    for (auto const& s : frame.resource_history)
    {
        if (footer.series == max_series) break;
        size_t const n = s.samples.size();
        if (!n || n > DashboardFrame::resource_samples || s.target.empty() || s.target.size() > UINT8_MAX ||
            sizeof(SeriesHeader) + s.target.size() + n * (sizeof(uint64_t) + sizeof(double)) + wait_bytes > data.size()) continue;
        SeriesHeader h{s.scale.value_or(0), 0, uint16_t(s.target.size()), uint8_t(s.kind), uint8_t(n)};
        for (size_t i = 0; i < n; ++i) if (s.samples[i].value) h.known |= uint32_t(1) << i;
        put(&h, sizeof(h)); put(s.target.data(), s.target.size());
        for (auto const& p : s.samples)
        {
            auto const value = p.value.value_or(0);
            put(&p.at_ms, sizeof(p.at_ms)); put(&value, sizeof(value));
        }
        ++footer.series;
    }
    for (size_t tab = 0; tab < frame.rows.size(); ++tab)
    {
        auto const& rows = frame.rows[tab];
        size_t const count = std::min<size_t>(rows.size(), 256);
        for (size_t first = 0; first < count && data.size() >= sizeof(SectionRun);)
        {
            auto const section = rows[first].section;
            size_t end = first + 1;
            while (end < count && rows[end].section == section) ++end;
            auto const code = tab == DashboardFrame::resources ?
                std::find(resource_sections.begin(), resource_sections.end(), section) - resource_sections.begin() : uint8_t(section);
            if (section == Section::waiting) wait_bytes -= sizeof(SectionRun);
            if (code > 0 && code <= uint8_t(Section::published) &&
                (section == Section::waiting || sizeof(SectionRun) + wait_bytes <= data.size()))
            {
                SectionRun const run{uint8_t(tab), uint8_t(first), uint8_t(end - 1), uint8_t(code)};
                put(&run, sizeof(run)); ++footer.runs;
            }
            first = end;
        }
    }
    if (!footer.series && !footer.runs && !footer.pools) return 0;
    footer.bytes = uint16_t(space.size() - data.size());
    auto const end = space.last(footer.bytes);
    std::memmove(end.data(), space.data(), end.size() - sizeof(footer));
    std::memcpy(end.data() + end.size() - sizeof(footer), &footer, sizeof(footer));
    return footer.bytes;
}

inline size_t read_observations(std::span<char const> space, DashboardFrame& frame)
{
    ObservationsFooter footer;
    if (space.size() < sizeof(footer) ||
        std::memcmp(space.last(sizeof(footer)).data(), footer.id.data(), footer.id.size())) return false;
    std::memcpy(&footer, space.last(sizeof(footer)).data(), sizeof(footer));
    if (footer.bytes > space.size() || footer.bytes < sizeof(footer) || footer.series > max_series ||
        footer.runs > 256 * DashboardFrame::count || footer.pools > DashboardFrame::Pool::limit) return false;
    auto data = space.last(footer.bytes).first(footer.bytes - sizeof(footer));
    auto get = [&](auto& value)
    { std::memcpy(&value, data.data(), sizeof(value)); data = data.subspan(sizeof(value)); };
    std::vector<DashboardFrame::Pool> pools;
    for (unsigned i = 0; i < footer.pools; ++i)
    {
        PoolHeader h;
        if (data.size() < sizeof(h)) return false;
        get(h);
        if (h.flags > 7 || (h.flags & 6) == 4 || h.reserved || h.name > 64 || h.policy > 16 || h.endpoint > 320 ||
            64u + h.name + h.policy + h.endpoint > data.size()) return false;
        auto take = [&](size_t n) { std::string value(data.data(), n); data = data.subspan(n); return value; };
        DashboardFrame::Pool p{take(64), take(h.name), take(h.endpoint), take(h.policy), bool(h.flags & 1)};
        if (!farming_update_digest(p.id)) return false;
        if (h.flags & 2) p.pairing = bool(h.flags & 4);
        pools.push_back(std::move(p));
    }
    std::vector<DashboardFrame::ResourceSeries> histories;
    for (unsigned i = 0; i < footer.series; ++i)
    {
        SeriesHeader h;
        if (data.size() < sizeof(h)) return false;
        get(h);
        if (h.kind > uint8_t(DashboardFrame::ResourceKind::gpu_activity) || !h.name || h.name > UINT8_MAX ||
            !h.count || h.count > DashboardFrame::resource_samples || (h.known >> h.count) ||
            !std::isfinite(h.scale) || h.scale < 0 || h.name + h.count * (sizeof(uint64_t) + sizeof(double)) > data.size()) return false;
        DashboardFrame::ResourceSeries s{DashboardFrame::ResourceKind(h.kind), {data.data(), h.name}, {}, {}};
        if (h.scale > 0) s.scale = h.scale;
        data = data.subspan(h.name);
        for (unsigned p = 0; p < h.count; ++p)
        {
            uint64_t time; double value;
            get(time); get(value);
            if ((p && time <= s.samples.back().at_ms) || !std::isfinite(value) || value < 0) return false;
            s.samples.push_back({time, {}});
            if (h.known & (uint32_t(1) << p)) s.samples.back().value = value;
        }
        histories.push_back(std::move(s));
    }
    if (data.size() != footer.runs * sizeof(SectionRun)) return false;
    // Validate the entire trailer before modifying any of the legacy rows.
    auto const runs = data;
    for (unsigned i = 0; i < footer.runs; ++i)
    {
        SectionRun r; get(r);
        if (r.tab >= DashboardFrame::count || r.first > r.last || r.section > uint8_t(DashboardFrame::Section::published)) return false;
    }
    data = runs;
    for (unsigned i = 0; i < footer.runs; ++i)
    {
        SectionRun r; get(r);
        auto& rows = frame.rows[r.tab];
        auto const section = r.tab == DashboardFrame::resources ? resource_sections[r.section] : Section(r.section);
        for (size_t j = r.first; j <= r.last && j < rows.size(); ++j) rows[j].section = section;
    }
    frame.resource_history = std::move(histories);
    frame.job_pools = std::move(pools);
    return footer.bytes;
}
} // namespace dashboard_feed_detail

class DashboardFeed
{
public:
    struct Compute
    {
        std::string directory, broker, backend;
        bool pooled = false, pinned = false, private_devices = false;
        bool operator==(Compute const&) const = default;
    };
private:
    using Clock = std::chrono::steady_clock;
    struct Key
    {
        std::string job;
        uint64_t pid, start;
        bool operator==(Key const&) const = default;
        std::string name() const { return "xchplot2-dashboard-" + job + '-' + std::to_string(pid) + '-' + std::to_string(start); }
    };
    struct Page
    {
        uint32_t version = 3, bytes = sizeof(Page);
        uint32_t sharing = 0, used = 0;
        uint64_t pid = 0, start = 0, at_ms = 0;
        char job[65]{}, title[192]{}, summary[256]{};
        std::array<uint32_t, dashboard_feed_detail::legacy_views> totals{};
        std::array<char, 60 * 1024> data{};
    };
    static_assert(std::is_trivially_copyable_v<Page> && offsetof(Page, data) == 576 && sizeof(Page) == 62016);
    // Older readers consume only the rows below used. The unused tail of
    // their zero-initialized pages has no selection marker.
    struct ComputeRecord
    {
        uint8_t present = 0, pooled = 0, pinned = 0, private_devices = 0;
        char directory[4097]{}, broker[320]{}, backend[8]{};
    };
    ComputeRecord compute_;
    template<size_t N> static void copy(char (&dest)[N], std::string const& source)
    { std::memcpy(dest, source.data(), std::min(N - 1, source.size())); }
    template<size_t N> static std::string string(char const (&value)[N])
    { return {value, std::find(value, value + N, '\0')}; }
    static uint64_t process_start(uint64_t pid)
    {
        uint64_t result = 0;
#if defined(__linux__) || defined(_WIN32)
        auto const start = farming_owner_detail::process_start(pid);
        auto parsed = std::from_chars(start.data(), start.data() + start.size(), result);
        if (parsed.ec != std::errc{} || parsed.ptr != start.data() + start.size()) return 0;
#endif
        return result;
    }
    struct Endpoint
    {
#ifdef __linux__
        int fd = -1;
        ~Endpoint() { if (fd >= 0) ::close(fd); }
        bool create(Key const& key)
        {
            fd = ::memfd_create(key.name().c_str(), MFD_CLOEXEC | MFD_ALLOW_SEALING);
            return fd >= 0 && !::fchmod(fd, S_IRUSR) && !::ftruncate(fd, sizeof(Page)) &&
                !::fcntl(fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL);
        }
        bool attach(Key const& key)
        {
            auto const root = "/proc/" + std::to_string(key.pid) + "/fd/";
            auto const target = "/memfd:" + key.name() + " (deleted)";
            struct Directory { DIR* value; ~Directory() { if (value) ::closedir(value); } } directory{::opendir(root.c_str())};
            if (!directory.value) return false;
            auto const until = Clock::now() + std::chrono::milliseconds(20);
            for (unsigned walked = 0; walked < 4096 && Clock::now() < until; ++walked)
            {
                auto* entry = ::readdir(directory.value);
                if (!entry) break;
                if (entry->d_name[0] < '0' || entry->d_name[0] > '9') continue;
                std::array<char, 256> link{};
                auto const path = root + entry->d_name;
                auto const n = ::readlink(path.c_str(), link.data(), link.size());
                if (n < 0 || std::string_view(link.data(), size_t(n)) != target) continue;
                // Pin before reopening so descriptor recycling cannot turn the
                // read into an open of some other type of file or device.
                farm::inventory_detail::Handle pinned(::open(path.c_str(), O_PATH | O_CLOEXEC));
                struct stat info{};
                if (pinned.fd < 0 || ::fstat(pinned.fd, &info) || !S_ISREG(info.st_mode) || info.st_nlink ||
                    info.st_uid != ::geteuid() || (info.st_mode & 0777) != S_IRUSR || info.st_size != sizeof(Page)) continue;
                auto const own = "/proc/self/fd/" + std::to_string(pinned.fd);
                auto const check = ::readlink(own.c_str(), link.data(), link.size());
                if (check < 0 || std::string_view(link.data(), size_t(check)) != target) continue;
                fd = ::open(own.c_str(), O_RDONLY | O_CLOEXEC);
                return fd >= 0 && !::flock(fd, LOCK_SH | LOCK_NB);
            }
            return false;
        }
        bool interested() const
        {
            if (::flock(fd, LOCK_EX | LOCK_NB)) return errno == EWOULDBLOCK || errno == EAGAIN;
            (void)::flock(fd, LOCK_UN); return false;
        }
        bool lock(short mode) const
        {
            struct flock region{}; region.l_type = mode; region.l_whence = SEEK_SET; region.l_len = 1;
            return !::fcntl(fd, F_OFD_SETLK, &region);
        }
        bool transfer(Page& page, bool writing) const
        {
            if (!lock(writing ? F_WRLCK : F_RDLCK)) return false;
            auto const bytes = writing ? ::pwrite(fd, &page, sizeof(page), 0) : ::pread(fd, &page, sizeof(page), 0);
            (void)lock(F_UNLCK); return bytes == sizeof(page);
        }
#elif defined(_WIN32)
        HANDLE mapping = nullptr, guard = nullptr, interest = nullptr;
        void* view = nullptr;
        mutable Clock::time_point wanted_until{};
        ~Endpoint()
        {
            if (view) ::UnmapViewOfFile(view);
            if (interest) ::CloseHandle(interest);
            if (guard) ::CloseHandle(guard);
            if (mapping) ::CloseHandle(mapping);
        }
        bool open(Key const& key, bool writing)
        {
            auto const text = key.name();
            auto const name = L"Local\\" + std::wstring(text.begin(), text.end());
            auto const mutex_name = name + L"-guard", event_name = name + L"-interest";
            pos2gpu::PrivateFileSecurity security;
            if (writing)
            {
                mapping = ::CreateFileMappingW(INVALID_HANDLE_VALUE, &security.attributes, PAGE_READWRITE, 0, sizeof(Page), name.c_str());
                if (!mapping || ::GetLastError() == ERROR_ALREADY_EXISTS) return false;
                guard = ::CreateMutexW(&security.attributes, FALSE, mutex_name.c_str());
                if (!guard || ::GetLastError() == ERROR_ALREADY_EXISTS) return false;
                interest = ::CreateEventW(&security.attributes, FALSE, FALSE, event_name.c_str());
                if (!interest || ::GetLastError() == ERROR_ALREADY_EXISTS) return false;
            }
            else
            {
                mapping = ::OpenFileMappingW(FILE_MAP_READ | READ_CONTROL, FALSE, name.c_str());
                if (!mapping) return false;
                PSID owner = nullptr; PSECURITY_DESCRIPTOR descriptor = nullptr;
                auto const result = ::GetSecurityInfo(mapping, SE_KERNEL_OBJECT, OWNER_SECURITY_INFORMATION,
                    &owner, nullptr, nullptr, nullptr, &descriptor);
                bool const own = result == ERROR_SUCCESS && owner && ::EqualSid(owner, security.sid());
                if (descriptor) ::LocalFree(descriptor);
                if (!own) return false;
                guard = ::OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, mutex_name.c_str());
                interest = ::OpenEventW(EVENT_MODIFY_STATE, FALSE, event_name.c_str());
                if (!guard || !interest) return false;
            }
            view = ::MapViewOfFile(mapping, writing ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, sizeof(Page));
            return view != nullptr;
        }
        bool create(Key const& key) { return open(key, true); }
        bool attach(Key const& key) { return open(key, false); }
        bool interested() const
        {
            auto const now = Clock::now();
            if (::WaitForSingleObject(interest, 0) == WAIT_OBJECT_0) wanted_until = now + std::chrono::seconds(5);
            return now < wanted_until;
        }
        bool transfer(Page& page, bool writing) const
        {
            if (!writing) ::SetEvent(interest);
            auto const lock = ::WaitForSingleObject(guard, 0);
            if (lock != WAIT_OBJECT_0 && lock != WAIT_ABANDONED) return false;
            if (writing) std::memcpy(view, &page, sizeof(page));
            else std::memcpy(&page, view, sizeof(page));
            ::ReleaseMutex(guard); return true;
        }
#else
        bool create(Key const&) { return false; }
        bool attach(Key const&) { return false; }
        bool interested() const { return false; }
        bool transfer(Page&, bool) const { return false; }
#endif
    };
    struct Reader { Key key; Clock::time_point seen, next; std::unique_ptr<Endpoint> endpoint; };
    Key key_{};
    std::unique_ptr<Endpoint> endpoint_;
    static bool current_owner(std::string const& job, FarmingOwnerHealth const& owner)
    {
        return owner.local_process_proven && owner.lock_held && owner.heartbeat_current && owner.last_state != "stopped" &&
            owner.local_pid && owner.local_process_start && farming_update_digest(job) &&
            process_start(owner.local_pid) == owner.local_process_start;
    }
    static bool matches(Page const& page, Key const& key)
    {
        return page.version == 3 && page.bytes == sizeof(Page) && page.pid == key.pid && page.start == key.start &&
            string(page.job) == key.job && page.at_ms;
    }
public:
    explicit DashboardFeed(std::string const& job) noexcept
    {
        try
        {
            if (!farming_update_digest(job)) return;
#ifdef _WIN32
            auto const pid = uint64_t(::GetCurrentProcessId());
#else
            auto const pid = uint64_t(::getpid());
#endif
            key_ = {job, pid, process_start(pid)};
            auto endpoint = std::make_unique<Endpoint>();
            if (key_.start && endpoint->create(key_)) endpoint_ = std::move(endpoint);
        }
        catch (...) {} // An unavailable observer cannot interrupt construction.
    }
    bool wants_frame() const { return endpoint_ && endpoint_->interested(); }
    void clear_compute()
    {
        compute_ = {};
        publish({});
    }
    void set_compute(Compute const& value)
    {
        compute_ = {};
        if (value.directory.size() < sizeof(compute_.directory) && value.broker.size() < sizeof(compute_.broker) &&
            value.backend.size() < sizeof(compute_.backend))
        {
            compute_.present = 1; compute_.pooled = value.pooled; compute_.pinned = value.pinned;
            compute_.private_devices = value.private_devices;
            copy(compute_.directory, value.directory); copy(compute_.broker, value.broker); copy(compute_.backend, value.backend);
        }
        publish({});
    }
    static std::optional<Compute> read_compute(std::string const& job, FarmingOwnerHealth const& owner) noexcept
    {
        try
        {
            if (!current_owner(job, owner)) return {};
            Key key{job, owner.local_pid, owner.local_process_start};
            // A single process can replace its executor when the pool selection
            // changes. Attach to the owner's current handle for each observation.
            Endpoint endpoint; Page page;
            if (!endpoint.attach(key) || !endpoint.transfer(page, false) || !matches(page, key) ||
                page.used > page.data.size() - sizeof(ComputeRecord)) return {};
            ComputeRecord record;
            std::memcpy(&record, page.data.data() + page.data.size() - sizeof(record), sizeof(record));
            if (record.present != 1 || record.pooled > 1 || record.pinned > 1 || record.private_devices > 1) return {};
            return Compute{string(record.directory), string(record.broker), string(record.backend),
                bool(record.pooled), bool(record.pinned), bool(record.private_devices)};
        }
        catch (...) { return {}; }
    }
    void publish(DashboardFrame const& frame) noexcept
    {
        if (!endpoint_) return;
        try
        {
            Page page; page.pid = key_.pid; page.start = key_.start; page.at_ms = farming_owner_detail::now_ms();
            page.sharing = static_cast<uint32_t>(frame.sharing);
            copy(page.job, key_.job); copy(page.title, frame.title); copy(page.summary, frame.summary);
            auto const compute_offset = page.data.size() - sizeof(compute_);
            if (compute_.present) std::memcpy(page.data.data() + compute_offset, &compute_, sizeof(compute_));
            // The v3 reader stops at used and probes only the fixed compute slot.
            // Stage the extension in this same page, leaving at least half the
            // row budget to the five legacy tabs even for a full drive ledger.
            auto display = std::span(page.data).first(compute_offset);
            auto tail = display.last(compute_offset / 4);
            auto const reserve_farm = !frame.farm_observations.empty() ? tail.size() / 2 :
                sizeof(dashboard_feed_detail::FarmFooter) + std::min<size_t>(frame.rows[DashboardFrame::farm].size(), 256) *
                sizeof(dashboard_feed_detail::SectionRun);
            auto const observations_end = dashboard_feed_detail::write_observations(tail.last(tail.size() - reserve_farm), frame);
            auto const observations = observations_end + dashboard_feed_detail::write_farm_observations(
                tail.first(tail.size() - observations_end), frame);
            auto const extra = dashboard_feed_detail::write_operations(display.first(compute_offset / 2 - observations), frame);
            auto const row_bytes = extra || observations ? compute_offset - extra - observations :
                compute_.present ? compute_offset : page.data.size();
            if (extra) std::memmove(page.data.data() + row_bytes, page.data.data(), extra);
            std::array<bool, dashboard_feed_detail::legacy_views> full{};
            for (size_t i = 0; i < page.totals.size(); ++i)
                page.totals[i] = dashboard_feed_detail::total(frame.rows[i].size(), frame.omitted[i]);
            // Interleave views so a large device inventory leaves room for
            // actions and farming evidence. Each view retains its own order.
            for (size_t row = 0; row < 256; ++row)
            {
                bool added = false;
                for (size_t i = 0; i < page.totals.size(); ++i)
                {
                    if (full[i] || row >= frame.rows[i].size()) continue;
                    auto const& source = frame.rows[i][row];
                    if (source.value.size() > UINT16_MAX || source.detail.size() > UINT16_MAX ||
                        5 + source.value.size() + source.detail.size() > row_bytes - page.used)
                    { full[i] = true; continue; }
                    auto const value = uint16_t(source.value.size()), detail = uint16_t(source.detail.size());
                    auto* out = page.data.data() + page.used;
                    out[0] = char(i); std::memcpy(out + 1, &value, 2); std::memcpy(out + 3, &detail, 2);
                    std::memcpy(out + 5, source.value.data(), value);
                    std::memcpy(out + 5 + value, source.detail.data(), detail);
                    page.used += 5u + value + detail; added = true;
                }
                if (!added) break;
            }
            if (extra) std::memmove(page.data.data() + page.used, page.data.data() + row_bytes, extra);
            (void)endpoint_->transfer(page, true);
        }
        catch (...) {}
    }
    static std::optional<DashboardFrame> read(std::string const& job, FarmingOwnerHealth const& owner, uint64_t* age_ms = nullptr) noexcept
    {
        try
        {
            if (!current_owner(job, owner)) return {};
            Key key{job, owner.local_pid, owner.local_process_start};
            static std::mutex mutex;
            static std::vector<Reader> readers;
            std::unique_lock lock(mutex, std::try_to_lock);
            if (!lock.owns_lock()) return {};
            auto const now = Clock::now();
            std::erase_if(readers, [&](auto const& r) { return now - r.seen > std::chrono::seconds(10); });
            auto at = std::find_if(readers.begin(), readers.end(), [&](auto const& r) { return r.key == key; });
            if (at == readers.end())
            {
                if (readers.size() == 16) readers.erase(std::min_element(readers.begin(), readers.end(),
                    [](auto const& a, auto const& b) { return a.seen < b.seen; }));
                at = readers.insert(readers.end(), {key, now, {}, {}});
            }
            at->seen = now;
            if (!at->endpoint && now >= at->next)
            {
                at->next = now + std::chrono::seconds(1);
                auto endpoint = std::make_unique<Endpoint>();
                if (endpoint->attach(key))
                {
                    // The publisher samples once per second, only while a
                    // reader is attached. Give it time to replace an idle page.
                    at->next = now + std::chrono::seconds(2);
                    at->endpoint = std::move(endpoint);
                }
            }
            Page page;
            if (!at->endpoint || !at->endpoint->transfer(page, false)) return {};
            auto const wall = farming_owner_detail::now_ms();
            if (!matches(page, key) || page.used > page.data.size() || page.at_ms > wall || wall - page.at_ms > 5000)
            {
                if (now >= at->next) at->endpoint.reset();
                return {};
            }
            if (!page.title[0]) return {};
            DashboardFrame frame;
            auto const end = page.data.size() - sizeof(ComputeRecord);
            if (page.used <= end)
                (void)dashboard_feed_detail::read_operations(std::span(page.data).subspan(page.used,
                    std::min(end - page.used, end / 2)), frame);
            frame.title = string(page.title); frame.summary = string(page.summary);
            if (page.sharing <= static_cast<uint32_t>(DashboardFrame::Sharing::enrolled))
                frame.sharing = static_cast<DashboardFrame::Sharing>(page.sharing);
            for (uint32_t offset = 0; offset < page.used;)
            {
                if (page.used - offset < 5) return {};
                auto const* in = page.data.data() + offset;
                auto const tab = size_t(uint8_t(in[0])); uint16_t value, detail;
                std::memcpy(&value, in + 1, 2); std::memcpy(&detail, in + 3, 2);
                if (tab >= page.totals.size() || 5u + value + detail > page.used - offset ||
                    frame.rows[tab].size() >= std::min<uint32_t>(256, page.totals[tab])) return {};
                frame.add(DashboardFrame::View(tab), {in + 5, value}, {in + 5 + value, detail});
                offset += 5u + value + detail;
            }
            if (page.used <= end)
            {
                auto tail = std::span(page.data).first(end).last(std::min(end - page.used, end / 4));
                auto const observations_end = dashboard_feed_detail::read_observations(tail, frame);
                (void)dashboard_feed_detail::read_farm_observations(tail.first(tail.size() - observations_end), frame, wall - page.at_ms);
            }
            // Use the same omission counters as the owner. A synthetic text
            // row can displace a wait and leaves Actions reporting all clear.
            for (size_t i = 0; i < page.totals.size(); ++i)
                frame.omitted[i] = page.totals[i] - frame.rows[i].size();
            auto const age = wall - page.at_ms;
            if (auto& sample = frame.pool_generation; sample && age)
            {
                // The rate describes the owner's observation window. The last
                // receipt's age includes the time since that frame was sent.
                auto advance = [age](auto& reading) {
                    if (auto& last = reading.last_delivery_age_ms; last) *last += std::min(age, UINT64_MAX - *last);
                };
                advance(sample->all);
                for (auto& [id, reading] : sample->pools) advance(reading);
            }
            if (age_ms) *age_ms = age;
            return frame;
        }
        catch (...) { return {}; }
    }
};
} // namespace group_grow
