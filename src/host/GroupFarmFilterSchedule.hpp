#pragma once
#include "host/GroupFarmState.hpp" // Supplies the shared file stamp with the group build identity.
#include "host/GroupFarmFilterScope.hpp"
#include "host/GroupFarmSignage.hpp"
#include "host/GroupStorage.hpp"
#include "host/GroupFarmFile.hpp"
#include <charconv>
#ifdef __linux__
#include <poll.h>
#include <sys/syscall.h>
#if __has_include(<linux/openat2.h>)
#include <linux/openat2.h>
#endif
#endif

namespace group_grow::farm
{
// Bind each loaded group to its own local file. Timing callbacks use the
// immutable result; unexamined files provide no eligibility evidence.
class FarmingFilterVolumes
{
    struct Binding
    {
        file_io::Stat directory{}, file{};
        stream_state::Stamp stamp{};
        bool current(std::filesystem::path const& parent, std::filesystem::path const& path) const
        {
            file_io::Stat dir{}, named{};
            return !file_io::inspect_link(parent, &dir) && !file_io::inspect_link(path, &named) &&
                file_io::same_file(dir, directory) && file_io::same_file(named, file) && stream_state::stamp(named) == stamp;
        }
    };
    using Clock = std::chrono::steady_clock;
    std::map<size_t, Binding> checked_headers_;
    std::vector<uint64_t> files_;
    size_t next_ = 0;
    std::weak_ptr<void const> catalog_;
#ifdef __linux__
    inventory_detail::Handle mount_changes_;
    mutable std::atomic<bool> changed_{false};
#endif
    static std::optional<bool> same_object(std::filesystem::path const& a, std::filesystem::path const& b)
    {
        file_io::Stat left{}, right{};
        if (file_io::inspect_path(a, &left) || file_io::inspect_path(b, &right)) return {};
        return file_io::same_file(left, right);
    }
    static bool matches_plot(file_io::Stat const& file, FarmingFilterPlot const& plot)
    {
        if (!file_io::is_regular(file.st_mode) || file.st_size < 0 || !plot.file_size) return false;
        auto const stamp = stream_state::stamp(file);
        return stamp.bytes == plot.file_size && stamp.mtime >= 0 && uint64_t(stamp.mtime) == plot.time_modified;
    }
    static bool header_matches(inventory_detail::SourceHandle const& source, FarmingFilterPlot const& plot, file_io::Stat const& file)
    {
        PlotGroupFile::Header header{};
        if (file.st_size <= int64_t(sizeof(header)) || file_io::read_at(source.handle.fd, &header, sizeof(header), 0) != sizeof(header)) return false;
        return header.magic == PlotGroupFile::MAGIC && header.version == PlotGroupFile::FORMAT_VERSION && header.group_size &&
            header.chunk_index_offset >= sizeof(header) + header.memo_length && header.chunk_index_offset < uint64_t(file.st_size) &&
            (!plot.k || header.k == plot.k) && (!plot.members || header.group_size == plot.members) &&
            header.k >= 18 && header.k <= 32 && header.strength == plot.strength && header.meta_group == plot.collection &&
            std::equal(plot.group_id.begin(), plot.group_id.end(), header.group_id.span().begin());
    }
    static bool cached_stat(std::filesystem::path const& path, file_io::Stat& result)
    {
#if defined(__linux__) && defined(RESOLVE_CACHED) && defined(SYS_openat2) && defined(SYS_statx)
        // O_PATH does not invoke the filesystem's open method. Cached path
        // resolution and DONT_SYNC keep sleeping/network disks off a health poll.
        struct open_how how{}; how.flags = O_PATH | O_CLOEXEC; how.resolve = RESOLVE_CACHED | RESOLVE_NO_SYMLINKS;
        int fd = int(::syscall(SYS_openat2, AT_FDCWD, path.c_str(), &how, sizeof(how))); if (fd < 0) return false;
        inventory_detail::Handle pin(fd); struct statx s{};
        constexpr unsigned fields = STATX_TYPE | STATX_INO | STATX_SIZE | STATX_MTIME | STATX_CTIME;
        if (::syscall(SYS_statx, fd, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC, fields, &s) ||
            (s.stx_mask & fields) != fields || s.stx_size > INT64_MAX) return false;
        result.st_dev = makedev(s.stx_dev_major, s.stx_dev_minor); result.st_ino = s.stx_ino; result.st_mode = s.stx_mode;
        result.st_size = int64_t(s.stx_size); result.st_mtim = {s.stx_mtime.tv_sec, long(s.stx_mtime.tv_nsec)};
        result.st_ctim = {s.stx_ctime.tv_sec, long(s.stx_ctime.tv_nsec)}; return true;
#else
        (void)path; (void)result; return false;
#endif
    }
public:
    enum class Namespace { unknown, shared, different };
    static Namespace reader_namespace(std::filesystem::path const& root)
    {
#ifdef __linux__
        // The standard Chia daemon records its child PID and the service sets
        // this process title. Never search other processes or their environments.
        std::array<char, 32> line{}; std::string_view number;
        try
        {
            inventory_detail::RootHandle dir(root / "run"); inventory_detail::SourceHandle file(dir, "chia_harvester.pid");
            auto const size = inventory_detail::stat(file.handle).st_size;
            if (size < 1 || uint64_t(size) >= line.size() || file_io::read_at(file.handle.fd, line.data(), size_t(size), 0) != size) return Namespace::unknown;
            number = {line.data(), size_t(size)}; if (number.ends_with('\n')) number.remove_suffix(1);
        }
        catch (std::exception const&) { return Namespace::unknown; }
        uint32_t pid{};
        auto parsed = std::from_chars(number.data(), number.data() + number.size(), pid);
        if (!pid || parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size()) return Namespace::unknown;
        auto proc = std::filesystem::path("/proc") / std::to_string(pid);
        std::ifstream comm(proc / "comm"); if (!comm.getline(line.data(), line.size()) || std::string_view(line.data()) != "chia_harvester") return Namespace::unknown;
        auto const ns = same_object(proc / "ns/mnt", "/proc/self/ns/mnt"), base = same_object(proc / "root", "/");
        if (!ns || !base) return Namespace::unknown;
        if (!*ns || !*base) return Namespace::different;
        // A stale PID file can point to another instance. Chia holds this
        // root's launch lock for the lifetime of the harvester. Inspect only
        // the named process's startup handles, never the host process list.
        auto const lock = root / "run/harvester.lock"; std::error_code error;
        size_t seen = 0;
        for (std::filesystem::directory_iterator fd(proc / "fd", error), end; !error && fd != end && seen++ < 64; fd.increment(error))
        {
            auto const path = fd->path();
            auto const target = std::filesystem::read_symlink(path, error); if (error || target != lock) continue;
            if (same_object(path, lock) != true) continue;
            std::ifstream details(proc / "fdinfo" / path.filename()); std::array<char, 512> info{};
            for (unsigned row = 0; row < 32 && details.getline(info.data(), info.size()); ++row)
            {
                std::istringstream fields(info.data()); std::string key, id, kind, advisory, mode; uint32_t owner = 0;
                if (fields >> key >> id >> kind >> advisory >> mode >> owner && key == "lock:" && kind == "FLOCK" &&
                    advisory == "ADVISORY" && mode == "WRITE" && owner == pid) return Namespace::shared;
            }
        }
        return Namespace::unknown;
#else
        (void)root; return Namespace::unknown;
#endif
    }
    static std::shared_ptr<FarmingFilterVolumes const> capture(std::shared_ptr<void const> const& catalog,
        std::span<FarmingFilterPlot const> plots, Namespace space, uint64_t budget, std::function<void()> const& check,
        bool cached_only = false, std::shared_ptr<FarmingFilterVolumes const> const& previous = {},
        FarmingFilterScope const* scope = nullptr, FarmingFilterAnchor const* anchor = nullptr)
    {
        auto result = std::make_shared<FarmingFilterVolumes>(); result->catalog_ = catalog;
        if (plots.empty() || (anchor && !next_farming_index(*anchor, anchor->index)) ||
            space == Namespace::different || (cached_only && space != Namespace::shared) ||
            plots.size() > budget / (2 * sizeof(uint64_t))) return result;
        result->files_.assign(plots.size(), UINT64_MAX); budget -= plots.size() * sizeof(uint64_t);
        bool const reuse = previous && previous->catalog_.lock() == catalog && !previous->mounts_changed();
        result->next_ = reuse ? previous->next_ % plots.size() : 0;
        auto const start = result->next_;
#ifdef __linux__
        result->mount_changes_ = inventory_detail::Handle(::open("/proc/self/mountinfo", O_RDONLY | O_CLOEXEC));
#endif
        // Reserve temporary space for path components and pinned handles. Keep
        // as many checked headers as fit; other rows can still be observed.
        auto const cache_limit = budget / 2 / (sizeof(Binding) + 8 * sizeof(void*));
        auto const until = Clock::now() + farming_log_poll_interval;
#ifdef __linux__
        if (scope) scope->refresh(until);
#endif
        FarmingFilterScores scores;
        for (size_t n = 0; n < plots.size(); ++n)
        {
            check(); if (Clock::now() >= until) break;
            size_t const i = result->next_; result->next_ = (i + 1) % plots.size();
            auto const& plot = plots[i];
            bool distant = false;
            if (anchor)
            {
                std::optional<uint32_t> first;
                scores.visit(*anchor, plot, [&](uint32_t index) { first = index; return false; });
                if (!first) continue;
                distant = *first / anchor->window_size != anchor->index / anchor->window_size;
            }
            // Never open an extra plot or wake its drive just to extend a
            // forecast. Distant work needs a cached, local file identity.
            if (distant && space != Namespace::shared) continue;
            auto const components = size_t(std::distance(plot.path.begin(), plot.path.end()));
            auto const temporary = 1024 + 12 * (plot.path.native().size() * sizeof(std::filesystem::path::value_type) +
                components * sizeof(std::filesystem::path));
            if (temporary > budget - budget / 2) continue;
            auto const parent = plot.path.parent_path();
            if (scope && !scope->allows(parent, plot.path)) continue;
            file_io::Stat dir{}, file{};
            if (space == Namespace::shared && cached_stat(parent, dir) && cached_stat(plot.path, file))
            {
                if (file_io::is_directory(dir.st_mode) && file.st_dev == dir.st_dev && matches_plot(file, plot))
                    result->files_[i] = uint64_t(file.st_dev);
                continue;
            }
            if (cached_only || distant) continue;
            // Without a shared mount namespace, each group needs its own
            // public header. A verified sibling cannot vouch for this file.
            try
            {
                std::optional<Binding> binding;
                if (reuse)
                {
                    auto const old = previous->checked_headers_.find(i);
                    if (old != previous->checked_headers_.end() && old->second.current(parent, plot.path)) binding = old->second;
                }
                if (!binding)
                {
                    inventory_detail::RootHandle directory(parent); dir = inventory_detail::stat(directory.handle);
                    inventory_detail::SourceHandle source(directory, file_io::path_text(plot.path.filename()), false, true);
                    file = inventory_detail::stat(source.handle);
                    if (file.st_dev != dir.st_dev || !matches_plot(file, plot) || !header_matches(source, plot, file)) continue;
                    auto const stamp = stream_state::stamp(file);
                    if (stream_state::stamp(inventory_detail::stat(source.handle)) != stamp) continue;
                    binding = Binding{dir, file, stamp};
                }
                result->files_[i] = uint64_t(binding->file.st_dev);
                if (result->checked_headers_.size() < cache_limit) result->checked_headers_.emplace(i, *binding);
            }
            catch (std::exception const&) {} // An absent or replaced group cannot identify a farm disk.
        }
        if (result->next_ == start) result->next_ = (start + 1) % plots.size();
        return result;
    }
    bool mounts_changed() const
    {
#ifdef __linux__
        if (changed_.load(std::memory_order_relaxed)) return true;
        if (mount_changes_.fd >= 0)
        {
            struct pollfd fd{mount_changes_.fd, POLLPRI | POLLERR, 0};
            if (::poll(&fd, 1, 0) != 0) { changed_.store(true, std::memory_order_relaxed); return true; }
        }
#endif
        return false;
    }
    std::optional<uint64_t> operator()(size_t i) const
    { return i < files_.size() && files_[i] != UINT64_MAX ? std::optional(files_[i]) : std::nullopt; }

};

// Aggregate the remaining positions just once per confirmed window. Only
// positive counts participate in routing. Missing or V1 rows never imply idle.
class FarmingFilterSchedule
{
    using Clock = std::chrono::steady_clock;
    std::shared_ptr<DiskIoGovernor::LookupSchedule const> rows_;
    std::vector<uint64_t> active_;
    std::optional<FarmingFilterAnchor> anchor_;
    Clock::time_point last_{};
    std::weak_ptr<FarmingFilterVolumes const> volumes_;
    std::array<Clock::duration, 5> intervals_{};
    size_t interval_count_ = 0, interval_cursor_ = 0, row_cursor_ = 0;
    uint32_t last_index_ = 0;
    bool timing_uncertain_ = false;
public:
    void clear()
    {
        rows_.reset(); active_.clear(); anchor_.reset(); volumes_.reset(); last_ = {};
        interval_count_ = interval_cursor_ = 0; timing_uncertain_ = false;
    }
    template<typename Volumes> void prepare(FarmingFilterAnchor const& a, std::span<FarmingFilterPlot const> plots,
                                             uint64_t budget, Volumes const& volume)
    {
        clear();
        auto const next = next_farming_index(a, a.index);
        if (!next || a.period <= Clock::duration{}) return;
        auto rows = std::make_shared<DiskIoGovernor::LookupSchedule>();
        FarmingFilterScores scores;
        auto const until = Clock::now() + farming_log_poll_interval;
        for (size_t checked = 0; checked < plots.size(); ++checked)
        {
            if (checked && checked % 128 == 0 && Clock::now() >= until) break;
            auto const row = row_cursor_ % plots.size(); row_cursor_ = (row + 1) % plots.size();
            auto const& plot = plots[row];
            auto const disk = [&] {
                if constexpr (std::is_invocable_v<Volumes const&, size_t>) return volume(row);
                else return volume(plot.path);
            }();
            if (!disk) continue;
            auto it = rows->find(*disk);
            scores.visit(a, plot, [&](uint32_t point) {
                if (it == rows->end())
                {
                    // Keep the nearer positions that fit. Unobserved drives
                    // and positions do not invalidate other positive hits.
                    auto const limit = std::min<uint64_t>(a.end_index(), budget > 160 ? (budget - 160) / sizeof(uint32_t) : 0);
                    if (point >= limit) return false;
                    uint64_t const charge = 160 + sizeof(uint32_t) * limit;
                    budget -= charge;
                    it = rows->try_emplace(*disk, limit, uint32_t{}).first;
                }
                if (point >= it->second.size()) return false;
                ++it->second[point];
                return true;
            });
        }
        rows_ = std::move(rows);
        anchor_ = a;
    }
    void update(DiskIoGovernor& governor, size_t reader, uint64_t deadline, FarmingFilterAnchor const& a,
                std::span<FarmingFilterPlot const> plots, uint64_t budget, std::shared_ptr<FarmingFilterVolumes const> const& volumes = {})
    {
        bool const replaced = volumes_.owner_before(volumes) || volumes.owner_before(volumes_);
        bool const changed = replaced || !anchor_ || a.challenge != anchor_->challenge || a.slots != anchor_->slots ||
            a.k != anchor_->k || a.period != anchor_->period || !a.window_size || a.window_size != anchor_->window_size ||
            a.index / a.window_size != anchor_->index / anchor_->window_size ||
            a.base_bits != anchor_->base_bits || a.min_strength != anchor_->min_strength ||
            a.max_strength != anchor_->max_strength || a.max_effective_bits != anchor_->max_effective_bits || a.total != anchor_->total;
        if (!changed && last_ == a.at && last_index_ == a.index) return;
        if (changed || a.index <= anchor_->index)
        {
            governor.clear_farming_forecast(reader);
            if (volumes && next_farming_index(a, a.index) && !plots.empty())
                prepare(a, plots, budget, *volumes);
            else clear();
            volumes_ = volumes;
        }
        else governor.begin_farming_point(reader, a.index, a.at, deadline);
        auto spacing = std::chrono::duration_cast<Clock::duration>(a.period);
        Clock::duration jitter{};
        if (last_ != Clock::time_point{} && a.index == last_index_ + 1 && a.at > last_)
        {
            auto const gap = a.at - last_;
            if (gap >= a.period / 2 && gap <= 2 * a.period)
            {
                intervals_[interval_cursor_] = gap; interval_cursor_ = (interval_cursor_ + 1) % intervals_.size();
                interval_count_ = std::min(interval_count_ + 1, intervals_.size());
                if (interval_count_ >= 3)
                {
                    auto sorted = intervals_;
                    std::sort(sorted.begin(), sorted.begin() + interval_count_); spacing = sorted[interval_count_ / 2];
                    // The middle half exposes alternating fast and slow points even
                    // when their median absolute deviation is zero. Check the newest
                    // gap separately so one abrupt change suspends the countdown.
                    auto const trim = (interval_count_ - 1) / 4;
                    jitter = std::max({spacing - sorted[trim], sorted[interval_count_ - 1 - trim] - spacing,
                        std::chrono::abs(gap - spacing)});
                    timing_uncertain_ = jitter > spacing / 4;
                }
                else if (std::chrono::abs(gap - spacing) > spacing / 4) timing_uncertain_ = true;
            }
            else { interval_count_ = interval_cursor_ = 0; timing_uncertain_ = true; }
        }
        else { interval_count_ = interval_cursor_ = 0; timing_uncertain_ = last_ != Clock::time_point{}; }
        last_ = a.at; last_index_ = a.index;
        auto next = a.end_index();
        uint64_t count = 0; active_.clear();
        if (rows_) for (auto const& [disk, counts] : *rows_)
            for (auto i = a.index + 1; i < counts.size() && i <= next; ++i)
                if (counts[i])
                {
                    if (i < next) { next = i; count = 0; active_.clear(); }
                    active_.push_back(disk); count += counts[i]; break;
                }
        governor.forecast_farming(reader, a.at, count ? next % a.total : 0, a.period, deadline, count, active_,
            timing_uncertain_ ? std::nullopt : std::optional(spacing), jitter, count ? next - a.index : 1, a.index, rows_);
    }
};
} // namespace group_grow::farm
