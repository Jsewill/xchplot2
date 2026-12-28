#pragma once

#ifdef __linux__
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace group_grow::profile_detail
{
#ifdef __linux__
inline std::optional<uint64_t> cgroup_number(std::string const& text)
{
    uint64_t value = 0;
    auto const end = text.data() + text.size();
    auto const parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return {};
    return value;
}

inline std::optional<uint64_t> cgroup_counter(std::filesystem::path const& path)
{
    std::ifstream input(path);
    std::string text;
    return input >> text ? cgroup_number(text) : std::nullopt;
}

inline std::string cgroup_mount_path(std::string value)
{
    for (size_t at = 0; at + 3 < value.size(); ++at) if (value[at] == '\\')
    {
        auto const code = value.substr(at, 4);
        char decoded = code == "\\040" ? ' ' : code == "\\011" ? '\t' : code == "\\012" ? '\n' : code == "\\134" ? '\\' : '\0';
        if (decoded) value.replace(at, 4, 1, decoded);
    }
    return value;
}

template<class Visit>
void visit_cgroup_ancestors(std::string const& controller, std::istream& memberships, std::istream& mounts, Visit visit)
{
    std::string unified, legacy, line;
    auto const controller_name = ',' + controller + ',';
    while (std::getline(memberships, line))
    {
        auto const first = line.find(':'), second = first == line.npos ? line.npos : line.find(':', first + 1);
        if (second == line.npos) continue;
        auto const controllers = ',' + line.substr(first + 1, second - first - 1) + ',';
        if (line.starts_with("0::")) unified = line.substr(second + 1);
        if (controllers.find(controller_name) != controllers.npos) legacy = line.substr(second + 1);
    }
    while (std::getline(mounts, line))
    {
        auto const separator = line.find(" - cgroup");
        if (separator == line.npos) continue;
        std::istringstream fields(line.substr(0, separator)), system(line.substr(separator + 3));
        std::string id, parent, device, root, mount, type, source, options;
        if (!(fields >> id >> parent >> device >> root >> mount) || !(system >> type >> source >> options)) continue;
        bool const current = type == "cgroup2";
        if (!current && !(type == "cgroup" && (',' + options + ',').find(controller_name) != std::string::npos)) continue;
        std::filesystem::path const member(current ? unified : legacy);
        if (!member.is_absolute() || std::find(member.begin(), member.end(), "..") != member.end()) continue;
        auto const mount_path = std::filesystem::path(cgroup_mount_path(mount)).lexically_normal();
        auto const root_path = std::filesystem::path(cgroup_mount_path(root)).lexically_normal();
        auto relative = member.lexically_relative(root_path);
        if (relative.empty() || *relative.begin() == "..")
        {
            // A namespace can report membership relative to its own root while a bind
            // mount still names the host subtree. Distinguish it from unrelated mounts.
            relative = member.relative_path();
            auto const candidate = mount_path / relative;
            std::ifstream tasks(candidate / (current ? "cgroup.threads" : "tasks"));
            long tid;
            auto const self = ::syscall(SYS_gettid);
            while (tasks >> tid && tid != self) {}
            if (!tasks) continue;
        }
        auto directory = relative.empty() || relative == "." ? mount_path : mount_path / relative;
        for (;; directory = directory.parent_path())
        {
            visit(directory, current);
            if (directory == mount_path) break;
        }
    }
}

template<class Visit>
void visit_cgroup_ancestors(std::string const& controller, Visit visit)
{
    std::ifstream memberships("/proc/thread-self/cgroup"), mounts("/proc/self/mountinfo");
    if (!memberships) memberships.open("/proc/self/cgroup");
    visit_cgroup_ancestors(controller, memberships, mounts, visit);
}

struct CgroupCpuQuota { uint64_t quota_us, period_us; };

inline std::optional<CgroupCpuQuota> cgroup_cpu_quota(std::filesystem::path const& directory, bool unified)
{
    std::optional<uint64_t> quota, period;
    if (unified)
    {
        std::ifstream input(directory / "cpu.max");
        std::string q, p;
        if (input >> q >> p) { quota = cgroup_number(q); period = cgroup_number(p); }
    }
    else
    {
        quota = cgroup_counter(directory / "cpu.cfs_quota_us");
        period = cgroup_counter(directory / "cpu.cfs_period_us");
    }
    if (!quota || !period || !*quota || !*period) return {};
    return CgroupCpuQuota{*quota, *period};
}

inline unsigned cgroup_cpu_lanes(std::filesystem::path const& directory, bool unified, unsigned inherited,
    double* cpu_allowance = nullptr)
{
    auto const quota = cgroup_cpu_quota(directory, unified);
    if (!quota) return inherited;
    if (cpu_allowance) *cpu_allowance = std::min(*cpu_allowance, double(quota->quota_us) / quota->period_us);
    // Offers and thread budgets are whole lanes. A sub-CPU allocation can
    // still make progress on one throttled lane.
    return unsigned(std::min<uint64_t>(inherited, std::max<uint64_t>(1, quota->quota_us / quota->period_us)));
}

struct CgroupCpuCounters
{
    std::optional<uint64_t> usage_ns, throttled_periods;
};
inline CgroupCpuCounters cgroup_cpu_counters(std::filesystem::path const& directory, bool unified)
{
    CgroupCpuCounters counts;
    if (!unified) counts.usage_ns = cgroup_counter(directory / "cpuacct.usage");
    std::ifstream stats(directory / "cpu.stat");
    std::string name; uint64_t value;
    while (stats >> name >> value)
    {
        if (name == "usage_usec" && value <= UINT64_MAX / 1000) counts.usage_ns = value * 1000;
        if (name == "nr_throttled") counts.throttled_periods = value;
    }
    return counts;
}

// CPU quotas apply to all descendants, even those running outside this
// process's affinity mask. Evaluate each finite ancestor independently.
struct CgroupCpuWindow
{
    using Clock = std::chrono::steady_clock;
    Clock::time_point at{}, seen{};
    CgroupCpuQuota quota{};
    CgroupCpuCounters counts;
    std::optional<uint64_t> own_after;
    unsigned active = 0, lanes = 0;
    std::optional<unsigned> busy_permille;

    void observe(Clock::time_point now, CgroupCpuQuota limit, CgroupCpuCounters current,
        std::optional<uint64_t> own_before, std::optional<uint64_t> own_end, unsigned active_now)
    {
        seen = now;
        auto const elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - at).count();
        // Stacked cgroup mounts can expose the same directory twice in
        // one scan. Keep the first observation for the whole sample period.
        bool const continuous = quota.quota_us == limit.quota_us && quota.period_us == limit.period_us &&
            elapsed_ns >= 0 && elapsed_ns <= 5000000000LL;
        if (continuous && uint64_t(elapsed_ns) / 1000 < std::max<uint64_t>(50000, limit.period_us)) return;
        lanes = 0; busy_permille.reset();
        auto const rate = static_cast<long double>(limit.quota_us) / limit.period_us;
        auto const whole = unsigned(std::clamp(rate, 1.0L, static_cast<long double>(UINT32_MAX)));
        if (continuous && counts.usage_ns && current.usage_ns && *current.usage_ns >= *counts.usage_ns)
        {
            auto const used = *current.usage_ns - *counts.usage_ns;
            auto own = own_before && own_after && *own_before >= *own_after ? *own_before - *own_after : 0;
            auto const own_lanes = std::min(active, active_now);
            auto const credit = std::min(static_cast<long double>(std::min(used, own)), own_lanes * static_cast<long double>(elapsed_ns));
            auto const foreign = (used - credit) / elapsed_ns;
            busy_permille = unsigned(std::ceil(std::clamp(foreign / rate, 0.0L, 1.0L) * 1000));
            // A whole lane tolerates the same 10% background activity as the
            // idle policy. For a fractional quota the one lane runs throttled.
            auto const free_lanes = std::max(0.0L, rate - foreign) / std::min(1.0L, rate);
            lanes = unsigned(std::min(static_cast<long double>(whole), free_lanes + 0.1L));
        }
        else if (continuous && !current.usage_ns && !counts.usage_ns && current.throttled_periods &&
                 counts.throttled_periods && *current.throttled_periods == *counts.throttled_periods)
        {
            // A separate v1 cpuacct hierarchy cannot establish this group's
            // usage. An unthrottled interval supports probing one lane.
            lanes = 1;
        }
        quota = limit; counts = current; at = now; own_after = own_end; active = active_now;
    }
};

class CgroupCpuPressure
{
    std::map<std::filesystem::path, CgroupCpuWindow> windows_;
    static bool process_shares_membership()
    {
        // Legacy and threaded controllers can put each thread in a different
        // group. Credit the process clock only when every thread shares the
        // sampler's membership. Other controllers may make this conservative.
        auto membership = [](std::filesystem::path const& path) {
            std::ifstream input(path);
            return std::string(std::istreambuf_iterator<char>(input), {});
        };
        auto const scope = membership("/proc/thread-self/cgroup");
        if (scope.empty()) return false;
        std::error_code error;
        std::filesystem::directory_iterator it("/proc/self/task", error), end;
        for (; !error && it != end; it.increment(error))
            if (membership(it->path() / "cgroup") != scope) return false;
        return !error;
    }
public:
    void tighten(unsigned& lanes, std::optional<uint64_t>& busy_permille, unsigned active)
    {
        auto const now = CgroupCpuWindow::Clock::now();
        std::optional<bool> shared_membership;
        auto own_time = []() -> std::optional<uint64_t> {
            timespec value{};
            if (::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &value) != 0) return {};
            return uint64_t(value.tv_sec) * 1000000000 + uint64_t(value.tv_nsec);
        };
        visit_cgroup_ancestors("cpu", [&](auto const& directory, bool unified) {
            auto const quota = cgroup_cpu_quota(directory, unified);
            if (!quota) return;
            std::string type;
            bool credit = active;
            if (active && !(unified && std::ifstream(directory / "cgroup.type") >> type && type == "domain"))
            {
                if (!shared_membership) shared_membership = process_shares_membership();
                credit = *shared_membership;
            }
            auto const before = credit ? own_time() : std::nullopt;
            auto const counters = cgroup_cpu_counters(directory, unified);
            auto const after = credit ? own_time() : std::nullopt;
            auto& window = windows_[directory];
            window.observe(now, *quota, counters, before, after, active);
            lanes = std::min(lanes, window.lanes);
            // An unmeasured quota cannot establish that the CPU is idle.
            // Preserve that distinction from a measured, saturated quota.
            if (!window.busy_permille) busy_permille.reset();
            else if (busy_permille) *busy_permille = std::max<uint64_t>(*busy_permille, *window.busy_permille);
        });
        std::erase_if(windows_, [&](auto const& item) { return item.second.seen != now; });
    }
};
#endif

inline unsigned cgroup_cpu_limit(unsigned lanes, double* cpu_allowance = nullptr)
{
    if (cpu_allowance) *cpu_allowance = lanes;
#ifdef __linux__
    visit_cgroup_ancestors("cpu", [&](auto const& directory, bool unified) {
        lanes = cgroup_cpu_lanes(directory, unified, lanes, cpu_allowance);
    });
#endif
    return lanes;
}
}
