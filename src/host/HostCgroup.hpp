#pragma once

#ifdef __linux__
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <sys/syscall.h>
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

inline unsigned cgroup_cpu_lanes(std::filesystem::path const& directory, bool unified, unsigned inherited)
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
    if (!quota || !period || !*quota || !*period) return inherited;
    // Offers and thread budgets are whole lanes. A sub-CPU allocation can
    // still make progress on one throttled lane.
    return unsigned(std::min<uint64_t>(inherited, std::max<uint64_t>(1, *quota / *period)));
}
#endif

inline unsigned cgroup_cpu_limit(unsigned lanes)
{
#ifdef __linux__
    visit_cgroup_ancestors("cpu", [&](auto const& directory, bool unified) {
        lanes = cgroup_cpu_lanes(directory, unified, lanes);
    });
#endif
    return lanes;
}
}
