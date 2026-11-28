#pragma once
#include "host/HostCgroup.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace group_grow::profile_detail
{
struct HostMemoryBound { uint64_t capacity = 0, available = 0; };
#ifdef __linux__
inline uint64_t clean_inactive_file(std::filesystem::path const& directory, bool unified)
{
    // The inactive file LRU excludes swap-backed shmem and unevictable pages.
    // Dirty and writeback counters can include active pages too. Discount both
    // in full to avoid counting memory that needs I/O before it can be reused.
    bool const totals = !unified && cgroup_counter(directory / "memory.use_hierarchy").value_or(1) != 0;
    auto const inactive_key = totals ? "total_inactive_file" : "inactive_file";
    auto const dirty_key = unified ? "file_dirty" : totals ? "total_dirty" : "dirty";
    auto const writeback_key = unified ? "file_writeback" : totals ? "total_writeback" : "writeback";
    std::optional<uint64_t> inactive, dirty, writeback;
    std::ifstream stats(directory / "memory.stat");
    std::string key, text;
    while (stats >> key >> text)
    {
        if (key == inactive_key) inactive = cgroup_number(text);
        else if (key == dirty_key) dirty = cgroup_number(text);
        else if (key == writeback_key) writeback = cgroup_number(text);
        if (inactive && dirty && writeback) break;
    }
    if (!inactive || !dirty || !writeback) return 0;
    auto const clean = *inactive - std::min(*inactive, *dirty);
    return clean - std::min(clean, *writeback);
}
inline void tighten_memory_bound(HostMemoryBound& bound, std::filesystem::path const& directory, bool unified)
{
    auto const limit = cgroup_counter(directory / (unified ? "memory.max" : "memory.limit_in_bytes"));
    if (!limit) return;
    bound.capacity = std::min(bound.capacity, *limit);
    auto const usage = directory / (unified ? "memory.current" : "memory.usage_in_bytes");
    auto const before = cgroup_counter(usage);
    auto const clean = clean_inactive_file(directory, unified);
    auto const after = cgroup_counter(usage);
    if (!before || !after) { bound.available = 0; return; }
    auto const charged = std::max(*before, *after) - std::min({clean, *before, *after});
    bound.available = std::min(bound.available, *limit - std::min(*limit, charged));
}
#endif
inline HostMemoryBound memory_bound([[maybe_unused]] bool process_limits = true)
{
    HostMemoryBound result;
#ifdef _WIN32
    MEMORYSTATUSEX memory{}; memory.dwLength = sizeof(memory);
    if (::GlobalMemoryStatusEx(&memory)) result = {memory.ullTotalPhys, memory.ullAvailPhys};
#elif defined(__linux__)
    std::ifstream in("/proc/meminfo"); std::string key, unit; uint64_t value;
    while (in >> key >> value >> unit)
    {
        if (value <= UINT64_MAX / 1024)
        {
            if (key == "MemTotal:") result.capacity = value * 1024;
            if (key == "MemAvailable:") result.available = value * 1024;
        }
        if (result.capacity && result.available) break;
    }
    if (process_limits)
        visit_cgroup_ancestors("memory", [&](auto const& directory, bool unified) {
            tighten_memory_bound(result, directory, unified);
        });
#endif
    return result;
}
inline uint64_t available_memory() { return memory_bound().available; }
inline uint64_t physical_memory() { return memory_bound().capacity; }
}
