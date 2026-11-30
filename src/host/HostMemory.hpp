#pragma once
#include "host/HostCgroup.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#ifdef __linux__
#include <sys/resource.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace group_grow::profile_detail
{
struct HostMemoryBound { uint64_t capacity = 0, available = 0; };
#ifdef _WIN32
struct WindowsJobMemory
{
    uint64_t process_limit = 0, job_limit = 0, job_available = 0;
};
inline std::optional<WindowsJobMemory> windows_job_memory()
{
    WindowsJobMemory limits;
    auto const process = ::GetCurrentProcess();
    BOOL in_job = FALSE;
    if (!::IsProcessInJob(process, nullptr, &in_job)) return {};
    if (!in_job) return limits;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION job{};
    if (!::QueryInformationJobObject(nullptr, JobObjectExtendedLimitInformation, &job, sizeof(job), nullptr)) return {};
    if (job.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) limits.process_limit = job.ProcessMemoryLimit;
    if (job.BasicLimitInformation.LimitFlags & JOB_OBJECT_LIMIT_JOB_MEMORY)
    {
        limits.job_limit = job.JobMemoryLimit;
        // AvailableCommit includes all processes charged to this job.
        APP_MEMORY_INFORMATION app{};
        if (::GetProcessInformation(process, ProcessAppMemoryInfo, &app, sizeof(app)))
            limits.job_available = std::min(limits.job_limit, uint64_t(app.AvailableCommit));
    }
    return limits;
}

// Windows reports only the immediate job. Carry observable restrictions into
// each supervisor job we create before the child sizes its own allocations.
inline bool inherit_windows_job_memory(JOBOBJECT_EXTENDED_LIMIT_INFORMATION& child, uint64_t existing_commit = 0)
{
    auto const parent = windows_job_memory();
    if (!parent) return false;
    auto& flags = child.BasicLimitInformation.LimitFlags;
    if (parent->process_limit)
    {
        child.ProcessMemoryLimit = flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY
            ? std::min(child.ProcessMemoryLimit, SIZE_T(parent->process_limit)) : SIZE_T(parent->process_limit);
        flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    }
    if (parent->job_limit)
    {
        auto const room = parent->job_available + std::min(existing_commit, parent->job_limit - parent->job_available);
        if (!room) return false;
        child.JobMemoryLimit = flags & JOB_OBJECT_LIMIT_JOB_MEMORY
            ? std::min(child.JobMemoryLimit, SIZE_T(room)) : SIZE_T(room);
        flags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
    }
    return true;
}
#endif
#ifdef __linux__
inline std::optional<uint64_t> linux_address_space_bytes()
{
    std::ifstream input("/proc/self/statm");
    uint64_t pages = 0;
    long const page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0 || !(input >> pages) || pages > UINT64_MAX / uint64_t(page)) return {};
    return pages * uint64_t(page);
}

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
    if (!::GlobalMemoryStatusEx(&memory)) return result;
    result = {memory.ullTotalPhys, memory.ullAvailPhys};
    if (!process_limits) return result;
    result.capacity = std::min(result.capacity, uint64_t(memory.ullTotalPageFile));
    result.available = std::min({result.capacity, result.available, uint64_t(memory.ullAvailPageFile),
        uint64_t(memory.ullAvailVirtual)});

    auto const job = windows_job_memory();
    if (!job) return {};
    if (job->job_limit)
    {
        result.capacity = std::min(result.capacity, job->job_limit);
        result.available = std::min(result.available, job->job_available);
    }
    if (job->process_limit)
    {
        result.capacity = std::min(result.capacity, job->process_limit);
        PROCESS_MEMORY_COUNTERS_EX usage{};
        result.available = ::K32GetProcessMemoryInfo(::GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&usage), sizeof(usage))
            ? std::min(result.available, job->process_limit - std::min(job->process_limit, uint64_t(usage.PrivateUsage))) : 0;
    }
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
    if (!process_limits) return result;
    visit_cgroup_ancestors("memory", [&](auto const& directory, bool unified) {
        tighten_memory_bound(result, directory, unified);
    });
    struct rlimit address_space{};
    if (::getrlimit(RLIMIT_AS, &address_space)) { result.available = 0; return result; }
    if (address_space.rlim_cur != RLIM_INFINITY)
    {
        // File mappings and reserved virtual pages also count against RLIMIT_AS.
        auto const limit = uint64_t(address_space.rlim_cur);
        result.capacity = std::min(result.capacity, limit);
        auto const mapped = linux_address_space_bytes().value_or(limit);
        result.available = std::min(result.available, limit - std::min(limit, mapped));
    }
#endif
    return result;
}
inline uint64_t available_memory() { return memory_bound().available; }
inline uint64_t physical_memory() { return memory_bound().capacity; }
}
