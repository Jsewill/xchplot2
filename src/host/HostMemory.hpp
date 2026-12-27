#pragma once
#include "host/HostCgroup.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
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
struct HostMemoryBound
{
    uint64_t capacity = 0, available = 0;
    bool observed = false, reclaim_limited = false;
};

inline uint64_t darwin_mach_available_pages(uint32_t free_count, uint32_t purgeable, uint32_t inactive, uint32_t cleaned)
{
    // Mach's free_count includes speculative pages. Mach counts cleaned
    // pages as inactive, and those pages can also be purgeable.
    return uint64_t(free_count) + std::max(purgeable, std::min(inactive, cleaned));
}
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

inline std::optional<uint64_t> linux_status_bytes(std::string const& path, std::string_view field)
{
    std::ifstream input(path);
    std::string key;
    while (input >> key)
    {
        if (key == field)
        {
            std::string line, unit, extra;
            std::getline(input, line);
            std::istringstream fields(line);
            uint64_t kib = 0;
            if (fields >> kib >> unit && unit == "kB" && !(fields >> extra) && kib <= UINT64_MAX / 1024) return kib * 1024;
            return {};
        }
        input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return {};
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
    // A systemd slice can start reclaiming memory even with an unlimited
    // hard cap. Size new work below that boundary without reducing capacity.
    auto const high = unified ? cgroup_counter(directory / "memory.high") : std::nullopt;
    if (!limit && !high) return;
    if (limit) bound.capacity = std::min(bound.capacity, *limit);
    auto const target = std::min(limit.value_or(UINT64_MAX), high.value_or(UINT64_MAX));
    auto const usage = directory / (unified ? "memory.current" : "memory.usage_in_bytes");
    auto const before = cgroup_counter(usage);
    auto const clean = clean_inactive_file(directory, unified);
    auto const after = cgroup_counter(usage);
    if (!before || !after) { bound.available = 0; bound.reclaim_limited = false; return; }
    auto const charged = std::max(*before, *after) - std::min({clean, *before, *after});
    auto const available = target - std::min(target, charged);
    if (available < bound.available) {
        bound.available = available;
        bound.reclaim_limited = target < limit.value_or(UINT64_MAX);
    }
}
#endif

// Peak for this executable. Treat unavailable telemetry as zero so collecting
// the final metrics cannot turn a successful publication into a failed job.
inline uint64_t peak_resident_bytes()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS usage{};
    return ::K32GetProcessMemoryInfo(::GetCurrentProcess(), &usage, sizeof(usage)) ? usage.PeakWorkingSetSize : 0;
#else
#ifdef __linux__
    // getrusage can include a launcher's pre-exec peak. VmHWM belongs to
    // the current address space, as in the external benchmark sampler.
    if (auto const peak = linux_status_bytes("/proc/self/status", "VmHWM:"); peak && *peak) return *peak;
#endif
    struct rusage usage{};
    if (::getrusage(RUSAGE_SELF, &usage) != 0 || usage.ru_maxrss <= 0) return 0;
#ifdef __APPLE__
    return uint64_t(usage.ru_maxrss);
#else
    auto const kib = uint64_t(usage.ru_maxrss);
    return kib <= UINT64_MAX / 1024 ? kib * 1024 : 0;
#endif
#endif
}

inline HostMemoryBound memory_bound([[maybe_unused]] bool process_limits = true)
{
    HostMemoryBound result;
#ifdef _WIN32
    MEMORYSTATUSEX memory{}; memory.dwLength = sizeof(memory);
    if (!::GlobalMemoryStatusEx(&memory)) return result;
    result = {memory.ullTotalPhys, memory.ullAvailPhys, true};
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
#elif defined(__APPLE__)
    size_t size = sizeof(result.capacity);
    if (::sysctlbyname("hw.memsize", &result.capacity, &size, nullptr, 0) || size != sizeof(result.capacity)) return {};
    auto const page = vm_kernel_page_size;
    if (!page || page > result.capacity) return {};
    auto const host = ::mach_host_self();
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    auto const status = ::host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    ::mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) return {};
    uint32_t cleaned = 0;
    size = sizeof(cleaned);
    if (::sysctlbyname("vm.page_cleaned_count", &cleaned, &size, nullptr, 0) || size != sizeof(cleaned)) cleaned = 0;
    auto const available = darwin_mach_available_pages(vm.free_count, vm.purgeable_count, vm.inactive_count, cleaned);
    result.available = std::min(result.capacity / page, available) * page;
    result.observed = true;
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
    result.observed = result.capacity != 0;
    if (!process_limits) return result;
    auto apply_process_limit = [&](auto resource, auto usage) {
        struct rlimit bound{};
        if (::getrlimit(resource, &bound)) { result.available = 0; return; }
        if (bound.rlim_cur == RLIM_INFINITY) return;
        long const page = ::sysconf(_SC_PAGESIZE);
        if (page <= 0) { result.available = 0; return; }
        auto const limit = uint64_t(bound.rlim_cur) - uint64_t(bound.rlim_cur) % uint64_t(page);
        result.capacity = std::min(result.capacity, limit);
        auto const used = usage().value_or(limit);
        result.available = std::min(result.available, limit - std::min(limit, used));
    };
    // RLIMIT_AS charges every mapping. RLIMIT_DATA charges the process's
    // writable private data mappings, including plot buffers before first touch.
    apply_process_limit(RLIMIT_AS, linux_address_space_bytes);
    apply_process_limit(RLIMIT_DATA, [] { return linux_status_bytes("/proc/self/status", "VmData:"); });
    visit_cgroup_ancestors("memory", [&](auto const& directory, bool unified) {
        tighten_memory_bound(result, directory, unified);
    });
#endif
    return result;
}
inline uint64_t available_memory() { return memory_bound().available; }
inline uint64_t physical_memory() { return memory_bound().capacity; }
}
