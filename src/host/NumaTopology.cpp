#include "host/NumaTopology.hpp"
#include "host/HostCgroup.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string_view>
#include <thread>

// sched_setaffinity / cpu_set_t are Linux-specific, and so is the sysfs the
// enumeration reads. The rest of the file is portable by construction: on a
// host without /sys/devices/system/node the reads come back empty and
// host_numa_nodes() reports one node meaning "the machine", which is exactly
// the right answer for a platform we cannot pin on. Windows is a supported
// build target (see the _WIN32 branches in GpuBufferPool.cpp), so only the
// affinity call is walled off — not the header, and not the callers.
#ifndef _WIN32
#include <sched.h>
#else
#include "host/GroupHarvesterProfile.hpp"
#endif

namespace pos2gpu {

namespace {

// Read a whole sysfs file. They are small, and absent files are the normal way
// sysfs says "this host has no such thing" — so a miss is empty, not an error.
std::string read_sysfs(std::string const& path)
{
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

}  // namespace

std::vector<int> parse_cpu_list(std::string const& text)
{
    std::vector<int> out;
    std::size_t      start = 0;
    while (start < text.size()) {
        std::size_t const comma = text.find(',', start);
        std::string const tok =
            text.substr(start, comma == std::string::npos ? std::string::npos
                                                          : comma - start);
        if (!tok.empty()) {
            // "3" or "0-15". Anything else is sysfs speaking a dialect we do not
            // know, and guessing at it would produce a mask rather than an error
            // — so an unparsable token contributes nothing.
            std::size_t const dash = tok.find('-');
            char*             endp = nullptr;
            if (dash == std::string::npos) {
                long const v = std::strtol(tok.c_str(), &endp, 10);
                if (endp != tok.c_str() && *endp == '\0' && v >= 0) {
                    out.push_back(static_cast<int>(v));
                }
            } else {
                std::string const lo_s = tok.substr(0, dash);
                std::string const hi_s = tok.substr(dash + 1);
                char*             endp2 = nullptr;
                long const lo = std::strtol(lo_s.c_str(), &endp, 10);
                long const hi = std::strtol(hi_s.c_str(), &endp2, 10);
                bool const ok = endp != lo_s.c_str() && *endp == '\0'
                                && endp2 != hi_s.c_str() && *endp2 == '\0'
                                && lo >= 0 && hi >= lo;
                if (ok) {
                    for (long v = lo; v <= hi; ++v) out.push_back(static_cast<int>(v));
                }
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::string format_cpu_list(std::vector<int> const& cpus)
{
    if (cpus.empty()) return {};

    std::vector<int> s(cpus);
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());

    std::string out;
    for (std::size_t i = 0; i < s.size();) {
        // Extend while the ids stay consecutive; that run becomes "lo-hi".
        std::size_t j = i;
        while (j + 1 < s.size() && s[j + 1] == s[j] + 1) ++j;
        if (!out.empty()) out += ',';
        out += std::to_string(s[i]);
        // A run of exactly two ("4-5") is no shorter than listing them, but a
        // single id must not become "4-4".
        if (j > i) {
            out += '-';
            out += std::to_string(s[j]);
        }
        i = j + 1;
    }
    return out;
}

std::vector<NumaNode> host_numa_nodes()
{
    std::vector<NumaNode> nodes;

    // "0" on a single-node host, "0-1" or "0,2" on bigger ones. Absent on
    // kernels built without NUMA, which is a legitimate answer, not a failure.
    auto const online = parse_cpu_list(read_sysfs("/sys/devices/system/node/online"));
    for (int id : online) {
        auto const cpus = parse_cpu_list(read_sysfs(
            "/sys/devices/system/node/node" + std::to_string(id) + "/cpulist"));
        // A node with no CPUs is real (CXL / memory-only nodes) and cannot host
        // a worker, so it is not a node for our purposes.
        if (!cpus.empty()) nodes.push_back(NumaNode{id, cpus});
    }

    if (nodes.empty()) {
        // No NUMA sysfs: one node that is the whole machine. Its cpu list stays
        // EMPTY rather than 0..hardware_concurrency()-1 — an empty list means
        // "do not pin", and inventing a mask from a CPU count we did not read
        // from the kernel is how you pin a worker to CPUs that aren't there
        // (offline cores, or a cgroup that already narrowed us).
        nodes.push_back(NumaNode{0, {}});
    }
    return nodes;
}

std::vector<NumaNode> available_numa_nodes()
{
    auto nodes = host_numa_nodes();
    auto const inherited = current_thread_cpus();
    if (!inherited.empty())
    {
        for (auto& node : nodes)
        {
            if (node.cpus.empty()) node.cpus = inherited;
            else std::erase_if(node.cpus, [&](int cpu) { return !std::binary_search(inherited.begin(), inherited.end(), cpu); });
        }
        std::erase_if(nodes, [](auto const& node) { return node.cpus.empty(); });
    }
    return nodes;
}

static bool set_thread_cpus(std::vector<int> const& cpus)
{
    if (cpus.empty()) return false;

#ifdef _WIN32
    // No affinity here yet. Returning false is honest — the caller logs that it
    // is running unpinned and carries on, which is the same graceful path a
    // Linux host takes when sched_setaffinity is refused. Windows would need
    // SetThreadGroupAffinity + processor groups, and none of the multi-socket
    // measurement this exists for has happened on Windows.
    (void)cpus;
    return false;
#else
    int const last = *std::max_element(cpus.begin(), cpus.end());
    if (last < 0) return false;
    size_t const count = size_t(last) + 1;
    auto* mask = CPU_ALLOC(count);
    if (!mask) return false;
    auto const bytes = CPU_ALLOC_SIZE(count);
    CPU_ZERO_S(bytes, mask);
    for (int c : cpus) if (c >= 0) CPU_SET_S(c, bytes, mask);
    // Linux copies this thread's mask to the native generator's child lanes.
    bool const pinned = ::sched_setaffinity(0, bytes, mask) == 0;
    CPU_FREE(mask);
    return pinned;
#endif
}

std::vector<int> current_thread_cpus()
{
    std::vector<int> out;
#ifndef _WIN32
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) != 0) {
        // A kernel mask larger than cpu_set_t returns EINVAL. procfs exposes
        // the same per-thread mask without a fixed processor limit.
        std::ifstream status("/proc/thread-self/status");
        std::string line;
        while (std::getline(status, line)) {
            constexpr std::string_view field = "Cpus_allowed_list:";
            if (line.starts_with(field)) return parse_cpu_list(line.substr(field.size()));
        }
        return out;
    }
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &set)) out.push_back(c);
    }
#endif
    return out;
}

bool pin_thread_to_cpus(std::vector<int> const& cpus)
{
    auto allowed = current_thread_cpus();
    std::erase_if(allowed, [&](int cpu) { return std::find(cpus.begin(), cpus.end(), cpu) == cpus.end(); });
    return set_thread_cpus(allowed);
}

std::vector<int> physical_core_cpus(std::vector<int> const& allowed,
                                    std::function<std::vector<int>(int)> const& siblings)
{
    std::set<int> seen;
    std::vector<int> cores;
    for (int cpu : allowed) {
        if (seen.contains(cpu)) continue;
        auto const group = siblings(cpu);
        if (!std::binary_search(group.begin(), group.end(), cpu)) return {};
        cores.push_back(cpu);
        seen.insert(group.begin(), group.end());
    }
    return cores;
}

std::vector<int> physical_core_cpus(std::vector<int> const& allowed)
{
    if (allowed.size() < 2 || read_sysfs("/sys/devices/system/cpu/smt/active") == "0") return allowed;
    return physical_core_cpus(allowed, [](int cpu) {
        return parse_cpu_list(read_sysfs("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                                         "/topology/thread_siblings_list"));
    });
}

unsigned available_cpu_threads()
{
#ifdef _WIN32
    return group_grow::profile_detail::logical_cpus();
#else
    auto const cpus = current_thread_cpus();
    return group_grow::profile_detail::cgroup_cpu_limit(cpus.empty() ? std::thread::hardware_concurrency() : unsigned(cpus.size()));
#endif
}

ScopedThreadAffinity::ScopedThreadAffinity()
    : saved_(current_thread_cpus())
{
    // An empty mask is not something the kernel reports, but if it somehow did,
    // restoring it would pin the thread to nothing. Treat it as "no snapshot"
    // and leave the mask alone on the way out.
    valid_ = !saved_.empty();
}

ScopedThreadAffinity::~ScopedThreadAffinity()
{
    if (valid_) set_thread_cpus(saved_);
}

}  // namespace pos2gpu
