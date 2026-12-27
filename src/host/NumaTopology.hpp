// NumaTopology.hpp — host NUMA node enumeration and per-node thread affinity.
//
// Allocate a worker's tables on its selected NUMA node and size the native
// CPU generator to its effective affinity mask. Each lane inherits the mask.
// Deliberately free of GPU / SYCL headers, and the parsing is split out from
// the syscalls, so the cpulist grammar is unit-testable on synthetic input
// without a multi-socket host to run on (tools/parity/numa_topology_test.cpp).

#pragma once

#include <functional>
#include <string>
#include <vector>
#ifdef __linux__
#include <cerrno>
#include <climits>
#include <memory>
#include <sched.h>
#endif

namespace pos2gpu {

#ifdef __linux__
// The kernel checks the width of its own mask, even for a thread confined
// to a single low-numbered CPU. Keep the usual mask on the stack and grow
// it only when sched_getaffinity reports that the buffer is too small.
class LinuxCpuMask {
    struct Free { void operator()(cpu_set_t* mask) const { CPU_FREE(mask); } };
    cpu_set_t local_{};
    std::unique_ptr<cpu_set_t, Free> wide_;
    int width_ = CPU_SETSIZE;
public:
    int width() const { return width_; }
    size_t bytes() const { return CPU_ALLOC_SIZE(width_); }
    cpu_set_t* data() { return wide_ ? wide_.get() : &local_; }
    cpu_set_t const* data() const { return wide_ ? wide_.get() : &local_; }
    bool reset(int width)
    {
        if (width > width_) {
            auto* mask = CPU_ALLOC(width);
            if (!mask) return false;
            wide_.reset(mask);
            width_ = width;
        }
        CPU_ZERO_S(bytes(), data());
        return true;
    }
    bool read(pid_t thread = 0)
    {
        while (::sched_getaffinity(thread, bytes(), data()) != 0)
            if (errno != EINVAL || width_ > INT_MAX / 2 || !reset(width_ * 2)) return false;
        return true;
    }
    bool apply() const { return ::sched_setaffinity(0, bytes(), data()) == 0; }
    unsigned count() const { return CPU_COUNT_S(bytes(), data()); }
    bool contains(int cpu) const { return CPU_ISSET_S(cpu, bytes(), data()); }
    void add(int cpu) { CPU_SET_S(cpu, bytes(), data()); }
    bool operator==(LinuxCpuMask const& other) const
    { return bytes() == other.bytes() && CPU_EQUAL_S(bytes(), data(), other.data()); }
    void keep(unsigned lanes, bool highest = false)
    {
        for (int i = 0; i < width_; ++i) {
            int const cpu = highest ? width_ - 1 - i : i;
            if (!contains(cpu)) continue;
            if (lanes) --lanes;
            else CPU_CLR_S(cpu, bytes(), data());
        }
    }
};
#endif

struct NumaNode {
    int              node_id = 0;
    std::vector<int> cpus;  // logical CPU ids, ascending
};

// Parse a Linux cpulist ("0-15,32", "3", "") into ascending CPU ids.
//
// Split out from the sysfs read purely so it can be tested: this grammar is the
// part that can silently produce a plausible-but-wrong mask, and a wrong mask
// pins a worker to the wrong cores rather than failing.
std::vector<int> parse_cpu_list(std::string const& text);

// Render CPU ids back into the Linux cpulist form ("0-15,32"). The inverse of
// parse_cpu_list, and round-tripped against it in the tests.
//
// This exists so a pin can be REPORTED rather than trusted. A worker's label
// says which node it was ASKED to run on; only reading the mask back out of the
// kernel says where it may actually run — and the two diverge exactly when
// something is wrong, which is when it matters. Printing an ascending id list
// raw would be 32+ numbers a line, so collapse the runs.
std::string format_cpu_list(std::vector<int> const& cpus);

// Online NUMA nodes and their CPUs, read from /sys/devices/system/node/.
//
// Never returns empty: a host with no NUMA sysfs at all (a kernel built without
// CONFIG_NUMA) yields ONE node with an EMPTY cpu list, meaning "the machine,
// don't pin". Callers therefore do not special-case "no NUMA".
//
// Note that a single-socket host with CONFIG_NUMA — the common case, and every
// rig this was tuned on — is NOT that case: it reports one node that lists all
// its cpus (verified: `online` = "0", `node0/cpulist` = "0-31"). An empty cpu
// list is rarer than "single-node" and the two must not be conflated.
std::vector<NumaNode> host_numa_nodes();
// Restrict each node to CPUs available to the calling process.
std::vector<NumaNode> available_numa_nodes();

// Confine the CALLING thread to `cpus` — and, because Linux copies the affinity
// mask into children at clone(), everything that thread goes on to spawn. Same
// inheritance trick nice_current_thread() relies on, so it must be called on
// the worker thread before it starts the CPU generator.
//
// This sets CPU affinity only, and that is deliberate: Linux's default memory
// policy is first-touch, so pages land on the node of the thread that first
// writes them. Pinning BEFORE the working set is allocated therefore places it
// node-locally without an explicit mbind()/set_mempolicy() — which is the whole
// point, and also why the call has to come this early rather than merely before
// the hot loop. (Corollary: the RAM gate in BatchPlotter is host-wide, while the
// memory a pinned worker actually consumes comes from ITS node. Workers are
// handed out round-robin so the two track each other on a symmetric box; on an
// asymmetric one, or one where another tenant has filled a node, a node could
// be oversubscribed while the host-wide figure still looks fine.)
//
// Returns false if the mask could not be set (empty list, sched_setaffinity
// refused, or a platform with no affinity call); callers should carry on
// unpinned rather than fail the plot, since an unpinned worker is slow, not
// wrong.
bool pin_thread_to_cpus(std::vector<int> const& cpus);

// The CPUs the calling thread is currently allowed to run on, ascending. Empty
// if it cannot be read (or on a platform with no affinity call), which callers
// must read as "unknown", never as "none".
std::vector<int> current_thread_cpus();
// One allowed logical CPU per physical core. Missing sibling information
// leaves the inherited mask as the only available placement.
std::vector<int> physical_core_cpus(std::vector<int> const& allowed);
std::vector<int> physical_core_cpus(std::vector<int> const& allowed,
                                    std::function<std::vector<int>(int)> const& siblings);
// Logical CPUs available for native work, including Windows process CPU sets.
unsigned available_cpu_threads();

// Puts the calling thread's affinity mask back the way it was, on scope exit.
//
// Needed because run_batch's single-worker fast path runs the slice on the
// CALLER's thread, not a worker of its own — so a lone CPU worker pinned to a
// node would leave the main thread, and every pool it later spawns (writers,
// FSE), confined to that node for the life of the process. Bench makes that
// concrete: it drives run_batch twice, and the second pass would inherit the
// first's mask.
//
// Restoring does not un-pin the plotter's fan-out, which is the point — those
// threads inherited the mask at clone() and keep it until they exit, which they
// do inside the slice. This only hands back the thread we borrowed.
//
// nice_current_thread has the same hazard and cannot do this: an unprivileged
// process may raise its nice value but never lower it. Affinity is symmetric,
// so the borrow can simply be returned.
class ScopedThreadAffinity {
public:
    ScopedThreadAffinity();   // snapshots the current mask
    ~ScopedThreadAffinity();  // restores it, if the snapshot worked

    ScopedThreadAffinity(ScopedThreadAffinity const&) = delete;
    ScopedThreadAffinity& operator=(ScopedThreadAffinity const&) = delete;

private:
    std::vector<int> saved_;
    bool             valid_ = false;
};

}  // namespace pos2gpu
