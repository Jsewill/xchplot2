// The pool owns the device tables and pinned host slots used by
// run_gpu_pipeline(). Their sizes are fixed for the plot parameters.
// A published member's host slot can be reused by the next transfer.
//
// The full pool has seven uint32 columns. At k28 a five-column pool
// can retire match inputs a section at a time. Only d_storage shrinks.
//   d_storage      — three columns for packed Xs, match keys, xbits or metadata.
//   d_pair_a       — two columns for unsorted metadata, then T3 fragments.
//   d_pair_b       — two columns for radix outputs, sorted T1 metadata or final fragments.
//   d_sort_scratch — reused for radix workspace and match indices.
//   d_counter      (8 B)      — reused uint64_t count output
//   h_pinned_t3[N] — final-fragment DMA targets. Each slot stays with
//                    its writer until the plot has finished publication.
//
// sizing() queries the selected sort backend. The same byte counts size the
// allocations and determine whether the pool fits the available device memory.

#pragma once

#include "gpu/MatchDispatch.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

namespace pos2gpu {

class SysmanPoolRelease;

std::string fmt_alloc_bytes(size_t bytes);

// Typed exception for the "pool sizing exceeds available device VRAM"
// case. Callers that want to fall back to the streaming pipeline when
// the pool does not fit should catch this specifically rather than
// string-matching a generic std::runtime_error.
struct InsufficientVramError : std::runtime_error {
    using std::runtime_error::runtime_error;
    size_t required_bytes = 0;
    size_t free_bytes     = 0;
    size_t total_bytes    = 0;
    // True when a real allocation failed rather than the gate declining up
    // front. free_bytes/total_bytes are then unset — there is no "free" figure
    // to quote, because the driver disagreed with the one we had. Callers must
    // report this case differently or they print "only 0.00 GiB free", which
    // reads as a broken probe rather than as what happened.
    bool   from_allocation = false;
};

// The streaming pipeline declined its live budget before generating any output.
struct StreamingAdmissionError : InsufficientVramError {
    using InsufficientVramError::InsufficientVramError;
    size_t available_bytes = 0;
};

struct InsufficientHostMemoryError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct GpuBufferPool {
    struct Sizing {
        uint64_t total_xs = 0, cap = 0;
        size_t storage_bytes = 0, pair_a_bytes = 0, pair_b_bytes = 0;
        size_t sort_scratch_bytes = 0, pinned_bytes = 0;
        uint64_t device_bytes() const noexcept
        { return storage_bytes + pair_a_bytes + pair_b_bytes + sort_scratch_bytes + sizeof(uint64_t); }
    };
    // Queries backend sort scratch using the current device queue. This may
    // initialize its runtime/context, but allocates no pool or pinned tables.
    static Sizing sizing(int k, bool testnet = false, int strength = 2);
    static Sizing sizing_for_budget(int k, bool testnet, int strength, uint64_t available);
    // Checks device capacity and allocates the persistent device tables.
    // T1 match columns and pinned output slots are allocated on first use.
    GpuBufferPool(int k, int strength, bool testnet, uint64_t max_device_bytes = 0);
    ~GpuBufferPool();

    GpuBufferPool(GpuBufferPool const&) = delete;
    GpuBufferPool& operator=(GpuBufferPool const&) = delete;

    // Configuration this pool was sized for — callers must match.
    int  k = 0;
    int  strength = 0;
    bool testnet = false;
    MatchRoute t2_route = MatchRoute::unmeasured;
    MatchRoute t3_route = MatchRoute::unmeasured;
    // Scratch used while comparing routes, even if both later use fused matching.
    uint64_t match_trial_bytes = 0;

    // Derived sizes (for diagnostics / assertions).
    uint64_t total_xs           = 0;
    uint64_t cap                = 0;
    size_t   storage_bytes      = 0;
    size_t   pair_a_bytes       = 0;
    size_t   pair_b_bytes       = 0;
    size_t   sort_scratch_bytes = 0;
    size_t   pinned_bytes       = 0; // per pinned buffer

    // Device buffers (void* because the same region serves multiple roles;
    // callers reinterpret_cast).
    void*     d_storage      = nullptr;
    void*     d_pair_a       = nullptr;
    void*     d_pair_b       = nullptr;
    void*     d_sort_scratch = nullptr;
    uint64_t* d_counter      = nullptr;

    // Upper bound for the final T3-fragment D2H ring. The automatic batch
    // pool grows it on demand when earlier slots are still being written.
    // Each pinned host slot is allocated on first use.
    static constexpr int kNumPinnedBuffers = 3;
    uint64_t* h_pinned_t3[kNumPinnedBuffers] = {};

    // Allocates each slot once under its own mutex. Optional callers can
    // recover an InsufficientHostMemoryError after the queue's allocation
    // errors have been attributed.
    uint64_t* ensure_pinned(int idx, bool optional = false);

    // Release an idle output slot when switching to a bounded consumer. The
    // caller must finish every host consumer and exclude concurrent slot use
    // first. A failed wait keeps the slot live. An unconfirmed driver free is
    // charged to the owning worker without a second free of the same pointer.
    void release_pinned(int idx);

    // Allocate the match columns when T1 needs them.
    // Both operations serialize access to the allocation with pair_a_mu_.
    void* ensure_pair_a();

    // The pipeline releases the columns after each member's final sort and
    // output handoff, making that VRAM available while the writer drains.
    void release_pair_a();

private:
    void release_allocations(bool partial = false) noexcept;
    std::shared_ptr<SysmanPoolRelease> sysman_release_;
    size_t free_before_pool_ = 0;
    std::mutex pinned_mu_[kNumPinnedBuffers];
    std::mutex pair_a_mu_;
};

// Free + allocatable device memory at call time. An unavailable or invalid
// driver reading fails admission. Integrated Intel readings use measured
// host free memory, bounded by physical host RAM and the runtime's allocation
// cap. --max-vram caps both fields when set.
struct DeviceMemInfo {
    size_t free_bytes  = 0;
    size_t total_bytes = 0;
    // Metal host USM and device USM draw from one physical working set.
    // Keep its measured headroom independent of the device-only --max-vram.
    std::optional<uint64_t> shared_bytes{};

    uint64_t host_budget(uint64_t worker_ram, uint64_t device_bytes) const {
        if (!shared_bytes) return worker_ram;
        auto const available = std::min(worker_ram, *shared_bytes);
        return available - std::min(available, device_bytes);
    }
    uint64_t device_budget(uint64_t worker_ram, uint64_t host_bytes) const {
        return shared_bytes ? std::min<uint64_t>(free_bytes, host_budget(worker_ram, host_bytes)) : free_bytes;
    }
};
DeviceMemInfo query_device_memory();
// The same adapter reading before applying the plotting limit.
DeviceMemInfo observed_device_memory();

// Driver-level free/total VRAM for a device ordinal, WITHOUT touching the SYCL
// queue. query_device_memory() goes through sycl_backend::queue(), which is
// thread_local — calling it from a sampler thread would construct a second
// queue (and on some backends a second context) on that thread, which is both
// wasteful and self-defeating when the thing being measured is VRAM. This is
// the probe the VRAM watchdog polls with.
//
// CPU admission reads available host RAM. A physical-space sample is
// available only for a GPU with a verified dedicated-memory counter.
//
// `physical_space` selects which number the Level Zero path reports. Default
// (false) is the ALLOCATABLE space — free clamped to what the runtime will
// actually hand out — which is what an admission decision needs. Pass true for
// DELTAS: sysman measures against physical memory, the clamp saturates at the
// top, and a difference taken from an idle baseline therefore under-reports.
// The VRAM watchdog passes true to avoid that clamping distortion.
bool device_memory_probe(int device_ordinal,
                         size_t& free_bytes,
                         size_t& total_bytes,
                         bool    physical_space = false);

// Match OpenCL adapters to a native counter using their driver-supplied identity.
bool intel_pci_memory(std::string const& pci, size_t cap, bool unified, bool physical,
                      size_t& free, size_t& total);
#ifdef XCHPLOT2_DXCORE_MEMORY
bool windows_opencl_memory(std::array<uint8_t, 8> const& luid, unsigned mask, size_t cap,
                           bool unified, bool physical, size_t resident, size_t& free, size_t& total);
#endif

// Current allocatable worker headroom, including its own confirmed resident
// device buffers when they can be reused or released. A valid zero means full.
// An explicit operator partition may use the runtime's own reading if the
// separate Windows HIP adapter counter is unavailable.
std::optional<size_t> worker_gpu_headroom(int device_ordinal, size_t resident = 0, bool permit_runtime_only = false);

// Both admission paths reserve headroom for driver overhead and other
// workloads. The queue is created before reading free VRAM, so the
// device context is already accounted for.
size_t vram_safety_margin();

// Peaks for the regular streaming layouts. Use streaming_plan() in
// ResidentSizing.hpp for admission so the smaller k28 layout can be
// selected when needed. The allocation trace misses driver reservations
// and independent allocations. Validate both layouts against the driver's
// free-memory delta with bench --check-vram on.
enum class StreamingTier;
size_t streaming_tier_peak_bytes(int k, StreamingTier tier, int strength = 2);
StreamingTier automatic_streaming_tier(int k, int strength, uint64_t free);
size_t streaming_peak_bytes(int k, int strength = 2);
size_t streaming_plain_peak_bytes(int k, int strength = 2);
size_t streaming_minimal_peak_bytes(int k, int strength = 2);
size_t streaming_tiny_peak_bytes(int k, int strength = 2);
// Pinned is an explicit alternative to Tiny. The packed k28 layouts
// use the same workspace for both.
size_t streaming_pinned_peak_bytes(int k, int strength = 2);

// ---------------------------------------------------------------------------
// Host memory. The tier ladder above bounds VRAM; these bound the other side.
// ---------------------------------------------------------------------------

// Regular streaming layout at the requested k, including the pinned
// staging buffers, the CUDA/SYCL runtime, and the file writer's heap.
//
// The original peak RSS measurements and fixed allowances are in
// GpuBufferPool.cpp. The runtime adjusts those estimates for the writer
// ring, scratch and reuse of retired tables. Compare the resulting
// grant with available host RAM separately from the VRAM check.
// Packed k28 uses the Plain allowance plus resident::staging_bytes().
//
// Modelled as cap(k) * bytes_per_entry + a fixed term, because every host
// buffer is a whole table: cap = 2^k + 2^(k-6), so one u64 array over it is
// 2.03 GiB at k=28 and that is the quantum the numbers move in. Occupancy is
// ~98.5% of cap, so there is no headroom to reclaim by sizing.
//
// These are ESTIMATES for planning — picking a tier, refusing early with a
// clear message. They are not the safety mechanism: an analytic model of which
// buffers a tier allocates drifts the moment a buffer is added, and this one
// already did, by 27%. host_pinned_reserve_check() below is what actually
// keeps the machine alive.
size_t streaming_plain_host_bytes(int k);
size_t streaming_compact_host_bytes(int k);
size_t streaming_minimal_host_bytes(int k, int strength = 2);
size_t streaming_tiny_host_bytes(int k, int strength = 2);
size_t streaming_tier_host_bytes(int k, int strength, StreamingTier tier);

// Host RAM held back from pinned allocation, so the OS and other tenants keep
// a working set. Override with --reserve-ram.
size_t host_memory_reserve();

// Throws if committing `bytes` of pinned host memory would push the host below
// host_memory_reserve(). Inert when the host probe is unavailable.
//
// Called at every pinned-host allocation site rather than predicted once up
// front. Pinned pages are unswappable: the kernel cannot reclaim them under
// pressure, so it kills processes instead — and it does not necessarily kill
// ours. A 14 GiB box running k=28 lost its browser, dbus and session systemd
// before xchplot2 itself died, which is a failure mode no return value can
// describe. Checking per-allocation costs a /proc/meminfo read on a path that
// already does a multi-GiB malloc, and is immune to the model drift above:
// each call re-reads what is actually left, so buffers nobody remembered to
// count are accounted for by construction.
void host_pinned_reserve_check(size_t bytes, char const* what);
void host_allocation_reserve_check(size_t bytes, char const* what, char const* kind);

} // namespace pos2gpu
