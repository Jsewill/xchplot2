// VramProbe.hpp — validation for device memory budget and usage readings.
//
// Header-only and free of SYCL/CUDA/Level Zero so vram_probe_test can exercise
// it on any machine. That is the entire point: the code it guards runs only on
// Intel hardware, the ABI it consumes is hand-declared and cannot be
// compile-checked, and a wrong answer here steers a tier past what the card
// physically has. Every branch below is unreachable on a CUDA dev box.
//
// Sysman measures against PHYSICAL memory. global_mem_size is what the runtime
// will actually hand out. They are NOT the same number, and free can
// legitimately exceed the smaller one. Measured on an Arc B580:
//
//   sysman size       12216 MiB   (physical)
//   sysman free       11688 MiB   (idle; 11610 a moment later, tracking)
//   global_mem_size   11605 MiB   (allocatable — 611 MiB less than physical)
//
// The first version of this bounded free by global_mem_size and rejected every
// reading on that card. The ABI was right; the bound was wrong. Hence the test.

#pragma once

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>

namespace pos2gpu {

// On the B580, Sysman can still charge the previous pool for tens of
// milliseconds after sycl::free. Only a new admission in that window needs
// to recheck. The old reading is a stopping condition, never a memory grant.
class SysmanPoolRelease {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex_;
    Clock::time_point deadline_{};
    std::size_t before_ = 0;
public:
    void released(std::size_t before, Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_);
        before_ = before;
        deadline_ = now + std::chrono::milliseconds(100);
    }

    bool recheck(std::size_t available, Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_);
        if (available >= before_ || now >= deadline_) before_ = 0;
        return before_ != 0;
    }
};

// CUDA and HIP both read the calling thread's currently bound adapter.
template<class Status>
struct RuntimeMemoryProbe {
    Status (*get_device)(int*);
    Status (*set_device)(int);
    Status (*mem_get_info)(std::size_t*, std::size_t*);

    bool read(int ordinal, std::size_t& free_bytes, std::size_t& total_bytes) const
    {
        int previous = -1;
        if (!mem_get_info || !get_device || get_device(&previous) != 0 || previous < 0) return false;
        bool const switch_device = ordinal >= 0 && ordinal != previous;
        if (switch_device && (!set_device || set_device(ordinal) != 0)) return false;

        std::size_t free = 0, total = 0;
        auto const result = mem_get_info(&free, &total);
        if (switch_device && set_device(previous) != 0) return false;
        if (result != 0 || !total || free > total) return false;
        free_bytes = free;
        total_bytes = total;
        return true;
    }
};

inline std::optional<unsigned> windows_hip_worker_node(std::uint32_t mask, unsigned node_count)
{
    if (!mask && node_count == 1) return 0;
    if (!std::has_single_bit(mask)) return {};
    auto const node = static_cast<unsigned>(std::countr_zero(mask));
    if (node >= node_count) return {};
    return node;
}

// Windows HIP reports allocations by the current process. A worker also has to
// fit its WDDM process budget and the remaining dedicated memory on this adapter.
inline std::uint64_t windows_hip_worker_headroom(std::uint64_t hip_free,
    std::uint64_t budget, std::uint64_t process_used, std::uint64_t dedicated, std::uint64_t adapter_used, std::uint64_t resident = 0)
{
    // Only usage attributable to this process can be subtracted from the
    // whole adapter. WDDM residency can be below logical USM allocations.
    resident = std::min({resident, process_used, adapter_used});
    process_used -= resident; adapter_used -= resident;
    if (process_used >= budget || adapter_used >= dedicated) return 0;
    return std::min({hip_free, budget - process_used, dedicated - adapter_used});
}

struct VramReading {
    // In the ALLOCATABLE space: what the runtime will actually hand out.
    // `free` is clamped to `total`. Use for admission decisions.
    std::uint64_t free  = 0;
    std::uint64_t total = 0;

    // Sysman's raw reading. Dedicated memory counters can be used for DELTAS.
    // Integrated devices instead report whole-host memory pressure; cache
    // reclamation and CPU allocations prevent attribution to GPU usage.
    //
    // Clamping saturates at the top, so it distorts differences taken from an
    // idle baseline: on the B580 an idle card reads 11688 physical against an
    // 11605 allocatable ceiling, and a peak computed from the clamped baseline
    // under-reports by that 83 MiB gap. The VRAM watchdog measures exactly such
    // a delta, and under-reporting is its unsafe direction — it exists to catch
    // a tier using more than it declared. The reserved region is constant, so
    // raw-minus-raw is exact regardless of the offset.
    std::uint64_t free_physical  = 0;
    std::uint64_t total_physical = 0;
};

// Apple GPU resources and CPU allocations draw from the same RAM. Host free
// already excludes resident Metal buffers; subtract process usage only from
// the Metal working-set ceiling. Neither counter measures dedicated VRAM.
inline bool metal_memory_reading(uint64_t host_free, uint64_t host_total, uint64_t device_cap,
                                 uint64_t recommended, uint64_t allocated, uint64_t& free, uint64_t& total)
{
    if (!host_total || host_free > host_total || !device_cap || !recommended) return false;
    total = std::min({host_total, device_cap, recommended});
    free = std::min(host_free, total - std::min(total, allocated));
    return true;
}

// Validate a sysman (free, total) pair against the device's own global memory
// size, and normalise it into the allocatable space the tier picker works in.
//
// `global_mem` may be 0 when the caller could not determine it, in which case
// sysman's own figures are taken as-is.
// For integrated GPUs, shared_host_total must contain the physical host RAM
// bound. Their Sysman size can be available system memory, independent of the
// device's allocation cap. An unavailable host bound must reject the reading.
//
// Returns false when the reading cannot be explained. The caller must refuse
// admission rather than fabricate a free-memory estimate from the total.
inline bool validate_sysman_reading(std::uint64_t sysman_free,
                                    std::uint64_t sysman_total,
                                    std::uint64_t global_mem,
                                    VramReading&  out,
                                    std::optional<std::uint64_t> shared_host_total = std::nullopt)
{
    // Internal consistency first: a misparsed struct gives garbage, and
    // garbage almost never satisfies free <= total with a non-zero total.
    if (sysman_total == 0 || sysman_free > sysman_total) return false;

    // Then loose agreement with the device's own figure. Physical and
    // allocatable differ by a few percent in practice (B580: 1.05x), so 2x
    // either way is generous while still catching a field read from the wrong
    // offset, which lands orders of magnitude out.
    if (shared_host_total) {
        if (!*shared_host_total || !global_mem || global_mem > *shared_host_total
            || sysman_total > *shared_host_total) return false;
    } else if (global_mem != 0
        && (sysman_total < global_mem / 2 || sysman_total > global_mem * 2)) {
        return false;
    }

    // CLAMP to the allocatable size rather than reporting sysman's figure.
    // Free is relative to physical, so an idle card reports more free than can
    // actually be allocated; handing the picker those extra 611 MiB would be
    // precisely the over-commit this probe exists to prevent. Clamped, the
    // number still tracks real usage downward, which is what was missing.
    out.total = (global_mem != 0) ? global_mem : sysman_total;
    out.free  = std::min(sysman_free, out.total);
    out.free_physical  = sysman_free;
    out.total_physical = sysman_total;
    return true;
}

} // namespace pos2gpu
