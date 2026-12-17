// HostRamPolicy.hpp — the host-RAM disk-offload budget policy, for a fixed memory grant.
//
// This decides which pinned host tables get redirected to a TempFile and how
// many D2H drain slots survive, so that a streaming tier's modelled host peak
// fits a budget. It used to be written inline in BatchPlotter::run(), where it
// was reachable only by owning a GPU, a k=28-sized host, and the right free-RAM
// reading — which meant the arithmetic that decides whether this process gets
// OOM-killed had no test at all. It is pulled out here so it has one.
//
// Deliberately takes the tier's modelled peak and the cap as PARAMETERS rather
// than calling streaming_*_host_bytes() itself: that keeps the policy free of
// SYCL, CUDA and any device probe, so host_spill_policy_test can exercise every
// branch on any machine. BatchPlotter supplies the real numbers.
//
// The budget being enforced is the UNSWAPPABLE class — pinned plus anonymous —
// because that is the class that gets a process killed. Bytes routed to a
// MAP_SHARED file leave that class (they are written back and evicted under
// pressure instead) but stay resident while there is no pressure, so they are
// tracked separately in `reclaimable` and must be reported as RSS on top of
// `resident`. Reporting only `resident` reads as a lie to anyone watching top.

#pragma once

#include "host/GpuDrainPolicy.hpp"
#include "host/GpuPipeline.hpp"   // StreamingPinnedScratch::SpillPlan

#include <cstdint>
#include <vector>

namespace pos2gpu {

struct HostRamSpillInputs {
    // Modelled unswappable host peak of the chosen tier, in bytes
    // (streaming_*_host_bytes(k) in the real caller).
    uint64_t host_required = 0;

    // Entries in a full-cap table. One 8-B/entry table is 8·cap, the
    // 4-B/entry one is 4·cap; those are the only two quanta the policy
    // moves, and a D2H drain slot is also an 8-B table.
    uint64_t cap_entries = 0;

    // Target for the unswappable peak. 0 means "min" — spill everything
    // routable and drive the drain to one slot, regardless of the total.
    uint64_t budget = 0;

    // Which tables are routable is a property of the tier, not of the
    // budget. See the table in BatchPlotter for why each one is or is not
    // safe to route.
    bool tier_tiny    = false;   // Tiny or Pinned
    bool tier_streams = false;   // anything but Plain

    // Minimal/Tiny gather in tiles and park all T3 results on the host.
    // Compact uses a flat gather and parks only its first T3 pass.
    bool tier_tiled_gather = false;

    // D2H drain slots to start from, and whether the user pinned that
    // count themselves (--drain-slots). A forced count is honoured
    // even when it leaves the budget unmet — the user's explicit number
    // outranks the policy's preference.
    int  pinned_slots = 0;
    bool forced_slots = false;

    // Slot count `host_required` was modelled at (GpuBufferPool::
    // kNumPinnedBuffers in the real caller). Every slot below this frees one
    // 8-B table. `pinned_slots` must not exceed it — the option parser clamps
    // to [1, baseline] precisely so this cannot go negative and wrap the
    // unsigned credit into a peak of zero.
    int baseline_slots = 0;

    // Remaining rows for this worker. A single final row needs no overlap.
    size_t pending = SIZE_MAX;
    GpuDrainTiming const* timing = nullptr;

    // Minimal reuses the T3 buffer for the key columns and X-bits,
    // then merges in retired metadata. Those tables must stay resident.
    bool reuse_fragment_storage = false;

    // Tiny and Pinned can borrow the two metadata tables for T3 and both
    // partitions. If both spill, restore a single resident workspace.
    bool shared_t3 = false;

    // The packed matcher accesses every live table from device kernels.
    bool resident_tables = false;
    // A shared slot also bypasses the pageable writer's transfer window.
    uint64_t writer_window_bytes = 0;
    bool prefer_shared_output = false;
};

struct HostRamSpillPlan {
    StreamingPinnedScratch::SpillPlan tables;

    int pinned_slots = 0;        // selected output slot count

    uint64_t resident      = 0;  // modelled unswappable peak under this plan
    uint64_t reclaimable   = 0;  // of which file-backed mmap (add for RSS)
    uint64_t spilled_bytes = 0;  // total routed to disk, for the I/O estimate
    uint64_t released_bytes = 0; // RAM saved after accounting for replacement buffers
    uint64_t drain_freed   = 0;  // bytes given up by cutting drain slots

    // Estimated temp-dir traffic per plot. Tiny and Pinned sort spilled
    // metadata and X-bits in place and read them twice for the next
    // match. Compact and Minimal keep sorted X-bits on the device.
    // HostRamPolicy.cpp lists the transfers for each column.
    //
    // `traffic_written` is the number that sizes a drive's endurance; the sum
    // of the two is what sizes its throughput. Both EXCLUDE h_frags, which is
    // an mmap rather than engine I/O — the kernel writes those pages back on
    // its own schedule and only under pressure, so attributing a fixed
    // per-plot figure to it would be a guess.
    //
    // Modelled, not measured. The SpillEngine counts the real bytes and
    // reports them at the end of each plot; if the two disagree, one of them
    // is wrong and that is worth knowing.
    uint64_t traffic_written = 0;
    uint64_t traffic_read    = 0;

    // Lowest peak with the permitted table routes and drain depth. A forced
    // ring keeps its full size, while an automatic ring can shrink to one slot.
    uint64_t floor_bytes = 0;

    // False when `resident` is still over a non-"min" budget. The caller
    // decides what that means: an explicit --max-host-ram throws, an
    // automatic spill stands down and lets the host-RAM guard speak.
    bool meets_budget = true;
    bool share_writer_slot = false;  // T1 metadata and the sole writer occupy one buffer

    bool fits_temp_space(uint64_t bytes, bool can_map) const
    {
        return spilled_bytes <= bytes && (!reclaimable || can_map);
    }
};

// Minimal saves two temporary key columns, the merged keys and X-bits,
// and the final merge table. Tiny/Pinned reuse both metadata tables
// plus T1's retired key column.
constexpr uint64_t streaming_table_reuse_bytes(uint64_t cap_entries, bool shared_t3)
{
    return cap_entries * (2 * sizeof(uint64_t) + (shared_t3 ? sizeof(uint32_t) : sizeof(uint64_t)));
}

// Pure: same inputs, same plan, no environment, no allocation, no I/O.
uint64_t host_bytes_with_drain_slots(uint64_t baseline_bytes, uint64_t cap_entries,
                                   int baseline_slots, int pinned_slots);
// With disk disabled, only the automatic drain depth can change.
HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, bool allow_disk = true);
// Each selected table must fit its full extent within the worker's usable scratch.
HostRamSpillPlan plan_host_ram_spill(HostRamSpillInputs const& in, uint64_t temp_space, bool can_map);
// Smallest worker grant supportable by the permitted scratch extents and output slots.
uint64_t minimum_host_ram_for_temp_space(HostRamSpillInputs in, uint64_t temp_space, bool can_map = true);

struct SpillSpaceRequest {
    uint64_t bytes;
    bool required;  // The current host grant cannot support a RAM-only ring.
    HostRamSpillInputs host{};  // The initial per-worker host grant.
};
// Prefer required spill to optional overlap. Rebalance scratch if that keeps
// all the selected devices within the original aggregate host grant.
std::vector<uint64_t> share_spill_space(std::vector<SpillSpaceRequest> const& requests, uint64_t available,
                                        bool can_map = true);

} // namespace pos2gpu
