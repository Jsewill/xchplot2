// StreamingPartition.cuh — partition (u32 keys, u64 vals) pairs by
// top-N-bits of the key, with the values streamed tile-by-tile from
// host-pinned memory and the bucketed output landing in host-pinned
// arenas via zero-copy device-side writes.
//
// Tiny and Pinned partition metadata before sorting one bucket at a time.
// Only the keys, counters and one tile of source values need device memory.
// The histogram fixes each bucket's output range. On GPUs with sufficient
// local memory, workgroups collect rows for each bucket into contiguous
// writes to host RAM. The caller owns every buffer and selects the bucket
// bits. Row order within a bucket is unspecified.
//
// API contract:
//   d_keys_in:     count × u32 on device. Source keys (e.g. d_t1_mi).
//                  Not clobbered.
//   h_vals_in:     count × u64 host-pinned. Source values (e.g.
//                  h_t1_meta unsorted). Not clobbered.
//   h_part_keys:   count × u32 host-pinned. Bucketed output keys.
//   h_part_vals:   count × u64 host-pinned. Bucketed output vals.
//   h_bucket_starts: (num_buckets+1) × u32 host-pinned. Exclusive-
//                  scan offsets; bucket b occupies
//                  [h_bucket_starts[b], h_bucket_starts[b+1]).
//                  Tail entry equals count.
//   tile_count:    >=1. Source is split into this many roughly-equal
//                  tiles for the partition pass. 0 selects a
//                  reasonable default (~16 MB per tile of u64).
//
// d_scratch / scratch_bytes follow the same query-then-execute
// contract as launch_sort_pairs.

#pragma once

#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

// SpillTileReader — the disk-tile callback the spill path passes in. Defined in
// its own SYCL-free header so SpillEngine.hpp can produce one without pulling
// <sycl/sycl.hpp> into a host-only translation unit. See that header for the
// slot discipline each variant below relies on.
#include "gpu/SpillTileReader.hpp"

namespace pos2gpu {

void launch_streaming_partition_u32_u64(
    void* d_scratch,
    size_t& scratch_bytes,
    uint32_t const* d_keys_in,
    uint64_t const* h_vals_in,
    uint32_t* h_part_keys,
    uint64_t* h_part_vals,
    uint32_t* h_bucket_starts,
    uint64_t count,
    int top_bit_offset,
    int num_top_bits,
    uint64_t tile_count,
    sycl::queue& q,
    // P1.5 host-RAM disk-offload: non-null routes pass-2's source-values
    // tiles through the double-buffered disk reader instead of h_vals_in
    // (which is then null). Null = in-memory path, byte-identical.
    SpillTileReader const* spill_reader = nullptr);

// Triple-val variant: same shape as launch_streaming_partition_u32_u64
// but also carries a u32 second-value array alongside the u64 first
// value. Used by Phase 1.5 (T2 sort streaming) where each entry has
// a u64 meta AND a u32 xbits that must stay paired through the sort.
//
// Why two outputs in ONE pass rather than two separate partition
// calls: each call's atomic-claim ordering is non-deterministic, so
// running launch_streaming_partition_u32_u64 twice (once with meta as
// val, once with xbits) would produce DIFFERENT slot orderings for
// duplicate keys → meta[i] and xbits[i] would belong to different
// original entries. Carrying both vals through a single partition
// preserves the meta-xbits pairing.
//
// API mirrors u32_u64 with an extra (h_vals2_in, h_part_vals2) pair,
// including the optional spill readers: pass a reader for either value
// stream to feed that stream's per-tile source from a TempFile instead of
// the host array (which is then null). Both null = in-memory path,
// byte-identical.
//
// The two readers share the engine's window pair, one window each — the
// u64 stream reads into window 0, the u32 stream into window 1 — so a tile
// of BOTH streams is resident at once. That costs the cross-tile prefetch
// the single-stream u32_u64 variant gets (which needs both windows for one
// stream), so this path is unoverlapped by construction. Deliberate: the
// simplest correct mechanism first, and whether overlap is worth another
// window pair is a question for measurement, not assumption.
// Both vals are written at the same atomic-claim slot, so the i-th
// output triple always corresponds to a single input position.
void launch_streaming_partition_u32_u64_u32(
    void* d_scratch,
    size_t& scratch_bytes,
    uint32_t const* d_keys_in,
    uint64_t const* h_vals_in,
    uint32_t const* h_vals2_in,
    uint32_t* h_part_keys,
    uint64_t* h_part_vals,
    uint32_t* h_part_vals2,
    uint32_t* h_bucket_starts,
    uint64_t count,
    int top_bit_offset,
    int num_top_bits,
    uint64_t tile_count,
    sycl::queue& q,
    // Non-null routes that value stream's per-tile source through the
    // double-buffered disk reader instead of its h_*_in array (which is
    // then null). Independent: either, both, or neither.
    SpillTileReader const* vals_reader  = nullptr,
    SpillTileReader const* vals2_reader = nullptr);

} // namespace pos2gpu
