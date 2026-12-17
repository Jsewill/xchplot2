// Sort.cuh — backend-dispatched radix sort wrappers.
//
// SortDispatch.cpp selects CUB on CUDA devices in builds that include it.
// All other devices use the stable SYCL radix implementation in SortSycl.cpp.
//
// API mirrors CUB's two-mode contract: pass d_temp_storage=nullptr to
// query the required temp_bytes; pass real storage to perform the sort.

#pragma once

#include <cstdint>
#include <cstddef>
#include <span>

#include <sycl/sycl.hpp>

namespace pos2gpu {

// Sort (key, value) pairs by uint32 key over [begin_bit, end_bit) bits.
// Stable. Used for T1 / T2 / Xs sorts (key=match_info, value=index or x).
//
// Both keys_in/vals_in AND keys_out/vals_out are writable: the SYCL
// implementation uses them as a ping-pong pair across radix passes to
// avoid allocating its own (8 × N bytes) alt buffers. Caller treats
// keys_in/vals_in as scratch on input — they get clobbered. The result
// always lands in keys_out/vals_out (the wrapper does a final memcpy
// internally if the pass count is even). CUB uses the same contract.
void launch_sort_pairs_u32_u32(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint32_t* vals_in, uint32_t* vals_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q);

// Sort uint64 keys over [begin_bit, end_bit) bits. Used for the final
// T3 fragment sort (sort by proof_fragment's low 2k bits).
// Same in/out ping-pong contract as launch_sort_pairs_u32_u32.
// An optional third, disjoint buffer of count keys lets SYCL scatter
// the last pass directly into keys_out even for an even pass count.
void launch_sort_keys_u64(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint64_t* keys_in, uint64_t* keys_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q, uint64_t* alternate = nullptr);

// Both full-capacity buffers are owned by this caller. After sorting,
// sorted holds the result and spare is available for the next upload.
// The pointers can trade places to avoid a copy after an even pass count.
void launch_sort_fragment_buffers(
    void* d_temp_storage, size_t& temp_bytes,
    uint64_t*& spare, uint64_t*& sorted, uint64_t count,
    int end_bit, sycl::queue& q);

// Sort (uint32 key, uint64 value) pairs by key over [begin_bit, end_bit).
// Used by the T1 metadata sort, including per-bucket streaming sorts.
// Same in/out ping-pong contract as launch_sort_pairs_u32_u32: caller
// treats keys_in/vals_in as clobberable scratch; result lands in
// keys_out/vals_out.
void launch_sort_pairs_u32_u64(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint64_t* vals_in, uint64_t* vals_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q);

// Discrete Level Zero and HIP can carry both T2 columns through the same radix
// passes. Requires distinct, writable inputs and outputs for each column.
// Other paths sort row indices and gather the two payloads together.
bool supports_direct_match_sort(sycl::device const& device);

// Stable k28 sort in three 32-bit columns. CUDA can also use this layout
// even though its normal pair sort uses a different workspace.
bool supports_indexed_match_sort(sycl::device const& device);

// On success, rows contain (original index << 32) | key. The input
// column doubles as aligned sort workspace. A false return leaves it
// intact for the tiled fallback. Use the u32 pair sort's scratch size.
// Supply a device alternate for mapped keys to avoid sorting on the host.
bool try_sort_indexed_k28_sycl(void* storage, size_t bytes, uint32_t* keys,
                               uint64_t* rows, uint64_t count, sycl::queue& q,
                               std::span<uint64_t> alternate = {});

void launch_sort_match_columns_sycl(
    void* d_temp_storage, size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint64_t* meta_in, uint64_t* meta_out,
    uint32_t* xbits_in, uint32_t* xbits_out,
    uint64_t count, int begin_bit, int end_bit, sycl::queue& q);

#ifdef XCHPLOT2_HAVE_CUB
// Unpack T2 into the idle key buffer. The idle metadata buffer can
// receive T3 rows. The radix scratch may reuse the Xbits input.
struct SortedMatchColumns {
    uint32_t* columns;
    uint64_t* metadata;
    uint64_t* spare;
};
SortedMatchColumns launch_sort_match_columns_cub(
    void* d_temp_storage, size_t& temp_bytes,
    uint32_t const* keys, uint32_t const* xbits, uint64_t* meta, uint64_t* meta_out,
    uint32_t* columns, uint64_t* alternate, uint64_t stride, uint64_t count, int k, sycl::queue& q);
#endif

// Segmented radix sort: sorts num_segments contiguous ranges
// (defined by d_begin_offsets[i] / d_end_offsets[i]) of the (keys,
// vals) arrays independently in a single backend call. On NVIDIA
// this is cub::DeviceSegmentedRadixSort (one kernel launch); on
// other backends it falls back to a loop of launch_sort_pairs over
// each segment (no advantage over caller-side looping, but the
// API stays uniform).
//
// Result lands in (keys_out, vals_out). Inputs not clobbered in the
// segmented mode — caller can keep using the input buffers.
//
// d_begin_offsets and d_end_offsets each have num_segments entries
// in device memory. For contiguous segments, callers may pass
// d_starts and d_starts + 1 where d_starts has num_segments + 1
// entries — segment i then occupies [d_starts[i], d_starts[i+1]).
void launch_segmented_sort_pairs_u32_u32(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t const* keys_in, uint32_t* keys_out,
    uint32_t const* vals_in, uint32_t* vals_out,
    uint64_t num_items,
    int num_segments,
    uint32_t const* d_begin_offsets,
    uint32_t const* d_end_offsets,
    int begin_bit, int end_bit,
    sycl::queue& q);

} // namespace pos2gpu
