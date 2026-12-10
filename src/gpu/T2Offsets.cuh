// Bucket offsets and matching for T2, implemented in T2OffsetsSycl.cpp.
//
// T2's input stream is SoA (uint64 meta + uint32 match_info) rather than
// T1's AoS XsCandidateGpu, so the bucket/fine-offset wrappers take the
// match_info array directly. The match kernel emits three output streams
// (meta, match_info, x_bits) instead of T1's two.

#pragma once

#include "gpu/AesHashGpu.cuh"
#include "gpu/MatchDispatch.hpp"

#include <cstdint>

#include "gpu/CudaHalfShim.hpp"
#include <sycl/sycl.hpp>

namespace pos2gpu {

// Each supported T2/T3 left section fits one base-round dispatch. Split
// the bucket rows while preserving the output cursor across submissions.
template<class Submit>
void submit_match_buckets(sycl::queue& q, uint32_t begin, uint32_t end, uint32_t left_groups,
                          Submit submit)
{
    auto const limits = match_dispatch_limits(left_groups, 0,
        q.get_device().get_backend() == sycl::backend::level_zero);
    for_match_buckets(begin, end, limits.buckets, [&](uint32_t first, uint32_t count) {
        q.submit([&](sycl::handler& h) { submit(h, first, count); }).wait();
    });
}

void launch_t2_compute_bucket_offsets(
    uint32_t const* d_sorted_mi,
    uint64_t total,
    int num_match_target_bits,
    uint32_t num_buckets,
    uint64_t* d_offsets,
    sycl::queue& q);

void launch_t2_compute_fine_bucket_offsets(
    uint32_t const* d_sorted_mi,
    uint64_t const* d_bucket_offsets,
    int num_match_target_bits,
    int fine_bits,
    uint32_t num_buckets,
    uint64_t* d_fine_offsets,
    sycl::queue& q);

// Fused T2 match. table_id=2, no strength scaling on AES rounds. Emits
// (meta, match_info, x_bits) triples via an atomic cursor; x_bits packs
// the upper-half-k bits of meta_l and meta_r per Table2Constructor.
//
// bucket_begin / bucket_end select which bucket-id range to process
// (inclusive / exclusive). Passing (0, num_buckets) preserves the
// original full-pass behavior. Smaller ranges let callers split T2
// match into temporally-separated passes so downstream memory does
// not need to hold the full T2 output at once (see
// docs/t2-match-tiling-plan.md).
//
// Across all passes that share the same d_out_{meta,mi,xbits} +
// d_out_count, results append starting at the current value of
// d_out_count (atomic). Callers that want pass-disjoint output should
// sum counts themselves; callers that want the concatenation as a
// single array should simply leave d_out_count and the buffers untouched
// between passes.
void launch_t2_match_all_buckets(
    AesHashKeys keys,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_mi,
    uint64_t const* d_offsets,
    uint64_t const* d_fine_offsets,
    uint32_t num_match_keys,
    uint32_t num_buckets,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, MatchRoute* pooled_route = nullptr);

// Single-pass matcher for full columns (row origins zero) or for slices.
// The supplied columns must cover all rows in the selected bucket range:
//   meta_l   = d_meta_l_slice[l - section_l_row_start]
//   target_r = d_mi_r_slice  [r - section_r_row_start] & target_mask
//   meta_r   = d_meta_r_slice[r - section_r_row_start]
// Tiny and Pinned transfer only the current left section and right bucket.
void launch_t2_match_section_pair_split(
    AesHashKeys keys,
    uint64_t const* d_meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint32_t const* d_mi_r_slice,
    uint64_t section_r_row_start,
    uint64_t const* d_offsets,
    uint64_t const* d_fine_offsets,
    uint32_t num_match_keys,
    uint32_t num_buckets,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q);

} // namespace pos2gpu
