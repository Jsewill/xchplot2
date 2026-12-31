// Bucket offsets and matching for T1's sorted XsCandidateGpu stream.
// T1OffsetsSycl.cpp runs the kernels on the caller's SYCL queue.

#pragma once

#include "gpu/AesHashGpu.cuh"
#include "gpu/MatchDispatch.hpp"
#include "gpu/XsCandidateGpu.hpp"

#include <cstdint>

#include "gpu/CudaHalfShim.hpp"
#include <sycl/sycl.hpp>

namespace pos2gpu {

void launch_compute_bucket_offsets(
    XsCandidateGpu const* d_sorted,
    uint64_t total,
    int num_match_target_bits,
    uint32_t num_buckets,
    uint64_t* d_offsets,
    sycl::queue& q);

// Per-fine-key offsets: for each (r_bucket, fine_key) in
// [0, num_buckets) × [0, 2^fine_bits), find the lowest index i in
// `sorted[bucket_offsets[r_bucket] .. bucket_offsets[r_bucket+1])` such
// that ((sorted[i].match_info & target_mask) >> shift) >= fine_key, where
// target_mask = (1<<num_match_target_bits)-1 and shift = num_match_target_bits
// - fine_bits. Sentinel: fine_offsets[total] = bucket_offsets[num_buckets].
void launch_compute_fine_bucket_offsets(
    XsCandidateGpu const* d_sorted,
    uint64_t const* d_bucket_offsets,
    int num_match_target_bits,
    int fine_bits,
    uint32_t num_buckets,
    uint64_t* d_fine_offsets,
    sycl::queue& q);

// Fused T1 match: for each (section_l, match_key_r) bucket in the
// half-open range [bucket_begin, bucket_end), walk the L candidates
// against the matching R bucket with AES-derived target_l, and emit
// T1Pairings into out_meta[] / out_mi[] via an atomic cursor.
//
// Grid arrangement (CUDA): grid.y = bucket_end - bucket_begin,
// grid.x slices L; the SYCL path uses an analogous 2D nd_range.
// left_group offsets grid.x within the L section. Over-launched threads
// early-exit on `l >= l_end` without a host fence on the actual L count.
//
// Across multiple calls sharing the same d_out_meta / d_out_mi /
// d_out_count, results append via the atomic counter — same pattern
// as T3 match's bucket-range plumbing. Used by minimal tier to split
// T1 match into N passes with smaller per-pass staging output, keeping
// d_t1_meta + d_t1_mi off-device until after T1 match completes.
void launch_t1_match_all_buckets(
    AesHashKeys keys,
    XsCandidateGpu const* d_sorted_xs,
    uint64_t const* d_offsets,
    uint64_t const* d_fine_offsets,
    uint32_t num_match_keys,
    uint32_t num_buckets,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    int extra_rounds_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint32_t left_group,
    uint32_t groups,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, uint32_t* d_targets = nullptr, uint32_t const* d_left_xs = nullptr,
    bool reuse_targets = false, MatchOutput output = MatchOutput::contiguous);

} // namespace pos2gpu
