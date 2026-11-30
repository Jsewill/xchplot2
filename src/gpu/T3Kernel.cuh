// T3Kernel.cuh — final-table GPU kernel.
//
// Inputs : sorted T2Pairing[] (sorted by match_info ascending — same way
//          pos2-chip sorts its T2 output via post_construct_span).
// Outputs: T3PairingGpu[] (proof_fragment only) in arbitrary order;
//          caller sorts for parity comparison.

#pragma once

#include "gpu/AesHashGpu.cuh"
#include "gpu/T2Kernel.cuh"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// Mirrors pos2-chip/src/pos/ProofCore.hpp:66 T3Pairing (no RETAIN_X_VALUES_TO_T3 fields).
struct T3PairingGpu {
    uint64_t proof_fragment;
};
static_assert(sizeof(T3PairingGpu) == 8, "must match pos2-chip T3Pairing layout");

struct T3MatchParams {
    int k;
    int strength;
    int num_section_bits;     // = (k < 28) ? 2 : (k - 26)
    int num_match_key_bits;   // = strength
    int num_match_target_bits;// = k - section_bits - match_key_bits
    int fine_bits = 8; // Bounded search index for the selected scratch allocation.
};

T3MatchParams make_t3_params(int k, int strength);

// sorted_t2 input is SoA-split: d_sorted_meta[i] is T2Pairing.meta and
// d_sorted_xbits[i] is T2Pairing.x_bits after the T2 sort. match_info is
// carried in the parallel d_sorted_mi stream.
cudaError_t launch_t3_match(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_sorted_meta,   // cap entries, uint64 meta
    uint32_t const* d_sorted_xbits,  // cap entries, uint32 x_bits
    uint32_t const* d_sorted_mi,     // parallel match_info stream, may be nullptr
    uint64_t t2_count,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream = nullptr);

// Split entry points — compute bucket / fine offsets once, then run the
// match kernel over one or more disjoint bucket sub-ranges. The compact
// streaming tier uses these to emit T3 in halves into a half-cap device
// staging buffer, D2H each half to pinned host between passes, so the
// cap-sized T3 output never has to be alive on device in full.
//
// Across multiple launch_t3_match_range calls sharing the same
// d_out_pairings + d_out_count, the kernel's atomic counter accumulates
// — output is concatenated. If the caller wants non-overlapping output
// per pass (e.g. separate tile-cap staging reused across passes), it
// must reset d_out_count between passes itself.
cudaError_t launch_t3_match_prepare(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint32_t const* d_sorted_mi,
    uint64_t t2_count,
    uint64_t* d_out_count,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream = nullptr);

cudaError_t launch_t3_match_range(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_xbits,
    uint32_t const* d_sorted_mi,
    uint64_t t2_count,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream = nullptr);

// Cut #3: section-pair input-slicing variant of launch_t3_match_range.
// d_sorted_meta_slice holds the section_l row + section_r row, packed
// (section_l first at index 0, section_r second at index = section_l
// row count). d_sorted_xbits + d_sorted_mi stay full-cap on device.
//
// The biases shift the kernel's global l/r indices into slice
// positions. Each call covers exactly one section_l (one
// matching_section pair); the streaming caller iterates section_l ∈
// [0, num_sections) and re-uses the same d_temp_storage from
// launch_t3_match_prepare.
cudaError_t launch_t3_match_section_pair_range(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_sorted_meta_slice,
    uint32_t const* d_sorted_xbits,
    uint32_t const* d_sorted_mi,
    uint64_t t2_count,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    int64_t meta_l_index_bias,
    int64_t meta_r_index_bias,
    cudaStream_t stream = nullptr);

// Tiny tier (sub-section): T3 match where ALL five inputs are
// per-section / per-bucket slices. Used by the per-bucket-pair
// sub-section loop where each pass holds only the L section's
// meta+xbits + ONE R bucket's meta+xbits+mi co-resident on device —
// drops T3 match phase peak from ~448 MB (full per-section L+R) to
// ~256 MB (full L + one R bucket) at k=26.
//
// Caller passes section_l_row_start = h_t3_offsets[section_l*nmk]
// and section_r_row_start = h_t3_offsets[r_bucket_id]. The kernel
// converts global l/r indices (still derived from d_temp_storage's
// offsets table, built once on the full t2 stream) into slice-local
// indices via subtraction. bucket_begin..bucket_end is restricted to
// bucket_ids that hit the (section_l, r_bucket) pair.
//
// Mirrors SYCL's launch_t3_match_section_pair_split (Phase 1.6c).
cudaError_t launch_t3_match_section_pair_split_range(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_meta_l_slice,
    uint32_t const* d_xbits_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint32_t const* d_xbits_r_slice,
    uint32_t const* d_mi_r_slice,
    uint64_t section_r_row_start,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream = nullptr);

// Tiny tier helper: upload the T3 Feistel key (__constant__ g_t3_fk)
// without running launch_t3_match_prepare. The host-side T3 prepare
// (Phase 1.6d) computes bucket + fine offsets on host via binary
// search to avoid the cap-sized d_t2_keys_merged GPU hydration that
// the GPU prepare would require. Since the GPU prepare normally
// uploads g_t3_fk alongside the offsets, host-prepare callers must
// invoke this separately or the match kernel will see stale Feistel
// key data → wrong fragment values.
cudaError_t launch_t3_upload_feistel_key(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    cudaStream_t stream = nullptr);

// Mirrors pos2-chip/src/pos/ProofCore.hpp matching_section. Exposed for
// the streaming caller to compute section_r from section_l on the host
// side (the kernel already does this internally; this helper avoids
// duplicating the rotation math at the wiring site).
uint32_t matching_section_host(uint32_t section_l, int num_section_bits);

} // namespace pos2gpu
