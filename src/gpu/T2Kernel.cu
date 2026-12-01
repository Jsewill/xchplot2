// T2Kernel.cu — port of pos2-chip Table2Constructor.
//
// Differences from T1 (see T1Kernel.cu):
//   - Input is T1Pairing (12 bytes, has 64-bit meta accessor), not Xs_Candidate.
//   - matching_target uses table_id=2 and meta=T1Pairing.meta() (64-bit).
//     ProofHashing::matching_target sets extra_rounds_bits=0 for table_id != 1.
//   - pairing_t2 calls AesHash::pairing without extra_rounds_bits (always 0).
//   - num_match_key_bits = strength (not hard-coded 2 like T1).
//   - Output T2Pairing has the AES pair.meta_result (64-bit) + x_bits derived
//     from upper-k bits of meta_l/meta_r.

#include "gpu/AesGpu.cuh"
#include "gpu/AesHashGpu.cuh"
#include "gpu/T2Kernel.cuh"
#include "host/PoolSizing.hpp"
#include "host/PlotParameters.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

namespace pos2gpu {

T2MatchParams make_t2_params(int k, int strength)
{
    T2MatchParams p{};
    p.k                     = k;
    p.strength              = strength;
    p.num_section_bits      = (k < 28) ? 2 : (k - 26);
    p.num_match_key_bits    = strength; // T2 uses strength match_key bits
    p.num_match_target_bits = k - p.num_section_bits - p.num_match_key_bits;
    if (supported_plot_parameters(k, strength))
        p.fine_bits = streaming_match_index_bits(p.num_section_bits + p.num_match_key_bits, p.num_match_target_bits);
    return p;
}

namespace {

__host__ __device__ inline uint32_t matching_section(uint32_t section, int num_section_bits)
{
    uint32_t num_sections = 1u << num_section_bits;
    uint32_t mask = num_sections - 1u;
    uint32_t rotated_left = ((section << 1) | (section >> (num_section_bits - 1))) & mask;
    uint32_t rotated_left_plus_1 = (rotated_left + 1) & mask;
    uint32_t section_new = ((rotated_left_plus_1 >> 1)
                          | (rotated_left_plus_1 << (num_section_bits - 1))) & mask;
    return section_new;
}

// One thread per bucket; last thread writes the sentinel.
__global__ void compute_bucket_offsets(
    uint32_t const* __restrict__ sorted_mi,
    uint64_t total,
    int num_match_target_bits,
    uint32_t num_buckets,
    uint64_t* __restrict__ offsets)
{
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b > num_buckets) return;
    if (b == num_buckets) {
        offsets[num_buckets] = total;
        return;
    }

    uint32_t bucket_shift = static_cast<uint32_t>(num_match_target_bits);
    uint64_t lo = 0, hi = total;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        uint32_t bucket_mid = sorted_mi[mid] >> bucket_shift;
        if (bucket_mid < b) lo = mid + 1;
        else                hi = mid;
    }
    offsets[b] = lo;
}

// See T3Kernel.cu for the rationale — one offset per (r_bucket, top
// fine_bits of target) cuts the match-kernel bsearch window 256× at
// fine_bits=8.
__global__ void compute_fine_bucket_offsets(
    uint32_t const* __restrict__ sorted_mi,
    uint64_t const* __restrict__ bucket_offsets,
    int num_match_target_bits,
    int fine_bits,
    uint32_t num_buckets,
    uint64_t* __restrict__ fine_offsets)
{
    uint32_t const fine_count = 1u << fine_bits;
    uint32_t const total      = num_buckets * fine_count;
    uint32_t const tid        = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    uint32_t const r_bucket = tid / fine_count;
    uint32_t const fine_key = tid % fine_count;

    uint64_t const r_start = bucket_offsets[r_bucket];
    uint64_t const r_end   = bucket_offsets[r_bucket + 1];

    uint32_t const target_mask = (num_match_target_bits >= 32)
                                  ? 0xFFFFFFFFu
                                  : ((1u << num_match_target_bits) - 1u);
    uint32_t const shift       = static_cast<uint32_t>(num_match_target_bits - fine_bits);

    uint64_t lo = r_start, hi = r_end;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        uint32_t t   = (sorted_mi[mid] & target_mask) >> shift;
        if (t < fine_key) lo = mid + 1;
        else              hi = mid;
    }
    fine_offsets[tid] = lo;

    if (tid == total - 1) {
        fine_offsets[total] = bucket_offsets[num_buckets];
    }
}

__global__ __launch_bounds__(256, 4) void match_all_buckets(
    AesHashKeys keys,
    uint64_t const* __restrict__ sorted_meta,
    uint32_t const* __restrict__ sorted_mi,
    uint64_t const* __restrict__ d_offsets,
    uint64_t const* __restrict__ d_fine_offsets,
    uint32_t num_match_keys,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* __restrict__ out_meta,
    uint32_t* __restrict__ out_mi,
    uint32_t* __restrict__ out_xbits,
    unsigned long long* __restrict__ out_count,
    uint64_t out_capacity,
    uint32_t bucket_begin, uint32_t bucket_end)
{
    XCHPLOT2_AES_SMEM_DECL(sT);
    XCHPLOT2_AES_SMEM_LOAD(sT);
    __syncthreads();

    uint32_t bucket_id   = bucket_begin + blockIdx.y + gridDim.y * blockIdx.z;
    if (bucket_id >= bucket_end) return;
    uint32_t section_l   = bucket_id / num_match_keys;
    uint32_t match_key_r = bucket_id % num_match_keys;

    uint32_t section_r;
    {
        uint32_t mask = (1u << num_section_bits) - 1u;
        uint32_t rl   = ((section_l << 1) | (section_l >> (num_section_bits - 1))) & mask;
        uint32_t rl1  = (rl + 1) & mask;
        section_r = ((rl1 >> 1) | (rl1 << (num_section_bits - 1))) & mask;
    }

    uint64_t l_start = d_offsets[section_l * num_match_keys];
    uint64_t l_end   = d_offsets[(section_l + 1) * num_match_keys];
    uint32_t r_bucket = section_r * num_match_keys + match_key_r;

    uint64_t l = l_start + blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (l >= l_end) return;

    uint64_t meta_l = sorted_meta[l];

    uint32_t target_l = matching_target_smem(keys, 2u, match_key_r, meta_l, sT, 0)
                      & target_mask;

    // Fine-bucket pre-index; see T3Kernel.cu for rationale.
    uint32_t fine_shift = static_cast<uint32_t>(num_match_target_bits - fine_bits);
    uint32_t fine_key   = target_l >> fine_shift;
    uint64_t fine_idx   = (uint64_t(r_bucket) << fine_bits) | fine_key;
    uint64_t lo         = d_fine_offsets[fine_idx];
    uint64_t fine_hi    = d_fine_offsets[fine_idx + 1];
    uint64_t hi         = fine_hi;

    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        uint32_t target_mid = sorted_mi[mid] & target_mask;
        if (target_mid < target_l) lo = mid + 1;
        else                       hi = mid;
    }

    uint32_t test_mask = (num_test_bits >= 32) ? 0xFFFFFFFFu
                                                : ((1u << num_test_bits) - 1u);
    uint32_t info_mask = (num_match_info_bits >= 32) ? 0xFFFFFFFFu
                                                     : ((1u << num_match_info_bits) - 1u);
    int meta_bits = 2 * k;

    for (uint64_t r = lo; r < fine_hi; ++r) {
        uint32_t target_r = sorted_mi[r] & target_mask;
        if (target_r != target_l) break;

        uint64_t meta_r = sorted_meta[r];

        Result128 res = pairing_smem(keys, meta_l, meta_r, sT, 0);

        uint32_t test_result = res.r[3] & test_mask;
        if (test_result != 0) continue;

        uint32_t match_info_result = res.r[0] & info_mask;
        uint64_t meta_result_full = uint64_t(res.r[1]) | (uint64_t(res.r[2]) << 32);
        uint64_t meta_result = (meta_bits == 64)
                               ? meta_result_full
                               : (meta_result_full & ((1ULL << meta_bits) - 1ULL));

        uint32_t x_bits_l = static_cast<uint32_t>((meta_l >> k) >> half_k);
        uint32_t x_bits_r = static_cast<uint32_t>((meta_r >> k) >> half_k);
        uint32_t x_bits   = (x_bits_l << half_k) | x_bits_r;

        unsigned long long out_idx = atomicAdd(out_count, 1ULL);
        if (out_idx >= out_capacity) return;

        out_meta [out_idx] = meta_result;
        out_mi   [out_idx] = match_info_result;
        out_xbits[out_idx] = x_bits;
    }
}

// match_all_buckets_split: Tiny tier variant — reads meta_l from a
// per-section L slice and (meta_r, mi_r) from a per-section / per-bucket
// R slice instead of full-cap arrays. The d_offsets / d_fine_offsets
// tables are still built once on the full t1 stream (host-side via
// the Phase 1.6d host prepare in the Tiny path); the kernel converts
// global l/r indices into slice-local indices via subtraction of the
// caller-supplied section_*_row_start.
//
// Direct CUDA translation of SYCL's launch_t2_match_section_pair_split
// (T2OffsetsSycl.cpp). Same per-thread body as match_all_buckets above;
// only the meta_l / meta_r / target_mid reads index into the slices.
__global__ __launch_bounds__(256, 4) void match_all_buckets_split(
    AesHashKeys keys,
    uint64_t const* __restrict__ meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* __restrict__ meta_r_slice,
    uint32_t const* __restrict__ mi_r_slice,
    uint64_t section_r_row_start,
    uint64_t const* __restrict__ d_offsets,
    uint64_t const* __restrict__ d_fine_offsets,
    uint32_t num_match_keys,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* __restrict__ out_meta,
    uint32_t* __restrict__ out_mi,
    uint32_t* __restrict__ out_xbits,
    unsigned long long* __restrict__ out_count,
    uint64_t out_capacity,
    uint32_t bucket_begin, uint32_t bucket_end)
{
    XCHPLOT2_AES_SMEM_DECL(sT);
    XCHPLOT2_AES_SMEM_LOAD(sT);
    __syncthreads();

    uint32_t bucket_id   = bucket_begin + blockIdx.y + gridDim.y * blockIdx.z;
    if (bucket_id >= bucket_end) return;
    uint32_t section_l   = bucket_id / num_match_keys;
    uint32_t match_key_r = bucket_id % num_match_keys;

    uint32_t section_r;
    {
        uint32_t mask = (1u << num_section_bits) - 1u;
        uint32_t rl   = ((section_l << 1) | (section_l >> (num_section_bits - 1))) & mask;
        uint32_t rl1  = (rl + 1) & mask;
        section_r = ((rl1 >> 1) | (rl1 << (num_section_bits - 1))) & mask;
    }

    uint64_t l_start = d_offsets[section_l * num_match_keys];
    uint64_t l_end   = d_offsets[(section_l + 1) * num_match_keys];
    uint32_t r_bucket = section_r * num_match_keys + match_key_r;

    uint64_t l = l_start + blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    if (l >= l_end) return;

    uint64_t meta_l = meta_l_slice[l - section_l_row_start];

    uint32_t target_l = matching_target_smem(keys, 2u, match_key_r, meta_l, sT, 0)
                      & target_mask;

    uint32_t fine_shift = static_cast<uint32_t>(num_match_target_bits - fine_bits);
    uint32_t fine_key   = target_l >> fine_shift;
    uint64_t fine_idx   = (uint64_t(r_bucket) << fine_bits) | fine_key;
    uint64_t lo         = d_fine_offsets[fine_idx];
    uint64_t fine_hi    = d_fine_offsets[fine_idx + 1];
    uint64_t hi         = fine_hi;

    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        uint32_t target_mid = mi_r_slice[mid - section_r_row_start] & target_mask;
        if (target_mid < target_l) lo = mid + 1;
        else                       hi = mid;
    }

    uint32_t test_mask = (num_test_bits >= 32) ? 0xFFFFFFFFu
                                                : ((1u << num_test_bits) - 1u);
    uint32_t info_mask = (num_match_info_bits >= 32) ? 0xFFFFFFFFu
                                                     : ((1u << num_match_info_bits) - 1u);
    int meta_bits = 2 * k;

    for (uint64_t r = lo; r < fine_hi; ++r) {
        uint64_t r_off    = r - section_r_row_start;
        uint32_t target_r = mi_r_slice[r_off] & target_mask;
        if (target_r != target_l) break;

        uint64_t meta_r = meta_r_slice[r_off];

        Result128 res = pairing_smem(keys, meta_l, meta_r, sT, 0);

        uint32_t test_result = res.r[3] & test_mask;
        if (test_result != 0) continue;

        uint32_t match_info_result = res.r[0] & info_mask;
        uint64_t meta_result_full = uint64_t(res.r[1]) | (uint64_t(res.r[2]) << 32);
        uint64_t meta_result = (meta_bits == 64)
                               ? meta_result_full
                               : (meta_result_full & ((1ULL << meta_bits) - 1ULL));

        uint32_t x_bits_l = static_cast<uint32_t>((meta_l >> k) >> half_k);
        uint32_t x_bits_r = static_cast<uint32_t>((meta_r >> k) >> half_k);
        uint32_t x_bits   = (x_bits_l << half_k) | x_bits_r;

        unsigned long long out_idx = atomicAdd(out_count, 1ULL);
        if (out_idx >= out_capacity) return;

        out_meta [out_idx] = meta_result;
        out_mi   [out_idx] = match_info_result;
        out_xbits[out_idx] = x_bits;
    }
}

} // namespace

namespace {

struct T2Derived {
    uint32_t num_sections;
    uint32_t num_match_keys;
    uint32_t num_buckets;
    uint64_t fine_entries;
    size_t   bucket_bytes;
    size_t   fine_bytes;
    size_t   temp_needed;
    uint32_t target_mask;
    int      num_test_bits;
    int      num_info_bits;
    int      half_k;
    uint64_t l_count_max;
};

// Check shifts before deriving bucket counts, including on a sizing query.
bool t2_params_shift_safe(T2MatchParams const& params)
{
    return supported_plot_parameters(params.k, params.strength) &&
        params.num_section_bits > 0 && params.num_match_key_bits > 0 &&
        params.num_section_bits < 32 && params.num_match_key_bits < 32 &&
        params.num_match_target_bits > 0 && params.num_match_target_bits <= params.k &&
        params.fine_bits >= 0 && params.fine_bits <= params.num_match_target_bits &&
        params.num_section_bits + params.num_match_key_bits + params.fine_bits < 32;
}

T2Derived derive_t2(T2MatchParams const& params)
{
    T2Derived d{};
    d.num_sections    = 1u << params.num_section_bits;
    d.num_match_keys  = 1u << params.num_match_key_bits;
    d.num_buckets     = d.num_sections * d.num_match_keys;
    uint64_t const fine_count = 1ull << params.fine_bits;
    d.fine_entries    = uint64_t(d.num_buckets) * fine_count + 1;
    d.bucket_bytes    = sizeof(uint64_t) * (d.num_buckets + 1);
    d.fine_bytes      = sizeof(uint64_t) * d.fine_entries;
    d.temp_needed     = d.bucket_bytes + d.fine_bytes;
    d.target_mask     = (params.num_match_target_bits >= 32)
                          ? 0xFFFFFFFFu
                          : ((1u << params.num_match_target_bits) - 1u);
    d.num_test_bits   = params.num_match_key_bits;
    d.num_info_bits   = params.k;
    d.half_k          = params.k / 2;
    d.l_count_max =
        static_cast<uint64_t>(max_pairs_per_section(params.k, params.num_section_bits));
    return d;
}

} // namespace

cudaError_t launch_t2_match_prepare(
    uint8_t const* plot_id_bytes,
    T2MatchParams const& params,
    uint32_t const* d_sorted_mi,
    uint64_t t1_count,
    uint64_t* d_out_count,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream)
{
    if (!plot_id_bytes || !temp_bytes) return cudaErrorInvalidValue;
    if (params.k < 18 || params.k > 28) return cudaErrorInvalidValue;
    if (params.strength < 2)            return cudaErrorInvalidValue;
    if (!t2_params_shift_safe(params))  return cudaErrorInvalidValue;

    T2Derived const d = derive_t2(params);

    if (d_temp_storage == nullptr) {
        *temp_bytes = d.temp_needed;
        return cudaSuccess;
    }
    if (*temp_bytes < d.temp_needed)     return cudaErrorInvalidValue;
    if (!d_sorted_mi || !d_out_count)    return cudaErrorInvalidValue;

    auto* d_offsets      = reinterpret_cast<uint64_t*>(d_temp_storage);
    auto* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    {
        constexpr int kOffThreads = 256;
        unsigned off_blocks = static_cast<unsigned>(
            (d.num_buckets + 1 + kOffThreads - 1) / kOffThreads);
        compute_bucket_offsets<<<off_blocks, kOffThreads, 0, stream>>>(
            d_sorted_mi, t1_count,
            params.num_match_target_bits,
            d.num_buckets,
            d_offsets);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    uint32_t fine_threads_total = d.num_buckets * uint32_t(1ull << params.fine_bits);
    unsigned fine_blocks = (fine_threads_total + 255) / 256;
    compute_fine_bucket_offsets<<<fine_blocks, 256, 0, stream>>>(
        d_sorted_mi, d_offsets,
        params.num_match_target_bits, params.fine_bits,
        d.num_buckets, d_fine_offsets);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaMemsetAsync(d_out_count, 0, sizeof(uint64_t), stream);
}

cudaError_t launch_t2_match_range(
    uint8_t const* plot_id_bytes,
    T2MatchParams const& params,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_mi,
    uint64_t /*t1_count*/,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream)
{
    if (!plot_id_bytes || !d_temp_storage)  return cudaErrorInvalidValue;
    if (params.k < 18 || params.k > 28)     return cudaErrorInvalidValue;
    if (params.strength < 2)                return cudaErrorInvalidValue;
    if (!t2_params_shift_safe(params))      return cudaErrorInvalidValue;
    if (!d_sorted_meta || !d_sorted_mi ||
        !d_out_meta || !d_out_mi || !d_out_xbits || !d_out_count)
    {
        return cudaErrorInvalidValue;
    }

    T2Derived const d = derive_t2(params);
    if (bucket_end > d.num_buckets) return cudaErrorInvalidValue;
    if (bucket_end <= bucket_begin) return cudaSuccess;  // empty range

    uint32_t const num_buckets_in_range = bucket_end - bucket_begin;

    constexpr int kThreads = 256;
    uint64_t blocks_x_u64 = (d.l_count_max + kThreads - 1) / kThreads;
    if (blocks_x_u64 > UINT_MAX) return cudaErrorInvalidValue;
    unsigned const grid_y = std::min(num_buckets_in_range, 65535u);
    dim3 grid(static_cast<unsigned>(blocks_x_u64), grid_y, (num_buckets_in_range + grid_y - 1) / grid_y);

    auto const* d_offsets      = reinterpret_cast<uint64_t const*>(d_temp_storage);
    auto const* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    AesHashKeys keys = make_keys(plot_id_bytes);

    match_all_buckets<<<grid, kThreads, 0, stream>>>(
        keys, d_sorted_meta, d_sorted_mi,
        d_offsets, d_fine_offsets,
        d.num_match_keys,
        params.k, params.num_section_bits,
        params.num_match_target_bits, params.fine_bits,
        d.target_mask, d.num_test_bits, d.num_info_bits, d.half_k,
        d_out_meta, d_out_mi, d_out_xbits,
        reinterpret_cast<unsigned long long*>(d_out_count),
        capacity,
        bucket_begin, bucket_end);
    return cudaGetLastError();
}

// Tiny tier T2 match: meta_l is a per-section L slice; meta_r + mi_r
// are per-bucket R slices. Used by the per-bucket-pair sub-section
// loop where each pass holds only the L section's meta + ONE R
// bucket's meta+mi co-resident on device — drops T2 match phase peak
// from ~452 MB (full per-section L+R) to ~264 MB (full L + one R
// bucket) at k=26.
//
// Caller passes section_l_row_start = h_t2_bucket_offsets[section_l*nmk]
// and section_r_row_start = h_t2_bucket_offsets[r_bucket_id] (the
// latter for sub-bucket R slices). The kernel converts global l/r
// indices into slice-local indices via subtraction.
//
// Mirrors SYCL's launch_t2_match_section_pair_split (Phase 1.6b).
cudaError_t launch_t2_match_section_pair_split_range(
    uint8_t const* plot_id_bytes,
    T2MatchParams const& params,
    uint64_t const* d_meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint32_t const* d_mi_r_slice,
    uint64_t section_r_row_start,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream)
{
    if (!plot_id_bytes || !d_temp_storage)  return cudaErrorInvalidValue;
    if (params.k < 18 || params.k > 28)     return cudaErrorInvalidValue;
    if (params.strength < 2)                return cudaErrorInvalidValue;
    if (!t2_params_shift_safe(params))      return cudaErrorInvalidValue;
    if (!d_meta_l_slice || !d_meta_r_slice || !d_mi_r_slice ||
        !d_out_meta || !d_out_mi || !d_out_xbits || !d_out_count)
    {
        return cudaErrorInvalidValue;
    }

    T2Derived const d = derive_t2(params);
    if (bucket_end > d.num_buckets) return cudaErrorInvalidValue;
    if (bucket_end <= bucket_begin) return cudaSuccess;

    uint32_t const num_buckets_in_range = bucket_end - bucket_begin;

    constexpr int kThreads = 256;
    uint64_t blocks_x_u64 = (d.l_count_max + kThreads - 1) / kThreads;
    if (blocks_x_u64 > UINT_MAX) return cudaErrorInvalidValue;
    unsigned const grid_y = std::min(num_buckets_in_range, 65535u);
    dim3 grid(static_cast<unsigned>(blocks_x_u64), grid_y, (num_buckets_in_range + grid_y - 1) / grid_y);

    auto const* d_offsets      = reinterpret_cast<uint64_t const*>(d_temp_storage);
    auto const* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    AesHashKeys keys = make_keys(plot_id_bytes);

    match_all_buckets_split<<<grid, kThreads, 0, stream>>>(
        keys,
        d_meta_l_slice, section_l_row_start,
        d_meta_r_slice, d_mi_r_slice, section_r_row_start,
        d_offsets, d_fine_offsets,
        d.num_match_keys,
        params.k, params.num_section_bits,
        params.num_match_target_bits, params.fine_bits,
        d.target_mask, d.num_test_bits, d.num_info_bits, d.half_k,
        d_out_meta, d_out_mi, d_out_xbits,
        reinterpret_cast<unsigned long long*>(d_out_count),
        capacity,
        bucket_begin, bucket_end);
    return cudaGetLastError();
}

cudaError_t launch_t2_match(
    uint8_t const* plot_id_bytes,
    T2MatchParams const& params,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_mi,
    uint64_t t1_count,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t capacity,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream)
{
    // Single-shot wrapper: prepare + one full-range match. Preserves
    // the original API for pool path, test mode, and parity tests.
    cudaError_t err = launch_t2_match_prepare(
        plot_id_bytes, params, d_sorted_mi, t1_count,
        d_out_count, d_temp_storage, temp_bytes, stream);
    if (err != cudaSuccess) return err;
    if (d_temp_storage == nullptr) return cudaSuccess;  // size-query path

    T2Derived const d = derive_t2(params);
    return launch_t2_match_range(
        plot_id_bytes, params,
        d_sorted_meta, d_sorted_mi, t1_count,
        d_out_meta, d_out_mi, d_out_xbits, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/d.num_buckets, stream);
}

} // namespace pos2gpu
