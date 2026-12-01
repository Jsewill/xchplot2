// T1Kernel.cu — port of pos2-chip Table1Constructor.
//
// Algorithm (mirrors pos2-chip/src/plot/TableConstructorGeneric.hpp):
//
//   For each section_l in {0,1,2,3} (order doesn't affect the *set* of
//     T1Pairings produced; CPU iterates 3,0,2,1 but the post-construct
//     sort by match_info collapses ordering):
//     section_r = matching_section(section_l)
//     For each match_key_r in [0, num_match_keys):
//       L = sorted_xs[section_l..section_l+1)            (entire section)
//       R = sorted_xs in (section_r, match_key_r) bucket
//       For each L candidate (one thread):
//         target_l = matching_target(1, match_key_r, x_l) & target_mask
//         binary-search R for first entry with match_target == target_l
//         walk forward while still equal; for each:
//           pairing_t1(x_l, x_r); if test_result == 0, emit T1Pairing
//             { meta = (x_l << k) | x_r, match_info = pair.r[0] mask k }

#include "host/PoolSizing.hpp"

#include "gpu/AesGpu.cuh"
#include "gpu/AesHashGpu.cuh"
#include "gpu/MatchCandidates.cuh"
#include "gpu/T1Kernel.cuh"

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>

namespace pos2gpu {

T1MatchParams make_t1_params(int k, int strength)
{
    T1MatchParams p{};
    p.k                     = k;
    p.strength              = strength;
    p.num_section_bits      = (k < 28) ? 2 : (k - 26);
    p.num_match_key_bits    = 2; // table_id == 1
    p.num_match_target_bits = k - p.num_section_bits - p.num_match_key_bits;
    return p;
}

namespace {

// Mirrors pos2-chip/src/pos/ProofCore.hpp:198 matching_section.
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

// One thread per bucket: lower_bound on (sorted[i].match_info >> shift).
// Thread num_buckets writes the sentinel offsets[num_buckets] = total.
// Launched with blocks = (num_buckets + 1 + threads - 1) / threads.
__global__ void compute_bucket_offsets(
    XsCandidateGpu const* __restrict__ sorted,
    uint64_t total,
    int num_match_target_bits, // bucket id = match_info >> num_match_target_bits
    uint32_t num_buckets,      // num_sections * num_match_keys
    uint64_t* __restrict__ offsets) // offsets[num_buckets + 1]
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
        uint32_t bucket_mid = sorted[mid].match_info >> bucket_shift;
        if (bucket_mid < b) lo = mid + 1;
        else                hi = mid;
    }
    offsets[b] = lo;
}

// See T3Kernel.cu for the rationale. T1's sorted stream is
// XsCandidateGpu AoS; we read match_info directly from the struct.
__global__ void compute_fine_bucket_offsets(
    XsCandidateGpu const* __restrict__ sorted,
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
        uint32_t t   = (sorted[mid].match_info & target_mask) >> shift;
        if (t < fine_key) lo = mid + 1;
        else              hi = mid;
    }
    fine_offsets[tid] = lo;

    if (tid == total - 1) {
        fine_offsets[total] = bucket_offsets[num_buckets];
    }
}

// Fused match kernel: handles a contiguous bucket sub-range. blockIdx.y
// indexes within [bucket_begin, bucket_end); blockIdx.x slices L.
// Loads AES T-tables into shared memory once per block. Range launches
// (bucket_end - bucket_begin < num_buckets) accumulate into out_meta /
// out_mi via atomicAdd on out_count, so multiple passes that share the
// same outputs concatenate their results.
__global__ __launch_bounds__(256, 4) void match_all_buckets(
    AesHashKeys keys,
    XsCandidateGpu const* __restrict__ sorted_xs,
    uint64_t const* __restrict__ d_offsets, // [num_buckets+1]
    uint64_t const* __restrict__ d_fine_offsets,
    uint32_t num_match_keys,
    uint32_t bucket_begin,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    int extra_rounds_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    uint64_t* __restrict__ out_meta,
    uint32_t* __restrict__ out_mi,
    unsigned long long* __restrict__ out_count,
    uint64_t out_capacity)
{
    XCHPLOT2_AES_SMEM_DECL(sT);
    __shared__ MatchCandidates<uint32_t> pairs;
    if (threadIdx.x == 0) pairs.count = 0;
    XCHPLOT2_AES_SMEM_LOAD(sT);
    __syncthreads();

    uint32_t bucket_id   = bucket_begin + blockIdx.y;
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
    uint32_t test_mask = (num_test_bits >= 32) ? 0xFFFFFFFFu
                                                : ((1u << num_test_bits) - 1u);
    uint32_t info_mask = (num_match_info_bits >= 32) ? 0xFFFFFFFFu
                                                     : ((1u << num_match_info_bits) - 1u);

    auto emit = [&](uint32_t left, uint32_t right) {
        auto const hash = pairing_smem(keys, left, right, sT, extra_rounds_bits);
        if (hash.r[3] & test_mask) return;
        auto const idx = atomicAdd(out_count, 1ULL);
        if (idx < out_capacity) {
            out_meta[idx] = (uint64_t(left) << k) | right;
            out_mi[idx] = hash.r[0] & info_mask;
        }
    };

    if (l < l_end) {
        uint32_t x_l = sorted_xs[l].x;

        // Per pos2-chip/src/pos/ProofHashing.hpp:160, T1's matching_target uses
        // extra_rounds_bits = strength - 2 (only T1, not T2/T3). The kernel arg
        // already carries that value; we were passing 0 here, producing wrong
        // target_l values at strength > 2.
        uint32_t target_l = matching_target_smem(keys, 1u, match_key_r, uint64_t(x_l),
                                                  sT, extra_rounds_bits)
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
            uint32_t target_mid = sorted_xs[mid].match_info & target_mask;
            if (target_mid < target_l) lo = mid + 1;
            else                       hi = mid;
        }
        bool full = false;
        for (uint64_t r = lo; r < fine_hi && (sorted_xs[r].match_info & target_mask) == target_l; ++r) {
            uint32_t const right = sorted_xs[r].x;
            pairs.add(x_l, right, full, emit);
        }
    }
    pairs.drain(emit);
}

struct T1Derived {
    uint32_t num_buckets;
    uint32_t num_match_keys;
    size_t   bucket_bytes;
    size_t   fine_bytes;
    size_t   needed;
};

constexpr int kT1FineBits = 8;

inline T1Derived derive_t1(T1MatchParams const& params)
{
    T1Derived d{};
    uint32_t num_sections   = 1u << params.num_section_bits;
    d.num_match_keys        = 1u << params.num_match_key_bits;
    d.num_buckets           = num_sections * d.num_match_keys;
    uint64_t const fc       = 1ull << kT1FineBits;
    uint64_t const fine_ent = uint64_t(d.num_buckets) * fc + 1;
    d.bucket_bytes          = sizeof(uint64_t) * (d.num_buckets + 1);
    d.fine_bytes            = sizeof(uint64_t) * fine_ent;
    d.needed                = d.bucket_bytes + d.fine_bytes;
    return d;
}

} // namespace

cudaError_t launch_t1_match_prepare(
    T1MatchParams const& params,
    XsCandidateGpu const* d_sorted_xs,
    uint64_t total,
    uint64_t* d_out_count,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream)
{
    if (!temp_bytes)                     return cudaErrorInvalidValue;
    if (params.k < 18 || params.k > 28)  return cudaErrorInvalidValue;
    if (params.strength < 2)             return cudaErrorInvalidValue;
    if (params.num_match_target_bits <= kT1FineBits) return cudaErrorInvalidValue;

    T1Derived const d = derive_t1(params);

    if (d_temp_storage == nullptr) {
        *temp_bytes = d.needed;
        return cudaSuccess;
    }
    if (*temp_bytes < d.needed)          return cudaErrorInvalidValue;
    if (!d_sorted_xs || !d_out_count)    return cudaErrorInvalidValue;

    auto* d_offsets      = reinterpret_cast<uint64_t*>(d_temp_storage);
    auto* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    {
        constexpr int kOffThreads = 256;
        unsigned off_blocks = static_cast<unsigned>(
            (d.num_buckets + 1 + kOffThreads - 1) / kOffThreads);
        compute_bucket_offsets<<<off_blocks, kOffThreads, 0, stream>>>(
            d_sorted_xs, total,
            params.num_match_target_bits,
            d.num_buckets,
            d_offsets);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    uint64_t const fine_count = 1ull << kT1FineBits;
    uint32_t fine_threads_total = d.num_buckets * uint32_t(fine_count);
    unsigned fine_blocks = (fine_threads_total + 255) / 256;
    compute_fine_bucket_offsets<<<fine_blocks, 256, 0, stream>>>(
        d_sorted_xs, d_offsets,
        params.num_match_target_bits, kT1FineBits,
        d.num_buckets, d_fine_offsets);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    return cudaMemsetAsync(d_out_count, 0, sizeof(uint64_t), stream);
}

cudaError_t launch_t1_match_range(
    uint8_t const* plot_id_bytes,
    T1MatchParams const& params,
    XsCandidateGpu const* d_sorted_xs,
    uint64_t /*total*/,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream)
{
    if (!plot_id_bytes || !d_temp_storage) return cudaErrorInvalidValue;
    if (!d_sorted_xs || !d_out_meta || !d_out_mi || !d_out_count)
        return cudaErrorInvalidValue;
    if (bucket_begin >= bucket_end)        return cudaErrorInvalidValue;

    T1Derived const d = derive_t1(params);
    if (bucket_end > d.num_buckets)        return cudaErrorInvalidValue;

    auto const* d_offsets      = reinterpret_cast<uint64_t const*>(d_temp_storage);
    auto const* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    AesHashKeys keys = make_keys(plot_id_bytes);

    // Use the static per-section capacity as the over-launch upper
    // bound for blocks_x. Excess threads early-exit on `l >= l_end`
    // inside match_all_buckets. Same value across all section_l, so
    // safe under range launches.
    uint64_t l_count_max =
        static_cast<uint64_t>(max_pairs_per_section(params.k, params.num_section_bits));

    uint32_t target_mask = (params.num_match_target_bits >= 32)
                            ? 0xFFFFFFFFu
                            : ((1u << params.num_match_target_bits) - 1u);
    int extra_rounds_bits = params.strength - 2;
    int num_test_bits     = params.num_match_key_bits;
    int num_info_bits     = params.k;

    constexpr int kThreads = 256;
    uint64_t blocks_x_u64 = (l_count_max + kThreads - 1) / kThreads;
    if (blocks_x_u64 > UINT_MAX) return cudaErrorInvalidValue;
    uint32_t const range = bucket_end - bucket_begin;
    dim3 grid(static_cast<unsigned>(blocks_x_u64), range, 1);

    match_all_buckets<<<grid, kThreads, 0, stream>>>(
        keys, d_sorted_xs, d_offsets, d_fine_offsets,
        d.num_match_keys, bucket_begin,
        params.k, params.num_section_bits,
        params.num_match_target_bits, kT1FineBits,
        extra_rounds_bits, target_mask,
        num_test_bits, num_info_bits,
        d_out_meta, d_out_mi,
        reinterpret_cast<unsigned long long*>(d_out_count),
        capacity);
    return cudaGetLastError();
}

cudaError_t launch_t1_match(
    uint8_t const* plot_id_bytes,
    T1MatchParams const& params,
    XsCandidateGpu const* d_sorted_xs,
    uint64_t total,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint64_t* d_out_count,
    uint64_t capacity,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream)
{
    // Single-shot wrapper: prepare + one full-range match. Preserves
    // the original API for the pool path and parity tests.
    cudaError_t err = launch_t1_match_prepare(
        params, d_sorted_xs, total,
        d_out_count, d_temp_storage, temp_bytes, stream);
    if (err != cudaSuccess) return err;
    if (d_temp_storage == nullptr) return cudaSuccess;  // size-query path

    T1Derived const d = derive_t1(params);
    return launch_t1_match_range(
        plot_id_bytes, params,
        d_sorted_xs, total,
        d_out_meta, d_out_mi, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/d.num_buckets, stream);
}

} // namespace pos2gpu
