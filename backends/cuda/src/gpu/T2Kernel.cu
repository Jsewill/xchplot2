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
#include "gpu/MatchCandidates.cuh"
#include "gpu/MatchIndex.cuh"
#include "gpu/T2Kernel.cuh"
#include "host/PlotParameters.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace pos2gpu {

template __global__ void compute_match_offsets(uint32_t const*, uint64_t, int, uint32_t, uint64_t*);
template __global__ void index_targets(uint32_t const*, uint64_t, uint64_t const*, uint32_t, uint32_t, int, uint32_t*);

T2MatchParams make_t2_params(int k, int strength)
{
    validate_plot_parameters(k, strength);
    T2MatchParams p{};
    p.k                     = k;
    p.strength              = strength;
    p.num_section_bits      = plot_format::section_bits;
    p.num_match_key_bits    = strength; // T2 uses strength match_key bits
    p.num_match_target_bits = k - p.num_section_bits - p.num_match_key_bits;
    if (supported_plot_parameters(k, strength))
        p.fine_bits = streaming_match_index_bits(p.num_section_bits + p.num_match_key_bits, p.num_match_target_bits);
    return p;
}

namespace {

#ifdef XCHPLOT2_CUDA_AJ
constexpr unsigned min_blocks = 5;
#else
constexpr unsigned min_blocks = 4;
#endif

template<class Offset>
__global__ __launch_bounds__(256, min_blocks) void match_all_buckets(
    AesHashKeys keys,
    uint64_t const* __restrict__ meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* __restrict__ meta_r_slice,
    uint32_t const* __restrict__ mi_r_slice,
    uint64_t section_r_row_start,
    uint64_t const* __restrict__ d_offsets,
    Offset const* __restrict__ index,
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
    __shared__ MatchCandidates<uint64_t, 191> pairs;
    typename decltype(pairs)::Lane lane_work{};
    pairs.reset();
    constexpr int banks = match_aes_banks<exact_match_offsets<Offset>>;
    __shared__ uint32_t sT[256 * (banks ? banks : 4)];
    if constexpr (banks) load_aes_t0_smem_rep<banks>(sT);
    else load_aes_tables_smem(sT);
    __syncthreads();

    uint32_t bucket_id   = bucket_begin + blockIdx.y + gridDim.y * blockIdx.z;
    if (bucket_id >= bucket_end) return;
    uint32_t section_l   = bucket_id / num_match_keys;
    uint32_t match_key_r = bucket_id % num_match_keys;

    uint32_t const section_r = matching_section(section_l, num_section_bits);

    uint64_t l_start = d_offsets[section_l * num_match_keys];
    uint64_t l_end   = d_offsets[(section_l + 1) * num_match_keys];
    uint32_t r_bucket = section_r * num_match_keys + match_key_r;

    uint64_t l = l_start + blockIdx.x * uint64_t(blockDim.x) + threadIdx.x;
    uint32_t test_mask = (num_test_bits >= 32) ? 0xFFFFFFFFu
                                                : ((1u << num_test_bits) - 1u);
    uint32_t info_mask = (num_match_info_bits >= 32) ? 0xFFFFFFFFu
                                                     : ((1u << num_match_info_bits) - 1u);
    int meta_bits = 2 * k;

    auto emit = [&](uint64_t meta_l, uint64_t meta_r) {
        auto const res = pairing_smem<banks>(keys, meta_l, meta_r, sT, 0);
        if (res.r[3] & test_mask) return;
        auto const idx = atomicAdd(out_count, 1ULL);
        if (idx < out_capacity) {
            uint64_t const meta = uint64_t(res.r[1]) | (uint64_t(res.r[2]) << 32);
            out_meta[idx] = meta_bits == 64 ? meta : meta & ((1ULL << meta_bits) - 1);
            out_mi[idx] = res.r[0] & info_mask;
            auto const left = static_cast<uint32_t>((meta_l >> k) >> half_k);
            auto const right = static_cast<uint32_t>((meta_r >> k) >> half_k);
            out_xbits[idx] = (left << half_k) | right;
        }
    };

    for (; l < l_end; l += uint64_t(gridDim.x) * blockDim.x) {
        auto const meta_l = meta_l_slice[l - section_l_row_start];
        uint32_t target_l = matching_target_smem<banks>(keys, 2u, match_key_r, meta_l, sT, 0)
                          & target_mask;
        bool full = false;
        visit_matches(index, d_offsets, mi_r_slice, section_r_row_start, r_bucket,
                      num_match_target_bits, fine_bits, target_l, [&](uint64_t r) {
            pairs.add(meta_l, meta_r_slice[r], full, emit, lane_work);
        });
    }
    pairs.drain(emit, lane_work);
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
    if (!plot_id_bytes) return cudaErrorInvalidValue;
    return prepare_match_index(params, d_sorted_mi, t1_count, d_out_count, d_temp_storage, temp_bytes, stream);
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
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream)
{
    return launch_t2_match_section_pair_split_range(
        plot_id_bytes, params, d_sorted_meta, 0, d_sorted_meta, d_sorted_mi, 0,
        d_out_meta, d_out_mi, d_out_xbits, d_out_count, capacity,
        d_temp_storage, bucket_begin, bucket_end, stream);
}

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
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream, bool reuse_targets)
{
    if (!plot_id_bytes || !d_meta_l_slice || !d_meta_r_slice || !d_mi_r_slice ||
        !d_out_meta || !d_out_mi || !d_out_xbits || !d_out_count) return cudaErrorInvalidValue;
    auto const keys = make_keys(plot_id_bytes);
    return launch_match_batches(params, d_mi_r_slice, section_r_row_start, d_temp_storage,
        bucket_begin, bucket_end, stream,
        [&](dim3 grid, auto* offsets, auto* index, uint32_t first, uint32_t last) {
            match_all_buckets<<<grid, 256, 0, stream>>>(
                keys, d_meta_l_slice, section_l_row_start,
                d_meta_r_slice, d_mi_r_slice, section_r_row_start,
                offsets, index, 1u << params.num_match_key_bits,
                params.k, params.num_section_bits, params.num_match_target_bits, params.fine_bits,
                (1u << params.num_match_target_bits) - 1, params.num_match_key_bits,
                params.k, params.k / 2, d_out_meta, d_out_mi, d_out_xbits,
                reinterpret_cast<unsigned long long*>(d_out_count), capacity, first, last);
        }, reuse_targets);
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

    return launch_t2_match_range(
        plot_id_bytes, params,
        d_sorted_meta, d_sorted_mi, t1_count,
        d_out_meta, d_out_mi, d_out_xbits, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/match_buckets(params), stream);
}

} // namespace pos2gpu
