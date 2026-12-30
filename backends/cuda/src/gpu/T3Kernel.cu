// T3Kernel.cu — port of pos2-chip Table3Constructor.
//
// Differences from T2:
//   - Input is T2Pairing { meta(64), match_info(32), x_bits(32) }.
//   - matching_target uses table_id=3 and meta=T2Pairing.meta (no extra rounds).
//   - pairing_t3 only consumes test_result; no match_info / meta extraction
//     from the AES output. AES rounds = AES_PAIRING_ROUNDS (16), no strength
//     bonus.
//   - Emit T3Pairing { proof_fragment = FeistelCipher.encrypt(all_x_bits) }
//     where all_x_bits = (l.x_bits << k) | r.x_bits.

#include "gpu/AesGpu.cuh"
#include "gpu/AesHashGpu.cuh"
#include "gpu/MatchCandidates.cuh"
#include "gpu/MatchIndex.cuh"
#include "gpu/FeistelCipherGpu.cuh"
#include "gpu/T3Kernel.cuh"
#include "host/PlotParameters.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace pos2gpu {

T3MatchParams make_t3_params(int k, int strength)
{
    validate_plot_parameters(k, strength);
    T3MatchParams p{};
    p.k                     = k;
    p.strength              = strength;
    p.num_section_bits      = plot_format::section_bits;
    p.num_match_key_bits    = strength;
    p.num_match_target_bits = k - p.num_section_bits - p.num_match_key_bits;
    if (supported_plot_parameters(k, strength))
        p.fine_bits = streaming_match_index_bits(p.num_section_bits + p.num_match_key_bits, p.num_match_target_bits);
    return p;
}

namespace {

#ifdef XCHPLOT2_CUDA_AJ
constexpr unsigned match_threads = 320, min_blocks = 3;
#else
constexpr unsigned match_threads = 256, min_blocks = 4;
#endif

template<class Offset>
__global__ __launch_bounds__(match_threads, min_blocks) void match_all_buckets(
    AesHashKeys keys,
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDACC_VER_MAJOR__ >= 12
    const __grid_constant__ FeistelKey feistel,
#else
    const FeistelKey feistel,
#endif
    int64_t meta_l_index_bias, int64_t meta_r_index_bias,
    uint64_t const* __restrict__ meta_l_slice,
    uint32_t const* __restrict__ xbits_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* __restrict__ meta_r_slice,
    uint32_t const* __restrict__ xbits_r_slice,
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
    T3PairingGpu* __restrict__ out,
    unsigned long long* __restrict__ out_count,
    uint64_t out_capacity,
    uint32_t bucket_begin, uint32_t bucket_end)
{
    __shared__ MatchCandidates<uint64_t, 224> pairs;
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

    auto emit = [&](uint64_t left, uint64_t right) {
        auto const res = pairing_smem<banks>(keys, meta_l_slice[int64_t(left) + meta_l_index_bias], meta_r_slice[int64_t(right) + meta_r_index_bias], sT, 0);
        if (res.r[3] & test_mask) return;
        auto const idx = atomicAdd(out_count, 1ULL);
        if (idx < out_capacity) {
            uint64_t const bits = (uint64_t(xbits_l_slice[left]) << k) | xbits_r_slice[right];
            out[idx].proof_fragment = feistel_encrypt(feistel, bits);
        }
    };

    for (; l < l_end; l += uint64_t(gridDim.x) * blockDim.x) {
        auto const left = l - section_l_row_start;
        auto const meta_l = meta_l_slice[int64_t(left) + meta_l_index_bias];
        uint32_t target_l = matching_target_smem<banks>(keys, 3u, match_key_r, meta_l, sT, 0)
                          & target_mask;
        bool full = false;
        visit_matches(index, d_offsets, mi_r_slice, section_r_row_start, r_bucket,
                      num_match_target_bits, fine_bits, target_l, [&](uint64_t r) {
            pairs.add(left, r, full, emit, lane_work);
        });
    }
    pairs.drain(emit, lane_work);
}

// Full tables, paired metadata and Tiny slices differ only in where
// each logical row starts. Keep the key private to this launch so a
// second stream can prepare a different plot on the same GPU.
cudaError_t match_t3_rows(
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
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    int64_t meta_l_index_bias, int64_t meta_r_index_bias,
    cudaStream_t stream, bool reuse_targets = false)
{
    if (!plot_id_bytes || !d_meta_l_slice || !d_xbits_l_slice || !d_meta_r_slice ||
        !d_xbits_r_slice || !d_mi_r_slice || !d_out_pairings || !d_out_count ||
        !valid_match_params(params)) return cudaErrorInvalidValue;
    auto const feistel = make_feistel_key(plot_id_bytes, params.k);
    auto const keys = make_keys(plot_id_bytes);
    return launch_match_batches(params, d_mi_r_slice, section_r_row_start, d_temp_storage,
        bucket_begin, bucket_end, stream,
        [&](dim3 grid, auto* offsets, auto* index, uint32_t first, uint32_t last) {
            match_all_buckets<<<grid, match_threads, 0, stream>>>(
                keys, feistel, meta_l_index_bias, meta_r_index_bias,
                d_meta_l_slice, d_xbits_l_slice, section_l_row_start,
                d_meta_r_slice, d_xbits_r_slice, d_mi_r_slice, section_r_row_start,
                offsets, index, 1u << params.num_match_key_bits,
                params.k, params.num_section_bits, params.num_match_target_bits, params.fine_bits,
                (1u << params.num_match_target_bits) - 1, params.num_match_key_bits,
                d_out_pairings,
                reinterpret_cast<unsigned long long*>(d_out_count), capacity, first, last);
        }, reuse_targets, match_threads);
}

} // namespace

cudaError_t launch_t3_match_prepare(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint32_t const* d_sorted_mi,
    uint64_t t2_count,
    uint64_t* d_out_count,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream)
{
    if (!plot_id_bytes) return cudaErrorInvalidValue;
    return prepare_match_index(params, d_sorted_mi, t2_count, d_out_count, d_temp_storage, temp_bytes, stream);
}

cudaError_t launch_t3_match_range(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_xbits,
    uint32_t const* d_sorted_mi,
    uint64_t /*t2_count*/,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream)
{
    return match_t3_rows(plot_id_bytes, params, d_sorted_meta, d_sorted_xbits, 0,
                         d_sorted_meta, d_sorted_xbits, d_sorted_mi, 0,
                         d_out_pairings, d_out_count, capacity, d_temp_storage,
                         bucket_begin, bucket_end, 0, 0, stream);
}

cudaError_t launch_t3_match_section_pair_range(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_sorted_meta_slice,    // section_l + section_r rows, packed
    uint32_t const* d_sorted_xbits,         // full cap
    uint32_t const* d_sorted_mi,            // full cap
    uint64_t /*t2_count*/,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    int64_t meta_l_index_bias,
    int64_t meta_r_index_bias,
    cudaStream_t stream)
{
    return match_t3_rows(plot_id_bytes, params, d_sorted_meta_slice, d_sorted_xbits, 0,
                         d_sorted_meta_slice, d_sorted_xbits, d_sorted_mi, 0,
                         d_out_pairings, d_out_count, capacity, d_temp_storage,
                         bucket_begin, bucket_end, meta_l_index_bias, meta_r_index_bias, stream);
}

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
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream, bool reuse_targets)
{
    return match_t3_rows(plot_id_bytes, params, d_meta_l_slice, d_xbits_l_slice, section_l_row_start,
                         d_meta_r_slice, d_xbits_r_slice, d_mi_r_slice, section_r_row_start,
                         d_out_pairings, d_out_count, capacity, d_temp_storage,
                         bucket_begin, bucket_end, 0, 0, stream, reuse_targets);
}

cudaError_t launch_t3_match(
    uint8_t const* plot_id_bytes,
    T3MatchParams const& params,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_xbits,
    uint32_t const* d_sorted_mi,
    uint64_t t2_count,
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t capacity,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaStream_t stream)
{
    // Single-shot wrapper: prepare + one full-range match. Preserves
    // the original API for the pool path and parity tests.
    cudaError_t err = launch_t3_match_prepare(
        plot_id_bytes, params, d_sorted_mi, t2_count,
        d_out_count, d_temp_storage, temp_bytes, stream);
    if (err != cudaSuccess) return err;
    if (d_temp_storage == nullptr) return cudaSuccess;  // size-query path

    return launch_t3_match_range(
        plot_id_bytes, params,
        d_sorted_meta, d_sorted_xbits, d_sorted_mi, t2_count,
        d_out_pairings, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/match_buckets(params), stream);
}

uint32_t matching_section_host(uint32_t section_l, int num_section_bits)
{
    return matching_section(section_l, num_section_bits);
}

} // namespace pos2gpu
