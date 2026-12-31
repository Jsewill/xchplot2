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
//         look up R entries with match_target == target_l
//         for each matching row:
//           pairing_t1(x_l, x_r); if test_result == 0, emit T1Pairing
//             { meta = (x_l << k) | x_r, match_info = pair.r[0] mask k }

#include "gpu/AesGpu.cuh"
#include "gpu/AesHashGpu.cuh"
#include "gpu/MatchCandidates.cuh"
#include "gpu/MatchIndex.cuh"
#include "gpu/T1Kernel.cuh"
#include "host/PlotParameters.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace pos2gpu {

T1MatchParams make_t1_params(int k, int strength)
{
    validate_plot_parameters(k, strength);
    T1MatchParams p{};
    p.k                     = k;
    p.strength              = strength;
    p.num_section_bits      = plot_format::section_bits;
    p.num_match_key_bits    = 2; // table_id == 1
    p.num_match_target_bits = k - p.num_section_bits - p.num_match_key_bits;
    return p;
}

namespace {

template<bool SeparateLeft, bool BySection, class Offset>
__global__ __launch_bounds__(match_threads<Offset>, 4) void match_all_buckets(
    AesHashKeys keys,
    XsCandidateGpu const* __restrict__ sorted_xs,
    uint32_t const* __restrict__ left_xs,
    uint64_t const* __restrict__ d_offsets, // [num_buckets+1]
    Offset const* __restrict__ index,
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
    constexpr int banks = match_aes_banks<exact_match_offsets<Offset>>;
    __shared__ uint32_t sT[256 * (banks ? banks : 4)];
    __shared__ MatchCandidates<uint32_t> pairs;
    if (threadIdx.x == 0) pairs.count = 0;
    if constexpr (banks) load_aes_t0_smem_rep<banks>(sT);
    else load_aes_tables_smem(sT);
    __syncthreads();

    uint32_t bucket_id   = bucket_begin + blockIdx.y;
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

    auto emit = [&](uint32_t left, uint32_t right) {
        auto const hash = pairing_smem<banks>(keys, left, right, sT, extra_rounds_bits);
        if (hash.r[3] & test_mask) return;
        auto const info = hash.r[0] & info_mask;
        auto const section = BySection ? info >> (num_match_info_bits - num_section_bits) : 0u;
        auto const row = atomicAdd(out_count + section, 1ULL);
        if (row < out_capacity) {
            auto const idx = section * out_capacity + row;
            out_meta[idx] = (uint64_t(left) << k) | right;
            out_mi[idx] = info;
        }
    };

    for (; l < l_end; l += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t const x_l = SeparateLeft ? left_xs[l - l_start] : sorted_xs[l].x;

        // Only T1 scales AES rounds with strength.
        auto const target_l = matching_target_smem<banks>(
            keys, 1u, match_key_r, uint64_t(x_l), sT, extra_rounds_bits) & target_mask;
        bool full = false;
        visit_matches(index, d_offsets, sorted_xs, 0, r_bucket,
                      num_match_target_bits, fine_bits, target_l, [&](uint64_t r) {
            pairs.add(x_l, sorted_xs[r].x, full, emit);
        });
    }
    pairs.drain(emit);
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
    return prepare_match_index(params, d_sorted_xs, total, d_out_count, d_temp_storage, temp_bytes, stream);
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
    void* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    cudaStream_t stream, uint32_t const* d_left_xs, bool reuse_targets, MatchOutput output)
{
    if (!plot_id_bytes || !d_sorted_xs || !d_out_meta || !d_out_mi || !d_out_count ||
        bucket_begin >= bucket_end || (d_left_xs && bucket_end - bucket_begin != 1)) return cudaErrorInvalidValue;
    if (output == MatchOutput::by_section && (d_left_xs || params.num_section_bits != 2))
        return cudaErrorInvalidValue;
    auto const keys = make_keys(plot_id_bytes);
    return launch_match_batches(params, d_sorted_xs, 0, d_temp_storage,
        bucket_begin, bucket_end, stream,
        [&](dim3 grid, unsigned threads, auto* offsets, auto* index, uint32_t first, uint32_t) {
            // Select the input format once per launch. Testing the buffer
            // inside the row loop also slows full-table matches.
            auto launch = [&]<bool SeparateLeft, bool BySection = false>() {
                match_all_buckets<SeparateLeft, BySection><<<grid, threads, 0, stream>>>(
                    keys, d_sorted_xs, d_left_xs, offsets, index, 1u << params.num_match_key_bits, first,
                    params.k, params.num_section_bits, params.num_match_target_bits, params.fine_bits,
                    params.strength - 2, (1u << params.num_match_target_bits) - 1,
                    params.num_match_key_bits, params.k, d_out_meta, d_out_mi,
                    reinterpret_cast<unsigned long long*>(d_out_count), capacity);
            };
            if (d_left_xs) launch.template operator()<true>();
            else if (output == MatchOutput::by_section) launch.template operator()<false, true>();
            else launch.template operator()<false>();
        }, reuse_targets);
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

    return launch_t1_match_range(
        plot_id_bytes, params,
        d_sorted_xs, total,
        d_out_meta, d_out_mi, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/match_buckets(params), stream);
}

} // namespace pos2gpu
