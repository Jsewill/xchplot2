// T2Kernel.cpp — port of pos2-chip Table2Constructor.
//
// Differences from T1 (see T1Kernel.cpp):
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
#include "gpu/T2Offsets.cuh"
#include "host/PoolSizing.hpp"
#include "gpu/MatchCandidatesSycl.hpp"
#include "host/PlotParameters.hpp"

#include <climits>
#include <cstdint>

namespace pos2gpu {

T2MatchParams make_t2_params(int k, int strength)
{
    validate_plot_parameters(k, strength);
    T2MatchParams p{};
    p.k                     = k;
    p.strength              = strength;
    p.num_section_bits      = plot_format::section_bits;
    p.num_match_key_bits    = strength; // T2 uses strength match_key bits
    p.num_match_target_bits = k - p.num_section_bits - p.num_match_key_bits;
    p.fine_bits = streaming_match_index_bits(p.num_section_bits + p.num_match_key_bits, p.num_match_target_bits);
    return p;
}

void launch_t2_match_prepare(
    uint8_t const* plot_id_bytes,
    T2MatchParams const& params,
    uint32_t const* d_sorted_mi,
    uint64_t t1_count,
    uint64_t* d_out_count,
    void* d_temp_storage,
    size_t* temp_bytes,
    sycl::queue& q)
{
    if (!plot_id_bytes || !temp_bytes) throw std::invalid_argument("invalid argument to launch wrapper");

    auto const d = match_layout(params, params.strength);

    if (d_temp_storage == nullptr) {
        *temp_bytes = d.temp_needed;
        return;
    }
    if (*temp_bytes < d.temp_needed) throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_sorted_mi || !d_out_count) throw std::invalid_argument("invalid argument to launch wrapper");

    auto* d_offsets      = reinterpret_cast<uint64_t*>(d_temp_storage);
    auto* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    launch_t2_compute_bucket_offsets(
        d_sorted_mi, t1_count,
        params.num_match_target_bits,
        d.num_buckets, d_offsets, q);
    launch_t2_compute_fine_bucket_offsets(
        d_sorted_mi, d_offsets,
        params.num_match_target_bits, params.fine_bits,
        d.num_buckets, d_fine_offsets, q);
    q.memset(d_out_count, 0, sizeof(uint64_t)).wait();
}

void launch_t2_match_range(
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
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, MatchRoute* pooled_route, uint32_t* d_targets)
{
    (void)t1_count;
    if (!plot_id_bytes) throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_temp_storage)                throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_sorted_meta || !d_sorted_mi ||
        !d_out_meta || !d_out_mi || !d_out_xbits || !d_out_count)
    {
        throw std::invalid_argument("invalid argument to launch wrapper");
    }

    auto const d = match_layout(params, params.strength);

    if (bucket_end > d.num_buckets) throw std::invalid_argument("invalid argument to launch wrapper");
    if (bucket_end <= bucket_begin) return;  // empty range is a no-op

    constexpr int kThreads = 256;
    uint64_t const blocks_x_u64 = (d.l_count_max + kThreads - 1) / kThreads;
    if (blocks_x_u64 > UINT_MAX) throw std::invalid_argument("invalid argument to launch wrapper");

    auto const* d_offsets      = reinterpret_cast<uint64_t const*>(d_temp_storage);
    auto const* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    AesHashKeys keys = make_keys(plot_id_bytes);

    launch_t2_match_all_buckets(
        keys, d_sorted_meta, d_sorted_mi,
        d_offsets, d_fine_offsets,
        d.num_match_keys, d.num_buckets,
        params.k, params.num_section_bits,
        params.num_match_target_bits, params.fine_bits,
        d.target_mask, params.num_match_key_bits, params.k, params.k / 2,
        d_out_meta, d_out_mi, d_out_xbits, d_out_count,
        capacity, d.l_count_max,
        bucket_begin, bucket_end,
        q, pooled_route, d_targets);
}

void launch_t2_match_section_pair_split_range(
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
    sycl::queue& q, uint32_t* d_targets, bool reuse_targets, MatchOutput output)
{
    if (!plot_id_bytes) throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_temp_storage)                throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_meta_l_slice || !d_meta_r_slice || !d_mi_r_slice ||
        !d_out_meta || !d_out_mi || !d_out_xbits || !d_out_count)
    {
        throw std::invalid_argument("invalid argument to launch wrapper");
    }

    auto const d = match_layout(params, params.strength);

    if (bucket_end > d.num_buckets) throw std::invalid_argument("invalid argument to launch wrapper");
    if (bucket_end <= bucket_begin) return;

    constexpr int kThreads = 256;
    uint64_t const blocks_x_u64 = (d.l_count_max + kThreads - 1) / kThreads;
    if (blocks_x_u64 > UINT_MAX) throw std::invalid_argument("invalid argument to launch wrapper");

    auto const* d_offsets      = reinterpret_cast<uint64_t const*>(d_temp_storage);
    auto const* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    AesHashKeys keys = make_keys(plot_id_bytes);

    launch_t2_match_section_pair_split(
        keys,
        d_meta_l_slice, section_l_row_start,
        d_meta_r_slice, d_mi_r_slice, section_r_row_start,
        const_cast<uint64_t*>(d_offsets),
        const_cast<uint64_t*>(d_fine_offsets),
        d.num_match_keys, d.num_buckets,
        params.k, params.num_section_bits,
        params.num_match_target_bits, params.fine_bits,
        d.target_mask, params.num_match_key_bits, params.k, params.k / 2,
        d_out_meta, d_out_mi, d_out_xbits, d_out_count,
        capacity, d.l_count_max,
        bucket_begin, bucket_end,
        q, d_targets, reuse_targets, output);
}

void launch_t2_match(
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
    sycl::queue& q, MatchRoute* pooled_route, uint32_t* d_targets)
{
    // Single-shot wrapper: prepare + one full-range match. Preserves the
    // original API for test-mode, the pool path, and parity-test callers.
    launch_t2_match_prepare(
        plot_id_bytes, params, d_sorted_mi, t1_count,
        d_out_count, d_temp_storage, temp_bytes, q);
    if (d_temp_storage == nullptr) return;  // size-query path

    auto const d = match_layout(params, params.strength);
    launch_t2_match_range(
        plot_id_bytes, params,
        d_sorted_meta, d_sorted_mi, t1_count,
        d_out_meta, d_out_mi, d_out_xbits, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/d.num_buckets, q, pooled_route,
        d_targets ? d_targets : pooled_match_targets(q, params.k, t1_count, d, d_temp_storage, *temp_bytes));
}

} // namespace pos2gpu
