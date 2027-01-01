// T1Kernel.cpp — port of pos2-chip Table1Constructor.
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
#include "gpu/MatchCandidatesSycl.hpp"
#include "host/PlotParameters.hpp"

#include "gpu/AesGpu.cuh"
#include "gpu/AesHashGpu.cuh"
#include "gpu/MatchDispatch.hpp"
#include "gpu/T1Kernel.cuh"
#include "gpu/T1Offsets.cuh"

#include <climits>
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

void launch_t1_match_prepare(
    uint8_t const* plot_id_bytes,
    T1MatchParams const& params,
    XsCandidateGpu const* d_sorted_xs,
    uint64_t total,
    uint64_t* d_out_count,
    void* d_temp_storage,
    size_t* temp_bytes,
    sycl::queue& q)
{
    if (!plot_id_bytes || !temp_bytes) throw std::invalid_argument("invalid argument to launch wrapper");

    auto const d = match_layout(params, 2);

    if (d_temp_storage == nullptr) {
        *temp_bytes = d.temp_needed;
        return;
    }
    if (*temp_bytes < d.temp_needed) throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_sorted_xs || !d_out_count)  throw std::invalid_argument("invalid argument to launch wrapper");

    auto* d_offsets      = reinterpret_cast<uint64_t*>(d_temp_storage);
    auto* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    launch_compute_bucket_offsets(
        d_sorted_xs, total,
        params.num_match_target_bits,
        d.num_buckets, d_offsets, q);
    launch_compute_fine_bucket_offsets(
        d_sorted_xs, d_offsets,
        params.num_match_target_bits, params.fine_bits,
        d.num_buckets, d_fine_offsets, q);
    q.memset(d_out_count, 0, sizeof(uint64_t)).wait();
}

void launch_t1_match_range(
    uint8_t const* plot_id_bytes,
    T1MatchParams const& params,
    XsCandidateGpu const* d_sorted_xs,
    uint64_t total,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint64_t* d_out_count,
    uint64_t capacity,
    void const* d_temp_storage,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, uint32_t* d_targets, uint32_t const* d_left_xs, bool reuse_targets, MatchOutput output)
{
    (void)total;
    if (!plot_id_bytes) throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_temp_storage)                throw std::invalid_argument("invalid argument to launch wrapper");
    if (!d_sorted_xs || !d_out_meta || !d_out_mi || !d_out_count)
        throw std::invalid_argument("invalid argument to launch wrapper");

    auto const d = match_layout(params, 2);
    if (bucket_end > d.num_buckets) throw std::invalid_argument("invalid argument to launch wrapper");
    if (bucket_end <= bucket_begin) return;
    if (d_left_xs && bucket_end - bucket_begin != 1)
        throw std::invalid_argument("separate left X values require a single match bucket");
    if (output == MatchOutput::by_section && (d_left_xs || params.num_section_bits != plot_format::section_bits))
        throw std::invalid_argument("sectioned T1 output requires the full four-section input");

    constexpr int kThreads = 256;
    uint64_t const blocks_x_u64 = (d.l_count_max + kThreads - 1) / kThreads;
    if (blocks_x_u64 > UINT_MAX) throw std::invalid_argument("invalid argument to launch wrapper");

    auto const* d_offsets      = reinterpret_cast<uint64_t const*>(d_temp_storage);
    auto const* d_fine_offsets = d_offsets + (d.num_buckets + 1);

    AesHashKeys keys = make_keys(plot_id_bytes);

    int const extra_rounds_bits = params.strength - 2;
    int const num_test_bits     = params.num_match_key_bits;
    int const num_info_bits     = params.k;

    for_t1_match_dispatch(bucket_begin, bucket_end, static_cast<uint32_t>(blocks_x_u64),
        extra_rounds_bits, q.get_device().get_backend() == sycl::backend::level_zero,
        [&](uint32_t first, uint32_t end, uint32_t left_group, uint32_t groups) {
            launch_t1_match_all_buckets(
                keys, d_sorted_xs, d_offsets, d_fine_offsets,
                d.num_match_keys, d.num_buckets,
                params.k, params.num_section_bits,
                params.num_match_target_bits, params.fine_bits,
                extra_rounds_bits, d.target_mask,
                num_test_bits, num_info_bits,
                d_out_meta, d_out_mi, d_out_count, capacity,
                left_group, groups, first, end, q, d_targets, d_left_xs, reuse_targets, output);
        });
}

void launch_t1_match(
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
    sycl::queue& q, uint32_t* d_targets)
{
    // Single-shot wrapper: prepare + one full-range match. Preserves
    // the original API for pool path, test mode, and parity tests.
    launch_t1_match_prepare(
        plot_id_bytes, params, d_sorted_xs, total,
        d_out_count, d_temp_storage, temp_bytes, q);
    if (d_temp_storage == nullptr) return;  // size-query path

    auto const d = match_layout(params, 2);
    launch_t1_match_range(
        plot_id_bytes, params, d_sorted_xs, total,
        d_out_meta, d_out_mi, d_out_count,
        capacity, d_temp_storage,
        /*bucket_begin=*/0, /*bucket_end=*/d.num_buckets, q,
        d_targets ? d_targets : pooled_match_targets(q, params.k, total, d, d_temp_storage, *temp_bytes));
}

} // namespace pos2gpu
