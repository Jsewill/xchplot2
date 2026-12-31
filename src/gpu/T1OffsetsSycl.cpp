// One SYCL work-item per bucket finds the first qualifying row by binary
// search. The offset kernels wait for their results before returning.

#include "gpu/MatchCandidatesSycl.hpp"
#include "gpu/MatchKernelCommon.cuh"
#include "gpu/SyclBackend.hpp"
#include "gpu/T1Offsets.cuh"

#include <sycl/sycl.hpp>

namespace pos2gpu {


void launch_compute_bucket_offsets(
    XsCandidateGpu const* d_sorted,
    uint64_t total,
    int num_match_target_bits,
    uint32_t num_buckets,
    uint64_t* d_offsets,
    sycl::queue& q)
{
    constexpr size_t threads   = 256;
    size_t   const out_count   = static_cast<size_t>(num_buckets) + 1;
    size_t   const groups      = (out_count + threads - 1) / threads;

    q.parallel_for(
        sycl::nd_range<1>{ groups * threads, threads },
        [=](sycl::nd_item<1> it) {
            uint32_t b = static_cast<uint32_t>(it.get_global_id(0));
            if (b > num_buckets) return;
            if (b == num_buckets) { d_offsets[num_buckets] = total; return; }

            uint32_t bucket_shift = static_cast<uint32_t>(num_match_target_bits);
            uint64_t lo = 0, hi = total;
            while (lo < hi) {
                uint64_t mid = lo + ((hi - lo) >> 1);
                uint32_t v   = d_sorted[mid].match_info >> bucket_shift;
                if (v < b) lo = mid + 1;
                else       hi = mid;
            }
            d_offsets[b] = lo;
        }).wait();
}

void launch_compute_fine_bucket_offsets(
    XsCandidateGpu const* d_sorted,
    uint64_t const* d_bucket_offsets,
    int num_match_target_bits,
    int fine_bits,
    uint32_t num_buckets,
    uint64_t* d_fine_offsets,
    sycl::queue& q)
{
    constexpr size_t threads      = 256;
    uint32_t const   fine_count   = 1u << fine_bits;
    uint32_t const   total        = num_buckets * fine_count;
    size_t   const   groups       = (total + threads - 1) / threads;

    q.parallel_for(
        sycl::nd_range<1>{ groups * threads, threads },
        [=](sycl::nd_item<1> it) {
            uint32_t tid = static_cast<uint32_t>(it.get_global_id(0));
            if (tid >= total) return;

            uint32_t r_bucket = tid / fine_count;
            uint32_t fine_key = tid % fine_count;

            uint64_t r_start = d_bucket_offsets[r_bucket];
            uint64_t r_end   = d_bucket_offsets[r_bucket + 1];

            uint32_t target_mask = (num_match_target_bits >= 32)
                                    ? 0xFFFFFFFFu
                                    : ((1u << num_match_target_bits) - 1u);
            uint32_t shift = static_cast<uint32_t>(num_match_target_bits - fine_bits);

            uint64_t lo = r_start, hi = r_end;
            while (lo < hi) {
                uint64_t mid = lo + ((hi - lo) >> 1);
                uint32_t t   = (d_sorted[mid].match_info & target_mask) >> shift;
                if (t < fine_key) lo = mid + 1;
                else              hi = mid;
            }
            d_fine_offsets[tid] = lo;

            if (tid == total - 1) {
                d_fine_offsets[total] = d_bucket_offsets[num_buckets];
            }
        }).wait();
}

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
    sycl::queue& q, uint32_t* d_targets, uint32_t const* d_left_xs, bool reuse_targets, T1Output output)
{
    (void)num_buckets;
    if (bucket_end <= bucket_begin) return;

    uint32_t* d_aes_tables = sycl_backend::aes_tables_device(q);

    constexpr size_t threads = match_threads;
    using Pair = MatchPair<uint32_t>;
    bool const compact = local_match_pairs_fit<uint32_t>(q.get_device());
    uint32_t const test_mask = num_test_bits >= 32 ? UINT32_MAX : (1u << num_test_bits) - 1;
    uint32_t const info_mask = num_match_info_bits >= 32 ? UINT32_MAX : (1u << num_match_info_bits) - 1;
    // Keep the full-table kernel free of the per-row format test.
    auto launch = [&]<bool SeparateLeft>() {
        submit_match_buckets(q, bucket_begin, bucket_end, groups, d_sorted_xs, 0, d_offsets, d_fine_offsets,
                             d_targets, num_match_keys, num_section_bits, num_match_target_bits,
                             [&]<MatchKernel Kernel>(sycl::handler& h, uint32_t first, uint32_t count, auto const* index) {
            constexpr bool Replicated = Kernel == MatchKernel::Replicated;
            auto store = [=](auto pair, Result128 const& hash) {
                if (hash.r[3] & test_mask) return;
                auto const info = hash.r[0] & info_mask;
                auto const section = output == T1Output::by_section ? info >> (num_match_info_bits - num_section_bits) : 0u;
                auto const row = reserve_match_slot(d_out_count + section, out_capacity);
                if (row < out_capacity) {
                    auto const idx = section * out_capacity + row;
                    d_out_meta[idx] = (uint64_t(pair.left) << k) | pair.right;
                    d_out_mi[idx] = info;
                }
            };
            auto left = [=](uint64_t l) {
                if constexpr (SeparateLeft)
                    return d_left_xs[l - d_offsets[(first / num_match_keys) * num_match_keys]];
                else return d_sorted_xs[l].x;
            };
            if constexpr (Kernel == MatchKernel::Paired) {
                PairedMatchRange const range{d_offsets, first, num_match_keys, left_group, groups,
                                             num_match_target_bits, target_mask};
                auto const lookup = paired_match_lookup(index, d_sorted_xs, 0, num_section_bits, fine_bits);
                submit_fixsliced_matches<1>(q, h, count, range, lookup, keys, extra_rounds_bits,
                    left,
                    [=](uint32_t r) { return d_sorted_xs[r].x; },
                    [](uint64_t x) { return x; }, [](uint64_t x) { return x; }, store);
                return;
            }
            auto emit = [=](Pair pair, uint32_t const* tables) {
                store(pair, pairing_smem<Replicated>(keys, pair.left, pair.right, tables, extra_rounds_bits));
            };
            auto find_candidates = [=](sycl::nd_item<2> it, uint32_t const* tables, auto visit) {
                uint32_t const bucket = first + it.get_group(0);
                uint32_t const section = bucket / num_match_keys;
                uint32_t const key = bucket % num_match_keys;
                uint64_t const l = d_offsets[section * num_match_keys] +
                    (left_group + it.get_group(1)) * uint64_t(threads) + it.get_local_id(1);
                if (l >= d_offsets[(section + 1) * num_match_keys]) return;

                uint32_t const x_l = left(l);
                uint32_t const target = matching_target_smem<Replicated>(keys, 1u, key, x_l, tables, extra_rounds_bits) & target_mask;
                auto const r_bucket = matching_section_r(section, num_section_bits) * num_match_keys + key;
                visit_matching_rows(index, d_sorted_xs, 0, r_bucket,
                                    it.get_group(0), num_match_target_bits, fine_bits, target,
                                    [&](uint64_t r) { visit(Pair{x_l, d_sorted_xs[r].x}); });
            };

            sycl::nd_range<2> grid{sycl::range<2>{count, size_t{groups} * threads}, sycl::range<2>{1, threads}};
            submit_match_candidates<uint32_t, Replicated>(h, grid, compact, d_aes_tables, find_candidates, emit);
        }, reuse_targets);
    };
    if (d_left_xs) launch.template operator()<true>();
    else launch.template operator()<false>();
}

} // namespace pos2gpu
