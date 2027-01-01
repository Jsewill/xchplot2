// T2OffsetsSycl.cpp — SYCL implementation of T2's three backend-dispatched
// kernels. Pattern mirrors T1OffsetsSycl.cpp; reuses the shared SYCL
// queue + AES-table USM buffer from SyclBackend.hpp.

#include "host/PlotRuntimeOptions.hpp"
#include "gpu/MatchCandidatesSycl.hpp"
#include "gpu/MatchKernelCommon.cuh"
#include "gpu/SyclBackend.hpp"
#include "gpu/T2Offsets.cuh"
#include "host/PoolSizing.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace pos2gpu {

void launch_t2_compute_bucket_offsets(
    uint32_t const* d_sorted_mi,
    uint64_t total,
    int num_match_target_bits,
    uint32_t num_buckets,
    uint64_t* d_offsets,
    sycl::queue& q)
{
    constexpr size_t threads = 256;
    size_t   const out_count = static_cast<size_t>(num_buckets) + 1;
    size_t   const groups    = (out_count + threads - 1) / threads;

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
                uint32_t v   = d_sorted_mi[mid] >> bucket_shift;
                if (v < b) lo = mid + 1;
                else       hi = mid;
            }
            d_offsets[b] = lo;
        }).wait();
}

void launch_t2_compute_fine_bucket_offsets(
    uint32_t const* d_sorted_mi,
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
                uint32_t t   = (d_sorted_mi[mid] & target_mask) >> shift;
                if (t < fine_key) lo = mid + 1;
                else              hi = mid;
            }
            d_fine_offsets[tid] = lo;

            if (tid == total - 1) {
                d_fine_offsets[total] = d_bucket_offsets[num_buckets];
            }
        }).wait();
}

namespace {

// Candidate scratch comes from the ONE buffer that T2 and T3 share (see
// sycl_backend::acquire_twophase_scratch in SyclBackend.hpp — they are never
// live at the same time, so the peak is the max of the two, not their sum).
// The test accepts one in 2^strength candidates, so the shared sizing rule
// keeps 50% headroom above that candidate:output ratio. At strength two this
// is 6 x the average per-bucket output; higher strengths need a proportionally
// larger multiplier because they divide the same output among more buckets.

// ---- Phase 2 prototype: two-phase T2 match ----------------------------
//
// Mirrors run_t3_match_twophase (T3OffsetsSycl.cpp). The single-kernel
// launch_t2_match_all_buckets has the same divergent shape as T3 — one
// thread per l-entry with a variable-length inner r-loop and the 32-round
// pairing AES inside it. This splits it:
//   Phase A — enumerate {u32 l, u32 r} candidate index pairs
//     (matching_target AES + binary search + r-loop). No pairing.
//   Phase B — process the flat pair list convergently: one thread per
//     candidate does exactly one pairing AES + test + the T2 output
//     (meta / match_info / x_bits).
// Tiled one bucket at a time so the candidate scratch stays bounded.
//
// With no scratch, the output counter is untouched. On overflow, restore
// its original value so the single-kernel path can retry the entire range.
[[nodiscard]] bool run_t2_match_twophase(
    AesHashKeys const& keys,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_mi,
    uint64_t const* d_offsets,
    uint64_t const* d_fine_offsets,
    uint32_t num_match_keys,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    uint64_t cand_cap,
    uint32_t* d_aes_tables,
    sycl::queue& q)
{
    constexpr size_t threads = 256;
    size_t const blocks_x = static_cast<size_t>(
        (l_count_max + threads - 1) / threads);

    bool const dbg = pos2gpu::plot_runtime_options().gpu_trace;
    bool const batch = batch_match_slots(q, num_test_bits);

    // Per-bucket candidate scratch: {u32 l, u32 r}. The test filter passes
    // one in num_match_keys candidates. Shared sizing keeps headroom above
    // that ratio at every strength; overflow still rewinds and retries the
    // allocation-free path. T2 and T3 reuse the same per-queue allocation.
    auto* scratch_p = sycl_backend::acquire_twophase_scratch(q, cand_cap);
    if (!scratch_p) return false;   // over budget or OOM → single-kernel path
    auto& scratch = *scratch_p;
    uint64_t saved_count;
    sycl_backend::copy_twophase_counter(q, &saved_count, d_out_count, "T2 two-phase output count readback");
    uint32_t* d_cand_l     = scratch.d_cand_l;
    uint32_t* d_cand_r     = scratch.d_cand_r;
    uint64_t* d_cand_count = scratch.d_cand_count;
    uint32_t* d_overflow   = scratch.d_overflow;

    // Sticky overflow flag, checked once after the bucket loop —
    // silent candidate truncation would produce a plot that farms
    // fewer proofs with no diagnostic.
    q.memset(d_overflow, 0, sizeof(uint32_t)).wait();

    // Production v2: per-bucket ops chain through SYCL event deps —
    // memset → Phase A → Phase B → next bucket — with zero host sync per
    // bucket. See run_t3_match_twophase for the full rationale; this
    // mirrors that design.
    size_t const b_blocks_max = static_cast<size_t>(
        (cand_cap + threads - 1) / threads);

    sycl::event prev_event;
    bool have_prev = false;

    for (uint32_t b = bucket_begin; b < bucket_end; ++b) {
        auto e_memset = q.submit([&](sycl::handler& h) {
            if (have_prev) h.depends_on(prev_event);
            h.memset(d_cand_count, 0, sizeof(uint64_t));
        });

        // ---- Phase A: enumerate candidate (l, r) index pairs ----
        auto e_phase_a = submit_match_phase(q, batch, [&]<bool Batch>(sycl::handler& h) {
            h.depends_on(e_memset);
            sycl::local_accessor<uint32_t, 1> sT_local{
                sycl::range<1>{4 * 256}, h};
            sycl::local_accessor<MatchGroupReservation, 1> group{sycl::range<1>{1}, h};
            h.parallel_for(
                sycl::nd_range<1>{ blocks_x * threads, threads },
                [=, keys_copy = keys](sycl::nd_item<1> it) {
                    uint32_t bucket_id   = b;
                    uint32_t section_l   = bucket_id / num_match_keys;
                    uint32_t match_key_r = bucket_id % num_match_keys;

                    uint32_t section_r = pos2gpu::matching_section_r(section_l, num_section_bits);

                    uint64_t l_start = d_offsets[section_l * num_match_keys];
                    uint64_t l_end   = d_offsets[(section_l + 1) * num_match_keys];
                    uint32_t r_bucket = section_r * num_match_keys + match_key_r;
                    if (l_start + it.get_group(0) * threads >= l_end) return;

                    uint32_t* sT = &sT_local[0];
                    size_t local_id = it.get_local_id(0);
                    if (Batch && local_id == 0) group[0].used = 0;
                    #pragma unroll 1
                    for (size_t i = local_id; i < 4 * 256; i += threads) {
                        sT[i] = d_aes_tables[i];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    uint64_t const l = l_start + it.get_global_id(0);
                    uint64_t lo = 0, end = 0;
                    uint32_t target = 0;
                    if (l < l_end) {
                        auto const meta = d_sorted_meta[l];
                        target = matching_target_smem(keys_copy, 2u, match_key_r, meta, sT, 0) & target_mask;
                        uint64_t const fine = (uint64_t(r_bucket) << fine_bits) |
                            (target >> (num_match_target_bits - fine_bits));
                        end = d_fine_offsets[fine + 1];
                        lo = fine_bucket_lower_bound(d_sorted_mi, d_fine_offsets[fine], end, target, target_mask);
                    }
                    store_match_candidates<Batch>(it, group[0], l, lo, end, d_sorted_mi, target_mask, target,
                                           d_cand_l, d_cand_r, d_cand_count, cand_cap, d_overflow);
                });
        });

        // ---- Phase B: process this bucket's candidates convergently ----
        // cand_cap-sized grid; threads read the actual cand_n from the
        // device counter (Phase A's writes are visible via e_phase_a).
        auto e_phase_b = submit_match_phase(q, batch, [&]<bool Batch>(sycl::handler& h) {
            h.depends_on(e_phase_a);
            sycl::local_accessor<uint32_t, 1> sT_local{
                sycl::range<1>{4 * 256}, h};
            sycl::local_accessor<MatchGroupReservation, 1> group{sycl::range<1>{1}, h};
            h.parallel_for(
                sycl::nd_range<1>{ b_blocks_max * threads, threads },
                [=, keys_copy = keys](sycl::nd_item<1> it) {
                    uint64_t cand_n = *d_cand_count;
                    if (cand_n > cand_cap) cand_n = cand_cap;
                    // Only whole groups may leave before the shared-table barrier.
                    if (it.get_group(0) * threads >= cand_n) return;

                    uint32_t* sT = &sT_local[0];
                    size_t local_id = it.get_local_id(0);
                    if (Batch && local_id == 0) group[0].used = 0;
                    #pragma unroll 1
                    for (size_t i = local_id; i < 4 * 256; i += threads) {
                        sT[i] = d_aes_tables[i];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    uint64_t idx = it.get_global_id(0);
                    uint64_t meta_l = 0, meta_r = 0;
                    Result128 res{};
                    if (idx < cand_n) {
                        meta_l = d_sorted_meta[d_cand_l[idx]];
                        meta_r = d_sorted_meta[d_cand_r[idx]];
                        res = pairing_smem(keys_copy, meta_l, meta_r, sT, 0);
                    }
                    uint32_t const test_mask = num_test_bits >= 32 ? UINT32_MAX : (1u << num_test_bits) - 1;
                    bool const keep = idx < cand_n && !(res.r[3] & test_mask);
                    auto const out_idx = reserve_tested_match<Batch>(it, group[0], keep, d_out_count, out_capacity);
                    if (out_idx >= out_capacity) return;

                    uint32_t const info_mask = num_match_info_bits >= 32 ? UINT32_MAX : (1u << num_match_info_bits) - 1;
                    int const meta_bits = 2 * k;
                    uint32_t match_info_result = res.r[0] & info_mask;
                    uint64_t meta_result_full = uint64_t(res.r[1]) | (uint64_t(res.r[2]) << 32);
                    uint64_t meta_result = (meta_bits == 64)
                                            ? meta_result_full
                                            : (meta_result_full & ((1ULL << meta_bits) - 1ULL));

                    uint32_t x_bits_l = static_cast<uint32_t>((meta_l >> k) >> half_k);
                    uint32_t x_bits_r = static_cast<uint32_t>((meta_r >> k) >> half_k);
                    uint32_t x_bits   = (x_bits_l << half_k) | x_bits_r;

                    d_out_meta [out_idx] = meta_result;
                    d_out_mi   [out_idx] = match_info_result;
                    d_out_xbits[out_idx] = x_bits;
                });
        });

        // Optional debug print — adds one host sync per bucket.
        if (dbg) {
            uint64_t cand_n_dbg = 0;
            q.submit([&](sycl::handler& h) {
                h.depends_on(e_phase_a);
                h.memcpy(&cand_n_dbg, d_cand_count, sizeof(uint64_t));
            }).wait();
            std::fprintf(stderr,
                "[t2-twophase] bucket %u: %llu candidates (cap %llu)%s\n",
                b, static_cast<unsigned long long>(cand_n_dbg),
                static_cast<unsigned long long>(cand_cap),
                cand_n_dbg > cand_cap ? "  *** OVERFLOW ***" : "");
        }

        prev_event = e_phase_b;
        have_prev  = true;
    }

    // Single drain — the caller expects synchronous completion. After
    // the wait the cached scratch is fully drained for the next call;
    // no free — the per-queue cache owns the buffers.
    q.wait();

    return sycl_backend::finish_twophase_match(q, d_overflow, d_out_count, saved_count);
}

} // namespace

void launch_t2_match_all_buckets(
    AesHashKeys keys,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_mi,
    uint64_t const* d_offsets,
    uint64_t const* d_fine_offsets,
    uint32_t num_match_keys,
    uint32_t num_buckets,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, MatchRoute* pooled_route, uint32_t* d_targets)
{
    if (bucket_end <= bucket_begin) return;

    uint32_t* d_aes_tables = sycl_backend::aes_tables_device(q);

    // Sampling smaller bucket ranges leaves their per-bucket scratch size and
    // the shared output capacity unchanged. An overflow rewinds only that range.
    uint64_t const cand_cap = twophase_candidate_capacity(out_capacity, bucket_end - bucket_begin, num_match_keys);
    auto split = [&](uint32_t first, uint32_t last) {
        return out_capacity <= UINT32_MAX && run_t2_match_twophase(
            keys, d_sorted_meta, d_sorted_mi, d_offsets, d_fine_offsets,
            num_match_keys, k, num_section_bits, num_match_target_bits,
            fine_bits, target_mask, num_test_bits, num_match_info_bits, half_k,
            d_out_meta, d_out_mi, d_out_xbits, d_out_count, out_capacity,
            l_count_max, first, last, cand_cap, d_aes_tables, q);
    };
    auto fused = [&](uint32_t first, uint32_t last) {
        launch_t2_match_section_pair_split(keys, d_sorted_meta, 0, d_sorted_meta, d_sorted_mi, 0,
            d_offsets, d_fine_offsets, num_match_keys, num_buckets, k, num_section_bits, num_match_target_bits,
            fine_bits, target_mask, num_test_bits, num_match_info_bits, half_k, d_out_meta, d_out_mi,
            d_out_xbits, d_out_count, out_capacity, l_count_max, first, last, q, d_targets);
    };
    if (d_targets && !pooled_route) return fused(bucket_begin, bucket_end);
    dispatch_match_routes(pooled_route, bucket_begin, bucket_end, split, fused);
}

void launch_t2_match_section_pair_split(
    AesHashKeys keys,
    uint64_t const* d_meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint32_t const* d_mi_r_slice,
    uint64_t section_r_row_start,
    uint64_t const* d_offsets,
    uint64_t const* d_fine_offsets,
    uint32_t num_match_keys,
    uint32_t num_buckets,
    int k,
    int num_section_bits,
    int num_match_target_bits,
    int fine_bits,
    uint32_t target_mask,
    int num_test_bits,
    int num_match_info_bits,
    int half_k,
    uint64_t* d_out_meta,
    uint32_t* d_out_mi,
    uint32_t* d_out_xbits,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, uint32_t* d_targets, bool reuse_targets, MatchOutput output)
{
    (void)num_buckets;
    if (bucket_end <= bucket_begin) return;

    uint32_t* d_aes_tables = sycl_backend::aes_tables_device(q);

    constexpr size_t threads = match_threads;
    uint32_t const blocks = static_cast<uint32_t>((l_count_max + threads - 1) / threads);
    using Pair = MatchPair<uint64_t>;
    bool const compact = local_match_pairs_fit<uint64_t>(q.get_device());
    uint32_t const test_mask = num_test_bits >= 32 ? UINT32_MAX : (1u << num_test_bits) - 1;
    uint32_t const info_mask = num_match_info_bits >= 32 ? UINT32_MAX : (1u << num_match_info_bits) - 1;
    uint64_t const meta_mask = 2 * k == 64 ? UINT64_MAX : (uint64_t{1} << (2 * k)) - 1;
    submit_match_buckets(q, bucket_begin, bucket_end, blocks, d_mi_r_slice, section_r_row_start, d_offsets, d_fine_offsets,
                         d_targets, num_match_keys, num_section_bits, num_match_target_bits,
                         [&]<MatchKernel Kernel>(sycl::handler& h, uint32_t first, uint32_t count, auto const* index) {
        constexpr bool Replicated = Kernel == MatchKernel::Replicated;
        auto store = [=](Pair pair, Result128 const& hash) {
            if (hash.r[3] & test_mask) return;
            auto const info = hash.r[0] & info_mask;
            auto const idx = reserve_match_row(d_out_count, out_capacity, output, info,
                                               num_match_info_bits - num_section_bits);
            if (idx == UINT64_MAX) return;
            uint64_t const meta = uint64_t(hash.r[1]) | (uint64_t(hash.r[2]) << 32);
            d_out_meta[idx] = meta & meta_mask;
            d_out_mi[idx] = info;
            auto const left = uint32_t((pair.left >> k) >> half_k);
            auto const right = uint32_t((pair.right >> k) >> half_k);
            d_out_xbits[idx] = (left << half_k) | right;
        };

        if constexpr (Kernel == MatchKernel::Paired) {
            PairedMatchRange const range{d_offsets, first, num_match_keys, 0, blocks,
                                         num_match_target_bits, target_mask};
            auto const lookup = paired_match_lookup(index, d_mi_r_slice, section_r_row_start, num_section_bits, fine_bits);
            submit_fixsliced_matches<2>(q, h, count, range, lookup, keys, 0,
                [=](uint64_t l) { return d_meta_l_slice[l - section_l_row_start]; },
                [=](uint32_t r) { return d_meta_r_slice[r]; },
                [](uint64_t meta) { return meta; }, [](uint64_t meta) { return meta; }, store);
            return;
        }
        auto emit = [=](Pair pair, uint32_t const* tables) {
            store(pair, pairing_smem<Replicated>(keys, pair.left, pair.right, tables));
        };
        auto find_candidates = [=](sycl::nd_item<2> it, uint32_t const* tables, auto visit) {
            uint32_t const bucket = first + it.get_group(0);
            uint32_t const section = bucket / num_match_keys;
            uint32_t const key = bucket % num_match_keys;
            uint64_t const l = d_offsets[section * num_match_keys] + it.get_global_id(1);
            if (l >= d_offsets[(section + 1) * num_match_keys]) return;
            auto const left = l - section_l_row_start;
            auto const meta = d_meta_l_slice[left];
            auto const target = matching_target_smem<Replicated>(keys, 2u, key, meta, tables) & target_mask;
            auto const r_bucket = matching_section_r(section, num_section_bits) * num_match_keys + key;
            visit_matching_rows(index, d_mi_r_slice, section_r_row_start, r_bucket,
                                it.get_group(0), num_match_target_bits, fine_bits, target,
                                [&](uint64_t r) { visit(Pair{meta, d_meta_r_slice[r]}); });
        };
        sycl::nd_range<2> grid{sycl::range<2>{count, size_t{blocks} * threads}, sycl::range<2>{1, threads}};
        submit_match_candidates<uint64_t, Replicated>(h, grid, compact, d_aes_tables, find_candidates, emit);
    }, reuse_targets);
}

} // namespace pos2gpu
