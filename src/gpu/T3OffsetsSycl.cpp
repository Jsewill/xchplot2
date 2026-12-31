// T3OffsetsSycl.cpp — SYCL implementation of T3's match kernel.
// The parallel_for captures the plot's FeistelKey by value.

#include "host/PlotRuntimeOptions.hpp"
#include "gpu/MatchCandidatesSycl.hpp"
#include "gpu/MatchKernelCommon.cuh"
#include "gpu/SyclBackend.hpp"
#include "gpu/T2Offsets.cuh"
#include "gpu/T3Offsets.cuh"
#include "host/PoolSizing.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace pos2gpu {

namespace {

// T2 and T3 share one candidate buffer; they are never live at the same
// time. The test accepts one in 2^strength candidates, so shared sizing
// keeps 50% headroom above that candidate:output ratio. At strength two
// the multiplier is 6; it grows with the match-key count to preserve
// per-bucket capacity at higher strengths. See
// sycl_backend::acquire_twophase_scratch in SyclBackend.hpp.
//
// Under-sizing is safe, not fatal: a bucket that overruns cand_cap sets the
// sticky overflow flag. The two-phase match restores the original output
// count so its caller can retry the entire range with the single kernel.

// ---- Phase 2 prototype: two-phase T3 match ----------------------------
//
// ncu on the single-kernel launch_t3_match_all_buckets showed ~61%
// Speed-of-Light, latency-bound, with only ~12.5 of 32 warp lanes active:
// each thread runs one l-entry through a *variable-length* inner r-loop,
// and the expensive pairing AES (32 rounds) + Feistel sit inside that
// divergent loop. This splits the work in two:
//
//   Phase A — enumerate: one thread per l-entry. Does matching_target
//     AES + binary search + the r-loop, but only EMITS {l, r} candidate
//     index pairs (8 B each) to a scratch buffer. No pairing/Feistel.
//     Still divergent in the r-loop, but the loop body is now a cheap
//     atomic store, not 32 AES rounds.
//   Phase B — process: one thread per candidate pair. Re-gathers
//     meta/xbits, runs the pairing AES + test + Feistel + output write.
//     Fully convergent — every thread does exactly one pairing.
//
// Tiled one bucket at a
// time so the candidate scratch stays small (~1 GB at k=28) and the
// path works regardless of card size. Output order still races on the
// atomic, which is fine — T3 output is sorted by proof_fragment
// afterward.
//
// With no scratch, the output counter is untouched. On overflow, restore
// its original value so the single-kernel path can retry the entire range.
[[nodiscard]] bool run_t3_match_twophase(
    AesHashKeys const& keys,
    FeistelKey const& fk,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_xbits,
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
    T3PairingGpu* d_out_pairings,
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
    // Shorter T3 grids on the RTX 3070 favor the scalar reservations.
    bool const batch = k == 28 && batch_match_slots(q, num_test_bits);

    // Per-bucket candidate scratch: {u32 l, u32 r} per pair. The test filter
    // passes one in num_match_keys candidates. Shared sizing keeps headroom
    // above that ratio at every strength. T2 and T3 reuse the same per-queue
    // allocation; overflow still selects the allocation-free fallback.
    auto* scratch_p = sycl_backend::acquire_twophase_scratch(q, cand_cap);
    if (!scratch_p) return false;   // over budget or OOM → single-kernel path
    auto& scratch = *scratch_p;
    uint64_t saved_count;
    sycl_backend::copy_twophase_counter(q, &saved_count, d_out_count, "T3 two-phase output count readback");
    uint32_t* d_cand_l     = scratch.d_cand_l;
    uint32_t* d_cand_r     = scratch.d_cand_r;
    uint64_t* d_cand_count = scratch.d_cand_count;
    uint32_t* d_overflow   = scratch.d_overflow;

    // Sticky overflow flag, checked once after the bucket loop. A
    // skewed bucket that blows past cand_cap must fail LOUDLY —
    // silently dropping candidates produces a plot that is no longer
    // byte-identical to the reference and farms fewer proofs, with
    // nothing to tell the user.
    q.memset(d_overflow, 0, sizeof(uint32_t)).wait();

    // Process one bucket per iteration: Phase A enumerates that bucket's
    // candidate pairs, Phase B drains them into the shared output.
    //
    // Production v2: all per-bucket ops chain through SYCL event deps —
    // memset → Phase A → Phase B → next bucket's memset — with zero host
    // sync per bucket. The previous prototype wrapped each op in
    // .wait() (4 host syncs × 16 buckets = 64/table/plot), which on a
    // multi-GPU host-bound pipeline added enough host overhead to flip
    // two-phase from a single-GPU win to a multi-GPU regression. With
    // event deps the only sync is one q.wait() at the end of the call
    // (or, in debug mode, a per-bucket readback for the candidate-count
    // print).
    //
    // Phase B is launched with a cand_cap-sized grid; each thread reads
    // the bucket's actual cand_n from the device counter and early-
    // returns if idx >= cand_n. That removes the need for a host
    // readback of cand_n to size Phase B's launch. Headroom in cand_cap
    // over-launches some threads, which do one comparison + return.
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
                        target = matching_target_smem(keys_copy, 3u, match_key_r, meta, sT, 0) & target_mask;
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
        auto e_phase_b = submit_match_phase(q, batch, [&]<bool Batch>(sycl::handler& h) {
            h.depends_on(e_phase_a);
            sycl::local_accessor<uint32_t, 1> sT_local{
                sycl::range<1>{4 * 256}, h};
            sycl::local_accessor<MatchGroupReservation, 1> group{sycl::range<1>{1}, h};
            h.parallel_for(
                sycl::nd_range<1>{ b_blocks_max * threads, threads },
                [=, keys_copy = keys, fk_copy = fk](sycl::nd_item<1> it) {
                    // Read this bucket's candidate count from the device
                    // counter. Phase A's writes are visible because Phase
                    // B depends on e_phase_a.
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
                    uint32_t l = 0, r = 0;
                    bool keep = false;
                    if (idx < cand_n) {
                        l = d_cand_l[idx];
                        r = d_cand_r[idx];
                        auto const res = pairing_smem(keys_copy, d_sorted_meta[l], d_sorted_meta[r], sT, 0);
                        uint32_t const mask = num_test_bits >= 32 ? UINT32_MAX : (1u << num_test_bits) - 1;
                        keep = !(res.r[3] & mask);
                    }
                    auto const out_idx = reserve_tested_match<Batch>(it, group[0], keep, d_out_count, out_capacity);
                    if (out_idx >= out_capacity) return;
                    uint64_t const bits = (uint64_t(d_sorted_xbits[l]) << k) | d_sorted_xbits[r];
                    d_out_pairings[out_idx].proof_fragment = feistel_encrypt(fk_copy, bits);
                });
        });

        // Optional debug print — adds one host sync per bucket. Off by
        // default; only useful for prototyping.
        if (dbg) {
            uint64_t cand_n_dbg = 0;
            q.submit([&](sycl::handler& h) {
                h.depends_on(e_phase_a);
                h.memcpy(&cand_n_dbg, d_cand_count, sizeof(uint64_t));
            }).wait();
            std::fprintf(stderr,
                "[t3-twophase] bucket %u: %llu candidates (cap %llu)%s\n",
                b, static_cast<unsigned long long>(cand_n_dbg),
                static_cast<unsigned long long>(cand_cap),
                cand_n_dbg > cand_cap ? "  *** OVERFLOW ***" : "");
        }

        prev_event = e_phase_b;
        have_prev  = true;
    }

    // Single drain at the end — replaces the prototype's 64 per-table
    // q.wait()s with one. The caller of launch_t3_match_all_buckets
    // expects synchronous completion (no event return), so we still
    // wait here before returning. After the wait the cached scratch is
    // fully drained and ready for the next call on this queue; no free
    // — the per-queue cache owns the buffers for the process lifetime.
    q.wait();

    return sycl_backend::finish_twophase_match(q, d_overflow, d_out_count, saved_count);
}

// Two-phase variant of launch_t3_match_section_pair (streaming-tier
// Minimal). Same structure as run_t3_match_twophase but reads meta_l
// from a section-sliced buffer (caller guarantees bucket range fits in
// one section_l). xbits and mi remain full-cap (per the section_pair
// contract). Shares the same acquire_twophase_scratch per-queue cache.
// Returns false on candidate-scratch overflow (see run_t3_match_twophase).
[[nodiscard]] bool run_t3_match_section_pair_twophase(
    AesHashKeys const& keys,
    FeistelKey const& fk,
    uint64_t const* d_meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint64_t section_r_row_start,
    uint32_t const* d_sorted_xbits,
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
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    uint32_t* d_aes_tables,
    sycl::queue& q)
{
    uint32_t const num_buckets_in_range = bucket_end - bucket_begin;
    constexpr size_t threads = 256;
    size_t const blocks_x = static_cast<size_t>(
        (l_count_max + threads - 1) / threads);

    bool const dbg = pos2gpu::plot_runtime_options().gpu_trace;
    bool const batch = k == 28 && batch_match_slots(q, num_test_bits);

    uint64_t const cand_cap = twophase_candidate_capacity(out_capacity, num_buckets_in_range, num_match_keys);
    auto* scratch_p = sycl_backend::acquire_twophase_scratch(q, cand_cap);
    if (!scratch_p) return false;   // over budget or OOM → single-kernel path
    auto& scratch = *scratch_p;
    uint64_t saved_count;
    sycl_backend::copy_twophase_counter(q, &saved_count, d_out_count, "T3 two-phase output count readback");
    uint32_t* d_cand_l     = scratch.d_cand_l;
    uint32_t* d_cand_r     = scratch.d_cand_r;
    uint64_t* d_cand_count = scratch.d_cand_count;
    uint32_t* d_overflow   = scratch.d_overflow;

    // Sticky overflow flag — see run_t3_match_twophase.
    q.memset(d_overflow, 0, sizeof(uint32_t)).wait();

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
                        auto const meta = d_meta_l_slice[l - section_l_row_start];
                        target = matching_target_smem(keys_copy, 3u, match_key_r, meta, sT, 0) & target_mask;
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
        auto e_phase_b = submit_match_phase(q, batch, [&]<bool Batch>(sycl::handler& h) {
            h.depends_on(e_phase_a);
            sycl::local_accessor<uint32_t, 1> sT_local{
                sycl::range<1>{4 * 256}, h};
            sycl::local_accessor<MatchGroupReservation, 1> group{sycl::range<1>{1}, h};
            h.parallel_for(
                sycl::nd_range<1>{ b_blocks_max * threads, threads },
                [=, keys_copy = keys, fk_copy = fk](sycl::nd_item<1> it) {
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
                    uint32_t l = 0, r = 0;
                    bool keep = false;
                    if (idx < cand_n) {
                        l = d_cand_l[idx];
                        r = d_cand_r[idx];
                        auto const res = pairing_smem(keys_copy, d_meta_l_slice[l - section_l_row_start], d_meta_r_slice[r - section_r_row_start], sT, 0);
                        uint32_t const mask = num_test_bits >= 32 ? UINT32_MAX : (1u << num_test_bits) - 1;
                        keep = !(res.r[3] & mask);
                    }
                    auto const out_idx = reserve_tested_match<Batch>(it, group[0], keep, d_out_count, out_capacity);
                    if (out_idx >= out_capacity) return;
                    uint64_t const bits = (uint64_t(d_sorted_xbits[l]) << k) | d_sorted_xbits[r];
                    d_out_pairings[out_idx].proof_fragment = feistel_encrypt(fk_copy, bits);
                });
        });

        if (dbg) {
            uint64_t cand_n_dbg = 0;
            q.submit([&](sycl::handler& h) {
                h.depends_on(e_phase_a);
                h.memcpy(&cand_n_dbg, d_cand_count, sizeof(uint64_t));
            }).wait();
            std::fprintf(stderr,
                "[t3-twophase-sp] bucket %u: %llu candidates (cap %llu)%s\n",
                b, static_cast<unsigned long long>(cand_n_dbg),
                static_cast<unsigned long long>(cand_cap),
                cand_n_dbg > cand_cap ? "  *** OVERFLOW ***" : "");
        }

        prev_event = e_phase_b;
        have_prev  = true;
    }

    q.wait();

    return sycl_backend::finish_twophase_match(q, d_overflow, d_out_count, saved_count);
}

} // namespace

void launch_t3_match_all_buckets(
    AesHashKeys keys,
    FeistelKey fk,
    uint64_t const* d_sorted_meta,
    uint32_t const* d_sorted_xbits,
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
    T3PairingGpu* d_out_pairings,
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
        return out_capacity <= UINT32_MAX && run_t3_match_twophase(
            keys, fk, d_sorted_meta, d_sorted_xbits, d_sorted_mi,
            d_offsets, d_fine_offsets, num_match_keys,
            k, num_section_bits, num_match_target_bits, fine_bits,
            target_mask, num_test_bits,
            d_out_pairings, d_out_count, out_capacity, l_count_max,
            first, last, cand_cap, d_aes_tables, q);
    };
    auto fused = [&](uint32_t first, uint32_t last) {
        launch_t3_match_section_pair_split(keys, fk, d_sorted_meta, d_sorted_xbits, 0, d_sorted_meta,
            d_sorted_xbits, d_sorted_mi, 0, d_offsets, d_fine_offsets, num_match_keys, num_buckets,
            k, num_section_bits, num_match_target_bits, fine_bits, target_mask, num_test_bits,
            d_out_pairings, d_out_count, out_capacity, l_count_max, first, last, q, d_targets);
    };
    if (d_targets && !pooled_route) return fused(bucket_begin, bucket_end);
    dispatch_match_routes(pooled_route, bucket_begin, bucket_end, split, fused);
}

void launch_t3_match_section_pair(
    AesHashKeys keys,
    FeistelKey fk,
    uint64_t const* d_meta_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint64_t section_r_row_start,
    uint32_t const* d_sorted_xbits,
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
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, uint32_t* d_targets)
{
    if (bucket_end <= bucket_begin) return;

    uint32_t* d_aes_tables = sycl_backend::aes_tables_device(q);

    // Two-phase split, on by default (Minimal-tier path). u32 gate and
    // overflow fallback — see launch_t3_match_all_buckets.
    if (!d_targets && out_capacity <= UINT32_MAX && run_t3_match_section_pair_twophase(
            keys, fk, d_meta_l_slice, section_l_row_start,
            d_meta_r_slice, section_r_row_start,
            d_sorted_xbits, d_sorted_mi, d_offsets, d_fine_offsets,
            num_match_keys, k, num_section_bits, num_match_target_bits,
            fine_bits, target_mask, num_test_bits,
            d_out_pairings, d_out_count, out_capacity, l_count_max,
            bucket_begin, bucket_end, d_aes_tables, q)) {
        return;
    }

    // Metadata is already sliced; use the same row origins for the two
    // device-resident columns when the memory-bounded matcher consumes them.
    launch_t3_match_section_pair_split(keys, fk, d_meta_l_slice, d_sorted_xbits + section_l_row_start,
        section_l_row_start, d_meta_r_slice, d_sorted_xbits + section_r_row_start,
        d_sorted_mi + section_r_row_start, section_r_row_start, d_offsets, d_fine_offsets,
        num_match_keys, num_buckets, k, num_section_bits, num_match_target_bits, fine_bits, target_mask,
        num_test_bits, d_out_pairings, d_out_count, out_capacity, l_count_max, bucket_begin, bucket_end, q, d_targets);
}

void launch_t3_match_section_pair_split(
    AesHashKeys keys,
    FeistelKey fk,
    uint64_t const* d_meta_l_slice,
    uint32_t const* d_xbits_l_slice,
    uint64_t section_l_row_start,
    uint64_t const* d_meta_r_slice,
    uint32_t const* d_xbits_r_slice,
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
    T3PairingGpu* d_out_pairings,
    uint64_t* d_out_count,
    uint64_t out_capacity,
    uint64_t l_count_max,
    uint32_t bucket_begin,
    uint32_t bucket_end,
    sycl::queue& q, uint32_t* d_targets, bool reuse_targets)
{
    (void)num_buckets;
    if (bucket_end <= bucket_begin) return;

    uint32_t* d_aes_tables = sycl_backend::aes_tables_device(q);

    constexpr size_t threads = match_threads;
    uint32_t const blocks = static_cast<uint32_t>((l_count_max + threads - 1) / threads);
    using Pair = MatchPair<uint64_t>;
    bool const compact = local_match_pairs_fit<uint64_t>(q.get_device());
    uint32_t const test_mask = num_test_bits >= 32 ? UINT32_MAX : (1u << num_test_bits) - 1;
    submit_match_buckets(q, bucket_begin, bucket_end, blocks, d_mi_r_slice, section_r_row_start, d_offsets, d_fine_offsets,
                         d_targets, num_match_keys, num_section_bits, num_match_target_bits,
                         [&]<MatchKernel Kernel>(sycl::handler& h, uint32_t first, uint32_t count, auto const* index) {
        constexpr bool Replicated = Kernel == MatchKernel::Replicated;
        auto store = [=](Pair pair, Result128 const& hash) {
            if (hash.r[3] & test_mask) return;
            auto const idx = reserve_match_slot(d_out_count, out_capacity);
            if (idx >= out_capacity) return;
            auto const bits = (uint64_t(d_xbits_l_slice[pair.left]) << k) | d_xbits_r_slice[pair.right];
            d_out_pairings[idx].proof_fragment = feistel_encrypt(fk, bits);
        };

        if constexpr (Kernel == MatchKernel::Paired) {
            PairedMatchRange const range{d_offsets, first, num_match_keys, 0, blocks,
                                         num_match_target_bits, target_mask};
            auto const lookup = paired_match_lookup(index, d_mi_r_slice, section_r_row_start, num_section_bits, fine_bits);
            submit_fixsliced_matches<3>(q, h, count, range, lookup, keys, 0,
                [=](uint64_t l) { return l - section_l_row_start; },
                [](uint32_t r) { return r; },
                [=](uint64_t l) { return d_meta_l_slice[l]; },
                [=](uint64_t r) { return d_meta_r_slice[r]; }, store);
            return;
        }
        auto emit = [=](Pair pair, uint32_t const* tables) {
            store(pair, pairing_smem<Replicated>(keys, d_meta_l_slice[pair.left], d_meta_r_slice[pair.right], tables));
        };
        auto find_candidates = [=](sycl::nd_item<2> it, uint32_t const* tables, auto visit) {
            uint32_t const bucket = first + it.get_group(0);
            uint32_t const section = bucket / num_match_keys;
            uint32_t const key = bucket % num_match_keys;
            uint64_t const l = d_offsets[section * num_match_keys] + it.get_global_id(1);
            if (l >= d_offsets[(section + 1) * num_match_keys]) return;
            auto const left = l - section_l_row_start;
            auto const meta = d_meta_l_slice[left];
            auto const target = matching_target_smem<Replicated>(keys, 3u, key, meta, tables) & target_mask;
            auto const r_bucket = matching_section_r(section, num_section_bits) * num_match_keys + key;
            visit_matching_rows(index, d_mi_r_slice, section_r_row_start, r_bucket,
                                it.get_group(0), num_match_target_bits, fine_bits, target,
                                [&](uint64_t r) { visit(Pair{left, r}); });
        };
        sycl::nd_range<2> grid{sycl::range<2>{count, size_t{blocks} * threads}, sycl::range<2>{1, threads}};
        submit_match_candidates<uint64_t, Replicated>(h, grid, compact, d_aes_tables, find_candidates, emit);
    }, reuse_targets);
}

} // namespace pos2gpu
