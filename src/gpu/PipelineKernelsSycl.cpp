// PipelineKernelsSycl.cpp — SYCL implementation of the simple pipeline
// kernels. Mirrors PipelineKernelsCuda.cu; reuses the shared queue from
// SyclBackend.hpp. None of these touch AES so no T-table buffer is
// needed.

#include "gpu/PipelineKernels.cuh"
#include "gpu/SyclBackend.hpp"

#include <algorithm>
#include <sycl/sycl.hpp>

namespace pos2gpu {

namespace {

constexpr size_t kThreads = 256;

inline size_t global_for(uint64_t count)
{
    size_t groups = static_cast<size_t>((count + kThreads - 1) / kThreads);
    return groups * kThreads;
}

// Count the rows from the left input in the first rank outputs. Equal keys
// from the left input precede equal keys from the right input.
template<class Size, class Left, class Right>
Size left_merge_rank(Size rank, Size left_size, Size right_size, Left left, Right right)
{
    Size lo = rank > right_size ? rank - right_size : 0;
    Size hi = rank < left_size ? rank : left_size;
    while (lo < hi) {
        Size const i = lo + (hi - lo + 1) / 2;
        Size const j = rank - i;
        if (j < right_size && left(i - 1) > right(j)) hi = i - 1;
        else lo = i;
    }
    return lo;
}

} // namespace

void launch_init_u32_identity(
    uint32_t* d_vals, uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t idx = it.get_global_id(0);
            if (idx >= count) return;
            d_vals[idx] = uint32_t(idx);
        }).wait();
}

void launch_gather_u64(
    uint64_t const* d_src, uint32_t const* d_indices,
    uint64_t* d_dst, uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t p = it.get_global_id(0);
            if (p >= count) return;
            d_dst[p] = d_src[d_indices[p]];
        }).wait();
}

void launch_gather_u32(
    uint32_t const* d_src, uint32_t const* d_indices,
    uint32_t* d_dst, uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t p = it.get_global_id(0);
            if (p >= count) return;
            d_dst[p] = d_src[d_indices[p]];
        }).wait();
}

void launch_permute_t2(
    uint64_t const* d_src_meta, uint32_t const* d_src_xbits,
    uint32_t const* d_indices,
    uint64_t* d_dst_meta, uint32_t* d_dst_xbits,
    uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t idx = it.get_global_id(0);
            if (idx >= count) return;
            uint32_t i = d_indices[idx];
            d_dst_meta[idx]  = d_src_meta[i];
            d_dst_xbits[idx] = d_src_xbits[i];
        }).wait();
}

// Scatter family — see PipelineKernels.cuh for the design rationale.
// Each kernel walks the source sequentially; the write target is
// d_dst[d_inv_indices[i]], which is random but VRAM-cache-friendly.
// No atomics needed: inv_indices is a permutation, so every dst slot
// is written exactly once.

void launch_compute_inverse_u32(
    uint32_t const* d_indices, uint32_t* d_inv,
    uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t p = it.get_global_id(0);
            if (p >= count) return;
            // indices[p] is the original position of the element that
            // landed at sorted position p; the inverse maps the other
            // way. Cast p down to u32 — inputs to this primitive are
            // bounded by k=32 cap (≪ 2^32).
            d_inv[d_indices[p]] = static_cast<uint32_t>(p);
        }).wait();
}

void launch_scatter_u64(
    uint64_t const* d_src, uint32_t const* d_inv_indices,
    uint64_t* d_dst, uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t i = it.get_global_id(0);
            if (i >= count) return;
            d_dst[d_inv_indices[i]] = d_src[i];
        }).wait();
}

void launch_scatter_u32(
    uint32_t const* d_src, uint32_t const* d_inv_indices,
    uint32_t* d_dst, uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t i = it.get_global_id(0);
            if (i >= count) return;
            d_dst[d_inv_indices[i]] = d_src[i];
        }).wait();
}

void launch_permute_t2_scatter(
    uint64_t const* d_src_meta, uint32_t const* d_src_xbits,
    uint32_t const* d_inv_indices,
    uint64_t* d_dst_meta, uint32_t* d_dst_xbits,
    uint64_t count, sycl::queue& q)
{
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t i = it.get_global_id(0);
            if (i >= count) return;
            uint32_t const dst = d_inv_indices[i];
            d_dst_meta[dst]  = d_src_meta[i];
            d_dst_xbits[dst] = d_src_xbits[i];
        }).wait();
}

void launch_merge_pairs_stable_2way_u32_u32(
    uint32_t const* d_A_keys, uint32_t const* d_A_vals, uint64_t nA,
    uint32_t const* d_B_keys, uint32_t const* d_B_vals, uint64_t nB,
    uint32_t* d_out_keys, uint32_t* d_out_vals, uint64_t total,
    sycl::queue& q)
{
    if (!total) return;
    constexpr unsigned rows_per_block = kThreads * 4;
    size_t const blocks = 1 + (total - 1) / rows_per_block;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> cuts{sycl::range<1>{2}, h};
        sycl::local_accessor<uint32_t, 1> keys{sycl::range<1>{rows_per_block}, h};
        sycl::local_accessor<uint32_t, 1> vals{sycl::range<1>{rows_per_block}, h};
        h.parallel_for(sycl::nd_range<1>{blocks * kThreads, kThreads}, [=](sycl::nd_item<1> it) {
            unsigned const lane = it.get_local_linear_id();
            uint64_t const first = it.get_group_linear_id() * uint64_t{rows_per_block};
            unsigned const count = static_cast<unsigned>(std::min(total - first, uint64_t{rows_per_block}));
            // Input runs can live in mapped host RAM. Search their endpoints
            // once per block, then read both spans consecutively over PCIe.
            if (lane < 2) {
                uint64_t const rank = lane == 0 ? first : first + count;
                cuts[lane] = left_merge_rank(rank, nA, nB,
                    [=](auto i) { return d_A_keys[i]; },
                    [=](auto j) { return d_B_keys[j]; });
            }
            it.barrier(sycl::access::fence_space::local_space);
            unsigned const a_count = static_cast<unsigned>(cuts[1] - cuts[0]);
            uint64_t const b_first = first - cuts[0];
            for (unsigned p = lane; p < count; p += kThreads) {
                if (p < a_count) {
                    keys[p] = d_A_keys[cuts[0] + p];
                    vals[p] = d_A_vals[cuts[0] + p];
                } else {
                    auto const j = b_first + (p - a_count);
                    keys[p] = d_B_keys[j];
                    vals[p] = d_B_vals[j];
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            unsigned const b_count = count - a_count;
            for (unsigned p = lane; p < count; p += kThreads) {
                unsigned const i = left_merge_rank(p, a_count, b_count,
                    [=](auto v) { return keys[v]; },
                    [=](auto v) { return keys[a_count + v]; });
                unsigned const j = p - i;
                bool const take_a = i < a_count && (j == b_count || keys[i] <= keys[a_count + j]);
                unsigned const source = take_a ? i : a_count + j;
                d_out_keys[first + p] = keys[source];
                d_out_vals[first + p] = vals[source];
            }
        });
    }).wait();
}

} // namespace pos2gpu
