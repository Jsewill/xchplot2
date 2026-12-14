// XsKernelsSycl.cpp — SYCL implementation of Xs gen/pack kernels.

#include "gpu/AesFixslice.hpp"
#include "gpu/SyclBackend.hpp"
#include "gpu/XsKernels.cuh"

#include <sycl/sycl.hpp>

namespace pos2gpu {

void launch_xs_gen(
    AesHashKeys keys,
    uint32_t* keys_out,
    uint32_t* vals_out,
    uint64_t total,
    int k,
    uint32_t xor_const,
    sycl::queue& q)
{
    launch_xs_gen_range(keys, keys_out, vals_out, 0, total, k, xor_const, q);
}

template<bool WriteXs>
static void generate_range(
    AesHashKeys keys,
    uint32_t* keys_out,
    uint32_t* vals_out,
    uint64_t pos_begin,
    uint64_t pos_end,
    int k,
    uint32_t xor_const,
    sycl::queue& q)
{
    if (pos_end <= pos_begin) return;
    uint64_t const range_n = pos_end - pos_begin;

    auto const device = q.get_device();
    auto const backend = device.get_backend();
    if (k == 28 && (backend == sycl::backend::level_zero || backend == sycl::backend::hip) &&
        !device.get_info<sycl::info::device::host_unified_memory>()) {
        auto const expanded = fixslice::prepare(keys);
        constexpr uint32_t mask = (1u << 28) - 1;
        constexpr size_t lanes = 64;
        // Six pairs per lane keep independent AES work in flight on Xe2.
        // Neighbouring lanes write neighbouring pairs even on a partial tile.
        constexpr int pairs = 6;
        constexpr size_t tile = 2 * lanes * pairs;
        size_t const groups = (range_n + tile - 1) / tile;
        q.parallel_for(sycl::nd_range<1>{groups * lanes, lanes}, [=](sycl::nd_item<1> it) {
            uint64_t const i = tile * it.get_group(0) + 2 * it.get_local_id(0);
            if (i >= range_n) return;
            fixslice::Planes states[pairs]{};
            #pragma unroll
            for (int j = 0; j < pairs; ++j) {
                auto const x = static_cast<uint32_t>(pos_begin + i + 2 * lanes * j);
                states[j].w[0] = x ^ xor_const;
                states[j].w[1] = (x + 1) ^ xor_const;
            }
            fixslice::permute<kAesGRounds>(states, expanded);
            #pragma unroll
            for (int j = 0; j < pairs; ++j) {
                auto const pos = i + 2 * lanes * j;
                if (pos < range_n) {
                    keys_out[pos] = states[j].w[0] & mask;
                    if constexpr (WriteXs) vals_out[pos] = static_cast<uint32_t>(pos_begin + pos);
                }
                if (pos + 1 < range_n) {
                    keys_out[pos + 1] = states[j].w[1] & mask;
                    if constexpr (WriteXs) vals_out[pos + 1] = static_cast<uint32_t>(pos_begin + pos + 1);
                }
            }
        }).wait();
        return;
    }

    uint32_t* d_aes_tables = sycl_backend::aes_tables_device(q);

    constexpr size_t threads = 256;
    size_t   const groups    = (range_n + threads - 1) / threads;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sT_local{
            sycl::range<1>{4 * 256}, h};

        h.parallel_for(
            sycl::nd_range<1>{ groups * threads, threads },
            [=, keys_copy = keys](sycl::nd_item<1> it) {
                uint32_t* sT = &sT_local[0];
                size_t local_id = it.get_local_id(0);
                #pragma unroll 1
                for (size_t i = local_id; i < 4 * 256; i += threads) {
                    sT[i] = d_aes_tables[i];
                }
                it.barrier(sycl::access::fence_space::local_space);

                uint64_t local_idx = it.get_global_id(0);
                if (local_idx >= range_n) return;
                uint32_t x = static_cast<uint32_t>(pos_begin + local_idx);
                uint32_t mixed = x ^ xor_const;
                keys_out[local_idx] = pos2gpu::g_x_smem(keys_copy, mixed, k, sT);
                if constexpr (WriteXs) vals_out[local_idx] = x;
            });
    }).wait();
}

void launch_xs_gen_range(AesHashKeys keys, uint32_t* keys_out, uint32_t* vals_out,
                         uint64_t begin, uint64_t end, int k, uint32_t xor_const, sycl::queue& q)
{
    generate_range<true>(keys, keys_out, vals_out, begin, end, k, xor_const, q);
}

void launch_xs_hash_range(AesHashKeys keys, uint32_t* hashes, uint64_t begin,
                          uint64_t end, int k, sycl::queue& q)
{
    generate_range<false>(keys, hashes, nullptr, begin, end, k, 0, q);
}

void launch_xs_pack(
    uint32_t const* keys_in,
    uint32_t const* vals_in,
    XsCandidateGpu* d_out,
    uint64_t total,
    sycl::queue& q)
{
    constexpr size_t threads = 256;
    size_t   const groups    = (total + threads - 1) / threads;

    q.parallel_for(
        sycl::nd_range<1>{ groups * threads, threads },
        [=](sycl::nd_item<1> it) {
            uint64_t idx = it.get_global_id(0);
            if (idx >= total) return;
            d_out[idx] = XsCandidateGpu{ keys_in[idx], vals_in[idx] };
        }).wait();
}

void launch_xs_pack_range(
    uint32_t const* keys_in,
    uint32_t const* vals_in,
    XsCandidateGpu* d_out,
    uint64_t count,
    sycl::queue& q)
{
    // Same body as launch_xs_pack — caller passes already-offset pointers
    // (keys_in, vals_in, d_out) and the slice count.
    if (count == 0) return;
    constexpr size_t threads = 256;
    size_t   const groups    = (count + threads - 1) / threads;

    q.parallel_for(
        sycl::nd_range<1>{ groups * threads, threads },
        [=](sycl::nd_item<1> it) {
            uint64_t idx = it.get_global_id(0);
            if (idx >= count) return;
            d_out[idx] = XsCandidateGpu{ keys_in[idx], vals_in[idx] };
        }).wait();
}

} // namespace pos2gpu
