// sycl_distributed_sort_parity — exercises the Phase 2.0b N=1 fast path
// of launch_sort_pairs_u32_u32_distributed / launch_sort_keys_u64_distributed
// and confirms it produces byte-identical output to the single-shard
// sort. Acts as a regression test so the fast-path delegation in
// SortDistributed.cpp doesn't drift from Sort.cuh's behavior as the
// distributed sort grows in Phase 2.1+.
//
// Logical shards on the same device also exercise host and peer transfers,
// including a retry after a receiver rejects its assigned bucket.

#include "gpu/Sort.cuh"
#include "gpu/SortDistributed.hpp"
#include "gpu/SyclBackend.hpp"
#include "host/MultiGpuShardBufferPool.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

bool run_pairs(uint32_t seed, uint64_t count)
{
    auto& q = pos2gpu::sycl_backend::queue();

    std::mt19937_64 rng(seed);
    std::vector<uint32_t> h_keys(count), h_vals(count);
    for (uint64_t i = 0; i < count; ++i) {
        h_keys[i] = static_cast<uint32_t>(i);
        h_vals[i] = static_cast<uint32_t>(i);
    }
    std::shuffle(h_keys.begin(), h_keys.end(), rng);

    // Reference: existing single-shard launch_sort_pairs_u32_u32.
    std::vector<uint32_t> ref_keys(count), ref_vals(count);
    {
        uint32_t* d_keys_in  = sycl::malloc_device<uint32_t>(count, q);
        uint32_t* d_keys_out = sycl::malloc_device<uint32_t>(count, q);
        uint32_t* d_vals_in  = sycl::malloc_device<uint32_t>(count, q);
        uint32_t* d_vals_out = sycl::malloc_device<uint32_t>(count, q);
        q.memcpy(d_keys_in, h_keys.data(), sizeof(uint32_t) * count);
        q.memcpy(d_vals_in, h_vals.data(), sizeof(uint32_t) * count);
        q.wait();

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_pairs_u32_u32(
            nullptr, scratch_bytes, nullptr, nullptr, nullptr, nullptr,
            count, 0, 32, q);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;

        pos2gpu::launch_sort_pairs_u32_u32(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes,
            d_keys_in, d_keys_out, d_vals_in, d_vals_out,
            count, 0, 32, q);
        q.wait();

        q.memcpy(ref_keys.data(), d_keys_out, sizeof(uint32_t) * count);
        q.memcpy(ref_vals.data(), d_vals_out, sizeof(uint32_t) * count);
        q.wait();

        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_keys_in,  q);
        sycl::free(d_keys_out, q);
        sycl::free(d_vals_in,  q);
        sycl::free(d_vals_out, q);
    }

    // Under-test: distributed sort with N=1.
    std::vector<uint32_t> dist_keys(count), dist_vals(count);
    uint64_t dist_out_count = 0;
    {
        uint32_t* d_keys_in  = sycl::malloc_device<uint32_t>(count, q);
        uint32_t* d_keys_out = sycl::malloc_device<uint32_t>(count, q);
        uint32_t* d_vals_in  = sycl::malloc_device<uint32_t>(count, q);
        uint32_t* d_vals_out = sycl::malloc_device<uint32_t>(count, q);
        q.memcpy(d_keys_in, h_keys.data(), sizeof(uint32_t) * count);
        q.memcpy(d_vals_in, h_vals.data(), sizeof(uint32_t) * count);
        q.wait();

        std::vector<pos2gpu::DistributedSortPairsShard> shards(1);
        shards[0].queue = &q;
        shards[0].keys_in = d_keys_in;
        shards[0].vals_in = d_vals_in;
        shards[0].count = count;
        shards[0].keys_out = d_keys_out;
        shards[0].vals_out = d_vals_out;
        shards[0].out_capacity = count;
        shards[0].out_count = 0;

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_pairs_u32_u32_distributed(
            nullptr, scratch_bytes, shards, 0, 32);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;

        auto const t0 = std::chrono::steady_clock::now();
        pos2gpu::launch_sort_pairs_u32_u32_distributed(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes, shards, 0, 32);
        q.wait();
        auto const t1 = std::chrono::steady_clock::now();
        double const ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        (void)ms;

        dist_out_count = shards[0].out_count;

        q.memcpy(dist_keys.data(), d_keys_out, sizeof(uint32_t) * count);
        q.memcpy(dist_vals.data(), d_vals_out, sizeof(uint32_t) * count);
        q.wait();

        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_keys_in,  q);
        sycl::free(d_keys_out, q);
        sycl::free(d_vals_in,  q);
        sycl::free(d_vals_out, q);
    }

    bool const keys_ok = std::memcmp(ref_keys.data(), dist_keys.data(),
                                     sizeof(uint32_t) * count) == 0;
    bool const vals_ok = std::memcmp(ref_vals.data(), dist_vals.data(),
                                     sizeof(uint32_t) * count) == 0;
    bool const count_ok = (dist_out_count == count);
    bool const ok = keys_ok && vals_ok && count_ok;

    std::printf("%s pairs N=1 seed=%u count=%lu  [keys=%d vals=%d count=%d]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long)count,
                keys_ok ? 1 : 0, vals_ok ? 1 : 0, count_ok ? 1 : 0);
    return ok;
}

bool run_keys(uint32_t seed, uint64_t count)
{
    auto& q = pos2gpu::sycl_backend::queue();

    std::mt19937_64 rng(seed);
    std::vector<uint64_t> h_keys(count);
    for (uint64_t i = 0; i < count; ++i) h_keys[i] = i * 37u + 1u;
    std::shuffle(h_keys.begin(), h_keys.end(), rng);

    // Reference.
    std::vector<uint64_t> ref_keys(count);
    {
        uint64_t* d_in  = sycl::malloc_device<uint64_t>(count, q);
        uint64_t* d_out = sycl::malloc_device<uint64_t>(count, q);
        q.memcpy(d_in, h_keys.data(), sizeof(uint64_t) * count);
        q.wait();

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_keys_u64(
            nullptr, scratch_bytes, nullptr, nullptr,
            count, 0, 64, q);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;

        pos2gpu::launch_sort_keys_u64(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes, d_in, d_out, count, 0, 64, q);
        q.wait();

        q.memcpy(ref_keys.data(), d_out, sizeof(uint64_t) * count);
        q.wait();
        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_in,  q);
        sycl::free(d_out, q);
    }

    // Distributed N=1.
    std::vector<uint64_t> dist_keys(count);
    uint64_t dist_out_count = 0;
    {
        uint64_t* d_in  = sycl::malloc_device<uint64_t>(count, q);
        uint64_t* d_out = sycl::malloc_device<uint64_t>(count, q);
        q.memcpy(d_in, h_keys.data(), sizeof(uint64_t) * count);
        q.wait();

        std::vector<pos2gpu::DistributedSortKeysU64Shard> shards(1);
        shards[0].queue = &q;
        shards[0].keys_in = d_in;
        shards[0].count = count;
        shards[0].keys_out = d_out;
        shards[0].out_capacity = count;
        shards[0].out_count = 0;

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_keys_u64_distributed(
            nullptr, scratch_bytes, shards, 0, 64);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;

        pos2gpu::launch_sort_keys_u64_distributed(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes, shards, 0, 64);
        q.wait();

        dist_out_count = shards[0].out_count;
        q.memcpy(dist_keys.data(), d_out, sizeof(uint64_t) * count);
        q.wait();
        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_in,  q);
        sycl::free(d_out, q);
    }

    bool const keys_ok = std::memcmp(ref_keys.data(), dist_keys.data(),
                                     sizeof(uint64_t) * count) == 0;
    bool const count_ok = (dist_out_count == count);
    bool const ok = keys_ok && count_ok;

    std::printf("%s keys  N=1 seed=%u count=%lu  [match=%d count=%d]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long)count,
                keys_ok ? 1 : 0, count_ok ? 1 : 0);
    return ok;
}

// Phase 2.1 — pairs sort with N=2 virtual shards (both pointing at the
// same physical queue on the dev box). Splits the input arbitrarily
// across the two shards, then verifies the union of distributed
// outputs equals what a single-shard sort over the concatenated input
// would produce. Validates correctness of the host-pinned bounce
// algorithm on hardware accessible to a 1-GPU dev box; real multi-
// physical-GPU runs are downstream once a multi-GPU rig is reachable.
bool run_pairs_n2(uint32_t seed, uint64_t total, pos2gpu::DistributedSortTransport transport)
{
    auto& q = pos2gpu::sycl_backend::queue();
    auto peer = pos2gpu::sycl_backend::make_queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{});

    std::mt19937_64 rng(seed);
    std::vector<uint32_t> h_keys(total), h_vals(total);
    for (uint64_t i = 0; i < total; ++i) {
        h_keys[i] = transport == pos2gpu::DistributedSortTransport::Peer ? (uint32_t(i) | (uint32_t(i & 1) << 31)) : uint32_t(i);
        h_vals[i] = static_cast<uint32_t>(i);
    }
    std::shuffle(h_keys.begin(), h_keys.end(), rng);

    // Reference: single-shard sort over the FULL concatenated input.
    std::vector<uint32_t> ref_keys(total), ref_vals(total);
    {
        uint32_t* d_keys_in  = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_keys_out = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_vals_in  = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_vals_out = sycl::malloc_device<uint32_t>(total, q);
        q.memcpy(d_keys_in, h_keys.data(), sizeof(uint32_t) * total);
        q.memcpy(d_vals_in, h_vals.data(), sizeof(uint32_t) * total);
        q.wait();

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_pairs_u32_u32(
            nullptr, scratch_bytes, nullptr, nullptr, nullptr, nullptr,
            total, 0, 32, q);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;
        pos2gpu::launch_sort_pairs_u32_u32(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes,
            d_keys_in, d_keys_out, d_vals_in, d_vals_out,
            total, 0, 32, q);
        q.wait();
        q.memcpy(ref_keys.data(), d_keys_out, sizeof(uint32_t) * total);
        q.memcpy(ref_vals.data(), d_vals_out, sizeof(uint32_t) * total);
        q.wait();
        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_keys_in,  q);
        sycl::free(d_keys_out, q);
        sycl::free(d_vals_in,  q);
        sycl::free(d_vals_out, q);
    }

    // Distributed N=2: split input into [0, total/2) on shard 0,
    // [total/2, total) on shard 1. Each shard's out_capacity is `total`
    // because in the worst skew case all items could land in one shard's
    // bucket.
    uint64_t const split = total / 2;
    uint64_t const c0 = split;
    uint64_t const c1 = total - split;

    std::vector<uint32_t> dist_combined_keys, dist_combined_vals;
    dist_combined_keys.reserve(total);
    dist_combined_vals.reserve(total);

    {
        uint32_t* d_keys_in_0  = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_keys_in_1  = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_keys_out_0 = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_keys_out_1 = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_vals_in_0  = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_vals_in_1  = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_vals_out_0 = sycl::malloc_device<uint32_t>(total, q);
        uint32_t* d_vals_out_1 = sycl::malloc_device<uint32_t>(total, q);

        q.memcpy(d_keys_in_0, h_keys.data(),      sizeof(uint32_t) * c0);
        q.memcpy(d_keys_in_1, h_keys.data() + c0, sizeof(uint32_t) * c1);
        q.memcpy(d_vals_in_0, h_vals.data(),      sizeof(uint32_t) * c0);
        q.memcpy(d_vals_in_1, h_vals.data() + c0, sizeof(uint32_t) * c1);
        q.wait();

        std::vector<pos2gpu::DistributedSortPairsShard> shards(2);
        shards[0].queue = &q;
        shards[0].keys_in = d_keys_in_0;
        shards[0].vals_in = d_vals_in_0;
        shards[0].count = c0;
        shards[0].keys_out = d_keys_out_0;
        shards[0].vals_out = d_vals_out_0;
        shards[0].out_capacity = total;
        shards[0].out_count = 0;

        shards[1].queue = peer.get();
        shards[1].keys_in = d_keys_in_1;
        shards[1].vals_in = d_vals_in_1;
        shards[1].count = c1;
        shards[1].keys_out = d_keys_out_1;
        shards[1].vals_out = d_vals_out_1;
        shards[1].out_capacity = total;
        shards[1].out_count = 0;

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_pairs_u32_u32_distributed(
            nullptr, scratch_bytes, shards, 0, 32);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;
        pos2gpu::launch_sort_pairs_u32_u32_distributed(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes, shards, 0, 32, transport);
        q.wait();

        // Pull each shard's bucket-range output back to host and
        // concatenate in shard order — this is the union expected to
        // match the single-shard reference.
        std::vector<uint32_t> sk0(shards[0].out_count), sk1(shards[1].out_count);
        std::vector<uint32_t> sv0(shards[0].out_count), sv1(shards[1].out_count);
        if (shards[0].out_count > 0) {
            q.memcpy(sk0.data(), d_keys_out_0,
                     sizeof(uint32_t) * shards[0].out_count);
            q.memcpy(sv0.data(), d_vals_out_0,
                     sizeof(uint32_t) * shards[0].out_count);
        }
        if (shards[1].out_count > 0) {
            q.memcpy(sk1.data(), d_keys_out_1,
                     sizeof(uint32_t) * shards[1].out_count);
            q.memcpy(sv1.data(), d_vals_out_1,
                     sizeof(uint32_t) * shards[1].out_count);
        }
        q.wait();
        dist_combined_keys.insert(dist_combined_keys.end(), sk0.begin(), sk0.end());
        dist_combined_keys.insert(dist_combined_keys.end(), sk1.begin(), sk1.end());
        dist_combined_vals.insert(dist_combined_vals.end(), sv0.begin(), sv0.end());
        dist_combined_vals.insert(dist_combined_vals.end(), sv1.begin(), sv1.end());

        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_keys_in_0,  q); sycl::free(d_keys_in_1,  q);
        sycl::free(d_keys_out_0, q); sycl::free(d_keys_out_1, q);
        sycl::free(d_vals_in_0,  q); sycl::free(d_vals_in_1,  q);
        sycl::free(d_vals_out_0, q); sycl::free(d_vals_out_1, q);
    }

    bool const total_ok = (dist_combined_keys.size() == ref_keys.size());
    bool const keys_ok = total_ok && std::memcmp(
        ref_keys.data(), dist_combined_keys.data(),
        sizeof(uint32_t) * total) == 0;
    bool const vals_ok = total_ok && std::memcmp(
        ref_vals.data(), dist_combined_vals.data(),
        sizeof(uint32_t) * total) == 0;
    bool const ok = total_ok && keys_ok && vals_ok;
    std::printf("%s pairs N=2 seed=%u total=%lu  [size=%d keys=%d vals=%d]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long)total,
                total_ok ? 1 : 0, keys_ok ? 1 : 0, vals_ok ? 1 : 0);
    return ok;
}

// Same shape but for u64 keys (no values).
bool run_keys_n2(uint32_t seed, uint64_t total, pos2gpu::DistributedSortTransport transport)
{
    auto& q = pos2gpu::sycl_backend::queue();
    auto peer = pos2gpu::sycl_backend::make_queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{});

    std::mt19937_64 rng(seed);
    std::vector<uint64_t> h_keys(total);
    for (uint64_t i = 0; i < total; ++i)
        h_keys[i] = transport == pos2gpu::DistributedSortTransport::Peer ? (i | ((i & 1) << 63)) : i * 37u + 1u;
    std::shuffle(h_keys.begin(), h_keys.end(), rng);

    std::vector<uint64_t> ref_keys(total);
    {
        uint64_t* d_in  = sycl::malloc_device<uint64_t>(total, q);
        uint64_t* d_out = sycl::malloc_device<uint64_t>(total, q);
        q.memcpy(d_in, h_keys.data(), sizeof(uint64_t) * total);
        q.wait();
        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_keys_u64(
            nullptr, scratch_bytes, nullptr, nullptr, total, 0, 64, q);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;
        pos2gpu::launch_sort_keys_u64(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes, d_in, d_out, total, 0, 64, q);
        q.wait();
        q.memcpy(ref_keys.data(), d_out, sizeof(uint64_t) * total);
        q.wait();
        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_in,  q); sycl::free(d_out, q);
    }

    uint64_t const split = total / 2;
    uint64_t const c0 = split, c1 = total - split;

    std::vector<uint64_t> dist_combined;
    dist_combined.reserve(total);
    {
        uint64_t* d_in_0  = sycl::malloc_device<uint64_t>(total, q);
        uint64_t* d_in_1  = sycl::malloc_device<uint64_t>(total, q);
        uint64_t* d_out_0 = sycl::malloc_device<uint64_t>(total, q);
        uint64_t* d_out_1 = sycl::malloc_device<uint64_t>(total, q);
        q.memcpy(d_in_0, h_keys.data(),      sizeof(uint64_t) * c0);
        q.memcpy(d_in_1, h_keys.data() + c0, sizeof(uint64_t) * c1);
        q.wait();

        std::vector<pos2gpu::DistributedSortKeysU64Shard> shards(2);
        shards[0].queue = &q;
        shards[0].keys_in = d_in_0; shards[0].count = c0;
        shards[0].keys_out = d_out_0; shards[0].out_capacity = total;
        shards[0].out_count = 0;
        shards[1].queue = peer.get();
        shards[1].keys_in = d_in_1; shards[1].count = c1;
        shards[1].keys_out = d_out_1; shards[1].out_capacity = total;
        shards[1].out_count = 0;

        size_t scratch_bytes = 0;
        pos2gpu::launch_sort_keys_u64_distributed(
            nullptr, scratch_bytes, shards, 0, 64);
        void* d_scratch = scratch_bytes
            ? sycl::malloc_device(scratch_bytes, q) : nullptr;
        pos2gpu::launch_sort_keys_u64_distributed(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
            scratch_bytes, shards, 0, 64, transport);
        q.wait();

        std::vector<uint64_t> s0(shards[0].out_count), s1(shards[1].out_count);
        if (shards[0].out_count > 0)
            q.memcpy(s0.data(), d_out_0, sizeof(uint64_t) * shards[0].out_count);
        if (shards[1].out_count > 0)
            q.memcpy(s1.data(), d_out_1, sizeof(uint64_t) * shards[1].out_count);
        q.wait();
        dist_combined.insert(dist_combined.end(), s0.begin(), s0.end());
        dist_combined.insert(dist_combined.end(), s1.begin(), s1.end());

        if (d_scratch) sycl::free(d_scratch, q);
        sycl::free(d_in_0,  q); sycl::free(d_in_1,  q);
        sycl::free(d_out_0, q); sycl::free(d_out_1, q);
    }

    bool const total_ok = (dist_combined.size() == total);
    bool const keys_ok = total_ok && std::memcmp(
        ref_keys.data(), dist_combined.data(),
        sizeof(uint64_t) * total) == 0;
    bool const ok = total_ok && keys_ok;
    std::printf("%s keys  N=2 seed=%u total=%lu  [size=%d match=%d]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long)total,
                total_ok ? 1 : 0, keys_ok ? 1 : 0);
    return ok;
}

bool run_fragment_boundaries(int begin_bit, int end_bit, pos2gpu::DistributedSortTransport transport)
{
    using namespace pos2gpu;
    constexpr size_t n = 7;
    auto& q = sycl_backend::queue();
    std::array<ShardBufferPool, n> buffers;
    std::vector<DistributedSortKeysU64Shard> shards(n);
    std::array<std::array<uint64_t, 2>, n> expected;
    auto const mask = UINT64_MAX >> (64 - (end_bit - begin_bit));
    // First and last active key of every proportional range, including the
    // carry at a non-power-of-two boundary. Leave inactive bits set.
    auto first = [&](size_t s) {
        return (mask / n) * s + ((mask % n + 1) * s + n - 1) / n;
    };
    auto encode = [&](uint64_t key) { return (key << begin_bit) | ~(mask << begin_bit); };
    for (size_t s = 0; s < n; ++s)
        expected[s] = {encode(first(s)), encode(s + 1 == n ? mask : first(s + 1) - 1)};

    for (size_t s = 0; s < n; ++s) {
        buffers[s].attach(&q);
        auto* in = buffers[s].ensure<uint64_t>("keys in", 2);
        auto* out = buffers[s].ensure<uint64_t>("keys out", 2);
        std::array<uint64_t, 2> input{expected[(s + 1) % n][1], expected[(s + 2) % n][0]};
        q.memcpy(in, input.data(), sizeof(input)).wait();
        shards[s] = {&q, in, input.size(), out, input.size(), 0, &buffers[s]};
    }
    size_t scratch = 0;
    auto* execute = reinterpret_cast<void*>(uintptr_t{1});
    // The last shard cannot receive both keys. No destination may have
    // overwritten the source keys when we retry with its actual capacity.
    --shards.back().out_capacity;
    try {
        launch_sort_keys_u64_distributed(execute, scratch, shards, begin_bit, end_bit, transport);
        return false;
    } catch (std::runtime_error const& error) {
        if (std::string_view(error.what()).find("out_capacity") == std::string_view::npos) throw;
    }
    ++shards.back().out_capacity;
    launch_sort_keys_u64_distributed(execute, scratch, shards, begin_bit, end_bit, transport);
    for (size_t s = 0; s < n; ++s) {
        std::array<uint64_t, 2> received;
        if (shards[s].out_count != received.size()) return false;
        q.memcpy(received.data(), shards[s].keys_out, sizeof(received)).wait();
        if (received != expected[s]) return false;
    }
    return true;
}

bool run_wide_retry(pos2gpu::DistributedSortTransport transport, bool xbits)
{
    using namespace pos2gpu;
    auto& q = sycl_backend::queue();
    auto peer = sycl_backend::make_queue(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    std::array<sycl::queue*, 2> queues{&q, peer.get()};
    std::array<ShardBufferPool, 2> data{ShardBufferPool(&q), ShardBufferPool(peer.get())};
    ShardBufferPool cache(&q);
    std::vector<DistributedSortPairsU32U64U32Shard> triple;
    std::vector<DistributedSortPairsU32U64Shard> pairs;
    constexpr uint32_t high = 1u << 31;
    std::array<std::array<uint32_t, 4>, 2> keys{{{high + 4, 2, high + 1, 3}, {4, high + 3, 1, high + 2}}};
    auto meta = [](uint32_t key) { return (uint64_t{1} << 40) + key; };
    for (size_t i = 0; i < queues.size(); ++i) {
        auto& s = triple.emplace_back();
        s.queue = queues[i]; s.count = keys[i].size();
        s.pool = i == 0 ? &cache : nullptr;
        s.keys_in = data[i].ensure<uint32_t>("keys in", s.count); s.keys_out = data[i].ensure<uint32_t>("keys out", s.count);
        s.vals_a_in = data[i].ensure<uint64_t>("meta in", s.count); s.vals_a_out = data[i].ensure<uint64_t>("meta out", s.count);
        s.vals_b_in = data[i].ensure<uint32_t>("bits in", s.count); s.vals_b_out = data[i].ensure<uint32_t>("bits out", s.count);
        pairs.push_back({s.queue, s.keys_in, s.vals_a_in, s.count, s.keys_out, s.vals_a_out, 0, 0, s.pool});
    }
    for (bool reject : {true, false}) {
        for (size_t i = 0; i < queues.size(); ++i) {
            auto& s = triple[i];
            std::array<uint64_t, 4> values; std::array<uint32_t, 4> bits;
            for (size_t j = 0; j < keys[i].size(); ++j) { values[j] = meta(keys[i][j]); bits[j] = ~keys[i][j]; }
            s.queue->memcpy(s.keys_in, keys[i].data(), sizeof(keys[i]));
            s.queue->memcpy(s.vals_a_in, values.data(), sizeof(values));
            s.queue->memcpy(s.vals_b_in, bits.data(), sizeof(bits));
            s.queue->wait();
            s.out_capacity = pairs[i].out_capacity = reject && i == 1 ? 0 : keys[i].size();
        }
        size_t bytes = 0;
        auto* execute = reinterpret_cast<void*>(uintptr_t{1});
        try {
            if (xbits) launch_sort_pairs_u32_u64u32_distributed(execute, bytes, triple, 0, 32, transport);
            else launch_sort_pairs_u32_u64_distributed(execute, bytes, pairs, 0, 32, transport);
            if (reject) return false;
        } catch (std::runtime_error const& error) {
            if (!reject || std::string_view(error.what()).find("out_capacity") == std::string_view::npos) throw;
        }
    }
    for (size_t i = 0; i < queues.size(); ++i) {
        auto const& s = triple[i];
        std::array<uint32_t, 4> sorted, bits; std::array<uint64_t, 4> values;
        if ((xbits ? s.out_count : pairs[i].out_count) != sorted.size()) return false;
        s.queue->memcpy(sorted.data(), s.keys_out, sizeof(sorted));
        s.queue->memcpy(values.data(), s.vals_a_out, sizeof(values));
        if (xbits) s.queue->memcpy(bits.data(), s.vals_b_out, sizeof(bits));
        s.queue->wait();
        for (size_t j = 0; j < sorted.size(); ++j) {
            uint32_t const expected = (i ? high : 0) + uint32_t(j) + 1;
            if (sorted[j] != expected || values[j] != meta(expected) || (xbits && bits[j] != ~expected)) return false;
        }
    }
    return true;
}

} // namespace

int main()
{
    bool all_ok = true;
    // N=1 fast-path regression — must continue to match single-shard.
    for (uint32_t seed : {7u, 31u}) {
        for (uint64_t count : {16ull, 16384ull, 262144ull, 1048576ull}) {
            all_ok = run_pairs(seed, count) && all_ok;
            all_ok = run_keys (seed, count) && all_ok;
        }
    }
    using Transport = pos2gpu::DistributedSortTransport;
    for (uint32_t seed : {7u, 31u}) {
        for (uint64_t total : {16ull, 16384ull, 262144ull, 1048576ull}) {
            all_ok = run_pairs_n2(seed, total, Transport::HostBounce) && all_ok;
            all_ok = run_keys_n2 (seed, total, Transport::HostBounce) && all_ok;
        }
    }
    all_ok = run_pairs_n2(31u, 16384, Transport::Peer) && all_ok;
    all_ok = run_keys_n2(31u, 16384, Transport::Peer) && all_ok;
    for (auto transport : {Transport::HostBounce, Transport::Peer}) {
        for (auto [begin, end] : {std::pair{0, 36}, std::pair{4, 60}, std::pair{0, 64}}) {
            bool const ok = run_fragment_boundaries(begin, end, transport);
            std::printf("%s fragment key ranges [%d,%d) peer=%d\n",
                        ok ? "PASS" : "FAIL", begin, end, transport == Transport::Peer);
            all_ok = ok && all_ok;
        }
    }
    for (auto transport : {Transport::HostBounce, Transport::Peer}) for (bool xbits : {false, true}) {
        bool const ok = run_wide_retry(transport, xbits);
        std::printf("%s wide receiver retry peer=%d xbits=%d\n", ok ? "PASS" : "FAIL", transport == Transport::Peer, xbits);
        all_ok = ok && all_ok;
    }
    return all_ok ? 0 : 1;
}
