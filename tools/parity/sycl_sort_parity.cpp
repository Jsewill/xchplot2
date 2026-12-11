// Compare the active sort backend and the streaming two-way merge against
// host references. A stable merge must preserve the original row indices
// across equal keys as well as the sorted keys themselves.

#include "gpu/PipelineKernels.cuh"
#include "gpu/Sort.cuh"
#include "gpu/SyclBackend.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

bool run_merge(uint32_t left, uint32_t right)
{
    auto& q = pos2gpu::sycl_backend::queue();
    using Row = std::pair<uint32_t, uint32_t>;
    std::vector<Row> input;
    auto const count = left + right;
    for (uint32_t i = 0; i < count; ++i) {
        auto const position = i < left ? i : i - left;
        // A long equal-key run crosses a workgroup boundary in both inputs.
        auto const key = position < 1100 ? 0u : position < 1500 ? position : UINT32_MAX;
        input.emplace_back(key, i);
    }
    auto reference = input;
    std::inplace_merge(reference.begin(), reference.begin() + left, reference.end(),
                       [](Row a, Row b) { return a.first < b.first; });

    // The streaming pipeline can supply mapped host runs. A spare element
    // also permits an empty input when exercising the zero-length cases.
    auto const size = std::max(count, 1u);
    auto* keys = sycl::malloc_host<uint32_t>(2 * size, q);
    auto* vals = keys + size;
    for (uint32_t i = 0; i < count; ++i) {
        keys[i] = input[i].first;
        vals[i] = input[i].second;
    }
    auto* output = sycl::malloc_device<uint32_t>(2 * size, q);
    pos2gpu::launch_merge_pairs_stable_2way_u32_u32(
        keys, vals, left, keys + left, vals + left, right, output, output + size, count, q);
    if (count) {
        q.memcpy(keys, output, count * sizeof(*keys));
        q.memcpy(vals, output + size, count * sizeof(*vals));
        q.wait_and_throw();
    }
    bool ok = true;
    for (uint32_t i = 0; i < count; ++i)
        if (Row{keys[i], vals[i]} != reference[i]) { ok = false; break; }
    sycl::free(output, q);
    sycl::free(keys, q);
    std::printf("%s  stable merge  left=%u right=%u\n", ok ? "PASS" : "FAIL", left, right);
    return ok;
}

bool run_pairs(uint32_t seed, uint64_t count, int begin_bit = 0, int end_bit = 32)
{
    auto& q = pos2gpu::sycl_backend::queue();

    std::mt19937_64 rng(seed);
    std::vector<uint32_t> h_keys(count), h_vals(count);
    uint32_t const mask = (UINT32_MAX >> (32 - (end_bit - begin_bit))) << begin_bit;
    for (uint64_t i = 0; i < count; ++i) {
        // Partial ranges mix equal sort keys with unrelated bits on either side.
        h_keys[i] = mask == UINT32_MAX ? static_cast<uint32_t>(i) :
            (static_cast<uint32_t>(rng()) & ~mask) | ((static_cast<uint32_t>(i % 5) << begin_bit) & mask);
        h_vals[i] = static_cast<uint32_t>(i);
    }
    std::shuffle(h_keys.begin(), h_keys.end(), rng);

    auto less = [mask](uint32_t a, uint32_t b) { return (a & mask) < (b & mask); };
    std::vector<uint32_t> ref_keys = h_keys;
    std::vector<uint32_t> ref_vals = h_vals;
    {
        std::vector<uint32_t> idx(count);
        for (uint64_t i = 0; i < count; ++i) idx[i] = static_cast<uint32_t>(i);
        std::stable_sort(idx.begin(), idx.end(),
            [&](uint32_t a, uint32_t b) { return less(h_keys[a], h_keys[b]); });
        for (uint64_t i = 0; i < count; ++i) {
            ref_keys[i] = h_keys[idx[i]];
            ref_vals[i] = h_vals[idx[i]];
        }
    }

    uint32_t* d_keys_in  = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_keys_out = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_vals_in  = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_vals_out = sycl::malloc_device<uint32_t>(count, q);
    // q.wait() (not .wait() on the last copy): the queue is out-of-order,
    // so waiting one event says nothing about the others. A harness that
    // gets this wrong can report a false PASS on stale data.
    q.memcpy(d_keys_in, h_keys.data(), sizeof(uint32_t) * count);
    q.memcpy(d_vals_in, h_vals.data(), sizeof(uint32_t) * count);
    q.wait();

    size_t scratch_bytes = 0;
    pos2gpu::launch_sort_pairs_u32_u32(
        nullptr, scratch_bytes,
        nullptr, nullptr, nullptr, nullptr,
        count, begin_bit, end_bit, q);

    void* d_scratch = scratch_bytes ? sycl::malloc_device(scratch_bytes, q) : nullptr;

    auto const t0 = std::chrono::steady_clock::now();
    pos2gpu::launch_sort_pairs_u32_u32(
        d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),  // any non-null
        scratch_bytes,
        d_keys_in, d_keys_out,
        d_vals_in, d_vals_out,
        count, begin_bit, end_bit, q);
    q.wait();
    auto const t1 = std::chrono::steady_clock::now();
    double const ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<uint32_t> h_sorted_keys(count), h_sorted_vals(count);
    q.memcpy(h_sorted_keys.data(), d_keys_out, sizeof(uint32_t) * count);
    q.memcpy(h_sorted_vals.data(), d_vals_out, sizeof(uint32_t) * count);
    q.wait();   // both, before the frees below and the host compare

    if (d_scratch) sycl::free(d_scratch, q);
    sycl::free(d_keys_in,  q);
    sycl::free(d_keys_out, q);
    sycl::free(d_vals_in,  q);
    sycl::free(d_vals_out, q);

    bool const keys_ok = std::memcmp(ref_keys.data(), h_sorted_keys.data(),
                                     sizeof(uint32_t) * count) == 0;
    bool const vals_ok = std::memcmp(ref_vals.data(), h_sorted_vals.data(),
                                     sizeof(uint32_t) * count) == 0;
    bool const sorted = std::is_sorted(h_sorted_keys.begin(), h_sorted_keys.end(), less);
    bool const ok = keys_ok && vals_ok;
    std::printf("%s  pairs  seed=%u count=%llu bits=[%d,%d)  [keys=%d vals=%d sorted=%d  %.2fms]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long long)count, begin_bit, end_bit,
                keys_ok, vals_ok, sorted, ms);
    if (!ok) {
        uint64_t const show = std::min<uint64_t>(count, 16);
        std::printf("  got [0..%llu): ", (unsigned long long)show);
        for (uint64_t i = 0; i < show; ++i) std::printf("%u ", h_sorted_keys[i]);
        std::printf("\n  ref [0..%llu): ", (unsigned long long)show);
        for (uint64_t i = 0; i < show; ++i) std::printf("%u ", ref_keys[i]);
        std::printf("\n  got [N-%llu..N): ", (unsigned long long)show);
        for (uint64_t i = count - show; i < count; ++i) std::printf("%u ", h_sorted_keys[i]);
        std::printf("\n");
    }
    return ok;
}

bool run_keys(uint32_t seed, uint64_t count, int begin_bit = 0, int end_bit = 48)
{
    auto& q = pos2gpu::sycl_backend::queue();

    std::mt19937_64 rng(seed);
    std::vector<uint64_t> h_keys(count);
    uint64_t const mask = (UINT64_MAX >> (64 - (end_bit - begin_bit))) << begin_bit;
    for (uint64_t i = 0; i < count; ++i) {
        h_keys[i] = begin_bit == 0 ? rng() : (rng() & ~mask) | ((i % 5 << begin_bit) & mask);
    }

    auto less = [mask](uint64_t a, uint64_t b) { return (a & mask) < (b & mask); };
    std::vector<uint64_t> ref = h_keys;
    std::stable_sort(ref.begin(), ref.end(), less);

    uint64_t* d_in  = sycl::malloc_device<uint64_t>(count, q);
    uint64_t* d_out = sycl::malloc_device<uint64_t>(count, q);
    q.memcpy(d_in, h_keys.data(), sizeof(uint64_t) * count).wait();

    size_t scratch_bytes = 0;
    pos2gpu::launch_sort_keys_u64(nullptr, scratch_bytes, nullptr, nullptr,
                                  count, begin_bit, end_bit, q);
    void* d_scratch = scratch_bytes ? sycl::malloc_device(scratch_bytes, q) : nullptr;
    auto const t0 = std::chrono::steady_clock::now();
    pos2gpu::launch_sort_keys_u64(
        d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}),
        scratch_bytes,
        d_in, d_out,
        count, begin_bit, end_bit, q);
    q.wait();
    auto const t1 = std::chrono::steady_clock::now();
    double const ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<uint64_t> h_sorted(count);
    q.memcpy(h_sorted.data(), d_out, sizeof(uint64_t) * count).wait();

    if (d_scratch) sycl::free(d_scratch, q);
    sycl::free(d_in, q);
    sycl::free(d_out, q);

    bool const ok = std::memcmp(ref.data(), h_sorted.data(),
                                sizeof(uint64_t) * count) == 0;
    bool const sorted = std::is_sorted(h_sorted.begin(), h_sorted.end(), less);
    std::printf("%s  keys   seed=%u count=%llu bits=[%d,%d)  [match=%d sorted=%d  %.2fms]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long long)count, begin_bit, end_bit,
                ok, sorted, ms);
    return ok;
}

} // namespace

int main()
{
    auto& q = pos2gpu::sycl_backend::queue();
    std::printf("device: %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str());

    bool all_pass = true;
    for (auto [left, right] : {std::pair{0u, 0u}, {0u, 2053u}, {1031u, 0u},
                               {9u, 3113u}, {1768u, 1875u}})
        all_pass &= run_merge(left, right);
    for (uint64_t n : {63u, 64u, 65u, 1023u, 1024u, 1025u, 131073u}) {
        all_pass &= run_pairs(7, n, 3, 8);
        all_pass &= run_keys(7, n, 29, 38);
    }
    // The powers of two all make scan_n (= RADIX * ceil(count/1024)) an exact
    // multiple of the parallel scan's SCAN_TILE, so they only ever exercise
    // clean block boundaries. The trailing non-power-of-two sizes force a
    // RAGGED final scan block (132000 -> a 16-element tail; 1500000 -> 912;
    // 5000003 -> 304). Real per-table plot counts are almost always ragged, so
    // without these a ragged-block scan bug ships green (see
    // project-sycl-sort-scan-perf).
    for (uint32_t seed : { 1u, 7u, 31u }) {
        for (uint64_t n : { 16ull, 1ull << 14, 1ull << 18, 1ull << 20,
                            132000ull, 1500000ull, 5000003ull }) {
            if (!run_pairs(seed, n)) all_pass = false;
            if (!run_keys (seed, n)) all_pass = false;
        }
    }
    return all_pass ? 0 : 1;
}
