// Compare the active sort backend and the streaming two-way merge against
// host references. A stable merge must preserve the original row indices
// across equal keys as well as the sorted keys themselves.

#include "gpu/PipelineKernels.cuh"
#include "gpu/Sort.cuh"
#include "gpu/SyclBackend.hpp"
#include "gpu/T2Offsets.cuh"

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

bool run_indexed(uint32_t count, bool skewed, bool mapped = false)
{
    auto& q = pos2gpu::sycl_backend::queue();
    std::vector<uint32_t> keys(count);
    std::vector<uint64_t> rows(count), reference(count);
    for (uint32_t i = 0; i < count; ++i) {
        // Duplicate keys, empty buckets and both extremes of the high digit.
        auto const prefix = skewed ? 15u : (i % 6) * 3;
        keys[i] = (prefix << 24) | (i % 31);
        reference[i] = (uint64_t{i} << 32) | keys[i];
    }
    std::stable_sort(reference.begin(), reference.end(), [](uint64_t a, uint64_t b) {
        return uint32_t(a) < uint32_t(b);
    });
    auto* input = mapped ? sycl::malloc_host<uint32_t>(count, q) : sycl::malloc_device<uint32_t>(count, q);
    auto* output = sycl::malloc_device<uint64_t>(count, q);
    size_t bytes = 0;
    pos2gpu::launch_sort_pairs_u32_u32(nullptr, bytes, nullptr, nullptr, nullptr, nullptr, count, 0, 28, q);
    auto* scratch = sycl::malloc_device<unsigned char>(bytes, q);
    q.memcpy(input, keys.data(), count * sizeof(uint32_t)).wait_and_throw();
    std::span<uint64_t> alternate;
    bool ok = true;
    if (mapped) {
        // Six occupied bins. A tile sized for eight must decline before
        // the retry with room for the largest bin, including its tail.
        auto const size = (count + 5) / 6;
        alternate = {sycl::malloc_device<uint64_t>(size, q), size};
        ok &= !pos2gpu::try_sort_indexed_k28_sycl(scratch, bytes, input, output, count, q, alternate.first(count / 8));
    }
    bool const sorted = pos2gpu::try_sort_indexed_k28_sycl(scratch, bytes, input, output, count, q, alternate);
    ok &= sorted != skewed;
    if (sorted) {
        q.memcpy(rows.data(), output, count * sizeof(uint64_t)).wait_and_throw();
        ok &= rows == reference;
    }
    if (mapped || !sorted) {
        std::vector<uint32_t> preserved(count);
        q.memcpy(preserved.data(), input, count * sizeof(uint32_t)).wait_and_throw();
        ok &= preserved == keys;
    }
    if (mapped) sycl::free(alternate.data(), q);
    sycl::free(scratch, q);
    sycl::free(output, q);
    sycl::free(input, q);
    std::printf("%s  k28 indexed sort count=%u skewed=%d mapped=%d\n", ok ? "PASS" : "FAIL", count, skewed, mapped);
    return ok;
}

bool run_match_columns(uint32_t count, bool with_xbits)
{
    auto& q = pos2gpu::sycl_backend::queue();
    std::vector<uint32_t> keys(count), xbits(count), order(count);
    std::vector<uint64_t> meta(count);
    for (uint32_t i = 0; i < count; ++i) {
        // Sparse high digits, long ties, both halves of the metadata distinct.
        keys[i] = ((i % 4) << 26) | (i % 53);
        meta[i] = (uint64_t{~i} << 32) | i;
        xbits[i] = i ^ 0x5a5a5a5au;
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return keys[i] < keys[j]; });
    auto* k = sycl::malloc_device<uint32_t>(2 * count, q);
    auto* m = sycl::malloc_device<uint64_t>(2 * count, q);
    auto* x = with_xbits ? sycl::malloc_device<uint32_t>(2 * count, q) : nullptr;
    uint32_t* columns = nullptr;
    uint64_t* alternate = nullptr;
    auto* sorted_keys = k + count;
    auto* sorted_meta = m + count;
    auto* sorted_xbits = x ? x + count : nullptr;
    bool ok = true;
#ifdef XCHPLOT2_HAVE_CUB
    auto const stride = count + 13;
    uint64_t* offsets = nullptr;
    if (x && q.get_device().get_backend() == sycl::backend::cuda) {
        columns = sycl::malloc_device<uint32_t>(2 * stride, q);
        alternate = sycl::malloc_device<uint64_t>(stride, q);
        offsets = sycl::malloc_device<uint64_t>(5, q);
    }
#endif
    q.memcpy(k, keys.data(), sizeof(uint32_t) * count);
    q.memcpy(m, meta.data(), sizeof(uint64_t) * count);
    if (x) q.memcpy(x, xbits.data(), sizeof(uint32_t) * count);
    q.wait_and_throw();
    size_t bytes = 0;
    auto sort = [&](void* scratch) {
#ifdef XCHPLOT2_HAVE_CUB
        if (columns) {
            auto const sorted = pos2gpu::launch_sort_match_columns_cub(
                scratch, bytes, k, x, m, m + count, columns, alternate, stride, count, 28, q);
            if (scratch) {
                ok &= sorted.columns == columns || sorted.columns == reinterpret_cast<uint32_t*>(alternate);
                ok &= (sorted.metadata == m && sorted.spare == m + count) ||
                      (sorted.metadata == m + count && sorted.spare == m);
                sorted_keys = sorted.columns;
                sorted_meta = sorted.metadata;
                sorted_xbits = sorted.columns + stride;
            }
            return;
        }
#endif
        if (x) pos2gpu::launch_sort_match_columns_sycl(scratch, bytes, k, k + count, m, m + count,
                                                        x, x + count, count, 0, 28, q);
        else pos2gpu::launch_sort_pairs_u32_u64(scratch, bytes, k, k + count, m, m + count, count, 0, 28, q);
    };
    sort(nullptr);
    auto* scratch = sycl::malloc_device<unsigned char>(bytes, q);
    sort(scratch);
#ifdef XCHPLOT2_HAVE_CUB
    if (columns) {
        // T3 reads the keys immediately on the same out-of-order queue.
        // A queue wait here would hide an unfinished column unpack.
        pos2gpu::launch_t2_compute_bucket_offsets(sorted_keys, count, 26, 4, offsets, q);
        uint64_t boundaries[5];
        q.memcpy(boundaries, offsets, sizeof(boundaries)).wait_and_throw();
        for (uint32_t b = 0; b <= 4; ++b)
            ok &= boundaries[b] == (count / 4) * b + std::min(count % 4, b);
        sycl::free(offsets, q);
    }
#endif
    q.wait_and_throw();
    q.memcpy(keys.data(), sorted_keys, sizeof(uint32_t) * count);
    q.memcpy(meta.data(), sorted_meta, sizeof(uint64_t) * count);
    if (x) q.memcpy(xbits.data(), sorted_xbits, sizeof(uint32_t) * count);
    q.wait_and_throw();
    sycl::free(scratch, q);
    sycl::free(m, q);
    sycl::free(k, q);
    if (x) sycl::free(x, q);
    if (columns) sycl::free(columns, q);
    if (alternate) sycl::free(alternate, q);
    for (uint32_t i = 0; i < count; ++i) {
        auto const row = order[i];
        ok &= keys[i] == (((row % 4) << 26) | (row % 53));
        ok &= meta[i] == ((uint64_t{~row} << 32) | row);
        if (with_xbits) ok &= xbits[i] == (row ^ 0x5a5a5a5au);
    }
    std::printf("%s  match columns count=%u xbits=%d\n", ok ? "PASS" : "FAIL", count, with_xbits);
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

bool run_keys(uint32_t seed, uint64_t count, int begin_bit = 0, int end_bit = 48, bool fragments = false)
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

    bool flexible = true;
    if (fragments) {
        // Reuse the returned spare for the next upload. Change the data
        // between sorts so reading the previous output cannot pass.
        auto* spare = d_in;
        auto* sorted = d_out;
        std::vector<uint64_t> next(count);
        for (int pass = 0; pass < 2; ++pass) {
            for (auto& key : h_keys) key = rng();
            q.memcpy(spare, h_keys.data(), sizeof(uint64_t) * count).wait();
            auto* before = spare;
            pos2gpu::launch_sort_fragment_buffers(
                d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}), scratch_bytes,
                spare, sorted, count, end_bit, q);
            q.wait_and_throw();
            flexible &= (spare == d_in && sorted == d_out) || (spare == d_out && sorted == d_in);
            // The host backend uses four bits per pass.
            if (q.get_device().get_backend() == sycl::backend::omp)
                flexible &= (sorted == before) == (((end_bit + 3) / 4) % 2 == 0);
            q.memcpy(next.data(), sorted, sizeof(uint64_t) * count).wait();
            std::stable_sort(h_keys.begin(), h_keys.end(), less);
            flexible &= next == h_keys;
        }
        // A pooled producer can also require a specific independent
        // destination. Only the live rows of that slot belong to this sort.
        auto* writer = sycl::malloc_device<uint64_t>(count + 2, q);
        if (!writer) throw std::bad_alloc();
        for (auto& key : h_keys) key = rng();
        q.memcpy(d_in, h_keys.data(), count * sizeof(uint64_t)).wait_and_throw();
        q.fill(writer, UINT64_MAX, count + 2).wait_and_throw();
        pos2gpu::launch_sort_keys_u64(
            d_scratch ? d_scratch : reinterpret_cast<void*>(uintptr_t{1}), scratch_bytes,
            d_in, writer + 1, count, begin_bit, end_bit, q, d_out);
        q.wait_and_throw();
        next.resize(count + 2);
        q.memcpy(next.data(), writer, next.size() * sizeof(uint64_t)).wait_and_throw();
        sycl::free(writer, q);
        std::stable_sort(h_keys.begin(), h_keys.end(), less);
        flexible &= next.front() == UINT64_MAX && next.back() == UINT64_MAX &&
                    std::equal(h_keys.begin(), h_keys.end(), next.begin() + 1);
    }

    if (d_scratch) sycl::free(d_scratch, q);
    sycl::free(d_in, q);
    sycl::free(d_out, q);

    bool const ok = flexible && std::memcmp(ref.data(), h_sorted.data(),
                                sizeof(uint64_t) * count) == 0;
    bool const sorted = std::is_sorted(h_sorted.begin(), h_sorted.end(), less);
    std::printf("%s  keys   seed=%u count=%llu bits=[%d,%d)  [match=%d sorted=%d  %.2fms]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long long)count, begin_bit, end_bit,
                ok, sorted, ms);
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::strcmp(argv[1], "--cpu") == 0)
        pos2gpu::sycl_backend::set_current_device_id(pos2gpu::kCpuDeviceId);
    else if (argc != 1) {
        std::fprintf(stderr, "usage: sycl_sort_parity [--cpu]\n");
        return 2;
    }
    auto& q = pos2gpu::sycl_backend::queue();
    std::printf("device: %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str());

    bool all_pass = true;
    bool columns = pos2gpu::supports_direct_match_sort(q.get_device());
#ifdef XCHPLOT2_HAVE_CUB
    columns = columns || q.get_device().get_backend() == sycl::backend::cuda;
#endif
    if (columns) {
        for (auto n : {31u, 4095u, 4096u, 4097u, 131073u}) {
            all_pass &= run_match_columns(n, false);
            all_pass &= run_match_columns(n, true);
        }
    }
    if (pos2gpu::supports_indexed_match_sort(q.get_device())) {
        all_pass &= run_indexed(131073, false);
        all_pass &= run_indexed(4097, true);
        if (q.get_device().get_backend() != sycl::backend::level_zero) {
            all_pass &= run_indexed(131073, false, true);
            all_pass &= run_indexed(4097, true, true);
        }
    }
    for (auto [left, right] : {std::pair{0u, 0u}, {0u, 2053u}, {1031u, 0u},
                               {9u, 3113u}, {1768u, 1875u}})
        all_pass &= run_merge(left, right);
    // Both tile layouts fill the first 2048-entry scan block at 131072
    // rows. Exercise partial masks, tile tails and duplicate keys across
    // both that boundary and the next full scan block.
    for (uint64_t n : {31u, 32u, 33u, 63u, 64u, 65u, 1023u, 1024u, 1025u, 4095u, 4096u, 4097u,
                       131071u, 131072u, 131073u, 262145u}) {
        all_pass &= run_pairs(7, n, 3, 8);
        all_pass &= run_keys(7, n, 29, 38);
    }
    // At k28, the pair and fragment sorts take odd and even pass counts
    // respectively. Check both output locations with a partial final tile.
    all_pass &= run_pairs(7, 4097, 0, 28);
    for (int bits : {52, 54, 55, 56})
        all_pass &= run_keys(7, 4097, 0, bits, /*fragments=*/true);
    // First full seven-bit tile and first multi-block histogram scan.
    for (uint64_t n : {7167u, 7168u, 7169u, 114688u, 114689u})
        all_pass &= run_keys(7, n, 0, 56, /*fragments=*/true);
    // Real per-table counts usually leave a partial final scan block.
    // A missed carry here would shift the start of the next digit.
    for (uint32_t seed : { 1u, 7u, 31u }) {
        for (uint64_t n : { 16ull, 1ull << 14, 1ull << 18, 1ull << 20,
                            132000ull, 1500000ull, 5000003ull }) {
            if (!run_pairs(seed, n)) all_pass = false;
            if (!run_keys (seed, n)) all_pass = false;
        }
    }
    return all_pass ? 0 : 1;
}
