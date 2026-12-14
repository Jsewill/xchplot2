// Compare direct metadata sorts against sorting row indices and gathering.
// For T2 the Xbits column carries the original row number, so equal keys
// must preserve exactly the same order in all three columns.

#include "gpu/PipelineKernels.cuh"
#include "gpu/Sort.cuh"
#include "gpu/SyclBackend.hpp"
#include "host/PoolSizing.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

bool run_case(uint32_t seed, uint64_t count, int begin_bit, int end_bit, bool t2 = false)
{
    auto& q = pos2gpu::sycl_backend::queue();

    std::mt19937_64 rng(seed);
    std::vector<uint32_t> h_keys(count);
    std::vector<uint64_t> h_vals(count);
    for (uint64_t i = 0; i < count; ++i) {
        h_keys[i] = static_cast<uint32_t>(t2 ? i % 257 : i);
        h_vals[i] = rng();
    }
    std::shuffle(h_keys.begin(), h_keys.end(), rng);

    // Device buffers: separate copies for the reference and the
    // under-test path.
    uint32_t* d_keys_a       = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_keys_b       = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_keys_out_ref = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_keys_out_uut = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_idx_in       = sycl::malloc_device<uint32_t>(count, q);
    uint32_t* d_idx_out      = sycl::malloc_device<uint32_t>(count, q);
    uint64_t* d_vals_a       = sycl::malloc_device<uint64_t>(count, q);
    uint64_t* d_vals_b       = sycl::malloc_device<uint64_t>(count, q);
    uint64_t* d_vals_out_ref = sycl::malloc_device<uint64_t>(count, q);
    uint64_t* d_vals_out_uut = sycl::malloc_device<uint64_t>(count, q);
    // q.wait() (not .wait() on the last copy): out-of-order queue.
    q.memcpy(d_keys_a, h_keys.data(), sizeof(uint32_t) * count);
    q.memcpy(d_keys_b, h_keys.data(), sizeof(uint32_t) * count);
    q.memcpy(d_vals_a, h_vals.data(), sizeof(uint64_t) * count);
    q.memcpy(d_vals_b, h_vals.data(), sizeof(uint64_t) * count);
    q.wait();

    // Reference: u32_u32 sort with identity vals + gather_u64.
    pos2gpu::launch_init_u32_identity(d_idx_in, count, q);
    size_t ref_scratch = 0;
    pos2gpu::launch_sort_pairs_u32_u32(
        nullptr, ref_scratch,
        d_keys_a, d_keys_out_ref,
        d_idx_in, d_idx_out,
        count, begin_bit, end_bit, q);
    void* d_ref_scratch = ref_scratch ? sycl::malloc_device(ref_scratch, q) : nullptr;

    auto const t_ref0 = std::chrono::steady_clock::now();
    pos2gpu::launch_sort_pairs_u32_u32(
        d_ref_scratch ? d_ref_scratch : reinterpret_cast<void*>(uintptr_t{1}),
        ref_scratch,
        d_keys_a, d_keys_out_ref,
        d_idx_in, d_idx_out,
        count, begin_bit, end_bit, q);
    pos2gpu::launch_gather_u64(d_vals_a, d_idx_out, d_vals_out_ref, count, q);
    q.wait();
    auto const t_ref1 = std::chrono::steady_clock::now();
    double const ref_ms = std::chrono::duration<double, std::milli>(t_ref1 - t_ref0).count();

    // Reuse the reference sort's dead input columns for T2's Xbits.
    if (t2) pos2gpu::launch_init_u32_identity(d_idx_in, count, q);
    size_t uut_scratch = 0;
    auto sort = [&](void* storage) {
        if (t2)
            pos2gpu::launch_sort_match_columns_sycl(storage, uut_scratch, d_keys_b, d_keys_out_uut,
                d_vals_b, d_vals_out_uut, d_idx_in, d_keys_a, count, begin_bit, end_bit, q);
        else
            pos2gpu::launch_sort_pairs_u32_u64(storage, uut_scratch, d_keys_b, d_keys_out_uut,
                d_vals_b, d_vals_out_uut, count, begin_bit, end_bit, q);
    };
    sort(nullptr);
    void* d_uut_scratch = uut_scratch ? sycl::malloc_device(uut_scratch, q) : nullptr;

    auto const t_uut0 = std::chrono::steady_clock::now();
    sort(d_uut_scratch ? d_uut_scratch : reinterpret_cast<void*>(uintptr_t{1}));
    q.wait();
    auto const t_uut1 = std::chrono::steady_clock::now();
    double const uut_ms = std::chrono::duration<double, std::milli>(t_uut1 - t_uut0).count();

    std::vector<uint32_t> h_ref_keys(count), h_uut_keys(count);
    std::vector<uint64_t> h_ref_vals(count), h_uut_vals(count);
    q.memcpy(h_ref_keys.data(), d_keys_out_ref, sizeof(uint32_t) * count);
    q.memcpy(h_uut_keys.data(), d_keys_out_uut, sizeof(uint32_t) * count);
    q.memcpy(h_ref_vals.data(), d_vals_out_ref, sizeof(uint64_t) * count);
    q.memcpy(h_uut_vals.data(), d_vals_out_uut, sizeof(uint64_t) * count);
    std::vector<uint32_t> ref_bits(t2 ? count : 0), uut_bits(t2 ? count : 0);
    if (t2) {
        q.memcpy(ref_bits.data(), d_idx_out, sizeof(uint32_t) * count);
        q.memcpy(uut_bits.data(), d_keys_a, sizeof(uint32_t) * count);
    }
    q.wait();

    if (d_ref_scratch) sycl::free(d_ref_scratch, q);
    if (d_uut_scratch) sycl::free(d_uut_scratch, q);
    sycl::free(d_keys_a, q);       sycl::free(d_keys_b, q);
    sycl::free(d_keys_out_ref, q); sycl::free(d_keys_out_uut, q);
    sycl::free(d_idx_in, q);       sycl::free(d_idx_out, q);
    sycl::free(d_vals_a, q);       sycl::free(d_vals_b, q);
    sycl::free(d_vals_out_ref, q); sycl::free(d_vals_out_uut, q);

    bool const keys_ok = std::memcmp(h_ref_keys.data(), h_uut_keys.data(),
                                     sizeof(uint32_t) * count) == 0;
    bool const vals_ok = std::memcmp(h_ref_vals.data(), h_uut_vals.data(),
                                     sizeof(uint64_t) * count) == 0;
    bool const bits_ok = ref_bits == uut_bits;
    bool const ok = keys_ok && vals_ok && bits_ok;
    std::printf("%s  seed=%u n=%llu  [keys=%d vals=%d t2=%d bits=%d  ref%.2fms uut%.2fms]\n",
                ok ? "PASS" : "FAIL", seed, (unsigned long long)count,
                keys_ok, vals_ok, t2, bits_ok, ref_ms, uut_ms);
    return ok;
}

// Check the real k28 worst-case storage queries without allocating tables.
// Pool sizes its scratch using the index sort. Plain and Compact can also
// lend their idle match index to the direct sort.
bool check_column_scratch(sycl::queue& q)
{
    auto const cap = pos2gpu::match_phase_capacity(28, 2);
    size_t indices = 0, metadata = 0, columns = 0;
    pos2gpu::launch_sort_pairs_u32_u32(nullptr, indices, nullptr, nullptr, nullptr, nullptr, cap, 0, 28, q);
    pos2gpu::launch_sort_pairs_u32_u64(nullptr, metadata, nullptr, nullptr, nullptr, nullptr, cap, 0, 28, q);
    pos2gpu::launch_sort_match_columns_sycl(nullptr, columns, nullptr, nullptr, nullptr, nullptr,
                                           nullptr, nullptr, cap, 0, 28, q);
    bool const ok = indices && metadata == indices && columns == indices &&
                    columns <= pos2gpu::match_target_bytes(28);
    std::printf("%s  k28 radix scratch  indices=%zu metadata=%zu columns=%zu\n",
                ok ? "PASS" : "FAIL", indices, metadata, columns);
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::strcmp(argv[1], "--cpu") == 0)
        pos2gpu::sycl_backend::set_current_device_id(pos2gpu::kCpuDeviceId);
    else if (argc != 1) {
        std::fprintf(stderr, "usage: sycl_sort_u32_u64_parity [--cpu]\n");
        return 2;
    }
    auto& q = pos2gpu::sycl_backend::queue();
    std::printf("device: %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str());

    bool all_pass = true;
    for (uint32_t seed : { 1u, 7u, 31u }) {
        for (uint64_t n : { uint64_t{16},
                            uint64_t{1} << 14,
                            uint64_t{1} << 18,
                            uint64_t{1} << 20,
                            uint64_t{1} << 22 }) {
            all_pass &= run_case(seed, n, /*begin_bit=*/0, /*end_bit=*/22);
        }
    }

    if (pos2gpu::supports_direct_match_sort(q.get_device())) {
        all_pass &= check_column_scratch(q);
        for (uint64_t n : {1023u, 1024u, 1025u, 4095u, 4096u, 4097u,
                           131071u, 131072u, 131073u, 4194307u}) {
            all_pass &= run_case(17, n, 0, 28, true);
            all_pass &= run_case(31, n, 2, 9, true);
        }
    }
    std::printf("\n==> %s\n", all_pass ? "ALL OK" : "SOME FAILED");
    return all_pass ? 0 : 1;
}
