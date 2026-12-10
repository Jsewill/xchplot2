// Compare mapped-host bucket boundaries and complete rows with the CPU input.
#include "gpu/CudaError.hpp"
#include "gpu/StreamingPartition.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

namespace {

#define CHECK(call) pos2gpu::check_cuda((call), #call)

template<class T>
auto pinned(size_t count)
{
    T* p = nullptr;
    CHECK(cudaMallocHost(&p, count * sizeof(T)));
    return std::unique_ptr<T[], decltype(&cudaFreeHost)>(p, cudaFreeHost);
}

enum class Columns { pair, triple, indexed };

bool run_case(uint32_t count, int bits, uint64_t tiles, bool skewed, Columns columns)
{
    constexpr int shift = 12;
    uint32_t const buckets = 1u << bits;
    std::mt19937 random(327);
    std::vector<uint32_t> keys(count), expected_starts(buckets + 1);
    auto vals = pinned<uint64_t>(count + 1);
    auto vals2 = pinned<uint32_t>(count + 1);
    for (uint32_t row = 0; row < count; ++row) {
        uint32_t const bucket = skewed ? buckets - 1 : random() % buckets;
        keys[row] = (bucket << shift) | (random() % 4);
        vals[row] = (uint64_t(row) << 32) | random();
        vals2[row] = random();
        ++expected_starts[bucket + 1];
    }
    std::partial_sum(expected_starts.begin(), expected_starts.end(), expected_starts.begin());

    uint32_t* device_keys = nullptr;
    CHECK(cudaMalloc(&device_keys, std::max(1u, count) * sizeof(uint32_t)));
    if (count) CHECK(cudaMemcpy(device_keys, keys.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    auto out_keys = pinned<uint32_t>(count + 2);
    auto out_vals = pinned<uint64_t>(count + 2);
    auto out_vals2 = pinned<uint32_t>(count + 2);
    auto starts = pinned<uint32_t>(buckets + 1);
    constexpr uint32_t canary = 0xdace1234u;
    for (auto i : {0u, count + 1}) {
        out_keys[i] = canary;
        out_vals[i] = canary;
        out_vals2[i] = canary;
    }
    auto partition = [&](void* scratch, size_t& bytes) {
        if (columns == Columns::pair) {
            return pos2gpu::launch_streaming_partition_u32_u64(scratch, bytes, device_keys, vals.get(),
                out_keys.get() + 1, out_vals.get() + 1, starts.get(), count, shift, bits, tiles);
        }
        return pos2gpu::launch_streaming_partition_u32_u64_u32(scratch, bytes, device_keys, vals.get(),
            columns == Columns::indexed ? nullptr : vals2.get(), out_keys.get() + 1, out_vals.get() + 1,
            out_vals2.get() + 1, starts.get(), count, shift, bits, tiles);
    };
    void* scratch = nullptr;
    size_t bytes = 0;
    CHECK(partition(nullptr, bytes));
    CHECK(cudaMalloc(&scratch, bytes));
    CHECK(partition(scratch, bytes));
    CHECK(cudaFree(scratch));
    CHECK(cudaFree(device_keys));

    if (!std::equal(expected_starts.begin(), expected_starts.end(), starts.get())) return false;
    std::vector<bool> seen(count);
    for (uint32_t bucket = 0; bucket < buckets; ++bucket) {
        for (uint32_t i = starts[bucket]; i < starts[bucket + 1]; ++i) {
            uint32_t const row = static_cast<uint32_t>(out_vals[i + 1] >> 32);
            if (row >= count || seen[row] || out_keys[i + 1] != keys[row] ||
                (keys[row] >> shift) != bucket || out_vals[i + 1] != vals[row]) return false;
            if (columns == Columns::indexed && out_vals2[i + 1] != row) return false;
            if (columns == Columns::triple && out_vals2[i + 1] != vals2[row]) return false;
            seen[row] = true;
        }
    }
    for (auto i : {0u, count + 1}) {
        if (out_keys[i] != canary || out_vals[i] != canary || out_vals2[i] != canary) return false;
    }
    return true;
}

} // namespace

int main()
{
    struct Input { uint32_t count; int bits; uint64_t tiles; bool skewed; };
    for (auto columns : {Columns::pair, Columns::triple, Columns::indexed}) {
        for (auto [count, bits, tiles, skewed] : {Input{0, 4, 0, false}, {1, 8, 3, false},
                 {65539, 4, 3, false}, {131083, 8, 3, false}, {65539, 8, 2, true}, {32771, 9, 3, false}}) {
            if (!run_case(count, bits, tiles, skewed, columns)) {
                std::fprintf(stderr, "partition mismatch for %u rows, %d bits, %llu tiles, skew=%d, columns=%d\n",
                    count, bits, static_cast<unsigned long long>(tiles), skewed, static_cast<int>(columns));
                return 1;
            }
        }
    }
    std::puts("CUDA streaming partition matches CPU bucket and row identities");
}
