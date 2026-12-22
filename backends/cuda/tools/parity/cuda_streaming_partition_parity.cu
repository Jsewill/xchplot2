// Check complete matching rows and stable order across lanes and GPU blocks.
#include "gpu/CudaError.hpp"
#include "gpu/RadixSort.cuh"
#include "gpu/StreamingPartition.cuh"
#include "host/GpuPipeline.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

#define CHECK(call) pos2gpu::check_cuda((call), #call)

bool sort_bounds()
{
    // A scratch query must reject a count that would silently wrap to zero.
    constexpr auto too_many = uint64_t{1} << 32;
    cub::DoubleBuffer<uint32_t> keys(nullptr, nullptr);
    cub::DoubleBuffer<uint64_t> values(nullptr, nullptr);
    uint32_t* rows = nullptr;
    size_t bytes = 0;
    return pos2gpu::radix_sort_keys(nullptr, bytes, values, too_many, 0, 56, nullptr) == cudaErrorInvalidValue &&
           pos2gpu::radix_sort_pairs(nullptr, bytes, keys, values, too_many, 0, 28) == cudaErrorInvalidValue &&
           pos2gpu::radix_sort_pairs(nullptr, bytes, rows, rows, nullptr, nullptr, too_many, 0, 28, nullptr) ==
               cudaErrorInvalidValue;
}

bool host_buckets(unsigned lanes, unsigned bits, uint32_t count, bool skewed, bool triples)
{
    constexpr unsigned shift = 12;
    auto const bins = 1u << bits;
    std::mt19937 random(327);
    std::vector<uint32_t> keys(count), xbits(count), starts(bins + 1), expected(bins + 1);
    std::vector<uint64_t> meta(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto const bucket = skewed ? bins - 1 : random() % bins;
        keys[i] = (bucket << shift) | (random() % 4);
        xbits[i] = random();
        meta[i] = (uint64_t(i) << 32) | random();
        ++expected[bucket + 1];
    }
    std::partial_sum(expected.begin(), expected.end(), expected.begin());
    constexpr uint32_t canary = 0xdace1234u;
    std::vector<uint32_t> out_keys(count + 2, canary), out_xbits(count + 2, canary);
    std::vector<uint64_t> out_meta(count + 2, canary);
    pos2gpu::GpuPipelineConfig cfg;
    cfg.host_threads = lanes;
    unsigned granted = 0;
    cfg.reserve_host_threads = [&](unsigned n) { granted = n; return std::shared_ptr<void>{}; };
    pos2gpu::detail::partition_match_rows(cfg, keys, meta.data(), triples ? xbits.data() : nullptr,
        out_keys.data() + 1, out_meta.data() + 1, triples ? out_xbits.data() + 1 : nullptr, starts, shift);
    if (starts != expected || !granted || granted > lanes) return false;
    for (uint32_t i = 0; i < count; ++i) {
        auto const j = 1 + expected[keys[i] >> shift]++;
        if (out_keys[j] != keys[i] || out_meta[j] != meta[i] ||
            out_xbits[j] != (triples ? xbits[i] : canary)) return false;
    }
    for (auto i : {0u, count + 1})
        if (out_keys[i] != canary || out_meta[i] != canary || out_xbits[i] != canary) return false;
    return true;
}

bool indexed(uint32_t count, bool skewed, bool park_keys, bool mapped = false)
{
    std::mt19937 random(17);
    std::vector<uint32_t> keys(count), order(count), parked(count), result(count);
    for (auto& key : keys) key = ((skewed ? 15u : random() % 16) << 24) | (random() % 256);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return keys[a] < keys[b]; });
    uint32_t* input = nullptr;
    uint64_t* rows = nullptr;
    void* scratch = nullptr;
    size_t bytes = 0;
    bool sorted = false;
    CHECK(pos2gpu::launch_indexed_k28_sort(nullptr, bytes, nullptr, nullptr, nullptr, count, sorted));
    if (count < 2) return !sorted && !bytes;
    uint64_t* alternate = nullptr;
    if (mapped) {
        CHECK(cudaMallocHost(&input, count * sizeof(uint32_t)));
        CHECK(cudaMalloc(&alternate, (count / 8) * sizeof(uint64_t)));
    } else {
        CHECK(cudaMalloc(&input, count * sizeof(uint32_t)));
    }
    CHECK(cudaMalloc(&rows, count * sizeof(uint64_t)));
    CHECK(cudaMalloc(&scratch, bytes));
    CHECK(cudaMemcpy(input, keys.data(), count * sizeof(uint32_t), cudaMemcpyDefault));
    auto short_bytes = bytes - 1;
    bool ok = pos2gpu::launch_indexed_k28_sort(scratch, short_bytes, input, rows, nullptr, count, sorted)
        == cudaErrorInvalidValue;
    std::span<uint64_t> tile;
    if (mapped) {
        tile = {alternate, count / 8};
        CHECK(pos2gpu::launch_indexed_k28_sort(scratch, bytes, input, rows, nullptr,
                                               count, sorted, nullptr, tile.first(1)));
        ok &= !sorted;
    }
    CHECK(pos2gpu::launch_indexed_k28_sort(scratch, bytes, input, rows, park_keys ? parked.data() : nullptr,
                                            count, sorted, nullptr, tile));
    if (skewed || park_keys) {
        CHECK(cudaMemcpy(result.data(), input, count * sizeof(uint32_t), cudaMemcpyDefault));
        if (skewed) ok &= !sorted && result == keys;
        else {
            ok &= sorted && result == order;
            for (uint32_t i = 0; i < count; ++i) ok &= parked[i] == keys[order[i]];
        }
    } else {
        std::vector<uint64_t> packed(count);
        CHECK(cudaMemcpy(packed.data(), rows, count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        ok &= sorted;
        for (uint32_t i = 0; i < count; ++i)
            ok &= packed[i] == (uint64_t(order[i]) << 32 | keys[order[i]]);
    }
    CHECK(cudaFree(scratch));
    CHECK(cudaFree(rows));
    if (mapped) {
        ok &= std::equal(keys.begin(), keys.end(), input);
        CHECK(cudaFreeHost(input));
        CHECK(cudaFree(alternate));
    } else {
        CHECK(cudaFree(input));
    }
    return ok;
}

} // namespace

int main()
{
    if (!sort_bounds()) {
        std::fprintf(stderr, "radix sort accepted a truncated row count\n");
        return 1;
    }
    for (auto lanes : {1u, 3u, 5u, 8u}) {
        for (bool triples : {false, true}) {
            if (!host_buckets(lanes, 4, 0, false, triples) || !host_buckets(lanes, 6, 1, true, triples) ||
                !host_buckets(lanes, 4, 65539, false, triples) || !host_buckets(lanes, 6, 131083, false, triples) ||
                !host_buckets(lanes, 6, 65539, true, triples)) {
                std::fprintf(stderr, "host partition mismatch with %u lanes, triples=%d\n", lanes, triples);
                return 1;
            }
        }
    }
    for (auto count : {0u, 1u, 2047u, 2048u, 2049u, 131083u, 1048579u}) {
        for (bool park : {false, true}) {
            if (!indexed(count, false, park) || !indexed(count, true, park)) {
                std::fprintf(stderr, "indexed sort mismatch with %u rows, parked=%d\n", count, park);
                return 1;
            }
        }
    }
    if (!indexed(131083, false, false, true) || !indexed(4097, true, false, true)) {
        std::fprintf(stderr, "indexed sort mismatch using a mapped key column\n");
        return 1;
    }
    std::puts("Streaming partitions match stable CPU row order");
}
