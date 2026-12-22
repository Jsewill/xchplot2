#include "gpu/StreamingPartition.cuh"
#include "gpu/RadixSort.cuh"

#include <cub/cub.cuh>
#include <algorithm>
#include <array>

namespace pos2gpu {

// Keep device-wide CUB kernels in one CUDA translation unit. Otherwise
// CUDA can register the same kernel once per producer. Even the largest
// k28 table fits a 32-bit row count, including the overflow allowance.
template<class Key, class Value>
cudaError_t radix_sort_pairs(void* scratch, size_t& bytes, cub::DoubleBuffer<Key>& keys,
                             cub::DoubleBuffer<Value>& values, uint64_t count,
                             int begin, int end, cudaStream_t stream)
{
    if (count > UINT32_MAX) return cudaErrorInvalidValue;
    return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, values, uint32_t(count), begin, end, stream);
}

template<class Key>
cudaError_t radix_sort_pairs(void* scratch, size_t& bytes, Key* keys, Key* sorted_keys,
                             uint64_t* values, uint64_t* sorted_values, uint64_t count,
                             int begin, int end, cudaStream_t stream)
{
    if (count > UINT32_MAX) return cudaErrorInvalidValue;
    return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, sorted_keys, values, sorted_values,
                                           uint32_t(count), begin, end, stream);
}

cudaError_t radix_sort_keys(void* scratch, size_t& bytes, cub::DoubleBuffer<uint64_t>& keys,
                            uint64_t count, int begin, int end, cudaStream_t stream)
{
    if (count > UINT32_MAX) return cudaErrorInvalidValue;
    return cub::DeviceRadixSort::SortKeys(scratch, bytes, keys, uint32_t(count), begin, end, stream);
}

using Keys32 = cub::DoubleBuffer<uint32_t>;
using Keys64 = cub::DoubleBuffer<uint64_t>;
template cudaError_t radix_sort_pairs(void*, size_t&, Keys32&, Keys32&, uint64_t, int, int, cudaStream_t);
template cudaError_t radix_sort_pairs(void*, size_t&, Keys32&, Keys64&, uint64_t, int, int, cudaStream_t);
template cudaError_t radix_sort_pairs(void*, size_t&, Keys64&, Keys64&, uint64_t, int, int, cudaStream_t);
template cudaError_t radix_sort_pairs(void*, size_t&, uint32_t*, uint32_t*, uint64_t*, uint64_t*, uint64_t, int, int, cudaStream_t);
template cudaError_t radix_sort_pairs(void*, size_t&, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t, int, int, cudaStream_t);

namespace {

constexpr unsigned radix_bins = 16;
constexpr unsigned radix_threads = 256;
constexpr unsigned radix_items = 8;
constexpr unsigned radix_rows = radix_threads * radix_items;
constexpr int radix_shift = 24;

// Rows are contiguous within each block. One exclusive scan in bin-major
// order assigns disjoint, stable output ranges to its blocks.
__global__ void high_histogram(uint32_t const* keys, uint32_t count, uint32_t* offsets)
{
    __shared__ uint32_t counts[radix_bins];
    if (threadIdx.x < radix_bins) counts[threadIdx.x] = 0;
    __syncthreads();
    auto const first = blockIdx.x * radix_rows;
    for (unsigned i = first + threadIdx.x; i < first + radix_rows && i < count; i += radix_threads)
        atomicAdd(&counts[(keys[i] >> radix_shift) & (radix_bins - 1)], 1u);
    __syncthreads();
    if (threadIdx.x < radix_bins) offsets[threadIdx.x * gridDim.x + blockIdx.x] = counts[threadIdx.x];
}

__global__ void high_scatter(uint32_t const* keys, uint32_t count, uint32_t const* offsets, uint64_t* out)
{
    using Sort = cub::BlockRadixSort<uint32_t, radix_threads, radix_items, uint32_t>;
    __shared__ typename Sort::TempStorage buffer;
    __shared__ uint32_t bases[radix_bins];
    uint32_t k[radix_items], rows[radix_items];
    auto const first = blockIdx.x * radix_rows;
    if (threadIdx.x < radix_bins) {
        // Convert the block-local sorted rank to a global position.
        // Subtract the sizes of preceding digits within this block.
        uint32_t start = 0;
        for (unsigned i = 0; i < threadIdx.x; ++i) {
            auto const j = i * gridDim.x + blockIdx.x;
            start += offsets[j + 1] - offsets[j];
        }
        bases[threadIdx.x] = offsets[threadIdx.x * gridDim.x + blockIdx.x] - start;
    }
#pragma unroll
    for (unsigned i = 0; i < radix_items; ++i) {
        rows[i] = first + threadIdx.x * radix_items + i;
        k[i] = rows[i] < count ? keys[rows[i]] : UINT32_MAX;
    }
    __syncthreads();
    Sort(buffer).SortBlockedToStriped(k, rows, radix_shift, 28);
#pragma unroll
    for (unsigned i = 0; i < radix_items; ++i) {
        auto const rank = i * radix_threads + threadIdx.x;
        auto const bin = (k[i] >> radix_shift) & (radix_bins - 1);
        if (rows[i] < count) out[bases[bin] + rank] = (uint64_t(rows[i]) << 32) | k[i];
    }
}

__global__ void project_rows(uint64_t const* rows, uint32_t* out, uint32_t count, unsigned shift)
{
    auto const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = uint32_t(rows[i] >> shift);
}

} // namespace

cudaError_t launch_indexed_k28_sort(void* scratch, size_t& bytes, uint32_t* keys, uint64_t* rows,
                                    uint32_t* host_keys, uint32_t count, bool& sorted, cudaStream_t stream,
                                    std::span<uint64_t> alternate)
{
    sorted = false;
    if (count < 2) {
        bytes = 0;
        return cudaSuccess;
    }
    // Limit arithmetic to the supported match capacity, including its
    // overflow allowance. The histogram is also the in-place scan output.
    if (count > (1u << 29)) return cudaErrorInvalidValue;
    auto const tiles = (count + radix_rows - 1) / radix_rows;
    auto const n = tiles * radix_bins;
    uint32_t* offsets = nullptr;
    size_t scan_bytes = 0, sort_bytes = 0;
    auto err = cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, offsets, offsets, n, stream);
    if (err != cudaSuccess) return err;
    cub::DoubleBuffer<uint64_t> probe(nullptr, nullptr);
    err = radix_sort_keys(nullptr, sort_bytes, probe, count / 2, 0, radix_shift, stream);
    if (err != cudaSuccess) return err;
    auto const temp_bytes = (std::max(scan_bytes, sort_bytes) + 255) & ~size_t{255};
    auto const required = temp_bytes + n * sizeof(uint32_t);
    if (!scratch) {
        bytes = required;
        return cudaSuccess;
    }
    if (bytes < required || !keys || !rows) return cudaErrorInvalidValue;
    offsets = reinterpret_cast<uint32_t*>(static_cast<unsigned char*>(scratch) + temp_bytes);
    high_histogram<<<tiles, radix_threads, 0, stream>>>(keys, count, offsets);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    err = cub::DeviceScan::ExclusiveSum(scratch, scan_bytes, offsets, offsets, n, stream);
    if (err != cudaSuccess) return err;
    std::array<uint32_t, radix_bins + 1> starts{};
    err = cudaMemcpy2DAsync(starts.data(), sizeof(uint32_t), offsets, tiles * sizeof(uint32_t),
                            sizeof(uint32_t), radix_bins, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    if ((err = cudaStreamSynchronize(stream)) != cudaSuccess) return err;
    starts.back() = count;
    // Check before consuming any input. The sort size query above
    // accounts for at most half the table even with a larger alternate.
    if (alternate.empty()) alternate = {reinterpret_cast<uint64_t*>(keys), count / 2};
    auto const limit = std::min<size_t>(count / 2, alternate.size());
    for (unsigned i = 0; i < radix_bins; ++i)
        if (starts[i + 1] - starts[i] > limit) return cudaSuccess;

    high_scatter<<<tiles, radix_threads, 0, stream>>>(keys, count, offsets, rows);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    for (unsigned i = 0; i < radix_bins; ++i) {
        auto const len = starts[i + 1] - starts[i];
        if (len < 2) continue;
        auto* dest = rows + starts[i];
        cub::DoubleBuffer<uint64_t> bucket(dest, alternate.data());
        size_t available = temp_bytes;
        err = radix_sort_keys(scratch, available, bucket, len, 0, radix_shift, stream);
        if (err != cudaSuccess) return err;
        if (bucket.Current() != dest) {
            err = cudaMemcpyAsync(dest, bucket.Current(), len * sizeof(uint64_t), cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess) return err;
        }
    }
    if (host_keys) {
        auto const blocks = (count + radix_threads - 1) / radix_threads;
        project_rows<<<blocks, radix_threads, 0, stream>>>(rows, keys, count, 0);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
        err = cudaMemcpyAsync(host_keys, keys, count * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return err;
        project_rows<<<blocks, radix_threads, 0, stream>>>(rows, keys, count, 32);
        if ((err = cudaGetLastError()) != cudaSuccess) return err;
    }
    sorted = true;
    return cudaSuccess;
}

} // namespace pos2gpu
