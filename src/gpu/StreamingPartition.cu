// Partition match_info and its value columns into host buckets for Tiny's T1 and T2 sorts.
#include "gpu/StreamingPartition.cuh"

#include <algorithm>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

namespace pos2gpu {

namespace {

constexpr int kThreads = 256;
// Tiny partitions on at most eight bits. A full block then averages a warp
// of adjacent rows per bucket, even at the widest production setting.
constexpr int kBlockBucketBits = 8;
constexpr int kBlockRows = kThreads * 32;
static_assert((1u << kBlockBucketBits) == kThreads && kBlockRows <= UINT16_MAX);

// Default tile size: ~16 MiB of u64 values per tile = 2M entries.
// Gives ~125 tiles at k=28 cap (~250M entries). Each H2D is well
// above PCIe latency-amortized threshold (~10 KB) so we're
// bandwidth-bound on the H2D, not latency-bound on dispatch.
constexpr uint64_t kDefaultTileEntries = uint64_t{1} << 21;  // 2M

inline uint64_t pick_tile_n(uint64_t count, uint64_t tile_count)
{
    if (tile_count == 0) {
        if (count <= kDefaultTileEntries) return 1;
        return (count + kDefaultTileEntries - 1) / kDefaultTileEntries;
    }
    return tile_count;
}

inline size_t align8(size_t b) { return (b + 7u) & ~size_t{7u}; }

__device__ inline uint32_t bucket_of(uint32_t key, int top_bit_offset, int num_top_bits)
{
    uint32_t const mask = (uint32_t{1} << num_top_bits) - 1u;
    return (key >> top_bit_offset) & mask;
}

uint64_t partition_blocks(uint64_t count, int num_top_bits)
{
    uint32_t const rows = num_top_bits <= kBlockBucketBits ? kBlockRows : kThreads;
    return (count + rows - 1) / rows;
}

// The calling block owns at most kBlockRows consecutive input rows. Each
// thread returns the population of its bucket, including zero for unused bins.
__device__ uint32_t count_block_buckets(uint32_t const* keys, int rows, int shift, int bits,
                                        uint32_t* counts)
{
    counts[threadIdx.x] = 0;
    __syncthreads();
    for (int row = threadIdx.x; row < rows; row += kThreads)
        atomicAdd(&counts[bucket_of(keys[row], shift, bits)], 1u);
    __syncthreads();
    return counts[threadIdx.x];
}

__global__ void histogram_kernel(uint32_t const* keys, uint64_t count, int shift, int bits,
                                 uint32_t* histogram)
{
    if (bits > kBlockBucketBits) {
        uint64_t const row = uint64_t(blockIdx.x) * kThreads + threadIdx.x;
        if (row < count) atomicAdd(&histogram[bucket_of(keys[row], shift, bits)], 1u);
        return;
    }
    __shared__ uint32_t counts[kThreads];
    uint64_t const first = uint64_t(blockIdx.x) * kBlockRows;
    int const rows = static_cast<int>(min(count - first, uint64_t{kBlockRows}));
    auto const n = count_block_buckets(keys + first, rows, shift, bits, counts);
    if (n) atomicAdd(&histogram[threadIdx.x], n);
}

struct PartitionTile {
    uint32_t const* keys;
    uint64_t const* vals;
    uint32_t const* vals2;
    uint32_t* part_keys;
    uint64_t* part_vals;
    uint32_t* part_vals2;
    uint64_t input_offset;

    __device__ void write(uint64_t row, uint32_t key, uint32_t pos) const
    {
        part_keys[pos] = key;
        part_vals[pos] = vals[row];
        if (part_vals2) part_vals2[pos] = vals2 ? vals2[row] : static_cast<uint32_t>(input_offset + row);
    }
};

// The public primitive also accepts wider bucket fields than Tiny uses.
__global__ void partition_wide(PartitionTile tile, uint64_t count, int shift, int bits,
                               uint32_t* cursors)
{
    uint64_t const row = uint64_t(blockIdx.x) * kThreads + threadIdx.x;
    if (row >= count) return;
    uint32_t const key = tile.keys[row];
    tile.write(row, key, atomicAdd(&cursors[bucket_of(key, shift, bits)], 1u));
}

__global__ void partition_bucket_runs(PartitionTile tile, uint64_t count, int shift, int bits,
                                      uint32_t* cursors)
{
    using Scan = cub::BlockScan<uint32_t, kThreads>;
    __shared__ Scan::TempStorage scan;
    __shared__ uint32_t next[kThreads];
    __shared__ uint32_t output_base[kThreads];
    __shared__ uint16_t row_order[kBlockRows];

    uint64_t const first = uint64_t(blockIdx.x) * kBlockRows;
    int const rows = static_cast<int>(min(count - first, uint64_t{kBlockRows}));
    auto const n = count_block_buckets(tile.keys + first, rows, shift, bits, next);
    uint32_t local_start;
    Scan(scan).ExclusiveSum(n, local_start);
    if (n) {
        // One global reservation per populated bucket in this block. Its
        // cursor starts after all lower buckets in the complete input.
        output_base[threadIdx.x] = atomicAdd(&cursors[threadIdx.x], n) - local_start;
        next[threadIdx.x] = local_start;
    }
    __syncthreads();

    for (int row = threadIdx.x; row < rows; row += kThreads) {
        uint32_t const bucket = bucket_of(tile.keys[first + row], shift, bits);
        row_order[atomicAdd(&next[bucket], 1u)] = static_cast<uint16_t>(row);
    }
    __syncthreads();

    // Consecutive lanes write the same bucket's contiguous mapped-host
    // span. The original row selects every value column, including ties.
    for (int pos = threadIdx.x; pos < rows; pos += kThreads) {
        uint64_t const row = first + row_order[pos];
        uint32_t const key = tile.keys[row];
        tile.write(row, key, output_base[bucket_of(key, shift, bits)] + pos);
    }
}

cudaError_t partition_tile(PartitionTile tile, uint64_t count, int shift, int bits,
                           uint32_t* cursors, cudaStream_t stream)
{
    uint64_t const blocks = partition_blocks(count, bits);
    if (blocks > UINT_MAX) return cudaErrorInvalidValue;
    if (bits <= kBlockBucketBits)
        partition_bucket_runs<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(tile, count, shift, bits, cursors);
    else
        partition_wide<<<static_cast<unsigned>(blocks), kThreads, 0, stream>>>(tile, count, shift, bits, cursors);
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_streaming_partition_u32_u64(
    void* d_scratch,
    size_t& scratch_bytes,
    uint32_t const* d_keys_in,
    uint64_t const* h_vals_in,
    uint32_t* h_part_keys,
    uint64_t* h_part_vals,
    uint32_t* h_bucket_starts,
    uint64_t count,
    int top_bit_offset,
    int num_top_bits,
    uint64_t tile_count,
    cudaStream_t stream)
{
    if (num_top_bits < 1 || num_top_bits > 16) return cudaErrorInvalidValue;
    if (top_bit_offset < 0 || top_bit_offset + num_top_bits > 32) return cudaErrorInvalidValue;

    size_t const num_buckets = size_t{1} << num_top_bits;
    uint64_t const tiles     = pick_tile_n(count, tile_count);
    uint64_t const tile_size = (count + tiles - 1) / tiles;

    // d_scratch layout:
    //   [0, hist_aligned)        — d_hist / d_cursors (u32, num_buckets)
    //   [.. + vals_tile_bytes)   — d_vals_tile (u64, tile_size)
    size_t const hist_bytes      = num_buckets * sizeof(uint32_t);
    size_t const hist_aligned    = align8(hist_bytes);
    size_t const vals_tile_bytes = tile_size * sizeof(uint64_t);
    size_t const total_bytes     = hist_aligned + vals_tile_bytes;

    if (d_scratch == nullptr) {
        scratch_bytes = total_bytes;
        return cudaSuccess;
    }
    if (scratch_bytes < total_bytes) return cudaErrorInvalidValue;

    auto* base           = static_cast<unsigned char*>(d_scratch);
    auto* d_hist_cursors = reinterpret_cast<uint32_t*>(base);
    auto* d_vals_tile    = reinterpret_cast<uint64_t*>(base + hist_aligned);

    // Degenerate count: zero bucket starts via host (h_bucket_starts is
    // host-pinned but reachable from host as a normal pointer).
    for (size_t i = 0; i <= num_buckets; ++i) h_bucket_starts[i] = 0;
    if (count == 0) {
        scratch_bytes = total_bytes;
        return cudaSuccess;
    }

    cudaError_t err;

    // Pass 1: histogram.
    err = cudaMemsetAsync(d_hist_cursors, 0, hist_bytes, stream);
    if (err != cudaSuccess) return err;
    {
        uint64_t const blocks = partition_blocks(count, num_top_bits);
        if (blocks > UINT_MAX) return cudaErrorInvalidValue;
        histogram_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, stream>>>(
            d_keys_in, count, top_bit_offset, num_top_bits, d_hist_cursors);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    // D2H histogram → host scan → H2D cursors.
    std::vector<uint32_t> h_hist(num_buckets);
    err = cudaMemcpyAsync(h_hist.data(), d_hist_cursors,
                          num_buckets * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    uint32_t cum = 0;
    for (size_t b = 0; b < num_buckets; ++b) {
        h_bucket_starts[b] = cum;
        cum += h_hist[b];
    }
    h_bucket_starts[num_buckets] = cum;
    if (static_cast<uint64_t>(cum) != count) return cudaErrorUnknown;

    err = cudaMemcpyAsync(d_hist_cursors, h_bucket_starts,
                          num_buckets * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    // Pass 2: per-tile partition with UVA-mapped writes to host pinned.
    for (uint64_t t = 0; t < tiles; ++t) {
        uint64_t const tile_off = t * tile_size;
        if (tile_off >= count) break;
        uint64_t const tile_n = std::min(tile_size, count - tile_off);

        err = cudaMemcpyAsync(d_vals_tile, h_vals_in + tile_off,
                              tile_n * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;

        err = partition_tile({d_keys_in + tile_off, d_vals_tile, nullptr,
                              h_part_keys, h_part_vals, nullptr, tile_off},
                             tile_n, top_bit_offset, num_top_bits, d_hist_cursors, stream);
        if (err != cudaSuccess) return err;
    }

    // The stream orders tile reuse. The caller can read every host bucket on return.
    scratch_bytes = total_bytes;
    return cudaStreamSynchronize(stream);
}

cudaError_t launch_streaming_partition_u32_u64_u32(
    void* d_scratch,
    size_t& scratch_bytes,
    uint32_t const* d_keys_in,
    uint64_t const* h_vals_in,
    uint32_t const* h_vals2_in,
    uint32_t* h_part_keys,
    uint64_t* h_part_vals,
    uint32_t* h_part_vals2,
    uint32_t* h_bucket_starts,
    uint64_t count,
    int top_bit_offset,
    int num_top_bits,
    uint64_t tile_count,
    cudaStream_t stream)
{
    if (num_top_bits < 1 || num_top_bits > 16) return cudaErrorInvalidValue;
    if (top_bit_offset < 0 || top_bit_offset + num_top_bits > 32) return cudaErrorInvalidValue;

    size_t const num_buckets = size_t{1} << num_top_bits;
    uint64_t const tiles     = pick_tile_n(count, tile_count);
    uint64_t const tile_size = (count + tiles - 1) / tiles;

    // d_scratch layout:
    //   d_hist_cursors        (num_buckets × u32)
    //   d_vals_tile           (tile_size × u64)
    //   d_vals2_tile          (tile_size × u32; unused for generated row indices)
    size_t const hist_bytes       = num_buckets * sizeof(uint32_t);
    size_t const hist_aligned     = align8(hist_bytes);
    size_t const vals_tile_bytes  = tile_size * sizeof(uint64_t);
    size_t const vals2_tile_bytes = tile_size * sizeof(uint32_t);
    size_t const vals2_aligned    = align8(vals2_tile_bytes);
    size_t const total_bytes      = hist_aligned + vals_tile_bytes + vals2_aligned;

    if (d_scratch == nullptr) {
        scratch_bytes = total_bytes;
        return cudaSuccess;
    }
    if (scratch_bytes < total_bytes) return cudaErrorInvalidValue;

    auto* base           = static_cast<unsigned char*>(d_scratch);
    auto* d_hist_cursors = reinterpret_cast<uint32_t*>(base);
    auto* d_vals_tile    = reinterpret_cast<uint64_t*>(base + hist_aligned);
    auto* d_vals2_tile   = reinterpret_cast<uint32_t*>(base + hist_aligned + vals_tile_bytes);

    for (size_t i = 0; i <= num_buckets; ++i) h_bucket_starts[i] = 0;
    if (count == 0) {
        scratch_bytes = total_bytes;
        return cudaSuccess;
    }

    cudaError_t err;

    // Pass 1: histogram (identical to u32_u64).
    err = cudaMemsetAsync(d_hist_cursors, 0, hist_bytes, stream);
    if (err != cudaSuccess) return err;
    {
        uint64_t const blocks = partition_blocks(count, num_top_bits);
        if (blocks > UINT_MAX) return cudaErrorInvalidValue;
        histogram_kernel<<<dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, stream>>>(
            d_keys_in, count, top_bit_offset, num_top_bits, d_hist_cursors);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    std::vector<uint32_t> h_hist(num_buckets);
    err = cudaMemcpyAsync(h_hist.data(), d_hist_cursors,
                          num_buckets * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;

    uint32_t cum = 0;
    for (size_t b = 0; b < num_buckets; ++b) {
        h_bucket_starts[b] = cum;
        cum += h_hist[b];
    }
    h_bucket_starts[num_buckets] = cum;
    if (static_cast<uint64_t>(cum) != count) return cudaErrorUnknown;

    err = cudaMemcpyAsync(d_hist_cursors, h_bucket_starts,
                          num_buckets * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;

    // Pass 2: per-tile partition with two parallel val streams.
    for (uint64_t t = 0; t < tiles; ++t) {
        uint64_t const tile_off = t * tile_size;
        if (tile_off >= count) break;
        uint64_t const tile_n = std::min(tile_size, count - tile_off);

        err = cudaMemcpyAsync(d_vals_tile, h_vals_in + tile_off,
                              tile_n * sizeof(uint64_t),
                              cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) return err;
        if (h_vals2_in) {
            err = cudaMemcpyAsync(d_vals2_tile, h_vals2_in + tile_off,
                                  tile_n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) return err;
        }

        err = partition_tile({d_keys_in + tile_off, d_vals_tile, h_vals2_in ? d_vals2_tile : nullptr,
                              h_part_keys, h_part_vals, h_part_vals2, tile_off},
                             tile_n, top_bit_offset, num_top_bits, d_hist_cursors, stream);
        if (err != cudaSuccess) return err;
    }

    scratch_bytes = total_bytes;
    return cudaStreamSynchronize(stream);
}

} // namespace pos2gpu
