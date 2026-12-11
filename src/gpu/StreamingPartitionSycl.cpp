// Partition match keys and their value columns into buckets in mapped host memory.
#include "gpu/StreamingPartition.cuh"
#include "gpu/SyclBackend.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

namespace pos2gpu {

namespace {

constexpr size_t kThreads = 256;

inline size_t global_for(uint64_t count)
{
    size_t const groups = static_cast<size_t>((count + kThreads - 1) / kThreads);
    return groups * kThreads;
}

inline uint32_t bucket_of(uint32_t key, int top_bit_offset, int num_top_bits)
{
    uint32_t const mask = (uint32_t{1} << num_top_bits) - 1u;
    return (key >> top_bit_offset) & mask;
}

constexpr unsigned kBlockRows = kThreads * 32;
constexpr unsigned kBlockBucketBits = 8;
static_assert(kThreads == (1u << kBlockBucketBits) && kBlockRows <= UINT16_MAX);

using LocalCounter = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
    sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
using GlobalCounter = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
    sycl::memory_scope::device, sycl::access::address_space::global_space>;

struct PartitionTile {
    uint32_t const* keys;
    uint64_t const* vals;
    uint32_t const* vals2;
    uint32_t* part_keys;
    uint64_t* part_vals;
    uint32_t* part_vals2;

    void write(uint64_t row, uint32_t key, uint32_t position) const
    {
        part_keys[position] = key;
        part_vals[position] = vals[row];
        if (part_vals2) part_vals2[position] = vals2[row];
    }
};

bool can_group_writes(sycl::device const& device, int bits)
{
    constexpr size_t local_bytes = kBlockRows * sizeof(uint16_t) + 2 * kThreads * sizeof(uint32_t);
    return bits <= int(kBlockBucketBits) && device.is_gpu() &&
           device.get_info<sycl::info::device::local_mem_size>() >= local_bytes;
}

sycl::event scatter_partition(sycl::queue& q, PartitionTile tile, uint64_t rows,
                             int shift, int bits, uint32_t* cursors, bool group_writes)
{
    if (!group_writes) {
        return q.parallel_for(sycl::nd_range<1>{global_for(rows), kThreads}, [=](sycl::nd_item<1> it) {
            uint64_t const row = it.get_global_linear_id();
            if (row >= rows) return;
            auto const key = tile.keys[row];
            tile.write(row, key, GlobalCounter(cursors[bucket_of(key, shift, bits)]).fetch_add(1));
        });
    }

    size_t const blocks = (rows + kBlockRows - 1) / kBlockRows;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> next{sycl::range<1>{kThreads}, h};
        sycl::local_accessor<uint32_t, 1> base{sycl::range<1>{kThreads}, h};
        sycl::local_accessor<uint16_t, 1> order{sycl::range<1>{kBlockRows}, h};
        h.parallel_for(sycl::nd_range<1>{blocks * kThreads, kThreads}, [=](sycl::nd_item<1> it) {
            unsigned const lane = it.get_local_linear_id();
            uint64_t const first = it.get_group_linear_id() * uint64_t{kBlockRows};
            auto const count = static_cast<unsigned>(std::min(rows - first, uint64_t{kBlockRows}));
            unsigned const buckets = 1u << bits;
            next[lane] = 0;
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned row = lane; row < count; row += kThreads)
                LocalCounter(next[bucket_of(tile.keys[first + row], shift, bits)]).fetch_add(1);
            it.barrier(sycl::access::fence_space::local_space);

            // Reserve one contiguous host span per populated bucket. A single
            // lane scans the small histogram without a backend group collective.
            uint32_t const population = next[lane];
            if (population) base[lane] = GlobalCounter(cursors[lane]).fetch_add(population);
            it.barrier(sycl::access::fence_space::local_space);
            if (lane == 0) {
                uint32_t start = 0;
                for (unsigned bucket = 0; bucket < buckets; ++bucket) {
                    auto const n = next[bucket];
                    next[bucket] = start;
                    if (n) base[bucket] -= start;
                    start += n;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned row = lane; row < count; row += kThreads) {
                auto const bucket = bucket_of(tile.keys[first + row], shift, bits);
                order[LocalCounter(next[bucket]).fetch_add(1)] = static_cast<uint16_t>(row);
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned pos = lane; pos < count; pos += kThreads) {
                uint64_t const row = first + order[pos];
                uint32_t const key = tile.keys[row];
                tile.write(row, key, base[bucket_of(key, shift, bits)] + pos);
            }
        });
    });
}

// Default tile size: ~16 MiB of u64 values per tile = 2M entries.
// Gives ~125 tiles at k=28 cap (~250M entries). Each H2D is well
// above PCIe latency-amortized threshold (~10 KB) so we're
// bandwidth-bound on the H2D, not latency-bound on dispatch.
constexpr uint64_t kDefaultTileEntries = uint64_t{1} << 21;  // 2M

inline uint64_t pick_tile_n(uint64_t count, uint64_t tile_count, sycl::queue& q)
{
    uint64_t const default_tiles = count ? 1 + (count - 1) / kDefaultTileEntries : 1;
    auto tiles = tile_count ? tile_count : default_tiles;
    auto const device = q.get_device();
    if (count && device.get_backend() == sycl::backend::level_zero &&
        !device.get_info<sycl::info::device::host_unified_memory>()) {
        // Each scatter writes randomly across multiple GiB of pinned system
        // memory. The B580 reset on a four-million-row spill tile. Bound the
        // actual work in one submission independently of the disk window.
        constexpr uint64_t max_scatter_rows = uint64_t{1} << 18;
        tiles = std::max(tiles, 1 + (count - 1) / max_scatter_rows);
    }
    return tiles;
}

inline size_t align8(size_t b) { return (b + 7u) & ~size_t{7u}; }

} // namespace

void launch_streaming_partition_u32_u64(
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
    sycl::queue& q,
    SpillTileReader const* spill_reader)
{
    if (num_top_bits < 1 || num_top_bits > 16) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64: num_top_bits out of range");
    }
    if (top_bit_offset < 0 || top_bit_offset + num_top_bits > 32) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64: top_bit_offset + num_top_bits out of range");
    }
    // The histogram, cursors and h_bucket_starts are u32 — an entry
    // count at or above 2^32 would wrap the prefix sums. Reject it
    // explicitly (clearer than the downstream "histogram total
    // mismatch" it would otherwise trip).
    if (count > uint64_t{0xFFFFFFFFu}) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64: count exceeds 2^32-1 "
            "(u32 bucket offsets) — use a smaller k on this tier");
    }

    size_t const num_buckets   = size_t{1} << num_top_bits;
    uint64_t const tiles       = pick_tile_n(count, tile_count, q);
    uint64_t const tile_size   = (count + tiles - 1) / tiles;

    // Layout of d_scratch:
    //   [0, hist_bytes)         — d_hist / d_cursors (u32)
    //                             We use one buffer that doubles as
    //                             histogram (pass 1) then cursors (pass 2).
    //   [.. + vals_tile_bytes)  — d_vals_tile (u64) for the per-tile H2D
    size_t const hist_bytes        = num_buckets * sizeof(uint32_t);
    size_t const hist_aligned      = align8(hist_bytes);
    size_t const vals_tile_bytes   = tile_size * sizeof(uint64_t);
    size_t const total_bytes       = hist_aligned + vals_tile_bytes;

    if (d_scratch == nullptr) {
        scratch_bytes = total_bytes;
        return;
    }
    if (scratch_bytes < total_bytes) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64: scratch_bytes too small");
    }

    auto* base = static_cast<unsigned char*>(d_scratch);
    auto* d_hist_cursors = reinterpret_cast<uint32_t*>(base);
    auto* d_vals_tile    = reinterpret_cast<uint64_t*>(base + hist_aligned);

    // Degenerate count: zero the bucket starts and return.
    q.memset(h_bucket_starts, 0, (num_buckets + 1) * sizeof(uint32_t)).wait();
    if (count == 0) return;

    // ---- Pass 1: histogram over d_keys_in.
    q.memset(d_hist_cursors, 0, hist_bytes).wait();
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t const i = it.get_global_id(0);
            if (i >= count) return;
            uint32_t const b = bucket_of(d_keys_in[i], top_bit_offset, num_top_bits);
            sycl::atomic_ref<uint32_t,
                sycl::memory_order::relaxed,
                sycl::memory_scope::device,
                sycl::access::address_space::global_space>
                slot(d_hist_cursors[b]);
            slot.fetch_add(1u);
        }).wait();

    // ---- Pass 2 setup: D2H counts, scan, write back as cursors.
    std::vector<uint32_t> h_hist(num_buckets);
    q.memcpy(h_hist.data(), d_hist_cursors, num_buckets * sizeof(uint32_t)).wait();
    uint32_t cum = 0;
    for (size_t b = 0; b < num_buckets; ++b) {
        h_bucket_starts[b] = cum;
        cum += h_hist[b];
    }
    h_bucket_starts[num_buckets] = cum;
    if (static_cast<uint64_t>(cum) != count) {
        throw std::runtime_error(
            "launch_streaming_partition_u32_u64: histogram total mismatch");
    }
    // Cursors start at bucket starts; atomic-fetch-add yields the
    // next write slot for that bucket.
    q.memcpy(d_hist_cursors, h_bucket_starts, num_buckets * sizeof(uint32_t)).wait();

    // ---- Pass 3: per-tile partition with zero-copy writes to host.
    // d_keys_in stays full-cap on device throughout; we slice into
    // it with d_keys_in + tile_off. d_vals_tile is the only sizeable
    // working buffer.
    //
    // Per-iteration steps must serialize (the partition kernel
    // depends on the H2D having landed before it reads d_vals_tile).
    // We don't pipeline tile N's H2D with tile N-1's kernel here —
    // that's a Phase 1.3c optimization to attempt if measured
    // throughput on real target hardware demands it. First cut:
    // straight serial.
    // P1.5 spill: prime tile 0's disk pread before the loop so the
    // first wait() below has something in flight. Every subsequent tile
    // is prefetched during the prior tile's kernel (double-buffered).
    // (the synchronous fixture processes each tile in sequence
    // below — measurement only.)
    if (spill_reader && spill_reader->overlap && tiles > 0) {
        uint64_t const n0 = std::min(tile_size, count);
        if (n0 > spill_reader->win_entries) {
            throw std::runtime_error(
                "launch_streaming_partition_u32_u64: spill tile exceeds staging window");
        }
        spill_reader->submit(spill_reader->ctx, 0, 0, n0 * sizeof(uint64_t));
    }
    bool const group_writes = can_group_writes(q.get_device(), num_top_bits);
    for (uint64_t t = 0; t < tiles; ++t) {
        uint64_t const tile_off = t * tile_size;
        if (tile_off >= count) break;
        uint64_t const tile_n   = std::min(tile_size, count - tile_off);

        if (spill_reader && spill_reader->overlap) {
            // Double-buffered disk read: tile t was prefetched into
            // window (t&1). Kick off tile t+1's pread into the OTHER
            // window first, then consume this tile — so tile t+1's disk
            // read overlaps this tile's H2D + partition kernel. FIFO on
            // the one worker keeps the two windows race-free.
            int const slot = static_cast<int>(t & 1u);
            uint64_t const next_off = tile_off + tile_size;
            if (next_off < count) {
                uint64_t const next_n = std::min(tile_size, count - next_off);
                if (next_n > spill_reader->win_entries) {
                    throw std::runtime_error(
                        "launch_streaming_partition_u32_u64: spill tile exceeds staging window");
                }
                spill_reader->submit(spill_reader->ctx, slot ^ 1,
                                     next_off * sizeof(uint64_t),
                                     next_n * sizeof(uint64_t));
            }
            spill_reader->wait(spill_reader->ctx, slot);        // tile t's pread landed
            q.memcpy(d_vals_tile, spill_reader->win[slot],
                     tile_n * sizeof(uint64_t)).wait();          // H2D from window
        } else if (spill_reader) {
            // Synchronous per-tile disk read (overlap disabled,
            // measurement only): pread tile t, then H2D, no prefetch.
            if (tile_n > spill_reader->win_entries) {
                throw std::runtime_error(
                    "launch_streaming_partition_u32_u64: spill tile exceeds staging window");
            }
            spill_reader->submit(spill_reader->ctx, 0,
                                 tile_off * sizeof(uint64_t),
                                 tile_n * sizeof(uint64_t));
            spill_reader->wait(spill_reader->ctx, 0);
            q.memcpy(d_vals_tile, spill_reader->win[0],
                     tile_n * sizeof(uint64_t)).wait();
        } else {
            q.memcpy(d_vals_tile, h_vals_in + tile_off,
                     tile_n * sizeof(uint64_t)).wait();
        }

        auto scatter = scatter_partition(q, {d_keys_in + tile_off, d_vals_tile, nullptr,
            h_part_keys, h_part_vals, nullptr}, tile_n, top_bit_offset, num_top_bits,
            d_hist_cursors, group_writes);
        sycl_backend::finish_copy(q, scatter);
        check_gpu_output("T1 metadata partition scatter");
    }

    scratch_bytes = total_bytes;
}

// Triple-val variant. See StreamingPartition.cuh for the why.
// Layout-wise this is u32_u64 with an extra (d_vals2_tile, vals2)
// pair carried alongside. Both per-tile H2Ds happen back-to-back
// (single wait at end), and the partition kernel writes both
// outputs at the same atomic-claim slot.
void launch_streaming_partition_u32_u64_u32(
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
    sycl::queue& q,
    SpillTileReader const* vals_reader,
    SpillTileReader const* vals2_reader)
{
    if (num_top_bits < 1 || num_top_bits > 16) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64_u32: num_top_bits out of range");
    }
    if (top_bit_offset < 0 || top_bit_offset + num_top_bits > 32) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64_u32: top_bit_offset + num_top_bits out of range");
    }
    // u32 bucket-offset guard — see launch_streaming_partition_u32_u64.
    if (count > uint64_t{0xFFFFFFFFu}) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64_u32: count exceeds 2^32-1 "
            "(u32 bucket offsets) — use a smaller k on this tier");
    }

    size_t const num_buckets   = size_t{1} << num_top_bits;
    uint64_t const tiles       = pick_tile_n(count, tile_count, q);
    uint64_t const tile_size   = (count + tiles - 1) / tiles;

    // Layout of d_scratch:
    //   d_hist_cursors        (num_buckets × u32)
    //   d_vals_tile           (tile_size × u64)
    //   d_vals2_tile          (tile_size × u32)
    size_t const hist_bytes        = num_buckets * sizeof(uint32_t);
    size_t const hist_aligned      = align8(hist_bytes);
    size_t const vals_tile_bytes   = tile_size * sizeof(uint64_t);
    size_t const vals2_tile_bytes  = tile_size * sizeof(uint32_t);
    size_t const vals2_aligned     = align8(vals2_tile_bytes);
    size_t const total_bytes       = hist_aligned + vals_tile_bytes + vals2_aligned;

    if (d_scratch == nullptr) {
        scratch_bytes = total_bytes;
        return;
    }
    if (scratch_bytes < total_bytes) {
        throw std::invalid_argument(
            "launch_streaming_partition_u32_u64_u32: scratch_bytes too small");
    }

    auto* base = static_cast<unsigned char*>(d_scratch);
    auto* d_hist_cursors = reinterpret_cast<uint32_t*>(base);
    auto* d_vals_tile    = reinterpret_cast<uint64_t*>(base + hist_aligned);
    auto* d_vals2_tile   = reinterpret_cast<uint32_t*>(base + hist_aligned + vals_tile_bytes);

    q.memset(h_bucket_starts, 0, (num_buckets + 1) * sizeof(uint32_t)).wait();
    if (count == 0) return;

    // Pass 1: histogram (identical to u32_u64).
    q.memset(d_hist_cursors, 0, hist_bytes).wait();
    q.parallel_for(
        sycl::nd_range<1>{ global_for(count), kThreads },
        [=](sycl::nd_item<1> it) {
            uint64_t const i = it.get_global_id(0);
            if (i >= count) return;
            uint32_t const b = bucket_of(d_keys_in[i], top_bit_offset, num_top_bits);
            sycl::atomic_ref<uint32_t,
                sycl::memory_order::relaxed,
                sycl::memory_scope::device,
                sycl::access::address_space::global_space>
                slot(d_hist_cursors[b]);
            slot.fetch_add(1u);
        }).wait();

    std::vector<uint32_t> h_hist(num_buckets);
    q.memcpy(h_hist.data(), d_hist_cursors, num_buckets * sizeof(uint32_t)).wait();
    uint32_t cum = 0;
    for (size_t b = 0; b < num_buckets; ++b) {
        h_bucket_starts[b] = cum;
        cum += h_hist[b];
    }
    h_bucket_starts[num_buckets] = cum;
    if (static_cast<uint64_t>(cum) != count) {
        throw std::runtime_error(
            "launch_streaming_partition_u32_u64_u32: histogram total mismatch");
    }
    q.memcpy(d_hist_cursors, h_bucket_starts, num_buckets * sizeof(uint32_t)).wait();

    // Spill: this tile's source bytes live on disk, and a tile needs the u64
    // and the u32 stream resident TOGETHER, so it occupies BOTH staging
    // windows — the u64 stream window 0, the u32 stream window 1. That leaves
    // no window free for a cross-tile prefetch, which is why this path has
    // none. Four windows were built and measured (2026-08-02) and bought
    // nothing: see the kNumWindows comment in GpuPipeline.cpp for the numbers
    // and for why the single I/O worker, not the window count, is the limit.
    // Both preads still go in before either is waited on, so the worker runs
    // them back to back instead of idling between them.
    auto submit_pair = [&](uint64_t tt) {
        if (tt >= tiles) return;
        uint64_t const off = tt * tile_size;
        if (off >= count) return;
        uint64_t const n    = std::min(tile_size, count - off);
        constexpr int  base = 0;
        if (vals_reader) {
            if (n > vals_reader->win_entries) {
                throw std::runtime_error(
                    "launch_streaming_partition_u32_u64_u32: spill tile exceeds "
                    "staging window (u64 stream)");
            }
            vals_reader->submit(vals_reader->ctx, base,
                                off * sizeof(uint64_t),
                                n   * sizeof(uint64_t));
        }
        if (vals2_reader) {
            // win_entries is quoted in u64 units; the u32 stream fits twice
            // as many entries in the same window.
            if (n > vals2_reader->win_entries * 2) {
                throw std::runtime_error(
                    "launch_streaming_partition_u32_u64_u32: spill tile exceeds "
                    "staging window (u32 stream)");
            }
            vals2_reader->submit(vals2_reader->ctx, base + 1,
                                 off * sizeof(uint32_t),
                                 n   * sizeof(uint32_t));
        }
    };

    // Pass 2: per-tile partition with two parallel val streams.
    bool const group_writes = can_group_writes(q.get_device(), num_top_bits);
    for (uint64_t t = 0; t < tiles; ++t) {
        uint64_t const tile_off = t * tile_size;
        if (tile_off >= count) break;
        uint64_t const tile_n   = std::min(tile_size, count - tile_off);
        constexpr int  base     = 0;

        submit_pair(t);

        // The queue is out-of-order: both H2D copies must complete
        // before the partition kernel reads the tiles, so wait on each
        // event (waiting only on the second would let the kernel race
        // the first copy).
        sycl::event e_vals, e_vals2;
        if (vals_reader) {
            vals_reader->wait(vals_reader->ctx, base);
            e_vals = q.memcpy(d_vals_tile, vals_reader->win[base],
                              tile_n * sizeof(uint64_t));
        } else {
            e_vals = q.memcpy(d_vals_tile, h_vals_in + tile_off,
                              tile_n * sizeof(uint64_t));
        }
        if (vals2_reader) {
            vals2_reader->wait(vals2_reader->ctx, base + 1);
            e_vals2 = q.memcpy(
                d_vals2_tile,
                reinterpret_cast<uint32_t const*>(vals2_reader->win[base + 1]),
                tile_n * sizeof(uint32_t));
        } else {
            e_vals2 = q.memcpy(d_vals2_tile, h_vals2_in + tile_off,
                               tile_n * sizeof(uint32_t));
        }
        e_vals.wait();
        e_vals2.wait();

        auto scatter = scatter_partition(q, {d_keys_in + tile_off, d_vals_tile, d_vals2_tile,
            h_part_keys, h_part_vals, h_part_vals2}, tile_n, top_bit_offset, num_top_bits,
            d_hist_cursors, group_writes);
        sycl_backend::finish_copy(q, scatter);
        check_gpu_output("T2 metadata and xbits partition scatter");
    }

    scratch_bytes = total_bytes;
}

} // namespace pos2gpu
