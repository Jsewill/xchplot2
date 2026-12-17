// Stable SYCL radix sort for devices using the portable sort backend.
// SortDispatch.cpp selects CUB on NVIDIA when the build includes it.
//
// Why hand-rolled? oneDPL's sort_by_key segfaults on AdaptiveCpp's CUDA
// backend, and AdaptiveCpp's bitonic_sort is O(N log² N) and unstable
// (we need stability for LSD radix). This implementation runs on every
// AdaptiveCpp backend (CUDA, HIP, Level Zero, OpenCL).
//
// Each pass handles four bits and 1024 rows per tile, or six bits and
// 4096 rows on discrete Level Zero and HIP devices with enough local memory.
//   Phase 1 — parallel per-tile count: each WG reduces its tile into a
//     local histogram, then writes the counts (no global atomics)
//     into a bucket-major device array tile_hist[d * num_tiles + t]. The
//     bucket-major layout is what makes phase 2 a single 1-D scan.
//   Phase 2 — global exclusive scan over the entire tile_hist. Large scans
//     for ranked bands run in blocks with explicit completion between
//     kernels. No workgroup waits for another to be scheduled.
//     The scan output, tile_offsets[d * num_tiles + t], is exactly the
//     starting position in the output where tile t's bucket-d items go,
//     because the bucket-major layout means the scan accumulates each
//     bucket's tiles in order, then rolls over to the next bucket. Stable
//     by construction: tile t < t' always lands earlier within bucket d.
//   Phase 3 — stable scatter within each tile. Discrete Level Zero and HIP GPUs
//     rank digits with one bit per row in each 32-row band. Other devices scan the
//     per-thread counts for each digit.

#include "host/PlotRuntimeOptions.hpp"
#include "gpu/Sort.cuh"
#include "gpu/SyclAllocation.hpp"
#include "gpu/PipelineKernels.cuh"  // launch_init_u32_identity, launch_gather_u64

#include <sycl/sycl.hpp>

// AdaptiveCpp's parallel algorithms library, via its DOCUMENTED entry point.
// This was previously "hipSYCL/algorithms/scan/scan.hpp" plus a direct call to
// hipsycl::algorithms::scanning::scan -- an internal detail one layer below the
// public API. The two are the same code (numeric.hpp's exclusive_scan is a
// one-line forwarder to scanning::scan<false>), so this is not a behaviour
// change; it is so that a reproducer against this path is a reproducer against
// something upstream actually supports and documents.
#include <AdaptiveCpp/algorithms/numeric.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace pos2gpu {

bool supports_direct_match_sort(sycl::device const& device)
{
    auto const backend = device.get_backend();
    return (backend == sycl::backend::level_zero || backend == sycl::backend::hip) &&
           !device.get_info<sycl::info::device::host_unified_memory>();
}

bool supports_indexed_match_sort(sycl::device const& device)
{
    return supports_direct_match_sort(device) ||
        (device.get_backend() == sycl::backend::cuda &&
         !device.get_info<sycl::info::device::host_unified_memory>());
}

namespace {

constexpr int  RADIX_BITS       = 4;
constexpr int  RADIX            = 1 << RADIX_BITS;
constexpr int  WG_SIZE          = 256;
constexpr int  ITEMS_PER_THREAD = 4;
constexpr int  TILE_SIZE        = WG_SIZE * ITEMS_PER_THREAD;  // 1024

template<int Bits, int Threads, int Items, bool Coalesce = false>
struct RadixTile {
    static constexpr int bits = Bits;
    static constexpr int digits = 1 << Bits;
    static constexpr int threads = Threads;
    static constexpr int items = Items;
    static constexpr int rows = Threads * Items;
    static constexpr int masks = digits * (rows / 32);
    static constexpr bool coalesce = Coalesce;
    static constexpr int counters = threads + (coalesce ? 2 * digits : 0);
    static constexpr size_t local_bytes = (masks + counters) * sizeof(uint32_t);
};

using StandardTile = RadixTile<RADIX_BITS, WG_SIZE, ITEMS_PER_THREAD>;
using WideTile = RadixTile<6, 512, 8>;
using CoalescedTile = RadixTile<6, 512, 8, true>;
// Both layouts budget one histogram entry per 64 rows of a full tile.
static_assert(WideTile::digits * StandardTile::rows == StandardTile::digits * WideTile::rows);

using FragmentTile = RadixTile<7, 1024, 7>;
// A fragment tile keeps only offsets in the usual two-column workspace.
static_assert(FragmentTile::rows >= WideTile::rows && FragmentTile::digits <= 2 * WideTile::digits);
// For at least one full tile, even a partial last tile fits its histogram
// and at most one scan sum per digit in the unused 64-bit key buffer.
static_assert(2 * FragmentTile::digits <= FragmentTile::rows);

bool supports_wide_tile(sycl::device const& device)
{
    return device.get_info<sycl::info::device::max_work_group_size>() >= WideTile::threads &&
           device.get_info<sycl::info::device::local_mem_size>() >= WideTile::local_bytes;
}

// On discrete Radeon devices adjacent writes save more time than the
// extra local exchanges cost. Keep the direct scatter on other backends.
bool coalesce_wide_tile(sycl::device const& device)
{
    return device.get_backend() == sycl::backend::hip &&
           device.get_info<sycl::info::device::local_mem_size>() >= CoalescedTile::local_bytes;
}

using local_atomic_u32 = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

// Per-process scratch cache for AdaptiveCpp's scan algorithm. Lives for
// the program's lifetime; allocations are pooled and reused across calls.
acpp::algorithms::util::allocation_cache& scan_alloc_cache()
{
    static acpp::algorithms::util::allocation_cache cache(
        acpp::algorithms::util::allocation_type::device);
    return cache;
}

uint64_t tile_count_for(uint64_t count)
{
    return (count + TILE_SIZE - 1) / TILE_SIZE;
}

// ── Device-wide exclusive scan ──────────────────────────────────────────────

constexpr int SCAN_ITEMS_PER_THREAD = 8;
constexpr int SCAN_TILE = WG_SIZE * SCAN_ITEMS_PER_THREAD;

inline uint64_t scan_block_count(uint64_t n)
{
    return (n + SCAN_TILE - 1) / SCAN_TILE;
}

// Keep the scan collective-free. On the B580 exclusive_scan_over_group
// dropped rows in large grids. All lanes must participate, including tails.
uint32_t wg_exclusive_scan(sycl::nd_item<1> const& it,
                           sycl::local_accessor<uint32_t, 1> scratch,
                           int tid, uint32_t v)
{
    // Combine four adjacent ranges per pass, then let the whole
    // workgroup finish reading the old offsets before reusing them.
    scratch[tid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    for (int d = 1; d < WG_SIZE; d <<= 2) {
        uint32_t add = 0;
        if (tid >= d) add += scratch[tid - d];
        if (tid >= 2 * d) add += scratch[tid - 2 * d];
        if (tid >= 3 * d) add += scratch[tid - 3 * d];
        it.barrier(sycl::access::fence_space::local_space);
        scratch[tid] += add;
        it.barrier(sycl::access::fence_space::local_space);
    }
    return scratch[tid] - v;
}

// One workgroup streams the input in order. Read a whole chunk before
// overwriting it so the same kernel can scan block sums in place.
void single_wg_scan(sycl::queue& q, uint32_t const* in, uint32_t* out, uint64_t n)
{
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> scratch{sycl::range<1>{WG_SIZE}, h};
        h.parallel_for(sycl::nd_range<1>{WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1> it) {
            int const lane = it.get_local_id(0);
            uint32_t running = 0;
            for (uint64_t base = 0; base < n; base += WG_SIZE) {
                uint64_t const i = base + lane;
                auto const prefix = wg_exclusive_scan(it, scratch, lane, i < n ? in[i] : 0u);
                if (i < n) out[i] = running + prefix;
                // Passing a private output pointer across the scan barriers
                // loses lane offsets on AdaptiveCpp's OpenMP backend. Read
                // the inclusive total before any lane reuses the scratch.
                running += scratch[WG_SIZE - 1];
                it.barrier(sycl::access::fence_space::local_space);
            }
        });
    }).wait();
}

void exclusive_scan_u32(sycl::queue& q, uint32_t const* in, uint32_t* out, uint64_t n,
                        uint32_t* block_sums, bool banded)
{
    if (!n) return;
    using Scan = PlotRuntimeOptions::Scan;
    auto const mode = plot_runtime_options().sort_scan;
    if (mode == Scan::AdaptiveCpp) {
        acpp::algorithms::util::allocation_group scratch_alloc(&scan_alloc_cache(), q.get_device());
        std::shared_lock allocation(sycl_backend::allocation_mutex());
        auto scan = acpp::algorithms::exclusive_scan(
            q, scratch_alloc, in, in + n, out, uint32_t{0}, sycl::plus<uint32_t>{});
        allocation.unlock();
        scan.wait();
        return;
    }
    // Control path: a single work-item, provably correct on any backend.
    if (mode == Scan::Serial) {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) {
                uint32_t running = 0;
                for (uint64_t i = 0; i < n; ++i) {
                    uint32_t const v = in[i];
                    out[i] = running;
                    running += v;
                }
            });
        });
        q.wait();
        return;
    }

    auto const blocks = scan_block_count(n);
    if (blocks <= 1 || (!banded && mode != Scan::Parallel)) {
        single_wg_scan(q, in, out, n);
        return;
    }

    // An event chain between these stages was unreliable on Level Zero.
    // Finish each launch before the next reads its output. Each lane scans
    // adjacent entries, so only lane totals need a workgroup prefix sum.
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> scratch{sycl::range<1>{WG_SIZE}, h};
        h.parallel_for(sycl::nd_range<1>{blocks * WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1> it) {
            int const lane = it.get_local_id(0);
            uint64_t const first = it.get_global_id(0) * SCAN_ITEMS_PER_THREAD;
            uint32_t prefix[SCAN_ITEMS_PER_THREAD];
            uint32_t sum = 0;
            for (int i = 0; i < SCAN_ITEMS_PER_THREAD; ++i) {
                prefix[i] = sum;
                if (first + i < n) sum += in[first + i];
            }
            auto const base = wg_exclusive_scan(it, scratch, lane, sum);
            if (lane == WG_SIZE - 1) block_sums[it.get_group(0)] = base + sum;
            for (int i = 0; i < SCAN_ITEMS_PER_THREAD; ++i)
                if (first + i < n) out[first + i] = base + prefix[i];
        });
    }).wait();
    single_wg_scan(q, block_sums, block_sums, blocks);
    q.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> i) {
        out[i[0]] += block_sums[i[0] / SCAN_TILE];
    }).wait();
}

// One bit per input row makes the local rank independent of the order in
// which the lanes run. Each lane scans a short run of 32-row bands for one
// digit. After ranking, the masks become the output offsets for those bands.
template<class Tile, bool Xbits, bool Indexed = false, class Key, class Value>
void scatter_ranked_bands(sycl::queue& q, Key const* keys, Value const* values, uint32_t const* xbits,
                          std::conditional_t<Indexed, uint64_t, Key>* out_keys, Value* out_values,
                          uint32_t* out_xbits, uint32_t const* offsets,
                          uint64_t count, uint64_t tiles, int bit, unsigned digit_mask)
{
    constexpr unsigned bands_per_run = Tile::masks / Tile::threads;
    static_assert(Tile::threads % Tile::digits == 0 && Tile::threads % 32 == 0);
    static_assert(Tile::masks % Tile::threads == 0);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> masks{sycl::range<1>{Tile::masks}, h};
        sycl::local_accessor<uint32_t, 1> counts{sycl::range<1>{Tile::counters}, h};
        h.parallel_for(sycl::nd_range<1>{size_t{tiles} * Tile::threads, Tile::threads}, [=](sycl::nd_item<1> it) {
            unsigned const lane = it.get_local_linear_id();
            uint64_t const tile = it.get_group_linear_id();
            uint64_t const first = tile * Tile::rows;
            Key items[Tile::items];
            Value payload[Tile::items];
            uint32_t bits[Tile::items];
            for (unsigned i = lane; i < Tile::masks; i += Tile::threads) masks[i] = 0;
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned i = 0; i < Tile::items; ++i) {
                unsigned const row = lane + i * Tile::threads;
                if (first + row < count) {
                    items[i] = keys[first + row];
                    if constexpr (!Indexed && std::is_same_v<Key, uint32_t>) payload[i] = values[first + row];
                    if constexpr (Xbits) bits[i] = xbits[first + row];
                    unsigned const digit = (items[i] >> bit) & digit_mask;
                    local_atomic_u32(masks[row / 32 * Tile::digits + digit]).fetch_or(1u << (row % 32));
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            unsigned ranks[Tile::items];
            for (unsigned i = 0; i < Tile::items; ++i) {
                unsigned const row = lane + i * Tile::threads;
                if (first + row < count) {
                    unsigned const d = (items[i] >> bit) & digit_mask;
                    auto const mask = masks[row / 32 * Tile::digits + d];
                    ranks[i] = sycl::popcount(mask & ((1u << (row % 32)) - 1));
                }
            }
            unsigned const digit = lane % Tile::digits;
            unsigned const run = lane / Tile::digits;
            unsigned used = 0;
            for (unsigned i = 0; i < bands_per_run; ++i) {
                auto const slot = (run * bands_per_run + i) * Tile::digits + digit;
                used += sycl::popcount(masks[slot]);
            }
            counts[lane] = used;
            it.barrier(sycl::access::fence_space::local_space);
            // Every lane has saved its ranks. Each mask now has one owner.
            uint32_t start = offsets[digit * tiles + tile];
            if constexpr (Tile::coalesce) {
                // Convert global offsets to positions in this tile. Save
                // the difference so the final stores can recover them.
                if (run == 0) {
                    uint32_t total = 0;
                    for (unsigned j = digit; j < Tile::threads; j += Tile::digits) total += counts[j];
                    counts[Tile::threads + digit] = total;
                }
                it.barrier(sycl::access::fence_space::local_space);
                uint32_t local = 0;
                for (unsigned j = 0; j < digit; ++j) local += counts[Tile::threads + j];
                if (run == 0) counts[Tile::threads + Tile::digits + digit] = start - local;
                start = local;
            }
            for (unsigned i = 0; i < run; ++i) start += counts[i * Tile::digits + digit];
            for (unsigned i = 0; i < bands_per_run; ++i) {
                auto const slot = (run * bands_per_run + i) * Tile::digits + digit;
                auto const n = sycl::popcount(masks[slot]);
                masks[slot] = start;
                start += n;
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned i = 0; i < Tile::items; ++i) {
                unsigned const row = lane + i * Tile::threads;
                if (first + row < count) {
                    unsigned const d = (items[i] >> bit) & digit_mask;
                    uint32_t const position = masks[row / 32 * Tile::digits + d] + ranks[i];
                    if constexpr (Tile::coalesce) {
                        ranks[i] = position;
                    } else if constexpr (Indexed) {
                        out_keys[position] = ((first + row) << 32) | items[i];
                    } else {
                        out_keys[position] = items[i];
                        if constexpr (std::is_same_v<Key, uint32_t>) out_values[position] = payload[i];
                        if constexpr (Xbits) out_xbits[position] = bits[i];
                    }
                }
            }
            if constexpr (Tile::coalesce) {
                // Reuse the retired masks for two words per row. Read
                // them back in local digit order, so neighboring lanes
                // write consecutive output rows within each digit.
                static_assert(Tile::masks >= 2 * Tile::rows);
                constexpr bool metadata = !Indexed && sizeof(Key) == 4 && sizeof(Value) == 8;
                it.barrier(sycl::access::fence_space::local_space);
                for (unsigned i = 0; i < Tile::items; ++i) {
                    unsigned const row = lane + i * Tile::threads;
                    if (first + row >= count) continue;
                    masks[ranks[i]] = uint32_t(items[i]);
                    if constexpr (Indexed) masks[ranks[i] + Tile::rows] = uint32_t(first + row);
                    else if constexpr (sizeof(Key) == 8) masks[ranks[i] + Tile::rows] = uint32_t(items[i] >> 32);
                    else masks[ranks[i] + Tile::rows] = uint32_t(payload[i]);
                }
                it.barrier(sycl::access::fence_space::local_space);
                uint32_t positions[Tile::items], low[Tile::items];
                for (unsigned i = 0; i < Tile::items; ++i) {
                    unsigned const row = lane + i * Tile::threads;
                    if (first + row >= count) continue;
                    uint64_t const pair = masks[row] | (uint64_t(masks[row + Tile::rows]) << 32);
                    unsigned const d = (Key(pair) >> bit) & digit_mask;
                    auto const position = counts[Tile::threads + Tile::digits + d] + row;
                    if constexpr (Indexed || sizeof(Key) == 8) out_keys[position] = pair;
                    else {
                        out_keys[position] = uint32_t(pair);
                        if constexpr (metadata) {
                            positions[i] = position;
                            low[i] = uint32_t(pair >> 32);
                        } else out_values[position] = uint32_t(pair >> 32);
                    }
                }
                // T1 and T2 carry a second metadata word. Exchange it
                // with optional x-bits using the same ranks and storage.
                if constexpr (metadata) {
                    it.barrier(sycl::access::fence_space::local_space);
                    for (unsigned i = 0; i < Tile::items; ++i) {
                        if (first + lane + i * Tile::threads >= count) continue;
                        masks[ranks[i]] = uint32_t(payload[i] >> 32);
                        if constexpr (Xbits) masks[ranks[i] + Tile::rows] = bits[i];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    for (unsigned i = 0; i < Tile::items; ++i) {
                        unsigned const row = lane + i * Tile::threads;
                        if (first + row >= count) continue;
                        out_values[positions[i]] = low[i] | (uint64_t(masks[row]) << 32);
                        if constexpr (Xbits) out_xbits[positions[i]] = masks[row + Tile::rows];
                    }
                }
            }
        });
    }).wait();
}

// Spread updates to a popular digit
// across several counters. Only the combined totals leave local memory.
template<class Tile, int Stripes, class Key>
void count_tile_digits(sycl::queue& q, Key const* keys, uint32_t* tile_hist,
                       uint64_t count, uint64_t tiles, int bit, unsigned digit_mask)
{
    static_assert(Tile::digits * Stripes <= Tile::threads);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> hist{sycl::range<1>{Tile::digits * Stripes}, h};
        h.parallel_for(sycl::nd_range<1>{tiles * Tile::threads, Tile::threads}, [=](sycl::nd_item<1> it) {
            unsigned const lane = it.get_local_id(0);
            uint64_t const tile = it.get_group(0);
            if (lane < Tile::digits * Stripes) hist[lane] = 0;
            it.barrier(sycl::access::fence_space::local_space);

            for (int i = 0; i < Tile::items; ++i) {
                uint64_t const row = tile * Tile::rows + i * Tile::threads + lane;
                if (row < count) {
                    unsigned const digit = (keys[row] >> bit) & digit_mask;
                    local_atomic_u32(hist[digit * Stripes + lane % Stripes]).fetch_add(1u);
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (lane < Tile::digits) {
                uint32_t sum = 0;
                for (int i = 0; i < Stripes; ++i) sum += hist[lane * Stripes + i];
                tile_hist[lane * tiles + tile] = sum;
            }
        });
    }).wait();
}

template<class Tile, class Key>
void radix_offsets(sycl::queue& q, Key const* keys, uint32_t* tile_hist, uint32_t* tile_offsets,
                   uint32_t* block_sums, uint64_t count, uint64_t tiles, int bit, unsigned digit_mask, bool banded)
{
    if (banded) count_tile_digits<Tile, Tile::threads / Tile::digits>(q, keys, tile_hist, count, tiles, bit, digit_mask);
    else count_tile_digits<Tile, 1>(q, keys, tile_hist, count, tiles, bit, digit_mask);
    exclusive_scan_u32(q, tile_hist, tile_offsets, Tile::digits * tiles, block_sums, banded);
}

void scatter_pairs_u32(
    sycl::queue& q,
    uint32_t const* in_keys, uint32_t const* in_vals,
    uint32_t* out_keys,      uint32_t* out_vals,
    uint32_t const* tile_offsets, uint64_t count, int bit, unsigned digit_mask)
{
    uint64_t const num_tiles = tile_count_for(count);
    uint64_t const grid      = num_tiles * WG_SIZE;

    // Phase 3: per-tile stable scatter, cooperative across the WG.
    // Items are laid out in local memory CONTIGUOUSLY-PER-THREAD so that
    // the per-digit prefix scan (one per bucket; 16 iterations) yields
    // ranks in input order, preserving stability. Each iteration:
    //   1. Each thread counts its items that match the current digit.
    //   2. The workgroup scan turns those counts into per-thread
    //      offsets within the bucket.
    //   3. Each thread scatters its matching items to local_bases[d] +
    //      offset, advancing one position per matching item.
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> local_keys  (sycl::range<1>(TILE_SIZE), h);
        sycl::local_accessor<uint32_t, 1> local_vals  (sycl::range<1>(TILE_SIZE), h);
        sycl::local_accessor<uint8_t,  1> local_digits(sycl::range<1>(TILE_SIZE), h);
        sycl::local_accessor<uint32_t, 1> local_bases (sycl::range<1>(RADIX),     h);
        sycl::local_accessor<uint32_t, 1> local_scan  (sycl::range<1>(WG_SIZE),   h);
        h.parallel_for(sycl::nd_range<1>(grid, WG_SIZE),
            [=](sycl::nd_item<1> it) {
                int const tid = static_cast<int>(it.get_local_id(0));
                uint64_t const tile = it.get_group(0);

                uint64_t const base = tile * TILE_SIZE;
                int const items_in_tile = static_cast<int>(
                    sycl::min<uint64_t>(TILE_SIZE, count - base));

                for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                    int const local_pos = tid * ITEMS_PER_THREAD + i;
                    if (local_pos < items_in_tile) {
                        uint32_t const k = in_keys[base + local_pos];
                        local_keys  [local_pos] = k;
                        local_vals  [local_pos] = in_vals[base + local_pos];
                        local_digits[local_pos] = static_cast<uint8_t>((k >> bit) & digit_mask);
                    }
                }

                if (tid < RADIX) {
                    local_bases[tid] = tile_offsets[
                        static_cast<uint64_t>(tid) * num_tiles + tile];
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int d = 0; d < RADIX; ++d) {
                    uint32_t my_count = 0;
                    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                        int const local_pos = tid * ITEMS_PER_THREAD + i;
                        if (local_pos < items_in_tile && local_digits[local_pos] == d) {
                            ++my_count;
                        }
                    }

                    uint32_t const my_offset =
                        wg_exclusive_scan(it, local_scan, tid, my_count);

                    uint32_t pos_in_bucket = my_offset;
                    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                        int const local_pos = tid * ITEMS_PER_THREAD + i;
                        if (local_pos < items_in_tile && local_digits[local_pos] == d) {
                            uint32_t const target = local_bases[d] + pos_in_bucket;
                            out_keys[target] = local_keys[local_pos];
                            out_vals[target] = local_vals[local_pos];
                            ++pos_in_bucket;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
    q.wait();
}

void scatter_keys_u64(
    sycl::queue& q,
    uint64_t const* in_keys,
    uint64_t* out_keys,
    uint32_t const* tile_offsets, uint64_t count, int bit, unsigned digit_mask)
{
    uint64_t const num_tiles = tile_count_for(count);
    uint64_t const grid      = num_tiles * WG_SIZE;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> local_keys  (sycl::range<1>(TILE_SIZE), h);
        sycl::local_accessor<uint8_t,  1> local_digits(sycl::range<1>(TILE_SIZE), h);
        sycl::local_accessor<uint32_t, 1> local_bases (sycl::range<1>(RADIX),     h);
        sycl::local_accessor<uint32_t, 1> local_scan  (sycl::range<1>(WG_SIZE),   h);
        h.parallel_for(sycl::nd_range<1>(grid, WG_SIZE),
            [=](sycl::nd_item<1> it) {
                int const tid = static_cast<int>(it.get_local_id(0));
                uint64_t const tile = it.get_group(0);

                uint64_t const base = tile * TILE_SIZE;
                int const items_in_tile = static_cast<int>(
                    sycl::min<uint64_t>(TILE_SIZE, count - base));

                for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                    int const local_pos = tid * ITEMS_PER_THREAD + i;
                    if (local_pos < items_in_tile) {
                        uint64_t const k = in_keys[base + local_pos];
                        local_keys  [local_pos] = k;
                        local_digits[local_pos] =
                            static_cast<uint8_t>((k >> bit) & digit_mask);
                    }
                }

                if (tid < RADIX) {
                    local_bases[tid] = tile_offsets[
                        static_cast<uint64_t>(tid) * num_tiles + tile];
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int d = 0; d < RADIX; ++d) {
                    uint32_t my_count = 0;
                    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                        int const local_pos = tid * ITEMS_PER_THREAD + i;
                        if (local_pos < items_in_tile && local_digits[local_pos] == d) {
                            ++my_count;
                        }
                    }

                    uint32_t const my_offset =
                        wg_exclusive_scan(it, local_scan, tid, my_count);

                    uint32_t pos_in_bucket = my_offset;
                    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                        int const local_pos = tid * ITEMS_PER_THREAD + i;
                        if (local_pos < items_in_tile && local_digits[local_pos] == d) {
                            uint32_t const target = local_bases[d] + pos_in_bucket;
                            out_keys[target] = local_keys[local_pos];
                            ++pos_in_bucket;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
    q.wait();
}

// Every layout has the same tile histograms, prefix scan and ping-pong
// contract. Only the scatter needs to know what moves with each key.
template<class Tile, bool Xbits, class Key, class Value>
void sort_tiles(void* storage, size_t& temp_bytes,
                Key* keys_in, Key* keys_out, Value* values_in, Value* values_out,
                uint64_t count, int begin_bit, int end_bit, sycl::queue& q, bool banded,
                uint32_t* xbits_in, uint32_t* xbits_out, bool in_place = false, Key** selected = nullptr,
                Key* alternate = nullptr)
{
    auto const tiles = (count + Tile::rows - 1) / Tile::rows;
    size_t const n = Tile::digits * tiles;
    constexpr bool reuse_keys = std::is_same_v<Tile, FragmentTile>;
    size_t const bytes = sizeof(uint32_t) * (reuse_keys ? n : 2 * n + scan_block_count(n));
    if (!storage) {
        temp_bytes = bytes;
        return;
    }
    if (temp_bytes < bytes) throw std::invalid_argument("SYCL radix sort: temp_bytes too small");
    auto* hist = static_cast<uint32_t*>(storage);
    auto* offsets = reuse_keys ? hist : hist + n;
    if constexpr (std::is_same_v<Value, uint64_t>) {
        if (!banded) throw std::logic_error("direct metadata scatter requires ranked bands");
    }

    auto* dst_keys = alternate ? alternate : keys_out;
    auto* dst_values = values_out;
    auto* dst_xbits = xbits_out;
    auto* const result_keys = in_place ? keys_in : keys_out;
    auto* const result_values = in_place ? values_in : values_out;
    auto* const result_xbits = in_place ? xbits_in : xbits_out;
    for (int bit = begin_bit; bit < end_bit; bit += Tile::bits) {
        unsigned const mask = (1u << std::min(Tile::bits, end_bit - bit)) - 1u;
        // The scan finishes before scatter overwrites the destination.
        // Only the offsets survive it. Rebind after every buffer swap.
        if constexpr (reuse_keys) hist = reinterpret_cast<uint32_t*>(dst_keys);
        auto* sums = (reuse_keys ? hist : offsets) + n;
        radix_offsets<Tile>(q, keys_in, hist, offsets, sums, count, tiles, bit, mask, banded);
        // An independent writer slot can take the last scatter directly.
        // Keep all earlier passes and any in-buffer histograms on the device.
        if constexpr (std::is_same_v<Key, uint64_t>)
            if (alternate && end_bit - bit <= Tile::bits) dst_keys = keys_out;
        if (banded) {
            scatter_ranked_bands<Tile, Xbits>(q, keys_in, values_in, xbits_in,
                                              dst_keys, dst_values, dst_xbits, offsets, count, tiles, bit, mask);
        } else if constexpr (std::is_same_v<Key, uint64_t>) {
            scatter_keys_u64(q, keys_in, dst_keys, offsets, count, bit, mask);
        } else if constexpr (std::is_same_v<Value, uint32_t>) {
            scatter_pairs_u32(q, keys_in, values_in, dst_keys, dst_values, offsets, count, bit, mask);
        }
        std::swap(keys_in, dst_keys);
        std::swap(values_in, dst_values);
        std::swap(xbits_in, dst_xbits);
    }

    // An even number of passes leaves the result in the original input.
    // Fragment consumers that own both buffers can drain that one directly.
    if (selected) {
        *selected = keys_in;
        return;
    }
    if (keys_in != result_keys) {
        q.memcpy(result_keys, keys_in, sizeof(Key) * count);
        if constexpr (std::is_same_v<Key, uint32_t>) q.memcpy(result_values, values_in, sizeof(Value) * count);
        if constexpr (Xbits) q.memcpy(result_xbits, xbits_in, sizeof(uint32_t) * count);
        q.wait();
    }
}

// Split on the high nibble first. The offsets of tile zero are the
// bucket boundaries, including empty buckets. Check every span before
// overwriting the input, so even a single very hot key can fall back.
template<class Tile>
bool sort_indexed_k28(void* storage, size_t bytes, uint32_t* keys, uint64_t* rows,
                      uint64_t count, sycl::queue& q, std::span<uint64_t> alternate)
{
    constexpr unsigned buckets = 16;
    constexpr int low_bits = 24;
    auto const tiles = (count + Tile::rows - 1) / Tile::rows;
    size_t const n = Tile::digits * tiles;
    if (bytes < sizeof(uint32_t) * (2 * n + scan_block_count(n))) return false;
    auto* hist = static_cast<uint32_t*>(storage);
    auto* offsets = hist + n;
    radix_offsets<Tile>(q, keys, hist, offsets, offsets + n, count, tiles, low_bits, buckets - 1, true);
    q.parallel_for(sycl::range<1>{buckets}, [=](sycl::id<1> i) {
        hist[i[0]] = offsets[i[0] * tiles];
    }).wait_and_throw();
    std::array<uint32_t, buckets + 1> starts{};
    q.memcpy(starts.data(), hist, buckets * sizeof(uint32_t)).wait_and_throw();
    starts[buckets] = static_cast<uint32_t>(count);
    if (alternate.empty()) alternate = {reinterpret_cast<uint64_t*>(keys), count / 2};
    for (unsigned i = 0; i < buckets; ++i)
        if (starts[i + 1] - starts[i] > alternate.size()) return false;

    // Attach row numbers during the stable scatter. Only this pass and
    // the histogram need to read the original keys.
    uint32_t* unused = nullptr;
    scatter_ranked_bands<Tile, false, true>(q, keys, unused, nullptr, rows, unused, nullptr,
                                            offsets, count, tiles, low_bits, buckets - 1);
    for (unsigned i = 0; i < buckets; ++i) {
        auto const length = starts[i + 1] - starts[i];
        if (length < 2) continue;
        sort_tiles<Tile, false>(storage, bytes, rows + starts[i], alternate.data(), unused, unused,
                                length, 0, low_bits, q, true, nullptr, nullptr, /*in_place=*/true);
    }
    return true;
}

template<bool Xbits = false, class Key, class Value>
void sort_radix(void* storage, size_t& temp_bytes,
                Key* keys_in, Key* keys_out, Value* values_in, Value* values_out,
                uint64_t count, int begin_bit, int end_bit, sycl::queue& q,
                uint32_t* xbits_in = nullptr, uint32_t* xbits_out = nullptr, Key** selected = nullptr,
                Key* alternate = nullptr)
{
    auto const device = q.get_device();
    bool const banded = supports_direct_match_sort(device);
    if (banded && supports_wide_tile(device)) {
        if constexpr (std::is_same_v<Key, uint64_t> && !Xbits) {
            // Eight passes for k28. Keep the wide-tile size query so a
            // capacity allocation also serves smaller runs and short tails.
            if (storage && begin_bit == 0 && end_bit == 56 && count >= FragmentTile::rows &&
                device.get_backend() == sycl::backend::level_zero &&
                device.get_info<sycl::info::device::max_work_group_size>() >= FragmentTile::threads &&
                device.get_info<sycl::info::device::local_mem_size>() >= FragmentTile::local_bytes)
                return sort_tiles<FragmentTile, false>(storage, temp_bytes, keys_in, keys_out, values_in, values_out,
                                                       count, begin_bit, end_bit, q, true, nullptr, nullptr, false, selected, alternate);
        }
        if (coalesce_wide_tile(device))
            return sort_tiles<CoalescedTile, Xbits>(storage, temp_bytes, keys_in, keys_out, values_in, values_out,
                                                     count, begin_bit, end_bit, q, true, xbits_in, xbits_out, false, selected, alternate);
        sort_tiles<WideTile, Xbits>(storage, temp_bytes, keys_in, keys_out, values_in, values_out,
                                    count, begin_bit, end_bit, q, true, xbits_in, xbits_out, false, selected, alternate);
    } else {
        sort_tiles<StandardTile, Xbits>(storage, temp_bytes, keys_in, keys_out, values_in, values_out,
                                        count, begin_bit, end_bit, q, banded, xbits_in, xbits_out, false, selected, alternate);
    }
}

} // namespace

bool try_sort_indexed_k28_sycl(void* storage, size_t bytes, uint32_t* keys,
                               uint64_t* rows, uint64_t count, sycl::queue& q,
                               std::span<uint64_t> alternate)
{
    if (!count) return true;
    auto const device = q.get_device();
    if (!supports_indexed_match_sort(device) || count > UINT32_MAX ||
        reinterpret_cast<uintptr_t>(keys) % alignof(uint64_t) != 0) return false;
    if (supports_wide_tile(device)) {
        if (coalesce_wide_tile(device))
            return sort_indexed_k28<CoalescedTile>(storage, bytes, keys, rows, count, q, alternate);
        return sort_indexed_k28<WideTile>(storage, bytes, keys, rows, count, q, alternate);
    }
    return sort_indexed_k28<StandardTile>(storage, bytes, keys, rows, count, q, alternate);
}

void launch_sort_pairs_u32_u32_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint32_t* vals_in, uint32_t* vals_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q)
{
    sort_radix(d_temp_storage, temp_bytes, keys_in, keys_out, vals_in, vals_out, count, begin_bit, end_bit, q);
}

void launch_sort_keys_u64_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint64_t* keys_in, uint64_t* keys_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q, uint64_t** selected, uint64_t* alternate)
{
    sort_radix(d_temp_storage, temp_bytes, keys_in, keys_out, static_cast<uint32_t*>(nullptr),
               static_cast<uint32_t*>(nullptr), count, begin_bit, end_bit, q, nullptr, nullptr, selected, alternate);
}

void launch_sort_match_columns_sycl(
    void* d_temp_storage, size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint64_t* meta_in, uint64_t* meta_out,
    uint32_t* xbits_in, uint32_t* xbits_out,
    uint64_t count, int begin_bit, int end_bit, sycl::queue& q)
{
    sort_radix<true>(d_temp_storage, temp_bytes, keys_in, keys_out, meta_in, meta_out,
                     count, begin_bit, end_bit, q, xbits_in, xbits_out);
}

void launch_sort_pairs_u32_u64_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint64_t* vals_in, uint64_t* vals_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q)
{
    if (supports_direct_match_sort(q.get_device())) {
        sort_radix(d_temp_storage, temp_bytes, keys_in, keys_out, vals_in, vals_out, count, begin_bit, end_bit, q);
        return;
    }

    // Other SYCL devices sort an identity permutation and gather the metadata.
    // Layout of d_temp_storage:
    //   [0, u32_sort_bytes)      — u32_u32 sort scratch
    //   [..,  + count*4)         — identity index input
    //   [..,  + 2*count*4)       — permuted index output
    size_t u32_sort_bytes = 0;
    launch_sort_pairs_u32_u32_sycl(
        nullptr, u32_sort_bytes,
        static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
        count, begin_bit, end_bit, q);

    size_t const idx_bytes   = count * sizeof(uint32_t);
    size_t const total_bytes = u32_sort_bytes + 2 * idx_bytes;
    if (d_temp_storage == nullptr) {
        temp_bytes = total_bytes;
        return;
    }
    if (temp_bytes < total_bytes) {
        throw std::invalid_argument(
            "launch_sort_pairs_u32_u64_sycl: temp_bytes too small");
    }

    auto* base = static_cast<unsigned char*>(d_temp_storage);
    void*     d_inner_scratch = base;
    auto*     d_idx_in        = reinterpret_cast<uint32_t*>(base + u32_sort_bytes);
    auto*     d_idx_out       = reinterpret_cast<uint32_t*>(base + u32_sort_bytes + idx_bytes);

    launch_init_u32_identity(d_idx_in, count, q);

    launch_sort_pairs_u32_u32_sycl(
        d_inner_scratch, u32_sort_bytes,
        keys_in, keys_out,
        d_idx_in, d_idx_out,
        count, begin_bit, end_bit, q);

    // Permute vals through d_idx_out (the sorted-position-to-original
    // index permutation). vals_out[i] = vals_in[d_idx_out[i]].
    launch_gather_u64(vals_in, d_idx_out, vals_out, count, q);
}

// Pure-SYCL fallback for segmented sort. The hand-rolled radix
// doesn't have a segmented variant, so we simply loop the
// single-segment sort over each range. This is the same shape as
// the caller-side loop that lived inside TwoLevelSortSycl before
// the unified API; it stays here so the public
// launch_segmented_sort_pairs_u32_u32 has the same dispatch shape
// as the rest of the sort family.
//
// On NVIDIA the CUB-backed variant in SortSyclCub.cpp does the
// real work in a single launch — see SortCuda.cu's
// cub_segmented_sort_pairs_u32_u32. This fallback is only chosen
// for non-CUDA queues.
//
// Scratch sizing strategy: we need enough scratch to fit the
// largest segment's single-sort scratch. Caller doesn't know
// max-segment-size at query time, so we conservatively query at
// num_items (full count). That makes this fallback's scratch
// requirement match the single-level sort's, which is the worst
// case anyway.
void launch_segmented_sort_pairs_u32_u32_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t const* keys_in, uint32_t* keys_out,
    uint32_t const* vals_in, uint32_t* vals_out,
    uint64_t num_items,
    int num_segments,
    uint32_t const* d_begin_offsets,
    uint32_t const* d_end_offsets,
    int begin_bit, int end_bit,
    sycl::queue& q)
{
    // Conservative query: ask the single-level sort for scratch at
    // the full num_items count.
    if (d_temp_storage == nullptr) {
        size_t s = 0;
        launch_sort_pairs_u32_u32_sycl(
            nullptr, s,
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            static_cast<uint32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
            num_items, begin_bit, end_bit, q);
        temp_bytes = s;
        return;
    }

    // Pull offsets to host once — num_segments is small (≤65536
    // in practice) so D2H is sub-millisecond.
    std::vector<uint32_t> h_begin(num_segments), h_end(num_segments);
    // Wait BOTH: the host loop below dereferences h_begin[s] directly, and
    // the queue is out-of-order — waiting only the h_end copy would let the
    // loop read uninitialised vector memory and use it as a segment offset.
    auto e_begin = q.memcpy(h_begin.data(), d_begin_offsets,
                            num_segments * sizeof(uint32_t));
    auto e_end   = q.memcpy(h_end.data(),   d_end_offsets,
                            num_segments * sizeof(uint32_t));
    e_begin.wait();
    e_end.wait();

    // The single-level fallback's input is clobbered as scratch.
    // For segmented mode we copy each segment's slice from keys_in
    // into keys_out first, then sort in place using keys_out as
    // both input and scratch via the (keys_out, keys_out) call. The
    // hand-rolled radix can't safely take the same buffer for both
    // — it ping-pongs internally — so allocate per-call scratch
    // copies of the segment's data instead.
    for (int s = 0; s < num_segments; ++s) {
        uint64_t const start = h_begin[s];
        uint64_t const stop  = h_end[s];
        uint64_t const n     = stop - start;
        if (n == 0) continue;

        // Use the supplied keys_out / vals_out as the final dest;
        // route the input through a per-segment scratch slice
        // allocated up-front from d_temp_storage's tail. (Simpler
        // option: malloc/free per segment. SYCL's malloc_device on
        // the fallback path runs on non-NVIDIA queues which often
        // route through OCL — malloc per call is fine perf-wise.)
        uint32_t* scratch_keys = sycl_backend::malloc_device<uint32_t>(n, q);
        uint32_t* scratch_vals = sycl_backend::malloc_device<uint32_t>(n, q);
        // Both are inputs to the sort below; wait each (out-of-order queue).
        auto e_sk = q.memcpy(scratch_keys, keys_in + start, n * sizeof(uint32_t));
        auto e_sv = q.memcpy(scratch_vals, vals_in + start, n * sizeof(uint32_t));
        e_sk.wait();
        e_sv.wait();

        size_t scratch_bytes = temp_bytes;
        launch_sort_pairs_u32_u32_sycl(
            d_temp_storage, scratch_bytes,
            scratch_keys, keys_out + start,
            scratch_vals, vals_out + start,
            n, begin_bit, end_bit, q);

        sycl::free(scratch_keys, q);
        sycl::free(scratch_vals, q);
    }
}

} // namespace pos2gpu
