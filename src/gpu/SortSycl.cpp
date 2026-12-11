// Stable SYCL radix sort for devices using the portable sort backend.
// SortDispatch.cpp selects CUB on NVIDIA when the build includes it.
//
// Why hand-rolled? oneDPL's sort_by_key segfaults on AdaptiveCpp's CUDA
// backend, and AdaptiveCpp's bitonic_sort is O(N log² N) and unstable
// (we need stability for LSD radix). This implementation runs on every
// AdaptiveCpp backend (CUDA, HIP, Level Zero, OpenCL).
//
// Design (per 4-bit pass; RADIX=16; TILE_SIZE=1024 items per workgroup):
//   Phase 1 — parallel per-tile count: each WG reduces its tile into a
//     local 16-bucket histogram, then writes those 16 counts (no atomics)
//     into a bucket-major device array tile_hist[d * num_tiles + t]. The
//     bucket-major layout is what makes phase 2 a single 1-D scan.
//   Phase 2 — global exclusive scan over the entire tile_hist, via our own
//     three-kernel scan (see exclusive_scan_u32 below; AdaptiveCpp's
//     decoupled-lookback scan deadlocks some backends and is now opt-in).
//     The scan output, tile_offsets[d * num_tiles + t], is exactly the
//     starting position in the output where tile t's bucket-d items go,
//     because the bucket-major layout means the scan accumulates each
//     bucket's tiles in order, then rolls over to the next bucket. Stable
//     by construction: tile t < t' always lands earlier within bucket d.
//   Phase 3 — stable scatter within each tile. Discrete Level Zero GPUs
//     rank digits in consecutive bands of rows. Other devices scan the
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
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace pos2gpu {

namespace {

constexpr int  RADIX_BITS       = 4;
constexpr int  RADIX            = 1 << RADIX_BITS;
constexpr int  WG_SIZE          = 256;
constexpr int  ITEMS_PER_THREAD = 4;
constexpr int  TILE_SIZE        = WG_SIZE * ITEMS_PER_THREAD;  // 1024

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
//
// Replaces AdaptiveCpp's acpp::algorithms::exclusive_scan for the tile-offset
// scan. That one is a decoupled-lookback scan whose lookback is an unbounded
// inter-work-group spin (decoupled_lookback_scan.hpp:244 in 25.10.0); it drops
// elements / DEVICE_LOSTs on an Arc B580 once there are more scan work-groups
// than the device keeps co-resident (see project-arc-b580-page-fault).
// --scan acpp in sycl_sort_bench still selects it so the upstream defect stays
// reproducible from a released build.
//
// The default is a single-work-group streaming scan: ONE submit, one
// work-group streaming the array in WG-sized chunks with a running carry, each
// chunk a local-memory Hillis-Steele scan (barriers + local loads only). It is
// robust on every backend, the B580 included -- one submit + q.wait() is the
// synchronisation shape that device tolerates.
//
// --scan parallel selects a textbook three-kernel parallel scan
// (A: per-block local scan + publish block totals; B: scan the block totals in
// one work-group; C: fold each block's prefix back over its slice). It is
// collective-free, 4090-parity-correct incl. ragged tails, and ~2.5x faster on
// the NVIDIA SYCL *test* path -- but it **nondeterministically corrupts or
// hangs on the Arc B580** (Level Zero): logically correct, yet its multi-submit
// + cross-kernel event-dependency structure trips L0's event/submission
// machinery the same way an earlier multi-submit scan did (see
// project-arc-b580-page-fault). And there is no measured end-to-end B580 gain
// from it -- the scan is not the bottleneck there; the single-WG "serial" scan
// plots at the same wall time. So it is opt-in only, for a backend where it has
// actually been validated (NVIDIA uses CUB, not this file, so that is nowhere
// in production yet). --scan serial is a single-work-item scan -- no
// barriers, no cross-lane reads, trivially correct on any backend -- the
// control that isolates a scan fault from a downstream one (histogram/scatter).
constexpr int SCAN_WG               = 256;
constexpr int SCAN_ITEMS_PER_THREAD = 8;
constexpr int SCAN_TILE             = SCAN_WG * SCAN_ITEMS_PER_THREAD;  // 2048

// Blocks the parallel scan splits `n` into; also the size (in u32) of the
// block_sums scratch the launch functions must reserve for it.
inline uint64_t scan_block_count(uint64_t n)
{
    return (n + SCAN_TILE - 1) / SCAN_TILE;
}

// Exclusive scan of `n` u32 in ONE work-group, streaming in SCAN_WG chunks with
// a running carry; each chunk is a local-memory Hillis-Steele inclusive scan
// (barriers + local loads only -- the histogram's proven primitives, NOT
// exclusive_scan_over_group and NOT a single-writer shared carry word). Returns
// its event so the parallel scan can chain the block_sums pass off kernel A
// without a host round-trip. In-place safe: each index is read as its own
// chunk's input before that chunk's store, and no later chunk reads an earlier
// chunk's output. This is the DEFAULT scan path (robust on the B580).
sycl::event submit_single_wg_scan(sycl::queue& q,
                                  uint32_t const* in, uint32_t* out, uint64_t n,
                                  std::vector<sycl::event> const& deps)
{
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<uint32_t, 1> l(sycl::range<1>(SCAN_WG), h);
        h.parallel_for(sycl::nd_range<1>(SCAN_WG, SCAN_WG),
            [=](sycl::nd_item<1> it) {
                int const tid = static_cast<int>(it.get_local_id(0));
                uint32_t running = 0;
                for (uint64_t base = 0; base < n; base += SCAN_WG) {
                    uint64_t const idx = base + static_cast<uint64_t>(tid);
                    uint32_t const v = (idx < n) ? in[idx] : 0u;
                    l[tid] = v;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int d = 1; d < SCAN_WG; d <<= 1) {
                        uint32_t const add = (tid >= d) ? l[tid - d] : 0u;
                        it.barrier(sycl::access::fence_space::local_space);
                        l[tid] += add;
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    if (idx < n) out[idx] = running + (l[tid] - v);
                    running += l[SCAN_WG - 1];
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

// Exclusive prefix sum over `n` u32. `block_sums` is scratch of at least
// scan_block_count(n) u32, used only by the default parallel path. Variants
// (serial / single-work-group / AdaptiveCpp) are documented in the header note.
void exclusive_scan_u32(sycl::queue& q,
                        uint32_t const* in, uint32_t* out, uint64_t n,
                        uint32_t* block_sums)
{
    if (n == 0) return;

    // Control path: a single work-item, provably correct on any backend.
    if (pos2gpu::plot_runtime_options().sort_scan == pos2gpu::PlotRuntimeOptions::Scan::Serial) {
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

    uint64_t const num_blocks = scan_block_count(n);

    // Default, and forced when the array fits one block: the single-work-group
    // scan. The parallel path below is opt-in (--scan parallel) because
    // it corrupts/hangs on the B580 -- see the header note.
    if (num_blocks <= 1 || pos2gpu::plot_runtime_options().sort_scan != pos2gpu::PlotRuntimeOptions::Scan::Parallel) {
        submit_single_wg_scan(q, in, out, n, {}).wait();
        return;
    }

    // A. Per-block local-memory exclusive scan; publish each block's total.
    sycl::event const ea = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> l(sycl::range<1>(SCAN_WG), h);
        h.parallel_for(sycl::nd_range<1>(num_blocks * SCAN_WG, SCAN_WG),
            [=](sycl::nd_item<1> it) {
                int const      tid   = static_cast<int>(it.get_local_id(0));
                uint64_t const blk   = it.get_group(0);
                uint64_t const bbase = blk * static_cast<uint64_t>(SCAN_TILE);
                uint32_t running = 0;
                for (int c = 0; c < SCAN_ITEMS_PER_THREAD; ++c) {
                    uint64_t const idx = bbase + static_cast<uint64_t>(c) * SCAN_WG + tid;
                    uint32_t const v = (idx < n) ? in[idx] : 0u;
                    l[tid] = v;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int d = 1; d < SCAN_WG; d <<= 1) {
                        uint32_t const add = (tid >= d) ? l[tid - d] : 0u;
                        it.barrier(sycl::access::fence_space::local_space);
                        l[tid] += add;
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    if (idx < n) out[idx] = running + (l[tid] - v);
                    running += l[SCAN_WG - 1];   // chunk total = last inclusive
                    it.barrier(sycl::access::fence_space::local_space);
                }
                // `running` is group-uniform (every lane summed the same
                // l[SCAN_WG-1] each chunk); one lane records the block total.
                if (tid == 0) block_sums[blk] = running;
            });
    });

    // B. Scan the block totals in place (single work-group; num_blocks entries,
    //    a few thousand at k=28 -- one chunk-loop, no cross-group dependency).
    sycl::event const eb =
        submit_single_wg_scan(q, block_sums, block_sums, num_blocks, {ea});

    // C. Fold each block's exclusive prefix back over its slice.
    sycl::event ec = q.submit([&](sycl::handler& h) {
        h.depends_on(eb);
        h.parallel_for(sycl::nd_range<1>(num_blocks * SCAN_WG, SCAN_WG),
            [=](sycl::nd_item<1> it) {
                uint64_t const blk = it.get_group(0);
                uint32_t const add = block_sums[blk];
                if (add == 0u) return;   // block 0 / any zero-prefix: nothing to add
                int const      tid   = static_cast<int>(it.get_local_id(0));
                uint64_t const bbase = blk * static_cast<uint64_t>(SCAN_TILE);
                for (int c = 0; c < SCAN_ITEMS_PER_THREAD; ++c) {
                    uint64_t const idx = bbase + static_cast<uint64_t>(c) * SCAN_WG + tid;
                    if (idx < n) out[idx] += add;
                }
            });
    });
    ec.wait();
}

// Exclusive prefix sum of `v` across a WG_SIZE work-group, in local memory.
// Stands in for sycl::exclusive_scan_over_group inside the scatter. That group
// collective drops elements on the Arc B580 once a launch has many work-groups:
// the sort is correct there at <=16 tiles and wrong from 256 up, and a serial
// (provably correct) tile-offset scan does NOT fix it, so the fault is the one
// collective still left in the pipeline. The streaming partition, which scatters
// with atomics and no group collective, is correct on the same device at 16x
// this size -- so atomics, multi-work-group global writes and queue syncs are
// not the problem; the collective is. `scratch` is a WG_SIZE local accessor and
// is clobbered; call with the whole work-group converged.
uint32_t wg_exclusive_scan(sycl::nd_item<1> const& it,
                           sycl::local_accessor<uint32_t, 1> scratch,
                           int tid, uint32_t v)
{
    scratch[tid] = v;
    it.barrier(sycl::access::fence_space::local_space);
    for (int d = 1; d < WG_SIZE; d <<= 1) {
        uint32_t const add = (tid >= d) ? scratch[tid - d] : 0u;
        it.barrier(sycl::access::fence_space::local_space);
        scratch[tid] += add;
        it.barrier(sycl::access::fence_space::local_space);
    }
    uint32_t const excl = scratch[tid] - v;   // inclusive - own value = exclusive
    it.barrier(sycl::access::fence_space::local_space);   // before caller reuses scratch
    return excl;
}

bool use_banded_scatter(sycl::device const& device)
{
    return device.get_backend() == sycl::backend::level_zero &&
           !device.get_info<sycl::info::device::host_unified_memory>();
}

// Each lane ranks one digit in one band of consecutive input rows. A row's
// output index is its band's start for that digit plus its rank in the band.
// The 32-bit keys carry a row payload. Each 64-bit key is a complete fragment.
template<class Key>
void scatter_ranked_bands(sycl::queue& q, Key const* keys, uint32_t const* values,
                          Key* out_keys, uint32_t* out_values, uint32_t const* offsets,
                          uint64_t count, uint64_t tiles, int bit, unsigned digit_mask)
{
    constexpr unsigned bands = WG_SIZE / RADIX;
    constexpr unsigned band_rows = TILE_SIZE / bands;
    static_assert(WG_SIZE % RADIX == 0 && TILE_SIZE % bands == 0 && band_rows <= 256);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> digits{sycl::range<1>{TILE_SIZE}, h};
        sycl::local_accessor<uint8_t, 1> ranks{sycl::range<1>{TILE_SIZE}, h};
        sycl::local_accessor<uint32_t, 1> starts{sycl::range<1>{WG_SIZE}, h};
        h.parallel_for(sycl::nd_range<1>{size_t{tiles} * WG_SIZE, WG_SIZE}, [=](sycl::nd_item<1> it) {
            unsigned const lane = it.get_local_linear_id();
            uint64_t const tile = it.get_group_linear_id();
            uint64_t const first = tile * TILE_SIZE;
            Key items[ITEMS_PER_THREAD];
            uint32_t payload[ITEMS_PER_THREAD];
            for (unsigned i = 0; i < ITEMS_PER_THREAD; ++i) {
                unsigned const row = lane + i * WG_SIZE;
                if (first + row < count) {
                    items[i] = keys[first + row];
                    if constexpr (std::is_same_v<Key, uint32_t>) payload[i] = values[first + row];
                    digits[row] = static_cast<uint8_t>((items[i] >> bit) & digit_mask);
                } else {
                    digits[row] = RADIX;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            unsigned const digit = lane % RADIX;
            unsigned const band = lane / RADIX;
            unsigned used = 0;
            for (unsigned j = 0; j < band_rows; ++j) {
                unsigned const row = band * band_rows + j;
                if (digits[row] == digit) ranks[row] = static_cast<uint8_t>(used++);
            }
            starts[lane] = used;
            it.barrier(sycl::access::fence_space::local_space);
            if (lane < RADIX) {
                uint32_t start = offsets[lane * tiles + tile];
                for (unsigned b = 0; b < bands; ++b) {
                    unsigned const slot = b * RADIX + lane;
                    auto const n = starts[slot];
                    starts[slot] = start;
                    start += n;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (unsigned i = 0; i < ITEMS_PER_THREAD; ++i) {
                unsigned const row = lane + i * WG_SIZE;
                if (first + row < count) {
                    uint32_t const position = starts[row / band_rows * RADIX + digits[row]] + ranks[row];
                    out_keys[position] = items[i];
                    if constexpr (std::is_same_v<Key, uint32_t>) out_values[position] = payload[i];
                }
            }
        });
    }).wait();
}

void radix_pass_pairs_u32(
    sycl::queue& q,
    uint32_t const* in_keys, uint32_t const* in_vals,
    uint32_t* out_keys,      uint32_t* out_vals,
    uint32_t* tile_hist,     uint32_t* tile_offsets,
    uint32_t* block_sums,
    uint64_t count, int bit, unsigned digit_mask, bool banded)
{
    uint64_t const num_tiles = tile_count_for(count);
    uint64_t const grid      = num_tiles * WG_SIZE;

    // Phase 1: per-tile histogram → tile_hist[d * num_tiles + t].
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> local_hist(sycl::range<1>(RADIX), h);
        h.parallel_for(sycl::nd_range<1>(grid, WG_SIZE),
            [=](sycl::nd_item<1> it) {
                int const tid = static_cast<int>(it.get_local_id(0));
                uint64_t const tile = it.get_group(0);

                if (tid < RADIX) local_hist[tid] = 0;
                it.barrier(sycl::access::fence_space::local_space);

                uint64_t const base = tile * TILE_SIZE;
                for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                    uint64_t const idx = base + static_cast<uint64_t>(i) * WG_SIZE + tid;
                    if (idx < count) {
                        uint32_t const d = (in_keys[idx] >> bit) & digit_mask;
                        local_atomic_u32(local_hist[d]).fetch_add(1u);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (tid < RADIX) {
                    tile_hist[static_cast<uint64_t>(tid) * num_tiles + tile] = local_hist[tid];
                }
            });
    });
    q.wait();

    // Phase 2: parallel exclusive scan over the entire tile_hist.
    {
        size_t const scan_size = static_cast<size_t>(RADIX) * static_cast<size_t>(num_tiles);
        if (pos2gpu::plot_runtime_options().sort_scan == pos2gpu::PlotRuntimeOptions::Scan::AdaptiveCpp) {
            acpp::algorithms::util::allocation_group scratch_alloc(
                &scan_alloc_cache(), q.get_device());
            // Argument order differs from the internal entry point this
            // forwards to: the public exclusive_scan takes init BEFORE the op.
            std::shared_lock allocation(sycl_backend::allocation_mutex());
            auto scan = acpp::algorithms::exclusive_scan(
                q, scratch_alloc,
                tile_hist, tile_hist + scan_size,
                tile_offsets,
                uint32_t{0},
                sycl::plus<uint32_t>{});
            allocation.unlock();
            scan.wait();
        } else {
            exclusive_scan_u32(q, tile_hist, tile_offsets, scan_size, block_sums);
        }
    }

    if (banded) {
        scatter_ranked_bands(q, in_keys, in_vals, out_keys, out_vals, tile_offsets, count, num_tiles, bit, digit_mask);
        return;
    }

    // Phase 3: per-tile stable scatter, cooperative across the WG.
    // Items are laid out in local memory CONTIGUOUSLY-PER-THREAD so that
    // the per-digit prefix scan (one per bucket; 16 iterations) yields
    // ranks in input order, preserving stability. Each iteration:
    //   1. Each thread counts its items that match the current digit.
    //   2. exclusive_scan_over_group turns those counts into per-thread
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

void radix_pass_keys_u64(
    sycl::queue& q,
    uint64_t const* in_keys,
    uint64_t* out_keys,
    uint32_t* tile_hist, uint32_t* tile_offsets,
    uint32_t* block_sums,
    uint64_t count, int bit, unsigned digit_mask, bool banded)
{
    uint64_t const num_tiles = tile_count_for(count);
    uint64_t const grid      = num_tiles * WG_SIZE;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> local_hist(sycl::range<1>(RADIX), h);
        h.parallel_for(sycl::nd_range<1>(grid, WG_SIZE),
            [=](sycl::nd_item<1> it) {
                int const tid = static_cast<int>(it.get_local_id(0));
                uint64_t const tile = it.get_group(0);

                if (tid < RADIX) local_hist[tid] = 0;
                it.barrier(sycl::access::fence_space::local_space);

                uint64_t const base = tile * TILE_SIZE;
                for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
                    uint64_t const idx = base + static_cast<uint64_t>(i) * WG_SIZE + tid;
                    if (idx < count) {
                        uint32_t const d =
                            static_cast<uint32_t>((in_keys[idx] >> bit) & digit_mask);
                        local_atomic_u32(local_hist[d]).fetch_add(1u);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (tid < RADIX) {
                    tile_hist[static_cast<uint64_t>(tid) * num_tiles + tile] = local_hist[tid];
                }
            });
    });
    q.wait();

    {
        size_t const scan_size = static_cast<size_t>(RADIX) * static_cast<size_t>(num_tiles);
        if (pos2gpu::plot_runtime_options().sort_scan == pos2gpu::PlotRuntimeOptions::Scan::AdaptiveCpp) {
            acpp::algorithms::util::allocation_group scratch_alloc(
                &scan_alloc_cache(), q.get_device());
            // Argument order differs from the internal entry point this
            // forwards to: the public exclusive_scan takes init BEFORE the op.
            std::shared_lock allocation(sycl_backend::allocation_mutex());
            auto scan = acpp::algorithms::exclusive_scan(
                q, scratch_alloc,
                tile_hist, tile_hist + scan_size,
                tile_offsets,
                uint32_t{0},
                sycl::plus<uint32_t>{});
            allocation.unlock();
            scan.wait();
        } else {
            exclusive_scan_u32(q, tile_hist, tile_offsets, scan_size, block_sums);
        }
    }

    if (banded) {
        scatter_ranked_bands(q, in_keys, nullptr, out_keys, nullptr, tile_offsets, count, num_tiles, bit, digit_mask);
        return;
    }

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

} // namespace

// DoubleBuffer-style ping-pong over caller's buffers — no internal alt
// allocation. Scratch is just tile_hist + tile_offsets (a few MB at k=28
// vs the ~6 GB the old keys_alt/vals_alt cost there). The result lands
// in keys_out; if the pass count is odd we do one final memcpy from
// keys_in (which holds the result after the last swap).
// Renamed _sycl in 2026-05; the canonical launch_sort_pairs_u32_u32 lives
// in SortDispatch.cpp and routes to this implementation for non-CUDA
// devices (and for everything when XCHPLOT2_HAVE_CUB isn't defined).
void launch_sort_pairs_u32_u32_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint32_t* vals_in, uint32_t* vals_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q)
{
    uint64_t const num_tiles = tile_count_for(count);
    size_t const scan_n      = static_cast<size_t>(RADIX) * static_cast<size_t>(num_tiles);
    size_t const scan_blocks = static_cast<size_t>(scan_block_count(scan_n));
    size_t const bytes = sizeof(uint32_t) * (scan_n * 2 + scan_blocks);
    if (d_temp_storage == nullptr) {
        temp_bytes = bytes;
        return;
    }

    uint8_t* p = static_cast<uint8_t*>(d_temp_storage);
    uint32_t* tile_hist    = reinterpret_cast<uint32_t*>(p);  p += sizeof(uint32_t) * scan_n;
    uint32_t* tile_offsets = reinterpret_cast<uint32_t*>(p);  p += sizeof(uint32_t) * scan_n;
    uint32_t* block_sums   = reinterpret_cast<uint32_t*>(p);

    // First pass reads from keys_in (caller's input). Subsequent passes
    // ping-pong between keys_in and keys_out — we treat keys_in as
    // scratch from here on, which the public API documents.
    uint32_t* cur_keys = keys_in;
    uint32_t* cur_vals = vals_in;
    uint32_t* dst_keys = keys_out;
    uint32_t* dst_vals = vals_out;

    bool const banded = use_banded_scatter(q.get_device());
    for (int bit = begin_bit; bit < end_bit; bit += RADIX_BITS) {
        unsigned const digit_mask = (1u << std::min(RADIX_BITS, end_bit - bit)) - 1u;
        radix_pass_pairs_u32(q, cur_keys, cur_vals, dst_keys, dst_vals,
                             tile_hist, tile_offsets, block_sums, count, bit, digit_mask, banded);
        std::swap(cur_keys, dst_keys);
        std::swap(cur_vals, dst_vals);
    }
    q.wait();

    // After the loop, cur_keys/cur_vals point to the buffer holding the
    // sorted result (because radix_pass writes to dst, then we swap so
    // dst becomes the input for the next pass). If that's not keys_out,
    // copy the result over.
    if (cur_keys != keys_out) {
        // Function outputs, no barrier after — wait each (out-of-order queue).
        auto e_ko = q.memcpy(keys_out, cur_keys, sizeof(uint32_t) * count);
        auto e_vo = q.memcpy(vals_out, cur_vals, sizeof(uint32_t) * count);
        e_ko.wait();
        e_vo.wait();
    }
}

void launch_sort_keys_u64_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint64_t* keys_in, uint64_t* keys_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q)
{
    uint64_t const num_tiles = tile_count_for(count);
    size_t const scan_n      = static_cast<size_t>(RADIX) * static_cast<size_t>(num_tiles);
    size_t const scan_blocks = static_cast<size_t>(scan_block_count(scan_n));
    size_t const bytes = sizeof(uint32_t) * (scan_n * 2 + scan_blocks);
    if (d_temp_storage == nullptr) {
        temp_bytes = bytes;
        return;
    }

    uint8_t* p = static_cast<uint8_t*>(d_temp_storage);
    uint32_t* tile_hist    = reinterpret_cast<uint32_t*>(p);  p += sizeof(uint32_t) * scan_n;
    uint32_t* tile_offsets = reinterpret_cast<uint32_t*>(p);  p += sizeof(uint32_t) * scan_n;
    uint32_t* block_sums   = reinterpret_cast<uint32_t*>(p);

    uint64_t* cur = keys_in;
    uint64_t* dst = keys_out;

    bool const banded = use_banded_scatter(q.get_device());
    for (int bit = begin_bit; bit < end_bit; bit += RADIX_BITS) {
        unsigned const digit_mask = (1u << std::min(RADIX_BITS, end_bit - bit)) - 1u;
        radix_pass_keys_u64(q, cur, dst, tile_hist, tile_offsets,
                            block_sums, count, bit, digit_mask, banded);
        std::swap(cur, dst);
    }
    q.wait();

    if (cur != keys_out) {
        q.memcpy(keys_out, cur, sizeof(uint64_t) * count).wait();
    }
}

// Pure-SYCL fallback for u32_u64 sort. The hand-rolled radix in
// this file is u32-key/u32-value only, and templating it for u64
// values is non-trivial (RADIX, scan widths, atomic types all bake
// the value type into the kernels). Sidestep that by sorting
// (keys, identity_idx) with the existing u32_u32 path, then gather
// the u64 values through the resulting permutation. Correct on any
// backend; slower than a native u32_u64 radix by ~1 extra full-cap
// u32 traversal, which is acceptable for the non-NVIDIA fallback.
void launch_sort_pairs_u32_u64_sycl(
    void* d_temp_storage,
    size_t& temp_bytes,
    uint32_t* keys_in, uint32_t* keys_out,
    uint64_t* vals_in, uint64_t* vals_out,
    uint64_t count,
    int begin_bit, int end_bit,
    sycl::queue& q)
{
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
