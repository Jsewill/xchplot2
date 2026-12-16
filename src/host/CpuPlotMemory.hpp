// CPU member-generation allocations. The same layout is used for admission
// and execution on both GPU branches and by standalone compute workers.
#pragma once

#include "host/PlotParameters.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace pos2gpu::cpu {

// Only try page-size tuning on kernels with a known base page size.
#ifdef __linux__
inline constexpr uint64_t table_page_bound = uint64_t{64} << 10;
#else
inline constexpr uint64_t table_page_bound = 1;
#endif

inline uint32_t member_bound(unsigned k)
{
    if (!supported_plot_k(k)) throw std::invalid_argument("unsupported CPU plot k");
    const uint32_t n = uint32_t{1} << k;
    // Same table cardinality envelope as the plot format's reference producer.
    return n + (uint32_t{4} << (k - (8 - (28 - k) / 2)));
}

enum class TablePages { system, prefer_small, prefer_large };

struct Layout {
    unsigned k, lanes, bucket_bits;
    uint32_t n, bound, buckets, block, query_rows, right_tile, heads;
    TablePages pages = TablePages::system;
    // Four sections, each retired in quarters. Larger match keys still
    // share the same 16 storage regions.
    static constexpr unsigned regions = 16;
    static constexpr unsigned max_block = 512;
    unsigned storage_bins, slab_bytes;

    Layout(unsigned size, unsigned threads, bool large_buckets = false) : k(size), bound(member_bound(k))
    {
        if (!threads) throw std::invalid_argument("CPU plotting requires a thread grant");
        n = uint32_t{1} << k;
        bucket_bits = std::clamp(k - 14u, 4u, large_buckets ? 11u : 12u);
        buckets = uint32_t{1} << bucket_bits;
        // The bucket number supplies all but 16 bits of each match value.
        // A wider cache tile may span two storage buckets.
        storage_bins = std::max(buckets, n >> 16);
        // Bound partly filled bucket tails and keep useful work per lane.
        lanes = std::min(threads, n / (buckets * 512));
        block = std::min(max_block, std::bit_floor(n / (32 * storage_bins * lanes)));
        // Smaller slabs bound the unused tail per lane on wide teams.
        slab_bytes = std::clamp(std::bit_floor(n / (64 * lanes)), std::max(8192u, n >> 11), 256u << 10);
        query_rows = bound / 4 + (buckets / 4) * lanes * block;
        const uint32_t per_bucket = n / buckets;
        right_tile = std::min(2 * per_bucket, n / (32 * lanes));
        heads = per_bucket;
    }

    uint32_t blocks(uint32_t rows, uint32_t bins) const
    {
        // Each lane can have one partial block in each bin.
        const uint64_t count = (uint64_t(rows) + block - 1) / block + uint64_t(bins) * lanes;
        if (count * block > std::numeric_limits<uint32_t>::max())
            throw std::length_error("CPU table exceeds row offset range");
        return uint32_t(count);
    }

    uint32_t slabs(uint32_t rows, uint32_t bins, unsigned stride, unsigned regions_used) const
    {
        auto const per = slab_bytes / (block * stride);
        return (blocks(rows, bins) + per - 1) / per + lanes * regions_used;
    }

    uint64_t slab_limit() const
    {
        // In reverse order the end of T2 can coexist with five of
        // the sixteen T1 regions. At the start of T3 all of T2 can
        // coexist with five regions of fragments. Include the actual
        // slab padding for each stride, and share the slack across
        // regions to absorb skew. Tighten query windows as rows arrive.
        const uint64_t full = slabs(bound, storage_bins, 13, regions);
        const uint64_t partial = slabs(uint32_t((5 * uint64_t(bound) + 15) / 16),
                                       5 * storage_bins / 16, 9, 5);
        return full + partial + (uint64_t(n) + slab_bytes - 1) / slab_bytes;
    }

    uint64_t sort_budget() const { return uint64_t(bound) * 10; }

    uint64_t peak_bytes(unsigned strength = 2) const
    {
        if (!supported_plot_strength(k, strength)) throw std::invalid_argument("unsupported CPU match strength");
        // Reserve for the wider k28 cache tile as well. Changing placement
        // must never invalidate a grant made before the CPU mask was known.
        const unsigned tile_heads = k == 28 ? n / 2048 : heads;
        const uint64_t tile = std::min(2 * tile_heads, n / (32 * lanes));
        auto const scratch = [&](unsigned key_bits, unsigned stride) {
            const uint32_t bins = std::max(1u, (storage_bins / 4) >> key_bits);
            const uint64_t targets = (n / 4) >> key_bits;
            if (bins == 1) return targets * (2 * stride + sizeof(uint32_t));
            return ((targets + 63) / 64) * sizeof(uint64_t) +
                std::min(lanes, bins) * (tile * stride + uint64_t(tile_heads) * sizeof(uint32_t));
        };
        // Each live table owns its slab directory, next-block links and
        // lane-local bins. The left index holds one descriptor per block.
        const auto table = [&](unsigned stride) {
            auto const pages = slabs(bound, storage_bins, stride, regions);
            return uint64_t(pages) * (32 + (slab_bytes / (block * stride)) * sizeof(uint32_t))
                + uint64_t(lanes) * (storage_bins * 24 + regions * 64);
        };
        const uint64_t directories = 3 * std::max({table(6), table(8), table(9), table(12), table(13), table(16)}) +
            uint64_t(blocks(bound, storage_bins)) * 16;
        const uint64_t pool = slab_limit() * (slab_bytes + 16);
        const uint64_t matching = pool + directories + std::max(scratch(2, 8), scratch(strength, 16));
        // Only the six-byte fragments survive into sorting. Up to eight
        // bytes per row for the result and two for concurrent sort tiles.
        const uint64_t sorting = uint64_t(slabs(bound, storage_bins, 6, 1)) * slab_bytes + table(6) + sort_budget();
        return std::max(matching, sorting) + uint64_t(lanes) * 65536 + (uint64_t{2} << 20);
    }
};

// A worker can receive fewer permits than it offered. Block sizes change at
// powers of two, so the largest allocation need not use the most lanes.
inline std::pair<unsigned, uint64_t> member_grant(unsigned k, unsigned threads, unsigned strength, uint64_t bytes)
{
    const auto max_lanes = Layout(k, threads).lanes;
    uint64_t peak = Layout(k, 1).peak_bytes(strength);
    for (unsigned n = 2; n <= max_lanes; ++n)
    {
        auto const next = std::max(peak, Layout(k, n).peak_bytes(strength));
        if (next > bytes) return {n - 1, peak};
        peak = next;
    }
    return {threads, peak};
}

inline uint64_t member_peak(unsigned k, unsigned threads = 0, unsigned strength = 2)
{
    return member_grant(k, threads ? threads : std::numeric_limits<unsigned>::max(), strength, UINT64_MAX).second;
}

// The worker also needs its thread runtime and writer/codec bookkeeping.
inline constexpr uint64_t worker_overhead = uint64_t{128} << 20;

inline uint64_t worker_peak(unsigned k, unsigned threads = 0, unsigned strength = 2)
{
    return member_peak(k, threads, strength) + worker_overhead;
}

// Include every smaller execution team in the grant, as in member_peak.
// Keep the one-lane requirement visible when even the smallest task cannot fit.
inline std::pair<unsigned, uint64_t> worker_grant(unsigned k, unsigned strength, unsigned threads, uint64_t bytes)
{
    auto grant = member_grant(k, threads, strength, bytes - std::min(bytes, worker_overhead));
    grant.second += worker_overhead;
    return grant;
}

// Each observation is available host memory plus process RSS. The part of
// the initial observation outside the physical grant stays reserved.
inline uint64_t live_worker_budget(uint64_t physical, uint64_t ceiling, uint64_t initial, uint64_t current)
{
    uint64_t const reserved = initial - physical;
    return std::min(ceiling, current - std::min(current, reserved));
}

} // namespace pos2gpu::cpu
