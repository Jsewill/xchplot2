// CPU member-generation allocations. The same layout is used for admission
// and execution on both GPU branches and by standalone compute workers.
#pragma once

#include "host/PlotParameters.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace pos2gpu::cpu {

// Private row mappings can occupy the final partial native page. Kernels
// with larger base pages retain the ordinary allocator.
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

// Start each writer in a separate contiguous range. A busy lane can claim
// spare blocks from any other range, so skew never needs a larger RAM grant.
struct alignas(64) BlockRun {
    static constexpr uint32_t length = 16;

    static void reset(std::span<BlockRun> runs, uint32_t capacity, uint32_t block_bytes)
    {
        // Keep large ranges on separate 2 MiB boundaries even for 12-byte
        // rows. Avoid rounding away a material part of a small lane's share.
        constexpr uint32_t page = 2u << 20;
        const auto blocks = page / std::gcd(page, block_bytes);
        const auto alignment = capacity / runs.size() >= 4 * blocks ? blocks : 1u;
        uint32_t start = 0;
        for (unsigned i = 0; i < runs.size(); ++i) {
            auto& run = runs[i];
            run.next = run.end = 0;
            run.source = i;
            run.available.store(start, std::memory_order_relaxed);
            start = uint32_t(uint64_t(capacity) * (i + 1) / runs.size());
            if (i + 1 < runs.size()) start -= start % alignment;
            run.limit = start;
        }
    }

    uint32_t take(std::span<BlockRun> runs)
    {
        if (next == end) refill(runs);
        return next++;
    }

private:
    uint32_t next = 0, end = 0, source = 0, limit = 0;
    std::atomic<uint32_t> available{0};

    void refill(std::span<BlockRun> runs)
    {
        for (unsigned i = 0; i < runs.size(); ++i) {
            auto& range = runs[source];
            const auto start = range.available.fetch_add(length, std::memory_order_relaxed);
            if (start < range.limit) {
                next = start;
                end = std::min(next + length, range.limit);
                return;
            }
            if (++source == runs.size()) source = 0;
        }
        throw std::length_error("CPU table exceeds admitted capacity");
    }
};

enum class TablePages { system, prefer_small, prefer_large };

struct Layout {
    unsigned k, lanes, bucket_bits;
    uint32_t n, bound, buckets, block, query_rows, right_tile, heads;
    TablePages pages = TablePages::system;

    Layout(unsigned size, unsigned threads, bool large_buckets = false) : k(size), bound(member_bound(k))
    {
        if (!threads) throw std::invalid_argument("CPU plotting requires a thread grant");
        n = uint32_t{1} << k;
        bucket_bits = std::clamp(k - 14u, 4u, large_buckets ? 11u : 12u);
        buckets = uint32_t{1} << bucket_bits;
        // Bound partly filled bucket tails and keep useful work per lane.
        lanes = std::min(threads, n / (buckets * 512));
        block = std::min(512u, std::bit_floor(n / (32 * buckets * lanes)));
        query_rows = bound / 4 + (buckets / 4) * lanes * block;
        const uint32_t per_bucket = n / buckets;
        right_tile = std::min(2 * per_bucket, n / (32 * lanes));
        heads = per_bucket;
    }

    uint32_t blocks(uint32_t rows, uint32_t bins) const
    {
        // Each other lane may still own an unused tail before the last live block.
        const uint64_t count = (uint64_t(rows) + block - 1) / block + uint64_t(bins) * lanes
                             + (lanes - 1) * (BlockRun::length - 1);
        // Each bucket stores a 32-bit row offset for its last block.
        if (count * block > std::numeric_limits<uint32_t>::max())
            throw std::length_error("CPU table exceeds row offset range");
        return uint32_t(count);
    }

    uint64_t table_bytes(uint32_t rows, uint32_t bins, unsigned stride) const
    {
        uint64_t const count = blocks(rows, bins);
        uint64_t const data = count * block * stride;
        uint64_t const mapped = (data + table_page_bound - 1) / table_page_bound * table_page_bound;
        return mapped + count * sizeof(uint32_t) + uint64_t(lanes) * (bins * 3 * sizeof(uint32_t) + sizeof(BlockRun));
    }

    uint64_t peak_bytes(unsigned strength = 2) const
    {
        if (!supported_plot_strength(k, strength)) throw std::invalid_argument("unsupported CPU match strength");
        // Xs/T1/T2 carry 8/12/16 bytes. T3 emits an 8-byte fragment.
        // All supported sizes have four sections. T1 has four match keys,
        // and T2/T3 use the requested strength.
        const auto join = [&](unsigned input, unsigned output, unsigned key_bits) {
            const uint32_t bins = std::max(1u, (buckets / 4) >> key_bits);
            const uint32_t targets = (n / 4) >> key_bits;
            const auto tables = table_bytes(bound, buckets, input) + table_bytes(bound, buckets, output);
            if (bins == 1) return tables + uint64_t(targets) * (2 * input + sizeof(uint32_t));
            const uint64_t target_bitmap = ((uint64_t(targets) + 63) / 64) * sizeof(uint64_t);
            return tables + table_bytes(query_rows, bins, input) + target_bitmap
                + uint64_t(std::min(lanes, bins)) * (uint64_t(right_tile) * input + uint64_t(heads) * sizeof(uint32_t));
        };
        // The left block directory contains at most one span per block.
        // Each final fragment can coexist with its bucket and its sort scratch.
        const uint64_t directories = uint64_t(blocks(bound, buckets)) * 32;
        const uint64_t sort = table_bytes(bound, buckets, 8) + uint64_t(bound) * 16;
        return std::max({join(8, 12, 2), join(12, 16, strength), join(16, 8, strength), sort}) + directories
            + uint64_t(lanes) * 65536 + (uint64_t{2} << 20);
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
