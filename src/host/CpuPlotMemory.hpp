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
    return uint32_t(plot_format::sections * plot_format::max_section_rows(int(k)));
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

    // A dense k28 run stores one count per 16 match values. Limit packers so
    // the staging buffers and partially filled blocks fit a small grant.
    static constexpr unsigned dense_lanes = 24;
    static constexpr unsigned run_rows = 32768;
    static constexpr unsigned run_groups = (1u << 16) / 16;
    // A link word, then eight four-bit counts per word. A count of
    // 15 continues in the next slot. Each continuation consumes 15 rows.
    static constexpr unsigned continuation = 15;
    static constexpr unsigned run_words(unsigned rows)
    { return 1 + (run_groups + rows / continuation + 7) / 8; }
    bool dense = false;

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
        query_rows = bound / plot_format::sections + (buckets / plot_format::sections) * lanes * block;
        const uint32_t per_bucket = n / buckets;
        right_tile = std::min(2 * per_bucket, n / (32 * lanes));
        heads = per_bucket;
    }

    static Layout low_memory(unsigned threads)
    {
        Layout result(28, std::min(threads, dense_lanes));
        result.dense = true;
        result.block = 128;
        result.slab_bytes = 128u << 10;
        result.query_rows = result.bound / plot_format::sections +
            (result.buckets / plot_format::sections) * result.lanes * result.block;
        return result;
    }

    // Before packing T2, every active lane has its own tail in each
    // destination bin. Smaller blocks keep a burst of new tails bounded.
    Layout pending_layout() const
    {
        auto pending = *this;
        pending.block = 64;
        return pending;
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
        if (dense) {
            // Allow 11 bytes per T2 row, a quarter of the seven-byte
            // T1 keys and one byte for pending rows and queries. Each
            // lane can also leave partial blocks and slabs in both tables.
            const uint64_t rows = uint64_t(n) * 55 / 4;
            const uint64_t tails = uint64_t(lanes) * (5u << 20);
            return (rows + tails) / slab_bytes;
        }
        const uint64_t full = slabs(bound, storage_bins, 13, regions);
        const uint64_t partial = slabs(uint32_t((5 * uint64_t(bound) + 15) / 16),
                                       5 * storage_bins / 16, 9, 5);
        // At k28, packed queries leave room for concurrent output
        // with half a byte of extra pool space per input row.
        const auto slack = plot_format::k28_layout(k) ? n / 2 : n;
        return full + partial + (uint64_t(slack) + slab_bytes - 1) / slab_bytes;
    }

    // Pack after three sections and both halves of the final section.
    // Each pass leaves at most one partial run per bin.
    uint32_t run_word_limit(unsigned indexed_bins) const
    {
        // Charge continuations once across the entire table. One extra
        // word per run covers rounding each run to a word boundary.
        const unsigned runs = 5 * indexed_bins + bound / run_rows;
        return runs * (run_words(0) + 1) + bound / (continuation * 8);
    }

    unsigned fragment_regions() const { return dense ? 4 : 1; }

    // A collected member needs all rows at once. A window can borrow
    // the unoccupied part of that grant for radix sort scratch.
    uint32_t sort_scratch() const { return bound / (dense ? 64 : 4); }
    uint64_t sort_budget() const { return uint64_t(bound + sort_scratch()) * sizeof(uint64_t); }

    // Each live table owns its slab directory, next-block links and
    // lane-local bins. A pending row can have a different block size.
    uint64_t directory_bytes(unsigned stride) const
    {
        auto const pages = slabs(bound, storage_bins, stride, regions);
        return uint64_t(pages) * (32 + (slab_bytes / (block * stride)) * sizeof(uint32_t))
            + uint64_t(lanes) * (storage_bins * 20 + regions * 64);
    }

    uint64_t peak_bytes(unsigned strength = 2) const
    {
        if (!supported_plot_strength(k, strength)) throw std::invalid_argument("unsupported CPU match strength");
        // Reserve for the wider k28 cache tile as well. Changing placement
        // must never invalidate a grant made before the CPU mask was known.
        const unsigned tile_heads = plot_format::k28_layout(k) && !dense ? n / 2048 : heads;
        const uint64_t tile = std::min(2 * tile_heads, n / (32 * lanes));
        auto const scratch = [&](unsigned key_bits, unsigned stride) {
            const uint32_t bins = std::max(1u, (storage_bins / 4) >> key_bits);
            const uint64_t targets = (n / 4) >> key_bits;
            if (bins == 1) return targets * (2 * stride + sizeof(uint32_t));
            return ((targets + 63) / 64) * sizeof(uint64_t) +
                std::min(lanes, bins) * (tile * stride + uint64_t(tile_heads) * sizeof(uint32_t));
        };
        // Two match tables and the queries, plus one descriptor per
        // left block. Dense T2 also keeps pending rows and saved keys.
        const auto directory = std::max({directory_bytes(6), directory_bytes(8), directory_bytes(9),
                                         directory_bytes(11), directory_bytes(13)});
        uint64_t directories = 3 * directory + uint64_t(blocks(bound, storage_bins)) * 16;
        const uint64_t pool = slab_limit() * (slab_bytes + 16);
        auto workspace = std::max(scratch(2, 8), scratch(strength, 16));
        if (dense) {
            directories += pending_layout().directory_bytes(13) + directory_bytes(7);
            directories += uint64_t(run_word_limit(storage_bins)) * sizeof(uint32_t) + uint64_t(storage_bins) * 64;
            // The T2 right index remains live during packing.
            workspace += uint64_t(lanes) * (run_rows * (13 + 11) + run_groups * sizeof(uint32_t));
        }
        const uint64_t matching = pool + directories + workspace;
        // Only the six-byte fragments survive into sorting.
        const uint64_t sorting = uint64_t(slabs(bound, storage_bins, 6, fragment_regions())) * slab_bytes
            + directory_bytes(6) + sort_budget();
        return std::max(matching, sorting) + uint64_t(lanes) * 65536 + (uint64_t{2} << 20);
    }
};

// A worker can receive fewer permits than it offered. Block sizes change at
// powers of two, so the largest allocation need not use the most lanes.
inline std::pair<unsigned, uint64_t> member_grant(unsigned k, unsigned threads, unsigned strength,
                                                  uint64_t bytes, bool dense = false)
{
    auto layout = [&](unsigned lanes) { return dense ? Layout::low_memory(lanes) : Layout(k, lanes); };
    const auto max_lanes = layout(threads).lanes;
    uint64_t peak = layout(1).peak_bytes(strength);
    for (unsigned n = 2; n <= max_lanes; ++n)
    {
        auto const next = std::max(peak, layout(n).peak_bytes(strength));
        if (next > bytes) return {n - 1, peak};
        peak = next;
    }
    return {dense ? max_lanes : threads, peak};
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
    const auto available = bytes - std::min(bytes, worker_overhead);
    auto grant = member_grant(k, threads, strength, available);
    // Keep the direct tables when the requested team fits. A smaller
    // table can preserve parallelism when a grant shrinks.
    if (plot_format::k28_layout(k) && (grant.second > available || grant.first < std::min(threads, Layout::dense_lanes))) {
        const auto smaller = member_grant(k, threads, strength, available, true);
        if (grant.second > available || smaller.first > grant.first) grant = smaller;
    }
    grant.second += worker_overhead;
    return grant;
}

inline uint64_t minimum_worker_bytes(unsigned k, unsigned strength)
{
    return worker_grant(k, strength, 1, 0).second;
}

namespace replay {

// A partial walk trades repeated generation for smaller live tables.
// Saved fragments share the slab budget. Keep directories, run counts,
// per-lane index and packing scratch outside it, as in Layout::peak_bytes.
struct Plan {
    unsigned passes, lanes;
    uint64_t table_bytes, workspace;
    constexpr uint64_t bytes() const { return table_bytes + workspace + worker_overhead; }
};

inline constexpr Plan three_pass{3, 16, uint64_t{2700} << 20, uint64_t{224} << 20};
// A narrower team leaves fewer partially filled blocks and needs less
// indexing scratch. Spend that space on the second half of the member.
inline constexpr Plan two_pass{2, 16, uint64_t{3104} << 20, uint64_t{224} << 20};
inline constexpr Plan wide_two_pass{2, Layout::dense_lanes, uint64_t{3136} << 20, uint64_t{288} << 20};
// A packed T1 can coexist with all four T2 sections before a full
// dense team fits. Restrict partly filled blocks and packing scratch
// when a full team would require a second walk.
inline constexpr Plan narrow_single_pass{1, 12, uint64_t{3392} << 20, uint64_t{200} << 20};
inline constexpr Plan single_pass{1, 16, uint64_t{3456} << 20, uint64_t{224} << 20};

inline bool supported(unsigned k, unsigned strength) { return plot_format::k28_layout(k) && supported_plot_strength(k, strength); }
inline Plan plan(uint64_t bytes, unsigned threads)
{
    if (bytes >= single_pass.bytes()) return single_pass;
    if (bytes >= narrow_single_pass.bytes()) return narrow_single_pass;
    if (bytes >= wide_two_pass.bytes() && threads > two_pass.lanes) return wide_two_pass;
    return bytes >= two_pass.bytes() ? two_pass : three_pass;
}

inline bool selected(unsigned k, unsigned strength, uint64_t bytes)
{
    return supported(k, strength) && bytes < minimum_worker_bytes(k, strength);
}

} // namespace replay

// Only windowed consumers can use replay. A raw member must still have
// enough room for all its sorted fragments at once.
inline std::pair<unsigned, uint64_t> streaming_grant(unsigned k, unsigned strength, unsigned threads, uint64_t bytes)
{
    const auto ordinary = worker_grant(k, strength, threads, bytes);
    if (!replay::supported(k, strength)) return ordinary;
    const auto plan = replay::plan(bytes, threads);
    const auto lanes = std::min(threads, plan.lanes);
    // Just above the dense minimum, packing T1 still lets a wider
    // team finish in one pass. Prefer ordinary tables on equal widths.
    if (ordinary.second <= bytes && ordinary.first >= lanes) return ordinary;
    return {bytes < plan.bytes() ? 1u : lanes, plan.bytes()};
}

inline uint64_t minimum_streaming_bytes(unsigned k, unsigned strength)
{
    return streaming_grant(k, strength, 1, 0).second;
}

// Use the selected worker grant here, after accounting for the memory
// that the caller needs alongside generation (e.g. assembly or transport).
inline unsigned generation_passes(unsigned k, unsigned strength, unsigned threads, uint64_t grant)
{
    return replay::selected(k, strength, grant) ? replay::plan(grant, threads).passes : 1u;
}

inline uint64_t minimum_single_pass_bytes(unsigned k, unsigned strength)
{
    auto const ordinary = minimum_worker_bytes(k, strength);
    return replay::supported(k, strength) ? std::min(ordinary, replay::narrow_single_pass.bytes()) : ordinary;
}

// Each observation is available host memory plus process RSS. The part of
// the initial observation outside the physical grant stays reserved.
inline uint64_t live_worker_budget(uint64_t physical, uint64_t ceiling, uint64_t initial, uint64_t current)
{
    uint64_t const reserved = initial - physical;
    return std::min(ceiling, current - std::min(current, reserved));
}

} // namespace pos2gpu::cpu
