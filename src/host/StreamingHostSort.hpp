// Host merge and partition passes for tables parked by the streaming SYCL tiers.
#pragma once

#include "gpu/XsCandidateGpu.hpp"
#include "host/GpuPipeline.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <future>
#include <span>
#include <vector>

namespace pos2gpu::detail {

// The caller occupies one lane. Futures join the other lanes on success and
// on exceptions before a phase returns its CPU grant or a spill window.
template<class Work>
void run_host_sort_lanes(unsigned lanes, Work const& work)
{
    std::vector<std::future<void>> workers;
    for (unsigned lane = 1; lane < lanes; ++lane)
        workers.emplace_back(std::async(std::launch::async, work, lane));
    work(0);
    for (auto& worker : workers) worker.get();
}

inline unsigned host_sort_lanes(GpuPipelineConfig const& cfg, uint64_t work)
{
    unsigned const limit = cfg.host_threads ? std::min(cfg.host_threads, 4u) : 4u;
    return unsigned(std::min<uint64_t>(work, limit));
}

// Each T1 section has a disjoint interval in every sorted Xs tile. Their
// lower bounds give its exact packed offset, including for empty sections.
template<size_t Boundaries>
void merge_xs_tiles(GpuPipelineConfig const& cfg, std::array<uint64_t, Boundaries> const& ends,
                    uint32_t const* keys, uint32_t const* values, XsCandidateGpu* packed,
                    std::span<uint64_t> section_starts)
{
    auto const sections = unsigned(section_starts.size() - 1);
    uint32_t const section_size = (uint32_t{1} << cfg.k) / sections;
    unsigned const lanes = host_sort_lanes(cfg, sections);
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    run_host_sort_lanes(lanes, [&](unsigned lane) {
        for (unsigned section = lane; section < sections; section += lanes) {
            std::array<uint64_t, Boundaries - 1> next, stop;
            std::array<uint32_t, Boundaries - 1> head;
            uint64_t out = 0, last_out = 0;
            for (size_t tile = 0; tile + 1 < ends.size(); ++tile) {
                auto const* begin = keys + ends[tile];
                auto const* end = keys + ends[tile + 1];
                auto const* first = std::lower_bound(begin, end, section * section_size);
                auto const* last = std::lower_bound(first, end, (section + 1) * section_size);
                out += first - begin;
                last_out += last - begin;
                next[tile] = first - keys;
                stop[tile] = last - keys;
                head[tile] = first != last ? *first : UINT32_MAX;  // outside the k-bit key space
            }
            section_starts[section] = out;
            while (out < last_out) {
                // min_element chooses the earlier tile for equal keys.
                auto const tile = std::min_element(head.begin(), head.end()) - head.begin();
                packed[out++] = {head[tile], values[next[tile]]};
                ++next[tile];
                head[tile] = next[tile] == stop[tile] ? UINT32_MAX : keys[next[tile]];
            }
        }
    });
    section_starts.back() = ends.back();
}

// Split every bucket into input-order ranges so its columns can scatter
// together without atomics. The cursor storage is independent of row count
// and of the number of spill windows read.
template<class LoadTile>
void partition_match_rows(GpuPipelineConfig const& cfg, std::span<uint32_t const> keys,
    uint32_t* part_keys, uint64_t* part_meta, uint32_t* part_xbits,
    std::span<uint32_t> starts, int shift, uint64_t tile_rows, LoadTile const& load_tile)
{
    unsigned const buckets = unsigned(starts.size() - 1);
    if (keys.empty()) {
        std::fill(starts.begin(), starts.end(), 0);
        return;
    }
    auto bucket = [&](uint32_t key) { return (key >> shift) & (buckets - 1); };
    unsigned const lanes = host_sort_lanes(cfg, tile_rows);
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    std::vector<uint32_t> cursors(size_t(lanes) * buckets);
    auto histogram = [&](uint64_t offset, uint64_t rows) {
        std::fill(cursors.begin(), cursors.end(), 0);
        run_host_sort_lanes(lanes, [&](unsigned lane) {
            auto* counts = cursors.data() + lane * buckets;
            auto const end = offset + rows * (lane + 1) / lanes;
            for (auto row = offset + rows * lane / lanes; row < end; ++row)
                ++counts[bucket(keys[row])];
        });
    };
    histogram(0, keys.size());
    uint32_t total = 0;
    for (unsigned b = 0; b < buckets; ++b) {
        starts[b] = total;
        for (unsigned lane = 0; lane < lanes; ++lane) total += cursors[lane * buckets + b];
    }
    starts.back() = total;
    std::vector<uint32_t> next(starts.begin(), starts.end() - 1);
    for (uint64_t offset = 0; offset < keys.size(); offset += tile_rows) {
        uint64_t const rows = std::min<uint64_t>(tile_rows, keys.size() - offset);
        if (lanes > 1) {
            // Resident columns reuse the whole-table histogram. For spill,
            // count just this tile's resident keys before using its windows.
            if (tile_rows < keys.size()) histogram(offset, rows);
            for (unsigned lane = 0; lane < lanes; ++lane)
                for (unsigned b = 0; b < buckets; ++b) {
                    auto& cursor = cursors[lane * buckets + b];
                    auto const count = cursor;
                    cursor = next[b];
                    next[b] += count;
                }
        }
        auto const columns = load_tile(offset, rows);
        run_host_sort_lanes(lanes, [&](unsigned lane) {
            auto* cursor = lanes == 1 ? next.data() : cursors.data() + lane * buckets;
            auto const end = rows * (lane + 1) / lanes;
            for (auto i = rows * lane / lanes; i < end; ++i) {
                uint32_t const key = keys[offset + i];
                uint32_t const dest = cursor[bucket(key)]++;
                part_keys[dest] = key;
                part_meta[dest] = columns.first[i];
                if (part_xbits) part_xbits[dest] = columns.second[i];
            }
        });
    }
}

} // namespace pos2gpu::detail
