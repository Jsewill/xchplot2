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
    unsigned const limit = cfg.host_threads ? std::min(cfg.host_threads, cfg.k == 28 ? 16u : 8u) : 4u;
    return unsigned(std::min<uint64_t>(work, limit));
}

// Give each GPU run a disjoint range of fragment keys. Count first:
// if a range exceeds its tile, the unmodified input can still use the
// fixed-size runs and the general merge. Only retired host tables are used.
inline bool partition_fragments(GpuPipelineConfig const& cfg, uint64_t const* input, uint64_t count,
                                uint64_t* output, std::span<uint64_t> ends, uint64_t limit)
{
    if (!count || !input || !output || input == output || (ends.size() != 3 && ends.size() != 5))
        return false;
    auto lanes = host_sort_lanes(cfg, count);
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    auto const ranges = unsigned(ends.size() - 1);
    unsigned const shift = 2 * cfg.k - (ranges == 4 ? 2 : 1);
    struct alignas(64) Offsets { uint64_t next[4]; };
    std::vector<Offsets> offsets(lanes);
    auto visit = [&](unsigned lane, auto emit) {
        auto* cursor = offsets[lane].next;
        auto const end = count * (lane + 1) / lanes;
        for (auto i = count * lane / lanes; i < end; ++i) {
            auto const key = input[i];
            emit(key, cursor[(key >> shift) & (ranges - 1)]++);
        }
    };
    run_host_sort_lanes(lanes, [&](unsigned lane) {
        visit(lane, [](uint64_t, uint64_t) {});
    });
    uint64_t total = 0;
    ends[0] = 0;
    for (unsigned r = 0; r < ranges; ++r) {
        for (unsigned lane = 0; lane < lanes; ++lane) {
            auto& next = offsets[lane].next[r];
            auto const size = next;
            next = total;
            total += size;
        }
        if (total - ends[r] > limit) return false;
        ends[r + 1] = total;
    }
    run_host_sort_lanes(lanes, [&](unsigned lane) {
        visit(lane, [&](uint64_t key, uint64_t index) { output[index] = key; });
    });
    return true;
}

// Merge two or four sorted runs. The streaming tiers can reuse a retired
// table as workspace. Other callers keep the in-place merge.
inline void merge_fragment_runs(GpuPipelineConfig const& cfg, uint64_t* output, uint64_t* metadata,
                                std::span<uint64_t const> ends)
{
    auto const count = ends.back();
    if (!count) return;
    auto lanes = host_sort_lanes(cfg, metadata ? count : 2);
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    auto const middle = ends[ends.size() / 2];
    if (!metadata) {
        if (lanes == 1) {
            // Keep temporary storage bounded by one tile on a single CPU lane.
            for (size_t i = 2; i < ends.size(); ++i)
                std::inplace_merge(output, output + ends[i - 1], output + ends[i]);
            return;
        }
        if (ends.size() == 5) {
            run_host_sort_lanes(2, [&](unsigned lane) {
                auto const i = 2 * lane;
                std::inplace_merge(output + ends[i], output + ends[i + 1], output + ends[i + 2]);
            });
        }
        if (!middle || middle == count) return;
        // Rotate the two inner ranges to make disjoint merges. lower_bound
        // keeps equal left entries first. Neither lane needs a second table.
        auto* first_cut = output + middle / 2;
        auto* second_cut = std::lower_bound(output + middle, output + count, *first_cut);
        auto* split = std::rotate(first_cut, output + middle, second_cut);
        run_host_sort_lanes(2, [&](unsigned lane) {
            if (lane == 0) std::inplace_merge(output, first_cut, split);
            else std::inplace_merge(split, second_cut, output + count);
        });
        return;
    }

    // Split each pair at the same key boundaries. All granted lanes can
    // work on both passes, and equal fragments stay in the same lane.
    auto merge_pair = [&](uint64_t const* src, uint64_t* dst, uint64_t first, uint64_t mid,
                          uint64_t last, unsigned lane) {
        auto cut = [&](uint64_t begin, uint64_t end, unsigned boundary) {
            if (!boundary) return begin;
            if (boundary == lanes) return end;
            auto const key = (uint64_t{1} << (2 * cfg.k)) * boundary / lanes;
            return uint64_t(std::lower_bound(src + begin, src + end, key) - src);
        };
        auto const a = cut(first, mid, lane), b = cut(mid, last, lane);
        std::merge(src + a, src + cut(first, mid, lane + 1), src + b, src + cut(mid, last, lane + 1),
                   dst + a + (b - mid));
    };
    if (ends.size() == 5) {
        run_host_sort_lanes(lanes, [&](unsigned lane) {
            merge_pair(output, metadata, 0, ends[1], middle, lane);
            merge_pair(output, metadata, middle, ends[3], count, lane);
        });
    } else {
        std::copy_n(output, count, metadata);
    }
    run_host_sort_lanes(lanes, [&](unsigned lane) {
        merge_pair(metadata, output, 0, middle, count, lane);
    });
}

// Each T1 section has a disjoint interval in every sorted Xs tile. Their
// lower bounds give its exact packed offset, including for empty sections.
template<size_t Boundaries>
void merge_xs_tiles(GpuPipelineConfig const& cfg, std::array<uint64_t, Boundaries> const& ends,
                    uint32_t const* keys, uint32_t const* values, XsCandidateGpu* packed,
                    std::span<uint64_t> section_starts)
{
    auto const sections = unsigned(section_starts.size() - 1);
    // k28 has four sections. Subdivide each by key so a larger CPU grant
    // can help without splitting equal-key runs or changing section offsets.
    unsigned lanes = host_sort_lanes(cfg, 4 * sections);
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    unsigned const parts = lanes > 2 * sections ? 4 : lanes > sections ? 2 : 1;
    unsigned const slices = parts * sections;
    uint32_t const slice_size = (uint32_t{1} << cfg.k) / slices;
    run_host_sort_lanes(lanes, [&](unsigned lane) {
        for (unsigned slice = lane; slice < slices; slice += lanes) {
            std::array<uint64_t, Boundaries - 1> next, stop;
            std::array<uint32_t, Boundaries - 1> head;
            uint64_t out = 0, last_out = 0;
            for (size_t tile = 0; tile + 1 < ends.size(); ++tile) {
                auto const* begin = keys + ends[tile];
                auto const* end = keys + ends[tile + 1];
                auto const* first = std::lower_bound(begin, end, slice * slice_size);
                auto const* last = std::lower_bound(first, end, (slice + 1) * slice_size);
                out += first - begin;
                last_out += last - begin;
                next[tile] = first - keys;
                stop[tile] = last - keys;
                head[tile] = first != last ? *first : UINT32_MAX;  // outside the k-bit key space
            }
            if (slice % parts == 0) section_starts[slice / parts] = out;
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
    unsigned lanes = host_sort_lanes(cfg, tile_rows);
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    // Adjacent lanes update their counters on every row. Keep them a
    // cache line apart even when the allocation itself is unaligned.
    size_t const stride = buckets + 64 / sizeof(uint32_t);
    std::vector<uint32_t> cursors(lanes * stride);
    auto histogram = [&](uint64_t offset, uint64_t rows) {
        std::fill(cursors.begin(), cursors.end(), 0);
        run_host_sort_lanes(lanes, [&](unsigned lane) {
            auto* counts = cursors.data() + lane * stride;
            auto const end = offset + rows * (lane + 1) / lanes;
            for (auto row = offset + rows * lane / lanes; row < end; ++row)
                ++counts[bucket(keys[row])];
        });
    };
    histogram(0, keys.size());
    uint32_t total = 0;
    for (unsigned b = 0; b < buckets; ++b) {
        starts[b] = total;
        for (unsigned lane = 0; lane < lanes; ++lane) total += cursors[lane * stride + b];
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
                    auto& cursor = cursors[lane * stride + b];
                    auto const count = cursor;
                    cursor = next[b];
                    next[b] += count;
                }
        }
        auto const columns = load_tile(offset, rows);
        run_host_sort_lanes(lanes, [&](unsigned lane) {
            auto* cursor = lanes == 1 ? next.data() : cursors.data() + lane * stride;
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
