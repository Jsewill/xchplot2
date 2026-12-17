// GpuPipeline.hpp — host-only API for running the full Xs → T1 → T2 → T3
// pipeline on the GPU. Returns the sorted ProofFragment stream that
// PlotFile::writeData expects.
//
// Two entry points:
//   run_gpu_pipeline(cfg)        — allocates all device buffers per call.
//                                  Simplest for one-shot plotting.
//   run_gpu_pipeline(cfg, pool)  — reuses caller-owned buffers. Use for
//                                  batch plotting to amortise the ~2.4 s
//                                  of cudaMalloc / cudaMallocHost overhead
//                                  across all plots.
//
// Implementation in src/host/GpuPipeline.cu (CUDA TU). This header is
// intentionally CUDA-free so plain .cpp consumers (GpuPlotter.cpp,
// xchplot2/main.cpp) can include it without dragging in nvcc.

#pragma once

#include "gpu/AsyncErrorLog.hpp"
#include "host/ResidentSizing.hpp"

#include <algorithm>
#include <array>
#include <future>
#include <functional>
#include <memory>
#include <optional>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pos2gpu {

struct GpuBufferPool;

struct GpuPipelineConfig {
    std::array<uint8_t, 32> plot_id{};
    int k = 28;
    int strength = 2;
    bool testnet = false;
    bool profile = false;   // print per-phase cudaEvent timing breakdown to stderr
    unsigned host_threads = 0;
    // The scheduler can reduce the requested lane count before work is split.
    std::function<std::shared_ptr<void>(unsigned&)> reserve_host_threads;
};

namespace detail {
template<class Run>
void run_merge_jobs(unsigned jobs, unsigned lanes, Run const& run)
{
    for (unsigned first = 0; first < jobs; first += lanes) {
        std::vector<std::future<void>> workers;
        for (unsigned i = first + 1; i < std::min(first + lanes, jobs); ++i)
            workers.emplace_back(std::async(std::launch::async, run, i));
        run(first);
        for (auto& worker : workers) worker.get();
    }
}

// Native streaming sorts merge disjoint runs at each level. A producer's
// caller participates in the grant and every spawned merge finishes before
// any callback error or permit release can expose its buffers to another job.
template<class Merge>
void parallel_merge_tree(GpuPipelineConfig const& cfg, int n_tiles, unsigned final_lanes, Merge const& merge)
{
    for (int width = 1; width < n_tiles; width *= 2) {
        unsigned const runs = unsigned((n_tiles - 1 + width) / (2 * width));
        bool const final = 2 * width >= n_tiles;
        unsigned const wanted = final ? final_lanes : runs;
        unsigned lanes = cfg.host_threads ? std::min(cfg.host_threads, wanted) : wanted;
        auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
        run_merge_jobs(runs, lanes, [&](unsigned i) {
            int const left = int(i) * 2 * width;
            merge(left, left + width, std::min(left + 2 * width, n_tiles), final ? lanes : 1u);
        });
    }
}

template<class Merge>
void parallel_merge_tree(GpuPipelineConfig const& cfg, int n_tiles,
                         std::vector<uint64_t> const& ends, Merge const& merge)
{
    parallel_merge_tree(cfg, n_tiles, 1, [&](int first, int mid, int last, unsigned) {
        merge(ends[first], ends[mid], ends[last]);
    });
}

// Sorted key/value tiles share the same stable merge tree. The final writer
// may reuse both input columns because its two runs live in separate storage.
template<class Write>
void merge_pair_tiles(GpuPipelineConfig const& cfg, std::vector<uint64_t> const& ends,
                      uint32_t* keys, uint32_t* values, Write const& write_final)
{
    int const tiles = static_cast<int>(ends.size()) - 1;
    uint64_t const count = ends.back();
    auto sorted_keys = std::make_unique_for_overwrite<uint32_t[]>(count);
    auto sorted_values = std::make_unique_for_overwrite<uint32_t[]>(count);
    unsigned const ranges = unsigned(std::max<uint64_t>(1, std::min<uint64_t>(tiles, count)));
    parallel_merge_tree(cfg, tiles, ranges, [&](int first_tile, int mid_tile, int last_tile, unsigned lanes) {
        bool const final = first_tile == 0 && last_tile == tiles;
        uint64_t const first = ends[first_tile], mid = ends[mid_tile], last = ends[last_tile];
        auto merge = [](uint32_t const* in_keys, uint32_t const* in_values, uint64_t left, uint64_t left_end,
                        uint64_t right, uint64_t right_end, uint64_t pos, auto const& write) {
            while (left < left_end && right < right_end) {
                uint64_t const from = in_keys[left] <= in_keys[right] ? left++ : right++;
                write(pos++, in_keys[from], in_values[from]);
            }
            while (left < left_end) {
                write(pos++, in_keys[left], in_values[left]);
                ++left;
            }
            while (right < right_end) {
                write(pos++, in_keys[right], in_values[right]);
                ++right;
            }
        };
        // A single tile lives in the input columns. A merged run lives in
        // the temporary columns. Four tiles need no intermediate copies.
        auto prepare = [&](int begin, int end) {
            auto const first = ends[begin], last = ends[end];
            if (final && end - begin == 1) {
                std::copy(keys + first, keys + last, sorted_keys.get() + first);
                std::copy(values + first, values + last, sorted_values.get() + first);
            } else if (!final && end - begin > 1) {
                std::copy(sorted_keys.get() + first, sorted_keys.get() + last, keys + first);
                std::copy(sorted_values.get() + first, sorted_values.get() + last, values + first);
            }
        };
        prepare(first_tile, mid_tile);
        prepare(mid_tile, last_tile);
        if (final) {
            // At each output boundary take the largest left prefix whose
            // last key is <= the first remaining right key. Equal keys keep
            // their original order even when a tie spans several workers.
            auto left_prefix = [&](uint64_t rank) {
                uint64_t const right_size = last - mid;
                uint64_t lo = rank > right_size ? rank - right_size : 0;
                uint64_t hi = std::min(rank, mid - first);
                while (lo < hi) {
                    uint64_t const i = lo + (hi - lo + 1) / 2;
                    uint64_t const j = rank - i;
                    if (j < right_size && sorted_keys[first + i - 1] > sorted_keys[mid + j]) hi = i - 1;
                    else lo = i;
                }
                return lo;
            };
            run_merge_jobs(lanes, lanes, [&](unsigned lane) {
                uint64_t const begin = (last - first) * lane / lanes;
                uint64_t const end = (last - first) * (lane + 1) / lanes;
                auto const a = left_prefix(begin), b = left_prefix(end);
                merge(sorted_keys.get(), sorted_values.get(), first + a, first + b,
                    mid + begin - a, mid + end - b, first + begin, write_final);
            });
        } else {
            merge(keys, values, first, mid, mid, last, first, [&](uint64_t pos, uint32_t key, uint32_t x) {
                sorted_keys[pos] = key;
                sorted_values[pos] = x;
            });
        }
    });
}

inline void merge_pair_tiles(GpuPipelineConfig const& cfg, std::vector<uint64_t> const& ends,
                             uint32_t* keys, uint32_t* values)
{
    merge_pair_tiles(cfg, ends, keys, values, [&](uint64_t pos, uint32_t key, uint32_t value) {
        keys[pos] = key;
        values[pos] = value;
    });
}

inline unsigned host_sort_lanes(GpuPipelineConfig const& cfg, uint64_t work)
{
    unsigned const limit = cfg.host_threads ? std::min(cfg.host_threads, cfg.k == 28 ? 16u : 8u) : 4u;
    return unsigned(std::min<uint64_t>(work, limit));
}

// The host columns have already been produced in match order. Each
// lane owns a consecutive range, so concatenating the per-bucket ranges
// preserves that order, including when keys repeat across lane boundaries.
inline void partition_match_rows(GpuPipelineConfig const& cfg, std::span<uint32_t const> keys,
    uint64_t const* meta, uint32_t const* xbits, uint32_t* part_keys, uint64_t* part_meta,
    uint32_t* part_xbits, std::span<uint32_t> starts, unsigned shift)
{
    auto const buckets = unsigned(starts.size() - 1);
    unsigned lanes = host_sort_lanes(cfg, std::max<size_t>(1, keys.size()));
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    // Keep each lane's hot counters a cache line away from its neighbors.
    size_t const stride = buckets + 64 / sizeof(uint32_t);
    std::vector<uint32_t> offsets(lanes * stride);
    auto range = [&](unsigned lane, auto visit) {
        auto* cursor = offsets.data() + lane * stride;
        auto const end = keys.size() * (lane + 1) / lanes;
        for (size_t i = keys.size() * lane / lanes; i < end; ++i)
            visit(i, cursor[(keys[i] >> shift) & (buckets - 1)]++);
    };
    run_merge_jobs(lanes, lanes, [&](unsigned lane) {
        range(lane, [](size_t, uint32_t) {});
    });
    uint32_t total = 0;
    for (unsigned b = 0; b < buckets; ++b) {
        starts[b] = total;
        for (unsigned lane = 0; lane < lanes; ++lane) {
            auto& cursor = offsets[lane * stride + b];
            auto const count = cursor;
            cursor = total;
            total += count;
        }
    }
    starts.back() = total;
    run_merge_jobs(lanes, lanes, [&](unsigned lane) {
        range(lane, [&](size_t i, uint32_t dest) {
            part_keys[dest] = keys[i];
            part_meta[dest] = meta[i];
            if (part_xbits) part_xbits[dest] = xbits[i];
        });
    });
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
    run_merge_jobs(lanes, lanes, [&](unsigned lane) {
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
    run_merge_jobs(lanes, lanes, [&](unsigned lane) {
        visit(lane, [&](uint64_t key, uint64_t index) { output[index] = key; });
    });
    return true;
}

// Each T1 section has a disjoint interval in every sorted Xs tile. Their
// lower bounds give its exact packed offset, including for empty sections.
template<class Row>
void pack_xs_tiles(GpuPipelineConfig const& cfg, std::vector<uint64_t> const& ends,
                    uint32_t const* keys, uint32_t const* values, Row* packed,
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
    run_merge_jobs(lanes, lanes, [&](unsigned lane) {
        for (unsigned slice = lane; slice < slices; slice += lanes) {
            std::array<uint64_t, 4> next, stop;
            std::array<uint32_t, 4> head;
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

template<class Row>
void merge_xs_tiles(GpuPipelineConfig const& cfg, std::vector<uint64_t> const& ends,
                    uint32_t* keys, uint32_t* values, Row* packed,
                    std::span<uint64_t> section_starts)
{
    // Tiny and Pinned have a separate packed destination. Read the
    // four sorted inputs once, without allocating two extra columns.
    // Minimal packs over its input and needs the stable merge tree.
    if (!section_starts.empty() && ends.size() == 5) {
        pack_xs_tiles(cfg, ends, keys, values, packed, section_starts);
        return;
    }
    merge_pair_tiles(cfg, ends, keys, values, [&](uint64_t pos, uint32_t key, uint32_t x) {
        packed[pos] = {key, x};
    });
    if (!section_starts.empty()) {
        uint64_t const count = ends.back();
        // Tiny loads each section from the packed host rows for T1.
        auto const sections = section_starts.size() - 1;
        uint32_t const section_size = (uint32_t{1} << cfg.k) / sections;
        section_starts.front() = 0;
        for (size_t s = 1; s < sections; ++s) {
            auto const* first = std::lower_bound(packed, packed + count, s * section_size,
                [](Row const& xs, uint32_t key) { return xs.match_info < key; });
            section_starts[s] = first - packed;
        }
        section_starts.back() = count;
    }
}

inline void merge_fragment_runs(GpuPipelineConfig const& cfg, uint64_t* host_fragments,
                                std::vector<uint64_t> const& ends, uint64_t* workspace = nullptr)
{
    auto const tiles = int(ends.size() - 1);
    if (tiles == 4 && workspace && ends.back()) {
        auto const count = ends.back();
        auto const middle = ends[2];
        auto lanes = host_sort_lanes(cfg, count);
        auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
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
        run_merge_jobs(lanes, lanes, [&](unsigned lane) {
            merge_pair(host_fragments, workspace, 0, ends[1], middle, lane);
            merge_pair(host_fragments, workspace, middle, ends[3], count, lane);
        });
        run_merge_jobs(lanes, lanes, [&](unsigned lane) {
            merge_pair(workspace, host_fragments, 0, middle, count, lane);
        });
        return;
    }
    auto merge = [&](uint64_t left, uint64_t mid, uint64_t right) {
        std::inplace_merge(host_fragments + left, host_fragments + mid, host_fragments + right);
    };
    if (tiles != 4 || cfg.host_threads == 1) {
        parallel_merge_tree(cfg, tiles, ends, merge);
        return;
    }
    // The two disjoint first-level merges and the two pieces of the
    // final merge share one two-lane grant. Both final temporary buffers
    // together are at most the size of the serial merge's smaller run.
    unsigned lanes = 2;
    auto permit = cfg.reserve_host_threads ? cfg.reserve_host_threads(lanes) : nullptr;
    if (lanes == 1) {
        merge(ends[0], ends[1], ends[2]);
        merge(ends[2], ends[3], ends[4]);
        merge(ends[0], ends[2], ends[4]);
        return;
    }
    auto pair = std::async(std::launch::async, merge, ends[0], ends[1], ends[2]);
    merge(ends[2], ends[3], ends[4]);
    pair.get();
    auto* const middle = host_fragments + ends[2];
    auto* const last = host_fragments + ends[4];
    if (host_fragments == middle || middle == last) return;

    // Keep equal keys from the earlier run first across the partition.
    auto* const first_cut = host_fragments + (middle - host_fragments) / 2;
    auto* const second_cut = std::lower_bound(middle, last, *first_cut);
    auto* const new_middle = std::rotate(first_cut, middle, second_cut);
    auto left = std::async(std::launch::async, [=] {
        std::inplace_merge(host_fragments, first_cut, new_middle);
    });
    std::inplace_merge(new_middle, second_cut, last);
    left.get();
}
} // namespace detail

// T3 fragment ownership depends on which overload produced this result.
//   run_gpu_pipeline(cfg)                        — t3_fragments_storage owns.
//   run_gpu_pipeline(cfg, pool, pinned_index)    — external_fragments_ptr
//       borrows pool.h_pinned_t3[pinned_index]; valid until producer reuses
//       that pinned slot for a subsequent plot.
// Consumers should prefer fragments() which hides the distinction.
struct GpuPipelineResult {
    std::vector<uint64_t> t3_fragments_storage;          // one-shot path
    uint64_t const*       external_fragments_ptr   = nullptr;  // pool path
    size_t                external_fragments_count = 0;

    std::span<uint64_t const> fragments() const noexcept
    {
        if (!t3_fragments_storage.empty()) {
            return {t3_fragments_storage.data(), t3_fragments_storage.size()};
        }
        return {external_fragments_ptr, external_fragments_count};
    }

    uint64_t t1_count = 0;
    uint64_t t2_count = 0;
    uint64_t t3_count = 0;

    // When the pool path overlaps D2H with the next plot, the producer
    // returns before the copy drains. Opaque cudaEvent_t (void* so this
    // header stays CUDA-free); consumer must call wait_pipeline_d2h()
    // before reading fragments(). Null when overlap is off / one-shot.
    void* d2h_done_event = nullptr;

    // Peak optional match storage beyond the admitted streaming tier.
    uint64_t match_extra_bytes = 0;

    // Time and traffic in the spill engine during this generation.
    uint64_t spill_bytes = 0;
    double spill_busy_seconds = 0, spill_wait_seconds = 0;
};

// A Tiny T2 bucket can exceed its device staging estimate. Treat an
// overflowing count as a lower bound and retry into the remaining host output.
template<class Match, class Copy>
uint64_t collect_match_bucket(uint64_t staging_capacity, uint64_t remaining, Match match, Copy copy)
{
    auto const count = match(false, staging_capacity);
    if (count > remaining) throw std::runtime_error("GPU match exceeds remaining plot capacity");
    if (count <= staging_capacity) {
        copy(count);
        return count;
    }
    auto const direct_count = match(true, remaining);
    if (direct_count > remaining || direct_count < count)
        throw std::runtime_error("GPU match retry returned an invalid row count");
    return direct_count;
}

// Block until a pipeline result's overlapped D2H has landed in the
// pinned slot. No-op when d2h_done_event is null.
void wait_pipeline_d2h(GpuPipelineResult const& result);

// Optional bounded handoff for consumers that retain a compact representation.
// The caller owns a pinned transfer allocation and consumes each tile
// synchronously before its window is reused. Device drains split the allocation
// into alternating windows so the next transfer can overlap CPU consumption.
// Host-sort tiers can lend their merged spans directly.
// Tiles arrive in canonical fragment order;
// total_count is constant across callbacks, including an empty callback when no
// fragments were produced. Exceptions from consume propagate to the caller.
// Sink overloads return counts only: result.fragments() is empty. Existing
// host-sort tiers still need their full-size merge buffer internally. Streaming
// sink calls must not stop at an intermediate table boundary.
struct GpuFragmentSink {
    std::span<uint64_t> pinned_window;
    void* context = nullptr;
    void (*consume)(void* context, std::span<uint64_t const> tile,
                    uint64_t total_count) = nullptr;

    // A synchronous consumer of a complete device sort may use the retired
    // radix buffer as scratch. Source and scratch are valid until it returns.
    void (*consume_device)(void* context, std::span<uint64_t const> sorted,
                           std::span<uint64_t> scratch) = nullptr;

    void validate(bool allow_device_consumer = false) const
    {
        if (pinned_window.empty() || !pinned_window.data() || (!consume && !(allow_device_consumer && consume_device)))
            throw std::invalid_argument("GPU fragment sink requires a pinned window and consumer");
    }

    void drain_device(std::span<uint64_t> sorted, size_t count, std::span<uint64_t> alternate) const
    {
        validate(true);
        if (!consume_device || count > sorted.size())
            throw std::logic_error("invalid sorted device fragment handoff");
        auto const words = (pinned_window.size() + 1) / 2;
        // Native radix may finish in the full-capacity input with a short
        // alternate. Its unused tail then covers the same bounded workspace.
        if (alternate.size() < words) alternate = sorted.subspan(count);
        if (alternate.size() < words)
            throw std::logic_error("GPU compact workspace exceeds the retired sort storage");
        check_gpu_output();
        consume_device(context, sorted.first(count), alternate.first(words));
    }

    // The transfer operation fills a window slice from the given source offset
    // and finishes before returning. Kept host-only so the bounded handoff and
    // exception boundary can be checked without a GPU runtime.
    template <typename Transfer>
    void drain(uint64_t count, Transfer&& transfer) const
    {
        validate();
        if (count == 0)
        {
            consume(context, {}, 0);
            return;
        }
        for (uint64_t offset = 0; offset < count;)
        {
            auto const remaining = count - offset;
            auto const size = remaining < pinned_window.size() ? remaining : pinned_window.size();
            auto const tile = pinned_window.first(size);
            transfer(tile, offset);
            check_gpu_output();
            consume(context, tile, count);
            offset += size;
        }
    }

    // A completed host merge owns these spans until the synchronous consumer
    // returns. Keep the same tile bound without copying into a DMA window.
    void drain_host(std::span<uint64_t const> fragments) const
    {
        validate();
        auto const count = fragments.size();
        do {
            check_gpu_output();
            auto const tile = fragments.first(std::min(fragments.size(), pinned_window.size()));
            consume(context, tile, count);
            fragments = fragments.subspan(tile.size());
        } while (!fragments.empty());
    }

    // Submit returns an event with wait_and_throw(). Drain must complete every
    // submitted transfer, including one whose submission throws before returning
    // its event. These small operations keep the ownership protocol host-testable.
    // Only one copy is in flight: wait for this tile, submit the next into the
    // other window, then consume this tile before its window can be reused.
    template <typename Submit, typename Drain>
    void drain_overlapped(uint64_t count, Submit&& submit, Drain&& drain_pending) const
    {
        validate();
        try
        {
            if (pinned_window.size() < 2)
            {
                drain(count, [&](std::span<uint64_t> tile, uint64_t offset)
                { submit(tile, offset).wait_and_throw(); });
                return;
            }
            if (count == 0)
            {
                consume(context, {}, 0);
                return;
            }
            auto const first = pinned_window.size() / 2;
            std::array<std::span<uint64_t>, 2> const windows{
                pinned_window.first(first), pinned_window.subspan(first)};
            auto tile_at = [&](unsigned slot, uint64_t offset)
            {
                auto const remaining = count - offset;
                return windows[slot].first(remaining < windows[slot].size() ? remaining : windows[slot].size());
            };
            using Event = decltype(submit(std::span<uint64_t>{}, uint64_t{}));
            std::optional<Event> pending;
            uint64_t offset = 0;
            unsigned slot = 0;
            auto current = tile_at(slot, offset);
            pending.emplace(submit(current, offset));
            for (;;)
            {
                pending->wait_and_throw();
                check_gpu_output();
                pending.reset();
                offset += current.size();
                auto next = offset < count ? tile_at(slot ^ 1, offset) : std::span<uint64_t>{};
                if (!next.empty()) pending.emplace(submit(next, offset));
                consume(context, current, count);
                if (!pending) break;
                current = next;
                slot ^= 1;
            }
        }
        catch (...)
        {
            // Keep the original callback/submission/event error, but finish any
            // queued copy before its source or destination can leave this scope.
            try { drain_pending(); } catch (...) {}
            throw;
        }
    }
};

// Independent device destination for a pooled producer whose prior output is
// still being drained. acquire runs once immediately before final T3 sort; it
// must finish the destination's previous consumer before returning. The caller
// owns this non-aliasing device allocation and its VRAM admission. The pipeline
// finishes every write before returning counts, with no host fragments. A later
// pipeline may reuse its pool while the caller drains this destination.
struct GpuDeviceFragmentOutput {
    void* context = nullptr;
    std::span<uint64_t> (*acquire)(void* context, uint64_t count) = nullptr;
    // Optional pinned word reserved for the generating thread alone.
    uint64_t* pinned_count = nullptr;

    void validate() const
    {
        if (!acquire)
            throw std::invalid_argument("GPU device output requires a destination callback");
    }
    std::span<uint64_t> destination(uint64_t count) const
    {
        validate();
        auto const result = acquire(context, count);
        if (!result.data() || result.size() < count)
            throw std::runtime_error("GPU device output destination is smaller than the fragment count");
        return result.first(count);
    }
};

// One-shot path: allocates a transient pool, runs the pipeline, then copies
// the pinned T3 fragments into t3_fragments_storage so the result is
// self-contained after the pool is destroyed.
//
// If the pool exceeds device headroom, select the first streaming tier that
// fits the same VRAM limit and margin used by batch plotting.
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg);

// Batch path: runs the pipeline writing D2H into pool.h_pinned_t3[pinned_index]
// and returns a borrowing result. The consumer must process the fragments
// before the producer reuses the same pinned_index for a future plot.
//
// `pool` must have been sized with the same (k, strength, testnet) as cfg —
// otherwise throws.
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg,
                                   GpuBufferPool& pool,
                                   int pinned_index, std::function<void()> const& acquire_pinned = {});
// Choose a reusable pool slot at the final D2H, after submitting the device sort.
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   std::function<int()> const& acquire_pinned);
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   GpuFragmentSink const& sink);
GpuPipelineResult run_gpu_pipeline(GpuPipelineConfig const& cfg, GpuBufferPool& pool,
                                   GpuDeviceFragmentOutput const& output);

// Streaming allocates each phase within its tier's device budget. A one-shot
// caller receives an owning vector. A caller-supplied output slot receives the
// sorted fragments directly and remains borrowed until the consumer finishes.
// Minimal and Tiny merge their sorted device tiles in host memory.
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg);
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             uint64_t* pinned_dst,
                                             size_t    pinned_capacity);

// Tiered streaming — "compact" variant for low-VRAM cards.
//
// The plain streaming path above has a peak of ~7290 MB at k=28 (T2
// sort + T2 match dominate). 6 GB cards and tight 8 GB cards can't fit
// that. Populating a StreamingPinnedScratch and passing it to the
// overload below triggers park-and-rehydrate of the big d_t1_meta /
// d_t2_meta / d_t2_xbits / *_keys_merged buffers across their idle
// windows — drops overall peak to ~5200 MB at k=28 at the cost of
// ~1-2 s/plot of PCIe round-trips.
//
// Any field left nullptr makes the pipeline keep that buffer on device
// (plain behavior for that buffer). Populating all fields gives the
// full compact path. BatchPlotter picks the tier based on free VRAM at
// batch start.
//
// Lifetime-disjoint sharing: h_meta (cap*u64) is reused for t1_meta
// then t2_meta; h_keys_merged (cap*u32) is reused for t1 then t2.
struct StreamingPinnedScratch {
    uint64_t* h_meta         = nullptr;  // parks t1_meta, then t2_meta, then t3 accumulator
    uint32_t* h_keys_merged  = nullptr;  // parks t1_keys_merged, then t2_keys_merged
    uint32_t* h_t2_xbits     = nullptr;  // parks t2_xbits
    // Tiny needs separate output while matching reads the previous table.
    // Minimal can alias h_stage_meta to the retired key and x-bit columns
    // for T3. Staged callers may leave these null for per-call storage.
    uint64_t* h_stage_meta   = nullptr;
    bool reuse_fragment_storage = false;
    pos2gpu::resident::Workspace packed_workspace = {};
    // The batch writer can borrow one full metadata table under RAM pressure.
    bool share_writer_slot = false;
    uint64_t* shared_output() const
    {
        return packed_workspace && tiny_mode ? h_stage_meta : h_meta;
    }
    uint32_t* h_stage_keys   = nullptr;
    uint32_t* h_stage_xbits  = nullptr;
    // Staging counts must be powers of two up to the bucket count.
    // NativeStreamingWorkspace selects the counts for each tier.
    int t2_tile_count = 2;
    // T3 match staging tile count. After T2-match got tiled, T3 match
    // became the new overall pipeline peak (d_t2_meta_sorted +
    // d_t2_xbits_sorted + d_t2_keys_merged + d_t3 ≈ 6240 MiB at k=28).
    // Setting t3_tile_count >= 2 emits T3 into a cap/N device staging
    // buffer and accumulates into h_meta (reused as the T3 host
    // accumulator — its T2 meta park lifetime ended at the gather phase
    // above, so the buffer is dead by T3 match entry). Default 1 = no
    // tiling (original single-shot kernel call). Must be a power of 2
    // in [1, t3_num_buckets] — at k=28 strength=2 that's [1, 16]; the
    // staging path (>= 2) requires h_meta to be non-null.
    int t3_tile_count = 1;
    // T1 / T2 sort gather tile count. When >= 2 the sort phase emits
    // the merged-key + permuted-meta gather output in N tiles, D2H'ing
    // each tile to host pinned (h_meta / h_keys_merged) so the cap-sized
    // sorted_meta never has to be alive on device in full. Re-hydrated
    // before the next match phase via H2D from the host accumulator.
    // Minimal uses at least eight metadata tiles at k28, limiting the
    // gather to 3380 MiB plus offsets and the counter. The radix sort
    // can still use four runs. Default 1 disables tiling.
    int gather_tile_count = 1;
    // Minimal keeps T2 metadata on the host and loads a section pair
    // at a time. Set to the number of sections to enable input slicing,
    // or 1 to disable it. Sliced T3 stages its own output independently
    // of t3_tile_count, in two tiles per section at k28 and one otherwise.
    int t3_input_slice_count = 1;
    // Tiny keeps sorted metadata on the host and loads the matching slices
    // for each bucket. T3 writes directly into its pinned host accumulator.
    // The final radix sort uploads one tile at a time and merges the runs on the host.
    bool tiny_mode = false;

    // Staged plotting hands the sorted columns and their exact counts to the
    // next CUDA device. Tiny and Minimal already materialize these columns.
    bool stop_after_t1_sort = false, start_at_t2_match = false;
    bool stop_after_t2_sort = false, start_at_t3_match = false;
    uint64_t t1_count_in = 0, t2_count_in = 0;
    // Optional receiver-device destinations for the T2 boundary. The ordinary
    // h_meta and h_t2_xbits remain portable host scratch for the producer.
    int peer_device = -1;
    uint64_t* peer_t2_meta = nullptr;
    uint32_t* peer_t2_xbits = nullptr;
    // Expected logical peak for the optional regression assertion. Zero skips
    // that assertion; allocation admission still derives its cap from the tier.
    uint64_t expected_peak_bytes = 0;
    // Bytes granted to this producer, including the CUDA safety margin. Zero is automatic.
    uint64_t device_limit = 0;
    // A compute worker can credit its own retained device allocations only.
    // Use exact allocations for isolated grants, outside the process-wide cache.
    bool use_shared_device_pool = true;

    // ---- Host-RAM disk-offload (see host/SpillEngine.hpp) ----
    //
    // Which full-cap host tables to redirect to a temp dir instead of pinned
    // RAM. All false (the default) is no spill and is byte-identical to the
    // historical all-pinned path.
    //
    // Only h_t2_xbits so far, and only in Compact, which is a deliberate floor
    // rather than a stopping point:
    //
    //   - h_meta is NOT here because on this branch it is ONE allocation
    //     playing four roles in sequence — T1 meta, then T2 meta, then the T3
    //     accumulator, then Xs staging via a u32 reinterpret. main spills its
    //     equivalents as four INDEPENDENT tables with disjoint access phases;
    //     that shape does not exist here, and choosing between splitting the
    //     buffer (which raises the un-spilled peak) and spilling it whole
    //     (which needs a per-phase coverage epoch the engine does not have) is
    //     an open design question, not a transcription.
    //
    //   - Minimal and Tiny touch h_t2_xbits from the CPU: Minimal's tiled T1
    //     gather merges through it by direct indexing, and Tiny's T2 sort
    //     gather reads h_t2_xbits[orig_idx] at RANDOM positions. A SpillBuffer
    //     serves sequential device<->disk ranges; a random-access host read
    //     needs the mmap class instead. Compact touches it only through
    //     sequential cudaMemcpyAsync — one append per T2 match pass, one full
    //     read before T2 sort — which is precisely what the engine is for.
    //     run_gpu_pipeline_streaming THROWS rather than silently ignoring a
    //     spill request on a tier that would CPU-touch the table.
    struct SpillPlan {
        bool h_t2_xbits = false;   // ~cap*4 B, Compact only (DMA)

        // ~cap*8 B, Compact only (DMA) — the big one. h_meta is a single
        // allocation playing THREE roles in Compact, in sequence: the T1 meta
        // park, then the T2 meta park, then the T3 pairing accumulator. (A
        // fourth role, Xs staging via a u32 reinterpret, is gated on
        // gather_tile_count >= 2 and so exists only in Minimal/Tiny.)
        //
        // Those roles are LIFETIME-DISJOINT, which is what makes this
        // tractable: each gets its OWN SpillBuffer, created and destroyed at
        // the role boundary. Fresh buffer means fresh SpillCoverage, so the
        // "same range rewritten with different content" problem never arises
        // and no coverage-epoch concept is needed. One shared SpillEngine
        // serves all of them, so staging stays at 64 MiB.
        bool h_meta = false;

        bool any() const { return h_t2_xbits || h_meta; }
    };
    SpillPlan spill;

    // Suppress the pipeline's per-plot [spill] chatter (BatchOptions::quiet).
    bool quiet = false;
    bool check_vram = false;
};

// Batch generation needs its output slot only after T3 matching.
// The previous writer owns the slot until acquire_output returns.
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             StreamingPinnedScratch const& scratch,
                                             std::function<std::span<uint64_t>()> const& acquire_output);

GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg,
                                             uint64_t* pinned_dst,
                                             size_t    pinned_capacity,
                                             StreamingPinnedScratch const& scratch);
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg, GpuFragmentSink const& sink,
                                             StreamingPinnedScratch const& scratch);

// Allocate / free host-pinned memory — thin wrappers around
// cudaMallocHost / cudaFreeHost, exposed so plain .cpp consumers (which
// do not have cuda_runtime.h on the include path) can own the pinned
// buffers the streaming overload expects. Returns nullptr on failure.
uint64_t* streaming_alloc_pinned_uint64(size_t count);
void      streaming_free_pinned_uint64(uint64_t* ptr);
uint32_t* streaming_alloc_pinned_uint32(size_t count);
void      streaming_free_pinned_uint32(uint32_t* ptr);

// Free VRAM for the current device, limited by --max-vram.
size_t streaming_query_free_vram_bytes();

// Trim the current device's stream-ordered pool at a batch boundary before
// sampling free VRAM. Trimming synchronizes outstanding device work.
void streaming_release_cached_vram();

// Read the driver's free and total bytes, independent of the plotting limit.
bool streaming_device_memory_probe(int ordinal, size_t& free_b, size_t& total_b);

// Multi-GPU device binding. bind_current_device() calls cudaSetDevice
// on the calling thread, which routes all subsequent CUDA runtime
// calls (cudaMalloc, kernel launches, cudaMemcpyToSymbol, etc.) to the
// given device. Must be called on the worker thread BEFORE any kernel
// launch on that thread — ideally as the first statement of the
// worker lambda.
//
// device_id < 0 → leave the current device untouched (use whatever
// CUDA picked as the default — matches pre-multi-GPU behavior).
//
// gpu_device_count() returns the number of visible CUDA devices, or 0
// on error. BatchPlotter uses it to expand `--devices all` into an
// explicit id list.
//
// Declared here (instead of in a .cuh) so plain .cpp consumers like
// BatchPlotter.cpp can call them without including cuda_runtime.h.
void bind_current_device(int device_id);
int  gpu_device_count();

} // namespace pos2gpu
