// Parallel merge of sorted fragment ranges in two caller-owned buffers.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <future>
#include <span>
#include <stdexcept>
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

template<class Config>
unsigned host_sort_lanes(Config const& cfg, uint64_t work)
{
    unsigned const limit = cfg.host_threads ? std::min(cfg.host_threads, cfg.k == 28 ? 16u : 8u) : 4u;
    return unsigned(std::min<uint64_t>(work, limit));
}

// Each pass alternates buffers. Cut the two sorted inputs at the same
// fragment key, so even equal rows stay in the same lane. The final
// result can be consumed in place from whichever buffer holds it.
inline uint64_t* merge_fragment_tiles(uint64_t* sorted, uint64_t* other, std::span<uint64_t const> ends,
                                      uint64_t base, unsigned bits, unsigned lanes)
{
    if (!lanes || ends.size() < 2 || !std::has_single_bit(ends.size() - 1) ||
        ends.front() || !std::is_sorted(ends.begin(), ends.end()))
        throw std::logic_error("invalid fragment merge layout");
    auto const runs = ends.size() - 1;
    for (size_t width = 1; width < runs; width *= 2) {
        run_host_sort_lanes(lanes, [&](unsigned lane) {
            auto cut = [&](uint64_t first, uint64_t last, unsigned boundary) {
                if (!boundary) return first;
                if (boundary == lanes) return last;
                auto const key = base + (uint64_t{1} << bits) * boundary / lanes;
                return uint64_t(std::lower_bound(sorted + first, sorted + last, key) - sorted);
            };
            for (size_t i = 0; i < runs; i += 2 * width) {
                auto const first = ends[i], mid = ends[i + width], last = ends[i + 2 * width];
                auto const a = cut(first, mid, lane), b = cut(mid, last, lane);
                std::merge(sorted + a, sorted + cut(first, mid, lane + 1),
                           sorted + b, sorted + cut(mid, last, lane + 1), other + a + (b - mid));
            }
        });
        std::swap(sorted, other);
    }
    return sorted;
}

} // namespace pos2gpu::detail
