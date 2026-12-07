#pragma once

#include "host/Cancel.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace pos2gpu {

inline constexpr unsigned solver_filter_threads = 256;

// One flag per x and one prefix per work-group preserve the CPU solver's
// encounter order, including when every x passes. Only matching pairs and
// the small work-group counts cross back to the host.
struct SolverFilterWorkspace {
    uint32_t* scratch = nullptr;
    size_t scratch_words = 0;
    uint32_t* cache = nullptr;
    size_t cache_request = 0;
    std::array<uint8_t, 32> cached_id{};
    unsigned cached_k = 0;
    uint64_t cached_begin = 0;
    bool ready = false;

    template<class Device>
    void filter(Device& device, std::span<uint8_t const, 32> plot_id, unsigned k, unsigned shift,
                std::span<uint32_t const> bitmask, uint64_t begin, uint64_t end,
                std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes)
    {
        if (k < 18 || k > 28 || (k & 1) || shift > k || begin > end || end > (uint64_t{1} << k) ||
            bitmask.size() != ((size_t{1} << (k - shift)) + 31) / 32)
            throw std::invalid_argument("invalid GPU solver filter range or bitmask");
        check_plot_cancelled();
        if (begin == end) { xs.clear(); hashes.clear(); return; }

        size_t const entries = size_t(end - begin);
        size_t const tile = std::min<size_t>(entries, 1u << 22);
        size_t const groups = (tile + solver_filter_threads - 1) / solver_filter_threads;
        size_t const flag_words = groups * (solver_filter_threads / 32);
        size_t const needed = 3 * tile + flag_words + groups + bitmask.size();
        if (entries != cache_request) {
            device.release(cache, cache_request);
            cache = nullptr;
            cache_request = 0;
            ready = false;
        }
        if (scratch_words < needed) {
            device.release(scratch, scratch_words);
            scratch = nullptr;
            scratch_words = 0;
            ready = false;
            scratch = device.allocate(needed);
            scratch_words = needed;
        }
        if (cache_request == 0) {
            // A single tile already fits in mandatory scratch. Larger ranges
            // can reuse g(x) across proofs if an additional allocation fits.
            if (entries > tile) cache = device.try_cache(entries);
            cache_request = entries;
        }
        bool const warm = ready && cached_k == k && cached_begin == begin &&
            std::equal(plot_id.begin(), plot_id.end(), cached_id.begin());
        ready = false; // A failed or interrupted fill must never be reused.
        auto* tile_hashes = scratch;
        auto* out_xs = tile_hashes + tile;
        auto* out_hashes = out_xs + tile;
        auto* flags = out_hashes + tile;
        auto* counts = flags + flag_words;
        auto* mask = counts + groups;
        device.upload(mask, bitmask.data(), bitmask.size());

        std::vector<uint32_t> offsets(groups), result_xs, result_hashes;
        for (size_t start = 0; start < entries; start += tile) {
            check_plot_cancelled();
            size_t const n = std::min(tile, entries - start);
            size_t const group_count = (n + solver_filter_threads - 1) / solver_filter_threads;
            auto* values = cache ? cache + start : tile_hashes;
            if (!warm)
                device.generate(plot_id, k, begin + start, begin + start + n, values, out_xs);
            device.mark(values, n, mask, shift, flags, counts, group_count);
            device.download(offsets.data(), counts, group_count);
            uint32_t hits = 0;
            for (size_t i = 0; i < group_count; ++i) {
                uint32_t count = offsets[i];
                if (count > std::min<size_t>(solver_filter_threads, n - i * solver_filter_threads))
                    throw std::runtime_error("invalid GPU solver match count");
                offsets[i] = hits;
                hits += count;
            }
            if (!hits) continue;
            device.upload(counts, offsets.data(), group_count);
            device.gather(values, uint32_t(begin + start), flags, counts, group_count, out_xs, out_hashes);
            auto const previous = result_xs.size();
            result_xs.resize(previous + hits);
            result_hashes.resize(previous + hits);
            device.download(result_xs.data() + previous, out_xs, hits);
            device.download(result_hashes.data() + previous, out_hashes, hits);
        }
        cached_begin = begin;
        cached_k = k;
        std::copy(plot_id.begin(), plot_id.end(), cached_id.begin());
        ready = cache || entries == tile;
        xs.swap(result_xs);
        hashes.swap(result_hashes);
    }
};

} // namespace pos2gpu
