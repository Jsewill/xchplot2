#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>

extern "C" {
#include "pos/sha/sha256.h"
}

namespace group_grow::farm
{
using FarmingHash = std::array<uint8_t, 32>;
struct FarmingFilterAnchor
{
    FarmingHash challenge{};
    uint32_t index = 0, total = 0, window_size = 0;
    uint8_t base_bits = 0, min_strength = 0, max_effective_bits = 0, max_strength = 0;
    std::chrono::nanoseconds period{};
    std::chrono::steady_clock::time_point at{};
};
struct FarmingFilterPlot
{
    std::filesystem::path path;
    FarmingHash group_id{};
    uint8_t strength = 0, collection = 0;
    uint64_t file_size = 0, time_modified = 0;
};

// The PoS2 filter hashes a group ID once per filter challenge. Its first
// four bytes form a big-endian integer, including on little-endian hosts.
inline uint32_t farming_filter_score(FarmingHash const& id, FarmingHash const& challenge)
{
    struct sha256 hash; sha256_init(&hash);
    sha256_update(&hash, id.data(), id.size());
    sha256_update(&hash, challenge.data(), challenge.size());
    FarmingHash digest{}; sha256_sum(&hash, digest.data());
    return (uint32_t(digest[0]) << 24) | (uint32_t(digest[1]) << 16) | (uint32_t(digest[2]) << 8) | digest[3];
}

// Return the next index only while its filter challenge belongs to the same
// confirmed window. A new window or sub-slot needs a new live anchor.
inline std::optional<uint32_t> next_farming_index(FarmingFilterAnchor const& a, uint32_t current)
{
    if (!a.window_size || a.window_size > a.total || a.total > 255 || current < a.index ||
        current >= a.total || current + 1 >= a.total || a.index / a.window_size != (current + 1) / a.window_size)
        return {};
    return current + 1;
}
// First eligible point remaining in the confirmed window. The low filter
// bits of its position must equal the low bits of score XOR collection.
inline std::optional<uint32_t> next_eligible_farming_index(FarmingFilterAnchor const& a, uint32_t current, uint32_t score,
                                                           uint8_t strength, uint8_t collection)
{
    auto const next = next_farming_index(a, current);
    if (!next || strength < a.min_strength || strength > a.max_strength || a.max_effective_bits > 32) return {};
    auto const bits = std::min<unsigned>(a.base_bits + strength - a.min_strength, a.max_effective_bits);
    uint32_t const mask = bits == 32 ? UINT32_MAX : (uint32_t(1) << bits) - 1;
    uint32_t const position = *next % a.window_size;
    uint32_t const offset = ((score ^ collection) - position) & mask;
    if (offset >= std::min(a.window_size - position, a.total - *next)) return {};
    return *next + offset;
}
} // namespace group_grow::farm
