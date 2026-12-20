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
struct FarmingSlotChallenges
{
    FarmingHash previous, current;
    bool operator==(FarmingSlotChallenges const&) const = default;
};
struct FarmingFilterAnchor
{
    FarmingHash challenge{};
    uint32_t index = 0, total = 0, window_size = 0;
    uint8_t base_bits = 0, min_strength = 0, max_effective_bits = 0, max_strength = 0;
    std::chrono::nanoseconds period{};
    std::chrono::steady_clock::time_point at{};
    uint8_t k = 0;
    std::optional<FarmingSlotChallenges> slots;

    // Absolute indices relative to the start of this sub-slot, end exclusive.
    // CHIP-49 uses n-2 for the first window of n, then n-1. The last known
    // challenge (n) therefore covers the first window of n+2 as well.
    uint32_t end_index() const
    {
        if (!window_size || window_size > total || total > UINT8_MAX || index >= total) return 0;
        if (slots && total % window_size == 0) return 2 * total + window_size;
        return std::min(total, (index / window_size + 1) * window_size);
    }
};
struct FarmingFilterPlot
{
    std::filesystem::path path;
    FarmingHash group_id{};
    uint8_t strength = 0, collection = 0;
    uint64_t file_size = 0, time_modified = 0;
    uint8_t k = 0;
    uint16_t members = 0;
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

// Never extrapolate from a single confirmed window without the slot chain.
inline std::optional<uint32_t> next_farming_index(FarmingFilterAnchor const& a, uint32_t current)
{
    auto const end = a.end_index();
    if (current < a.index || !end || current >= end - 1) return {};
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
    if (offset >= std::min(a.window_size - position, a.end_index() - *next)) return {};
    return *next + offset;
}

// Cache at most three hashes for adjacent collections of one group. Both the
// volume check and the scheduler must use exactly the same eligibility rule.
class FarmingFilterScores
{
    std::optional<FarmingHash> group_;
    uint32_t first_ = 0, previous_ = 0, current_ = 0;
public:
    template<class Visit> void visit(FarmingFilterAnchor const& a, FarmingFilterPlot const& plot, Visit emit)
    {
        if ((plot.k && a.k && plot.k != a.k) || plot.strength < a.min_strength || plot.strength > a.max_strength) return;
        if (!group_ || *group_ != plot.group_id)
        {
            group_ = plot.group_id;
            first_ = farming_filter_score(*group_, a.challenge);
            if (a.slots)
            {
                previous_ = a.index < a.window_size ? farming_filter_score(*group_, a.slots->previous) : first_;
                current_ = farming_filter_score(*group_, a.slots->current);
            }
        }
        auto cursor = a.index;
        while (auto next = next_farming_index(a, cursor))
        {
            auto const score = !a.slots || *next < a.window_size ? first_ :
                *next < a.total + a.window_size ? previous_ : current_;
            auto const hit = next_eligible_farming_index(a, cursor, score, plot.strength, plot.collection);
            if (!hit) { cursor = (*next / a.window_size + 1) * a.window_size - 1; continue; }
            if (!emit(*hit)) return;
            cursor = *hit;
        }
    }
};
} // namespace group_grow::farm
