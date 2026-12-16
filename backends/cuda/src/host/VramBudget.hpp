#pragma once

#include "PoolSizing.hpp"
#include "host/PlotParameters.hpp"

#include <cstdint>
#include <limits>

namespace pos2gpu {

enum class StreamingTier { Plain, Compact, Minimal, Tiny };

// Device-allocation floors measured at k=28 with optional match scratch off.
// Native CUDA calibration; the configurable safety buffer is added separately.
inline std::uint64_t streaming_base_peak_bytes(int k, StreamingTier tier, int strength = 2)
{
    validate_plot_parameters(k, strength);
    std::uint64_t mib = 0;
    switch (tier) {
        case StreamingTier::Plain:   mib = 7290; break;
        case StreamingTier::Compact: mib = 5200; break;
        case StreamingTier::Minimal: mib = k == 28 ? 3380 : 3640; break;
        case StreamingTier::Tiny:    mib = 1064; break;
    }
    // Capacity includes the section overflow allowance, which does not scale
    // as 2^k. Tiny retains a fixed allowance for small-k radix scratch.
    std::uint64_t const fixed_mib = tier == StreamingTier::Tiny ? 24 : 0;
    int const section_bits = k < 28 ? 2 : k - 26;
    auto const cap = max_pairs_per_section(k, section_bits) << section_bits;
    auto const reference_mib = (max_pairs_per_section(28, 2) << 2) >> 20;
    // The column allocations leave no room for the counter or match
    // offsets. Account for both even when the user requests zero margin.
    if (tier == StreamingTier::Compact || tier == StreamingTier::Minimal) {
        auto const bits = section_bits + strength;
        auto const index = match_index_bytes(std::uint64_t{1} << bits, streaming_match_index_bits(bits, k - bits));
        return (mib * cap + reference_mib - 1) / reference_mib + sizeof(std::uint64_t) + index;
    }
    return ((mib - fixed_mib) * cap + reference_mib - 1) / reference_mib
        + (fixed_mib << 20) + streaming_match_index_growth(k, strength);
}

inline std::uint64_t vram_peak_with_margin(std::uint64_t peak, std::uint64_t margin)
{
    auto const maximum = std::numeric_limits<std::uint64_t>::max();
    return margin > maximum - peak ? maximum : peak + margin;
}

inline bool vram_fits(std::uint64_t free, std::uint64_t peak,
                     std::uint64_t buffer)
{
    return buffer <= free && peak <= free - buffer;
}

enum class VramPeakResult { WithinBudget, Warning, Failure };

inline VramPeakResult check_sampled_vram_peak(std::uint64_t peak, std::uint64_t declared, bool strict)
{
    if (peak <= declared) return VramPeakResult::WithinBudget;
    return strict ? VramPeakResult::Failure : VramPeakResult::Warning;
}

inline std::uint64_t vram_scratch_budget(std::uint64_t free,
                                        std::uint64_t peak,
                                        std::uint64_t buffer)
{
    return vram_fits(free, peak, buffer) ? free - buffer - peak : 0;
}

// One extra column lets Compact keep T1 metadata through the sort,
// retain both sorted key columns across their gathers and produce T3
// in one pass. Leave its match index and counter room at the same peak.
inline std::uint64_t compact_resident_bytes(int k, int strength, std::uint64_t spare)
{
    if (k != 28) return 0;
    auto const cap = max_pairs_per_section(k, 2) << 2;
    auto const buckets = std::uint64_t{4} << strength;
    auto const prefix = match_index_bytes(buckets, streaming_match_index_bits(2 + strength, k - 2 - strength));
    auto const bytes = cap * sizeof(std::uint32_t) + exact_match_index_bytes(k, buckets) - prefix;
    return bytes <= spare ? bytes : 0;
}

// Keep the tier floor and safety margin intact. When the current phase
// cannot hold a whole target index, a partial grant buys no direct lookup.
inline std::uint64_t streaming_match_extra_bytes(int k, std::uint64_t buckets,
                                                  std::uint64_t room, std::uint64_t spare)
{
    if (k != 28) return 0;
    auto const index = exact_match_index_bytes(k, buckets);
    if (room >= index || index - room > spare) return 0;
    return index - room;
}

} // namespace pos2gpu
