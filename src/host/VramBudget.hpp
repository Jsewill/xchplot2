#pragma once

#include "PoolSizing.hpp"
#include "PlotParameters.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace pos2gpu {

enum class StreamingTier { Plain, Compact, Minimal, Tiny, Pinned };

template<class Fits>
StreamingTier first_fitting_streaming_tier(Fits fits)
{
    for (auto tier : {StreamingTier::Plain, StreamingTier::Compact, StreamingTier::Minimal})
        if (fits(tier)) return tier;
    return StreamingTier::Tiny;
}

inline char const* streaming_tier_name(StreamingTier tier)
{
    switch (tier) {
    case StreamingTier::Plain: return "plain";
    case StreamingTier::Compact: return "compact";
    case StreamingTier::Minimal: return "minimal";
    case StreamingTier::Tiny: return "tiny";
    case StreamingTier::Pinned: return "pinned";
    }
    throw std::invalid_argument("unknown streaming tier");
}

// Device-allocation floors measured at k=28 with optional match scratch off.
// Backend sort scratch and the configurable safety buffer are added separately.
inline std::uint64_t streaming_base_peak_bytes(int k, StreamingTier tier, int strength = 2)
{
    validate_plot_parameters(k, strength);
    std::uint64_t mib = 0;
    switch (tier) {
        case StreamingTier::Plain:   mib = 7290; break;
        case StreamingTier::Compact: mib = 5200; break;
        // At k28 T2 uses 3 x 1040 MiB, 325 MiB of staging and
        // room for the match index, counter and arena alignment.
        case StreamingTier::Minimal: mib = k == 28 ? 3456 : 3900; break;
        case StreamingTier::Tiny:    mib = 1100; break;
        case StreamingTier::Pinned:  mib = 1150; break;
    }
    // Capacity includes the section overflow allowance, which does not scale
    // as 2^k. Tiny and Pinned also retain a fixed 24 MiB partition tile.
    std::uint64_t const fixed_mib =
        tier == StreamingTier::Tiny || tier == StreamingTier::Pinned ? 24 : 0;
    constexpr int section_bits = plot_format::section_bits;
    auto const cap = match_phase_capacity(k, section_bits);
    auto const reference_mib = match_phase_capacity(28, 2) >> 20;
    // The column allocations leave no room for the counter or match
    // offsets. Account for both even when the user requests zero margin.
    if (tier == StreamingTier::Compact) {
        auto const bits = section_bits + strength;
        auto const index = match_index_bytes(std::uint64_t{1} << bits, streaming_match_index_bits(bits, k - bits));
        return (mib * cap + reference_mib - 1) / reference_mib + sizeof(std::uint64_t) + index;
    }
    return ((mib - fixed_mib) * cap + reference_mib - 1) / reference_mib
        + (fixed_mib << 20) + streaming_match_index_growth(k, strength);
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

inline std::uint64_t vram_peak_with_margin(std::uint64_t peak, std::uint64_t margin)
{
    auto const maximum = std::numeric_limits<std::uint64_t>::max();
    return margin > maximum - peak ? maximum : peak + margin;
}

inline std::uint64_t vram_scratch_budget(std::uint64_t free,
                                        std::uint64_t peak,
                                        std::uint64_t buffer)
{
    return vram_fits(free, peak, buffer) ? free - buffer - peak : 0;
}

} // namespace pos2gpu
