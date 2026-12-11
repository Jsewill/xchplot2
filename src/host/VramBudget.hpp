#pragma once

#include "PoolSizing.hpp"
#include "PlotParameters.hpp"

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
        case StreamingTier::Minimal: mib = 3640; break;
        case StreamingTier::Tiny:    mib = 1064; break;
    }
    // Capacity includes the section overflow allowance, which does not scale
    // as 2^k. Tiny also keeps a fixed 24 MiB partition tile at smaller k.
    std::uint64_t const fixed_mib = tier == StreamingTier::Tiny ? 24 : 0;
    int const section_bits = k < 28 ? 2 : k - 26;
    auto const cap = max_pairs_per_section(k, section_bits) << section_bits;
    auto const reference_mib = (max_pairs_per_section(28, 2) << 2) >> 20;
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
