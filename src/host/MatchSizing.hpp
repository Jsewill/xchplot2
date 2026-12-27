#pragma once

#include "host/PlotParameters.hpp"
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

inline constexpr std::size_t max_pairs_per_section(int k, int num_section_bits) noexcept
{
    return plot_format::max_section_rows(k, num_section_bits);
}

// Whole tables can launch the full section. A known left slice avoids
// initializing idle work groups without changing the output capacity.
template<class Params>
inline constexpr std::size_t match_left_rows(Params const& p)
{
    return p.left_rows ? p.left_rows : max_pairs_per_section(p.k, p.num_section_bits);
}

// T1 / T2 / T3 match-output upper bound: max_pairs_per_section * num_sections.
// Centralises the cap formula that the per-shard match phases use to size
// d_t*_meta / d_t*_mi / d_t*_xbits scratch.
inline constexpr std::uint64_t match_phase_capacity(int k, int num_section_bits = plot_format::section_bits) noexcept
{
    return static_cast<std::uint64_t>(
        max_pairs_per_section(k, num_section_bits))
        * (std::uint64_t{1} << num_section_bits);
}

// All streaming tiers keep the runtime, writer heap and output index
// alongside their table storage. The tier and backend determine how many
// bytes of live table data to charge per row. Keep the fixed cost separate
// since it dominates at smaller k.
inline constexpr std::size_t streaming_host_bytes(int k, unsigned bytes_per_entry)
{
    constexpr std::size_t fixed = std::size_t{1300} << 20;
    // Boundaries, lengths and up to 16 bytes per chunk for the GSZ index.
    auto const index = plot_format::chunk_count(k) * 32;
    return match_phase_capacity(k) * bytes_per_entry + fixed + index;
}

// Match preparation stores one coarse offset per bucket and one per fine
// bucket, plus the two end offsets. A zero-bit index still needs both tables.
inline constexpr std::uint64_t match_index_bytes(std::uint64_t buckets, int fine_bits)
{
    return (buckets + (buckets << fine_bits) + 2) * sizeof(std::uint64_t);
}

inline constexpr std::uint64_t match_index_budget = 8u << 20;

inline constexpr int match_index_bits(std::uint64_t buckets, int desired, std::uint64_t budget)
{
    int bits = 0;
    while (bits < desired && match_index_bytes(buckets, bits + 1) <= budget) ++bits;
    return bits;
}

} // namespace pos2gpu
