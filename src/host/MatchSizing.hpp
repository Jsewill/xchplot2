#pragma once

#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// Formula mirrors pos2-chip's TableConstructorGeneric.hpp:23.
inline constexpr std::size_t max_pairs_per_section(int k, int num_section_bits) noexcept
{
    int const extra_margin_bits = 8 - ((28 - k) / 2);
    return (1ULL << (k - num_section_bits)) + (1ULL << (k - extra_margin_bits));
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
inline constexpr std::uint64_t match_phase_capacity(int k, int num_section_bits) noexcept
{
    return static_cast<std::uint64_t>(
        max_pairs_per_section(k, num_section_bits))
        * (std::uint64_t{1} << num_section_bits);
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
