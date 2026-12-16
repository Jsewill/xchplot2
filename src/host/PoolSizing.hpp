// PoolSizing.hpp — inline helpers shared by the buffer pool, the
// pipeline orchestrator, and the match-kernel wrappers. Kept here so a
// single formula change updates every consumer.

#pragma once

#include "host/PlotParameters.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// Maximum L-side rows that can fall into any single (section, match_key)
// bucket at the given (k, section_bits). Used to size the persistent
// pool AND as the safe over-launch upper bound for the match kernels'
// `blocks_x` dimension. Over-launched threads early-exit on the
// `l >= l_end` guard at the top of the match body, so slight
// over-launch is free on the GPU.
//
// Formula mirrors pos2-chip's TableConstructorGeneric.hpp:23.
inline constexpr std::size_t max_pairs_per_section(int k, int num_section_bits) noexcept
{
    int const extra_margin_bits = 8 - ((28 - k) / 2);
    return (1ULL << (k - num_section_bits)) + (1ULL << (k - extra_margin_bits));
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

// A size query, a full table and a sliced launch must agree about
// the same offsets. Reject an inconsistent split before shifting.
struct MatchLayout {
    std::uint32_t num_match_keys;
    std::uint32_t num_buckets;
    std::size_t temp_needed;
    std::uint32_t target_mask;
    std::uint64_t l_count_max;
};

template<class Params>
inline MatchLayout match_layout(Params const& p, int key_bits)
{
    validate_plot_parameters(p.k, p.strength);
    if ((key_bits != 2 && key_bits != p.strength) ||
        p.num_section_bits != 2 || p.num_match_key_bits != key_bits ||
        p.num_match_target_bits != p.k - p.num_section_bits - key_bits ||
        p.fine_bits < 0 || p.fine_bits > p.num_match_target_bits)
        throw std::invalid_argument("invalid match index width");

    auto const keys = 1u << key_bits;
    auto const buckets = keys << p.num_section_bits;
    return {keys, buckets, match_index_bytes(buckets, p.fine_bits),
            (1u << p.num_match_target_bits) - 1u, max_pairs_per_section(p.k, p.num_section_bits)};
}

// A quarter section covers one T1 bucket and the same number of
// targets across adjacent T2/T3 buckets at higher strengths.
inline constexpr std::size_t match_target_bytes(int k)
{
    return ((std::size_t{1} << (k - 4)) + 1) * sizeof(std::uint32_t);
}

// Tiny and Pinned process one T3 bucket at a time. Use the same 50% skew
// allowance as the section stage. Excess rows trigger the full host path.
inline constexpr std::uint64_t t3_bucket_stage_entries(std::uint64_t capacity, std::uint64_t buckets)
{
    return ((capacity + buckets - 1) / buckets) * 3 / 2;
}

// Compact parks the first of two T3 passes. The other stays on the device.
inline constexpr std::uint64_t compact_t3_park_entries(std::uint64_t capacity)
{
    return capacity / 2 + capacity % 2;
}

inline constexpr std::uint64_t match_index_budget = 8u << 20;

inline constexpr int match_index_bits(std::uint64_t buckets, int desired, std::uint64_t budget)
{
    int bits = 0;
    while (bits < desired && match_index_bytes(buckets, bits + 1) <= budget) ++bits;
    return bits;
}

// The pooled SYCL match can use a deeper index when radix scratch has room.
inline constexpr int pooled_match_index_bits(int target_bits, std::uint64_t buckets, std::uint64_t bytes,
                                            bool use_full_radix_scratch = false)
{
    if (use_full_radix_scratch) {
        // Six unindexed target bits give about 64 rows per lookup at k28.
        // Only use the workspace already admitted for the radix sort.
        return match_index_bits(buckets, target_bits - 6, bytes);
    }
    int const desired = std::min(target_bits - 1, std::max(8, target_bits - 8));
    return match_index_bits(buckets, desired, std::min(bytes, match_index_budget));
}

// Streaming and sharding own their index. Retain the measured eight-bit
// layout where it fits and use a shallower search index as bucket count grows.
inline constexpr int streaming_match_index_bits(int bucket_bits, int target_bits)
{
    return match_index_bits(std::uint64_t{1} << bucket_bits, std::min(8, target_bits), match_index_budget);
}

// The measured streaming floors already include the strength-two index.
inline constexpr std::uint64_t streaming_match_index_growth(int k, int strength)
{
    int const section_bits = k < 28 ? 2 : k - 26;
    int const bucket_bits = section_bits + strength;
    return match_index_bytes(std::uint64_t{1} << bucket_bits, streaming_match_index_bits(bucket_bits, k - bucket_bits))
         - match_index_bytes(std::uint64_t{1} << (section_bits + 2), 8);
}

// T2 and T3 share one per-bucket candidate allocation. Keep admission and
// kernel wrappers on the same sizing rule; overflow still falls back to the
// allocation-free match path. The filter accepts one in match_keys candidates;
// keep 50% headroom above that ratio, including at strengths above two.
// Callers supply admitted match capacities and the table's match-key count.
inline std::uint64_t twophase_candidate_capacity(std::uint64_t output_capacity,
                                               std::uint64_t buckets,
                                               std::uint64_t match_keys) noexcept
{
    return (output_capacity / (buckets ? buckets : 1)) * (match_keys + match_keys / 2) + 4096;
}

inline std::uint64_t twophase_scratch_bytes(std::uint64_t output_capacity,
                                          std::uint64_t buckets,
                                          std::uint64_t match_keys) noexcept
{
    return twophase_candidate_capacity(output_capacity, buckets, match_keys) * (2 * sizeof(std::uint32_t)) +
        sizeof(std::uint64_t) + sizeof(std::uint32_t);
}

} // namespace pos2gpu
