// PoolSizing.hpp — inline helpers shared by the buffer pool, the
// pipeline orchestrator, and the match-kernel wrappers. Kept here so a
// single formula change updates every consumer.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// Compact leaves its last T3 pass on the GPU. Each preceding pass can
// produce at most one staging tile, and their combined size is capped.
inline constexpr std::uint64_t compact_t3_park_entries(std::uint64_t capacity, unsigned passes = 2)
{
    auto const tile = capacity / passes + (capacity % passes != 0);
    return std::min(capacity, tile * (passes - 1));
}
// A k28 Minimal stage can make room for exact matching by staging
// smaller T2 tiles. The multi-GPU pipeline uses the same stage budget.
inline constexpr int minimal_t2_tile_count(int k)
{
    return k == 28 ? 16 : 8;
}

// Tiny keeps the workspace (metadata, keys, xbits) while T2 writes
// separate metadata, match info and xbits. All admitted output slots can
// still be pinned when the previous writer stalls.
inline constexpr unsigned tiny_host_bytes_per_entry(unsigned slots)
{
    constexpr unsigned workspace = sizeof(uint64_t) + 2 * sizeof(uint32_t);
    constexpr unsigned t2_output = sizeof(uint64_t) + 2 * sizeof(uint32_t);
    return workspace + t2_output + slots * sizeof(uint64_t);
}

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

// An exact index covers one quarter of one section at a time. All
// supported k have four sections. Recycle it after the matching launch
// on the same stream. Include the end offset in both arrays.
inline constexpr std::uint64_t exact_match_index_bytes(int k, std::uint64_t buckets)
{
    return (buckets + 1) * sizeof(std::uint64_t)
         + ((std::uint64_t{1} << (k - 4)) + 1) * sizeof(std::uint32_t);
}

inline constexpr std::uint64_t match_index_budget = 8u << 20;

inline constexpr int match_index_bits(std::uint64_t buckets, int desired, std::uint64_t budget)
{
    int bits = 0;
    while (bits < desired && match_index_bytes(buckets, bits + 1) <= budget) ++bits;
    return bits;
}

// Both layouts reuse memory from the current phase. Prefer the full
// target directory when it fits. Otherwise use at most 8 MiB of prefixes.
template<class Params>
inline std::size_t select_match_index(Params& p, std::uint64_t available,
                                      std::uint64_t prefix_budget = match_index_budget)
{
    auto const buckets = std::uint64_t{1} << (p.num_section_bits + p.num_match_key_bits);
    auto const exact = exact_match_index_bytes(p.k, buckets);
    p.exact_index = exact <= available;
    if (p.exact_index) return exact;
    p.fine_bits = match_index_bits(buckets, p.num_match_target_bits, std::min(available, prefix_budget));
    return match_index_bytes(buckets, p.fine_bits);
}

// Baseline for streaming and sharding. A streaming phase can spend
// additional unused device space without changing this admission floor.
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
