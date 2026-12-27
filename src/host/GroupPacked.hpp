// Internal compact transport contract shared by the GPU drain and receiver.
#pragma once
#include "host/PlotParameters.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>

namespace group_grow
{
struct PackedMemberValidation
{
    static constexpr uint32_t out_of_range = 1;
    static constexpr uint32_t unsorted = 2;
    static constexpr uint32_t wide_delta = 4;
    static constexpr uint32_t known_flags = out_of_range | unsorted | wide_delta;

    // Coverage is reported by completed device validation work, including the
    // predecessor of each tile. Never infer success from a zeroed flag alone.
    uint64_t checked_count = 0;
    uint32_t flags = 0;
};

// The first callback contains the complete boundary prelude and validation
// summary, with no payload. Later callbacks contain consecutive packed words.
// All spans borrow the transfer window only until the callback returns.
struct PackedFragmentTile
{
    std::span<uint32_t const> boundaries;
    std::span<uint64_t const> words;
    PackedMemberValidation validation;
};

namespace detail
{
constexpr uint64_t packed_threads = 256;
constexpr uint64_t packed_values_per_group = packed_threads * 8;
constexpr unsigned packed_chunk_bits = pos2gpu::plot_format::proofs_per_chunk_bits;

struct PackedTransferLayout
{
    uint64_t boundary_count, boundary_words, validation_groups, metadata_words, payload_words;
    PackedTransferLayout(int k, uint64_t count)
    {
        if (!pos2gpu::supported_plot_k(k) || count > UINT32_MAX || count > SIZE_MAX / sizeof(uint64_t))
            throw std::invalid_argument("GPU compact transfer requires supported k and narrow fragment indexes");
        static_assert(sizeof(PackedMemberValidation) % sizeof(uint64_t) == 0);
        static_assert(alignof(PackedMemberValidation) <= alignof(uint64_t));
        // k and count are bounded before shifts, products, or narrowing. The
        // word-aligned summary offset also leaves boundary padding unexposed.
        boundary_count = pos2gpu::plot_format::chunk_count(k) + 1;
        boundary_words = (boundary_count * sizeof(uint32_t) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
        validation_groups = (count + packed_values_per_group - 1) / packed_values_per_group;
        metadata_words = boundary_words + validation_groups * (sizeof(PackedMemberValidation) / sizeof(uint64_t));
        payload_words = (count * uint64_t(k + packed_chunk_bits) + 63) / 64;
    }
};
} // namespace detail
} // namespace group_grow
