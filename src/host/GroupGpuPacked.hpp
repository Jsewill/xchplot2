// Bounded compact transfer layout for the native CUDA group producer.
#pragma once
#include "host/GroupPacked.hpp"

#include <algorithm>
#include <stdexcept>

namespace group_grow::detail
{
constexpr uint64_t packed_threads = 256;
constexpr uint64_t packed_values_per_group = packed_threads * 8;
constexpr unsigned packed_chunk_bits = 6;

struct PackedTransferLayout
{
    uint64_t boundary_count, boundary_words, validation_groups, metadata_words, payload_words;
    PackedTransferLayout(int k, uint64_t count)
    {
        if (k < 18 || k > 28 || (k & 1) || count > UINT32_MAX || count > SIZE_MAX / sizeof(uint64_t))
            throw std::invalid_argument("GPU compact transfer requires supported k and narrow fragment indexes");
        static_assert(sizeof(PackedMemberValidation) % sizeof(uint64_t) == 0);
        static_assert(alignof(PackedMemberValidation) <= alignof(uint64_t));
        // k and count are bounded before shifts, products, or narrowing. The
        // word-aligned summary offset also leaves boundary padding unexposed.
        boundary_count = (1ull << (k - packed_chunk_bits)) + 1;
        boundary_words = (boundary_count * sizeof(uint32_t) + sizeof(uint64_t) - 1) / sizeof(uint64_t);
        validation_groups = (count + packed_values_per_group - 1) / packed_values_per_group;
        metadata_words = boundary_words + validation_groups * (sizeof(PackedMemberValidation) / sizeof(uint64_t));
        payload_words = (count * uint64_t(k + packed_chunk_bits) + 63) / 64;
    }
};

void launch_validate_packed_fragments(int k, uint64_t const* source, uint64_t count,
                                      uint64_t* scratch, void* stream);
void launch_pack_fragment_words(int k, uint64_t const* source, uint64_t count,
                                uint64_t word_offset, uint64_t words, uint64_t* destination, void* stream);
} // namespace group_grow::detail
