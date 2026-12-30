#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define XCHPLOT2_INDEX_INLINE __host__ __device__ __forceinline__
#else
#define XCHPLOT2_INDEX_INLINE inline
#endif

namespace pos2gpu::compact_match_index {

// Both planes have one word per target plus the terminal lower bound.
// A common entry needs only the first plane. The second plane is reserved
// for exceptions, so the worst-case allocation stays at four bytes per rank.
constexpr uint32_t marker = 1u << 15;
constexpr uint32_t bias = marker / 2;

XCHPLOT2_INDEX_INLINE bool needs_full_width(uint64_t bucket_end)
{
    return bucket_end > 0x7fffffffULL;
}

XCHPLOT2_INDEX_INLINE void store(uint16_t* index, uint32_t stride, uint32_t i,
                                 uint32_t rank, uint32_t base, bool full_width)
{
    // With more than 31 rank bits there is no room for a marker. Both
    // sides select the plain two-word representation for the entire bucket.
    if (full_width) {
        index[i] = static_cast<uint16_t>(rank);
        index[stride + i] = static_cast<uint16_t>(rank >> 16);
        return;
    }

    // Unsigned wrap makes the direct range [-16384, 16383] a single test.
    uint32_t const delta = rank - base - i + bias;
    if (delta < marker) {
        index[i] = static_cast<uint16_t>(delta);
    } else {
        index[i] = static_cast<uint16_t>(marker | rank);
        index[stride + i] = static_cast<uint16_t>(rank >> 15);
    }
}

XCHPLOT2_INDEX_INLINE uint32_t load(uint16_t const* index, uint32_t stride,
                                    uint32_t i, uint32_t base, bool full_width)
{
    uint32_t const word = index[i];
    if (full_width) return word | (uint32_t(index[stride + i]) << 16);
    // The second word is uninitialized for direct entries.
    if (word < marker) return base + i + word - bias;
    return (word & (marker - 1)) | (uint32_t(index[stride + i]) << 15);
}

} // namespace pos2gpu::compact_match_index

#undef XCHPLOT2_INDEX_INLINE
