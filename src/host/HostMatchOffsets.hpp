#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace pos2gpu {

// Tiny keeps its sorted match keys on the host. Each entry is the first
// row with this prefix or a larger one. Empty buckets repeat an offset.
inline std::vector<uint64_t> host_match_offsets(uint32_t const* keys, uint64_t rows,
                                                uint32_t buckets, int shift)
{
    std::vector<uint64_t> offsets(buckets + 1);
    offsets.back() = rows;
    auto const stride = rows / buckets;
    if (stride < 64) {
        // A scan wins when consecutive boundaries are only a few cache
        // lines apart, including sparse tables with many empty buckets.
        uint64_t row = 0;
        for (uint32_t i = 1; i < buckets; ++i) {
            while (row < rows && (keys[row] >> shift) < i) ++row;
            offsets[i] = row;
        }
        return offsets;
    }

    // Probe one average bucket ahead, then search only the bracket. Across
    // the whole table these forward steps cover at most 'rows' keys.
    for (uint32_t i = 1; i < buckets; ++i) {
        auto const target = i << shift;
        auto first = offsets[i - 1];
        auto last = std::min(rows, first + stride);
        while (last < rows && keys[last] < target) {
            first = last + 1;
            last = std::min(rows, first + stride);
        }
        offsets[i] = std::lower_bound(keys + first, keys + last, target) - keys;
    }
    return offsets;
}

} // namespace pos2gpu
