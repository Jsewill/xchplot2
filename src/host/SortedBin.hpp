// Lossless delta storage shared by the CPU and GPU replay paths.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace pos2gpu {

// Earlier replay passes are already sorted. Keep each bin compressed
// until its output window is ready, including repeated values.
struct SortedBin {
    std::shared_ptr<uint32_t[]> words;
    std::vector<uint64_t> wide;
    uint32_t count = 0;
    uint64_t maximum = 0;

    // The caller owns the temporary escape buffer and charges the final
    // wide values to its budget before retaining them.
    size_t encode(uint64_t previous, std::span<uint64_t const> values, uint64_t* escapes)
    {
        size_t n = 0;
        maximum = values.back();
        for (size_t j = 0; j < values.size(); ++j) {
            const auto delta = values[j] - previous;
            words[j] = uint32_t(std::min<uint64_t>(delta, UINT32_MAX));
            if (delta >= UINT32_MAX) escapes[n++] = delta;
            previous = values[j];
        }
        return n;
    }

    void merge(uint64_t base, std::span<uint64_t> values) const
    {
        // The first count slots are vacant. Copying from the sorted tail
        // moves both cursors, so output can never overtake unread input.
        size_t out = 0, tail = count, extra = 0;
        uint64_t value = base;
        for (size_t i = 0; i < count; ++i) {
            const auto delta = words[i];
            value += delta == UINT32_MAX ? wide.at(extra++) : delta;
            while (tail < values.size() && values[tail] < value) values[out++] = values[tail++];
            values[out++] = value;
        }
        // The rest of the tail is already in place.
    }
};

} // namespace pos2gpu
