// Bounded storage for unfinished k28 GPU output bands.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>

namespace pos2gpu::resident::replay::window {

// The sorted rows in one band share their top four bits. Store the
// remaining 52 bits in Elias-Fano order. The low 28 bits are packed
// verbatim. Mark bit (upper 24 bits + rank) so equal rows remain
// distinct and even the widest gap needs no overflow allocation.
template<uint32_t Capacity>
struct SavedBand {
    static constexpr unsigned low_bits = 28;
    static constexpr uint64_t mask = (uint64_t{1} << low_bits) - 1;
    static constexpr size_t high_range = size_t{1} << (52 - low_bits);

    static constexpr size_t low_words(size_t n) { return (n * low_bits + 31) / 32; }
    static constexpr size_t high_words(size_t n) { return (high_range + n + 63) / 64; }
    static constexpr size_t bytes()
    {
        return low_words(Capacity) * sizeof(uint32_t) + high_words(Capacity) * sizeof(uint64_t);
    }

    std::unique_ptr<uint32_t[]> low;
    std::unique_ptr<uint64_t[]> high;
    uint32_t count = 0;

    uint32_t* low_data()
    {
        if (!low) low = std::make_unique_for_overwrite<uint32_t[]>(low_words(Capacity));
        return low.get();
    }

    // Until the end of this edge, reserve space for every row it
    // could add. A partially filled word also belongs to the output.
    uint32_t* borrow_tail(size_t words, unsigned limit)
    {
        if (count > limit || limit > Capacity || words > low_words(Capacity) - low_words(limit))
            throw std::logic_error("short k28 replay band tail");
        return low_data() + low_words(Capacity) - words;
    }

    void save(uint64_t base, std::span<uint64_t const> rows)
    {
        if (rows.size() > Capacity) throw std::logic_error("k28 replay band is full");
        count = 0;
        if (rows.empty()) return;
        if (!high) high = std::make_unique_for_overwrite<uint64_t[]>(high_words(Capacity));
        std::fill_n(high.get(), high_words(rows.size()), 0);
        auto* dst = low_data();
        uint64_t buffer = 0;
        unsigned bits = 0;
        for (auto const row : rows) {
            auto const value = row - base;
            if ((value >> low_bits) >= high_range) throw std::runtime_error("row outside k28 replay band");
            auto const mark = (value >> low_bits) + count++;
            high[mark / 64] |= uint64_t{1} << (mark % 64);
            buffer |= (value & mask) << bits;
            bits += low_bits;
            if (bits >= 32) {
                *dst++ = uint32_t(buffer);
                buffer >>= 32;
                bits -= 32;
            }
        }
        if (bits) *dst = uint32_t(buffer);
    }

    // As in SortedBin, the first count rows are vacant. Decoding one
    // saved row at a time cannot overwrite the unread sorted tail.
    void merge(uint64_t base, std::span<uint64_t> rows) const
    {
        if (rows.size() < count) throw std::logic_error("short k28 replay merge buffer");
        size_t out = 0, tail = count;
        uint32_t rank = 0;
        auto* src = low.get();
        uint64_t buffer = 0;
        unsigned bits = 0;
        for (size_t i = 0; rank < count; ++i) {
            if (i == high_words(count)) throw std::runtime_error("incomplete k28 replay band");
            for (auto marks = high[i]; marks && rank < count; marks &= marks - 1) {
                if (bits < low_bits) {
                    buffer |= uint64_t(*src++) << bits;
                    bits += 32;
                }
                auto const upper = uint64_t(64 * i + std::countr_zero(marks) - rank++);
                auto const value = base | (upper << low_bits) | (buffer & mask);
                buffer >>= low_bits;
                bits -= low_bits;
                while (tail < rows.size() && rows[tail] < value) rows[out++] = rows[tail++];
                rows[out++] = value;
            }
        }
    }
};

} // namespace pos2gpu::resident::replay::window
