// In-memory k28 replay columns shared by the CUDA and SYCL matchers.
#pragma once

#include "gpu/PortableAttrs.hpp"
#include "host/ReplayLayout.hpp"

namespace pos2gpu::resident::replay {

// A T1 pair or final fragment has 56 bits. A T2 row adds 28 X bits
// and 24 key bits (the band supplies the other four). Two slots suffice.
struct Word {
    uint8_t bytes[7];

    POS2_HOST_DEVICE_INLINE void put(uint64_t value)
    {
        for (unsigned j = 0; j < 7; ++j) bytes[j] = uint8_t(value >> (8 * j));
    }
    POS2_HOST_DEVICE_INLINE uint64_t get() const
    {
        uint64_t value = 0;
        for (unsigned j = 0; j < 7; ++j) value |= uint64_t(bytes[j]) << (8 * j);
        return value;
    }
};
static_assert(sizeof(Word) * rows_per_run == slot_bytes);

// The final sort has one band of 56-bit rows. Find every writer tile
// boundary on the device so the host need only hold one complete tile.
struct TileEnds {
    uint64_t const* values;
    uint32_t* ends;
    uint32_t count, bin;

    POS2_HOST_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const tile = bin * pos2gpu::replay::tiles_per_band + i;
        auto const end = uint64_t(tile + 1) << pos2gpu::replay::tile_shift;
        uint32_t first = 0, last = count;
        while (first < last) {
            auto const mid = first + (last - first) / 2;
            if (values[mid] < end) first = mid + 1;
            else last = mid;
        }
        ends[i] = first;
    }
};

// The first 12 bits select a run prefix. A T1 pair has 44 bits
// left. A T2 row retains its usual 56-bit metadata and a 40-bit
// column containing the low 12 key bits and 28 X bits. Left-only
// bins instead use the upper 12 X bits as their prefix and store
// just the remaining 16 bits.
struct IndexedColumn {
    static constexpr unsigned tile = 64;
    static constexpr unsigned tiles = ColumnSpan::prefixes / tile;
    static_assert(tiles * tile == ColumnSpan::prefixes);

    uint32_t* base;
    unsigned rows, stride;

    IndexedColumn(Word* data, unsigned count, size_t bytes)
        : base(reinterpret_cast<uint32_t*>(data)), rows(count), stride(unsigned(bytes / sizeof(uint32_t))) {}
    IndexedColumn(Word* data, Field field, Shape const& shape)
        : IndexedColumn(data, shape.rows, shape.slot_size / ColumnSpan::parts * shape.parts(field)) {}

    POS2_HOST_DEVICE_INLINE uint32_t* offsets(unsigned bin) const { return base + bin * stride; }
    POS2_HOST_DEVICE_INLINE uint32_t* data(unsigned bin) const { return offsets(bin) + ColumnSpan::prefixes; }
    POS2_HOST_DEVICE_INLINE uint8_t* low(unsigned bin) const { return reinterpret_cast<uint8_t*>(data(bin)); }
    POS2_HOST_DEVICE_INLINE uint32_t* tile_counts(unsigned i) const { return offsets(i / tiles) + (i % tiles) * tile; }
    POS2_HOST_DEVICE_INLINE uint32_t& tile_total(unsigned i) const { return data(i / tiles)[i % tiles]; }

    POS2_HOST_DEVICE_INLINE uint32_t* high(unsigned bin, unsigned row) const
    {
        return reinterpret_cast<uint32_t*>(low(bin) + 5 * rows) + row / 8;
    }

    POS2_HOST_DEVICE_INLINE uint64_t get(unsigned bin, unsigned row) const
    {
        return data(bin)[row] | (uint64_t(low(bin)[4 * rows + row]) << 32);
    }
};

// Count, convert to starting positions, then scatter. The increments
// in the second pass turn those positions into exclusive ends. Keep
// counting past capacity so finish() can reject an overflowing run.
template<class Counter>
struct IndexRows {
    IndexedColumn column;
    uint64_t const* meta;
    uint32_t const* keys;
    uint32_t const* xs;
    Word* full;
    bool scatter;
    unsigned keep; // Count all bins even when a pass stores only some of them.
    unsigned left_only; // Section 4 means every section keeps its keys.

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const key = keys[i];
        auto const bin = key >> 24;
        if (scatter && !(keep & (1u << (bin / 4)))) return;
        auto const left = bin / 4 == left_only;
        auto const prefix = left ? xs[i] >> 16 : (xs ? key >> 12 : uint32_t(meta[i] >> 44)) & 0xfff;
        auto const row = Counter::add_word(column.offsets(bin) + prefix, 1);
        if (!scatter || row >= column.rows) return;
        if (xs) full[bin * column.rows + row].put(meta[i]);
        if (left) {
            reinterpret_cast<uint16_t*>(column.low(bin))[row] = uint16_t(xs[i]);
            return;
        }
        auto const value = xs ? (uint64_t(key & 0xfff) << 28) | xs[i] : meta[i];
        // Keep neighboring rows aligned for the four-byte loads.
        column.data(bin)[row] = uint32_t(value);
        column.low(bin)[4 * column.rows + row] = uint8_t(value >> 32);
        if (!xs) {
            // Each row owns one nibble of an initially zero word.
            auto const nibble = uint32_t(value >> 40) & 15;
            Counter::add_word(column.high(bin, row), nibble << (4 * (row % 8)));
        }
    }
};

// Only the directory and the packed nibbles have multiple writers.
struct ClearColumns {
    IndexedColumn column;
    unsigned size;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const bin = i / size;
        auto const j = i % size;
        if (j < ColumnSpan::prefixes) column.offsets(bin)[j] = 0;
        else *column.high(bin, (j - ColumnSpan::prefixes) * 8) = 0;
    }
};

// Reduce the 4096 serial additions per bin to two short scans.
// The payload is vacant until scatter, so it can hold the tile totals.
struct TileTotals {
    IndexedColumn column;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const* counts = column.tile_counts(i);
        uint32_t total = 0;
        for (unsigned j = 0; j < IndexedColumn::tile; ++j) total += counts[j];
        column.tile_total(i) = total;
    }
};

struct ColumnOffsets {
    IndexedColumn column;
    uint32_t* counts; // Null for the scan within each tile.

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto* offsets = counts ? column.data(i) : column.tile_counts(i);
        auto const length = counts ? IndexedColumn::tiles : IndexedColumn::tile;
        auto total = counts ? 0u : column.tile_total(i);
        for (unsigned j = 0; j < length; ++j) {
            auto const count = offsets[j];
            offsets[j] = total;
            total += count;
        }
        if (counts) counts[i] = total;
    }
};

template<class Device, class Counter>
void prepare_column(Device& gpu, unsigned n, IndexRows<Counter> rows, uint32_t* counts, unsigned bins = 16)
{
    auto const column = rows.column;
    auto const size = ColumnSpan::prefixes + (rows.xs ? 0 : column.rows / 8);
    gpu.apply(bins * size, ClearColumns{column, size});
    gpu.apply(n, rows);
    gpu.apply(bins * IndexedColumn::tiles, TileTotals{column});
    gpu.apply(bins, ColumnOffsets{column, counts});
    gpu.apply(bins * IndexedColumn::tiles, ColumnOffsets{column, nullptr});
}

template<class Device, class Counter>
void store_column(Device& gpu, unsigned n, IndexRows<Counter> rows, uint32_t* counts, unsigned bins = 16)
{
    prepare_column(gpu, n, rows, counts, bins);
    rows.scatter = true;
    gpu.apply(n, rows);
}

// Give a small team consecutive rows of one prefix. This recovers
// the missing bits without a per-row search or a separate index.
struct ExpandColumns {
    static constexpr unsigned lanes = 32;
    static constexpr unsigned threads = lanes * ColumnSpan::prefixes;
    static constexpr unsigned max_runs = 32;
    IndexedColumn column;
    Word const* full;
    uint64_t* meta;
    uint32_t* xs = nullptr;
    uint32_t* info = nullptr;
    uint32_t* indices = nullptr;
    unsigned bin = 0, base = 0;
    bool left_only = false;
    uint32_t start[max_runs]{};

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const run = i / threads;
        auto const prefix = (i / lanes) % ColumnSpan::prefixes;
        auto const* ends = column.offsets(run);
        auto const begin = prefix ? ends[prefix - 1] : 0;
        for (auto row = begin + i % lanes; row < ends[prefix]; row += lanes) {
            auto const dst = start[run] + row;
            if (full) meta[dst] = full[dst].get();
            if (left_only) {
                xs[dst] = (prefix << 16) | reinterpret_cast<uint16_t const*>(column.low(run))[row];
                continue;
            }
            auto const value = column.get(run, row);
            if (full) {
                xs[dst] = uint32_t(value) & 0xfffffff;
                if (info) {
                    info[dst] = (bin << 24) | (prefix << 12) | uint32_t(value >> 28);
                    indices[dst] = base + dst;
                }
            } else {
                auto const high = *column.high(run, row) >> (4 * (row % 8));
                meta[dst] = (uint64_t(prefix) << 44) | (uint64_t(high & 15) << 40) | value;
            }
        }
    }
};

} // namespace pos2gpu::resident::replay
