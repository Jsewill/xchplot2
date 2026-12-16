// Paged k28 matching uses the same four high bits for every table. Each
// band is a concatenation of short, independently produced runs. A left
// input needs no sorting. Sort only the right band being searched.
#pragma once

#include "host/ResidentMatch.hpp"

namespace pos2gpu::resident {

// The two metadata tables alternate. Xs and T2 use B. T1 and the last
// table use A. The two sets of short keys together occupy one column.
struct Storage {
    uint64_t* a;
    uint64_t* b;
    uint16_t* first;
    uint16_t* second;
    uint32_t* x;
};

struct Bins {
    uint32_t rows[producers][16]{};

    template<class Device>
    void finish(Device& gpu, uint32_t* counts, ExtraRow* extra, Run table)
    {
        gpu.read(rows, counts, sizeof(rows));
        rebalance(gpu, rows, rows_per_run, extra, [&](unsigned i) {
            auto const offset = i * page;
            return Run{table.meta + offset, table.xs ? table.xs + offset : nullptr,
                       table.low ? table.low + offset : nullptr};
        });
    }
};

// Adjacent threads read adjacent source rows. The prefix array skips
// each run's unused tail so no padding reaches the match or final sort.
struct ReadBand {
    uint32_t starts[2 * producers + 1]{};
    uint32_t first;
    ReadBand(Bins const& layout, uint32_t bin, unsigned width) : first(bin)
    {
        for (uint32_t i = 0; i < width * producers; ++i)
            starts[i + 1] = starts[i] + layout.rows[i % producers][bin + i / producers];
    }
    POS2_DEVICE_INLINE bool locate(uint32_t i, uint32_t& src, uint32_t& dst) const
    {
        auto const run = i / rows_per_run, row = i % rows_per_run;
        dst = starts[run] + row;
        src = (run % producers) * page + (first + run / producers) * rows_per_run + row;
        return dst < starts[run + 1];
    }
};

struct LoadWords {
    ReadBand map;
    uint64_t const* src;
    uint64_t* out;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        uint32_t row, dst;
        if (map.locate(i, row, dst)) out[dst] = src[row];
    }
};

struct LoadLeft {
    ReadBand map;
    Run source;
    uint64_t* meta;
    uint32_t* xs;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        uint32_t row, dst;
        if (!map.locate(i, row, dst)) return;
        meta[dst] = source.metadata(row);
        if (xs) xs[dst] = source.xs[row];
    }
};

struct LoadRight {
    ReadBand map;
    Run source;
    uint64_t* meta;
    uint32_t* xs;
    uint32_t* keys;
    uint32_t* indices;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        uint32_t row, dst;
        if (!map.locate(i, row, dst)) return;
        meta[dst] = source.metadata(row);
        if (xs) xs[dst] = source.xs[row];
        keys[dst] = source.key(map.first, row);
        indices[dst] = dst;
    }
};

struct Permute {
    uint64_t const* meta;
    uint32_t const* xs;
    uint64_t* out;
    uint32_t* indices;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const row = indices[i];
        out[i] = meta[row];
        if (xs) indices[i] = xs[row];
    }
};

struct ScatterWords {
    uint64_t* output;
    uint32_t const* key;
    uint32_t const* value;
    uint64_t const* fragments;
    uint32_t* counts;
    ExtraRow* extra;
    POS2_DEVICE_INLINE uint32_t bin(uint32_t i) const
    {
        return fragments ? uint32_t(fragments[i] >> 52) & 15 : key[i] >> 24;
    }
    POS2_DEVICE_INLINE void store(uint32_t i, uint32_t bin, uint32_t slot) const
    {
        auto const word = fragments ? fragments[i] : (uint64_t(value[i]) << 32) | key[i];
        if (slot < rows_per_run) output[bin * rows_per_run + slot] = word;
        else if (slot - rows_per_run < extra_per_run)
            extra[bin * extra_per_run + slot - rows_per_run] = {word, 0, 0};
    }
};

// In each dispatch right rows precede left rows. Even the adjacent
// sections 2 and 1 then agree on their shared boundary. Exact lookup
// needs only the two bounds of each range and its inner split points.
template<class Device>
void set_offsets(Device& gpu, uint64_t* offsets, uint32_t l, uint32_t right,
                 uint32_t nl, uint32_t nr, uint32_t keys, uint32_t const* sorted)
{
    auto const width = keys / 4;
    uint64_t bounds[]{0, nr, uint64_t(nr) + nl};
    gpu.write(offsets + right * width, bounds, sizeof(uint64_t));
    gpu.write(offsets + (right + 1) * width, bounds + 1, sizeof(uint64_t));
    gpu.write(offsets + l * keys, bounds + 1, sizeof(uint64_t));
    gpu.write(offsets + (l + 1) * keys, bounds + 2, sizeof(uint64_t));
    if (width > 1)
        gpu.apply(width - 1, Offsets{sorted, offsets, nr, gpu.target_bits(), right * width + 1, 0});
}

static_assert(sizeof(Bins) == producers * 16 * sizeof(uint32_t));

template<class Device>
Tables banded_match(Device& gpu, Storage data, uint32_t* work, uint32_t keys,
                    uint64_t* offsets, uint32_t* counts, bool device_b)
{
    constexpr uint32_t cycle[] = {0, 2, 1, 3, 0};
    constexpr uint32_t xs_page = (1u << 28) / producers;
    auto* raw = reinterpret_cast<uint64_t*>(work);
    auto* staged = raw + page;
    Bins layout;
    auto* extra = reinterpret_cast<ExtraRow*>(counts + producers * 16);
    auto reserve = [&](uint32_t pass) { return extra + pass * 16 * extra_per_run; };
    gpu.begin("Xs partition");
    gpu.zero(counts, sizeof(layout));
    for (uint32_t pass = 0; pass < producers; ++pass) {
        gpu.generate(work, work + page, pass * xs_page, xs_page);
        gpu.scatter(xs_page, ScatterWords{staged, work, work + page, nullptr, counts + pass * 16, reserve(pass)});
        gpu.copy(data.b + pass * page, staged, page * sizeof(uint64_t));
    }
    layout.finish(gpu, counts, extra, {data.b, nullptr, nullptr});

    uint64_t totals[3]{};
    for (uint32_t stage = 0; stage < 3; ++stage) {
        gpu.begin(stage == 0 ? "T1 bands" : stage == 1 ? "T2 bands" : "T3 bands");
        auto const table = stage == 1 ? Run{data.a, nullptr, data.first} : Run{data.b, data.x, data.second};
        gpu.zero(counts, sizeof(layout));
        // When B is on the device, a second left load costs less than
        // sorting the right band twice. Keep a host left slice staged for
        // all four parts when it would otherwise cross PCIe repeatedly.
        bool const reuse_right = device_b && stage != 1;
        uint32_t last_half = 8, last_bin = 16;
        uint32_t* sorted = nullptr;
        uint64_t* other = nullptr;
        for (uint32_t order = 0; order < producers; ++order) {
            uint32_t const half = reuse_right ? order / 8 * 2 + order % 2 : order / 4;
            uint32_t const part = reuse_right ? (order / 2) % 4 : order % 4;
            uint32_t const pass = half * 4 + part;
            auto const l = cycle[half / 2], r = cycle[half / 2 + 1];
            auto const bin = 4 * r + part;
            ReadBand left(layout, l * 4 + (half % 2) * 2, 2);
            ReadBand right(layout, bin, 1);
            auto const nl = left.starts[producers * 2], nr = right.starts[producers];
            if (!nl || !nr) continue;
            auto* lx = stage == 2 ? work + 4 * band : nullptr;
            if (last_half != half) {
                if (stage) gpu.apply(2 * band, LoadLeft{left, table, raw, lx});
                else gpu.apply(2 * band, LoadWords{left, data.b, raw + band});
                last_half = half;
            }
            auto* out = reinterpret_cast<uint64_t*>(work + (stage == 2 ? 10 : 8) * band);
            auto* mi = reinterpret_cast<uint32_t*>(out + page);
            auto* x = mi + page;
            uint64_t made;
            if (!stage) {
                auto* pair = raw + (band - nr);
                if (last_bin != bin) {
                    auto* input = raw + 3 * band;
                    gpu.apply(band, LoadWords{right, data.b, input});
                    auto* chosen = gpu.sort_words(input, pair, nr, 24);
                    if (chosen != pair) gpu.copy(pair, chosen, nr * sizeof(uint64_t));
                }
                set_offsets(gpu, offsets, l, bin, nl, nr, 4, nullptr);
                made = gpu.first_range(pair, nl + nr, out, mi, page, 4 * l + part);
            } else {
                if (last_bin != bin) {
                    auto* cols = work + (stage == 2 ? 6 : 4) * band;
                    auto* meta = reinterpret_cast<uint64_t*>(cols + 4 * band);
                    auto* xs = stage == 2 ? cols + 6 * band : nullptr;
                    gpu.apply(band, LoadRight{right, table, meta, xs, cols, cols + band});
                    sorted = gpu.sort(cols, cols + 2 * band, band, nr);
                    other = reinterpret_cast<uint64_t*>(sorted == cols ? cols + 2 * band : cols);
                    gpu.apply(nr, Permute{meta, xs, other, sorted + band});
                }
                set_offsets(gpu, offsets, l, bin, nl, nr, keys, sorted);
                auto const begin = l * keys + part * (keys / 4);
                if (stage == 1)
                    made = gpu.second(raw, nr, other, sorted, 0, out, mi, x, page, begin, begin + keys / 4);
                else
                    made = gpu.third(raw, lx, nr, other, sorted + band, sorted, 0, out, page, begin, begin + keys / 4);
            }
            last_bin = bin;
            if (made > page) throw Overflow("match exceeded its k28 page");
            totals[stage] += made;
            auto* dest = out + 2 * page;
            auto* bins = counts + pass * 16;
            auto const base = pass * page;
            if (stage == 2) {
                gpu.scatter(made, ScatterWords{dest, nullptr, nullptr, out, bins, reserve(pass)});
                gpu.copy(data.a + base, dest, page * sizeof(uint64_t));
            } else {
                auto* low = reinterpret_cast<uint16_t*>(dest + page);
                auto* bits = stage ? reinterpret_cast<uint32_t*>(low + page) : nullptr;
                gpu.scatter(made, Scatter{{dest, bits, low}, out, mi, stage ? x : nullptr, bins, rows_per_run, reserve(pass)});
                gpu.copy((stage ? data.b : data.a) + base, dest, page * sizeof(uint64_t));
                gpu.copy((stage ? data.second : data.first) + base, low, page * sizeof(uint16_t));
                if (stage) gpu.copy(data.x + base, bits, page * sizeof(uint32_t));
            }
        }
        auto const next = stage == 0 ? Run{data.a, nullptr, data.first} :
                          stage == 1 ? Run{data.b, data.x, data.second} : Run{data.a, nullptr, nullptr};
        layout.finish(gpu, counts, extra, next);
        if (!totals[stage]) throw std::runtime_error("empty k28 match table");
    }

    // Compact the sorted bands into B (retired T2). The writer can
    // consume the ordered runs directly, without a CPU merge.
    gpu.begin("T3 band sort");
    uint32_t length = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        ReadBand map(layout, i, 1);
        uint32_t const n = map.starts[producers];
        if (!n) continue;
        gpu.apply(band, LoadWords{map, data.a, raw});
        auto* ordered = gpu.sort_words(raw, raw + band, n, 52);
        gpu.copy(data.b + length, ordered, n * sizeof(uint64_t));
        length += n;
    }
    gpu.end();
    if (length != totals[2]) throw std::runtime_error("incomplete k28 fragment bands");
    return {totals[0], totals[1], totals[2]};
}

// Keep the memory model and the actual allocations identical for both
// backends. The caller owns the host tables and the device allocation arena.
struct Buffers {
    uint64_t* counter = nullptr;
    void* index = nullptr;
    uint64_t* alternate = nullptr;
    uint32_t* work = nullptr;
    uint64_t* output = nullptr;

    template<class Allocate>
    Buffers(StreamingTier tier, size_t workspace, uint64_t* host_output, Allocate allocate)
    {
        allocate(counter, sizeof(uint64_t), "d_counter");
        allocate(index, workspace + bin_bytes(tier), "d_band_index");
        if (whole_table(tier) || tier == StreamingTier::Minimal)
            allocate(output, capacity * sizeof(uint64_t), "d_band_rows");
        else
            output = host_output;
        if (whole_table(tier)) allocate(alternate, capacity * sizeof(uint64_t), "d_band_alternate");
        allocate(work, work_bytes(tier), "d_band_arena");
    }

    template<class Device>
    Tables run(Device& gpu, StreamingTier tier, int strength, size_t workspace,
               uint64_t* meta, uint32_t* keys, uint32_t* x)
    {
        auto* offsets = static_cast<uint64_t*>(index);
        auto* counts = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(index) + workspace);
        if (whole_table(tier)) {
            bool const plain = tier == StreamingTier::Plain;
            // Compact backs up half of A during T1 radix sort. The other
            // half of its host table can hold K until the final match.
            auto* k = plain ? work : reinterpret_cast<uint32_t*>(meta) + capacity;
            auto const rows = match(gpu, alternate, output, k, capacity,
                                    1u << strength, offsets, counts, plain ? nullptr : work, meta);
            gpu.begin("T3 sort");
            if (gpu.sort_words(output, alternate, rows.third, 56) == alternate) std::swap(output, alternate);
            gpu.end();
            return rows;
        }
        auto* low = reinterpret_cast<uint16_t*>(keys);
        return banded_match(gpu, {meta, output, low, low + capacity, x}, work, 1u << strength, offsets, counts,
                            tier == StreamingTier::Minimal && gpu.reuse_sorted_band());
    }
};

} // namespace pos2gpu::resident
