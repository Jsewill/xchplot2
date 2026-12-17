// Paged k28 matching uses the same four high bits for every table. Each
// band is a concatenation of short, independently produced runs. A left
// input needs no sorting. Sort only the right band being searched.
#pragma once

#include "host/ResidentMatch.hpp"

#include <algorithm>

namespace pos2gpu::resident {

// T1 groups low keys by the band that will read them last. Its first
// and second T2 consumers can then take over one page each in that band.
POS2_HOST_DEVICE_INLINE constexpr uint32_t first_low_start(uint32_t pass, uint32_t bin)
{
    return bin * band + pass * rows_per_run;
}

// The cycle 0 -> 2 -> 1 -> 3 -> 0 releases T1 section 2 after the first
// two steps. Place that section at the end of A. The last two steps can
// use it for their T2 X-bits instead of allocating a second half column.
POS2_HOST_DEVICE_INLINE constexpr uint32_t first_meta_start(uint32_t pass, uint32_t bin)
{
    return first_low_start(pass, (bin + 4) % 16);
}

// Number X-bit runs in two half columns. The first two right sections
// (2, 1) produce runs 8 through 23. In each half put bins 4 through 11
// first. The last T3 step can use them once sections 2 and 1 retire.
POS2_HOST_DEVICE_INLINE constexpr uint32_t x_start(uint32_t pass, uint32_t bin)
{
    auto const i = (pass + 24) % producers;
    return (i / 16) * aux_words + ((bin + 12) % 16 * 16 + i % 16) * rows_per_run;
}

// Each retired row in right section 2 holds two X values. Its four
// bins per producer can hold the eight bins from sections 3 and 0.
POS2_HOST_DEVICE_INLINE constexpr uint32_t last_x_start(uint32_t pass, uint32_t bin)
{
    return 2 * (pass * page + 8 * rows_per_run) + ((bin + 4) % 16) * rows_per_run;
}

// With a separate X buffer, A has 24 free pages. Without it, the first
// 16 are free. The next eight come from moving X-bits out of the second
// half of each X buffer. Keep their first halves until section 1 retires.
struct FragmentPage {
    bool in_x;
    uint32_t offset;
};

POS2_HOST_DEVICE_INLINE constexpr FragmentPage fragment_page(uint32_t pass, bool reused_right)
{
    if (reused_right && pass >= 16 && pass < 24) {
        if (pass < 20) return {false, pass + 4};
        return {false, pass + 8};
    }
    if (pass < 28) return {false, pass};
    if (reused_right) return {false, pass - 12};
    return {true, pass - 28};
}

// Minimal can put the last T3 runs in retired T2 sections of B.
// Each output band covers two T2 pages. Use their section 2 after
// step two and section 1 after step three. Keeping each bin inside
// its own band lets the final sort compact B from left to right.
POS2_HOST_DEVICE_INLINE constexpr uint32_t device_fragment_start(uint32_t pass, uint32_t bin)
{
    auto const section = pass < 24 ? 2u : 1u;
    return bin * band + (pass / 4 % 2) * page + (section * 4 + pass % 4) * rows_per_run;
}

struct Storage {
    uint64_t* a;
    uint64_t* b;
    uint16_t* device_low;
    uint16_t* host_low;
    uint32_t device_key_count;
    uint32_t* x;
    uint64_t* device_meta;
    uint32_t device_rows;
    bool reused_right = false;
    uint32_t first_device_page = producers;

    POS2_HOST_DEVICE_INLINE uint64_t* first(uint32_t start) const
    {
        return start < device_rows ? device_meta + start : a + (start - device_rows);
    }

    POS2_HOST_DEVICE_INLINE uint16_t* low(uint32_t start) const
    {
        return start < device_key_count ? device_low + start : host_low + (start - device_key_count);
    }

    POS2_HOST_DEVICE_INLINE uint32_t* last_x(uint32_t pass, uint32_t bin) const
    {
        return reinterpret_cast<uint32_t*>(b) + last_x_start(pass, bin);
    }

    POS2_HOST_DEVICE_INLINE uint32_t* x_run(uint32_t pass, uint32_t bin) const
    {
        if (reused_right && (bin < 4 || bin >= 12)) return last_x(pass, bin);
        auto const start = x_start(pass, bin);
        if (x && start < aux_words) return x + start;
        // With no separate X column both halves occupy retired A pages.
        // Resolve the run, not its whole column, across the host boundary.
        return reinterpret_cast<uint32_t*>(first(capacity / 2 + start / 2));
    }

    POS2_HOST_DEVICE_INLINE uint64_t* fragments(uint32_t pass, uint32_t bin) const
    {
        if (pass >= first_device_page) return b + device_fragment_start(pass, bin);
        auto const dst = fragment_page(pass, reused_right);
        auto const start = dst.offset * page + bin * rows_per_run;
        return dst.in_x ? reinterpret_cast<uint64_t*>(x) + start : first(start);
    }

    POS2_HOST_DEVICE_INLINE Run run(uint32_t table, uint32_t pass, uint32_t bin) const
    {
        auto const start = pass * page + bin * rows_per_run;
        if (table == 0) return {b + start, nullptr, nullptr};
        if (table == 1) return {first(first_meta_start(pass, bin)), nullptr, low(first_low_start(pass, bin))};
        if (table == 2) return {b + start, x_run(pass, bin), low(start)};
        return {fragments(pass, bin), nullptr, nullptr};
    }
};

struct ParkLastX {
    Storage data;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const pass = i / (8 * rows_per_run);
        auto const bin = (12 + i / rows_per_run % 8) % 16;
        auto const row = i % rows_per_run;
        data.last_x(pass, bin)[row] = data.x_run(pass, bin)[row];
    }
};

struct StoreFirst {
    Storage data;
    uint64_t const* meta;
    uint16_t const* low;
    uint32_t pass;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const dst = data.run(1, pass, i / rows_per_run);
        dst.meta[i % rows_per_run] = meta[i];
        dst.low[i % rows_per_run] = low[i];
    }
};

struct StoreX {
    Storage data;
    uint32_t const* xs;
    uint32_t pass;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        data.x_run(pass, i / rows_per_run)[i % rows_per_run] = xs[i];
    }
};

// Upload one prefix per table. All band and slice loads use this same
// immutable index. Passing 65 dynamically indexed offsets by value
// can make a SYCL kernel copy the array into every thread's local memory.
struct ReadBand {
    uint32_t const* starts;
    uint32_t first;
    POS2_DEVICE_INLINE bool locate(uint32_t i, uint32_t& dst, uint32_t first_run = 0) const
    {
        auto const run = i / rows_per_run, row = i % rows_per_run;
        auto const offset = starts[run] + row;
        dst = offset - starts[first_run];
        return offset < starts[run + 1];
    }
    POS2_DEVICE_INLINE Run source(Storage data, uint32_t table, uint32_t i) const
    {
        auto const run = i / rows_per_run;
        return data.run(table, run % producers, first + run / producers);
    }
};

struct Bins {
    using Counts = uint32_t[producers][16];

    uint32_t* device;
    uint32_t starts[band_offsets]{};

    ReadBand read(uint32_t bin) const { return {device + bin * producers, bin}; }

    uint32_t size(uint32_t bin, uint32_t runs = producers, uint32_t first = 0) const
    {
        auto const i = bin * producers + first;
        return starts[i + runs] - starts[i];
    }

    template<class Device>
    void publish(Device& gpu, Counts const& rows)
    {
        // The scatter writes by producer. The match reads one or two
        // adjacent bands, skipping every run's unused tail.
        for (uint32_t i = 0; i < producers * 16; ++i)
            starts[i + 1] = starts[i] + rows[i % producers][i / producers];
        gpu.write(device, starts, sizeof(starts));
    }

    template<class Device>
    void finish(Device& gpu, uint32_t* counts, ExtraRow* extra, Storage data, uint32_t table)
    {
        Counts rows;
        gpu.read(rows, counts, sizeof(rows));
        rebalance(gpu, rows, rows_per_run, extra, [&](unsigned i, unsigned bin) {
            return data.run(table, i, bin);
        });
        publish(gpu, rows);
    }
};

struct LoadWords {
    ReadBand map;
    Storage data;
    uint32_t table;
    uint64_t* out;
    uint32_t* next_left = nullptr;
    POS2_DEVICE_INLINE Run input(uint32_t i) const { return map.source(data, table, i); }
    POS2_DEVICE_INLINE void operator()(uint32_t i) const { load(i, input(i)); }
    POS2_DEVICE_INLINE void load(uint32_t i, Run source) const
    {
        uint32_t dst;
        if (!map.locate(i, dst)) return;
        auto const word = source.meta[i % rows_per_run];
        out[dst] = word;
        if (next_left) next_left[dst] = uint32_t(word >> 32);
    }
};

// The match only searches the right input. Left X values need no keys.
struct LoadXs {
    ReadBand map;
    Storage data;
    uint32_t* out;
    POS2_DEVICE_INLINE Run input(uint32_t i) const { return map.source(data, 0, i); }
    POS2_DEVICE_INLINE void operator()(uint32_t i) const { load(i, input(i)); }
    POS2_DEVICE_INLINE void load(uint32_t i, Run source) const
    {
        uint32_t dst;
        if (map.locate(i, dst)) out[dst] = uint32_t(source.meta[i % rows_per_run] >> 32);
    }
};

struct LoadSlice {
    ReadBand map;
    Storage data;
    uint64_t* meta;
    uint32_t* xs;
    uint32_t first_run = 0;
    POS2_DEVICE_INLINE Run input(uint32_t i) const { return map.source(data, xs ? 2 : 1, i + first_run * rows_per_run); }
    POS2_DEVICE_INLINE void operator()(uint32_t i) const { load(i, input(i)); }
    POS2_DEVICE_INLINE void load(uint32_t i, Run source) const
    {
        i += first_run * rows_per_run;
        uint32_t dst;
        if (!map.locate(i, dst, first_run)) return;
        auto const row = i % rows_per_run;
        if (meta) meta[dst] = source.metadata(row);
        if (xs) xs[dst] = source.xs[row];
    }
};

struct LoadRight {
    ReadBand map;
    Storage data;
    uint32_t table;
    uint64_t* meta;
    uint32_t* xs;
    uint32_t* keys;
    uint32_t* indices;
    POS2_DEVICE_INLINE Run input(uint32_t i) const { return map.source(data, table, i); }
    POS2_DEVICE_INLINE void operator()(uint32_t i) const { load(i, input(i)); }
    POS2_DEVICE_INLINE void load(uint32_t i, Run source) const
    {
        uint32_t dst;
        if (!map.locate(i, dst)) return;
        auto const row = i % rows_per_run;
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
    uint32_t stride = rows_per_run;
    POS2_DEVICE_INLINE uint32_t bin(uint32_t i) const
    {
        return fragments ? uint32_t(fragments[i] >> 52) & 15 : key[i] >> 24;
    }
    POS2_DEVICE_INLINE void store(uint32_t i, uint32_t bin, uint32_t slot) const
    {
        auto const word = fragments ? fragments[i] : (uint64_t(value[i]) << 32) | key[i];
        if (slot < rows_per_run) output[bin * stride + slot] = word;
        else if (slot - rows_per_run < extra_per_run)
            extra[bin * extra_per_run + slot - rows_per_run] = {word, 0, 0};
    }
};

// In each dispatch right rows precede left rows. Even the adjacent
// sections 2 and 1 then agree on their shared boundary. Exact lookup
// needs only the two bounds of each range and its inner split points.
struct BandOffsets {
    Offsets right;
    uint32_t left, rows, keys;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        if (i) {
            right(i);
            return;
        }
        // A single lane owns all endpoints, including a shared boundary.
        right.offsets[right.bucket] = 0;
        right.offsets[right.bucket + keys / 4] = right.count;
        right.offsets[left * keys] = right.count;
        right.offsets[(left + 1) * keys] = right.count + rows;
    }
};

template<class Device>
void set_offsets(Device& gpu, uint64_t* offsets, uint32_t l, uint32_t right,
                 uint32_t nl, uint32_t nr, uint32_t keys, uint32_t const* sorted)
{
    auto const width = keys / 4;
    gpu.apply(width, BandOffsets{{sorted, offsets, nr, gpu.target_bits(), right * width, 0}, l, nl, keys});
}

static_assert(sizeof(Bins::Counts) == producers * 16 * sizeof(uint32_t));

struct BandVisit {
    uint32_t half;
    uint32_t part;
};

// Each section matches two left halves against four right bands. Reverse
// direction at each turn so one input is always reusable within the section.
constexpr BandVisit visit(uint32_t order, bool reuse_right, bool full = false)
{
    if (full) return {order / 8 * 2, order / 2 % 4};
    if (reuse_right) {
        auto const part = order / 2 % 4;
        return {order / 8 * 2 + ((order % 2) ^ (part % 2)), part};
    }
    auto const half = order / 4;
    return {half, half % 2 ? 3 - order % 4 : order % 4};
}

inline constexpr uint32_t cycle[] = {0, 2, 1, 3, 0};

// Use two columns for the sorted right input. Even in six columns
// the remaining space holds a full left half and its match output.
// After the match one of the inputs can receive the scatter.
template<class Device>
uint64_t first_bands(Device& gpu, Storage data, uint64_t* raw, uint64_t* offsets,
                     uint32_t* counts, ExtraRow* extra, Bins const& layout, size_t work_size, bool device_b)
{
    bool const narrow = work_size <= narrow_arena_bytes;
    auto* left = reinterpret_cast<uint32_t*>(raw + band);
    auto* out = raw + (narrow ? 2 : 3) * band;
    auto* keys = reinterpret_cast<uint32_t*>(out + (narrow ? page : band));
    // In the section cycle each right input becomes the next left.
    // Nine columns hold both inputs and the match result. With four
    // more, retain the X values and avoid rereading them over PCIe.
    uint32_t* next_left = !device_b && work_size >= arena_bytes ? keys + band : nullptr;
    uint32_t staged = 0;
    auto load = [&](uint32_t start, uint32_t* dst) {
        gpu.apply(2 * band, LoadXs{layout.read(start), data, dst});
        return layout.size(start, 2 * producers);
    };
    bool waiting = !data.device_rows;
    uint64_t total = 0;
    // Retain a host-backed left half across all four matches. With
    // device-local Xs, retaining the sorted right side is cheaper.
    bool const reuse_right = narrow && device_b;
    uint32_t loaded = 8, last_bin = 16, nl = 0;
    for (uint32_t order = 0; order < producers; order += narrow ? 1 : 2) {
        auto const [half, part] = visit(order, reuse_right, !narrow);
        auto const l = cycle[half / 2], r = cycle[half / 2 + 1];
        auto const bin = 4 * r + part;
        auto const right = layout.read(bin);
        auto const nr = layout.size(bin);
        if (next_left && !(order % 8) && staged) {
            std::swap(left, next_left);
            nl = staged;
            staged = 0;
            loaded = half;
        }
        if (!nr) continue;
        if (loaded != half) {
            nl = load(4 * l + 2 * (half % 2), left);
            if (!narrow) nl += load(4 * l + 2, left + nl);
            loaded = half;
        }
        if (!nl) continue;
        if (last_bin != bin) {
            auto* retain = next_left && r ? next_left + staged : nullptr;
            gpu.apply(band, LoadWords{right, data, 0, out, retain});
            if (retain) staged += nr;
            auto* chosen = gpu.sort_words(out, raw, nr, 24);
            if (chosen != raw) gpu.copy(raw, chosen, nr * sizeof(uint64_t));
            last_bin = bin;
        }
        set_offsets(gpu, offsets, l, bin, nl, nr, 4, nullptr);
        auto const limit = narrow ? page : band;
        auto const made = gpu.first_range(raw, nr, out, keys, limit, 4 * l + part, 1, {left, nl});
        if (made > limit) throw Overflow("first match exceeded its k28 band");
        total += made;

        // Scatter into whichever input the next visit no longer needs.
        bool const retire_left = reuse_right || (narrow && part == 3 && !(half % 2));
        auto* dest = retire_left ? raw + band : raw;
        if (retire_left) loaded = 8;
        else last_bin = 16;
        auto* low = reinterpret_cast<uint16_t*>(dest + page);
        auto emit = [&](uint32_t side, uint32_t start, uint32_t n) {
            auto const producer = 2 * bin + side;
            gpu.scatter(n, Scatter{{dest, nullptr, low}, out + start, keys + start, nullptr,
                        counts + producer * 16, rows_per_run, extra + producer * 16 * extra_per_run});
            // Until the first scatter is staged the GPU needs only
            // Xs and its own arena, never the writer's table.
            if (waiting) {
                gpu.writer.wait();
                waiting = false;
            }
            gpu.apply(page, StoreFirst{data, dest, low, producer});
        };
        if (narrow) {
            emit(half % 2, 0, made);
        } else {
            emit(0, 0, made / 2);
            emit(1, made / 2, made - made / 2);
        }
    }
    return total;
}

// Wider windows have separate space for one or both left halves.
// Narrow windows put a left slice between the four sorted columns and
// the result page. T2 needs two words per row, T3 needs three.
struct LeftSlice {
    uint32_t runs;
    uint32_t words;
    bool keep;
};

constexpr LeftSlice left_slice(size_t arena, uint32_t stage)
{
    if (arena >= arena_bytes) return {2 * producers, 0, false};
    auto const available = arena / sizeof(uint32_t) - 4 * band;
    auto const row_words = stage + 1;
    // Divide the half into equal slices. Leave one column for results
    // and at least one for the scatter that replaces the left input.
    auto runs = 2 * producers;
    while (runs * rows_per_run * row_words + band > available) runs /= 2;
    auto const words = std::max(band, runs * rows_per_run * row_words);
    // Retain the last slice across a turn if the next right input
    // fits in the space that held the previous match result.
    return {runs, words, words + band * row_words <= available};
}

// Only a separate pinned batch slot can receive the sorted bands
// immediately. Shared metadata still has readers until the last band.
struct BandWriter {
    std::function<std::span<uint64_t>()> const* acquire = nullptr;
    std::span<uint64_t> slot{};

    uint64_t* begin(size_t count, uint64_t const* metadata)
    {
        if (!acquire) return nullptr;
        if (!*acquire) throw std::logic_error("missing streaming output provider");
        slot = (*acquire)();
        if (!slot.data() || slot.data() == metadata)
            throw std::logic_error("direct band output needs a separate writer slot");
        if (slot.size() < count) throw std::runtime_error("streaming output slot too small");
        return slot.data();
    }
};

template<class Device>
Tables banded_match(Device& gpu, Storage data, uint32_t* work, uint32_t keys,
                    uint64_t* offsets, uint32_t* counts, bool device_b, size_t work_size, BandWriter& writer)
{
    bool const minimum = work_size == minimum_arena_bytes;
    bool const narrow = work_size < arena_bytes;
    bool const full = work_size == full_arena_bytes;
    constexpr uint32_t xs_page = (1u << 28) / producers;
    auto* raw = reinterpret_cast<uint64_t*>(work);
    auto* extra = reinterpret_cast<ExtraRow*>(counts + producers * 16);
    Bins layout{reinterpret_cast<uint32_t*>(extra + producers * 16 * extra_per_run)};
    auto reserve = [&](uint32_t pass) { return extra + pass * 16 * extra_per_run; };
    // A shortened A cannot swap with B. Reclaim the writer's full
    // table before the Xs partition starts overwriting it.
    if (data.device_rows) gpu.writer.wait();
    gpu.begin("Xs partition");
    gpu.zero(counts, sizeof(Bins::Counts));
    for (uint32_t pass = 0; pass < producers; ++pass) {
        // The generator and scatter use one page. Alternate the next
        // two so a host-bound page can drain during the next pass.
        auto* staged = raw + (1 + pass % 2) * page;
        gpu.generate(work, work + page, pass * xs_page, xs_page);
        gpu.scatter(xs_page, ScatterWords{staged, work, work + page, nullptr, counts + pass * 16, reserve(pass)});
        if (device_b) gpu.copy(data.b + pass * page, staged, page * sizeof(uint64_t));
        else gpu.download_band(data.b + pass * page, staged, page * sizeof(uint64_t));
    }
    if (!device_b) gpu.finish_download();
    layout.finish(gpu, counts, extra, data, 0);

    // With no independent X column, the first half of the X-bits can
    // start in right section 0 of B. It is the last T2 section produced.
    bool const fold = !data.x;
    if (fold) data.x = reinterpret_cast<uint32_t*>(data.b);
    // A folded X column still needs section 2 until the end of T3.
    if (device_b) data.first_device_page = fold ? 24 : 16;
    uint64_t totals[3]{};
    gpu.begin("T1 bands");
    gpu.zero(counts, sizeof(Bins::Counts));
    totals[0] = first_bands(gpu, data, raw, offsets, counts, extra, layout, work_size, device_b);
    layout.finish(gpu, counts, extra, data, 1);
    if (!totals[0]) throw std::runtime_error("empty k28 match table");

    for (uint32_t stage = 1; stage < 3; ++stage) {
        gpu.begin(stage == 1 ? "T2 bands" : "T3 bands");
        gpu.zero(counts, sizeof(Bins::Counts));
        // With thirteen columns, use the two device output pages of
        // a T2 band for its metadata until permutation. This leaves
        // room for both left halves and sorts each right band once.
        // Keep a host left slice staged across parts to save PCIe reads.
        bool const resident_t2 = device_b && stage == 1 && work_size == arena_bytes;
        bool const reuse_right = narrow || full || resident_t2 || (device_b && stage == 2);
        auto const [runs, left_words, keep_left] = left_slice(work_size, stage);
        bool const two_bands = runs == 2 * producers;
        auto const slice_rows = runs * rows_per_run;
        uint32_t const slots = full || resident_t2 ? 2 : 1;
        auto* cols = narrow ? work : work + slots * (stage == 2 ? 6 : 4) * band;
        auto* out = reinterpret_cast<uint64_t*>(cols + 4 * band + left_words);
        uint32_t loaded[2] = {16, 16};
        uint32_t last_bin = 16;
        // The right permutation and its exact target index are shared
        // across all left slices until a sort or scatter reuses that space.
        bool indexed = false;
        uint32_t* sorted = nullptr;
        uint64_t* other = nullptr;
        // The narrow layout reuses its scatter page for the next left
        // input. The other layouts can keep reading it until the next
        // scatter (or the next T3 right-side permutation).
        bool const pipeline = !device_b && !narrow;
        bool pending = false;
        auto release_page = [&] {
            if (pending) gpu.finish_download();
            pending = false;
        };
        auto store_page = [&](uint64_t* dst, uint64_t* src) {
            if (pipeline) {
                gpu.download_band(dst, src, page * sizeof(uint64_t));
                pending = true;
            } else gpu.copy(dst, src, page * sizeof(uint64_t));
        };
        for (uint32_t order = 0; order < producers; ++order) {
            if (fold && stage == 1 && order == 24) {
                // Section 1 of A just lost its second reader. Move the
                // X-bits there before overwriting the start of B.
                auto const start = capacity / 2;
                auto const n = data.device_rows > start ? std::min(data.device_rows - start, capacity / 4) : 0;
                if (n) gpu.copy(data.first(start), data.x, n * sizeof(uint64_t));
                if (n < capacity / 4)
                    gpu.copy(data.first(start + n), data.x + 2 * n, (capacity / 4 - n) * sizeof(uint64_t));
                data.x = nullptr;
            }
            if (fold && stage == 2 && order == 16) {
                // After the second T3 step, section 2 has no readers.
                // Move the X-bits for sections 3 and 0 into it together.
                gpu.apply(aux_words, ParkLastX{data});
                data.reused_right = true;
            }
            auto const [half, part] = visit(order, reuse_right);
            auto const l = cycle[half / 2], r = cycle[half / 2 + 1];
            auto const bin = 4 * r + part;
            uint32_t const pass = stage == 1 ? 2 * bin + half % 2 : half * 4 + part;
            auto const right = layout.read(bin);
            auto const nr = layout.size(bin);
            if (!nr) continue;
            if (last_bin != bin) {
                if (stage == 2) release_page();
                auto* meta = keep_left ? out : reinterpret_cast<uint64_t*>(cols + 4 * band);
                if (resident_t2) meta = data.b + bin * band;
                auto* xs = stage == 2 && !minimum ? reinterpret_cast<uint32_t*>(meta + band) : nullptr;
                gpu.apply(band, LoadRight{right, data, stage, meta, xs, cols, cols + band});
                sorted = gpu.sort(cols, cols + 2 * band, band, nr);
                other = reinterpret_cast<uint64_t*>(sorted == cols ? cols + 2 * band : cols);
                if (minimum && stage == 2) {
                    // The radix temporary is idle until set_offsets.
                    xs = reinterpret_cast<uint32_t*>(offsets);
                    gpu.apply(band, LoadSlice{right, data, nullptr, xs});
                }
                gpu.apply(nr, Permute{meta, xs, other, sorted + band});
                last_bin = bin;
                indexed = false;
            }
            // T2 has no right X-bits. Its permutation indices can
            // hold both output columns when the window is tight.
            uint32_t* mi = nullptr;
            if (stage == 1)
                mi = resident_t2 || work_size <= slice_arena_bytes
                    ? sorted + band : reinterpret_cast<uint32_t*>(out + page);
            auto* x = mi ? mi + page : nullptr;
            auto const begin = l * keys + part * (keys / 4);
            auto const slot = half % slots;
            auto* left_meta = narrow ? raw + 2 * band : raw + slot * 2 * band;
            uint32_t* lx = nullptr;
            if (stage == 2)
                lx = narrow ? reinterpret_cast<uint32_t*>(left_meta + slice_rows)
                            : work + (4 * slots + slot * 2) * band;
            // Each left slice appends into the same bounded page. Check
            // the combined count once before the scatter can read it.
            gpu.begin_matches();
            for (uint32_t i = 0; i < 2 * producers; i += runs) {
                auto const first = i % producers;
                auto const slice = 2 * half + (i / producers ^ (keep_left && !two_bands ? part % 2 : 0));
                auto const left = l * 4 + slice % 4;
                auto const nl = layout.size(left, runs, first);
                if (!nl) continue;
                if (runs < producers || loaded[slot] != slice) {
                    gpu.apply(slice_rows, LoadSlice{layout.read(left), data, left_meta, lx, first});
                    loaded[slot] = slice;
                }
                set_offsets(gpu, offsets, l, bin, nl, nr, keys, sorted);
                if (stage == 1)
                    gpu.second(left_meta, nr, other, sorted, 0, out, mi, x, page, begin, begin + keys / 4, nl, indexed);
                else
                    gpu.third(left_meta, lx, nr, other, sorted + band, sorted, 0, out, page,
                              begin, begin + keys / 4, nl, indexed);
                indexed = true;
            }
            auto const made = gpu.match_count();
            if (made > page) throw Overflow("match exceeded its k28 page");
            totals[stage] += made;
            release_page();
            bool const keep = keep_left && order % 2;
            auto* bins = counts + pass * 16;
            auto const base = pass * page;
            auto* dest = resident_t2 ? data.b + base : out + 2 * page;
            if (narrow) dest = keep ? raw : left_meta;
            if (narrow && !keep) loaded[slot] = 16;
            if (stage == 2) {
                auto* target = data.fragments(pass, 0);
                bool const in_b = pass >= data.first_device_page;
                auto const dst = fragment_page(pass, data.reused_right);
                bool const direct = in_b || (!dst.in_x && dst.offset * page < data.device_rows);
                gpu.scatter(made, ScatterWords{direct ? target : dest, nullptr, nullptr, out, bins,
                                               reserve(pass), in_b ? band : rows_per_run});
                if (!direct) store_page(target, dest);
            } else {
                // The last match has retired its index. Use it for
                // keys and X when there is no spare scatter column.
                if (minimum || resident_t2) indexed = false;
                auto* low = reinterpret_cast<uint16_t*>(minimum || resident_t2 ? offsets : dest + page);
                auto* bits = reinterpret_cast<uint32_t*>(low + page);
                gpu.scatter(made, Scatter{{dest, bits, low}, out, mi, x, bins, rows_per_run, reserve(pass)});
                if (!resident_t2) store_page(data.b + base, dest);
                // With a resident right band neither half needs to read
                // its host keys again. Otherwise keep the first page
                // until its second reader has finished with those keys.
                if (reuse_right) {
                    gpu.copy(data.low(base), low, page * sizeof(uint16_t));
                } else {
                    auto* parked = reinterpret_cast<uint16_t*>(work + 12 * band) + part * page;
                    if (half % 2) {
                        gpu.copy(data.low(bin * band), parked, page * sizeof(uint16_t));
                        gpu.copy(data.low(base), low, page * sizeof(uint16_t));
                    } else {
                        gpu.copy(parked, low, page * sizeof(uint16_t));
                    }
                }
                gpu.apply(page, StoreX{data, bits, pass});
            }
        }
        release_page();
        layout.finish(gpu, counts, extra, data, stage + 1);
        if (!totals[stage]) throw std::runtime_error("empty k28 match table");
    }

    // B is retired after T2 has been matched. Compact the bands there
    // unless they can go straight to the writer during the next sort.
    gpu.begin("T3 band sort");
    // The smallest arena has room for three bands. Leave the previous
    // result alone until its download finishes, and sort the next band
    // in two of the remaining buffers. Radix sort may return either one.
    auto* host_output = device_b ? writer.begin(totals[2], data.a) : data.b;
    auto* input = raw;
    auto* alternate = raw + band;
    auto* previous = raw + 2 * band;
    uint32_t length = 0;
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t const n = layout.size(i);
        if (!n) continue;
        gpu.apply(band, LoadWords{layout.read(i), data, 3, input});
        auto* ordered = gpu.sort_words(input, alternate, n, 52);
        if (!host_output) {
            gpu.copy(data.b + length, ordered, n * sizeof(uint64_t));
        } else {
            gpu.download_band(host_output + length, ordered, n * sizeof(uint64_t));
            if (ordered == input) std::swap(input, previous);
            else std::swap(alternate, previous);
        }
        length += n;
    }
    if (host_output) gpu.finish_download();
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
    uint32_t* short_keys = nullptr;
    uint32_t* xbits = nullptr;
    size_t work_size;
    size_t index_size;
    uint32_t device_key_count;
    uint64_t* device_meta = nullptr;
    uint64_t* device_run = nullptr;
    uint32_t device_rows;
    bool reuse_xbits;
    BandWriter writer;

    template<class Allocate>
    Buffers(StreamingTier tier, int strength, Workspace w, uint64_t* host_output, Allocate allocate)
        : work_size(w.arena), index_size(w.index), device_key_count(2 * w.device_key_words()),
          device_rows(w.device_meta_rows()), reuse_xbits(w.reuse_xbits)
    {
        if (!whole_table(tier) &&
            std::find(band_arenas.begin(), band_arenas.end(), work_size) == band_arenas.end())
            throw std::logic_error("invalid k28 band window");
        if (device_key_count % band || (w.device_words > aux_words && !w.device_xbits()))
            throw std::logic_error("invalid k28 key window");
        if (w.device_meta_pages && (w.device_meta_pages > max_device_meta_pages || !reuse_xbits ||
            w.device_words != aux_words || whole_table(tier) || tier == StreamingTier::Minimal))
            throw std::logic_error("invalid k28 metadata window");
        if (index_size < band_index_bytes(resident_index_prefix(strength) + counters_offset, work_size))
            throw std::logic_error("undersized k28 match index");
        allocate(counter, sizeof(uint64_t), "d_counter");
        allocate(index, index_size + bin_bytes(tier), "d_band_index");
        if (whole_table(tier) || tier == StreamingTier::Minimal)
            allocate(output, capacity * sizeof(uint64_t), "d_band_rows");
        else
            output = host_output;
        if (whole_table(tier)) allocate(alternate, capacity * sizeof(uint64_t), "d_band_alternate");
        allocate(work, work_size, "d_band_arena");
        if (w.stage_runs) allocate(device_run, w.transfer_bytes(), "d_band_transfer");
        if (device_rows) allocate(device_meta, w.metadata_bytes(), "d_band_meta");
        if (device_key_count) allocate(short_keys, w.device_key_words() * sizeof(uint32_t), "d_band_keys");
        if (w.device_xbits()) allocate(xbits, aux_words * sizeof(uint32_t), "d_band_xbits");
    }

    template<class Device>
    Tables run(Device& gpu, StreamingTier tier, int strength,
               uint64_t* meta, uint32_t* keys, uint32_t* x)
    {
        auto* offsets = static_cast<uint64_t*>(index);
        auto* counts = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(index) + index_size);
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
        if (!meta || !output || (device_rows && !device_meta) || (device_key_count && !short_keys) || (device_key_count < capacity && !keys) ||
            (!reuse_xbits && !xbits && !x))
            throw std::logic_error("missing k28 match table");
        auto* bits = reuse_xbits ? nullptr : (xbits ? xbits : x);
        Storage data{meta, output, reinterpret_cast<uint16_t*>(short_keys),
                     reinterpret_cast<uint16_t*>(keys), device_key_count, bits, device_meta, device_rows};
        return banded_match(gpu, data, work, 1u << strength, offsets, counts,
                            tier == StreamingTier::Minimal, work_size, writer);
    }
};

} // namespace pos2gpu::resident
