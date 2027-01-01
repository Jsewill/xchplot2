// k28 five-column matching. The normal pool uses seven columns to keep
// both tables intact. Here only a section's two readers keep it alive.
#pragma once

#include "gpu/PortableAttrs.hpp"
#include "host/PlotParameters.hpp"
#include "host/ResidentSizing.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace pos2gpu::resident {

struct Run {
    uint64_t* meta;
    uint32_t* xs;
    uint16_t* low;

    // The bin supplies bits 24..27. The unused byte above the 56 bits
    // of metadata holds bits 16..23, leaving one short per match key.
    POS2_HOST_DEVICE_INLINE uint32_t key(uint32_t bin, uint32_t i) const
    {
        return (bin << 24) | (uint32_t(meta[i] >> 56) << 16) | low[i];
    }
    POS2_HOST_DEVICE_INLINE uint64_t metadata(uint32_t i) const
    {
        return meta[i] & ((uint64_t{1} << 56) - 1);
    }
    Run slice(uint32_t row) const
    {
        return {meta + row, xs ? xs + row : nullptr, low ? low + row : nullptr};
    }
};

struct GatherFirst {
    uint64_t* rows;
    uint64_t const* meta;
    uint32_t* keys;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const row = rows[i];
        keys[i] = uint32_t(row);
        rows[i] = meta[row >> 32];
    }
};

// Counters always include excess rows. Never expose a partial table
// to the next stage or to the writer if a whole bin exceeds capacity.
struct Overflow : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Restore {
    Run output;
    ExtraRow const* rows;
    uint32_t start;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        output.meta[start + i] = rows[i].meta;
        if (output.xs) output.xs[start + i] = rows[i].xs;
        if (output.low) output.low[start + i] = rows[i].low;
    }
};

template<class Device, size_t N, class Destination>
void rebalance(Device& gpu, uint32_t (&sizes)[N][16], uint32_t stride, ExtraRow const* extra,
               Destination destination)
{
    for (unsigned i = 0; i < N; ++i) {
        for (unsigned bin = 0; bin < 16; ++bin) {
            auto& size = sizes[i][bin];
            if (size <= stride) continue;
            uint32_t left = size - stride;
            if (left > extra_per_run) throw Overflow("k28 match exceeded the reserve for an uneven run");
            auto* rows = extra + (i * 16 + bin) * extra_per_run;
            for (unsigned j = 0; j < N && left; ++j) {
                auto& used = sizes[j][bin];
                if (used >= stride) continue;
                auto const count = std::min(left, stride - used);
                gpu.apply(count, Restore{destination(j, bin), rows, used});
                used += count;
                rows += count;
                left -= count;
            }
            if (left) throw Overflow("k28 match exceeded total band capacity");
            size = stride;
        }
    }
}

struct Scatter {
    Run output;
    uint64_t const* meta;
    uint32_t const* keys;
    uint32_t const* xs;
    uint32_t* counts;
    uint32_t stride;
    ExtraRow* extra;
    uint16_t* staged = nullptr;
    uint32_t const* before = nullptr;

    POS2_DEVICE_INLINE uint32_t bin(uint32_t i) const { return keys[i] >> 24; }
    POS2_DEVICE_INLINE void store(uint32_t i, uint32_t bin, uint32_t slot) const
    {
        auto const packed = meta[i] | (uint64_t((keys[i] >> 16) & 255) << 56);
        if (slot >= stride) {
            if (slot - stride < extra_per_run)
                extra[bin * extra_per_run + slot - stride] = {packed, xs ? xs[i] : 0, uint16_t(keys[i])};
            return;
        }
        auto const dst = bin * stride + slot;
        output.meta[dst] = packed;
        if (output.xs) output.xs[dst] = xs[i];
        if (staged && slot - before[bin] < stride / 4)
            staged[bin * (stride / 4) + slot - before[bin]] = uint16_t(keys[i]);
        else
            output.low[dst] = uint16_t(keys[i]);
    }
};

// Store the four input runs and both sets of offsets once per T3 step.
// Indexing arrays in a kernel argument can require a private copy in
// every thread. Reuse the retired T2 counters outside both the sort
// scratch and the exact targets, which start at different offsets on
// CUDA and SYCL.
struct RunIndex {
    Run runs[4];
    uint32_t left[16];
    uint32_t right[4][4];
};

static_assert(sizeof(RunIndex) <= 64 * sizeof(uint32_t));

// All 16 slices of a left section can be concatenated in producer
// order. Only the right side is searched by key.
struct Left {
    uint64_t* meta;
    uint32_t* xs;
    RunIndex const* index;
    uint32_t first_bin, stride;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        uint32_t part = 0;
        for (uint32_t bit = 8; bit; bit >>= 1)
            if (index->left[part + bit] <= i) part += bit;
        auto const src = (first_bin + part % 4) * stride + (i - index->left[part]);
        auto const& run = index->runs[part / 4];
        meta[i] = run.metadata(src);
        xs[i] = run.xs[src];
    }
};

struct Right {
    Run const* runs;
    uint32_t bin, stride;
    uint32_t const* start;
    uint32_t* keys;
    uint32_t* indices;

    POS2_DEVICE_INLINE unsigned producer(uint32_t i) const
    {
        return (i >= start[1]) + (i >= start[2]) + (i >= start[3]);
    }

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const part = producer(i);
        auto const row = i - start[part];
        keys[i] = runs[part].key(bin, bin * stride + row);
        indices[i] = (row << 2) | part;
    }
};

struct PackRight {
    Right input;
    uint64_t* keys;
    uint64_t* meta;

    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const part = input.producer(i);
        auto const src = input.bin * input.stride + (i - input.start[part]);
        auto const& run = input.runs[part];
        keys[i] = (uint64_t(run.key(input.bin, src)) << 32) | run.xs[src];
        meta[i] = run.metadata(src);
    }
};

struct GatherRight {
    Right input;
    uint64_t* meta;
    uint32_t* indices;
    uint32_t const* staged_xs;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        auto const row = indices[i];
        auto const& run = input.runs[row & 3];
        auto const src = input.bin * input.stride + (row >> 2);
        meta[i] = run.metadata(src);
        unsigned const part = row & 3;
        indices[i] = staged_xs && part >= 2 ? staged_xs[(part - 2) * input.stride + (row >> 2)] : run.xs[src];
    }
};

struct SortedRight {
    uint64_t* meta;
    uint32_t* xs;
    uint32_t* keys;
};

// A device can split a quarter into smaller dispatches. Give each
// subrange its exact boundary, including when no row has that key.
struct Offsets {
    uint32_t const* keys;
    uint64_t* offsets;
    uint32_t count, shift, bucket;
    uint64_t base;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        uint32_t first = 0, last = count;
        while (first < last) {
            auto const mid = (first + last) / 2;
            if ((keys[mid] >> shift) < bucket + i) first = mid + 1;
            else last = mid;
        }
        offsets[bucket + i] = base + first;
    }
};

// The previous writer may still be reading the first host table while
// the GPU produces Xs. Claim its slot immediately before reusing that
// memory. The provider belongs to the synchronous pipeline call.
struct SharedWriter {
    std::function<std::span<uint64_t>()> const* acquire = nullptr;
    uint64_t* destination = nullptr;

    void wait() const
    {
        if (!acquire) return;
        if (!destination || !*acquire)
            throw std::logic_error("shared output needs a metadata table and a slot provider");
        auto const slot = (*acquire)();
        if (slot.data() != destination || slot.size() < capacity)
            throw std::logic_error("shared output must occupy the reserved metadata table");
    }
};

struct Tables {
    uint64_t first, second, third;
};

struct Tile {
    uint64_t* data;
    uint32_t count;
};

template<class Device>
uint64_t indexed_first(Device& gpu, uint64_t* a, uint64_t* b, uint32_t* k, uint32_t cap,
                       uint32_t* cache, uint64_t* backup)
{
    auto const section = cap / 4;
    auto const stride = cap / 64;
    uint64_t t1 = 0;
    if (cache) {
        // Compact's key column is on the host. Append a section in
        // device memory and transfer only the rows actually produced.
        gpu.prepare_first(b, 1u << 28);
        for (uint32_t bucket = 0; bucket < 16; bucket += 4) {
            auto const room = std::min<uint32_t>(cap - t1, section + 2 * stride);
            auto const n = gpu.first_range(b, 1u << 28, a + t1, cache, room, bucket, 4);
            if (n > room) throw Overflow("T1 output exceeded its k28 section");
            if (!bucket) gpu.writer.wait();
            gpu.copy(k + t1, cache, n * sizeof(uint32_t));
            t1 += n;
        }
    } else {
        t1 = gpu.first(b, a, k, cap);
        if (t1 > cap) throw std::runtime_error("T1 overflow");
    }
    gpu.begin("T1 sort");
    // Compact can read mapped keys twice (histogram and scatter), then
    // keep all low-bit radix passes on the GPU in the retired T1 tile.
    // If a bin is too large, the input is intact for the full-column path.
    if (!cache || !gpu.indexed(k, b, t1, {reinterpret_cast<uint64_t*>(cache), section / 2})) {
        auto* radix = cache ? reinterpret_cast<uint32_t*>(a) : k;
        if (cache) {
            gpu.copy(backup, a, cap * sizeof(uint32_t));
            gpu.copy(radix, k, t1 * sizeof(uint32_t));
        }
        if (!gpu.indexed(radix, b, t1)) throw Overflow("T1 index does not fit the retired key column");
        if (cache) gpu.copy(a, backup, cap * sizeof(uint32_t));
    }
    gpu.apply(t1, GatherFirst{b, a, k});
    return t1;
}

template<class Device>
uint64_t sectioned_first(Device& gpu, uint64_t* a, uint64_t* b, uint32_t* k, uint32_t cap, uint32_t* counts)
{
    // T2 reads T1 metadata in four fixed sections. Sort the low bits
    // in each section instead of building a global permutation.
    constexpr uint32_t sections = plot_format::sections;
    auto const stride = cap / sections;
    auto* counters = reinterpret_cast<uint64_t*>(counts);
    std::array<uint64_t, sections> sizes;
    if (!gpu.first_sections(b, a, k, stride, counters)) return 0;
    gpu.read(sizes.data(), counters, sizeof(sizes));
    uint64_t total = 0;
    for (auto n : sizes) {
        // The sorted Xs in B must survive until all four sizes are
        // known. A skewed section can then retry the ordinary index.
        if (n > stride) return 0;
        total += n;
    }
    gpu.validate_first(total);
    gpu.begin("T1 sort");
    // Reuse the first half of B as temporary metadata and the second
    // as one contiguous key stream. T2 will clear the scatter counters.
    auto* packed = reinterpret_cast<uint32_t*>(b) + cap;
    auto* dest = packed;
    for (uint32_t i = 0; i < sections; ++i) {
        auto const n = sizes[i];
        if (!n) continue;
        gpu.sort_first(k + i * stride, dest, a + i * stride, b, n);
        dest += n;
    }
    gpu.copy(k, packed, total * sizeof(uint32_t));
    return total;
}

template<class Device>
Tables match(Device& gpu, uint64_t* a, uint64_t* b, uint32_t* k, uint32_t cap,
             uint32_t keys, uint64_t* offsets, uint32_t* counts,
             uint32_t* cache = nullptr, uint64_t* backup = nullptr)
{
    auto const section = cap / 4;
    auto const tile = cap / 16;
    auto const stride = cap / 64;
    auto const width = keys / 4;
    // Successive (left, right) sections. The wraparound edge uses
    // section zero for the final time in the fourth step.
    constexpr uint32_t cycle[] = {0, 2, 1, 3, 0};

    gpu.begin("Xs gen+sort");
    gpu.xs(b, a, cap);
    gpu.begin("T1 match");
    uint64_t t1 = cache ? 0 : sectioned_first(gpu, a, b, k, cap, counts);
    bool const sectioned = t1 != 0;
    if (!sectioned) t1 = indexed_first(gpu, a, b, k, cap, cache, backup);
    gpu.prepare(k, t1);
    std::vector<uint64_t> coarse(4 * keys + 1);
    gpu.read(coarse.data(), offsets, coarse.size() * sizeof(uint64_t));
    for (uint32_t s = 0; s < 4; ++s) {
        auto const n = coarse[(s + 1) * keys] - coarse[s * keys];
        if (n > section) throw Overflow("T1 section exceeded its k28 allocation");
        if (!sectioned) gpu.copy(a + s * section, b + coarse[s * keys], n * sizeof(uint64_t));
    }
    if (coarse[3 * keys] < 5 * cap / 8) throw Overflow("T1 keys overlap the next table");

    // In units of 32-bit columns, two 7/8-column runs and a 1/4-column
    // output tile exactly fill B. When runs 2 and 3 are needed, A's
    // sections 2 and 1 have lost both readers. The right-hand keys in
    // K are dead after their first read, except for section zero.
    auto contiguous = [section](uint64_t* base) {
        auto* xs = reinterpret_cast<uint32_t*>(base + section);
        return Run{base, xs, reinterpret_cast<uint16_t*>(xs + section)};
    };
    Run runs[] = {contiguous(b), contiguous(b + 7 * cap / 16),
                  {a + 2 * section, k + section, reinterpret_cast<uint16_t*>(k + 2 * section)},
                  {a + section, k + 5 * cap / 8, reinterpret_cast<uint16_t*>(k + 7 * cap / 8)}};
    auto* meta = b + 7 * cap / 8;
    auto* mi = reinterpret_cast<uint32_t*>(meta + tile);
    auto* x = mi + tile;
    gpu.begin("T2 match + partition");
    gpu.zero(counts, 64 * sizeof(uint32_t));
    auto* extra = reinterpret_cast<ExtraRow*>(counts + 64);
    for (uint32_t step = 0; step < 4; ++step) {
        auto const l = cycle[step], r = cycle[step + 1];
        auto const lo = coarse[l * keys], ro = coarse[r * keys];
        Run dest = runs[step];
        bool const stage_keys = cache && step >= 2;
        auto* staged = stage_keys ? reinterpret_cast<uint16_t*>(cache + section) : nullptr;
        auto* before = stage_keys ? reinterpret_cast<uint32_t*>(staged + tile) : nullptr;
        auto* bins = counts + step * 16;
        uint32_t starts[16]{};
        if (stage_keys) dest.xs = cache;
        for (uint32_t part = 0; part < 4; ++part) {
            auto const begin = l * keys + part * width;
            gpu.begin_matches();
            gpu.second(a + l * section, lo, a + r * section, k + ro, ro,
                       meta, mi, x, tile, begin, begin + width);
            auto const n = gpu.match_count();
            if (n > tile) throw Overflow("T2 output exceeded its k28 tile");
            if (stage_keys) gpu.copy(before, bins, 16 * sizeof(uint32_t));
            gpu.scatter(n, Scatter{dest, meta, mi, x, bins, stride, extra + step * 16 * extra_per_run, staged, before});
            if (stage_keys) {
                // Each tile has a quarter of each run in the cache. When
                // a bin exceeds its share the scatter stores the extra
                // rows directly in the destination. Never overwrite them.
                uint32_t ends[16];
                gpu.read(ends, bins, sizeof(ends));
                for (unsigned bin = 0; bin < 16; ++bin) {
                    auto const begin = starts[bin];
                    auto const end = std::min({ends[bin], begin + stride / 4, stride});
                    if (begin < end)
                        gpu.copy(dest.low + bin * stride + begin, staged + bin * (stride / 4),
                                 (end - begin) * sizeof(uint16_t));
                    starts[bin] = ends[bin];
                }
            }
        }
        if (stage_keys) gpu.copy(runs[step].xs, cache, section * sizeof(uint32_t));
    }

    uint32_t sizes[4][16];
    gpu.read(sizes, counts, sizeof(sizes));
    rebalance(gpu, sizes, stride, extra, [&](unsigned i, unsigned bin) {
        return runs[i].slice(bin * stride);
    });
    uint32_t prefix[17]{};
    for (uint32_t bin = 0; bin < 16; ++bin) {
        auto end = prefix[bin];
        for (auto const& run : sizes) end += run[bin];
        prefix[bin + 1] = end;
        coarse[bin * width] = prefix[bin];
    }
    coarse[4 * keys] = prefix[16];
    gpu.write(offsets, coarse.data(), coarse.size() * sizeof(uint64_t));

    // The left slice occupies A0 and K0. Reuse the raw T2 tile as
    // four radix columns for the right slice, then as meta, X and key.
    // After decoding each left section except zero, its four input
    // spans are available to receive T3. The first step uses A3.
    gpu.begin("T3 sort + match");
    auto* index = reinterpret_cast<RunIndex*>(counts);
    RunIndex inputs{{runs[0], runs[1], runs[2], runs[3]}, {}, {}};
    Tile result[16]{};
    uint64_t total = 0;
    for (uint32_t step = 0; step < 4; ++step) {
        auto const l = cycle[step], r = cycle[step + 1];
        auto* left_xs = cache ? cache : k;
        uint32_t length = 0;
        for (uint32_t i = 0; i < 16; ++i) {
            inputs.left[i] = length;
            length += sizes[i / 4][4 * l + i % 4];
        }
        for (unsigned part = 0; part < 4; ++part)
            for (unsigned i = 1; i < 4; ++i)
                inputs.right[part][i] = inputs.right[part][i - 1] + sizes[i - 1][4 * r + part];
        gpu.write(index, &inputs, sizeof(inputs));
        gpu.apply(length, Left{a, left_xs, index, 4 * l, stride});
        auto output = [&](unsigned i) { return step ? runs[i].meta + l * tile : a + 3 * section + i * tile; };
        for (uint32_t part = 0; part < 4; ++part) {
            auto const bin = 4 * r + part;
            uint32_t const n = prefix[bin + 1] - prefix[bin];
            if (!n) continue;
            auto* words = reinterpret_cast<uint32_t*>(meta);
            Right right{index->runs, bin, stride, index->right[part], words, words + tile};
            auto* out = output(part);
            auto* spare = part + 1 < 4 ? output(part + 1) : nullptr;
            // Carry metadata through the radix passes when two unfilled
            // output tiles are available. The last part has only its own
            // tile. Mapped runs still need the staged X reads below.
            SortedRight sorted{};
            if constexpr (requires { gpu.sort_packed(right, meta, out, spare, tile, n); }) {
                if (!cache && spare) sorted = gpu.sort_packed(right, meta, out, spare, tile, n);
            }
            if (!sorted.keys) {
                gpu.apply(n, right);
                sorted.keys = gpu.sort(words, mi, tile, n);
                sorted.meta = sorted.keys == words ? meta + tile : meta;
                sorted.xs = sorted.keys + tile;
                auto* staged_xs = cache ? cache + section : nullptr;
                if (cache) {
                    for (unsigned j = 2; j < 4; ++j)
                        gpu.copy(staged_xs + (j - 2) * stride, runs[j].xs + bin * stride, sizes[j][bin] * sizeof(uint32_t));
                }
                gpu.apply(n, GatherRight{right, sorted.meta, sorted.xs, staged_xs});
            }
            if (width > 1)
                gpu.apply(width - 1, Offsets{sorted.keys, offsets, n, gpu.target_bits(), bin * width + 1, prefix[bin]});
            auto const begin = l * keys + part * width;
            gpu.begin_matches();
            gpu.third(a, left_xs, prefix[l * 4], sorted.meta, sorted.xs, sorted.keys, prefix[bin],
                      out, tile, begin, begin + width);
            auto const produced = gpu.match_count();
            if (produced > tile) throw Overflow("T3 output exceeded its k28 tile");
            result[step * 4 + part] = {out, uint32_t(produced)};
            total += produced;
        }
    }
    // A0 and the first quarter of each recycled section have no
    // output. Evacuate the six B tiles there without a host transfer.
    gpu.begin("T3 compact");
    unsigned next = 0;
    for (unsigned i = 4; i < 16; ++i) {
        auto& t = result[i];
        if (i % 4 >= 2 || !t.count) continue;
        auto* parked = a + (next < 4 ? next : (next - 3) * 4) * tile;
        ++next;
        gpu.copy(parked, t.data, t.count * sizeof(uint64_t));
        t.data = parked;
    }
    auto* dest = b;
    for (auto t : result) {
        if (!t.count) continue;
        gpu.copy(dest, t.data, t.count * sizeof(uint64_t));
        dest += t.count;
    }
    gpu.end();
    return {t1, prefix[16], total};
}

} // namespace pos2gpu::resident
