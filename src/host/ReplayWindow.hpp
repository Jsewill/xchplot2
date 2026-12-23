// Rebuild only the rows needed by the next output window. Partition
// by source edge, never by position in an unordered scatter. Use
// the same exact and prefix indexes as full-band replay.
#pragma once

#include "host/ReplayMatch.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace pos2gpu::resident::replay::window {

// Four bit planes describe which X values belong to each band. A word
// describes 32 X values, spaced one plane-width apart for coalesced reads.
constexpr unsigned xs_count = 1u << 28;
constexpr unsigned words = xs_count / 32;
constexpr unsigned tile = 1u << 24;
constexpr unsigned stride = tile / 32;
static_assert(4 * words * sizeof(uint32_t) == membership);

struct PackBands {
    uint32_t const* keys;
    uint32_t* planes;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        uint32_t masks[4]{};
        for (unsigned bit = 0; bit < 32; ++bit) {
            auto const bin = keys[i + bit * stride] >> 24;
            for (unsigned j = 0; j < 4; ++j) masks[j] |= ((bin >> j) & 1) << bit;
        }
        for (unsigned j = 0; j < 4; ++j) planes[j * words + i] = masks[j];
    }
};

// Only a right input has a prescribed key band. On the left we can
// partition by X itself, visiting one quarter of the words and just the
// two section bits. Every right band still sees the entire left section.
template<bool Left>
struct SelectXs {
    uint32_t* counts;
    uint32_t const* planes;
    uint32_t const* top;
    uint32_t* xs;
    unsigned target;

    POS2_DEVICE_INLINE unsigned bin(uint32_t) const { return 0; }
    POS2_DEVICE_INLINE uint32_t mask(uint32_t i) const
    {
        uint32_t m = UINT32_MAX;
        for (unsigned j = Left ? 2 : 0; j < 4; ++j) {
            auto const plane = j == 3 ? top[i] : planes[(j - (Left ? 2 : 0)) * words + i];
            m &= (target >> j) & 1 ? plane : ~plane;
        }
        return m;
    }
    POS2_DEVICE_INLINE uint32_t weight(uint32_t i) const
    {
#ifdef __CUDA_ARCH__
        return __popc(mask(i));
#else
        return std::popcount(mask(i));
#endif
    }
    POS2_DEVICE_INLINE void store(uint32_t i, unsigned, unsigned dst) const
    {
        for (auto m = mask(i); m && dst < band; m &= m - 1) {
#ifdef __CUDA_ARCH__
            auto const bit = __ffs(m) - 1;
#else
            auto const bit = std::countr_zero(m);
#endif
            auto const base = Left ? (target % 4) * (xs_count / 4) : 0;
            xs[dst++] = base + (i / stride) * tile + (i % stride) + bit * stride;
        }
    }
};

// One T2 slice comes from a quarter of the T1 left section and half
// the T1 right section. Count across all four probes before transferring
// the four selected bins. Store both columns in one contiguous allocation.
constexpr unsigned bin_rows = 2 * rows_per_run;
constexpr unsigned slice_rows = 4 * bin_rows;
constexpr unsigned slice_stride = 2 * slice_rows;
static_assert(slice_stride * sizeof(Word) == slice_bytes);
constexpr unsigned left_runs = 8;
static_assert(right_runs <= ExpandColumns::max_runs && first_slots % left_runs == 0);
static_assert(bin_rows * 5 + ColumnSpan::prefixes * sizeof(uint32_t) <= second_words * sizeof(Word));
static_assert(16 * first_bytes <= column * sizeof(uint32_t));
static_assert(right_runs * first_bytes <= 2 * column * sizeof(uint32_t));
static_assert(left_runs * first_bytes <= column * sizeof(uint32_t));

struct SelectSecond {
    uint32_t* counts;
    uint64_t const* meta;
    uint32_t const* keys;
    uint32_t const* xs;
    Word* dst;
    unsigned section;
    POS2_DEVICE_INLINE unsigned bin(uint32_t i) const { return keys[i] >> 24; }
    POS2_DEVICE_INLINE void store(uint32_t i, unsigned b, unsigned j) const
    {
        if (b / 4 != section || j >= bin_rows) return;
        auto const row = (b % 4) * bin_rows + j;
        dst[row].put(meta[i]);
        dst[row + slice_rows].put((uint64_t(keys[i] & 0xffffff) << 32) | xs[i]);
    }
};

struct ReadLeft {
    Word const* input;
    uint64_t* meta;
    uint32_t* xs;
    POS2_DEVICE_INLINE void operator()(uint32_t i) const
    {
        meta[i] = input[i].get();
        xs[i] = uint32_t(input[i + slice_rows].get());
    }
};

struct SelectFragments {
    uint32_t* counts;
    uint64_t const* fragments;
    uint64_t* dst;
    unsigned first, width;
    POS2_DEVICE_INLINE unsigned bin(uint32_t i) const { return unsigned(fragments[i] >> 52) & 15; }
    POS2_DEVICE_INLINE void store(uint32_t i, unsigned b, unsigned j) const
    {
        if (b - first < width && j < contribution)
            dst[(b - first) * contribution + j] = fragments[i];
    }
};

template<class Device>
class Matcher {
    Device& gpu;
    Buffers const& buf;
    std::function<void()> const& check;
    Slots::Transfer host;
    Word* first_right;
    Word* second_right;
    Word* first_left;
    uint32_t* saved_planes;
    uint64_t* output;
    Word* second_left;
    uint64_t* offsets;
    unsigned keys;
    AesHashKeys hashes;
    uint32_t first_sizes[right_runs][4]{};
    uint32_t left_sizes[first_slots]{};
    uint32_t second_sizes[4][slices_per_source][4]{};
    // T1 uses the first 16 counter sets and the X gather uses the next.
    // Keep the final set live across all probes of the current T3 input.
    uint32_t* fragment_counts() const { return buf.counts + (producers - 1) * 16; }
    SavedBand<saved_rows> accumulated[max_width];
    uint32_t xs_sizes[2][16]{};
    uint64_t first_counts[4]{};
    uint64_t second_counts[4]{};
    uint64_t emitted = 0;
    unsigned window_start = 0;
    unsigned window_width = 0;
    unsigned saved_capacity = 0;
    unsigned left_edge = 0;
    unsigned previous_source = 4;
    unsigned previous_half = 0;

    // Keep both columns of each right bin together. The permanent
    // cache starts on the GPU, then continues in the host table.
    // Early edges can borrow unused tails of unfinished output bands.
    Word* right_bin(unsigned source, unsigned index, unsigned part)
    {
        auto const bin = source * right_bins + index * 4 + part;
        if (source >= buf.plan.cached) {
            auto const extra = bin - buf.plan.cached * right_bins;
            auto& run = accumulated[extra % window_width];
            auto const words = (extra / window_width + 1) * right_bin_bytes / sizeof(uint32_t);
            return reinterpret_cast<Word*>(run.borrow_tail(words, saved_capacity));
        }
        if (bin < buf.plan.device_bins)
            return buf.rows + (buf.plan.host_left() ? 0 : first_slots * first_words) + bin * right_words;
        return second_right + (bin - buf.plan.device_bins) * right_words;
    }

    // T1 right runs are transposed by band so one copy supplies the
    // entire sort. A left probe visits runs in their original order.
    Word* first_run(unsigned part, unsigned i = 0)
    {
        if (part == 3 && buf.plan.device_right_band())
            return reinterpret_cast<Word*>(output + buf.plan.width * contribution) + i * first_words;
        return first_right + (part * right_runs + i) * first_words;
    }

    // Each tile stores 32 strided rows per word. The planes
    // survive every pass. Rebuild full keys only for a sorted right band.
    template<bool Left>
    uint32_t select_xs(unsigned bin, uint32_t* xs)
    {
        auto* counts = buf.counts + 16 * 16;
        gpu.zero(counts, 16 * sizeof(uint32_t));
        auto const begin = Left ? (bin % 4) * (words / 4) : 0;
        auto const offset = (Left ? 2 * words : 0) + begin;
        auto* planes = buf.membership;
        auto* top = buf.membership + begin;
        if (buf.plan.host_planes()) {
            // The raw sort input is vacant before gathering a right bin.
            // At a left probe use the retired half above the gathered Xs.
            planes = Left ? xs + 2 * column : buf.work;
            gpu.copy(planes, saved_planes + offset, Left ? plane / 4 : 3 * plane);
        } else {
            planes += offset;
            top += 3 * words;
        }
        gpu.scatter(Left ? words / 4 : words, SelectXs<Left>{counts, planes, top, xs, bin});
        uint32_t size;
        gpu.read(&size, counts, sizeof(size));
        if (!size || size > band) throw Overflow("k28 replay X band exceeded its row allowance");
        auto& previous = xs_sizes[Left][bin];
        if (previous && size != previous) throw std::runtime_error("inconsistent replay X band");
        previous = size;
        return size;
    }

    // Split the right input by source edge, rather than by key. That
    // way each X edge contributes to only one half of the right input.
    void first(unsigned edge, unsigned section, unsigned neighbor, bool keep_left, bool keep_right)
    {
        auto* cols = buf.work;
        auto* input = cols + 4 * column;
        auto* raw = reinterpret_cast<uint64_t*>(cols);
        gpu.zero(buf.counts, 16 * 16 * sizeof(uint32_t));
        for (unsigned part = 0; part < 4; ++part) {
            check();
            auto const bin = cycle[edge + 1] * 4 + part;
            auto const nr = select_xs<false>(bin, input);
            gpu.hash_rows(nr, XsKeys{hashes, input, raw});
            auto* sorted = gpu.sort_words(raw, raw + band, nr, 24);
            if (buf.plan.prefix_only) gpu.prepare_first(sorted, nr);
            // Reuse whichever half the radix sort retired. Moving the
            // sorted right band first would copy up to 130 MiB per probe.
            auto* xs = sorted == raw ? input : cols;
            auto* pairs = reinterpret_cast<uint64_t*>(xs + 3 * column);
            auto* info = xs + 2 * column;
            auto* packed = reinterpret_cast<Word*>(xs);
            for (unsigned slice = 0; slice < 4; ++slice) {
                auto const i = part * 4 + slice;
                auto const nl = select_xs<true>(cycle[edge] * 4 + slice, xs);
                set_offsets(gpu, offsets, cycle[edge], bin, nl, nr, 4, nullptr);
                // Only the left input changes between slices. The sorted
                // right input and its index live until the next sort.
                auto const n = gpu.first_range(sorted, nr, pairs, info, page, cycle[edge] * 4 + part, 1,
                                               {xs, nl}, slice != 0);
                if (n > page) throw Overflow("k28 replay T1 exceeded its result page");
                IndexedColumn const rows(packed, rows_per_run, first_bytes);
                auto const keep = (keep_left ? 1u << section : 0) | (keep_right ? 1u << neighbor : 0);
                IndexRows<typename Device::Counter> store{rows, pairs, info, nullptr, nullptr, false, keep, 4};
                store_column(gpu, uint32_t(n), store, buf.counts + i * 16);
                if (keep_left)
                    gpu.copy(first_left + i * 4 * first_words, rows.offsets(section * 4), 4 * first_bytes);
                if (keep_right) {
                    for (unsigned b = 0; b < 4; ++b)
                        gpu.copy(first_run(b, 16 * (edge % 2) + i), rows.offsets(neighbor * 4 + b), first_bytes);
                }
            }
        }
        uint32_t counts[16][16];
        gpu.read(counts, buf.counts, sizeof(counts));
        uint64_t total = 0;
        for (unsigned i = 0; i < 16; ++i) {
            for (auto n : counts[i]) {
                if (n > rows_per_run) throw Overflow("k28 replay T1 run exceeded its row allowance");
                total += n;
            }
            if (keep_left) std::copy_n(counts[i] + section * 4, 4, left_sizes + i * 4);
            if (keep_right)
                std::copy_n(counts[i] + neighbor * 4, 4, first_sizes[16 * (edge % 2) + i]);
        }
        if (!total || (first_counts[edge] && first_counts[edge] != total))
            throw std::runtime_error("inconsistent k28 replay T1 count");
        first_counts[edge] = total;
        if (keep_left) left_edge = edge;
    }

    // The input columns retire as soon as the permutation is complete.
    // This leaves columns 4..7 for the left rows and the result page.
    uint64_t* sort_right(uint32_t*& sorted, uint32_t n, uint32_t* xs = nullptr)
    {
        auto* cols = buf.work;
        sorted = gpu.sort(cols, cols + 2 * column, column, n);
        auto* meta = reinterpret_cast<uint64_t*>(cols + 4 * column);
        auto* other = reinterpret_cast<uint64_t*>(sorted == cols ? cols + 2 * column : cols);
        gpu.apply(n, Permute{meta, xs, other, sorted + column});
        if (buf.plan.prefix_only) gpu.prepare(sorted, n);
        return other;
    }

    uint64_t second(unsigned edge, unsigned section, uint32_t (&sizes)[4])
    {
        auto* cols = buf.work;
        auto* input = reinterpret_cast<Word*>(cols + 2 * column);
        auto* meta = reinterpret_cast<uint64_t*>(cols + 4 * column);
        auto* out = reinterpret_cast<uint64_t*>(cols + 7 * column);
        gpu.zero(buf.counts, 16 * sizeof(uint32_t));
        for (unsigned part = 0; part < 4; ++part) {
            auto const bin = cycle[edge + 1] * 4 + part;
            auto const begin = cycle[edge] * keys + part * (keys / 4);
            check();
            uint32_t nr = 0;
            ExpandColumns expand{{input, rows_per_run, first_bytes}, nullptr, meta};
            for (unsigned i = 0; i < right_runs; ++i) {
                expand.start[i] = nr;
                nr += first_sizes[i][part];
            }
            if (!nr) continue;
            gpu.copy(input, first_run(part), right_runs * first_bytes);
            gpu.apply(right_runs * ExpandColumns::threads, expand);
            gpu.hash_rows(nr, PairKeys{hashes, nullptr, meta, cols, cols + column, gpu.cfg.strength - 2});
            uint32_t* sorted;
            auto* right = sort_right(sorted, nr);
            auto* info = sorted + column;
            auto* bits = info + page;
            bool indexed = false;
            gpu.begin_matches();
            for (unsigned i = 0; i < first_slots; i += left_runs) {
                uint32_t nl = 0;
                auto* packed = reinterpret_cast<Word*>(cols + 5 * column);
                ExpandColumns left{{packed, rows_per_run, first_bytes}, nullptr, meta};
                for (unsigned j = 0; j < left_runs; ++j) {
                    left.start[j] = nl;
                    nl += left_sizes[i + j];
                }
                if (!nl) continue;
                gpu.copy(packed, first_left + i * first_words, left_runs * first_bytes);
                gpu.apply(left_runs * ExpandColumns::threads, left);
                set_offsets(gpu, offsets, cycle[edge], bin, nl, nr, keys, sorted);
                gpu.second(meta, nr, right, sorted, 0, out, info, bits, page, begin, begin + keys / 4, nl, indexed);
                indexed = true;
            }
            auto const made = gpu.match_count();
            if (made > page) throw Overflow("k28 replay T2 exceeded its result page");
            gpu.scatter(uint32_t(made), SelectSecond{buf.counts, out, info, bits, second_left, section});
        }
        uint32_t counts[16];
        gpu.read(counts, buf.counts, sizeof(counts));
        uint64_t total = 0;
        for (auto n : counts) {
            if (n > bin_rows) throw Overflow("k28 replay T2 run exceeded its row allowance");
            total += n;
        }
        std::copy_n(counts + section * 4, 4, sizes);
        return total;
    }

    // T2 produces the same slice for either side. Index only the four
    // bins that will be reused on the right. Each has twice as many
    // rows as a regular run and a single prefix directory.
    void save_right(unsigned source, unsigned index, uint32_t const (&counts)[4])
    {
        auto* cols = buf.work;
        auto* meta = reinterpret_cast<uint64_t*>(cols);
        auto* info = cols + column;
        auto* xs = cols + 2 * column;
        auto* full = reinterpret_cast<Word*>(cols + 3 * column);
        IndexedColumn const rows(reinterpret_cast<Word*>(cols + 4 * column), bin_rows, second_words * sizeof(Word));
        unsigned n = 0;
        for (unsigned i = 0; i < 4; ++i) {
            auto* input = second_left + i * bin_rows;
            gpu.apply(counts[i], Unpack{input, input + slice_rows, meta + n, xs + n, info + n, nullptr, i});
            n += counts[i];
        }
        IndexRows<typename Device::Counter> store{rows, meta, info, xs, full, false, 1, 4};
        store_column(gpu, n, store, buf.counts, 4);
        for (unsigned i = 0; i < 4; ++i) {
            auto* dst = right_bin(source, index, i);
            gpu.copy(dst, full + i * bin_rows, counts[i] * sizeof(Word));
            gpu.copy(dst + bin_rows, rows.offsets(i), second_words * sizeof(Word));
        }
    }

    // One T2 input edge supplies the right side of all four bands.
    // Probe it with each left slice exactly once, including the slice
    // produced by that same edge. The matching section is still distinct.
    void third(unsigned edge, uint32_t const (&left)[4], unsigned first_source, unsigned count)
    {
        auto* cols = buf.work;
        auto* input = reinterpret_cast<Word*>(cols + 2 * column);
        auto* meta = reinterpret_cast<uint64_t*>(cols + 4 * column);
        // Right metadata may occupy two columns. Its X values can
        // borrow the output until the permutation, leaving the input
        // slice in column 6 intact across both probes.
        auto* xs = cols + 5 * column;
        auto* out = reinterpret_cast<uint64_t*>(cols + 7 * column);
        auto* right_xs = cols + 7 * column;
        uint32_t nl = 0;
        for (unsigned b = 0; b < 4; ++b) nl += left[b];
        if (!nl) return;
        for (unsigned part = 0; part < 4; ++part) {
            check();
            auto const bin = cycle[edge + 1] * 4 + part;
            auto const begin = cycle[edge] * keys + part * (keys / 4);
            uint32_t nr = 0;
            for (unsigned source = first_source; source < first_source + count; ++source) {
                // The two packed columns must stay below the unpacked
                // metadata. Refill the same input slice for each source.
                constexpr auto rows = slices_per_source * bin_rows;
                static_assert(2 * rows == column);
                uint32_t loaded = 0;
                ExpandColumns expand{{input + rows, bin_rows, second_words * sizeof(Word)}, input,
                                     meta + nr, right_xs + nr, cols + nr, cols + column + nr, bin, nr, false};
                for (unsigned i = 0; i < slices_per_source; ++i) {
                    auto const n = second_sizes[source][i][part];
                    auto* src = right_bin(source, i, part);
                    gpu.copy(input + loaded, src, n * sizeof(Word));
                    gpu.copy(expand.column.offsets(i), src + bin_rows, second_words * sizeof(Word));
                    expand.start[i] = loaded;
                    loaded += n;
                }
                if (loaded) gpu.apply(slices_per_source * ExpandColumns::threads, expand);
                nr += loaded;
            }
            if (!nr) continue;
            uint32_t* sorted;
            auto* right = sort_right(sorted, nr, right_xs);
            uint32_t pos = 0;
            for (unsigned b = 0; b < 4; ++b) {
                gpu.apply(left[b], ReadLeft{second_left + b * bin_rows, meta + pos, xs + pos});
                pos += left[b];
            }
            set_offsets(gpu, offsets, cycle[edge], bin, nl, nr, keys, sorted);
            gpu.begin_matches();
            gpu.third(meta, xs, nr, right, sorted + column, sorted, 0, out, page, begin, begin + keys / 4, nl);
            auto const made = gpu.match_count();
            if (made > page) throw Overflow("k28 replay T3 exceeded its result page");
            gpu.scatter(uint32_t(made), SelectFragments{fragment_counts(), out, output, window_start, window_width});
        }
    }

    // The last left edge survives even when the writer reuses the
    // right table. Store its runs in the same order as first().
    void retain_edge()
    {
        auto const begin = (left_edge % 2) * first_slots;
        for (unsigned i = 0; i < first_slots; ++i) {
            auto const run = (begin + i) / 4;
            auto* dst = first_run(i % 4, run);
            auto const* src = first_left + i * first_words;
            if (buf.plan.host_left()) std::memcpy(dst, src, first_bytes);
            else gpu.copy(dst, src, first_bytes);
            first_sizes[run][i % 4] = left_sizes[i];
        }
    }

    // Generate a complete T2 source, retaining only the four bands
    // needed by this T3 section. One pair of X edges supplies each
    // right half. All four left edges must probe both halves.
    template<class Visit>
    void visit_source(unsigned source, unsigned section, bool reuse_last, Visit visit)
    {
        uint64_t rows = 0;
        // An immediate repeat has a whole half ready. The preceding
        // source in the cycle can reuse just one of its two edges.
        auto const adjacent = previous_source == (source + 1) % 4;
        auto const start = reuse_last ? previous_half : adjacent ? left_edge / 2 : 0;
        for (unsigned step = 0; step < 2; ++step) {
            auto const half = start ^ step;
            if (!step && adjacent) {
                retain_edge();
                first(left_edge ^ 1u, cycle[source], cycle[source + 1], true, true);
            } else if (!reuse_last || step) {
                first(2 * half, cycle[source], cycle[source + 1], false, true);
                first(2 * half + 1, cycle[source], cycle[source + 1], true, true);
            }
            previous_half = half;
            auto const retained = left_edge;
            for (unsigned i = 0; i < 4; ++i) {
                if (i) first((retained + i) % 4, cycle[source], cycle[source + 1], true, false);
                uint32_t counts[4];
                rows += second(source, section, counts);
                visit(half * 4 + i, counts);
            }
        }
        if (!rows || (second_counts[source] && second_counts[source] != rows))
            throw std::runtime_error("inconsistent k28 replay T2 count");
        second_counts[source] = rows;
        previous_source = source;
    }

public:
    Matcher(Device& device, Buffers const& buffers, std::function<void()> const& poll)
        : gpu(device), buf(buffers), check(poll), host(Slots::allocate(table_bytes(buf.plan), buf.plan.stage_host)),
          first_right(reinterpret_cast<Word*>(host.get())), second_right(first_right + host_runs(buf.plan) * first_words),
          first_left(buf.plan.host_left() ?
              second_right + (buf.plan.cached * right_bins - buf.plan.device_bins) * right_words : buf.rows),
          saved_planes(buf.plan.host_planes() ? reinterpret_cast<uint32_t*>(first_left + first_slots * first_words) : nullptr),
          output(reinterpret_cast<uint64_t*>(buf.rows + (buf.plan.host_left() ? 0 : first_slots * first_words) +
                                              buf.plan.device_bins * right_words)),
          second_left(reinterpret_cast<Word*>(buf.work + 6 * column)),
          offsets(static_cast<uint64_t*>(buf.index)), keys(1u << gpu.cfg.strength), hashes(make_keys(gpu.cfg.plot_id.data())) {}

    void prepare()
    {
        gpu.begin("replay membership");
        // Transpose each group of 32 Xs across the full index so that
        // consecutive lanes read consecutive keys in all 32 iterations.
        auto* planes = buf.plan.host_planes() ? buf.work + 4 * column : buf.membership;
        for (unsigned i = 0; i < xs_count; i += tile) {
            check();
            gpu.generate(buf.work, buf.work + tile, i, tile);
            gpu.apply(stride, PackBands{buf.work, planes + i / 32});
        }
        if (buf.plan.host_planes()) {
            gpu.copy(saved_planes, planes, 3 * plane);
            gpu.copy(buf.membership, planes + 3 * words, plane);
        }
        gpu.end();
    }

    template<class Validate>
    uint64_t match(unsigned start, Validate validate, pos2gpu::replay::Receive const& receive)
    {
        window_start = start;
        window_width = pos2gpu::replay::range_width(start, buf.plan.width);
        uint64_t total = 0;
        for (unsigned edge = 0; edge < 4; ++edge) {
            auto const cached = cache_for(buf.plan.cached, window_width, edge);
            saved_capacity = saved_limit(edge);
            for (unsigned source = 0; source < 4; source += cached) {
                gpu.begin("replay right section");
                for (unsigned i = 0; i < cached; ++i) {
                    auto const r = cached - 1 - i;
                    visit_source(source + r, cycle[edge + 1], false, [&](unsigned index, auto const& counts) {
                        std::copy_n(counts, 4, second_sizes[r][index]);
                        save_right(r, index, counts);
                    });
                }
                if (!edge && !source && !start) {
                    uint64_t pairs = 0;
                    for (auto const& partition : xs_sizes) {
                        uint64_t xs = 0;
                        for (auto n : partition) xs += n;
                        if (xs != xs_count) throw std::runtime_error("incomplete k28 replay X table");
                    }
                    for (auto n : first_counts) pairs += n;
                    validate(pairs);
                }
                // Each drain still covers four source pairs. Hold more
                // right sources to amortize each left rebuild across them.
                auto const probes = 4 / cached;
                for (unsigned i = 0; i < 4; i += probes) {
                    gpu.zero(fragment_counts(), 16 * sizeof(uint32_t));
                    gpu.begin("replay left sections");
                    for (unsigned j = i; j < i + probes; ++j)
                        visit_source(left_source(source, j), cycle[edge], !j, [&](unsigned, auto const& counts) {
                            for (unsigned r = 0; r < cached; r += 2) third(edge, counts, r, std::min(cached, 2u));
                        });
                    gpu.end();
                    total += drain(edge == 3 && source + cached == 4 && i + probes == 4, total, receive);
                }
            }
        }
        return total;
    }

    uint64_t written() const { return emitted; }

private:
    // Only the first table is retired. Borrow it for the merged band.
    // The last merge goes straight to the ordinary plot encoder.
    uint64_t drain(bool last, uint64_t previous, pos2gpu::replay::Receive const& receive)
    {
        gpu.begin("replay window sort");
        uint32_t counts[16];
        gpu.read(counts, fragment_counts(), sizeof(counts));
        uint64_t total = 0;
        for (auto n : counts) {
            if (n > contribution) throw Overflow("k28 replay output exceeded its band");
            total += n;
        }
        auto* alternate = reinterpret_cast<uint64_t*>(buf.work);
        auto* values = host.get();
        for (unsigned i = 0; i < window_width; ++i) {
            check();
            auto& run = accumulated[i];
            auto const n = counts[window_start + i];
            auto const count = run.count + n;
            if (!n || count > (last ? band : saved_capacity)) throw Overflow("invalid k28 replay output count");
            auto* sorted = gpu.sort_words(output + i * contribution, alternate, n, 52);
            auto* tail = values + run.count;
            if (buf.plan.stage_host) gpu.copy(tail, sorted, n * sizeof(uint64_t));
            else gpu.read(tail, sorted, n * sizeof(uint64_t));
            auto const bin = window_start + i;
            if ((tail[0] >> 52) != bin || (tail[n - 1] >> 52) != bin || !std::is_sorted(tail, tail + n))
                throw std::runtime_error("invalid sorted GPU replay contribution");
            auto const base = uint64_t(bin) << 52;
            std::span rows(values, count);
            run.merge(base, rows);
            if (last) {
                // The rows now live in the retired table. Release the
                // saved band before starting the encoder's threads.
                run = {};
                receive(0, bin, rows, previous + total);
                emitted += count;
            } else run.save(base, rows);
        }
        gpu.end();
        return total;
    }
};

template<class Device, class Validate>
void generate(Device& gpu, Buffers const& buffers, pos2gpu::replay::Receive const& receive,
              std::function<void()> const& check, Validate validate)
{
    Matcher<Device> matcher(gpu, buffers, check);
    matcher.prepare();
    uint64_t expected = 0;
    for (unsigned start = 0; start < pos2gpu::replay::bands; start += buffers.plan.width) {
        auto const n = matcher.match(start, validate, receive);
        if (!n || n > capacity || (start && expected != n))
            throw std::runtime_error("inconsistent k28 replay fragment count");
        expected = n;
    }
    if (matcher.written() != expected) throw std::runtime_error("incomplete k28 replay fragments");
}

} // namespace pos2gpu::resident::replay::window
