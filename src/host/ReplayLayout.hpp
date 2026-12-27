// Storage and traversal geometry shared by native CUDA and SYCL k28 replay.
#pragma once

#include "host/GpuReplay.hpp"
#include "host/PlotParameters.hpp"
#include "host/ReplayBand.hpp"
#include "host/ResidentSizing.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace pos2gpu::resident::replay {

using pos2gpu::replay::Packing;
using pos2gpu::replay::Method;
using pos2gpu::replay::WindowInputs;

// T1 probes a full right band with a quarter-section of Xs. T2 and
// T3 use half-sized right sorts and probe each half independently.
// Either way a band produces four pages. Each probe has the complete
// key domain, so even equal keys split between halves are preserved.
constexpr unsigned producers = resident::producers * 2;
constexpr unsigned page = capacity / producers;
constexpr unsigned rows_per_run = page / 16;
constexpr unsigned column = band / 2;
constexpr size_t arena = 8 * size_t(column) * sizeof(uint32_t);
constexpr std::array packings{Packing::whole, Packing::halves, Packing::fourths, Packing::eighths, Packing::sixteenths};
// Narrowest width for each distinct number of ranges over 16 bands.
// A short final range still rebuilds the same input tables.
constexpr std::array range_widths{16u, 8u, 6u, 4u, 3u, 2u, 1u};
constexpr size_t slot_bytes = 7 * rows_per_run;
// Round each X band separately so its last probe can release it
// without touching a peer. Never split a band between memory types.
constexpr unsigned xs_slots = (band * sizeof(uint32_t) + slot_bytes - 1) / slot_bytes;

// The first right section is still needed for the last left probe.
// Each of its 16 pages adds four pairs of right runs and four left
// metadata runs with two shared X runs. Subsequent probes release
// 32 T1 slots before adding 28 T2 slots.
constexpr unsigned table_slots = 16 * producers;
constexpr unsigned slots = table_slots + 14 * (producers / 4);
// A single pass retains both columns of all four T2 sections. At the
// high-water mark one quarter of T1 is still live, or equivalently the
// first T3 edge has been built before any T2 section can retire.
constexpr unsigned full_slots = 2 * table_slots + table_slots / 4;
constexpr unsigned readback_slots = (band * sizeof(uint64_t) + slot_bytes - 1) / slot_bytes;
constexpr size_t replay_reserve = size_t{256} << 20;
constexpr size_t full_overhead = replay_reserve + run_window_bytes;
constexpr uint64_t cache_margin = uint64_t{416} << 20;
// Compiled SYCL kernels remain resident across passes and plots.
// Charge the same overhead during matching and output.
#ifdef XCHPLOT2_NATIVE_CUDA
constexpr size_t table_overhead = full_overhead;
constexpr size_t staged_reserve = 0;
// Ordered readback needs no host merge. Native CUDA also avoids the
// SYCL kernel cache, so its direct writer can run in a smaller grant.
constexpr size_t ordered_overhead = size_t{224} << 20;
#else
constexpr size_t table_overhead = full_overhead + (size_t{64} << 20);
constexpr size_t ordered_overhead = table_overhead - run_window_bytes;
// The staged runtime keeps host allocations beyond the one registered
// transfer window. Leave room for them on repeated members as well.
constexpr size_t staged_reserve = size_t{64} << 20;
#endif
static_assert(table_slots + 4 * xs_slots <= slots);
static_assert(slot_bytes % sizeof(uint64_t) == 0);

// T2 inputs that are only ever probed from the left need no key.
enum class Field { pair, key_x, x };

// Jointly retire sixteen runs. Their variable-width columns can share
// slots inside that group without keeping an earlier group alive.
struct ColumnSpan {
    static constexpr unsigned parts = 16;
    static constexpr unsigned prefixes = 1u << 12;

    unsigned offset, head, tail;
    constexpr ColumnSpan(unsigned size, unsigned run)
        : offset(run * size % parts),
          head(offset ? std::min(parts - offset, size) : 0), tail(size - head) {}
};

// A smaller producer reduces both the radix buffers and the result
// page. Keep at least eight standard deviations of room per bin when
// splitting runs. All scatter counts are checked before reading them.
struct Shape {
    static constexpr unsigned max_runs = producers * (unsigned(packings.back()) / 2);
    unsigned runs, rows, page_rows, stride, x_slots, fragment_runs, range_slots, total_slots;
    size_t slot_size, counts_size, work_size;
    bool sliced;
    unsigned width = pos2gpu::replay::bands;
    // Group sizing starts from the largest host layout. Remove the
    // staging allowance only when a direct transfer is selected.
    size_t overhead = table_overhead + staged_reserve;

    // A prefix directory costs the same for every run. Round each
    // column to sixteenths of a slot so even the smallest sorts fit.
    constexpr unsigned parts(Field field) const
    {
        auto const data = field == Field::pair ? 11 * rows / 2 : field == Field::key_x ? 5 * rows : 2 * rows;
        auto const directory = ColumnSpan::prefixes * sizeof(uint32_t);
        auto const unit = slot_size / ColumnSpan::parts;
        return unsigned((directory + data + unit - 1) / unit);
    }

    explicit constexpr Shape(Packing packing = Packing::whole, bool wide_probes = false, Method method = Method::packed)
        : runs(producers * std::max(1u, unsigned(packing) / 2)),
          rows(packing == Packing::sixteenths ? (1u << 15) + 1536 :
               packing == Packing::eighths ? (1u << 16) + 2048 :
               packing == Packing::fourths ? (1u << 17) + 3072 : rows_per_run),
          page_rows(16 * rows), stride(packing > Packing::whole ? page_rows : 2 * page_rows),
          x_slots((runs * 4 + 6) / 7),
          fragment_runs(runs / (method == Method::halves ? 2 : method == Method::quarters ? 4 : 1)),
          range_slots((fragment_runs * 8 + 6) / 7),
          // Two edges keep six left-only runs and two full sections
          // (eight runs each) beside the last four T1 runs.
          total_slots(method == Method::halves ? 26 * runs :
                      method == Method::quarters ? slots * (runs / producers) : 36 * runs),
          slot_size(7 * rows), counts_size(runs * 16 * sizeof(uint32_t)),
          work_size((packing == Packing::whole ? 8 : wide_probes ? 14 : 11) * stride * sizeof(uint32_t)),
          sliced(packing > Packing::whole) {}

    explicit constexpr Shape(pos2gpu::replay::Plan const& plan) : Shape(plan.packing, plan.wide_probes, plan.method)
    {
        width = plan.width;
        if (plan.indexed_runs) {
            // A section spans four bins. Each T2 bin needs metadata
            // plus one indexed column. T1 needs only its pair column.
            auto const pair = parts(Field::pair);
            auto const full = 16 + parts(Field::key_x);
            auto const left = 16 + parts(Field::x);
            // A full walk adds the first T3 section before releasing
            // T2. Two edges retain one T1 section up to the end of T2.
            // One edge peaks earlier, before the first T1 release.
            // Allow a partial slot per bin for split right probes.
            if (plan.packed()) total_slots = (full + 4) * runs;
            else if (plan.halves()) total_slots = (pair + 2 * full + left) * (runs / 4) + 4;
            else total_slots = pair * runs + (full + left) * (runs / 16) + 4;
        }
        // Only an unsplit, fully sorted band can go straight to the writer.
        if (plan.tiled_readback)
            range_slots = (pos2gpu::replay::tile_rows * sizeof(uint64_t) + slot_size - 1) / slot_size;
        // Only a staged transfer reserves a registered run window.
        if (!plan.stage_host) overhead -= run_window_bytes + staged_reserve;
        if (!plan.stage_host && plan.tiled_readback) overhead = ordered_overhead;
    }

    // Each T3 run has one slot per band. Keep space for all of those
    // fragments plus the contiguous readback ranges in host RAM.
    constexpr unsigned readback_end(unsigned device_slots) const
    {
        return std::max(16 * x_slots, std::max(device_slots, 16 * fragment_runs) + (sliced ? 2 : 1) * range_slots);
    }

    constexpr uint64_t saved_bytes() const
    {
        auto const previous = pos2gpu::replay::sections * (runs - fragment_runs) / runs;
        return previous * pos2gpu::replay::quarter_bytes * width / pos2gpu::replay::bands;
    }

    constexpr uint64_t delivery(unsigned device_slots) const
    {
        return (readback_end(device_slots) - device_slots) * slot_size + saved_bytes() + overhead;
    }

    constexpr uint64_t host(unsigned device_slots) const
    {
        return (total_slots - device_slots) * slot_size + saved_bytes() + overhead;
    }

    constexpr uint64_t releasable(pos2gpu::replay::Plan const& plan) const
    {
        return plan.host_budget() - delivery(plan.device_slots);
    }
};
static_assert(Shape{}.work_size == arena && Shape{}.x_slots == xs_slots && Shape{}.range_slots == readback_slots);
static_assert(Shape{}.total_slots == full_slots);
static_assert(Shape{Packing::halves}.work_size == 11 * size_t(column / 2) * sizeof(uint32_t));
static_assert(Shape{Packing::halves, true}.work_size == 7 * size_t(column) * sizeof(uint32_t));
static_assert(Shape{Packing::fourths}.work_size < (size_t{91} << 20));
static_assert(Shape{Packing::eighths}.work_size < (size_t{46} << 20));
static_assert(Shape{Packing::fourths, true}.work_size < (size_t{116} << 20));
static_assert(Shape{Packing::eighths, true}.work_size < (size_t{58} << 20));
static_assert(Shape{Packing::sixteenths}.work_size < (size_t{24} << 20));
static_assert(Shape{Packing::sixteenths, true}.work_size < (size_t{30} << 20));

// The widest indexed column still fits in its original staging slot.
static_assert(Shape(packings.back()).parts(Field::pair) <= ColumnSpan::parts);

// A pass covers complete final bands. Keep the newest output on the
// GPU and earlier contributions compressed on the host. Larger grants
// retain more T2 sources for each visit to the left input.
namespace window {
constexpr size_t membership = size_t{1} << 27;
constexpr unsigned first_slots = producers;
constexpr unsigned second_slots = 4 * 2 * 2;
constexpr unsigned source_slots = 2 * producers;
constexpr unsigned right_runs = source_slots / 4;
constexpr unsigned slices_per_source = source_slots / second_slots;
constexpr size_t slice_bytes = second_slots * slot_bytes;

// A window keeps one T1 run per bin and two runs per T2 bin.
// Use the ordinary indexed column widths. Each T2 bin also has
// its full metadata column, adjacent even when split across devices.
constexpr unsigned first_words = rows_per_run / ColumnSpan::parts * Shape{}.parts(Field::pair);
constexpr unsigned second_words = 2 * rows_per_run / ColumnSpan::parts * Shape{}.parts(Field::key_x);
constexpr unsigned right_words = 2 * rows_per_run + second_words;
constexpr unsigned right_bins = 4 * slices_per_source;
constexpr size_t first_bytes = 7 * first_words;
constexpr size_t right_bin_bytes = 7 * right_words;
static_assert(first_bytes % 8 == 0 && right_bin_bytes % 8 == 0);
static_assert(slices_per_source == 8);
// One T3 edge and one T2 source edge contribute 1/16 of each band.
// Only the newest contribution needs full-width rows.
constexpr unsigned sources = 16;
constexpr unsigned contribution = band / sources;
constexpr unsigned saved_rows = band - contribution;
constexpr size_t plane = membership / 4;
constexpr size_t saved_band = SavedBand<saved_rows>::bytes();
constexpr unsigned max_width = pos2gpu::replay::bands;

// Build the right sources in reverse order, then revisit the last
// one first on the left. Walking backwards also lets each subsequent
// source use the preceding left section as its right input.
constexpr unsigned left_source(unsigned first, unsigned visit)
{
    return (first + 4 - visit) % 4;
}

constexpr size_t device_membership(pos2gpu::replay::Plan const& plan)
{
    return plan.host_planes() ? plane : membership;
}

// The merge borrows the retired T1 right input. Three of its four
// bands suffice, so the last band can stay on the device throughout.
constexpr unsigned host_runs(pos2gpu::replay::Plan const& plan)
{
    return source_slots - (plan.device_right_band() ? right_runs : 0);
}

constexpr unsigned retained_bins(pos2gpu::replay::Plan const& plan)
{
    return plan.cached * right_bins + plan.extra_bins;
}

constexpr size_t table_bytes(pos2gpu::replay::Plan const& plan)
{
    auto const host_bins = retained_bins(plan) - plan.device_bins;
    return host_runs(plan) * first_bytes + host_bins * right_bin_bytes +
           (plan.host_left() ? first_slots * first_bytes : 0) + (plan.host_planes() ? 3 * plane : 0);
}

constexpr size_t device_bytes(pos2gpu::replay::Plan const& plan)
{
    return (plan.host_left() ? 0 : first_slots * first_bytes) + plan.device_bins * right_bin_bytes +
           plan.width * contribution * sizeof(uint64_t) + (plan.device_right_band() ? right_runs * first_bytes : 0);
}

// Preserve complete T2 bins. The left T1 rows can move to RAM
// independently of the three bit planes used for X selection.
constexpr pos2gpu::replay::Plan layout(unsigned width, unsigned cached, WindowInputs inputs, bool stage_host,
                                      unsigned device_bins = 0, bool prefix_only = false, unsigned extra_bins = 0)
{
    pos2gpu::replay::Plan plan{0, stage_host, Method::windows};
    plan.width = width;
    plan.cached = cached;
    plan.extra_bins = extra_bins;
    plan.inputs = inputs;
    plan.prefix_only = prefix_only;
    plan.device_bins = device_bins;
    plan.device_slots = (device_bytes(plan) + slot_bytes - 1) / slot_bytes;
    auto const reserve = stage_host ? table_overhead + staged_reserve : ordered_overhead;
    plan.ram = table_bytes(plan) + width * saved_band + reserve;
    return plan;
}

// Each edge adds at most four contributions per band. Its final
// contribution can merge directly into the encoder on the last edge.
constexpr unsigned saved_limit(unsigned edge)
{
    return std::min(saved_rows, 4 * (edge + 1) * contribution);
}

// Reserve every row that this edge can append before lending low words
// to the right inputs. In the short final range, whole bands are idle.
struct BandSpace
{
    using Band = SavedBand<saved_rows>;
    unsigned width, active, limit;

    static constexpr unsigned per_band(unsigned reserved)
    {
        auto const words = Band::low_words(saved_rows) - Band::low_words(reserved);
        return unsigned(words * sizeof(uint32_t) / right_bin_bytes);
    }
    constexpr unsigned bins() const
    {
        return active * per_band(limit) + (width - active) * per_band(0);
    }
    constexpr unsigned sources(unsigned retained) const
    {
        return std::bit_floor(std::min(4u, (retained + bins()) / right_bins));
    }
    uint32_t* borrow(Band* bands, unsigned bin) const
    {
        if (bin >= bins()) throw std::logic_error("short k28 replay window");
        auto const live = active * per_band(limit);
        if (bin < live)
            return bands[bin % active].borrow_tail((bin / active + 1) * right_bin_bytes / sizeof(uint32_t), limit);
        auto const idle = width - active;
        bin -= live;
        return bands[active + bin % idle].borrow_tail((bin / idle + 1) * right_bin_bytes / sizeof(uint32_t), 0);
    }
};

// Keep only the bins that save an actual source rebuild. A power of
// two is required to pair every left source with every right source.
constexpr unsigned useful_bins(unsigned width, unsigned available)
{
    unsigned required = right_bins;
    for (unsigned start = 0; start < max_width; start += width) {
        auto const active = pos2gpu::replay::range_width(start, width);
        for (unsigned edge = 0; edge < 4; ++edge) {
            BandSpace const space{width, active, saved_limit(edge)};
            auto const needed = space.sources(available) * right_bins;
            if (needed > space.bins()) required = std::max(required, needed - space.bins());
        }
    }
    return required;
}

struct Reads {
    unsigned sources = 0;
    unsigned probes = 0;
    unsigned host_bins = 0;

    // Estimate link traffic independently of the GPU scan cost. A source
    // rebuild visits both halves and probes each with four left inputs.
    // Each cached T2 bin crosses the link once on save and once per left
    // slice. Count the host loans from unfinished output as well.
    constexpr uint64_t transfer_bytes(pos2gpu::replay::Plan const& plan) const
    {
        auto const right = uint64_t(host_runs(plan)) * first_bytes * (2 + 8);
        auto const left = plan.host_left() ? uint64_t(first_slots) * first_bytes * 8 * (1 + 4) : 0;
        auto const planes = plan.host_planes() ? uint64_t(plane) * 9 * (4 * 3 + 16 / 4) : 0;
        return 4 * uint64_t(sources) * (right + left + planes) +
            uint64_t(host_bins) * right_bin_bytes * (1 + 4 * slices_per_source);
    }
};

constexpr Reads reads(pos2gpu::replay::Plan const& plan)
{
    Reads total;
    for (unsigned i = 0; i < plan.ranges(); ++i) {
        auto const width = pos2gpu::replay::range_width(i * plan.width, plan.width);
        for (unsigned edge = 0; edge < 4; ++edge) {
            auto const cached = BandSpace{plan.width, width, saved_limit(edge)}.sources(retained_bins(plan));
            // Normalize the four sources to one full input table.
            total.sources += 1 + 4 / cached;
            auto const bins = cached * right_bins;
            total.host_bins += (bins - std::min(bins, plan.device_bins)) * (4 / cached);
            // T3 visits each right source with 32 left slices. Each
            // left slice sees four bins, up to two sources at once.
            total.probes += 8 + 4 / std::min(2u, cached);
        }
    }
    return total;
}
static_assert(slice_bytes <= column * sizeof(uint32_t));
static_assert((source_slots - right_runs) * first_bytes >= band * sizeof(uint64_t));
static_assert(saved_band < (58u << 20));
static_assert(layout(4, 1, WindowInputs::device, false).ram <= (1ULL << 30));
static_assert(layout(1, 1, WindowInputs::host_left_and_planes, false).ram <= (1ULL << 30));
}

// The directory and radix scratch share the same allocation. Full bands
// need twice the sort space of halves, even with a prefix directory.
constexpr size_t replay_index_bytes(int strength, pos2gpu::replay::Plan const& plan)
{
    if (!plan.prefix_only) return index_bytes(strength, 0);
    // The fine directory grows by powers of two. Its end offsets and
    // coarse table rule out a full 8 MiB of entries in an 8 MiB budget.
    // Small sorts can use the same prefix depth with less radix scratch.
    return resident_index_prefix(strength) + 2 * match_index_budget / std::min(4u, unsigned(plan.packing));
}

// Both radix buffers occupy all eight columns. Once the sort finishes,
// a whole-band probe needs only 5 columns, two 7-byte input slices
// (7/8 column) and a column for matches. Lend the remaining 1 1/8
// columns to the exact match index, never to the radix workspace.
constexpr size_t sort_reuse(pos2gpu::replay::Plan const& plan)
{
    return plan && !plan.windowed() && !plan.sliced() && !plan.prefix_only
        ? 9 * size_t(column) / 8 * sizeof(uint32_t) : 0;
}

constexpr size_t peak(int strength, pos2gpu::replay::Plan plan)
{
    Shape const shape(plan);
    return shape.work_size - sort_reuse(plan) + shape.counts_size + replay_index_bytes(strength, plan) + sizeof(uint64_t)
        + plan.device_slots * shape.slot_size + (plan.windowed() ? window::device_membership(plan) : 0);
}

struct ProbeLayout {
    bool widened;
    unsigned pieces, pages, stride;
    explicit constexpr ProbeLayout(unsigned stage, Packing packing, bool wide_probes = false)
        : widened(stage > 1 && packing > Packing::whole && wide_probes),
          pieces((stage == 1 ? 1 : 2) * (widened ? unsigned(packing) / 2 : unsigned(packing))),
          pages(Shape(packing).runs / 16), stride(widened ? 2 * Shape(packing).page_rows : Shape(packing).stride) {}
    constexpr unsigned steps() const { return 4 * pieces; }
    constexpr unsigned slices() const { return pages / pieces; }
    constexpr unsigned left_bins() const { return 4 / slices(); }
    constexpr unsigned runs() const { return 16 * slices(); }
    constexpr unsigned start(unsigned step) const { return (step % pieces) * runs(); }
    constexpr unsigned page_index(unsigned bin, unsigned step, unsigned slice) const
    {
        return pages * bin + (step % pieces) * slices() + slice;
    }
};

// Compare estimated table input per row. Each right-hand row is read once per match.
// Each step scans all rows of its left section, even when only a slice
// of the right band fits. T1 and T2 repeat in every pass, while each
// T3 section is matched once per output range.
constexpr unsigned window_input_bytes(window::Reads reads, bool prefix_only)
{
    // Count input reads over four edges, normalized to one row.
    // Each T2 source visits nine T1 edges on average. Each T1
    // edge scans its right input once and its left input four
    // times, plus 4 full and 16 quarter scans of the bit planes.
    constexpr unsigned planes = (4 * 4 + 16 * 2 / 4) * 4 / 8;
    // With just a prefix, each left probe also has to resolve the
    // target in the sorted Xs. Charge one extra key read per probe.
    auto const t1 = 9 * (4 * 5 + planes + (prefix_only ? 4 * sizeof(uint32_t) : 0));
    constexpr unsigned t2 = 7 * (8 / 2 + 8);
    return reads.sources * (t1 + t2) + reads.probes * 14;
}

constexpr unsigned input_bytes_per_row(pos2gpu::replay::Plan const& plan)
{
    if (plan.windowed()) return window_input_bytes(window::reads(plan), plan.prefix_only);
    auto const xs = 1 + ProbeLayout(1, plan.packing).steps();
    auto const pairs = 1 + ProbeLayout(2, plan.packing, plan.wide_probes).steps();
    auto const probes = plan.prefix_only ? (xs - 1) * sizeof(uint32_t) : 0;
    return plan.pass_count() * (4 * xs + probes + 7 * pairs) + plan.ranges() * 14 * pairs;
}

inline pos2gpu::replay::Plan prefer_window(int strength, uint64_t host, uint64_t free, uint64_t margin, bool stage_host)
{
    pos2gpu::replay::Plan selected;
    std::pair<unsigned, uint64_t> best{std::numeric_limits<unsigned>::max(), UINT64_MAX};
    // The shortest window for a given pass count need not be the fastest.
    // Wider windows can lend enough space for one more right source.
    for (auto inputs : {WindowInputs::device, WindowInputs::host_left, WindowInputs::host_left_and_planes}) {
        for (auto prefix : {false, true}) {
            for (unsigned width = 1; width <= window::max_width; ++width) {
                auto const base = window::layout(width, 1, inputs, stage_host, 0, prefix);
                auto const minimum = peak(strength, base);
                if (!vram_fits(free, minimum, margin)) continue;
                // Keep both reserves. Round down to complete device slots,
                // including any unused space in the last mandatory slot.
                auto const spare = vram_scratch_budget(free, minimum, std::max(margin, cache_margin));
                auto const slots = std::min<uint64_t>(spare / slot_bytes, 4 * window::source_slots + window::right_runs);
                auto const room = (base.device_slots + slots) * slot_bytes - window::device_bytes(base);
                auto const fixed = base.ram - window::right_bins * window::right_bin_bytes;
                constexpr auto band_bytes = window::right_runs * window::first_bytes;
                // T1 moves as a whole band. Account for the space it frees
                // on the host as well as the slots it costs on the device.
                for (auto moved : {size_t(0), band_bytes}) {
                    if (moved && (inputs != WindowInputs::device || moved > room)) continue;
                    if (fixed - moved > host) continue;
                    auto const gpu = unsigned((room - moved) / window::right_bin_bytes);
                    auto const cpu = (host - (fixed - moved)) / window::right_bin_bytes;
                    auto const available = unsigned(std::min<uint64_t>(4 * window::right_bins, gpu + cpu));
                    if (available < window::right_bins) continue;
                    auto const bins = window::useful_bins(width, available);
                    auto const cached = std::bit_floor(bins / window::right_bins);
                    auto const device = std::min(gpu, bins);
                    auto placement = inputs;
                    if (moved || (inputs == WindowInputs::device && device == bins &&
                        room - device * window::right_bin_bytes >= band_bytes))
                        placement = WindowInputs::device_right_band;
                    auto const plan = window::layout(width, cached, placement, stage_host, device, prefix,
                        bins - cached * window::right_bins);
                    auto const reads = window::reads(plan);
                    auto const cost = std::pair{window_input_bytes(reads, prefix), reads.transfer_bytes(plan)};
                    if (cost < best) { selected = plan; best = cost; }
                }
            }
        }
    }
    return selected;
}

// A numeric host cap can permit disk spill. Prefer a single-pass
// in-memory plan first, then replay before routing tables to disk.
// The explicit "min" spill policy has a zero host budget.
template<class Fits>
pos2gpu::replay::Plan prefer(int k, int strength, std::optional<StreamingTier> requested, uint64_t host,
                            uint64_t free, uint64_t margin, unsigned drain_slots, Fits ordinary,
                            bool stage_host = false, bool allow_window = false, uint64_t deferred = 0)
{
    // A lazy destination can lend its share before the first readback.
    // Later ranges must fit alongside the destination.
    auto const matching = host + std::min(deferred, UINT64_MAX - host);
    if (!plot_format::k28_layout(k) || !supported_plot_strength(k, strength) ||
        host < ordered_overhead || host == UINT64_MAX || drain_slots > 1 ||
        (requested && *requested != StreamingTier::Tiny))
        return {};
    for (auto tier : {StreamingTier::Plain, StreamingTier::Compact, StreamingTier::Minimal, StreamingTier::Tiny})
        if ((!requested || tier == *requested) && ordinary(tier)) return {};

    // A narrower one-pass layout can read more than two wider passes.
    // Prefer fewer passes on ties. Each method tries the widest right
    // input first, so only its first feasible shape needs comparison.
    pos2gpu::replay::Plan selected;
    auto consider = [&](auto const& plan) {
        if (!selected || input_bytes_per_row(plan) < input_bytes_per_row(selected)) selected = plan;
    };
    auto fit = [&](Method method, unsigned width) {
        // The destination remains live through later traversals.
        auto const available = width < pos2gpu::replay::bands ? host : matching;
        auto attempt = [&](Packing packing, bool prefix_only, bool indexed, bool tiled_readback = false) {
            pos2gpu::replay::Plan plan{0, stage_host, method, 0, packing};
            plan.prefix_only = prefix_only;
            plan.indexed_runs = indexed;
            plan.tiled_readback = tiled_readback;
            plan.width = width;
            Shape const shape(plan);
            auto const workspace = peak(strength, plan);
            if (!vram_fits(free, workspace, margin)) return false;
            auto const limit = shape.total_slots - (plan.sliced() ? 2 : 1) * shape.range_slots;
            // Move enough rows to fit both the match and its readback.
            // The latter cannot borrow the destination's RAM.
            auto const required = [&](uint64_t bytes, uint64_t grant) {
                return unsigned((bytes - std::min(bytes, grant) + shape.slot_size - 1) / shape.slot_size);
            };
            auto count = std::max(required(shape.host(0), available), required(shape.delivery(0), host));
            if (count < 16 * shape.x_slots) count = (count + shape.x_slots - 1) / shape.x_slots * shape.x_slots;
            if (count > limit || !vram_fits(free, workspace + count * shape.slot_size, margin)) return false;
            // Three extra columns halve the T2/T3 left scans. Give
            // them priority over optional cached rows, then fill spare
            // slots without reducing either reserve.
            plan.wide_probes = plan.sliced();
            auto active = peak(strength, plan);
            if (!vram_fits(free, active + count * shape.slot_size, margin)) {
                plan.wide_probes = false;
                active = workspace;
            }
            auto const spare = std::min(vram_scratch_budget(free, workspace, cache_margin),
                                        vram_scratch_budget(free, active, margin));
            count = std::max(count, unsigned(std::min<uint64_t>(spare / shape.slot_size, limit)));
            if (count < 16 * shape.x_slots) count -= count % shape.x_slots;
            plan.device_slots = count;
            plan.ram = shape.host(count);
            if (plan.ram > available) return false;
            if (plan.ram > host) {
                plan.released_before_output = shape.releasable(plan);
                if (plan.ram - host > plan.released_before_output) return false;
            }
            consider(plan);
            return true;
        };
        // Keep the exact index when possible. Shrinking the directory
        // first avoids an extra T1 scan and a second readback buffer.
        for (bool prefix : {false, true}) {
            if (attempt(Packing::whole, prefix, false) || attempt(Packing::whole, prefix, true)) return;
            // A budget might fit the readback band alone but leave too
            // little room for the rows that could not move to the device.
            if (method == Method::packed &&
                (attempt(Packing::whole, prefix, false, true) || attempt(Packing::whole, prefix, true, true))) return;
        }
        for (auto packing : packings) {
            if (packing == Packing::whole) continue;
            auto const fits = attempt(packing, true, false);
            // A smaller table can free three columns for a wider probe.
            if (attempt(packing, true, true) || fits) return;
        }
    };
    for (auto method : {Method::packed, Method::halves, Method::quarters})
        fit(method, pos2gpu::replay::bands);
    // Rebuilding tables can take minutes. Include it only if the
    // caller requested diskless replay and the writer can coexist
    // with the next pass. Ordinary spill choices stay unchanged.
    if (!allow_window) return selected;
    // Smaller output ranges save memory but repeat the early tables.
    // Compare their scans with rebuilding individual input sections.
    for (auto width : range_widths) {
        if (width == pos2gpu::replay::bands) continue;
        fit(Method::halves, width);
        fit(Method::quarters, width);
    }
    // No window can do less work than one full range with all four
    // sources cached. Most grants already have a cheaper regular walk.
    constexpr auto minimum = input_bytes_per_row(window::layout(window::max_width, 4, WindowInputs::device, false));
    if (!selected || input_bytes_per_row(selected) > minimum)
        if (auto plan = prefer_window(strength, host, free, margin, stage_host)) consider(plan);
    return selected;
}

struct Runs {
    struct Location {
        unsigned first, second;
        unsigned& column(Field field) { return field == Field::pair ? first : second; }
        unsigned column(Field field) const { return field == Field::pair ? first : second; }
    };
    Location at[16][Shape::max_runs]{};
    uint32_t count[Shape::max_runs][16]{};
};

struct SlotMap {
    Shape shape;
    std::array<bool, 36 * Shape::max_runs> used{};

    // A pass fills free runs in increasing order. Begin the next
    // search at the earliest slot that could have become available.
    unsigned next = 0;

    explicit SlotMap(Shape layout) : shape(layout) {}

    void start_pass()
    {
        used.fill(true);
        next = 16 * shape.x_slots;
        std::fill(used.begin() + next, used.begin() + shape.total_slots, false);
    }

    unsigned take()
    {
        auto const it = std::find(used.begin() + next, used.end(), false);
        if (it == used.end()) throw std::logic_error("k28 replay ran out of row slots");
        *it = true;
        auto const slot = unsigned(it - used.begin());
        next = slot + 1;
        return slot;
    }

    // A run starts in the preceding slot when that slot has space.
    // Only its final slot needs recording. Any aliases are released
    // together by retire(), before the next call to take().
    void assign_column(Runs::Location* runs, Field field, unsigned i)
    {
        runs[i].column(field) = ColumnSpan(shape.parts(field), i).tail ? take() : runs[i - 1].column(field);
    }

    // A column can straddle separate allocations, including the
    // boundary between device and host slots. Split both directions
    // at exactly the same byte.
    template<class Copy>
    void column_parts(Runs::Location const* runs, Field field, unsigned i, Copy copy) const
    {
        auto const part = shape.slot_size / ColumnSpan::parts;
        ColumnSpan const span(shape.parts(field), i);
        if (span.head) copy(runs[i - 1].column(field), span.offset * part, 0, span.head * part);
        if (span.tail) copy(runs[i].column(field), 0, span.head * part, span.tail * part);
    }

    void release(unsigned slot, unsigned count = 1)
    {
        std::fill_n(used.begin() + slot, count, false);
        next = std::min(next, slot);
    }

    void retire(Runs const& rows, unsigned bin, unsigned stage, unsigned first = 0, unsigned count = 0)
    {
        if (!count) count = shape.runs;
        if (stage == 1) {
            // A sliced right sort only consumed some producers. Xs
            // share slots across producers, so retire the band as a unit.
            if (first + count < shape.runs) return;
            release(bin * shape.x_slots, shape.x_slots);
            return;
        }
        for (unsigned i = first; i < first + count; ++i) {
            auto const& run = rows.at[bin][i];
            release(run.first);
            if (stage == 3) release(run.second);
        }
    }
};

} // namespace pos2gpu::resident::replay
