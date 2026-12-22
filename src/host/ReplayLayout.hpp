// Storage and traversal geometry shared by native CUDA and SYCL k28 replay.
#pragma once

#include "host/GpuReplay.hpp"
#include "host/ReplayBand.hpp"
#include "host/ResidentSizing.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>

namespace pos2gpu::resident::replay {

using pos2gpu::replay::Packing;
using pos2gpu::replay::Method;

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
#else
constexpr size_t table_overhead = full_overhead + (size_t{64} << 20);
#endif
static_assert(table_slots + 4 * xs_slots <= slots);
constexpr size_t counts_bytes = producers * 16 * sizeof(uint32_t);
constexpr size_t output_bytes = band / 4 * sizeof(uint64_t);
constexpr unsigned quarter_range = (output_bytes + slot_bytes - 1) / slot_bytes;
// Keep a complete readback range in RAM, even with the rest on the GPU.
constexpr unsigned max_device_slots = slots - quarter_range;
// The standard four-pass layout keeps at most half of T1 on the
// host. Three saved runs and the runtime share that same grant.
constexpr auto quarter_room = pos2gpu::replay::host_bytes - 3 * pos2gpu::replay::quarter_bytes - table_overhead;
constexpr unsigned min_device_slots = slots - std::min(table_slots / 2, unsigned(quarter_room / slot_bytes));
static_assert(16 * xs_slots <= min_device_slots);
constexpr size_t host_table(unsigned device_slots) { return (slots - device_slots) * slot_bytes; }
static_assert(host_table(max_device_slots) >= output_bytes);
static_assert(host_table(min_device_slots) + 3 * pos2gpu::replay::quarter_bytes + table_overhead <= pos2gpu::replay::host_bytes);
static_assert(output_bytes + 3 * pos2gpu::replay::quarter_bytes + table_overhead <= pos2gpu::replay::host_bytes);
static_assert(slot_bytes % sizeof(uint64_t) == 0);

// A smaller producer reduces both the radix buffers and the result
// page. Keep at least eight standard deviations of room per bin when
// splitting runs. All scatter counts are checked before reading them.
struct Shape {
    static constexpr unsigned max_runs = producers * (unsigned(packings.back()) / 2);
    unsigned runs, rows, page_rows, stride, x_slots, fragment_runs, range_slots, total_slots;
    size_t slot_size, counts_size, work_size;
    bool sliced;
    unsigned width = pos2gpu::replay::bands;
    size_t overhead = table_overhead;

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
        // Only a staged transfer reserves a registered run window.
        if (!plan.stage_host) overhead -= run_window_bytes;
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
        return std::max<uint64_t>(pos2gpu::replay::window_host_bytes,
            (total_slots - device_slots) * slot_size + saved_bytes() + overhead);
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

constexpr size_t peak(int strength, unsigned device_slots = min_device_slots)
{
    return device_slots * slot_bytes + arena + index_bytes(strength, 0) + counts_bytes + sizeof(uint64_t);
}

// A pass covers complete final bands. Keep the newest output on the
// GPU and earlier contributions compressed on the host. Larger grants
// retain more T2 sources for each visit to the left input.
namespace window {
constexpr size_t membership = size_t{1} << 27;
constexpr unsigned first_slots = producers;
constexpr unsigned second_slots = 4 * 2 * 2;
constexpr unsigned source_slots = 2 * producers;
constexpr unsigned source_rows = source_slots * rows_per_run;
constexpr size_t right_bytes = source_slots * slot_bytes;
constexpr unsigned slices_per_source = source_slots / second_slots;
constexpr size_t slice_bytes = second_slots * slot_bytes;
static_assert(slices_per_source == 8 && slices_per_source * slice_bytes == right_bytes);
// One T3 edge and one T2 source edge contribute 1/16 of each band.
// Only the newest contribution needs full-width rows.
constexpr unsigned sources = 16;
constexpr unsigned contribution = band / sources;
constexpr unsigned saved_rows = band - contribution;
constexpr size_t plane = membership / 4;
constexpr size_t saved_band = SavedBand<saved_rows>::bytes();
// Direct reads need no transfer window. Native CUDA also avoids the
// SYCL kernel cache, leaving room for a wider band at the 1 GiB floor.
#ifdef XCHPLOT2_NATIVE_CUDA
constexpr size_t direct_overhead = size_t{224} << 20;
#else
constexpr size_t direct_overhead = replay_reserve;
#endif
constexpr unsigned max_width = pos2gpu::replay::bands;

// Build the right sources in reverse order, then revisit the last
// one first on the left. Walking backwards also lets each subsequent
// source use the preceding left section as its right input.
constexpr unsigned left_source(unsigned first, unsigned visit)
{
    return (first + 4 - visit) % 4;
}

constexpr size_t table_bytes(pos2gpu::replay::Plan plan)
{
    return (1 + plan.cached) * right_bytes - plan.device_slices * slice_bytes +
           (plan.stage_inputs ? first_slots * slot_bytes + 3 * plane : 0);
}

// Preserve a complete group of T2 sources while probing all its left
// inputs. Under the smallest grant only one bit plane and the output
// tail stay on the device between matches.
constexpr pos2gpu::replay::Plan layout(unsigned width, unsigned cached, bool stage_inputs, bool stage_host,
                                      unsigned device_slices = 0)
{
    pos2gpu::replay::Plan plan{0, stage_host, Method::windows};
    plan.width = width;
    plan.cached = cached;
    plan.stage_inputs = stage_inputs;
    plan.device_slices = device_slices;
    auto const tail_bytes = width * contribution * sizeof(uint64_t);
    plan.device_slots = (stage_inputs ? 0 : first_slots) + second_slots * device_slices +
                        (tail_bytes + slot_bytes - 1) / slot_bytes;
    auto const reserve = stage_host ? full_overhead : direct_overhead;
    plan.ram = std::max<uint64_t>(pos2gpu::replay::window_host_bytes,
        table_bytes(plan) + width * saved_band + reserve);
    return plan;
}

// Each output window rebuilds each of the four right sources once and
// visits all four left sources once per group of cached right sources.
constexpr unsigned source_visits(pos2gpu::replay::Plan plan)
{
    return plan.pass_count() * (4 + 16 / plan.cached);
}
static_assert(second_slots * slot_bytes <= column * sizeof(uint32_t));
static_assert(right_bytes >= band * sizeof(uint64_t));
static_assert(saved_band < (58u << 20));
static_assert(layout(4, 1, false, false).ram == pos2gpu::replay::window_host_bytes);
static_assert(layout(1, 1, true, false).ram == pos2gpu::replay::window_host_bytes);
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

constexpr size_t peak(int strength, pos2gpu::replay::Plan plan)
{
    Shape const shape(plan);
    return shape.work_size + shape.counts_size + replay_index_bytes(strength, plan) + sizeof(uint64_t)
        + plan.device_slots * shape.slot_size + (plan.windowed() ? (plan.stage_inputs ? window::plane : window::membership) : 0);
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

// Compare table input per row. Each right-hand row is read once per match.
// Each step scans all rows of its left section, even when only a slice
// of the right band fits. T1 and T2 repeat in every pass, while each
// T3 section is matched once per output range.
constexpr unsigned input_bytes_per_row(pos2gpu::replay::Plan const& plan)
{
    if (plan.windowed()) {
        // Count input reads over four edges, normalized to one row.
        // Each T2 source visits nine T1 edges on average. Each T1
        // edge scans its right input once and its left input four
        // times, plus 4 full and 16 quarter scans of the bit planes.
        constexpr unsigned planes = (4 * 4 + 16 * 2 / 4) * 4 / 8;
        constexpr unsigned t1 = 9 * (4 * 5 + planes);
        // Eight T2 slices each scan half a right section and a
        // quarter of a left section four times.
        constexpr unsigned t2 = 7 * (8 / 2 + 8);
        // T3 probes every right source with 32 left slices. Each
        // left slice sees four bins, up to two right sources at once.
        auto const t3 = 14 * (32 + 4 * 4 / std::min(2u, plan.cached));
        return window::source_visits(plan) * (t1 + t2) + plan.ranges() * t3;
    }
    auto const xs = 1 + ProbeLayout(1, plan.packing).steps();
    auto const pairs = 1 + ProbeLayout(2, plan.packing, plan.wide_probes).steps();
    return plan.pass_count() * (4 * xs + 7 * pairs) + plan.ranges() * 14 * pairs;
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
    if (k != 28 || matching < pos2gpu::replay::window_host_bytes || host == UINT64_MAX || drain_slots > 1 ||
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
        if (available < pos2gpu::replay::window_host_bytes) return;
        auto attempt = [&](Packing packing, bool prefix_only) {
            pos2gpu::replay::Plan plan{0, stage_host, method, 0, packing};
            plan.prefix_only = prefix_only;
            plan.width = width;
            Shape const shape(plan);
            auto const workspace = peak(strength, plan);
            if (!vram_fits(free, workspace, margin)) return false;
            auto const limit = shape.total_slots - (plan.sliced() ? 2 : 1) * shape.range_slots;
            auto const reserve = std::max(margin, cache_margin);
            auto const spare = vram_scratch_budget(free, workspace, reserve);
            auto count = unsigned(std::min<uint64_t>(spare / shape.slot_size, limit));
            if (count < 16 * shape.x_slots) count -= count % shape.x_slots;
            // If host RAM is tighter, move only the extra bands we
            // need. Never spend the caller's requested VRAM margin.
            auto const initial = shape.host(count);
            if (initial > available) {
                count += unsigned((initial - available + shape.slot_size - 1) / shape.slot_size);
                if (count < 16 * shape.x_slots) count = (count + shape.x_slots - 1) / shape.x_slots * shape.x_slots;
                if (count > limit || !vram_fits(free, workspace + count * shape.slot_size, margin)) return false;
            }
            plan.device_slots = count;
            plan.ram = shape.host(count);
            if (plan.ram > available) return false;
            if (plan.ram > host) {
                plan.released_before_output = shape.releasable(plan);
                if (plan.ram - host > plan.released_before_output) return false;
            }
            // With three more columns we can double the T2/T3 right
            // input and halve the number of visits to the left side.
            // Price it after the host grant so narrow probes still fit
            // at the old minimum and keep their required device slots.
            if (plan.sliced()) {
                plan.wide_probes = true;
                if (!vram_fits(free, peak(strength, plan), margin)) plan.wide_probes = false;
            }
            consider(plan);
            return true;
        };
        // Keep the exact index when possible. Shrinking the directory
        // first avoids an extra T1 scan and a second readback buffer.
        if (attempt(Packing::whole, false)) return;
        for (auto packing : packings)
            if (attempt(packing, true)) return;
    };
    for (auto method : {Method::packed, Method::halves, Method::quarters}) {
        if (method == Method::quarters && host >= pos2gpu::replay::host_bytes && vram_fits(free, peak(strength), margin)) {
            pos2gpu::replay::Plan plan{min_device_slots, stage_host, Method::quarters};
            if (stage_host) {
                auto const reserve = std::max(margin, uint64_t{256} << 20);
                auto const spare = vram_scratch_budget(free, peak(strength), reserve);
                plan.device_slots += unsigned(std::min<uint64_t>(spare / slot_bytes, max_device_slots - min_device_slots));
            }
            consider(plan);
            break;
        }
        fit(method, pos2gpu::replay::bands);
    }
    // Rebuilding tables can take minutes. Include it only if the
    // caller requested diskless replay and the writer can coexist
    // with the next pass. Ordinary spill choices stay unchanged.
    if (!allow_window || host < pos2gpu::replay::window_host_bytes) return selected;
    // Smaller output ranges save memory but repeat the early tables.
    // Compare their scans with rebuilding individual input sections.
    for (auto width : range_widths) {
        if (width == pos2gpu::replay::bands) continue;
        fit(Method::halves, width);
        fit(Method::quarters, width);
    }
    for (auto stage_inputs : {false, true}) {
        pos2gpu::replay::Plan best;
        for (auto width : range_widths) {
            for (auto cached : {4u, 2u, 1u}) {
                auto plan = window::layout(width, cached, stage_inputs, stage_host);
                if (!vram_fits(free, peak(strength, plan), margin)) continue;
                if (plan.host_budget() > host) {
                    // Move at most the sources needed to fit in RAM.
                    // Their last slices may stay on the host if the GPU
                    // would need its reserved margin for a whole source.
                    auto const bytes = plan.host_budget() - host;
                    auto const sources = (bytes + window::right_bytes - 1) / window::right_bytes;
                    if (sources > cached) continue;
                    auto const reserve = std::max(margin, cache_margin);
                    auto const spare = vram_scratch_budget(free, peak(strength, plan), reserve);
                    auto const slices = std::min<uint64_t>(sources * window::slices_per_source, spare / window::slice_bytes);
                    plan = window::layout(width, cached, stage_inputs, stage_host, unsigned(slices));
                    if (plan.host_budget() > host || !vram_fits(free, peak(strength, plan), reserve)) continue;
                }
                if (!best || window::source_visits(plan) < window::source_visits(best)) best = plan;
                break;
            }
        }
        if (best) {
            consider(best);
            break;
        }
    }
    return selected;
}

struct Runs {
    struct Location { unsigned first, second; };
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
