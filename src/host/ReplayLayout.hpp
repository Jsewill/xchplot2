// Storage and traversal geometry shared by native CUDA and SYCL k28 replay.
#pragma once

#include "host/GpuReplay.hpp"
#include "host/ResidentSizing.hpp"

#include <optional>
#include <stdexcept>

namespace pos2gpu::resident::replay {

// T1 probes a full right band with a quarter-section of Xs. T2 and
// T3 use half-sized right sorts and probe each half independently.
// Either way a band produces four pages. Each probe has the complete
// key domain, so even equal keys split between halves are preserved.
constexpr unsigned producers = resident::producers * 2;
constexpr unsigned page = capacity / producers;
constexpr unsigned rows_per_run = page / 16;
constexpr unsigned column = band / 2;
constexpr size_t arena = 8 * size_t(column) * sizeof(uint32_t);
using Counts = uint32_t[producers][16];
constexpr size_t slot_bytes = 7 * rows_per_run;
// The 32-bit X values fit entirely on the device. Round each band
// separately so the last probe can release it without touching a peer.
constexpr unsigned xs_slots = (band * sizeof(uint32_t) + slot_bytes - 1) / slot_bytes;
constexpr unsigned min_device_slots = 736;
static_assert(16 * xs_slots <= min_device_slots);

// The first right section is still needed for the last left probe.
// Each of its 16 pages adds four pairs of right runs and four left
// metadata runs with two shared X runs. Subsequent probes release
// 32 T1 slots before adding 28 T2 slots.
constexpr unsigned table_slots = 16 * producers;
constexpr unsigned slots = table_slots + 14 * (producers / 4);
static_assert(table_slots + 4 * xs_slots <= slots);
constexpr size_t counts_bytes = sizeof(Counts);
constexpr size_t output_bytes = band / 4 * sizeof(uint64_t);
// The readback window borrows the host table until the final pass.
constexpr unsigned max_device_slots = slots - (output_bytes + slot_bytes - 1) / slot_bytes;
constexpr size_t host_table(unsigned device_slots) { return (slots - device_slots) * slot_bytes; }
constexpr size_t overhead = size_t{128} << 20;
static_assert(host_table(max_device_slots) >= output_bytes);
static_assert(host_table(min_device_slots) + 3 * pos2gpu::replay::run_bytes + overhead + run_window_bytes <= pos2gpu::replay::host_bytes);
static_assert(output_bytes + 4 * pos2gpu::replay::run_bytes + overhead + run_window_bytes <= pos2gpu::replay::host_bytes);
static_assert(slot_bytes % sizeof(uint64_t) == 0);

constexpr size_t peak(int strength, unsigned device_slots = min_device_slots)
{
    return device_slots * slot_bytes + arena + index_bytes(strength, 0) + counts_bytes + sizeof(uint64_t);
}

// At the smallest grant a pass covers four final bands, not one T3
// edge. The GPU caches each X band in four bits, one quarter of a T1
// section and the newest output. The host holds half a T1 section,
// a quarter of a T2 section and the preceding output in delta form.
namespace window {
constexpr size_t membership = size_t{1} << 27;
constexpr unsigned first_slots = producers;
constexpr unsigned second_slots = 4 * 2 * 2;
constexpr size_t right_bytes = 2 * producers * slot_bytes;
// One T3 edge and one T2 source edge contribute 1/16 of each band.
// Only the newest contribution needs full-width rows. Store the rest
// as 32-bit deltas, with at most 2^52 / UINT32_MAX escapes per band.
constexpr unsigned sources = 16;
constexpr unsigned contribution = band / sources;
constexpr unsigned saved_rows = band - contribution;
constexpr unsigned escapes = ((uint64_t{1} << 52) - 1) / UINT32_MAX;
constexpr size_t tail_bytes = pos2gpu::replay::window_bands * contribution * sizeof(uint64_t);
constexpr unsigned device_slots = first_slots + (tail_bytes + slot_bytes - 1) / slot_bytes;
constexpr size_t table_bytes = 2 * right_bytes;
constexpr size_t saved_bytes = pos2gpu::replay::window_bands *
    (saved_rows * sizeof(uint32_t) + escapes * sizeof(uint64_t));
static_assert(second_slots * slot_bytes <= column * sizeof(uint32_t));
static_assert(right_bytes == 8 * second_slots * slot_bytes);
static_assert(right_bytes >= band * sizeof(uint64_t));
static_assert(table_bytes + saved_bytes + run_window_bytes + (size_t{256} << 20) <= pos2gpu::replay::window_host_bytes);
}

constexpr size_t peak(int strength, pos2gpu::replay::Plan plan)
{
    return peak(strength, plan.device_slots) + (plan.windowed ? window::membership : 0);
}

// A numeric host cap can permit disk spill. Prefer a single-pass
// in-memory plan first, then replay before routing tables to disk.
// The explicit "min" spill policy has a zero host budget.
template<class Fits>
pos2gpu::replay::Plan prefer(int k, int strength, std::optional<StreamingTier> requested, uint64_t host,
                            uint64_t free, uint64_t margin, unsigned drain_slots, Fits ordinary,
                            bool stage_host = false, bool allow_window = false)
{
    if (k != 28 || host < pos2gpu::replay::window_host_bytes || host == UINT64_MAX || drain_slots > 1 ||
        (requested && *requested != StreamingTier::Tiny))
        return {};
    for (auto tier : {StreamingTier::Plain, StreamingTier::Compact, StreamingTier::Minimal, StreamingTier::Tiny})
        if ((!requested || tier == *requested) && ordinary(tier)) return {};

    if (host < pos2gpu::replay::host_bytes || !vram_fits(free, peak(strength), margin)) {
        // This last resort can take minutes per member. Keep normal
        // spill and multi-worker choices unless diskless replay was requested.
        if (!allow_window) return {};
        pos2gpu::replay::Plan plan{window::device_slots, stage_host, true};
        if (vram_fits(free, peak(strength, plan), margin)) return plan;
        return {};
    }

    // A staged host run incurs a CPU copy as well as a bus transfer.
    // Move whole runs to spare VRAM, retaining room for the driver even
    // with a small user margin. This never raises the admission floor.
    pos2gpu::replay::Plan plan{min_device_slots, stage_host};
    if (stage_host) {
        auto const reserve = std::max(margin, uint64_t{256} << 20);
        auto const spare = vram_scratch_budget(free, peak(strength), reserve);
        plan.device_slots += unsigned(std::min<uint64_t>(spare / slot_bytes, max_device_slots - min_device_slots));
    }
    return plan;
}

struct Runs {
    struct Location { unsigned first, second; };
    Location at[16][producers]{};
    Counts count{};
};

struct SlotMap {
    std::array<bool, slots> used{};

    void start_pass()
    {
        used.fill(false);
        std::fill_n(used.begin(), 16 * xs_slots, true);
    }

    unsigned take()
    {
        auto const it = std::find(used.begin(), used.end(), false);
        if (it == used.end()) throw std::logic_error("k28 replay ran out of row slots");
        *it = true;
        return unsigned(it - used.begin());
    }

    void retire(Runs const& rows, unsigned bin, unsigned stage, unsigned first = 0, unsigned count = producers)
    {
        if (stage == 1) {
            std::fill_n(used.begin() + bin * xs_slots, xs_slots, false);
            return;
        }
        for (unsigned i = first; i < first + count; ++i) {
            auto const& run = rows.at[bin][i];
            used[run.first] = false;
            if (stage == 3) used[run.second] = false;
        }
    }
};

struct ProbeLayout {
    unsigned pieces;
    explicit constexpr ProbeLayout(unsigned stage) : pieces(stage == 1 ? 1 : 2) {}
    constexpr unsigned steps() const { return 4 * pieces; }
    constexpr unsigned slices() const { return 4 / pieces; }
    constexpr unsigned runs() const { return producers / pieces; }
    constexpr unsigned start(unsigned step) const { return (step % pieces) * runs(); }
    constexpr unsigned page_index(unsigned bin, unsigned step, unsigned slice) const
    {
        return 4 * bin + (step % pieces) * slices() + slice;
    }
};

} // namespace pos2gpu::resident::replay
