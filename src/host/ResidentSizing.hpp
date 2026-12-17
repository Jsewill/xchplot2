#pragma once

#include "host/VramBudget.hpp"

#include <algorithm>
#include <array>

namespace pos2gpu {

// A reduced k28 pool keeps two pairs of metadata columns and one key
// column. Its radix workspace doubles as the exact match index. Reserve
// the coarse index, an aligned target array and 64 scatter counters.
inline constexpr size_t resident_index_prefix(int strength)
{
    return (match_index_bytes(4u << strength, 0) + 255) & ~size_t{255};
}

namespace resident {

// An uneven run can use unused rows in a peer run of the same bin.
// Keep its excess until all producers finish and the sizes are known.
struct ExtraRow {
    uint64_t meta;
    uint32_t xs;
    uint16_t low;
};
constexpr uint32_t extra_per_run = 512;
constexpr size_t target_bytes = ((size_t{1} << 24) + 1) * sizeof(uint32_t);
constexpr size_t counters_offset = (target_bytes + 255) & ~size_t{255};

inline constexpr size_t scatter_bytes(size_t runs)
{
    return runs * 16 * (sizeof(uint32_t) + extra_per_run * sizeof(ExtraRow));
}

// The exact index and the radix sort share their storage. Neither may
// touch the counters that follow it. Radix queries can return byte counts
// that are not multiples of the alignment required by the next table.
inline constexpr size_t index_bytes(int strength, size_t sort_bytes)
{
    auto const radix = std::max(sort_bytes, target_bytes);
    return resident_index_prefix(strength) + ((radix + 255) & ~size_t{255});
}

} // namespace resident

template<class Sizing>
inline void size_resident_pool(Sizing& s, int strength)
{
    s.storage_bytes = s.cap * sizeof(uint32_t);
    s.sort_scratch_bytes = resident::index_bytes(strength, s.sort_scratch_bytes) + resident::scatter_bytes(4);
}

namespace resident {

constexpr uint32_t capacity = match_phase_capacity(28, 2);
// Both the shared short keys and the independent half of the X-bits
// occupy a half column, allocated in 32-bit words.
constexpr size_t aux_words = capacity / 2;
constexpr uint32_t band = capacity / 16;
constexpr size_t key_band_words = band / 2; // two short keys per word
constexpr uint32_t producers = 32;
constexpr uint32_t band_offsets = producers * 16 + 1;
constexpr uint32_t page = capacity / producers;
constexpr size_t page_bytes = page * sizeof(uint64_t);
// Keep one contiguous host page for the group writer's transfer window.
constexpr uint32_t max_device_meta_pages = producers - 1;
constexpr uint32_t rows_per_run = page / 16;
// One registered run holds metadata, X values and short keys, with
// aligned columns. Only staged Level Zero matching needs this space.
constexpr size_t run_window_bytes = rows_per_run * (sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint16_t));

// Peak at T3 right-side sort. Six band-sized columns for the left,
// three for the right and four for pairs of keys and indices.
constexpr size_t arena_bytes = size_t{13} * band * sizeof(uint32_t);
// Keeping the other left half as well avoids reloading either input.
constexpr size_t full_arena_bytes = size_t{19} * band * sizeof(uint32_t);
// Ten columns can keep one T2 half or one T3 band while sorting
// the next right input. The left side of T1 fits in full.
constexpr size_t turn_arena_bytes = size_t{10} * band * sizeof(uint32_t);
// Under a tighter cap, sort one right band before loading the left.
// Four columns hold the sorted rows, four hold the left slice and output.
constexpr size_t narrow_arena_bytes = size_t{8} * band * sizeof(uint32_t);
// Seven columns are sufficient to permute one T3 right band. Slice
// the left input more finely to keep the match in that same space.
constexpr size_t slice_arena_bytes = size_t{7} * band * sizeof(uint32_t);
// Six columns fit the keys, indices and metadata. The radix scratch
// holds one band of X values between sorting and building the index.
constexpr size_t minimum_arena_bytes = size_t{6} * band * sizeof(uint32_t);
constexpr size_t column_bytes = size_t{capacity} * sizeof(uint32_t);
inline constexpr std::array band_arenas{
    full_arena_bytes, arena_bytes, turn_arena_bytes, narrow_arena_bytes, slice_arena_bytes, minimum_arena_bytes
};

inline constexpr size_t band_index_bytes(size_t index, size_t arena)
{
    // In the smallest window the retired sort workspace also stages
    // a full band of X-bits before each T3 permutation.
    return arena == minimum_arena_bytes ? std::max(index, band * sizeof(uint32_t)) : index;
}

inline constexpr bool whole_table(StreamingTier tier)
{
    return tier == StreamingTier::Plain || tier == StreamingTier::Compact;
}

inline constexpr size_t bin_bytes(StreamingTier tier)
{
    return whole_table(tier) ? scatter_bytes(4) : scatter_bytes(producers) + band_offsets * sizeof(uint32_t);
}

inline constexpr size_t work_bytes(StreamingTier tier)
{
    if (tier == StreamingTier::Plain) return column_bytes;
    // Compact holds a section of X-bits and one tile of 16-bit keys.
    // The T3 gather reuses that tile for two right-side X-bit runs.
    if (tier == StreamingTier::Compact) return 9 * column_bytes / 32 + 16 * sizeof(uint32_t);
    return arena_bytes;
}

// Capture the exact layout at admission. A change in free VRAM must not
// change which buffers are in the device arena once the host has reserved
// (or omitted) their counterparts.
struct Workspace {
    size_t index = 0;
    size_t arena = 0;
    size_t device_words = 0;
    bool reuse_xbits = false;
    uint32_t device_meta_pages = 0;
    bool stage_runs = false;

    constexpr size_t transfer_bytes() const { return stage_runs ? run_window_bytes : 0; }

    constexpr explicit operator bool() const { return index != 0; }
    // A synchronous producer may lend the final table until the caller
    // releases its lease. Plain has no host table to lend.
    constexpr bool can_lend_output(StreamingTier tier) const { return index && tier != StreamingTier::Plain; }
    constexpr size_t device_key_words() const { return std::min(device_words, aux_words); }
    constexpr size_t host_key_words() const { return aux_words - device_key_words(); }
    constexpr bool device_keys() const { return !host_key_words(); }
    constexpr bool device_xbits() const { return device_words == 2 * aux_words; }
    constexpr bool host_xbits() const { return !device_xbits() && !reuse_xbits; }
    constexpr uint32_t device_meta_rows() const { return device_meta_pages * page; }
    constexpr size_t metadata_bytes() const { return device_meta_pages * page_bytes; }
    constexpr size_t auxiliary_bytes() const { return device_words * sizeof(uint32_t) + metadata_bytes(); }

    // The VRAM grant stays fixed. Only banded layouts with a host
    // X-bit column can trade two transfers for a smaller pinned peak.
    template<class Peak>
    constexpr Workspace for_host_budget(StreamingTier tier, uint64_t budget, Peak peak) const
    {
        auto next = *this;
        if (index && !whole_table(tier) && host_xbits() && peak() > budget)
            next.reuse_xbits = true;
        return next;
    }
};

struct Plan {
    uint64_t peak;
    Workspace workspace{};
};

inline constexpr size_t device_bytes(StreamingTier tier, Workspace w)
{
    auto const columns = whole_table(tier) ? 4 : tier == StreamingTier::Minimal ? 2 : 0;
    return columns * column_bytes + w.index + w.arena + w.auxiliary_bytes() +
           w.transfer_bytes() + bin_bytes(tier) + sizeof(uint64_t);
}

inline constexpr uint64_t staging_bytes(StreamingTier tier, Workspace w = {})
{
    if (tier == StreamingTier::Plain) return 0;
    if (tier == StreamingTier::Compact) return 2 * column_bytes;
    auto const columns = tier == StreamingTier::Minimal ? 2 : 4;
    auto const host_words = w.host_key_words() + w.host_xbits() * aux_words;
    return columns * column_bytes + host_words * sizeof(uint32_t) - w.metadata_bytes() + w.transfer_bytes();
}

enum class Preference { Automatic, Regular, Packed, MinimumHost };

inline Plan plan(int k, StreamingTier tier, int strength, uint64_t wide, uint64_t available,
                 uint64_t margin, size_t sort_bytes, bool supported, Preference preference = Preference::Regular,
                 uint64_t required_saving = UINT64_MAX, bool stage_runs = false)
{
    bool const regular = preference == Preference::Regular;
    if (!supported || k != 28 || (regular && vram_fits(available, wide, margin))) return {wide};
    size_t const index = index_bytes(strength, sort_bytes);
    auto layout = [&](size_t arena, size_t words) {
        Workspace w{band_index_bytes(index, arena), arena, words};
        w.stage_runs = stage_runs && !whole_table(tier);
        return Plan{device_bytes(tier, w), w};
    };
    if (whole_table(tier)) {
        auto const compact = layout(work_bytes(tier), 0);
        return compact.peak < wide ? compact : Plan{wide};
    }

    // Prefer keeping both left slices in VRAM. If RAM is the limiting
    // resource, trade a smaller device window for another host array.
    bool const minimize = preference == Preference::MinimumHost;
    // Tiny and Pinned always keep B contiguous for the writer. Once
    // the short keys fit, A can lend whole pages to the device.
    constexpr auto key_bytes = aux_words * sizeof(uint32_t);
    bool const split_meta = minimize && tier != StreamingTier::Minimal && required_saving > key_bytes;
    auto best = layout(minimum_arena_bytes, 0);
    best.workspace.reuse_xbits = minimize;
    for (auto arena : band_arenas) {
        if (regular && arena == full_arena_bytes) continue;
        for (unsigned arrays : {2u, 1u, 0u}) {
            if ((regular && arrays) || (split_meta && arrays == 2)) continue;
            auto candidate = layout(arena, arrays * aux_words);
            if (!vram_fits(available, candidate.peak, margin)) continue;
            // Preserve the widest window. Even if a whole key column
            // cannot fit, spare device bands avoid repeated host reads.
            if (!minimize && (regular || arrays)) return candidate;
            auto& w = candidate.workspace;
            w.reuse_xbits = minimize && !w.device_xbits();
            auto const free = available - margin - candidate.peak;
            if (w.device_keys()) {
                if (!split_meta) return candidate;
                // Both the X-bit runs and fragment scatters fit within a page.
                auto const pages = 1 + (required_saving - key_bytes - 1) / page_bytes;
                w.device_meta_pages = std::min<uint64_t>({max_device_meta_pages, pages, free / page_bytes});
            } else {
                // A run or scatter page must not straddle allocations.
                w.device_words = (free / (key_band_words * sizeof(uint32_t))) * key_band_words;
            }
            candidate.peak = device_bytes(tier, w);
            // Keep the widest window that meets the host grant.
            if (!minimize || w.auxiliary_bytes() >= required_saving) return candidate;
            if (w.auxiliary_bytes() > best.workspace.auxiliary_bytes() ||
                (w.auxiliary_bytes() == best.workspace.auxiliary_bytes() && arena > best.workspace.arena))
                best = candidate;
            break;
        }
    }
    return best;
}

} // namespace resident

resident::Plan streaming_plan(int k, StreamingTier tier, int strength, uint64_t available,
                              resident::Preference preference = resident::Preference::Automatic,
                              uint64_t required_saving = UINT64_MAX);

// Preserve the preferred layout when possible. Reuse the retired X
// column first, then move key bands and metadata to meet the host grant.
// Workers must advertise the device floor of that same layout.
template<class Select, class Peak>
resident::Plan host_streaming_plan(StreamingTier tier, uint64_t host_budget, Select select, Peak peak)
{
    using resident::Preference;
    auto const normal = select(Preference::Automatic);
    if (tier == StreamingTier::Plain || peak(normal.workspace) <= host_budget) return normal;
    auto packed = normal.workspace ? normal : select(Preference::Packed);
    auto& w = packed.workspace;
    if (!w) return normal;
    w = w.for_host_budget(tier, host_budget, [&] { return peak(w); });
    auto const required = peak(w);
    if (required > host_budget && !resident::whole_table(tier)) {
        auto const placed = w.device_key_words() * sizeof(uint32_t);
        return select(Preference::MinimumHost, placed + (required - host_budget));
    }
    return packed;
}

// Enumerate the reserve thresholds in descending order. Workers use
// these profiles to revise an offer when another job releases memory.
template<class Select, class Offer>
void streaming_profiles(int k, uint64_t room, uint64_t margin, bool current, Select select, Offer offer)
{
    for (;;) {
        auto const layout = select(room);
        if (!vram_fits(room, layout.peak, margin)) return;
        offer(layout);
        if (current || k != 28) return;
        room = layout.peak + margin - 1;
    }
}

// A regular matcher can spill tables that the packed kernels access
// directly. Keep that route available for low RAM budgets and "min".
template<class Floor>
resident::Plan batch_streaming_plan(int k, StreamingTier tier, int strength, uint64_t room,
                                    uint64_t host_budget, Floor floor)
{
    using resident::Preference;
    auto select = [&](Preference preference, uint64_t saving = UINT64_MAX) {
        return streaming_plan(k, tier, strength, room, preference, saving);
    };
    if (k != 28 || tier == StreamingTier::Plain) return select(Preference::Automatic);
    bool const minimum = host_budget == 0;
    auto const lean = host_streaming_plan(tier, host_budget, select,
        [&](auto const& w) { return floor(w, false); });
    if (!lean.workspace) return lean;
    auto const packed_floor = floor(lean.workspace, false);
    if (!minimum && packed_floor <= host_budget) return lean;
    auto const regular = streaming_plan(k, tier, strength, room, Preference::Regular);
    if (regular.workspace || (minimum && packed_floor < floor(regular.workspace, true))) return lean;
    return regular;
}

} // namespace pos2gpu
