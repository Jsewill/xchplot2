#pragma once

#include "host/VramBudget.hpp"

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

} // namespace resident

inline constexpr size_t resident_workspace_bytes(int strength)
{
    return resident_index_prefix(strength) + resident::counters_offset + resident::scatter_bytes(4);
}

template<class Sizing>
inline void size_resident_pool(Sizing& s, int strength)
{
    s.storage_bytes = s.cap * sizeof(uint32_t);
    s.sort_scratch_bytes = std::max(s.sort_scratch_bytes, resident_workspace_bytes(strength));
}

namespace resident {

constexpr uint32_t capacity = match_phase_capacity(28, 2);
constexpr uint32_t band = capacity / 16;
constexpr uint32_t producers = 32;
constexpr uint32_t page = capacity / producers;
constexpr uint32_t rows_per_run = page / 16;

// Peak at T3 right-side sort. Six band-sized columns for the left,
// three for the right and four for pairs of keys and indices.
constexpr size_t arena_bytes = size_t{13} * band * sizeof(uint32_t);
constexpr size_t column_bytes = size_t{capacity} * sizeof(uint32_t);

inline constexpr bool whole_table(StreamingTier tier)
{
    return tier == StreamingTier::Plain || tier == StreamingTier::Compact;
}

inline constexpr size_t bin_bytes(StreamingTier tier)
{
    return scatter_bytes(whole_table(tier) ? 4 : producers);
}

inline constexpr size_t work_bytes(StreamingTier tier)
{
    if (tier == StreamingTier::Plain) return column_bytes;
    // Compact holds a section of X-bits and one tile of 16-bit keys.
    // The T3 gather reuses that tile for two right-side X-bit runs.
    if (tier == StreamingTier::Compact) return 9 * column_bytes / 32 + 16 * sizeof(uint32_t);
    return arena_bytes;
}

// The caller reserves the reported peak, then passes the exact workspace
// to the matcher. A later change in free VRAM must never change the
// ownership or type of buffers allocated during admission.
struct Plan {
    uint64_t peak;
    size_t workspace = 0;
};

inline constexpr size_t device_bytes(StreamingTier tier, size_t workspace)
{
    auto const columns = whole_table(tier) ? 4 : tier == StreamingTier::Minimal ? 2 : 0;
    return columns * column_bytes + work_bytes(tier) + workspace + bin_bytes(tier) + sizeof(uint64_t);
}

inline constexpr uint64_t staging_bytes(StreamingTier tier)
{
    if (tier == StreamingTier::Plain) return 0;
    if (tier == StreamingTier::Compact) return 2 * column_bytes;
    if (tier == StreamingTier::Minimal) return 4 * column_bytes;
    return 6 * column_bytes;
}

inline Plan plan(int k, StreamingTier tier, int strength, uint64_t wide, uint64_t available,
                 uint64_t margin, size_t sort_bytes, bool supported, bool prefer_packed = false)
{
    if (!supported || k != 28 || (!prefer_packed && vram_fits(available, wide, margin))) return {wide};
    // The target index doubles as radix scratch. The histogram must
    // survive radix passes and therefore follows both allocations.
    size_t const prefix = resident_index_prefix(strength);
    // CUB returns a byte count with no alignment guarantee. Device
    // atomics on the following counters require naturally aligned words.
    size_t const radix = std::max(sort_bytes, target_bytes);
    size_t const workspace = prefix + ((radix + 255) & ~size_t{255});
    auto const peak = device_bytes(tier, workspace);
    if (peak >= wide) return {wide};
    return {peak, workspace};
}

} // namespace resident

resident::Plan streaming_plan(int k, StreamingTier tier, int strength, uint64_t available,
                              bool prefer_packed = false);

// The regular matcher can sometimes spill tables that the packed
// kernels must access directly. Prefer it when it fits in RAM, or
// when its disk layout is the only one that meets the host budget.
template<class Floor>
resident::Plan batch_streaming_plan(int k, StreamingTier tier, int strength, uint64_t room,
                                    uint64_t host_budget, Floor floor)
{
    auto const normal = streaming_plan(k, tier, strength, room);
    if (normal.workspace || k != 28 || tier == StreamingTier::Plain) return normal;
    bool const minimum = host_budget == 0;
    auto const regular_floor = floor(false, minimum);
    if (!minimum && regular_floor <= host_budget) return normal;
    auto const packed_floor = floor(true, false);
    if (minimum ? packed_floor >= regular_floor : packed_floor > host_budget) return normal;
    return streaming_plan(k, tier, strength, room, true);
}

} // namespace pos2gpu
