#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace pos2gpu {

// The Metal matcher writes at most UINT32_MAX rows. Preserve the actual
// attempted 64-bit count even for pathological duplicate inputs. Publishing a
// carry before wrapping the low word prevents a later reservation from
// overwriting a row in an already completed bucket. All changes to the low
// word are RMWs. A reader after its wrap acquires the published carry through
// that release sequence. A losing carry is removed after its own increment.
template<class Atomic, class Fence>
uint64_t reserve_narrow_match_slot(Atomic low, Atomic high, Fence fence)
{
    auto value = low.load();
    while (value != UINT32_MAX) {
        if (low.compare_exchange_weak(value, value + 1)) {
            fence();
            return high.load() == 0 ? uint64_t(value) : UINT64_MAX;
        }
    }
    high.fetch_add(1);
    fence();
    if (low.fetch_add(1) != UINT32_MAX) high.fetch_sub(1);
    return UINT64_MAX;
}

// The sectioned layout reserves one counter and one capacity-sized slice
// per output section. Contiguous output uses one counter for the whole table.
enum class MatchOutput { contiguous, by_section };

enum class MatchRoute { unmeasured, two_phase, fused };

constexpr char const* match_route_name(MatchRoute route)
{
    if (route == MatchRoute::two_phase) return "two-phase";
    if (route == MatchRoute::fused) return "fused";
    return "unmeasured";
}

// Compare equal ranges of real buckets once per pooled table. Both matchers
// append into the same output and complete before returning. Warm each one
// before timing it, so first-use compilation and scratch allocation do not
// decide the rest of a farming job. A failed split restores its input cursor.
template<class Clock = std::chrono::steady_clock, class Split, class Fused>
void dispatch_match_routes(MatchRoute* choice, uint32_t first, uint32_t end,
                           Split split, Fused fused)
{
    if (first >= end) return;
    if (choice && *choice == MatchRoute::fused) {
        fused(first, end);
        return;
    }
    if (choice && *choice == MatchRoute::unmeasured && end - first >= 8) {
        uint32_t const buckets = end - first;
        uint32_t const width = std::clamp(buckets / 32, 1u, 4u);
        if (!split(first, first + width)) {
            fused(first, end);
            return;
        }
        first += width;
        fused(first, first + width);
        first += width;

        // Both strength two's 16 buckets and the larger pooled tables can
        // favor a different matcher outside the first section. Compare equal
        // shares of each section in alternating order using this member's work.
        if (buckets >= 16 && buckets % 8 == 0) {
            constexpr unsigned sections = 4;
            using Duration = decltype(Clock::now() - Clock::now());
            Duration split_time{}, fused_time{};
            int votes = 0, clear_wins = 0;
            auto measure = [&](bool two_phase, uint32_t last) {
                auto const start = Clock::now();
                if (two_phase) {
                    if (!split(first, last)) return false;
                    split_time += Clock::now() - start;
                } else {
                    fused(first, last);
                    fused_time += Clock::now() - start;
                }
                first = last;
                return true;
            };
            for (unsigned section = 0; section < sections; ++section) {
                auto const before_split = split_time, before_fused = fused_time;
                uint32_t const last = end - (sections - section - 1) * (buckets / sections);
                uint32_t const middle = first + (last - first) / 2;
                bool const split_first = section % 2 != 0;
                if (!measure(split_first, middle) || !measure(!split_first, last)) {
                    fused(first, end);
                    return;
                }
                if (buckets < 256) {
                    auto const s = split_time - before_split, f = fused_time - before_fused;
                    votes += (s < f) - (f < s);
                    // End a clear short-table trial after two sections, one in
                    // each order. Close calls use the remaining two sections so
                    // a single host wait cannot decide the cached preference.
                    clear_wins += (s + s / 3 < f) - (f + f / 3 < s);
                    if (section == 1 && (clear_wins == 2 || clear_wins == -2)) break;
                }
            }
            bool const prefer_split = votes ? votes > 0 : split_time <= fused_time;
            *choice = prefer_split ? MatchRoute::two_phase : MatchRoute::fused;
            if (first == end) return;
        } else {
            auto const start = Clock::now();
            fused(first, first + width);
            auto const middle = Clock::now();
            first += width;
            if (!split(first, first + width)) {
                fused(first, end);
                return;
            }
            auto const finish = Clock::now();
            first += width;
            *choice = (finish - middle <= middle - start) ? MatchRoute::two_phase : MatchRoute::fused;
        }
    }
    if ((!choice || *choice != MatchRoute::fused) && split(first, end)) return;
    fused(first, end);
}

struct MatchDispatchLimits {
    uint32_t buckets;
    uint32_t left_groups;
};

// Fused match grids walk one whole left section per bucket. On Level Zero
// a B580 completed two k28/strength-2 T1 buckets together, but four timed
// out. Budget 256-thread workgroups by the kernel's actual AES round count.
// T1 doubles its rounds with strength; T2/T3 always use the base rounds.
constexpr MatchDispatchLimits match_dispatch_limits(uint32_t left_groups, int extra_rounds_bits,
                                                    bool level_zero)
{
    constexpr uint32_t max_bucket_rows = 65535; // CUDA grid-Y limit.
    constexpr uint32_t level_zero_base_groups = 1u << 19;
    if (!level_zero || !left_groups) return {max_bucket_rows, left_groups};
    uint32_t const group_budget = level_zero_base_groups >> extra_rounds_bits;
    uint32_t const groups = std::min(left_groups, group_budget);
    return {std::min(max_bucket_rows, group_budget / groups), groups};
}

template<class Submit>
void for_match_buckets(uint32_t begin, uint32_t end, uint32_t limit, Submit submit)
{
    while (begin < end) {
        uint32_t const count = std::min(end - begin, limit);
        submit(begin, count);
        begin += count;
    }
}

// At high T1 strengths even one left section needs several dispatches.
template<class Submit>
void for_t1_match_dispatch(uint32_t begin, uint32_t end, uint32_t left_groups,
                           int extra_rounds_bits, bool level_zero, Submit submit)
{
    if (begin >= end || left_groups == 0) return;
    auto const limits = match_dispatch_limits(left_groups, extra_rounds_bits, level_zero);
    for_match_buckets(begin, end, limits.buckets, [&](uint32_t first, uint32_t buckets) {
        for (uint32_t left = 0; left < left_groups;) {
            uint32_t const count = std::min(left_groups - left, limits.left_groups);
            submit(first, first + buckets, left, count);
            left += count;
        }
    });
}

} // namespace pos2gpu
