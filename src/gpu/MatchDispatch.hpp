#pragma once

#include <algorithm>
#include <cstdint>

namespace pos2gpu {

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
