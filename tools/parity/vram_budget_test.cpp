#undef NDEBUG
#include "host/VramBudget.hpp"
#include "resident_match_checks.hpp"
#include "host/GpuBufferPool.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <iostream>

int main()
{
    using namespace pos2gpu;
    constexpr std::uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;
    constexpr std::uint64_t buffer = 128 * MiB;
    // A CPU peer and --max-host-ram can restrict the GPU worker's share.
    // --max-vram limits its device allocations independently.
    DeviceMemInfo unified{6 * GiB, 6 * GiB, 10 * GiB};
    assert(unified.host_budget(9 * GiB, 4 * GiB) == 5 * GiB);
    assert(unified.device_budget(9 * GiB, 7 * GiB) == 2 * GiB);
    assert(unified.device_budget(12 * GiB, 2 * GiB) == 6 * GiB);
    assert(unified.host_budget(12 * GiB, 11 * GiB) == 0);
    assert(unified.device_budget(4 * GiB, 5 * GiB) == 0);
    auto const scratch = vram_scratch_budget(unified.device_budget(9 * GiB, 5 * GiB), 3 * GiB, buffer);
    assert(5 * GiB + 3 * GiB + buffer + scratch == 9 * GiB);
    DeviceMemInfo discrete{6 * GiB, 8 * GiB};
    assert(discrete.host_budget(3 * GiB, 6 * GiB) == 3 * GiB);
    assert(discrete.device_budget(3 * GiB, 3 * GiB) == 6 * GiB);
    std::array tiers{StreamingTier::Plain, StreamingTier::Compact,
                     StreamingTier::Minimal, StreamingTier::Tiny, StreamingTier::Pinned};
    check_resident_match();
    for (auto tier : tiers) check_resident_budget(tier, buffer);

    struct MatchParams {
        int k, strength, num_section_bits, num_match_key_bits, num_match_target_bits, fine_bits;
        uint32_t left_rows = 0;
    };
    static_assert(match_target_bytes(28) == 64 * MiB + sizeof(std::uint32_t));
    auto const cap28 = match_phase_capacity(28, 2);
    auto const index28 = match_target_bytes(28);
    auto const stage28 = t3_bucket_stage_entries(cap28, 16) * sizeof(std::uint64_t);
    assert(stage28 == 195 * MiB);
    assert(t3_bucket_stage_entries(cap28, 32) * sizeof(std::uint64_t) == stage28 / 2);
    for (auto tier : {StreamingTier::Tiny, StreamingTier::Pinned}) {
        auto const floor = streaming_base_peak_bytes(28, tier) + buffer;
        auto const full = floor + index28 + stage28;
        assert(vram_scratch_budget(full, floor, 0) == index28 + stage28);
        assert(vram_scratch_budget(full - 1, floor, 0) < index28 + stage28);
        assert(vram_scratch_budget(full - stage28, floor, 0) == index28);
    }
    for (auto p : {MatchParams{28, 3, 2, 3, 23, -1}, MatchParams{28, 3, 2, 3, 23, 24},
                   MatchParams{28, 3, 2, 3, 22, 8}, MatchParams{28, 3, 2, 2, 24, 8},
                   MatchParams{28, 32, 2, 32, -6, 0}}) {
        try {
            (void)match_layout(p, p.strength);
            assert(false && "inconsistent match layout accepted");
        } catch (std::invalid_argument const&) {}
    }
    for (int k = 18; k <= 28; k += 2) {
        auto const baseline = streaming_base_peak_bytes(k, StreamingTier::Tiny);
        uint64_t previous = baseline;
        for (int strength = 2; supported_plot_strength(k, strength); ++strength) {
            int const bucket_bits = 2 + strength;
            auto const buckets = uint64_t{1} << bucket_bits;
            int const bits = streaming_match_index_bits(bucket_bits, k - bucket_bits);
            auto const index = match_index_bytes(buckets, bits);
            auto const layout = match_layout(MatchParams{k, strength, 2, strength, k - bucket_bits, bits},
                                             strength);
            assert(layout.num_buckets == buckets && layout.temp_needed == index);
            assert(layout.target_mask + 1 == (1u << (k - bucket_bits)));
            auto const first = match_layout(MatchParams{k, strength, 2, 2, k - 4, 8}, 2);
            assert(first.l_count_max == max_pairs_per_section(k, 2));
            auto const slice = match_layout(MatchParams{k, strength, 2, 2, k - 4, 8, 257}, 2);
            assert(slice.l_count_max == 257 && slice.temp_needed == first.temp_needed);
            assert(first.num_buckets == 16 && first.temp_needed == match_index_bytes(16, 8));
            assert(bits <= k - bucket_bits && bits <= 8);
            assert(index <= std::max(match_index_budget, match_index_bytes(buckets, 0)));
            auto const compact = streaming_base_peak_bytes(k, StreamingTier::Compact, strength);
            assert(compact == 5 * match_phase_capacity(k, 2) * sizeof(std::uint32_t) + sizeof(std::uint64_t) + index);
            auto const peak = streaming_base_peak_bytes(k, StreamingTier::Tiny, strength);
            assert(peak == baseline + index - match_index_bytes(16, 8));
            assert(peak >= previous); // Mixed-strength pipeline slots admit the highest strength.
            previous = peak;
        }
        for (auto tier : tiers) {
            auto const peak = streaming_base_peak_bytes(k, tier);
            assert(vram_fits(peak + buffer, peak, buffer));
            assert(!vram_fits(peak + buffer - 1, peak, buffer));
            assert(vram_scratch_budget(peak + buffer, peak, buffer) == 0);
            assert(vram_scratch_budget(peak + buffer - 1, peak, buffer) == 0);
            assert(vram_scratch_budget(peak + buffer + 812, peak, buffer) == 812);
        }
    }
    // Small plots retain the full partition tile and proportionally more
    // overflow capacity. Scaling the k=28 byte count alone underestimates both.
    assert(streaming_base_peak_bytes(22, StreamingTier::Tiny) >= 42 * MiB);
    assert(streaming_base_peak_bytes(22, StreamingTier::Pinned) >= 42 * MiB);
    assert(streaming_base_peak_bytes(26, StreamingTier::Plain) >= 1848 * MiB);
    assert(streaming_base_peak_bytes(28, StreamingTier::Tiny) == 1100 * MiB);
    assert(streaming_base_peak_bytes(28, StreamingTier::Minimal) == 3456 * MiB);
    assert(streaming_base_peak_bytes(28, StreamingTier::Minimal, 3) > 3456 * MiB);
    assert(streaming_match_index_bits(11, 7) == 7); // k18/s9 has only seven target bits.
    assert(streaming_match_index_bits(18, 8) == 1); // k26/s16 fits the bounded index.
    assert(streaming_match_index_bits(19, 9) == 0); // k28/s17 retains both tables' sentinels.
    auto const arc_index = match_index_bytes(16, 18);
    assert(pooled_match_index_bits(24, 16, arc_index, true) == 18);
    assert(pooled_match_index_bits(24, 16, arc_index - 1, true) == 17);
    assert(pooled_match_index_bits(24, 16, 2 * arc_index, true) == 18);
    assert(pooled_match_index_bits(24, 16, arc_index) == 15);
    // Target card capacities after a representative 390 MiB context. The
    // picker must include the buffer exactly once and stop at Tiny.
    for (auto [gib, expected] : std::array{
             std::pair{2, StreamingTier::Tiny}, std::pair{4, StreamingTier::Minimal},
             std::pair{6, StreamingTier::Compact}, std::pair{8, StreamingTier::Plain}}) {
        auto const free = gib * GiB - 390 * MiB;
        for (auto tier : tiers) {
            if (vram_fits(free, streaming_base_peak_bytes(28, tier), buffer)) {
                assert(tier == expected);
                break;
            }
        }
    }
    assert(!vram_fits(GiB - 390 * MiB, streaming_base_peak_bytes(28, StreamingTier::Tiny), buffer));
    assert(vram_fits(12 * GiB - 390 * MiB, 10468 * MiB, buffer));
    assert(vram_peak_with_margin(GiB, buffer) == GiB + buffer);
    assert(vram_peak_with_margin(GiB, UINT64_MAX) == UINT64_MAX);
    assert(!vram_fits(std::numeric_limits<std::uint64_t>::max(),
                      std::numeric_limits<std::uint64_t>::max(), 1));
    for (int k : {-1, 0, 17, 19, 30, 32, 33}) {
        bool threw = false;
        try { streaming_base_peak_bytes(k, StreamingTier::Tiny); }
        catch (std::invalid_argument const&) { threw = true; }
        assert(threw);
    }
    std::cout << "VRAM budgets: exact boundaries, target capacities, and overflow passed\n";
}
