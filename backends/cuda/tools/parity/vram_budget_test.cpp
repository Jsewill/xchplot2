#undef NDEBUG
#include "host/VramBudget.hpp"
#include "resident_match_checks.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <iostream>

int main()
{
    using namespace pos2gpu;
    constexpr std::uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;
    constexpr std::uint64_t buffer = 256 * MiB;
    std::array tiers{StreamingTier::Plain, StreamingTier::Compact,
                     StreamingTier::Minimal, StreamingTier::Tiny};
    check_resident_match();
    for (auto tier : tiers) check_resident_budget(tier, buffer);

    for (int k = 18; k <= 28; k += 2) {
        for (auto tier : tiers) {
            auto const peak = streaming_base_peak_bytes(k, tier);
            assert(vram_fits(peak + buffer, peak, buffer));
            assert(!vram_fits(peak + buffer - 1, peak, buffer));
            assert(vram_scratch_budget(peak + buffer, peak, buffer) == 0);
            assert(vram_scratch_budget(peak + buffer - 1, peak, buffer) == 0);
            assert(vram_scratch_budget(peak + buffer + 812, peak, buffer) == 812);
        }
    }
    // Every supported strength uses the same number of target entries
    // per batch. Only the coarse table grows with strength.
    for (int k = 18; k <= 28; k += 2) {
        for (int strength = 2; supported_plot_strength(k, strength); ++strength) {
            struct {
                int k, num_section_bits, num_match_key_bits, num_match_target_bits;
                int fine_bits = 8;
                bool exact_index = false;
            } p{k, 2, strength, k - 2 - strength};
            auto const buckets = 1u << (2 + strength);
            auto const targets = (buckets / 16u) << p.num_match_target_bits;
            auto const exact = exact_match_index_bytes(k, buckets);
            auto const index = match_index_bytes(buckets, streaming_match_index_bits(2 + strength, k - 2 - strength));
            auto const capacity = match_phase_capacity(k, 2);
            assert(streaming_base_peak_bytes(k, StreamingTier::Compact, strength) ==
                   20 * capacity + sizeof(std::uint64_t) + index);
            assert(streaming_base_peak_bytes(k, StreamingTier::Minimal, strength) ==
                   (k == 28 ? 13 : 14) * capacity + sizeof(std::uint64_t) + index);
            auto const extra = compact_resident_bytes(k, strength, 2 * GiB);
            if (k == 28) {
                assert(extra == 1040 * MiB + exact - index);
                assert(!compact_resident_bytes(k, strength, extra - 1));
                assert(compact_resident_bytes(k, strength, extra) == extra);
            } else {
                assert(!extra);
            }
            assert(exact == (buckets + 1) * 8ULL + (targets + 1) * 4ULL);
            assert(select_match_index(p, exact) == exact && p.exact_index);
            assert(streaming_match_extra_bytes(k, buckets, exact, 1) == 0);
            assert(streaming_match_extra_bytes(k, buckets, exact - 2, 1) == 0);
            assert(streaming_match_extra_bytes(k, buckets, exact - 2, 2) == (k == 28 ? 2 : 0));
            assert(streaming_match_extra_bytes(k, buckets, exact - 2, GiB) == (k == 28 ? 2 : 0));
            auto const minimum = match_index_bytes(buckets, 0);
            if (minimum < exact) {
                auto const prefix = select_match_index(p, exact - 1);
                assert(!p.exact_index && prefix < exact);
                assert(prefix == match_index_bytes(buckets, p.fine_bits));
            }
        }
    }
    // Small plots retain the full partition tile and proportionally more
    // overflow capacity. Scaling the k=28 byte count alone underestimates both.
    auto const index_growth = match_index_bytes(1u << 11, 7) - match_index_bytes(16, 8);
    assert(streaming_match_index_bits(11, 7) == 7);
    assert(streaming_base_peak_bytes(18, StreamingTier::Tiny, 9) ==
           streaming_base_peak_bytes(18, StreamingTier::Tiny, 2) + index_growth);
    assert(streaming_base_peak_bytes(22, StreamingTier::Tiny) == 42 * MiB);
    assert(streaming_base_peak_bytes(26, StreamingTier::Tiny) == 288 * MiB);
    assert(streaming_base_peak_bytes(26, StreamingTier::Plain) >= 1848 * MiB);
    assert(streaming_base_peak_bytes(28, StreamingTier::Tiny) == 1064 * MiB);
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
