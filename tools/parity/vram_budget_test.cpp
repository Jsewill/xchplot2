#undef NDEBUG
#include "host/BandTransfer.hpp"
#include "host/VramBudget.hpp"
#include "resident_match_checks.hpp"
#include "host/GpuBufferPool.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <iostream>
#include <memory>

namespace {

void check_band_transfers()
{
    using namespace pos2gpu;
    using namespace pos2gpu::resident;
    constexpr uint64_t mib = 1U << 20, margin = 128 * mib;
    for (auto tier : {StreamingTier::Minimal, StreamingTier::Tiny, StreamingTier::Pinned}) {
        auto const wide = streaming_base_peak_bytes(28, tier, 2);
        auto const limit = (tier == StreamingTier::Minimal ? 2675 : 595) * mib;
        auto const layout = plan(28, tier, 2, wide, limit, margin, 0, true, Preference::Packed, UINT64_MAX, true);
        assert(layout.workspace.stage_runs && vram_fits(limit, layout.peak, margin));
        assert(!vram_fits(limit - mib, layout.peak, margin));
    }

    std::vector<uint64_t> window(run_window_bytes / 8), device(window.size() + 3), host(device.size());
    std::vector<uint32_t> xs(rows_per_run, 17);
    std::vector<uint16_t> low(rows_per_run, 19);
    std::map<void*, size_t> allocations{{device.data(), device.size() * sizeof(uint64_t)},
                                       {xs.data(), xs.size() * sizeof(uint32_t)}};
    struct Transfers {
        BandTransfer transfer;
        size_t submissions = 0;
        void write(void* to, void const* from, size_t size)
        {
            assert(size && size <= run_window_bytes);
            assert(transfer.device(to) || to == transfer.window);
            assert(transfer.device(from) || from == transfer.window);
            std::memcpy(to, from, size);
            ++submissions;
        }
        void copy(void* dst, void const* src, size_t n)
        {
            transfer.copy(dst, src, n, [&](void* to, void const* from, size_t size) {
                write(to, from, size);
            });
        }
    } gpu{{window.data(), &allocations, device.data()}};
    // Host and device columns may coexist in the same row. Only the two
    // host columns move. Compaction must ignore the unused tail.
    host[0] = (uint64_t{5} << 56) | 9;
    host[rows_per_run - 1] = 31;
    auto const run = gpu.transfer.stage(gpu, {host.data(), xs.data(), low.data()}, [] {});
    assert(gpu.submissions == 1 && run.xs == xs.data());
    assert(gpu.transfer.device(run.meta) && gpu.transfer.device(run.low));
    assert(run.meta[rows_per_run - 1] == 31 && run.low[rows_per_run - 1] == 19);
    uint32_t prefix[] = {4, 5}, bits[2]{}, keys[2]{}, indices[2]{};
    uint64_t meta[2] = {0, 42};
    LoadRight load{{prefix, 7}, {}, 2, meta, bits, keys, indices};
    load.load(0, run);
    load.load(1, run);
    assert(meta[0] == 9 && bits[0] == 17 && keys[0] == 0x07050013 && meta[1] == 42);
    assert(indices[0] == 0);
    bool waited = false;
    auto const slice = gpu.transfer.stage(gpu, {nullptr, xs.data(), nullptr}, [&] { waited = true; });
    assert(waited && gpu.submissions == 1 && slice.xs == xs.data() && !slice.meta && !slice.low);
    auto host_xs = std::vector<uint32_t>(rows_per_run, 37);
    auto const all = gpu.transfer.stage(gpu, {host.data(), host_xs.data(), low.data()}, [&] {
        assert(gpu.submissions == 1 && run.low[0] == 19);
        assert(reinterpret_cast<uint32_t*>(window.data() + rows_per_run)[0] == 37);
    });
    assert(gpu.submissions == 2 && all.meta == device.data() && all.xs[rows_per_run - 1] == 37);
    assert(all.low[rows_per_run - 1] == 19 && all.meta[0] == host[0]);

    // Cross the window boundary in both directions, preserving guards.
    host[window.size() + 1] = 83;
    auto const length = run_window_bytes + sizeof(uint64_t);
    gpu.copy(device.data() + 1, host.data() + 1, length);
    host[window.size() + 1] = 0;
    host.back() = 97;
    gpu.copy(host.data() + 1, device.data() + 1, length);
    assert(gpu.submissions == 6 && host[window.size() + 1] == 83 && host.back() == 97);
    ExtraRow const extra{73, 37, 11};
    BandTransfer::restore(gpu, {{host.data(), xs.data(), low.data()}, &extra, 1}, 1);
    assert(gpu.submissions == 7 && host[1] == 73 && xs[1] == 37 && low[1] == 11);
    try {
        gpu.transfer.copy(host.data() + 1, device.data(), sizeof(uint64_t),
                          [](void*, void const*, size_t) { throw std::runtime_error("failed transfer"); });
        assert(false);
    } catch (std::runtime_error const&) {}
    assert(host[1] == 73);

    // For bin 12 the rotated metadata and the host part of a split
    // short-key column both start at zero. Reproduce the T1 store
    // without allocating the full k28 host tables.
    constexpr auto bin = 12u, start = bin * rows_per_run;
    auto rows = std::make_unique_for_overwrite<uint64_t[]>(page);
    auto keys_in = std::make_unique_for_overwrite<uint16_t[]>(page);
    allocations.emplace(rows.get(), page * sizeof(uint64_t));
    allocations.emplace(keys_in.get(), page * sizeof(uint16_t));
    std::fill_n(rows.get() + start, rows_per_run, 91);
    std::fill_n(keys_in.get() + start, rows_per_run, 13);
    Storage const storage{host.data(), nullptr, nullptr, low.data(), bin * band, nullptr, nullptr, 0};
    BandTransfer::store(gpu, StoreFirst{storage, rows.get(), keys_in.get(), 0}, bin);
    assert(gpu.submissions == 9 && host.front() == 91 && host[rows_per_run - 1] == 91);
    assert(low.front() == 13 && low.back() == 13);
}

} // namespace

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
    check_band_transfers();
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
