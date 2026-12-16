#pragma once

#include "host/BandedMatch.hpp"

#include <cassert>
#include <vector>

namespace {

struct HostDispatch {
    template<class F>
    void apply(uint32_t count, F fn)
    {
        for (uint32_t i = 0; i < count; ++i) fn(i);
    }
};

void check_resident_match()
{
    using namespace pos2gpu;
    using namespace pos2gpu::resident;
    static_assert(staging_bytes(StreamingTier::Plain) == 0);
    static_assert(staging_bytes(StreamingTier::Compact) == sizeof(uint64_t) * size_t{capacity});
    static_assert(staging_bytes(StreamingTier::Minimal) == 2 * staging_bytes(StreamingTier::Compact));
    static_assert(staging_bytes(StreamingTier::Tiny) == 3 * staging_bytes(StreamingTier::Compact));

    // Retain identical keys with different metadata and X-bits. Force
    // the last row out of its producer's run and into another producer.
    constexpr uint32_t stride = 2;
    constexpr uint32_t bin = 15;
    uint64_t meta[] = {0x00ffffffffffffff, 0x1234, 0x5678};
    uint32_t keys[] = {0x0fffffff, 0x0f000000, 0x0fffffff};
    uint32_t xs[] = {0x0fffffff, 0x7654, 0x9876};
    uint64_t m[2][16 * stride]{};
    uint32_t x[2][16 * stride]{};
    uint16_t low[2][16 * stride]{};
    auto dest = [&](unsigned i) { return Run{m[i], x[i], low[i]}; };
    uint32_t sizes[2][16]{};
    std::vector<ExtraRow> reserve(2 * 16 * extra_per_run);
    Scatter scatter{dest(0), meta, keys, xs, sizes[0], stride, reserve.data()};
    for (unsigned i = 0; i < 3; ++i) {
        assert(scatter.bin(i) == bin);
        scatter.store(i, bin, sizes[0][bin]++);
    }
    HostDispatch host;
    rebalance(host, sizes, stride, reserve.data(), dest);
    assert(sizes[0][bin] == 2 && sizes[1][bin] == 1);
    for (unsigned i = 0; i < 3; ++i) {
        auto const out = dest(i / stride);
        auto const pos = bin * stride + i % stride;
        assert(out.key(bin, pos) == keys[i]);
        assert(out.metadata(pos) == meta[i]);
        assert(out.xs[pos] == xs[i]);
    }
    for (auto excess : {1u, extra_per_run + 1}) {
        sizes[0][bin] = stride + excess;
        sizes[1][bin] = stride;
        try {
            rebalance(host, sizes, stride, reserve.data(), dest);
            assert(false && "accepted an incomplete match band");
        } catch (Overflow const&) {}
    }

    // Empty runs do not contribute padding or shift the next nonempty
    // run's source. The prefix includes both bands of the left slice.
    Bins bins;
    bins.rows[1][8] = 2;
    bins.rows[0][9] = 1;
    ReadBand read(bins, 8, 2);
    uint32_t src, dst;
    assert(!read.locate(0, src, dst));
    assert(read.locate(rows_per_run + 1, src, dst) && dst == 1 && src == page + 8 * rows_per_run + 1);
    assert(!read.locate(rows_per_run + 2, src, dst));
    assert(read.locate(band, src, dst) && dst == 2 && src == 9 * rows_per_run);
    assert(read.starts[2 * producers] == 3);

    uint32_t right[] = {0, 0, 7, 8, 8, 16};
    uint64_t bounds[5]{};
    host.apply(3, Offsets{right, bounds, 6, 3, 1, 32});
    assert(bounds[1] == 35 && bounds[2] == 37 && bounds[3] == 38);
}

void check_resident_budget(pos2gpu::StreamingTier tier, uint64_t margin)
{
    using namespace pos2gpu;
    using namespace pos2gpu::resident;
    for (int strength = 2; supported_plot_strength(28, strength); ++strength) {
        auto const wide = streaming_base_peak_bytes(28, tier, strength);
        // A byte-granularity sort query must leave the atomic counters aligned.
        auto const radix = whole_table(tier) ? (size_t{68} << 20) + 3 : 0;
        auto const reduced = plan(28, tier, strength, wide, wide + margin - 1, margin, radix, true);
        assert(reduced.workspace % 256 == 0 && reduced.workspace >= resident_index_prefix(strength) + radix);
        assert(reduced.workspace >= resident_index_prefix(strength) + target_bytes);
        assert(reduced.peak < wide);
        assert(plan(28, tier, strength, wide, wide + margin, margin, radix, true).workspace == 0);
        assert(plan(26, tier, strength, wide, 0, margin, radix, true).workspace == 0);
        assert(plan(28, tier, strength, wide, 0, margin, radix, false).workspace == 0);
        assert(vram_fits(reduced.peak + margin, reduced.peak, margin));
        assert(!vram_fits(reduced.peak + margin - 1, reduced.peak, margin));

        size_t allocated = 0;
        Buffers buffers(tier, reduced.workspace, nullptr,
            [&](auto*&, size_t bytes, char const*) { allocated += bytes; });
        assert(reduced.peak == allocated);
    }
}

} // namespace
