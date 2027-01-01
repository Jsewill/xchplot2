#pragma once

#include "host/BandedMatch.hpp"
#include "host/BatchVram.hpp"
#include "host/FragmentMerge.hpp"
#include "host/ReplayColumns.hpp"
#include "host/GroupGpuReplay.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <vector>

namespace {

struct HostDispatch {
    void write(void* dst, void const* src, size_t bytes) { std::memcpy(dst, src, bytes); }
    uint32_t target_bits() const { return 3; }
    static uint32_t add_word(uint32_t* dst, uint32_t value)
    {
        auto const prior = *dst;
        *dst += value;
        return prior;
    }

    template<class F>
    void apply(uint32_t count, F fn)
    {
        for (uint32_t i = 0; i < count; ++i) fn(i);
    }
};

void check_group_replay()
{
    using namespace group_grow;
    using detail::ReplayTransfer;
    namespace layout = pos2gpu::resident::replay;
    constexpr uint64_t gib = uint64_t{1} << 30, margin = gib / 4, runtime = gib + (17 << 20);
    constexpr uint64_t raw = pos2gpu::resident::capacity * sizeof(uint64_t);
    GpuProducerOptions options;
    options.replay_output_bytes = 0;
    options.host_workspace_budget = runtime + 4 * gib;
    auto profiles = [&](uint64_t room, bool current = true, ReplayTransfer transfer = ReplayTransfer::direct,
                        std::vector<GpuProducerPreflight> initial = {}) {
        detail::group_replay_profiles(initial, 28, 2, options, current, room, margin, runtime, "gpu", transfer);
        return initial;
    };
    assert(profiles(gib, true, ReplayTransfer::unsupported).empty());
    // The smallest device sort has the most host padding. Its staged
    // transfer must fit the sizing ceiling even on the final dispatch.
    pos2gpu::replay::Plan staged{0, true, layout::Method::packed, 0, layout::packings.back()};
    staged.ram = layout::Shape(staged).host(0);
    options.host_workspace_budget = runtime + staged.ram;
    options.replay = staged;
    auto const bound = profiles(layout::peak(2, staged) + margin, true, ReplayTransfer::staged);
    assert(bound.size() == 1 && bound.front().replay == staged);
    options.replay = {};
    options.host_workspace_budget = runtime + 4 * gib;
    auto const single = profiles(gib);
    assert(single.size() == 1 && single[0].replay.packed());
    auto const& profile = single.front();
    assert(profile.tiled_host_bytes <= options.host_workspace_budget);
    assert(profile.borrowed_host_bytes == profile.tiled_host_bytes + raw);
    assert(profile.device_bytes == layout::peak(2, profile.replay) + margin);
    assert(profile.device_bytes <= gib && profile.physical_identity == "gpu");
    // A regular tier wins if it fits both grants. Its host peak alone
    // can force replay even when the ordinary VRAM floor is affordable.
    GpuProducerPreflight ordinary{"tiny", runtime + 6 * gib, runtime + 4 * gib, gib, "gpu"};
    assert(!profiles(gib, true, ReplayTransfer::direct, {ordinary})[0].replay);
    ++ordinary.tiled_host_bytes;
    assert(profiles(gib, true, ReplayTransfer::direct, {ordinary})[0].replay == profile.replay);
    options.replay_output_bytes = UINT64_MAX;
    auto const borrowed = profiles(gib);
    assert(borrowed.size() == 1 && borrowed.front().replay.packed());
    assert(borrowed.front().tiled_host_bytes + raw > options.host_workspace_budget);
    assert(borrowed.front().borrowed_host_bytes <= options.host_workspace_budget);
    assert(borrowed.front().replay.released_before_output);
    options.host_workspace_budget += raw;
    options.max_vram_bytes = gib;
    for (auto transfer : {ReplayTransfer::direct, ReplayTransfer::staged})
    {
        auto const offers = profiles(UINT64_MAX, false, transfer);
        assert(!offers.empty());
        auto last = gib + 1;
        for (auto const& offer : offers)
        {
            assert(offer.replay && offer.device_bytes < last && offer.borrowed_host_bytes <= options.host_workspace_budget);
            assert(offer.replay.stage_host == (transfer == ReplayTransfer::staged));
            last = offer.device_bytes;
            // A worker can have more room at dispatch than when it
            // advertised this lease. Honor the exact accepted layout.
            auto const original = options;
            options.replay = offer.replay;
            options.host_workspace_budget = offer.borrowed_host_bytes;
            auto const bound = profiles(gib, true, transfer);
            assert(bound.size() == 1 && bound[0].replay == offer.replay);
            try { (void)profiles(last - 1, true, transfer); assert(false); }
            catch (pos2gpu::InsufficientVramError const&) {}
            options = original;
        }
    }
    options.replay_output_bytes = 0;
    options.host_workspace_budget = runtime + gib;
    assert(profiles(gib).empty());
    auto advice = [&](uint64_t room) -> std::string_view {
        detail::GroupProfiles request{28, 2, options, room, margin, runtime, raw / sizeof(uint64_t), 0, true, {}};
        return request.replay_advice(ReplayTransfer::direct);
    };
    assert(advice(gib).find("--tier tiny") != std::string_view::npos);
    assert(advice(margin).find("--max-vram") != std::string_view::npos);
    options.tier = "tiny";
    assert(profiles(gib).front().replay.windowed());
    options.host_workspace_budget = runtime + gib - 1;
    auto const below = profiles(gib);
    assert(!below.empty() && below.front().tiled_host_bytes < runtime + gib);
    options.host_workspace_budget = runtime + gib / 2;
    assert(profiles(gib).empty());
    assert(advice(gib).find("--max-host-ram") != std::string_view::npos);
    options.host_workspace_budget = runtime + 8 * gib;
    options.tier = "compact";
    assert(profiles(gib).empty());

    // A private worker has room for the full table, but cannot keep
    // that table alongside a second copy of the finished member.
    options.tier = "auto";
    options.host_workspace_budget = runtime + 5 * gib;
    options.replay_output_bytes = gib + gib / 4;
    auto const worker = profiles(gib / 2);
    assert(worker.size() == 1 && worker.front().replay.packed());
    auto const& offered = worker.front();
    auto const before = offered.tiled_host_bytes + options.replay_output_bytes;
    assert(before > options.host_workspace_budget && offered.tiled_host_bytes <= options.host_workspace_budget);
    assert(before - offered.replay.released_before_output <= options.host_workspace_budget);
    options.replay = offered.replay;
    options.replay_output_bytes = 0;
    options.host_workspace_budget = offered.tiled_host_bytes;
    assert(profiles(gib / 2).front().replay == offered.replay);

    // The direct compact builder has the same peak as the worker, but
    // its grant excludes the separately budgeted destination.
    options.replay = {};
    options.reserved_output_bytes = gib + gib / 4;
    options.host_workspace_budget = runtime + 5 * gib - options.reserved_output_bytes;
    auto const direct = profiles(gib / 2);
    assert(direct.size() == 1 && direct.front().replay == offered.replay);
    options.reserved_output_bytes = 0;
    auto const preallocated = profiles(gib / 2);
    assert(preallocated.empty() || !preallocated.front().replay.packed());

    options.host_workspace_budget = runtime + 4 * gib - raw;
    options.reserved_output_bytes = raw;
    options.replay_output_bytes = UINT64_MAX;
    auto const owned = profiles(gib);
    assert(owned.size() == 1 && owned.front().replay == borrowed.front().replay);

    // A two-run member retires its table tail before the first tile.
    // The worker and direct builder must still budget for the readback,
    // saved run and runtime alongside the result.
    options = {};
    options.host_workspace_budget = runtime + 7 * gib / 2;
    options.replay_output_bytes = gib;
    auto const pair = profiles(gib / 2);
    assert(pair.size() == 1 && pair.front().replay.halves());
    auto const& selected = pair.front().replay;
    auto const delivery = pos2gpu::resident::replay::Shape(selected).delivery(selected.device_slots);
    assert(selected.released_before_output == selected.host_budget() - delivery);
    assert(pair.front().tiled_host_bytes + selected.extra_output_bytes(gib) <= options.host_workspace_budget);
    options.host_workspace_budget -= gib;
    options.replay_output_bytes = 0;
    options.reserved_output_bytes = gib;
    assert(profiles(gib / 2).front().replay == selected);
    options.reserved_output_bytes = 0;
    auto const simultaneous = profiles(gib / 2);
    assert(simultaneous.empty() || !simultaneous.front().replay.halves());

    // In contrast, a second range rebuilds the tables alongside the
    // first range's output. Never lend that space to the match again.
    for (auto transfer : {ReplayTransfer::direct, ReplayTransfer::staged}) {
        options = {};
        options.replay_output_bytes = 0;
        options.host_workspace_budget = runtime + gib;
        auto const room = 9 * gib / 4;
        assert(profiles(room, true, transfer).empty());
        options.tier = "tiny";
        auto const offers = profiles(room, true, transfer);
        assert(offers.size() == 1);
        auto const& plan = offers.front().replay;
        assert(plan.ranges() == 2 && plan.pass_count() == 8 && !plan.released_before_output);
        options.replay = plan;
        options.reserved_output_bytes = gib;
        options.host_workspace_budget = offers.front().tiled_host_bytes;
        assert(profiles(room, true, transfer).front().replay == plan);
        --options.host_workspace_budget;
        try { (void)profiles(room, true, transfer); assert(false); }
        catch (pos2gpu::InsufficientVramError const&) {}
    }
}

void check_vram_samples()
{
    using namespace pos2gpu;
    constexpr auto mib = uint64_t{1} << 20;
    auto const hint = vram_sample_notice(1210 * mib, 630 * mib, 768 * mib, false);
    assert(hint.find("1210 MiB drop") != std::string::npos && hint.find("630 MiB including") != std::string::npos);
    assert(hint.find("--max-vram setting is 768 MiB") != std::string::npos);
    assert(hint.find("Plotting succeeded") != std::string::npos && hint.find("--check-vram on") != std::string::npos);
    assert(vram_sample_notice(630 * mib, 630 * mib, 0, true).empty());
    auto const initial = [](int id, size_t& free, size_t& total) {
        assert(id == 3);
        free = total = 2048 * mib;
        return true;
    };
    auto const read = [](int id, size_t& free, size_t& total) {
        assert(id == 3);
        free = 1024 * mib;
        total = 2048 * mib;
        return true;
    };
    auto const unavailable = [](int, size_t&, size_t&) { return false; };
    VramWatchdog measured(3, true, initial, read);
    assert(measured.report("test", "Tiny", 512 * mib, 256 * mib, 256 * mib, false) == 1024 * mib);
    VramWatchdog absent(3, false, unavailable, read);
    assert(!absent.report("test", "Tiny", 1, 0, 0, false));
    for (auto probe : {+read, +unavailable}) {
        VramWatchdog strict(3, true, initial, probe);
        try {
            strict.report("test", "Tiny", 512 * mib, 0, 256 * mib, false);
            assert(false);
        } catch (InsufficientVramError const& e) {
            auto const message = std::string_view(e.what());
            assert(message.find("VRAM assertion failed") != message.npos);
            assert(message.find("Plotting succeeded") == message.npos);
            assert(message.find(probe == +read ? "1024 MiB drop" : "stopped reporting") != message.npos);
        }
    }
}

void check_saved_band()
{
    using pos2gpu::resident::replay::window::SavedBand;
    constexpr auto base = uint64_t{13} << 52;
    constexpr auto last = base + (uint64_t{1} << 52) - 1;
    SavedBand<16> saved;
    std::vector<uint64_t> input{base, base, base + 1, base + (uint64_t{61} << 28),
                                base + (uint64_t{61} << 28), last - 1, last, last};
    for (unsigned count = 0; count <= input.size(); ++count) {
        // Reuse both arrays, including on a shorter, empty or duplicate run.
        saved.save(base, std::span(input).first(count));
        assert(saved.count == count);
        std::vector<uint64_t> rows(count);
        rows.insert(rows.end(), {base, last - 1, last});
        auto expected = rows;
        std::copy_n(input.begin(), count, expected.begin());
        std::sort(expected.begin(), expected.end());
        saved.merge(base, rows);
        assert(rows == expected);
    }
    // The first unused word can hold a right input, including when
    // the low bits of the last saved row end partway through a word.
    saved.save(base, {});
    constexpr auto tail = saved.low_words(16) - saved.low_words(7);
    auto* borrowed = saved.borrow_tail(tail, 7);
    std::fill_n(borrowed, tail, 0xcafe1234u);
    saved.save(base, std::span(input).first(7));
    assert(saved.borrow_tail(tail, 7) == borrowed);
    for (size_t i = 0; i < tail; ++i) assert(borrowed[i] == 0xcafe1234u);
    std::vector<uint64_t> merged(7);
    saved.merge(base, merged);
    assert(std::equal(merged.begin(), merged.end(), input.begin()));
    try {
        saved.borrow_tail(tail + 1, 7);
        assert(false);
    } catch (std::logic_error const&) {}
    try {
        saved.borrow_tail(1, 6);
        assert(false);
    } catch (std::logic_error const&) {}
    saved.save(base, {});
    assert(!saved.count);
    try {
        uint64_t outside = last + 1;
        saved.save(base, {&outside, 1});
        assert(false);
    } catch (std::runtime_error const&) {}
}

void check_window_space()
{
    namespace window = pos2gpu::resident::replay::window;
    using window::BandSpace;
    // A short final range can lend entire bands. Active bands must
    // reserve every low word the current output edge might overwrite.
    BandSpace::Band bands[3];
    for (unsigned edge = 0; edge < 4; ++edge) {
        BandSpace const space{3, 2, window::saved_limit(edge)};
        auto const reserved = BandSpace::Band::low_words(space.limit);
        for (unsigned i = 0; i < space.active; ++i) bands[i].low_data()[reserved - 1] = 0xfeed;
        constexpr auto last = window::right_bin_bytes / sizeof(uint32_t) - 1;
        for (unsigned i = 0; i < space.bins(); ++i) {
            auto* bin = space.borrow(bands, i);
            bin[0] = i; bin[last] = ~i;
        }
        for (unsigned i = 0; i < space.bins(); ++i) {
            auto const* bin = space.borrow(bands, i);
            assert(bin[0] == i && bin[last] == ~i);
        }
        for (unsigned i = 0; i < space.active; ++i) assert(bands[i].low_data()[reserved - 1] == 0xfeed);
        try { space.borrow(bands, space.bins()); assert(false); }
        catch (std::logic_error const&) {}
    }

    // Check every possible split. Saving a partial source must buy
    // a rebuild, and the planner and matcher must agree on each edge.
    for (unsigned width = 1; width <= window::max_width; ++width) {
        for (unsigned budget = window::right_bins; budget <= 4 * window::right_bins; ++budget) {
            auto const bins = window::useful_bins(width, budget);
            assert(bins <= budget && bins >= window::right_bins);
            bool useful = false;
            for (unsigned start = 0; start < window::max_width; start += width) {
                auto const active = pos2gpu::replay::range_width(start, width);
                for (unsigned edge = 0; edge < 4; ++edge) {
                    BandSpace const space{width, active, window::saved_limit(edge)};
                    auto const sources = space.sources(bins);
                    assert(sources == space.sources(budget) && sources * window::right_bins <= bins + space.bins());
                    useful |= space.sources(bins - 1) < sources;
                }
            }
            assert(useful);
        }
    }
}

void check_fragment_merge()
{
    using pos2gpu::detail::merge_fragment_tiles;
    constexpr auto base = uint64_t{9} << 52;
    constexpr auto half = base + (uint64_t{1} << 51);
    for (auto runs : {1u, 2u, 4u, 8u, 16u}) {
        std::vector<uint64_t> ends{0}, input;
        for (unsigned i = 0; i < runs; ++i) {
            // Include empty runs and duplicates exactly at a lane boundary.
            if (i % 3 != 1)
                input.insert(input.end(), {base + i, half, half, half + i, base + (uint64_t{1} << 52) - 1});
            ends.push_back(input.size());
        }
        auto expected = input;
        std::sort(expected.begin(), expected.end());
        for (auto lanes : {1u, 2u, 3u, 4u}) {
            auto rows = input;
            std::vector<uint64_t> other(rows.size());
            auto const* merged = merge_fragment_tiles(rows.data(), other.data(), ends, base, 52, lanes);
            assert(std::equal(expected.begin(), expected.end(), merged));
            if (runs == 4) assert(merged == rows.data());
        }
    }
    uint64_t data[]{1, 2}, scratch[2]{};
    for (auto ends : {std::vector<uint64_t>{0, 1, 1, 2}, std::vector<uint64_t>{0, 2, 1}}) {
        try {
            merge_fragment_tiles(data, scratch, ends, 0, 56, 2);
            assert(false);
        } catch (std::logic_error const&) {}
    }
}

void check_replay_columns(pos2gpu::replay::Packing packing)
{
    using namespace pos2gpu::resident::replay;
    HostDispatch host;
    // Exercise both ends of the directory, a long run of equal
    // prefixes, a short run, empty bins and an exactly full last bin.
    Shape const shape(packing);
    auto const rows = shape.rows;
    auto const n = rows + 37;
    std::vector<uint64_t> meta(n), restored(n);
    std::vector<uint32_t> keys(n), xs(n), bits(n), info(n), indices(n);
    for (unsigned i = 0; i < n; ++i) {
        auto const prefix = i % 3 ? 4095 : i % 7;
        meta[i] = (uint64_t(prefix) << 44) | (uint64_t(i % 16) << 40) | i;
        keys[i] = ((i < 37 ? 14u : 15u) << 24) | (prefix << 12) | (i % 177);
        xs[i] = (i * 2654435761u) & 0xfffffff;
    }
    for (auto field : {Field::pair, Field::key_x, Field::x}) {
        // Sixteen runs retire together. Deliberately leave holes so
        // a split column cannot assume contiguous slots or memory.
        SlotMap slots(shape);
        slots.start_pass();
        Runs runs{};
        auto const first = 16 * shape.x_slots;
        auto const unit = shape.slot_size / ColumnSpan::parts;
        for (unsigned j = 0; j < 2 * shape.parts(field); ++j) slots.used[first + j] = j % 2;
        size_t written = 0;
        for (unsigned j = 0; j < ColumnSpan::parts; ++j) {
            slots.assign_column(runs.at[0], field, j);
            auto const start = written;
            slots.column_parts(runs.at[0], field, j, [&](unsigned slot, size_t offset, size_t pos, size_t len) {
                assert(slot == first + 2 * (written / shape.slot_size));
                assert(offset == written % shape.slot_size && offset + len <= shape.slot_size);
                assert(pos == written - start);
                written += len;
            });
            assert(written - start == unit * shape.parts(field));
        }
        slots.retire(runs, 0, field == Field::pair ? 2 : 3, 0, ColumnSpan::parts);
        for (unsigned j = 0; j < 2 * shape.parts(field); ++j) assert(slots.used[first + j] == bool(j % 2));
        auto const bytes = shape.slot_size * shape.parts(field);
        std::vector<uint32_t> memory(bytes / sizeof(uint32_t), 0xcccccccc);
        IndexedColumn column(reinterpret_cast<Word*>(memory.data()), field, shape);
        assert(column.stride * 16 == memory.size());
        std::vector<Word> full(field != Field::pair ? shape.page_rows : 0);
        uint32_t counts[16]{};
        IndexRows<HostDispatch> store{column, meta.data(), keys.data(), field != Field::pair ? xs.data() : nullptr,
                                      full.data(), false, 15u, field == Field::x ? 3u : 4u};
        prepare_column(host, n, store, counts);
        assert(!counts[0] && counts[14] == 37 && counts[15] == rows);
        store.scatter = true;
        for (unsigned i = n; i > 0; --i) store(i - 1);
        auto last = column;
        last.base = column.offsets(14);
        std::vector<Word> gathered;
        if (field != Field::pair) {
            gathered.insert(gathered.end(), full.begin() + 14 * rows, full.begin() + 14 * rows + 37);
            gathered.insert(gathered.end(), full.begin() + 15 * rows, full.end());
        }
        std::fill(restored.begin(), restored.end(), UINT64_MAX);
        ExpandColumns expand{last, field != Field::pair ? gathered.data() : nullptr, restored.data(), bits.data(),
                             info.data(), indices.data(), 9, 47, field == Field::x, {0, 37}};
        host.apply(2 * ColumnSpan::prefixes * ExpandColumns::lanes, expand);
        std::vector<bool> seen(n);
        for (unsigned j = 0; j < n; ++j) {
            auto const i = uint32_t(restored[j]);
            assert(i < n && !seen[i] && (i < 37) == (j < 37));
            assert(restored[j] == meta[i]);
            seen[i] = true;
            if (field != Field::pair) assert(bits[j] == xs[i]);
            if (field == Field::key_x) {
                assert(indices[j] == 47 + j);
                assert(info[j] == ((9u << 24) | (keys[i] & 0xffffff)));
            }
        }
        // Count an overflowing bin but never store its extra rows.
        std::vector<uint32_t> overflow(n, keys.back());
        store.keys = overflow.data();
        store.scatter = false;
        prepare_column(host, n, store, counts);
        store.scatter = true;
        for (unsigned i = 0; i < n; ++i) store(i);
        assert(counts[15] == n && column.offsets(15)[ColumnSpan::prefixes - 1] == n);
    }
}

// T2 can need a partial slot in each retained bin before the next
// right probe retires its T1 pages. Exercise the actual slot allocator
// at that overlap, including the smallest right probes.
void check_indexed_slots(pos2gpu::replay::Packing packing, bool wide)
{
    using namespace pos2gpu::resident::replay;
    for (auto method : {Method::halves, Method::quarters}) {
        pos2gpu::replay::Plan plan{0, false, method, 0, packing};
        plan.indexed_runs = true;
        plan.wide_probes = wide;
        Shape const shape(plan);
        SlotMap slots(shape);
        slots.start_pass();
        Runs first{}, second{};
        for (unsigned bin = 0; bin < 16; ++bin) slots.retire(first, bin, 1);
        for (auto& bin : first.at)
            for (unsigned i = 0; i < shape.runs; ++i) slots.assign_column(bin, Field::pair, i);
        ProbeLayout const probe(2, packing, wide);
        auto const bins = plan.halves() ? 12u : 8u;
        for (unsigned step = 0; step < 4 * probe.steps(); ++step) {
            auto const right = step / probe.pieces;
            if (right >= 4) slots.retire(first, right, 2, probe.start(step), probe.runs());
            for (unsigned slice = 0; slice < probe.slices(); ++slice) {
                auto const i = probe.page_index(right, step, slice);
                for (unsigned b = 0; b < bins; ++b) {
                    auto* bin = second.at[b];
                    bin[i].first = slots.take();
                    slots.assign_column(bin, b < 4 ? Field::x : Field::key_x, i);
                }
            }
        }
        for (unsigned bin = 0; bin < 4; ++bin) slots.retire(first, bin, 2);
        for (unsigned bin = 0; bin < bins; ++bin) slots.retire(second, bin, 3);
        assert(std::none_of(slots.used.begin(), slots.used.begin() + shape.total_slots, [](bool v) { return v; }));
    }
}

void check_tiled_readback()
{
    namespace layout = pos2gpu::resident::replay;
    namespace replay = pos2gpu::replay;
    constexpr auto step = uint64_t{1} << replay::tile_shift;
    HostDispatch dispatch;
    for (unsigned bin = 0; bin < replay::bands; ++bin) {
        auto const base = bin * replay::tiles_per_band * step;
        // Equal values at the start of a tile, empty tiles, and the
        // maximum 56-bit row must all have exactly one owner.
        uint64_t rows[]{base, base + step - 1, base + step, base + step, base + replay::tiles_per_band * step - 1};
        uint32_t ends[replay::tiles_per_band]{};
        dispatch.apply(replay::tiles_per_band, layout::TileEnds{rows, ends, 5, bin});
        for (unsigned i = 0; i < replay::tiles_per_band; ++i)
            assert(ends[i] == std::lower_bound(std::begin(rows), std::end(rows), base + (i + 1) * step) - rows);
    }
    for (bool staged : {false, true}) {
        auto fit = [=](uint64_t ram) {
            return layout::prefer(28, 2, {}, ram, 5ULL << 30, 256ULL << 20, 1, [](auto) { return false; }, staged);
        };
        auto const whole = fit(1ULL << 30);
        assert(whole.packed() && !whole.sliced() && !whole.tiled_readback);
        auto const band_bytes = layout::Shape(whole).overhead + layout::readback_slots * layout::slot_bytes;
        assert(!fit(band_bytes).tiled_readback);
        auto const tiled = fit(band_bytes - 1);
        assert(tiled.packed() && !tiled.sliced() && tiled.tiled_readback && tiled.pipeline().ends_with("-tiles"));
        layout::Shape const shape(tiled);
        assert(shape.range_slots * shape.slot_size >= replay::tile_rows * sizeof(uint64_t));
        assert((shape.range_slots - 1) * shape.slot_size < replay::tile_rows * sizeof(uint64_t));
        assert(tiled.device_slots + shape.range_slots == shape.total_slots);
        assert(tiled.host_budget() == shape.delivery(tiled.device_slots));
        assert(fit(tiled.host_budget()) == tiled && !fit(tiled.host_budget() - 1));
    }
    // At the whole-band threshold some rows must still stay on the
    // host. More RAM must not turn a single pass into repeated work.
    auto const ram = layout::replay_reserve + layout::readback_slots * layout::slot_bytes;
    for (auto grant : {ram - 1, ram}) {
        auto const plan = layout::prefer(28, 2, {}, grant, 4030ULL << 20, 256ULL << 20,
                                         1, [](auto) { return false; }, false, true);
        if (layout::ordered_overhead < layout::replay_reserve)
            assert(plan.tiled_readback && plan.indexed_runs && plan.pass_count() == 1);
    }
}

void check_gpu_replay()
{
    check_tiled_readback();
    using pos2gpu::StreamingTier;
    namespace layout = pos2gpu::resident::replay;
    constexpr auto host = pos2gpu::replay::host_bytes;
    constexpr auto margin = uint64_t{256} << 20;
    constexpr auto room = host;
    auto const no = [](auto) { return false; };
    auto const minimal = [](auto tier) { return tier == StreamingTier::Minimal; };
    assert(layout::prefer(28, 2, {}, host, room, margin, 0, no));
    assert(!layout::prefer(28, 2, {}, host, room, margin, 0, minimal));
    assert(layout::prefer(28, 2, StreamingTier::Tiny, host, room, margin, 1, minimal));
    assert(!layout::prefer(28, 2, StreamingTier::Compact, host, room, margin, 0, no));
    // Both memory boundaries include the same driver reserve.
    constexpr auto budget = uint64_t{1} << 30;
    assert(!layout::prefer(28, 2, {}, budget, budget, margin, 0, no));
    assert(layout::prefer(28, 2, {}, host, room - 1, margin, 0, no));
    auto const slim = layout::prefer(28, 2, {}, host - 1, room, margin, 0, no);
    assert(slim.halves() && slim.indexed_runs && slim.host_budget() < host);
    assert(layout::peak(2, slim) + margin <= room);
    auto windowed = [&](uint64_t ram, uint64_t vram) {
        return layout::prefer(28, 2, {}, ram, vram, margin, 0, no, false, true);
    };
    using pos2gpu::replay::WindowInputs;
    namespace window = layout::window;
    auto const tiled = windowed(budget, budget);
    assert(tiled && tiled.windowed() && tiled.host_budget() <= budget);
    assert(tiled.host_budget() == window::table_bytes(tiled) + tiled.width * window::saved_band +
           layout::ordered_overhead);
    constexpr auto direct_cuda = layout::ordered_overhead < layout::replay_reserve;
    // A direct readback leaves enough RAM to justify a second source
    // with the prefix index. With a staged writer, keep the exact index.
    assert(tiled.pass_count() == (direct_cuda ? 2u : 4u));
    assert(tiled.prefix_only == direct_cuda && tiled.device_bins && !tiled.host_left());
    // The first two edges of an eight-band window each hold an
    // extra T2 source. The last two must give all that space back.
    auto const available = [](unsigned edge) {
        return window::BandSpace{8, 8, window::saved_limit(edge)}.sources(window::right_bins);
    };
    assert(available(0) == 2 && available(1) == 2 && available(2) == 1 && available(3) == 1);
    // Two idle bands in the last six-band range now help even after
    // the active bands must reclaim their own low words.
    auto const last = window::BandSpace{6, 4, window::saved_limit(3)};
    assert(last.sources(window::right_bins + 16) == 2);
    assert(window::reads(tiled).sources == (direct_cuda ? 32u : 64u));
    assert(tiled.width * (tiled.pass_count() - 1) < pos2gpu::replay::bands);
    assert(tiled.width * tiled.pass_count() >= pos2gpu::replay::bands);
    auto const minimum = layout::peak(2, tiled) + layout::cache_margin;
    assert(minimum <= budget);
    assert(windowed(budget, minimum) == tiled);
    auto const below_tiled = windowed(budget, minimum - 1);
    assert(below_tiled && below_tiled != tiled && layout::peak(2, below_tiled) + layout::cache_margin < minimum);
    assert(below_tiled.width < tiled.width || below_tiled.device_bins < tiled.device_bins);
    auto const small = windowed(budget, 768ULL << 20);
    assert(small.windowed() && small.host_left() && !small.host_planes());
    assert(small.width == (direct_cuda ? 5u : 3u));
    auto const window_floor = window::layout(1, 1, WindowInputs::host_left_and_planes, false, 0, true);
    auto const lower = layout::peak(2, window_floor) + margin;
    assert(windowed(window_floor.host_budget(), lower) == window_floor);
    auto const at_floor = windowed(budget, lower);
    assert(at_floor && layout::peak(2, at_floor) + margin == lower && at_floor.ram <= budget);
    assert(window::reads(at_floor).sources == (direct_cuda ? 288u : 320u));
    assert(!windowed(budget, lower - 1));
    auto const cached = layout::prefer_window(2, host, budget, margin, false);
    // The best fully cached traversal must still compete with the
    // smaller indexed table. Compare how much each actually reads.
    assert(cached.windowed() && cached.cached == 2 && cached.width == 16);
    assert(window::reads(cached).sources == (direct_cuda ? 9u : 10u));
    auto const indexed = windowed(host, budget);
    assert(indexed.indexed_runs && indexed.ranges() == 2u);
    assert(layout::input_bytes_per_row(indexed) < layout::input_bytes_per_row(cached));
    // The first device-resident window can hold only one output band.
    // The wider, staged window still fits and can visit its inputs less.
    auto const first_direct = layout::peak(2, window::layout(1, 1, WindowInputs::device, false, 0, true)) + margin;
    for (auto const staged : {false, true}) {
        auto const select = [&](uint64_t bytes) {
            return layout::prefer_window(2, host, bytes, margin, staged);
        };
        auto prior = select(first_direct - 1);
        assert(prior.windowed() && prior.host_left());
        for (auto bytes = first_direct; bytes <= budget; bytes += 1ULL << 20) {
            auto const plan = select(bytes);
            assert(plan && plan.stage_host == staged && plan.host_budget() <= host);
            assert(layout::peak(2, plan) + margin <= bytes);
            assert(layout::input_bytes_per_row(plan) <= layout::input_bytes_per_row(prior));
            prior = plan;
        }
        assert(!prior.host_left());
    }
    // With less RAM and more VRAM, keep half the output at a time.
    auto const kernel_reserve = layout::table_overhead - layout::full_overhead;
    auto const rebuilt = windowed(budget, host + kernel_reserve);
    assert(rebuilt.method == layout::Method::quarters && rebuilt.ranges() == 2 && rebuilt.indexed_runs);
    // The compressed bands make the same single-pass layout fit with
    // a transfer window. More VRAM can also substitute for a host table.
    auto const staged_window = layout::prefer_window(2, host, budget, margin, true);
    assert(staged_window.windowed() && staged_window.cached == 2 && staged_window.width == 16);
    for (unsigned n : {2u, 4u}) {
        auto const model = window::layout(8, n, WindowInputs::device, false, n * window::right_bins);
        auto const vram = layout::peak(2, model) + layout::cache_margin;
        auto const device = layout::prefer_window(2, model.host_budget(), vram, margin, false);
        assert(device.windowed() && device.device_bins == n * window::right_bins && device.cached == n);
        assert(device.width == 8 && device.pass_count() == 2 && device.host_budget() <= budget);
        assert(layout::peak(2, device) + margin <= vram);
        assert(window::table_bytes(device) == window::source_slots * window::first_bytes);
        auto const cpu = window::layout(8, n, WindowInputs::device, false);
        assert(cpu.pipeline() != device.pipeline());
        assert(window::table_bytes(cpu) - window::table_bytes(device) ==
               window::device_bytes(device) - window::device_bytes(cpu));
        assert(window::reads(device).sources == (n == 4 ? 16u : 24u));
    }
    // At 1 GiB RAM and 1.5 GiB VRAM a prefix can save another rebuild,
    // but resolving its targets on each probe costs more. Use the full
    // index and keep the frequently copied T1 band on the GPU.
    {
        auto const vram = 3 * budget / 2;
        auto const partial = windowed(budget, vram);
        assert(partial.windowed() && !partial.prefix_only && partial.device_right_band());
        assert(partial.extra_bins == (direct_cuda ? 32u : 16u));
        assert(partial.device_bins > 2 * window::right_bins && partial.device_bins < window::retained_bins(partial));
        assert(partial.host_budget() <= budget && layout::peak(2, partial) + layout::cache_margin <= vram);
        auto const reads = window::reads(partial);
        assert(reads.sources == (direct_cuda ? 20u : 22u));
        auto const old = window::layout(8, 2, WindowInputs::device_right_band, false, 2 * window::right_bins);
        assert(layout::input_bytes_per_row(partial) < layout::input_bytes_per_row(old));
        auto const moved = window::layout(partial.width, partial.cached, WindowInputs::device, false,
            partial.device_bins, false, partial.extra_bins);
        assert(reads.transfer_bytes(partial) < window::reads(moved).transfer_bytes(moved));
    }
    // A fourth T1 band can live beyond the output on the GPU. The
    // retired host table must still hold a full band for the merge.
    for (bool staged : {false, true}) {
        auto const bins = 2 * window::right_bins;
        auto const original = window::layout(8, 2, WindowInputs::device, staged, bins);
        auto const split = window::layout(8, 2, WindowInputs::device_right_band, staged, bins);
        auto const moved = window::right_runs * window::first_bytes;
        assert(window::device_bytes(split) - window::device_bytes(original) == moved);
        assert(original.host_budget() - split.host_budget() == moved);
        assert(window::table_bytes(split) >= pos2gpu::resident::band * sizeof(uint64_t));
        auto const vram = layout::peak(2, split) + layout::cache_margin;
        auto const exact = layout::prefer_window(2, split.host_budget(), vram, margin, staged);
        assert(exact == split && !exact.host_left() && exact.pipeline() != original.pipeline());
        auto const below = layout::prefer_window(2, split.host_budget(), vram - 1, margin, staged);
        assert(below && below != split && below.host_budget() <= split.host_budget());
        assert(layout::peak(2, below) + margin < vram);
    }
    // An output that stays live across ranges cannot lend its RAM.
    auto const deferred_range = layout::prefer(28, 2, {}, budget / 2, host, margin / 2, 1, no, false, true, budget);
    assert(deferred_range.rebuilds() && !deferred_range.released_before_output && deferred_range.host_budget() <= budget / 2);
    // A full sort can work with a split cache even when rounding
    // the device allocation up to the next whole source cannot.
    for (bool staged : {false, true}) {
        auto const grant = window::layout(16, 2, WindowInputs::device_right_band, staged,
                                          window::right_bins + 1).host_budget();
        auto const vram = 1408ULL << 20;
        auto const partial = layout::prefer_window(2, grant, vram, margin, staged);
        assert(partial.windowed() && partial.pass_count() == 1 && partial.cached == 2);
        assert(partial.device_bins > 0 && partial.device_bins % window::right_bins);
        assert(partial.host_budget() <= grant && layout::peak(2, partial) + layout::cache_margin <= vram);
        assert(window::device_bytes(partial) <= partial.device_slots * layout::slot_bytes);
        auto const whole = window::layout(partial.width, partial.cached, partial.inputs, staged,
                                          partial.cached * window::right_bins);
        assert(layout::peak(2, whole) + layout::cache_margin > vram);
        auto const delta = window::device_bytes(whole) - window::device_bytes(partial);
        assert(delta == window::table_bytes(partial) - window::table_bytes(whole));
        assert(delta == (whole.device_bins - partial.device_bins) * window::right_bin_bytes);
    }
    assert(cached.pipeline() != tiled.pipeline() && small.pipeline() != tiled.pipeline());
    for (unsigned depth : {1u, 2u, 4u}) {
        unsigned pairs[4][4]{};
        for (unsigned first = 0; first < 4; first += depth) {
            unsigned previous = first;
            for (unsigned i = 0; i < 4; ++i) {
                auto const source = layout::window::left_source(first, i);
                assert(i ? previous == (source + 1) % 4 : source == first);
                for (unsigned j = first; j < first + depth; ++j)
                    ++pairs[source][j];
                previous = source;
            }
        }
        for (auto const& left : pairs)
            for (auto count : left) assert(count == 1);
    }
    auto const under = windowed(budget - 1, room);
    assert(under && under.host_budget() < budget && under.host_budget() == layout::Shape(under).host(under.device_slots));
    assert(!windowed(host, room - 1).windowed());
    assert(windowed(host - 1, room) == slim);
    assert(windowed(budget, room).indexed_runs);
    assert(!windowed(host, room).windowed());
    // Hold only earlier runs. The final run can merge directly into
    // a tile even when all four runs would exceed the entire grant.
    auto const few = windowed(budget, 3328ULL << 20);
    assert(few.halves() && few.pass_count() == 2 && !few.rebuilds());
    assert(few.host_budget() <= budget && layout::Shape(few).saved_bytes() == 2 * pos2gpu::replay::quarter_bytes);
    auto const two_pass = windowed(budget, 3072ULL << 20);
    assert(two_pass.halves() && two_pass.indexed_runs && two_pass.pass_count() == 2);
    auto const split_pair = windowed(budget, 2688ULL << 20);
    assert(split_pair.halves() && split_pair.width == 8 && split_pair.pass_count() == 4);
    assert(layout::Shape(split_pair).saved_bytes() == pos2gpu::replay::quarter_bytes);
    for (auto [vram, ranges] : {std::pair{2304u, 2u}, {1920u, direct_cuda ? 3u : 4u}}) {
        auto const bytes = uint64_t(vram) << 20;
        auto const part = windowed(budget, bytes);
        assert(part.method == layout::Method::quarters && part.ranges() == ranges && part.rebuilds());
        assert(part.pass_count() == 4 * ranges && part.runs_per_range() == 4);
        assert(part.host_budget() <= budget && layout::peak(2, part) + margin <= bytes);
        assert(layout::Shape(part).saved_bytes() * pos2gpu::replay::bands ==
               3 * pos2gpu::replay::quarter_bytes * part.width);
        assert(part.pipeline().ends_with("-ranges" + std::to_string(ranges)));
        assert(!layout::prefer(28, 2, {}, budget, bytes, margin, 1, no));
        assert(!part.released_before_output);
    }
    assert(!layout::prefer(28, 2, {}, budget, budget, margin, 0, minimal, false, true));
    assert(!layout::prefer(28, 2, StreamingTier::Plain, budget, budget, margin, 0, no, false, true));
    assert(!layout::prefer(28, 2, {}, budget, budget, margin, 2, no, false, true));
    auto const tiny = layout::prefer(28, 2, StreamingTier::Tiny, budget, budget, margin, 1, no, true, true);
    assert(tiny.windowed() && tiny.stage_host && tiny.host_budget() <= budget);
    assert(tiny.host_budget() == window::table_bytes(tiny) + tiny.width * window::saved_band +
           layout::table_overhead + layout::staged_reserve);
    assert(!layout::prefer(28, 2, {}, 0, room, margin, 0, no));
    assert(!layout::prefer(28, 2, {}, host, room, margin, 2, no));
    assert(!layout::prefer(22, 2, {}, host, room, margin, 0, no));

    for (auto [ram, vram] : {std::pair{2720 * (budget / 1024), budget}, std::pair{7 * budget / 2, budget / 2}}) {
        auto const middle = windowed(ram, vram);
        assert(middle && !middle.ordered() && middle.sliced() == (vram == budget / 2));
        assert(middle.indexed_runs && middle.halves() == (vram == budget / 2));
        assert(middle.pass_count() == (middle.halves() ? 2 : 4));
        assert(middle.host_budget() == layout::Shape(middle).host(middle.device_slots) && middle.host_budget() <= ram);
        assert(layout::peak(2, middle) + margin <= vram);
        assert(middle.device_slots % layout::xs_slots == 0);
        assert(middle.device_slots < layout::table_slots / 4);
    }
    // At the cache boundary a whole slot can trade RAM for VRAM.
    // Never use the last partial slot or the caller's safety reserve.
    auto const staged = [&](uint64_t free) {
        return layout::prefer(28, 2, {}, host, free, margin, 0, no, true);
    };
    auto const direct = windowed(host, room);
    assert(!direct.stage_host && direct.halves() && direct.indexed_runs);
    auto const split = staged(room);
    assert(split.halves() && split.stage_host && split.indexed_runs);
    assert(layout::peak(2, split) + margin <= room);
    auto const next = layout::peak(2, split) + layout::slot_bytes + layout::cache_margin;
    auto const before = staged(next - 1);
    auto const extra = staged(next);
    assert(before.device_slots == split.device_slots && extra.device_slots == before.device_slots + 1);
    assert(layout::peak(2, extra) + layout::cache_margin == next);
    assert(extra.host_budget() + layout::peak(2, extra) == before.host_budget() + layout::peak(2, before));
    auto const packed = staged(UINT64_MAX);
    assert(packed.packed() && packed.stage_host && packed.device_slots + layout::readback_slots == layout::full_slots);
    // A full table can run wholly on the host or straddle GPU and RAM.
    // Neither its X bands nor its output window may straddle allocations.
    auto const split_full = windowed(4 * budget, budget);
    assert(split_full.packed() && split_full.ordered() && !split_full.windowed());
    assert(split_full.device_slots && split_full.device_slots % layout::xs_slots == 0);
    assert(split_full.host_budget() <= 4 * budget && layout::peak(2, split_full) + margin <= budget);
    auto const workspace = layout::peak(2, {0, false, layout::Method::packed}) + margin;
    auto const direct_host = layout::Shape({0, false, layout::Method::packed}).host(0);
    auto const staged_host = layout::Shape({0, true, layout::Method::packed}).host(0);
    assert(staged_host == direct_host + pos2gpu::resident::run_window_bytes + layout::staged_reserve);
    auto const host_only = windowed(direct_host, workspace);
    assert(host_only && host_only.packed() && !host_only.device_slots);
    auto const smallest = layout::peak(2, {0, false, layout::Method::packed, 0, layout::Packing::halves}) + margin;
    auto const narrow = windowed(direct_host, smallest);
    assert(narrow && narrow.sliced() && narrow.packed() && !narrow.device_slots);
    assert(layout::peak(2, narrow) + margin == smallest && smallest <= (uint64_t{512} << 20));
    // The next smaller sort can trade the freed space for entire X bands.
    assert(windowed(direct_host, smallest - 1).packing == layout::Packing::fourths);
    auto const fallback = windowed(direct_host - 1, smallest);
    assert(fallback.packing == layout::Packing::halves && fallback.indexed_runs && !fallback.device_slots);
    auto const reduced_host = windowed(fallback.host_budget() - 1, smallest);
    assert(reduced_host.packing == layout::Packing::fourths && reduced_host.device_slots > 0);
    assert(!layout::prefer(28, 2, {}, 4 * budget, budget, margin, 0, minimal));
    assert(!layout::prefer(28, 2, StreamingTier::Compact, 4 * budget, budget, margin, 0, no));
    assert(!layout::prefer(28, 2, {}, 4 * budget, budget, margin, 2, no));

    // A split right band must see every left bin exactly once per
    // producer, including equal keys on either side of the split.
    using layout::Packing;
    auto const floor = layout::peak(2, {0, false, layout::Method::packed, 0, Packing::sixteenths}) + margin;
    auto const least = windowed(8 * budget, floor);
    assert(least.packing == Packing::sixteenths && least.host_budget() <= 8 * budget);
    assert(least.packed() && least.device_slots == 0);
    assert(floor <= (284ULL << 20) && !windowed(8 * budget, floor - 1));
    assert(windowed(8 * budget, 384ULL << 20).packing == Packing::fourths);
    // Just below the exact directory threshold, keep a whole sort and
    // shrink only its index. Split the sort only when that no longer fits.
    pos2gpu::replay::Plan whole{0, false, layout::Method::packed};
    auto const exact_limit = layout::peak(2, whole) + margin;
    whole.prefix_only = true;
    auto const prefix_limit = layout::peak(2, whole) + margin;
    auto const exact = windowed(8 * budget, exact_limit);
    auto const prefix = windowed(8 * budget, prefix_limit);
    auto const divided = windowed(8 * budget, prefix_limit - 1);
    assert(!exact.sliced() && !exact.prefix_only && layout::peak(2, exact) + margin == exact_limit);
    assert(layout::sort_reuse(exact) && !layout::sort_reuse(prefix) && !layout::sort_reuse(divided));
    assert(exact_limit <= (544ULL << 20));
    for (auto strength : {2, 9}) {
        auto const remaining = layout::replay_index_bytes(strength, exact) - layout::sort_reuse(exact);
        assert(remaining >= 2 * pos2gpu::match_index_budget);
        assert(layout::peak(strength, exact) == layout::arena + layout::Shape(exact).counts_size + sizeof(uint64_t) + remaining);
    }
    assert(!prefix.sliced() && prefix.prefix_only && layout::peak(2, prefix) + margin == prefix_limit);
    assert(windowed(8 * budget, exact_limit - 1) == prefix);
    assert(divided.sliced() && divided.prefix_only && layout::peak(2, divided) + margin < prefix_limit);
    assert(prefix.pipeline() != exact.pipeline() && prefix.pipeline() != divided.pipeline());
    assert(layout::input_bytes_per_row(prefix) < layout::input_bytes_per_row(divided));
    for (auto packing : layout::packings) {
        if (packing == Packing::whole) continue;
        pos2gpu::replay::Plan wide{0, false, layout::Method::packed, 0, packing};
        wide.wide_probes = true;
        auto const threshold = layout::peak(2, wide) + margin;
        auto const fit = windowed(8 * budget, threshold);
        auto const less = windowed(8 * budget, threshold - 1);
        assert(fit.packing == packing && fit.wide_probes && layout::peak(2, fit) + margin == threshold);
        assert(less.packing == packing && !less.wide_probes && layout::peak(2, less) + margin < threshold);
        assert(less.pipeline() != fit.pipeline());
        for (int strength = 2; strength <= 9; ++strength) {
            auto const buckets = 4u << strength;
            auto const bits = pos2gpu::match_index_bits(buckets, 28, pos2gpu::match_index_budget);
            assert(pos2gpu::match_index_bytes(buckets, bits) <= layout::replay_index_bytes(strength, fit));
            assert(pos2gpu::match_index_bytes(buckets, bits) <= layout::replay_index_bytes(strength, prefix));
        }
    }
    // At the first optional cache band, keep the wider probe when
    // both inputs are already affordable in RAM, even with a large
    // driver reserve. More VRAM must not double the left scans.
    pos2gpu::replay::Plan narrow_probe{0, false, layout::Method::packed, 0, Packing::fourths};
    auto const cache_shape = layout::Shape(narrow_probe);
    auto const cache_at = layout::peak(2, narrow_probe) + layout::cache_margin +
                          cache_shape.x_slots * cache_shape.slot_size;
    auto const choose = [&](uint64_t vram) {
        return layout::prefer(28, 2, {}, 8 * budget, vram, layout::cache_margin, 0, no);
    };
    auto const before_cache = choose(cache_at - 1);
    auto const after_cache = choose(cache_at);
    assert(before_cache.wide_probes && after_cache.wide_probes);
    assert(layout::input_bytes_per_row(after_cache) <= layout::input_bytes_per_row(before_cache));
    assert(layout::peak(2, after_cache) + layout::cache_margin <= cache_at);
    auto const indexed_full = windowed(least.host_budget() - 1, floor);
    assert(indexed_full.packed() && indexed_full.indexed_runs && indexed_full.device_slots == 0);
    auto const pair = windowed(indexed_full.host_budget() - 1, floor);
    assert(pair.halves() && !pair.indexed_runs);
    auto const paired = windowed(pair.host_budget() - 1, floor);
    assert(paired.halves() && paired.indexed_runs && paired.device_slots == 0);
    auto const raw_quarter = windowed(paired.host_budget() - 1, floor);
    assert(raw_quarter.method == layout::Method::quarters && !raw_quarter.indexed_runs);
    auto const quarter = windowed(raw_quarter.host_budget() - 1, floor);
    assert(quarter.method == layout::Method::quarters && !quarter.device_slots);
    // Below the VRAM needed for even one cached source, the smallest
    // sort still works if we save fewer bands per run. Normal jobs
    // must not pick up these expensive rebuilds by accident.
    assert(!layout::prefer(28, 2, {}, quarter.host_budget() - 1, floor, margin, 0, no));
    for (auto width : {8u, 6u, 4u, 3u, 2u, 1u}) {
        auto const bands = pos2gpu::replay::bands;
        auto const ranges = (bands + width - 1) / width;
        auto const ram = quarter.host_budget() - layout::Shape(quarter).saved_bytes() * (bands - width) / bands;
        auto const reduced = windowed(ram, floor);
        assert(reduced.method == layout::Method::quarters && reduced.packing == quarter.packing);
        assert(reduced.width == width);
        assert(reduced.ranges() == ranges && reduced.host_budget() == ram);
        assert(reduced.pass_count() == 4 * ranges && !reduced.released_before_output);
        assert(layout::peak(2, reduced) + margin == floor);
        assert(reduced.rebuild_notice().find(std::to_string(4 * ranges) + " passes") != std::string::npos);
        auto const below = windowed(ram - 1, floor);
        if (width == 1) assert(!below);
        else assert(below && below.ranges() > ranges);
    }
    // At this boundary a single pass would repeatedly scan each
    // input in many narrow pieces. Two wide passes read less.
    auto const wider = windowed(7 * budget / 2, 640ULL << 20);
    assert(wider.halves() && wider.packing == Packing::whole);
    assert(wider.pass_description() == "2 passes" && paired.pass_description() == "2 passes");
    assert(least.pass_description() == "1 pass" && quarter.pass_description() == "4 passes");
    assert(layout::input_bytes_per_row(wider) < layout::input_bytes_per_row(least));
    auto const compact = windowed(4 * budget, 512ULL << 20);
    assert(compact.packed() && compact.indexed_runs && compact.pass_count() == 1);

    auto check_probe = [](Packing packing, bool wide, unsigned stage) {
        layout::ProbeLayout plan(stage, packing, wide);
        layout::Shape shape(packing, wide);
        assert(shape.runs % plan.pieces == 0);
        assert(plan.runs() * shape.rows == (stage == 1 ? 2 : 1) * plan.stride);
        // The first sort needs two complete 64-bit buffers even
        // when the subsequent probes need fewer working columns.
        if (stage == 1) assert(2 * sizeof(uint64_t) * plan.runs() * shape.rows <= shape.work_size);
        else {
            assert(plan.runs() <= layout::ExpandColumns::max_runs);
            assert(plan.stride / (4 * shape.rows) <= layout::ExpandColumns::max_runs);
            assert(plan.runs() % layout::ColumnSpan::parts == 0);
        }
        auto const columns = plan.widened ? 7u : packing == Packing::whole ? 8u : 11u;
        assert(columns * plan.stride * sizeof(uint32_t) <= shape.work_size);
        if (plan.widened) {
            assert(stage > 1 && packing >= Packing::halves && plan.stride == 2 * shape.page_rows);
            assert(2 * shape.page_rows * 7 <= 2 * plan.stride * sizeof(uint32_t));
        }
        assert(shape.slot_size % sizeof(uint64_t) == 0);
        assert(shape.runs * shape.rows * sizeof(uint32_t) <= shape.x_slots * shape.slot_size);
        auto const sliced = packing != Packing::whole;
        for (auto method : {layout::Method::packed, layout::Method::halves, layout::Method::quarters}) {
            layout::Shape const storage(packing, wide, method);
            pos2gpu::replay::Plan const p{0, false, method};
            assert(storage.fragment_runs * p.pass_count() == shape.runs);
            auto const chunk = storage.fragment_runs / unsigned(packing);
            assert(2 * sizeof(uint64_t) * chunk * storage.rows <= storage.work_size);
            assert(storage.fragment_runs * shape.rows * sizeof(uint64_t) <= storage.range_slots * storage.slot_size);
            auto const ranges = storage.range_slots * (sliced ? 2 : 1);
            for (unsigned n = 0; n + ranges <= storage.total_slots; ++n) {
                auto const keep = storage.readback_end(n);
                assert(keep >= 16 * storage.x_slots && keep <= storage.total_slots);
                assert(keep >= n + ranges && keep >= 16 * storage.fragment_runs + ranges);
                // A second member may start with all the compiled
                // kernels still resident while its tables are full.
                auto const saved = storage.saved_bytes();
                assert((storage.total_slots - n) * storage.slot_size + saved + layout::table_overhead <= storage.host(n));
                assert(storage.delivery(n) <= storage.host(n));
            }
        }
        unsigned visits[4][layout::Shape::max_runs][4]{};
        unsigned pages[layout::Shape::max_runs / 4]{};
        for (unsigned step = 0; step < plan.steps(); ++step) {
            auto const bin = step / plan.pieces;
            for (unsigned i = 0; i < plan.slices(); ++i) {
                auto const page = plan.page_index(bin, step, i);
                assert(page < shape.runs / 4 && ++pages[page] == 1);
                for (unsigned r = plan.start(step); r < plan.start(step) + plan.runs(); ++r)
                    for (unsigned j = 0; j < plan.left_bins(); ++j)
                        ++visits[bin][r][i * plan.left_bins() + j];
            }
        }
        for (auto const& band : visits)
            for (unsigned i = 0; i < shape.runs; ++i)
                for (auto total : band[i]) assert(total == 1);
    };
    for (auto packing : layout::packings) {
        check_replay_columns(packing);
        check_indexed_slots(packing, false);
        if (packing != Packing::whole) check_indexed_slots(packing, true);
        for (unsigned stage : {1u, 2u, 3u}) {
            check_probe(packing, false, stage);
            if (packing != Packing::whole) check_probe(packing, true, stage);
        }
    }

    // At peak all T1 rows and the first section of T2 coexist. One
    // more allocation must fail. The next probe frees 32 slots for 28.
    layout::SlotMap slots{layout::Shape(layout::Packing::whole, false, layout::Method::quarters)};
    slots.start_pass();
    layout::Runs rows{};
    slots.retire(rows, 0, 1, 0, layout::producers / 2);
    assert(slots.take() == 16 * layout::xs_slots);
    slots.retire(rows, 0, 1, layout::producers / 2, layout::producers / 2);
    assert(slots.take() == 0);
    slots.start_pass();
    for (unsigned bin = 0; bin < 16; ++bin) slots.retire(rows, bin, 1);
    for (auto& bin : rows.at)
        for (unsigned i = 0; i < layout::producers; ++i) bin[i].first = slots.take();
    for (unsigned i = layout::table_slots; i < layout::slots; ++i) slots.take();
    try { slots.take(); assert(false); }
    catch (std::logic_error const&) {}
    slots.retire(rows, 0, 2, 0, 32);
    for (unsigned i = 0; i < 28; ++i) slots.take();
    assert(std::count(slots.used.begin(), slots.used.end(), false) == 4);
    slots.start_pass();
    slots.retire(rows, 0, 1);
    assert(slots.take() == 0);
    slots.shape = layout::Shape{};
    slots.start_pass();
    for (unsigned bin = 0; bin < 16; ++bin) slots.retire(rows, bin, 1);
    for (auto& bin : rows.at)
        for (unsigned i = 0; i < layout::producers; ++i) { bin[i].first = slots.take(); bin[i].second = slots.take(); }
    for (unsigned i = 0; i < layout::table_slots / 4; ++i) slots.take();
    try { slots.take(); assert(false); }
    catch (std::logic_error const&) {}
    slots.retire(rows, 3, 3);
    assert(std::count(slots.used.begin(), slots.used.end(), false) == 2 * layout::producers);
}

void check_resident_match()
{
    check_fragment_merge();
    check_vram_samples();
    check_saved_band();
    check_window_space();
    check_gpu_replay();
    check_group_replay();
    using namespace pos2gpu;
    using namespace pos2gpu::resident;
    static_assert(staging_bytes(StreamingTier::Plain) == 0);
    constexpr Workspace packed{256, arena_bytes};
    static_assert(!Workspace{}.can_lend_output(StreamingTier::Minimal));
    static_assert(!packed.can_lend_output(StreamingTier::Plain));
    static_assert(packed.can_lend_output(StreamingTier::Compact));
    static_assert(packed.can_lend_output(StreamingTier::Minimal));
    static_assert(packed.can_lend_output(StreamingTier::Tiny));
    static_assert(staging_bytes(StreamingTier::Compact) == sizeof(uint64_t) * size_t{capacity});
    static_assert(aux_words * sizeof(uint32_t) == capacity * sizeof(uint16_t));
    static_assert(staging_bytes(StreamingTier::Minimal) == 12 * size_t{capacity});
    static_assert(staging_bytes(StreamingTier::Tiny) == 20 * size_t{capacity});

    // Both loop orders must visit each pair exactly once. T2 reclaims
    // the first half's key storage only on the second visit to a band.
    for (bool reuse_right : {false, true}) {
        bool seen[8][4]{};
        BandVisit last{8, 4};
        for (unsigned i = 0; i < producers; ++i) {
            auto const v = visit(i, reuse_right);
            assert(v.half / 2 == i / 8 && v.part < 4 && !seen[v.half][v.part]);
            if (!reuse_right && v.half % 2) assert(seen[v.half - 1][v.part]);
            if (i % 8) assert(v.half == last.half || v.part == last.part);
            seen[v.half][v.part] = true;
            last = v;
        }
    }

    // A full window joins both consecutive visits. It must release the
    // same pages before advancing to the next section.
    for (unsigned i = 0; i < producers; i += 2) {
        auto const both = visit(i, true, true);
        auto const a = visit(i, true), b = visit(i + 1, true);
        assert(a.part == both.part && b.part == both.part);
        assert(both.half == std::min(a.half, b.half) && both.half + 1 == std::max(a.half, b.half));
        // A thirteen-column T2 visit borrows both output pages for
        // the right input. Folded X leaves section zero at visit 24.
        auto const bin = 4 * cycle[a.half / 2 + 1] + a.part;
        assert(bin == 4 * cycle[b.half / 2 + 1] + b.part);
        assert((bin < 4) == (i >= 24));
        assert((2 * bin + std::min(a.half % 2, b.half % 2)) * page == bin * band);
        assert((2 * bin + std::max(a.half % 2, b.half % 2) + 1) * page == (bin + 1) * band);
    }

    // The first two steps never write the last half of A. After two
    // steps, moving bins 0 and 3 leaves one half of each X table free.
    for (bool reuse : {false, true}) {
        bool used[40]{};
        for (unsigned pass = 0; pass < producers; ++pass) {
            auto const dst = fragment_page(pass, reuse);
            assert(dst.offset < (dst.in_x ? 8u : 32u));
            assert(!dst.in_x || !reuse);
            auto const slot = dst.offset + (dst.in_x ? 32 : 0);
            assert(!used[slot]);
            used[slot] = true;
            if (pass < 16) assert(slot < 16);
            if (pass >= 16 && pass < 24 && reuse) assert(slot >= 16 && slot % 8 >= 4);
            if (pass >= 24) assert(slot >= 16 && slot % 8 < 4);
        }
    }
    // A direct T3 scatter can only write a retired right section.
    // The preceding compacted bands can never overlap its unread rows.
    for (uint32_t first : {16u, 24u}) {
        bool seen[producers][16]{};
        for (uint32_t order = first; order < producers; ++order) {
            auto const [half, part] = visit(order, true);
            auto const pass = half * 4 + part;
            for (uint32_t bin = 0; bin < 16; ++bin) {
                auto const start = device_fragment_start(pass, bin);
                assert(start == device_fragment_start(pass, 0) + bin * band);
                assert(start >= bin * band && start + rows_per_run <= (bin + 1) * band);
                auto const row = start / page, run = start % page / rows_per_run;
                assert(!seen[row][run]);
                seen[row][run] = true;
                if (first == 24) assert(run / 4 != 2);
                for (auto i = order / 8; i < 4; ++i)
                    assert(run / 4 != cycle[i] && run / 4 != cycle[i + 1]);
            }
        }
    }
    for (uint32_t pass = 0; pass < producers; ++pass) {
        bool parked[8]{};
        for (uint32_t bin : {0u, 1u, 2u, 3u, 12u, 13u, 14u, 15u}) {
            auto const start = last_x_start(pass, bin);
            assert(start / (2 * page) == pass);
            assert(start / (2 * rows_per_run) % 16 / 4 == 2);
            auto const run = start / rows_per_run % 8;
            assert(!parked[run]);
            parked[run] = true;
        }
    }

    // Shared output may only borrow the table reserved at admission.
    SharedWriter{}.wait();
    uint64_t row = 0;
    std::function<std::span<uint64_t>()> provider;
    auto reject_slot = [&](uint64_t* table) {
        try {
            SharedWriter{&provider, table}.wait();
            assert(false && "accepted an invalid shared writer slot");
        } catch (std::logic_error const&) {}
    };
    reject_slot(&row);
    provider = [&] { return std::span(&row, 1); };
    reject_slot(nullptr);
    reject_slot(&row);

    // Direct band output must leave the still-live input alone.
    assert(!BandWriter{}.begin(1, &row));
    uint64_t output = 0;
    provider = {};
    BandWriter direct{&provider};
    try {
        direct.begin(1, &row);
        assert(false && "accepted an empty writer provider");
    } catch (std::logic_error const&) {}
    provider = [&] { return std::span(&row, 1); };
    try {
        direct.begin(1, &row);
        assert(false && "accepted a metadata alias for direct output");
    } catch (std::logic_error const&) {}
    provider = [&] { return std::span(&output, 1); };
    try {
        direct.begin(2, &row);
        assert(false && "accepted a short direct writer slot");
    } catch (std::runtime_error const&) {}
    size_t claims = 0;
    provider = [&] { ++claims; return std::span(&output, 1); };
    assert(direct.begin(1, &row) == &output);
    assert(direct.slot.data() == &output && claims == 1);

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
    auto by_bin = [&](unsigned i, unsigned b) { return dest(i).slice(b * stride); };
    HostDispatch host;
    rebalance(host, sizes, stride, reserve.data(), by_bin);
    assert(sizes[0][bin] == 2 && sizes[1][bin] == 1);
    for (unsigned i = 0; i < 3; ++i) {
        auto const out = dest(i / stride);
        auto const pos = bin * stride + i % stride;
        assert(out.key(bin, pos) == keys[i]);
        assert(out.metadata(pos) == meta[i]);
        assert(out.xs[pos] == xs[i]);
    }
    // Empty runs before and between the populated slices must select
    // the last equal offset. The right gather must retain both equal keys.
    RunIndex run_index{{{}, dest(0), {}, dest(1)}, {}, {}};
    std::fill_n(run_index.left + 8, 8, 2u);
    run_index.right[3][2] = run_index.right[3][3] = 2;
    uint64_t gathered[3]{};
    uint32_t values_x[3]{}, packed_keys[3]{};
    host.apply(3, Left{gathered, values_x, &run_index, bin - 3, stride});
    assert(std::equal(gathered, gathered + 3, meta) && std::equal(values_x, values_x + 3, xs));
    Right load_right{run_index.runs, bin, stride, run_index.right[3], packed_keys, values_x};
    host.apply(3, load_right);
    host.apply(3, GatherRight{load_right, gathered, values_x, nullptr});
    assert(std::equal(packed_keys, packed_keys + 3, keys));
    assert(std::equal(gathered, gathered + 3, meta) && std::equal(values_x, values_x + 3, xs));
    uint64_t pairs[3]{}, paired_meta[3]{};
    host.apply(3, PackRight{load_right, pairs, paired_meta});
    for (unsigned i = 0; i < 3; ++i) {
        assert(pairs[i] == ((uint64_t(keys[i]) << 32) | xs[i]));
        assert(paired_meta[i] == meta[i]);
    }
    for (auto excess : {1u, extra_per_run + 1}) {
        sizes[0][bin] = stride + excess;
        sizes[1][bin] = stride;
        try {
            rebalance(host, sizes, stride, reserve.data(), by_bin);
            assert(false && "accepted an incomplete match band");
        } catch (Overflow const&) {}
    }

    // Each T2/T3 pass must cover the entire left half. If a slice
    // survives a turn, the next right permutation needs its own room.
    for (auto arena : band_arenas) {
        for (uint32_t stage : {1u, 2u}) {
            auto const [runs, words, keep] = left_slice(arena, stage);
            assert(runs && (2 * producers) % runs == 0);
            if (arena >= arena_bytes) {
                assert(runs == 2 * producers && !words && !keep);
                continue;
            }
            assert(words >= band && words >= (stage + 1) * runs * rows_per_run);
            assert((5 * band + words) * sizeof(uint32_t) <= arena);
            if (keep) assert(((5 + stage) * band + words) * sizeof(uint32_t) <= arena);
        }
    }

    // Empty runs do not contribute padding or shift the next nonempty
    // run's source. The prefix includes both bands of the left slice.
    Bins::Counts band_rows{};
    band_rows[0][0] = 2;
    band_rows[1][8] = 2;
    band_rows[0][9] = 1;
    band_rows[producers - 1][15] = 7;
    uint32_t device_starts[band_offsets]{};
    Bins bins{device_starts};
    bins.publish(host, band_rows);
    assert(device_starts[band_offsets - 1] == 12);
    auto const read = bins.read(8);
    uint32_t dst;
    assert(!read.locate(0, dst));
    assert(read.locate(rows_per_run + 1, dst) && dst == 1);
    assert(!read.locate(rows_per_run + 2, dst));
    assert(read.locate(band, dst) && dst == 2);
    assert(bins.size(8, 2 * producers) == 3);

    // The unsorted side of T1 keeps just X. The lower word in
    // each input belongs to the right-side lookup key.
    uint64_t input[] = {0x1234567800000011, 0x1234567900000012};
    uint32_t values[2]{};
    LoadXs load{bins.read(0), {nullptr, input, nullptr, nullptr}, values};
    load(0);
    load(1);
    assert(values[0] == 0x12345678 && values[1] == 0x12345679);

    // The right load also supplies the next left section. Append
    // only live X values at the existing offset, without padding.
    uint64_t right_rows[2]{};
    uint32_t retained[4] = {42, 0, 0, 43};
    LoadWords both{load.map, load.data, 0, right_rows, retained + 1};
    host.apply(3, both);
    assert(retained[0] == 42 && retained[3] == 43);
    for (int i = 0; i < 2; ++i) {
        assert(right_rows[i] == input[i]);
        assert(retained[i + 1] == values[i]);
    }

    // Split a band after run 15. Keep the source row in the second
    // half, but compact its first nonempty run to destination zero.
    band_rows[producers / 2 + 1][8] = 2;
    bins.publish(host, band_rows);
    auto const split = bins.read(8);
    assert(bins.size(8, producers / 2, producers / 2) == 2);
    assert(!split.locate(page, dst, producers / 2));
    assert(split.locate(page + rows_per_run, dst, producers / 2) && dst == 0);
    assert(split.locate(page + rows_per_run + 1, dst, producers / 2) && dst == 1);
    assert(!split.locate(page + rows_per_run + 2, dst, producers / 2));

    uint32_t right[] = {0, 0, 7, 8, 8, 16};
    uint64_t bounds[5]{};
    host.apply(3, Offsets{right, bounds, 6, 3, 1, 32});
    assert(bounds[1] == 35 && bounds[2] == 37 && bounds[3] == 38);

    // The right and left ranges meet at section 2. At strength 2 the
    // endpoints are all that is needed, even without a key column.
    uint64_t offsets[65]{};
    set_offsets(host, offsets, 2, 7, 9, 6, 4, nullptr);
    assert(offsets[7] == 0 && offsets[8] == 6 && offsets[12] == 15);
    set_offsets(host, offsets, 2, 7, 9, 6, 16, right);
    assert(offsets[28] == 0 && offsets[29] == 6 && offsets[32] == 6 && offsets[48] == 15);
    set_offsets(host, offsets, 3, 0, 5, 6, 16, right);
    assert(offsets[0] == 0 && offsets[1] == 3 && offsets[2] == 5 && offsets[3] == 6);
    assert(offsets[4] == 6 && offsets[48] == 6 && offsets[64] == 11);

    // Each right bin occupies two complete pages. The final reader
    // releases exactly the pages that will hold the two T2 producers.
    bool meta_run[producers * 16]{}, x_run[producers * 16]{};
    for (unsigned b = 0; b < 16; ++b) {
        auto start = 2 * b * page;
        for (unsigned i = 0; i < producers; ++i) {
            assert(first_low_start(i, b) == start);
            start += rows_per_run;

            auto const a = first_meta_start(i, b);
            auto const x = x_start(i, b);
            assert(a < capacity && a % rows_per_run == 0 && !meta_run[a / rows_per_run]);
            assert(x < capacity && x % rows_per_run == 0 && !x_run[x / rows_per_run]);
            meta_run[a / rows_per_run] = x_run[x / rows_per_run] = true;
            // Only T1 section 2 can be overwritten after two steps.
            assert((a >= 3 * capacity / 4) == (b / 4 == 2));
            assert((x >= aux_words) == (i < 8 || i >= 24));
            // The first four pages of each half column are free when
            // the final T3 step starts. Sections 0 and 3 are still live.
            assert((x % aux_words < aux_words / 2) == (b >= 4 && b < 12));
        }
        assert(start == (2 * b + 2) * page);
    }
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
        auto const index = reduced.workspace.index;
        struct Pool {
            size_t cap, storage_bytes, sort_scratch_bytes;
        } pool{capacity, 0, radix};
        size_resident_pool(pool, strength);
        auto const scratch = pool.sort_scratch_bytes - scatter_bytes(4);
        assert(scratch == index_bytes(strength, radix) && scratch % alignof(RunIndex) == 0);
        assert(scratch >= (size_t(4u << strength) + 1) * sizeof(uint64_t) + target_bytes);
        assert(index % 256 == 0 && index >= resident_index_prefix(strength) + radix);
        assert(index >= resident_index_prefix(strength) + target_bytes);
        assert(reduced.peak < wide);
        assert(!plan(28, tier, strength, wide, wide + margin, margin, radix, true).workspace);
        assert(!plan(26, tier, strength, wide, 0, margin, radix, true).workspace);
        assert(!plan(28, tier, strength, wide, 0, margin, radix, false).workspace);
        assert(vram_fits(reduced.peak + margin, reduced.peak, margin));
        assert(!vram_fits(reduced.peak + margin - 1, reduced.peak, margin));

        size_t allocated = 0;
        auto const before = staging_bytes(tier, reduced.workspace);
        auto peak = [&] { return before + 1; };
        auto const exact = reduced.workspace.for_host_budget(tier, peak(), peak);
        auto const shared = reduced.workspace.for_host_budget(tier, peak() - 1, peak);
        assert(!exact.reuse_xbits && shared.reuse_xbits == !whole_table(tier));
        assert(device_bytes(tier, shared) == reduced.peak);
        assert(staging_bytes(tier, shared) + (whole_table(tier) ? 0 : aux_words * sizeof(uint32_t)) == before);
        assert(!Workspace{}.for_host_budget(tier, 0, peak).reuse_xbits);

        Buffers buffers(tier, strength, reduced.workspace, nullptr,
            [&](auto*&, size_t bytes, char const*) { allocated += bytes; });
        assert(reduced.peak == allocated);
        assert(buffers.work_size == work_bytes(tier));
        {
            auto const staged = plan(28, tier, strength, wide, wide + margin - 1, margin, radix,
                                     true, Preference::Regular, UINT64_MAX, true);
            auto const extra = whole_table(tier) ? 0 : run_window_bytes;
            assert(staged.peak == reduced.peak + extra);
            assert(staging_bytes(tier, staged.workspace) == before + extra);
            size_t reserved = 0;
            Buffers(tier, strength, staged.workspace, nullptr,
                [&](auto*&, size_t bytes, char const*) { reserved += bytes; });
            assert(staged.peak == reserved);
        }
        auto small = reduced;
        for (auto arena : {turn_arena_bytes, narrow_arena_bytes, slice_arena_bytes, minimum_arena_bytes}) {
            auto const next = plan(28, tier, strength, wide, small.peak + margin - 1, margin, radix, true);
            if (whole_table(tier)) {
                assert(next.peak == reduced.peak);
                break;
            }
            assert(next.peak < small.peak);
            assert(plan(28, tier, strength, wide, next.peak + margin, margin, radix, true).peak == next.peak);
            assert(!vram_fits(next.peak + margin - 1, next.peak, margin));
            allocated = 0;
            Buffers narrow(tier, strength, next.workspace, nullptr,
                [&](auto*&, size_t bytes, char const*) { allocated += bytes; });
            assert(next.peak == allocated && narrow.work_size == arena);
            assert(narrow.index_size >= index);
            if (arena == minimum_arena_bytes) assert(narrow.index_size >= band * sizeof(uint32_t));
            small = next;
        }
        if (whole_table(tier)) continue;

        // Reject stale layouts before allocating or touching GPU data.
        auto invalid = [&](Workspace w) {
            try {
                Buffers bad(tier, strength, w, nullptr,
                    [](auto*&, size_t, char const*) { assert(false && "allocated an invalid window"); });
                assert(false && "accepted an invalid window");
            } catch (std::logic_error const&) {}
        };
        auto damaged = small.workspace;
        damaged.arena -= sizeof(uint32_t);
        invalid(damaged);
        damaged = small.workspace;
        damaged.index = band * sizeof(uint32_t) - 1;
        invalid(damaged);
        damaged = small.workspace;
        damaged.device_words = key_band_words - 1;
        invalid(damaged);
        damaged.device_words = aux_words + key_band_words;
        invalid(damaged);
        damaged.device_words = aux_words;
        damaged.device_meta_pages = 1;
        invalid(damaged);
        damaged.reuse_xbits = true;
        damaged.device_meta_pages = max_device_meta_pages + 1;
        invalid(damaged);

        // A wide window fits without device keys. To save the
        // last host column, choose a smaller window with device keys.
        auto const one = aux_words * sizeof(uint32_t);
        auto const room = small.peak + one + margin;
        auto const cost = [&](Workspace w) { return staging_bytes(tier, w); };
        auto const limited = [&](uint64_t available, uint64_t host) {
            return host_streaming_plan(tier, host, [&](Preference preference, uint64_t saving = UINT64_MAX) {
                return plan(28, tier, strength, wide, available, margin, radix, true, preference, saving);
            }, cost);
        };
        auto const staged = limited(room, before - one);
        auto const narrower = limited(room, before - 2 * one);
        assert(staged.workspace.reuse_xbits && !staged.workspace.device_keys());
        assert(narrower.workspace.arena < staged.workspace.arena && narrower.workspace.device_keys());
        assert(narrower.peak + margin == room && cost(narrower.workspace) == before - 2 * one);
        // One byte less VRAM keeps one more complete key band on the
        // host. No T1 run or T2 scatter page crosses an allocation.
        constexpr auto bytes = key_band_words * sizeof(uint32_t);
        // Even with ample host RAM, use the space below the next
        // sorting window. Reserve a whole band or leave it on the host.
        auto const extra = small.peak + margin + bytes;
        auto const idle = limited(extra, UINT64_MAX);
        auto const short_by_one = limited(extra - 1, UINT64_MAX);
        assert(short_by_one.peak == small.peak && idle.peak + margin == extra);
        assert(idle.workspace.arena == small.workspace.arena && idle.workspace.host_xbits());
        assert(idle.workspace.device_key_words() == key_band_words && cost(idle.workspace) == before - bytes);
        auto const tighter = limited(extra, before - bytes - 1);
        assert(tighter.peak == idle.peak && tighter.workspace.reuse_xbits);
        assert(cost(tighter.workspace) == before - bytes - one);
        auto const partial = limited(room, before - one - 1);
        assert(partial.workspace.arena > narrower.workspace.arena);
        assert(cost(partial.workspace) < before - one && cost(partial.workspace) > before - 2 * one);
        assert(partial.peak + margin <= room);
        for (size_t i = 0; i < 16; ++i) {
            auto const available = small.peak + margin + i * bytes;
            auto const split = limited(available + bytes - 1, before - 2 * one);
            auto const& w = split.workspace;
            assert(w.reuse_xbits && !w.device_keys());
            assert(w.device_key_words() == i * key_band_words && w.host_key_words() == (16 - i) * key_band_words);
            assert(cost(w) == before - one - i * bytes && split.peak + margin == available);
            allocated = 0;
            Buffers parts(tier, strength, w, nullptr,
                [&](auto*&, size_t size, char const*) { allocated += size; });
            assert(allocated == split.peak && parts.device_key_count == i * band);
            for (uint32_t pass = 0; pass < producers; ++pass) {
                auto const boundary = parts.device_key_count;
                assert(pass * page >= boundary || (pass + 1) * page <= boundary);
                for (uint32_t bin = 0; bin < 16; ++bin)
                    assert((first_low_start(pass, bin) < boundary) == (bin < i));
            }
        }
        std::vector<uint64_t> thresholds;
        streaming_profiles(28, room, margin, false, [&](uint64_t available) {
            return limited(available, before - 2 * one);
        }, [&](auto const& layout) {
            assert(thresholds.empty() || thresholds.back() > layout.peak + margin);
            thresholds.push_back(layout.peak + margin);
        });
        assert(thresholds.size() == 17 && thresholds.front() == room && thresholds.back() == small.peak + margin);

        if (tier != StreamingTier::Minimal) {
            // Every X-bit run and every scatter must stay within one
            // allocation, even when A is split partway through either X
            // slice. Check each exact grant and the byte below it.
            for (unsigned pages = 1; pages <= max_device_meta_pages; ++pages) {
                auto const available = room + pages * page_bytes;
                auto const budget = before - 2 * one - pages * page_bytes;
                auto const placed = limited(available, budget);
                auto const& w = placed.workspace;
                assert(w.device_keys() && w.reuse_xbits && w.device_meta_pages == pages);
                assert(cost(w) == budget && placed.peak + margin == available);
                assert(limited(available - 1, budget).workspace.device_meta_pages == pages - 1);
                assert(limited(available, budget + page_bytes - 1).workspace.device_meta_pages == pages);
                allocated = 0;
                Buffers parts(tier, strength, w, nullptr,
                    [&](auto*&, size_t size, char const*) { allocated += size; });
                assert(parts.device_rows == pages * page && allocated == placed.peak);
                for (uint32_t pass = 0; pass < producers; ++pass)
                    for (uint32_t bin = 0; bin < 16; ++bin) {
                        auto const start = first_meta_start(pass, bin);
                        assert(start + rows_per_run <= parts.device_rows || start >= parts.device_rows);
                        auto const x = x_start(pass, bin);
                        assert(x % 2 == 0);
                        auto const row = capacity / 2 + x / 2;
                        assert(row + rows_per_run / 2 <= parts.device_rows || row >= parts.device_rows);
                        auto const dst = fragment_page(pass, true);
                        assert(!dst.in_x && dst.offset < producers);
                    }
            }
        }

        // Every auxiliary column on the device replaces an equal amount
        // of pinned memory. Admission must exactly pay for both layouts.
        for (unsigned arrays = 0; arrays <= 2; ++arrays) {
            auto const limit = small.peak + arrays * aux_words * sizeof(uint32_t) + margin;
            auto const lean = plan(28, tier, strength, wide, limit, margin, radix, true, Preference::MinimumHost);
            auto const fast = plan(28, tier, strength, wide, limit, margin, radix, true, Preference::Packed);
            assert(lean.workspace.device_keys() == (arrays > 0));
            assert(!lean.workspace.host_xbits() && lean.peak + margin <= limit);
            assert(fast.workspace.host_xbits() == !fast.workspace.device_xbits());
            auto const reuse = fast.workspace.for_host_budget(tier, 0, peak);
            assert(reuse.reuse_xbits == !fast.workspace.device_xbits());
            assert(!reuse.host_xbits() && device_bytes(tier, reuse) == fast.peak);
            assert(fast.workspace.arena >= lean.workspace.arena && fast.peak + margin <= limit);
            assert(staging_bytes(tier, lean.workspace) + lean.workspace.metadata_bytes() +
                   (arrays ? 2 : 1) * aux_words * sizeof(uint32_t) == staging_bytes(tier));
            assert(staging_bytes(tier, fast.workspace) + fast.workspace.auxiliary_bytes() == staging_bytes(tier));
            allocated = 0;
            Buffers lean_buffers(tier, strength, lean.workspace, nullptr,
                [&](auto*&, size_t bytes, char const*) { allocated += bytes; });
            assert(allocated == lean.peak);
        }
    }
}

} // namespace
