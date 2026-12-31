// sycl_tier_parity — every streaming tier must produce the SAME plot.
//
// WHY THIS EXISTS
// ---------------
// The tiers (plain / compact / minimal / tiny / pinned) are different routes to
// one answer: they trade VRAM for host RAM and PCIe traffic, but the fragment
// stream they emit is defined to be byte-identical. Nothing in the suite
// checked that. Every other parity test validates a KERNEL or a PRIMITIVE in
// isolation, so a tier-specific defect in the surrounding host orchestration
// — the slicing, the parking, the per-pass tile staging — had no oracle at
// all, and each tier stayed happily self-consistent while being wrong.
//
// That is not hypothetical. Tiny's T1 sub-section match staged its tile as
// two USM copies and waited only the second; when the un-waited half lost the
// race, one of the 16 T1 passes matched exactly zero, and the plot came out
// 78% of the right size and completely wrong. T1/T2/T3 counts stayed
// internally consistent, the file was structurally valid, no kernel was at
// fault, and the entire parity suite passed. Comparing tiny against plain
// would have flagged it instantly.
//
// Scope, stated honestly: this catches DETERMINISTIC tier divergence. The
// defect above was a race, so this test would only have caught it on the runs
// where it fired (~8%). The always-on zero-yield guard in the T1 match is what
// catches that one reliably; this is the complementary net for the whole
// class of tier-specific regressions that are deterministic — an incorrectly sliced
// range, an off-by-one park, a tile boundary that drops entries.
//
// Runs at a small k by default so it is cheap enough to sit in the routine
// suite. k is the first argument; the tiny sub-section path (4 sections x
// num_match_keys passes) engages at every k this supports, so a small k
// exercises the same code shape as k=28.
//
//   sycl_tier_parity [k] [strength] [--cpu]

#include "gpu/SyclAllocation.hpp"
#include "gpu/SyclBackend.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/GpuPipeline.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/PoolSizing.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <utility>
#include <vector>

namespace {

struct TierSpec {
    char const* name;
    bool        plain_mode;
    bool        tiny_mode;
    int         t2_tile_count;
    int         gather_tile_count;
    pos2gpu::StreamingPinnedScratch::SpillPlan spill;
    bool        pinned = false;
    bool        caller_t3 = false;
};

// Mirrors BatchPlotter's tier configuration. Keep in
// step with it — if the two drift, this test silently stops covering a tier
// that ships.
//
// The trailing spilled variants are the host-RAM disk-offload path. They are
// not tiers the picker can choose; they are the same tier with its cold tables
// redirected to a TempFile, which is exactly the kind of change that stays
// invisible until a plot is farmed. Byte parity against plain is the whole
// contract, so it belongs here rather than in an ad-hoc run: a spill that
// drops or reorders entries produces a valid-looking plot, same as the T1
// race did.
//
// Every tier that CAN spill gets a spilled variant. Compact and minimal route
// the same three tables but at different tile counts (2/1 vs 8/4), and tiling
// is the axis the T1 lost-tile race lived on — a spill reader that gets a tile
// boundary wrong is invisible at one tile count and wrong at the other.
constexpr pos2gpu::StreamingPinnedScratch::SpillPlan tiled_spill{
    .h_t3 = true, .h_t2_xbits = true, .h_frags = true};
constexpr pos2gpu::StreamingPinnedScratch::SpillPlan tiny_spill{
    .h_t1_meta = true, .h_t3 = true, .h_t2_xbits = true, .h_t2_meta = true};
constexpr TierSpec kTiers[] = {
    {"plain",       true,  false, 2, 1, {}},
    {"compact",     false, false, 2, 1, {}},
    {"minimal",     false, false, 8, 4, {}},
    {"tiny",        false, true,  8, 4, {}},
    {"pinned",      false, true,  8, 4, {}, true},
    {"tiny+caller", false, true,  8, 4, {}, false, true},
    {"compact+dsk", false, false, 2, 1, tiled_spill},
    {"minimal+dsk", false, false, 8, 4, tiled_spill},
    {"tiny+disk",   false, true,  8, 4, tiny_spill},
    {"pinned+disk", false, true,  8, 4, tiny_spill, true},
    // T2 partition must keep each key's metadata and xbits paired even
    // when just one column comes from a spill window.
    {"tiny+meta",   false, true,  8, 4, {.h_t2_meta = true}},
    {"tiny+xbits",  false, true,  8, 4, {.h_t2_xbits = true}},
};

void derive_plot_id(std::array<uint8_t, 32>& out, uint8_t seed)
{
    for (int i = 0; i < 32; ++i) {
        out[i] = static_cast<uint8_t>(seed * 17u + i * 19u);
    }
}

bool lazy_pool_allocations()
{
    using namespace pos2gpu;
    GpuBufferPool pool(18, 2, false);
    size_t free = 0, total = 0;
    if (device_memory_probe(kCpuDeviceId, free, total)) {
        auto const reserve = std::exchange(plot_runtime_options().reserve_ram, UINT64_MAX);
        bool refused = false;
        try { pool.ensure_pinned(0, true); }
        catch (InsufficientHostMemoryError const&) { refused = true; }
        plot_runtime_options().reserve_ram = reserve;
        if (!refused) return false;
    }
    auto const device = sycl_backend::current_device_id();
    std::barrier start(2);
    auto acquire = [&] {
        sycl_backend::set_current_device_id(device);
        start.arrive_and_wait();
        return std::pair{pool.ensure_pinned(0), pool.ensure_pair_a()};
    };
    auto other = std::async(std::launch::async, acquire);
    auto const slots = acquire();
    if (slots != other.get() || !slots.first || !slots.second) return false;
    pool.release_pinned(0);
    pool.release_pair_a();
    return pool.ensure_pinned(0, true) && pool.ensure_pair_a();
}

bool pooled_writer_slots(size_t window_bytes)
{
    using namespace pos2gpu;
    GpuPipelineConfig cfg;
    cfg.k = 18;
    GpuBufferPool pool(cfg.k, cfg.strength, false);
    std::array<std::vector<uint64_t>, 2> expected, slots;
    std::array<GpuWriterWindow::Transfer, 2> copies;
    GpuWriterWindow writer(window_bytes);
    for (int i = 0; i < 2; ++i) {
        derive_plot_id(cfg.plot_id, i + 1);
        auto const result = run_gpu_pipeline(cfg, pool, 0);
        auto const rows = result.fragments();
        expected[i].assign(rows.begin(), rows.end());
    }
    if (expected[0].empty() || expected[0] == expected[1]) return false;
    // A grouped producer can lend its completed output to a separate
    // worker while the next member reuses both pool columns.
    auto& queue = sycl_backend::queue();
    auto release = [&](uint64_t* ptr) { sycl::free(ptr, queue); };
    std::unique_ptr<uint64_t, decltype(release)> owned(nullptr, release);
    if (!window_bytes) {
        derive_plot_id(cfg.plot_id, 1);
        owned.reset(sycl_backend::malloc_device<uint64_t>(expected[0].size(), queue));
        if (!owned) return false;
        std::span<uint64_t> output(owned.get(), expected[0].size());
        GpuDeviceFragmentOutput destination{&output, [](void* ptr, uint64_t) {
            return *static_cast<std::span<uint64_t>*>(ptr);
        }};
        auto const result = run_gpu_pipeline(cfg, pool, destination);
        if (!result.fragments().empty() || result.t3_count != output.size()) return false;
    }
    if (window_bytes && sycl_backend::queue().get_device().get_info<sycl::info::device::host_unified_memory>()) {
        // Both transient producers retire their shared sort allocations
        // before the caller reads the result. Keep the first result live
        // through the second allocation to catch a borrowed pointer.
        auto const pooled = run_gpu_pipeline(cfg);
        derive_plot_id(cfg.plot_id, 1);
        auto const streamed = run_gpu_pipeline_streaming(cfg);
        if (pooled.external_fragments_ptr || streamed.external_fragments_ptr ||
            pooled.t3_fragments_storage != expected[1] || streamed.t3_fragments_storage != expected[0]) return false;
    }

    // Defer both reads until the second generation has reused the device
    // columns. The synchronous fallback also has to preserve each slot.
    for (int i = 0; i < 2; ++i) {
        derive_plot_id(cfg.plot_id, i + 1);
        cfg.reuse_match_columns = i == 0;
        auto const result = writer.generate_pooled(cfg, pool, [i] { return i; }, slots, copies[i]);
        if ((pool.d_pair_a != nullptr) != cfg.reuse_match_columns) return false;
        if (!copies[i].valid() && !std::ranges::equal(result.fragments(), expected[i])) return false;
    }
    for (int i = 0; i < 2; ++i)
        if (copies[i].valid() && !std::ranges::equal(copies[i].get(), expected[i])) return false;
    if (owned) {
        std::vector<uint64_t> saved(expected[0].size());
        queue.memcpy(saved.data(), owned.get(), saved.size() * sizeof(uint64_t)).wait_and_throw();
        if (saved != expected[0]) return false;
    }
    return true;
}

bool refuses_failed_pinned_output()
{
    pos2gpu::GpuPipelineConfig cfg;
    cfg.k = 18;
    pos2gpu::GpuBufferPool pool(cfg.k, cfg.strength, false);
    derive_plot_id(cfg.plot_id, 1);
    if (pos2gpu::run_gpu_pipeline(cfg, pool, 0).fragments().empty()) return false;
    derive_plot_id(cfg.plot_id, 2);
    try {
        pos2gpu::run_gpu_pipeline(cfg, pool, 0, [] {
            // Inject into AdaptiveCpp's real async error list just as the next
            // D2H acquires the previous member's slot. wait_and_throw delivers
            // this to the production handler, which records it and returns.
            hipsycl::rt::register_error(hipsycl::rt::make_error(__acpp_here(),
                hipsycl::rt::error_info("injected final output copy failure")));
        });
    } catch (std::runtime_error const& e) {
        return std::string_view(e.what()).find("injected final output copy failure") != std::string_view::npos;
    }
    return false;
}

struct Run {
    std::vector<uint64_t> fragments;
    uint64_t t1 = 0, t2 = 0, t3 = 0;
    bool     ok = false;
};

Run run_tier(TierSpec const& spec, int k, int strength, uint8_t seed,
             uint64_t reference_count)
{
    Run r;
    pos2gpu::GpuPipelineConfig cfg;
    derive_plot_id(cfg.plot_id, seed);
    cfg.k        = k;
    cfg.strength = strength;

    auto& q = pos2gpu::sycl_backend::queue();
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    uint64_t const cap =
        pos2gpu::max_pairs_per_section(k, num_section_bits) *
        (1ULL << num_section_bits);

    // Unprovided scratch uses the one-shot path's per-plot allocations.
    // The first run finds the count. Each remaining tier must also work
    // when the caller supplies exactly as much space as the result needs.
    uint64_t const capacity = reference_count ? reference_count : cap;
    uint64_t* pinned_dst = static_cast<uint64_t*>(
        sycl::malloc_host(capacity * sizeof(uint64_t), q));
    if (!pinned_dst) {
        std::printf("FAIL  tier=%-8s could not allocate %llu-entry pinned dst\n",
                    spec.name, (unsigned long long)capacity);
        return r;
    }

    pos2gpu::StreamingPinnedScratch scratch{};
    scratch.plain_mode        = spec.plain_mode;
    scratch.tiny_mode         = spec.tiny_mode;
    scratch.pinned_mode       = spec.pinned;
    scratch.t2_tile_count     = spec.t2_tile_count;
    scratch.gather_tile_count = spec.gather_tile_count;
    scratch.spill = spec.spill;
    uint64_t* caller_t3 = nullptr;
    try {
        if (spec.caller_t3) {
            // Shared USM exercises the staged copy and remains a registered
            // input for backends that upload the T3 sort tiles with a kernel.
            auto const kind = q.get_device().has(sycl::aspect::usm_shared_allocations)
                ? sycl::usm::alloc::shared : sycl::usm::alloc::host;
            caller_t3 = sycl::malloc<uint64_t>(cap + 2, q, kind);
            if (!caller_t3) throw std::runtime_error("could not allocate caller T3 scratch");
            std::fill_n(caller_t3, cap + 2, UINT64_MAX);
            scratch.h_t3 = caller_t3 + 1;
        }
        auto res  = pos2gpu::run_gpu_pipeline_streaming(cfg, pinned_dst, capacity, scratch);
        auto span = res.fragments();
        // Copy out before freeing pinned_dst — the result BORROWS it.
        r.fragments.assign(span.begin(), span.end());
        r.t1 = res.t1_count;
        r.t2 = res.t2_count;
        r.t3 = res.t3_count;
        r.ok = !caller_t3 || (caller_t3[0] == UINT64_MAX && caller_t3[cap + 1] == UINT64_MAX);
        if (!r.ok) std::printf("FAIL  tier=%-8s caller T3 boundary overwritten\n", spec.name);
    } catch (std::exception const& e) {
        std::printf("FAIL  tier=%-8s threw: %s\n", spec.name, e.what());
    }
    if (caller_t3) sycl::free(caller_t3, q);
    sycl::free(pinned_dst, q);
    return r;
}

}  // namespace

int main(int argc, char** argv)
{
    bool const cpu = argc > 1 && std::strcmp(argv[argc - 1], "--cpu") == 0;
    if (cpu) --argc;
    if (argc > 3) {
        std::fprintf(stderr, "usage: sycl_tier_parity [k] [strength] [--cpu]\n");
        return 2;
    }
    int const k        = (argc > 1) ? std::atoi(argv[1]) : 22;
    int const strength = (argc > 2) ? std::atoi(argv[2]) : 2;
    uint8_t const seed = 7;

    if (cpu) {
        using namespace pos2gpu;
        sycl_backend::set_current_device_id(kCpuDeviceId);
        plot_runtime_options().host_guard = true;
        plot_runtime_options().phase_timing = true;
        auto const device = sycl_backend::queue().get_device();
        std::printf("SYCL host parity with guards and timing on %s\n",
                    device.get_info<sycl::info::device::name>().c_str());
    }
    std::printf("=== tier parity: k=%d strength=%d ===\n", k, strength);

    Run reference;
    char const* ref_name = nullptr;
    int failures = 0;

    for (auto const& spec : kTiers) {
        Run r = run_tier(spec, k, strength, seed, reference.t3);
        if (!r.ok) { ++failures; continue; }

        if (!ref_name) {
            reference = std::move(r);
            ref_name  = spec.name;
            std::printf("REF   tier=%-8s T1=%llu T2=%llu T3=%llu  frags=%zu\n",
                        spec.name,
                        (unsigned long long)reference.t1,
                        (unsigned long long)reference.t2,
                        (unsigned long long)reference.t3,
                        reference.fragments.size());
            continue;
        }

        // Counts first: they localise a divergence to a phase, which a raw
        // fragment mismatch does not. A short T1 with consistent downstream
        // counts is the signature of a whole unit of work going missing.
        bool const counts_ok = (r.t1 == reference.t1) &&
                               (r.t2 == reference.t2) &&
                               (r.t3 == reference.t3);
        bool const size_ok   = r.fragments.size() == reference.fragments.size();
        bool const bytes_ok  = size_ok &&
            std::memcmp(r.fragments.data(), reference.fragments.data(),
                        r.fragments.size() * sizeof(uint64_t)) == 0;

        bool const ok = counts_ok && bytes_ok;
        if (!ok) ++failures;
        std::printf("%s  tier=%-8s T1=%llu T2=%llu T3=%llu  frags=%zu"
                    "  [counts=%d bytes=%d]\n",
                    ok ? "PASS" : "FAIL", spec.name,
                    (unsigned long long)r.t1, (unsigned long long)r.t2,
                    (unsigned long long)r.t3, r.fragments.size(),
                    counts_ok, bytes_ok);

        if (!counts_ok) {
            // Report the ratio: an exact rational (15/16, and its square and
            // fourth power downstream) means whole passes vanished rather
            // than data being scrambled, and names the granularity.
            std::printf("      vs %s: T1 %llu/%llu = %.6f, T2 %.6f, T3 %.6f\n",
                        ref_name,
                        (unsigned long long)r.t1, (unsigned long long)reference.t1,
                        reference.t1 ? double(r.t1) / double(reference.t1) : 0.0,
                        reference.t2 ? double(r.t2) / double(reference.t2) : 0.0,
                        reference.t3 ? double(r.t3) / double(reference.t3) : 0.0);
        }
    }

    if (!ref_name) {
        std::printf("\nFAIL: no tier completed — nothing to compare\n");
        return 1;
    }
    if (!lazy_pool_allocations()) {
        std::printf("FAIL: shared pool allocation, reserve or reuse\n");
        ++failures;
    }
    if (!pooled_writer_slots(0) || !pooled_writer_slots(256u << 10)) {
        std::printf("FAIL: pooled writer changed fragments while the next plot ran\n");
        ++failures;
    }
    if (!refuses_failed_pinned_output()) {
        std::printf("FAIL: a reused pooled slot survived a reported GPU output error\n");
        ++failures;
    }
    std::printf(failures ? "\n%d FAILURE(S)\n" : "\nall tiers agree\n", failures);
    return failures ? 1 : 0;
}
