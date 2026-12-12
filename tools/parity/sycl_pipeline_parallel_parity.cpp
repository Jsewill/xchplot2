// sycl_pipeline_parallel_parity — exercises run_pipeline_parallel_split
// (Phase 2.1c orchestrator) and confirms the resulting fragments match
// a single-call run on the same GPU.
//
// On a single-GPU dev box this runs both halves on device 0, which
// validates the orchestrator's thread + boundary-buffer plumbing
// independent of cross-GPU peer access. Real two-device validation
// runs on the VPS via `--devices 0,1`.

#include "gpu/SyclBackend.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/BatchPlotter.hpp"
#include "host/CpuPlotMemory.hpp"
#include "host/GpuPipeline.hpp"
#include "host/HostPinnedPool.hpp"
#include "host/HostRamPolicy.hpp"
#include "host/MultiGpuPipelineParallel.hpp"
#include "host/PoolSizing.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <vector>

namespace {

void derive_plot_id(std::array<uint8_t, 32>& out, std::uint8_t seed)
{
    for (int i = 0; i < 32; ++i) {
        out[i] = static_cast<uint8_t>(seed * 17u + i * 19u);
    }
}

std::vector<std::uint64_t> run_full(int k, std::uint8_t seed,
                                  std::array<std::uint64_t, 3>* counts = nullptr)
{
    pos2gpu::GpuPipelineConfig cfg;
    cfg.k        = k;
    cfg.strength = 2;
    derive_plot_id(cfg.plot_id, seed);

    auto& q = pos2gpu::sycl_backend::queue();
    int const num_section_bits = (k < 28) ? 2 : (k - 26);
    std::uint64_t const cap =
        pos2gpu::max_pairs_per_section(k, num_section_bits) *
        (1ULL << num_section_bits);

    std::uint64_t* pinned_dst = static_cast<std::uint64_t*>(
        sycl::malloc_host(cap * sizeof(std::uint64_t), q));
    if (!pinned_dst) std::exit(2);

    pos2gpu::StreamingPinnedScratch scratch{};
    scratch.tiny_mode         = true;
    scratch.t2_tile_count     = 8;
    scratch.gather_tile_count = 4;
    auto r = pos2gpu::run_gpu_pipeline_streaming(cfg, pinned_dst, cap, scratch);
    if (counts) *counts = {r.t1_count, r.t2_count, r.t3_count};
    auto frags = r.fragments();
    std::vector<std::uint64_t> out(frags.begin(), frags.end());
    sycl::free(pinned_dst, q);
    return out;
}

std::vector<std::uint64_t> run_orchestrator(
    int k, std::uint8_t seed, int dev_first, int dev_second,
    pos2gpu::PipelineStageTier tier_first  = pos2gpu::PipelineStageTier::Tiny,
    pos2gpu::PipelineStageTier tier_second = pos2gpu::PipelineStageTier::Tiny)
{
    pos2gpu::GpuPipelineConfig cfg;
    cfg.k        = k;
    cfg.strength = 2;
    derive_plot_id(cfg.plot_id, seed);

    auto r = pos2gpu::run_pipeline_parallel_split(
        cfg,
        std::vector<int>{dev_first, dev_second},
        std::vector<pos2gpu::PipelineStageTier>{tier_first, tier_second});
    auto frags = r.fragments();
    return std::vector<std::uint64_t>(frags.begin(), frags.end());
}

char const* tier_name(pos2gpu::PipelineStageTier t)
{
    return t == pos2gpu::PipelineStageTier::Tiny ? "tiny" : "min";
}

bool run_one_tiers(int k, std::uint8_t seed, int dev_first, int dev_second,
                   pos2gpu::PipelineStageTier tier_first,
                   pos2gpu::PipelineStageTier tier_second)
{
    auto ref = run_full(k, seed);
    auto pp  = run_orchestrator(k, seed, dev_first, dev_second, tier_first, tier_second);

    std::sort(ref.begin(), ref.end());
    std::sort(pp.begin(),  pp.end());

    bool const size_ok  = (ref.size() == pp.size());
    bool const bytes_ok = size_ok && std::memcmp(
        ref.data(), pp.data(),
        sizeof(std::uint64_t) * ref.size()) == 0;
    bool const ok = size_ok && bytes_ok;

    std::printf(
        "%s pipeline-parallel k=%d seed=%u dev=[%d,%d] tiers=[%s+%s] [count=%llu vs %llu size=%d bytes=%d]\n",
        ok ? "PASS" : "FAIL", k, static_cast<unsigned>(seed),
        dev_first, dev_second,
        tier_name(tier_first), tier_name(tier_second),
        static_cast<unsigned long long>(ref.size()),
        static_cast<unsigned long long>(pp.size()),
        size_ok ? 1 : 0, bytes_ok ? 1 : 0);
    return ok;
}

bool run_one(int k, std::uint8_t seed, int dev_first, int dev_second)
{
    auto ref = run_full(k, seed);
    auto pp  = run_orchestrator(k, seed, dev_first, dev_second);

    std::sort(ref.begin(), ref.end());
    std::sort(pp.begin(),  pp.end());

    bool const size_ok  = (ref.size() == pp.size());
    bool const bytes_ok = size_ok && std::memcmp(
        ref.data(), pp.data(),
        sizeof(std::uint64_t) * ref.size()) == 0;
    bool const ok = size_ok && bytes_ok;

    std::printf(
        "%s pipeline-parallel k=%d seed=%u dev=[%d,%d] [count=%llu vs %llu size=%d bytes=%d]\n",
        ok ? "PASS" : "FAIL", k, static_cast<unsigned>(seed),
        dev_first, dev_second,
        static_cast<unsigned long long>(ref.size()),
        static_cast<unsigned long long>(pp.size()),
        size_ok ? 1 : 0, bytes_ok ? 1 : 0);
    return ok;
}

} // namespace

// Run a multi-plot batch through the pipelined orchestrator and
// verify each output matches the single-call reference. Validates
// depth-N buffer-slot recycling and the inter-stage handoff.
bool run_batch(int k, int dev_first, int dev_second,
               std::size_t plot_count = 4, int depth = 2)
{
    std::vector<pos2gpu::GpuPipelineConfig> cfgs(plot_count);
    std::vector<std::vector<std::uint64_t>> refs(plot_count);
    for (std::size_t i = 0; i < cfgs.size(); ++i) {
        cfgs[i].k = k;
        cfgs[i].strength = 2;
        derive_plot_id(cfgs[i].plot_id, static_cast<std::uint8_t>(7 + i));
        refs[i] = run_full(k, static_cast<std::uint8_t>(7 + i));
        std::sort(refs[i].begin(), refs[i].end());
    }

    auto const t0 = std::chrono::steady_clock::now();
    auto batch = pos2gpu::run_pipeline_parallel_batch(
        cfgs, std::vector<int>{dev_first, dev_second}, depth);
    auto const t1 = std::chrono::steady_clock::now();
    double const wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    bool all_ok = true;
    for (std::size_t i = 0; i < cfgs.size(); ++i) {
        auto frags = batch[i].fragments();
        std::vector<std::uint64_t> got(frags.begin(), frags.end());
        std::sort(got.begin(), got.end());
        bool const ok = (got.size() == refs[i].size()) &&
            std::memcmp(got.data(), refs[i].data(),
                        sizeof(std::uint64_t) * got.size()) == 0;
        std::printf(
            "%s pipeline-batch k=%d entry=%zu dev=[%d,%d] [count=%llu vs %llu]\n",
            ok ? "PASS" : "FAIL", k, i, dev_first, dev_second,
            static_cast<unsigned long long>(refs[i].size()),
            static_cast<unsigned long long>(got.size()));
        if (!ok) all_ok = false;
    }
    std::printf("[wall] pipeline-batch-2stage k=%d N=%zu plots depth=%d wall=%.1fms (%.1fms/plot)\n",
                k, cfgs.size(), depth, wall_ms, wall_ms / cfgs.size());
    return all_ok;
}

// Phase 2.2c: 3-stage orchestrator parity. N=3 splits Xs+T1 / T2 /
// T3+Frag across three devices. Validates byte-identical fragments
// vs the single-GPU full-pipeline reference at k = 18, 20, 22.
bool run_one_3stage(int k, std::uint8_t seed,
                    int dev0, int dev1, int dev2)
{
    auto ref = run_full(k, seed);

    pos2gpu::GpuPipelineConfig cfg;
    cfg.k        = k;
    cfg.strength = 2;
    derive_plot_id(cfg.plot_id, seed);

    auto results = pos2gpu::run_pipeline_parallel_batch(
        std::vector<pos2gpu::GpuPipelineConfig>{cfg},
        std::vector<int>{dev0, dev1, dev2},
        /*depth=*/2);

    auto frags = results[0].fragments();
    std::vector<std::uint64_t> got(frags.begin(), frags.end());
    std::sort(ref.begin(), ref.end());
    std::sort(got.begin(), got.end());

    bool const size_ok  = (ref.size() == got.size());
    bool const bytes_ok = size_ok && std::memcmp(
        ref.data(), got.data(),
        sizeof(std::uint64_t) * ref.size()) == 0;
    bool const ok = size_ok && bytes_ok;

    std::printf(
        "%s pipeline-parallel-3stage k=%d seed=%u dev=[%d,%d,%d] "
        "[count=%llu vs %llu size=%d bytes=%d]\n",
        ok ? "PASS" : "FAIL", k, static_cast<unsigned>(seed),
        dev0, dev1, dev2,
        static_cast<unsigned long long>(ref.size()),
        static_cast<unsigned long long>(got.size()),
        size_ok ? 1 : 0, bytes_ok ? 1 : 0);
    return ok;
}

// Pipelined 3-stage batch — multiple plots in flight at each
// boundary. Validates depth-N slot recycling and outputs wall time.
bool run_batch_3stage(int k, int dev0, int dev1, int dev2,
                      std::size_t plot_count = 4, int depth = 2)
{
    std::vector<pos2gpu::GpuPipelineConfig> cfgs(plot_count);
    std::vector<std::vector<std::uint64_t>> refs(plot_count);
    std::vector<std::array<std::uint64_t, 3>> reference_counts(plot_count);
    for (std::size_t i = 0; i < cfgs.size(); ++i) {
        cfgs[i].k = k;
        cfgs[i].strength = 2;
        derive_plot_id(cfgs[i].plot_id, static_cast<std::uint8_t>(7 + i));
        refs[i] = run_full(k, static_cast<std::uint8_t>(7 + i), &reference_counts[i]);
        std::sort(refs[i].begin(), refs[i].end());
    }

    auto const t0 = std::chrono::steady_clock::now();
    auto batch = pos2gpu::run_pipeline_parallel_batch(
        cfgs, std::vector<int>{dev0, dev1, dev2}, depth);
    auto const t1 = std::chrono::steady_clock::now();
    double const wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    bool all_ok = true;
    for (std::size_t i = 0; i < cfgs.size(); ++i) {
        auto frags = batch[i].fragments();
        std::vector<std::uint64_t> got(frags.begin(), frags.end());
        std::sort(got.begin(), got.end());
        bool const ok = (got.size() == refs[i].size()) &&
            std::memcmp(got.data(), refs[i].data(),
                        sizeof(std::uint64_t) * got.size()) == 0;
        std::printf(
            "%s pipeline-batch-3stage k=%d entry=%zu dev=[%d,%d,%d] [count=%llu vs %llu]\n",
            ok ? "PASS" : "FAIL", k, i, dev0, dev1, dev2,
            static_cast<unsigned long long>(refs[i].size()),
            static_cast<unsigned long long>(got.size()));
        if (!ok) {
            std::printf("  stage counts ref=[%llu,%llu,%llu] batch=[%llu,%llu,%llu]\n",
                static_cast<unsigned long long>(reference_counts[i][0]),
                static_cast<unsigned long long>(reference_counts[i][1]),
                static_cast<unsigned long long>(reference_counts[i][2]),
                static_cast<unsigned long long>(batch[i].t1_count),
                static_cast<unsigned long long>(batch[i].t2_count),
                static_cast<unsigned long long>(batch[i].t3_count));
            all_ok = false;
        }
    }
    std::printf("[wall] pipeline-batch-3stage k=%d N=%zu plots depth=%d wall=%.1fms (%.1fms/plot)\n",
                k, cfgs.size(), depth, wall_ms, wall_ms / cfgs.size());
    return all_ok;
}

// Exercise the same worker filter as batch admission with synthetic device
// readings. The backend sort allowance is part of the stage and worker floors.
static bool check_strategy_picker()
{
    using namespace pos2gpu;
    BatchOptions opts;
    bool ok = resolve_batch_strategy(opts) == BatchStrategy::WorkQueue;
    {
        BatchOptions cpu_only;
        cpu_only.devices_specified = cpu_only.use_all_cpu_nodes = true;
        cpu_only.cpu_workers = 0;
        try { (void)resolve_batch_devices(cpu_only, 18, 2); ok = false; }
        catch (std::invalid_argument const& e) { ok = ok && std::strstr(e.what(), "no local devices selected"); }
    }
    auto const tiny = streaming_base_peak_bytes(28, StreamingTier::Tiny);
    constexpr size_t sort_scratch = 32ULL << 20;
    auto check = [&](std::vector<int> const& ids, std::vector<size_t> const& free,
                     std::vector<int> const& want) {
        std::vector<std::string> dropped;
        auto const got = usable_batch_devices(opts, ids, [&](int id, StreamingTier tier) {
            return std::pair{free.at(size_t(id)), size_t(streaming_base_peak_bytes(28, tier)) + sort_scratch};
        }, &dropped);
        ok = ok && got == want && dropped.size() == ids.size() - want.size();
    };
    check({0}, {24ULL << 30}, {0});
    check({0, 1}, {24ULL << 30, 8ULL << 30}, {0, 1});
    check({0, 1}, {24ULL << 30, 1ULL << 30}, {0});
    check({0, kCpuDeviceId}, {1ULL << 30}, {kCpuDeviceId});
    size_t const floor = tiny + sort_scratch + vram_safety_margin();
    check({0, 1, 2, 3}, {floor, floor - 1, floor, 0}, {0, 2});
    opts.streaming_tier = "plain";
    opts.per_device_tier[1] = "auto";
    check({0, 1}, {floor, floor}, {1});
    opts.pipeline_plot = true;
    ok = ok && resolve_batch_strategy(opts) == BatchStrategy::PipelinePlot;
    opts.strategy = BatchStrategy::ShardPlot;
    ok = ok && resolve_batch_strategy(opts) == BatchStrategy::ShardPlot;
    // Unsupported controls fail before probing either explicit device.
    opts.device_ids = {0, 1};
    auto& tuning = plot_runtime_options();
    auto const saved = tuning;
    auto rejects = [&](char const* option) {
        try { (void)resolve_batch_devices(opts, 28, 2); }
        catch (std::invalid_argument const& e) { return std::strstr(e.what(), option) != nullptr; }
        return false;
    };
    tuning.max_vram = 1ULL << 30;
    ok = rejects("--max-vram") && ok;
    tuning = saved;
    tuning.vram_margin_specified = true;
    ok = rejects("--vram-margin") && ok;
    tuning = saved;
    tuning.check_vram = true;
    ok = rejects("--check-vram on") && ok;
    opts.strategy = BatchStrategy::PipelinePlot;
    ok = rejects("--check-vram on") && ok;
    tuning = saved;
    opts.strategy = BatchStrategy::ShardPlot;
    opts.has_max_host_ram = true;
    ok = rejects("--max-host-ram") && ok;
    std::printf("%s strategy picker and per-worker admission\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Plain fits at a lower host cap than Pinned. With no spill storage, a mixed
// CPU/Pinned grant must cover the complete resident GPU floor.
static bool check_pinned_host_admission(int device, char const* executable)
{
    using namespace pos2gpu;
    constexpr int k = 20, strength = 2;
    auto& tuning = plot_runtime_options();
    auto const saved = tuning;
    tuning.max_vram = 1ULL << 30;
    // A child of the test executable cannot serve as a spill directory.
    tuning.temp_directory = (std::filesystem::path(executable) / "spill").string();
    BatchOptions opts;
    opts.devices_specified = opts.use_all_cpu_nodes = opts.has_max_host_ram = true;
    opts.device_ids = {device};
    opts.cpu_workers = 1;
    opts.per_device_tier[device] = "pinned";

    auto resident_floor = [&](StreamingTier tier, uint64_t host_bytes) {
        return host_bytes_with_drain_slots(host_bytes + GpuWriterWindow::bytes_for(k, tier),
            match_phase_capacity(k, 2), GpuBufferPool::kNumPinnedBuffers, tuning.drain_slots ? tuning.drain_slots : 1);
    };
    auto const plain = resident_floor(StreamingTier::Plain, streaming_plain_host_bytes(k));
    auto const pinned = resident_floor(StreamingTier::Pinned, streaming_tiny_host_bytes(k, strength));
    auto const joint = pinned + cpu::worker_peak(k, 1, strength);
    auto check = [&](uint64_t budget, bool want_gpu, bool want_cpu) {
        opts.max_host_ram = budget;
        auto const devices = resolve_batch_devices(opts, k, strength);
        bool const gpu = std::find(devices.begin(), devices.end(), device) != devices.end();
        bool const cpu = std::any_of(devices.begin(), devices.end(), is_cpu_device);
        if (gpu == want_gpu && cpu == want_cpu) return true;
        std::printf("  budget=%llu Plain=%llu Pinned=%llu joint=%llu bytes expected GPU=%d CPU=%d selected:",
                    static_cast<unsigned long long>(budget), static_cast<unsigned long long>(plain),
                    static_cast<unsigned long long>(pinned), static_cast<unsigned long long>(joint), want_gpu, want_cpu);
        for (auto const& label : worker_labels(devices)) std::printf(" %s", label.c_str());
        std::printf("\n");
        return false;
    };
    bool ok = check(plain, false, true);
    ok = check(joint - 1, true, false) && ok;
    ok = check(joint, true, true) && ok;
    tuning = saved;
    std::printf("%s mixed pinned-tier host admission\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv)
{
    int single_k = -1;
    int dev_first = 0;
    int dev_second = 0;
    int dev_third = 0;
    bool batch_only = false;
    bool three_stage = false;
    int plot_count = 4;
    int depth = 2;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--batch") {
            batch_only = true;
        } else if (arg == "--3stage") {
            three_stage = true;
        } else if (arg == "--picker-only") {
            return check_strategy_picker() ? 0 : 1;
        } else if (arg == "--k" && i + 1 < argc) {
            std::from_chars(argv[i+1], argv[i+1] + std::strlen(argv[i+1]), single_k);
            ++i;
        } else if (arg == "--dev-first" && i + 1 < argc) {
            std::from_chars(argv[i+1], argv[i+1] + std::strlen(argv[i+1]), dev_first);
            ++i;
        } else if (arg == "--dev-second" && i + 1 < argc) {
            std::from_chars(argv[i+1], argv[i+1] + std::strlen(argv[i+1]), dev_second);
            ++i;
        } else if (arg == "--dev-third" && i + 1 < argc) {
            std::from_chars(argv[i+1], argv[i+1] + std::strlen(argv[i+1]), dev_third);
            ++i;
        } else if (arg == "--plots" && i + 1 < argc) {
            std::from_chars(argv[i+1], argv[i+1] + std::strlen(argv[i+1]), plot_count);
            ++i;
        } else if (arg == "--depth" && i + 1 < argc) {
            std::from_chars(argv[i+1], argv[i+1] + std::strlen(argv[i+1]), depth);
            ++i;
        }
    }

    bool all_ok = check_pinned_host_admission(dev_first, argv[0]);
    if (batch_only) {
        if (three_stage) {
            all_ok = run_batch_3stage(single_k >= 0 ? single_k : 22,
                                       dev_first, dev_second, dev_third,
                                       static_cast<std::size_t>(plot_count),
                                       depth) && all_ok;
        } else {
            all_ok = run_batch(single_k >= 0 ? single_k : 22,
                               dev_first, dev_second,
                               static_cast<std::size_t>(plot_count),
                               depth) && all_ok;
        }
    } else if (single_k >= 0) {
        all_ok = run_one(single_k, 7, dev_first, dev_second) && all_ok;
    } else {
        for (int k : {18, 20, 22}) {
            for (std::uint8_t seed : {7u, 31u}) {
                all_ok = run_one(k, seed, dev_first, dev_second) && all_ok;
            }
        }
        // Also validate the pipelined-batch path at k=22.
        all_ok = run_batch(22, dev_first, dev_second) && all_ok;

        // Phase 2-E: validate all 4 (tiny|minimal) × (tiny|minimal)
        // tier combos at the boundary handoff. Default tiny+tiny is
        // already covered above; the other 3 combos exercise the
        // h_t2_meta producer/consumer agreement post Phase 2-D fix.
        using T = pos2gpu::PipelineStageTier;
        for (auto combo : {std::pair{T::Tiny,    T::Minimal},
                           std::pair{T::Minimal, T::Tiny},
                           std::pair{T::Minimal, T::Minimal}}) {
            all_ok = run_one_tiers(20, 7, dev_first, dev_second,
                                   combo.first, combo.second) && all_ok;
        }

        // Phase 2-C: select_pipeline_devices unit tests via injected
        // VRAM lookup. Doesn't touch the GPUs — pure policy logic.
        auto check_select = [&](int a, int b,
                                std::uint64_t va, std::uint64_t vb,
                                int want_first, int want_second,
                                bool want_reordered, char const* label)
        {
            auto vram = [&](int id) -> std::uint64_t {
                if (id == a) return va;
                if (id == b) return vb;
                std::abort();
            };
            auto r = pos2gpu::select_pipeline_devices(std::vector<int>{a, b}, vram);
            bool ok = r.dev_first == want_first
                   && r.dev_second == want_second
                   && r.reordered == want_reordered
                   && r.dev_first_vram_bytes  == (want_first  == a ? va : vb)
                   && r.dev_second_vram_bytes == (want_second == a ? va : vb);
            std::printf("%s select-pipeline-devices %s: in=(%d,%d) "
                        "vram=(%llu,%llu) -> out=(%d,%d) reordered=%d\n",
                        ok ? "PASS" : "FAIL", label, a, b,
                        (unsigned long long)va, (unsigned long long)vb,
                        r.dev_first, r.dev_second, r.reordered ? 1 : 0);
            return ok;
        };
        // Already in big-VRAM-first order: no swap.
        all_ok = check_select(0, 1, 24ULL<<30, 12ULL<<30, 0, 1, false, "uniform-order") && all_ok;
        // Reverse order: swap to put big card on stage 1.
        all_ok = check_select(0, 1, 12ULL<<30, 24ULL<<30, 1, 0, true,  "swap-needed")  && all_ok;
        // Equal VRAM (uniform rig): keep input order.
        all_ok = check_select(2, 3, 16ULL<<30, 16ULL<<30, 2, 3, false, "tie-keeps-order") && all_ok;

        // Phase 2.2e: N=3 VRAM-aware assignment. Heaviness order
        // [stage1, stage0, stage2] — biggest VRAM → stage 1 (T2),
        // next → stage 0 (Xs+T1), smallest → stage 2 (T3+Frag).
        auto check_select3 = [&](std::vector<int> in,
                                 std::vector<std::uint64_t> vrams,
                                 std::vector<int> want_stages,
                                 bool want_reordered, char const* label)
        {
            auto vram = [&](int id) -> std::uint64_t {
                for (std::size_t i = 0; i < in.size(); ++i)
                    if (in[i] == id) return vrams[i];
                std::abort();
            };
            auto r = pos2gpu::select_pipeline_devices(in, vram);
            bool ok = (r.dev_ids == want_stages) && (r.reordered == want_reordered);
            std::printf("%s select-pipeline-devices-3stage %s: in=(%d,%d,%d) "
                        "vram=(%llu,%llu,%llu) -> out=(%d,%d,%d) reordered=%d\n",
                        ok ? "PASS" : "FAIL", label,
                        in[0], in[1], in[2],
                        (unsigned long long)vrams[0], (unsigned long long)vrams[1], (unsigned long long)vrams[2],
                        r.dev_ids[0], r.dev_ids[1], r.dev_ids[2],
                        r.reordered ? 1 : 0);
            return ok;
        };
        // Uniform 3 cards: keep input order (no reorder).
        all_ok = check_select3({0,1,2}, {16ULL<<30, 16ULL<<30, 16ULL<<30},
                               {0,1,2}, false, "uniform-order-3") && all_ok;
        // Heterogeneous: dev0=24GB, dev1=16GB, dev2=8GB. Heaviness
        // [stage1, stage0, stage2] → stage1=dev0 (biggest), stage0=dev1,
        // stage2=dev2. So out should be (dev_for_stage0, dev_for_stage1,
        // dev_for_stage2) = (1, 0, 2). reordered=true.
        all_ok = check_select3({0,1,2}, {24ULL<<30, 16ULL<<30, 8ULL<<30},
                               {1,0,2}, true, "heterogeneous-3") && all_ok;
        // Reverse VRAM order: dev0=8, dev1=16, dev2=24. Stage1 gets dev2,
        // stage0 gets dev1, stage2 gets dev0 → (1, 2, 0). reordered=true.
        all_ok = check_select3({0,1,2}, {8ULL<<30, 16ULL<<30, 24ULL<<30},
                               {1,2,0}, true, "reverse-vram-3") && all_ok;

        all_ok = check_strategy_picker() && all_ok;

        // Phase 2.2c: 3-stage orchestrator. N=3 splits Xs+T1 / T2 /
        // T3+Frag using the new T1-sort boundary alongside the
        // existing T2-sort boundary. Run on the same physical device
        // (dev=[0,0,0]) for the validation matrix; multi-GPU
        // configurations (dev=[0,1,2]) need to be invoked via CLI
        // args on a 3-GPU host.
        for (int k : {18, 20, 22}) {
            for (std::uint8_t seed : {7u, 31u}) {
                all_ok = run_one_3stage(k, seed, dev_first, dev_second, dev_third) && all_ok;
            }
        }
        all_ok = run_batch_3stage(22, dev_first, dev_second, dev_third) && all_ok;
    }
    return all_ok ? 0 : 1;
}
