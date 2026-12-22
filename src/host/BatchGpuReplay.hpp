// Run a memory-bounded GPU through the synchronous batch writer. Its
// passes share one set of scratch buffers and need no drain ring.
#pragma once

#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/GpuPipeline.hpp"
#include "host/GpuReplay.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/ReplayLayout.hpp"
#include "host/VramBudget.hpp"

#include <cstdio>

namespace pos2gpu::replay {

inline size_t plot(std::string const& filename, BatchEntry const& entry, BatchOptions const& opts,
                   Plan plan, unsigned lanes, PlotStageTimes* stages)
{
    GpuPipelineConfig cfg;
    cfg.plot_id = entry.plot_id;
    cfg.k = entry.k;
    cfg.strength = entry.strength;
    cfg.testnet = entry.testnet;
    cfg.host_threads = lanes;
    cfg.profile = plot_runtime_options().phase_timing;
    auto writer = plan.ordered() ? write_windowed_plot_file : write_replayed_plot_file;
    return writer(filename, entry, [&](Receive const& receive) {
        if (!plan.windowed() || !opts.verbose || opts.quiet)
            return generate(cfg, plan, receive, check_plot_cancelled);
        generate(cfg, plan, [&](unsigned pass, unsigned band, auto rows, uint64_t total) {
            receive(pass, band, rows, total);
            if ((band + 1) % plan.width == 0)
                std::fprintf(stderr, "[batch] k28 Tiny replay: compressed %u of %u output ranges\n", band + 1, bands);
        }, check_plot_cancelled);
    }, lanes, check_plot_cancelled, opts.on_plot_visible, stages);
}

template<class Watchdog, class Run>
BatchResult run(Watchdog& vram, Run&& produce, Plan plan, int strength, std::string const& label, BatchOptions const& opts)
{
    auto const verbose = opts.verbose;
    auto const bytes = resident::replay::peak(strength, plan);
    auto const declared = vram_peak_with_margin(bytes, vram_safety_margin());
    auto const count = plan.packed() ? 1u : plan.windowed() ? bands / plan.width : passes;
    if (verbose) std::fprintf(stderr, "%s k28 Tiny %s: %u %s, %llu MiB host RAM, %llu MiB VRAM including buffer, no spill\n",
        label.c_str(), plan.packed() ? "packed" : "replay", count, count == 1 ? "pass" : "passes",
        (unsigned long long)((plan.host_budget() + 1048575) >> 20), (unsigned long long)((declared + 1048575) >> 20));
    if (plan.windowed() && !opts.quiet)
        std::fprintf(stderr, "%s Low-memory plotting rebuilds match tables for each output range. "
            "Allow extra time or increase the RAM or VRAM allowance to reduce repeated work.\n", label.c_str());
    auto result = produce(plan);
    vram.stop();
    if (vram.available() && !result.plots_failed && !cancel_requested()) {
        auto const peak = vram.peak();
        auto const status = check_sampled_vram_peak(peak, declared, plot_runtime_options().check_vram);
        if (verbose || status != VramPeakResult::WithinBudget)
            std::fprintf(stderr, "%s vram: %sTiny replay peak %llu MiB, allowance %llu MiB\n", label.c_str(),
                status == VramPeakResult::WithinBudget ? "" : "adapter-wide reading above budget: ",
                (unsigned long long)(peak >> 20), (unsigned long long)(declared >> 20));
        if (status == VramPeakResult::Failure)
            throw InsufficientVramError(label + " Tiny replay exceeded its VRAM allowance. Retry on an idle GPU.");
    }
    return result;
}

} // namespace pos2gpu::replay
