// Run a memory-bounded GPU through the synchronous batch writer. Its
// four passes share one set of scratch buffers and need no drain ring.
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
    return write_replayed_plot_file(filename, entry, [&](Receive const& receive) {
        generate(cfg, plan, receive, check_plot_cancelled);
    }, lanes, check_plot_cancelled, opts.on_plot_visible, stages);
}

template<class Watchdog, class Run>
BatchResult run(Watchdog& vram, Run&& produce, Plan plan, int strength, std::string const& label, bool verbose)
{
    auto const bytes = resident::replay::peak(strength, plan.device_slots);
    auto const declared = vram_peak_with_margin(bytes, vram_safety_margin());
    if (verbose) std::fprintf(stderr, "%s k28 Tiny replay: %u passes, %llu MiB host RAM, %llu MiB VRAM including buffer, no spill\n",
        label.c_str(), passes, (unsigned long long)(host_bytes >> 20), (unsigned long long)(declared >> 20));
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
