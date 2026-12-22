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
    return write_replayed_plot_file(filename, entry, plan, [&](Receive const& receive) {
        if (!plan.rebuilds() || !opts.verbose || opts.quiet)
            return generate(cfg, plan, receive, check_plot_cancelled);
        generate(cfg, plan, [&](unsigned run, unsigned band, auto rows, uint64_t total) {
            receive(run, band, rows, total);
            if (run + 1 == plan.runs_per_range() && ((band + 1) % plan.width == 0 || band + 1 == bands))
                std::fprintf(stderr, "[batch] k28 Tiny replay: compressed %u of %u output ranges\n",
                             band / plan.width + 1, plan.ranges());
        }, check_plot_cancelled);
    }, lanes, check_plot_cancelled, opts.on_plot_visible, stages);
}

template<class Watchdog, class Run>
BatchResult run(Watchdog& vram, Run&& produce, Plan plan, int strength, std::string const& label, BatchOptions const& opts)
{
    auto const verbose = opts.verbose;
    auto const bytes = resident::replay::peak(strength, plan);
    auto const declared = vram_peak_with_margin(bytes, vram_safety_margin());
    if (verbose) std::fprintf(stderr, "%s k28 Tiny %s: %s, %llu MiB host RAM, %llu MiB VRAM including buffer, no spill\n",
        label.c_str(), plan.packed() ? "packed" : "replay", plan.pass_description().c_str(),
        (unsigned long long)((plan.host_budget() + 1048575) >> 20), (unsigned long long)((declared + 1048575) >> 20));
    if (plan.rebuilds() && !opts.quiet)
        std::fprintf(stderr, "%s Low-memory plotting rebuilds match tables for each output range. "
            "Allow extra time or increase the RAM or VRAM allowance to reduce repeated work.\n", label.c_str());
    auto result = produce(plan);
    if (!result.plots_failed && !cancel_requested())
        vram.report(label, "Tiny replay", bytes, 0, vram_safety_margin(), verbose);
    return result;
}

} // namespace pos2gpu::replay
