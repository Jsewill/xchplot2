#include "host/PlotParameters.hpp"
#include "host/PlotNames.hpp"
#include "host/GpuPlotter.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GpuPipeline.hpp"
#include "host/PlotFileWriterParallel.hpp"

#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace pos2gpu {
#ifdef XCHPLOT2_NATIVE_CUDA

void initialize_aes_tables();
#endif

std::string plot_to_file(GpuPlotOptions const& opts, std::string const& output_dir)
{
    validate_plot_parameters(opts.k, opts.strength);
    if (opts.testnet)
        throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots; omit --testnet");
    if (!opts.raw && opts.plot_index != 0)
        throw std::invalid_argument("single-plot groups must start at plot index 0; use --raw for group members");

    BatchEntry entry;
    entry.k = opts.k;
    entry.strength = opts.strength;
    entry.plot_index = opts.plot_index;
    entry.collection = opts.collection;
    entry.raw = opts.raw;
    entry.group_id = opts.group_id;
    entry.plot_id = opts.plot_id;
    entry.memo = opts.memo;
    entry.out_dir = output_dir;
    entry.out_name = opts.out_name;
    if (entry.out_name.empty()) {
        if (entry.raw) entry.out_name = raw_plot_basename(entry.group_id, entry.strength, entry.collection, entry.plot_index);
        else if (entry.collection) entry.out_name = group_plot_basename(entry.group_id, entry.strength, entry.collection, 1, std::time(nullptr));
        else entry.out_name = singleton_plot_basename(entry.group_id, entry.k, entry.plot_index);
    }
    auto const full_path = group_grow::file_io::native_path(output_dir) / group_grow::file_io::native_path(entry.out_name);
    validate_batch_entry(entry);
    group_grow::require_unmanaged_group_output(full_path, &entry);
    check_plot_cancelled();
    std::filesystem::create_directories(output_dir);

    // Either path produces a vector of ProofFragments we pass to the writer
    // as a span. GPU path owns via GpuPipelineResult::t3_fragments_storage;
    // CPU path owns via cpu_fragments below.
    GpuPipelineResult pr;
    std::vector<uint64_t> cpu_fragments;
    std::span<uint64_t const> fragments;
    if (opts.gpu) {
        // Run the full pipeline on GPU; hand the sorted T3 fragments to
        // the CPU PlotFile writer for FSE compression and serialization.
        GpuPipelineConfig cfg;
        cfg.plot_id  = opts.plot_id;
        cfg.k        = opts.k;
        cfg.strength = opts.strength;
        cfg.testnet  = opts.testnet;
        cfg.profile  = opts.profile;
#ifdef XCHPLOT2_NATIVE_CUDA
        initialize_aes_tables();
#endif
        pr = run_gpu_pipeline(cfg);
        fragments = pr.fragments();
        if (opts.verbose) {
            std::cerr << "[xchplot2] T1=" << pr.t1_count
                      << " T2=" << pr.t2_count
                      << " T3=" << pr.t3_count
                      << " (all on GPU)\n";
        }
    } else {
        cpu_fragments = run_cpu_plotter_to_fragments(
            opts.plot_id.data(),
            static_cast<uint8_t>(opts.k),
            static_cast<uint8_t>(opts.strength),
            opts.testnet ? uint8_t{1} : uint8_t{0},
            opts.verbose);
        fragments = std::span<uint64_t const>(cpu_fragments.data(),
                                              cpu_fragments.size());
    }

    write_plot_file_parallel(group_grow::file_io::path_text(full_path), fragments, entry, 0, check_plot_cancelled);

    return group_grow::file_io::path_text(full_path);
}

} // namespace pos2gpu
