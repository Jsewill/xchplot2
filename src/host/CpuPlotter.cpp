// Standalone and batch CPU members use the shared host generator and writer.
#include "host/CpuPlotter.hpp"
#include "host/BatchPlotter.hpp"
#include "host/Cancel.hpp"
#include "host/CpuPlotMemory.hpp"
#include "host/NumaTopology.hpp"
#include "host/PlotFileWriterParallel.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <thread>

namespace pos2gpu {

std::uint64_t run_one_plot_cpu(BatchEntry const& entry, BatchOptions const& opts, unsigned lanes,
                               std::uint64_t bytes, PlotStageTimes* stages)
{
    validate_batch_entry(entry);
    if (entry.memo.size() > 255) {
        throw std::runtime_error(
            "CpuPlotter: memo size " + std::to_string(entry.memo.size()) +
            " exceeds the 255-byte on-disk limit");
    }

    if (entry.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    const unsigned threads = std::min(lanes, std::max(1u, available_cpu_threads()));
    const cpu::Layout layout(entry.k, threads);
    if (opts.verbose)
        std::fprintf(stderr, "[batch:cpu] generating k=%d with up to %u CPU lane%s\n",
                     int(entry.k), layout.lanes, layout.lanes == 1 ? "" : "s");
    namespace io = group_grow::file_io;
    auto const path = io::native_path(entry.out_dir) / io::native_path(entry.out_name);
    return write_cpu_plot_file(io::path_text(path), entry, layout.lanes,
        bytes - std::min(bytes, cpu::worker_overhead), [] {
            if (cancel_requested()) throw std::runtime_error("CPU plotting cancelled");
        }, opts.on_plot_visible, stages);
}

} // namespace pos2gpu
