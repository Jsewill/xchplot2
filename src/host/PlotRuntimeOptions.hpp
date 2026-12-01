#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace pos2gpu
{
// Set by the executable before launching workers. These options also reach
// low-level allocator and kernel diagnostics used outside the batch engine.
struct PlotRuntimeOptions
{
    std::string temp_directory;
    static constexpr std::uint64_t default_vram_margin = 256ULL << 20;
    std::uint64_t max_vram = 0, vram_margin = default_vram_margin;
    bool vram_margin_specified = false;
    std::uint64_t reserve_ram = 0;
    unsigned drain_slots = 0, spill_io_threads = 2;
    bool phase_timing = false, gpu_trace = false, allow_ram_temp = false;
    bool adaptive_cpu = false, host_guard = false, pipeline_peer_copy = false;
    std::optional<bool> check_vram;
};
inline PlotRuntimeOptions& plot_runtime_options()
{
    static PlotRuntimeOptions options;
    return options;
}
}
