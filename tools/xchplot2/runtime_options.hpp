#pragma once

#include "host/PlotRuntimeOptions.hpp"
#include "size_options.hpp"
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace pos2gpu
{
inline bool group_runtime_option(std::string_view key)
{
    return key == "--phase-timing" || key == "--gpu-trace" || key == "--max-vram" || key == "--vram-margin";
}
inline bool plot_runtime_option(std::string_view key)
{
    return group_runtime_option(key) || key == "--check-vram" || key == "--reserve-ram" ||
        key == "--drain-slots" || key == "--spill-io-threads" || key == "--allow-ram-temp" ||
#ifdef XCHPLOT2_NATIVE_CUDA
        key == "--adaptive-cpu" || key == "--host-guard" || key == "--pipeline-peer-copy";
#else
        key == "--adaptive-cpu" || key == "--host-guard" || key == "--pipeline-peer-copy" || key == "--sycl-cpu-test";
#endif
}
inline void set_plot_runtime_option(std::string const& key, std::string const& value,
                                    PlotRuntimeOptions& o = plot_runtime_options())
{
    if (key == "--max-vram" || key == "--vram-margin" || key == "--reserve-ram") {
        std::uint64_t bytes;
        if (!parse_byte_size(value, bytes) || bytes > SIZE_MAX) throw std::invalid_argument(key + " requires a size such as 512M");
        if (key == "--max-vram") o.max_vram = bytes;
        else if (key == "--vram-margin") { o.vram_margin = bytes; o.vram_margin_specified = true; }
        else o.reserve_ram = bytes;
    } else if (key == "--drain-slots" || key == "--spill-io-threads") {
        unsigned number;
        auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
            (key == "--drain-slots" ? number > 3 : number == 0 || number > 32))
            throw std::invalid_argument(key + (key == "--drain-slots" ? " requires 0..3" : " requires 1..32"));
        if (key == "--drain-slots") o.drain_slots = number;
        else o.spill_io_threads = number;
    } else {
        if (value != "on" && value != "off" && value != "true" && value != "false")
            throw std::invalid_argument(key + " requires on or off");
        bool enabled = value == "on" || value == "true";
        if (key == "--phase-timing") o.phase_timing = enabled;
        else if (key == "--gpu-trace") o.gpu_trace = enabled;
        else if (key == "--check-vram") o.check_vram = enabled;
        else if (key == "--allow-ram-temp") o.allow_ram_temp = enabled;
        else if (key == "--adaptive-cpu") o.adaptive_cpu = enabled;
#ifndef XCHPLOT2_NATIVE_CUDA
        else if (key == "--sycl-cpu-test") o.sycl_cpu_test = enabled;
#endif
        else if (key == "--pipeline-peer-copy") o.pipeline_peer_copy = enabled;
        else if (key == "--host-guard") o.host_guard = enabled;
        else throw std::invalid_argument("unknown plotting option: " + key);
    }
}
inline constexpr char plot_runtime_help[] =
    "  --max-vram SIZE           cap local GPU memory (0 for automatic)\n"
#ifdef XCHPLOT2_NATIVE_CUDA
    "  --vram-margin SIZE        reserve GPU headroom above the modeled peak (default 256M)\n"
#else
    "  --vram-margin SIZE        reserve GPU headroom above the modeled peak (default 128M)\n"
#endif
    "  --phase-timing on|off     report detailed phase timings\n"
    "  --gpu-trace on|off        trace GPU allocations and kernel diagnostics\n";
inline constexpr char batch_tuning_help[] =
    "  --check-vram on|off       fail if sampled dedicated GPU memory exceeds the model (default: warn)\n"
    "  --host-guard on|off       check pinned allocations with guard regions\n"
    "  --reserve-ram SIZE        reserve host RAM for other work\n"
#ifndef XCHPLOT2_NATIVE_CUDA
    "  --sycl-cpu-test on|off    exercise the SYCL kernels on a CPU for backend qualification\n"
#endif
    "  --pipeline-peer-copy on|off  use device memory for the two-GPU pipeline handoff\n"
    "  --adaptive-cpu on|off     adjust batch CPU concurrency to measured GPU speed\n"
    "  --drain-slots N           use 1..3 pinned output slots, or 0 for automatic\n"
    "  --spill-io-threads N      I/O threads per spill job, 1..32 (default 2)\n"
    "  --allow-ram-temp on|off   permit RAM-backed single-member spill storage\n";
}
