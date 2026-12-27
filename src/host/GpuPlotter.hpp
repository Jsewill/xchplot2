// Produce a diagnostic plot with the reference CPU or the full GPU pipeline.

#pragma once
#include "host/PlotParameters.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pos2gpu {

struct GpuPlotOptions {
    int k = plot_format::farming_k;
    int strength = 2;
    int plot_index = 0;
    int collection = 0;
    bool testnet = false; // retained for explicit rejection of obsolete callers
    bool raw = false;
    bool verbose = false;
    bool profile = false;   // print GPU phase breakdown to stderr
    std::array<uint8_t, 32> plot_id{};
    std::array<uint8_t, 32> group_id{};

    // Without --memo, use the historical test-only stub. An explicitly
    // supplied memo, including an empty one, replaces these bytes.
    std::vector<uint8_t> memo = std::vector<uint8_t>(32 + 48 + 32, 0);

    // If non-empty, used as the output filename (basename only — joined to
    // output_dir). Otherwise the group identity and parameters form the name.
    std::string out_name;

    bool gpu = false;
};

// Run the full pipeline and write a .gplot (or temporary raw-v2 member). Returns the absolute
// output path. Throws std::runtime_error on failure.
std::string plot_to_file(
    GpuPlotOptions const& opts,
    std::string const& output_dir);

} // namespace pos2gpu
