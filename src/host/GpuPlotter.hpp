// Produce a diagnostic plot with the reference CPU or the full GPU pipeline.

#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace pos2gpu {

struct GpuPlotOptions {
    int k = 28;
    int strength = 2;
    int plot_index = 0;
    int collection = 0;
    bool testnet = false; // retained for explicit rejection of obsolete callers
    bool raw = false;
    bool verbose = false;
    bool profile = false;   // print GPU phase breakdown to stderr
    std::array<uint8_t, 32> plot_id{};
    std::array<uint8_t, 32> group_id{};

    // Memo bytes to embed in the plot file. Empty → 112 bytes of zeros
    // (test-only; the harvester will reject this).
    std::vector<uint8_t> memo;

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
