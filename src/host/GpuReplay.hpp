// Diskless k28 fallback for a single GPU when the ordinary tables do not fit.
// Return sorted bands in ranges, visiting each contributing run in turn.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace pos2gpu {

struct GpuPipelineConfig;

namespace replay {

constexpr uint64_t host_bytes = uint64_t{2} << 30;
constexpr uint64_t quarter_bytes = uint64_t{274} << 20;
constexpr unsigned sections = 4;
constexpr unsigned bands = 16;
constexpr unsigned tiles = 256;
constexpr unsigned tiles_per_band = tiles / bands;
constexpr unsigned tile_rows = 2 * (1 << 20);
constexpr unsigned tile_shift = 48;
static_assert((uint64_t{tiles} << tile_shift) == (uint64_t{1} << 56));

// A traversal may end in a shorter range, e.g. six, six and four bands.
constexpr unsigned range_width(unsigned start, unsigned width)
{
    return std::min(width, bands - start);
}

// A range visits each run in turn. The second argument identifies a
// band, or a complete writer tile for tiled readback. The final
// argument is the size of that run across all bands.
using Receive = std::function<void(unsigned, unsigned, std::span<uint64_t const>, uint64_t)>;
using Generate = std::function<void(Receive const&)>;
using Consume = std::function<void(std::span<uint64_t const>, uint64_t)>;

// How many independent right sorts make up one T1 band.
enum class Packing : unsigned { whole = 1, halves = 2, fourths = 4, eighths = 8, sixteenths = 16 };
enum class Method { none, quarters, packed, windows, halves };
enum class WindowInputs : uint8_t { device, device_right_band, host_left, host_left_and_planes };

struct Plan {
    unsigned device_slots = 0;
    bool stage_host = false;
    Method method = Method::none;
    uint64_t ram = host_bytes;
    Packing packing = Packing::whole;
    unsigned width = bands; // Contiguous output bands retained at a time.
    unsigned cached = 1;
    // Permanent T2 bins that can complete another source when combined
    // with the space still free in unfinished output bands.
    unsigned extra_bins = 0;
    WindowInputs inputs = WindowInputs::device;
    bool wide_probes = false; // Join adjacent right inputs for T2 and T3 in a sliced layout.
    unsigned device_bins = 0; // Complete bins of T2 right sources held on the device.
    bool indexed_runs = false; // Store the top bits once per run prefix.
    bool tiled_readback = false; // Return an unsplit sort one writer tile at a time.
    // Only a consumer that waits for the first tile before allocating
    // its result can reuse this much of the matching grant.
    uint64_t released_before_output = 0;
    // A whole band can still fit with a smaller directory before the
    // sort itself needs splitting. Sliced sorts always use prefixes.
    bool prefix_only = packing != Packing::whole;

    constexpr uint64_t extra_output_bytes(uint64_t bytes) const
    {
        return bytes > released_before_output ? bytes - released_before_output : 0;
    }

    constexpr bool operator==(Plan const&) const = default;
    constexpr bool packed() const { return method == Method::packed; }
    constexpr bool indexed(unsigned stage) const { return indexed_runs && (stage == 2 || (stage == 1 && !packed())); }
    constexpr bool halves() const { return method == Method::halves; }
    constexpr bool windowed() const { return method == Method::windows; }
    constexpr bool host_planes() const { return inputs == WindowInputs::host_left_and_planes; }
    constexpr bool host_left() const { return inputs == WindowInputs::host_left || host_planes(); }
    constexpr bool device_right_band() const { return inputs == WindowInputs::device_right_band; }
    constexpr bool sliced() const { return packing > Packing::whole; }
    constexpr bool ordered() const { return windowed() || packed(); }
    constexpr unsigned runs_per_range() const
    {
        if (ordered()) return 1;
        if (halves()) return 2;
        return method == Method::quarters ? sections : 0;
    }
    constexpr unsigned ranges() const { return width ? (bands + width - 1) / width : 0; }
    constexpr unsigned pass_count() const { return runs_per_range() * ranges(); }
    constexpr bool rebuilds() const { return windowed() || ranges() > 1; }
    std::string pass_description() const
    {
        auto const count = pass_count();
        auto text = std::to_string(count) + (count == 1 ? " pass" : " passes");
        if (windowed()) text += ", rebuilding tables by range";
        else if (ranges() > 1) text += " across " + std::to_string(ranges()) + " ranges";
        return text;
    }
    std::string rebuild_notice() const
    {
        auto text = std::string("Tiny replay rebuilds tables to fit the memory limits");
        if (pass_count() > 1) text += " (" + std::to_string(pass_count()) + " passes per member)";
        return text + ". This can take several minutes. Allow more RAM or VRAM to reduce repeated work.";
    }
    std::string pipeline() const
    {
        // A repeated bench pass can be admitted with different available
        // memory. Distinguish the resulting work and transfer counts.
        if (windowed())
            return "tiny-replay-window-" + std::to_string(width) + "x" + std::to_string(cached) +
                   (extra_bins ? "-extra" + std::to_string(extra_bins) : "") +
                   (host_planes() ? "-staged" : host_left() ? "-host-left" : device_right_band() ? "-gpu-t1" : "") +
                   (prefix_only ? "-prefix" : "") +
                   (device_bins ? "-gpu-bins" + std::to_string(device_bins) : "");
        return (packed() ? "tiny-replay-packed-" : halves() ? "tiny-replay-halves-" : "tiny-replay-quarters-") +
               std::to_string(unsigned(packing)) + "-" + std::to_string(device_slots) +
               (prefix_only && !sliced() ? "-prefix" : "") + (wide_probes ? "-wide" : "") +
               (indexed_runs ? "-indexed" : "") + (tiled_readback ? "-tiles" : "") +
               (ranges() > 1 ? "-ranges" + std::to_string(ranges()) : "");
    }
    constexpr uint64_t host_budget() const { return ram; }
    constexpr explicit operator bool() const { return method != Method::none; }
};

void generate(GpuPipelineConfig const& cfg, Plan plan, Receive const& receive, std::function<void()> const& check);

// A grouped plot needs its member size before the first tile. Consume each
// sorted span synchronously, including when merging two or four runs.
uint64_t visit(Generate const& generate, Plan const& plan, std::function<void()> const& check, Consume const& consume);

} // namespace replay
} // namespace pos2gpu
