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
constexpr uint64_t window_host_bytes = uint64_t{1} << 30;
constexpr uint64_t quarter_bytes = uint64_t{274} << 20;
constexpr unsigned sections = 4;
constexpr unsigned bands = 16;

// A traversal may end in a shorter range, e.g. six, six and four bands.
constexpr unsigned range_width(unsigned start, unsigned width)
{
    return std::min(width, bands - start);
}

// A range visits each run in turn. The final argument is the size of
// that run across all bands. Ordered plans emit one continuous run.
using Receive = std::function<void(unsigned, unsigned, std::span<uint64_t const>, uint64_t)>;
using Generate = std::function<void(Receive const&)>;
using Consume = std::function<void(std::span<uint64_t const>, uint64_t)>;

// How many independent right sorts make up one T1 band.
enum class Packing : unsigned { whole = 1, halves = 2, fourths = 4, eighths = 8, sixteenths = 16 };
enum class Method { none, quarters, packed, windows, halves };

struct Plan {
    unsigned device_slots = 0;
    bool stage_host = false;
    Method method = Method::none;
    uint64_t ram = host_bytes;
    Packing packing = Packing::whole;
    unsigned width = bands; // Contiguous output bands retained at a time.
    unsigned cached = 1;
    bool stage_inputs = false;
    bool wide_probes = false; // Join adjacent right inputs for T2 and T3 in a sliced layout.
    unsigned device_slices = 0; // Complete slices of T2 right sources held on the device.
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
    constexpr bool halves() const { return method == Method::halves; }
    constexpr bool windowed() const { return method == Method::windows; }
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
                   (stage_inputs ? "-staged" : "") +
                   (device_slices ? "-gpu-slices" + std::to_string(device_slices) : "");
        return (packed() ? "tiny-replay-packed-" : halves() ? "tiny-replay-halves-" : "tiny-replay-quarters-") +
               std::to_string(unsigned(packing)) + "-" + std::to_string(device_slots) +
               (prefix_only && !sliced() ? "-prefix" : "") + (wide_probes ? "-wide" : "") +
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
