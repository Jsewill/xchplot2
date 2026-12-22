// Diskless k28 fallback for a single GPU when the ordinary tables do not fit.
// Return sorted bands either once in order or once per independent run.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace pos2gpu {

struct GpuPipelineConfig;

namespace replay {

constexpr uint64_t host_bytes = uint64_t{2} << 30;
constexpr uint64_t window_host_bytes = uint64_t{1} << 30;
constexpr unsigned window_bands = 4;
constexpr uint64_t quarter_bytes = uint64_t{274} << 20;
constexpr unsigned sections = 4;
constexpr unsigned bands = 16;
// The final argument is the number of rows in the entire pass. Ordered
// plans have a single pass even when they rebuild it one window at a time.
using Receive = std::function<void(unsigned, unsigned, std::span<uint64_t const>, uint64_t)>;
using Generate = std::function<void(Receive const&)>;
using Consume = std::function<void(std::span<uint64_t const>, uint64_t)>;

// How many independent right sorts make up one T1 band. All packed
// layouts emit their final ranges in order, without retaining other runs.
enum class Packing : unsigned { whole = 1, halves = 2, fourths = 4, eighths = 8, sixteenths = 16 };
enum class Method { none, quarters, packed, windows, halves };

struct Plan {
    unsigned device_slots = 0;
    bool stage_host = false;
    Method method = Method::none;
    uint64_t ram = host_bytes;
    Packing packing = Packing::whole;
    unsigned width = window_bands;
    unsigned cached = 1;
    bool stage_inputs = false;
    bool wide_probes = false; // Join adjacent right inputs for T2 and T3 in a sliced layout.
    unsigned device_sources = 0; // Complete T2 right sources held on the device.
    // Only a consumer that waits for the first tile before allocating
    // its result can reuse this much of the matching grant.
    uint64_t released_before_output = 0;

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
    constexpr unsigned pass_count() const
    {
        if (windowed()) return (bands + width - 1) / width;
        if (packed()) return 1;
        if (halves()) return 2;
        return method == Method::quarters ? sections : 0;
    }
    std::string pass_description() const
    {
        auto const count = pass_count();
        return std::to_string(count) + (count == 1 ? " pass" : " passes");
    }
    std::string pipeline() const
    {
        // A repeated bench pass can be admitted with different available
        // memory. Distinguish the resulting work and transfer counts.
        if (windowed())
            return "tiny-replay-window-" + std::to_string(width) + "x" + std::to_string(cached) +
                   (stage_inputs ? "-staged" : "") +
                   (device_sources ? "-gpu" + std::to_string(device_sources) : "");
        return (packed() ? "tiny-replay-packed-" : halves() ? "tiny-replay-halves-" : "tiny-replay-quarters-") +
               std::to_string(unsigned(packing)) + "-" + std::to_string(device_slots) +
               (wide_probes ? "-wide" : "");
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
