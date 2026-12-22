// Diskless k28 fallback for a single GPU when the ordinary tables do not fit.
// Return sorted bands either once in order or once per independent run.
#pragma once

#include <cstdint>
#include <functional>
#include <span>

namespace pos2gpu {

struct GpuPipelineConfig;

namespace replay {

constexpr uint64_t host_bytes = uint64_t{2} << 30;
constexpr uint64_t window_host_bytes = uint64_t{1} << 30;
constexpr unsigned window_bands = 4;
constexpr uint64_t run_bytes = uint64_t{274} << 20;
constexpr unsigned passes = 4;
constexpr unsigned bands = 16;
using Receive = std::function<void(unsigned, unsigned, std::span<uint64_t const>)>;
using Generate = std::function<void(Receive const&)>;

struct Plan;

void generate(GpuPipelineConfig const& cfg, Plan plan, Receive const& receive, std::function<void()> const& check);

} // namespace replay
} // namespace pos2gpu
