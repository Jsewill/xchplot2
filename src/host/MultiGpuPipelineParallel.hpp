// Pipeline stages share host buffers. An optional two-stage peer copy
// puts T2 metadata and xbits on the receiving GPU. Repeated device IDs
// support single-adapter validation.
#pragma once

#include "host/GpuPipeline.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <span>
#include <vector>

namespace pos2gpu {

struct PipelineParallelSplitResult {
    std::vector<std::uint64_t> fragments_storage;
    std::uint64_t t1_count = 0;
    std::uint64_t t2_count = 0;
    std::uint64_t t3_count = 0;

    std::span<std::uint64_t const> fragments() const noexcept
    {
        return {fragments_storage.data(), fragments_storage.size()};
    }
};

// Per-stage streaming tier. Only Tiny and Minimal are valid in the
// pipeline-parallel boundary handoff — the upper tiers (Plain /
// Compact) don't surface T2 sorted outputs to host pinned memory.
//
// Minimal uses more device memory. Batch admission picks a tier per
// stage when no explicit stage tiers were requested.
enum class PipelineStageTier {
    Tiny,
    Minimal,
};

// Split a single plot across two stages after T2 sort. Repeating a device
// id exercises the same handoff on one GPU. Explicit tiers are in stage order.
PipelineParallelSplitResult run_pipeline_parallel_split(
    GpuPipelineConfig const&              cfg,
    std::vector<int> const&               device_ids,
    std::vector<PipelineStageTier> const& tiers = {});

// The completion callback takes ownership of the final fragments. In this
// mode the matching returned result has been moved into the callback.
using PipelineBatchPlotCallback =
    std::function<void(int cfg_idx, PipelineParallelSplitResult result)>;

// Called once after every device is ready, before the first stage
// takes any work. This starts the zero-warmup measurement window.
using PipelineReadyCallback = std::function<void()>;

// Wall time for each stage thread, read only after the threads join.
// The first stage waits for reusable slots. Other stages wait for input.
// The final handoff includes copying results out of the slot and passing
// them to the caller, which can block on the writer.
struct PipelineStageStats {
    int stage = 0;
    int device_id = -1;
    PipelineStageTier tier = PipelineStageTier::Tiny;
    double busy_seconds = 0.0;
    double wait_seconds = 0.0;
    double handoff_seconds = 0.0;
    std::size_t plots = 0;
};

// Pipeline two or three stages. Consecutive plots can overlap on separate
// stages using depth reusable slots. The three-stage path splits after both
// T1 sort and T2 sort. Empty tiers select the highest fitting streaming tier.
// on_plot_start runs once when the first stage takes a row, before any
// subsequent stage or writer can observe it.
std::vector<PipelineParallelSplitResult> run_pipeline_parallel_batch(
    std::vector<GpuPipelineConfig> const& cfgs,
    std::vector<int> const&               device_ids,
    int                                   depth = 2,
    std::vector<PipelineStageTier> const& tiers = {},
    PipelineBatchPlotCallback             on_plot_complete = {},
    PipelineReadyCallback                 on_ready = {},
    std::vector<PipelineStageStats>*      stage_stats = nullptr,
    std::function<void(int, std::exception const&)> on_plot_error = {},
    std::function<bool()>                 stop_claiming = {},
    std::function<void()>                 on_plot_start = {});

// Prefer the larger card for the heavier compute stage and caller order on
// ties. A batch can require a different assignment for its stage tiers and
// resident peer-copy buffers.
struct PipelineDeviceAssignment {
    // N-stage canonical view (always populated). dev_ids[i] is the
    // device assigned to stage i; dev_vram_bytes[i] is its VRAM.
    std::vector<int>           dev_ids;
    std::vector<std::uint64_t> dev_vram_bytes;
    bool                       reordered = false;

    // 2-stage scalar view (only populated when dev_ids.size() == 2).
    // Pre-N-stage callers and existing parity tests read these; new
    // code should prefer dev_ids / dev_vram_bytes.
    int           dev_first              = 0;
    int           dev_second             = 0;
    std::uint64_t dev_first_vram_bytes   = 0;
    std::uint64_t dev_second_vram_bytes  = 0;
};

// Prefer higher-capacity devices for heavier stages.
PipelineDeviceAssignment select_pipeline_devices(
    std::vector<int> const& device_ids);

// Test seam — caller supplies the VRAM lookup. Used by parity tests
// to exercise the swap without real heterogeneous hardware.
PipelineDeviceAssignment select_pipeline_devices(
    std::vector<int> const&                  device_ids,
    std::function<std::uint64_t(int)> const& vram_for_device);

// Check the preferred assignment and alternatives against the batch's live
// VRAM budgets. Depth is the number of boundary slots actually allocated.
PipelineDeviceAssignment select_pipeline_devices(
    std::vector<int> const& device_ids, int k, int strength, int depth,
    std::vector<PipelineStageTier> const& tiers);

} // namespace pos2gpu
