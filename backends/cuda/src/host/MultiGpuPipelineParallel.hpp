// CUDA pipeline stages share portable pinned table boundaries. An optional
// two-stage transport writes sorted T2 metadata and xbits to the receiver GPU.
// Repeated device ids support validation on a single physical adapter.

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
// Tiny is the smaller-VRAM default; Minimal trades device VRAM for
// (typically) lower wall-clock per stage. On a heterogeneous rig you
// can pick Minimal on the larger-VRAM card and Tiny on the smaller.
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

// Fired exactly once, by whichever stage thread is LAST to bind its device and
// construct its HostPinnedPool — i.e. the instant the rig is actually ready to
// plot.
//
// The bench needs this. WorkerTimeline::work_start_seconds is documented as
// "when this worker began its first plot — after its device init and pool
// construction", and compute_bench_stats uses it as the measurement epoch
// whenever warmup is 0. But run_batch_pipeline_plot could only stamp it BEFORE
// calling in here, and the per-device contexts and pools are built INSIDE, on
// the stage threads — so under --warmup 0 that setup was amortised into every
// plot's measured cost, on the one strategy whose whole purpose is comparing
// device assignments. (The default --warmup 1 anchors on a completion instead
// and was never affected.)
using PipelineReadyCallback = std::function<void()>;

// Where each stage's wall actually goes. A pipeline's throughput IS its slowest
// stage, and which phase runs on which device is the only lever a --pipeline-plot
// user has — so an aggregate s/plot on its own tells them nothing they can act
// on. These three numbers name the bottleneck directly:
//
//   the bottleneck stage   → busy ~= wall,   starved ~= 0, blocked ~= 0
//   a stage ahead of it    → blocked  large  (backpressured: downstream is slower)
//   a stage behind it      → starved  large  (upstream cannot feed it)
//
// Wall-clock seconds, accumulated by the stage's own thread — no atomics needed,
// each stage is exactly one thread.
struct PipelineStageStats {
    int         stage            = 0;
    int         device_id        = -1;
    double      busy_seconds     = 0.0;  // inside run_gpu_pipeline_streaming
    double      starved_seconds  = 0.0;  // blocked in recv() — nothing to take
    double      blocked_seconds  = 0.0;  // blocked in send() — nowhere to put it
    std::size_t plots            = 0;
};

// Pipeline two or three stages. Consecutive plots can overlap on separate
// stages using depth reusable slots. The three-stage path splits after both
// T1 sort and T2 sort. Empty tiers select the highest fitting streaming tier.
std::vector<PipelineParallelSplitResult> run_pipeline_parallel_batch(
    std::vector<GpuPipelineConfig> const& cfgs,
    std::vector<int> const&               device_ids,
    int                                   depth = 2,
    std::vector<PipelineStageTier> const& tiers = {},
    PipelineBatchPlotCallback             on_plot_complete = {},
    PipelineReadyCallback                 on_ready = {},
    std::vector<PipelineStageStats>*      stage_stats = nullptr,
    std::function<void(int, std::exception const&)> on_plot_error = {},
    std::function<bool()>                 stop_claiming = {});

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

// Prefer higher-capacity CUDA devices for heavier stages.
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
