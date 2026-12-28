// BatchPlotter.hpp — staggered multi-plot pipeline.
//
// One producer thread runs the GPU pipeline back-to-back; one consumer
// thread runs the (already-parallelised) FSE compression + plot file
// write. A bounded queue of depth 1 between them lets GPU compute for
// plot N+1 overlap CPU FSE for plot N.
//
// Steady-state per-plot wall time = max(GPU_compute, CPU_FSE) instead of
// (GPU_compute + CPU_FSE). For k=28 strength=2 on the current build that's
// roughly 3 s vs 7 s — about 2x throughput.

#pragma once
#include "host/PlotParameters.hpp"
#include "host/DashboardAppearance.hpp"

#include "host/BenchStats.hpp"
#include "host/GpuPlotter.hpp"
#include "host/PlotFileWriterParallel.hpp"
#include "host/VramBudget.hpp"
#include "host/MultiGpuPipelineParallel.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace group_grow { struct DashboardFrame; class DashboardTerminal; }

namespace pos2gpu {

struct BatchEntry {
    int k = plot_format::farming_k;
    int strength = 2;
    int plot_index = 0;
    int collection = 0;
    bool testnet = false; // retained for explicit rejection of obsolete callers
    bool raw = false; // raw v2 members are temporary inputs to group assembly
    bool grouped = false; // recoverable group construction, including one-member jobs
    int group_members = 1;
    std::array<uint8_t, 32> group_id{};
    std::array<uint8_t, 32> plot_id{};
    std::vector<uint8_t> memo;
    std::string out_dir;
    std::string out_name;

    bool operator==(BatchEntry const&) const = default;
};

bool batch_gpu_unavailable(std::exception const& error);

struct BatchResult {
    size_t plots_written = 0;
    size_t plots_skipped = 0;  // present + skipped via BatchOptions::skip_existing
    size_t plots_failed  = 0;  // raised an exception under BatchOptions::continue_on_error
    double total_wall_seconds = 0.0;
    std::uint64_t bytes_written = 0;
    // Extending a group publishes a file containing old and new members.
    // Its final size cannot measure the rate of new plotting work.
    bool all_bytes_new = true;
    // Per-finished-plot wall offset in completion order, in seconds from the
    // RUN's epoch — one steady_clock origin shared by every worker, handed to
    // each slice by run_batch(). It used to be each worker's own start, which
    // made the merged list below meaningless: a GPU worker's origin is taken
    // after its pool construction and pinned-host allocation, so its offsets
    // ran seconds ahead of a CPU worker's on the same wall clock, and sorting
    // them together produced a timeline that never happened.
    std::vector<double> completion_seconds;  // merged + sorted in run_batch()
    // When this worker began its first plot (device init + pool construction
    // sit before it). Only load-bearing under --warmup 0; otherwise a warmup
    // completion is the epoch and init is excluded by construction.
    double work_start_seconds = 0.0;
    // Per-worker breakdown, in device order. run_batch() populates this for
    // every strategy — single-worker strategies produce exactly one entry.
    // Throughput must be derived from this, never from the merged list above:
    // workers do NOT finish an equal share of a work-queue, so per-worker
    // warmup exclusion and the drain tail are invisible once merged. See
    // BenchStats.hpp.
    std::vector<WorkerTimeline> workers;
    std::vector<PlotStageTimes> stages;  // Per-slice benchmark samples before forming the worker timeline.
    // Which pipeline this slice ran — "pool", a streaming tier name, or "cpu".
    // Set by run_batch_slice and copied into the WorkerTimeline above; see the
    // field there for why a caller needs it.
    std::string pipeline;
    WorkerTimeline::CpuGrant cpu_grant{};
    std::set<int> lost_gpu_devices; // A terminal driver error excludes this worker from later shapes.
    bool gpu_admission_failed = false;

    // Cooperative GPUs publish one timeline. Keep the requested id as the
    // stable key across shapes, and report the devices in actual stage order.
    void record_single_worker(int device, std::string strategy = {}, std::vector<int> team = {})
    {
        workers.resize(1);
        auto& worker = workers.front();
        worker.device_id = device;
        worker.work_start_seconds = work_start_seconds;
        worker.completion_seconds = completion_seconds;
        worker.stages = std::move(stages);
        worker.pipeline = pipeline;
        worker.cpu_grant = cpu_grant;
        worker.team_strategy = std::move(strategy);
        worker.team_devices = std::move(team);
    }
};

// Options controlling batch behavior.
//   verbose           — per-plot progress on stderr
//   skip_existing     — if an output plot already exists (and passes a
//                       header, identity, and chunk-bound checks), skip the plot
//                       instead of overwriting it
//   continue_on_error — catch per-plot exceptions and log rather than
//                       aborting the batch; plots_failed in the result
//                       counts how many skipped this way
//   device_ids        — explicit list of GPU device ids to use. When empty
//                       and use_all_devices is false, run on a single
//                       device picked by the backend
//                       (zero-configuration, pre-multi-GPU behavior).
//                       With multiple ids, the batch is spread across
//                       workers — one thread per device, each with its
//                       own GpuBufferPool and producer/consumer channel.
//                       Plots are NOT partitioned up front: workers race
//                       to pull the next entry off a shared queue, so a
//                       worker takes plots in proportion to its speed and
//                       a 3x-faster GPU finishes roughly 3x the plots of
//                       its CPU peer. Nothing here hands each worker an
//                       equal share, and callers must not assume one.
//   use_all_devices   — include the GPUs eligible for automatic dispatch
//                       alongside explicit device_ids. Useful when the
//                       caller doesn't know the host's device count up
//                       front (e.g. `--devices all` on the CLI).
//   cpu_workers       — how many CPU workers run ON EACH selected CPU node.
//                       A COUNT, not a selection: whether the CPU is in the
//                       batch at all is cpu_selected() — see cpu_node_ids /
//                       use_all_cpu_nodes / cpu_opt_in. So this is consulted
//                       only once something has asked for the CPU, and its
//                       default is what to do THEN, not by default.
//
//                       Per node rather than per host so it means one thing on
//                       every box. On the single-socket hosts this was tuned on
//                       the two are the same number, so nothing changed.
//
//                       Encoded as kCpuWorkers* sentinels or a positive count:
//                         kCpuWorkersAuto (-1, the default once selected) — the
//                             estimate the last completion within the available
//                             threads and RAM. Normally cap at one per node
//                             beside a GPU to leave CPU time for compression.
//                         kCpuWorkersMax  (-2) — as many as fit in RAM, capped at
//                             the core count (more only oversubscribes). The
//                             "as many as make sense" escape hatch.
//                         0 — none, whatever --devices asked for. This is the one
//                             way a count speaks to selection, and it is what
//                             `--no-cpu` used to be.
//                         N > 0 — up to N per node, within host RAM and CPU quota.
//                       Each worker is one CPU-node id in device_ids — see
//                       cpu_device_id() in src/gpu/DeviceIds.hpp — so they are
//                       ordinary work-queue workers. Set via
//                       `--cpu-workers auto|max|N|off`.
//
//                       The default allows fewer CPU workers beside GPUs, which also
//                       use host CPU for compression. Each live CPU member needs
//                       its own table allocation, independently of the GPU tier.
//   streaming_tier    — select a streaming tier explicitly or admit the fastest
//                       tier that fits the available device and host memory.
//   shard_plot        — divide one member's tables among the selected GPUs.
//   pipeline_plot     — divide member generation into stages on two or three GPUs.
// Auto runs independent workers on the devices that fit. Cooperative
// strategies require an explicit request.
enum class BatchStrategy {
    Auto,
    WorkQueue,
    PipelinePlot,
    ShardPlot,
};

// Sentinels for BatchOptions::cpu_workers. Negative so a positive value is always
// an explicit exact count. See the cpu_workers doc above.
inline constexpr int kCpuWorkersAuto = -1;  // plan for this queue and memory grant
inline constexpr int kCpuWorkersMax  = -2;  // as many as fit in RAM, capped at cores

struct BatchOptions {
    bool verbose           = false;
    bool measure_stages    = false;
    // Bench sizes its shared queue from this allowance, including warmup.
    std::size_t benchmark_plots_per_worker = 0;
    group_grow::DashboardStart tui = group_grow::DashboardStart::off;
    group_grow::DashboardAppearanceOptions appearance;
    // A command which presents published paths uses the same terminal as its progress renderer.
    std::shared_ptr<group_grow::DashboardTerminal> dashboard;
    std::function<bool(group_grow::DashboardFrame)> display_progress;
    bool skip_existing     = false;
    bool continue_on_error = false;
    // Nonzero when a caller releases each durable output. Disk preflight then
    // allows for the simultaneous writers instead of the entire queue.
    std::size_t temporary_output_writers = 0;
    // Identifies a file this run renamed, even if confirming durability fails.
    PlotVisibleCallback on_plot_visible;
    // Called after publication or a successful resume check, including before
    // a later batch failure. Workers may call concurrently. A throwing
    // callback fails that row and can be retried with skip_existing.
    std::function<void(BatchEntry const&)> on_plot_ready;
    std::vector<int> device_ids;
    // Preserve physical selections until this job actually needs a plotting device.
    std::map<std::string, std::string> pci_device_tiers;
    bool use_all_devices   = false;
    // Set by the CLI whenever --devices was given at all — even --devices cpu,
    // which leaves device_ids empty. It is the ONLY thing that tells an explicit
    // CPU-only selection apart from "no --devices at all": both reach
    // resolve_batch_devices with an empty device_ids, but only the latter should
    // have the default GPU materialised alongside it.
    bool devices_specified = false;

    // CPU selection, mirroring the GPU pair above: `cpu` / `all` set
    // use_all_cpu_nodes the way `gpu` sets use_all_devices, and `cpu0` / `cpu1`
    // fill cpu_node_ids the way `gpu0` / `0` fill device_ids. Selection only —
    // how many plots run on a selected node is cpu_workers, below. Both are
    // owned by --devices and reset by a later one, exactly like the GPU pair.
    std::vector<int> cpu_node_ids;
    bool use_all_cpu_nodes = false;
    // "The CPU is in this batch", asked for by something OTHER than a --devices
    // token: `--cpu`, or naming a count with `--cpu-workers N|auto|max`.
    //
    // Separate from the two fields above because it has a different owner, and
    // that is what makes the flags commute. --devices REPLACES the selection it
    // owns, so if this lived in use_all_cpu_nodes then `--cpu-workers 4
    // --devices gpu` would silently drop the CPU while `--devices gpu
    // --cpu-workers 4` kept it. Same flags, different order, different rig.
    bool cpu_opt_in = false;

    // Is the CPU in this batch at all? Ask the selection — cpu_workers is a
    // count and answers a different question. `--cpu-workers 0` is the one way
    // a count speaks to selection: it is how you say "none".
    bool cpu_selected() const {
        return (use_all_cpu_nodes || !cpu_node_ids.empty() || cpu_opt_in)
               && cpu_workers != 0;
    }
    int  cpu_workers       = kCpuWorkersAuto;  // per selected node; 0 = off
    std::string streaming_tier;

    // Per-GPU tier override populated by the --devices `<id>:<tier>`
    // suffix syntax. Keyed by CUDA device id; value is "plain" /
    // "compact" / "minimal" / "tiny" / "auto". A "auto" entry means
    // "explicitly opt back to auto-pick" — wins over both
    // `all_gpus_tier` and the global `streaming_tier`. See README
    // multi-GPU section for syntax examples.
    std::map<int, std::string> per_device_tier;

    // Tier set via the `gpu:<tier>` / `all:<tier>` shorthand on
    // --devices. Applies to every GPU that wasn't given an explicit
    // `<id>:<tier>` override above. Wins over the global
    // `streaming_tier` for those devices.
    std::string all_gpus_tier;

    // Aggregate modeled working memory for the work queue (--max-host-ram).
    // Limits native CPU concurrency, GPU drain buffers and streaming GPU
    // tables. Zero requests the minimum footprint, including GPU disk spill.
    bool     has_max_host_ram = false;
    uint64_t max_host_ram     = 0;   // bytes; 0 = min when has_max_host_ram

    // Longer batches can spill cold tables to preserve writer overlap. When
    // automatic spill is off, an unforced output ring may still shrink to fit.
    bool     auto_host_ram_spill = true;

    // Phase 2.4: explicit strategy (Auto = picker decides). Legacy
    // shard_plot / pipeline_plot bool fields below are still honoured
    // for backward compatibility and act as explicit overrides if
    // strategy == Auto.
    BatchStrategy strategy = BatchStrategy::Auto;
    bool shard_plot        = false;
    std::string shard_strategy = "bucket";
    // Pipeline-parallel mode (Phase 2.1d): split each plot at the T2-
    // sort boundary across exactly two devices. device_ids[0] runs
    // Xs / T1 / T2; device_ids[1] runs T3 / Frag. Plots are pipelined
    // (depth=2) so plot N's stage 2 overlaps plot N+1's stage 1. On
    // PCIe-only hosts the two stages contend for host bandwidth and
    // throughput is below work-queue; the value is correctness on
    // heterogeneous rigs and per-plot latency on NVLink-equipped
    // hosts. Mutually exclusive with shard_plot.
    bool pipeline_plot     = false;
    // Per-stage streaming tier for the pipeline-plot path. Empty =
    // auto-pick per stage from each device's VRAM (Minimal when it
    // fits with headroom, else Tiny). When non-empty, size must match
    // device_ids.size() (currently 2 or 3). Tiny is the smallest
    // streaming tier (~3.2 GB at k=28); Minimal trades device VRAM
    // for fewer PCIe round-trips per stage (~3.76 GB but ~20%
    // faster). Ignored when pipeline_plot is false.
    std::vector<PipelineStageTier> pipeline_tiers;
    // Phase 2.2h: depth (in-flight plots per boundary) for the
    // pipelined batch. Default 2 = one plot overlapped per stage.
    // Higher values amortise pipeline fill/drain over more plots; at
    // k=28 each extra depth slot is ~6 GB pinned host per boundary.
    int pipeline_depth = 2;
    // When true and shard_plot is on, the distributed sorts route data
    // via direct device-to-device memcpy (Peer transport). On NVLink
    // hosts this stays on the fabric; on PCIe-only hosts the selected
    // backend resolves D2D as an implicit single host bounce, which is
    // still ~one fewer copy than the explicit two-bounce HostBounce
    // path. Equivalent on a single-GPU dev box (peer-on-same-context =
    // ordinary device memcpy).
    //
    // Default flipped to true after k=28 measurements on 2× RTX 4000
    // Ada showed Peer at ~9.2 s/plot vs HostBounce at ~14.0 s/plot
    // (PCIe-only). Set to false (CLI: `--host-bounce`) on tight-VRAM
    // (<10 GB) cards at large k where the per-source staging cost
    // matters: Peer allocates source-side staging sized to the source
    // shard's full input count (~1.6 GB/shard for u32_u32 at k=28; up
    // to ~3.2 GB/shard for u32_u64+u32 in T2's sort).
    bool prefer_peer_copy  = true;

    // Aggregate progress: prints a one-liner after each plot completes
    // showing "N/M done (%, avg s/plot, TiB/s, fully-plotted ETA)";
    // rewritten in place when stderr is a TTY. Independent of verbose
    // (which is finer-grained per-phase noise). Fires in all three
    // batch strategies (work-queue, shard-plot, pipeline-plot). The
    // CLI defaults this to isatty(stderr); `--progress`/`--no-progress`
    // force it either way.
    bool progress          = false;
    bool progress_json     = false;

    // Quiet (CLI: -q/--quiet): suppress info-level stderr lines —
    // streaming-tier selection notes, multi-device worker banner.
    // Warnings, errors, and per-plot FAILED lines always print.
    // Does not imply --no-progress; the CLI wires that separately.
    bool quiet             = false;
};

// Parse a manifest file in the format described in tools/xchplot2/main.cpp
// (tab-separated, one plot per line). Throws std::runtime_error on bad input.
void validate_batch_entry(BatchEntry const& entry);
void validate_batch_output_name(std::string const& name);
void check_unique_batch_outputs(std::vector<BatchEntry> const& entries);
std::vector<BatchEntry> parse_manifest(std::string const& path, bool* saved_plot_job = nullptr,
    std::optional<std::string>* seed_owner = nullptr);
// Automatic discovery ignores other users' private manifests.
std::filesystem::path private_plot_job_directory(std::filesystem::path const& destination, bool create);
std::vector<BatchEntry> read_owned_plot_job(std::filesystem::path const& path, std::optional<std::string>& seed_owner);
// The immutable private reservation owns the indices and can recreate a
// missing batch manifest without deriving fresh keys or reusing a slot.
struct PlotCollectionSet {
    std::filesystem::path manifest;
    std::vector<std::filesystem::path> restored;
    std::optional<BatchEntry> anchor;
    std::array<bool, 256> used{};
    int next = 0;
};
// Check the entire set against the destination before adopting older jobs.
PlotCollectionSet open_plot_collection_set(std::string const& name, bool resume,
    std::function<void(PlotCollectionSet const&)> const& validate);
// Publish a job manifest before plotting (owner-only on POSIX). Never replaces a
// different job; an identical existing manifest is safe to reuse.
void write_manifest(std::string const& path, std::vector<BatchEntry> const& entries,
    std::optional<std::string> const& seed_owner = {}, bool exclusive = false);

// Run the staggered pipeline. Producer/consumer share a queue of depth 1.
// The first plot pays the full GPU+FSE cost; subsequent plots overlap.
BatchResult run_batch(std::vector<BatchEntry> const& entries,
                      BatchOptions const& opts);

// Names for a worker list, one per entry, in the same order.
//
// device_label() on its own stopped being unique the moment --cpu-workers let
// one device back N workers: four of them all called "cpu" makes an interleaved
// log unreadable and a per-worker bench table meaningless. Repeats get a
// #ordinal suffix ("cpu#0", "cpu#1"); anything that appears once is left exactly
// as device_label() had it, so existing single-CPU logs do not churn.
//
// The bench uses this too — its per-worker block and the batch's log prefixes
// have to agree on what a worker is called, or they cannot be read together.
std::vector<std::string> worker_labels(std::vector<int> const& device_ids);

// Resolve BatchOptions' device selection to the concrete id list
// run_batch will use (use_all_devices → enumerate, device_ids →
// as-given, cpu_workers → append that many kCpuDeviceId entries;
// empty → default selector).
//
// Both bench sizing and execution use the same placement policy. Available
// RAM, affinity and CPU quota are live observations, so execution may narrow
// the team if another application has taken resources since the preview.
//
// `gate_note`, if non-null, receives a human-readable line whenever the gate
// changed the count — so run_batch can print it exactly once rather than
// every caller printing it.
// Previews can also probe a lone GPU before promising work to another
// machine. A normal batch lets that worker report its own startup error.
std::vector<int> resolve_batch_devices(BatchOptions const& opts,
                                       int                 k,
                                       int                 strength,
                                       std::string*        gate_note = nullptr,
                                       std::vector<std::string>* rejected = nullptr,
                                       bool probe_single_gpu = false);

// Check each GPU on a separate thread because the device binding is thread-local.
// The lookup returns current usable bytes and the required backend-specific
// tier peak. CPU workers pass through, and each rejected GPU gets a reason.
// Only terminal driver failures exclude a GPU from subsequent shapes.
std::vector<int> usable_batch_devices(BatchOptions const& opts, std::vector<int> const& device_ids,
                                      std::function<std::pair<size_t, size_t>(int, StreamingTier)> const& budget,
                                      std::vector<std::string>* dropped = nullptr,
                                      std::set<int>* lost = nullptr);

inline BatchStrategy resolve_batch_strategy(BatchOptions const& opts, std::string* reason_out = nullptr)
{
    if (opts.strategy != BatchStrategy::Auto) {
        if (reason_out) *reason_out = "explicit --strategy override";
        return opts.strategy;
    }
    if (opts.shard_plot) {
        if (reason_out) *reason_out = "legacy --shard-plot opt-in";
        return BatchStrategy::ShardPlot;
    }
    if (opts.pipeline_plot) {
        if (reason_out) *reason_out = "legacy --pipeline-plot opt-in";
        return BatchStrategy::PipelinePlot;
    }
    // Pipeline stages currently have the same full Tiny admission floor as a
    // standalone worker. Splitting a plot cannot admit a smaller device.
    if (reason_out) *reason_out = "independent workers use the tiers that fit each device";
    return BatchStrategy::WorkQueue;
}

// Number of concurrently-plotting workers run_batch will spawn for
// these options (shard-plot and pipeline-plot act as one team = 1).
std::size_t batch_worker_count(BatchOptions const& opts, int k, int strength);

} // namespace pos2gpu
