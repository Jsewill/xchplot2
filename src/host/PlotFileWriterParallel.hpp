// PlotFileWriterParallel.hpp — parallel PoS2 1.0 group/raw writer and
// CPU reference boundary. Single-member group bytes match upstream
// PlotGroupFile::writeData; raw members match PlotFile::writeData.
//
// That .cpp is the SOLE TU in pos2-gpu that includes pos2-chip's plot/* and
// pos/ProofParams.hpp headers — keeping it that way avoids the multiple-
// definition link errors caused by non-inline soft_aesenc / soft_aesdec
// in pos2-chip's pos/aes/soft_aes.hpp. Other TUs talk to us via raw bytes
// and never see those types directly.
//
// Takes a span<uint64_t const> instead of PlotData so callers can pass
// pinned-host memory directly, avoiding a ~1 s pinned→heap memcpy per plot
// in batch mode.

#pragma once

#include "host/PlotOutputTemp.hpp"
#include "host/GpuReplay.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <array>
#include <span>
#include <string>
#include <vector>

namespace pos2gpu {

struct BatchEntry;
struct PlotStageTimes;
using PlotVisibleCallback = std::function<void(BatchEntry const&, PublishedPlotFile)>;
std::array<uint8_t, 32> plot_id_for_group(
    std::array<uint8_t, 32> const& group_id, uint16_t index, uint8_t collection);
// Bounded header/chunk-index validation. An optional pre-validation file
// identity lets a resume caller confirm the same plot after its directory sync.
bool plot_file_matches(std::string const& filename, BatchEntry const& expected,
    group_grow::file_io::Stat* observed = nullptr);
// Before admitting a row, an occupied output must have its single-member
// identity and memo. The writer checks again under the publication lock.
void check_plot_destination(std::string const& filename, BatchEntry const& expected);

// Publishes a single-member .gplot, or a raw-v2 member for assembly.
// Returns the byte count after the data and publication name are durable.
//
// `t3_fragments` must already be sorted by proof_fragment (low 2k bits) —
// matching what GpuPipeline / pos2-chip's CPU plotter produce.
//
// `entry` contains the group identity, derived member ID, parameters, and memo.
// No upstream types cross this boundary.
//
// `thread_count == 0` uses the shared pool sized from the available logical CPUs.
// A caller that can abandon this member supplies a cancellation check.
// on_consumed releases the input after compression. It says nothing
// about publication and is skipped if compression fails.
size_t write_plot_file_parallel(
    std::string const& filename,
    std::span<uint64_t const> t3_fragments,
    BatchEntry const& entry,
    unsigned thread_count = 0,
    std::function<void()> const& check_cancelled = {},
    PlotVisibleCallback const& on_visible = {}, PlotStageTimes* stages = nullptr,
    std::function<void()> const& on_consumed = {});

// Construct the shared compression pool NOW, on the calling thread.
//
// The pool is a function-local static, so its worker threads are created by
// whichever thread first reaches write_plot_file_parallel() — and on Linux they
// inherit that thread's nice value, because nice is a per-thread attribute that
// clone() copies into children.
//
// That is a live hazard: BatchPlotter nices its CPU worker down so it stops
// starving the GPU workers (see nice_current_thread there), and the CPU worker
// now writes through this pool too. If it won the race to construct the pool,
// all 32 compression threads would be born niced and EVERY GPU worker's FSE
// would inherit the penalty — the exact opposite of the intent, silently, and
// unfixable at runtime since an unprivileged process cannot lower nice again.
//
// So run_batch calls this from the main thread before it spawns any worker.
// Idempotent; cheap after the first call.
void warm_writer_pool();

// Native CPU member construction at the raw-ID boundary.
std::vector<uint64_t> native_cpu_fragments(uint8_t const* plot_id, uint8_t k, uint8_t strength,
    unsigned threads, uint64_t ram_bytes, std::function<void()> const& check);

// Sort and compress CPU fragment buckets into the same ordinary publication.
// ram_bytes includes worker overhead, just as in the batch admission grant.
size_t write_cpu_plot_file(std::string const& filename, BatchEntry const& entry, unsigned threads,
    uint64_t ram_bytes, std::function<void()> const& check, PlotVisibleCallback const& on_visible = {},
    PlotStageTimes* stages = nullptr);

// A complete sorted range can be compressed as soon as the device
// returns it. The same publication barrier covers all of the ranges.
size_t write_windowed_plot_file(std::string const& filename, BatchEntry const& entry,
    replay::Generate const& generate, unsigned threads, std::function<void()> const& check,
    PlotVisibleCallback const& on_visible, PlotStageTimes* stages);

// Merge GPU replay passes through the same bounded chunk writer.
size_t write_replayed_plot_file(std::string const& filename, BatchEntry const& entry,
    replay::Generate const& generate, unsigned threads, std::function<void()> const& check,
    PlotVisibleCallback const& on_visible, PlotStageTimes* stages);

// Run pos2-chip's CPU `Plotter` end-to-end and return the sorted T3
// proof_fragment vector. Encapsulated here so other TUs don't need to
// include plot/Plotter.hpp (and through it pos/aes/soft_aes.hpp).
std::vector<uint64_t> run_cpu_plotter_to_fragments(
    uint8_t const* plot_id_32,
    uint8_t k,
    uint8_t strength,
    uint8_t testnet,
    bool    verbose);

// Reads a raw member or single-member group written by this writer (or
// pos2-chip's CPU writer) and returns the concatenated decompressed
// T3 proof fragments in on-disk order (groups deduplicate fragments). Used to
// verify write + read round-trip without exposing pos2-chip's
// plot/PlotFile.hpp to other TUs.
std::vector<uint64_t> read_plot_file_fragments(std::string const& filename);

// Result of a `verify_plot_file` call.
//   trials                 — how many random challenges were tried
//   challenges_with_proof  — challenges that produced ≥ 1 proof
//   proofs_found           — total proofs summed across all trials
struct VerifyResult {
    size_t trials                = 0;
    size_t challenges_with_proof = 0;
    size_t proofs_found          = 0;
    size_t full_proofs_validated  = 0;
    std::vector<int> proof_gpu_devices;
    size_t cpu_candidate_searches = 0;
    std::vector<std::string> device_warnings;
    // The family ID includes the collection. Groups start at index zero,
    // whereas a raw plot can represent a single member at another index.
    std::array<uint8_t, 32> member_zero_id{};
    uint16_t first_member = 0, member_count = 1;
};

struct VerifyDevices {
    std::vector<int> gpu_ids;
    bool allow_cpu = true;
};

// Samples quality chains. With full=true, solve and validate a full proof for
// every returned chain; a chain without a valid full proof throws. Cancellation
// returns the results of the fully verified trials so far.
VerifyResult verify_plot_file(std::string const& filename, size_t n_trials, bool full = false,
    VerifyDevices const& devices = {});

// Check a complete ordinary v2 group's header, payload bounds and canonical
// chunk index without reading quality chains or reconstructing full proofs.
// Does not check an expected identity or certify compressed payloads. Run inside
// the worker's OS memory/CPU/time caps; success is not a full-proof result.
void check_plot_file_structure_bounded(std::string const& filename, uint64_t memory_bytes,
    std::function<void()> const& check_cancelled = {});

// Production smoke validation is separate from verify's all-returned-chain
// semantics. Each fresh challenge contributes at most one uniformly selected
// full reconstruction. full_proofs is both the required positive sample count
// and the maximum number of solver calls: a selected invalid chain fails.
// Exhaustion, cancellation and empty samples fail; this does not certify every
// member or compressed payload. Run inside the worker's OS RAM/CPU/time caps.
// A positive cpu_threads also bounds the solver's internal thread fanout.
struct BoundedVerifyBudget
{
    size_t max_challenges = 0, full_proofs = 0;
};
VerifyResult verify_plot_file_bounded(std::string const& filename, BoundedVerifyBudget const& budget,
    uint64_t memory_bytes, std::function<void()> const& check_cancelled = {}, unsigned cpu_threads = 0);

// Read-only reference-reader observations. Call only inside the calibration
// worker's OS memory cap and deadline: Chainer's search is data-dependent.
struct ReaderCalibrationPhase
{
    uint64_t calls = 0, wall_ns = 0, cpu_ns = 0, max_wall_ns = 0, max_cpu_ns = 0;
    uint64_t logical_requested_bytes = 0;
    bool cpu_measured = true;
};
struct ReaderCalibrationLatency
{
    uint64_t p50_ns = 0, p95_ns = 0, p99_ns = 0, max_ns = 0;
};
struct ReaderCalibrationResult
{
    uint8_t k = 0, strength = 0;
    uint16_t members = 0;
    uint64_t chunks = 0, index_bytes = 0, largest_chunk_bytes = 0;
    uint64_t samples = 0, quality_chains = 0, logical_lookup_bytes = 0, storage_bytes = 0;
    ReaderCalibrationPhase index_probe, fresh_open, first_lookup, retained_lookup, distinct_lookup, storage_reads;
    ReaderCalibrationLatency fresh_latency, distinct_latency;
};
ReaderCalibrationResult calibrate_plot_reader(std::string const& filename, uint64_t samples,
    uint64_t memory_bytes, std::function<void()> const& check_cancelled);

} // namespace pos2gpu
