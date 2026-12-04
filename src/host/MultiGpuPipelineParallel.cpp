// MultiGpuPipelineParallel.cpp — Phase 2.1c/d orchestrator. See header.

#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/MultiGpuPipelineParallel.hpp"

#include "gpu/SyclBackend.hpp"
#include "gpu/SyclAllocation.hpp"
#include "host/GpuBufferPool.hpp"   // host_pinned_reserve_check
#include "host/HostPinnedPool.hpp"
#include "host/Cancel.hpp"
#include "host/VramBudget.hpp"
#include "host/PoolSizing.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>

namespace pos2gpu {

namespace {

std::uint64_t default_vram_for_device(int id)
{
    auto const& devs = sycl_backend::usable_gpu_devices();
    if (id < 0 || static_cast<std::size_t>(id) >= devs.size()) {
        throw std::runtime_error(
            "select_pipeline_devices: device id " + std::to_string(id) +
            " out of range (have " + std::to_string(devs.size()) + " GPUs)");
    }
    return devs[id].get_info<sycl::info::device::global_mem_size>();
}

// Heaviness order for N stages — the stage at index 0 of the returned
// vector is the heaviest (gets the largest-VRAM device); index N-1 is
// the lightest. Estimates without per-stage VRAM-peak measurement:
//   N=2: stage 0 (Xs+T1+T2) > stage 1 (T3+Frag) — Xs candidate stream
//        + CUB radix scratch dominate stage 0 in every tier.
//   N=3: stage 1 (T2 match+sort) > stage 0 (Xs+T1) > stage 2 (T3+Frag)
//        — T2 holds cap-sized device output AND CUB sort scratch
//        concurrently; Xs+T1 alone is lighter; T3+Frag is the
//        smallest.
// Update once per-stage VRAM peaks are measured.
std::vector<int> stage_heaviness_order(int N)
{
    if (N == 2) return {0, 1};
    if (N == 3) return {1, 0, 2};
    throw std::runtime_error(
        "select_pipeline_devices: heaviness order undefined for N=" +
        std::to_string(N) + " (only 2 and 3 are implemented)");
}

PipelineDeviceAssignment assign_pipeline_devices(
    std::vector<int> const&                  device_ids,
    std::function<std::uint64_t(int)> const& vram_for_device,
    std::function<bool(size_t, int)> const&  stage_fits)
{
    int const N = static_cast<int>(device_ids.size());
    if (N != 2 && N != 3) {
        throw std::runtime_error(
            "select_pipeline_devices: device_ids.size() must be 2 or 3 (got " +
            std::to_string(N) + ")");
    }
    std::map<int, uint64_t> capacity;
    for (int id : device_ids) {
        if (id < 0) throw std::runtime_error(
            "select_pipeline_devices: device ids must be non-negative");
        capacity.emplace(id, vram_for_device(id));
    }

    PipelineDeviceAssignment out;
    out.dev_ids = device_ids;
    auto vram_rank = device_ids;
    std::stable_sort(vram_rank.begin(), vram_rank.end(),
        [&](int a, int b) { return capacity.at(a) > capacity.at(b); });
    if (capacity.at(vram_rank.front()) != capacity.at(vram_rank.back())) {
        auto const heaviness = stage_heaviness_order(N);
        for (int r = 0; r < N; ++r) out.dev_ids[heaviness[r]] = vram_rank[r];
    }
    if (stage_fits) {
        auto fits = [&](std::vector<int> const& order) {
            for (size_t s = 0; s < order.size(); ++s)
                if (!stage_fits(s, order[s])) return false;
            return true;
        };
        if (!fits(out.dev_ids)) {
            auto candidate = device_ids;
            std::sort(candidate.begin(), candidate.end());
            do {
                if (!fits(candidate)) continue;
                out.dev_ids = candidate;
                break;
            } while (std::next_permutation(candidate.begin(), candidate.end()));
            // If none fit, retain the original assignment. The executor reports
            // its resource failure through the usual per-row admission path.
        }
    }
    for (int id : out.dev_ids) out.dev_vram_bytes.push_back(capacity.at(id));
    out.reordered = out.dev_ids != device_ids;

    // Backward-compat scalar fields for N=2 callers + existing parity
    // tests. Left default-zero for N>2; new code reads dev_ids[].
    if (N == 2) {
        out.dev_first             = out.dev_ids[0];
        out.dev_second            = out.dev_ids[1];
        out.dev_first_vram_bytes  = out.dev_vram_bytes[0];
        out.dev_second_vram_bytes = out.dev_vram_bytes[1];
    }
    return out;
}

} // namespace

PipelineDeviceAssignment select_pipeline_devices(
    std::vector<int> const& device_ids, std::function<std::uint64_t(int)> const& vram_for_device)
{
    return assign_pipeline_devices(device_ids, vram_for_device, {});
}

PipelineDeviceAssignment select_pipeline_devices(std::vector<int> const& device_ids)
{
    return select_pipeline_devices(device_ids, default_vram_for_device);
}

namespace {

// Buffer set for the T2 boundary. Allocated on the orchestrator
// thread; both worker threads read/write through these pointers. The
// first device's queue is used for the malloc_host so the buffers
// land in a shared pinned-host pool — on CUDA that's portable across
// all devices in the same process by default.
//
// Portability caveat (Phase 2-A hypothesis): AdaptiveCpp's CUDA
// backend is *expected* to allocate with cudaHostAllocPortable so the
// host pages are mapped into every device context. Validated on Ada
// Lovelace (RTX 4000 Ada). Observed once on Ampere (2× A4000) the
// first plot segfaulted and left GPU 0 in nvidia-smi ERR! state — if
// future investigation confirms the cause is non-portable pinned
// memory on Ampere drivers, the fix is to either (a) interop with the
// CUDA backend to call cudaHostRegister with cudaHostRegisterPortable
// after allocation, or (b) allocate one buffer set per device and add
// a host-staging copy at the boundary. Neither is needed if the
// upstream allocator already passes the portable flag.
struct BoundaryBuffers {
    std::uint64_t* pinned_dst        = nullptr;
    std::uint64_t* h_meta            = nullptr;
    std::uint64_t* h_t2_meta         = nullptr;
    std::uint32_t* h_t2_xbits        = nullptr;
    std::uint32_t* h_keys_merged     = nullptr;
    sycl::queue*   alloc_queue       = nullptr;
    // When true, T2 metadata and xbits were allocated as device memory on the
    // *consumer* (stage 2) GPU via sycl::malloc_device, not as host
    // pinned. Stage 1's gather q.memcpy to these pointers becomes a
    // cross-device D2D — AdaptiveCpp's CUDA backend routes it via
    // cudaMemcpyPeerAsync, eliminating the H2D leg of the boundary
    // handoff. Keys stay host-pinned for Tiny's CPU scan. The same sycl::free
    // path works for both allocation kinds.
    bool peer_copy_active = false;
};

void free_boundary(BoundaryBuffers& b)
{
    if (!b.alloc_queue) return;
    if (b.pinned_dst)    sycl::free(b.pinned_dst,    *b.alloc_queue);
    if (b.h_meta)        sycl::free(b.h_meta,        *b.alloc_queue);
    if (b.h_t2_meta)     sycl::free(b.h_t2_meta,     *b.alloc_queue);
    if (b.h_t2_xbits)    sycl::free(b.h_t2_xbits,    *b.alloc_queue);
    if (b.h_keys_merged) sycl::free(b.h_keys_merged, *b.alloc_queue);
    b.pinned_dst = nullptr;
    b.h_meta = b.h_t2_meta = nullptr;
    b.h_t2_xbits = nullptr;
    b.h_keys_merged = nullptr;
}

// Live free memory already reflects resident peer buffers. An explicit cap
// bounds the whole worker and must account for those buffers independently.
uint64_t stage_free_bytes(uint64_t live_free, uint64_t resident_peer_bytes)
{
    auto const limit = plot_runtime_options().max_vram;
    return limit ? std::min<uint64_t>(live_free, limit - std::min<uint64_t>(limit, resident_peer_bytes)) : live_free;
}

uint64_t peer_boundary_bytes(uint64_t capacity, int depth)
{
    return uint64_t(depth) * capacity * (sizeof(uint64_t) + sizeof(uint32_t));
}

struct StageBudgetExceeded : InsufficientVramError {
    using InsufficientVramError::InsufficientVramError;
};
struct StageBoundaryAllocation : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check_stage_budget(uint64_t free, uint64_t peak, char const* message)
{
    auto const margin = vram_safety_margin();
    if (vram_fits(free, peak, margin)) return;
    StageBudgetExceeded error(message);
    error.required_bytes = vram_peak_with_margin(peak, margin);
    error.free_bytes = free;
    throw error;
}

void check_peer_buffer_budget(uint64_t boundary_bytes, uint64_t tier_peak)
{
    check_stage_budget(stage_free_bytes(query_device_memory().free_bytes, 0), boundary_bytes + tier_peak,
        "pipeline peer buffers plus tier and VRAM buffer do not fit; use --pipeline-peer-copy off or reduce depth");
}

} // namespace

PipelineDeviceAssignment select_pipeline_devices(
    std::vector<int> const& device_ids, int k, int strength, int depth,
    std::vector<PipelineStageTier> const& tiers)
{
    if (depth < 1 || (!tiers.empty() && tiers.size() != device_ids.size()))
        throw std::invalid_argument("invalid pipeline depth or stage tier count");
    validate_plot_parameters(k, strength);
    bool const peer_copy = plot_runtime_options().pipeline_peer_copy && device_ids.size() == 2;
    if (!peer_copy && (tiers.empty() || std::all_of(tiers.begin(), tiers.end(),
        [&](auto tier) { return tier == tiers.front(); })))
        return select_pipeline_devices(device_ids); // all stages have the same admission requirements

    int const section_bits = k < 28 ? 2 : k - 26;
    auto const peer = peer_copy ? peer_boundary_bytes(match_phase_capacity(k, section_bits), depth) : 0;
    struct Budget { uint64_t free, tiny, minimal; };
    std::map<int, Budget> budgets;
    auto fits = [&](size_t stage, int id) {
        auto [it, inserted] = budgets.try_emplace(id);
        if (inserted) {
            bind_current_device(id);
            // Sort scratch is backend-specific. Probe the same queue as the
            // stage will use when it checks admission after allocating buffers.
            it->second = {stage_free_bytes(query_device_memory().free_bytes, 0),
                streaming_tiny_peak_bytes(k, strength), streaming_minimal_peak_bytes(k, strength)};
        }
        auto const& b = it->second;
        auto const peak = tiers.empty() ? std::min(b.tiny, b.minimal) :
            tiers[stage] == PipelineStageTier::Tiny ? b.tiny : b.minimal;
        auto const resident = stage + 1 == device_ids.size() ? peer : 0;
        return vram_fits(b.free - std::min(b.free, resident), peak, vram_safety_margin());
    };
    return assign_pipeline_devices(device_ids, default_vram_for_device, fits);
}

PipelineParallelSplitResult run_pipeline_parallel_split(
    GpuPipelineConfig const&              cfg,
    std::vector<int> const&               device_ids,
    std::vector<PipelineStageTier> const& tiers)
{
    if (cfg.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
    validate_plot_parameters(cfg.k, cfg.strength);
    if (device_ids.size() != 2) {
        throw std::runtime_error(
            "run_pipeline_parallel_split: exactly 2 device ids required (got " +
            std::to_string(device_ids.size()) + "); N-stage in progress");
    }
    if (!tiers.empty() && tiers.size() != device_ids.size()) {
        throw std::runtime_error(
            "run_pipeline_parallel_split: tiers must be empty or match "
            "device_ids size");
    }
    int const device_first  = device_ids[0];
    int const device_second = device_ids[1];
    PipelineStageTier const tier_first =
        tiers.empty() ? PipelineStageTier::Tiny : tiers[0];
    PipelineStageTier const tier_second =
        tiers.empty() ? PipelineStageTier::Tiny : tiers[1];
    if (device_first < 0 || device_second < 0) {
        throw std::runtime_error(
            "run_pipeline_parallel_split: device ids must be non-negative");
    }

    int const num_section_bits = (cfg.k < 28) ? 2 : (cfg.k - 26);
    auto const cap = match_phase_capacity(cfg.k, num_section_bits);

    // Allocate the boundary buffers.
    //
    // Default path (--pipeline-peer-copy off): host-pinned on a
    // queue bound to device_first. bind_current_device(device_first)
    // makes sycl_backend::queue() lazily construct a queue rooted at
    // that device; the buffers land in its host-pinned pool, portable
    // to every device in the same process on CUDA.
    //
    // Peer-copy path (--pipeline-peer-copy on): T2 metadata and xbits
    // use device memory on device_second's queue. Stage 1's gather q.memcpy to these
    // pointers becomes cross-device D2D — AdaptiveCpp's CUDA backend
    // routes it through cudaMemcpyPeerAsync, eliminating the H2D leg
    // of the boundary handoff. Targets the T2-sort PCIe contention
    // that bloats stage 1's wall in pipelined batch.
    bool const peer_copy = pos2gpu::plot_runtime_options().pipeline_peer_copy;
    BoundaryBuffers buf;
    buf.peer_copy_active = peer_copy;
    {
        // When peer-copy is on, allocate everything via stage 2's queue
        // — host-pinned is portable across devices, so pinned_dst,
        // h_meta and h_keys_merged still work for host-side use. T2 metadata
        // and xbits become device memory on stage 2 (cross-device D2D
        // via AdaptiveCpp's peer-copy routing).
        int const alloc_dev = peer_copy ? device_second : device_first;
        bind_current_device(alloc_dev);
        sycl::queue& q = sycl_backend::queue();
        buf.alloc_queue = &q;
        if (peer_copy) {
            auto const peak = [&](PipelineStageTier tier) {
                return tier == PipelineStageTier::Tiny ? streaming_tiny_peak_bytes(cfg.k, cfg.strength) : streaming_minimal_peak_bytes(cfg.k, cfg.strength);
            };
            auto const required = device_first == device_second ? std::max(peak(tier_first), peak(tier_second)) : peak(tier_second);
            check_peer_buffer_budget(peer_boundary_bytes(cap, 1), required);
        }

        // pinned_dst, h_meta and h_keys_merged stay host-pinned regardless:
        // the host consumes the fragments, T1 merge and Tiny T3 key scan.
        // Charge the whole boundary set at once. Checking each allocation in
        // turn would let the first four land and fail only on the fifth, with
        // ~8 GiB at k=28 already committed and nothing to do but unwind.
        host_pinned_reserve_check(
            cap * (2 * sizeof(std::uint64_t) + sizeof(std::uint32_t)
                   + (peer_copy ? 0
                                : sizeof(std::uint64_t)
                                      + sizeof(std::uint32_t))),
            "pipeline-parallel stage boundary");

        buf.pinned_dst = static_cast<std::uint64_t*>(
            sycl_backend::malloc_host(cap * sizeof(std::uint64_t), q));
        buf.h_meta     = static_cast<std::uint64_t*>(
            sycl_backend::malloc_host(cap * sizeof(std::uint64_t), q));
        buf.h_keys_merged = static_cast<std::uint32_t*>(
            sycl_backend::malloc_host(cap * sizeof(std::uint32_t), q));

        if (peer_copy) {
            buf.h_t2_meta     = static_cast<std::uint64_t*>(
                sycl_backend::malloc_device(cap * sizeof(std::uint64_t), q));
            buf.h_t2_xbits    = static_cast<std::uint32_t*>(
                sycl_backend::malloc_device(cap * sizeof(std::uint32_t), q));
        } else {
            buf.h_t2_meta     = static_cast<std::uint64_t*>(
                sycl_backend::malloc_host(cap * sizeof(std::uint64_t), q));
            buf.h_t2_xbits    = static_cast<std::uint32_t*>(
                sycl_backend::malloc_host(cap * sizeof(std::uint32_t), q));
        }
        if (!buf.pinned_dst || !buf.h_meta || !buf.h_t2_meta ||
            !buf.h_t2_xbits || !buf.h_keys_merged)
        {
            free_boundary(buf);
            throw std::runtime_error(
                peer_copy
                ? "run_pipeline_parallel_split: boundary device alloc failed"
                : "run_pipeline_parallel_split: boundary pinned-host alloc failed");
        }
    }

    PipelineParallelSplitResult result;
    std::exception_ptr first_exc;
    std::exception_ptr second_exc;

    // First half on device_first.
    std::uint64_t t1_count_out = 0;
    std::uint64_t t2_count_out = 0;
    {
        std::thread t([&] {
            try {
                bind_current_device(device_first);
                StreamingPinnedScratch scratch{};
                scratch.tiny_mode          = (tier_first == PipelineStageTier::Tiny);
                scratch.t2_tile_count      = 8;
                scratch.gather_tile_count  = 4;
                scratch.h_meta             = buf.h_meta;
                scratch.h_t2_meta          = buf.h_t2_meta;
                scratch.h_t2_xbits         = buf.h_t2_xbits;
                scratch.h_keys_merged      = buf.h_keys_merged;
                scratch.stop_after_t2_sort = true;
                auto r = run_gpu_pipeline_streaming(
                    cfg, buf.pinned_dst, cap, scratch);
                t1_count_out = r.t1_count;
                t2_count_out = r.t2_count;
            } catch (...) {
                first_exc = std::current_exception();
            }
        });
        t.join();
    }
    if (first_exc) {
        free_boundary(buf);
        std::rethrow_exception(first_exc);
    }

    // Second half on device_second. The host-pinned boundary buffers
    // are accessible from any CUDA context in the process, so the
    // second device reads + writes them directly.
    {
        std::thread t([&] {
            try {
                bind_current_device(device_second);
                StreamingPinnedScratch scratch{};
                scratch.tiny_mode          = (tier_second == PipelineStageTier::Tiny);
                scratch.t2_tile_count     = 8;
                scratch.gather_tile_count = 4;
                scratch.h_meta            = buf.h_meta;
                scratch.h_t2_meta         = buf.h_t2_meta;
                scratch.h_t2_xbits        = buf.h_t2_xbits;
                scratch.h_keys_merged     = buf.h_keys_merged;
                scratch.start_at_t3_match = true;
                scratch.t1_count_in       = t1_count_out;
                scratch.t2_count_in       = t2_count_out;
                auto r = run_gpu_pipeline_streaming(
                    cfg, buf.pinned_dst, cap, scratch);
                auto frags = r.fragments();
                result.fragments_storage.assign(frags.begin(), frags.end());
                result.t1_count = r.t1_count;
                result.t2_count = r.t2_count;
                result.t3_count = r.t3_count;
            } catch (...) {
                second_exc = std::current_exception();
            }
        });
        t.join();
    }
    if (second_exc) {
        free_boundary(buf);
        std::rethrow_exception(second_exc);
    }

    free_boundary(buf);
    return result;
}

namespace {

// Bounded slot channel for handoff between stage 1 and stage 2.
// stage1 sends `slot_index` after writing into bufs[slot]. stage2
// receives slot_index and reads from bufs[slot]. After stage2
// finishes with bufs[slot], it releases the slot back via
// free_slot.send(slot).
class SlotChannel {
public:
    void send(int slot)
    {
        std::lock_guard<std::mutex> lk(m_);
        if (closed_) return;
        q_.push(slot);
        cv_.notify_one();
    }
    void close(bool discard = false)
    {
        std::lock_guard<std::mutex> lk(m_);
        closed_ = true;
        if (discard) q_ = {};
        cv_.notify_all();
    }
    // Returns -1 when channel is closed and empty.
    int recv()
    {
        std::unique_lock<std::mutex> lk(m_);
        while (!closed_ && q_.empty() && !cancel_requested())
            cv_.wait_for(lk, std::chrono::milliseconds(50));
        if (cancel_requested() || q_.empty()) return -1;
        int s = q_.front();
        q_.pop();
        return s;
    }

private:
    std::mutex              m_;
    std::condition_variable cv_;
    std::queue<int>         q_;
    bool                    closed_ = false;
};

} // namespace

std::vector<PipelineParallelSplitResult> run_pipeline_parallel_batch(
    std::vector<GpuPipelineConfig> const& cfgs,
    std::vector<int> const&               device_ids,
    int                                   depth,
    std::vector<PipelineStageTier> const& tiers,
    PipelineBatchPlotCallback             on_plot_complete,
    PipelineReadyCallback                 on_ready,
    std::vector<PipelineStageStats>*      stage_stats,
    std::function<void(int, std::exception const&)> on_plot_error,
    std::function<bool()>                 stop_claiming)
try
{
    if (cfgs.empty()) return {};
    if (depth < 1) depth = 1;
    if (depth > static_cast<int>(cfgs.size())) {
        depth = static_cast<int>(cfgs.size());
    }
    int const N = static_cast<int>(device_ids.size());
    if (N != 2 && N != 3) {
        throw std::runtime_error(
            "run_pipeline_parallel_batch: device_ids.size() must be 2 (T2-sort "
            "split) or 3 (T1-sort + T2-sort split); got " + std::to_string(N));
    }
    if (!tiers.empty() && tiers.size() != device_ids.size()) {
        throw std::runtime_error(
            "run_pipeline_parallel_batch: tiers must be empty or match "
            "device_ids size");
    }
    for (int id : device_ids) {
        if (id < 0) throw std::runtime_error(
            "run_pipeline_parallel_batch: device ids must be non-negative");
    }

    // Validate cfgs are uniform on cap-relevant fields. Each plot
    // re-uses the same boundary slots; cap must be the same.
    int const k0 = cfgs[0].k;
    int max_strength = cfgs[0].strength;
    for (auto const& c : cfgs) {
        if (c.k != k0) {
            throw std::runtime_error(
                "run_pipeline_parallel_batch: heterogeneous k across "
                "entries is not supported (would require per-slot caps)");
        }
        if (c.testnet) throw std::invalid_argument("PoS2 1.0 removes testnet-specific plots");
        validate_plot_parameters(c.k, c.strength);
        max_strength = std::max(max_strength, c.strength);
    }

    int const num_section_bits = (k0 < 28) ? 2 : (k0 - 26);
    auto const cap = match_phase_capacity(k0, num_section_bits);

    // Per-stage role (which streaming-pipeline phase boundary to use).
    // N=2 (one boundary, T2-sort): stage 0 = Xs+T1+T2, stage 1 = T3+Frag.
    // N=3 (two boundaries): stage 0 = Xs+T1, stage 1 = T2 match+sort,
    //                       stage 2 = T3+Frag.
    struct StageRole {
        int               device_id          = -1;
        std::uint64_t     vram_bytes         = 0;
        PipelineStageTier tier               = PipelineStageTier::Tiny;
        bool              stop_after_t1_sort = false;
        bool              stop_after_t2_sort = false;
        bool              start_at_t2_match  = false;
        bool              start_at_t3_match  = false;
        bool              t3_sort_full_cap   = false;
    };
    std::vector<StageRole> roles(N);
    // Look up each staged device's VRAM up-front. Used to gate the
    // Phase 2.5a t3_sort_full_cap optimisation on the final stage.
    auto const& sycl_devs = sycl_backend::usable_gpu_devices();
    for (int i = 0; i < N; ++i) {
        roles[i].device_id = device_ids[i];
        roles[i].tier      = tiers.empty() ? PipelineStageTier::Tiny : tiers[i];
        roles[i].vram_bytes =
            (device_ids[i] >= 0 &&
             static_cast<std::size_t>(device_ids[i]) < sycl_devs.size())
            ? sycl_devs[device_ids[i]].get_info<sycl::info::device::global_mem_size>()
            : 0;
    }
    if (N == 2) {
        roles[0].stop_after_t2_sort = true;
        roles[1].start_at_t3_match  = true;
    } else { // N == 3
        roles[0].stop_after_t1_sort = true;
        roles[1].start_at_t2_match  = true;
        roles[1].stop_after_t2_sort = true;
        roles[2].start_at_t3_match  = true;
    }

    // Allocate `depth` boundary buffer sets. Default path: host-pinned
    // on stage-0's queue (portable on CUDA). Peer-copy path
    // (--pipeline-peer-copy on, N=2 only for now): T2 metadata and xbits
    // use device memory on the *consumer* stage's queue — stage 1's gather q.memcpy to
    // these pointers becomes cross-device D2D via AdaptiveCpp's
    // cudaMemcpyPeerAsync routing. N=3+ stays on host-pinned (each
    // boundary's consumer differs; per-boundary allocation is a
    // follow-up).
    bool const peer_copy = pos2gpu::plot_runtime_options().pipeline_peer_copy && (N == 2);
    int const alloc_stage = peer_copy ? (N - 1) : 0;
    bind_current_device(roles[alloc_stage].device_id);
    sycl::queue& alloc_q = sycl_backend::queue();
    std::vector<BoundaryBuffers> bufs(depth);
    struct BoundaryGuard {
        std::vector<BoundaryBuffers>& buffers;
        ~BoundaryGuard() { for (auto& b : buffers) free_boundary(b); }
    } boundary_guard{bufs};
    uint64_t const peer_bytes = peer_copy ? peer_boundary_bytes(cap, depth) : 0;
    if (peer_copy) {
        auto const tiny = streaming_tiny_peak_bytes(k0, max_strength), minimal = streaming_minimal_peak_bytes(k0, max_strength);
        auto const peak = tiers.empty() ? std::min(tiny, minimal) :
            tiers.back() == PipelineStageTier::Tiny ? tiny : minimal;
        check_peer_buffer_budget(peer_bytes, peak);
    }
    // pinned_dst, h_meta and h_keys_merged are always host-pinned: Tiny
    // scans the sorted T2 keys on the CPU. With peer_copy, T2 metadata and
    // xbits use consumer-device memory and cross-device D2D copies.
    // Charge each allocation to host RAM or VRAM according to its location.
    auto allocate = [&](size_t bytes, bool on_device, char const* name) -> void* {
        if (!on_device) {
            try { host_pinned_reserve_check(bytes, name); }
            catch (std::runtime_error const& e) { throw StageBoundaryAllocation(e.what()); }
        }
        std::string detail = "out of memory";
        try {
            void* ptr = on_device ? sycl_backend::malloc_device(bytes, alloc_q) : sycl_backend::malloc_host(bytes, alloc_q);
            if (ptr) return ptr;
        } catch (sycl::exception const& e) {
            if (is_gpu_device_loss(e.what()) ||
                (e.code() != sycl::make_error_code(sycl::errc::memory_allocation) && !is_gpu_allocation_error(e.what()))) throw;
            detail = e.what();
        }
        // A null allocation can accompany an asynchronous device fault. Only
        // an actual resource refusal is recoverable by changing plot shape.
        sycl_backend::finish_queue(alloc_q);
        clear_worker_allocation_error();
        check_gpu_output();
        throw StageBoundaryAllocation(std::string(name) + " allocation failed: " + detail);
    };
    for (auto& buf : bufs) {
        buf.alloc_queue = &alloc_q;
        buf.peer_copy_active = peer_copy;
        buf.pinned_dst = static_cast<uint64_t*>(allocate(cap * sizeof(uint64_t), false, "stage pinned output"));
        buf.h_meta = static_cast<uint64_t*>(allocate(cap * sizeof(uint64_t), false, "stage pinned metadata"));
        buf.h_t2_meta = static_cast<uint64_t*>(allocate(cap * sizeof(uint64_t), peer_copy, "stage boundary metadata"));
        buf.h_t2_xbits = static_cast<uint32_t*>(allocate(cap * sizeof(uint32_t), peer_copy, "stage boundary xbits"));
        buf.h_keys_merged = static_cast<uint32_t*>(allocate(cap * sizeof(uint32_t), false, "stage boundary keys"));
    }

    // Per-slot counts that downstream stages need (echoed forward).
    struct SlotState {
        std::uint64_t t1_count = 0;
        std::uint64_t t2_count = 0;
        int           cfg_idx  = -1;
    };
    std::vector<SlotState> slot_state(depth);

    // Channel topology: channels[0] = free slots (recycled by the last
    // stage). channels[i] for 1 <= i <= N-1 = ready slots between stage
    // i-1 and stage i. SlotChannel has std::mutex so it's non-movable;
    // store via unique_ptr to keep references stable.
    std::vector<std::unique_ptr<SlotChannel>> channels(N);
    for (int i = 0; i < N; ++i) channels[i] = std::make_unique<SlotChannel>();

    std::vector<PipelineParallelSplitResult> results(cfgs.size());
    std::vector<std::exception_ptr> excs(N);

    // Per-stage wall accounting. Each stage is exactly one thread, so these are
    // written by one writer and read only after the join — no atomics.
    std::vector<PipelineStageStats> stats(N);
    for (int s = 0; s < N; ++s) {
        stats[static_cast<std::size_t>(s)].stage     = s;
        stats[static_cast<std::size_t>(s)].device_id = roles[s].device_id;
    }

    // Readiness latch. The LAST stage to finish binding + building its pool is
    // when the rig can actually start plotting; that is the instant the bench
    // wants as its epoch, not the moment this function was called.
    std::atomic<int> ready_count{0};

    using clock = std::chrono::steady_clock;
    auto since = [](clock::time_point t0) {
        return std::chrono::duration<double>(clock::now() - t0).count();
    };

    std::vector<std::thread> stage_threads;
    stage_threads.reserve(N);
    try {
    for (int s = 0; s < N; ++s) {
        stage_threads.emplace_back([&, s] {
            auto& st = stats[static_cast<std::size_t>(s)];
            try {
                bind_current_device(roles[s].device_id);
                auto const free = stage_free_bytes(query_device_memory().free_bytes,
                    roles[s].device_id == roles[alloc_stage].device_id ? peer_bytes : 0);
                auto const buffer = vram_safety_margin();
                auto const minimal = streaming_minimal_peak_bytes(k0, max_strength);
                if (tiers.empty()) {
                    roles[s].tier = vram_fits(free, minimal, buffer)
                        ? PipelineStageTier::Minimal : PipelineStageTier::Tiny;
                }
                auto const peak = roles[s].tier == PipelineStageTier::Minimal
                    ? minimal : streaming_tiny_peak_bytes(k0, max_strength);
                check_stage_budget(free, peak, "pipeline stage tier plus VRAM buffer exceeds free memory");
                roles[s].t3_sort_full_cap = s == N - 1 &&
                    roles[s].tier == PipelineStageTier::Minimal &&
                    vram_fits(free, streaming_peak_bytes(k0, max_strength), buffer);

                // Per-thread host-pinned pool: amortises per-plot allocs
                // (h_t1_mi, h_t2_mi, h_t3, h_keys_merged, h_merged_vals)
                // across all plots this thread handles.
                HostPinnedPool stage_pool;

                // Device + pool are up on THIS stage. When the last stage gets
                // here the rig is warm; tell the caller so it can stamp its
                // measurement epoch after setup rather than before it.
                if (ready_count.fetch_add(1, std::memory_order_acq_rel) == N - 1) {
                    if (on_ready) on_ready();
                    // No row may start until every stage admits the shape.
                    for (int i = 0; i < depth; ++i) channels[0]->send(i);
                }

                bool const is_first = (s == 0);
                bool const is_last  = (s == N - 1);
                std::size_t plot_idx = 0;

                for (;;) {
                    // Starved: nothing upstream has handed us. On the first
                    // stage this is the free-slot channel, so it means the
                    // pipeline is full — which is backpressure, not starvation.
                    // Reported as starved either way; the first stage's number
                    // is read as "how long I waited for a slot to free up".
                    auto const t_recv = clock::now();
                    int const slot = channels[s]->recv();
                    st.starved_seconds += since(t_recv);
                    if (slot < 0) break;

                    int cfg_idx;
                    if (is_first) {
                        if (plot_idx >= cfgs.size() || (stop_claiming && stop_claiming())) break;
                        cfg_idx = static_cast<int>(plot_idx++);
                    } else {
                        cfg_idx = slot_state[slot].cfg_idx;
                    }

                    StreamingPinnedScratch sc{};
                    sc.tiny_mode          = (roles[s].tier == PipelineStageTier::Tiny);
                    sc.t2_tile_count      = 8;
                    sc.gather_tile_count  = 4;
                    sc.h_meta             = bufs[slot].h_meta;
                    sc.h_t2_meta          = bufs[slot].h_t2_meta;
                    sc.h_t2_xbits         = bufs[slot].h_t2_xbits;
                    sc.h_keys_merged      = bufs[slot].h_keys_merged;
                    sc.stop_after_t1_sort = roles[s].stop_after_t1_sort;
                    sc.stop_after_t2_sort = roles[s].stop_after_t2_sort;
                    sc.start_at_t2_match  = roles[s].start_at_t2_match;
                    sc.start_at_t3_match  = roles[s].start_at_t3_match;
                    sc.t3_sort_full_cap   = roles[s].t3_sort_full_cap;
                    sc.t1_count_in        = slot_state[slot].t1_count;
                    sc.t2_count_in        = slot_state[slot].t2_count;
                    sc.pool               = &stage_pool;

                    // Busy: this stage's own GPU work. The bottleneck stage is
                    // the one whose busy time approaches the whole run's wall.
                    auto const t_busy = clock::now();
                    GpuPipelineResult r;
                    try {
                        r = run_gpu_pipeline_streaming(cfgs[cfg_idx], bufs[slot].pinned_dst, cap, sc);
                    } catch (std::exception const& e) {
                        if (!on_plot_error || async_error_count() || is_gpu_device_loss(e.what())) throw;
                        on_plot_error(cfg_idx, e);
                        channels[0]->send(slot);
                        continue;
                    }
                    st.busy_seconds += since(t_busy);
                    ++st.plots;

                    if (is_first) {
                        slot_state[slot].cfg_idx = cfg_idx;
                    }
                    if (!is_last) {
                        // Echo forward — the streaming pipeline copies
                        // input counts back into result when relevant
                        // (start_at_*) and writes new counts otherwise.
                        slot_state[slot].t1_count = r.t1_count;
                        slot_state[slot].t2_count = r.t2_count;
                        // Blocked: downstream has no free slot, so it is slower
                        // than we are and we are waiting on it. A large number
                        // here means the bottleneck is BELOW this stage.
                        auto const t_send = clock::now();
                        channels[s + 1]->send(slot);
                        st.blocked_seconds += since(t_send);
                    } else {
                        // Final stage: capture fragments + recycle slot.
                        auto frags = r.fragments();
                        results[cfg_idx].fragments_storage.assign(
                            frags.begin(), frags.end());
                        results[cfg_idx].t1_count = r.t1_count;
                        results[cfg_idx].t2_count = r.t2_count;
                        results[cfg_idx].t3_count = r.t3_count;
                        // Phase 2.1f: signal completion so the caller's
                        // writer thread (if any) can overlap FSE+disk
                        // with subsequent plots' GPU work. Move the
                        // result into the callback to avoid a ~240 MB
                        // fragments copy at k=28 — the orchestrator's
                        // returned results[cfg_idx] is left hollow,
                        // which is documented contract for callers
                        // that wire a callback.
                        if (on_plot_complete) {
                            on_plot_complete(cfg_idx,
                                             std::move(results[cfg_idx]));
                        }
                        channels[0]->send(slot);
                    }
                }
            } catch (...) {
                excs[s] = std::current_exception();
                // Wake upstream too, including the recycled-slot channel.
                for (auto& channel : channels) channel->close(true);
            }
            // Close downstream so the next stage can drain and exit.
            // A normal close drains queued slots; failure discards them above.
            if (s + 1 < N) {
                channels[s + 1]->close();
            }
        });
    }

    } catch (...) {
        for (auto& channel : channels) channel->close(true);
        for (auto& t : stage_threads) t.join();
        throw;
    }

    for (auto& t : stage_threads) t.join();

    // Publish before rethrowing: a stage that threw is exactly when the caller
    // most wants to see where the wall went.
    if (stage_stats) *stage_stats = stats;

    std::exception_ptr admission;
    for (auto& e : excs) if (e) {
        try { std::rethrow_exception(e); }
        catch (StageBudgetExceeded const&) { admission = e; }
    }
    if (admission) std::rethrow_exception(admission);
    return results;
}
catch (std::exception const& e)
{
    if (!on_plot_error || !(dynamic_cast<StageBudgetExceeded const*>(&e) || dynamic_cast<StageBoundaryAllocation const*>(&e))) throw;
    for (size_t i = 0; i < cfgs.size() && !cancel_requested() && !(stop_claiming && stop_claiming()); ++i)
        on_plot_error(static_cast<int>(i), e);
    return std::vector<PipelineParallelSplitResult>(cfgs.size());
}

} // namespace pos2gpu
