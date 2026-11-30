// MultiGpuPipelineParallel.cpp — Phase 2.1c/d orchestrator. See header.

#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/MultiGpuPipelineParallel.hpp"

#include "gpu/CudaError.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/HostMemory.hpp"
#include "host/Cancel.hpp"
#include "host/VramBudget.hpp"
#include "host/PoolSizing.hpp"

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
#include <type_traits>

namespace pos2gpu {

void initialize_aes_tables();

namespace {

std::uint64_t default_vram_for_device(int id)
{
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props, id), "query pipeline device");
    return props.totalGlobalMem;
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

// Each slot stays with one plot until the final stage copies its output.
struct BoundaryBuffers {
    uint64_t* output = nullptr;
    uint64_t* meta = nullptr;
    uint32_t* keys = nullptr;
    uint32_t* xbits = nullptr;
    uint64_t* peer_meta = nullptr;
    uint32_t* peer_xbits = nullptr;
};

void free_boundary(BoundaryBuffers& slot)
{
    if (slot.output)     (void)cudaFreeHost(slot.output);
    if (slot.meta)       (void)cudaFreeHost(slot.meta);
    if (slot.keys)       (void)cudaFreeHost(slot.keys);
    if (slot.xbits)      (void)cudaFreeHost(slot.xbits);
    if (slot.peer_meta)  (void)cudaFree(slot.peer_meta);
    if (slot.peer_xbits) (void)cudaFree(slot.peer_xbits);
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
            it->second = {stage_free_bytes(query_device_memory().free_bytes, 0),
                streaming_base_peak_bytes(k, StreamingTier::Tiny, strength), streaming_base_peak_bytes(k, StreamingTier::Minimal, strength)};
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
    GpuPipelineConfig const& cfg, std::vector<int> const& device_ids,
    std::vector<PipelineStageTier> const& tiers)
{
    if (device_ids.size() != 2)
        throw std::invalid_argument("run_pipeline_parallel_split requires two device ids");
    auto results = run_pipeline_parallel_batch({cfg}, device_ids, 1, tiers);
    return std::move(results.front());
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
        PipelineStageTier tier               = PipelineStageTier::Tiny;
        bool              stop_after_t1_sort = false;
        bool              stop_after_t2_sort = false;
        bool              start_at_t2_match  = false;
        bool              start_at_t3_match  = false;
    };
    std::vector<StageRole> roles(N);
    for (int i = 0; i < N; ++i) {
        roles[i].device_id = device_ids[i];
        roles[i].tier = tiers.empty() ? PipelineStageTier::Tiny : tiers[i];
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

    // AES constant memory belongs to the physical device. Initialize each
    // adapter before any stage starts using it, including repeated virtual ids.
    for (size_t i = 0; i < device_ids.size(); ++i) {
        if (std::find(device_ids.begin(), device_ids.begin() + i, device_ids[i]) == device_ids.begin() + i) {
            bind_current_device(device_ids[i]);
            initialize_aes_tables();
        }
    }

    // Host columns and output use portable pinned memory. For a direct
    // two-stage T2 handoff the receiver owns two additional device columns.
    bool const peer_copy = plot_runtime_options().pipeline_peer_copy && N == 2;
    int const alloc_stage = peer_copy ? N - 1 : 0;
    bind_current_device(roles[alloc_stage].device_id);
    std::vector<BoundaryBuffers> bufs(depth);
    struct BoundaryGuard {
        std::vector<BoundaryBuffers>& buffers;
        ~BoundaryGuard() { for (auto& b : buffers) free_boundary(b); }
    } boundary_guard{bufs};
    uint64_t const peer_bytes = peer_copy ? peer_boundary_bytes(cap, depth) : 0;
    if (peer_copy) {
        if (device_ids.front() != device_ids.back()) {
            int can_access = 0;
            check_cuda(cudaDeviceCanAccessPeer(&can_access, device_ids.front(), device_ids.back()), "query pipeline peer access");
            if (!can_access)
                throw std::runtime_error("pipeline devices lack direct peer access; use --pipeline-peer-copy off");
        }
        auto const tiny = streaming_base_peak_bytes(k0, StreamingTier::Tiny, max_strength);
        auto const minimal = streaming_base_peak_bytes(k0, StreamingTier::Minimal, max_strength);
        auto const peak = tiers.empty() ? std::min(tiny, minimal) :
            tiers.back() == PipelineStageTier::Tiny ? tiny : minimal;
        check_peer_buffer_budget(peer_bytes, peak);
    }

    auto allocate = [&](auto*& ptr, size_t count, bool on_device, char const* name) {
        auto const bytes = count * sizeof(*ptr);
        if (!on_device) {
            auto const memory = group_grow::profile_detail::memory_bound();
            if (memory.observed && !vram_fits(memory.available, bytes, streaming_host_reserve()))
                throw StageBoundaryAllocation(std::string(name) + " does not fit available host RAM and reserve");
        }
        void* storage = nullptr;
        auto const status = on_device ? cudaMalloc(&storage, bytes) : cudaHostAlloc(&storage, bytes, cudaHostAllocPortable);
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw StageBoundaryAllocation(std::string(name) + " allocation failed: " + cudaGetErrorString(status));
        }
        check_cuda(status, name);
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(storage);
    };
    for (auto& buf : bufs) {
        allocate(buf.output, cap, false, "stage pinned output");
        allocate(buf.meta, cap, false, "stage pinned metadata");
        allocate(buf.xbits, cap, false, "stage pinned xbits");
        allocate(buf.keys, cap, false, "stage pinned keys");
        if (peer_copy) {
            allocate(buf.peer_meta, cap, true, "stage peer metadata");
            allocate(buf.peer_xbits, cap, true, "stage peer xbits");
        }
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
                auto const minimal = streaming_base_peak_bytes(k0, StreamingTier::Minimal, max_strength);
                if (tiers.empty()) {
                    roles[s].tier = vram_fits(free, minimal, buffer)
                        ? PipelineStageTier::Minimal : PipelineStageTier::Tiny;
                }
                auto const peak = roles[s].tier == PipelineStageTier::Minimal
                    ? minimal : streaming_base_peak_bytes(k0, StreamingTier::Tiny, max_strength);
                check_stage_budget(free, peak, "pipeline stage tier plus VRAM buffer exceeds free memory");
                // Device binding and admission are complete on this stage. When the last stage gets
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
                    sc.t3_input_slice_count = 1 << num_section_bits;
                    sc.h_meta             = bufs[slot].meta;
                    sc.h_t2_xbits         = bufs[slot].xbits;
                    sc.h_keys_merged      = bufs[slot].keys;
                    sc.stop_after_t1_sort = roles[s].stop_after_t1_sort;
                    sc.stop_after_t2_sort = roles[s].stop_after_t2_sort;
                    sc.start_at_t2_match  = roles[s].start_at_t2_match;
                    sc.start_at_t3_match  = roles[s].start_at_t3_match;
                    if (peer_copy) {
                        sc.peer_device = device_ids.back();
                        sc.peer_t2_meta = bufs[slot].peer_meta;
                        sc.peer_t2_xbits = bufs[slot].peer_xbits;
                    }
                    sc.t1_count_in        = slot_state[slot].t1_count;
                    sc.t2_count_in        = slot_state[slot].t2_count;
                    sc.device_limit       = free;
                    sc.use_shared_device_pool = false; // stages may run concurrently on a repeated id
                    if (is_first) {
                        slot_state[slot] = {};
                        sc.t1_count_in = sc.t2_count_in = 0;
                    }

                    // Busy: this stage's own GPU work. The bottleneck stage is
                    // the one whose busy time approaches the whole run's wall.
                    auto const t_busy = clock::now();
                    GpuPipelineResult r;
                    try {
                        r = run_gpu_pipeline_streaming(cfgs[cfg_idx], bufs[slot].output, cap, sc);
                    } catch (std::exception const& e) {
                        if (!on_plot_error) throw;
                        if (auto const* error = dynamic_cast<CudaError const*>(&e)) {
                            if (error->code != cudaErrorMemoryAllocation) throw;
                            (void)cudaGetLastError();
                        }
                        check_cuda(cudaStreamSynchronize(nullptr), "drain failed pipeline stage");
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
