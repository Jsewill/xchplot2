#include "host/PlotRuntimeOptions.hpp"
// Real coordinator, fake GPU execution. A timeout turns a deadlock into failure.
#undef NDEBUG
#include "host/MultiGpuPipelineParallel.hpp"
#include "host/MultiGpuShardBufferPool.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/HostPinnedPool.hpp"
#include "gpu/TwoPhaseScratch.hpp"
#include "host/Cancel.hpp"
#include "host/VramBudget.hpp"
#include "host/PoolSizing.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <thread>

namespace {
thread_local int device = 0;
int failing_device = -1;
uint64_t free_vram = 8ULL << 30;
std::atomic<int> calls{0};
bool deny_host_reserve = false;
bool device_boundary = false;
bool consumer_tiny = false, consumer_full_sort = false;

void failed_native_frees()
{
    using namespace pos2gpu;
    sycl::queue q;
    GpuCleanupCharges retained;
    ObserveGpuCleanup observe(retained);
    {
        HostPinnedPool pool;
        sycl::fail_free = pool.acquire("grown", 64, q);
        try { pool.acquire("grown", 128, q); assert(false); } catch (sycl::exception const&) {}
        assert(!pool.live_bytes() && retained.host == 64);
        sycl::fail_free = pool.acquire("teardown", 128, q);
        pool.acquire("healthy", 256, q);
    }
    assert(retained.host == 192 && sycl::allocations.empty());
    using namespace sycl_backend;
    set_twophase_budget(q, 812);
    auto* scratch = acquire_twophase_scratch(q, 100);
    assert(scratch);
    sycl::fail_free = scratch->d_cand_l;
    try { set_twophase_budget(q, 0); assert(false); } catch (sycl::exception const&) {}
    assert(!scratch->d_cand_l && retained.device == 400);
    sycl::fail_free = scratch->d_cand_count;
    retire_worker_twophase_scratch(q);
    release_twophase_scratch(q); // The queue owner can still run after worker teardown.
    assert(retained.device == 408 && sycl::allocations.empty() && twophase_map().find(&q) == twophase_map().end());

    try {
        HostPinnedPool pool;
        pool.acquire("synchronous loss", 256, q);
        throw sycl::exception("lost device before worker exception handler");
    } catch (sycl::exception const&) {}
    assert(retained.host == 192 && retained.unwinding_host == 256);
    retained.confirm_loss();
    {
        HostPinnedPool pool;
        pool.acquire("async return", 32, q);
    }
    assert(retained.host == 480 && sycl::allocations.empty());
}

void shard_pool_failures()
{
    sycl::queue q;
    for (int kind : {0, 1, 2}) {
        for (int failure : {0, 1, 2}) {
            if (failure == 0 && kind != 2) continue; // reserve check is host-only
            for (bool retry : {false, true}) {
                pos2gpu::ShardBufferPool pool(&q);
                auto acquire = [&](size_t count) -> uint64_t* {
                    if (kind == 0) return pool.ensure<uint64_t>("scratch", count);
                    if (kind == 1) return static_cast<uint64_t*>(pool.ensure_bytes("scratch", count * sizeof(uint64_t)));
                    return pool.ensure_host<uint64_t>("scratch", count);
                };
                acquire(8)[0] = 42;
                assert(pool.total_bytes() == 8 * sizeof(uint64_t));
                deny_host_reserve = failure == 0;
                sycl::fail_allocation = failure == 1 ? sycl::allocation_failure::null :
                    failure == 2 ? sycl::allocation_failure::exception : sycl::allocation_failure::none;
                bool threw = false;
                try { acquire(16); }
                catch (std::runtime_error const&) { threw = true; }
                deny_host_reserve = false;
                sycl::fail_allocation = sycl::allocation_failure::none;
                assert(threw && pool.total_bytes() == 0);
                if (retry) {
                    auto* next = acquire(8);
                    next[0] = 43;
                    assert(acquire(4) == next && next[0] == 43);
                    assert(pool.total_bytes() == 8 * sizeof(uint64_t));
                }
            }
        }
    }
    assert(sycl::allocations.empty());
}
}
namespace pos2gpu {
void bind_current_device(int id) { device = id; }
void host_pinned_reserve_check(size_t, char const*)
{
    if (deny_host_reserve) throw std::runtime_error("injected host reserve denial");
}
DeviceMemInfo query_device_memory() { return {.free_bytes = free_vram, .total_bytes = 8ULL << 30}; }
size_t vram_safety_margin() { return 128ULL << 20; }
size_t streaming_peak_bytes(int k, int strength) { return streaming_base_peak_bytes(k, StreamingTier::Compact, strength); }
size_t streaming_minimal_peak_bytes(int k, int strength) { return streaming_base_peak_bytes(k, StreamingTier::Minimal, strength); }
size_t streaming_tiny_peak_bytes(int k, int strength) { return streaming_base_peak_bytes(k, StreamingTier::Tiny, strength); }
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const&, uint64_t* dst, size_t,
                                             StreamingPinnedScratch const& scratch)
{
    ++calls;
    if (device == failing_device) throw std::runtime_error("injected stage failure");
    assert(!sycl::is_device_allocation(scratch.h_keys_merged));
    assert(sycl::is_device_allocation(scratch.h_t2_meta) == device_boundary);
    assert(sycl::is_device_allocation(scratch.h_t2_xbits) == device_boundary);
    if (scratch.start_at_t3_match && device == 1) {
        consumer_tiny = scratch.tiny_mode;
        consumer_full_sort = scratch.t3_sort_full_cap;
    }
    dst[0] = 42;
    GpuPipelineResult r;
    r.external_fragments_ptr = dst; r.external_fragments_count = 1;
    r.t1_count = r.t2_count = r.t3_count = 1;
    return r;
}
}
int main(int argc, char** argv)
{
    using namespace pos2gpu;
    bool const peer_copy = argc == 2 && std::string_view(argv[1]) == "--peer-copy";
    pos2gpu::plot_runtime_options().pipeline_peer_copy = peer_copy;
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds{15});
        std::_Exit(1);
    }).detach();
    failed_native_frees();
    shard_pool_failures();
    std::vector<GpuPipelineConfig> configs(5);
    for (auto& c : configs) c.k = 18;
    for (auto devices : {std::vector<int>{0, 1}, std::vector<int>{0, 1, 2}}) {
        device_boundary = peer_copy && devices.size() == 2;
        for (int fail = -1; fail < static_cast<int>(devices.size()); ++fail) {
            reset_cancel_for_tests(); failing_device = fail; calls = 0;
            bool threw = false;
            try {
                auto r = run_pipeline_parallel_batch(configs, devices, 1);
                assert(r.size() == configs.size());
                for (auto const& result : r) assert(result.fragments_storage == std::vector<uint64_t>{42});
            } catch (std::runtime_error const&) { threw = true; }
            assert(threw == (fail >= 0));
        }
        // The batch caller can account for a failed row and recycle its slot.
        // Without a callback the same stage error above still propagates.
        failing_device = int(devices.size()) - 1;
        for (bool keep_going : {false, true}) {
            std::atomic<int> failed{0};
            auto results = run_pipeline_parallel_batch(configs, devices, 1, {}, {}, {}, nullptr,
                [&](int i, std::exception const& e) {
                    assert(i == failed++ && std::string_view(e.what()) == "injected stage failure");
                }, [&] { return !keep_going && failed.load(); });
            assert(failed == (keep_going ? int(configs.size()) : 1));
            for (auto const& r : results) assert(r.fragments_storage.empty());
        }
        failing_device = -1;
        bool threw = false;
        try {
            run_pipeline_parallel_batch(configs, devices, 1, {},
                [](int, PipelineParallelSplitResult) { throw std::runtime_error("writer callback failure"); });
        } catch (std::runtime_error const&) { threw = true; }
        assert(threw);
        request_cancel(); calls = 0;
        run_pipeline_parallel_batch(configs, devices, 1);
        assert(calls == 0);
        reset_cancel_for_tests();
        free_vram = 128ULL << 20; calls = 0;
        threw = false;
        try { run_pipeline_parallel_batch(configs, devices, 1); }
        catch (std::runtime_error const&) { threw = true; }
        assert(threw && calls == 0);
        free_vram = 8ULL << 30;

        // A manifest submits each contiguous shape separately. Reject only
        // the middle run, before a stage can claim or publish any of its rows.
        for (int resource = 0; resource < 4; ++resource) {
            std::vector<int> completed, failed;
            int start = 0;
            for (int k : {18, 22, 18}) {
                bool const middle = k == 22;
                free_vram = resource == 0 ? (186ULL << 20) : (8ULL << 30);
                deny_host_reserve = middle && resource == 1;
                sycl::fail_allocation = !middle ? sycl::allocation_failure::none :
                    resource == 2 ? sycl::allocation_failure::null :
                    resource == 3 ? sycl::allocation_failure::exception : sycl::allocation_failure::none;
                GpuPipelineConfig cfg; cfg.k = k;
                std::vector<GpuPipelineConfig> shape(middle ? 2 : 1, cfg);
                run_pipeline_parallel_batch(shape, devices, 1,
                    std::vector<PipelineStageTier>(devices.size(), PipelineStageTier::Minimal),
                    [&](int i, auto result) {
                        assert(result.fragments_storage == std::vector<uint64_t>{42});
                        completed.push_back(start + i);
                    }, {}, nullptr, [&](int i, std::exception const&) { failed.push_back(start + i); });
                start += int(shape.size());
            }
            assert((completed == std::vector<int>{0, 3}) && (failed == std::vector<int>{1, 2}));
        }
        sycl::fail_allocation = sycl::allocation_failure::device_loss;
        threw = false;
        try {
            run_pipeline_parallel_batch(configs, devices, 1, {}, {}, {}, nullptr,
                [](int, std::exception const&) { assert(false && "device loss reported as row admission"); });
        } catch (sycl::exception const& e) { threw = is_gpu_device_loss(e.what()); }
        assert(threw);
        sycl::fail_allocation = sycl::allocation_failure::none;
        free_vram = 8ULL << 30;
    }
    device_boundary = peer_copy;
    for (auto first : {PipelineStageTier::Tiny, PipelineStageTier::Minimal}) {
        for (auto second : {PipelineStageTier::Tiny, PipelineStageTier::Minimal}) {
            auto split = run_pipeline_parallel_split(configs.front(), {0, 1}, {first, second});
            assert(split.fragments_storage == std::vector<uint64_t>{42});
            auto batch = run_pipeline_parallel_batch(configs, {0, 1}, 2, {first, second});
            for (auto const& result : batch) assert(result.fragments_storage == std::vector<uint64_t>{42});
        }
    }
    if (peer_copy) {
        GpuPipelineConfig cfg;
        cfg.k = 22;
        cfg.strength = 9;
        auto const boundary = match_phase_capacity(cfg.k, 2) * (sizeof(uint64_t) + sizeof(uint32_t));
        auto& limit = plot_runtime_options().max_vram;
        for (auto tier : {PipelineStageTier::Tiny, PipelineStageTier::Minimal}) {
            auto const peak = tier == PipelineStageTier::Tiny ? streaming_tiny_peak_bytes(cfg.k, cfg.strength)
                                                               : streaming_minimal_peak_bytes(cfg.k, cfg.strength);
            for (int depth : {1, 2}) {
                limit = free_vram = uint64_t(depth) * boundary + peak + vram_safety_margin();
                auto lower = cfg; lower.strength = 2;
                run_pipeline_parallel_batch({lower, cfg}, {0, 1}, depth);
                assert(consumer_tiny == (tier == PipelineStageTier::Tiny) && !consumer_full_sort);
                --limit;
                bool refused = false;
                try { run_pipeline_parallel_batch({lower, cfg}, {0, 1}, depth, {PipelineStageTier::Tiny, tier}); }
                catch (InsufficientVramError const&) { refused = true; }
                assert(refused);
                if (depth == 1) {
                    refused = false;
                    try { run_pipeline_parallel_split(cfg, {0, 1}, {PipelineStageTier::Tiny, tier}); }
                    catch (InsufficientVramError const&) { refused = true; }
                    assert(refused);
                }
            }
        }
        limit = 0; free_vram = 8ULL << 30;
    }
    assert(sycl::allocations.empty());
    std::cout << "Pipeline: failures, cancellation, memory rejection, pool recovery and boundary storage passed\n";
}
