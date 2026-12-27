#include "host/PlotRuntimeOptions.hpp"
// Real coordinator, fake GPU execution. A timeout turns a deadlock into failure.
#undef NDEBUG
#include "host/MultiGpuPipelineParallel.hpp"
#include "host/BatchPipelinePlot.hpp"
#include "host/MultiGpuShardBufferPool.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/HostPinnedPool.hpp"
#include "gpu/MatchDispatch.hpp"
#include "gpu/TwoPhaseScratch.hpp"
#include "host/Cancel.hpp"
#include "host/VramBudget.hpp"
#include "host/PoolSizing.hpp"
#include "gpu/SyclBackend.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <thread>

namespace {
using sycl::bound_device;
int failing_device = -1;
thread_local unsigned failed_stage_waits = 0;
uint64_t free_vram = 8ULL << 30;
std::atomic<int> calls{0};
bool deny_host_reserve = false;
bool lost_on_selection = false, interrupt_handoff = false;
size_t host_reserved = 0;
bool device_boundary = false;
bool fail_boundary_free = false;
bool consumer_tiny = false, consumer_full_sort = false;

struct MatchClock {
    static inline int ticks = 0;
    static int now() { return ticks; }
};

void native_word_match_reservations()
{
    using pos2gpu::reserve_narrow_match_slot;
    uint32_t low = 0, high = 0;
    // Match the translated MSL's relaxed RMWs and explicit device fences.
    struct Word {
        std::atomic_ref<uint32_t> ref;
        uint32_t load() const { return ref.load(std::memory_order_relaxed); }
        uint32_t fetch_add(uint32_t n) const { return ref.fetch_add(n, std::memory_order_relaxed); }
        uint32_t fetch_sub(uint32_t n) const { return ref.fetch_sub(n, std::memory_order_relaxed); }
        bool compare_exchange_weak(uint32_t& value, uint32_t next) const {
            return ref.compare_exchange_weak(value, next, std::memory_order_relaxed);
        }
    };
    Word const lo{std::atomic_ref{low}}, hi{std::atomic_ref{high}};
    auto fence = [] { std::atomic_thread_fence(std::memory_order_acq_rel); };
    auto reserve = [&] { return reserve_narrow_match_slot(lo, hi, fence); };

    // Append from a saved cursor. Include an exactly full row and enough
    // over-capacity rows to exercise the count used by Tiny's tile retry.
    lo.ref.store(7, std::memory_order_relaxed);
    std::array<uint64_t, 64> tickets{};
    std::array<std::thread, 4> lanes;
    for (size_t i = 0; i < lanes.size(); ++i) {
        lanes[i] = std::thread([&, i] {
            for (size_t j = i; j < tickets.size(); j += lanes.size()) tickets[j] = reserve();
        });
    }
    for (auto& lane : lanes) lane.join();
    std::sort(tickets.begin(), tickets.end());
    for (size_t i = 0; i < tickets.size(); ++i) assert(tickets[i] == 7 + i);
    assert(hi.load() == 0 && lo.load() == 7 + tickets.size());

    lo.ref.store(UINT32_MAX - 1, std::memory_order_relaxed);
    assert(reserve() == UINT32_MAX - 1);
    // Preempt the first carrier immediately after it publishes its credit.
    // A second lane wraps the low word and a third tries to append while the
    // first is still paused. None can issue an index in the saved prefix.
    auto preempt = [&] {
        fence();
        assert(reserve() == UINT64_MAX);
        assert(reserve() == UINT64_MAX);
    };
    assert(reserve_narrow_match_slot(lo, hi, preempt) == UINT64_MAX);
    assert(hi.load() == 1 && lo.load() == 2);
    assert(reserve() == UINT64_MAX);
    assert(hi.load() == 1 && lo.load() == 3);
}

void pooled_match_routes()
{
    using namespace pos2gpu;
    for (int split_cost : {1, 3}) {
        MatchRoute choice = MatchRoute::unmeasured;
        for (int allowed : {0, 1, 20, 0, 20}) {
            unsigned next = 5, fused_calls = 0, split_calls = 0;
            auto visit = [&](unsigned first, unsigned end, int cost) {
                assert(first == next && first < end && end <= 101);
                next = end;
                MatchClock::ticks += cost * int(end - first);
            };
            bool const calibrated = choice != MatchRoute::unmeasured;
            dispatch_match_routes<MatchClock>(&choice, next, 101,
                [&](unsigned first, unsigned end) {
                    if (int(split_calls++) >= allowed) return false;
                    visit(first, end, split_cost);
                    return true;
                },
                [&](unsigned first, unsigned end) {
                    ++fused_calls;
                    visit(first, end, 2);
                });
            assert(next == 101);
            if (!calibrated && allowed < 2) assert(choice == MatchRoute::unmeasured);
            else assert(choice == (split_cost < 2 ? MatchRoute::two_phase : MatchRoute::fused));
            if (calibrated && split_cost > 2) assert(split_calls == 0 && fused_calls == 1);
            if (calibrated && split_cost < 2) assert(split_calls == 1 && fused_calls == (allowed == 0));
        }
    }

    // The first k28 section can favor fused matching even when two-phase
    // finishes the whole table sooner. Consume every bucket exactly once,
    // including when the split loses its scratch after the first section.
    for (unsigned buckets : {16u, 256u}) {
        for (bool lose_scratch : {false, true}) {
            MatchRoute choice = MatchRoute::unmeasured;
            unsigned cursor = 0, split_buckets = 0;
            auto visit = [&](unsigned first, unsigned last, bool split) {
                assert(first == cursor && first < last && last <= buckets);
                for (; cursor < last; ++cursor)
                    MatchClock::ticks += split ? (cursor < 64 ? 4 : 1) : 2;
            };
            dispatch_match_routes<MatchClock>(&choice, 0, buckets,
                [&](unsigned first, unsigned last) {
                    if (lose_scratch && first >= 64) return false;
                    visit(first, last, true);
                    split_buckets += last - first;
                    return true;
                }, [&](unsigned first, unsigned last) { visit(first, last, false); });
            assert(cursor == buckets);
            if (buckets == 16) {
                assert(choice == MatchRoute::fused && split_buckets == 4);
            } else if (lose_scratch) {
                assert(choice == MatchRoute::unmeasured && split_buckets == 32);
            } else {
                assert(choice == MatchRoute::two_phase && split_buckets == buckets / 2);
            }
        }
    }

    // A brief delay during the first strength-two comparison used to pick
    // the slower matcher for every following member. Check both directions,
    // including losing the two-phase grant midway through confirmation.
    for (bool faster_split : {false, true}) {
        for (bool lose_scratch : {false, true}) {
            MatchRoute choice = MatchRoute::unmeasured;
            unsigned cursor = 0, split_buckets = 0;
            auto visit = [&](unsigned first, unsigned last, bool split) {
                assert(first == cursor && first < last && last <= 16);
                if (split) split_buckets += last - first;
                MatchClock::ticks += int(last - first) * (split == faster_split ? 90 : 100);
                if (split == faster_split && first == (split ? 3u : 2u)) MatchClock::ticks += 150;
                cursor = last;
            };
            dispatch_match_routes<MatchClock>(&choice, 0, 16,
                [&](unsigned first, unsigned last) {
                    if (lose_scratch && first >= 8) return false;
                    visit(first, last, true);
                    return true;
                }, [&](unsigned first, unsigned last) { visit(first, last, false); });
            assert(cursor == 16);
            if (lose_scratch) assert(choice == MatchRoute::unmeasured && split_buckets == 4);
            else assert(choice == (faster_split ? MatchRoute::two_phase : MatchRoute::fused) && split_buckets == 8);
        }
    }

    // Equal timings retain two-phase after every bucket has contributed.
    // Large tables still use elapsed time: one expensive section can cost
    // more than the other three save, even though two-phase wins more votes.
    for (unsigned buckets : {16u, 256u}) {
        for (bool expensive_first : {false, true}) {
            if (expensive_first && buckets == 16) continue;
            MatchRoute choice = MatchRoute::unmeasured;
            unsigned cursor = 0, split_buckets = 0;
            auto visit = [&](unsigned first, unsigned last, bool split) {
                assert(first == cursor && first < last && last <= buckets);
                if (split) split_buckets += last - first;
                for (; cursor < last; ++cursor) {
                    int const split_cost = expensive_first ? (cursor < 64 ? 10 : 1) : 2;
                    MatchClock::ticks += split ? split_cost : 2;
                }
            };
            dispatch_match_routes<MatchClock>(&choice, 0, buckets,
                [&](unsigned first, unsigned last) { visit(first, last, true); return true; },
                [&](unsigned first, unsigned last) { visit(first, last, false); });
            assert(cursor == buckets && split_buckets == buckets / 2);
            assert(choice == (expensive_first ? MatchRoute::fused : MatchRoute::two_phase));
        }
    }
}

void match_dispatches()
{
    using namespace pos2gpu;
    for (int k = 18; k <= 28; k += 2) {
        auto const groups = static_cast<uint32_t>((max_pairs_per_section(k, 2) + 255) / 256);
        for (int strength = 2; supported_plot_strength(k, strength); ++strength) {
            for (bool level_zero : {false, true}) {
                std::array<uint32_t, 16> covered{};
                unsigned launches = 0;
                // Start and end inside sections, as a sharded caller can.
                for_t1_match_dispatch(3, 14, groups, strength - 2, level_zero,
                    [&](uint32_t first, uint32_t end, uint32_t left, uint32_t count) {
                        assert(3 <= first && first < end && end <= 14);
                        assert(count && left < groups && count <= groups - left);
                        if (level_zero) {
                            auto const work = (uint64_t{end - first} * count) << (strength - 2);
                            assert(work <= (1u << 19));
                        }
                        for (auto bucket = first; bucket < end; ++bucket) {
                            assert(covered[bucket] == left);
                            covered[bucket] += count;
                        }
                        ++launches;
                    });
                for (unsigned bucket = 3; bucket < 14; ++bucket) assert(covered[bucket] == groups);
                if (!level_zero || (k <= 24 && strength == 2)) assert(launches == 1);
                if (level_zero && k == 28 && strength == 2) assert(launches == 11);

                // T2/T3 increase the number of buckets with strength and keep
                // base AES rounds. Their fused kernel always gets a whole L section.
                auto const limits = match_dispatch_limits(groups, 0, level_zero);
                assert(limits.left_groups == groups);
                uint32_t const end = (4u << strength) - 2;
                uint32_t next = 3;
                for_match_buckets(next, end, limits.buckets, [&](uint32_t first, uint32_t count) {
                    assert(first == next && count && count <= end - first && count <= 65535);
                    if (level_zero) {
                        assert(uint64_t{count} * groups <= (1u << 19));
                        if (k == 28) assert(count == 1);
                    } else {
                        assert(count == std::min(end - first, 65535u));
                    }
                    next += count;
                });
                assert(next == end);
            }
        }
    }
}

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
    {
        ShardBufferPool pool(&q);
        auto const before = retained.device;
        sycl::fail_free = pool.ensure_bytes("shard", 16);
        try { pool.ensure_bytes("shard", 32); assert(false); } catch (sycl::exception const&) {}
        assert(!pool.total_bytes() && retained.device == before + 16);
        assert(pool.ensure_bytes("shard", 32));
    }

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
    struct Shard { sycl::queue* queue; };
    unsigned waits[2]{};
    sycl::queue first{&waits[0]}, second{&waits[1]};
    std::array<Shard, 2> shards{{{&first}, {&second}}};
    for (auto failure : {sycl::allocation_failure::null, sycl::allocation_failure::exception}) {
        try {
            auto keys = pos2gpu::allocate_shard_usm<uint32_t>(16, first, "keys");
            auto bounce = pos2gpu::allocate_shard_usm<uint64_t>(32, second, "host buffer", true);
            pos2gpu::DrainShardQueuesOnError guard(shards);
            sycl::fail_allocation = failure;
            auto scratch = pos2gpu::allocate_shard_usm<void>(64, second, "scratch");
            assert(false);
        } catch (std::runtime_error const&) {}
        sycl::fail_allocation = sycl::allocation_failure::none;
        assert(waits[0] == 1 && waits[1] == 1 && sycl::allocations.empty());
        waits[0] = waits[1] = 0;
    }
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

void optional_scratch_failures()
{
    using namespace pos2gpu::sycl_backend;
    using Failure = sycl::allocation_failure;
    sycl::queue q;
    set_twophase_budget(q, 812);
    for (auto failure : {Failure::null, Failure::exception, Failure::device_loss, Failure::invalid}) {
        sycl::fail_allocation = failure;
        sycl::successful_before_failure = 2;
        bool const recoverable = failure == Failure::null || failure == Failure::exception;
        try {
            assert(!acquire_twophase_scratch(q, 100) && recoverable);
        } catch (sycl::exception const& error) {
            assert(!recoverable);
            assert(std::string_view(error.what()).find(failure == Failure::device_loss ?
                "CUDA_ERROR_ILLEGAL_ADDRESS" : "CUDA:1") != std::string_view::npos);
        }
        assert(!twophase_bytes_held(q) && sycl::allocations.empty());
        sycl::fail_allocation = Failure::none;
        assert(acquire_twophase_scratch(q, 100));
        release_twophase_scratch(q);
        set_twophase_budget(q, 812);
    }
    release_twophase_scratch(q);

    for (uint32_t overflow : {0U, 1U}) {
        unsigned waits = 0;
        sycl::queue measured{&waits};
        uint64_t output_count = 29;
        assert(finish_twophase_match(measured, &overflow, &output_count, 7) == !overflow);
        assert(output_count == (overflow ? 7U : 29U));
        assert(waits == (overflow ? 2U : 1U));
    }

    for (unsigned fail_at : {0U, 1U, 2U}) {
        pos2gpu::ScopedAsyncErrors errors(std::make_shared<pos2gpu::AsyncErrorLog>());
        unsigned waits = 0;
        sycl::queue measured{&waits, [&] {
            if (waits == fail_at) pos2gpu::record_async_error("metal: failed command buffer");
        }};
        uint32_t overflow = fail_at == 1 ? 0 : 1;
        uint64_t output_count = 29;
        try {
            finish_twophase_match(measured, &overflow, &output_count, 7);
            assert(false);
        } catch (std::runtime_error const& error) {
            auto const message = std::string_view(error.what());
            assert(message.find("metal: failed command buffer") != message.npos);
            assert(message.find(fail_at == 2 ? "two-phase output count rewind" :
                                "two-phase candidate overflow readback") != message.npos);
        }
        assert(waits == fail_at);
        if (fail_at < 2) assert(output_count == 29);
    }

    uint64_t const count = (uint64_t{1} << 36) + 7;
    uint64_t saved = 0;
    copy_twophase_counter(q, &saved, &count, "T3 two-phase output count readback");
    assert(saved == count);
    pos2gpu::ScopedAsyncErrors errors(std::make_shared<pos2gpu::AsyncErrorLog>());
    unsigned waits = 0;
    sycl::queue measured{&waits, [&] {
        if (waits) pos2gpu::record_async_error("metal: failed count readback");
    }};
    try {
        copy_twophase_counter(measured, &saved, &count, "T3 two-phase output count readback");
        assert(false);
    } catch (std::runtime_error const& error) {
        assert(std::string_view(error.what()).find("T3 two-phase output count readback") != std::string_view::npos);
    }
    assert(waits == 1);
}
}
namespace pos2gpu {
unsigned available_cpu_threads() { return 1; }
bool batch_device_lost(std::exception const& error) { return dynamic_cast<sycl::exception const*>(&error); }
// Neither a refused pipeline nor a failed stage may hand a row to the writer.
bool skip_batch_output(BatchEntry const&, size_t, BatchOptions const&, BatchResult&, BatchProgress&,
    std::chrono::steady_clock::time_point, std::string const&, int, char const*)
{
    assert(interrupt_handoff);
    request_cancel();
    throw PlotInterrupted{};
}
size_t write_plot_file_parallel(std::string const&, std::span<uint64_t const>, BatchEntry const&, unsigned,
    std::function<void()> const&, PlotVisibleCallback const&, PlotStageTimes*, std::function<void()> const&)
{
    std::abort();
}
void bind_current_device(int id) { bound_device = id; }
void host_pinned_reserve_check(size_t bytes, char const*)
{
    if (deny_host_reserve) throw std::runtime_error("injected host reserve denial");
    host_reserved += bytes;
}
DeviceMemInfo query_device_memory()
{
    if (lost_on_selection) throw sycl::exception("lost device during selection");
    size_t const total = sycl_backend::gpu_devices.at(bound_device).memory;
    size_t const available = std::min<size_t>(free_vram, total);
    return {.free_bytes = available - std::min(available, sycl::resident_bytes(bound_device)), .total_bytes = total};
}
size_t vram_safety_margin() { return 128ULL << 20; }
size_t streaming_peak_bytes(int k, int strength) { return streaming_base_peak_bytes(k, StreamingTier::Compact, strength); }
size_t streaming_minimal_peak_bytes(int k, int strength) { return streaming_base_peak_bytes(k, StreamingTier::Minimal, strength); }
size_t streaming_tiny_peak_bytes(int k, int strength) { return streaming_base_peak_bytes(k, StreamingTier::Tiny, strength); }
GpuPipelineResult run_gpu_pipeline_streaming(GpuPipelineConfig const& cfg, uint64_t* dst, size_t,
                                             StreamingPinnedScratch const& scratch)
{
    ++calls;
    if (bound_device == failing_device) {
        failed_stage_waits = 0;
        sycl_backend::queue().waits = &failed_stage_waits;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        throw std::runtime_error("injected stage failure");
    }
    assert(dst == scratch.h_meta && dst != scratch.h_t2_meta && !sycl::is_device_allocation(dst));
    assert(!sycl::is_device_allocation(scratch.h_keys_merged));
    assert(sycl::is_device_allocation(scratch.h_t2_meta) == device_boundary);
    assert(sycl::is_device_allocation(scratch.h_t2_xbits) == device_boundary);
    GpuPipelineResult r;
    auto const tag = cfg.plot_id.front();
    if (!scratch.start_at_t2_match && !scratch.start_at_t3_match) scratch.h_meta[0] = tag;
    if (scratch.stop_after_t2_sort) scratch.h_keys_merged[0] = scratch.h_meta[0];
    if (scratch.start_at_t3_match) {
        assert(scratch.h_keys_merged[0] == tag);
        consumer_tiny = scratch.tiny_mode;
        consumer_full_sort = scratch.t3_sort_full_cap;
        if (fail_boundary_free) sycl::fail_free = scratch.h_t2_meta;
        dst[0] = 42 + tag;
        r.external_fragments_ptr = dst;
        r.external_fragments_count = 1;
    }
    r.t1_count = 1;
    r.t2_count = !scratch.stop_after_t1_sort;
    r.t3_count = scratch.start_at_t3_match;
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
    match_dispatches();
    native_word_match_reservations();
    pooled_match_routes();
    failed_native_frees();
    optional_scratch_failures();
    shard_pool_failures();
    std::vector<GpuPipelineConfig> configs(5);
    for (auto& c : configs) c.k = 18;
    auto const capacity = match_phase_capacity(configs.front().k, plot_format::section_bits);
    auto const columns = capacity * (sizeof(uint64_t) + sizeof(uint32_t));
    for (auto devices : {std::vector<int>{0, 1}, std::vector<int>{0, 1, 2}}) {
        device_boundary = peer_copy && devices.size() == 2;
        // The writer can retain each result while the same metadata slot
        // is used by later plots. No separate pinned output is needed.
        auto tagged = configs;
        for (size_t i = 0; i < tagged.size(); ++i) tagged[i].plot_id.front() = uint8_t(i);
        std::vector<PipelineParallelSplitResult> written;
        std::vector<PipelineStageStats> stats;
        std::atomic<int> started{0};
        host_reserved = 0;
        run_pipeline_parallel_batch(tagged, devices, 1, {}, [&](int i, auto row) {
            assert(started.load() == i + 1);
            assert(size_t(i) == written.size());
            written.push_back(std::move(row));
            if (!i) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }, [&] {
            assert(host_reserved == columns * (device_boundary ? 1 : 2));
            assert(sycl::resident_bytes(-1) == host_reserved);
        }, &stats, {}, {}, [&] { ++started; });
        assert(started.load() == int(tagged.size()));
        assert(stats.size() == devices.size());
        for (size_t i = 0; i < stats.size(); ++i) {
            assert(stats[i].device_id == devices[i] && stats[i].stage == int(i));
            assert(stats[i].plots == tagged.size() && stats[i].wait_seconds >= 0);
            if (i + 1 == stats.size()) assert(stats[i].handoff_seconds >= 0.002);
            else assert(stats[i].handoff_seconds == 0);
        }
        assert(written.size() == tagged.size() && sycl::allocations.empty());
        for (size_t i = 0; i < written.size(); ++i)
            assert(written[i].fragments_storage == std::vector<uint64_t>{42 + i});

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
        std::array<BatchEntry, 2> entries;
        for (auto& entry : entries) entry.k = 18;
        std::array<size_t, 2> const indices{0, 1};
        BatchOptions options;
        options.pipeline_depth = 1;
        auto batch = [&] {
            return run_batch_pipeline_plot({entries, indices}, options, devices,
                std::chrono::steady_clock::now(), entries.size(), {});
        };
        // Mixed tiers query the individual devices during placement. A lost
        // adapter must not look like a shape that simply needs more memory.
        options.pipeline_tiers.assign(devices.size(), PipelineStageTier::Tiny);
        options.pipeline_tiers.back() = PipelineStageTier::Minimal;
        lost_on_selection = true;
        try { (void)batch(); assert(false); } catch (sycl::exception const&) {}
        lost_on_selection = false;
        options.pipeline_tiers.clear();
        failing_device = -1;
        interrupt_handoff = true;
        auto const interrupted = batch();
        assert(cancel_requested() && !interrupted.plots_failed && !interrupted.plots_written && !interrupted.plots_skipped);
        reset_cancel_for_tests();
        interrupt_handoff = false;
        failing_device = int(devices.size()) - 1;
        for (bool keep_going : {false, true}) {
            std::atomic<int> failed{0};
            started = 0;
            stats.clear();
            auto results = run_pipeline_parallel_batch(configs, devices, 1, {}, {}, {}, &stats,
                [&](int i, std::exception const& e) {
                    assert(i == failed++ && std::string_view(e.what()) == "injected stage failure");
                    assert(failed_stage_waits);
                }, [&] { return !keep_going && failed.load(); }, [&] { ++started; });
            assert(failed == (keep_going ? int(configs.size()) : 1));
            assert(started.load() == failed.load());
            assert(stats.size() == devices.size() && !stats.back().plots);
            assert(stats.back().busy_seconds >= 0.001 * failed.load());
            for (auto const& r : results) assert(r.fragments_storage.empty());
            options.continue_on_error = keep_going;
            auto const result = batch();
            assert(!result.gpu_admission_failed && result.plots_failed == (keep_going ? entries.size() : 1));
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
        // A software cap that prevents startup allows a CPU retry. An
        // interrupted batch must not suggest switching devices.
        plot_runtime_options().max_vram = vram_safety_margin();
        for (bool keep_going : {false, true}) {
            options.continue_on_error = keep_going;
            auto const refused = batch();
            assert(refused.gpu_admission_failed && refused.plots_failed == (keep_going ? entries.size() : 1) && calls == 0);
        }
        request_cancel();
        auto const cancelled = batch();
        assert(!cancelled.gpu_admission_failed && !cancelled.plots_failed && calls == 0);
        reset_cancel_for_tests();
        plot_runtime_options().max_vram = 0;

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
                    }, {}, &stats, [&](int i, std::exception const&) { failed.push_back(start + i); });
                for (auto const& stage : stats) assert(stage.plots == (middle ? 0 : shape.size()));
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
    // Throw after pinning part of the split boundary. The batch and
    // standalone split must both release every surviving column.
    for (bool split : {false, true}) {
        auto run = [&] {
            if (split) run_pipeline_parallel_split(configs.front(), {0, 1});
            else run_pipeline_parallel_batch({configs.front()}, {0, 1}, 1);
        };
        sycl::successful_before_failure = 2;
        sycl::fail_allocation = sycl::allocation_failure::exception;
        try { run(); assert(false); } catch (std::runtime_error const&) {}
        sycl::fail_allocation = sycl::allocation_failure::none;
        assert(sycl::allocations.empty());
        GpuCleanupCharges retained;
        ObserveGpuCleanup observe(retained);
        fail_boundary_free = true;
        host_reserved = 0;
        run();
        fail_boundary_free = false;
        assert(host_reserved == columns * (peer_copy ? 1 : 2));
        assert(retained.host == (peer_copy ? 0 : capacity * sizeof(uint64_t)));
        assert(retained.device == (peer_copy ? capacity * sizeof(uint64_t) : 0));
        assert(!sycl::fail_free && sycl::allocations.empty());
    }
    for (auto first : {PipelineStageTier::Tiny, PipelineStageTier::Minimal}) {
        for (auto second : {PipelineStageTier::Tiny, PipelineStageTier::Minimal}) {
            auto split = run_pipeline_parallel_split(configs.front(), {0, 1}, {first, second});
            assert(split.fragments_storage == std::vector<uint64_t>{42});
            std::vector<PipelineStageStats> stats;
            auto batch = run_pipeline_parallel_batch(configs, {0, 1}, 2, {first, second}, {}, {}, &stats);
            assert(stats.size() == 2 && stats[0].tier == first && stats[1].tier == second);
            for (auto const& result : batch) assert(result.fragments_storage == std::vector<uint64_t>{42});
        }
    }
    if (peer_copy) {
        // The T2 handoff lives on the consumer. At k28 the usual big-card
        // producer cannot use the little card as its peer-copy receiver.
        auto& devices = sycl_backend::gpu_devices;
        auto const original_devices = devices;
        devices = {{12ULL << 30}, {4ULL << 30}, {2ULL << 30}};
        free_vram = 12ULL << 30;
        auto const tiny = PipelineStageTier::Tiny, minimal = PipelineStageTier::Minimal;
        auto place = [&](int depth, std::vector<PipelineStageTier> const& tiers = {}) {
            return select_pipeline_devices({0, 1}, 28, 2, depth, tiers).dev_ids;
        };
        std::vector<int> const usual{0, 1}, swapped{1, 0};
        assert(place(2) == swapped && place(2, {tiny, minimal}) == swapped);
        std::vector<GpuPipelineConfig> k28(2);
        for (auto& cfg : k28) cfg.k = 28;
        sycl::simulate_buffers = true;
        for (auto tiers : {std::vector<PipelineStageTier>{}, {tiny, tiny}, {tiny, minimal}}) {
            auto const order = select_pipeline_devices(usual, 28, 2, 2, tiers).dev_ids;
            assert(order == swapped);
            auto const rows = run_pipeline_parallel_batch(k28, order, 2, tiers);
            for (auto const& row : rows) assert(row.fragments_storage == std::vector<uint64_t>{42});
            assert(rows.size() == k28.size() && sycl::allocations.empty());
        }
        sycl::simulate_buffers = false;
        // A smaller shape fits the original assignment. An impossible cap
        // or stage tier leaves the runtime to report its admission failure.
        assert(select_pipeline_devices(usual, 18, 2, 2, {}).dev_ids == usual);
        plot_runtime_options().max_vram = 4ULL << 30;
        assert(place(2) == usual);
        plot_runtime_options().max_vram = 0;
        auto const k28_boundary = match_phase_capacity(28, 2) * (sizeof(uint64_t) + sizeof(uint32_t));
        devices[1].memory = k28_boundary + streaming_tiny_peak_bytes(28, 2) + vram_safety_margin();
        assert(place(1) == usual && place(2) == swapped);
        --devices[1].memory;
        assert(place(1) == swapped);
        free_vram = 4ULL << 30;
        assert(place(1) == usual);
        free_vram = 12ULL << 30;
        // Three stages use host memory for transfer. Stage-indexed tiers can
        // still require the largest adapter to run the final stage.
        devices[1].memory = devices[2].memory;
        auto three = select_pipeline_devices({0, 1, 2}, 28, 2, 2, {tiny, tiny, minimal}).dev_ids;
        assert(three.back() == 0);
        devices = original_devices;
        free_vram = 8ULL << 30;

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
