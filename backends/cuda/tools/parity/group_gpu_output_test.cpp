// Host-only checks for the bounded GPU output handoff; no device is initialized.
#include "host/BatchOutputSlots.hpp"
#include "host/GroupGpu.hpp"
#include "host/GpuPipeline.hpp"
#include "host/PoolSizing.hpp"
#include "host/HostMatchOffsets.hpp"
#include "host/GroupGpuPacked.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <typename Action>
void rejects(Action action)
{
    try { action(); }
    catch (std::runtime_error const&) { return; }
    catch (std::invalid_argument const&) { return; }
    catch (std::logic_error const&) { return; }
    throw std::runtime_error("expected output handoff failure");
}

void match_bucket_capacity()
{
    std::vector<std::pair<bool, uint64_t>> calls;
    std::vector<uint64_t> copied;
    uint64_t observed = 60, retried = 67;
    auto match = [&](bool direct, uint64_t limit) {
        calls.emplace_back(direct, limit);
        return direct ? retried : observed;
    };
    auto copy = [&](uint64_t count) { copied.push_back(count); };
    auto collect = [&] { return pos2gpu::collect_match_bucket(60, 92, match, copy); };

    require(collect() == 60 && calls.size() == 1 && !calls.front().first &&
            copied == std::vector<uint64_t>{60}, "in-range bucket did not use its staging buffer");
    calls.clear();
    copied.clear();
    observed = 66;
    require(collect() == 67 && calls == std::vector<std::pair<bool, uint64_t>>{{false, 60}, {true, 92}}
            && copied.empty(), "overflowed bucket did not retry into the remaining output");
    retried = 93;
    rejects(collect);
    retried = 65;
    rejects(collect);
    calls.clear();
    observed = 93;
    rejects(collect);
    require(calls.size() == 1 && copied.empty(), "oversized bucket reached final output");
}

struct Consumer
{
    std::vector<uint64_t> received;
    std::vector<size_t> sizes;
    uint64_t const* window = nullptr;
    uint64_t total = 0;
    bool fail = false;

    static void append(void* opaque, std::span<uint64_t const> tile, uint64_t total)
    {
        auto& self = *static_cast<Consumer*>(opaque);
        require(total == self.total, "output count changed between tiles");
        require(tile.empty() || tile.data() == self.window, "output did not reuse the pinned window");
        self.sizes.push_back(tile.size());
        if (self.fail) throw std::runtime_error("consumer failed");
        self.received.insert(self.received.end(), tile.begin(), tile.end());
    }
};

// A transfer writes only when its event is waited or the queue is drained.
// This makes premature consumption, concurrent copies and early window reuse
// visible without creating a GPU context or relying on thread timing.
struct DeferredTransfers
{
    struct Copy
    {
        std::span<uint64_t> tile;
        uint64_t offset;
        bool ready = false, released = false;
    };
    struct Event
    {
        DeferredTransfers& owner;
        size_t index;
        void wait_and_throw() const
        {
            if (index == owner.async_failure) {
                pos2gpu::record_async_error("deferred output copy failed");
                return;
            }
            owner.complete(index);
            if (index == owner.fail_wait) throw std::runtime_error("event failed");
        }
    };
    std::span<uint64_t const> source;
    std::vector<Copy> copies;
    std::vector<uint64_t> received;
    size_t callbacks = 0, drains = 0;
    size_t fail_submit = SIZE_MAX, fail_wait = SIZE_MAX, fail_consume = SIZE_MAX;
    size_t async_failure = SIZE_MAX;
    bool overlap_observed = false, fail_drain = false;

    explicit DeferredTransfers(std::span<uint64_t const> values) : source(values) {}

    Event submit(std::span<uint64_t> tile, uint64_t offset)
    {
        require(offset <= source.size() && tile.size() <= source.size() - offset,
                "deferred transfer exceeds source bounds");
        for (auto const& copy : copies)
        {
            require(copy.ready, "more than one D2H copy is in flight");
            require(copy.released || tile.data() + tile.size() <= copy.tile.data() ||
                        copy.tile.data() + copy.tile.size() <= tile.data(),
                    "window reused before its consumer finished");
        }
        size_t const index = copies.size();
        copies.push_back({tile, offset});
        // Model a submission that queued work but failed to return its event.
        if (index == fail_submit) throw std::runtime_error("submission failed");
        return {*this, index};
    }
    void complete(size_t index)
    {
        auto& copy = copies[index];
        if (!copy.ready)
            std::copy_n(source.begin() + copy.offset, copy.tile.size(), copy.tile.begin());
        copy.ready = true;
    }
    void drain()
    {
        ++drains;
        for (size_t i = 0; i < copies.size(); ++i)
        {
            complete(i);
            copies[i].released = true;
        }
        if (fail_drain) throw std::runtime_error("queue failed");
    }
    static void consume(void* opaque, std::span<uint64_t const> tile, uint64_t total)
    {
        auto& self = *static_cast<DeferredTransfers*>(opaque);
        require(total == self.source.size(), "deferred output count changed");
        if (tile.empty())
        {
            require(!total && self.copies.empty(), "invalid empty deferred output");
            ++self.callbacks;
            return;
        }
        auto& copy = self.copies[self.callbacks];
        require(copy.ready && tile.data() == copy.tile.data() && tile.size() == copy.tile.size(),
                "consumer read an unfinished or out-of-order transfer");
        if (self.callbacks + 1 < self.copies.size())
        {
            require(!self.copies[self.callbacks + 1].ready, "next transfer did not overlap consumption");
            self.overlap_observed = true;
        }
        size_t const index = self.callbacks++;
        if (index == self.fail_consume) throw std::runtime_error("consumer failed");
        self.received.insert(self.received.end(), tile.begin(), tile.end());
        copy.released = true;
    }
};

void overlapped_output(std::span<uint64_t const> source)
{
    std::array<uint64_t, 6> window{};
    auto run = [](std::span<uint64_t> allocation, DeferredTransfers& transfers)
    {
        pos2gpu::GpuFragmentSink sink{allocation, &transfers, DeferredTransfers::consume};
        sink.drain_overlapped(transfers.source.size(),
            [&](std::span<uint64_t> tile, uint64_t offset) { return transfers.submit(tile, offset); },
            [&] { transfers.drain(); });
    };
    DeferredTransfers ordered{source};
    run(window, ordered);
    require(std::equal(source.begin(), source.end(), ordered.received.begin(), ordered.received.end()) &&
                ordered.overlap_observed && !ordered.drains, "overlapped output changed data or failed to overlap");
    require(ordered.copies.back().tile.size() < ordered.copies.front().tile.size(),
            "overlapped output lost the short final tile");

    DeferredTransfers odd{source};
    run(std::span(window).first(window.size() - 1), odd);
    require(std::equal(source.begin(), source.end(), odd.received.begin(), odd.received.end()) && odd.overlap_observed,
            "odd transfer allocation changed output");
    DeferredTransfers single{source};
    run(std::span(window).first(1), single);
    require(std::equal(source.begin(), source.end(), single.received.begin(), single.received.end()) &&
                !single.overlap_observed, "single-element window fallback changed output");
    DeferredTransfers empty{source.first(0)};
    run(window, empty);
    require(empty.callbacks == 1 && empty.copies.empty() && !empty.drains,
            "empty overlapped output submitted a transfer");

    for (auto size : {size_t{1}, window.size()}) {
        pos2gpu::ScopedAsyncErrors scope(std::make_shared<pos2gpu::AsyncErrorLog>());
        DeferredTransfers failed{source};
        failed.async_failure = 0;
        rejects([&] { run(std::span(window).first(size), failed); });
        require(!failed.callbacks && failed.drains == 1, "recorded copy failure handed off a stale window");
    }

    for (auto failure : {"consumer", "submission", "event"})
    {
        DeferredTransfers failed{source};
        if (std::string_view(failure) == "consumer") failed.fail_consume = 0;
        else if (std::string_view(failure) == "submission") failed.fail_submit = 1;
        else failed.fail_wait = 0;
        rejects([&] { run(window, failed); });
        require(failed.drains == 1 && !failed.copies.empty() &&
                    std::all_of(failed.copies.begin(), failed.copies.end(),
                                [](auto const& copy) { return copy.ready && copy.released; }),
                "failed overlapped output left an unfinished transfer");
        if (std::string_view(failure) == "consumer")
            require(failed.overlap_observed, "consumer failure did not exercise a pending transfer");
        DeferredTransfers reused{source};
        run(window, reused);
        require(std::equal(source.begin(), source.end(), reused.received.begin(), reused.received.end()),
                "transfer windows could not be reused after failure");
    }
    DeferredTransfers primary{source};
    primary.fail_consume = 0; primary.fail_drain = true;
    try { run(window, primary); throw std::logic_error("expected consumer failure"); }
    catch (std::runtime_error const& error)
    { require(std::string_view(error.what()) == "consumer failed", "cleanup replaced the primary output error"); }
    require(std::all_of(primary.copies.begin(), primary.copies.end(),
                        [](auto const& copy) { return copy.ready; }), "cleanup error left a pending transfer");
}

void sorted_device_output()
{
    std::array<uint64_t, 7> window{};
    std::array<uint64_t, 9> storage{1, 2, 3, 4, 5, 6};
    std::array<uint64_t, 6> alternate{};
    struct Context { uint64_t* scratch; size_t count; bool fail = false; unsigned calls = 0; }
        context{alternate.data(), 6};
    pos2gpu::GpuFragmentSink sink{window, &context};
    sink.consume_device = [](void* opaque, std::span<uint64_t const> sorted, std::span<uint64_t> scratch)
    {
        auto& state = *static_cast<Context*>(opaque);
        require(sorted.size() == state.count && scratch.size() == 4 && scratch.data() == state.scratch,
                "device consumer did not borrow a bounded radix workspace");
        std::fill(scratch.begin(), scratch.end(), UINT64_MAX);
        for (size_t i = 0; i < sorted.size(); ++i)
            require(sorted[i] == i + 1, "device packing workspace overwrote live sorted fragments");
        ++state.calls;
        if (state.fail) throw std::runtime_error("device consumer failed");
    };
    sink.drain_device(storage, context.count, alternate);
    // Native CUB may finish in its full input, leaving a very short alternate.
    context.count = 2; context.scratch = storage.data() + context.count;
    sink.drain_device(storage, context.count, std::span(alternate).first(context.count));
    context.count = 0; context.scratch = storage.data();
    sink.drain_device(storage, 0, {});
    rejects([&] { sink.drain_device(std::span(storage).first(2), 2, {}); });
    rejects([&] { sink.drain_device(storage, storage.size() + 1, alternate); });
    rejects([&] { sink.drain_host({}); });
    require(context.calls == 3, "invalid device handoff reached its consumer");
    context.fail = true;
    rejects([&] { sink.drain_device(storage, 0, {}); });
    require(context.calls == 4, "device consumer exception was lost");
}

void member_output(std::span<uint64_t const> source)
{
    group_grow::detail::OutputHandoff handoff;
    std::vector<uint64_t> device_slot(source.begin(), source.end());
    std::array<uint64_t, 6> window{};
    DeferredTransfers transfers{device_slot};
    std::promise<void> entered, release, next_generated;
    auto entered_future = entered.get_future();
    auto release_future = release.get_future();
    auto next_generated_future = next_generated.get_future();
    bool reentry_rejected = false;
    struct Context
    {
        DeferredTransfers& transfers;
        std::promise<void>& entered;
        std::future<void>& release;
    } context{transfers, entered, release_future};
    auto pending = handoff.launch([&]
    {
        try { handoff.check_generation(); }
        catch (std::logic_error const&) { reentry_rejected = true; }
        pos2gpu::GpuFragmentSink sink{window, &context,
            [](void* opaque, std::span<uint64_t const> tile, uint64_t total)
            {
                auto& context = *static_cast<Context*>(opaque);
                if (!context.transfers.callbacks)
                {
                    context.entered.set_value();
                    context.release.get();
                }
                DeferredTransfers::consume(&context.transfers, tile, total);
            }};
        sink.drain_overlapped(source.size(),
            [&](std::span<uint64_t> tile, uint64_t offset) { return transfers.submit(tile, offset); },
            [&] { transfers.drain(); });
        return uint64_t(source.size());
    });
    std::future<void> controller;
    struct DrainOnExit
    {
        std::promise<void>& release;
        std::promise<void>& next_generated;
        std::shared_future<uint64_t>& pending;
        std::future<void>& controller;
        ~DrainOnExit()
        {
            // Assertions before the controller starts must release the blocked
            // consumer; assertions after it starts must also wake its gate.
            try { release.set_value(); } catch (...) {}
            try { next_generated.set_value(); } catch (...) {}
            if (pending.valid()) pending.wait();
            if (controller.valid()) controller.wait();
        }
    } drain_on_exit{release, next_generated, pending, controller};
    require(entered_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
            "member output did not enter its blocked consumer");
    entered_future.get();
    // Generation is allowed while consumption is blocked; borrowing and a
    // second drain task are not. This tests the actual producer's slot gate.
    handoff.check_generation();
    handoff.borrowed().store(true, std::memory_order_release);
    rejects([&] { handoff.check_generation(); });
    handoff.borrowed().store(false, std::memory_order_release);
    handoff.check_generation();
    rejects([&] { handoff.launch([] { return uint64_t{}; }); });
    require(pending.wait_for(std::chrono::seconds(0)) == std::future_status::timeout,
            "blocked output completed before the next member generated");

    struct Destination
    {
        group_grow::detail::OutputHandoff& handoff;
        std::span<uint64_t> slot;
        std::promise<void>& next_generated;
    } destination{handoff, device_slot, next_generated};
    pos2gpu::GpuDeviceFragmentOutput output{&destination,
        [](void* opaque, uint64_t)
        {
            auto& destination = *static_cast<Destination*>(opaque);
            destination.next_generated.set_value();
            destination.handoff.finish();
            return destination.slot;
        }};
    controller = std::async(std::launch::async, [&]
    {
        next_generated_future.get();
        bool const blocked = pending.wait_for(std::chrono::seconds(0)) == std::future_status::timeout;
        release.set_value();
        require(blocked, "slot acquisition did not preserve the pending consumer");
    });
    auto const reused = output.destination(source.size());
    controller.get();
    require(pending.get() == source.size() && reentry_rejected && reused.data() == device_slot.data(),
            "member output count, thread ownership or slot reuse changed");
    require(std::equal(source.begin(), source.end(), transfers.received.begin(), transfers.received.end()),
            "member output was overwritten before its consumer finished");
    std::fill(reused.begin(), reused.end(), uint64_t{});
    require(std::equal(source.begin(), source.end(), transfers.received.begin(), transfers.received.end()),
            "completed member still borrowed the device destination");

    DeferredTransfers failed{source};
    failed.fail_consume = 0;
    auto failure = handoff.launch([&]
    {
        pos2gpu::GpuFragmentSink sink{window, &failed, DeferredTransfers::consume};
        sink.drain_overlapped(source.size(),
            [&](std::span<uint64_t> tile, uint64_t offset) { return failed.submit(tile, offset); },
            [&] { failed.drain(); });
        return uint64_t(source.size());
    });
    rejects([&] { handoff.finish(); });
    rejects([&] { (void)failure.get(); });
    require(failed.drains == 1 && std::all_of(failed.copies.begin(), failed.copies.end(),
                [](auto const& copy) { return copy.ready && copy.released; }),
            "member consumer error escaped before its transfers drained");
    auto recovered = handoff.launch([&] { return uint64_t(source.size()); });
    handoff.finish();
    require(recovered.get() == source.size(), "failed member prevented drained slot reuse");

    pos2gpu::GpuDeviceFragmentOutput no_acquire{};
    rejects([&] { no_acquire.destination(source.size()); });
    pos2gpu::GpuDeviceFragmentOutput short_output{&device_slot,
        [](void* opaque, uint64_t)
        {
            auto& slot = *static_cast<std::vector<uint64_t>*>(opaque);
            return std::span<uint64_t>(slot).first(1);
        }};
    rejects([&] { short_output.destination(source.size()); });
    pos2gpu::GpuDeviceFragmentOutput empty_output{nullptr,
        [](void*, uint64_t) { return std::span<uint64_t>{}; }};
    rejects([&] { empty_output.destination(0); });
}

void batch_output_slots()
{
    using pos2gpu::BatchOutputSlots;
    auto push = [](BatchOutputSlots& ring, int expected) {
        int const slot = ring.acquire();
        require(slot == expected, "unexpected batch output slot");
        ring.pushed(slot);
    };
    for (int count : {1, 2, 3}) {
        BatchOutputSlots ring(count, true);
        for (int i = 0; i < 4; ++i) {
            push(ring, 0);
            ring.signal_consumed();
        }
        // A producer failure between acquisition and enqueue leaves no lease.
        for (int i = 0; i < count; ++i) {
            require(ring.acquire() == i, "failed attempt lost its output slot");
            push(ring, i);
        }
        std::promise<void> entered;
        auto pending = std::async(std::launch::async, [&] {
            entered.set_value();
            return ring.acquire();
        });
        entered.get_future().wait();
        auto const status = pending.wait_for(std::chrono::milliseconds(20));
        ring.signal_consumed();
        require(pending.get() == 0 && status == std::future_status::timeout,
                "busy ring grew past its limit or released a slot before the writer finished");
        ring.pushed(0);
        if (count > 1) {
            ring.signal_consumed();
            push(ring, 1);
        }
        std::promise<void> waiting;
        auto stopped = std::async(std::launch::async, [&] {
            waiting.set_value();
            try { ring.acquire(); }
            catch (BatchOutputSlots::Stopped const&) { return true; }
            return false;
        });
        waiting.get_future().wait();
        ring.abort();
        require(stopped.get(), "stopped writer did not wake a blocked batch producer");

        if (count > 1) {
            BatchOutputSlots limited(count, true);
            push(limited, 0);
            // Only an explicit refusal can shrink the ring. An unrelated
            // backend error must reach the caller before the same slot retries.
            rejects([&] { limited.acquire([](int) -> bool {
                throw std::runtime_error("injected device loss");
            }); });
            std::promise<void> declined;
            auto retry = std::async(std::launch::async, [&] {
                return limited.acquire([&](int next) {
                    require(next == 1, "unexpected optional pin");
                    declined.set_value();
                    return false;
                });
            });
            declined.get_future().wait();
            auto const waiting_for_writer = retry.wait_for(std::chrono::milliseconds(20));
            limited.signal_consumed();
            require(retry.get() == 0 && waiting_for_writer == std::future_status::timeout,
                    "declined growth failed to reuse the writer's allocated slot");
        }

        BatchOutputSlots fixed(count, false);
        for (int i = 0; i < 2 * count + 1; ++i) {
            int const slot = fixed.acquire([](int) -> bool {
                throw std::runtime_error("fixed ring attempted optional pinning");
            });
            require(slot == i % count, "fixed output ring did not rotate");
            fixed.pushed(slot);
            fixed.signal_consumed();
        }
        fixed.abort();
        rejects([&] { fixed.acquire(); });
    }
}

void output_destruction()
{
    for (bool fail : {false, true})
    {
        std::promise<void> entered, release, destroying;
        auto entered_future = entered.get_future();
        auto release_future = release.get_future();
        auto destroying_future = destroying.get_future();
        std::shared_future<uint64_t> pending;
        bool completed = false;
        std::future<void> controller;
        {
            group_grow::detail::OutputHandoff handoff;
            struct UnblockOnFailure
            {
                std::promise<void>& destroying;
                std::promise<void>& release;
                bool active = true;
                ~UnblockOnFailure()
                {
                    if (!active) return;
                    try { destroying.set_value(); } catch (...) {}
                    try { release.set_value(); } catch (...) {}
                }
            } unblock{destroying, release};
            pending = handoff.launch([&]
            {
                entered.set_value();
                release_future.get();
                completed = true;
                if (fail) throw std::runtime_error("consumer failed on destruction");
                return uint64_t{};
            });
            entered_future.get();
            controller = std::async(std::launch::async, [&]
            {
                destroying_future.get();
                bool const blocked = pending.wait_for(std::chrono::seconds(0)) == std::future_status::timeout;
                release.set_value();
                require(blocked, "output consumer finished before owner destruction");
            });
            destroying.set_value();
            unblock.active = false;
        }
        controller.get();
        require(completed, "output owner released its state before consumer completion");
        if (fail) rejects([&] { (void)pending.get(); });
        else require(pending.get() == 0, "output owner changed the completed result");
    }
}
void host_bucket_offsets()
{
    for (uint32_t const buckets : {16u, 4096u, 8192u}) {
        int const shift = buckets == 16 ? 24 : buckets == 4096 ? 16 : 15;
        for (size_t const rows : {0u, 1u, buckets * 63u, buckets * 64u, buckets * 129u}) {
            std::vector<uint32_t> keys(rows);
            // Empty prefixes at both ends, duplicates and a heavily skewed bucket.
            for (size_t i = 0; i < rows; ++i)
                keys[i] = uint32_t(i < rows / 2 ? 1 : 1 + (i - rows / 2) * (buckets - 3) / (rows - rows / 2)) << shift;
            auto const offsets = pos2gpu::host_match_offsets(keys.data(), rows, buckets, shift);
            require(offsets.size() == buckets + 1 && offsets.back() == rows, "match index lost its sentinel");
            for (uint32_t i = 0; i < buckets; ++i) {
                auto const expected = std::lower_bound(keys.begin(), keys.end(), i << shift) - keys.begin();
                require(offsets[i] == uint64_t(expected), "host match index lost a sorted bucket boundary");
            }
        }
    }
}

void fragment_partitions()
{
    pos2gpu::GpuPipelineConfig cfg{};
    cfg.k = 28;
    uint64_t const step = uint64_t{1} << 54;
    std::vector<uint64_t> const keys{3 * step, step, 1, step + 5, 0, 4 * step - 1, 1};
    std::vector<uint64_t> sorted(keys);
    std::sort(sorted.begin(), sorted.end());
    for (auto lanes : {1u, 3u, 8u, 11u, 16u, 24u}) {
        unsigned active = 0;
        cfg.host_threads = lanes;
        cfg.reserve_host_threads = [&](unsigned n) {
            require(!active && n && n <= lanes, "fragment partition exceeded the host grant");
            active = n;
            return std::shared_ptr<void>(nullptr, [&](void*) { active = 0; });
        };
        for (auto ranges : {2u, 4u}) {
            std::vector<uint64_t> ends(ranges + 1);
            std::vector<uint64_t> out(keys.size());
            auto const limit = ranges == 2 ? 5u : 3u;
            auto partition = [&](uint64_t rows) {
                return pos2gpu::detail::partition_fragments(cfg, keys.data(), keys.size(), out.data(), ends, rows);
            };
            require(!partition(limit - 1) && !active && out == std::vector<uint64_t>(keys.size()),
                    "an oversized range overwrote the fallback workspace");
            require(partition(limit) && !active && ends[0] == 0 && ends.back() == keys.size(),
                    "fragment partition lost a row or a host grant");
            for (unsigned i = 0; i < ranges; ++i) {
                require(ends[i] <= ends[i + 1] && ends[i + 1] - ends[i] <= limit,
                        "invalid fragment range");
                auto first = out.begin() + ends[i], last = out.begin() + ends[i + 1];
                require(std::all_of(first, last, [&](auto key) { return key / (4 * step / ranges) == i; }),
                        "fragment assigned to the wrong range");
                std::sort(first, last);
            }
            require(out == sorted, "partitioned sort lost repeated or boundary fragments");
            require(!pos2gpu::detail::partition_fragments(cfg, out.data(), out.size(), out.data(), ends, limit),
                    "overlapping partition buffers were accepted");
        }
    }
}

void host_merge_grants()
{
    pos2gpu::GpuPipelineConfig cfg{};
    for (unsigned limit : {1u, 2u}) {
        std::vector<uint64_t> values{9, 7, 5, 3, 1};
        std::vector<uint64_t> ends{0, 1, 2, 3, 4, 5};
        std::vector<unsigned> grants;
        std::atomic<unsigned> live{0};
        cfg.host_threads = limit;
        bool sharing = false;
        cfg.reserve_host_threads = [&](unsigned& lanes) {
            require(lanes && lanes <= cfg.host_threads && live.load() == 0, "merge exceeded the host grant");
            if (sharing) lanes = 1;
            grants.push_back(lanes);
            live = lanes;
            return std::shared_ptr<void>(nullptr, [&](void*) { live = 0; });
        };
        pos2gpu::detail::parallel_merge_tree(cfg, 5, ends, [&](size_t left, size_t mid, size_t right) {
            require(live.load() > 0, "merge ran outside its grant");
            std::inplace_merge(values.begin() + left, values.begin() + mid, values.begin() + right);
        });
        require(std::is_sorted(values.begin(), values.end()) && grants == std::vector<unsigned>{limit, 1, 1} &&
                live.load() == 0, "bounded merge changed data or retained a grant");
        rejects([&] {
            pos2gpu::detail::parallel_merge_tree(cfg, 5, ends, [&](size_t left, size_t, size_t) {
                if (left == 2) throw std::runtime_error("merge callback failed");
            });
        });
        require(live.load() == 0, "failed merge retained its grant");

        for (auto input : {std::vector<uint64_t>{3, 8, 2, 8, 1, 8, 7}, {4, 4, 1}, {9}}) {
            std::vector<uint64_t> boundaries{0};
            auto const rows = (input.size() + 3) / 4;
            for (unsigned tile = 0; tile < 4; ++tile) {
                auto const end = std::min(input.size(), size_t(boundaries.back()) + rows);
                std::sort(input.begin() + boundaries.back(), input.begin() + end);
                boundaries.push_back(end);
            }
            auto expected = input;
            auto staged = input;
            std::sort(expected.begin(), expected.end());
            grants.clear();
            pos2gpu::detail::merge_fragment_runs(cfg, input.data(), boundaries);
            require(input == expected, "final fragment merge changed or misplaced a row");
            auto const wanted = limit == 1 ? std::vector<unsigned>{1, 1} : std::vector<unsigned>{2};
            require(grants == wanted && !live, "final fragment merge did not share its bounded CPU grant");
            if (limit == 2) {
                auto copy = staged;
                grants.clear();
                sharing = true;
                pos2gpu::detail::merge_fragment_runs(cfg, copy.data(), boundaries);
                sharing = false;
                require(copy == expected && !live && grants == std::vector<unsigned>{1},
                        "single-lane fallback failed while sharing CPU with a digest");
            }
            std::vector<uint64_t> workspace(staged.size());
            for (auto lanes : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 11u, 16u, 24u}) {
                auto copy = staged;
                cfg.host_threads = lanes;
                grants.clear();
                pos2gpu::detail::merge_fragment_runs(cfg, copy.data(), boundaries, workspace.data());
                require(copy == expected && !live && grants == std::vector<unsigned>{std::min<unsigned>(lanes, copy.size())},
                        "staged fragment merge changed data or exceeded its CPU grant");
            }
            cfg.host_threads = limit;
        }
    }
}

void xs_tile_merge(unsigned k)
{
    struct Row { uint32_t match_info, x; };
    pos2gpu::GpuPipelineConfig cfg{};
    cfg.k = k;
    uint32_t const boundary = 1u << (cfg.k - 2);
    unsigned grant = 0;
    cfg.reserve_host_threads = [&](unsigned lanes) {
        require(!grant && lanes && lanes <= cfg.host_threads, "pair merge exceeded its CPU grant");
        grant = lanes;
        return std::shared_ptr<void>(nullptr, [&](void*) { grant = 0; });
    };
    for (unsigned lanes : {1u, 2u, 3u, 4u, 5u, 7u, 8u, 11u, 16u, 24u}) {
        cfg.host_threads = lanes;
        for (auto const& ends : std::vector<std::vector<uint64_t>>{
                 {0, 4, 8}, {0, 2, 4, 6, 8}, {0, 0, 0, 3, 8}, {0, 2, 4, 6, 8, 8},
                 {0, 2, 4, 6, 8, 8, 8, 8, 8}, {0, 0, 0, 1}}) {
            std::vector<uint32_t> keys(ends.back()), values(ends.back());
            std::vector<Row> rows(ends.back()), expected;
            for (size_t t = 1; t < ends.size(); ++t) {
                for (auto i = ends[t - 1]; i < ends[t]; ++i) {
                    keys[i] = i == ends[t - 1] ? boundary : 3 * boundary;
                    values[i] = static_cast<uint32_t>(i);
                    expected.push_back({keys[i], values[i]});
                }
            }
            std::stable_sort(expected.begin(), expected.end(), [](Row a, Row b) {
                return a.match_info < b.match_info;
            });
            auto column_keys = keys, column_values = values;
            unsigned const wanted = std::min({lanes, unsigned(ends.size() - 1), unsigned(keys.size())});
            auto const caller = std::this_thread::get_id();
            std::atomic<bool> helper_wrote{false};
            pos2gpu::detail::merge_pair_tiles(cfg, ends, column_keys.data(), column_values.data(),
                [&](uint64_t pos, uint32_t key, uint32_t value) {
                    require(grant == wanted, "final pair merge wrote outside its CPU grant");
                    if (std::this_thread::get_id() != caller) helper_wrote = true;
                    column_keys[pos] = key;
                    column_values[pos] = value;
                });
            require(helper_wrote == (wanted > 1) && !grant, "pair merge did not use or release its grant");
            for (size_t i = 0; i < expected.size(); ++i)
                require(column_keys[i] == expected[i].match_info && column_values[i] == expected[i].x,
                        "paired column merge changed the stable permutation");
            std::array<uint64_t, 5> starts{};
            pos2gpu::detail::merge_xs_tiles(cfg, ends, keys.data(), values.data(), rows.data(), starts);
            require(std::equal(rows.begin(), rows.end(), expected.begin(), [](Row a, Row b) {
                return a.match_info == b.match_info && a.x == b.x;
            }), "Xs merge changed the order of equal keys");
            std::array<uint64_t, 5> expected_starts{};
            for (auto const& row : expected) ++expected_starts[1 + row.match_info / boundary];
            for (size_t i = 1; i < expected_starts.size(); ++i) expected_starts[i] += expected_starts[i - 1];
            require(starts == expected_starts, "Xs merge misplaced an empty or nonempty T1 section");
        }
        std::vector<uint64_t> const ends{0, 2, 4};
        std::array<uint32_t, 4> keys{1, 1, 1, 1}, values{};
        rejects([&] {
            pos2gpu::detail::merge_pair_tiles(cfg, ends, keys.data(), values.data(),
                [](uint64_t pos, uint32_t, uint32_t) {
                    if (pos == 3) throw std::runtime_error("final merge writer failed");
                });
        });
        require(!grant, "failed final pair merge kept its CPU grant");
    }
}

void compact_transfer_layout()
{
    using group_grow::detail::PackedTransferLayout;
    auto empty = PackedTransferLayout(18, 0);
    require(!empty.validation_groups && !empty.payload_words && empty.metadata_words == empty.boundary_words,
            "empty compact output lost its boundaries");
    auto layout = PackedTransferLayout(22, group_grow::detail::packed_values_per_group + 1);
    require(layout.validation_groups == 2 && layout.payload_words == (2049u * 28 + 63) / 64,
            "compact output omitted a partial CUDA block or payload word");
    rejects([] { (void)PackedTransferLayout(28, uint64_t(UINT32_MAX) + 1); });
    require(!group_grow::valid_gpu_tier("pinned") && group_grow::valid_gpu_tier("tiny"),
            "native tier selection exposed an unsupported algorithm");
}
} // namespace

int main()
{
    static_assert(!std::is_copy_constructible_v<group_grow::GpuProducer::BorrowedFragments>);
    static_assert(std::is_nothrow_move_constructible_v<group_grow::GpuProducer::BorrowedFragments>);
    static_assert(std::is_nothrow_move_assignable_v<group_grow::GpuProducer::BorrowedFragments>);
    try
    {
        match_bucket_capacity();
        std::array<uint64_t, 3> window{};
        std::array<uint64_t, 8> const source{0, 0, 1, 3, 3, 5, 9, 12};
        Consumer consumer;
        consumer.window = window.data();
        consumer.total = source.size();
        pos2gpu::GpuFragmentSink sink{window, &consumer, Consumer::append};
        size_t transfers = 0;
        auto transfer = [&](std::span<uint64_t> tile, uint64_t offset)
        {
            require(offset <= source.size() && tile.size() <= source.size() - offset,
                    "transfer exceeds source bounds");
            ++transfers;
            std::copy_n(source.begin() + offset, tile.size(), tile.begin());
        };
        sink.drain(source.size(), transfer);
        require(std::equal(source.begin(), source.end(), consumer.received.begin(), consumer.received.end()),
                "tiled output changed fragment order or data");
        require(consumer.sizes == std::vector<size_t>{3, 3, 2}, "short final tile was not preserved");
        require(transfers == consumer.sizes.size(), "transfer/consume calls differ");

        struct HostSource {
            std::span<uint64_t const> source;
            size_t read = 0;
            bool called = false;
        } host{source};
        pos2gpu::GpuFragmentSink host_sink{window, &host, [](void* state, std::span<uint64_t const> tile, uint64_t total) {
            auto& view = *static_cast<HostSource*>(state);
            require(total == view.source.size() && tile.size() == std::min<size_t>(3, total - view.read),
                    "host output changed its tile bound or declared count");
            if (!tile.empty()) require(tile.data() == view.source.data() + view.read, "host output copied a sorted tile");
            view.read += tile.size();
            view.called = true;
        }};
        host_sink.drain_host(source);
        require(host.read == source.size(), "host output omitted a fragment");
        host = {{}, 0, false};
        host_sink.drain_host({});
        require(host.called, "empty host output skipped its consumer");
        {
            pos2gpu::ScopedAsyncErrors errors(std::make_shared<pos2gpu::AsyncErrorLog>());
            pos2gpu::record_async_error("host output failure");
            host.called = false;
            rejects([&] { host_sink.drain_host({}); });
            require(!host.called, "failed empty host output reached its consumer");
        }

        consumer.received.clear();
        consumer.sizes.clear();
        consumer.total = 0;
        transfers = 0;
        sink.drain(0, transfer);
        require(transfers == 0 && consumer.sizes == std::vector<size_t>{0},
                "empty output must notify the consumer without a transfer");

        consumer.sizes.clear();
        consumer.total = source.size();
        consumer.fail = true;
        rejects([&] { sink.drain(source.size(), transfer); });
        require(transfers == 1 && consumer.sizes == std::vector<size_t>{3},
                "consumer exception did not stop output reuse");
        consumer.fail = false;
        consumer.sizes.clear();
        rejects([&]
        {
            sink.drain(source.size(), [](std::span<uint64_t>, uint64_t)
            { throw std::runtime_error("transfer failed"); });
        });
        require(consumer.sizes.empty(), "failed transfer reached the consumer");

        // A failed consumer or transfer leaves no delivery state behind.
        sink.drain(source.size(), transfer);
        require(std::equal(source.begin(), source.end(), consumer.received.begin(), consumer.received.end()),
                "output could not be reused after an exception");

        pos2gpu::GpuFragmentSink no_window{{}, &consumer, Consumer::append};
        rejects([&] { no_window.drain(source.size(), transfer); });
        pos2gpu::GpuFragmentSink no_consumer{window, &consumer, nullptr};
        rejects([&] { no_consumer.drain(source.size(), transfer); });
        host_bucket_offsets();
        fragment_partitions();
        host_merge_grants();
        xs_tile_merge(18);
        xs_tile_merge(28);
        compact_transfer_layout();
        overlapped_output(source);
        sorted_device_output();
        member_output(source);
        batch_output_slots();
        output_destruction();
        std::cout << "bounded GPU output handoff checks passed\n";
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
