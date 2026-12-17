#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/GroupGpu.hpp"
#include "host/GpuCleanup.hpp"
#include "host/GroupGpuPacked.hpp"

#include "gpu/SyclBackend.hpp"
#include "gpu/GpuDeviceList.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/ResidentSizing.hpp"
#include "host/GpuPipeline.hpp"
#include "host/HostGuard.hpp"
#include "host/HostPinnedPool.hpp"
#include "host/HostRamPolicy.hpp"
#include "host/PoolSizing.hpp"
#include "host/VramBudget.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#ifdef XCHPLOT2_HAVE_CUB
namespace pos2gpu { bool cuda_host_allocations_are_locked(int device_ordinal); }
#endif

namespace group_grow
{
namespace
{
// Same fixed runtime/process allowance as GpuBufferPool.cpp's host estimates.
// Pinned allocations and the owning output are accounted for separately below.
constexpr uint64_t runtime_host_bytes = uint64_t(1300) << 20;
// Match the production spill engine's aggregate pinned staging allocation.
// The device drain splits it into alternating windows without growing the budget.
constexpr uint64_t transfer_window_bytes = pos2gpu::GpuFragmentSink::window_bytes;
static_assert(transfer_window_bytes <= pos2gpu::resident::page_bytes);

bool locked_host_allocations(sycl::queue const& queue)
{
    auto const device = queue.get_device();
    // Host USM is allocated by the context. A mixed GPU context need not
    // use this device's allocator for its host buffers.
    for (auto const& other : queue.get_context().get_devices())
        if (!other.is_cpu() && other != device) return false;
    if (device.get_backend() == sycl::backend::hip) return true;
#ifdef XCHPLOT2_HAVE_CUB
    if (device.get_backend() == sycl::backend::cuda)
        return pos2gpu::cuda_host_allocations_are_locked(device.AdaptiveCpp_device_id().get_id());
#endif
    return false;
}

uint64_t wall_stamp()
{
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct AddWallTime
{
    uint64_t& total;
    uint64_t begin;
    AddWallTime(uint64_t& total_, bool enabled) : total(total_), begin(enabled ? wall_stamp() : 0) {}
    ~AddWallTime() { if (begin) total += wall_stamp() - begin; }
};

// These are host wall intervals, sharing steady_clock's epoch with controller
// diagnostics. Copy waits are residual blocking after overlap, not copy engine
// execution time. Pipeline phase timing and an external device timeline remain
// necessary to distinguish kernel execution from runtime/host work.
struct OutputWallTimings
{
    bool enabled, complete = false, observes_copy_wait = false;
    char const* event;
    uint64_t member, begin;
    uint64_t submit_ns = 0, transfer_wait_ns = 0, consume_ns = 0, slot_wait_ns = 0, bytes = 0;
    uint64_t device_copy_ns = 0, profiled_copies = 0, copy_profile_failures = 0;

    OutputWallTimings(bool enabled_, char const* event_, uint64_t member_)
        : enabled(enabled_), event(event_), member(member_), begin(enabled ? wall_stamp() : 0) {}
    ~OutputWallTimings()
    {
        if (!enabled) return;
        uint64_t const end = wall_stamp();
        std::fprintf(stderr, "[grow-gpu-timing] event=%s member=%llu begin_ns=%llu end_ns=%llu "
            "status=%s copy_wait_observed=%u submit_wall_ns=%llu transfer_wait_wall_ns=%llu "
            "consume_wall_ns=%llu output_slot_wait_wall_ns=%llu transfer_bytes=%llu "
            "device_copy_ns=%llu profiled_copies=%llu copy_profile_failures=%llu\n",
            event, static_cast<unsigned long long>(member), static_cast<unsigned long long>(begin),
            static_cast<unsigned long long>(end), complete ? "complete" : "failed", unsigned(observes_copy_wait),
            static_cast<unsigned long long>(submit_ns), static_cast<unsigned long long>(transfer_wait_ns),
            static_cast<unsigned long long>(consume_ns), static_cast<unsigned long long>(slot_wait_ns),
            static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(device_copy_ns),
            static_cast<unsigned long long>(profiled_copies), static_cast<unsigned long long>(copy_profile_failures));
    }
};

struct TimedCopyEvent
{
    sycl::queue& queue;
    sycl::event event;
    OutputWallTimings& wall;
    bool profile_event;
    void wait_and_throw()
    {
        {
            AddWallTime const timing(wall.transfer_wait_ns, wall.enabled);
            pos2gpu::sycl_backend::finish_copy(queue, event);
        }
        if (profile_event)
        {
            try
            {
                auto const start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
                auto const end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
                if (end >= start)
                {
                    wall.device_copy_ns += end - start;
                    ++wall.profiled_copies;
                }
                else ++wall.copy_profile_failures;
            }
            catch (sycl::exception const&) { ++wall.copy_profile_failures; }
        }
    }
};

template<class T, void (*Free)(T*)>
struct FreePinned
{
    uint64_t bytes = 0;
    void operator()(T* p) const noexcept
    {
        if (p) pos2gpu::release_gpu_memory("group pinned buffer", bytes, &pos2gpu::GpuCleanupCharges::host, [&] { Free(p); });
    }
};
using PinnedU64 = std::unique_ptr<uint64_t, FreePinned<uint64_t, pos2gpu::streaming_free_pinned_uint64>>;
using PinnedU32 = std::unique_ptr<uint32_t, FreePinned<uint32_t, pos2gpu::streaming_free_pinned_uint32>>;

pos2gpu::StreamingTier stream_tier(std::string_view name)
{
    using enum pos2gpu::StreamingTier;
    if (name == "plain") return Plain;
    if (name == "compact") return Compact;
    if (name == "minimal") return Minimal;
    if (name == "tiny") return Tiny;
    if (name == "pinned") return Pinned;
    throw std::invalid_argument("Unknown streaming tier");
}

std::string_view fitting_streaming_tier(int k, int strength, uint64_t room, uint64_t margin,
                                       std::string_view start = {})
{
    bool eligible = start.empty();
    for (std::string_view tier : {"plain", "compact", "minimal", "tiny"})
    {
        // The same tier may still fit with a smaller k28 layout.
        if (tier == start) eligible = true;
        if (eligible && pos2gpu::vram_fits(room, pos2gpu::streaming_plan(k, stream_tier(tier), strength, room).peak, margin)) return tier;
    }
    return {};
}

bool share_tiny_tables(int k, sycl::queue const& queue)
{
    return k == 28 && pos2gpu::sycl_backend::supports_host_partition(queue.get_device(), k);
}

uint64_t host_peak(int k, int strength, std::string_view tier, uint64_t capacity, sycl::queue const& queue, pos2gpu::resident::Workspace packed, bool tiled = false)
{
    uint64_t baseline;
    if (tier == "pool" || tier == "plain") baseline = pos2gpu::streaming_plain_host_bytes(k);
    else if (packed) baseline = pos2gpu::streaming_plain_host_bytes(k) + pos2gpu::resident::staging_bytes(stream_tier(tier), packed);
    else if (tier == "compact") baseline = pos2gpu::streaming_compact_host_bytes(k);
    else if (tier == "minimal")
    {
        // The group adapter always supplies the full T3 and metadata
        // tables. Minimal borrows them for keys, X-bits and the merge.
        baseline = pos2gpu::streaming_minimal_host_bytes(k, strength) - pos2gpu::streaming_table_reuse_bytes(capacity, false);
    }
    else
    {
        baseline = pos2gpu::streaming_tiny_host_bytes(k, strength);
        if (share_tiny_tables(k, queue)) baseline -= pos2gpu::streaming_table_reuse_bytes(capacity, true);
    }
    // A tiled consumer normally uses just the transfer window. A lease
    // on a packed host table also removes the last batch output slot.
    bool const lend = packed && packed.can_lend_output(stream_tier(tier));
    bool const window_only = tiled && (tier == "plain" || tier == "compact" ||
        tier == "minimal" || share_tiny_tables(k, queue));
    return pos2gpu::host_bytes_with_drain_slots(baseline, capacity, pos2gpu::GpuBufferPool::kNumPinnedBuffers,
                                               lend || window_only ? 0 : 1);
}

pos2gpu::resident::Plan group_layout(int k, int strength, std::string_view tier, uint64_t capacity,
    sycl::queue const& queue, uint64_t room, uint64_t budget)
{
    auto const selected = stream_tier(tier);
    auto select = [&](auto preference, uint64_t saving = UINT64_MAX) {
        return pos2gpu::streaming_plan(k, selected, strength, room, preference, saving);
    };
    return pos2gpu::host_streaming_plan(selected, budget, select, [&](auto packed) {
        return host_peak(k, strength, tier, capacity, queue, packed);
    });
}

bool packed_window_fits(int k, uint64_t capacity, uint64_t window)
{
    return capacity <= UINT32_MAX && detail::PackedTransferLayout(k, capacity).metadata_words <= window / 2;
}

// Track the same optional scratch thresholds used by the active matcher.
enum DeviceMode : unsigned {
    overlap_output = 1, compact_output = 2, full_match = 4, staged_match = 8
};
unsigned device_modes(int k, uint64_t capacity, std::string_view tier, uint64_t match, uint64_t staged,
    uint64_t floor, uint64_t room, bool overlap, bool compact, bool preserve)
{
    if (room < floor) return 0;
    auto spare = room - floor;
    auto fits = [&](uint64_t bytes) {
        return bytes <= spare && (!preserve || detail::preserves_match_scratch(spare, spare - bytes, match));
    };
    unsigned modes = 0;
    if (tier == "pool" && overlap && fits(capacity * sizeof(uint64_t)))
    {
        modes |= overlap_output; spare -= capacity * sizeof(uint64_t);
        if (compact)
        {
            auto const window = std::min(capacity, transfer_window_bytes / sizeof(uint64_t));
            auto const packed = ((window + 1) / 2) * sizeof(uint64_t);
            if (packed_window_fits(k, capacity, window) && fits(packed))
            { modes |= compact_output; spare -= packed; }
        }
    }
    if (spare >= match) modes |= full_match;
    if (staged && spare >= staged) modes |= staged_match;
    return modes;
}
} // namespace

struct GpuProducer::Impl
{
    int k, strength;
    GpuProducerOptions options;
    uint64_t capacity;
    uint64_t twophase_budget_bytes = 0, base_device_floor = 0;
    pos2gpu::resident::Workspace packed_workspace = {};
    unsigned initial_device_modes = 0;
    pos2gpu::GpuMatchPlan match;
    bool profile = false;
    bool locked_output = false;
    bool prepared_borrowed_output = false;
    bool copy_event_profiling = false;
    uint64_t profile_member = 0;
    sycl::queue* queue = nullptr;
    detail::OutputHandoff handoff;
    std::string selected;
    std::unique_ptr<pos2gpu::GpuBufferPool> pool;
    pos2gpu::sycl_backend::QueuePtr copy_queue;
    uint64_t* device_output = nullptr;
    uint64_t* device_packed = nullptr;
    uint64_t packed_scratch_words = 0;
    pos2gpu::HostPinnedPool host_pool;
    PinnedU64 output, transfer, meta, t3, t2_meta;
    PinnedU32 keys, xbits;

    Impl(int k_, int strength_, GpuProducerOptions options_)
        : k(k_), strength(strength_), options(std::move(options_)), capacity(0)
    {
        profile = options.profile || pos2gpu::plot_runtime_options().phase_timing;
        pos2gpu::validate_plot_parameters(k, strength);
        if (!valid_gpu_tier(options.tier))
            throw std::invalid_argument("GPU tier must be auto, pool, plain, compact, minimal, tiny, or pinned");
        if (pos2gpu::host_guard_on())
            throw std::invalid_argument("GPU growth RAM admission requires --host-guard off");
        if (options.device_id == -1) options.device_id = pos2gpu::default_gpu_device();
        if (options.device_id < 0 || options.device_id >= pos2gpu::gpu_device_count())
            throw std::invalid_argument("GPU device index is outside the available GPU inventory");
        pos2gpu::bind_current_device(options.device_id);
        capacity = pos2gpu::match_phase_capacity(k, k < 28 ? 2 : k - 26);
        for (auto* buffer : {&output, &meta, &t2_meta}) buffer->get_deleter().bytes = capacity * sizeof(uint64_t);
        transfer.get_deleter().bytes = transfer_capacity() * sizeof(uint64_t);
        for (auto* buffer : {&keys, &xbits}) buffer->get_deleter().bytes = capacity * sizeof(uint32_t);
        queue = &pos2gpu::sycl_backend::queue();
        locked_output = locked_host_allocations(*queue);
        // Match production admission: discard earlier cached scratch before
        // sampling free VRAM, and reserve the complete path peak before grants.
        pos2gpu::sycl_backend::set_twophase_budget(*queue, 0);
        auto memory_before_pool = pos2gpu::query_device_memory();
        if (options.max_vram_bytes)
            memory_before_pool.free_bytes = std::min<uint64_t>(memory_before_pool.free_bytes, options.max_vram_bytes);
        auto const margin = pos2gpu::vram_safety_margin();

        if (options.tier == "auto" || options.tier == "pool")
        {
            try
            {
                pool = std::make_unique<pos2gpu::GpuBufferPool>(k, strength, false, options.max_vram_bytes);
                // pair_a is lazy. Free VRAM after construction cannot safely
                // grant scratch without also reserving that full allocation.
                auto const required = pool->storage_bytes + pool->pair_a_bytes +
                    pool->pair_b_bytes + pool->sort_scratch_bytes + sizeof(uint64_t);
                twophase_budget_bytes = pos2gpu::vram_scratch_budget(
                    memory_before_pool.free_bytes, required, margin);
                auto const overlap_budget = pos2gpu::vram_scratch_budget(
                    memory_before_pool.free_bytes, required + capacity * sizeof(uint64_t), margin);
                base_device_floor = required + margin;
                match = pos2gpu::gpu_match_plan(k, strength, capacity, "pool");
                initial_device_modes = device_modes(k, capacity, "pool", match.match_bytes, match.staged_bytes, base_device_floor,
                    memory_before_pool.free_bytes, options.member_overlap, options.compact_transfer, options.preserve_match_scratch);
                if (initial_device_modes & overlap_output)
                {
                    // This optional allocation must not turn an otherwise
                    // admitted pooled run into CPU/streaming fallback when a
                    // concurrent GPU tenant takes the extra headroom.
                    pos2gpu::sycl_backend::QueuePtr candidate_queue;
                    try
                    {
                        // Construct the optional queue before allocating its
                        // slot, so queue failure has no device allocation to
                        // unwind. Both failures leave the serial pool usable.
                        if (profile)
                        {
                            try
                            {
                                candidate_queue = pos2gpu::sycl_backend::make_queue(queue->get_context(),
                                    queue->get_device(), pos2gpu::sycl_backend::queue_error_handler(queue->get_device()),
                                    sycl::property_list{sycl::property::queue::in_order{},
                                                        sycl::property::queue::enable_profiling{}});
                                copy_event_profiling = true;
                            }
                            catch (sycl::exception const& e) { if (pos2gpu::is_gpu_device_loss(e.what())) throw; }
                        }
                        if (!candidate_queue)
                            candidate_queue = pos2gpu::sycl_backend::make_queue(queue->get_context(),
                                queue->get_device(), pos2gpu::sycl_backend::queue_error_handler(queue->get_device()),
                                sycl::property::queue::in_order{});
                    }
                    catch (std::exception const& e) { if (pos2gpu::is_gpu_device_loss(e.what())) throw; }
                    if (candidate_queue)
                    {
                        auto allocate = [&](size_t count) {
                            return pos2gpu::sycl_backend::try_allocation(*queue, sycl::usm::alloc::device, [&] {
                                return sycl::malloc_device<uint64_t>(count, *queue);
                            });
                        };
                        auto release = [&](uint64_t* ptr) {
                            pos2gpu::release_gpu_memory("GPU device output", capacity * sizeof(uint64_t),
                                &pos2gpu::GpuCleanupCharges::device, [&] { sycl::free(ptr, *queue); }, true);
                        };
                        std::unique_ptr<uint64_t, decltype(release)> candidate_output(allocate(capacity), release);
                        if (candidate_output)
                        {
                            // Reserve the slot and the lazy pair_a together,
                            // then grant only the remaining match scratch.
                            twophase_budget_bytes = overlap_budget;
                            // Packed transport is optional even when raw
                            // member overlap fits. Reserve its complete tile
                            // beside the lazy pool and independent output;
                            // preserve an already admitted fast match path.
                            if (initial_device_modes & compact_output)
                            {
                                uint64_t const words = (transfer_capacity() + 1) / 2;
                                uint64_t const packed_budget = overlap_budget - words * sizeof(uint64_t);
                                device_packed = allocate(words);
                                if (device_packed)
                                {
                                    packed_scratch_words = words;
                                    twophase_budget_bytes = packed_budget;
                                }
                            }
                            device_output = candidate_output.release();
                            copy_queue = std::move(candidate_queue);
                        }
                    }
                }
                selected = "pool";
                return;
            }
            catch (pos2gpu::InsufficientVramError const&)
            {
                if (options.tier == "pool") throw;
            }
        }
        auto memory = pos2gpu::query_device_memory();
        if (options.max_vram_bytes)
            memory.free_bytes = std::min<uint64_t>(memory.free_bytes, options.max_vram_bytes);
        selected = options.tier;
        if (selected == "auto")
        {
            auto const tier = fitting_streaming_tier(k, strength, memory.free_bytes, margin);
            selected = tier.empty() ? "tiny" : tier;
        }
        auto const layout = group_layout(k, strength, selected, capacity, *queue, memory.free_bytes,
            options.host_workspace_budget);
        packed_workspace = layout.workspace;
        auto const required = layout.peak;
        if (!pos2gpu::vram_fits(memory.free_bytes, required, margin))
            throw pos2gpu::InsufficientVramError(selected + " tier needs " +
                pos2gpu::fmt_alloc_bytes(pos2gpu::vram_peak_with_margin(required, margin)) +
                " including the VRAM buffer. The plotting budget is " + pos2gpu::fmt_alloc_bytes(memory.free_bytes));
        base_device_floor = required + margin;
        twophase_budget_bytes = pos2gpu::vram_scratch_budget(memory.free_bytes, required, margin);
    }

    ~Impl()
    {
        // The queue belongs to the worker thread and outlives this adapter.
        // Match production queue cleanup: wait for users, release the shared
        // device cache, and report cleanup failure without throwing on unwind.
        if (!queue) return;
        auto cleanup = [](char const* name, auto&& action)
        {
            try { action(); }
            catch (sycl::exception const& error)
            {
                pos2gpu::record_async_error(error.what());
                std::fprintf(stderr, "%s cleanup failed: %s\n", name, error.what());
            }
            catch (std::exception const& error)
            { std::fprintf(stderr, "%s cleanup failed: %s\n", name, error.what()); }
            catch (...)
            { std::fprintf(stderr, "%s cleanup failed: unknown exception\n", name); }
        };
        cleanup("GPU output", [&] { handoff.finish(); });
        // Borrowed and tiled pipelines can fail at a host-side check before
        // their last wait. Surface pending driver errors before releasing USM.
        cleanup("GPU generation queue", [&] { pos2gpu::sycl_backend::finish_queue(*queue); });
        if (device_output)
        {
            // A completed wait can still report an asynchronous error. Attempt
            // every remaining wait/free independently instead of leaking all
            // later resources after the first error.
            cleanup("GPU copy queue", [&] { pos2gpu::sycl_backend::finish_queue(*copy_queue); });
            pos2gpu::release_gpu_memory("GPU device output", capacity * sizeof(uint64_t), &pos2gpu::GpuCleanupCharges::device,
                [&] { sycl::free(device_output, *queue); });
            if (device_packed)
                pos2gpu::release_gpu_memory("GPU compact output", packed_scratch_words * sizeof(uint64_t),
                    &pos2gpu::GpuCleanupCharges::device, [&] { sycl::free(device_packed, *queue); });
        }
        if (pos2gpu::gpu_cleanup_charges) pos2gpu::sycl_backend::retire_worker_twophase_scratch(*queue);
        else cleanup("two-phase scratch", [&] { pos2gpu::sycl_backend::release_twophase_scratch(*queue); });
    }

    void check_generation() const
    {
        handoff.check_generation();
    }

    void check_backend_result() const
    {
        pos2gpu::sycl_backend::deliver_async_errors(*queue);
        if (pos2gpu::async_error_count())
            throw std::runtime_error("GPU member generation reported an asynchronous backend error: " +
                                     pos2gpu::first_async_error());
    }

    uint64_t next_profile_member() { return profile ? ++profile_member : 0; }

    uint64_t finish_output(uint64_t member = 0)
    {
        if (!profile || !handoff.pending()) { handoff.finish(); return 0; }
        OutputWallTimings wall(true, "output-slot-wait", member);
        handoff.finish();
        wall.complete = true;
        return wall_stamp() - wall.begin;
    }

    uint64_t transfer_capacity() const
    {
        return std::min(capacity, transfer_window_bytes / sizeof(uint64_t));
    }

    void drain_packed(std::span<uint64_t const> fragments, std::span<uint64_t> scratch,
                      std::function<void(PackedFragmentTile const&, uint64_t)> const& consume_packed,
                      sycl::queue& queue, OutputWallTimings& wall)
    {
        auto const count = fragments.size();
        if (count > capacity) throw std::runtime_error("GPU producer fragment count exceeds the admitted bound");
        bool const profile_events = wall.enabled && queue.has_property<sycl::property::queue::enable_profiling>();
        try
        {
            detail::PackedTransferLayout const layout(k, count);
            if (layout.metadata_words > scratch.size() ||
                layout.metadata_words > transfer_capacity() / 2)
                throw std::logic_error("GPU compact metadata exceeds the admitted transfer window");
            auto validated = detail::launch_validate_packed_fragments(k, fragments.data(), count,
                scratch.data(), queue);
            TimedCopyEvent metadata{queue, queue.memcpy(transfer_data(), scratch.data(),
                layout.metadata_words * sizeof(uint64_t), validated), wall, profile_events};
            wall.bytes += layout.metadata_words * sizeof(uint64_t);
            metadata.wait_and_throw();
            pos2gpu::check_gpu_output();
            PackedMemberValidation validation;
            auto const* summaries = reinterpret_cast<PackedMemberValidation const*>(
                transfer_data() + layout.boundary_words);
            for (uint64_t group = 0; group < layout.validation_groups; ++group)
            {
                uint64_t const expected = std::min(detail::packed_values_per_group,
                    count - group * detail::packed_values_per_group);
                auto const summary = summaries[group];
                if (summary.checked_count != expected || (summary.flags & ~PackedMemberValidation::known_flags))
                    throw std::runtime_error("GPU compact validation coverage or flags differ");
                validation.checked_count += summary.checked_count;
                validation.flags |= summary.flags;
            }
            if (validation.checked_count != count ||
                (validation.flags & (PackedMemberValidation::out_of_range | PackedMemberValidation::unsorted)))
                throw std::runtime_error("GPU compact fragments are unsorted or out of range");
            if (pos2gpu::async_error_count())
                throw std::runtime_error("GPU compact validation reported an asynchronous backend error: " +
                                         pos2gpu::first_async_error());
            {
                AddWallTime const timing(wall.consume_ns, wall.enabled);
                consume_packed({{reinterpret_cast<uint32_t const*>(transfer_data()),
                    size_t(layout.boundary_count)}, {}, validation}, count);
            }
            struct Context
            {
                std::function<void(PackedFragmentTile const&, uint64_t)> const& consume;
                uint64_t count;
                OutputWallTimings& wall;
            } context{consume_packed, count, wall};
            pos2gpu::GpuFragmentSink sink;
            sink.pinned_window = {transfer_data(), transfer_capacity()};
            sink.context = &context;
            sink.consume = [](void* opaque, std::span<uint64_t const> words, uint64_t)
            {
                auto const& context = *static_cast<Context const*>(opaque);
                if (words.empty()) return; // Empty members completed in the prelude.
                AddWallTime const timing(context.wall.consume_ns, context.wall.enabled);
                context.consume({{}, words, {}}, context.count);
            };
            sink.drain_overlapped(layout.payload_words, [&](std::span<uint64_t> tile, uint64_t offset)
            {
                if (tile.size() > scratch.size())
                    throw std::logic_error("GPU compact payload exceeds the admitted device tile");
                auto packed = detail::launch_pack_fragment_words(k, fragments.data(), count, offset,
                    tile.size(), scratch.data(), queue);
                AddWallTime const timing(wall.submit_ns, wall.enabled);
                auto event = queue.memcpy(tile.data(), scratch.data(), tile.size_bytes(), packed);
                wall.bytes += tile.size_bytes();
                return TimedCopyEvent{queue, std::move(event), wall, profile_events};
            }, [&] { pos2gpu::sycl_backend::finish_queue(queue); });
            if (pos2gpu::async_error_count())
                throw std::runtime_error("GPU compact output reported an asynchronous backend error: " +
                                         pos2gpu::first_async_error());
        }
        catch (...)
        {
            try { pos2gpu::sycl_backend::finish_queue(queue); } catch (...) {}
            throw;
        }
    }

    void release_full_output()
    {
        if (pool) pool->release_pinned(0);
        else release(output);
    }

    uint64_t* transfer_data() const
    {
        if (transfer) return transfer.get();
        // A packed match finishes before the sink runs. Metadata A is
        // retired even when Tiny keeps its sorted fragments in table B.
        auto* window = meta.get();
        if (!window || !can_lend_output()) throw std::logic_error("GPU transfer window unavailable");
        return window;
    }

    void prepare_tiled_output()
    {
        release_full_output();
        if (can_lend_output())
        {
            (void)scratch(false);
            return;
        }
        if (!transfer)
            transfer.reset(pos2gpu::streaming_alloc_pinned_uint64(transfer_capacity()));
        if (!transfer) throw std::runtime_error("GPU growth pinned transfer allocation failed");
    }

    pos2gpu::GpuPipelineConfig config(std::array<uint8_t, 32> const& plot_id) const
    {
        pos2gpu::GpuPipelineConfig result{};
        result.plot_id = plot_id;
        result.k = k;
        result.strength = strength;
        result.profile = options.profile;
        result.host_threads = options.host_threads;
        result.reserve_host_threads = options.reserve_host_threads;
        result.twophase_budget_bytes = twophase_budget_bytes;
        return result;
    }

    pos2gpu::StreamingPinnedScratch scratch(bool full_output)
    {
        if (full_output && !output) output.reset(pos2gpu::streaming_alloc_pinned_uint64(capacity));
        pos2gpu::StreamingPinnedScratch result{};
        result.pool = &host_pool;
        result.max_device_bytes = base_device_floor + twophase_budget_bytes;
        result.packed_workspace = packed_workspace;
        result.twophase_budget_bytes = twophase_budget_bytes;
        result.plain_mode = selected == "plain";
        result.tiny_mode = selected == "tiny" || selected == "pinned";
        result.pinned_mode = selected == "pinned";
        result.reuse_tiny_metadata = result.tiny_mode && (packed_workspace || share_tiny_tables(k, *queue));
        if (selected == "minimal" || result.tiny_mode)
        {
            result.t2_tile_count = 8;
            result.gather_tile_count = 4;
        }
        if (!result.plain_mode)
        {
            if (!meta) {
                auto const rows = capacity - packed_workspace.device_meta_rows();
                meta.get_deleter().bytes = rows * sizeof(uint64_t);
                meta.reset(pos2gpu::streaming_alloc_pinned_uint64(rows));
            }
            bool const separate_keys = packed_workspace ? selected != "compact" : selected != "minimal";
            bool const allocate_t3 = !packed_workspace && !result.reuse_tiny_metadata;
            bool const need_keys = separate_keys && !packed_workspace.device_keys();
            bool const need_xbits = separate_keys && packed_workspace.host_xbits();
            auto allocate = [&](PinnedU32& buffer, size_t packed_entries) {
                auto const entries = packed_workspace ? packed_entries : capacity;
                buffer.get_deleter().bytes = entries * sizeof(uint32_t);
                buffer.reset(pos2gpu::streaming_alloc_pinned_uint32(entries));
            };
            if (need_keys && !keys) allocate(keys, packed_workspace.host_key_words());
            if (need_xbits && !xbits) allocate(xbits, pos2gpu::resident::aux_words);
            if (allocate_t3 && !t3) {
                auto const entries = selected == "compact" ? pos2gpu::compact_t3_park_entries(capacity) : capacity;
                t3.get_deleter().bytes = entries * sizeof(uint64_t);
                t3.reset(pos2gpu::streaming_alloc_pinned_uint64(entries));
            }
            if (result.tiny_mode && !t2_meta)
                t2_meta.reset(pos2gpu::streaming_alloc_pinned_uint64(capacity));
            if (!meta || (need_keys && !keys) || (need_xbits && !xbits) ||
                (allocate_t3 && !t3) || (result.tiny_mode && !t2_meta))
                throw std::runtime_error("GPU growth pinned scratch allocation failed");
            result.h_meta = meta.get();
            result.h_keys_merged = keys.get();
            result.h_t2_xbits = xbits.get();
            result.h_t3 = t3.get();
            result.h_t2_meta = t2_meta.get();
            result.reuse_fragment_storage = allocate_t3 && result.gather_tile_count > 1;
        }
        if (full_output && !output) throw std::runtime_error("GPU growth pinned output allocation failed");
        // All host tables remain in RAM. Device match scratch is bounded by
        // the production grant above; an insufficient grant falls back in-place.
        return result;
    }

    bool can_lend_output() const
    {
        return packed_workspace && packed_workspace.can_lend_output(stream_tier(selected));
    }

    uint64_t output_bytes() const
    {
        if (pool && pool->h_pinned_t3[0]) return pool->pinned_bytes;
        return output ? capacity * sizeof(uint64_t) : 0;
    }

    template<class T, void (*Free)(T*)>
    void release(std::unique_ptr<T, FreePinned<T, Free>>& buffer)
    {
        if (!buffer) return;
        pos2gpu::sycl_backend::finish_queue(*queue);
        auto* owned = buffer.release();
        pos2gpu::checked_gpu_free(buffer.get_deleter().bytes, &pos2gpu::GpuCleanupCharges::host,
            [&] { Free(owned); });
    }

    uint64_t retained() const
    {
        uint64_t bytes = runtime_host_bytes + sizeof(Impl) + host_pool.live_bytes();
        if (pool && pool->h_pinned_t3[0]) bytes += pool->pinned_bytes;
        for (auto const* buffer : {&output, &meta, &t3, &t2_meta})
            if (*buffer) bytes += buffer->get_deleter().bytes;
        for (auto const* buffer : {&keys, &xbits})
            if (*buffer) bytes += buffer->get_deleter().bytes;
        if (transfer) bytes += transfer_capacity() * sizeof(uint64_t);
        return bytes;
    }
};

GpuProducer::GpuProducer(int k, int strength, GpuProducerOptions options)
    : impl_(std::make_unique<Impl>(k, strength, std::move(options))) {}
GpuProducer::~GpuProducer() = default;

std::vector<GpuProducerPreflight> GpuProducer::preflight_profiles(int k, int strength,
    GpuProducerOptions const& options, bool current)
{
    pos2gpu::validate_plot_parameters(k, strength);
    if (!valid_gpu_tier(options.tier))
        throw std::invalid_argument("GPU tier must be auto, pool, plain, compact, minimal, tiny, or pinned");
    if (pos2gpu::host_guard_on())
        throw std::invalid_argument("GPU growth RAM admission requires --host-guard off");
    int const device = options.device_id == -1 ? pos2gpu::default_gpu_device() : options.device_id;
    if (device < 0 || device >= pos2gpu::gpu_device_count())
        throw std::invalid_argument("GPU device index is outside the available GPU inventory");
    pos2gpu::bind_current_device(device);
    auto const adapter_host_bytes = runtime_host_bytes + sizeof(Impl);
    uint64_t room = UINT64_MAX;
    if (current)
    {
        room = pos2gpu::query_device_memory().free_bytes;
        if (options.max_vram_bytes) room = std::min(room, options.max_vram_bytes);
    }
    auto const capacity = pos2gpu::match_phase_capacity(k, k < 28 ? 2 : k - 26);
    auto const margin = pos2gpu::vram_safety_margin();
    auto const identity = pos2gpu::gpu_physical_identity(device);
    std::vector<GpuProducerPreflight> result;
    auto const window = std::min<uint64_t>(capacity * sizeof(uint64_t), transfer_window_bytes);
    auto append = [&](char const* tier, uint64_t device, uint64_t host, uint64_t tiled, bool lend)
    {
        if (!pos2gpu::vram_fits(room, device, margin)) return;
        // A less-preferred mode with the same or a greater floor can never
        // become the automatic choice at any amount of free memory.
        if (!result.empty() && device + margin >= result.back().device_bytes) return;
        auto const match = pos2gpu::gpu_match_plan(k, strength, capacity, tier);
        result.push_back({tier, host, std::max(tiled, adapter_host_bytes) + (lend ? 0 : window), device + margin, identity,
                          match.match_bytes, match.staged_bytes});
    };
    if (options.tier == "auto" || options.tier == "pool")
    {
        auto offer = [&](uint64_t budget) {
            auto const sizing = pos2gpu::GpuBufferPool::sizing_for_budget(k, false, strength, budget);
            append("pool", sizing.device_bytes(), adapter_host_bytes + sizing.pinned_bytes, adapter_host_bytes, false);
        };
        offer(room);
        if (!current && k == 28) offer(0);
        if (current && !result.empty()) return result;
    }
    for (auto tier : {"plain", "compact", "minimal", "tiny", "pinned"})
        if (options.tier == tier || (options.tier == "auto" && std::string_view(tier) != "pinned"))
        {
            auto const& queue = pos2gpu::sycl_backend::queue();
            auto select = [&](uint64_t available) {
                return group_layout(k, strength, tier, capacity, queue, available, options.host_workspace_budget);
            };
            pos2gpu::streaming_profiles(k, room, margin, current, select, [&](auto const& layout) {
                auto const packed = layout.workspace;
                auto const host = host_peak(k, strength, tier, capacity, queue, packed);
                auto const tiled = host_peak(k, strength, tier, capacity, queue, packed, true);
                append(tier, layout.peak, std::max(host, adapter_host_bytes + capacity * sizeof(uint64_t)),
                       tiled, packed.can_lend_output(stream_tier(tier)));
            });
            if (current && !result.empty()) break;
        }
    return result;
}

std::vector<GpuProducerPreflight> GpuProducer::preflight_tiers(int k, int strength, GpuProducerOptions const& options)
{
    return preflight_profiles(k, strength, options, false);
}

GpuProducerPreflight GpuProducer::preflight(int k, int strength, GpuProducerOptions const& options)
{
    auto result = preflight_profiles(k, strength, options, true);
    if (!result.empty()) return std::move(result.front());
    if (options.tier == "pool") throw pos2gpu::InsufficientVramError("GPU growth pool exceeds offered device memory");
    throw pos2gpu::InsufficientVramError("GPU growth tier exceeds offered device memory");
}

unsigned GpuProducer::worker_budget_class(int k, int, GpuProducerPreflight const& profile, uint64_t room)
{
    auto const capacity = pos2gpu::match_phase_capacity(k, k < 28 ? 2 : k - 26);
    return device_modes(k, capacity, profile.tier, profile.match_bytes, profile.staged_match_bytes,
                        profile.device_bytes, room, true, true, true);
}

bool GpuProducer::apply_device_budget(uint64_t room, GpuProducerPreflight const& profile)
{
    auto& p = *impl_;
    if (p.selected != profile.tier || p.base_device_floor != profile.device_bytes || room < p.base_device_floor)
        return false;
    // Different splits of keys and sorting space can have the same device floor.
    if (p.packed_workspace && (host_borrowed_generation_peak_bytes() > profile.borrowed_host_bytes ||
                               host_tiled_generation_peak_bytes() > profile.tiled_host_bytes)) return false;
    auto const modes = device_modes(p.k, p.capacity, p.selected, p.match.match_bytes, p.match.staged_bytes,
        p.base_device_floor, room,
        p.options.member_overlap, p.options.compact_transfer, p.options.preserve_match_scratch);
    if ((modes ^ p.initial_device_modes) & (overlap_output | compact_output)) return false;
    uint64_t fixed = p.base_device_floor;
    if (p.device_output) fixed += p.capacity * sizeof(uint64_t);
    if (p.device_packed) fixed += p.packed_scratch_words * sizeof(uint64_t);
    if (fixed > room) return false;
    auto const scratch = room - fixed;
    if (scratch != p.twophase_budget_bytes)
    {
        pos2gpu::sycl_backend::set_twophase_budget(*p.queue, scratch);
        p.twophase_budget_bytes = scratch;
    }
    return true;
}

bool GpuProducer::use_lower_streaming_tier(uint64_t available)
{
    auto& p = *impl_;
    if (p.options.tier != "auto" || p.pool || available >= p.base_device_floor) return false;
    auto const margin = pos2gpu::vram_safety_margin();
    auto const tier = fitting_streaming_tier(p.k, p.strength, available, margin, p.selected);
    if (tier.empty()) return false;

    // Release the old tier's cached tables before the controller measures the
    // new host peak. The replacement tier allocates them only once admitted.
    p.check_generation();
    pos2gpu::sycl_backend::finish_queue(*p.queue);
    p.check_backend_result();
    p.host_pool.clear();
    p.release(p.meta);
    p.release(p.keys);
    p.release(p.xbits);
    p.release(p.t3);
    p.release(p.t2_meta);
    auto const layout = group_layout(p.k, p.strength, tier, p.capacity, *p.queue, available,
        p.options.host_workspace_budget);
    auto const peak = layout.peak;
    p.packed_workspace = layout.workspace;
    auto const scratch = pos2gpu::vram_scratch_budget(available, peak, margin);
    pos2gpu::sycl_backend::set_twophase_budget(*p.queue, scratch);
    p.check_backend_result();
    p.selected = tier;
    if (p.can_lend_output())
    {
        p.release_full_output();
        p.release(p.transfer);
    }
    p.base_device_floor = pos2gpu::vram_peak_with_margin(peak, margin);
    p.twophase_budget_bytes = scratch;
    return true;
}

uint64_t GpuProducer::host_generation_peak_bytes() const
{
    return host_borrowed_generation_peak_bytes() + impl_->capacity * sizeof(uint64_t);
}
uint64_t GpuProducer::host_borrowed_generation_peak_bytes() const
{
    auto const retained = impl_->retained() -
        (impl_->transfer ? impl_->transfer_capacity() * sizeof(uint64_t) : 0);
    bool const need_output = !impl_->output_bytes() && !impl_->can_lend_output();
    auto const planned = retained + (need_output ? impl_->capacity * sizeof(uint64_t) : 0);
    if (impl_->pool)
    {
        // run_pipeline borrows only pinned slot zero here. The production
        // three-slot writer queue and its index live outside this adapter;
        // the grow engine accounts for its own buffers separately.
        return planned;
    }
    // Include all working tables, even before the first allocation.
    return std::max(host_peak(impl_->k, impl_->strength, impl_->selected, impl_->capacity, *impl_->queue, impl_->packed_workspace), planned);
}
uint64_t GpuProducer::host_tiled_generation_peak_bytes() const
{
    // Exclude the previous output mode, then charge a separate window
    // only when the final match cannot lend its metadata table.
    auto const window = impl_->transfer_capacity() * sizeof(uint64_t);
    auto const retained = impl_->retained() - impl_->output_bytes() - (impl_->transfer ? window : 0);
    if (impl_->pool) return retained + window;
    auto const peak = host_peak(impl_->k, impl_->strength, impl_->selected, impl_->capacity, *impl_->queue, impl_->packed_workspace, true);
    return std::max(peak, retained) + (impl_->can_lend_output() ? 0 : window);
}
uint64_t GpuProducer::retained_host_bytes() const { return impl_->retained(); }
uint64_t GpuProducer::locked_host_output_bytes() const
{
    return impl_->locked_output ? impl_->output_bytes() +
        (impl_->transfer ? impl_->transfer_capacity() * sizeof(uint64_t) : 0) : 0;
}
void GpuProducer::release_host_output()
{
    impl_->check_generation();
    impl_->finish_output();
    OutputWallTimings wall(impl_->profile && impl_->prepared_borrowed_output, "host-output-release", 0);
    impl_->release_full_output();
    impl_->release(impl_->transfer);
    impl_->prepared_borrowed_output = false;
    wall.complete = true;
}
std::string GpuProducer::device_loss(std::exception_ptr failure, std::string_view backend)
{
    auto device_error = [&](char const* what) -> std::string
    {
        auto const native = pos2gpu::lost_gpu_backend(what);
        if (native.empty()) return {};
        if (native != backend) { pos2gpu::record_async_error(what); return {}; }
        auto const message = std::string_view(what);
        return std::string(message.substr(message.size() > 240 ? message.size() - 240 : 0));
    };
    try { if (failure) std::rethrow_exception(failure); }
    catch (sycl::exception const& e) {
        return device_error(e.what());
    }
    catch (pos2gpu::InsufficientVramError const& e) {
        // An allocation can surface a pre-existing terminal driver error.
        return device_error(e.what());
    }
    catch (...) {}
    return {};
}
uint64_t GpuProducer::runtime_host_allowance_bytes() noexcept { return runtime_host_bytes; }
uint64_t GpuProducer::device_resident_bytes() const
{
    auto const held = pos2gpu::sycl_backend::twophase_bytes_held(*impl_->queue);
    auto const* p = impl_->pool.get();
    if (!p) return held;
    return held + (impl_->device_output ? impl_->capacity * sizeof(uint64_t) : 0) +
        (impl_->device_packed ? impl_->packed_scratch_words * sizeof(uint64_t) : 0) +
        (p->d_storage ? p->storage_bytes : 0) + (p->d_pair_a ? p->pair_a_bytes : 0) +
        (p->d_pair_b ? p->pair_b_bytes : 0) + (p->d_sort_scratch ? p->sort_scratch_bytes : 0) +
        (p->d_counter ? sizeof(uint64_t) : 0);
}
int GpuProducer::device_id() const { return impl_->options.device_id; }
std::string const& GpuProducer::tier() const { return impl_->selected; }
bool GpuProducer::profile_enabled() const { return impl_->profile; }

GpuProducer::BorrowedFragments::BorrowedFragments(
    std::span<uint64_t const> fragments, std::atomic<bool>& borrowed)
    : fragments_(fragments), borrowed_(&borrowed)
{
    borrowed_->store(true, std::memory_order_release);
}
GpuProducer::BorrowedFragments::~BorrowedFragments()
{
    if (borrowed_) borrowed_->store(false, std::memory_order_release);
}
GpuProducer::BorrowedFragments::BorrowedFragments(BorrowedFragments&& other) noexcept
    : fragments_(std::exchange(other.fragments_, {})),
      borrowed_(std::exchange(other.borrowed_, nullptr)) {}
GpuProducer::BorrowedFragments& GpuProducer::BorrowedFragments::operator=(BorrowedFragments&& other) noexcept
{
    if (this != &other)
    {
        if (borrowed_) borrowed_->store(false, std::memory_order_release);
        fragments_ = std::exchange(other.fragments_, {});
        borrowed_ = std::exchange(other.borrowed_, nullptr);
    }
    return *this;
}

GpuProducer::BorrowedFragments GpuProducer::generate_borrowed(std::array<uint8_t, 32> const& plot_id)
{
    impl_->check_generation();
    OutputWallTimings wall(impl_->profile, "generation-borrowed", impl_->next_profile_member());
    wall.slot_wait_ns += impl_->finish_output(wall.member);
    BorrowedFragments borrowed({}, impl_->handoff.borrowed());
    impl_->release(impl_->transfer);
    auto const config = impl_->config(plot_id);
    pos2gpu::GpuPipelineResult result;
    if (impl_->pool)
        result = pos2gpu::run_gpu_pipeline(config, *impl_->pool, 0);
    else
    {
        // The lease excludes new generation until the reader is done.
        // Tiny already sorts into this table.
        bool const lend = impl_->can_lend_output();
        auto const scratch = impl_->scratch(!lend);
        auto* output = lend ? scratch.shared_output() : impl_->output.get();
        if (!output) throw std::logic_error("GPU producer has no host output table");
        result = pos2gpu::run_gpu_pipeline_streaming(config, output, impl_->capacity, scratch);
    }
    impl_->check_backend_result();
    auto const fragments = result.fragments();
    if (fragments.size() > impl_->capacity)
        throw std::runtime_error("GPU producer fragment count exceeds the admitted bound");
    if (!result.t3_fragments_storage.empty())
        throw std::logic_error("GPU producer borrowed output unexpectedly owns its fragments");
    borrowed.fragments_ = fragments;
    wall.complete = true;
    return borrowed;
}
void GpuProducer::generate_borrowed_into(std::array<uint8_t, 32> const& plot_id,
    std::function<void(std::span<uint64_t const>)> consume, std::function<void()> const& before_copy)
{
    (void)generate_borrowed_into_async(plot_id, std::move(consume), before_copy);
}
bool GpuProducer::try_prepare_borrowed_output()
{
    impl_->check_generation();
    if (!impl_->pool || !impl_->options.member_overlap || impl_->device_output) return false;
    if (impl_->pool->h_pinned_t3[0]) { impl_->prepared_borrowed_output = true; return true; }
    impl_->finish_output();
    impl_->release(impl_->transfer);
    // Only the optional pinned allocation may fall back. Errors from pending
    // consumers or from actual generation stay visible to the controller.
    OutputWallTimings wall(impl_->profile, "host-output-allocation", 0);
    try
    {
        impl_->prepared_borrowed_output = impl_->pool->ensure_pinned(0, true) != nullptr;
        wall.complete = impl_->prepared_borrowed_output;
        return wall.complete;
    }
    catch (pos2gpu::InsufficientHostMemoryError const&) { return false; }
    catch (std::bad_alloc const&) { return false; }
}
std::shared_future<uint64_t> GpuProducer::generate_borrowed_into_async(std::array<uint8_t, 32> const& plot_id,
    std::function<void(std::span<uint64_t const>)> consume, std::function<void()> const& before_copy)
{
    impl_->check_generation();
    if (!impl_->pool || !consume) throw std::logic_error("borrowed output handoff requires a pooled GPU and a consumer");
    OutputWallTimings wall(impl_->profile, "generation-borrowed", impl_->next_profile_member());
    if (impl_->transfer) wall.slot_wait_ns += impl_->finish_output(wall.member);
    impl_->release(impl_->transfer);
    auto const result = pos2gpu::run_gpu_pipeline(impl_->config(plot_id), *impl_->pool, 0,
        [&] { before_copy(); wall.slot_wait_ns += impl_->finish_output(wall.member); });
    impl_->check_backend_result();
    auto const fragments = result.fragments();
    if (!result.t3_fragments_storage.empty() || fragments.size() > impl_->capacity)
        throw std::logic_error("GPU producer returned invalid borrowed output");
    bool const profile_output = impl_->prepared_borrowed_output && impl_->profile;
    if (profile_output) wall.bytes = fragments.size_bytes();
    auto pending = impl_->handoff.launch([fragments, consume = std::move(consume), profile = profile_output, member = wall.member]
    {
        OutputWallTimings consumer(profile, "output-borrowed", member);
        { AddWallTime timing(consumer.consume_ns, profile); consume(fragments); }
        consumer.complete = true;
        return uint64_t(fragments.size());
    });
    wall.complete = true;
    return pending;
}
uint64_t GpuProducer::generate_into(std::array<uint8_t, 32> const& plot_id,
    std::function<void(std::span<uint64_t const>, uint64_t)> const& consume)
{
    impl_->check_generation();
    if (!consume) throw std::invalid_argument("GPU producer requires an output consumer");
    return generate_tiled_output(plot_id, consume, {});
}
uint64_t GpuProducer::generate_packed_into(std::array<uint8_t, 32> const& plot_id,
    std::function<void(PackedFragmentTile const&, uint64_t)> const& consume)
{
    impl_->check_generation();
    if (!consume) throw std::invalid_argument("GPU producer requires a packed output consumer");
    if (!compact_transfer_available()) throw std::logic_error("GPU producer compact transfer is unavailable");
    return generate_tiled_output(plot_id, {}, consume);
}
uint64_t GpuProducer::generate_tiled_output(std::array<uint8_t, 32> const& plot_id,
    std::function<void(std::span<uint64_t const>, uint64_t)> const& consume,
    std::function<void(PackedFragmentTile const&, uint64_t)> const& consume_packed)
{
    OutputWallTimings wall(impl_->profile, consume_packed ? "generation-packed" : "generation-tiled", impl_->next_profile_member());
    wall.observes_copy_wait = bool(consume_packed);
    wall.slot_wait_ns += impl_->finish_output(wall.member);
    BorrowedFragments const lease({}, impl_->handoff.borrowed());
    impl_->prepare_tiled_output();
    struct Context
    {
        Impl& impl;
        std::function<void(std::span<uint64_t const>, uint64_t)> const& raw;
        std::function<void(PackedFragmentTile const&, uint64_t)> const& packed;
        OutputWallTimings& wall;
    } context{*impl_, consume, consume_packed, wall};
    pos2gpu::GpuFragmentSink sink;
    sink.pinned_window = {impl_->transfer_data(), impl_->transfer_capacity()};
    sink.context = &context;
    if (consume_packed)
    {
        sink.consume_device = [](void* opaque, std::span<uint64_t const> sorted, std::span<uint64_t> scratch)
        {
            auto& context = *static_cast<Context*>(opaque);
            context.impl.drain_packed(sorted, scratch, context.packed, *context.impl.queue, context.wall);
        };
    }
    else
    {
        sink.consume = [](void* opaque, std::span<uint64_t const> tile, uint64_t total)
        {
            auto const& context = *static_cast<Context const*>(opaque);
            if (total > context.impl.capacity)
                throw std::runtime_error("GPU producer fragment count exceeds the admitted bound");
            AddWallTime const timing(context.wall.consume_ns, context.wall.enabled);
            context.wall.bytes += tile.size_bytes();
            context.raw(tile, total);
        };
    }
    auto const config = impl_->config(plot_id);
    auto const result = impl_->pool ? pos2gpu::run_gpu_pipeline(config, *impl_->pool, sink) :
        pos2gpu::run_gpu_pipeline_streaming(config, sink, impl_->scratch(false));
    impl_->check_backend_result();
    if (!result.fragments().empty() || result.t3_count > impl_->capacity)
        throw std::logic_error("GPU producer tiled output returned invalid fragment storage or count");
    wall.complete = true;
    return result.t3_count;
}
bool GpuProducer::member_overlap_available() const { return impl_->device_output != nullptr; }
void GpuProducer::wait_for_output() { (void)impl_->finish_output(); }
std::shared_future<uint64_t> GpuProducer::generate_into_async(
    std::array<uint8_t, 32> const& plot_id,
    std::function<void(std::span<uint64_t const>, uint64_t)> consume)
{
    impl_->check_generation();
    if (!consume) throw std::invalid_argument("GPU producer requires an output consumer");
    return generate_output_async(plot_id, std::move(consume), {});
}
bool GpuProducer::compact_transfer_available() const
{
    return impl_->options.compact_transfer && (impl_->pool || impl_->selected == "plain" || impl_->selected == "compact") &&
        packed_window_fits(impl_->k, impl_->capacity, impl_->transfer_capacity());
}
bool GpuProducer::packed_overlap_available() const { return impl_->device_packed != nullptr; }
std::shared_future<uint64_t> GpuProducer::generate_packed_into_async(
    std::array<uint8_t, 32> const& plot_id,
    std::function<void(PackedFragmentTile const&, uint64_t)> consume, std::function<void()> before_wait)
{
    impl_->check_generation();
    if (!consume) throw std::invalid_argument("GPU producer requires a packed output consumer");
    if (!packed_overlap_available()) throw std::logic_error("GPU producer packed overlap is unavailable");
    return generate_output_async(plot_id, {}, std::move(consume), std::move(before_wait));
}
std::shared_future<uint64_t> GpuProducer::generate_output_async(
    std::array<uint8_t, 32> const& plot_id,
    std::function<void(std::span<uint64_t const>, uint64_t)> consume,
    std::function<void(PackedFragmentTile const&, uint64_t)> consume_packed, std::function<void()> before_wait)
{
    impl_->check_generation();
    if (!member_overlap_available())
        throw std::logic_error("GPU producer member overlap is unavailable");
    OutputWallTimings wall(impl_->profile, "generation-device-output", impl_->next_profile_member());
    BorrowedFragments const lease({}, impl_->handoff.borrowed());
    auto release = [&] { if (before_wait) std::exchange(before_wait, {})(); };
    if (!impl_->transfer)
    {
        if (impl_->handoff.pending()) release();
        wall.slot_wait_ns += impl_->finish_output(wall.member);
        impl_->prepare_tiled_output();
    }
    pos2gpu::GpuDeviceFragmentOutput output;
    struct Context { Impl& impl; OutputWallTimings& wall; decltype(release)& before_wait; } context{*impl_, wall, release};
    output.context = &context;
    output.acquire = [](void* opaque, uint64_t count)
    {
        auto& context = *static_cast<Context*>(opaque);
        auto& impl = context.impl;
        if (count > impl.capacity)
            throw std::runtime_error("GPU producer fragment count exceeds the admitted bound");
        context.before_wait();
        context.wall.slot_wait_ns += impl.finish_output(context.wall.member);
        return std::span<uint64_t>{impl.device_output, impl.capacity};
    };
    try
    {
        auto const result = pos2gpu::run_gpu_pipeline(impl_->config(plot_id), *impl_->pool, output);
        impl_->check_backend_result();
        if (!result.fragments().empty() || result.t3_count > impl_->capacity)
            throw std::logic_error("GPU producer device output returned invalid fragment storage or count");
        auto pending = impl_->handoff.launch([impl = impl_.get(), count = result.t3_count, member = wall.member, scope = pos2gpu::capture_async_errors(),
                                      consume = std::move(consume), consume_packed = std::move(consume_packed)]() mutable
        {
            pos2gpu::ScopedAsyncErrors bind(scope);
            OutputWallTimings wall(impl->profile, consume_packed ? "output-packed" : "output-raw", member);
            wall.observes_copy_wait = true;
            auto& queue = *impl->copy_queue;
            if (consume_packed)
            {
                impl->drain_packed({impl->device_output, count}, {impl->device_packed, impl->packed_scratch_words},
                                   consume_packed, queue, wall);
                wall.complete = true;
                return count;
            }
            using Consumer = std::function<void(std::span<uint64_t const>, uint64_t)>;
            struct Context { Consumer const& consume; OutputWallTimings& wall; } context{consume, wall};
            pos2gpu::GpuFragmentSink sink;
            sink.pinned_window = {impl->transfer_data(), impl->transfer_capacity()};
            sink.context = &context;
            sink.consume = [](void* opaque, std::span<uint64_t const> tile, uint64_t total)
            {
                auto& context = *static_cast<Context*>(opaque);
                AddWallTime const timing(context.wall.consume_ns, context.wall.enabled);
                context.consume(tile, total);
            };
            // The final sort is complete. This distinct queue shares its
            // context/device with generation but cannot order next Xs behind
            // the copies. Sink cleanup drains every copy before task completion
            // releases either the device slot or the pinned windows.
            sink.drain_overlapped(count, [&](std::span<uint64_t> tile, uint64_t offset)
            {
                AddWallTime const timing(wall.submit_ns, wall.enabled);
                auto event = queue.memcpy(tile.data(), impl->device_output + offset, tile.size_bytes());
                wall.bytes += tile.size_bytes();
                return TimedCopyEvent{queue, std::move(event), wall, impl->copy_event_profiling};
            }, [&] { pos2gpu::sycl_backend::finish_queue(queue); });
            // The production handler records asynchronous errors rather than
            // throwing from the callback. Never publish completion after one.
            if (pos2gpu::async_error_count())
                throw std::runtime_error("GPU member output reported an asynchronous backend error: " +
                                         pos2gpu::first_async_error());
            wall.complete = true;
            return count;
        });
        wall.complete = true;
        return pending;
    }
    catch (...)
    {
        // A failed next generation may coexist with the prior consumer. Wait
        // both queues and that consumer before exposing the failure or reuse.
        // Preserve the original generation/callback error if cleanup also fails.
        try { pos2gpu::sycl_backend::finish_queue(*impl_->queue); } catch (...) {}
        try { release(); } catch (...) {}
        try { impl_->handoff.finish(); } catch (...) {}
        try { pos2gpu::sycl_backend::finish_queue(*impl_->copy_queue); } catch (...) {}
        throw;
    }
}
std::vector<uint64_t> GpuProducer::generate(std::array<uint8_t, 32> const& plot_id)
{
    auto const borrowed = generate_borrowed(plot_id);
    auto const fragments = borrowed.fragments();
    std::vector<uint64_t> owned(fragments.begin(), fragments.end());
    if (owned.capacity() > impl_->capacity)
        throw std::runtime_error("GPU producer output capacity exceeds the admitted fragment bound");
    return owned;
}
} // namespace group_grow
