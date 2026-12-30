#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/GroupGpu.hpp"
#include "host/GpuCleanup.hpp"
#include "host/GroupGpuPacked.hpp"
#include "host/GroupGpuReplay.hpp"
#include "gpu/GpuDeviceList.hpp"
#include "gpu/CudaError.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/ResidentSizing.hpp"
#include "host/GpuPipeline.hpp"
#include "host/HostGuard.hpp"
#include "host/NativeStreamingWorkspace.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace pos2gpu { void initialize_aes_tables(); }

namespace group_grow
{
namespace
{
constexpr uint64_t runtime_host_bytes = uint64_t(1300) << 20;
constexpr uint64_t transfer_window_bytes = uint64_t(64) << 20;
static_assert(transfer_window_bytes <= pos2gpu::resident::page_bytes);

pos2gpu::StreamingTier native_tier(std::string_view name)
{
    for (auto tier : pos2gpu::native_tiers)
        if (name == pos2gpu::native_tier_name(tier)) return tier;
    throw std::invalid_argument("Unknown native CUDA streaming tier");
}

uint64_t host_peak(int k, int strength, std::string_view tier, pos2gpu::resident::Workspace packed, bool tiled = false)
{
    // A group producer owns one output at most. Apply the RAM-only ring
    // policy so the tier keeps its working tables and writer allowance.
    auto const selected = native_tier(tier);
    auto const inputs = pos2gpu::native_streaming_host_inputs(k, selected, 1, true, strength, packed);
    auto const peak = pos2gpu::plan_host_ram_spill(inputs, /*allow_disk=*/false).resident;
    // A tiled consumer or a lease on retired metadata needs no output slot.
    return tiled || packed.can_lend_output(selected) ? peak - inputs.cap_entries * sizeof(uint64_t) : peak;
}

pos2gpu::resident::Plan group_layout(int k, int strength, std::string_view tier, uint64_t room, uint64_t budget)
{
    auto const selected = native_tier(tier);
    auto select = [&](auto preference, uint64_t saving = UINT64_MAX) {
        return pos2gpu::streaming_plan(k, selected, strength, room, preference, saving);
    };
    return pos2gpu::host_streaming_plan(selected, budget, select, [&](auto packed) {
        return host_peak(k, strength, tier, packed);
    });
}

auto group_profiles(detail::GroupProfiles const& request)
{
    return request.collect(native_tier, [&](auto name, auto room) {
        return group_layout(request.k, request.strength, name, room, request.options.host_workspace_budget);
    }, [&](auto name, auto packed, bool tiled) {
        return host_peak(request.k, request.strength, name, packed, tiled);
    }, [] { return detail::ReplayTransfer::direct; });
}

int bind_device(int k, int strength, GpuProducerOptions const& options)
{
    pos2gpu::validate_plot_parameters(k, strength);
    if (!valid_gpu_tier(options.tier))
        throw std::invalid_argument("GPU tier must be auto, pool, plain, compact, minimal or tiny");
    if (pos2gpu::host_guard_on())
        throw std::invalid_argument("GPU growth RAM admission requires --host-guard off");
    int const device = options.device_id == -1 ? pos2gpu::default_gpu_device() : options.device_id;
    if (device < 0 || device >= pos2gpu::gpu_device_count())
        throw std::invalid_argument("GPU device index is outside the available GPU inventory");
    pos2gpu::bind_current_device(device);
    return device;
}

uint64_t available_room(uint64_t limit)
{
    auto const room = pos2gpu::query_device_memory().free_bytes;
    return limit ? std::min<uint64_t>(room, limit) : room;
}

void finish_stream(cudaStream_t stream)
{
    pos2gpu::check_cuda(cudaStreamSynchronize(stream), "wait for CUDA group output");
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

// Each handoff has at most one copy in flight. Timing events are created only
// for a profiling run; stream synchronization also surfaces delayed failures.
struct TimedCopyEvent
{
    cudaStream_t stream;
    OutputWallTimings& wall;
    cudaEvent_t start = nullptr, end = nullptr;

    TimedCopyEvent(cudaStream_t stream_, OutputWallTimings& wall_, void* dst, void const* src, size_t bytes)
        : stream(stream_), wall(wall_)
    {
        try
        {
            if (wall.enabled)
            {
                pos2gpu::check_cuda(cudaEventCreate(&start), "create CUDA copy timing event");
                pos2gpu::check_cuda(cudaEventCreate(&end), "create CUDA copy timing event");
                pos2gpu::check_cuda(cudaEventRecord(start, stream), "start CUDA copy timing");
            }
            pos2gpu::check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream),
                                "copy CUDA group output to host");
            if (end) pos2gpu::check_cuda(cudaEventRecord(end, stream), "finish CUDA copy timing");
            wall.bytes += bytes;
        }
        catch (...) { destroy_events(); throw; }
    }
    TimedCopyEvent(TimedCopyEvent const&) = delete;
    TimedCopyEvent(TimedCopyEvent&& other) noexcept : stream(other.stream), wall(other.wall),
        start(std::exchange(other.start, nullptr)), end(std::exchange(other.end, nullptr)) {}
    ~TimedCopyEvent() { destroy_events(); }
    void destroy_events() noexcept
    {
        if (start) (void)cudaEventDestroy(start);
        if (end) (void)cudaEventDestroy(end);
    }
    void wait_and_throw()
    {
        {
            AddWallTime const timing(wall.transfer_wait_ns, wall.enabled);
            finish_stream(stream);
        }
        if (end)
        {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, start, end) == cudaSuccess)
            { wall.device_copy_ns += static_cast<uint64_t>(ms * 1000000.0); ++wall.profiled_copies; }
            else ++wall.copy_profile_failures;
        }
    }
};

struct FreePinned
{
    uint64_t bytes = 0;
    void operator()(uint64_t* ptr) const noexcept
    {
        if (ptr) pos2gpu::release_gpu_memory("group pinned buffer", bytes, &pos2gpu::GpuCleanupCharges::host,
            [&] { pos2gpu::check_cuda(cudaFreeHost(ptr), "release CUDA group host output"); });
    }
};
using PinnedU64 = std::unique_ptr<uint64_t, FreePinned>;

// An overlapped generation reads its match count into the final pinned
// word while the previous member is still using both transfer tiles.
uint64_t payload_words(uint64_t window, bool overlapping)
{
    return overlapping && window ? window - 1 : window;
}

bool packed_window_fits(int k, uint64_t capacity, uint64_t window)
{
    return capacity <= UINT32_MAX && detail::PackedTransferLayout(k, capacity).metadata_words <= window / 2;
}

enum DeviceMode : unsigned { overlap_output = 1, compact_output = 2 };
unsigned device_modes(int k, uint64_t capacity, bool pool, uint64_t floor, uint64_t room, bool overlap, bool compact)
{
    uint64_t const output = capacity * sizeof(uint64_t);
    if (!pool || !overlap || room < floor || room - floor < output) return 0;
    auto const window = payload_words(std::min(capacity, transfer_window_bytes / sizeof(uint64_t)), true);
    if (compact && packed_window_fits(k, capacity, window) &&
        (window + 1) / 2 * sizeof(uint64_t) <= room - floor - output)
        return overlap_output | compact_output;
    return overlap_output;
}
} // namespace

struct GpuProducer::Impl
{
    int k, strength;
    GpuProducerOptions options;
    uint64_t capacity, device_limit, base_device_floor = 0;
    pos2gpu::resident::Workspace packed_workspace = {};
    unsigned initial_device_modes = 0;
    bool profile = false, locked_output = false, prepared_borrowed_output = false;
    uint64_t profile_member = 0;
    detail::GroupReplay replay;
    detail::OutputHandoff handoff;
    std::string selected;
    std::unique_ptr<pos2gpu::GpuBufferPool> pool;
    std::unique_ptr<pos2gpu::NativeStreamingWorkspace> workspace;
    PinnedU64 output, transfer;
    uint64_t* device_output = nullptr; // Owned by pool.
    uint64_t* device_packed = nullptr;
    uint64_t packed_scratch_words = 0;

    Impl(int k_, int strength_, GpuProducerOptions options_)
        : k(k_), strength(strength_), options(std::move(options_)), capacity(0), device_limit(options.max_vram_bytes)
    {
        options.device_id = bind_device(k, strength, options);
        pos2gpu::initialize_aes_tables();
        capacity = pos2gpu::match_phase_capacity(k);
        output.get_deleter().bytes = capacity * sizeof(uint64_t);
        transfer.get_deleter().bytes = transfer_capacity() * sizeof(uint64_t);
        profile = options.profile || pos2gpu::plot_runtime_options().phase_timing;
        int uses_page_tables = 0;
        auto const attribute = cudaDeviceGetAttribute(&uses_page_tables,
            cudaDevAttrPageableMemoryAccessUsesHostPageTables, options.device_id);
        if (attribute == cudaSuccess) locked_output = !uses_page_tables;
        else if (attribute == cudaErrorInvalidValue || attribute == cudaErrorNotSupported) (void)cudaGetLastError();
        else pos2gpu::check_cuda(attribute, "query CUDA host allocation properties");

        auto const margin = pos2gpu::vram_safety_margin();
        if (options.tier == "auto" || options.tier == "pool")
        {
            auto const room = available_room(device_limit);
            try
            {
                pool = std::make_unique<pos2gpu::GpuBufferPool>(k, strength, false, device_limit, 0,
                                                                options.member_overlap);
            }
            catch (pos2gpu::InsufficientVramError const&) { if (options.tier == "pool") throw; }
            if (pool)
            {
                selected = "pool";
#ifdef XCHPLOT2_CUDA_AJ
                // Only grouped resident output may use the retired key column.
                // Keep pool sizing and dedicated device output policy unchanged.
                // Pool ownership covers partial construction and all teardown.
                if (options.member_overlap &&
                    options.compact_transfer && !options.profile && k == 28 && strength == 2 &&
                    !pool->overlap_d2h && !pool->copy_stream && !pool->d_frags_dedicated &&
                    pool->storage_bytes == pool->cap * sizeof(uint32_t))
                {
                    cudaStream_t cs = nullptr;
                    pos2gpu::check_cuda(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking),
                                       "create resident output stream");
                    pool->copy_stream = cs;
                    for (auto* handle : {&pool->e_t3_sorted, &pool->e_evacuated, &pool->e_d2h_done})
                    {
                        cudaEvent_t event = nullptr;
                        pos2gpu::check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                                           "create resident output event");
                        *handle = event;
                    }
                }
#endif
                base_device_floor = pool->required_device_bytes + margin;
                initial_device_modes = device_modes(k, capacity, true, base_device_floor, room,
                    options.member_overlap, options.compact_transfer);
                device_output = static_cast<uint64_t*>(pool->d_frags_dedicated);
                if (device_output && (initial_device_modes & compact_output))
                {
                    auto const words = (payload_words(transfer_capacity(), true) + 1) / 2;
                    auto const status = cudaMalloc(reinterpret_cast<void**>(&device_packed), words * sizeof(uint64_t));
                    if (status == cudaSuccess) packed_scratch_words = words;
                    else if (status == cudaErrorMemoryAllocation) (void)cudaGetLastError();
                    else pos2gpu::check_cuda(status, "allocate CUDA compact output");
                }
                return;
            }
        }
        auto const room = available_room(device_limit);
        if (select_streaming_tier(room, margin)) return;
        auto const tier = options.tier == "auto" ? pos2gpu::native_tiers.back() : native_tier(options.tier);
        auto const needed = pos2gpu::vram_peak_with_margin(pos2gpu::streaming_plan(k, tier, strength, room).peak, margin);
        throw pos2gpu::InsufficientVramError(std::string(pos2gpu::native_tier_name(tier)) + " tier needs " +
            pos2gpu::fmt_alloc_bytes(needed) + " including the VRAM buffer. The plotting budget is " +
            pos2gpu::fmt_alloc_bytes(room));
    }

    bool select_streaming_tier(uint64_t room, uint64_t margin)
    {
        auto const profiles = group_profiles({k, strength, options, room, margin, runtime_host_bytes + sizeof(Impl),
            capacity, transfer_window_bytes, true, {}, &packed_workspace, selected});
        if (profiles.empty()) return false;
        auto const& profile = profiles.front();
        selected = profile.tier;
        replay.plan = profile.replay;
        base_device_floor = profile.device_bytes;
        return true;
    }

    ~Impl()
    {
        auto cleanup = [](auto&& action)
        {
            try { action(); }
            catch (std::exception const& e) { std::fprintf(stderr, "CUDA group cleanup failed: %s\n", e.what()); }
            catch (...) { std::fprintf(stderr, "CUDA group cleanup failed\n"); }
        };
        cleanup([&] { handoff.finish(); });
        cleanup([] { finish_stream(nullptr); });
        if (pool && pool->copy_stream) cleanup([&] { finish_stream(static_cast<cudaStream_t>(pool->copy_stream)); });
        if (device_packed) pos2gpu::release_gpu_memory("CUDA compact output", packed_scratch_words * sizeof(uint64_t),
            &pos2gpu::GpuCleanupCharges::device, [&] { pos2gpu::check_cuda(cudaFree(device_packed), "release CUDA compact output"); });
    }

    void check_generation() const { handoff.check_generation(); }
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

    std::span<uint64_t> payload_window() const
    {
        return {transfer_data(), payload_words(transfer_capacity(), device_output != nullptr)};
    }

    void drain_packed(std::span<uint64_t const> fragments, std::span<uint64_t> scratch,
                      std::function<void(PackedFragmentTile const&, uint64_t)> const& consume_packed,
                      cudaStream_t stream, OutputWallTimings& wall)
    {
        auto const count = fragments.size();
        if (count > capacity) throw std::runtime_error("GPU producer fragment count exceeds the admitted bound");
        try
        {
            detail::PackedTransferLayout const layout(k, count);
            if (layout.metadata_words > scratch.size() ||
                layout.metadata_words > payload_window().size() / 2)
                throw std::logic_error("GPU compact metadata exceeds the admitted transfer window");
            detail::launch_validate_packed_fragments(k, fragments.data(), count,
                scratch.data(), stream);
            TimedCopyEvent metadata{stream, wall, transfer_data(), scratch.data(),
                                    layout.metadata_words * sizeof(uint64_t)};
            metadata.wait_and_throw();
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
            sink.pinned_window = payload_window();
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
                detail::launch_pack_fragment_words(k, fragments.data(), count, offset,
                    tile.size(), scratch.data(), stream);
                AddWallTime const timing(wall.submit_ns, wall.enabled);
                return TimedCopyEvent{stream, wall, tile.data(), scratch.data(), tile.size_bytes()};
            }, [&] { finish_stream(stream); });
        }
        catch (...)
        {
            try { finish_stream(stream); } catch (...) {}
            throw;
        }
    }

    void release_full_output()
    {
        replay.release_output();
        if (pool) pool->release_pinned(0);
        else release(output);
    }

    uint64_t* transfer_data() const
    {
        if (transfer) return transfer.get();
        // A packed match finishes before the sink runs. Metadata A is
        // retired even when Tiny keeps its sorted fragments in table B.
        auto* window = workspace ? workspace->scratch().h_meta : nullptr;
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
        return result;
    }

    pos2gpu::StreamingPinnedScratch& scratch(bool full_output)
    {
        if (!workspace)
            workspace = std::make_unique<pos2gpu::NativeStreamingWorkspace>(k, strength, native_tier(selected),
                pos2gpu::HostRamSpillPlan{}, device_limit, true, packed_workspace);
        if (full_output && !output) output.reset(pos2gpu::streaming_alloc_pinned_uint64(capacity));
        if (full_output && !output) throw std::runtime_error("GPU growth pinned output allocation failed");
        workspace->scratch().use_shared_device_pool = false;
        return workspace->scratch();
    }
    bool can_lend_output() const
    {
        return packed_workspace && packed_workspace.can_lend_output(native_tier(selected));
    }

    uint64_t output_bytes() const
    {
        if (pool && pool->h_pinned_t3[0]) return pool->pinned_bytes;
        return output ? capacity * sizeof(uint64_t) : 0;
    }

    void release(PinnedU64& buffer)
    {
        if (!buffer) return;
        finish_stream(nullptr);
        auto* owned = buffer.release();
        pos2gpu::checked_gpu_free(buffer.get_deleter().bytes, &pos2gpu::GpuCleanupCharges::host,
            [&] { pos2gpu::check_cuda(cudaFreeHost(owned), "release CUDA group host output"); });
    }

    uint64_t retained() const
    {
        uint64_t bytes = runtime_host_bytes + sizeof(Impl) + output_bytes();
        bytes += replay.output.capacity() * sizeof(uint64_t);
        if (workspace)
        {
            auto const& buffers = workspace->scratch();
            if (buffers.h_meta) bytes += capacity * sizeof(uint64_t) - packed_workspace.metadata_bytes();
            if (buffers.h_keys_merged)
                bytes += (packed_workspace ? packed_workspace.host_key_words() : capacity) * sizeof(uint32_t);
            if (buffers.h_t2_xbits)
                bytes += (packed_workspace ? pos2gpu::resident::aux_words : capacity) * sizeof(uint32_t);
            if (buffers.tiny_mode && buffers.h_stage_meta) bytes += capacity * sizeof(uint64_t);
            if (buffers.h_stage_keys) bytes += capacity * sizeof(uint32_t);
            if (buffers.h_stage_xbits) bytes += capacity * sizeof(uint32_t);
        }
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
    int const device = bind_device(k, strength, options);
    auto const adapter_host_bytes = runtime_host_bytes + sizeof(Impl);
    uint64_t room = UINT64_MAX;
    if (current)
    {
        room = pos2gpu::query_device_memory().free_bytes;
        if (options.max_vram_bytes) room = std::min(room, options.max_vram_bytes);
    }
    auto const capacity = pos2gpu::match_phase_capacity(k);
    return group_profiles({k, strength, options, room, pos2gpu::vram_safety_margin(), adapter_host_bytes,
        capacity, transfer_window_bytes, current, pos2gpu::gpu_physical_identity(device)});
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
    auto const capacity = pos2gpu::match_phase_capacity(k);
    return device_modes(k, capacity, profile.tier == "pool", profile.device_bytes, room, true, true);
}

bool GpuProducer::apply_device_budget(uint64_t room, GpuProducerPreflight const& profile)
{
    auto& p = *impl_;
    if (p.selected != profile.tier || p.base_device_floor != profile.device_bytes || room < p.base_device_floor)
        return false;
    // Different splits of keys and sorting space can have the same device floor.
    if (p.replay.plan != profile.replay) return false;
    if ((p.replay.plan || p.packed_workspace) && (host_borrowed_generation_peak_bytes() > profile.borrowed_host_bytes ||
                               host_tiled_generation_peak_bytes() > profile.tiled_host_bytes)) return false;
    if (device_modes(p.k, p.capacity, bool(p.pool), p.base_device_floor, room, p.options.member_overlap,
                     p.options.compact_transfer) != p.initial_device_modes) return false;
    if (p.pool && p.pool->frags_dedicated_bytes + p.packed_scratch_words * sizeof(uint64_t) > room - p.base_device_floor)
        return false;
    if (p.workspace) p.workspace->scratch().device_limit = room;
    p.device_limit = room;
    return true;
}

bool GpuProducer::use_lower_streaming_tier(uint64_t available)
{
    auto& p = *impl_;
    p.check_generation();
    if (p.device_limit) available = std::min(available, p.device_limit);
    if (p.options.tier != "auto" || p.pool || available >= p.base_device_floor) return false;
    if (!p.select_streaming_tier(available, pos2gpu::vram_safety_margin())) return false;
    p.workspace.reset();
    if (p.replay.plan || p.can_lend_output())
    {
        p.release_full_output();
        p.release(p.transfer);
    }
    return true;
}

uint64_t GpuProducer::host_generation_peak_bytes() const
{
    if (impl_->replay.plan) return host_borrowed_generation_peak_bytes();
    return host_borrowed_generation_peak_bytes() + impl_->capacity * sizeof(uint64_t);
}
uint64_t GpuProducer::host_borrowed_generation_peak_bytes() const
{
    if (impl_->replay.plan)
        return host_tiled_generation_peak_bytes() + impl_->replay.plan.extra_output_bytes(impl_->capacity * sizeof(uint64_t));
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
    return std::max(host_peak(impl_->k, impl_->strength, impl_->selected, impl_->packed_workspace), planned);
}
uint64_t GpuProducer::host_tiled_generation_peak_bytes() const
{
    if (impl_->replay.plan) return runtime_host_bytes + sizeof(Impl) + impl_->replay.plan.host_budget();
    // Exclude the previous output mode, then charge a separate window
    // only when the final match cannot lend its metadata table.
    auto const window = impl_->transfer_capacity() * sizeof(uint64_t);
    auto const retained = impl_->retained() - impl_->output_bytes() - (impl_->transfer ? window : 0);
    if (impl_->pool) return retained + window;
    auto const peak = host_peak(impl_->k, impl_->strength, impl_->selected, impl_->packed_workspace, true);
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
    if (backend != "cuda") return {};
    try { if (failure) std::rethrow_exception(failure); }
    catch (pos2gpu::CudaError const& e)
    {
        if (e.device_lost())
            return e.what();
    }
    catch (...) {}
    return {};
}
uint64_t GpuProducer::runtime_host_allowance_bytes() noexcept { return runtime_host_bytes; }
uint64_t GpuProducer::device_resident_bytes() const
{
    auto const* pool = impl_->pool.get();
    return pool ? pool->required_device_bytes + pool->frags_dedicated_bytes +
        impl_->packed_scratch_words * sizeof(uint64_t) : 0;
}
int GpuProducer::device_id() const { return impl_->options.device_id; }
std::string const& GpuProducer::tier() const { return impl_->selected; }
pos2gpu::replay::Plan GpuProducer::replay_plan() const { return impl_->replay.plan; }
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

GpuProducer::BorrowedFragments GpuProducer::generate_borrowed(std::array<uint8_t, 32> const& plot_id,
                                                               std::function<void()> const& check_replay)
{
    impl_->check_generation();
    OutputWallTimings wall(impl_->profile, "generation-borrowed", impl_->next_profile_member());
    wall.slot_wait_ns += impl_->finish_output(wall.member);
    BorrowedFragments borrowed({}, impl_->handoff.borrowed());
    impl_->release(impl_->transfer);
    auto const config = impl_->config(plot_id);
    if (impl_->replay.plan)
    {
        borrowed.fragments_ = impl_->replay.borrow(config, check_replay);
        wall.complete = true;
        return borrowed;
    }
    pos2gpu::GpuPipelineResult result;
    if (impl_->pool)
        result = pos2gpu::run_gpu_pipeline(config, *impl_->pool, 0);
    else
    {
        // The lease excludes new generation until the reader is done.
        // Tiny already sorts into this table.
        bool const lend = impl_->can_lend_output();
        auto& scratch = impl_->scratch(!lend);
        auto* output = lend ? scratch.shared_output() : impl_->output.get();
        if (!output) throw std::logic_error("GPU producer has no host output table");
        result = pos2gpu::run_gpu_pipeline_streaming(config, output, impl_->capacity, scratch);
    }
    pos2gpu::wait_pipeline_d2h(result);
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
        impl_->prepared_borrowed_output = impl_->pool->ensure_borrowed_pinned() != nullptr;
        wall.complete = impl_->prepared_borrowed_output;
        return wall.complete;
    }
    catch (pos2gpu::CudaError const& error)
    {
        if (error.code != cudaErrorMemoryAllocation) throw;
        (void)cudaGetLastError();
        return false;
    }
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
#ifdef XCHPLOT2_CUDA_AJ
    if (!impl_->pool->overlap_d2h && impl_->pool->copy_stream)
    {
        try
        {
            auto result = pos2gpu::run_gpu_pipeline(impl_->config(plot_id), *impl_->pool, 0,
                [&] { before_copy(); wall.slot_wait_ns += impl_->finish_output(wall.member); });
            if (!result.t3_fragments_storage.empty() || result.external_fragments_count > impl_->capacity)
                throw std::logic_error("GPU producer returned invalid borrowed output");
            bool const profile_output = impl_->prepared_borrowed_output && impl_->profile;
            if (profile_output) wall.bytes = result.external_fragments_count * sizeof(uint64_t);
            auto pending = impl_->handoff.launch([result = std::move(result), consume = std::move(consume),
                profile = profile_output, member = wall.member, device = impl_->options.device_id,
                cs = static_cast<cudaStream_t>(impl_->pool->copy_stream)]
            {
                // The producer joins this task before re-recording the event
                // or releasing the pinned slot. No host reads until it lands.
                OutputWallTimings consumer(profile, "output-borrowed", member);
                consumer.observes_copy_wait = true;
                try
                {
                    AddWallTime timing(consumer.transfer_wait_ns, profile);
                    pos2gpu::bind_current_device(device);
                    pos2gpu::wait_pipeline_d2h(result);
                }
                catch (...)
                {
                    try { finish_stream(cs); } catch (...) {}
                    throw;
                }
                auto const fragments = result.fragments();
                { AddWallTime timing(consumer.consume_ns, profile); consume(fragments); }
                consumer.complete = true;
                return uint64_t(fragments.size());
            });
            wall.complete = true;
            return pending;
        }
        catch (...)
        {
            // Includes failed copy submission, callback and handoff launch.
            try { finish_stream(nullptr); } catch (...) {}
            try { finish_stream(static_cast<cudaStream_t>(impl_->pool->copy_stream)); } catch (...) {}
            try { impl_->handoff.finish(); } catch (...) {}
            throw;
        }
    }
#endif
    auto const result = pos2gpu::run_gpu_pipeline(impl_->config(plot_id), *impl_->pool, 0,
        [&] { before_copy(); wall.slot_wait_ns += impl_->finish_output(wall.member); });
    pos2gpu::wait_pipeline_d2h(result);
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
    std::function<void(std::span<uint64_t const>, uint64_t)> const& consume,
    std::function<void()> const& check_replay)
{
    impl_->check_generation();
    if (!consume) throw std::invalid_argument("GPU producer requires an output consumer");
    return generate_tiled_output(plot_id, consume, {}, check_replay);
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
    std::function<void(PackedFragmentTile const&, uint64_t)> const& consume_packed,
    std::function<void()> const& check_replay)
{
    OutputWallTimings wall(impl_->profile, consume_packed ? "generation-packed" : "generation-tiled", impl_->next_profile_member());
    wall.observes_copy_wait = bool(consume_packed);
    wall.slot_wait_ns += impl_->finish_output(wall.member);
    BorrowedFragments const lease({}, impl_->handoff.borrowed());
    if (impl_->replay.plan)
    {
        impl_->release_full_output();
        auto const count = impl_->replay.generate(impl_->config(plot_id), consume, check_replay);
        wall.complete = true;
        return count;
    }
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
            context.impl.drain_packed(sorted, scratch, context.packed, nullptr, context.wall);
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
        packed_window_fits(impl_->k, impl_->capacity, payload_words(impl_->transfer_capacity(), member_overlap_available()));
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
    output.pinned_count = impl_->transfer_data() + impl_->payload_window().size();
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
        if (!result.fragments().empty() || result.t3_count > impl_->capacity)
            throw std::logic_error("GPU producer device output returned invalid fragment storage or count");
        auto pending = impl_->handoff.launch([impl = impl_.get(), count = result.t3_count, member = wall.member,
                                      consume = std::move(consume), consume_packed = std::move(consume_packed)]() mutable
        {
            pos2gpu::bind_current_device(impl->options.device_id);
            OutputWallTimings wall(impl->profile, consume_packed ? "output-packed" : "output-raw", member);
            wall.observes_copy_wait = true;
            auto stream = static_cast<cudaStream_t>(impl->pool->copy_stream);
            if (consume_packed)
            {
                impl->drain_packed({impl->device_output, count}, {impl->device_packed, impl->packed_scratch_words},
                                   consume_packed, stream, wall);
                wall.complete = true;
                return count;
            }
            using Consumer = std::function<void(std::span<uint64_t const>, uint64_t)>;
            struct Context { Consumer const& consume; OutputWallTimings& wall; } context{consume, wall};
            pos2gpu::GpuFragmentSink sink;
            sink.pinned_window = impl->payload_window();
            sink.context = &context;
            sink.consume = [](void* opaque, std::span<uint64_t const> tile, uint64_t total)
            {
                auto& context = *static_cast<Context*>(opaque);
                AddWallTime const timing(context.wall.consume_ns, context.wall.enabled);
                context.consume(tile, total);
            };
            // The final sort is complete. The nonblocking copy stream drains
            // the retained device slot while the next member generates its Xs.
            sink.drain_overlapped(count, [&](std::span<uint64_t> tile, uint64_t offset)
            {
                AddWallTime const timing(wall.submit_ns, wall.enabled);
                return TimedCopyEvent{stream, wall, tile.data(), impl->device_output + offset, tile.size_bytes()};
            }, [&] { finish_stream(stream); });
            wall.complete = true;
            return count;
        });
        wall.complete = true;
        return pending;
    }
    catch (...)
    {
        // A failed next generation may coexist with the prior consumer. Wait
        // both streams and that consumer before exposing the failure or reuse.
        // Preserve the original generation/callback error if cleanup also fails.
        try { finish_stream(nullptr); } catch (...) {}
        try { release(); } catch (...) {}
        try { impl_->handoff.finish(); } catch (...) {}
        try { finish_stream(static_cast<cudaStream_t>(impl_->pool->copy_stream)); } catch (...) {}
        throw;
    }
}
std::vector<uint64_t> GpuProducer::generate(std::array<uint8_t, 32> const& plot_id,
                                            std::function<void()> const& check_replay)
{
    auto const borrowed = generate_borrowed(plot_id, check_replay);
    if (impl_->replay.plan) return std::move(impl_->replay.output);
    auto const fragments = borrowed.fragments();
    std::vector<uint64_t> owned(fragments.begin(), fragments.end());
    if (owned.capacity() > impl_->capacity)
        throw std::runtime_error("GPU producer output capacity exceeds the admitted fragment bound");
    return owned;
}
} // namespace group_grow
