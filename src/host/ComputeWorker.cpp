#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include "host/ComputeWorker.hpp"
#include "host/SharedSnapshot.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/GroupHardwareTelemetry.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/NumaTopology.hpp"
#include "host/GroupCodec.hpp"
#include "host/GroupGpu.hpp"
#include "host/GroupWriter.hpp"
#include "host/ComputeThreads.hpp"
#include "host/CpuReplay.hpp"
#include "host/GroupFarmResources.hpp"
#include "host/GroupFarmAdapters.hpp"
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
#include "plot/Plotter.hpp"
#include "gpu/GpuDeviceList.hpp"
#include "gpu/DeviceIds.hpp"
#include "gpu/AsyncErrorLog.hpp"
#include "host/WorkerGpuProcess.hpp"
#include "host/GpuCleanup.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/VramBudget.hpp"
#include "host/GpuPipeline.hpp"
#endif

#include <bitset>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <cinttypes>
#include <exception>
#include <future>
#include <iomanip>
#include <locale>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <thread>
#include <unordered_map>
#ifdef _WIN32
#include "host/WindowsFile.hpp"
#include <shlobj.h>
#else
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <filesystem>

namespace group_grow
{
std::string WorkerGenerationCapacity::signature(Scope scope) const
{
    auto const& offered = offered_roster();
    if (!offered || !offered->complete || !slots || offered->routes.empty()) return {};
    std::vector<std::string> routes;
    for (auto const& route : offered->routes)
    {
        std::ostringstream key;
        key.imbue(std::locale::classic());
        key << std::quoted(route.identity) << ' ' << std::quoted(route.host) << ' ' << std::quoted(route.gpu_identity)
            << ' ' << std::quoted(route.endpoint.host) << ' ' << std::quoted(route.endpoint.server_name)
            << ' ' << route.cpu_slots << ' ' << route.gpu_slots;
        for (auto width : {route.cpu_packed_batch, route.gpu_packed_batch})
            key << ' ' << (width ? std::to_string(*width) : "?");
        // A port and process token can change on restart. Drop them only
        // from historical estimates with an identified worker and hardware.
        if (scope == Scope::live || route.identity.empty() || route.host.empty() ||
            (route.gpu_slots && route.gpu_identity.empty()))
            key << ' ' << std::quoted(route.instance) << ' ' << route.endpoint.port;
        routes.push_back(key.str());
    }
    std::sort(routes.begin(), routes.end());
    auto signature = std::to_string(slots) + " " + std::to_string(batch);
    for (auto const& route : routes) signature += '\n' + route;
    return signature;
}

std::string WorkerGenerationPrior::profile(std::string const& owner, WorkerTaskObservation const& task,
    pool::GenerationRoute const& route, uint64_t ingress_bytes_per_second)
{
    // Only the early forecast can cross a worker restart. It still requires
    // a fresh matching receipt. Live routing always uses the exact instance.
    std::ostringstream key;
    key.imbue(std::locale::classic());
    auto const& d = task.generation_resources;
    key << owner << ' ' << route.identity;
    if (!ingress_bytes_per_second) key << ' ' << route.instance;
    key << ' ' << std::quoted(route.host) << ' ' << std::quoted(route.gpu_identity) << ' '
        << std::quoted(route.endpoint.host) << ' ' << route.endpoint.port << ' ' << std::quoted(route.endpoint.server_name)
        << ' ' << task.ingress_interface << ' ' << ingress_bytes_per_second << ' ' << unsigned(task.kind)
        << ' ' << unsigned(task.k) << ' ' << unsigned(task.strength) << ' ' << unsigned(task.generation_output)
        << ' ' << task.independent_members << ' ' << task.work_units << ' ' << d.cpu_threads << ' '
        << d.host_bytes << ' ' << d.gpu_bytes << ' ' << d.slots << ' ' << route.cpu_slots << ' ' << route.gpu_slots;
    return key.str();
}

namespace worker_detail
{
using group_tools::require;
using Clock = std::chrono::steady_clock;
using pool::GenerationOutput;
constexpr uint64_t mib = uint64_t(1) << 20;
constexpr size_t max_broker_routes = 8;
constexpr size_t initial_contribution_window_chunks = 64;
enum class Operation : uint8_t { Packed = 1, Contributions = 2, Encode = 3, Fresh = 4 };
pool::GenerationOutput generation_output(Operation operation)
{
    if (operation == Operation::Contributions) return pool::GenerationOutput::Contributions;
    if (operation == Operation::Fresh) return pool::GenerationOutput::Fresh;
    return pool::GenerationOutput::Packed;
}
enum class DataKind : uint8_t { Prelude = 1, Boundaries = 2, Words = 3, Contributions = 4, Encoded = 5, FreshManifest = 6 };
constexpr uint32_t packed_boundary_entries(uint32_t frame_bytes)
{ return (frame_bytes - 16) / sizeof(uint32_t); }

struct PackedBoundaryTiming
{
    Clock::duration previous{};
    bool checked = false;
    std::optional<Clock::duration> observe(uint32_t entries, uint32_t full, Clock::duration elapsed)
    {
        if (checked) return {};
        if (entries != full || elapsed <= Clock::duration::zero()) { previous = {}; return {}; }
        auto const prior = std::exchange(previous, elapsed);
        if (prior == Clock::duration::zero()) return {};
        checked = true;
        // The faster of two full frames avoids pricing the entire member
        // from a handshake, the first TCP window, or a single slow read.
        return std::min(prior, elapsed);
    }
};
constexpr uint8_t status_with_gpu_recovery = 4; // optional read-only V8 control
constexpr uint8_t status_with_hold = 5;
constexpr uint8_t status_with_registration = 6;
constexpr uint8_t status_with_progress = 7;
enum class WorkerError : uint8_t { Permanent = 0, Unsupported = 1, Transport = 2, Stale = 3 };
constexpr char task_deadline_expired[] = "worker task deadline expired";
bool phase_timing()
{
    return pos2gpu::plot_runtime_options().phase_timing;
}
void trace_incomplete_task(pool::Lease const& lease, char const* side, char const* reason, bool withdrawn = false) noexcept
{
    if (!phase_timing()) return;
    try
    {
        auto const& task = lease.task;
        auto const message = pool::worker_diagnostic(reason);
        std::fprintf(stderr, "[pool-task-%s] side=%s worker=%s instance=%s sequence=%" PRIu64 " attempt=%" PRIu64 " "
                     "kind=%s k=%u strength=%u work_units=%" PRIu64 " reason=%s\n",
                     withdrawn ? "withdrawal" : "failure", side, lease.worker_identity.c_str(), lease.worker_instance.c_str(),
                     task.sequence, task.attempt,
                     task.kind == pool::Kind::GenerateGpu ? "gpu" : task.kind == pool::Kind::GenerateCpu ? "cpu" : "pack",
                     unsigned(task.k), unsigned(task.strength), task.work_units, message.c_str());
    }
    catch (...) {}
}
// ParallelEncoder already owns contiguous encoded chunks and their sizes until
// the next window. Local consumers borrow individual chunks from the same block.
using ContributionBlockSink = std::function<void(uint64_t, std::span<uint64_t const>,
    std::span<uint8_t const>, uint16_t)>;
ContributionBlockSink individual_contributions(WorkerContributionSink sink, WorkerCancellation cancel)
{
    if (!sink) return {};
    return [sink = std::move(sink), cancel](uint64_t first, std::span<uint64_t const> sizes,
        std::span<uint8_t const> bytes, uint16_t members)
    {
        for (auto size : sizes)
        {
            cancel.check(); sink(first++, bytes.first(size_t(size)), members);
            bytes = bytes.subspan(size_t(size));
        }
    };
}
void write_worker_status(pool::Writer& out, WorkerStatus const& value)
{
    out.string(value.identity); out.string(value.node_id); out.string(value.instance); out.u8(uint8_t(value.admission));
    out.string(value.compatibility); out.string(value.codec_compatibility); out.string(value.producer_build); out.u8(value.durable_control);
    for (auto const& resources : {value.capacity, value.active})
    { out.u32(resources.cpu_threads); out.u32(resources.slots); out.u64(resources.host_bytes); out.u64(resources.gpu_bytes); }
    out.u64(value.accepted_tasks); out.u64(value.waiting_cpu); out.u64(value.baseline_host_bytes);
    out.u64(value.broker_limit); out.u64(value.known_brokers); out.u64(value.healthy_brokers); out.u64(value.deferred_brokers);
    out.u64(value.broker_transport_bytes); out.u8(value.broker_saturated);
    pool::write_worker_hardware(out, value.hardware);
}
WorkerStatus read_worker_status(pool::Reader& in, uint8_t detail = 0)
{
    WorkerStatus value; value.identity = in.string(64); value.node_id = in.string(64); value.instance = in.string(64); value.admission = pool::WorkerAdmission(in.u8());
    value.compatibility = in.string(256); value.codec_compatibility = in.string(256); value.producer_build = in.string(128);
    auto const durable = in.u8(); require(durable <= 1, "invalid worker durable control flag"); value.durable_control = durable;
    for (auto resources : {&value.capacity, &value.active})
    { resources->cpu_threads = in.u32(); resources->slots = in.u32(); resources->host_bytes = in.u64(); resources->gpu_bytes = in.u64(); }
    value.accepted_tasks = in.u64(); value.waiting_cpu = in.u64(); value.baseline_host_bytes = in.u64();
    value.broker_limit = in.u64(); value.known_brokers = in.u64(); value.healthy_brokers = in.u64(); value.deferred_brokers = in.u64();
    value.broker_transport_bytes = in.u64(); auto const saturated = in.u8(); require(saturated <= 1, "invalid worker saturation flag");
    value.broker_saturated = saturated; value.hardware = pool::read_worker_hardware(in);
    if (detail) value.gpu_recovery = pool::worker_diagnostic(in.string(240));
    if (detail >= status_with_hold)
    {
        value.hold = WorkerHold(in.u8());
        require(value.hold <= WorkerHold::Leaving, "invalid worker hold reason");
    }
    if (detail >= status_with_registration)
    {
        auto const conflict = in.u8(); require(conflict <= 1, "invalid worker registration conflict flag");
        value.registration_conflict = conflict;
    }
    if (detail == status_with_progress)
    {
        auto& p = value.progress.emplace();
        p.accepted_members = in.u64(); p.accepted_chunks = in.u64();
        p.sent_cpu_members = in.u64(); p.sent_gpu_members = in.u64(); p.sent_chunks = in.u64(); p.sent_bytes = in.u64();
        p.failed_tasks = in.u64(); p.incomplete_members = in.u64(); p.incomplete_chunks = in.u64();
        require(p.sent_cpu_members <= p.accepted_members && p.sent_gpu_members <= p.accepted_members - p.sent_cpu_members &&
            p.incomplete_members <= p.accepted_members - p.sent_cpu_members - p.sent_gpu_members &&
            p.sent_chunks <= p.accepted_chunks && p.incomplete_chunks <= p.accepted_chunks - p.sent_chunks,
            "invalid worker delivery totals");
    }
    in.finish(); return value;
}
// Validate packed values in chunk order while retaining just the last word
// for the one field that may straddle two network frames.
struct PackedWordValidation
{
    uint64_t decoded = 0, previous = 0, last_word = 0;
    size_t decoded_chunk = 0;

    void append(uint8_t k, bool wide, std::span<uint32_t const> boundaries,
        uint64_t first_word, std::span<uint64_t const> words)
    {
        unsigned const width = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        uint64_t const mask = (uint64_t(1) << width) - 1;
        uint64_t const maximum_delta = uint64_t(72 - k) * (178ull << (k - 8));
        uint64_t const first_bit = first_word * 64;
        uint64_t const end = std::min<uint64_t>(boundaries.back(), (first_bit + words.size() * uint64_t(64)) / width);
        uint64_t bit = decoded * width;
        auto accept = [&](uint64_t value)
        {
            // A chunk starts with an absolute field. Only subsequent
            // differences are covered by the producer's delta summary.
            require(value >= previous && (wide || decoded == boundaries[decoded_chunk] ||
                    value - previous < maximum_delta),
                "compute member payload is unsorted or has an invalid delta summary");
            previous = value; ++decoded; bit += width;
        };
        while (decoded < end)
        {
            // Monotone boundaries end at total. Empty chunks consume no fields.
            while (decoded == boundaries[decoded_chunk + 1]) { ++decoded_chunk; previous = 0; }
            uint64_t const chunk_end = std::min<uint64_t>(end, boundaries[decoded_chunk + 1]);
            if (bit < first_bit)
            {
                unsigned const carry = unsigned(first_bit - bit);
                accept(((last_word >> (64 - carry)) | (words.front() << carry)) & mask);
            }
            while (decoded < chunk_end)
            {
                size_t const word = size_t((bit - first_bit) / 64);
                unsigned const shift = unsigned(bit % 64);
                uint64_t value = words[word] >> shift;
                if (shift + width > 64) value |= words[word + 1] << (64 - shift);
                accept(value & mask);
            }
        }
        last_word = words.back();
    }
    bool complete(uint8_t k, uint64_t total) const
    {
        unsigned const used = unsigned(total * (k + PlotGroupFile::PROOFS_PER_CHUNK_BITS) % 64);
        return decoded == total && (!used || !(last_word >> used));
    }
};

class TaskCancelled : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
struct WorkerServiceStopped : pool::TransientTransport
{
    WorkerServiceStopped() : pool::TransientTransport("worker service stopped") {}
};
struct WorkerDataSendFailed : pool::TransientTransport { using TransientTransport::TransientTransport; };
struct PackedRouteChanged : WorkerTaskDeclined {};
struct ReofferMember : WorkerTaskDeclined
{
    ReofferMember(pool::GenerationPreference route, bool partial, Clock::time_point private_finish_by)
        : preferred(std::move(route)), private_finish_by(private_finish_by), partial(partial) {}
    pool::GenerationPreference preferred;
    Clock::time_point private_finish_by;
    bool partial;
};
struct FailedGpuGeneration : WorkerGenerationFailed
{
    std::string worker, instance;
    FailedGpuGeneration(pool::Lease const& lease, std::string const& reason)
        : WorkerGenerationFailed("compute worker " + lease.worker_identity + " instance " + lease.worker_instance + ": " + reason),
          worker(lease.worker_identity), instance(lease.worker_instance) {}
};
// The signed shape was valid when issued. The same logical job can retry
// this worker after its refreshed profile has reached the broker.
struct GenerationCapacityChanged : pool::UnsupportedResources { using UnsupportedResources::UnsupportedResources; };
std::exception_ptr task_failure(std::exception_ptr original, std::exception_ptr renewal)
{
    if (renewal) try { std::rethrow_exception(original); }
    catch (TaskCancelled const&) { return renewal; }
    catch (WorkerServiceStopped const&) { return renewal; }
    catch (WorkerTaskTimeout const&) { return renewal; }
    catch (WorkerDataSendFailed const&)
    {
        try { std::rethrow_exception(renewal); }
        catch (pool::LeaseWithdrawn const&) { return renewal; }
        catch (...) {}
    }
    catch (...) {}
    return original;
}
WorkerError error_kind(std::exception const& error)
{
    if (dynamic_cast<pool::UnsupportedResources const*>(&error)) return WorkerError::Unsupported;
    if (dynamic_cast<pool::TransientTransport const*>(&error)) return WorkerError::Transport;
    if (dynamic_cast<pool::StaleLease const*>(&error)) return WorkerError::Stale;
    return WorkerError::Permanent;
}
[[noreturn]] void throw_worker_error(std::span<uint8_t const> payload, std::string* diagnostic = nullptr,
    pool::Lease const* gpu = nullptr, bool unstarted_output = false)
{
    pool::Reader input(payload); auto code = WorkerError(input.u8()); auto message = input.string(); input.finish();
    if (diagnostic) *diagnostic = pool::worker_diagnostic(message);
    if (code == WorkerError::Unsupported) throw pool::UnsupportedResources(message);
    if (code == WorkerError::Transport) throw pool::TransientTransport("compute worker: " + message);
    if (code == WorkerError::Stale) throw pool::StaleLease("compute worker: " + message);
    require(code == WorkerError::Permanent, "invalid compute worker error code");
    if (message == task_deadline_expired) throw WorkerTaskTimeout("compute worker: " + message);
    // Released workers report this GPU integrity guard through the permanent
    // error frame. No candidate output from that attempt can be accepted.
    if (gpu && message.starts_with("T1 match produced 0 entries "))
    {
        FailedGpuGeneration failure(*gpu, message);
        if (unstarted_output) throw failure;
        throw WorkerGenerationFailed(failure.what());
    }
    throw std::runtime_error("compute worker: " + message);
}

uint64_t add(uint64_t a, uint64_t b)
{ require(b <= UINT64_MAX - a, "worker memory estimate overflow"); return a + b; }
uint64_t multiply(uint64_t a, uint64_t b)
{ require(!a || b <= UINT64_MAX / a, "worker memory estimate overflow"); return a * b; }
uint64_t broker_registration_bytes()
{
    return add(add(pool::BrokerClient::memory_bytes(1), sizeof(std::string) + 254),
        multiply(max_broker_routes, sizeof(pool::Endpoint) + 2 * 254));
}
uint64_t service_overhead(WorkerConfig const& config, size_t brokers)
{
    auto const controller = add(WorkerService::controller_bytes, config.local_harvester ? farm::FarmingLogSampler::memory_bound(1) : 0);
    // Private executors cannot listen or register. Only their controller state
    // is resident before a task, and they use the plotting owner's CPU gate.
    if (config.tls.cert_file.empty() && !config.broker.port && config.brokers.empty() && !config.discover_brokers)
        return add(controller, config.cpu_scheduler ? 0 : CodecScheduler::memory_bytes(config.capacity.cpu_threads));
    return add(add(multiply(2 * config.capacity.slots + 2, pool::Channel::memory_bytes(config.tls.max_frame_bytes)),
        multiply(2 * config.capacity.slots, config.tls.max_frame_bytes)),
        add(add(controller, multiply(brokers, broker_registration_bytes())), CodecScheduler::memory_bytes(config.capacity.cpu_threads)));
}
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
bool gpu_runtime_fits(WorkerConfig const& config, uint64_t baseline)
{
    return baseline < config.capacity.host_bytes &&
        GpuProducer::runtime_host_allowance_bytes() < config.capacity.host_bytes - baseline;
}
#endif
std::chrono::milliseconds control_grace(pool::TlsOptions const& tls)
{ return std::chrono::milliseconds(std::min(100u, tls.timeout_ms)); }
pool::BrokerClient cleanup_control(pool::BrokerClient const& broker, pool::TlsOptions const& tls)
{
    // Task cancellation must still reach the broker after its compute/data
    // deadline. Cleanup owns a separate bounded control deadline and reuses
    // existing channels without replaying a possibly sent request.
    return broker.with_deadline(Clock::now() + control_grace(tls));
}
PlotProofParams parameters(uint8_t k, uint8_t strength, std::array<uint8_t, 32> const& id = {})
{
    require(pos2gpu::supported_plot_parameters(k, strength), "unsupported worker plot parameters");
    return PlotProofParams::create_raw(PlotId(id), k, strength);
}
uint64_t fragment_count_bound(uint8_t k, uint8_t strength)
{
    (void)parameters(k, strength);
    return pos2gpu::cpu::member_bound(k);
}
uint64_t boundary_bytes(uint8_t k)
{ return multiply(add(PlotGroupFile::getChunkCountForK(k), 1), sizeof(uint32_t)); }

// Host memory and task slots are independent of CPU compute permits. A blocked
// owner holds its charged output, but never holds a CPU permit while sending it.
class ResourceSampler
{
    struct Harvester
    {
        farm::HarvesterAdapterOptions options;
        farm::FarmingLogSampler log;
        uint64_t deadline_ns;
        FarmingServiceHistory history;
        Clock::time_point next_config_check = Clock::now() + std::chrono::milliseconds(250);
        Harvester(farm::HarvesterAdapterOptions selected, uint64_t deadline)
            : options(std::move(selected)), log(options, true), deadline_ns(deadline) {}
    };
    std::unique_ptr<Harvester> harvester_;
    farm::Profile profile_;
    farm::LocalPressureSampler sampler_;
    std::mutex mutex_;
    std::optional<Clock::time_point> sampled_;
    pool::Resources available_{0, 0, 0, 0};
    uint64_t owned_host_bytes_ = 0, locked_output_bytes_ = 0;
    uint32_t active_cpu_ = 0;
    std::optional<uint64_t> cpu_busy_;
#ifdef __linux__
    profile_detail::CgroupCpuPressure cgroup_cpu_;
    Clock::time_point next_quota_sample_{};
    unsigned quota_lanes_ = 0;
#endif
    std::optional<HardwareTelemetry> gpu_telemetry_;
    hardware_telemetry_detail::ThermalHold thermal_;
    std::vector<std::string> gpu_activity_ids_;
    std::optional<Clock::time_point> quiet_since_, idle_sample_;
    std::optional<bool> idle_;
    static constexpr uint64_t idle_busy_permille = 100;
public:
    static constexpr auto sample_interval = std::chrono::milliseconds(50);
    ResourceSampler() : sampler_(profile_detail::host_name())
    {
        profile_.native.host = profile_detail::host_name();
        farm::Resource cpu; cpu.id = "cpu"; cpu.host = profile_.native.host;
        cpu.kind = farm::ResourceKind::cpu; cpu.capacity = profile_detail::logical_cpus(); cpu.capacity_known = cpu.capacity != 0;
        auto memory = cpu; memory.id = "ram"; memory.kind = farm::ResourceKind::host_memory;
        memory.capacity = profile_detail::physical_memory(); memory.capacity_known = memory.capacity != 0;
        profile_.resources = {std::move(cpu), std::move(memory)};
    }
    void select_gpu(std::string const& activity_id) { gpu_activity_ids_.push_back(activity_id); }
#ifdef GROW_TEST_WORKER_GPU
    static bool test_cooling(std::string const& adapter);
#endif
    bool cooling()
    {
#ifdef __linux__
        std::lock_guard lock(mutex_);
        if (gpu_activity_ids_.size() != 1 || gpu_activity_ids_.front().empty()) return false;
#ifdef GROW_TEST_WORKER_GPU
        return test_cooling(gpu_activity_ids_.front());
#else
        return thermal_.active(Clock::now(), [&] {
            if (!gpu_telemetry_) gpu_telemetry_.emplace();
            return gpu_telemetry_->thermal_alarm(gpu_activity_ids_.front());
        });
#endif
#else
        return false;
#endif
    }
    void select_harvester(std::filesystem::path const& root, unsigned deadline_ms)
    {
        farm::HarvesterAdapterOptions options; options.root = profile_detail::chia_root(root);
        auto const deadline = deadline_ms ? uint64_t(deadline_ms) * 1000000 : uint64_t(FarmingConfig{}.deadline_seconds * 1e9L);
        harvester_ = std::make_unique<Harvester>(std::move(options), deadline);
        (void)farming_pressure(); // Establish the live append cursor before offering work.
    }
    std::optional<bool> farming_pressure()
    {
        if (!harvester_) return {};
        std::lock_guard lock(mutex_);
        auto& reader = *harvester_; auto const now = Clock::now();
        if (now >= reader.next_config_check)
        {
            reader.next_config_check = now + std::chrono::milliseconds(250);
            if (reader.log.refresh_local_configuration(reader.options)) reader.history = {};
        }
        reader.log.sample(now, std::chrono::system_clock::now(),
            [&](FarmingServiceRecord const& record) { reader.history.add(record, reader.deadline_ns); });
        auto const window = reader.history.window(now);
        if (window.filtered_plots) return true; // Let a reported local lookup start before accepting another member.
        return window.lookup_pressure;
    }
    static uint32_t cpu_lanes(uint64_t processors, uint64_t busy_permille)
    {
        // On one allowed CPU, even a single busy tick would round the
        // offer down to zero while the same observation qualifies as idle.
        if (processors == 1 && busy_permille <= idle_busy_permille) return 1;
        return uint32_t(processors * (1000 - busy_permille) / 1000);
    }
    unsigned limit_cpu_offer(unsigned offered)
    {
        if (!offered) return 0;
        // The caller's affinity can change with each chunk (NUMA binding).
        // Only the process quota needs a walk through the cgroup hierarchy.
        auto const allowed = std::min(offered, profile_detail::affinity_cpus());
#ifdef __linux__
        if (allowed <= 1) return allowed;
        std::lock_guard lock(mutex_);
        auto const now = Clock::now();
        if (now >= next_quota_sample_)
        {
            quota_lanes_ = profile_detail::cgroup_cpu_limit(std::numeric_limits<unsigned>::max());
            next_quota_sample_ = now + sample_interval;
        }
        return std::min(allowed, quota_lanes_);
#else
        return allowed;
#endif
    }
    pool::Resources sample(uint32_t active_cpu)
    {
        std::lock_guard lock(mutex_); auto const now = Clock::now();
        if (sampled_ && active_cpu_ == active_cpu && now - *sampled_ < sample_interval) return available_;
        available_ = {0, 0, 0, 0}; cpu_busy_.reset();
        auto const reading = sampler_.sample(profile_, now, active_cpu, nullptr, true);
        // GPU drivers can map the worker's own page-locked output as shared
        // memory. Either observation is a lower bound; they can overlap.
        owned_host_bytes_ = std::max(locked_output_bytes_, sampler_.own_anon_bytes().value_or(0));
        for (auto const& resource : reading.resources)
        {
            if (resource.resource == "ram" && resource.available_known) available_.host_bytes = resource.available_units;
            if (resource.resource == "cpu" && resource.cpu_busy_known)
            {
                cpu_busy_ = resource.cpu_busy_permille;
                available_.cpu_threads = cpu_lanes(sampler_.cpu_processors(), resource.cpu_busy_permille);
            }
        }
#ifdef __linux__
        cgroup_cpu_.tighten(available_.cpu_threads, cpu_busy_, active_cpu);
#endif
        sampled_ = now; active_cpu_ = active_cpu; return available_;
    }
    std::optional<bool> idle(uint32_t active_cpu, bool check_gpu)
    {
        (void)sample(active_cpu);
        std::lock_guard lock(mutex_);
        auto now = Clock::now();
        if (idle_sample_ && now - *idle_sample_ < std::chrono::seconds(1)) return idle_;
        idle_sample_ = now;
        auto unknown = [&] { quiet_since_.reset(); idle_.reset(); return idle_; };
        if (!cpu_busy_) return unknown();
        bool quiet = *cpu_busy_ <= idle_busy_permille;
        if (quiet && check_gpu)
        {
            if (gpu_activity_ids_.empty()) return unknown();
            if (!gpu_telemetry_) gpu_telemetry_.emplace();
            for (auto const& adapter : gpu_activity_ids_)
            {
                auto busy = gpu_telemetry_->gpu_busy_percent(adapter);
                if (!busy) return unknown();
                if (*busy > 10) { quiet = false; break; }
            }
        }
        if (!quiet) quiet_since_.reset();
        else if (!quiet_since_) quiet_since_ = now;
        idle_ = quiet_since_ && now - *quiet_since_ >= std::chrono::seconds(5);
        return idle_;
    }
    uint64_t owned_host_bytes()
    { std::lock_guard lock(mutex_); return owned_host_bytes_; }
    uint64_t host_capacity()
    { std::lock_guard lock(mutex_); return sampler_.host_capacity(); }
    void locked_output(uint64_t bytes)
    {
        std::lock_guard lock(mutex_);
        if (locked_output_bytes_ == bytes) return;
        locked_output_bytes_ = bytes; owned_host_bytes_ = 0; sampled_.reset();
    }
};

class Budget
{
public:
    struct Lease
    {
        Budget* budget = nullptr;
        uint64_t bytes = 0;
        bool slot = false, retained = false;
        Lease() = default;
        Lease(Budget* owner, uint64_t value, bool task, bool persistent)
            : budget(owner), bytes(value), slot(task), retained(persistent) {}
        Lease(Lease const&) = delete;
        Lease& operator=(Lease const&) = delete;
        Lease(Lease&& other) noexcept : budget(std::exchange(other.budget, nullptr)),
            bytes(other.bytes), slot(other.slot), retained(other.retained) {}
        Lease& operator=(Lease&& other) noexcept
        { if (this != &other) { release(); budget = std::exchange(other.budget, nullptr); bytes = other.bytes; slot = other.slot; retained = other.retained; } return *this; }
        ~Lease() { release(); }
        void release()
        {
            if (!budget) return;
            { std::lock_guard lock(budget->mutex_); budget->used_ -= bytes;
              if (retained) budget->baseline_ -= bytes; if (slot) --budget->slots_; }
            budget->changed_.notify_all(); budget = nullptr;
        }
        void resize(uint64_t value)
        {
            require(budget, "worker memory lease is absent");
            { std::lock_guard lock(budget->mutex_);
              require(value <= bytes || value - bytes <= budget->remaining_locked(budget->used_),
                      "worker task exceeds available offered host memory");
              if (value > bytes && value - bytes > budget->available_locked())
                  throw pool::TransientTransport("worker host headroom changed while growing a task allocation");
              budget->used_ = budget->used_ - bytes + value;
              if (retained) budget->baseline_ = budget->baseline_ - bytes + value;
              bytes = value; }
            budget->changed_.notify_all();
        }
        void transfer(Lease& target, uint64_t value)
        {
            require(budget && budget == target.budget && value <= bytes, "invalid worker retained memory transfer");
            { std::lock_guard lock(budget->mutex_);
              bytes -= value; target.bytes += value;
              if (retained != target.retained)
              { if (target.retained) budget->baseline_ += value; else budget->baseline_ -= value; } }
            budget->changed_.notify_all();
        }
    };
    // Zero host capacity provides the same cancellation-safe task slots for
    // client admission, without reserving compute or a fictitious RAM budget.
    Budget(uint64_t capacity, unsigned slots, uint64_t baseline, std::function<uint64_t()> available = {},
        std::function<uint64_t()> owned_resident = {})
        : capacity_(capacity), used_(baseline), baseline_(baseline), max_slots_(slots), available_(std::move(available)),
          owned_resident_(std::move(owned_resident))
    { require(slots && ((!capacity && !baseline) || baseline < capacity), "worker offer cannot hold bounded transport buffers"); }
    Lease acquire(uint64_t bytes, bool slot, WorkerCancellation const& cancel, bool retained = false, bool wait = true)
    {
        std::unique_lock lock(mutex_);
        for (;;)
        {
            cancel.check();
            // Persistent allocations can grow while another request waits.
            // This check and retention updates share the allocation-state lock.
            if (bytes > remaining_locked(baseline_))
                throw pool::UnsupportedResources("worker task exceeds host memory after retained allocations");
            if (bytes <= available_locked() && (!slot || slots_ < max_slots_))
            { used_ += bytes; if (retained) baseline_ += bytes; if (slot) ++slots_; return Lease(this, bytes, slot, retained); }
            if (!wait) throw WorkerTaskDeclined();
            changed_.wait_for(lock, std::chrono::milliseconds(50));
        }
    }
    uint64_t task_capacity(uint64_t* standing = nullptr, std::optional<uint64_t> live_limit = {},
                           std::optional<uint64_t> observed_free = {})
    {
        std::lock_guard lock(mutex_);
        if (live_limit) capacity_ = *live_limit;
        if (standing) *standing = add(baseline_, unconfirmed_host_);
        // Shrinking a live limit stops new allocations. Existing leases
        // still belong to their tasks until they release or shrink them.
        return add(used_ - baseline_, available_locked(observed_free));
    }
    std::pair<uint64_t, unsigned> active() const
    { std::lock_guard lock(mutex_); return {used_ - baseline_, slots_}; }
    // A driver free that threw may still own the pages. Keep them charged
    // independently of the generation lease that is about to unwind.
    void hold_unconfirmed_host(uint64_t bytes)
    {
        { std::lock_guard lock(mutex_); unconfirmed_host_ = bytes; }
        changed_.notify_all();
    }
private:
    uint64_t capacity_, used_, baseline_, unconfirmed_host_ = 0;
    unsigned max_slots_, slots_ = 0;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::function<uint64_t()> available_;
    std::function<uint64_t()> owned_resident_;
    uint64_t remaining_locked(uint64_t charged) const
    { auto const room = capacity_ - std::min(capacity_, charged); return room - std::min(room, unconfirmed_host_); }
    uint64_t available_locked(std::optional<uint64_t> observed_free = {}) const
    {
        auto const remaining = remaining_locked(used_);
        if (!available_) return remaining;
        auto const free = observed_free ? *observed_free : available_();
        auto const charged = capacity_ - remaining;
        auto const bytes = add(free, owned_resident_ ? std::min(charged, owned_resident_()) : 0);
        // Charge the complete outstanding model until release. Standalone
        // services can identify their own resident allocations. Embedded
        // owner pages cannot be attributed to this worker's leases.
        return std::min(remaining, bytes - std::min(bytes, charged));
    }
};

// Embedded workers share the owner's scheduler, which may be wider than the
// worker offer. This independent weighted gate bounds all service CPU work.
class CpuAdmission
{
public:
    explicit CpuAdmission(unsigned capacity, std::function<unsigned(unsigned)> available = {})
        : capacity_(capacity), available_(std::move(available))
    { require(capacity, "worker CPU offer must be positive"); }
    class Lease
    {
    public:
        Lease(CpuAdmission& owner, unsigned permits, WorkerCancellation const& cancel, bool adaptive = false)
            : owner_(owner), permits_(permits), adaptive_(adaptive)
        {
            require(permits && permits <= owner_.capacity_, "worker CPU request exceeds offered capacity");
            std::unique_lock lock(owner_.mutex_); owner_.waiting_.push_back(this);
            try
            {
                for (;;)
                {
                    cancel.check();
                    auto const available = owner_.available_ ? std::min(owner_.capacity_, owner_.available_(owner_.active_)) : owner_.capacity_;
                    auto const room = available - std::min(available, owner_.active_);
                    auto const grant = adaptive ? std::min(permits_, room) : permits_;
                    // Retain FIFO priority for a fitting request waiting on
                    // active work. A lowered quota can make a fixed-width
                    // request impossible even when the whole service is idle.
                    if (grant && grant <= room)
                    {
                        auto const next = std::find_if(owner_.waiting_.begin(), owner_.waiting_.end(),
                            [&](Lease const* item) { return item->adaptive_ || item->permits_ <= available; });
                        if (next != owner_.waiting_.end() && *next == this)
                        { owner_.waiting_.erase(next); permits_ = grant; owner_.active_ += permits_; break; }
                    }
                    owner_.changed_.wait_for(lock, std::chrono::milliseconds(50));
                }
            }
            catch (...)
            {
                auto const item = std::find(owner_.waiting_.begin(), owner_.waiting_.end(), this);
                if (item != owner_.waiting_.end()) owner_.waiting_.erase(item);
                lock.unlock(); owner_.changed_.notify_all(); throw;
            }
            lock.unlock(); owner_.changed_.notify_all();
        }
        ~Lease()
        {
            { std::lock_guard lock(owner_.mutex_); owner_.active_ -= permits_; }
            owner_.changed_.notify_all();
        }
        Lease(Lease const&) = delete;
        Lease& operator=(Lease const&) = delete;
        unsigned permits() const { return permits_; }
    private:
        CpuAdmission& owner_;
        unsigned permits_;
        bool adaptive_;
    };
    std::pair<unsigned, size_t> active() const
    { std::lock_guard lock(mutex_); return {active_, waiting_.size()}; }
private:
    unsigned capacity_, active_ = 0;
    std::deque<Lease const*> waiting_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::function<unsigned(unsigned)> available_;
};

class CpuWork
{
public:
    CpuWork(CpuAdmission& offered, CodecScheduler* shared, WorkerCancellation const& cancel,
            unsigned permits = 1, bool adaptive = false)
        : offered_(offered, permits, cancel, adaptive), shared_(shared, offered_.permits(), [cancel] { cancel.check(); })
    { cancel.check(); }
    unsigned threads() const { return offered_.permits(); }
private:
    CpuAdmission::Lease offered_;
    CodecScheduler::Lease shared_;
};

struct OwnedChunk
{
    uint64_t ordinal;
    uint16_t old_members;
    std::span<uint8_t const> old;
    std::vector<WorkerContribution> contributions;
    std::vector<std::vector<uint64_t>> members;
};

#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
struct CancelProgress final : IProgressSink
{
    WorkerCancellation cancel;
    explicit CancelProgress(WorkerCancellation value) : cancel(value) {}
    bool on_event(ProgressEvent const&) noexcept override
    {
        return (!cancel.stop || !cancel.stop->load(std::memory_order_acquire)) &&
            (!cancel.upstream_stop || !cancel.upstream_stop->load(std::memory_order_acquire)) &&
            (!cancel.service_stop || !cancel.service_stop->load(std::memory_order_acquire)) &&
            Clock::now() < cancel.deadline;
    }
};
#endif

std::vector<OwnedChunk> read_chunks(pool::Reader& in, unsigned maximum, uint64_t max_bytes,
                                  uint32_t expected_count = 0)
{
    auto const count = in.u32();
    require(count && count <= maximum, "worker chunk window exceeds configured limit");
    require(!expected_count || count == expected_count, "worker chunk count differs from lease");
    require(count <= in.remaining() / pool::codec_chunk_header_bytes, "truncated worker chunk headers");
    std::vector<OwnedChunk> chunks; chunks.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        OwnedChunk chunk; chunk.ordinal = in.u64(); chunk.old_members = in.u16();
        chunk.old = in.bytes(uint32_t(std::min<uint64_t>(max_bytes, UINT32_MAX)));
        auto const contributions = in.u16();
        require(contributions <= in.remaining() / (sizeof(uint16_t) + sizeof(uint32_t)),
            "truncated worker contribution headers");
        chunk.contributions.reserve(contributions);
        for (unsigned j = 0; j < contributions; ++j)
        {
            auto const members = in.u16(); auto const bytes = in.bytes(uint32_t(std::min<uint64_t>(max_bytes, UINT32_MAX)));
            chunk.contributions.push_back({bytes, members});
        }
        auto const members = in.u16();
        require(members <= in.remaining() / sizeof(uint32_t), "truncated worker member headers");
        chunk.members.reserve(members);
        for (unsigned j = 0; j < members; ++j)
        {
            auto const size = in.u32();
            require(uint64_t(size) <= in.remaining() / sizeof(uint64_t), "truncated worker raw contribution");
            std::vector<uint64_t> values; values.reserve(size);
            for (uint32_t n = 0; n < size; ++n) values.push_back(in.u64());
            chunk.members.push_back(std::move(values));
        }
        chunks.push_back(std::move(chunk));
    }
    in.finish(); return chunks;
}

uint64_t chunk_work(uint8_t k, OwnedChunk const& chunk)
{
    uint64_t old = chunk.old.size(), incoming = 0;
    for (auto const& value : chunk.contributions) old = add(old, value.bytes.size());
    for (auto const& value : chunk.members) incoming = add(incoming, value.size());
    return ChunkCodec::estimate_work(k, old, incoming);
}

void send_blob(pool::Channel& channel, pool::Message type, std::span<uint8_t const> bytes,
               WorkerCancellation const& cancel)
{
    auto const frame_bytes = channel.max_frame_bytes();
    while (!bytes.empty())
    {
        cancel.check(); auto const part = bytes.first(std::min<size_t>(bytes.size(), frame_bytes));
        channel.send(type, part); bytes = bytes.subspan(part.size());
    }
}
class Renewal
{
public:
    Renewal(pool::BrokerClient& broker, pool::Lease const& lease, std::atomic<bool>& cancelled,
        std::exception_ptr& failure, std::function<void()> keepalive, unsigned interval)
        : broker_(broker), lease_(lease), cancelled_(cancelled), failure_(failure), keepalive_(std::move(keepalive)),
          interval_(std::max(1u, std::min(interval, lease.ttl_ms) / 3)), thread_([this] { run(); }) {}
    ~Renewal()
    { { std::lock_guard lock(mutex_); done_ = true; } ready_.notify_all(); if (thread_.joinable()) thread_.join(); }
private:
    void run()
    {
        std::unique_lock lock(mutex_);
        while (!ready_.wait_for(lock, std::chrono::milliseconds(interval_), [&] { return done_; }))
        {
            lock.unlock();
            try { broker_.renew(lease_); keepalive_(); }
            // The caller reads this only after destruction joins this thread.
            catch (...) { failure_ = std::current_exception(); cancelled_.store(true); return; }
            lock.lock();
        }
    }
    pool::BrokerClient& broker_;
    pool::Lease const& lease_;
    std::atomic<bool>& cancelled_;
    std::exception_ptr& failure_;
    std::function<void()> keepalive_;
    unsigned interval_;
    std::mutex mutex_;
    std::condition_variable ready_;
    bool done_ = false;
    std::thread thread_;
};
template<class Registration>
auto refresh_routes(std::vector<std::shared_ptr<Registration>> const& brokers, size_t limit,
    size_t& healthy_cursor, size_t& refresh_cursor)
{
    std::vector<std::shared_ptr<Registration>> selected;
    // Rotate by entries examined, independently for each share. Advancing
    // both by the combined batch size can permanently skip a failed route.
    auto take = [&](size_t& cursor, size_t count, bool healthy)
    {
        for (size_t i = 0; i < brokers.size() && selected.size() < count; ++i)
        {
            auto const& broker = brokers[cursor % brokers.size()];
            cursor = (cursor + 1) % brokers.size();
            if (!broker->retired && (healthy ? broker->healthy :
                std::find(selected.begin(), selected.end(), broker) == selected.end())) selected.push_back(broker);
        }
    };
    take(healthy_cursor, limit / 2, true);
    take(refresh_cursor, limit, false);
    return selected;
}
} // namespace worker_detail
using namespace worker_detail;

std::function<std::optional<bool>()> local_idle_probe(std::vector<std::string> const& adapters)
{
    auto sampler = std::make_shared<ResourceSampler>();
    for (auto const& adapter : adapters) sampler->select_gpu(adapter);
    return [sampler, check_gpu = !adapters.empty()] { return sampler->idle(0, check_gpu); };
}

void WorkerCancellation::check() const
{
    if ((stop && stop->load(std::memory_order_acquire)) ||
        (upstream_stop && upstream_stop->load(std::memory_order_acquire))) throw TaskCancelled("worker task cancelled");
    if (service_stop && service_stop->load(std::memory_order_acquire)) throw WorkerServiceStopped();
    if (Clock::now() >= deadline) throw WorkerTaskTimeout(task_deadline_expired);
}
uint64_t worker_service_baseline_bytes(WorkerConfig const& config)
{
    worker_detail::require(!config.cpu_scheduler || config.capacity.cpu_threads <= config.cpu_scheduler->workers(),
        "worker offer exceeds shared CPU gate");
    auto const brokers = config.discover_brokers ? config.max_brokers :
        std::max<size_t>(1, config.brokers.size() + bool(config.broker.port));
    auto result = worker_detail::service_overhead(config, brokers);
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    if (config.capacity.gpu_bytes && (config.backend == "gpu" || (config.backend == "auto" && gpu_runtime_fits(config, result))))
        result = worker_detail::add(result, GpuProducer::runtime_host_allowance_bytes());
#endif
    return result;
}
uint64_t worker_cpu_generation_bytes(uint8_t k, uint8_t strength, unsigned threads)
{
    (void)parameters(k, strength);
    return pos2gpu::cpu::worker_peak(k, threads, strength);
}
static uint64_t cpu_task_overhead(uint8_t k, uint8_t strength, uint64_t members, uint64_t transport_bytes)
{
    using namespace worker_detail;
    require(members && members <= pool::max_generation_batch_members, "invalid CPU worker task membership");
    auto const retained = Member::compact_bytes(k, fragment_count_bound(k, strength));
    return add(add(multiply(retained, members - 1), boundary_bytes(k)), transport_bytes);
}
uint64_t minimum_cpu_task_bytes(uint8_t k, uint8_t strength, uint64_t transport_bytes)
{
    (void)parameters(k, strength);
    auto const generation = pos2gpu::cpu::minimum_streaming_bytes(k, strength);
    return add(cpu_task_overhead(k, strength, 1, transport_bytes), generation);
}
uint64_t worker_cpu_task_bytes(uint8_t k, uint8_t strength, uint64_t members, uint64_t transport_bytes, unsigned threads)
{
    return add(cpu_task_overhead(k, strength, members, transport_bytes), worker_cpu_generation_bytes(k, strength, threads));
}
static pool::Resources cpu_task_grant(uint8_t k, uint8_t strength, unsigned threads, uint64_t bytes, uint64_t overhead)
{
    auto const available = bytes - std::min(bytes, overhead);
    auto const [width, peak] = pos2gpu::cpu::streaming_grant(k, strength, threads, available);
    return {width, 1, add(overhead, peak), 0};
}
// Both broker and private scheduling can admit one replay job. Only
// speculate on extra members if retaining them still leaves ordinary tables.
static uint64_t cpu_batch_room(uint8_t k, uint8_t strength, uint64_t bytes, uint64_t overhead)
{
    auto const minimum = add(pos2gpu::cpu::minimum_worker_bytes(k, strength), overhead);
    return bytes - std::min(bytes, minimum);
}
static pool::GenerationProfile cpu_generation_profile(WorkerConfig const& config, pool::Resources capacity,
    uint8_t k, uint8_t strength)
{
    pool::GenerationProfile cpu;
    cpu.kind = pool::Kind::GenerateCpu; cpu.k = k; cpu.strength = strength;
    // A positive demand keeps a paused worker ineligible until a lane returns.
    cpu.cpu_threads = std::min(config.generation_threads, std::max(1u, capacity.cpu_threads));
    cpu.member_host_bytes = Member::compact_bytes(k, fragment_count_bound(k, strength));
    cpu.max_batch_members = config.max_batch_members;
    auto const overhead = add(boundary_bytes(k), config.max_task_bytes);
    auto const room = cpu_batch_room(k, strength, capacity.host_bytes, overhead);
    auto const extra = std::min<uint64_t>(cpu.max_batch_members - 1, room / cpu.member_host_bytes);
    auto const retained = extra * cpu.member_host_bytes;
    cpu.resources = cpu_task_grant(k, strength, cpu.cpu_threads, capacity.host_bytes - retained, overhead);
    if (extra && capacity.slots == 1)
    {
        // A single slot can spend the unused part of a batch on faster
        // tables. Interpolate between the singleton and the original batch
        // peak in the broker's base + n * increment model. Round the base
        // up. Each shorter batch frees at least as much as the reduction
        // in its grant. Multiple slots must leave room for other leases.
        auto const peak = cpu.resources.host_bytes + retained;
        auto const single = cpu_task_grant(k, strength, cpu.cpu_threads, peak, overhead);
        if (single.host_bytes > cpu.resources.host_bytes)
        {
            cpu.member_host_bytes = (peak - single.host_bytes) / extra;
            cpu.resources.host_bytes = peak - extra * cpu.member_host_bytes;
            cpu.max_batch_members = uint32_t(extra + 1);
        }
    }
    // V8 advertises a CPU ceiling. Size the actual team within each lease.
    cpu.resources.cpu_threads = cpu.cpu_threads;
    return cpu;
}
static WorkerCpuPlan cpu_plan(WorkerConfig const& config, uint8_t k, uint8_t strength, uint64_t standing)
{
    namespace cpu = pos2gpu::cpu;
    auto const& capacity = config.capacity;
    worker_detail::require(capacity.slots && capacity.cpu_threads && config.generation_threads <= capacity.cpu_threads,
        "a CPU worker needs a slot and a valid thread allowance");
    auto const lanes = config.generation_threads ? config.generation_threads :
        std::max(1u, capacity.cpu_threads / capacity.slots);
    auto const room = capacity.host_bytes - std::min(capacity.host_bytes, standing);
    auto const overhead = cpu_task_overhead(k, strength, 1, config.max_task_bytes);
    auto const task = cpu_task_grant(k, strength, lanes, room, overhead);
    auto const generation = task.host_bytes - overhead;
    auto const passes = cpu::generation_passes(k, strength, task.cpu_threads, generation);
    return {add(standing, minimum_cpu_task_bytes(k, strength, config.max_task_bytes)),
        add(standing, task.host_bytes), task.cpu_threads, passes};
}
WorkerCpuPlan worker_cpu_plan(WorkerConfig const& config, uint8_t k, uint8_t strength)
{
    return cpu_plan(config, k, strength, worker_service_baseline_bytes(config));
}
pool::Resources WorkerLocalOffer::grant(uint8_t k, uint8_t strength, unsigned threads, uint64_t bytes) const
{
    auto result = demand;
    result.cpu_threads = std::min(result.cpu_threads, threads);
    if (cpu_task_overhead && result.cpu_threads)
        return cpu_task_grant(k, strength, result.cpu_threads, bytes, cpu_task_overhead);
    return result;
}
uint32_t WorkerLocalOffer::preferred_batch(uint8_t k, uint8_t strength, uint64_t bytes, uint64_t minimum) const
{
    if (bytes < minimum || !member_host_bytes) return 0;
    auto const room = cpu_task_overhead ? cpu_batch_room(k, strength, bytes, cpu_task_overhead) : bytes - minimum;
    return uint32_t(std::min<uint64_t>(max_batch_members, 1 + room / member_host_bytes));
}

#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
namespace {
uint64_t reference_canary_bytes()
{
    auto const params = parameters(18, 2);
    uint64_t const section_pairs = max_pairs_per_section_possible(params);
    uint64_t const pairs = multiply(section_pairs, params.get_num_sections());
    uint64_t const element = std::max({sizeof(WorkerReferenceXsCandidate), sizeof(T1Pairing), sizeof(T2Pairing), sizeof(T3Pairing)});
    uint64_t const block = WorkerReferencePlotLayout::align_up(multiply(section_pairs, element) / 4, 64);
    uint64_t const layout = add(multiply(block, 32), 2 * mib);
#if defined(GROW_MOVE_PLOTTER_OUTPUT) && GROW_MOVE_PLOTTER_OUTPUT
    constexpr uint64_t copies = 1;
#else
    constexpr uint64_t copies = 2;
#endif
    return add(add(layout, multiply(pairs, sizeof(uint64_t) * copies)), 128 * mib);
}

template<size_t N> void gpu_text(char (&dest)[N], std::string_view value)
{
    require(value.size() < N && value.find(char(0)) == value.npos, "invalid GPU executor identity or tier");
    std::copy(value.begin(), value.end(), dest); dest[value.size()] = 0;
}
bool same_gpu(pos2gpu::GpuDeviceInfo const& device, std::string_view backend, std::string_view physical,
    std::string_view name, uint64_t total)
{
    return device.backend == backend && (physical.empty() ? device.name == name && device.vram_bytes == total :
        device.physical_identity == physical);
}
std::string gpu_failure(std::exception_ptr failure, std::string_view backend)
{
    auto cause = pos2gpu::async_device_loss(backend);
    if (!cause.empty()) return cause;
    return GpuProducer::device_loss(std::move(failure), backend);
}
}
#endif
int run_worker_gpu_child(char const* handle, char const* bytes)
{
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    auto mapping = worker_gpu::Mapping::open(worker_gpu::number(bytes), worker_gpu::number(handle));
    auto& r = mapping->request();
    auto& tuning = pos2gpu::plot_runtime_options();
    tuning.max_vram = r.max_vram; tuning.vram_margin = r.vram_margin;
    tuning.phase_timing = r.phase_timing; tuning.gpu_trace = r.gpu_trace;
    try
    {
        require(pos2gpu::supported_plot_parameters(r.k, r.strength) &&
                r.threads && r.threads <= 1024 && r.gpu_bytes && r.host_bytes && r.probe <= worker_gpu::budget_only &&
                !r.tier[sizeof(r.tier)-1] && !r.physical[sizeof(r.physical)-1] &&
                !r.backend[sizeof(r.backend)-1] && !r.name[sizeof(r.name)-1] &&
                mapping->output().size() == (r.probe == worker_gpu::budget_only ? 1 : fragment_count_bound(r.k, r.strength)), "invalid isolated GPU request");
        require(!r.probe || (r.k == 18 && r.strength == 2), "invalid GPU recovery canary");
        auto const devices = pos2gpu::list_gpu_devices();
        int device = -1;
        for (auto const& info : devices)
        {
            if (!same_gpu(info, r.backend, r.physical, r.name, r.original_total)) continue;
            require(device < 0, "cannot distinguish the original physical GPU");
            device = int(info.id);
        }
        if (device < 0) throw worker_gpu::DeviceLost("original GPU is unavailable");
        auto const live = pos2gpu::worker_gpu_headroom(device, 0, !r.live_budget_required);
        r.measured_room = live.value_or(UINT64_MAX);
        if (r.probe == worker_gpu::budget_only)
        {
            r.complete = 1;
            return 0;
        }
        if (!live) throw pool::UnsupportedResources("cannot verify the original GPU memory budget");
        r.safe_gpu_bytes = std::min<uint64_t>(*live, r.gpu_bytes);
        if (!r.safe_gpu_bytes) throw pool::UnsupportedResources("GPU adapter has no current memory headroom");
        GpuProducerOptions options;
        options.device_id = device; options.host_threads = r.threads; options.tier = r.tier;
        options.max_vram_bytes = r.safe_gpu_bytes;
        options.replay_output_bytes = 0;
        auto const output_bytes = mapping->output().size_bytes();
        // A recovery probe advertises the smallest usable workspace.
        // Real work may keep a separate column if the lease permits it.
        options.host_workspace_budget = r.probe || output_bytes > r.host_bytes ? 0 : r.host_bytes - output_bytes;
        auto const preflight = GpuProducer::preflight(r.k, r.strength, options);
        if (r.probe) r.profiles.front().tiled = preflight.tiled_host_bytes;
        if (output_bytes > r.host_bytes || preflight.tiled_host_bytes > r.host_bytes - output_bytes)
            throw pool::UnsupportedResources("isolated GPU generation exceeds its host grant");
        if (r.probe == worker_gpu::canary)
            for (auto k : pos2gpu::plot_format::sizes)
                for (unsigned strength = STRENGTH_MIN; pos2gpu::supported_plot_strength(k, strength); ++strength)
                {
                    auto& target = r.profiles[worker_gpu::profile_index(k, strength)];
                    for (auto const& profile : GpuProducer::preflight_tiers(k, strength, options))
                    {
                        if (profile.device_bytes > r.gpu_bytes) continue;
                        if (!target.minimum_tiled || profile.tiled_host_bytes < target.minimum_tiled)
                            target.minimum_tiled = profile.tiled_host_bytes;
                        if (target.device) continue;
                        if (profile.device_bytes > r.safe_gpu_bytes)
                        {
                            r.next_upgrade = std::min(r.next_upgrade, profile.device_bytes);
                            continue;
                        }
                        target.borrowed = profile.borrowed_host_bytes; target.tiled = profile.tiled_host_bytes;
                        target.device = profile.device_bytes; gpu_text(target.tier, profile.tier);
                    }
                }
        {
            GpuProducer producer(r.k, r.strength, options);
            auto const tiled = producer.host_tiled_generation_peak_bytes();
            if (r.probe) r.profiles.front().tiled = std::max(r.profiles.front().tiled, tiled);
            if (tiled > r.host_bytes - output_bytes)
                throw pool::UnsupportedResources("isolated GPU allocation exceeds its host grant");
            uint64_t written = 0;
            auto const count = producer.generate_into(r.id, [&](std::span<uint64_t const> tile, uint64_t total)
            {
                require(total <= mapping->output().size() && written <= total && tile.size() <= total-written,
                        "isolated GPU output exceeds its fragment bound");
                std::copy(tile.begin(), tile.end(), mapping->output().begin() + written); written += tile.size();
            });
            require(count && written == count, "incomplete isolated GPU output");
            r.count = count;
        }
        require(!pos2gpu::async_error_count(), "isolated generation reported an asynchronous GPU error");
        r.complete = 1;
    }
    catch (std::exception const& error)
    {
        auto cause = gpu_failure(std::current_exception(), r.backend);
        if (dynamic_cast<worker_gpu::DeviceLost const*>(&error)) cause = error.what();
        r.lost = !cause.empty();
        r.unavailable = dynamic_cast<pool::UnsupportedResources const*>(&error) ||
            dynamic_cast<pos2gpu::InsufficientVramError const*>(&error) || dynamic_cast<std::bad_alloc const*>(&error);
        if (cause.empty()) cause = error.what();
        gpu_text(r.error, std::string_view(cause).substr(0,sizeof(r.error)-1));
    }
    return 0;
#else
    (void)handle; (void)bytes;
    throw std::runtime_error("this build has no GPU generation backend");
#endif
}

struct WorkerIdentityReservation
{
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
    ~WorkerIdentityReservation() { if (file != INVALID_HANDLE_VALUE) ::CloseHandle(file); }
#else
    int fd = -1;
    ~WorkerIdentityReservation() { if (fd >= 0) ::close(fd); }
#endif
    std::string identity;
};
std::shared_ptr<WorkerIdentityReservation> WorkerService::reserve_identity(std::string const& certificate)
{
    auto result = std::make_shared<WorkerIdentityReservation>();
    result->identity = pool::certificate_identity(certificate);
    auto const node = pool::certificate_node_id(certificate);
    auto const name = "xchplot2-compute-" + (node.empty() ? result->identity : node) + ".lock";
#ifdef _WIN32
    PWSTR local_app_data = nullptr;
    require(SUCCEEDED(::SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &local_app_data)),
        "cannot locate compute identity lock directory");
    struct FreePath { PWSTR value; ~FreePath() { ::CoTaskMemFree(value); } } cleanup{local_app_data};
    auto const path = std::filesystem::path(local_app_data) / name;
    result->file = pos2gpu::create_private_file_handle(path, GENERIC_READ | GENERIC_WRITE, OPEN_ALWAYS, 0,
        FILE_SHARE_READ | FILE_SHARE_WRITE);
    OVERLAPPED range{};
    if (!::LockFileEx(result->file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &range))
    {
        if (::GetLastError() == ERROR_LOCK_VIOLATION) throw WorkerAlreadyRunning();
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "cannot reserve compute identity");
    }
#else
#ifdef __ANDROID__
    // Android has no shared /tmp. The app keeps its identity in private,
    // non-backed-up storage shared by all instances of this worker.
    auto const path = std::filesystem::path(certificate).parent_path() / name;
#else
    auto const path = std::filesystem::path("/tmp") / name;
#endif
    result->fd = ::open(path.c_str(), O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_RDWR, 0600);
    require(result->fd >= 0, "cannot open compute identity lock");
    if (::flock(result->fd, LOCK_EX | LOCK_NB))
    {
        if (errno == EWOULDBLOCK || errno == EAGAIN) throw WorkerAlreadyRunning();
        throw std::runtime_error("cannot reserve compute identity");
    }
#endif
    return result;
}
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
static void select_worker_gpu(WorkerConfig& config)
{
    if (config.backend == "cpu" || config.device >= 0) return;
    try { config.device = pos2gpu::default_gpu_device(); }
    catch (std::exception const&) { if (config.backend == "gpu") throw; }
    if (config.device < 0) {
        require(config.backend != "gpu", "no GPU available for automatic plotting. Check the devices -v report on the worker");
        config.capacity.gpu_bytes = 0;
    }
}
#endif

void default_worker_resources(WorkerConfig& config)
{
    if (!config.capacity.cpu_threads)
    {
        // The configured partition outlives changes to the sampled CPU quota.
        config.capacity.cpu_threads = std::min(profile_detail::affinity_cpus(), 1024u);
        require(config.capacity.cpu_threads, "cannot determine worker CPU capacity; set --offer-cpus");
    }
    if (!config.capacity.host_bytes)
    {
        config.capacity.host_bytes = profile_detail::physical_memory();
        config.automatic_host_ram = true;
        require(config.capacity.host_bytes, "cannot determine worker RAM; set --offer-ram");
    }
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    select_worker_gpu(config);
    if (config.backend != "cpu" && config.device >= 0 && !config.capacity.gpu_bytes)
    {
        if (auto reading = pos2gpu::worker_gpu_headroom(config.device))
        {
            // The current sample establishes availability. The adapter bounds
            // the automatic partition when another process later frees memory.
            for (auto const& device : pos2gpu::list_gpu_devices()) if (device.id == size_t(config.device))
            { config.capacity.gpu_bytes = device.vram_bytes ? device.vram_bytes : *reading; break; }
            config.gpu_capacity_measured = true;
        }
        require(config.backend != "gpu" || config.capacity.gpu_bytes,
            "cannot determine worker GPU memory; set --offer-vram");
    }
#endif
}

static uint64_t validated_worker_baseline(WorkerConfig const& config)
{
    require(config.capacity.cpu_threads && config.capacity.cpu_threads <= 1024 &&
        config.capacity.slots && config.capacity.slots <= 1024,
        "worker requires bounded offered CPUs and slots");
    require(config.generation_threads <= config.capacity.cpu_threads,
        "worker generation threads exceed offered CPUs");
    require(pos2gpu::supported_plot_k(config.max_k), "invalid maximum worker plot size");
    require(!config.fragment_producer || (config.backend == "cpu" && config.capacity.slots == 1 &&
        config.capacity.cpu_threads == 1 && config.max_batch_members == 1),
        "a streaming CPU producer handles one member at a time");
    require(config.max_batch_members && config.max_batch_members <= pool::max_generation_batch_members &&
        config.max_window_chunks && config.max_task_bytes && config.max_task_bytes <= UINT32_MAX &&
        config.task_timeout_ms,
        "invalid worker batch or codec window limit");
    pool::validate_transport_limits(config.tls.timeout_ms, config.tls.max_frame_bytes);
    require(config.tls.max_frame_bytes >= pool::min_worker_frame_bytes && config.tls.max_frame_bytes <= config.max_task_bytes,
        "invalid worker transport frame limit");
    require(config.backend == "cpu" || config.backend == "gpu" || config.backend == "auto", "invalid worker backend");
    require(valid_gpu_tier(config.tier), "unknown GPU tier");
    require(config.max_brokers && config.max_brokers <= 4096 && config.broker_refresh_parallelism &&
        config.broker_refresh_parallelism <= 64 && config.broker_refresh_ms && config.broker_refresh_ms <= 1000,
        "invalid worker broker registration limits");
    require(config.broker_rotation_ms >= 100 && config.broker_rotation_ms <= 3600000, "invalid broker rotation interval");
    require(config.brokers.size() + bool(config.broker.port) <= config.max_brokers,
        "configured brokers exceed worker registration budget");
    auto const broker_slots = config.discover_brokers ? config.max_brokers :
        std::max<size_t>(1, config.brokers.size() + bool(config.broker.port));
    auto const baseline = service_overhead(config, broker_slots);
    if (baseline >= config.capacity.host_bytes)
        throw std::runtime_error("worker broker/transport budget requires more than " + std::to_string(baseline) +
            " host bytes before task memory; reduce --max-brokers or increase --offer-ram");
    return baseline;
}
static bool check_worker_backend(WorkerConfig const& config)
{
    if (config.backend == "cpu") return false;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    require(config.device < pos2gpu::gpu_device_count(), "GPU device index is outside the available GPU inventory");
    bool const enabled = config.device >= 0 && config.capacity.gpu_bytes;
    require(config.backend != "gpu" || enabled, "offered GPU is unavailable");
    return enabled;
#else
    require(config.backend != "gpu" && config.device < 0, "GPU compute is unavailable in this build");
    return false;
#endif
}
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
static uint64_t worker_gpu_limit(uint64_t offered, pos2gpu::GpuDeviceInfo const& device)
{
    if (device.vram_bytes) offered = std::min(offered, uint64_t(device.vram_bytes));
    auto const cap = pos2gpu::plot_runtime_options().max_vram;
    return cap ? std::min<uint64_t>(offered, cap) : offered;
}
// Replay can compact each ordered tile as it arrives. Other native GPU
// tiers can lend their last full member and need an index for each member.
static uint64_t native_gpu_member_bytes(uint8_t k, bool replay)
{
    auto const count = pos2gpu::cpu::member_bound(k);
    return replay ? Member::compact_bytes(k, count) : add(multiply(count, sizeof(uint64_t)), boundary_bytes(k));
}
static uint64_t native_gpu_peak(GpuProducerPreflight const& profile, uint8_t k, size_t members)
{
    auto const member = native_gpu_member_bytes(k, bool(profile.replay));
    auto const first = profile.replay ?
        add(profile.tiled_host_bytes, profile.replay.extra_output_bytes(member)) :
        add(profile.borrowed_host_bytes, boundary_bytes(k));
    return add(first, multiply(member, members - 1));
}
static uint64_t gpu_singleton_bytes(WorkerConfig const& config, GpuProducerPreflight const& profile,
    uint8_t k, uint64_t retained)
{
    auto const peak = add(native_gpu_peak(profile, k, 1), config.max_task_bytes);
    return peak > retained ? peak - retained : boundary_bytes(k);
}
static auto worker_gpu_tiers(WorkerConfig const& config, uint64_t capacity, uint8_t k, uint8_t strength,
    uint64_t baseline)
{
    GpuProducerOptions options; options.device_id = config.device; options.tier = config.tier;
    options.max_vram_bytes = capacity; options.host_threads = config.generation_threads;
    options.member_overlap = options.compact_transfer = options.preserve_match_scratch = true;
    auto const fixed = add(baseline, add(boundary_bytes(k), config.max_task_bytes));
    options.host_workspace_budget = config.capacity.host_bytes - std::min(config.capacity.host_bytes, fixed);
    // The ordinary preflight already charged a full index above.
    auto const compact = native_gpu_member_bytes(k, true);
    options.replay_output_bytes = compact - std::min(compact, boundary_bytes(k));
    auto tiers = GpuProducer::preflight_tiers(k, strength, options);
    // A smaller tier may still fit when the preferred one exhausts the
    // host partition. Live headroom is considered separately on each offer.
    auto const runtime = GpuProducer::runtime_host_allowance_bytes();
    std::erase_if(tiers, [&](auto const& tier) {
        return tier.device_bytes > capacity ||
            add(add(baseline, runtime), gpu_singleton_bytes(config, tier, k, runtime)) > config.capacity.host_bytes;
    });
    return tiers;
}
// Keep automatic workers useful for farming when reserving the GPU runtime
// would be the only thing preventing a CPU member. Use the fixed partition,
// so a temporary dip in free RAM or VRAM never disables a capable adapter.
static bool worker_gpu_must_fit_farming(WorkerConfig const& config, uint64_t baseline)
{
    if (config.backend != "auto") return false;
    namespace format = pos2gpu::plot_format;
    auto const room = config.capacity.host_bytes - std::min(baseline, config.capacity.host_bytes);
    auto const cpu = minimum_cpu_task_bytes(format::farming_k, format::min_strength, config.max_task_bytes);
    return room >= cpu && room - cpu < GpuProducer::runtime_host_allowance_bytes();
}
static uint64_t worker_gpu_task_bytes(WorkerConfig const& config, uint64_t baseline, uint64_t capacity, bool prefer_farming)
{
    namespace format = pos2gpu::plot_format;
    auto task = [&](uint8_t k, uint8_t strength) -> uint64_t
    {
        try
        {
            auto const tiers = worker_gpu_tiers(config, capacity, k, strength, baseline);
            if (tiers.empty()) return 0;
            auto const runtime = GpuProducer::runtime_host_allowance_bytes();
            return add(runtime, gpu_singleton_bytes(config, tiers.front(), k, runtime));
        }
        catch (pos2gpu::InsufficientVramError const&) { return 0; }
    };
    if (worker_gpu_must_fit_farming(config, baseline))
        return task(format::farming_k, format::min_strength);
    if (prefer_farming)
        if (auto const bytes = task(format::farming_k, format::min_strength)) return bytes;
    for (auto k : format::sizes)
        for (uint8_t strength = STRENGTH_MIN; pos2gpu::supported_plot_strength(k, strength); ++strength)
        {
            if (prefer_farming && k == format::farming_k && strength == format::min_strength) continue;
            if (auto const bytes = task(k, strength)) return bytes;
        }
    return 0;
}
#endif

static uint64_t fit_worker_gpu(WorkerConfig& config, [[maybe_unused]] uint64_t baseline,
    [[maybe_unused]] bool prefer_farming = false)
{
    if (!check_worker_backend(config)) return 0;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    if (gpu_runtime_fits(config, baseline))
    {
        // Sizing selects a thread-local GPU and queries its tier floors. Check
        // the partition without allocating generation tables or charging today's
        // free VRAM, which the departing worker may still be using.
        auto const gpu = std::async(std::launch::async, [&]
        {
            auto const devices = pos2gpu::list_gpu_devices();
            auto device = std::find_if(devices.begin(), devices.end(), [&](auto const& d) { return d.id == size_t(config.device); });
            require(device != devices.end(), "offered GPU is unavailable");
            auto const capacity = worker_gpu_limit(config.capacity.gpu_bytes, *device);
            return worker_gpu_task_bytes(config, baseline, capacity, prefer_farming);
        }).get();
        if (gpu) return gpu;
        require(config.backend != "gpu", "GPU offer cannot fit any supported generation tier");
    }
    else require(config.backend != "gpu", "worker host partition cannot hold the GPU runtime");
    // Only the configured limits can rule out the GPU here. Leave a busy
    // device enabled so that it can return without restarting the worker.
    config.backend = "cpu";
    config.capacity.gpu_bytes = 0;
    config.gpu_capacity_measured = false;
#endif
    return 0;
}
void validate_worker_config(WorkerConfig& config)
{
    fit_worker_gpu(config, validated_worker_baseline(config));
}

void fit_worker_broker_budget(WorkerConfig& config)
{
    default_worker_resources(config);
    if (!config.discover_brokers) return validate_worker_config(config);
    require(config.max_brokers, "worker broker limit must be positive");
    auto const minimum_routes = std::max<size_t>(1, config.brokers.size() + bool(config.broker.port));
    // Keep the farming layout available with the required routes. Optional
    // registrations can use the spare RAM without forcing extra CPU passes.
    auto const baseline = service_overhead(config, minimum_routes);
    auto task = fit_worker_gpu(config, baseline, true);
    if (config.backend != "gpu")
    {
        namespace format = pos2gpu::plot_format;
        // An automatic worker also advertises CPU generation. Its GPU
        // runtime stays resident while a CPU lease uses the same slot.
        auto standing = baseline;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (task) standing = add(standing, GpuProducer::runtime_host_allowance_bytes());
#endif
        auto const plan = cpu_plan(config, format::farming_k, format::min_strength, standing);
        if (plan.host_bytes <= config.capacity.host_bytes)
            task = std::max(task, plan.host_bytes - baseline);
        else if (!task)
            task = worker_cpu_task_bytes(format::smallest_k, format::min_strength, 1, config.max_task_bytes, 1);
    }
    while (config.max_brokers > minimum_routes &&
        add(service_overhead(config, config.max_brokers), task) > config.capacity.host_bytes) --config.max_brokers;
    require(add(service_overhead(config, config.max_brokers), task) <= config.capacity.host_bytes,
        "worker host partition cannot hold transport and a supported generation task");
    (void)validated_worker_baseline(config);
}

struct WorkerService::Impl
{
    WorkerConfig config;
    struct Registration
    {
        pool::Endpoint endpoint;
        std::vector<pool::Endpoint> routes;
        size_t route_cursor = 0;
        pool::BrokerClient client;
        std::string epoch;
        std::string identity, node_id;
        pool::Endpoint advertised_endpoint;
        std::string alternate_source;
        bool healthy = false, registration_conflict = false;
        bool retired = false;
        Clock::time_point seen = Clock::now();
        Clock::time_point admitted = Clock::now(), rotation_attempt{};
        uint64_t revision = 0;
        void mark_healthy() { seen = Clock::now(); healthy = true; registration_conflict = false; }
        Registration(pool::Endpoint address, pool::TlsOptions const& tls)
            : endpoint(std::move(address)), routes{endpoint}, client(endpoint, tls, 1) {}
    };
    mutable std::mutex brokers_mutex;
    std::vector<std::shared_ptr<Registration>> brokers;
    size_t healthy_cursor = 0, refresh_cursor = 0, discovery_cursor = 0, deferred_brokers = 0;
    uint64_t broker_transport_bytes = 0;
    mutable ResourceSampler resource_sampler;
    CpuAdmission offered_cpu;
    std::shared_ptr<CodecScheduler> scheduler;
    std::unique_ptr<Budget> budget;
    std::unique_ptr<pool::Listener> listener;
    std::atomic<bool> stopping{false};
    std::vector<std::thread> accept_threads;
    std::thread heartbeat_thread, gpu_thread;
    std::vector<std::thread> dispatch_threads;
    struct PendingWork { pool::Channel channel; pool::Frame frame; Clock::time_point received; };
    std::deque<PendingWork> pending_work;
    std::mutex dispatch_mutex;
    std::condition_variable dispatch_ready;
    std::mutex control_mutex;
    mutable std::mutex admission_mutex;
    std::condition_variable admission_drained;
    pool::WorkerAdmission admission = pool::WorkerAdmission::Accepting;
    bool departing = false, control_hold = false;
    std::optional<pool::PoolIdentity> control_identity;
    uint64_t accepted_tasks = 0;
    WorkerProgress progress;
    std::atomic<uint64_t> gpu_active{0};
    std::mutex jobs_mutex, heartbeat_mutex;
    std::condition_variable jobs_ready, heartbeat_ready;
    std::deque<std::packaged_task<void()>> gpu_jobs;
    std::string instance = pool::random_token();
    mutable std::mutex advertisement_mutex;
    pool::CapacityUpdate advertised_capacity;
    uint64_t advertised_baseline = 0;
    bool advertised_cpu_available = false;
    bool generation_profiles_changed = false;
    std::atomic<uint64_t> retained_gpu_host{0};
    uint64_t service_baseline = 0;
    pool::WorkerHardware physical;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    using GpuShape = std::pair<unsigned, unsigned>;
    using GpuProfiles = std::map<GpuShape, GpuProducerPreflight>;
    GpuProfiles gpu_profiles; // possible original profiles, immutable after startup
    uint32_t independent_k_mask = 0;
    std::map<GpuShape, std::vector<GpuProducerPreflight>> gpu_tiers;
    struct NativeGpuOffer { uint64_t bytes = 0; GpuProfiles profiles; bool cooling = false; };
    SharedSnapshot<NativeGpuOffer const> native_gpu;
    bool sample_gpu = false; // jobs_mutex
    Clock::time_point next_gpu_sample{}; // jobs_mutex
    struct Recovery {
        std::string cause;
        uint64_t gpu_bytes = 0;
        bool cooling = false;
        GpuProfiles profiles;
        uint64_t next_upgrade = UINT64_MAX;
        worker_gpu::Profiles<uint64_t> minimum_tiled{};
    };
    SharedSnapshot<Recovery const> gpu_recovery;
    std::string gpu_pause_reason() const
    {
        auto const state = gpu_recovery.load();
        auto const native = native_gpu.load();
        if (state ? state->cooling : native && native->cooling)
            return "Thermal limit. Waiting for the GPU to cool. Check cooling if this continues.";
        return state && !state->gpu_bytes ? state->cause : "";
    }
    pos2gpu::GpuDeviceInfo gpu_identity;
    bool distinct_gpu = false;
    uint64_t probe_host_bytes = 0;
    Clock::time_point next_gpu_probe{};
    std::chrono::seconds gpu_probe_delay{1};
    std::optional<GpuProducerPreflight> gpu_profile(unsigned k, unsigned strength) const
    {
        auto state = gpu_recovery.load();
        auto native = native_gpu.load();
        if (state ? state->cooling : !native) return {};
        auto const& profiles = state ? state->profiles : native->profiles;
        auto at = profiles.find({k, strength});
        if (at == profiles.end()) return {};
        return at->second;
    }
    static uint64_t child_host_bytes(GpuProducerPreflight const& profile, uint8_t k, uint8_t strength)
    {
        // The child streams into the parent's mapping. It never makes
        // another owning copy of the complete member.
        return add(profile.tiled_host_bytes, multiply(fragment_count_bound(k, strength), sizeof(uint64_t)));
    }

#endif
    bool started = false, gpu_enabled = false;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    std::unique_ptr<GpuProducer> gpu;
    uint8_t gpu_k = 0, gpu_strength = 0;
    unsigned gpu_threads = 0;
    Budget::Lease gpu_retained;
    pos2gpu::GpuCleanupCharges unconfirmed_gpu_frees; // native GPU thread only
    std::atomic<uint64_t> idle_generation_bytes{0};
#endif
    bool check_idle_output = false; // jobs_mutex; consumed on the GPU thread

    explicit Impl(WorkerConfig options) : config(std::move(options)), offered_cpu(config.capacity.cpu_threads,
        [this](unsigned active) { return available_resources(active).cpu_threads; })
    {
        auto const baseline = validated_worker_baseline(config);
        std::optional<Clock::time_point> first_cpu_interval;
        if (!config.available_resources)
        {
            (void)resource_sampler.sample(0);
            first_cpu_interval = Clock::now() + ResourceSampler::sample_interval;
        }
        if (!config.generation_threads)
            config.generation_threads = std::max(1u, config.capacity.cpu_threads / config.capacity.slots);
        if (!config.tls.membership_directory.empty())
        {
            control_identity = pool::load_pool(std::filesystem::path(reinterpret_cast<char8_t const*>(config.tls.membership_directory.c_str())));
            require(control_identity && control_identity->node_id == pool::certificate_node_id(config.tls.cert_file) &&
                control_identity->pool_id == pool::certificate_identity(config.tls.ca_file), "worker control enrollment differs from its TLS identity");
            auto const intent = pool::load_worker_intent(*control_identity);
            admission = intent == pool::WorkerIntent::Paused ? pool::WorkerAdmission::Paused :
                intent == pool::WorkerIntent::Draining ? pool::WorkerAdmission::Drained : pool::WorkerAdmission::Accepting;
        }
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        select_worker_gpu(config);
#endif
        if (config.admit_start) config.admit_start(config);
        gpu_enabled = check_worker_backend(config);
        scheduler = config.cpu_scheduler ? config.cpu_scheduler : std::make_shared<CodecScheduler>(config.capacity.cpu_threads);
        require(config.capacity.cpu_threads <= scheduler->workers(), "worker offer exceeds shared CPU gate");
        auto const broker_slots = config.discover_brokers ? config.max_brokers :
            std::max<size_t>(1, config.brokers.size() + bool(config.broker.port));
        broker_transport_bytes = multiply(broker_slots, broker_registration_bytes());
        budget = std::make_unique<Budget>(config.capacity.host_bytes, config.capacity.slots, baseline,
            [this] { return available_resources(offered_cpu.active().first).host_bytes; },
            [this] { return !config.available_resources && !config.cpu_scheduler && !config.admit_start && !config.host_reservation ?
                resource_sampler.owned_host_bytes() : 0; });
        service_baseline = baseline;
        if (config.local_harvester) resource_sampler.select_harvester(*config.local_harvester, config.farming_deadline_ms);
        if (gpu_enabled)
        {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            auto const runtime = GpuProducer::runtime_host_allowance_bytes();
            if (config.backend == "auto" && !gpu_runtime_fits(config, baseline))
            {
                // The machine ceiling cannot admit a GPU context. Its CPU can still serve work.
                gpu_enabled = false;
                config.capacity.gpu_bytes = 0;
            }
            else
            {
                WorkerCancellation immediate; immediate.deadline = Clock::now() + std::chrono::milliseconds(1);
                gpu_retained = budget->acquire(runtime, false, immediate, true);
                retained_gpu_host.store(gpu_retained.bytes);
            }
#endif
        }
        physical.host = config.host_label.empty() ? profile_detail::host_name() : config.host_label;
        physical.partition = config.capacity;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (gpu_enabled)
        {
            auto const devices = pos2gpu::list_gpu_devices();
            for (auto const& device : devices) if (device.id == size_t(config.device))
            {
                config.capacity.gpu_bytes = worker_gpu_limit(config.capacity.gpu_bytes, device);
                physical.partition.gpu_bytes = config.capacity.gpu_bytes;
                gpu_identity = device; physical.gpu_identity = device.physical_identity; physical.total_gpu_bytes = device.vram_bytes;
#ifdef _WIN32
                resource_sampler.select_gpu(device.activity_luid);
#else
                resource_sampler.select_gpu(device.physical_identity);
#endif
                distinct_gpu = std::count_if(devices.begin(), devices.end(), [&](auto const& other)
                    { return same_gpu(other, device.backend, device.physical_identity, device.name, device.vram_bytes); }) == 1;
                break;
            }
        }
#endif
        if (gpu_enabled) gpu_thread = std::thread([this] { gpu_loop(); });
        try
        {
            if (gpu_enabled) on_gpu([this]
            {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                for (auto k : pos2gpu::plot_format::sizes)
                {
                    if (gpu_recovery.load()) break;
                    for (uint8_t strength = STRENGTH_MIN; pos2gpu::supported_plot_strength(k, strength); ++strength)
                    {
                        try
                        {
                            auto tiers = worker_gpu_tiers(config, config.capacity.gpu_bytes, k, strength, service_baseline);
                            if (!tiers.empty())
                            {
                                if (tiers.front().tier == "pool") independent_k_mask |= 1u << k;
                                GpuShape const shape{k, strength};
                                gpu_profiles.emplace(shape, tiers.front());
                                gpu_tiers.emplace(shape, std::move(tiers));
                            }
                            if (auto cause = pos2gpu::async_device_loss(gpu_identity.backend); !cause.empty())
                            { lost_gpu(std::move(cause)); break; }
                        }
                        catch (...)
                        {
                            if (auto cause = gpu_failure(std::current_exception(), gpu_identity.backend); !cause.empty())
                            { lost_gpu(std::move(cause)); break; }
                            try { throw; } catch (pos2gpu::InsufficientVramError const&) {}
                        }
                    }
                }
                namespace format = pos2gpu::plot_format;
                if (worker_gpu_must_fit_farming(config, service_baseline) &&
                    !gpu_profiles.contains({format::farming_k, format::min_strength}))
                {
                    gpu_profiles.clear(); gpu_tiers.clear(); independent_k_mask = 0;
                }
                if (!gpu_recovery.load() && gpu_profiles.empty())
                {
                    require(config.backend != "gpu", "GPU offer cannot fit any supported generation tier");
                    gpu_enabled = false;
                }
                else if (!gpu_recovery.load()) refresh_native_gpu();
#endif
            });
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            if (!gpu_enabled && gpu_thread.joinable())
            {
                // Directly embedded workers also accept an automatic backend.
                // Wait for their unused runtime reservation to be returned
                // before advertising the first CPU offer.
                gpu_thread.join();
                retained_gpu_host.store(0);
                physical.partition.gpu_bytes = config.capacity.gpu_bytes = 0;
                physical.gpu_identity.clear(); physical.total_gpu_bytes = 0;
            }
#endif
            if (first_cpu_interval) std::this_thread::sleep_until(*first_cpu_interval);
            capacity_update({}, true);
        }
        catch (...)
        { stopping.store(true); jobs_ready.notify_all(); if (gpu_thread.joinable()) gpu_thread.join(); throw; }
    }
    ~Impl() { stop(); }

    struct AdmissionRefused : pool::TransientTransport
    { AdmissionRefused() : pool::TransientTransport("worker is not accepting new work") {} };
    std::optional<bool> waiting_for_idle() const
    {
        if (!config.idle_only) return {};
        return !resource_sampler.idle(offered_cpu.active().first, gpu_enabled).value_or(false);
    }
    pool::WorkerAdmission controlled_admission() const
    {
        return control_hold && admission == pool::WorkerAdmission::Accepting ? pool::WorkerAdmission::Paused : admission;
    }
    pool::WorkerAdmission effective_admission(std::optional<bool> farming_pressure, std::optional<bool> idle,
                                              std::optional<bool> cpu_available = {}) const
    {
        if (auto current = controlled_admission(); current != pool::WorkerAdmission::Accepting) return current;
        if (farming_pressure.value_or(false) || idle.value_or(false)) return pool::WorkerAdmission::Paused;
        if (!cpu_available) cpu_available = available_resources(offered_cpu.active().first).cpu_threads != 0;
        return *cpu_available ? pool::WorkerAdmission::Accepting : pool::WorkerAdmission::Paused;
    }
    class Acceptance
    {
    public:
        explicit Acceptance(Impl& owner) : owner_(owner)
        {
            auto const pressure = owner_.resource_sampler.farming_pressure();
            std::lock_guard lock(owner_.admission_mutex);
            if (owner_.effective_admission(pressure, owner_.waiting_for_idle()) != pool::WorkerAdmission::Accepting || owner_.stopping.load())
                throw AdmissionRefused();
            ++owner_.accepted_tasks;
        }
        ~Acceptance()
        {
            std::lock_guard lock(owner_.admission_mutex);
            --owner_.accepted_tasks;
            if (!owner_.accepted_tasks && owner_.admission == pool::WorkerAdmission::Draining)
            {
                owner_.admission = pool::WorkerAdmission::Drained;
                owner_.heartbeat_ready.notify_all(); owner_.admission_drained.notify_all();
            }
        }
        Acceptance(Acceptance const&) = delete;
        Acceptance& operator=(Acceptance const&) = delete;
    private:
        Impl& owner_;
    };
    pool::WorkerHardware hardware(uint64_t advertised_task_bytes, uint64_t standing) const
    {
        auto value = physical; value.logical_cpus = profile_detail::affinity_cpus();
        auto const memory = profile_detail::memory_bound();
        value.total_host_bytes = memory.capacity; value.available_host_bytes = memory.available;
        value.standing_host_bytes = standing;
        if (config.automatic_host_ram)
            value.partition.host_bytes = std::max(memory.capacity, add(value.standing_host_bytes, advertised_task_bytes));
        auto const now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        if (now > 0) value.observed_at_unix_ms = uint64_t(now);
        return value;
    }
    WorkerStatus status() const
    {
        WorkerStatus value; value.identity = config.tls.cert_file.empty() ? "" : pool::certificate_identity(config.tls.cert_file); value.instance = instance;
        value.compatibility = worker_compatibility(); value.codec_compatibility = worker_compatibility(pool::Kind::Pack);
        value.producer_build = worker_producer_build(); value.durable_control = control_identity.has_value();
        if (!config.tls.cert_file.empty()) value.node_id = pool::certificate_node_id(config.tls.cert_file);
        auto const sampled = current_capacity();
        value.capacity = sampled.capacity;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (gpu_enabled)
            value.local_gpu = pos2gpu::device_label(config.device) + (gpu_identity.name.empty() ? "" : " " + gpu_identity.name);
        value.gpu_recovery = gpu_pause_reason();
#endif
        auto const memory = budget->active();
        value.active = {sampled.active_cpu, memory.second, memory.first, gpu_active.load()};
        value.waiting_cpu = sampled.waiting_cpu; value.baseline_host_bytes = sampled.standing;
        value.farming_pressure = resource_sampler.farming_pressure(); value.waiting_for_idle = waiting_for_idle();
        {
            std::lock_guard lock(admission_mutex);
            value.admission = effective_admission(value.farming_pressure, value.waiting_for_idle, sampled.cpu_available);
            value.accepted_tasks = accepted_tasks;
            value.progress = progress;
            if (value.admission != pool::WorkerAdmission::Accepting)
                value.hold = departing ? WorkerHold::Leaving : controlled_admission() != pool::WorkerAdmission::Accepting ? WorkerHold::Operator :
                    value.farming_pressure.value_or(false) ? WorkerHold::Farming : value.waiting_for_idle.value_or(false) ?
                    WorkerHold::Idle : WorkerHold::Resources;
        }
        {
            std::lock_guard lock(brokers_mutex); value.known_brokers = brokers.size(); value.deferred_brokers = deferred_brokers;
            for (auto const& broker : brokers)
            {
                value.healthy_brokers += broker->healthy;
                value.registration_conflict |= broker->registration_conflict;
            }
        }
        value.broker_limit = config.max_brokers; value.broker_transport_bytes = broker_transport_bytes;
        value.broker_saturated = value.deferred_brokers != 0; value.hardware = hardware(value.capacity.host_bytes, sampled.standing); return value;
    }
    WorkerStatus control(WorkerControl operation)
    {
        // A retry after a timeout must leave a dispatch thread free for
        // status, and must not silently change the policy later.
        std::unique_lock serialize(control_mutex, std::try_to_lock);
        if (!serialize.owns_lock()) throw pool::TransientTransport("another worker control change is in progress");
        {
            std::unique_lock lock(admission_mutex);
            require(operation >= WorkerControl::Pause && operation <= WorkerControl::Resume, "invalid worker control operation");
            require(!departing, "this worker is leaving the pool");
            if (control_identity)
            {
                // Keep status, heartbeats and accepted tasks moving while the
                // save waits for membership. Hold new work for pause or drain,
                // and only reopen admission once a resume is durable.
                control_hold = operation != WorkerControl::Resume;
                lock.unlock();
                try
                {
                    pool::save_worker_intent(*control_identity, operation == WorkerControl::Pause ? pool::WorkerIntent::Paused :
                        operation == WorkerControl::Drain ? pool::WorkerIntent::Draining : pool::WorkerIntent::Active);
                }
                catch (...)
                { lock.lock(); control_hold = false; heartbeat_ready.notify_all(); throw; }
                lock.lock(); control_hold = false;
            }
            switch (operation)
            {
            case WorkerControl::Pause: admission = pool::WorkerAdmission::Paused; break;
            case WorkerControl::Drain: admission = accepted_tasks ? pool::WorkerAdmission::Draining : pool::WorkerAdmission::Drained; break;
            case WorkerControl::Resume: admission = pool::WorkerAdmission::Accepting; break;
            default: throw std::runtime_error("invalid worker control operation");
            }
        }
        heartbeat_ready.notify_all(); return status();
    }

    pool::Resources available_resources(unsigned active_cpu) const
    {
        if (!config.available_resources) return resource_sampler.sample(active_cpu);
        auto available = config.available_resources(active_cpu);
        available.cpu_threads = resource_sampler.limit_cpu_offer(available.cpu_threads);
        return available;
    }
    uint64_t offered_gpu_bytes() const
    {
        if (!gpu_enabled) return 0;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (auto state = gpu_recovery.load()) return state->cooling ? 0 : state->gpu_bytes;
        if (auto native = native_gpu.load()) return native->bytes;
#endif
        return 0;
    }
    struct CapacitySnapshot
    {
        pool::Resources capacity;
        unsigned active_cpu;
        size_t waiting_cpu;
        bool cpu_available;
        uint64_t standing = 0;
    };
    CapacitySnapshot current_capacity() const
    {
        auto const [active, waiting] = offered_cpu.active();
        auto const available = available_resources(active);
        CapacitySnapshot sampled{config.capacity, active, waiting, available.cpu_threads != 0};
        auto& capacity = sampled.capacity;
        capacity.gpu_bytes = std::max(offered_gpu_bytes(), gpu_active.load());
        capacity.cpu_threads = std::min(capacity.cpu_threads, std::max(active, available.cpu_threads));
        // A positive unavailable partition carries no useful generation
        // profile; existing active leases remain represented until release.
        std::optional<uint64_t> limit;
        if (config.automatic_host_ram) limit = config.available_resources ? profile_detail::physical_memory() : resource_sampler.host_capacity();
        capacity.host_bytes = std::max(uint64_t(1), budget->task_capacity(&sampled.standing, limit, available.host_bytes));
        return sampled;
    }
    pool::CapacityUpdate capacity_update(std::optional<uint64_t> registered_revision = {}, bool force = false)
    {
        std::lock_guard lock(advertisement_mutex);
        auto const sampled = current_capacity();
        auto const& capacity = sampled.capacity;
        auto const standing = sampled.standing;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        // Headroom can fall after a successful task, while the worker is
        // idle and no new lease can reach its output-release path.
        if (capacity.host_bytes < idle_generation_bytes.load())
        {
            { std::lock_guard lock(jobs_mutex); check_idle_output = true; }
            jobs_ready.notify_one();
        }
#endif
        if (force || generation_profiles_changed || capacity != advertised_capacity.capacity || standing != advertised_baseline)
        {
            require(advertised_capacity.revision < UINT64_MAX, "worker capacity revision exhausted");
            advertised_capacity = {capacity, advertised_capacity.revision + 1, profiles(capacity, standing)};
            advertised_baseline = standing;
            generation_profiles_changed = false;
        }
        // A held CPU lease can keep capacity unchanged when new headroom disappears.
        advertised_cpu_available = sampled.cpu_available;
        return advertised_capacity.for_broker(registered_revision.value_or(advertised_capacity.revision));
    }
    unsigned generation_slots(pool::Task const& task) const
    {
        std::lock_guard lock(advertisement_mutex);
        auto demand = task.resources;
        // Rate estimates are per member. Report the pool's singleton lane
        // capacity even when this lease also held a batch's extra output.
        if (auto const& profiles = advertised_capacity.generation_profiles)
        {
            auto const at = std::find_if(profiles->begin(), profiles->end(), [&](auto const& profile)
            { return profile.kind == task.kind && profile.k == task.k && profile.strength == task.strength; });
            if (at != profiles->end())
            { demand = at->resources; demand.cpu_threads = task.resources.cpu_threads; }
        }
        return advertised_capacity.capacity.parallel_tasks(demand);
    }
    pool::BrokerClient control_for(pool::Lease const& lease, uint64_t* registered_revision = nullptr) const
    {
        std::lock_guard lock(brokers_mutex);
        std::shared_ptr<Registration> selected;
        for (auto const& broker : brokers)
            if (!broker->epoch.empty() && broker->epoch == lease.epoch && broker->identity == lease.broker_identity &&
                (!selected || (broker->healthy && !selected->healthy) ||
                    (broker->healthy == selected->healthy && broker->seen > selected->seen))) selected = broker;
        if (selected)
        {
            if (registered_revision) *registered_revision = selected->revision;
            return selected->client;
        }
        throw pool::StaleLease("worker does not recognize the lease's broker epoch");
    }
    void report_refusal(pool::Lease const& lease, std::string const& owner, Clock::time_point deadline) const
    {
        if (lease.worker_instance != instance || lease.owner_identity != owner) return;
        try { cleanup_control(control_for(lease), config.tls).with_deadline(deadline).reject(lease, pool::FailureCode::RefusedBeforeBegin); }
        catch (...) { /* Older brokers and failed control routes still use the direct refusal. */ }
    }
    void begin_assigned(std::optional<Acceptance>& accepted, pool::BrokerClient const& broker, pool::Lease const& lease,
        std::string const& owner, WorkerCancellation cancel) try
    {
        if (lease.task.kind != pool::Kind::Pack && !pos2gpu::supported_plot_parameters(lease.task.k, lease.task.strength))
        {
            report_refusal(lease, owner, cancel.deadline);
            throw std::runtime_error("unsupported worker plot parameters");
        }
        accepted.emplace(*this);
        for (;;)
        {
            cancel.check();
            bool awaiting_admission = false;
            // Begin can commit even if its reply arrives after a short codec
            // deadline. Read that acknowledgement so the worker can finish the
            // reservation. Execution still checks the task's original deadline.
            auto control = broker.with_deadline(std::max(cancel.deadline, Clock::now() + control_grace(config.tls)));
            if (control.begin(lease, owner, &awaiting_admission)) return;
            if (!awaiting_admission) throw pool::StaleLease("worker rejected stale lease");
            {
                auto const pressure = resource_sampler.farming_pressure();
                std::lock_guard lock(admission_mutex);
                if (effective_admission(pressure, waiting_for_idle()) != pool::WorkerAdmission::Accepting)
                    throw AdmissionRefused();
            }
            // A delayed pause can reach the broker after local resume. Let
            // the next heartbeat reconcile it, then recheck the original grant.
            heartbeat_ready.notify_all();
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    catch (AdmissionRefused const&) { report_refusal(lease, owner, cancel.deadline); throw; }
    void refresh_brokers()
    {
        auto const refresh_deadline = Clock::now() + std::chrono::milliseconds(config.broker_refresh_ms);
        auto addresses = config.brokers;
        if (config.broker.port) addresses.push_back(config.broker);
        if (config.discover_brokers)
        {
            auto discovered = config.discover_brokers();
            addresses.insert(addresses.end(), discovered.begin(), discovered.end());
        }
        std::vector<std::shared_ptr<Registration>> snapshot;
        {
            std::lock_guard lock(brokers_mutex);
            // Task copies retain their channels. At expiry, a waiting route gets
            // the slot before the same unreachable address is admitted again.
            auto const now = Clock::now();
            auto expired = [&](auto const& broker)
            {
                return !broker->client.shared() && (broker->retired || (!broker->healthy && now - broker->seen > std::chrono::seconds(30)));
            };
            deferred_brokers = 0;
            if (!addresses.empty())
            {
                auto const first = discovery_cursor % addresses.size();
                size_t next_stale = 0;
                for (size_t i = 0; i < addresses.size(); ++i)
                {
                    auto const index = (first + i) % addresses.size();
                    auto const& address = addresses[index];
                    if (!address.port || address.host.empty()) continue;
                    if (std::any_of(brokers.begin(), brokers.end(), [&](auto const& broker)
                        { return std::find(broker->routes.begin(), broker->routes.end(), address) != broker->routes.end(); })) continue;
                    if (brokers.size() == config.max_brokers)
                    {
                        while (next_stale < brokers.size() && !expired(brokers[next_stale])) ++next_stale;
                        if (next_stale == brokers.size()) { ++deferred_brokers; continue; }
                        brokers[next_stale]->client.disconnect_idle(); brokers.erase(brokers.begin() + next_stale);
                    }
                    brokers.push_back(std::make_shared<Registration>(address, config.tls));
                    discovery_cursor = index + 1;
                }
            }
            std::erase_if(brokers, [&](auto const& broker)
            {
                if (!expired(broker)) return false;
                broker->client.disconnect_idle(); return true;
            });
            snapshot = refresh_routes(brokers, config.broker_refresh_parallelism, healthy_cursor, refresh_cursor);
        }
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (!snapshot.empty()) request_gpu_sample();
#endif
        capacity_update();
        std::vector<std::future<void>> requests;
        for (auto const& broker : snapshot) requests.push_back(std::async(std::launch::async, [this, broker]
        {
            if (stopping.load()) return;
            bool conflict = false;
            try
            {
                pool::Endpoint address, advertised_endpoint;
                std::string alternate_source;
                uint64_t revision;
                { std::lock_guard lock(brokers_mutex); address = broker->endpoint; advertised_endpoint = broker->advertised_endpoint;
                  revision = broker->revision; alternate_source = broker->alternate_source; }
                auto const until = Clock::now() + std::chrono::milliseconds(config.broker_refresh_ms);
                auto client = broker->client.with_deadline(until);
                auto value = offer();
                bool const named_listener = !config.advertise.port && !pool::numeric_host(value.endpoint.host);
                bool const routed = named_listener || value.endpoint.host == "0.0.0.0" || value.endpoint.host == "::";
                std::string source;
                if (routed)
                {
                    source = listener->route_address(address, until);
                    if (named_listener && value.endpoint.server_name.empty()) value.endpoint.server_name = value.endpoint.host;
                    // Simultaneous aliases can return in a different order than the
                    // broker accepted them. Keep its working endpoint on this source.
                    if (source == alternate_source) value.endpoint = advertised_endpoint;
                    else value.endpoint.host = source;
                }
                if (revision == value.capacity_revision && value.endpoint == advertised_endpoint &&
                    client.heartbeat(instance, value.capacity_revision, value.admission))
                {
                    std::lock_guard lock(brokers_mutex); broker->mark_healthy();
                    return;
                }
                if (!advertised_endpoint.host.empty() && value.endpoint != advertised_endpoint)
                {
                    capacity_update({}, true);
                    auto route = value.endpoint; value = offer(); value.endpoint = std::move(route);
                }
                std::string peer, node;
                std::string epoch;
                // Older brokers require a positive CPU field on registration.
                // Close their last positive revision before withdrawing it.
                if (revision && !value.capacity.cpu_threads)
                    (void)client.heartbeat(instance, revision, value.admission);
                try { epoch = !revision && routed ? client.register_worker_route(value, &peer, &node) : client.register_worker(value, &peer, &node); }
                catch (pool::CapacityReserved const&)
                {
                    // An unstarted lease is invisible to this worker. Its
                    // broker keeps the previous revision until release. Keep
                    // the remaining CPU and codec lanes discoverable meanwhile.
                    if (!revision || !client.heartbeat(instance, revision, value.admission)) throw;
                    std::lock_guard lock(brokers_mutex); broker->mark_healthy();
                    return;
                }
                std::lock_guard lock(brokers_mutex);
                auto same = std::find_if(brokers.begin(), brokers.end(), [&](auto const& registered)
                { return registered != broker && !registered->epoch.empty() && registered->epoch == epoch && registered->identity == peer; });
                if (same != brokers.end())
                {
                    auto& registered = **same;
                    auto route = std::find(registered.routes.begin(), registered.routes.end(), address);
                    if (route == registered.routes.end() && registered.routes.size() < max_broker_routes)
                        route = registered.routes.insert(route, address);
                    // Heartbeat the route on which the advertised endpoint was
                    // accepted so loss of that path actually triggers failover.
                    if (!registered.healthy || (!registered.alternate_source.empty() && source == value.endpoint.host))
                    {
                        if (route == registered.routes.end()) registered.routes[registered.route_cursor] = address;
                        else registered.route_cursor = size_t(route - registered.routes.begin());
                        registered.client.reroute(address); registered.endpoint = address;
                        registered.alternate_source.clear();
                    }
                    registered.mark_healthy();
                    registered.revision = value.capacity_revision;
                    registered.advertised_endpoint = value.endpoint;
                    std::erase(brokers, broker); return;
                }
                broker->epoch = std::move(epoch); broker->revision = value.capacity_revision;
                broker->identity = peer; broker->node_id = node;
                broker->advertised_endpoint = value.endpoint;
                broker->alternate_source = routed && source != value.endpoint.host ? std::move(source) : std::string{};
                broker->mark_healthy(); return;
            }
            catch (pool::WorkerRegistrationConflict const&) { conflict = true; }
            catch (...) {}
            std::lock_guard lock(brokers_mutex); broker->healthy = false; broker->registration_conflict = conflict;
            if (broker->routes.size() > 1)
            {
                broker->route_cursor = (broker->route_cursor + 1) % broker->routes.size();
                broker->endpoint = broker->routes[broker->route_cursor]; broker->client.reroute(broker->endpoint);
                broker->alternate_source.clear();
            }
        }));
        for (auto& request : requests) request.get();
        // Refresh active brokers first. A replacement probe uses only the time
        // left in this refresh and shares the retiring registration's channel.
        rotate_brokers(addresses, refresh_deadline);
    }
    void rotate_brokers(std::vector<pool::Endpoint> const& addresses, Clock::time_point until)
    {
        if (addresses.empty() || Clock::now() >= until) return;
        std::shared_ptr<Registration> candidate;
        std::optional<pool::Endpoint> replacement;
        {
            std::lock_guard lock(brokers_mutex);
            if (brokers.size() < config.max_brokers) return;
            size_t next = 0;
            for (size_t offset = 0; offset < addresses.size(); ++offset)
            {
                auto const index = (discovery_cursor + offset) % addresses.size();
                auto const& address = addresses[index];
                if (!address.port || address.host.empty() || std::any_of(brokers.begin(), brokers.end(), [&](auto const& broker)
                    { return std::find(broker->routes.begin(), broker->routes.end(), address) != broker->routes.end(); })) continue;
                replacement = address; next = index + 1; break;
            }
            if (!replacement) return;
            auto const now = Clock::now(); auto const cadence = std::chrono::milliseconds(config.broker_rotation_ms);
            for (auto const& broker : brokers)
                if (broker->healthy && !broker->retired && !broker->client.shared() && now - broker->admitted >= cadence &&
                    now - broker->rotation_attempt >= cadence && (!candidate || broker->rotation_attempt < candidate->rotation_attempt)) candidate = broker;
            if (!candidate) return;
            discovery_cursor = next;
            candidate->rotation_attempt = now;
        }
        try
        {
            auto tls = config.tls; tls.read_only_membership = true;
            auto probe = candidate->client.for_peer(*replacement, tls).with_deadline(until);
            (void)probe.status({pool::StatusSection::Workers, 0, 1});
            if (!candidate->client.with_deadline(until).retire_worker(instance)) return;
        }
        catch (...) { return; }
        {
            std::lock_guard lock(brokers_mutex); candidate->retired = true; candidate->healthy = false;
            // The broker atomically refused retirement if any lease remained.
            // A late stale caller can still retain a copy; keep its charged
            // transport until that caller observes the fenced lease and exits.
            if (candidate->client.shared()) return;
            candidate->client.disconnect_idle(); std::erase(brokers, candidate);
            brokers.push_back(std::make_shared<Registration>(*replacement, config.tls));
        }
    }

#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    void request_gpu_sample()
    {
        auto const state = gpu_recovery.load();
        if (!gpu_enabled || (state && !state->gpu_bytes)) return;
#ifndef __linux__
        if (state && state->next_upgrade == UINT64_MAX) return;
#endif
        { std::lock_guard lock(admission_mutex); if (controlled_admission() != pool::WorkerAdmission::Accepting) return; }
        {
            std::lock_guard lock(jobs_mutex);
            auto const now = Clock::now();
            if (now < next_gpu_sample) return;
            next_gpu_sample = now + std::chrono::seconds(1);
            sample_gpu = true;
            check_idle_output = true;
        }
        jobs_ready.notify_one();
    }
    uint64_t native_headroom(uint64_t resident) const
    {
        auto const reading = pos2gpu::worker_gpu_headroom(config.device, resident, !config.gpu_capacity_measured);
        return std::min<uint64_t>(reading.value_or(0), config.capacity.gpu_bytes);
    }
    GpuProducerPreflight const* native_tier(GpuShape shape, uint64_t room) const
    {
        auto const found = gpu_tiers.find(shape);
        if (found != gpu_tiers.end()) for (auto const& tier : found->second)
            if (tier.device_bytes <= room) return &tier;
        return nullptr;
    }
    uint64_t refresh_native_gpu(bool recycle = true)
    {
        // Only the GPU thread owns these allocations. Sample between jobs so
        // another task's temporary tables can never be credited as reusable.
        bool const cooling = resource_sampler.cooling();
        auto room = cooling ? 0 : native_headroom(gpu ? gpu->device_resident_bytes() : 0);
        if (gpu && recycle)
        {
            auto const* next = native_tier({gpu_k, gpu_strength}, room);
            if (!next || !gpu->apply_device_budget(room, *next))
            {
                discard_gpu();
                if (gpu_recovery.load()) return 0;
                room = cooling ? 0 : native_headroom(0);
            }
        }
        auto previous = native_gpu.load();
        bool changed = !previous || previous->cooling != cooling;
        for (auto const& [shape, tiers] : gpu_tiers)
        {
            if (changed || room == previous->bytes) break;
            auto const* selected = native_tier(shape, room);
            auto const old = previous->profiles.find(shape);
            if ((old != previous->profiles.end()) != bool(selected)) { changed = true; break; }
            if (!selected) continue;
            if (old->second.tier != selected->tier || old->second.device_bytes != selected->device_bytes)
            { changed = true; break; }
            auto const [k, strength] = shape;
            if (GpuProducer::worker_budget_class(k, strength, *selected, room) !=
                GpuProducer::worker_budget_class(k, strength, *selected, previous->bytes))
            { changed = true; break; }
        }
        if (changed)
        {
            auto value = std::make_shared<NativeGpuOffer>();
            value->cooling = cooling;
            for (auto const& [shape, tiers] : gpu_tiers)
                if (auto const* selected = native_tier(shape, room)) value->profiles.emplace(shape, *selected);
            // The grant serializes one device. Keep it stable while the same
            // tiers, output buffers and match paths fit. Each native job also
            // checks its exact signed envelope against the current headroom.
            if (!value->profiles.empty()) value->bytes = room;
            { std::lock_guard lock(advertisement_mutex); native_gpu.store(std::move(value)); generation_profiles_changed = true; }
            heartbeat_ready.notify_all();
        }
        return room;
    }
    uint64_t gpu_generation_host_bytes(GpuProducerPreflight const& profile, uint8_t k, uint8_t strength,
        size_t members, uint64_t retained, bool isolated) const
    {
        if (isolated) {
            auto const raw = multiply(fragment_count_bound(k,strength), sizeof(uint64_t));
            return add(add(add(child_host_bytes(profile,k,strength), multiply(raw,members-1)),
                multiply(add(boundary_bytes(k), worker_gpu::header_bytes), members)), config.max_task_bytes);
        }
        auto const peak = add(native_gpu_peak(profile, k, members), config.max_task_bytes);
        return peak > retained ? peak - retained : multiply(boundary_bytes(k), members);
    }
    uint64_t minimum_gpu_host_bytes(uint8_t k, uint8_t strength, size_t members, uint64_t retained) const
    {
        if (auto state = gpu_recovery.load())
        {
            if (!pos2gpu::supported_plot_parameters(k, strength)) return 0;
            GpuProducerPreflight profile;
            profile.tiled_host_bytes = state->minimum_tiled[worker_gpu::profile_index(k, strength)];
            if (!profile.tiled_host_bytes) return 0;
            return gpu_generation_host_bytes(profile,k,strength,members,0,true);
        }
        auto at = gpu_tiers.find({k, strength});
        if (at == gpu_tiers.end()) return 0;
        uint64_t minimum = UINT64_MAX;
        for (auto const& profile : at->second)
            minimum = std::min(minimum,gpu_generation_host_bytes(profile,k,strength,members,retained,false));
        return minimum;
    }
    void update_idle_gpu_output()
    {
        if (!gpu) return;
        resource_sampler.locked_output(gpu->locked_host_output_bytes());
        auto selected = gpu_profile(gpu_k, gpu_strength);
        if (!selected || selected->tier != gpu->tier()) { discard_gpu(); return; }
        auto const minimum = gpu_singleton_bytes(config, *selected, gpu_k, gpu_retained.bytes);
        if (budget->task_capacity() >= minimum) { idle_generation_bytes.store(minimum); return; }
        resource_sampler.locked_output(0);
        gpu->release_host_output();
        gpu_retained.resize(gpu->retained_host_bytes());
        retained_gpu_host.store(gpu_retained.bytes);
        idle_generation_bytes.store(0);
    }
    void discard_gpu()
    {
        resource_sampler.locked_output(0);
        gpu.reset();
        if (!gpu_recovery.load())
        {
            // The final queue drain can be the first report of a device loss.
            // Preserve its cause and charge outstanding frees before retrying.
            if (auto loss = pos2gpu::async_device_loss(gpu_identity.backend); !loss.empty())
                lost_gpu(std::move(loss));
            else if (unconfirmed_gpu_frees.host || unconfirmed_gpu_frees.device)
                lost_gpu("GPU driver could not confirm allocation cleanup");
        }
        if (unconfirmed_gpu_frees.host) budget->hold_unconfirmed_host(unconfirmed_gpu_frees.host);
        unconfirmed_gpu_frees.clear_unwind();
        if (gpu_retained.budget) gpu_retained.resize(GpuProducer::runtime_host_allowance_bytes());
        retained_gpu_host.store(gpu_retained.bytes); idle_generation_bytes.store(0);
    }
#endif
    uint64_t generation_host_bytes(uint8_t k, uint8_t strength, size_t members, bool use_gpu, uint64_t retained, unsigned threads) const
    {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (use_gpu)
        {
            auto const selected = gpu_profile(k, strength);
            if (!selected)
            {
                if (minimum_gpu_host_bytes(k,strength,members,retained)) throw GenerationCapacityChanged("GPU adapter headroom changed");
                throw pool::UnsupportedResources("GPU task has no admitted generation profile");
            }
            return gpu_generation_host_bytes(*selected,k,strength,members,retained,bool(gpu_recovery.load()));
        }
#endif
        return worker_cpu_task_bytes(k, strength, members, config.max_task_bytes, threads);
    }
    std::vector<pool::GenerationProfile> profiles(pool::Resources const& capacity, uint64_t standing) const
    {
        std::vector<pool::GenerationProfile> result;
        auto const retained = standing - service_baseline;
        for (auto k : pos2gpu::plot_format::sizes)
            for (uint8_t strength = STRENGTH_MIN; k <= config.max_k && pos2gpu::supported_plot_strength(k, strength); ++strength)
            {
                auto const cpu = cpu_generation_profile(config, capacity, k, strength);
                result.push_back(cpu);
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                auto const original = gpu_profiles.find({k, strength});
                auto const selected = gpu_profile(k, strength);
                if (selected || original != gpu_profiles.end() ||
                    (gpu_enabled && k == pos2gpu::plot_format::smallest_k && gpu_recovery.load()))
                {
                    auto gpu = cpu; gpu.kind = pool::Kind::GenerateGpu;
                    gpu.max_batch_members = config.max_batch_members;
                    gpu.member_host_bytes = native_gpu_member_bytes(k, selected && selected->replay);
                    if (auto state = gpu_recovery.load(); state && selected) {
                        gpu.resources.host_bytes = add(add(child_host_bytes(*selected,k,strength),
                            add(boundary_bytes(k),worker_gpu::header_bytes)),config.max_task_bytes);
                        gpu.member_host_bytes = add(gpu.member_host_bytes,worker_gpu::header_bytes);
                    } else if (selected)
                        gpu.resources.host_bytes = gpu_singleton_bytes(config, *selected, k, retained);
                    else if (original != gpu_profiles.end())
                        gpu.resources.host_bytes = gpu_singleton_bytes(config, original->second, k, retained);
                    // Preserve the immutable physical capability; eligibility follows this tier revision.
                    if (selected && (independent_k_mask & (1u << k)))
                        gpu.independent_unavailable = gpu_recovery.load() ?
                            original == gpu_profiles.end() || original->second.tier != "pool" : selected->tier != "pool";
                    // V8 instances have immutable GPU capability and pooled-k masks. Keep their
                    // shapes on re-registration. A withdrawn shape cannot fit the live capacity.
                    gpu.resources.gpu_bytes = selected ? capacity.gpu_bytes :
                        capacity.gpu_bytes ? UINT64_MAX : config.capacity.gpu_bytes;
                    result.push_back(gpu);
                }
#endif
            }
        require(result.size() <= pool::max_generation_profiles, "worker generation profile limit exceeded");
        return result;
    }

    WorkerCancellation cancellation(WorkerCancellation value) const
    { value.service_stop = &stopping; value.deadline = std::min(value.deadline,
        Clock::now() + std::chrono::milliseconds(config.task_timeout_ms)); return value; }

#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    std::unique_ptr<worker_gpu::Mapping> mapped_gpu_member(unsigned k,unsigned strength,
        std::array<uint8_t,32> const& id, unsigned threads, std::string const& tier,
        uint64_t host_bytes, uint64_t gpu_bytes, WorkerCancellation const& cancel,
        worker_gpu::Probe probe = worker_gpu::generation)
    {
        auto mapping = worker_gpu::Mapping::open(worker_gpu::mapping_size(
            probe == worker_gpu::budget_only ? 1 : fragment_count_bound(k,strength)));
        auto& r = mapping->request();
        auto const& tuning = pos2gpu::plot_runtime_options();
        r.max_vram = tuning.max_vram; r.vram_margin = tuning.vram_margin;
        r.phase_timing = tuning.phase_timing; r.gpu_trace = tuning.gpu_trace;
        r.k = k; r.strength = strength; r.threads = threads; r.id = id;
        r.probe = probe; r.host_bytes = host_bytes; r.gpu_bytes = gpu_bytes; r.original_total = gpu_identity.vram_bytes;
        r.live_budget_required = config.gpu_capacity_measured; gpu_text(r.tier,tier);
        gpu_text(r.name,gpu_identity.name); gpu_text(r.physical,gpu_identity.physical_identity);
        gpu_text(r.backend,gpu_identity.backend);
        auto changed_room = [&](bool unavailable)
        {
            auto state = gpu_recovery.load();
            if (probe || !state || !state->gpu_bytes) return;
            auto const ceiling = config.capacity.gpu_bytes - std::min(config.capacity.gpu_bytes, unconfirmed_gpu_frees.device);
            auto const room = r.measured_room == UINT64_MAX ? 0 : std::min(ceiling, r.measured_room);
            auto current = state->profiles.find({k, strength});
            bool changed = unavailable && current != state->profiles.end() && room < current->second.device_bytes;
            changed = changed || room >= state->next_upgrade;
            // Fresh processes own recovered work. Renew their independently
            // verified profiles only after an observed change in feasibility.
            if (changed) lost_gpu(state->cause);
        };
        try { mapping->run([&] { cancel.check(); }); }
        catch (worker_gpu::ResourcesUnavailable const& error)
        {
            if (probe) throw;
            auto previous = gpu_recovery.load(); changed_room(true);
            if (gpu_recovery.load() != previous) throw GenerationCapacityChanged(error.what());
            throw pool::UnsupportedResources(error.what());
        }
        changed_room(false);
        return mapping;
    }
    void lost_gpu(std::string cause)
    {
        unconfirmed_gpu_frees.confirm_loss();
        auto state = std::make_shared<Recovery>();
        state->cause = pool::worker_diagnostic(std::move(cause));
        { std::lock_guard lock(advertisement_mutex); gpu_recovery.store(std::move(state)); generation_profiles_changed = true; }
        gpu_probe_delay = std::chrono::seconds(1);
        next_gpu_probe = Clock::now() + gpu_probe_delay;
        heartbeat_ready.notify_all();
    }
    // Only the GPU thread publishes recovery state. Thermal telemetry uses
    // the saved adapter identity and never enters the failed GPU runtime.
    bool refresh_recovery_cooling(std::shared_ptr<Recovery const> const& state)
    {
        bool const cooling = resource_sampler.cooling();
        if (cooling != state->cooling)
        {
            auto next = std::make_shared<Recovery>(*state);
            next->cooling = cooling;
            { std::lock_guard lock(advertisement_mutex); gpu_recovery.store(std::move(next)); generation_profiles_changed = true; }
            heartbeat_ready.notify_all();
        }
        return cooling;
    }
    void probe_gpu()
    {
        auto state = gpu_recovery.load();
        if (!state) return;
        bool const sample = state->gpu_bytes;
        auto const begin = Clock::now();
        try {
            // Keep checking temperature even when no larger tier can fit.
            // A thermal hold does not invalidate a successful canary.
            if (refresh_recovery_cooling(state))
            {
                if (!sample) next_gpu_probe = begin + std::chrono::seconds(1);
                return;
            }
            if (sample && (state->next_upgrade == UINT64_MAX || begin < next_gpu_probe)) return;
            next_gpu_probe = begin + gpu_probe_delay;
            gpu_probe_delay = std::min(gpu_probe_delay*2, std::chrono::seconds(60));
            { std::lock_guard lock(admission_mutex); if (controlled_admission() != pool::WorkerAdmission::Accepting) return; }
            auto const initial = gpu_profiles.find({18, 2});
            auto const device_room = config.capacity.gpu_bytes - std::min(config.capacity.gpu_bytes, unconfirmed_gpu_frees.device);
            if (!distinct_gpu || !device_room) return;
            auto cancel = cancellation({});
            // Native preflight itself can lose the device. The fresh child reports
            // its measured host requirement before allocating any generation tables.
            auto const initial_bytes = initial != gpu_profiles.end() ? child_host_bytes(initial->second,18,2) :
                add(GpuProducer::runtime_host_allowance_bytes(), reference_canary_bytes());
            auto const child_bytes = std::max(initial_bytes, probe_host_bytes);
            auto const raw = multiply(fragment_count_bound(18,2), sizeof(uint64_t));
            auto const peak = sample ? add(worker_gpu::mapping_size(1), GpuProducer::runtime_host_allowance_bytes()) :
                add(worker_gpu::header_bytes, std::max(child_bytes, add(raw,reference_canary_bytes())));
            WorkerCancellation reserve = cancel;
            reserve.deadline = std::min(reserve.deadline, begin + std::chrono::milliseconds(200));
            auto outer = config.reserve_gpu_probe ? config.reserve_gpu_probe(peak) : nullptr;
            if (config.reserve_gpu_probe && !outer) return;
            auto memory = budget->acquire(peak, false, reserve);
            CpuWork cpu(offered_cpu,scheduler.get(),reserve,1);
            cancel.deadline = std::min(cancel.deadline, Clock::now()+std::chrono::seconds(60));
            std::array<uint8_t,32> id{};
            auto mapping = mapped_gpu_member(18,2,id,1,config.tier,sample ? peak : child_bytes,device_room,cancel,
                sample ? worker_gpu::budget_only : worker_gpu::canary);
            auto const& r = mapping->request();
            if (sample)
            {
                auto const room = r.measured_room == UINT64_MAX ? 0 : std::min(device_room,r.measured_room);
                if (room >= state->next_upgrade || std::ranges::any_of(state->profiles,
                    [&](auto const& entry) { return entry.second.device_bytes > room; }))
                    lost_gpu(state->cause);
                return;
            }
            // The child and original parent runtime are independent. A successful
            // enumeration or driver call cannot prove that fresh output is usable.
            WorkerReferencePlotter::Options options{}; options.validate = false; options.verbose = false;
            CancelProgress progress(cancel); options.sink = &progress;
            worker_detail::CpuLimit limit(1);
            auto const expected = WorkerReferencePlotter(parameters(18,2,id)).run(options).t3_proof_fragments;
            auto const result = mapping->output().first(size_t(r.count));
            require(std::ranges::equal(expected,result), "fresh GPU canary differs from the CPU reference");
            auto recovered = std::make_shared<Recovery>();
            recovered->cause = state->cause; recovered->gpu_bytes = std::min(device_room,r.safe_gpu_bytes);
            recovered->next_upgrade = r.next_upgrade;
            for (auto k : pos2gpu::plot_format::sizes)
                for (unsigned strength = STRENGTH_MIN; pos2gpu::supported_plot_strength(k, strength); ++strength)
                {
                    auto const index = worker_gpu::profile_index(k, strength);
                    auto const& profile = r.profiles[index];
                    recovered->minimum_tiled[index] = profile.minimum_tiled;
                    if (!profile.device || !profile.borrowed || !profile.tiled || profile.tier[sizeof(profile.tier)-1]) continue;
                    recovered->profiles.emplace(GpuShape{k, strength}, GpuProducerPreflight{profile.tier,profile.borrowed,profile.tiled,
                        profile.device,gpu_identity.physical_identity});
                }
            require(recovered->gpu_bytes && recovered->profiles.contains({18, 2}), "fresh GPU has no admitted generation profile");
            { std::lock_guard lock(admission_mutex); if (controlled_admission() != pool::WorkerAdmission::Accepting) return; }
            // The isolated executor needs a different host grant even if the
            // same total GPU and host capacity is available after its canary.
            { std::lock_guard lock(advertisement_mutex); gpu_recovery.store(std::move(recovered)); generation_profiles_changed = true; }
            gpu_probe_delay = std::chrono::seconds(1);
            heartbeat_ready.notify_all();
        }
        catch (worker_gpu::DeviceLost const&) { if (sample) lost_gpu(state->cause); }
        catch (worker_gpu::ResourcesUnavailable const& error)
        { probe_host_bytes = std::max(probe_host_bytes, error.host_bytes); }
        catch (std::exception const&) { /* Keep the GPU withdrawn until a complete canary succeeds. */ }
        next_gpu_probe = Clock::now() + gpu_probe_delay;
    }
#endif

    void gpu_loop()
    {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        auto log = std::make_shared<pos2gpu::AsyncErrorLog>();
        pos2gpu::ScopedAsyncErrors errors(log);
        pos2gpu::ObserveGpuCleanup cleanup(unconfirmed_gpu_frees);
        unconfirmed_gpu_frees.reported_loss = []() noexcept {
            auto& log = pos2gpu::async_errors();
            if (!log.count.load(std::memory_order_relaxed)) return false;
            std::lock_guard lock(log.mu);
            return !log.device_loss.empty() && log.loss_backend == log.backend;
        };
        pos2gpu::WorkerErrorRegistration registration(*log, gpu_identity.backend, [this]
        {
            { std::lock_guard lock(jobs_mutex); check_idle_output = true; } jobs_ready.notify_one();
        });
#endif
        while (gpu_enabled)
        {
            std::packaged_task<void()> job;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            bool sample = false;
#endif
            {
                std::unique_lock lock(jobs_mutex);
                auto ready = [&] { return stopping.load() || !gpu_jobs.empty() || check_idle_output; };
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                if (auto state = gpu_recovery.load(); state && !state->gpu_bytes)
                    jobs_ready.wait_until(lock, next_gpu_probe, ready);
                else
#endif
                    jobs_ready.wait(lock, ready);
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                sample = std::exchange(sample_gpu, false);
#endif
                check_idle_output = false;
                if (!gpu_jobs.empty()) { job = std::move(gpu_jobs.front()); gpu_jobs.pop_front(); }
                else if (stopping.load()) break;
            }
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            if (!gpu_recovery.load()) if (auto loss = pos2gpu::async_device_loss(); !loss.empty())
            { lost_gpu(std::move(loss)); discard_gpu(); }
            if (sample && !gpu_recovery.load()) try { refresh_native_gpu(); }
            catch (...)
            {
                if (auto cause = gpu_failure(std::current_exception(), gpu_identity.backend); !cause.empty()) lost_gpu(std::move(cause));
                discard_gpu();
            }
            if (!gpu_recovery.load()) if (auto cause = pos2gpu::async_device_loss(); !cause.empty())
            { lost_gpu(std::move(cause)); discard_gpu(); }
#endif
            if (job.valid()) job();
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            else if (auto state = gpu_recovery.load(); state && (state->gpu_bytes ? sample : Clock::now() >= next_gpu_probe))
                probe_gpu();
            else try { update_idle_gpu_output(); } catch (...) { discard_gpu(); }
#endif
        }
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        resource_sampler.locked_output(0); gpu.reset(); gpu_retained.release();
#endif
    }
    void on_gpu(std::function<void()> operation)
    {
        std::packaged_task<void()> task(std::move(operation)); auto done = task.get_future();
        {
            std::lock_guard lock(jobs_mutex);
            if (stopping.load()) throw WorkerServiceStopped();
            gpu_jobs.push_back(std::move(task));
        }
        jobs_ready.notify_one(); done.get();
    }

    // Validates the complete member before emitting metadata. Word tiles use
    // the same low-field layout as CompactMemberBuilder without retaining a
    // second full compact member beside the reference producer's raw output.
    void packed(uint8_t k, std::span<uint64_t const> raw, WorkerPackedSink const& sink,
                WorkerCancellation const& cancel)
    {
        require(raw.size() <= UINT32_MAX, "worker compact fragment count exceeds narrow indexes");
        size_t const chunks = size_t(PlotGroupFile::getChunkCountForK(k));
        std::vector<uint32_t> boundaries;
        uint64_t const width = k + PlotGroupFile::PROOFS_PER_CHUNK_BITS;
        uint64_t const range = uint64_t(1) << width;
        PackedMemberValidation validation{uint64_t(raw.size()), 0};
        {
            CpuWork compute(offered_cpu, scheduler.get(), cancel);
            boundaries.resize(chunks + 1);
            size_t cursor = 0; uint64_t previous = 0;
            uint64_t const maximum_delta = uint64_t(72 - k) * (178ull << (k - 8));
            for (size_t chunk = 0; chunk < chunks; ++chunk)
            {
                cancel.check(); boundaries[chunk] = uint32_t(cursor);
                uint64_t const start = uint64_t(chunk) * range;
                previous = start;
                while (cursor < raw.size() && (raw[cursor] >> width) == chunk)
                {
                    require(raw[cursor] >= previous, "worker produced unsorted member fragments");
                    if (cursor != boundaries[chunk] && raw[cursor] - previous >= maximum_delta)
                        validation.flags |= PackedMemberValidation::wide_delta;
                    previous = raw[cursor++];
                }
            }
            boundaries[chunks] = uint32_t(cursor);
            require(cursor == raw.size(), "worker produced out-of-range member fragments");
        }
        cancel.check(); sink({boundaries, {}, validation}, raw.size());
        size_t const words_per_tile = std::max<size_t>(1, (config.tls.max_frame_bytes - 128) / sizeof(uint64_t));
        std::vector<uint64_t> words; words.reserve(words_per_tile);
        uint64_t word = 0; unsigned filled = 0;
        size_t cursor = 0;
        while (cursor < raw.size())
        {
            {
                CpuWork compute(offered_cpu, scheduler.get(), cancel);
                while (cursor < raw.size() && words.size() < words_per_tile)
                {
                    uint64_t const value = raw[cursor++] & (range - 1);
                    word |= value << filled;
                    unsigned const available = 64 - filled;
                    if (width >= available)
                    { words.push_back(word); word = width == available ? 0 : value >> available; filled = unsigned(width - available); }
                    else filled += unsigned(width);
                }
                if (cursor == raw.size() && filled && words.size() < words_per_tile)
                { words.push_back(word); word = 0; filled = 0; }
            }
            cancel.check(); if (!words.empty()) sink({{}, words, {}}, raw.size()); words.clear();
        }
        if (filled) { cancel.check(); sink({{}, std::span<uint64_t const>(&word, 1), {}}, raw.size()); }
    }

    void generation(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
        WorkerPackedSink const& packed_sink, ContributionBlockSink const& contribution_sink,
        WorkerCancellation cancel, bool use_gpu, bool task_slot = true, pool::Resources const* grant = nullptr,
        std::function<void(WorkerTaskAdmission const&)> const& admit = {}, WorkerFreshManifest const& manifest = {},
        bool independent = false)
    {
        cancel = cancellation(cancel); cancel.check();
        if (k > config.max_k) throw pool::UnsupportedResources("the worker did not offer this plot size");
        require(!ids.empty() && ids.size() <= config.max_batch_members &&
            (bool(packed_sink) != bool(contribution_sink)), "worker generation batch exceeds configured limit");
        require(!independent || (use_gpu && contribution_sink && !manifest), "invalid independent contribution task");
        // A singleton has the same framing and resource contract on every
        // tier, including an older broker's one-member independent request.
        if (ids.size() == 1) independent = false;
        size_t const retained_members = independent ? 1 : ids.size();
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        auto const admitted_context = use_gpu ? gpu_recovery.load() : nullptr;
        if (admitted_context && !admitted_context->gpu_bytes) throw pool::TransientTransport("GPU is recovering");
#endif
        auto const bound = fragment_count_bound(k, strength);
        uint64_t const indexes = multiply(boundary_bytes(k), retained_members);
        uint64_t const prior_retained = retained_gpu_host.load();
        uint64_t native_credit = use_gpu ? prior_retained : 0;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        if (admitted_context) native_credit = 0;
#endif
        auto const capacity = grant ? *grant : current_capacity().capacity;
        unsigned threads = grant ? grant->cpu_threads : std::min(config.generation_threads, capacity.cpu_threads);
        require(threads && threads <= config.capacity.cpu_threads, "generation CPU allowance exceeds worker offer");
        auto const cpu_overhead = use_gpu ? 0 : cpu_task_overhead(k, strength, retained_members, config.max_task_bytes);
        auto const demand = use_gpu ? pool::Resources{threads, 1,
            generation_host_bytes(k, strength, retained_members, true, prior_retained, threads), offered_gpu_bytes()} :
            cpu_task_grant(k, strength, threads, capacity.host_bytes, cpu_overhead);
        threads = demand.cpu_threads;
        uint64_t const dynamic_peak = demand.host_bytes;
        if (grant && dynamic_peak > grant->host_bytes)
        {
            if (use_gpu)
                throw GenerationCapacityChanged("current GPU tier exceeds the original host grant");
            throw pool::UnsupportedResources("generation model exceeds leased host memory");
        }
        if (admit)
        {
            WorkerTaskAdmission value; value.worker = status(); value.local_fallback = true;
            value.task.compatibility = worker_compatibility(); value.task.kind = use_gpu ? pool::Kind::GenerateGpu : pool::Kind::GenerateCpu;
            value.task.k = k; value.task.strength = strength; value.task.work_units = ids.size();
            value.task.generation_output = generation_output(packed_sink ? Operation::Packed : manifest ? Operation::Fresh : Operation::Contributions);
            value.task.independent_members = independent;
            value.task.resources = {threads, 1, dynamic_peak, use_gpu ? offered_gpu_bytes() : 0};
            admit(value); cancel.check();
        }
        auto memory = budget->acquire(dynamic_peak, task_slot, cancel);
        auto execute = [&]
        {
            bool const profile = phase_timing();
            auto const start = profile ? Clock::now() : Clock::time_point{};
            Clock::duration encoding{}, independent_generation{};
            unsigned codec_lanes = 0;
            uint64_t task_retained = 0;
            uint64_t generated_retained = 0;
            bool delivered_packed = false;
            std::vector<Member> compact;
            std::unique_ptr<MemberBatchHash> hash;
            auto accept_compact = [&](Member member)
            {
                cancel.check();
                // Release generation permits before a blocking sink. Its
                // transport may need the same CPU permit.
                if (packed_sink)
                    std::move(member).drain_packed((config.tls.max_frame_bytes - 128) / sizeof(uint64_t),
                        [&](auto const& tile, size_t count) { cancel.check(); packed_sink(tile, count); });
                else compact.push_back(std::move(member));
            };
            uint64_t isolated_resident = 0;
            std::vector<std::vector<uint64_t>> owned;
            std::vector<std::span<uint64_t const>> members; members.reserve(ids.size());
            auto encode_contributions = [&](size_t first_member, size_t count, unsigned available_threads)
            {
                size_t const chunks = size_t(PlotGroupFile::getChunkCountForK(k));
                std::vector<Member> views;
                std::vector<FragmentBoundaries> boundaries;
                uint64_t resident = 0, maximum_symbols = 0, payload = 0, largest = 0;
                uint64_t const first_chunk = first_member * chunks;
                if (compact.empty())
                {
                    resident = add(resident, isolated_resident);
                    for (auto const& raw : owned) resident = add(resident, multiply(raw.capacity(), sizeof(uint64_t)));
                    for (auto raw : members)
                    {
                        CpuWork cpu(offered_cpu, scheduler.get(), cancel);
                        require(raw.size() <= UINT32_MAX, "invalid worker generation output");
                        views.push_back(Member::borrowed(raw));
                        auto& index = boundaries.emplace_back(); index.reset(chunks, raw.size());
                        size_t cursor = 0; uint64_t previous = 0;
                        for (size_t c = 0; c < chunks; ++c)
                        {
                            if (!(c % initial_contribution_window_chunks)) cancel.check();
                            size_t const begin = cursor; index.set(c, begin);
                            while (cursor < raw.size() && (raw[cursor] >> (k + PlotGroupFile::PROOFS_PER_CHUNK_BITS)) == c)
                            {
                                require(raw[cursor] >= previous, "invalid worker generation output");
                                previous = raw[cursor++];
                            }
                            if (count == 1) maximum_symbols = std::max<uint64_t>(maximum_symbols, cursor - begin);
                        }
                        require(cursor == raw.size(), "out-of-range worker member"); index.set(chunks, cursor);
                    }
                }
                else for (auto const& member : compact) resident = add(resident, member.storage_bytes());
                Members const source(compact.empty() ? views : compact);
                require(source.size() == count, "worker generation lost a batch member");
                auto regions = [&](size_t chunk, FragmentRegion* result)
                {
                    uint64_t symbols = 0;
                    for (size_t m = 0; m < count; ++m)
                    {
                        auto view = source[m];
                        result[m] = view.compact() ? view.region(chunk) :
                            view.region(chunk, boundaries[m][chunk], boundaries[m][chunk + 1] - boundaries[m][chunk]);
                        symbols += result[m].size();
                    }
                    return symbols;
                };
                if (manifest || count > 1 || !compact.empty())
                {
                    CpuWork cpu(offered_cpu, scheduler.get(), cancel);
                    std::vector<FragmentRegion> row(count);
                    for (size_t c = 0; c < chunks; ++c)
                    {
                        if (!(c % initial_contribution_window_chunks)) cancel.check();
                        maximum_symbols = std::max(maximum_symbols, regions(c, row.data()));
                        if (manifest)
                        {
                            uint64_t const bytes = ChunkCodec::fresh_bound(k, c, row);
                            payload = add(payload, bytes); largest = std::max(largest, bytes);
                        }
                    }
                }
                auto reserve_codec = [&](uint64_t bytes)
                {
                    // A compact member already owns its chunk index.
                    auto const needed = add(add(add(resident, compact.empty() ? indexes : 0), bytes), generated_retained);
                    if (grant && needed > add(grant->host_bytes, native_credit))
                        throw pool::UnsupportedResources("initial contribution codec exceeds leased host memory");
                    auto const dynamic = needed > task_retained ? needed - task_retained : indexes;
                    if (dynamic > memory.bytes) memory.resize(dynamic);
                };
                auto const maximum_work = ChunkCodec::estimate_work(k, 0, maximum_symbols);
                if (maximum_work > config.max_task_bytes)
                    throw pool::UnsupportedResources("initial contribution codec exceeds configured task scratch limit");
                auto max_window = manifest ? fresh_group_window_chunks : initial_contribution_window_chunks;
                unsigned lanes = available_threads;
                auto const row_bytes = sizeof(ChunkInput) + sizeof(uint64_t) + count * sizeof(FragmentRegion);
                auto overhead = [&] { return ParallelEncoder::memory_bytes(lanes) +
                    max_window * row_bytes +
                    (manifest ? MemberBatchHash::memory_bytes(count) + member_digest_words * sizeof(uint64_t) : 0); };
                while (lanes > 1 && add(multiply(maximum_work, lanes), overhead()) > config.max_task_bytes) --lanes;
                while (max_window > 1 && add(multiply(maximum_work, lanes), overhead()) > config.max_task_bytes) max_window /= 2;
                if (!manifest && lanes > 1)
                {
                    // Amortize codec queue and output handoffs using spare task RAM.
                    // Each lane retains its tables and one coalesced output block.
                    auto const tables = ChunkCodec::estimate_base();
                    auto const fixed = add(ParallelEncoder::memory_bytes(lanes), multiply(tables, lanes));
                    auto const room = config.max_task_bytes - std::min(config.max_task_bytes, fixed);
                    auto const per_lane = room / lanes / add(row_bytes, maximum_work - tables);
                    max_window = std::max(max_window, size_t(std::min<uint64_t>(contribution_window_chunks, per_lane * lanes)));
                }
                codec_lanes = lanes;
                if (!manifest && lanes == 1)
                {
                    reserve_codec(maximum_work);
                    ChunkCodec codec(k, maximum_work, scheduler);
                    std::vector<FragmentRegion> row(count);
                    for (size_t c = 0; c < chunks; ++c)
                    {
                        cancel.check();
                        std::span<uint8_t const> bytes;
                        {
                            CpuWork cpu(offered_cpu, scheduler.get(), cancel);
                            auto const begin = profile ? Clock::now() : Clock::time_point{};
                            codec.prepare(ChunkCodec::estimate_work(k, 0, regions(c, row.data())));
                            bytes = codec.encode(c, {}, 0, row);
                            if (profile) encoding += Clock::now() - begin;
                        }
                        uint64_t const size = bytes.size();
                        cancel.check(); contribution_sink(first_chunk + c, {&size, 1}, bytes, uint16_t(count));
                    }
                }
                else
                {
                    if (add(multiply(maximum_work, lanes), overhead()) > config.max_task_bytes)
                        throw pool::UnsupportedResources("fresh group codec exceeds configured task scratch limit");
                    uint64_t const scratch = config.max_task_bytes - overhead();
                    reserve_codec(config.max_task_bytes);
                    if (manifest)
                    {
                        // Accepting the manifest starts a fresh checkpoint on
                        // the destination. Resolve an uncertain index width
                        // here while the controller can still choose a batch.
                        if (!ChunkIndexSize(uint16_t(count)).covers(1, largest))
                        {
                            CpuWork cpu(offered_cpu, scheduler.get(), cancel);
                            ChunkCodec codec(k, maximum_work, scheduler);
                            std::vector<FragmentRegion> row(count);
                            payload = largest = 0;
                            try
                            {
                                for (size_t c = 0; c < chunks; ++c)
                                {
                                    cancel.check();
                                    codec.prepare(ChunkCodec::estimate_work(k, 0, regions(c, row.data())));
                                    uint64_t const bytes = codec.encoded_size(c, {}, 0, row);
                                    payload = add(payload, bytes); largest = std::max(largest, bytes);
                                }
                            }
                            catch (UnencodableChunkSize const&)
                            { throw pool::UnsupportedResources("the fresh group index cannot fit this batch"); }
                        }
                        std::array<uint8_t, 32> digest;
                        { CpuWork cpu(offered_cpu, scheduler.get(), cancel);
                          digest = members_digest(k, source, hash.get(), [&] { cancel.check(); }); }
                        manifest(payload, largest, digest);
                    }
                    ParallelEncoder encoder(k, lanes, scratch, scheduler);
                    size_t const per_lane = size_t(std::min<uint64_t>(max_window,
                        (scratch / lanes - ChunkCodec::estimate_base()) / std::max<uint64_t>(1, maximum_work - ChunkCodec::estimate_base())));
                    size_t const window = std::min<size_t>(max_window, lanes * per_lane);
                    std::vector<FragmentRegion> rows(count * window);
                    std::vector<ChunkInput> tasks(window);
                    std::vector<uint64_t> sizes(window);
                    for (size_t first = 0; first < chunks;)
                    {
                        cancel.check();
                        size_t n;
                        std::span<EncodedBlock const> blocks;
                        {
                            CpuAdmission::Lease offered(offered_cpu, lanes, cancel, true);
                            n = std::min({chunks - first, window, per_lane * offered.permits()});
                            auto const begin = profile ? Clock::now() : Clock::time_point{};
                            for (size_t i = 0; i < n; ++i)
                            {
                                auto* row = rows.data() + i * count;
                                regions(first + i, row);
                                tasks[i] = {first + i, {}, 0, MemberRegions(row, count)};
                            }
                            blocks = encoder.encode(std::span(tasks).first(n), std::span(sizes).first(n), false, {}, offered.permits());
                            if (profile) encoding += Clock::now() - begin;
                        }
                        for (auto const& block : blocks)
                        {
                            cancel.check();
                            contribution_sink(first_chunk + first + block.begin, std::span(sizes).subspan(block.begin, block.end - block.begin),
                                block.bytes, uint16_t(count));
                        }
                        first += n;
                    }
                }
            };
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            std::optional<GpuProducer::BorrowedFragments> borrowed;
            std::vector<std::unique_ptr<worker_gpu::Mapping>> mappings;
            if (use_gpu && admitted_context) {
                if (refresh_recovery_cooling(admitted_context)) throw GenerationCapacityChanged(gpu_pause_reason());
                auto const at = admitted_context->profiles.find({k, strength});
                if (at == admitted_context->profiles.end()) throw GenerationCapacityChanged("GPU generation profile changed");
                auto const host = child_host_bytes(at->second,k,strength);
                uint64_t const bytes = grant ? std::min(grant->gpu_bytes, admitted_context->gpu_bytes) : admitted_context->gpu_bytes;
                for (size_t i=0; i<ids.size(); ++i) {
                    std::unique_ptr<worker_gpu::Mapping> map;
                    { CpuWork cpu(offered_cpu,scheduler.get(),cancel,threads,true);
                      map = mapped_gpu_member(k,strength,ids[i],cpu.threads(),at->second.tier,host,bytes,cancel); }
                    auto raw = map->output().first(size_t(map->request().count));
                    isolated_resident = add(isolated_resident, worker_gpu::mapping_size(bound));
                    members.push_back(raw);
                    if (independent) {
                        encode_contributions(i,1,threads); members.clear(); isolated_resident = 0;
                    } else mappings.emplace_back(std::move(map));
                }
            }
            else if (use_gpu)
            {
                if (!gpu_retained.budget)
                    gpu_retained = budget->acquire(GpuProducer::runtime_host_allowance_bytes(), false, cancel, true);
                auto const live = refresh_native_gpu(false);
                auto const allowed = grant ? std::min(live, grant->gpu_bytes) : live;
                auto const* selected = native_tier({k, strength}, allowed);
                if (!selected)
                {
                    if (auto reason = gpu_pause_reason(); !reason.empty()) throw GenerationCapacityChanged(reason);
                    throw GenerationCapacityChanged("GPU tier no longer fits available device memory");
                }
                if (!gpu || gpu_k != k || gpu_strength != strength || gpu_threads != threads ||
                    !gpu->apply_device_budget(allowed, *selected))
                {
                    // Keep the old persistent reservation charged while
                    // rebuilding. Its bytes fund the new producer inside the
                    // original grant; advertising them as free mid-task would
                    // overstate what concurrent CPU/codec leases can use.
                    gpu.reset();
                    if (unconfirmed_gpu_frees.host || unconfirmed_gpu_frees.device)
                        throw worker_gpu::DeviceLost("GPU driver could not confirm allocation cleanup");
                    auto const room = std::min(allowed, native_headroom(0));
                    selected = native_tier({k, strength}, room);
                    if (!selected) throw GenerationCapacityChanged("GPU tier no longer fits available device memory");
                    auto const need = add(native_gpu_peak(*selected, k, retained_members), config.max_task_bytes);
                    if (grant && need > add(grant->host_bytes, prior_retained))
                        throw GenerationCapacityChanged("GPU tier exceeds leased host memory");
                    CpuWork compute(offered_cpu, scheduler.get(), cancel, threads, true);
                    threads = compute.threads();
                    if (independent && threads < 2)
                        throw GenerationCapacityChanged("GPU generation no longer has a separate codec thread");
                    GpuProducerOptions options; options.device_id = config.device; options.tier = selected->tier;
                    options.max_vram_bytes = room;
                    options.replay = selected->replay;
                    options.host_workspace_budget = selected->replay ? selected->tiled_host_bytes : selected->borrowed_host_bytes;
                    if (selected->replay) options.replay_output_bytes = 0;
                    // Only the pooled tier overlaps a separate output consumer.
                    options.host_threads = selected->tier == "pool" ? std::max(1u, threads - 1) : threads;
                    options.member_overlap = threads > 1;
                    options.compact_transfer = options.preserve_match_scratch = true;
                    try { gpu = std::make_unique<GpuProducer>(k, strength, options); }
                    catch (std::exception const& error) {
                        if (auto cause = gpu_failure(std::current_exception(), gpu_identity.backend); !cause.empty()) throw worker_gpu::DeviceLost(cause);
                        throw pool::UnsupportedResources(error.what());
                    }
                    gpu_k = k; gpu_strength = strength; gpu_threads = threads;
                }
                // Verify the actual layout before accepting even the first tile.
                auto actual = *selected;
                actual.borrowed_host_bytes = gpu->host_borrowed_generation_peak_bytes();
                actual.tiled_host_bytes = gpu->host_tiled_generation_peak_bytes();
                auto const peak = add(native_gpu_peak(actual, k, retained_members), config.max_task_bytes);
                auto const generation = peak - config.max_task_bytes - indexes;
                if (grant && peak > add(grant->host_bytes, prior_retained))
                    throw pool::UnsupportedResources("GPU generation model exceeds leased host memory");
                memory.resize(peak > gpu_retained.bytes ? peak - gpu_retained.bytes : indexes);
                task_retained = gpu_retained.bytes;
                if (independent)
                {
                    if (threads < 2) throw pool::UnsupportedResources("independent contributions require a codec thread");
                    if (gpu->tier() != "pool") throw GenerationCapacityChanged("the current GPU tier cannot overlap independent members");
                    generated_retained = gpu->host_borrowed_generation_peak_bytes();
                    try
                    {
                        for (size_t i = 0; i < ids.size(); ++i)
                        {
                            cancel.check();
                            auto encode = [&, i](std::span<uint64_t const> raw)
                            {
                                require(raw.size() <= bound, "worker GPU output exceeds admitted fragment bound");
                                members.assign(1, raw);
                                encode_contributions(i, 1, threads - 1);
                            };
                            std::optional<CpuWork> compute(std::in_place, offered_cpu, scheduler.get(), cancel);
                            auto const begin = profile ? Clock::now() : Clock::time_point{};
                            gpu->generate_borrowed_into(ids[i], encode, [&] { compute.reset(); });
                            if (profile) independent_generation += Clock::now() - begin;
                        }
                        gpu->wait_for_output();
                    }
                    catch (...) { try { gpu->wait_for_output(); } catch (...) {} throw; }
                }
                else if (selected->replay)
                {
                    if (!packed_sink) compact.reserve(ids.size());
                    if (manifest) hash = std::make_unique<MemberBatchHash>(ids.size());
                    auto generate_replay = [&](auto const& id)
                    {
                        CpuWork compute(offered_cpu, scheduler.get(), cancel);
                        std::optional<CompactMemberBuilder> builder;
                        auto const count = gpu->generate_into(id, [&](auto tile, uint64_t total)
                        {
                            cancel.check();
                            require(total <= bound, "worker GPU output exceeds admitted fragment bound");
                            if (!builder) builder.emplace(k, size_t(total), hash.get());
                            builder->append(tile);
                        }, [&] { cancel.check(); });
                        require(builder && count <= bound, "missing worker GPU replay output");
                        return builder->finish();
                    };
                    for (auto const& id : ids) accept_compact(generate_replay(id));
                    delivered_packed = true;
                }
                else if ((packed_sink || manifest) && gpu->compact_transfer_available() &&
                    add(gpu->host_tiled_generation_peak_bytes(),
                        manifest ? multiply(Member::compact_bytes(k, bound), ids.size()) : 0) <= generation)
                {
                    bool const overlap = threads > 1 && gpu->packed_overlap_available();
                    std::shared_future<uint64_t> output;
                    std::optional<CompactMemberReceiver> receiver;
                    size_t words = 0;
                    if (manifest) { compact.reserve(ids.size()); hash = std::make_unique<MemberBatchHash>(ids.size()); }
                    auto receive = [&](auto const& tile, uint64_t count)
                    {
                        cancel.check();
                        require(count <= bound, "worker GPU output exceeds admitted fragment bound");
                        if (packed_sink) { packed_sink(tile, count); return; }
                        CpuWork cpu(offered_cpu, scheduler.get(), cancel);
                        if (!tile.boundaries.empty())
                        { receiver.emplace(k, size_t(count), true, hash.get()); words = 0; }
                        receiver->append(tile); words += tile.words.size();
                        if (words == (count * (k + PlotGroupFile::PROOFS_PER_CHUNK_BITS) + 63) / 64)
                        { compact.push_back(receiver->finish()); receiver.reset(); }
                    };
                    try
                    {
                        for (auto const& id : ids)
                        {
                            cancel.check();
                            // Leave a permit for an overlapped consumer. A synchronous
                            // drain releases generation permits before framing its tiles.
                            std::optional<CpuWork> compute(std::in_place, offered_cpu, scheduler.get(), cancel,
                                                          overlap ? threads - 1 : threads);
                            if (overlap) output = gpu->generate_packed_into_async(id, receive, [&] { compute.reset(); });
                            else gpu->generate_packed_into(id, [&](auto const& tile, uint64_t count)
                            {
                                compute.reset();
                                receive(tile, count);
                            });
                        }
                        if (output.valid()) output.get();
                    }
                    catch (...) { if (output.valid()) output.wait(); throw; }
                    delivered_packed = true;
                }
                owned.reserve(ids.size());
                if (!independent && !delivered_packed) for (auto const& id : ids)
                {
                    cancel.check();
                    CpuWork compute(offered_cpu, scheduler.get(), cancel, threads);
                    if (members.size() + 1 == ids.size()) { borrowed.emplace(gpu->generate_borrowed(id)); members.push_back(borrowed->fragments()); }
                    else { owned.push_back(gpu->generate(id)); members.push_back(owned.back()); }
                    require(members.back().size() <= bound, "worker GPU output exceeds admitted fragment bound");
                }
                generated_retained = gpu->retained_host_bytes();
            }
            else
#endif
            {
                std::optional<pos2gpu::ScopedThreadAffinity> affinity;
                if (!config.cpu_affinity.empty())
                {
                    affinity.emplace();
                    if (!pos2gpu::pin_thread_to_cpus(config.cpu_affinity))
                    {
                        if (config.require_cpu_affinity) throw WorkerAdmissionRejected("cannot bind the reviewed worker to the selected CPU nodes");
                        std::fprintf(stderr, "Compute CPU worker could not pin to CPUs %s; running unpinned\n",
                            pos2gpu::format_cpu_list(config.cpu_affinity).c_str());
                    }
                }
                if (!packed_sink)
                {
                    compact.reserve(ids.size());
                    if (manifest) hash = std::make_unique<MemberBatchHash>(ids.size());
                }
                auto const check = [&] { cancel.check(); };
                auto const bytes = dynamic_peak - cpu_overhead;
                bool const replay = pos2gpu::cpu::replay::selected(k, strength, bytes);
                auto generate_cpu = [&](auto const& id)
                {
                    CpuWork compute(offered_cpu, scheduler.get(), cancel, threads, true);
                    auto const params = parameters(k, strength, id);
                    try
                    {
                        if (config.fragment_producer)
                        {
                            std::optional<CompactMemberBuilder> builder;
                            uint32_t expected = 0;
                            config.fragment_producer(k, strength, id, cancel, [&](uint32_t total, auto rows)
                            {
                                check();
                                require(total && total <= bound && !rows.empty() && (!builder || total == expected),
                                    "streamed CPU member count changed or exceeded the admitted bound");
                                if (!builder)
                                {
                                    expected = total;
                                    builder.emplace(k, total, hash.get());
                                }
                                builder->append(rows);
                            });
                            check();
                            require(builder.has_value(), "no rows from streaming CPU producer");
                            return builder->finish();
                        }
                        auto buckets = pos2gpu::cpu::generate_streaming(params, compute.threads(), bytes, check,
                            config.fixed_generation_threads);
                        require(buckets.size() <= bound, "worker CPU output exceeds admitted fragment bound");
                        if (auto packed = compact_cpu_windows(buckets, k, hash.get(), check))
                            return std::move(*packed);
                        if (replay) throw pool::UnsupportedResources("CPU replay needs more RAM to pack this member");
                        // Release the fragment table before compacting the raw member.
                        Member raw(buckets.collect(check));
                        raw.compact(k, hash.get());
                        return raw;
                    }
                    catch (std::length_error const& error)
                    {
                        // A skewed replay can exhaust a bounded table. Let
                        // the broker try a larger worker for the same IDs.
                        if (!replay) throw;
                        throw pool::UnsupportedResources(error.what());
                    }
                    catch (std::bad_alloc const&)
                    {
                        if (!replay) throw;
                        throw pool::UnsupportedResources("not enough host RAM for CPU replay");
                    }
                };
                for (auto const& id : ids) accept_compact(generate_cpu(id));
            }
            auto const generated = profile ? Clock::now() : Clock::time_point{};
            if (packed_sink)
            { for (auto raw : members) packed(k, raw, packed_sink, cancel); }
            else if (!independent) encode_contributions(0, ids.size(), threads);
            if (profile)
                std::fprintf(stderr, "[worker-generation] mode=%s members=%zu lanes=%u generation_ms=%.3f encode_ms=%.3f\n",
                    independent ? "independent" : packed_sink ? "packed" : manifest ? "fresh" : "contributions", ids.size(), codec_lanes,
                    std::chrono::duration<double, std::milli>(independent ? independent_generation : generated - start).count(),
                    std::chrono::duration<double, std::milli>(encoding).count());
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            if (use_gpu && !admitted_context)
            {
                auto const retained = gpu->retained_host_bytes();
                if (retained > gpu_retained.bytes) memory.transfer(gpu_retained, retained - gpu_retained.bytes);
                else gpu_retained.resize(retained);
                retained_gpu_host.store(gpu_retained.bytes);
            }
#endif
        };
        if (use_gpu) on_gpu([&]
        {
            struct ActiveGpu { std::atomic<uint64_t>& value; ~ActiveGpu() { value.store(0); } } active{gpu_active};
            gpu_active.store(grant ? grant->gpu_bytes : offered_gpu_bytes());
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
            struct NativeGeneration {
                pos2gpu::AsyncErrorLog& log;
                ~NativeGeneration() { log.generating.store(false); }
            } native{pos2gpu::async_errors()};
            native.log.generating.store(!admitted_context);
            if (gpu_recovery.load() != admitted_context) throw GenerationCapacityChanged("GPU generation profile changed while waiting");
            // A previously admitted request may have been waiting for this
            // thread when another task returned its cached host allocation.
            if (gpu_retained.bytes < prior_retained)
                throw pool::TransientTransport("GPU output reservation changed before generation");
            idle_generation_bytes.store(0);
            // This task can change tiers or switch from a full buffer to a
            // transfer window. Restore credit once its actual output is known.
            resource_sampler.locked_output(0);
#endif
            try
            {
                execute();
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                if (!admitted_context) if (auto cause = pos2gpu::async_device_loss(); !cause.empty())
                    throw worker_gpu::DeviceLost(cause);
                // Every output consumer has finished. If retaining its buffer
                // excludes even one more member, return those pages before the
                // broker takes its next capacity snapshot.
                memory.resize(0);
                update_idle_gpu_output();
                unconfirmed_gpu_frees.clear_unwind();
#endif
            }
            catch (...)
            {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                std::string cause;
                try { throw; } catch (worker_gpu::DeviceLost const& error) { cause = error.what(); }
                catch (...) { if (!admitted_context) cause = gpu_failure(std::current_exception(), gpu_identity.backend); }
                if (!cause.empty()) lost_gpu(cause);
                discard_gpu();
                if (!admitted_context) if (auto state = gpu_recovery.load())
                    throw pool::TransientTransport("GPU recovering: " + state->cause);
                if (!cause.empty()) throw pool::TransientTransport("GPU recovering: " + cause);
                if (!admitted_context) pos2gpu::clear_worker_allocation_error();
#endif
                throw;
            }
        });
        else execute();
    }

    void encode(uint8_t k, std::span<uint8_t const> payload, uint64_t maximum_output,
                std::function<void(size_t, std::span<uint8_t const>)> const& sink, WorkerCancellation cancel,
                Budget::Lease* admitted = nullptr, uint32_t expected_chunks = 0)
    {
        cancel = cancellation(cancel); cancel.check(); (void)parameters(k, 2);
        Budget::Lease memory;
        uint64_t const reserved = add(multiply(payload.size(), 20), ChunkCodec::estimate_work(k, 0, 0));
        if (!admitted) memory = budget->acquire(reserved, true, cancel);
        else require(admitted->bytes >= reserved, "worker codec window was not admitted before receipt");
        pool::Reader input(payload); std::vector<OwnedChunk> chunks;
        { CpuWork compute(offered_cpu, scheduler.get(), cancel);
          chunks = read_chunks(input, config.max_window_chunks, config.max_task_bytes, expected_chunks); }
        uint64_t work = 0;
        auto codec = [&]
        {
            CpuWork compute(offered_cpu, scheduler.get(), cancel);
            for (auto const& chunk : chunks) work = std::max(work, chunk_work(k, chunk));
            require(add(multiply(payload.size(), 4), work) <= reserved, "worker codec model exceeds admitted window");
            return ChunkCodec(k, work, scheduler);
        }();
        uint64_t output = 0;
        for (size_t i = 0; i < chunks.size(); ++i)
        {
            cancel.check(); auto const& chunk = chunks[i];
            std::span<uint8_t const> encoded;
            {
                CpuWork compute(offered_cpu, scheduler.get(), cancel);
                std::vector<std::span<uint64_t const>> members; members.reserve(chunk.members.size());
                for (auto const& values : chunk.members) members.push_back(values);
                std::vector<EncodedChunk> contributions; contributions.reserve(chunk.contributions.size() + 1);
                if (!chunk.old.empty()) contributions.push_back({chunk.old, chunk.old_members});
                else require(!chunk.old_members, "invalid worker old contribution");
                for (auto const& value : chunk.contributions) contributions.push_back({value.bytes, value.members});
                codec.prepare(chunk_work(k, chunk));
                encoded = contributions.empty() ? codec.encode(chunk.ordinal, {}, 0, members) : codec.join(chunk.ordinal, contributions, members);
                output = add(output, encoded.size()); require(output <= maximum_output, "worker encoded output exceeds owner bound");
            }
            cancel.check(); sink(i, encoded);
        }
    }

    std::vector<uint8_t> receive_blob(pool::Channel& channel, uint64_t count, uint64_t maximum,
                                     WorkerCancellation const& cancel)
    {
        require(count <= maximum && count <= SIZE_MAX, "worker input exceeds bounded window");
        std::vector<uint8_t> bytes;
        { CpuWork compute(offered_cpu, scheduler.get(), cancel); bytes.reserve(size_t(count)); }
        while (bytes.size() < count)
        {
            cancel.check(); auto frame = channel.receive();
            CpuWork compute(offered_cpu, scheduler.get(), cancel);
            require(frame.type == pool::Message::Data && !frame.payload.empty() &&
                frame.payload.size() <= count - bytes.size(), "invalid worker input window");
            bytes.insert(bytes.end(), frame.payload.begin(), frame.payload.end());
        }
        return bytes;
    }

    void handle_control(pool::Channel& channel, pool::Frame const& frame)
    {
        try
        {
            pool::Reader in(frame.payload); require(in.u32() == pool::protocol_version, "incompatible worker control protocol");
            auto const operation = in.u8(); in.finish(); WorkerStatus value;
            if (!operation || (operation >= status_with_gpu_recovery && operation <= status_with_progress)) value = status();
            else
            {
                bool const same_identity = config.tls.membership_directory.empty() ?
                    channel.peer_identity() == pool::certificate_identity(config.tls.cert_file) :
                    channel.peer_node_id() == pool::certificate_node_id(config.tls.cert_file);
                require(same_identity, "worker control requires this machine's identity");
                value = control(WorkerControl(operation));
            }
            pool::Writer out(channel.max_frame_bytes()); write_worker_status(out, value);
            if (operation >= status_with_gpu_recovery) out.string(value.gpu_recovery);
            if (operation >= status_with_hold) out.u8(uint8_t(value.hold));
            if (operation >= status_with_registration) out.u8(value.registration_conflict);
            if (operation == status_with_progress)
            {
                auto const& p = *value.progress;
                out.u64(p.accepted_members); out.u64(p.accepted_chunks);
                out.u64(p.sent_cpu_members); out.u64(p.sent_gpu_members); out.u64(p.sent_chunks); out.u64(p.sent_bytes);
                out.u64(p.failed_tasks); out.u64(p.incomplete_members); out.u64(p.incomplete_chunks);
            }
            channel.send(pool::Message::Reply, out.data());
        }
        catch (std::exception const& error)
        {
            try { pool::Writer out(channel.max_frame_bytes()); out.u8(uint8_t(error_kind(error))); out.string(error.what());
                channel.send(pool::Message::Error, out.data()); } catch (...) {}
        }
    }
    void handle(PendingWork work)
    {
        auto& [channel, frame, received] = work;
        std::optional<pool::Lease> lease;
        std::optional<pool::BrokerClient> broker;
        uint64_t registered_revision = 0;
        std::atomic<bool> cancelled{false};
        std::exception_ptr renewal_failure;
        bool begun = false, output_started = false, use_gpu = false;
        uint64_t result_bytes = 0;
        bool generation_failpoint_checked = false;
        std::mutex output_mutex;
        bool keepalive_enabled = false;
        std::optional<Acceptance> accepted;
        auto const frame_bytes = channel.max_frame_bytes();
        bool timed = false;
        Clock::duration sending{}, processing{};
        auto send_frame = [&](pool::Message type, std::span<uint8_t const> bytes)
        {
            try { channel.send(type, bytes); }
            catch (pool::TransientTransport const& error) { throw WorkerDataSendFailed(error.what()); }
        };
        auto send = [&](pool::Message type, std::span<uint8_t const> bytes)
        {
            auto const start = timed ? Clock::now() : Clock::time_point{};
            std::lock_guard lock(output_mutex); send_frame(type, bytes);
            result_bytes += bytes.size();
            if (timed) sending += Clock::now() - start;
            if (type == pool::Message::Data && !std::exchange(generation_failpoint_checked, true))
            {
                auto const failpoint = std::getenv("XCHPLOT2_GROW_FAILPOINT");
                if (failpoint && std::string_view(failpoint) == "worker-generation-partial") std::_Exit(86);
#ifndef _WIN32
                if (failpoint && std::string_view(failpoint) == "worker-generation-paused") std::raise(SIGSTOP);
#endif
            }
        };
        try
        {
            require(frame.type == pool::Message::Work, "worker expected leased task");
            pool::Reader in(frame.payload); lease = pool::read_lease(in);
            require(lease->worker_instance == instance && lease->task.compatibility == worker_compatibility(lease->task.kind), "worker lease targets another executor or codec");
            timed = lease->task.kind != pool::Kind::Pack && channel.generation_timing();
            auto const task_timeout = in.u32();
            require(task_timeout, "worker task timeout must be positive");
            auto const duration = std::chrono::milliseconds(std::min(task_timeout, channel.worker_task_timeout_ms()));
            WorkerCancellation cancel{&cancelled, received + duration, &stopping};
            channel.set_deadline(cancel.deadline);
            broker = control_for(*lease, &registered_revision);
            auto active = broker->with_deadline(cancel.deadline);
            begin_assigned(accepted, *broker, *lease, channel.peer_identity(), cancel);
            begun = true;
            {
                std::lock_guard lock(admission_mutex);
                if (lease->task.kind == pool::Kind::Pack) progress.accepted_chunks += lease->task.chunk_count;
                else progress.accepted_members += lease->task.work_units;
            }
            // The Work frame carries all generation inputs. Its owner can be waiting for
            // a reply while this worker queues for a slot or its first CPU permit.
            // Encode enables keepalives after reading its separate upload below.
            keepalive_enabled = lease->task.kind != pool::Kind::Pack;
            Renewal renewal(active, *lease, cancelled, renewal_failure, [&]
            {
                std::lock_guard lock(output_mutex);
                if (keepalive_enabled) send_frame(pool::Message::Reply, {});
            }, config.tls.timeout_ms);
            auto task_slot = budget->acquire(0, true, cancel);
            auto const operation = Operation(in.u8()); uint8_t const k = in.u8(), strength = in.u8();
            require(generation_output(operation) == lease->task.generation_output, "worker generation output differs from lease");
            require(k == lease->task.k && strength == lease->task.strength, "worker parameters differ from lease");
            if (k > config.max_k || (config.fragment_producer && operation == Operation::Encode))
                throw pool::UnsupportedResources("the worker did not offer this operation or plot size");
            if (operation == Operation::Packed || operation == Operation::Contributions || operation == Operation::Fresh)
            {
                require(lease->task.kind != pool::Kind::Pack, "packing lease cannot generate members");
                auto const count = in.u16(); require(count && count <= config.max_batch_members && count == lease->task.work_units,
                    "worker generation batch exceeds offer or differs from lease");
                std::vector<std::array<uint8_t, 32>> ids;
                {
                    CpuWork compute(offered_cpu, scheduler.get(), cancel); ids.resize(count);
                    for (auto& id : ids) { auto const value = in.bytes(32); require(value.size() == id.size(), "invalid worker plot ID"); std::copy(value.begin(), value.end(), id.begin()); }
                    in.finish();
                }
                // The request is fully decoded. Its reserved frame can now hold
                // the previous contribution while the encoder fills the next one.
                std::vector<uint8_t>().swap(frame.payload);
                use_gpu = lease->task.kind == pool::Kind::GenerateGpu || (lease->task.kind == pool::Kind::GenerateAny && offered_gpu_bytes());
                if (use_gpu && !offered_gpu_bytes())
                {
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
                    if (gpu_enabled && (gpu_recovery.load() || gpu_profiles.contains({k, strength})))
                        throw GenerationCapacityChanged("GPU generation is temporarily unavailable");
#endif
                    throw pool::UnsupportedResources("GPU generation is unavailable");
                }
                auto packed_sink = [&](PackedFragmentTile const& tile, uint64_t total)
                {
                    output_started = true;
                    if (!tile.boundaries.empty())
                    {
                        pool::Writer prelude(frame_bytes);
                        { CpuWork compute(offered_cpu, scheduler.get(), cancel); prelude.u8(uint8_t(DataKind::Prelude)); prelude.u64(total);
                          prelude.u64(tile.validation.checked_count); prelude.u32(tile.validation.flags); prelude.u64(tile.boundaries.size()); }
                        cancel.check(); send(pool::Message::Data, prelude.data());
                        auto boundaries = tile.boundaries;
                        while (!boundaries.empty())
                        {
                            pool::Writer out(frame_bytes);
                            auto const part = boundaries.first(std::min<size_t>(boundaries.size(), packed_boundary_entries(frame_bytes)));
                            { CpuWork compute(offered_cpu, scheduler.get(), cancel); out.u8(uint8_t(DataKind::Boundaries));
                              out.u32(uint32_t(part.size())); for (auto value : part) out.u32(value); }
                            cancel.check(); send(pool::Message::Data, out.data()); boundaries = boundaries.subspan(part.size());
                        }
                    }
                    auto words = tile.words;
                    while (!words.empty())
                    {
                        pool::Writer out(frame_bytes);
                        auto const part = words.first(std::min<size_t>(words.size(), (frame_bytes - 16) / 8));
                        { CpuWork compute(offered_cpu, scheduler.get(), cancel); out.u8(uint8_t(DataKind::Words));
                          out.u32(uint32_t(part.size())); out.words(part); }
                        cancel.check(); send(pool::Message::Data, out.data()); words = words.subspan(part.size());
                    }
                };
                pool::Writer output(frame_bytes), outgoing(frame_bytes);
                output.u8(uint8_t(DataKind::Contributions));
                bool first_flush = true;
                auto send_contributions = [&](pool::Writer const& frame)
                {
                    send(pool::Message::Data, frame.data());
                    if (std::exchange(first_flush, false))
                    {
                        auto const failpoint = std::getenv("XCHPLOT2_GROW_FAILPOINT");
                        if (failpoint && std::string_view(failpoint) == "worker-contribution-partial") std::_Exit(86);
#ifndef _WIN32
                        if (failpoint && std::string_view(failpoint) == "worker-contribution-paused") std::raise(SIGSTOP);
#endif
                    }
                };
                std::optional<OrderedWriter> sender;
                std::future<void> sent;
                auto flush = [&]
                {
                    if (output.data().size() <= 1) return;
                    cancel.check(); output_started = true;
                    if (operation == Operation::Contributions && lease->task.resources.cpu_threads > 1)
                    {
                        if (!sender) sender.emplace([] {});
                        if (sent.valid()) sent.get();
                        std::swap(output, outgoing);
                        sent = sender->submit([&] { send_contributions(outgoing); });
                    }
                    else send_contributions(output);
                    output.clear(); output.u8(uint8_t(DataKind::Contributions));
                };
                auto contribution_sink = [&](uint64_t first, std::span<uint64_t const> sizes,
                    std::span<uint8_t const> bytes, uint16_t members)
                {
                    // Charge serialization once per borrowed block or frame.
                    // Release the CPU to other tasks while the socket drains.
                    std::optional<CpuWork> compute;
                    for (auto size : sizes)
                    {
                        require(size + 32 <= frame_bytes, "worker contribution exceeds transport frame");
                        if (output.data().size() + size + 14 > frame_bytes)
                        { compute.reset(); flush(); }
                        if (!compute) compute.emplace(offered_cpu, scheduler.get(), cancel);
                        output.u64(first++); output.u16(members); output.bytes(bytes.first(size_t(size)));
                        bytes = bytes.subspan(size_t(size));
                    }
                };
                auto manifest = [&](uint64_t payload, uint64_t largest, std::array<uint8_t, 32> const& digest)
                {
                    pool::Writer out(frame_bytes);
                    out.u8(uint8_t(DataKind::FreshManifest)); out.u64(payload); out.u64(largest); out.bytes(digest);
                    cancel.check(); output_started = true; send(pool::Message::Data, out.data());
                };
                auto const start = Clock::now();
                generation(k, strength, ids, operation == Operation::Packed ? WorkerPackedSink(packed_sink) : WorkerPackedSink{},
                    operation != Operation::Packed ? ContributionBlockSink(contribution_sink) : ContributionBlockSink{},
                    cancel, use_gpu, false, &lease->task.resources, {}, operation == Operation::Fresh ? WorkerFreshManifest(manifest) : WorkerFreshManifest{},
                    lease->task.independent_members);
                flush();
                if (sent.valid()) sent.get();
                processing = Clock::now() - start - sending;
            }
            else if (operation == Operation::Encode)
            {
                require(lease->task.kind == pool::Kind::Pack, "generation lease cannot pack chunks");
                uint64_t const bytes = in.u64(), maximum = in.u64(); in.finish();
                require(bytes == lease->task.work_units && maximum == lease->task.max_output_bytes,
                    "worker packing window differs from lease");
                if (!lease->task.chunk_count || lease->task.chunk_count > config.max_window_chunks ||
                    bytes > config.max_task_bytes || maximum > config.max_task_bytes)
                    throw pool::UnsupportedResources("worker packing window exceeds configured limit");
                if (add(multiply(bytes, 20), ChunkCodec::estimate_work(k, 0, 0)) > lease->task.resources.host_bytes)
                    throw pool::UnsupportedResources("packing window exceeds leased host memory");
                // The incoming window has its own charged lifetime before the
                // codec's decoded representations and reusable scratch exist.
                auto input_memory = budget->acquire(add(multiply(bytes, 20), ChunkCodec::estimate_work(k, 0, 0)), false, cancel);
                auto payload = receive_blob(channel, bytes, config.max_task_bytes, cancel);
                { std::lock_guard lock(output_mutex); keepalive_enabled = true; }
                encode(k, payload, maximum, [&](size_t index, std::span<uint8_t const> encoded)
                {
                    pool::Writer header(frame_bytes);
                    { CpuWork compute(offered_cpu, scheduler.get(), cancel); header.u32(uint32_t(index)); header.u64(encoded.size()); }
                    output_started = true;
                    cancel.check(); send(pool::Message::Result, header.data());
                    uint64_t offset = 0;
                    while (!encoded.empty())
                    {
                        pool::Writer out(frame_bytes);
                        auto const part = encoded.first(std::min<size_t>(encoded.size(), frame_bytes - 32));
                        { CpuWork compute(offered_cpu, scheduler.get(), cancel); out.u8(uint8_t(DataKind::Encoded));
                          out.u32(uint32_t(index)); out.u64(offset); out.bytes(part); }
                        cancel.check(); send(pool::Message::Data, out.data());
                        offset += part.size(); encoded = encoded.subspan(part.size());
                    }
                }, cancel, &input_memory, lease->task.chunk_count);
            }
            else throw std::runtime_error("unknown worker operation");
            cancel.check();
            pool::Writer end(frame_bytes);
            if (timed)
            {
                end.u64(std::chrono::duration_cast<std::chrono::nanoseconds>(processing).count());
                end.u64(std::chrono::duration_cast<std::chrono::nanoseconds>(sending).count());
                end.u32(generation_slots(lease->task));
            }
            { std::lock_guard lock(output_mutex); keepalive_enabled = false; send_frame(pool::Message::End, end.data()); }
            {
                std::lock_guard lock(admission_mutex);
                progress.sent_bytes += result_bytes + end.data().size();
                if (lease->task.kind == pool::Kind::Pack) progress.sent_chunks += lease->task.chunk_count;
                else if (use_gpu) progress.sent_gpu_members += lease->task.work_units;
                else progress.sent_cpu_members += lease->task.work_units;
            }
        }
        catch (std::exception const&)
        {
            WorkerError kind = WorkerError::Permanent; std::string message; bool repriced = false, withdrawn = false;
            try { std::rethrow_exception(task_failure(std::current_exception(), renewal_failure)); }
            catch (std::exception const& error)
            {
                kind = error_kind(error); message = error.what(); repriced = dynamic_cast<GenerationCapacityChanged const*>(&error);
                withdrawn = dynamic_cast<pool::LeaseWithdrawn const*>(&error);
                // A plotting host can withdraw the lease and close the data
                // socket before the renewal thread observes the cancellation.
                if (begun && dynamic_cast<WorkerDataSendFailed const*>(&error))
                    try { worker_detail::cleanup_control(*broker, config.tls).renew(*lease); }
                    catch (pool::LeaseWithdrawn const& confirmed)
                    { kind = WorkerError::Stale; message = confirmed.what(); withdrawn = true; }
                    catch (...) {} // Keep the original failure without positive confirmation.
            }
            bool const unsupported = !output_started && kind == WorkerError::Unsupported;
            if (begun)
            {
                trace_incomplete_task(*lease, "worker", message.c_str(), withdrawn);
                std::lock_guard lock(admission_mutex);
                if (!withdrawn) ++progress.failed_tasks;
                if (lease->task.kind == pool::Kind::Pack) progress.incomplete_chunks += lease->task.chunk_count;
                else progress.incomplete_members += lease->task.work_units;
            }
            if (kind == WorkerError::Unsupported && !unsupported) kind = WorkerError::Permanent;
            if (unsupported && begun && !repriced) try
            { auto cleanup = worker_detail::cleanup_control(*broker, config.tls);
              cleanup.reject(*lease, pool::FailureCode::UnsupportedResources, capacity_update(registered_revision)); }
            catch (...)
            {
                // Other granted leases may still rely on the old capacity.
                // Release this exact admission before retrying the snapshot.
                try { worker_detail::cleanup_control(*broker, config.tls).reject(*lease, pool::FailureCode::UnsupportedResources); } catch (...) {}
            }
            try
            {
                pool::Writer out(frame_bytes); out.u8(uint8_t(kind)); out.string(message);
                std::lock_guard lock(output_mutex); keepalive_enabled = false; channel.send(pool::Message::Error, out.data());
            }
            catch (...) {}
        }
        if (begun)
        {
            try { worker_detail::cleanup_control(*broker, config.tls).finish(*lease, capacity_update(registered_revision)); }
            catch (...)
            {
                try { worker_detail::cleanup_control(*broker, config.tls).finish(*lease); } catch (...) {}
            }
        }
    }

    pool::WorkerOffer offer() const
    {
        pool::WorkerOffer value; value.instance = instance; value.compatibility = worker_compatibility();
        value.codec_compatibility = worker_compatibility(pool::Kind::Pack); value.producer_build = worker_producer_build();
        value.endpoint = config.advertise.port ? config.advertise : listener->endpoint();
        if (!config.advertise.port)
            if (auto zone = value.endpoint.host.find('%'); zone != value.endpoint.host.npos && pool::numeric_host(value.endpoint.host))
                value.endpoint.host.erase(zone);
        if (!config.server_name.empty()) value.endpoint.server_name = config.server_name;
        bool cpu_available; uint64_t standing;
        { std::lock_guard lock(advertisement_mutex);
          value.capacity = advertised_capacity.capacity; value.capacity_revision = advertised_capacity.revision;
          cpu_available = advertised_cpu_available; standing = advertised_baseline;
          if (advertised_capacity.generation_profiles) value.generation_profiles = *advertised_capacity.generation_profiles;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
          if (!value.capacity.gpu_bytes) value.gpu_recovery = gpu_pause_reason();
#endif
        }
        value.max_k = config.max_k;
        value.capabilities = pool::capability(pool::Kind::GenerateCpu);
        if (!config.fragment_producer) value.capabilities |= pool::capability(pool::Kind::Pack);
        value.generation_threads = std::min(config.generation_threads, std::max(1u, value.capacity.cpu_threads));
        value.codec_limits = {config.max_window_chunks, config.max_task_bytes};
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        value.independent_k_mask = independent_k_mask;
#endif
        if (gpu_enabled) value.capabilities |= pool::capability(pool::Kind::GenerateGpu);
        auto const pressure = resource_sampler.farming_pressure();
        { std::lock_guard lock(admission_mutex); value.admission = effective_admission(pressure, waiting_for_idle(), cpu_available); }
        value.hardware = hardware(value.capacity.host_bytes, standing); return value;
    }
    void start(std::unique_ptr<pool::Listener> prepared)
    {
        require(!started && !stopping.load(), "worker service already started or stopped");
        require(!worker_compatibility().empty(), "worker build has no compute compatibility identity");
        if (!config.identity_reservation) config.identity_reservation = WorkerService::reserve_identity(config.tls.cert_file);
        require(config.identity_reservation->identity == pool::certificate_identity(config.tls.cert_file),
            "compute identity reservation belongs to another certificate");
        listener = prepared ? std::move(prepared) : WorkerService::bind_listener(config);
        try { refresh_brokers(); }
        catch (...) { /* A local executor stays usable while the broker restarts. */ }
        started = true;
        heartbeat_thread = std::thread([this]
        {
            std::unique_lock lock(heartbeat_mutex);
            while (!stopping.load())
            {
                heartbeat_ready.wait_for(lock, std::chrono::milliseconds(100));
                if (stopping.load()) break;
                lock.unlock();
                try { refresh_brokers(); }
                catch (...) { /* Retry the current capacity on the next heartbeat. */ }
                lock.lock();
            }
        });
        accept_threads.reserve(config.capacity.slots);
        for (unsigned i = 0; i < config.capacity.slots; ++i)
            accept_threads.emplace_back([this]
            {
                for (;;)
                {
                    PendingWork work;
                    { std::unique_lock lock(dispatch_mutex);
                      dispatch_ready.wait(lock, [&] { return stopping.load() || !pending_work.empty(); });
                      if (stopping.load()) break;
                      work = std::move(pending_work.front()); pending_work.pop_front(); }
                    handle(std::move(work));
                }
            });
        for (unsigned i = 0; i < 2; ++i) dispatch_threads.emplace_back([this]
        {
            while (!stopping.load()) try
            {
                auto channel = listener->accept(); if (!channel) continue;
                auto frame = channel.receive();
                if (frame.type == pool::Message::Control) { handle_control(channel, frame); continue; }
                require(frame.type == pool::Message::Work, "worker expected leased task or control request");
                bool full = false;
                {
                    std::lock_guard lock(dispatch_mutex);
                    full = pending_work.size() >= config.capacity.slots;
                    if (!full) pending_work.push_back({std::move(channel), std::move(frame), Clock::now()});
                }
                if (full)
                {
                    // Work can be followed immediately by codec data. Record a
                    // verified refusal before closing a potentially unread upload.
                    try { pool::Reader input(frame.payload); report_refusal(pool::read_lease(input), channel.peer_identity(), Clock::time_point::max()); }
                    catch (...) { /* Malformed or stale requests cannot release a grant. */ }
                    pool::Writer out(channel.max_frame_bytes()); out.u8(uint8_t(WorkerError::Transport)); out.string("worker admission queue is full");
                    channel.send(pool::Message::Error, out.data()); continue;
                }
                dispatch_ready.notify_one();
            }
            catch (...) { if (stopping.load()) break; }
        });
    }

    void drain_and_stop()
    {
        {
            std::unique_lock serialize(control_mutex);
            std::unique_lock lock(admission_mutex);
            departing = true;
            admission = accepted_tasks ? pool::WorkerAdmission::Draining : pool::WorkerAdmission::Drained;
            serialize.unlock();
            heartbeat_ready.notify_all();
            admission_drained.wait(lock, [&] { return !accepted_tasks; });
        }
        stop();
    }

    void stop()
    {
        stopping.store(true); heartbeat_ready.notify_all(); jobs_ready.notify_all(); dispatch_ready.notify_all();
        for (auto& thread : dispatch_threads) if (thread.joinable()) thread.join();
        dispatch_threads.clear();
        { std::lock_guard lock(dispatch_mutex); pending_work.clear(); }
        for (auto& thread : accept_threads) if (thread.joinable()) thread.join();
        accept_threads.clear();
        if (heartbeat_thread.joinable()) heartbeat_thread.join();
        if (gpu_thread.joinable()) gpu_thread.join();
        if (started)
        {
            for (auto const& broker : brokers) try
            { worker_detail::cleanup_control(broker->client, config.tls).unregister_worker(instance); }
            catch (...) {}
            started = false;
        }
        listener.reset(); config.identity_reservation.reset();
    }
};

WorkerService::WorkerService(WorkerConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
WorkerService::~WorkerService() = default;
std::unique_ptr<pool::Listener> WorkerService::bind_listener(WorkerConfig const& config)
{
    auto tls = config.tls; tls.worker_task_timeout_ms = config.task_timeout_ms;
    return std::make_unique<pool::Listener>(config.listen, tls, config.capacity.slots);
}
void WorkerService::start(std::unique_ptr<pool::Listener> listener) { impl_->start(std::move(listener)); }
void WorkerService::stop() { impl_->stop(); }
void WorkerService::drain_and_stop() { impl_->drain_and_stop(); }
pool::Endpoint WorkerService::endpoint() const { return impl_->listener ? impl_->listener->endpoint() : impl_->config.listen; }
pool::Endpoint WorkerService::local_endpoint() const { return impl_->listener->local_endpoint(); }
std::vector<pool::Endpoint> WorkerService::bound_endpoints() const
{ return impl_->listener ? impl_->listener->bound_endpoints() : std::vector<pool::Endpoint>{}; }
bool WorkerService::owns(pool::Lease const& lease) const
{ return lease.worker_instance == impl_->instance && lease.task.compatibility == worker_compatibility(lease.task.kind); }
WorkerStatus WorkerService::status() const { return impl_->status(); }
WorkerProgress WorkerService::progress() const
{ std::lock_guard lock(impl_->admission_mutex); return impl_->progress; }
WorkerStatus WorkerService::control(WorkerControl operation) { return impl_->control(operation); }
char const* worker_hold_name(WorkerHold hold)
{
    switch (hold)
    {
    case WorkerHold::Operator: return "operator-control";
    case WorkerHold::Farming: return "farming-pressure";
    case WorkerHold::Idle: return "waiting-for-idle";
    case WorkerHold::Resources: return "resource-availability";
    case WorkerHold::Leaving: return "worker-leaving";
    default: return "unknown";
    }
}
WorkerStatus WorkerService::remote_status(pool::Endpoint const& endpoint, pool::TlsOptions const& tls,
    std::string const& expected_peer, bool observe_progress)
{
    auto request_status = [&](uint8_t operation, std::string const& peer) -> std::optional<WorkerStatus>
    {
        auto channel = pool::Channel::connect(endpoint, tls, peer);
        pool::Writer request(tls.max_frame_bytes); request.u32(pool::protocol_version); request.u8(operation);
        channel.send(pool::Message::Control, request.data()); auto reply = channel.receive();
        if (reply.type == pool::Message::Error)
        {
            if (operation) return {}; // The worker may predate this observation.
            throw_worker_error(reply.payload);
        }
        require(reply.type == pool::Message::Reply, "invalid worker status response");
        pool::Reader data(reply.payload); auto value = read_worker_status(data, operation);
        require(value.identity == channel.peer_identity() && value.node_id == channel.peer_node_id(),
            "worker status identity differs from authenticated peer");
        return value;
    };
    // Current workers can supply the complete dashboard in a single snapshot.
    if (observe_progress)
        if (auto observed = request_status(status_with_progress, expected_peer)) return *observed;
    auto value = *request_status(0, expected_peer);
    // Older workers can still report effective admission and optional details.
    auto detail_status = [&](uint8_t operation)
    {
        auto updated = request_status(operation, value.identity);
        if (updated) require(value.instance == updated->instance && value.node_id == updated->node_id, "worker changed during status observation");
        return updated;
    };
    if (value.healthy_brokers < value.known_brokers)
        if (auto updated = detail_status(status_with_registration)) return *updated;
    if (value.admission != pool::WorkerAdmission::Accepting)
        if (auto updated = detail_status(status_with_hold)) return *updated;
    if (value.hardware.partition.gpu_bytes && !value.capacity.gpu_bytes)
        if (auto updated = detail_status(status_with_gpu_recovery)) return *updated;
    return value;
}
WorkerStatus WorkerService::remote_control(pool::Endpoint const& endpoint, pool::TlsOptions const& tls, WorkerControl operation,
                                          std::string const& expected_peer)
{
    require(operation >= WorkerControl::Pause && operation <= WorkerControl::Resume, "invalid worker control operation");
    auto channel = pool::Channel::connect(endpoint, tls, expected_peer); pool::Writer request(tls.max_frame_bytes);
    request.u32(pool::protocol_version); request.u8(uint8_t(operation)); channel.send(pool::Message::Control, request.data());
    auto frame = channel.receive(); if (frame.type == pool::Message::Error) throw_worker_error(frame.payload);
    require(frame.type == pool::Message::Reply, "invalid worker control response"); pool::Reader in(frame.payload); auto value = read_worker_status(in);
    require(value.identity == channel.peer_identity() && value.node_id == channel.peer_node_id(), "worker status identity differs from authenticated peer");
    return value;
}
unsigned WorkerService::generate_assigned(pool::Lease const& lease,
    std::span<std::array<uint8_t, 32> const> ids, WorkerPackedSink const& packed,
    WorkerContributionSink const& contributions, WorkerContributionWindowSink const& window,
    WorkerFreshManifest const& manifest, WorkerCancellation cancel)
{
    auto const operation = packed ? Operation::Packed : manifest ? Operation::Fresh : Operation::Contributions;
    require(owns(lease) && lease.task.kind != pool::Kind::Pack && lease.task.work_units == ids.size() &&
        lease.task.generation_output == generation_output(operation),
        "local generation lease targets another task or executor");
    cancel = impl_->cancellation(cancel);
    uint64_t registered_revision = 0;
    auto control = impl_->control_for(lease, &registered_revision);
    auto active = control.with_deadline(cancel.deadline);
    std::optional<Impl::Acceptance> accepted;
    impl_->begin_assigned(accepted, control, lease, pool::certificate_identity(impl_->config.tls.cert_file), cancel);
    std::exception_ptr renewal_failure;
    try
    {
        std::atomic<bool> cancelled{false};
        WorkerCancellation running{&cancelled, cancel.deadline, &impl_->stopping, cancel.stop};
        Renewal renewal(active, lease, cancelled, renewal_failure, [cancel] { cancel.check(); }, impl_->config.tls.timeout_ms);
        auto checked_packed = [&](PackedFragmentTile const& tile, uint64_t total)
        { cancel.check(); running.check(); packed(tile, total); };
        auto checked_contribution = [&](uint64_t ordinal, std::span<uint8_t const> bytes, uint16_t members)
        { cancel.check(); contributions(ordinal, bytes, members); };
        auto deliver = contributions ? individual_contributions(checked_contribution, running) : ContributionBlockSink{};
        // The owner budgets the same borrowed chunk descriptors as for TLS.
        std::vector<std::span<uint8_t const>> chunks;
        if (manifest && window)
        {
            chunks.resize(fresh_group_window_chunks);
            deliver = [&](uint64_t first, std::span<uint64_t const> sizes, std::span<uint8_t const> bytes, uint16_t members)
            {
                cancel.check();
                require(!sizes.empty() && sizes.size() <= chunks.size(), "fresh group receive window exceeds admission");
                {
                    CpuWork cpu(impl_->offered_cpu, impl_->scheduler.get(), running);
                    for (size_t i = 0; i < sizes.size(); ++i)
                    {
                        auto const size = sizes[i];
                        require(size && size <= bytes.size(), "invalid local contribution block size");
                        chunks[i] = bytes.first(size_t(size)); bytes = bytes.subspan(size_t(size));
                    }
                    require(bytes.empty(), "invalid local contribution block size");
                }
                cancel.check(); running.check();
                window(first, std::span(chunks).first(sizes.size()), members);
            };
        }
        auto checked_manifest = [&](uint64_t payload, uint64_t largest, std::array<uint8_t, 32> const& digest)
        {
            cancel.check(); running.check(); manifest(payload, largest, digest);
            cancel.check(); running.check();
        };
        impl_->generation(lease.task.k, lease.task.strength, ids,
            packed ? WorkerPackedSink(checked_packed) : WorkerPackedSink{}, deliver,
            running, lease.task.kind == pool::Kind::GenerateGpu, true, &lease.task.resources, {},
            manifest ? WorkerFreshManifest(checked_manifest) : WorkerFreshManifest{}, lease.task.independent_members);
        cancel.check(); running.check();
    }
    catch (std::exception const& error)
    {
        auto failure = std::current_exception();
        try
        {
            auto update = impl_->capacity_update(registered_revision);
            auto cleanup = worker_detail::cleanup_control(control, impl_->config.tls);
            if (dynamic_cast<pool::UnsupportedResources const*>(&error) && !dynamic_cast<GenerationCapacityChanged const*>(&error))
                cleanup.reject(lease, pool::FailureCode::UnsupportedResources, update);
            else cleanup.finish(lease, update);
        }
        catch (...)
        {
            try
            {
                auto cleanup = worker_detail::cleanup_control(control, impl_->config.tls);
                if (dynamic_cast<pool::UnsupportedResources const*>(&error) && !dynamic_cast<GenerationCapacityChanged const*>(&error)) cleanup.reject(lease, pool::FailureCode::UnsupportedResources);
                else cleanup.finish(lease);
            }
            catch (...) {}
        }
        std::rethrow_exception(task_failure(failure, renewal_failure));
    }
    try { worker_detail::cleanup_control(control, impl_->config.tls).finish(lease, impl_->capacity_update(registered_revision)); }
    catch (...)
    {
        try { worker_detail::cleanup_control(control, impl_->config.tls).finish(lease); } catch (...) {}
    }
    return impl_->generation_slots(lease.task);
}
void WorkerService::encode_assigned(pool::Lease const& lease, std::span<uint8_t const> payload,
    uint64_t maximum, std::function<void(size_t, std::span<uint8_t const>)> const& sink, WorkerCancellation cancel)
{
    if (impl_->config.fragment_producer || lease.task.k > impl_->config.max_k)
        throw pool::UnsupportedResources("the worker did not offer packing for this plot size");
    require(owns(lease) && lease.task.kind == pool::Kind::Pack &&
        lease.task.chunk_count && lease.task.chunk_count <= impl_->config.max_window_chunks &&
        payload.size() == lease.task.work_units && maximum == lease.task.max_output_bytes &&
        payload.size() <= impl_->config.max_task_bytes && maximum <= impl_->config.max_task_bytes &&
        add(multiply(payload.size(), 20), ChunkCodec::estimate_work(lease.task.k, 0, 0)) <= lease.task.resources.host_bytes,
        "local packing lease targets another task or exceeds its resources");
    cancel = impl_->cancellation(cancel); auto control = impl_->control_for(lease);
    auto active = control.with_deadline(cancel.deadline);
    std::optional<Impl::Acceptance> accepted;
    impl_->begin_assigned(accepted, control, lease, pool::certificate_identity(impl_->config.tls.cert_file), cancel);
    std::exception_ptr renewal_failure;
    try
    {
        std::atomic<bool> cancelled{false};
        WorkerCancellation running{&cancelled, cancel.deadline, &impl_->stopping, cancel.stop};
        Renewal renewal(active, lease, cancelled, renewal_failure, [cancel] { cancel.check(); }, impl_->config.tls.timeout_ms);
        impl_->encode(lease.task.k, payload, maximum, [&](size_t index, std::span<uint8_t const> bytes)
        { cancel.check(); running.check(); sink(index, bytes); }, running, nullptr, lease.task.chunk_count);
        cancel.check(); running.check();
    }
    catch (...)
    { auto failure = std::current_exception(); try { worker_detail::cleanup_control(control, impl_->config.tls).finish(lease); } catch (...) {}
      std::rethrow_exception(task_failure(failure, renewal_failure)); }
    try { worker_detail::cleanup_control(control, impl_->config.tls).finish(lease); } catch (...) {}
}
void WorkerService::generate_local(uint8_t k, uint8_t strength, std::array<uint8_t, 32> const& id,
    WorkerPackedSink const& sink, WorkerCancellation cancel, pool::Kind kind,
    std::function<void(WorkerTaskAdmission const&)> const& admit)
{
    generate_packed_local(k, strength, {&id, 1}, sink, cancel, kind, admit);
}
WorkerLocalOffer WorkerService::local_generation_offer(uint8_t k, uint8_t strength, unsigned members) const
{
    WorkerLocalOffer result;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    impl_->request_gpu_sample();
#endif
    std::lock_guard lock(impl_->advertisement_mutex);
    auto const sampled = impl_->current_capacity();
    result.capacity = sampled.capacity; result.standing_host_bytes = sampled.standing;
    if (!members || members > impl_->config.max_batch_members || k > impl_->config.max_k ||
        !pos2gpu::supported_plot_parameters(k, strength)) return result;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    result.gpu_recovery = impl_->gpu_pause_reason();
    if (!result.gpu_recovery.empty()) return result;
    if (impl_->gpu_enabled && (!result.capacity.gpu_bytes || !impl_->gpu_profile(k, strength)))
    {
        result.demand.host_bytes = impl_->minimum_gpu_host_bytes(k,strength,members,result.standing_host_bytes - impl_->service_baseline);
        result.gpu_headroom_limited = result.demand.host_bytes != 0;
        return result;
    }
#endif
    const unsigned threads = sampled.cpu_available ? std::min(impl_->config.generation_threads, result.capacity.cpu_threads) : 1;
    auto const gpu_bytes = impl_->offered_gpu_bytes();
    if (gpu_bytes)
        result.demand = {threads, 1, impl_->generation_host_bytes(k, strength, members, true,
            result.standing_host_bytes - impl_->service_baseline, threads), gpu_bytes};
    else
    {
        result.cpu_task_overhead = cpu_task_overhead(k, strength, members, impl_->config.max_task_bytes);
        result.demand = cpu_task_grant(k, strength, threads, result.capacity.host_bytes, result.cpu_task_overhead);
    }
    // Retain the minimum RAM cost and any committed CPUs without offering a new slot.
    if (!sampled.cpu_available) { result.demand.cpu_threads = result.demand.slots = 0; return result; }
    auto const bound = fragment_count_bound(k, strength);
    result.member_host_bytes = gpu_bytes ? add(multiply(bound, sizeof(uint64_t)), boundary_bytes(k)) :
        Member::compact_bytes(k, bound);
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    if (impl_->gpu_recovery.load()) result.member_host_bytes = add(result.member_host_bytes, worker_gpu::header_bytes);
    else if (gpu_bytes)
        if (auto const selected = impl_->gpu_profile(k, strength); selected && selected->replay)
            result.member_host_bytes = native_gpu_member_bytes(k, true);
#endif
    result.max_batch_members = impl_->config.max_batch_members;
    return result;
}
void WorkerService::generate_packed_local(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
    WorkerPackedSink const& sink, WorkerCancellation cancel, pool::Kind kind,
    std::function<void(WorkerTaskAdmission const&)> const& admit, pool::Resources const* grant)
{
    bool const use_gpu = kind == pool::Kind::GenerateGpu || (kind == pool::Kind::GenerateAny &&
        (grant ? grant->gpu_bytes : impl_->offered_gpu_bytes()));
    if (use_gpu && !impl_->offered_gpu_bytes()) throw pool::UnsupportedResources("local GPU generation is unavailable");
    Impl::Acceptance accepted(*impl_);
    impl_->generation(k, strength, ids, sink, {}, cancel, use_gpu, true, grant, admit);
}
void WorkerService::contributions_local(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
    WorkerContributionSink const& sink, WorkerCancellation cancel, pool::Kind kind,
    std::function<void(WorkerTaskAdmission const&)> const& admit, pool::Resources const* grant)
{
    bool const use_gpu = kind == pool::Kind::GenerateGpu || (kind == pool::Kind::GenerateAny &&
        (grant ? grant->gpu_bytes : impl_->offered_gpu_bytes()));
    if (use_gpu && !impl_->offered_gpu_bytes()) throw pool::UnsupportedResources("local GPU generation is unavailable");
    Impl::Acceptance accepted(*impl_);
    cancel = impl_->cancellation(cancel);
    impl_->generation(k, strength, ids, {}, individual_contributions(sink, cancel), cancel,
        use_gpu, true, grant, admit);
}

struct WorkerFutureRoute::Placement
{
    std::shared_ptr<pool::GenerationRoster const> roster;
    std::string path;
    Clock::time_point ordinary_cutoff = Clock::time_point::max();
    std::atomic<bool> used{false};
};

std::string const& WorkerFutureRoute::data_path() const
{
    require(bool(placement), "missing future worker data path");
    return placement->path;
}

Clock::time_point WorkerFutureRoute::receive_by() const
{
    require(bool(placement), "missing future worker placement");
    return std::min(finish_by, placement->ordinary_cutoff);
}

bool WorkerFutureRoute::matches(pool::Lease const& lease, uint8_t k, uint8_t strength) const
{
    auto const& task = lease.task;
    return route.identity == lease.worker_identity && route.instance == lease.worker_instance && route.endpoint == lease.endpoint &&
        task.kind == pool::Kind::GenerateGpu && task.k == k && task.strength == strength && task.work_units == width &&
        task.generation_output == output && !task.independent_members && task.resources.cpu_threads &&
        task.resources.host_bytes && task.resources.gpu_bytes && task.resources.slots == 1 && (!resources || *resources == task.resources);
}

namespace worker_detail
{
unsigned packed_members(pool::GenerationRoute const& route, pool::Kind kind, unsigned wanted)
{
    auto const& capacity = kind == pool::Kind::GenerateGpu ? route.gpu_packed_batch : route.cpu_packed_batch;
    return std::min(wanted, capacity.value_or(wanted));
}
bool same_generation_topology(pool::GenerationRoster const& offered, pool::GenerationRoster const& previous)
{
    auto same_route = [](pool::GenerationRoute const& a, pool::GenerationRoute const& b)
    {
        return a.identity == b.identity && a.instance == b.instance && a.endpoint == b.endpoint &&
            a.host == b.host && a.gpu_identity == b.gpu_identity && a.cpu_slots == b.cpu_slots && a.gpu_slots == b.gpu_slots;
    };
    return previous.complete == offered.complete && previous.recovering_gpus == offered.recovering_gpus &&
        std::ranges::equal(previous.routes, offered.routes, same_route);
}
std::shared_ptr<pool::GenerationRoster const> generation_topology(
    std::shared_ptr<pool::GenerationRoster const> const& offered, std::shared_ptr<pool::GenerationRoster const> const& previous)
{
    if (!offered) return {};
    if (previous && same_generation_topology(*offered, *previous)) return previous;
    if (std::ranges::none_of(offered->routes, [](auto const& route) { return route.cpu_packed_batch || route.gpu_packed_batch; }))
        return offered;
    // Width can change with host headroom without changing the authenticated
    // set of routes used by a running publication cohort.
    auto topology = std::make_shared<pool::GenerationRoster>(*offered);
    for (auto& route : topology->routes) { route.cpu_packed_batch.reset(); route.gpu_packed_batch.reset(); }
    return topology;
}

// A broker's delivery rate describes its current workers. Keep only a
// revision on each reservation so a late result cannot price their replacements.
class BrokerGenerationTiming
{
public:
    uint64_t revision() const { return revision_; }
    void capacity(std::shared_ptr<pool::GenerationRoster const> const& offered)
    {
        // A missed probe or an older broker supplies no evidence of a change.
        // A known empty roster does retire the previous workers.
        if (!offered) return;
        if (!roster_ || !same_generation_topology(*offered, *roster_))
        { ++revision_; expires_ = {}; }
        roster_ = offered;
    }
    long double service(pool::Task const& task, uint64_t control_ns, Clock::time_point now) const
    {
        return task.kind != pool::Kind::Pack && current(task, now) ?
            member_ns_ * task.work_units : std::max<long double>(1, control_ns);
    }
    void delivered(pool::Task const& task, uint64_t revision, uint64_t service_ns, Clock::time_point now,
                   std::chrono::milliseconds lifetime)
    {
        if (revision != revision_) return;
        auto const sample = static_cast<long double>(service_ns) / task.work_units;
        member_ns_ = current(task, now) ? (3 * member_ns_ + sample) / 4 : sample;
        k_ = task.k; strength_ = task.strength; output_ = task.generation_output;
        expires_ = now + lifetime;
    }
private:
    bool current(pool::Task const& task, Clock::time_point now) const
    { return now < expires_ && k_ == task.k && strength_ == task.strength && output_ == task.generation_output; }
    std::shared_ptr<pool::GenerationRoster const> roster_;
    uint64_t revision_ = 0;
    Clock::time_point expires_{};
    uint8_t k_ = 0, strength_ = 0;
    pool::GenerationOutput output_ = pool::GenerationOutput::Packed;
    long double member_ns_ = 0;
};

// Delivery hints are bounded, workload-specific observations of each worker
// route. They do not replace the broker's resource or per-task admission.
class GenerationPlanning
{
public:
    static constexpr size_t maximum = 64;
    struct Plan { unsigned batch = 1, concurrency = 2; };
    struct FutureOffer
    {
        pool::GenerationRoute const* route;
        pool::Resources capacity, reserved;
        uint32_t ingress;
        std::string path;
    };
    enum class TransferPhase { Initial, InProgress };
    explicit GenerationPlanning(unsigned timeout_ms, WorkerGenerationCalibration calibration = {})
        : lifetime_(timeout_ms), calibration_(std::move(calibration)) {}
    uint64_t selections() const { return selection_; }
    bool has_active_route(pool::GenerationRoster const& roster)
    {
        return std::any_of(roster.routes.begin(), roster.routes.end(), [&](auto const& route)
        {
            auto const at = current(text<64>(route.identity));
            return at != peers_.begin() + peer_count_ && at->in_flight && same_route(at->peer, route);
        });
    }
    std::optional<WorkerFutureRoute> future_route(uint8_t k, uint8_t strength, std::span<FutureOffer const> offers,
        uint32_t threads, uint64_t control, unsigned active, unsigned slots, Clock::time_point now, Clock::time_point need_by,
        Clock::time_point start_limit, GenerationOutput output = GenerationOutput::Packed, unsigned width = 1,
        WorkerSharedFresh const& shared_fresh = {})
    {
        if (!roster_ || !roster_->complete || roster_k_ != k || roster_strength_ != strength || !control || slots < 2 ||
            active >= slots || offers.size() < 2 || offers.size() > maximum || now >= need_by || now >= start_limit ||
            !future_placement_.expired() || !width || width > pool::max_generation_batch_members) return {};
        bool const fresh = output == GenerationOutput::Fresh;
        if (fresh && active != 1) return {};
        retire(now);
        using Nanoseconds = std::chrono::nanoseconds;
        struct Candidate
        {
            FutureOffer const* offer;
            History const* history;
            std::optional<pool::Resources> grant;
            uint64_t service = 0, ordinary_lower = 0, ordinary_upper = 0;
            long double duty = 0, wait = 0;
            Clock::time_point seen{};
        };
        std::array<Candidate, maximum> priced;
        size_t count = 0;
        FutureOffer const* busy = nullptr;
        for (auto const& offer : offers)
        {
            if (offer.reserved != pool::Resources{0, 0, 0, 0})
            {
                if (busy || !offer.route) return {}; // Unknown or additional deliveries may share the link.
                busy = &offer;
            }
            if (!offer.route || offer.path.size() != 64 || !offer.route->gpu_slots) continue;
            auto const worker = text<64>(offer.route->identity);
            auto const peer = current(worker);
            auto const history = std::find_if(histories_.begin(), histories_.begin() + count_, [&](History const& item)
            {
                return item.peer.worker == worker && !item.peer.local && same_route(item.peer, *offer.route) &&
                    item.matches(k, strength, pool::Kind::GenerateGpu, output);
            });
            Candidate cost{&offer, history == histories_.begin() + count_ ? nullptr : &*history, {}};
            auto const* live = offered_route(worker);
            if (!live || live->instance != offer.route->instance || live->endpoint != offer.route->endpoint) continue;
            auto const& limits = packed_roster_->routes[size_t(live - roster_->routes.data())];
            if ((fresh && !limits.gpu_packed_batch) || worker_detail::packed_members(limits, pool::Kind::GenerateGpu, width) != width)
                continue;
            if (cost.history && history->ingress == offer.ingress && history->packed_path == text<64>(offer.path))
            {
                auto const& grant = history->packed_grants[width];
                if (grant.cpu_threads && (!threads || grant.cpu_threads == threads) && grant.host_bytes && grant.gpu_bytes && grant.slots == 1 &&
                    offer.capacity.parallel_tasks(grant))
                {
                    auto const duration = history->packed_duration(width, grant, now - lifetime_);
                    if (duration > 0 && duration + control < static_cast<long double>(Nanoseconds(need_by - now).count()))
                    {
                        cost.grant = grant;
                        cost.service = uint64_t(std::ceil(duration)) + control;
                        if (fresh)
                        {
                            cost.ordinary_upper = cost.service - control;
                            cost.ordinary_lower = uint64_t(history->packed_duration(width, grant, now - lifetime_, true));
                        }
                        cost.duty = history->packed_duty(grant, now - lifetime_);
                        cost.seen = history->seen;
                    }
                }
            }
            if (fresh && busy != &offer)
                if (auto* trial = future_trial(worker, text<64>(offer.route->instance)); trial && trial->staged)
                {
                    auto const& staged = *trial->staged;
                    if (staged.k == k && staged.strength == strength && staged.width == width && same_route(staged.peer, *offer.route) &&
                        staged.path == text<64>(offer.path) &&
                        staged.ingress == offer.ingress && now - staged.seen < lifetime_ &&
                        (!threads || staged.grant.cpu_threads == threads) && offer.capacity.parallel_tasks(staged.grant) &&
                        (!cost.grant || *cost.grant == staged.grant) &&
                        staged.service + control < static_cast<long double>(Nanoseconds(need_by - now).count()))
                    {
                        cost.grant = staged.grant; cost.service = staged.service + control; cost.seen = staged.seen;
                    }
                }
            auto const selected = peer != peers_.begin() + peer_count_ && same_route(peer->peer, *offer.route);
            if (selected && peer->in_flight)
            {
                if (busy != &offer || !cost.grant || *cost.grant != offer.reserved || peer->in_flight != 1 ||
                    peer->packed_k != k || peer->packed_strength != strength ||
                    (fresh ? peer->fresh_width != width : peer->packed_kind != pool::Kind::GenerateGpu)) return {};
                cost.wait = std::max(peer->remaining_ns(now),
                    static_cast<long double>(Nanoseconds(peer->packed_recheck_until - now).count()));
                if (!fresh && cost.wait <= 0) return {};
            }
            else if (busy == &offer) return {}; // An unobserved grant is also competing work.
            priced[count++] = cost;
        }
        auto const measured = std::span(priced).first(count);
        Candidate const* foreground = nullptr;
        for (auto const& cost : measured)
            if (cost.service && (fresh ? cost.offer == busy : !foreground || cost.service < foreground->service)) foreground = &cost;
        if (!foreground || (fresh && !busy) || (busy && busy != foreground->offer) || active > unsigned(busy != nullptr) ||
            active + 1 + unsigned(!busy) > slots) return {};
        auto const replay = Nanoseconds(foreground->service);
        auto const finish_by = need_by - replay;
        if (now >= finish_by) return {};

        // Buffered and direct Fresh receipts time different paths. Keep a
        // demonstrably faster direct route and its ingress free when staging
        // would occupy them past the foreground's expected release.
        Candidate const* next_ordinary = nullptr;
        if (fresh)
        {
            next_ordinary = foreground;
            for (auto const& cost : measured)
                if (cost.ordinary_upper && cost.ordinary_upper < next_ordinary->ordinary_upper) next_ordinary = &cost;
            if (next_ordinary == foreground || std::any_of(measured.begin(), measured.end(), [&](auto const& cost)
                { return &cost != next_ordinary && cost.ordinary_lower && cost.ordinary_lower <= next_ordinary->ordinary_upper; })) next_ordinary = nullptr;
        }
        auto ordinary_due = Clock::time_point::max();
        if (next_ordinary)
        {
            using Estimate = std::chrono::duration<long double, std::nano>;
            if (foreground->wait < Estimate(finish_by - now).count())
                ordinary_due = now + std::chrono::floor<Clock::duration>(Estimate(foreground->wait));
            else next_ordinary = nullptr;
        }
        auto const competes_with_ordinary = [&](Candidate const& cost)
        {
            return next_ordinary && (&cost == next_ordinary ||
                (next_ordinary->offer->ingress && cost.offer->ingress == next_ordinary->offer->ingress));
        };

        Candidate const* spare = nullptr;
        Candidate const* shared = nullptr;
        for (auto const& cost : measured)
        {
            if (&cost == foreground) continue;
            auto const& route = *cost.offer->route;
            auto* trial = future_trial(text<64>(route.identity), text<64>(route.instance));
            if (!trial) continue;
            auto const distinct = cost.offer->ingress && foreground->offer->ingress && cost.offer->ingress != foreground->offer->ingress;
            if (fresh && !distinct)
            {
                // Independent Fresh only needs a funded replay. A shared link also needs an in-range foreground.
                if (foreground->wait > 0 && shared_fresh && cost.offer->ingress && cost.offer->ingress == foreground->offer->ingress &&
                    foreground->ordinary_lower && cost.grant && cost.ordinary_lower && trial->attempt != cost.seen &&
                    now + Nanoseconds(cost.service) < finish_by &&
                    (!shared || shared->service > cost.service) && shared_fresh(foreground->offer->path, *foreground->grant,
                        cost.offer->path, *cost.grant, cost.service)) shared = &cost;
                continue;
            }
            bool const ordinary_conflict = competes_with_ordinary(cost);
            if (!cost.service)
            {
                // An expired or changed grant is not a newcomer. Leave time to
                // finish this row on the measured lane after a failed trial.
                if (ordinary_conflict || (fresh ? trial->fresh_seen : trial->seen) || cost.history ||
                    !distinct || now + replay >= finish_by || spare) continue;
            }
            else
            {
                if (trial->attempt == cost.seen || now + Nanoseconds(cost.service) >= finish_by ||
                    (!fresh && cost.service < foreground->wait + foreground->service) ||
                    (ordinary_conflict && now + Nanoseconds(cost.service) >= ordinary_due)) continue;
                if (!distinct)
                {
                    if (!cost.duty || !foreground->duty) continue;
                    auto const owner_rate = 1.L / foreground->service, spare_rate = 1.L / cost.service;
                    std::array<Route, 2> pair{{{owner_rate, foreground->duty, 1, 0, foreground->offer->ingress},
                        {spare_rate, cost.duty, 1, 1, cost.offer->ingress}}};
                    std::array<unsigned, maximum> lanes{1, 1};
                    if (throughput(pair, lanes, 2) < (owner_rate + spare_rate) * (1 - 8 * std::numeric_limits<long double>::epsilon())) continue;
                }
                if (spare && spare->service && (fresh ? spare->service <= cost.service : spare->service >= cost.service)) continue;
            }
            spare = &cost;
        }
        if (!spare) spare = shared;
        if (!spare) return {};
        auto const& offer = *spare->offer;
        auto const& route = *offer.route;
        auto const cutoff = spare != shared && competes_with_ordinary(*spare) ? ordinary_due : Clock::time_point::max();
        auto const start_by = std::min(start_limit, std::min(finish_by, cutoff) - (spare->service ? Nanoseconds(spare->service) : replay));
        if (now >= start_by) return {};
        auto placement = std::make_shared<WorkerFutureRoute::Placement>();
        placement->roster = roster_; placement->path = offer.path; placement->ordinary_cutoff = cutoff;
        future_placement_ = placement;
        auto* trial = future_trial(text<64>(route.identity), text<64>(route.instance));
        trial->seen = true;
        if (fresh) trial->fresh_seen = true;
        if (spare->service) trial->attempt = spare->seen;
        return WorkerFutureRoute{route, spare->grant, spare->service ? std::optional{spare->service} : std::nullopt,
            start_by, finish_by, offer.ingress, foreground->offer->ingress, output, width, std::move(placement),
            spare == shared ? std::min(spare->ordinary_lower, foreground->ordinary_lower) : 0};
    }
    bool future_current(WorkerFutureRoute const& route, uint8_t k, uint8_t strength, Clock::time_point now) const
    {
        if (!route.placement || now >= route.start_by || roster_k_ != k || roster_strength_ != strength ||
            roster_ != route.placement->roster || future_placement_.lock() != route.placement) return false;
        auto const* live = offered_route(text<64>(route.route.identity));
        if (!live || !live->gpu_slots) return false;
        auto const& limits = packed_roster_->routes[size_t(live - roster_->routes.data())];
        return (route.output != GenerationOutput::Fresh || limits.gpu_packed_batch) &&
            worker_detail::packed_members(limits, pool::Kind::GenerateGpu, route.width) == route.width;
    }
    std::shared_ptr<pool::GenerationRoster const> capacity(uint8_t k, uint8_t strength,
        std::shared_ptr<pool::GenerationRoster const> packed, uint64_t before, Clock::time_point now = Clock::now(),
        uint32_t reported_slots = 0)
    {
        auto routes = generation_topology(packed, roster_);
        if (roster_k_ != k || roster_strength_ != strength || roster_ != routes)
        {
            probe_routes_.reset();
            if (calibration_) for (auto& item : std::span(histories_).first(count_))
            { item.prior = {}; item.independent_prior = {}; }
        }
        roster_ = std::move(routes); roster_k_ = k; roster_strength_ = strength;
        packed_roster_ = std::move(packed);
        // Each backend's count is measured in isolation. Only a complete
        // roster whose sum fits the joint grant proves that every singleton
        // can run together. That grant can change without a route change.
        uint64_t separate_slots = 0;
        if (roster_ && roster_->complete)
            for (auto const& route : roster_->routes) separate_slots += uint64_t(route.cpu_slots) + route.gpu_slots;
        simultaneous_backends_ = reported_slots && separate_slots == reported_slots;
        if (!roster_) return {};
        // A changed incarnation or data endpoint fences old observations,
        // even if it replaces exactly as many slots. Leases selected during
        // the network query may already know a newer route.
        auto end = std::remove_if(peers_.begin(), peers_.begin() + peer_count_, [&](auto const& peer)
        {
            auto route = offered_route(peer.peer.worker);
            return peer.last <= before && route && !same_route(peer.peer, *route);
        });
        peer_count_ = size_t(end - peers_.begin()); retire(now);
        for (auto& item : std::span(histories_).first(count_)) apply_offer(item);
        return roster_;
    }
    uint64_t selected(WorkerTaskObservation const& value, pool::Endpoint const& route, Clock::time_point now = Clock::now(),
                      uint64_t control_ns = 0, Clock::time_point lease_until = Clock::time_point::max())
    {
        if (!valid(value, route)) return 0;
        require(selection_ != UINT64_MAX, "compute planning selection sequence exhausted");
        auto const selection = ++selection_; retire(now);
        auto const peer = key(value, route);
        if (!value.local_direct && value.kind == pool::Kind::GenerateGpu)
            if (auto* known = future_trial(peer.worker, peer.instance))
            {
                known->seen = true;
                known->fresh_seen |= value.generation_output == GenerationOutput::Fresh;
            }
        auto at = current(peer.worker);
        if (at == peers_.begin() + peer_count_)
        {
            if (peer_count_ == maximum)
                at = std::min_element(peers_.begin(), peers_.end(),
                    [](ActivePeer const& a, ActivePeer const& b) { return a.last < b.last; });
            else at = peers_.begin() + peer_count_++;
            *at = ActivePeer{};
        }
        // Only selection can activate an incarnation or route. Late success or
        // failure from an older lease must not resurrect its previous path.
        if (at->peer != peer)
        {
            erase([&](History const& item) { return item.peer.worker == peer.worker; });
            at->peer = peer; at->first = selection; at->in_flight = 0; at->packed_singleton.reset();
            at->transfer_trials = {};
        }
        at->last = selection; at->seen = now; at->sequence = sequence_; ++at->in_flight;
        at->delivery_ns = 0; at->packed_since = {}; at->packed_recheck_until = {};
        at->packed_kind = pool::Kind::GenerateCpu; at->fresh_width = 0;
        if (value.kind == pool::Kind::GenerateGpu && value.generation_output == GenerationOutput::Packed && value.work_units == 1)
        { at->packed_kind = value.kind; at->packed_k = value.k; at->packed_strength = value.strength; }
        if (value.kind == pool::Kind::GenerateGpu && value.generation_output == GenerationOutput::Fresh && !value.local_direct)
        { at->fresh_width = unsigned(value.work_units); at->packed_k = value.k; at->packed_strength = value.strength; }
        if (at->in_flight == 1 && value.work_units <= pool::max_generation_batch_members)
        {
            auto const prior = find(value, peer);
            if (prior != histories_.begin() + count_)
            {
                auto const& rate = value.independent_members ? prior->pipeline_rate() : value.generation_output == GenerationOutput::Packed ?
                    prior->packed_rate(unsigned(value.work_units), 1) : prior->rates[value.work_units];
                at->delivery_ns = rate.service * value.work_units;
                if (at->delivery_ns && value.generation_output == GenerationOutput::Packed && value.kind == pool::Kind::GenerateGpu)
                {
                    auto const observed = prior->packed_duration(value.work_units, value.generation_resources, now - lifetime_);
                    if (observed && now < lease_until)
                    {
                        using Nanoseconds = std::chrono::duration<long double, std::nano>;
                        auto const measured = std::max(observed, at->delivery_ns) + control_ns;
                        auto const limit = Nanoseconds(std::min(now + lifetime_, lease_until) - now).count();
                        at->packed_recheck_until = now + std::chrono::floor<Clock::duration>(Nanoseconds(std::min(measured, limit)));
                    }
                }
            }
        }
        return selection;
    }
    void receiving_packed(pool::Lease const& lease, uint64_t selection, Clock::time_point work_sent)
    {
        if (!selection || lease.task.work_units != 1) return;
        auto at = current(text<64>(lease.worker_identity));
        if (at == peers_.begin() + peer_count_ || at->last != selection || at->in_flight != 1) return;
        at->packed_since = work_sent; at->packed_k = lease.task.k; at->packed_strength = lease.task.strength;
        at->packed_kind = lease.task.kind;
    }
    void released(std::string const& worker, uint64_t selection)
    {
        if (!selection) return;
        auto at = current(text<64>(worker));
        if (at != peers_.begin() + peer_count_ && selection >= at->first && selection <= at->last && at->in_flight)
            --at->in_flight;
    }
    void observed(WorkerTaskObservation const& value, pool::Endpoint const& route, uint64_t selection,
                  Clock::time_point now = Clock::now(), std::string const& path = {}, bool staged_fresh = false)
    {
        if (!valid(value, route)) return;
        retire(now);
        auto const peer = key(value, route); auto active = current(peer.worker);
        if (!accepts(active, peer, selection)) return;
        if (staged_fresh)
        {
            if (path.size() == 64 && value.execution_ns && value.transfer_ns)
                if (auto* trial = future_trial(peer.worker, peer.instance))
                    trial->staged = FutureTrial::Staged{now, peer, text<64>(path), value.generation_resources,
                        value.execution_ns + value.transfer_ns, value.ingress_interface, unsigned(value.work_units), value.k, value.strength};
            return;
        }
        if (sequence_ == UINT64_MAX) { count_ = peer_count_ = 0; sequence_ = 0; future_trials_ = {}; return; }
        active->sequence = ++sequence_; active->seen = now; retire(now);
        if (!value.execution_ns || !value.transfer_ns) return;
        active = current(peer.worker);
        // The remote endpoint can stay the same while this owner changes its
        // interface. Start fresh timings on the newly observed data path.
        if (selection < active->ingress_selected && active->ingress != value.ingress_interface) return;
        active->ingress_selected = std::max(selection, active->ingress_selected); active->ingress = value.ingress_interface;
        if (value.generation_output != GenerationOutput::Fresh)
            active->transfer_trials[size_t(value.generation_output)] = {};
        erase([&](History const& item) { return item.peer == peer && item.ingress != value.ingress_interface; });
        auto at = find(value, peer);
        if (at == histories_.begin() + count_)
        {
            if (count_ == maximum)
                at = std::min_element(histories_.begin(), histories_.end(),
                    [](History const& a, History const& b) { return a.sequence < b.sequence; });
            else at = histories_.begin() + count_++;
            *at = History{}; at->peer = peer; at->kind = value.kind; at->k = value.k; at->strength = value.strength;
            at->output = value.generation_output; at->ingress = value.ingress_interface;
        }
        at->seen = now; at->sequence = sequence_;
        apply_offer(*at);
        bool const bounded = value.work_units <= pool::max_generation_batch_members;
        if (bounded && value.generation_output != GenerationOutput::Contributions)
        {
            at->packed_delivery_ns[value.work_units] = static_cast<long double>(value.execution_ns) + value.transfer_ns;
            at->packed_grants[value.work_units] = value.generation_resources;
            if (value.kind == pool::Kind::GenerateGpu && !value.local_direct)
            {
                auto const key = path.size() == 64 ? text<64>(path) : std::array<char, 64>{};
                if (at->packed_path != key) { at->packed_receipts = {}; at->packed_path = key; }
                auto& next = at->next_packed_receipt;
                at->packed_receipts[next] = {now, at->packed_delivery_ns[value.work_units], value.generation_resources, value.work_units,
                    std::min(value.generation.send_ns, value.generation.frame_read_ns)};
                next = (next + 1) % at->packed_receipts.size();
            }
        }
        at->delivered = bounded;
        if (bounded && !value.independent_members && value.generation_output != GenerationOutput::Contributions)
            at->elapsed_ns[value.work_units] = value.elapsed_ns;
        bool const contributions = value.generation_output == GenerationOutput::Contributions;
        if (bounded && contributions && (value.work_units == 1 || value.independent_members))
        {
            at->delivered_contribution = true;
            // Independent members send the same chunks as the singleton.
            // Exclude time spent generating the first frame and waiting on the sink.
            auto const wire = std::min(value.generation.send_ns, value.generation.frame_read_ns) / value.work_units;
            if (wire)
            {
                auto& samples = at->member_transfer_ns;
                if (!samples.front()) samples.fill(wire);
                else { std::rotate(samples.begin(), samples.begin() + 1, samples.end()); samples.back() = wire; }
            }
        }
        if (bounded && value.independent_members)
            at->independent_width = std::max(at->independent_width, unsigned(value.work_units));
        bool const timed = bounded && value.generation.worker_ns && !value.local_direct;
        uint64_t production = value.execution_ns, delivery = value.transfer_ns;
        if (timed || (bounded && value.local_direct))
        {
            at->slots = std::clamp(value.worker_slots, 1u, 64u);
            apply_offer(*at);
            if (timed && calibration_) calibrate(*at, value, now);
            // The independent pipeline sends the same contribution as a
            // singleton. Use singleton service until the pipeline has its own
            // baseline, while keeping joint encoding and exact singletons separate.
            if (value.independent_members)
            {
                if (!at->independent.samples) at->independent = at->rates[1];
                at->independent.add(value); return;
            }
            auto& rates = at->rates[value.generation_output == GenerationOutput::Packed ? 0 : value.work_units];
            rates.add(value);
            if (value.generation_output == GenerationOutput::Packed) at->rates[value.work_units].add(value);
            if (value.kind == pool::Kind::GenerateGpu && contributions && value.work_units > 1)
            {
                at->deferred_joint = false;
                for (auto& item : std::span(histories_).first(count_))
                    if (item.matches(value.k, value.strength, value.kind, value.generation_output) && item.joint_trial == value.work_units)
                        item.joint_trial = 0;
            }
            if (value.kind == pool::Kind::GenerateGpu && contributions && value.work_units == 1 &&
                at->independent.samples && at->independent.samples < 3) at->independent.add(value);
            if (timed)
            {
                production = value.generation.worker_ns;
                delivery = std::max({value.generation.send_ns, value.generation.frame_wait_ns,
                    value.generation.frame_read_ns, value.generation.receiver_ns});
            }
            if (timed && contributions && rates.samples == 3)
            {
                // Try one larger coencoded batch after a sustained baseline.
                // Once both have observations, prefer lower time per member.
                unsigned best = unsigned(value.work_units);
                for (unsigned n = 1; n < at->rates.size(); ++n)
                    if (at->rates[n].samples == 3 && at->rates[n].service < at->rates[best].service) best = n;
                at->plan.batch = best < pool::max_generation_batch_members && at->rates[best + 1].samples < 3 ? best + 1 : best;
            }
        }
        int const direction = production > delivery ? 1 : production < delivery ? -1 : 0;
        at->votes = direction && direction == at->direction ? at->votes + 1 : unsigned(direction != 0);
        at->direction = direction;
        // A single noisy completion must not change every following request.
        if (at->votes < 3) return;
        at->votes = 0;
        if (direction > 0)
        { if (!timed) at->plan.batch = std::min(unsigned(pool::max_generation_batch_members), at->plan.batch + 1);
          at->plan.concurrency = std::min(64u, at->plan.concurrency + 1); }
        else
        { if (!timed) at->plan.batch = std::max(1u, at->plan.batch / 2);
          at->plan.concurrency = std::max(1u, at->plan.concurrency / 2); }
    }
    void failed(WorkerTaskObservation const& value, pool::Endpoint const& route, uint64_t selection,
                Clock::time_point now = Clock::now())
    {
        if (!valid(value, route)) return;
        retire(now); auto const peer = key(value, route);
        if (!accepts(current(peer.worker), peer, selection)) return;
        auto at = find(value, peer);
        if (at == histories_.begin() + count_) return;
        at->plan.batch = std::max(1u, at->plan.batch / 2); at->plan.concurrency = std::max(1u, at->plan.concurrency / 2);
        at->votes = 0; at->direction = 0;
        at->rates = {}; at->elapsed_ns = {}; at->packed_delivery_ns = {}; at->packed_grants = {};
        at->packed_receipts = {};
        at->independent = {}; at->prior = {}; at->independent_prior = {};
        at->delivered = at->delivered_contribution = false; at->joint_trial = 0; at->deferred_joint = false;
        at->independent_width = 0; at->member_transfer_ns = {};
    }
    WorkerGenerationEstimate estimate(uint8_t k, uint8_t strength, pool::Kind kind, GenerationOutput output,
                          unsigned active, unsigned batch, Clock::time_point now = Clock::now(), uint64_t horizon_members = 0)
    {
        if (!active || !batch) return {};
        retire(now);
        std::array<History const*, maximum> peers{};
        std::array<Route, maximum> routes{};
        std::array<unsigned, maximum> worker_slots{};
        size_t measured = 0, workers = 0;
        unsigned prior_samples = 0;
        uint64_t oldest_utc = 0;
        unsigned const samples = horizon_members ? 1 : 3;
        bool measured_packed_batch = output == GenerationOutput::Packed && batch <= pool::max_generation_batch_members;
        uint32_t common_ingress = 0; long double wire_bytes = 0;
        bool const concurrent = simultaneous_backends_ && roster_k_ == k && roster_strength_ == strength &&
            kind == pool::Kind::GenerateAny && batch == 1;
        for (size_t i = 0; i < count_; ++i)
        {
            auto const& item = histories_[i];
            if (!item.matches(k, strength, kind, output)) continue;
            auto const width = output == GenerationOutput::Packed ? packed_members(item, batch) : batch;
            if (!width) continue;
            auto rate = item.estimate_rate(width, samples);
            if (rate.samples < samples && width <= pool::max_generation_batch_members)
            {
                // Weak calibration accelerates only this exact, freshly
                // confirmed workload's early forecast. Never seed delivery,
                // admission, exploration or the live measurement buckets.
                History::Prior const* selected = nullptr;
                for (auto prior : {&item.prior[width], &item.independent_prior[width]})
                    if (prior->samples && prior->until > now && (rate.samples < samples || prior->service < rate.service))
                    { rate = *prior; selected = prior; }
                if (selected)
                {
                    prior_samples = prior_samples ? std::min(prior_samples, selected->dated_samples) : selected->dated_samples;
                    oldest_utc = oldest_utc ? std::min(oldest_utc, selected->oldest_utc) : selected->oldest_utc;
                }
            }
            if (rate.samples < samples) continue;
            if (measured_packed_batch && (width != batch || item.rates[width].samples < samples)) measured_packed_batch = false;
            size_t worker = 0; while (worker < workers && peers[worker]->peer.worker != item.peer.worker) ++worker;
            if (worker == workers) peers[workers++] = &item;
            if (concurrent) worker_slots[worker] += item.slots;
            else worker_slots[worker] = std::max(worker_slots[worker], item.slots);
            // A fleet estimate is not a committed route. Charge only a link
            // traversed by every measured alternative and its smallest payload.
            if (!measured) { common_ingress = item.ingress; wire_bytes = rate.wire_bytes; }
            else
            {
                if (common_ingress != item.ingress) common_ingress = 0;
                wire_bytes = std::min(wire_bytes, rate.wire_bytes);
            }
            routes[measured++] = {1 / rate.service, rate.link / rate.service, item.slots, worker, item.ingress};
        }
        if (!measured) return {};
        auto const fleet = std::span(routes).first(measured);
        unsigned slots = 0; for (auto count : std::span(worker_slots).first(workers)) slots += count;
        unsigned low = 1, high = std::min(slots, active);
        auto const fastest = throughput(fleet, worker_slots, high);
        // A scratch layout serves a bounded amount of ready work. Reserve
        // another receiver when it can deliver another whole member in that
        // interval. Ordinary throughput forecasts use the full sustained rate.
        while (low < high)
        {
            auto const middle = low + (high - low) / 2;
            auto const rate = throughput(fleet, worker_slots, middle);
            bool const enough = horizon_members ? (fastest - rate) / fastest * horizon_members < 1 :
                rate >= fastest * (1 - 8 * std::numeric_limits<long double>::epsilon());
            if (enough) high = middle;
            else low = middle + 1;
        }
        if (!roster_ || !roster_->complete || workers != roster_->routes.size() || prior_samples || !wire_bytes) common_ingress = 0;
        return {1 / (horizon_members ? throughput(fleet, worker_slots, low) : fastest), low, slots,
            prior_samples != 0, prior_samples, oldest_utc, measured_packed_batch, common_ingress, common_ingress ? wire_bytes : 0};
    }
    long double publication_trial_ns(uint8_t k, uint8_t strength, pool::Kind kind, GenerationOutput output,
        unsigned width, unsigned members, unsigned receivers, pool::GenerationRoster const& roster,
        WorkerPackedRoute const& selected, Clock::time_point now = Clock::now())
    {
        retire(now);
        if (!width || width > pool::max_generation_batch_members || (width != 1 && width != members) ||
            !receivers || roster_.get() != &roster || !roster.complete || roster_k_ != k || roster_strength_ != strength) return 0;
        long double slowest = 0;
        for (auto const& route : roster.routes)
        {
            if (!selected.route.identity.empty() && selected.route != route) continue;
            for (auto backend : {pool::Kind::GenerateCpu, pool::Kind::GenerateGpu})
            {
                if (!(backend == pool::Kind::GenerateGpu ? route.gpu_slots : route.cpu_slots) ||
                    (kind != pool::Kind::GenerateAny && kind != backend) ||
                    (!selected.route.identity.empty() && selected.kind != backend)) continue;
                auto const end = histories_.begin() + count_;
                auto const at = std::find_if(histories_.begin(), end, [&](auto const& item)
                { return item.matches(k, strength, backend, output) && item.peer.worker == text<64>(route.identity) &&
                    same_route(item.peer, route); });
                if (at == end || !at->elapsed_ns[width]) return 0;
                slowest = std::max<long double>(slowest, at->elapsed_ns[width]);
            }
        }
        // An unpinned singleton can go to any eligible backend. The slowest
        // such receipt controls the wave even when fleet throughput is high.
        return slowest * (width == members ? 1 : 1 + (members - 1) / receivers);
    }
    ContributionProbe contribution_probe(uint8_t k, uint8_t strength, Clock::time_point now = Clock::now(), uint64_t* trial = nullptr)
    {
        if (trial) *trial = 0;
        retire(now);
        auto delivered = [&](auto const& item)
        {
            return item.matches(k, strength, pool::Kind::GenerateGpu, GenerationOutput::Contributions) && item.delivered_contribution;
        };
        if (std::none_of(histories_.begin(), histories_.begin() + count_, delivered)) return ContributionProbe::ColdPool;
        if (!roster_ || roster_k_ != k || roster_strength_ != strength) return ContributionProbe::None;
        // A late GPU can learn from one useful member while measured GPUs
        // continue with their normal batches. Once a lease is on its way,
        // additional destinations do not need to keep probing that GPU.
        std::bitset<pool::max_status_page_size> unmeasured;
        bool available = false;
        for (size_t i = 0; i < roster_->routes.size(); ++i)
        {
            auto const& route = roster_->routes[i];
            if (!route.gpu_slots) continue;
            auto const worker = text<64>(route.identity);
            if (std::any_of(histories_.begin(), histories_.begin() + count_, [&](auto const& item)
                { return item.peer.worker == worker && delivered(item); })) continue;
            auto const active = current(worker);
            if (active != peers_.begin() + peer_count_ && same_route(active->peer, route))
            {
                auto const& trial = active->transfer_trials[size_t(GenerationOutput::Contributions)];
                if (now < trial.until && trial.k == k && trial.strength == strength) continue;
            }
            unmeasured.set(i);
            available |= active == peers_.begin() + peer_count_ || !active->in_flight;
        }
        if (unmeasured != probe_routes_)
        {
            require(probe_revision_ != UINT64_MAX, "compute contribution trial sequence exhausted");
            ++probe_revision_; probe_routes_ = unmeasured;
        }
        if (!available || (probe_revision_ == completed_probe_ && now - probe_delivered_ < lifetime_))
            return ContributionProbe::None;
        if (trial) *trial = probe_revision_;
        return ContributionProbe::NewWorker;
    }
    void completed_contribution_trial(uint64_t trial, Clock::time_point now = Clock::now())
    {
        // The broker can give this singleton to an established GPU. Keep that
        // result from repeatedly reserving an HDD for the same unmeasured routes.
        if (trial && trial == probe_revision_) { completed_probe_ = trial; probe_delivered_ = now; }
    }
    std::optional<pool::GenerationPreference> reoffer_transfer(WorkerTaskObservation const& task, std::optional<long double> measured_wire_ns,
                          WorkerGenerationWindow other_work, Clock::time_point now = Clock::now(),
                          std::chrono::milliseconds lease_lifetime = std::chrono::milliseconds::max(),
                          Clock::time_point deadline = Clock::time_point::max(), TransferPhase phase = TransferPhase::Initial,
                          uint64_t selection = 0, bool remember = true, pool::SlowTransferTiming timing = {}, std::string_view path = {})
    {
        bool const receiving = phase == TransferPhase::InProgress;
        if (task.kind != pool::Kind::GenerateGpu || task.work_units != 1 || task.local_direct ||
            task.generation_output >= GenerationOutput::Fresh || other_work.until == Clock::time_point{} ||
            now >= deadline || (receiving && (!measured_wire_ns || task.generation_output != GenerationOutput::Packed)) ||
            !roster_ || !roster_->complete || roster_k_ != task.k || roster_strength_ != task.strength) return {};
        if (remember) retire(now);
        auto const expired = [&](auto const& value) { return !remember && now - value.seen >= lifetime_; };
        auto const worker = text<64>(task.worker_identity);
        auto const* offered = offered_route(worker);
        auto const selected = current(worker);
        if (!offered || offered->instance != task.worker_instance || selected == peers_.begin() + peer_count_ ||
            expired(*selected) || !same_route(selected->peer, *offered)) return {};
        if (receiving && (!selected->in_flight || !accepts(selected, selected->peer, selection))) return {};
        auto& trial = selected->transfer_trials[size_t(task.generation_output)];
        if (!measured_wire_ns && (trial.until <= now || trial.k != task.k || trial.strength != task.strength ||
            !task.ingress_interface || trial.ingress != task.ingress_interface)) return {};
        auto const cached_wire = trial.timing.whole_wire_ns ? static_cast<long double>(trial.timing.whole_wire_ns) : trial.remaining_ns;
        auto const startup = task.generation_resources == trial.grant ? trial.timing.startup_ns : 0;
        auto const transfer_ns = measured_wire_ns.value_or(cached_wire + startup);
        if (transfer_ns <= 0) return {};
        if (!receiving)
        {
            auto const known = find(task, selected->peer);
            if (known != histories_.begin() + count_ && known->offered && known->delivered && !expired(*known)) return {};
        }
        other_work = other_work.current(now);
        using Nanoseconds = std::chrono::duration<long double, std::nano>;
        auto const time_left = deadline == Clock::time_point::max() ? transfer_ns : Nanoseconds(deadline - now).count();
        if (transfer_ns <= time_left && transfer_ns <= Nanoseconds(other_work.until - now).count()) return {};
        auto const cutoff = std::min(transfer_ns, time_left);
        struct Alternative
        {
            pool::GenerationRoute const* route;
            long double wait, service, recheck;
            uint32_t ingress;
            uint64_t capacity;
        };
        std::array<Alternative, maximum> alternatives;
        size_t count = 0;
        for (auto const& item : std::span(histories_).first(count_))
        {
            if (!item.delivered || !item.matches(task.k, task.strength, task.kind, task.generation_output) || expired(item)) continue;
            if (item.peer.worker == worker) continue;
            auto const peer = current(item.peer.worker);
            if (peer == peers_.begin() + peer_count_ || peer->peer != item.peer || expired(*peer)) continue;
            bool const busy = peer->in_flight >= item.slots;
            auto wait = busy ? peer->remaining_ns(now) : 0;
            long double recheck = 0;
            // Before Work, a busy lease can miss its usual ETA and still be
            // within a recent complete delivery of the same grant. Give its
            // real release until that bound to change this one decision.
            if (busy && !wait && !measured_wire_ns && task.generation_output == GenerationOutput::Packed &&
                peer->in_flight == 1 && now < peer->packed_recheck_until)
                wait = recheck = Nanoseconds(peer->packed_recheck_until - now).count();
            if (busy && !wait) continue;
            // Allow for the entire measured delivery when only a batch has a
            // price. A first frame on a new route is never a completed sample.
            long double service = item.rates[1].service;
            if (item.output == GenerationOutput::Packed)
            {
                auto const supported = receiving || recheck ?
                    packed_members(item, pool::max_generation_batch_members) : pool::max_generation_batch_members;
                if (!supported) continue;
                if (!service)
                    for (unsigned width = 1; width <= supported; ++width)
                        if (auto const duration = item.packed_delivery_ns[width]; duration && (!service || duration < service))
                            service = duration;
            }
            if (!service && item.independent.samples) service = item.independent.service * item.independent_width;
            if (service <= 0 || wait + service >= cutoff) continue;
            auto const* route = offered_route(item.peer.worker);
            if (!route || !route->gpu_slots || !same_route(item.peer, *route)) continue;
            // Count only members that can arrive before the cutoff.
            auto const capacity = std::ceil((cutoff - wait) / service) - 1;
            alternatives[count++] = {route, wait, service, recheck, item.ingress,
                uint64_t(std::min<long double>(other_work.unpriced_members, capacity))};
        }
        auto routes = std::span(alternatives).first(count);
        if (other_work.receivers > 1 && other_work.unpriced_members)
            std::stable_sort(routes.begin(), routes.end(), [](auto const& a, auto const& b) { return a.capacity > b.capacity; });
        pool::GenerationRoute const* fastest = nullptr;
        long double alternative = cutoff, wait_budget = 0;
        for (auto const& next : routes)
        {
            auto remaining = other_work.unpriced_members;
            // Count whole deliveries on distinct measured interfaces up to the
            // number of funded receivers. Routes on the same link share its budget.
            std::array<uint32_t, maximum> links{next.ingress};
            size_t used = 1;
            for (auto const& peer : routes)
            {
                if (!next.ingress || !remaining || used >= other_work.receivers) break;
                if (!peer.ingress || !peer.capacity || std::find(links.begin(), links.begin() + used, peer.ingress) != links.begin() + used)
                    continue;
                links[used++] = peer.ingress;
                remaining -= std::min(remaining, peer.capacity);
            }
            auto const work = (static_cast<long double>(remaining) + 1) * next.service;
            if (next.wait + work < alternative)
            {
                fastest = next.route; alternative = next.wait + work; wait_budget = cutoff - work;
                if (next.recheck) wait_budget = std::min(wait_budget, next.recheck);
            }
        }
        if (!fastest) return {};
        // A preliminary check can justify refreshing the roster. Record its
        // transfer only when committing the decision against current offers.
        auto const valid = std::min(lifetime_, lease_lifetime);
        if (remember && measured_wire_ns && task.ingress_interface)
        {
            trial = {now + valid, transfer_ns, task.ingress_interface, task.k, task.strength, timing, task.generation_resources};
            if (path.size() == trial.path.size()) std::copy(path.begin(), path.end(), trial.path.begin());
        }
        // Waiting longer than this would erase the advantage of moving the member.
        auto const remaining_valid = measured_wire_ns ? valid : trial.until - now;
        auto const budget = std::min(wait_budget, std::chrono::duration<long double, std::nano>(remaining_valid).count());
        return pool::GenerationPreference{fastest->identity, fastest->instance, fastest->endpoint,
            now + std::chrono::ceil<Clock::duration>(std::chrono::duration<long double, std::nano>(budget))};
    }
    bool needs_first_member(WorkerTaskObservation const& task, Clock::time_point now = Clock::now(),
                            Clock::time_point fresh_deadline = {}, pool::GenerationRoster const* measured_roster = nullptr)
    {
        if (task.work_units <= 1 || !roster_ || roster_k_ != task.k || roster_strength_ != task.strength) return false;
        retire(now);
        auto const worker = text<64>(task.worker_identity), instance = text<64>(task.worker_instance);
        bool const compare = fresh_deadline != Clock::time_point{} && task.generation_output == GenerationOutput::Fresh &&
            (!roster_->complete || std::any_of(roster_->routes.begin(), roster_->routes.end(), [&](auto const& route)
            { return route.identity != task.worker_identity; }));
        auto const remaining = std::chrono::duration<long double, std::nano>(fresh_deadline - now).count();
        long double estimate = std::numeric_limits<long double>::max();
        bool other = false;
        for (auto const& item : std::span(histories_).first(count_))
        {
            if (!item.offered || item.k != task.k || item.strength != task.strength || !item.delivered) continue;
            // A fresh manifest is indivisible. Evidence that this worker has
            // delivered a member lets the owner try its first whole group.
            if (task.generation_output != GenerationOutput::Fresh && (item.output != task.generation_output ||
                (item.output == GenerationOutput::Contributions && !item.delivered_contribution))) continue;
            if (item.peer.worker == worker && item.peer.instance == instance && item.kind == task.kind)
            {
                if (!compare) return false;
                // A whole group cannot move to another worker mid-transfer.
                // Prefer a measured group of this width. For its first trial,
                // price the members at this route's observed delivery rate.
                if (item.output == GenerationOutput::Fresh && task.work_units < item.elapsed_ns.size() && item.elapsed_ns[task.work_units])
                    return item.elapsed_ns[task.work_units] > remaining;
                auto const& rate = item.estimate_rate(unsigned(task.work_units), 1);
                long double const member = rate.service > 0 ? rate.service : item.elapsed_ns[1];
                if (member > 0) estimate = std::min(estimate, member * task.work_units);
            }
            if (item.peer.worker != worker) other = true;
        }
        if (!compare) return other;
        if (estimate != std::numeric_limits<long double>::max()) return estimate > remaining;
        // A comparable completed fill priced this whole roster. A new lease
        // may already point at a different endpoint or worker incarnation.
        if (measured_roster && measured_roster->complete && (roster_.get() == measured_roster || *roster_ == *measured_roster))
        {
            auto const* offered = offered_route(worker);
            auto const active = current(worker);
            if (offered && active != peers_.begin() + peer_count_ && active->peer.instance == instance &&
                same_route(active->peer, *offered) && (task.kind == pool::Kind::GenerateGpu ? offered->gpu_slots : offered->cpu_slots))
                return false;
        }
        return true;
    }
    unsigned joint_contribution_members(uint8_t k, uint8_t strength, unsigned maximum_members,
                                        Clock::time_point now = Clock::now(), unsigned destination_batch = 0,
                                        Clock::time_point other_work_until = {})
    {
        maximum_members = std::min(maximum_members, unsigned(pool::max_generation_batch_members));
        if (maximum_members < 2) return 0;
        retire(now);
        std::pair<bool, long double> pipeline{true, std::numeric_limits<long double>::max()}, joint = pipeline;
        History* pipeline_worker = nullptr, *encoder = nullptr;
        unsigned joint_members = 0;
        bool measured_pipeline = false, trial_pending = false;
        long double deferred_single = 0;
        long double queued_pipeline = std::numeric_limits<long double>::max();
        std::array<bool, pool::max_generation_batch_members + 1> sampled{};
        for (auto& item : std::span(histories_).first(count_))
        {
            if (!item.matches(k, strength, pool::Kind::GenerateGpu, GenerationOutput::Contributions)) continue;
            auto const active = current(item.peer.worker);
            bool const busy = active->in_flight >= item.slots;
            if (!busy && item.deferred_joint) deferred_single = std::max(deferred_single, item.independent_cost(1));
            auto const& rate = item.pipeline_rate();
            if (rate.samples && std::pair(busy, rate.service) < pipeline)
            { pipeline = {busy, rate.service}; pipeline_worker = &item; }
            if (auto const wait = active->remaining_ns(now); busy && rate.samples == 3 && wait > 0)
                queued_pipeline = std::min(queued_pipeline, rate.service + wait / maximum_members);
            measured_pipeline |= item.independent.samples == 3;
            trial_pending |= item.joint_trial && now < item.trial_until;
            for (unsigned n = 2; n <= maximum_members; ++n) sampled[n] |= item.rates[n].samples != 0;
            auto const members = item.best_joint(maximum_members);
            if (!members) continue;
            auto const rank = std::pair(busy, item.rates[members].service);
            if (rank < joint) { joint = rank; joint_members = members; encoder = &item; }
        }
        if (!measured_pipeline) return 0;
        // Probe a pair first unless independent destinations can each feed
        // a whole pipeline. Destinations share each outstanding trial.
        if (!trial_pending && (!destination_batch || destination_batch == maximum_members))
        {
            auto const overlap = std::chrono::duration<long double, std::nano>(other_work_until - now).count();
            auto unmeasured = [&](unsigned n)
            {
                // An unpriced joint encoding occupies the selected worker for
                // the whole batch. Keep a measured pipeline at the end of a fill.
                auto const independent = pipeline.second * n;
                return !sampled[n] && deferred_single <= independent &&
                    (other_work_until == Clock::time_point{} || independent <= overlap);
            };
            unsigned trial = 0;
            if (!destination_batch && !pipeline.first && unmeasured(2)) trial = 2;
            else if (!pipeline.first && unmeasured(maximum_members)) trial = maximum_members;
            else if (!destination_batch && encoder && !joint.first && encoder->plan.batch > 1 && encoder->plan.batch < maximum_members &&
                unmeasured(encoder->plan.batch)) trial = encoder->plan.batch;
            if (trial)
            {
                pipeline_worker->joint_trial = trial; pipeline_worker->trial_until = now + lifetime_;
                return trial;
            }
        }
        // An independent request can still use the free GPU. Keep that
        // choice open when the busy pipeline can deliver the batch sooner.
        if (queued_pipeline < joint.second) return 0;
        return joint < pipeline ? joint_members : 0;
    }
    bool defer_queued_joint(uint8_t k, uint8_t strength, unsigned count, Clock::time_point now = Clock::now())
    {
        retire(now);
        bool trial = false, available = false;
        for (auto const& item : std::span(histories_).first(count_))
        {
            if (!item.matches(k, strength, pool::Kind::GenerateGpu, GenerationOutput::Contributions)) continue;
            trial |= item.joint_trial == count && now < item.trial_until;
            available |= item.independent.samples == 3 && current(item.peer.worker)->in_flight < item.slots;
        }
        // Keep the trial's existing expiry. Repeated unstarted probes would
        // delay every destination while the same joint encoder is occupied.
        return trial && available;
    }
    unsigned repartition_contributions(WorkerTaskObservation const& task, Clock::time_point now = Clock::now(),
                                       Clock::time_point other_work_until = {}, Clock::time_point deadline = Clock::time_point::max())
    {
        if (task.kind != pool::Kind::GenerateGpu || task.generation_output != GenerationOutput::Contributions || task.work_units < 2 ||
            task.work_units > pool::max_generation_batch_members || !valid(task, {})) return 0;
        retire(now);
        auto const active = current(text<64>(task.worker_identity));
        if (active == peers_.begin() + peer_count_ || active->peer.instance != text<64>(task.worker_instance)) return 0;
        auto selected = find(task, active->peer);
        // Offers can change between sizing and assignment. Split a wide
        // first lease before sending plot IDs if a priced GPU already serves
        // this shape. The two new requests keep their original deadline.
        if (needs_first_member(task, now)) return 1;
        if (selected == histories_.begin() + count_) return 0;
        unsigned const count = unsigned(task.work_units);
        auto const& joint = selected->rates[count];
        auto const single = selected->independent_cost(1), pipeline = selected->pipeline_rate().service;
        // Price a first joint trial as one member. A route first observed
        // in an independent batch already has a per-member delivery cost.
        long double best = task.independent_members ? pipeline * count : joint.samples ? joint.service * count : single;
        if (!best) return 0;
        if (task.independent_members && deadline != Clock::time_point::max())
        {
            auto const left = std::max(0.L, std::chrono::duration<long double, std::nano>(deadline - now).count());
            if (best > left) return std::max(1u, unsigned(left / pipeline));
        }
        auto const overlap = now < other_work_until ? std::chrono::duration<long double, std::nano>(other_work_until - now).count() : 0.L;
        if (task.independent_members && best <= overlap) return 0;
        auto const wire = *std::min_element(selected->member_transfer_ns.begin(), selected->member_transfer_ns.end());
        if (task.independent_members && wire &&
            (other_work_until != Clock::time_point{} || selected->independent_width < count))
        {
            // A second GPU may finish a member before this link can even
            // transfer one. Only bundle the members whose transfer fits the
            // independent work. A singleton can still learn a faster link.
            if (overlap < static_cast<long double>(wire) * count &&
                std::any_of(histories_.begin(), histories_.begin() + count_, [&](auto const& other)
                {
                    auto const& rate = other.pipeline_rate();
                    return other.peer.worker != selected->peer.worker && other.matches(task.k, task.strength, task.kind, task.generation_output) &&
                        rate.samples && rate.service < wire;
                })) return std::max(1u, unsigned(overlap / wire));
        }
        unsigned first = 0;
        for (auto const& other : std::span(histories_).first(count_))
        {
            if (other.peer.worker == selected->peer.worker || !other.matches(task.k, task.strength, task.kind, task.generation_output) ||
                other.independent.samples < 3) continue;
            auto const peer = current(other.peer.worker);
            bool const busy = peer->in_flight >= other.slots;
            auto const wait = busy ? peer->remaining_ns(now) : 0;
            if (busy && !wait) continue;
            if (!task.independent_members)
            {
                if (wait + other.independent.service * count < best) { first = count; break; }
                continue;
            }
            // A wide independent request can also land on a slower GPU.
            // Give the two routes disjoint work when that finishes earlier.
            if (other.independent.service >= pipeline) continue;
            for (unsigned n = 1; n < count; ++n)
            {
                auto const finish = std::max(selected->independent_cost(n), wait + other.independent_cost(count - n));
                if (finish < best) { best = finish; first = n; }
            }
        }
        if (first && !task.independent_members)
        {
            if (!joint.samples) selected->deferred_joint = true;
            for (auto& item : std::span(histories_).first(count_))
                if (item.matches(task.k, task.strength, task.kind, task.generation_output) && item.joint_trial == task.work_units)
                    item.joint_trial = 0;
        }
        return first;
    }
    bool useful_packed_singleton(uint8_t k, uint8_t strength, pool::Kind kind, unsigned width, unsigned receivers,
                                 Clock::time_point now, Clock::time_point other_work_until, std::shared_ptr<void>& reservation)
    {
        if (other_work_until <= now || width < 2 || width > pool::max_generation_batch_members ||
            !roster_ || !roster_->complete || roster_k_ != k || roster_strength_ != strength) return false;
        retire(now);
        auto const horizon = std::chrono::duration<long double, std::nano>(other_work_until - now).count();
        std::array<History const*, maximum> workers{};
        std::array<unsigned, maximum> slots{};
        std::array<Route, maximum> routes{};
        size_t count = 0, entries = 0, spare = maximum;
        long double earliest = std::numeric_limits<long double>::max(), singleton = earliest;
        for (auto const& item : std::span(histories_).first(count_))
        {
            if (!item.matches(k, strength, kind, GenerationOutput::Packed)) continue;
            auto const supported = packed_members(item, width);
            if (!supported) continue;
            auto const& rate = item.packed_rate(supported, 1);
            if (!rate.samples) continue;
            size_t worker = 0;
            while (worker < count && workers[worker]->peer.worker != item.peer.worker) ++worker;
            if (worker == count) workers[count++] = &item;
            slots[worker] = std::max(slots[worker], item.slots);
            auto const peer = current(item.peer.worker);
            auto const& one = item.rates[1];
            auto const& full = item.rates[width];
            auto const& rest = item.rates[width - 1];
            bool const idle = peer->in_flight < item.slots;
            // Divert an ID only if the busy route has actually delivered the
            // shorter packed shape sooner. Compare the spare's actual singleton.
            if (!idle && supported == width && peer->remaining_ns(now) && full.samples && rest.samples &&
                (width - 1) * rest.service < width * full.service)
                earliest = std::min(earliest, peer->remaining_ns(now) + width * full.service);
            if (idle && one.samples && one.service < singleton && peer->packed_singleton.expired())
            { singleton = one.service; spare = worker; }
            auto const& delivery = idle && one.samples ? one : rate;
            routes[entries++] = {1 / delivery.service, delivery.link / delivery.service, item.slots, worker, item.ingress};
        }
        if (count != roster_->routes.size() || spare == maximum || earliest >= singleton || singleton > horizon) return false;
        // A second receiver must add a whole delivery in the independent
        // interval after accounting for each worker's slots and shared ingress.
        auto const fleet = std::span(routes).first(entries);
        auto const with = throughput(fleet, slots, receivers);
        --slots[spare];
        auto const without = throughput(fleet, slots, receivers);
        if ((with - without) * horizon < 1 - 8 * std::numeric_limits<long double>::epsilon()) return false;
        // Several destination threads can size work before the first acquires its
        // lease. Reserve this one sizing decision until that singleton finishes.
        reservation = std::make_shared<char>();
        current(workers[spare]->peer.worker)->packed_singleton = reservation;
        return true;
    }
    bool packed_before_singletons(uint8_t k, uint8_t strength, pool::Kind kind, unsigned width,
                                  WorkerPackedRoute& batch_route, Clock::time_point now = Clock::now(), bool independent = false)
    {
        if (width < 2 || width > pool::max_generation_batch_members || !roster_ || !roster_->complete ||
            roster_k_ != k || roster_strength_ != strength || roster_->routes.size() < 2) return false;
        retire(now);
        long double finish = std::numeric_limits<long double>::max();
        History const* batch = nullptr;
        auto cost = [independent](History const& item, unsigned n)
        { return independent ? item.packed_delivery_ns[n] : n * item.rates[n].service; };
        for (auto const& item : std::span(histories_).first(count_))
        {
            if (!item.matches(k, strength, kind, GenerationOutput::Packed) || item.slots != 1 ||
                packed_members(item, width) != width || !cost(item, width) ||
                (cost(item, 1) && cost(item, width) >= width * cost(item, 1))) continue;
            auto const active = current(item.peer.worker);
            auto const wait = active->remaining_ns(now);
            if (active->in_flight && !wait) continue;
            auto const end = wait + cost(item, width);
            if (end < finish) { finish = end; batch = &item; }
        }
        if (!batch) return false;
        unsigned measured = 1;
        // Even if every other eligible backend were idle now, each would
        // deliver its first member after this measured whole batch.
        for (auto const& item : std::span(histories_).first(count_))
            if (&item != batch && item.matches(k, strength, kind, GenerationOutput::Packed))
            {
                auto const singleton = cost(item, 1);
                if (!singleton && independent) continue;
                if (!singleton || singleton <= finish) return false;
                ++measured;
            }
        if (!independent && measured != offered_backends(kind)) return false;
        batch_route = {*offered_route(batch->peer.worker), batch->kind};
        return true;
    }
    bool try_packed_width(uint8_t k, uint8_t strength, pool::Kind kind, unsigned width, WorkerPackedRoute& route,
        Clock::time_point now, Clock::time_point funded_until)
    {
        if (kind == pool::Kind::GenerateCpu || width < 2 || width > pool::max_generation_batch_members || funded_until <= now || !packed_trial_.expired() ||
            !roster_ || !roster_->complete || roster_k_ != k || roster_strength_ != strength) return false;
        retire(now);
        using Nanoseconds = std::chrono::duration<long double, std::nano>;
        long double horizon = Nanoseconds(funded_until - now).count(), finish = horizon, service = 0;
        History const* batch = nullptr;
        uint64_t host_bytes = 0;
        auto const history = std::span(histories_).first(count_);
        for (auto const& item : history)
        {
            if (!item.matches(k, strength, pool::Kind::GenerateGpu, GenerationOutput::Packed) || item.slots != 1 ||
                !item.packed_delivery_ns[1] || item.packed_delivery_ns[width]) continue;
            auto const* offered = offered_route(item.peer.worker);
            if (!offered || !same_route(item.peer, *offered) ||
                packed_roster_->routes[offered - roster_->routes.data()].gpu_packed_batch.value_or(0) < width) continue;
            auto const active = current(item.peer.worker);
            auto const wait = active->remaining_ns(now);
            auto const& single = item.packed_grants[1];
            if (!single.cpu_threads || !single.gpu_bytes || (active->in_flight && !wait)) continue;
            // Bound a first batch by serial deliveries of the measured smaller shapes.
            auto delivery = [&](unsigned n) { return std::max(item.packed_delivery_ns[n], n * item.rates[n].service); };
            std::array<long double, pool::max_generation_batch_members + 1> cost{}, smaller{};
            uint64_t expected_host = 0;
            for (unsigned n = 2; n < width; ++n)
            {
                auto const& grant = item.packed_grants[n];
                if (!item.packed_delivery_ns[n] || grant.cpu_threads != single.cpu_threads || grant.gpu_bytes != single.gpu_bytes ||
                    grant.slots != single.slots || grant.host_bytes < single.host_bytes) continue;
                // A signed generation profile only adds retained host bytes as width grows.
                auto const extra = grant.host_bytes - single.host_bytes;
                auto const per_member = extra / (n - 1);
                if (extra % (n - 1) || per_member > (UINT64_MAX - single.host_bytes) / (width - 1)) continue;
                auto const full_host = single.host_bytes + per_member * (width - 1);
                if (expected_host && expected_host != full_host) continue;
                expected_host = full_host; smaller[n] = delivery(n);
            }
            for (unsigned n = 1; n <= width; ++n)
            {
                cost[n] = n * delivery(1);
                for (unsigned m = 2; m <= n && m < width; ++m)
                    if (smaller[m]) cost[n] = std::min(cost[n], cost[n - m] + smaller[m]);
            }
            if (wait + cost[width] < finish)
            { batch = &item; finish = wait + cost[width]; service = cost[width]; host_bytes = expected_host; }
        }
        if (!batch) return false;
        std::vector<WorkerPackedRoute::Trial::SlowRoute> slow_routes;
        slow_routes.reserve(roster_->routes.size());
        auto expires = funded_until;
        long double slow_wire = horizon;
        for (auto const& offered : roster_->routes)
            for (auto backend : {pool::Kind::GenerateGpu, pool::Kind::GenerateCpu})
            {
                auto const slots = backend == pool::Kind::GenerateGpu ? offered.gpu_slots : offered.cpu_slots;
                if (!slots || (kind != pool::Kind::GenerateAny && kind != backend)) continue;
                auto const worker = text<64>(offered.identity);
                if (worker == batch->peer.worker && backend == batch->kind) continue;
                auto const item = std::find_if(history.begin(), history.end(), [&](History const& other)
                { return other.matches(k, strength, backend, GenerationOutput::Packed) && other.peer.worker == worker && same_route(other.peer, offered); });
                if (item != history.end())
                {
                    auto const singleton = item->rates[1].service;
                    if (!singleton || singleton <= finish || (item->packed_delivery_ns[1] && item->packed_delivery_ns[1] <= finish)) return false;
                    horizon = std::min(horizon, singleton);
                    if (item->packed_delivery_ns[1]) horizon = std::min(horizon, item->packed_delivery_ns[1]);
                    continue;
                }
                // A truly unknown slot keeps the opportunity for an ordinary singleton.
                auto const active = current(worker);
                if (backend != pool::Kind::GenerateGpu || slots != 1 || active == peers_.begin() + peer_count_ ||
                    !same_route(active->peer, offered)) return false;
                auto const& feedback = active->transfer_trials[size_t(GenerationOutput::Packed)];
                if (feedback.until <= now || feedback.k != k || feedback.strength != strength || !feedback.path.front() ||
                    feedback.timing.whole_wire_ns <= finish) return false;
                auto const wire = static_cast<long double>(feedback.timing.whole_wire_ns);
                slow_wire = slow_routes.empty() ? wire : std::min(slow_wire, wire);
                horizon = std::min(horizon, wire);
                expires = std::min(expires, feedback.until);
                slow_routes.push_back({offered.identity, {feedback.path.data(), feedback.path.size()}, feedback.until});
            }
        if (slow_routes.empty() || expires <= now + std::chrono::ceil<Clock::duration>(Nanoseconds(finish - service))) return false;
        auto const start_by = std::min(expires, now + std::chrono::floor<Clock::duration>(Nanoseconds(horizon - service)));
        route = {*offered_route(batch->peer.worker), batch->kind};
        route.trial = std::make_shared<WorkerPackedRoute::Trial>(WorkerPackedRoute::Trial{
            width, start_by, roster_, std::move(slow_routes), service, slow_wire, batch->packed_grants[1], host_bytes});
        packed_trial_ = route.trial;
        return true;
    }
    bool packed_trial_current(WorkerPackedRoute::Trial const& trial, uint8_t k, uint8_t strength, Clock::time_point now)
    {
        if (now >= trial.start_by || trial.roster != roster_ || roster_k_ != k || roster_strength_ != strength) return false;
        return std::all_of(trial.slow_routes.begin(), trial.slow_routes.end(), [&](auto const& route)
        {
            auto const at = current(text<64>(route.worker));
            if (at == peers_.begin() + peer_count_) return false;
            auto const& feedback = at->transfer_trials[size_t(GenerationOutput::Packed)];
            return feedback.until == route.expires && std::ranges::equal(feedback.path, route.path);
        });
    }
    unsigned dispatch_width(uint8_t k, uint8_t strength, pool::Kind kind, GenerationOutput output, unsigned ready, unsigned destinations,
                            unsigned offered, unsigned limit, unsigned fallback, Clock::time_point now = Clock::now(),
                            unsigned independent_width = 0, WorkerPackedRoute* batch_route = nullptr, bool independent_packed = false)
    {
        retire(now);
        bool const packed = output == GenerationOutput::Packed;
        auto rates = [this, packed, limit](History const& item) -> History::Rate const&
        {
            if (packed) return item.packed_rate(packed_members(item, limit), 1);
            return item.pipeline_rate();
        };
        std::array<History const*, maximum> peers{};
        size_t count = 0;
        for (auto const& item : std::span(histories_).first(count_))
        {
            if (!item.matches(k, strength, kind, output) ||
                item.independent_width < independent_width || !rates(item).samples) continue;
            auto const end = peers.begin() + count;
            auto at = std::find_if(peers.begin(), end, [&](auto peer) { return peer->peer.worker == item.peer.worker; });
            if (at == end) peers[count++] = &item;
            else if (rates(item).service < rates(**at).service) *at = &item;
        }
        unsigned slots = 0;
        long double throughput = 0, fastest = 0, available = 0;
        long double next_rate = 0, next_finish = std::numeric_limits<long double>::max();
        long double uncertain_singleton = std::numeric_limits<long double>::max();
        History const* idle = nullptr;
        History const* next = nullptr;
        bool known = true;
        for (auto peer : std::span(peers).first(count))
        {
            auto const& item = *peer;
            auto const& rate = rates(item);
            slots += item.slots; throughput += item.slots / rate.service;
            if (!fastest || rate.service < fastest) fastest = rate.service;
            auto const active = current(item.peer.worker);
            if (active->in_flight < item.slots)
            { if (!available || rate.service < available) { available = rate.service; idle = peer; } }
            else
            {
                auto const wait = active->remaining_ns(now);
                if (!wait)
                {
                    known = false;
                    auto const& one = item.rates[1];
                    uncertain_singleton = std::min(uncertain_singleton, one.samples ? one.service : 0.L);
                }
                else if (auto const finish = wait + rate.service; finish < next_finish)
                { next_finish = finish; next_rate = rate.service; next = peer; }
            }
        }
        // A new single-slot grant can overlap acknowledgement of its predecessor.
        // Even immediate release on that unclocked route would still cost its
        // measured singleton before it could complete a new member.
        bool const earlier_batch = !known && packed && batch_route && slots < offered && next &&
            next_finish - next_rate + std::min(ready, limit) * next_rate < uncertain_singleton;
        bool const queue = (known || earlier_batch) && (!available || (packed && destinations > slots && next_finish < available));
        auto const* selected = queue ? next : idle;
        bool occupied_first = false;
        if (packed && batch_route && selected && slots < offered && roster_ && roster_->complete &&
            roster_k_ == k && roster_strength_ == strength)
        {
            auto const width = packed_members(*selected, std::min(ready, limit));
            auto const finish = rates(*selected).service * width + (queue ? next_finish - next_rate : 0);
            if (roster_->routes.size() == count + (offered - slots))
            {
                unsigned occupied = 0;
                for (auto const& route : roster_->routes)
                {
                    if (std::any_of(peers.begin(), peers.begin() + count, [&](auto const* peer)
                        { return peer->peer.worker == text<64>(route.identity) && same_route(peer->peer, route); })) continue;
                    auto at = current(text<64>(route.identity));
                    if (at == peers_.begin() + peer_count_ || !same_route(at->peer, route) || at->in_flight != 1 ||
                        std::max(route.cpu_slots, route.gpu_slots) != 1 || at->packed_since == Clock::time_point{} ||
                        at->packed_k != k || at->packed_strength != strength ||
                        (kind != pool::Kind::GenerateAny && at->packed_kind != kind) ||
                        std::chrono::duration<long double, std::nano>(now - at->packed_since).count() <= finish) break;
                    ++occupied;
                }
                // Only the unpriced slots need a lower bound from their first
                // transfer. Continue sizing across all remaining measured routes.
                occupied_first = slots + occupied == offered;
            }
        }
        // Another packed destination can supply a singleton to the idle route.
        // Size this batch for the busy worker if it can deliver first.
        if (queue) available = next_rate;
        // Keep the caller's ordinary width until the route set and the
        // worker likely to accept more work have both been measured.
        if ((slots != offered && !occupied_first) || !available) return fallback;
        // Give the next free worker its share of ready work, bounded by the
        // time the fastest route needs for one full lease.
        long double const horizon = std::min(std::min(ready, limit) * fastest,
            static_cast<long double>(ready) * std::max(1u, destinations) / throughput);
        auto width = std::clamp(unsigned(std::ceil(horizon / available)), 1u, std::min(ready, limit));
        if (packed && selected) width = std::max(1u, packed_members(*selected, width));
        if (width > 1 && occupied_first) *batch_route = {*offered_route(selected->peer.worker), selected->kind};
        else if (independent_packed && width > 1 && batch_route && selected && selected->slots == 1 && count > 1 &&
            roster_ && roster_->complete && roster_k_ == k && roster_strength_ == strength)
        {
            auto const single = selected->packed_delivery_ns[1], whole = selected->packed_delivery_ns[width];
            auto const service = whole ? whole : width * single;
            auto const finish = service + (queue ? next_finish - next_rate : 0);
            // Keep a batch on the route used to size it when even its ordinary
            // singletons can finish before a competing worker's first member.
            unsigned measured = 0;
            for (auto const& other : std::span(histories_).first(count_))
                if (other.matches(k, strength, kind, output) && (&other == selected || other.packed_delivery_ns[1] > finish)) ++measured;
            if (service && measured == offered_backends(kind))
            {
                *batch_route = {*offered_route(selected->peer.worker), selected->kind};
                // A first trial keeps the independent horizon. Only an actual
                // exact-width receipt can take the broker's finite preference.
                if (whole && (!single || whole < width * single)) batch_route->paid_width = width;
            }
        }
        return width;
    }
    Plan suggested(uint8_t k, uint8_t strength, pool::Kind kind, GenerationOutput output, Clock::time_point now = Clock::now())
    {
        retire(now);
        std::array<unsigned, maximum> batches{}, concurrency{};
        std::array<History const*, maximum> representatives{}; size_t count = 0;
        for (size_t i = 0; i < count_; ++i)
        {
            auto const& item = histories_[i];
            if (!item.matches(k, strength, kind, output)) continue;
            size_t at = 0;
            while (at < count && representatives[at]->peer.worker != item.peer.worker) ++at;
            if (at == count) { representatives[count] = &item; ++count; }
            // GenerateAny may have CPU and GPU samples for the same peer.
            // Count that worker once, using its less constrained backend.
            batches[at] = std::max(batches[at], item.plan.batch);
            concurrency[at] = std::max(concurrency[at], item.plan.concurrency);
        }
        if (!count) return {};
        // The worker is unknown before leasing. Use a representative active
        // route, so a slow minority or a departed worker cannot pin the fleet.
        std::sort(batches.begin(), batches.begin() + count); std::sort(concurrency.begin(), concurrency.begin() + count);
        return {batches[count / 2], concurrency[count / 2]};
    }
private:
    struct Route { long double rate, wire; unsigned slots; size_t worker; uint32_t ingress; };
    struct Load { long double rate = 0, wire = 0, lanes = 0; };
    // Mix two feasible allocations when the optimum time-shares a worker.
    // At a given price each maximizer bounds what is achievable within the
    // budget. Return the feasible mix if the planning bound is exhausted.
    template<class Allocate, class Value> static Load limited(long double budget, long double Load::*resource,
                                                              Allocate allocate, Value value)
    {
        auto over = allocate(0); if (over.*resource <= budget) return over;
        Load under, feasible;
        for (size_t iteration = 0; iteration < maximum; ++iteration)
        {
            auto const gap = over.*resource - under.*resource;
            auto const part = (budget - under.*resource) / gap;
            auto mix = [&](long double Load::*field) { return under.*field + part * (over.*field - under.*field); };
            feasible = {mix(&Load::rate), mix(&Load::wire), mix(&Load::lanes)};
            auto const price = (value(over) - value(under)) / gap;
            auto const next = allocate(price);
            if (next.*resource == budget) return next;
            auto const bound = value(next) + price * (budget - next.*resource);
            auto& side = next.*resource > budget ? over : under;
            if (bound <= value(feasible) * (1 + 4 * std::numeric_limits<long double>::epsilon()) ||
                (next.*resource == side.*resource && value(next) <= value(side))) break;
            side = next;
        }
        return feasible;
    }
    static long double throughput(std::span<Route const> routes, std::array<unsigned, maximum> const& worker_slots, unsigned limit)
    {
        std::array<uint32_t, maximum> ingress{}; size_t groups = 0;
        for (auto const& route : routes)
        {
            if (!route.wire && !route.ingress) continue;
            // An unresolved route might share any of the confirmed physical
            // adapters. Retain the shared-link bound in that case.
            if (!route.ingress) { groups = 0; break; }
            if (std::find(ingress.begin(), ingress.begin() + groups, route.ingress) == ingress.begin() + groups)
                ingress[groups++] = route.ingress;
        }
        auto on_link = [&](uint32_t link, long double receiver_price)
        {
            auto allocate = [&](long double wire_price)
            {
                std::array<std::pair<long double, size_t>, maximum> order;
                size_t size = 0;
                for (size_t i = 0; i < routes.size(); ++i)
                {
                    auto const& route = routes[i];
                    // Zero-wire local routes need only the global receiver
                    // budget. Include them once, with the first link.
                    if (groups > 1 && link != (route.ingress ? route.ingress : ingress[0])) continue;
                    order[size++] = {route.rate - receiver_price - wire_price * route.wire, i};
                }
                std::sort(order.begin(), order.begin() + size, std::greater<>());
                Load load; unsigned room = limit; auto available = worker_slots;
                for (auto const& [value, i] : std::span(order).first(size))
                {
                    if (!room || value <= 0) break;
                    auto const& route = routes[i]; auto& slots = available[route.worker];
                    auto const count = std::min({room, slots, route.slots}); room -= count; slots -= count;
                    load.rate += count * route.rate; load.wire += count * route.wire; load.lanes += count;
                }
                return load;
            };
            return limited(1, &Load::wire, allocate, [&](Load const& load) { return load.rate - receiver_price * load.lanes; });
        };
        if (groups < 2) return on_link(0, 0).rate;
        auto all_links = [&](long double receiver_price)
        {
            Load total;
            for (auto link : std::span(ingress).first(groups))
            { auto const load = on_link(link, receiver_price); total.rate += load.rate; total.lanes += load.lanes; }
            return total;
        };
        return limited(limit, &Load::lanes, all_links, [](Load const& load) { return load.rate; }).rate;
    }
    // Fixed protocol-sized keys keep the history entirely inside the client's
    // sizeof(Impl) memory reservation, including its replacement path.
    struct Peer
    {
        std::array<char, 64> worker{}, instance{};
        std::array<char, 253> host{}, server_name{};
        uint16_t port = 0;
        bool local = false;
        bool operator==(Peer const&) const = default;
    };
    struct History
    {
        struct Rate
        {
            long double service = 0, link = 0;
            unsigned samples = 0;
            long double wire_bytes = 0;
            void add(WorkerTaskObservation const& task)
            {
                auto const& t = task.generation;
                samples = std::min(samples + 1, 3u);
                auto update = [&](long double& rate, long double ns)
                { rate += (ns / task.work_units - rate) / samples; };
                if (task.local_direct)
                {
                    // The sink runs inside the local worker call. Its whole
                    // observed service occupies the slot without using a link.
                    update(service, static_cast<long double>(task.execution_ns) + task.transfer_ns);
                    return;
                }
                update(service, task.connect_ns + std::max(static_cast<long double>(t.worker_ns) + t.send_ns,
                    static_cast<long double>(t.receiver_ns) + t.frame_wait_ns));
                // Prefer time in actual reads. Synchronous receiver callbacks
                // can occupy a sender even when the link has room.
                update(link, std::min(t.send_ns, t.frame_read_ns ? t.frame_read_ns : t.frame_wait_ns));
                update(wire_bytes, task.output_bytes);
            }
        };
        Peer peer;
        pool::Kind kind = pool::Kind::GenerateCpu;
        uint8_t k = 0, strength = 0;
        GenerationOutput output = GenerationOutput::Packed;
        Plan plan;
        uint64_t sequence = 0;
        Clock::time_point seen{};
        int direction = 0;
        unsigned votes = 0, slots = 1;
        uint32_t ingress = 0;
        unsigned joint_trial = 0, independent_width = 0;
        Clock::time_point trial_until{};
        bool offered = true, delivered = false, delivered_contribution = false, deferred_joint = false;
        std::array<Rate, pool::max_generation_batch_members + 1> rates{};
        std::array<uint64_t, pool::max_generation_batch_members + 1> elapsed_ns{};
        std::array<long double, pool::max_generation_batch_members + 1> packed_delivery_ns{};
        std::array<pool::Resources, pool::max_generation_batch_members + 1> packed_grants{};
        struct PackedReceipt
        {
            Clock::time_point seen;
            long double delivery_ns;
            pool::Resources grant;
            uint64_t width, wire_ns;
        };
        std::array<PackedReceipt, 8> packed_receipts{};
        std::array<char, 64> packed_path{};
        size_t next_packed_receipt = 0;
        long double packed_duration(uint64_t width, pool::Resources const& grant, Clock::time_point since, bool lower = false) const
        {
            long double duration = 0;
            for (auto const& receipt : packed_receipts)
                if (receipt.width == width && receipt.grant == grant && receipt.seen > since)
                    duration = lower && duration ? std::min(duration, receipt.delivery_ns) : std::max(duration, receipt.delivery_ns);
            return duration;
        }
        long double packed_duty(pool::Resources const& grant, Clock::time_point since) const
        {
            long double duty = 0;
            for (auto const& receipt : packed_receipts)
                if (receipt.width == 1 && receipt.grant == grant && receipt.seen > since && receipt.delivery_ns > 0 &&
                    receipt.wire_ns <= receipt.delivery_ns)
                    duty = std::max(duty, receipt.wire_ns / receipt.delivery_ns);
            return duty;
        }
        Rate independent;
        struct Prior : Rate { Clock::time_point until{}; unsigned dated_samples = 0; uint64_t oldest_utc = 0; };
        std::array<Prior, pool::max_generation_batch_members + 1> prior{}, independent_prior{};
        std::array<uint64_t, 3> member_transfer_ns{};
        bool matches(uint8_t size, uint8_t compression, pool::Kind requested, GenerationOutput expected) const
        { return offered && k == size && strength == compression && output == expected && (requested == pool::Kind::GenerateAny || kind == requested); }
        Rate const& pipeline_rate() const { return independent.samples ? independent : rates[1]; }
        Rate const& packed_rate(unsigned width, unsigned samples) const
        { return width < rates.size() && rates[width].samples >= samples ? rates[width] : rates[0]; }
        long double independent_cost(unsigned n) const
        { return n == 1 && rates[1].samples ? rates[1].service : n * pipeline_rate().service; }
        unsigned best_joint(unsigned maximum_members, unsigned minimum_samples = 1) const
        {
            // An individual delivery needs its own measured baseline before
            // it can displace an independently pipelined batch.
            unsigned best = rates[1].samples == 3 ? 1 : 0;
            for (unsigned n = 2; n < rates.size() && n <= maximum_members; ++n)
                if (rates[n].samples >= minimum_samples && (!best || rates[n].service < rates[best].service)) best = n;
            return best;
        }
        Rate const& estimate_rate(unsigned batch, unsigned minimum_samples) const
        {
            if (output == GenerationOutput::Packed) return packed_rate(batch, minimum_samples);
            // A fresh group is published as a complete stream of this width.
            if (output == GenerationOutput::Fresh) return rates[batch < rates.size() ? batch : 0];
            auto const& joint = rates[std::max(1u, best_joint(batch, minimum_samples))];
            auto const& single = rates[1];
            auto const& ordinary = single.samples >= minimum_samples && single.service < joint.service ? single : joint;
            if (batch > 1 && independent.samples >= minimum_samples &&
                (ordinary.samples < minimum_samples || independent.service < ordinary.service)) return independent;
            return ordinary;
        }
    };
    void calibrate(History& item, WorkerTaskObservation const& task, Clock::time_point now)
    {
        auto& prior = (task.independent_members ? item.independent_prior : item.prior)[task.work_units];
        prior = {};
        if (!item.offered || !roster_ || roster_k_ != task.k || roster_strength_ != task.strength ||
            !task.ingress_interface || !task.generation.frame_read_ns || !task.generation.send_ns) return;
        auto const* route = offered_route(item.peer.worker);
        if (!route || !same_route(item.peer, *route) || route->host.empty() ||
            (task.kind == pool::Kind::GenerateGpu && route->gpu_identity.empty())) return;
        auto const compute = task.generation.worker_ns / task.work_units;
        auto const wire = std::min(task.generation.frame_read_ns, task.generation.send_ns) / task.work_units;
        if (!compute || !wire) return;
        try
        {
            auto const saved = calibration_(task, *route, compute, wire);
            if (saved.remaining <= std::chrono::seconds::zero() || saved.samples < 2 || !saved.oldest_utc ||
                !saved.compute_low || !saved.wire_low ||
                compute < saved.compute_low || compute > saved.compute_high ||
                wire < saved.wire_low || wire > saved.wire_high) return;
            prior.add(task);
            // Charge the current sink and setup once. Only worker execution
            // and measured physical ingress carry a dated upper observation.
            prior.service = std::max(prior.service, static_cast<long double>(task.connect_ns) / task.work_units +
                static_cast<long double>(saved.compute_high) + saved.wire_high);
            prior.link = saved.wire_high;
            prior.samples = 3;
            prior.until = now + saved.remaining;
            prior.dated_samples = saved.samples; prior.oldest_utc = saved.oldest_utc;
        }
        catch (...) {} // An optional calibration never owns a successful receipt.
    }
    struct ActivePeer
    {
        struct TransferTrial
        {
            Clock::time_point until{};
            long double remaining_ns = 0;
            uint32_t ingress = 0;
            uint8_t k = 0, strength = 0;
            pool::SlowTransferTiming timing;
            pool::Resources grant;
            std::array<char, 64> path{};
        };
        std::array<TransferTrial, 2> transfer_trials{}; // Packed and Contributions.
        std::weak_ptr<void> packed_singleton;
        Peer peer;
        uint64_t first = 0, last = 0, sequence = 0;
        uint64_t ingress_selected = 0;
        uint32_t ingress = 0;
        unsigned in_flight = 0;
        Clock::time_point seen{};
        long double delivery_ns = 0;
        Clock::time_point packed_since{}, packed_recheck_until{};
        uint8_t packed_k = 0, packed_strength = 0;
        unsigned fresh_width = 0;
        pool::Kind packed_kind = pool::Kind::GenerateCpu;
        long double remaining_ns(Clock::time_point now) const
        {
            if (in_flight != 1 || !delivery_ns) return 0;
            auto const elapsed = std::chrono::duration<long double, std::nano>(now - seen).count();
            return std::max(0.L, delivery_ns - elapsed);
        }
    };
    struct FutureTrial
    {
        struct Staged
        {
            Clock::time_point seen;
            Peer peer;
            std::array<char, 64> path;
            pool::Resources grant;
            uint64_t service;
            uint32_t ingress;
            unsigned width;
            uint8_t k, strength;
        };
        std::array<char, 64> worker{}, instance{};
        Clock::time_point attempt{};
        bool seen = false, fresh_seen = false;
        std::optional<Staged> staged;
    };
    FutureTrial* future_trial(std::array<char, 64> const& worker, std::array<char, 64> const& instance)
    {
        auto available = future_trials_.end();
        for (auto at = future_trials_.begin(); at != future_trials_.end(); ++at)
        {
            if (at->worker == worker)
            {
                if (at->instance != instance) *at = {worker, instance};
                return &*at;
            }
            if (available == future_trials_.end() && !at->worker.front()) available = at;
        }
        if (available == future_trials_.end()) return nullptr;
        *available = {worker, instance}; return &*available;
    }
    static bool valid(WorkerTaskObservation const& value, pool::Endpoint const& route)
    {
        return (value.kind == pool::Kind::GenerateCpu || value.kind == pool::Kind::GenerateGpu) &&
            pos2gpu::supported_plot_parameters(value.k, value.strength) && value.work_units &&
            value.generation_output <= GenerationOutput::Fresh &&
            (!value.independent_members || value.generation_output == GenerationOutput::Contributions) &&
            !value.worker_identity.empty() && value.worker_identity.size() <= 64 &&
            !value.worker_instance.empty() && value.worker_instance.size() <= 64 &&
            route.host.size() <= 253 && route.server_name.size() <= 253;
    }
    template<size_t Size> static std::array<char, Size> text(std::string const& value)
    { std::array<char, Size> result{}; std::copy(value.begin(), value.end(), result.begin()); return result; }
    static Peer key(WorkerTaskObservation const& value, pool::Endpoint const& route)
    { return {text<64>(value.worker_identity), text<64>(value.worker_instance), text<253>(route.host),
        text<253>(route.server_name), route.port, value.local_direct}; }
    unsigned offered_backends(pool::Kind kind) const
    {
        unsigned count = 0;
        for (auto const& route : roster_->routes)
        {
            count += bool(route.cpu_slots && kind != pool::Kind::GenerateGpu);
            count += bool(route.gpu_slots && kind != pool::Kind::GenerateCpu);
        }
        return count;
    }
    pool::GenerationRoute const* offered_route(std::array<char, 64> const& worker) const
    {
        for (auto const& route : roster_->routes) if (text<64>(route.identity) == worker) return &route;
        return nullptr;
    }
    static bool same_route(Peer const& peer, pool::GenerationRoute const& route)
    {
        return peer.instance == text<64>(route.instance) && peer.port == route.endpoint.port &&
            peer.host == text<253>(route.endpoint.host) && peer.server_name == text<253>(route.endpoint.server_name);
    }
    unsigned packed_members(History const& item, unsigned wanted) const
    {
        if (!roster_ || item.k != roster_k_ || item.strength != roster_strength_) return wanted;
        auto const* route = offered_route(item.peer.worker);
        if (!route || !same_route(item.peer, *route)) return wanted;
        auto const index = size_t(route - roster_->routes.data());
        return worker_detail::packed_members(packed_roster_->routes[index], item.kind, wanted);
    }
    void apply_offer(History& item) const
    {
        if (!roster_ || item.k != roster_k_ || item.strength != roster_strength_) return;
        auto const* route = offered_route(item.peer.worker);
        if (!route) { item.offered = !roster_->complete; return; }
        auto const slots = item.kind == pool::Kind::GenerateGpu ? route->gpu_slots : route->cpu_slots;
        item.offered = slots && same_route(item.peer, *route);
        if (item.offered) item.slots = std::min(slots, 64u);
    }
    std::array<History, maximum>::iterator find(WorkerTaskObservation const& value, Peer const& peer)
    {
        return std::find_if(histories_.begin(), histories_.begin() + count_, [&](History const& item)
        { return item.peer == peer && item.k == value.k && item.strength == value.strength &&
            item.kind == value.kind && item.output == value.generation_output; });
    }
    std::array<ActivePeer, maximum>::iterator current(std::array<char, 64> const& worker)
    {
        return std::find_if(peers_.begin(), peers_.begin() + peer_count_, [&](ActivePeer const& item)
        { return item.peer.worker == worker; });
    }
    bool accepts(std::array<ActivePeer, maximum>::iterator at, Peer const& peer, uint64_t selection) const
    { return selection && at != peers_.begin() + peer_count_ && at->peer == peer && selection >= at->first && selection <= at->last; }
    template<class Predicate> void erase(Predicate predicate)
    {
        auto end = std::remove_if(histories_.begin(), histories_.begin() + count_, predicate);
        count_ = size_t(end - histories_.begin());
    }
    void retire(Clock::time_point now)
    {
        auto aged = [&](auto const& item)
        {
            if (now - item.seen >= lifetime_) return true;
            if (sequence_ - item.sequence < maximum) return false;
            // Fast peers can complete many tasks during a slow route's first
            // delivery. A matching live offer retains that measurement within
            // the normal time and fixed-size LRU bounds.
            auto const* route = roster_ ? offered_route(item.peer.worker) : nullptr;
            return !route || !same_route(item.peer, *route);
        };
        auto end = std::remove_if(peers_.begin(), peers_.begin() + peer_count_, [&](ActivePeer const& item)
        { return aged(item); });
        peer_count_ = size_t(end - peers_.begin());
        erase([&](History const& item)
        { auto at = current(item.peer.worker); return aged(item) || at == peers_.begin() + peer_count_ || at->peer != item.peer; });
    }
    std::array<History, maximum> histories_{};
    std::array<ActivePeer, maximum> peers_{};
    std::bitset<pool::max_status_page_size> probe_routes_;
    uint64_t probe_revision_ = 0, completed_probe_ = 0;
    Clock::time_point probe_delivered_{};
    std::shared_ptr<pool::GenerationRoster const> roster_, packed_roster_;
    std::weak_ptr<WorkerPackedRoute::Trial const> packed_trial_;
    std::weak_ptr<WorkerFutureRoute::Placement> future_placement_;
    std::array<FutureTrial, maximum> future_trials_{};
    uint8_t roster_k_ = 0, roster_strength_ = 0;
    bool simultaneous_backends_ = false;
    size_t count_ = 0, peer_count_ = 0;
    uint64_t sequence_ = 0, selection_ = 0;
    std::chrono::milliseconds lifetime_;
    WorkerGenerationCalibration calibration_;
};
struct TaskState { uint64_t sequence = 0, next_attempt = 1, touched = 0; };
struct RetryHandle
{
    std::weak_ptr<char> registry;
    std::string session, task_id;
    std::shared_ptr<TaskState> state;
};
// Logical retry ownership and the bounded completed-task cache are separate.
// A caller-held identity pins its state after a failed Connection disappears;
// unrelated completed work can never turn that replay into a new submission.
class TaskRegistry
{
public:
    static constexpr size_t maximum = 4096;
    void reset() { std::lock_guard lock(mutex_); states_.clear(); sequence_ = 0; }
    std::shared_ptr<TaskState> acquire(WorkerTaskIdentity const& identity, std::string const& session)
    {
        std::lock_guard lock(mutex_);
        require(!identity.task_id.empty() && identity.retry_, "compute task requires a retry identity");
        auto& retry = *identity.retry_;
        auto registry = retry.registry.lock();
        require(!registry || registry == lifetime_, "compute retry identity belongs to another live client");
        require(!registry || !retry.state || retry.task_id == identity.task_id, "cannot retarget a compute retry identity");
        auto select = [&](std::shared_ptr<TaskState> const& state)
        {
            if (!state->sequence)
            {
                require(sequence_ < UINT64_MAX, "compute client task sequence exhausted");
                state->sequence = ++sequence_;
            }
            state->touched = sequence_; return state;
        };
        if (registry && retry.session == session && retry.state) return select(retry.state);
        auto key = session + '/' + identity.task_id;
        auto found = states_.find(key);
        if (found == states_.end())
        {
            if (states_.size() == maximum)
            {
                auto oldest = states_.end();
                for (auto it = states_.begin(); it != states_.end(); ++it)
                    if (it->second.use_count() == 1 && (oldest == states_.end() || it->second->touched < oldest->second->touched))
                        oldest = it;
                require(oldest != states_.end(), "too many concurrent compute retry identities");
                states_.erase(oldest);
            }
            found = states_.emplace(std::move(key), std::make_shared<TaskState>()).first;
        }
        retry.registry = lifetime_; retry.session = session; retry.task_id = identity.task_id; retry.state = found->second;
        return select(retry.state);
    }
private:
    std::mutex mutex_;
    std::shared_ptr<char> lifetime_ = std::make_shared<char>();
    uint64_t sequence_ = 0;
    std::unordered_map<std::string, std::shared_ptr<TaskState>> states_;
};
} // namespace worker_detail

WorkerTaskIdentity::WorkerTaskIdentity(std::string task, uint64_t version)
    : task_id(task.empty() ? pool::random_token() : std::move(task)), attempt(version),
      retry_(std::make_shared<worker_detail::RetryHandle>()) {}

struct WorkerPackedRoute::Placement
{
    std::promise<void> grant;
    std::shared_future<void> selected = grant.get_future().share();
    std::once_flag received;
    void release() { std::call_once(received, [&] { grant.set_value(); }); }
};
struct WorkerClient::Impl
{
    WorkerClientConfig config;
    struct Session
    {
        pool::BrokerClient broker;
        std::chrono::milliseconds close_timeout;
        pool::OwnerSession owner;
        std::string retry_id, broker_identity;
        Session(pool::BrokerClient const& client, pool::TlsOptions const& tls) :
            broker(client), close_timeout(control_grace(tls)) {}
        ~Session()
        {
            if (!owner.token.empty()) try { broker.with_deadline(Clock::now() + close_timeout).close_owner(owner); }
            catch (...) { /* The broker can reclaim an abandoned owner. */ }
        }
    };
    struct EnrollmentOwners
    {
        std::timed_mutex sequence;
        std::vector<std::weak_ptr<Session>> sessions;
    };
    struct GenerationPathPass
    {
        // A waiting owner must not pin a superseded roster for each task.
        std::weak_ptr<pool::GenerationRoster const> roster;
        uint64_t revision = 0;
    };
    struct Authority
    {
        pool::OwnerBrokerRoute route;
        pool::BrokerClient broker;
        std::string owner_id;
        bool ephemeral;
        std::shared_ptr<EnrollmentOwners> enrollment;
        std::shared_ptr<Session> session;
        std::mutex paths_mutex;
        std::string paths_session;
        pool::BrokerClient::GenerationPaths generation_paths;
        uint64_t paths_revision = 0;
        bool paths_supported = false;
        std::atomic<bool> reported_slow_transfer{false};
        // Scheduling observations below use authorities_mutex. A live lease
        // keeps its original route, TLS identity and session until cleanup.
        WorkerGenerationCapacity capacity;
        Clock::time_point capacity_until{};
        uint8_t k = 0, strength = 0;
        bool probe_failed = false;
        unsigned pending = 0;
        worker_detail::BrokerGenerationTiming timing;
        Authority(pool::OwnerBrokerRoute value, std::string id, bool automatic, pool::BrokerClient const* shared = nullptr,
            std::shared_ptr<EnrollmentOwners> owners = {}) :
            route(std::move(value)), broker(shared ? shared->for_peer(route.endpoint, route.tls) : pool::BrokerClient(route.endpoint, route.tls)),
            owner_id(std::move(id)), ephemeral(automatic), enrollment(owners ? std::move(owners) : std::make_shared<EnrollmentOwners>()) {}
    };
    std::shared_ptr<Authority> primary;
    std::vector<std::shared_ptr<Authority>> authorities;
    std::map<std::string, std::weak_ptr<EnrollmentOwners>> explicit_owners;
    std::mutex authorities_mutex, authorities_refresh_mutex;
    Clock::time_point next_authorities{};
    std::vector<std::shared_ptr<Authority>> broker_routes()
    {
        if (!config.owner_brokers) return {primary};
        std::unique_lock refresh(authorities_refresh_mutex, std::try_to_lock);
        {
            std::lock_guard lock(authorities_mutex);
            if (!refresh.owns_lock() || Clock::now() < next_authorities) return authorities;
        }
        auto const offers = config.owner_brokers();
        std::vector<std::shared_ptr<Authority>> retired;
        std::unique_lock lock(authorities_mutex);
        next_authorities = Clock::now() + std::chrono::seconds(1);
        std::vector<std::shared_ptr<Authority>> next;
        auto same = [](pool::OwnerBrokerRoute const& a, pool::OwnerBrokerRoute const& b)
        { return a.pool_id == b.pool_id && a.tls.membership_directory == b.tls.membership_directory &&
            (a.endpoint == b.endpoint || (!a.instance.empty() && a.instance == b.instance)); };
        for (auto route : offers)
        {
            if (!route.endpoint.port || route.tls.membership_directory.empty() ||
                std::any_of(next.begin(), next.end(), [&](auto const& peer) { return same(peer->route, route); })) continue;
            if (same(primary->route, route)) { next.push_back(primary); continue; }
            auto found = std::find_if(authorities.begin(), authorities.end(), [&](auto const& peer) { return same(peer->route, route); });
            if (found != authorities.end())
            {
                auto const& previous = **found;
                auto old = std::find_if(offers.begin(), offers.end(), [&](auto const& offer)
                { return same(previous.route, offer) && offer.endpoint == previous.route.endpoint; });
                if (old != offers.end())
                {
                    route = *old;
                    if (previous.probe_failed && !route.instance.empty())
                    {
                        // Try an alternate address. Existing leases retain their route.
                        auto alternate = [&](auto const& offer) { return same(previous.route, offer) && offer.endpoint != previous.route.endpoint; };
                        auto candidate = std::find_if(std::next(old), offers.end(), alternate);
                        if (candidate == offers.end()) candidate = std::find_if(offers.begin(), old, alternate);
                        if (candidate != offers.end() && candidate != old) route = *candidate;
                    }
                }
                if (previous.route.endpoint == route.endpoint) { next.push_back(*found); continue; }
            }
            {
                route.tls.timeout_ms = config.tls.timeout_ms; route.tls.max_frame_bytes = config.tls.max_frame_bytes;
                auto owner = config.owner_id;
                std::shared_ptr<EnrollmentOwners> enrollment;
                if (config.ephemeral_owner) owner = owner.substr(0, 223) + '-' + pool::random_token().substr(0, 32);
                else
                {
                    auto& known = explicit_owners[route.tls.membership_directory];
                    enrollment = known.lock();
                    if (!enrollment) known = enrollment = std::make_shared<EnrollmentOwners>();
                }
                next.push_back(std::make_shared<Authority>(std::move(route), std::move(owner), config.ephemeral_owner,
                    &primary->broker, std::move(enrollment)));
            }
        }
        retired.swap(authorities); authorities = next;
        std::erase_if(explicit_owners, [](auto const& item) { return item.second.expired(); });
        lock.unlock();
        return next;
    }
    struct BrokerReservation
    {
        Impl& client;
        std::shared_ptr<Authority> peer;
        uint64_t revision;
        BrokerReservation(Impl& owner, std::shared_ptr<Authority> route) :
            client(owner), peer(std::move(route)), revision(peer->timing.revision()) {}
        ~BrokerReservation() { std::lock_guard lock(client.authorities_mutex); --peer->pending; }
    };
    // Called under authorities_mutex. Only a broker that advertised this very
    // route can receive its identity or hold work for it.
    static bool offers_preferred(Authority const& peer, pool::Task const& task, pool::GenerationPreference const* preferred)
    {
        auto const now = Clock::now();
        auto const& roster = peer.capacity.roster;
        return preferred && now < preferred->until && peer.k == task.k && peer.strength == task.strength &&
            now < peer.capacity_until && roster && std::any_of(roster->routes.begin(), roster->routes.end(), [&](auto const& route)
            { return route.gpu_slots && route.identity == preferred->identity && route.instance == preferred->instance &&
                route.endpoint == preferred->endpoint; });
    }
    static bool offers_packed_members(Authority const& peer, pool::Task const& task, WorkerPackedRoute const& planned)
    {
        auto const& roster = peer.capacity.roster;
        if (peer.k != task.k || peer.strength != task.strength || Clock::now() >= peer.capacity_until || !roster)
            return true;
        auto const at = std::find_if(roster->routes.begin(), roster->routes.end(), [&](auto const& route)
        {
            return route.identity == planned.route.identity && route.instance == planned.route.instance &&
                route.endpoint == planned.route.endpoint;
        });
        if (at == roster->routes.end()) return !roster->complete;
        auto const slots = planned.kind == pool::Kind::GenerateGpu ? at->gpu_slots : at->cpu_slots;
        return slots && worker_detail::packed_members(*at, planned.kind, unsigned(task.work_units)) == task.work_units;
    }
    static unsigned matching_slots(WorkerGenerationCapacity const& capacity, pool::Task const& task)
    {
        if (task.kind == pool::Kind::Pack) return capacity.availability.codec_available ? std::max(1u, capacity.slots) : 0;
        if (!task.independent_members) return task.work_units <= capacity.batch ? capacity.slots : 0;
        // A formed independent batch needs one capable GPU. Other slots on
        // the same broker can still accept ordinary generation requests.
        auto const& slots = capacity.availability.independent_slots;
        return task.work_units < slots.size() ? slots[task.work_units] : 0;
    }
    std::shared_ptr<BrokerReservation> reserve_broker(pool::Task const& task, std::string const& worker,
        std::vector<std::shared_ptr<Authority>> const& exclude = {}, pool::GenerationPreference const* preferred = nullptr,
        bool strict = false)
    {
        auto routes = broker_routes();
        if (strict && routes.size() != 1) return {};
        std::lock_guard lock(authorities_mutex);
        std::shared_ptr<Authority> best;
        int best_rank = -1;
        long double best_cost = 0;
        auto const now = Clock::now();
        for (auto const& peer : routes)
        {
            if (std::find(exclude.begin(), exclude.end(), peer) != exclude.end()) continue;
            auto const& c = peer->capacity;
            bool const known = peer->k == task.k && peer->strength == task.strength && c.control_ns && now < peer->capacity_until;
            if (!worker.empty() && known && c.roster && c.roster->complete && std::none_of(c.roster->routes.begin(),
                c.roster->routes.end(), [&](auto const& route) { return route.identity == worker; })) continue;
            auto const offered = known ? matching_slots(c, task) : 0;
            bool const fits = offered != 0;
            bool const prefers = fits && offers_preferred(*peer, task, preferred);
            if (strict && !prefers) continue;
            auto const slots = std::max(1u, offered);
            bool const free = fits && peer->pending < slots &&
                (task.kind == pool::Kind::Pack || !c.availability.admission || c.availability.admission->available_slots);
            int const rank = prefers ? (free ? 6 : 5) :
                free ? 4 : fits ? 3 : peer->probe_failed ? 0 : known ? 1 : 2;
            auto const service = peer->timing.service(task, c.control_ns, now);
            long double const cost = (peer->pending + 1.L) / slots * service + c.control_ns;
            if (!best || rank > best_rank || (rank == best_rank && cost < best_cost))
            { best = peer; best_rank = rank; best_cost = cost; }
        }
        if (!best) return {};
        auto held = std::make_shared<BrokerReservation>(*this, best); ++best->pending; return held;
    }
    Budget generation_admission;
    worker_detail::TaskRegistry task_states;
    mutable std::mutex planning_mutex;
    std::weak_ptr<WorkerPublication> publication;
    std::atomic<bool> watching_publication{false};
    std::mutex capacity_refresh_mutex;
    size_t next_capacity_peer = 0;
    worker_detail::GenerationPlanning planning;
    struct CapacityHint
    {
        uint8_t k = 0, strength = 0;
        Clock::time_point expires{};
        WorkerGenerationCapacity value;
        std::array<bool, pool::max_generation_batch_members + 1> unpriced{};
    };
    CapacityHint generation_capacity;
    std::weak_ptr<WorkerPackedRoute::Placement> independent_packed;
    bool unlisted_route(pool::Lease const& lease) const
    {
        auto const& hint = generation_capacity;
        auto const& roster = hint.value.roster;
        return hint.k == lease.task.k && hint.strength == lease.task.strength && roster && roster->complete &&
            std::none_of(roster->routes.begin(), roster->routes.end(), [&](auto const& route)
            { return route.identity == lease.worker_identity && route.instance == lease.worker_instance && route.endpoint == lease.endpoint; });
    }
    WorkerGenerationCapacity capacity(uint8_t k, uint8_t strength, Clock::time_point deadline = Clock::time_point::max(),
                                      pool::Lease const* assigned = nullptr);
    std::optional<WorkerFutureRoute> future_route(uint8_t k, uint8_t strength, unsigned width, GenerationOutput,
        Clock::time_point need_by, WorkerCancellation, WorkerSharedFresh const& = {});
    void apply_future(WorkerTaskOptions& options, uint8_t k, uint8_t strength, WorkerFutureRoute const& route,
        WorkerCancellation& cancel)
    {
        auto const now = Clock::now();
        std::lock_guard lock(planning_mutex);
        if (options.publication || !planning.future_current(route, k, strength, now) || route.placement->used.exchange(true))
            throw WorkerTaskDeclined();
        options.future_route = &route;
        options.remote_start_by = options.remote_start_by == Clock::time_point{} ? route.start_by :
            std::min(route.start_by, options.remote_start_by);
        cancel.deadline = std::min(cancel.deadline, route.receive_by());
        auto receipt = std::move(options.other_work.receipt);
        options.other_work = now; options.other_work.receipt = std::move(receipt);
        options.preferred_generation = pool::GenerationPreference{route.route.identity, route.route.instance,
            route.route.endpoint, options.remote_start_by, route.output == GenerationOutput::Fresh};
        cancel.check();
    }
    uint64_t data_connect_ns = 0;
    struct PendingMember
    {
        uint8_t k, strength;
        std::array<uint8_t, 32> const& id;
        WorkerContributionWindowSink const& window;
        WorkerCancellation cancel;
        WorkerGenerationWindow other_work;
        bool selected = false, done = false, retry_single = false;
        std::exception_ptr failure;
    };
    std::mutex pending_mutex;
    std::condition_variable pending_changed;
    std::deque<PendingMember*> pending_members;
    bool sending_members = false;
    explicit Impl(WorkerClientConfig options) : config(std::move(options)),
        primary(std::make_shared<Authority>(pool::OwnerBrokerRoute{config.broker, config.tls, {}, config.primary_pool_id},
            config.owner_id, config.ephemeral_owner)),
        generation_admission(0, config.max_active_generation, 0), planning(config.task_timeout_ms, config.generation_calibration)
    {
        if (config.owner_brokers && !config.ephemeral_owner)
            explicit_owners[config.tls.membership_directory] = primary->enrollment;
        if (config.compatibility.empty()) config.compatibility = worker_compatibility();
        if (config.codec_compatibility.empty()) config.codec_compatibility = worker_compatibility(pool::Kind::Pack);
        require(!config.compatibility.empty() && (config.local_only || !config.owner_id.empty()),
            "compute client requires a compatibility identity and persistent owner ID");
        require(!config.local_only || config.local_service || config.local_service_provider || config.acquire_private_generation,
            "local-only compute client requires a local executor");
        if (!config.local_only)
        {
            pool::validate_transport_limits(config.tls.timeout_ms, config.tls.max_frame_bytes);
            require(config.tls.max_frame_bytes >= pool::min_worker_frame_bytes, "invalid compute client transport frame limit");
        }
        require(config.max_task_bytes && config.max_task_bytes <= UINT32_MAX && config.max_window_chunks &&
            config.task_timeout_ms && config.max_active_generation && config.max_active_generation <= 4096,
            "invalid compute client bounds");
        require(config.generation_kind == pool::Kind::GenerateCpu || config.generation_kind == pool::Kind::GenerateGpu ||
            config.generation_kind == pool::Kind::GenerateAny, "invalid compute client generation policy");
    }
    std::shared_ptr<WorkerService> local_service() const
    {
        if (config.local_service_provider) return config.local_service_provider();
        return config.local_service ? std::shared_ptr<WorkerService>(config.local_service, [](WorkerService*) {}) : nullptr;
    }
    WorkerCancellation cancellation(WorkerCancellation cancel)
    {
        cancel.deadline = std::min(cancel.deadline, Clock::now() + std::chrono::milliseconds(config.task_timeout_ms));
        cancel.check(); return cancel;
    }
    std::unique_ptr<CodecScheduler::Lease> cpu_lease(WorkerCancellation const& cancel)
    {
        cancel.check();
        return config.cpu_scheduler ? std::make_unique<CodecScheduler::Lease>(config.cpu_scheduler.get(), 1,
            [cancel] { cancel.check(); }) : nullptr;
    }
    std::unique_lock<std::timed_mutex> sequence_lock(Authority& authority, WorkerCancellation const& cancel)
    {
        std::unique_lock lock(authority.enrollment->sequence, std::defer_lock);
        for (;;)
        {
            cancel.check();
            if (lock.try_lock_until(std::min(cancel.deadline, Clock::now() + std::chrono::milliseconds(50))))
            { cancel.check(); return lock; }
        }
    }
    unsigned remaining_timeout(WorkerCancellation const& cancel) const
    {
        cancel.check();
        auto const remaining = std::chrono::duration_cast<std::chrono::milliseconds>(cancel.deadline - Clock::now()).count();
        if (remaining <= 0) throw WorkerTaskTimeout("compute task deadline expired");
        return unsigned(std::min<uint64_t>(uint64_t(remaining), config.task_timeout_ms));
    }
    void prepare_session_locked(Authority& authority, pool::BrokerClient& control, pool::OwnerSession& session, bool refresh)
    {
        auto& binding = authority.session;
        if (!binding || (refresh && session.token == binding->owner.token))
        {
            auto& known = authority.enrollment->sessions;
            if (config.owner_brokers && !authority.ephemeral)
            {
                // Two addresses can reach one broker, even when the saved direct
                // route has no discovery instance. Reuse its session and sequence
                // gate. Opening the explicit owner again would cancel its leases.
                std::erase_if(known, [](auto const& entry) { return entry.expired(); });
                std::string broker_identity;
                auto const epoch = known.empty() ? std::string{} : control.epoch(&broker_identity);
                for (auto const& entry : known)
                    if (auto existing = entry.lock(); existing && existing->broker_identity == broker_identity &&
                        (epoch.empty() ? control.matches_epoch(existing->owner.epoch, broker_identity) : existing->owner.epoch == epoch))
                    {
                        if (refresh && existing == binding) break;
                        binding = std::move(existing); session = binding->owner; return;
                    }
            }
            auto retry_id = pool::random_token(); std::string broker_identity;
            auto owner = control.open_owner(authority.owner_id, authority.ephemeral, &broker_identity);
            if (!binding || binding->broker_identity != broker_identity || binding->owner.epoch != owner.epoch)
            {
                binding = std::make_shared<Session>(authority.broker, authority.route.tls);
                if (config.owner_brokers && !authority.ephemeral) known.push_back(binding);
            }
            // Every alias of a fenced session switches to the same replacement.
            binding->broker = authority.broker; binding->owner = std::move(owner);
            binding->broker_identity = std::move(broker_identity); binding->retry_id = std::move(retry_id);
            if (!config.owner_brokers) task_states.reset();
        }
        session = binding->owner;
    }
    std::atomic<uint64_t> input_bytes{0}, output_bytes{0}, generations{0}, contributions{0}, codecs{0}, failures{0};
    std::atomic<uint64_t> local_tasks{0}, task_elapsed_ns{0};
    std::atomic<uint64_t> active_generation{0}, peak_active_generation{0}, peak_generation_members{0};
    std::atomic<uint64_t> timed_generation_tasks{0}, worker_ns{0}, send_ns{0}, frame_wait_ns{0}, receiver_ns{0}, frame_read_ns{0};
    std::atomic<uint64_t> independent_tasks{0}, independent_members{0};
    void observe_generation_members(uint64_t count)
    {
        auto peak = peak_generation_members.load();
        while (peak < count && !peak_generation_members.compare_exchange_weak(peak, count)) {}
    }
    struct GenerationLease
    {
        Impl& impl;
        Budget::Lease slot;
        GenerationLease(Impl& owner, uint64_t members, WorkerCancellation const& cancel, bool wait = true)
            : impl(owner), slot(owner.generation_admission.acquire(0, true, cancel, false, wait))
        {
            auto const active = impl.active_generation.fetch_add(1) + 1;
            auto peak = impl.peak_active_generation.load();
            while (peak < active && !impl.peak_active_generation.compare_exchange_weak(peak, active)) {}
            impl.observe_generation_members(members);
        }
        ~GenerationLease() { impl.active_generation.fetch_sub(1); }
        GenerationLease(GenerationLease const&) = delete;
    };
    std::shared_ptr<WorkerPublication> publication_for(std::span<std::array<uint8_t, 32> const> ids, bool fresh)
    {
        if (!watching_publication.load(std::memory_order_relaxed)) return {};
        std::lock_guard lock(planning_mutex); auto paid = publication.lock();
        if (!paid) { watching_publication.store(false, std::memory_order_relaxed); return {}; }
        if (!paid->promoted.load() || paid->selected_fresh != fresh) return {};
        if (std::equal(ids.begin(), ids.end(), paid->ids.begin(), paid->ids.end())) return paid;
        // A reduced grant or a newly useful singleton must go back through the owner's normal format selection.
        for (auto const& id : ids) if (std::find(paid->ids.begin(), paid->ids.end(), id) != paid->ids.end()) throw WorkerPublicationChanged();
        return {};
    }
    std::optional<WorkerPackedRoute> priced_packed_route(uint8_t k, uint8_t strength, unsigned width,
        pool::GenerationRoster const& roster, WorkerCancellation cancel)
    {
        try
        {
            cancel.deadline = std::min(cancel.deadline, Clock::now() + std::chrono::milliseconds(std::min(250u, config.task_timeout_ms)));
            cancel.check();
            pool::OwnerSession session; pool::Task shape; shape.compatibility = config.compatibility;
            shape.kind = config.generation_kind; shape.k = k; shape.strength = strength; shape.work_units = width;
            shape.resources.cpu_threads = config.generation_threads;
            auto held = reserve_broker(shape, {});
            if (!held) return {};
            auto& peer = *held->peer; auto control = peer.broker.with_deadline(cancel.deadline);
            { auto lock = sequence_lock(peer, cancel); prepare_session_locked(peer, control, session, false); }
            auto const best = bind_generation_paths(peer, control, session, cancel.deadline) ? control.finite_packed_route(session, shape) : std::nullopt;
            if (best)
                for (auto const& route : roster.routes)
                    if (route.identity == best->first) return WorkerPackedRoute{route, best->second};
        }
        catch (std::exception const&) {} // Advisory placement does not own the real lease.
        return {};
    }
    bool bind_generation_paths(Authority& peer, pool::BrokerClient& control, pool::OwnerSession const& session,
        Clock::time_point deadline, GenerationPathPass* pass = nullptr)
    {
        if (!config.generation_path) return true;
        try
        {
            std::shared_ptr<pool::GenerationRoster const> roster;
            { std::lock_guard lock(authorities_mutex); roster = peer.capacity.roster; }
            // Polls of this request can reuse a lookup until the next roster
            // snapshot, session change or another task's path update.
            if (pass)
            {
                std::lock_guard lock(peer.paths_mutex);
                if (roster && pass->revision && pass->roster.lock() == roster && peer.paths_session == session.token &&
                    pass->revision == peer.paths_revision) return true;
                *pass = {};
            }
            pool::BrokerClient::GenerationPaths paths;
            if (roster && roster->complete) for (auto const& route : roster->routes)
                if (pool::numeric_host(route.endpoint.host))
                    try
                    {
                        uint32_t adapter = 0;
                        auto const local = pool::local_address(route.endpoint, deadline, &adapter);
                        paths.emplace_back(route.identity, config.generation_path(route, local, adapter));
                    }
                    catch (...) {} // A missing route can still take ordinary leases.
            std::lock_guard lock(peer.paths_mutex);
            if (peer.paths_session != session.token || peer.generation_paths != paths)
            {
                peer.paths_supported = control.generation_paths(session, paths);
                peer.paths_session = session.token;
                peer.generation_paths = std::move(paths);
                ++peer.paths_revision;
            }
            if (pass) *pass = {roster, peer.paths_revision};
            return true; // An older broker has no cross-job origin to invalidate.
        }
        catch (...) { return false; } // Do not apply the previous origin if this update failed.
    }
    void observed(WorkerTaskObservation const& value, pool::Endpoint const& route, uint64_t selection, std::string const& path = {},
                  bool staged_fresh = false)
    {
        {
            std::lock_guard lock(planning_mutex); planning.observed(value, route, selection, Clock::now(), path, staged_fresh);
            if (!staged_fresh) if (auto pending = publication.lock()) pending->delivered(value, route, path);
        }
        if (config.observe) try { config.observe(value); } catch (...) {}
    }
    void admit(WorkerTaskAdmission const& value) const
    {
        if (!config.admit_task) return;
        try { config.admit_task(value); }
        catch (WorkerAdmissionRejected const&) { throw; }
        catch (WorkerResourcesUnavailable const&) { throw; }
        catch (std::exception const& error) { throw WorkerAdmissionRejected(error.what()); }
        catch (...) { throw WorkerAdmissionRejected("compute admission policy failed"); }
    }
    std::function<void(WorkerTaskAdmission const&)> local_admission() const
    {
        if (!config.admit_task) return {};
        return [this](WorkerTaskAdmission value)
        {
            value.owner_identity = config.local_only ? "" : pool::certificate_identity(config.tls.cert_file); value.owner_id = config.owner_id;
            admit(value);
        };
    }
    void generate_private(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
        WorkerPackedSink const& packed_sink, WorkerContributionSink const& contribution_sink, WorkerCancellation cancel,
        std::unique_ptr<WorkerLocalGrant> grant = {})
    {
        auto const begin = Clock::now(); auto selected_at = begin, first_output = Clock::time_point{};
        WorkerTaskObservation value; value.local_direct = true;
        auto admission = [&](WorkerTaskAdmission task)
        {
            task.local_fallback = false; task.owner_id = config.owner_id;
            value.worker_identity = task.worker.identity; value.worker_instance = task.worker.instance;
            value.kind = task.task.kind; value.k = task.task.k; value.strength = task.task.strength; value.work_units = task.task.work_units;
            value.generation_output = task.task.generation_output;
            selected_at = Clock::now(); admit(task);
            if (config.selected) config.selected(value);
            cancel.check();
        };
        auto output = [&] { if (first_output == Clock::time_point{}) first_output = Clock::now(); };
        try
        {
            if (!grant && config.acquire_private_generation) grant = config.acquire_private_generation(k, strength, unsigned(ids.size()),
                packed_sink ? GenerationOutput::Packed : GenerationOutput::Contributions, cancel, true, {});
            auto local = config.acquire_private_generation ? nullptr : local_service();
            auto* service = grant ? grant->service : local.get();
            require(service, "local-only compute executor is unavailable");
            if (grant)
            {
                value.local_device = grant->local_device;
                grant->started = true;
            }
            auto const* resources = grant ? &grant->resources : nullptr;
            if (packed_sink) service->generate_packed_local(k, strength, ids, [&](PackedFragmentTile const& tile, uint64_t count)
                { output(); packed_sink(tile, count); }, cancel, config.generation_kind, admission, resources);
            else service->contributions_local(k, strength, ids, [&](uint64_t ordinal, std::span<uint8_t const> bytes, uint16_t members)
                { output(); contribution_sink(ordinal, bytes, members); }, cancel, config.generation_kind, admission, resources);
            cancel.check();
            if (grant) grant->delivered = true;
        }
        catch (WorkerAdmissionRejected const&) { throw; }
        catch (WorkerTaskDeclined const&) { throw; }
        catch (...) { failures.fetch_add(1); throw; }
        auto const end = Clock::now(); auto const boundary = first_output == Clock::time_point{} ? end : first_output;
        value.elapsed_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
        value.execution_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(boundary - selected_at).count());
        value.transfer_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end - boundary).count());
        if (packed_sink) generations.fetch_add(1); else contributions.fetch_add(1);
        local_tasks.fetch_add(1); task_elapsed_ns.fetch_add(value.elapsed_ns);
        if (config.observe) try
        {
            value.member_id_count = unsigned(ids.size()); std::copy(ids.begin(), ids.end(), value.member_ids.begin());
            config.observe(value);
        }
        catch (...) {}
    }
    struct Connection
    {
        Impl& impl;
        std::shared_ptr<BrokerReservation> reservation;
        pool::BrokerClient control;
        pool::Lease lease;
        pool::OwnerSession session;
        std::shared_ptr<worker_detail::TaskState> state;
        pool::Channel channel;
        Clock::time_point begin;
        Operation operation;
        uint64_t input_bytes = 0, output_bytes = 0;
        uint64_t logical_input_bytes = 0, logical_output_bytes = 0;
        bool completed = false, resource_rejected = false, declined = false, local_direct = false, retry_same_worker = false;
        std::atomic<bool> const* optional_stop = nullptr;
        std::string worker_error;
        std::shared_ptr<WorkerService> local_service;
        Clock::time_point selected_at = Clock::now(), first_output{};
        WorkerGenerationTiming generation;
        unsigned worker_slots = 0;
        uint32_t ingress = 0;
        uint64_t connect_ns = 0, rejected_wire_ns = 0;
        pool::SlowTransferTiming rejected_timing;
        WorkerTaskOptions options;
        uint64_t planning_selection = 0;
        std::array<WorkerGenerationAssignment, pool::max_generation_batch_members> assignments;
        WorkerTaskObservation observation() const
        {
            WorkerTaskObservation result; result.worker_identity = lease.worker_identity;
            result.worker_instance = lease.worker_instance; result.kind = lease.task.kind;
            result.k = lease.task.k; result.strength = lease.task.strength; result.work_units = lease.task.work_units;
            result.input_bytes = input_bytes; result.output_bytes = output_bytes; result.local_direct = local_direct;
            auto const end = Clock::now();
            result.elapsed_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
            auto const boundary = first_output == Clock::time_point{} ? end : first_output;
            result.execution_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(boundary - selected_at).count());
            result.transfer_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(end - boundary).count());
            result.generation_output = lease.task.generation_output; result.generation = generation;
            result.worker_slots = worker_slots;
            result.generation_resources = lease.task.resources;
            result.ingress_interface = ingress; result.connect_ns = connect_ns;
            result.independent_members = lease.task.independent_members;
            return result;
        }
        std::string generation_path() const
        {
            if (!local_direct && operation != Operation::Encode && impl.config.generation_path && pool::numeric_host(lease.endpoint.host))
                try
                {
                    if (auto local = channel.local_address(); !local.empty())
                        return impl.config.generation_path({lease.worker_identity, lease.worker_instance, lease.endpoint}, local, ingress);
                }
                catch (...) {} // Placement evidence is optional.
            return {};
        }
        ~Connection()
        {
            if (!completed && options.immediate_remote() && !options.future_route &&
                ((optional_stop && optional_stop->load()) || Clock::now() >= options.remote_start_by))
                declined = true;
            if (planning_selection)
            {
                std::lock_guard lock(impl.planning_mutex);
                impl.planning.released(lease.worker_identity, planning_selection);
                for (auto& assignment : assignments) assignment.release();
                auto& hint = impl.generation_capacity;
                auto const& admission = hint.value.availability.admission;
                // The cached sole slot can still be occupied by this finished
                // grant. Ask the broker again before ordering the next batch.
                if (completed && operation == Operation::Packed && hint.k == lease.task.k && hint.strength == lease.task.strength &&
                    hint.value.slots == 1 && admission && !admission->available_slots && !admission->other_owner_tasks &&
                    hint.value.roster && hint.value.roster->complete && !impl.unlisted_route(lease))
                    hint.expires = {};
            }
            impl.input_bytes.fetch_add(input_bytes); impl.output_bytes.fetch_add(output_bytes);
            if (completed)
            {
                if (operation == Operation::Packed) impl.generations.fetch_add(1);
                else if (operation == Operation::Contributions || operation == Operation::Fresh) impl.contributions.fetch_add(1);
                else impl.codecs.fetch_add(1);
            }
            else
            {
                auto& peer = *reservation->peer;
                bool accepted_decline = false;
                if (rejected_wire_ns)
                    try
                    {
                        auto cleanup = worker_detail::cleanup_control(peer.broker, peer.route.tls);
                        auto const valid_ms = std::min(impl.config.task_timeout_ms, lease.ttl_ms);
                        accepted_decline = cleanup.decline_slow_transfer(lease, rejected_wire_ns, valid_ms, generation_path(), rejected_timing);
                        if (accepted_decline)
                        {
                            peer.reported_slow_transfer.store(true);
                            if (phase_timing()) std::fprintf(stderr,
                                "[grow-pool-task] phase=transfer_decline worker=%s broker_acknowledged=1 valid_ms=%u whole_wire_ns=%llu startup_ns=%llu\n",
                                lease.worker_identity.c_str(), valid_ms, static_cast<unsigned long long>(rejected_timing.whole_wire_ns),
                                static_cast<unsigned long long>(rejected_timing.startup_ns));
                        }
                    }
                    catch (...) {} // Withdraw normally if the broker cannot record the observation.
                if (declined && !accepted_decline)
                    try { worker_detail::cleanup_control(peer.broker, peer.route.tls).cancel(session, lease.task.task_id, lease.task.attempt); }
                    catch (...) {}
                channel.close();
                if (!declined)
                {
                    auto const reason = !worker_error.empty() ? worker_error.c_str() :
                        resource_rejected ? "Worker rejected the offered resources" :
                        retry_same_worker ? "Worker temporarily refused the assignment" :
                        "Lease ended before a validated result arrived";
                    auto const value = observation();
                    trace_incomplete_task(lease, "owner", reason);
                    impl.failures.fetch_add(1);
                    { std::lock_guard lock(impl.planning_mutex); impl.planning.failed(value, lease.endpoint, planning_selection); }
                    if (operation != Operation::Encode && impl.config.generation_failed)
                        try { impl.config.generation_failed(value, reason); } catch (...) {}
                    auto cleanup = worker_detail::cleanup_control(peer.broker, peer.route.tls);
                    if (retry_same_worker) try { cleanup.cancel(session, lease.task.task_id, lease.task.attempt); } catch (...) {}
                    else if (!resource_rejected) try { cleanup.abandon(lease); } catch (...) {}
                }
            }
        }
        void check_frame(pool::Frame const& frame)
        {
            if (frame.type == pool::Message::Error)
            {
                try { throw_worker_error(frame.payload, impl.config.generation_failed || phase_timing() ? &worker_error : nullptr,
                    lease.task.kind == pool::Kind::GenerateGpu ? &lease : nullptr, first_output == Clock::time_point{}); }
                catch (pool::TransientTransport const&)
                {
                    // An authenticated temporary refusal (for example, a full
                    // shared queue) must not exclude this worker from retries.
                    // Cancel retains any running reservation until finish.
                    retry_same_worker = true; throw;
                }
            }
            require(frame.type == pool::Message::Data || frame.type == pool::Message::Reply ||
                frame.type == pool::Message::Result || frame.type == pool::Message::End, "unexpected compute result frame");
        }
        void delivered(std::span<std::array<uint8_t, 32> const> ids = {}, uint64_t wire_ns = 0)
        {
            auto const end = Clock::now();
            auto const elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
            auto const service = std::chrono::duration_cast<std::chrono::nanoseconds>(end - selected_at).count();
            auto const path = generation_path();
            if (service > 0) try { control.delivered(lease, {uint64_t(service),
                local_direct ? logical_input_bytes : input_bytes, local_direct ? logical_output_bytes : output_bytes, wire_ns}, path); }
            catch (pool::TransientTransport const&)
            { /* A broker outage does not invalidate accepted data. */ }
            completed = true;
            if (local_direct) impl.local_tasks.fetch_add(1);
            if (lease.task.independent_members)
            {
                impl.independent_tasks.fetch_add(1); impl.independent_members.fetch_add(lease.task.work_units);
                impl.observe_generation_members(lease.task.work_units);
            }
            impl.task_elapsed_ns.fetch_add(uint64_t(std::max<int64_t>(0, elapsed)));
            auto value = observation();
            if (operation != Operation::Encode) value.broker_pool_id = reservation->peer->route.pool_id;
            value.member_id_count = unsigned(ids.size()); std::copy(ids.begin(), ids.end(), value.member_ids.begin());
            if (generation.worker_ns)
            {
                impl.timed_generation_tasks.fetch_add(1); impl.worker_ns.fetch_add(generation.worker_ns);
                impl.send_ns.fetch_add(generation.send_ns); impl.frame_wait_ns.fetch_add(generation.frame_wait_ns);
                impl.receiver_ns.fetch_add(generation.receiver_ns); impl.frame_read_ns.fetch_add(generation.frame_read_ns);
            }
            bool const staged_fresh = options.future_route && operation == Operation::Fresh;
            impl.observed(value, lease.endpoint, planning_selection, path, staged_fresh);
            if (!staged_fresh && impl.config.owner_brokers && operation != Operation::Encode && service > 0 && value.work_units)
            {
                std::lock_guard lock(impl.authorities_mutex);
                reservation->peer->timing.delivered(lease.task, reservation->revision, uint64_t(service), Clock::now(),
                    std::chrono::milliseconds(impl.config.task_timeout_ms));
            }
            if (options.observe) try { options.observe(value); } catch (...) {}
            for (auto& assignment : assignments) assignment.delivered();
        }
    };
    std::unique_ptr<Connection> connect(pool::Kind kind, uint8_t k, uint8_t strength, uint64_t work_units,
                                      uint64_t host_bytes, Operation operation, WorkerTaskIdentity identity,
                                      WorkerCancellation& cancel, WorkerTaskOptions const& options = {},
                                      uint32_t chunk_count = 0, uint64_t max_output_bytes = 0, bool independent = false,
                                      std::unique_ptr<WorkerLocalGrant>* private_grant = nullptr,
                                      FailedGpuGeneration const* failed_gpu = nullptr,
                                      std::span<WorkerGenerationReceipt const> receipts = {})
    {
        auto const begin = Clock::now();
        bool const immediate_remote = options.immediate_remote();
        auto placement = cancel;
        if (immediate_remote)
        {
            // Acquire carries this bound to the broker for a queued or
            // unstarted grant. Accepted Work keeps the caller's deadline.
            placement.deadline = std::min(cancel.deadline, options.remote_start_by);
            placement.check();
        }
        pool::Task task; task.task_id = identity.task_id.empty() ? pool::random_token() : identity.task_id;
        require(task.task_id.size() <= 256 && identity.attempt, "invalid compute task identity");
        task.kind = kind; task.k = k; task.strength = strength; task.work_units = work_units;
        task.generation_output = generation_output(operation);
        task.independent_members = independent;
        task.chunk_count = chunk_count; task.max_output_bytes = max_output_bytes;
        task.compatibility = kind == pool::Kind::Pack ? config.codec_compatibility : config.compatibility;
        task.resources.cpu_threads = kind == pool::Kind::Pack ? 1 : config.generation_threads;
        task.resources.host_bytes = host_bytes; task.resources.slots = 1;
        if (options.preferred_generation || options.packed_route || (config.owner_brokers && broker_routes().size() > 1))
            (void)capacity(k, strength, placement.deadline);
        auto const preferred = options.publication ? options.publication->route.identity :
            options.packed_route ? options.packed_route->route.identity : std::string{};
        auto const* measured_route = options.preferred_generation && !failed_gpu ? &*options.preferred_generation : nullptr;
        std::shared_ptr<BrokerReservation> held;
        auto take_private = [&](WorkerClientConfig::DeferPrivate const& defer = WorkerClientConfig::DeferPrivate{})
        {
            if (!private_grant) return false;
            *private_grant = config.acquire_private_generation(k, strength, unsigned(work_units), task.generation_output, cancel, false, defer);
            return bool(*private_grant);
        };
        auto can_retry_unpooled = [&] {
            if (!config.retry_unpooled_generation || operation == Operation::Encode) return false;
            if (!config.private_generation_capacity) return true;
            auto const local = config.private_generation_capacity(k, strength);
            return !local.slots && !local.private_pending;
        };
        auto check_private_shape = [&]
        {
            if (independent && config.acquire_private_generation)
                throw pool::UnsupportedResources("no pooled GPU is available for independent contributions");
            if (private_grant && work_units > 1 && config.private_generation_capacity)
            {
                auto const local = config.private_generation_capacity(k, strength);
                if (local.slots && local.batch < work_units)
                    throw pool::UnsupportedResources("only a smaller batch fits the remaining local devices");
            }
        };
        auto select_broker = [&]
        {
            while (!(held = reserve_broker(task, preferred, {}, measured_route, options.future_route)))
            {
                // The quoted worker can leave the roster before its broker is
                // selected. Reprice it just as we would a changed signed lease.
                if (options.publication) throw WorkerPublicationChanged();
                if (options.packed_route) throw PackedRouteChanged();
                if (immediate_remote || !config.owner_brokers || operation == Operation::Encode || operation == Operation::Fresh)
                    throw WorkerTaskDeclined();
                if (take_private()) return false;
                check_private_shape();
                if (can_retry_unpooled())
                    throw WorkerResourcesUnavailable("no selected plotting pool has a broker route for this member");
                cancel.check(); std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            return true;
        };
        if (!select_broker()) return {};
        auto control = held->peer->broker.with_deadline(placement.deadline);
        auto cleanup_control = [&] { return worker_detail::cleanup_control(held->peer->broker, held->peer->route.tls); };
        std::optional<pool::Lease> lease;
        pool::OwnerSession session;
        std::shared_ptr<worker_detail::TaskState> state;
        bool submitted = false, declined = false, table_full = false, queued_preference = false;
        constexpr auto poll_interval = std::chrono::milliseconds(50), hint_interval = std::chrono::milliseconds(1000);
        auto private_finish_by = options.private_finish_by;
        Clock::time_point private_wait_until{}, pooled_finish{}, next_private_quote{};
        GenerationPathPass path_pass;
        auto traced_private = [&](bool chosen, char const* reason)
        {
            if (chosen && measured_route && phase_timing()) std::fprintf(stderr,
                "[grow-pool-task] phase=private_after_reoffer sequence=%" PRIu64 " attempt=%" PRIu64
                " preferred=%s reason=%s\n", task.sequence, task.attempt, measured_route->identity.c_str(), reason);
            return chosen;
        };
        auto take_queued_private = [&]
        {
            auto const now = Clock::now();
            if (!private_grant || !submitted || operation != Operation::Packed || work_units != 1 || failed_gpu ||
                !config.generation_path)
                return take_private();
            if ((private_wait_until != Clock::time_point{} && now >= private_wait_until) || now >= private_finish_by)
                return traced_private(take_private(), "wait_elapsed");
            auto const preference_until = measured_route ? measured_route->until : Clock::time_point::max();
            if (measured_route)
            {
                bool preferred = false;
                if (queued_preference && now < preference_until)
                {
                    std::lock_guard lock(authorities_mutex);
                    preferred = offers_preferred(*held->peer, task, measured_route);
                }
                if (!preferred) { pooled_finish = {}; return traced_private(take_private(), "route_unavailable"); }
            }
            if (now >= next_private_quote)
            {
                std::chrono::nanoseconds private_service{};
                // A cold or changed private grant can still commission. A
                // priced grant is inspected without holding RAM or a slot.
                if (take_private([&](auto service) { private_service = service; return true; }))
                    return traced_private(true, "unpriced_private");
                if (!private_service.count()) return false;
                pooled_finish = {};
                if (private_service > poll_interval) try
                {
                    auto const bound = private_wait_until == Clock::time_point{} ? cancel.deadline : private_wait_until;
                    auto const until = std::min({cancel.deadline, preference_until, bound, private_finish_by,
                        now + worker_detail::control_grace(held->peer->route.tls),
                        now + std::chrono::duration_cast<Clock::duration>(private_service - poll_interval)});
                    auto quote = control.with_deadline(until);
                    if (bind_generation_paths(*held->peer, quote, session, until, &path_pass))
                        if (auto const ns = quote.queued_packed_finish_ns(session, task.task_id, task.attempt))
                            pooled_finish = Clock::now() + std::chrono::nanoseconds(ns) + poll_interval;
                }
                catch (std::exception const&) {} // Advisory placement does not own the real lease.
                next_private_quote = Clock::now() + hint_interval;
            }
            auto const chosen = take_private([&](auto service)
            {
                auto const check = Clock::now();
                if (pooled_finish <= check || pooled_finish >= std::min(cancel.deadline, private_finish_by) ||
                    pooled_finish - check >= service) return false;
                // Preserve the completion we could have had by taking private work at the first comparison.
                // Each attempt can reprice a real route change, but polling cannot extend that attempt's wait.
                if (private_finish_by == Clock::time_point::max()) private_finish_by = check + service;
                auto const private_start = cancel.deadline - service;
                auto const until = std::min(preference_until, private_start > check ? std::min(pooled_finish, private_start) : pooled_finish);
                if (private_wait_until == Clock::time_point{})
                {
                    private_wait_until = until;
                    if (phase_timing()) std::fprintf(stderr,
                        "[grow-pool-task] phase=private_defer sequence=%" PRIu64 " attempt=%" PRIu64
                        " private_ns=%" PRId64 " pooled_ns=%" PRId64 " wait_ns=%" PRId64 "\n",
                        task.sequence, task.attempt, int64_t(service.count()),
                        int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(pooled_finish - check).count()),
                        int64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(until - check).count()));
                }
                else private_wait_until = std::min(private_wait_until, until);
                return check < private_wait_until;
            });
            return traced_private(chosen, pooled_finish == Clock::time_point{} ? "unpriced_pool" : "earlier_private");
        };
        auto cancel_queued = [&]
        {
            if (submitted) try { cleanup_control().cancel(session, task.task_id, task.attempt); }
            catch (pool::StaleOwnerSession const&) {} // The broker already retired this owner's queue.
            catch (pool::TransientTransport const&) {} // An unclaimed reservation expires at the broker.
        };
        // An aggregate batch hint can still describe a different worker.
        // Withdraw a packed request when its priced route cannot admit it.
        auto check_packed_width = [&]
        {
            if (!options.packed_route) return;
            if (auto const& trial = options.packed_route->trial)
            {
                std::lock_guard lock(planning_mutex);
                if (!planning.packed_trial_current(*trial, k, strength, Clock::now()))
                { declined = true; throw PackedRouteChanged(); }
            }
            std::lock_guard lock(authorities_mutex);
            if (offers_packed_members(*held->peer, task, *options.packed_route)) return;
            declined = true;
            throw PackedRouteChanged();
        };
        auto acquire = [&](Clock::time_point reply_by = Clock::time_point::max())
        {
            auto horizon = options.other_work.priced_until();
            if (!options.future_route && (options.other_work.until != Clock::time_point{} ||
                (operation != Operation::Encode && held->peer->reported_slow_transfer.load())))
            {
                auto paths = control.with_deadline(reply_by);
                if (!bind_generation_paths(*held->peer, paths, session, std::min(placement.deadline, reply_by), &path_pass)) horizon = {};
            }
            if (options.packed_route && options.packed_route->trial)
            {
                std::lock_guard lock(held->peer->paths_mutex);
                auto const& paths = held->peer->generation_paths;
                auto const& trial = *options.packed_route->trial;
                if (horizon <= Clock::now() || held->peer->paths_session != session.token || !held->peer->paths_supported ||
                    !std::all_of(trial.slow_routes.begin(), trial.slow_routes.end(), [&](auto const& route)
                    { return std::find(paths.begin(), paths.end(), std::pair{route.worker, route.path}) != paths.end(); }))
                { declined = true; throw PackedRouteChanged(); }
            }
            auto* hint = measured_route;
            if (hint)
            {
                std::lock_guard lock(authorities_mutex);
                if (!offers_preferred(*held->peer, task, hint)) hint = nullptr;
            }
            if (options.future_route && (!hint || horizon == Clock::time_point{}))
            { declined = true; throw WorkerTaskDeclined(); }
            queued_preference = hint && horizon != Clock::time_point{} && Clock::now() < hint->until;
            return control.acquire(session, task, horizon, hint, reply_by);
        };
        auto submit = [&](bool refresh)
        {
            auto lock = sequence_lock(*held->peer, placement);
            prepare_session_locked(*held->peer, control, session, refresh);
            check_packed_width();
            state = task_states.acquire(identity, held->peer->session->retry_id);
            task.sequence = state->sequence; task.attempt = std::max(identity.attempt, state->next_attempt);
            require(task.attempt < UINT64_MAX, "compute task attempt exhausted"); state->next_attempt = task.attempt + 1;
            submitted = true; pooled_finish = {}; next_private_quote = {};
            try
            {
                lease = acquire(); table_full = false;
                // Abandon fences the failed instance only on its original
                // broker. An alias can still grant it. Leave that request
                // submitted for cancellation, without sending another Work.
                if (failed_gpu && lease && lease->worker_identity == failed_gpu->worker &&
                    lease->worker_instance == failed_gpu->instance) lease.reset();
            }
            catch (pool::TaskTableFull const&)
            {
                // The broker rejected this new row before consuming its sequence.
                // Other tasks may be admitted before our next submission.
                submitted = false; state->sequence = 0; state->next_attempt = task.attempt;
                if (!table_full && config.broker_queue_full && operation != Operation::Encode && !options.publication &&
                    !options.immediate_fresh && !immediate_remote)
                    try { config.broker_queue_full(); } catch (...) {}
                table_full = true;
            }
        };
        auto queued_hint = [&](uint32_t& slots, pool::BrokerClient::GenerationAvailability* availability = nullptr)
            -> std::optional<uint32_t>
        {
            try { return control.generation_hint(session, task, &slots, availability); }
            catch (pool::StaleOwnerSession const&)
            {
                // A fleet probe can reopen the owner while this attempt still
                // holds the old session. Rejoin the same queue under the
                // original deadline. Submission can itself return a lease.
                submit(true);
                return std::nullopt;
            }
        };
        auto change_broker = [&](bool disconnected)
        {
            if (!config.owner_brokers) return false;
            auto const routes = broker_routes();
            if (routes.empty() || (routes.size() == 1 && routes.front() == held->peer)) return false;
            (void)capacity(k, strength, cancel.deadline);
            if (!disconnected && measured_route)
            {
                std::lock_guard lock(authorities_mutex);
                if (offers_preferred(*held->peer, task, measured_route)) return false;
            }
            std::vector<std::shared_ptr<Authority>> tried;
            std::exception_ptr failure;
            for (;;)
            {
                tried.push_back(held->peer);
                auto next = reserve_broker(task, preferred, tried, measured_route);
                if (!next) { if (failure) std::rethrow_exception(failure); return false; }
                {
                    std::lock_guard lock(authorities_mutex);
                    auto const& offer = next->peer->capacity;
                    if (!disconnected && !failed_gpu && (!offer.control_ns || !matching_slots(offer, task) ||
                        (kind != pool::Kind::Pack && offer.availability.admission && !offer.availability.admission->available_slots)))
                        return false;
                }
                // No Work frame has been sent. An unacknowledged cancellation
                // leaves at most an unused, expiring reservation on the old broker.
                cancel_queued();
                held = std::move(next); control = held->peer->broker.with_deadline(cancel.deadline);
                submitted = false; session = {};
                try
                {
                    try { submit(false); } catch (pool::StaleOwnerSession const&) { submit(true); }
                    if (!submitted || (failed_gpu && !lease)) continue;
                    if (!lease && task.attempt > 1 && operation != Operation::Encode)
                    {
                        // The same worker may have lost this delivery through
                        // several brokers. A fresh fleet probe can still see
                        // it on each. Keep those brokers in the same pass so
                        // the queued retry cannot bounce between them.
                        uint32_t slots = 0;
                        if (queued_hint(slots) && !slots) continue;
                    }
                    return true;
                }
                catch (pool::TransientTransport const&) { cancel.check(); failure = std::current_exception(); disconnected = true; }
            }
        };
        auto submit_selected = [&]
        {
            try { try { submit(false); } catch (pool::StaleOwnerSession const&) { submit(true); } }
            catch (pool::TransientTransport const&) { if (immediate_remote || !change_broker(true)) throw; }
        };
        auto discard_submission = [&]
        {
            try { cancel_queued(); } catch (...) {} // Preserve the original error.
        };
        try
        {
            submit_selected();
            auto next_hint = Clock::now();
            while (!lease)
            {
                // The publication was priced on an immediately available lane.
                if (options.publication) { declined = true; throw WorkerPublicationChanged(); }
                if (immediate_remote || (options.immediate_fresh && !failed_gpu))
                { declined = true; throw WorkerTaskDeclined(); }
                if (take_queued_private())
                {
                    // Withdraw the unclaimed broker request before passing
                    // the same plot identities to a private lane.
                    cancel_queued(); return {};
                }
                if (failed_gpu)
                {
                    // Probe the remaining authorities once. Do not queue a
                    // second execution or move a route-bound publication.
                    if (!options.packed_route && change_broker(false)) continue;
                    declined = true;
                    throw WorkerGenerationFailed(failed_gpu->what());
                }
                if (config.owner_brokers && Clock::now() >= next_hint)
                {
                    // Retain every granted lease on its original authority. A
                    // queued request can still move when that pool is removed.
                    auto const routes = broker_routes();
                    if (std::find(routes.begin(), routes.end(), held->peer) == routes.end())
                    {
                        cancel_queued();
                        submitted = false; session = {}; held.reset();
                        if (!select_broker()) return {};
                        control = held->peer->broker.with_deadline(cancel.deadline);
                        submit_selected();
                        continue;
                    }
                }
                auto const now = Clock::now();
                bool const deferred = pooled_finish > now && private_wait_until > now;
                if (!deferred && now >= next_hint && change_broker(false))
                {
                    next_hint = Clock::now() + hint_interval;
                    continue;
                }
                if (table_full && can_retry_unpooled())
                {
                    declined = true;
                    throw WorkerResourcesUnavailable("the selected broker task queue is full");
                }
                if (operation != Operation::Encode && Clock::now() >= next_hint)
                {
                    if (options.other_work.withdraw_queued && options.other_work.withdraw_queued())
                    {
                        declined = true;
                        throw WorkerQueueWithdrawn();
                    }
                    auto const current = capacity(k, strength, deferred ? private_wait_until : cancel.deadline);
                    check_packed_width();
                    if (auto const& admission = current.availability.admission;
                        admission && !admission->eligible && current.control_ns && can_retry_unpooled())
                    {
                        // No worker accepted the queued task. The owner can recover its same member identities locally.
                        declined = true;
                        if (!current.roster || !current.roster->complete)
                            throw WorkerResourcesUnavailable("the reachable brokers report no eligible worker for this member");
                        if (auto reason = admission->common_wait(); reason != pool::WaitReason::None)
                            throw WorkerResourcesUnavailable(pool::wait_reason_detail(reason));
                        throw WorkerResourcesUnavailable(admission->registered ? "no registered worker can accept this member" :
                            "the selected brokers have no registered workers");
                    }
                    if (config.acquire_private_generation && !current.slots)
                    {
                        if (operation == Operation::Fresh) { declined = true; throw WorkerTaskDeclined(); }
                        if (options.packed_route) { declined = true; throw PackedRouteChanged(); }
                        check_private_shape();
                    }
                    bool const retry = task.attempt > 1 && !deferred && can_retry_unpooled();
                    if (retry || (work_units > 1 && (current.slots || !current.control_ns)))
                    {
                        pool::BrokerClient::GenerationAvailability availability;
                        uint32_t slots = 0;
                        uint32_t batch;
                        try
                        {
                            auto const hint = queued_hint(slots, independent || options.queued_generation ? &availability : nullptr);
                            if (!hint) continue;
                            batch = *hint;
                        }
                        catch (pool::TransientTransport const&)
                        {
                            if (!change_broker(true)) throw;
                            next_hint = Clock::now() + hint_interval;
                            continue;
                        }
                        if (retry && !slots)
                        {
                            // The fleet-wide probe can still advertise an instance
                            // that lost this exact task. Other brokers were tried above.
                            declined = true;
                            throw WorkerResourcesUnavailable("no eligible worker remains for this retry");
                        }
                        if (options.queued_generation && !options.queued_generation(std::max(
                            availability.independent_width(unsigned(work_units)),
                            current.availability.independent_width(unsigned(work_units)))))
                        { declined = true; throw WorkerTaskDeclined(); }
                        // Split when an eligible worker can take less work.
                        // An empty pool keeps the original queued identity and
                        // deadline while a worker registers.
                        auto const maximum = independent ? availability.independent_batch : batch;
                        bool const smaller_elsewhere = current.slots && !matching_slots(current, task) && (independent || current.batch);
                        if (maximum < work_units && (maximum || smaller_elsewhere ||
                            (slots && (independent || operation != Operation::Contributions))))
                        {
                            declined = true; // The queued request never became a worker assignment.
                            throw pool::UnsupportedResources("no current worker can admit this generation batch");
                        }
                    }
                    next_hint = Clock::now() + hint_interval;
                }
                cancel.check();
                auto const wake = Clock::now() + poll_interval;
                std::this_thread::sleep_until(deferred ? std::min(wake, private_wait_until) : wake);
                if (!submitted) { submit_selected(); continue; }
                if (deferred && Clock::now() >= private_wait_until) continue;
                try { lease = acquire(deferred ? private_wait_until : Clock::time_point::max()); }
                catch (pool::StaleOwnerSession const&) { submit(true); }
                catch (pool::TransientTransport const&)
                {
                    if (deferred)
                    {
                        if (take_private()) { cancel_queued(); return {}; }
                        // A peer task can take the private slot while this
                        // bounded poll is in flight. Resume ordinary polling.
                        if (Clock::now() >= private_wait_until) continue;
                    }
                    if (!change_broker(true)) throw;
                }
            }
            placement.check();
        }
        catch (pool::TransientTransport const&)
        {
            // Submission and polling have already tried the alternative
            // brokers. No Work has been sent, so an automatic fill can
            // safely retry the same identities with its local producer.
            discard_submission();
            if (!lease && !immediate_remote && can_retry_unpooled())
            {
                cancel.check();
                throw WorkerResourcesUnavailable("the selected brokers lost contact before assigning this member");
            }
            if (!declined) failures.fetch_add(1);
            throw;
        }
        catch (...)
        {
            discard_submission();
            if (!declined) failures.fetch_add(1);
            throw;
        }
        auto connection = std::unique_ptr<Connection>(new Connection{*this, held, std::move(control), *lease, session, state, {}, begin, operation});
        connection->declined = immediate_remote; // Cancel an optional grant that could not start.
        if (options.future_route && !options.future_route->matches(*lease, k, strength)) throw WorkerTaskDeclined();
        if (operation != Operation::Encode && config.generation_capacity_changed)
            (void)capacity(k, strength, placement.deadline, &*lease);
        require(lease->task.generation_output == task.generation_output && lease->task.independent_members == independent,
            "compute lease changed generation output");
        if (options.packed_route && options.packed_route->placement) options.packed_route->placement->release();
        connection->options = options;
        connection->options.private_finish_by = private_finish_by;
        if (immediate_remote) connection->optional_stop = cancel.stop;
        connection->local_service = local_service();
        connection->local_direct = connection->local_service && connection->local_service->owns(*lease);
        if (immediate_remote && connection->local_direct) throw WorkerTaskDeclined();
        {
            std::lock_guard lock(planning_mutex); connection->selected_at = Clock::now();
            auto const& hint = generation_capacity;
            auto const control_ns = hint.k == k && hint.strength == strength && connection->selected_at < hint.expires ?
                hint.value.control_ns : 0;
            auto const lease_until = std::min(cancel.deadline, connection->selected_at + std::chrono::milliseconds(lease->ttl_ms));
            connection->planning_selection = planning.selected(connection->observation(), lease->endpoint, connection->selected_at,
                control_ns, lease_until);
            if (kind != pool::Kind::Pack)
            {
                // Publish receipt ownership with the worker's busy slot,
                // including the time spent opening its data connection.
                if (receipts.empty()) connection->assignments.front().start(options.other_work.receipt, unsigned(work_units));
                else for (size_t i = 0; i < receipts.size(); ++i) connection->assignments[i].start(receipts[i], 1);
            }
            if (operation == Operation::Packed && unlisted_route(*lease)) generation_capacity.expires = {};
        }
        try
        {
            if (config.admit_task)
            {
                bool const concrete = task.kind == pool::Kind::GenerateAny ?
                    (lease->task.kind == pool::Kind::GenerateCpu || lease->task.kind == pool::Kind::GenerateGpu) : lease->task.kind == task.kind;
                if (lease->owner_identity != pool::certificate_identity(held->peer->route.tls.cert_file) || lease->owner_id != held->peer->owner_id ||
                    lease->owner_session != session.token || lease->owner_generation != session.generation ||
                    lease->task.task_id != task.task_id || lease->task.attempt != task.attempt || lease->task.sequence != task.sequence ||
                    lease->task.k != task.k || lease->task.strength != task.strength || lease->task.work_units != task.work_units ||
                    lease->task.compatibility != task.compatibility || lease->task.chunk_count != task.chunk_count ||
                    lease->task.max_output_bytes != task.max_output_bytes || !concrete)
                    throw WorkerAdmissionRejected("compute lease differs from its authenticated owner request");
                auto tls = held->peer->route.tls; tls.deadline = std::min(tls.deadline, placement.deadline);
                WorkerStatus status;
                try { status = connection->local_direct ? connection->local_service->status() :
                    WorkerService::remote_status(lease->endpoint, tls, lease->worker_identity); }
                catch (pool::TransientTransport const&) { throw; }
                catch (std::exception const& error) { throw WorkerAdmissionRejected(error.what()); }
                if (status.identity != lease->worker_identity || status.instance != lease->worker_instance)
                    throw WorkerAdmissionRejected("compute lease differs from authenticated worker status");
                admit({std::move(status), lease->task, lease->owner_identity, lease->owner_id, lease->broker_identity, false});
                cancel.check();
            }
            if (config.selected) config.selected(connection->observation());
            if (options.publication && (!options.publication->matches(*lease) || connection->local_direct)) throw WorkerPublicationChanged();
            if (options.packed_route && !options.packed_route->matches(*lease)) throw PackedRouteChanged();
            if (options.selected && !options.selected(connection->observation())) throw WorkerTaskDeclined();
        }
        catch (...) { connection->declined = true; throw; }
        if (connection->local_direct)
        {
            if (options.accept_fresh_route) { connection->declined = true; throw WorkerTaskDeclined(); }
            return connection;
        }
        auto tls = held->peer->route.tls; tls.deadline = std::min(tls.deadline, cancel.deadline);
        tls.worker_task_timeout_ms = remaining_timeout(cancel);
        auto const start_connect = Clock::now();
        connection->channel = pool::Channel::connect(lease->endpoint, tls, lease->worker_identity, placement.deadline);
        cancel.deadline = std::min(cancel.deadline, Clock::now() + std::chrono::milliseconds(connection->channel.worker_task_timeout_ms()));
        connection->channel.set_deadline(cancel.deadline);
        connection->control = held->peer->broker.with_deadline(cancel.deadline);
        {
            auto const ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_connect).count());
            if (kind != pool::Kind::Pack)
            { connection->connect_ns = ns; connection->ingress = connection->channel.ingress_interface(); }
            std::lock_guard lock(planning_mutex);
            data_connect_ns = data_connect_ns ? std::min(data_connect_ns, ns) : ns;
        }
        if (path_pass.revision && operation != Operation::Encode && !options.publication)
        {
            // The connected socket is authoritative. A route may have moved
            // during the wait without a change in the broker's roster.
            auto const path = connection->generation_path();
            auto& peer = *held->peer;
            std::lock_guard lock(peer.paths_mutex);
            auto const& paths = peer.generation_paths;
            bool const current = peer.paths_session == session.token && peer.paths_revision == path_pass.revision;
            if (!current || std::find(paths.begin(), paths.end(), std::pair{lease->worker_identity, path}) == paths.end())
            {
                if (current) peer.paths_session.clear();
                if (options.packed_route && options.packed_route->trial)
                { connection->declined = true; throw PackedRouteChanged(); }
            }
        }
        if (options.publication)
        {
            bool same_path = false;
            try
            {
                auto const local = connection->channel.local_address();
                same_path = !local.empty() && config.generation_path({lease->worker_identity, lease->worker_instance, lease->endpoint},
                    local, connection->ingress) == options.publication->path &&
                    (!options.publication->pressure_unchanged || options.publication->pressure_unchanged());
            }
            catch (...) {}
            if (!same_path) { connection->declined = true; throw WorkerPublicationChanged(); }
        }
        if (options.future_route && (connection->ingress != options.future_route->ingress_interface ||
            connection->generation_path() != options.future_route->placement->path)) throw WorkerTaskDeclined();
        if (options.accept_fresh_route && !options.accept_fresh_route(*lease, connection->generation_path()))
        { connection->declined = true; throw WorkerTaskDeclined(); }
        connection->declined = false;
        return connection;
    }
    bool generate_once(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
                  WorkerPackedSink const& packed_sink, WorkerContributionSink const& contribution_sink,
                  WorkerCancellation cancel, WorkerTaskIdentity identity,
                  WorkerContributionWindowSink const& contribution_window, WorkerFreshManifest const& manifest, bool independent,
                  WorkerTaskOptions const& options, FailedGpuGeneration const* failed_gpu, bool first_attempt,
                  std::span<WorkerGenerationReceipt const> receipts, WorkerPackedReset const& reset,
                  std::unique_ptr<WorkerLocalGrant> private_grant)
    try
    {
        cancel = cancellation(cancel); auto const count_bound = fragment_count_bound(k, strength);
        require(!ids.empty() && ids.size() <= pool::max_generation_batch_members &&
            (bool(packed_sink) != bool(contribution_sink)), "invalid compute generation batch");
        size_t const members_per_chunk = independent ? 1 : ids.size();
        uint64_t const chunks_per_group = PlotGroupFile::getChunkCountForK(k);
        uint64_t const expected_chunks = chunks_per_group * (independent ? ids.size() : 1);
        uint64_t const host = worker_cpu_task_bytes(k, strength, members_per_chunk, config.max_task_bytes, config.generation_threads);
        auto const operation = packed_sink ? Operation::Packed : manifest ? Operation::Fresh : Operation::Contributions;
        bool const may_use_private = config.acquire_private_generation && !manifest && !independent && !options.packed_route &&
            !options.publication && !options.immediate_remote();
        std::unique_ptr<Connection> connection;
        if (!private_grant)
        {
            try
            {
                connection = connect(independent || options.future_route ? pool::Kind::GenerateGpu : config.generation_kind, k, strength, ids.size(), host,
                    operation, identity, cancel, options, 0, 0, independent, may_use_private ? &private_grant : nullptr, failed_gpu, receipts);
            }
            catch (pool::TransientTransport const&)
            {
                // No Work frame or output has crossed the data connection yet.
                if (!may_use_private) throw;
                private_grant = config.acquire_private_generation(k, strength, unsigned(ids.size()), generation_output(operation), cancel, false, {});
                if (!private_grant) throw;
            }
        }
        if (private_grant)
        {
            WorkerGenerationAssignment assignment; assignment.start(options.other_work.receipt, unsigned(ids.size()));
            generate_private(k, strength, ids, packed_sink, contribution_sink, cancel, std::move(private_grant));
            assignment.delivered();
            return false;
        }
        uint64_t next_chunk = 0;
        bool received_manifest = false;
        auto check_contribution = [&](uint64_t ordinal, uint16_t members, std::span<uint8_t const> bytes)
        {
            require(ordinal == next_chunk++ && ordinal < expected_chunks && members == members_per_chunk && !bytes.empty(),
                "invalid compute contribution order or membership");
        };
        auto receive_manifest = [&](uint64_t payload, uint64_t largest, std::array<uint8_t, 32> const& digest)
        {
            require(manifest && !received_manifest && !next_chunk, "unexpected fresh group manifest");
            if (options.fresh_manifest_route && !connection->local_direct)
                options.fresh_manifest_route(connection->lease, connection->generation_path());
            try { manifest(payload, largest, digest); }
            catch (WorkerTaskDeclined const&) { connection->declined = true; throw; }
            catch (TaskCancelled const&) { if (options.future_route) connection->declined = true; throw; }
            catch (WorkerTaskTimeout const&) { if (options.future_route) connection->declined = true; throw; }
            received_manifest = true;
        };
        if (connection->local_direct)
        {
            connection->logical_input_bytes = multiply(ids.size(), sizeof(ids.front()));
            auto first_output = [&]
            { if (connection->first_output == Clock::time_point{}) connection->first_output = Clock::now(); };
            auto packed = [&](PackedFragmentTile const& tile, uint64_t count)
            { first_output(); connection->logical_output_bytes = add(connection->logical_output_bytes,
                add(tile.boundaries.size_bytes(), tile.words.size_bytes())); packed_sink(tile, count); };
            auto local_chunks = [&](uint64_t first, std::span<std::span<uint8_t const> const> chunks, uint16_t members)
            {
                require(!manifest || received_manifest, "unexpected compute contribution stream");
                first_output();
                for (auto bytes : chunks)
                {
                    check_contribution(first++, members, bytes);
                    connection->logical_output_bytes = add(connection->logical_output_bytes, bytes.size());
                }
            };
            auto contribution = [&](uint64_t ordinal, std::span<uint8_t const> bytes, uint16_t members)
            { local_chunks(ordinal, {&bytes, 1}, members); contribution_sink(ordinal, bytes, members); };
            auto window = [&](uint64_t first, std::span<std::span<uint8_t const> const> chunks, uint16_t members)
            { local_chunks(first, chunks, members); contribution_window(first, chunks, members); };
            auto local_manifest = [&](uint64_t payload, uint64_t largest, std::array<uint8_t, 32> const& digest)
            {
                first_output();
                connection->logical_output_bytes = add(connection->logical_output_bytes, 2 * sizeof(uint64_t) + digest.size());
                receive_manifest(payload, largest, digest);
            };
            try
            {
                connection->worker_slots = connection->local_service->generate_assigned(connection->lease, ids,
                    packed_sink ? WorkerPackedSink(packed) : WorkerPackedSink{},
                    contribution_sink ? WorkerContributionSink(contribution) : WorkerContributionSink{},
                    manifest && contribution_window ? WorkerContributionWindowSink(window) : WorkerContributionWindowSink{},
                    manifest ? WorkerFreshManifest(local_manifest) : WorkerFreshManifest{}, cancel);
            }
            catch (WorkerTaskDeclined const&) { connection->declined = true; throw; }
            catch (pool::UnsupportedResources const&)
            { require(!connection->logical_output_bytes, "local worker rejected resources after partial output");
              connection->resource_rejected = true; throw; }
            catch (pool::TransientTransport const&)
            { connection->retry_same_worker = true; throw; }
            if (contribution_sink) require(next_chunk == expected_chunks, "compute contributions are truncated");
            cancel.check(); connection->delivered(ids); return false;
        }
        bool future_started = false;
        auto check_optional = [&]
        {
            if (options.future_route && options.future_route->output == GenerationOutput::Fresh &&
                !future_started && Clock::now() >= options.remote_start_by)
            { connection->declined = true; throw WorkerTaskDeclined(); }
            try { cancel.check(); }
            catch (TaskCancelled const&) { if (options.future_route) connection->declined = true; throw; }
            catch (WorkerTaskTimeout const&) { if (options.future_route) connection->declined = true; throw; }
        };
        auto receive_cpu = [&]() -> std::unique_ptr<CodecScheduler::Lease>
        {
            if (!options.future_route) return cpu_lease(cancel);
            check_optional();
            if (!config.cpu_scheduler) return {};
            auto permit = options.future_route->output == GenerationOutput::Fresh ?
                std::make_unique<CodecScheduler::Lease>(*config.cpu_scheduler, std::try_to_lock, check_optional) :
                std::make_unique<CodecScheduler::Lease>(*config.cpu_scheduler, std::try_to_lock);
            if (!*permit) { connection->declined = true; throw WorkerTaskDeclined(); }
            return permit;
        };
        auto deliver_packed = [&](PackedFragmentTile const& tile, uint64_t count)
        {
            try { packed_sink(tile, count); }
            catch (WorkerTaskDeclined const&) { if (options.future_route) connection->declined = true; throw; }
        };
        bool measure_first = first_attempt && !failed_gpu && ids.size() == 1 && !manifest && !options.future_route &&
            !options.publication && !options.packed_route && options.other_work.until != Clock::time_point{} &&
            connection->lease.task.kind == pool::Kind::GenerateGpu;
        if (measure_first)
        {
            std::lock_guard lock(planning_mutex);
            if (auto route = planning.reoffer_transfer(connection->observation(), {}, options.other_work, Clock::now(),
                std::chrono::milliseconds(connection->lease.ttl_ms), cancel.deadline))
            {
                connection->declined = true;
                if (phase_timing()) std::fprintf(stderr, "[grow-pool-task] phase=reoffer worker=%s member_id=%s preferred=%s source=previous_transfer\n",
                    connection->lease.worker_identity.c_str(), group_tools::hex(ids.front()).c_str(), route->identity.c_str());
                throw ReofferMember(std::move(*route), false, connection->options.private_finish_by);
            }
        }
        auto compute = receive_cpu();
        auto const frame_bytes = connection->channel.max_frame_bytes();
        pool::Writer request(frame_bytes); pool::write_lease(request, connection->lease);
        request.u32(remaining_timeout(cancel));
        request.u8(uint8_t(operation)); request.u8(k); request.u8(strength); request.u16(uint16_t(ids.size()));
        for (auto const& id : ids) request.bytes(id); connection->input_bytes = request.data().size();
        if (auto const* trial = options.packed_route ? options.packed_route->trial.get() : nullptr)
        {
            std::lock_guard lock(planning_mutex);
            if (!planning.packed_trial_current(*trial, k, strength, Clock::now()))
            { connection->declined = true; throw PackedRouteChanged(); }
        }
        if (auto const* future = options.future_route)
        {
            auto const now = Clock::now();
            std::lock_guard lock(planning_mutex);
            if (now >= options.remote_start_by || !planning.future_current(*future, k, strength, now) ||
                now + std::chrono::nanoseconds(future->service_ns.value_or(0)) >= cancel.deadline)
            { connection->declined = true; throw WorkerTaskDeclined(); }
        }
        compute.reset(); connection->channel.send(pool::Message::Work, request.data());
        future_started = true;
        auto const work_sent = Clock::now();
        if (options.packed_route && options.packed_route->trial && phase_timing())
            std::fprintf(stderr, "[grow-pool-task] phase=packed_width_trial worker=%s member_id=%s members=%zu serial_ns=%.0Lf slow_wire_ns=%.0Lf reason=slow_transfer\n",
                connection->lease.worker_identity.c_str(), group_tools::hex(ids.front()).c_str(), ids.size(),
                options.packed_route->trial->service_ns, options.packed_route->trial->slow_wire_ns);
        auto const packed_sent = packed_sink && ids.size() == 1 && connection->planning_selection ?
            work_sent : Clock::time_point{};
        uint64_t total = 0, expected_boundaries = 0, expected_words = 0, received_words = 0;
        std::vector<std::span<uint8_t const>> chunks;
        if (contribution_sink) chunks.resize(contribution_window ?
            (manifest ? fresh_group_window_chunks : contribution_window_chunks) : 1);
        PackedMemberValidation validation; std::vector<uint32_t> boundaries; std::vector<uint64_t> words;
        bool prelude = false, delivered_prelude = false, narrow_deltas = true;
        size_t started = 0;
        PackedWordValidation checked_words;
        auto validate_words = [&](uint64_t first_word)
        { checked_words.append(k, validation.flags & PackedMemberValidation::wide_delta, boundaries, first_word, words); };
        auto complete_member = [&]
        {
            require(delivered_prelude && received_words == expected_words && checked_words.complete(k, total),
                "compute result member is truncated or has nonzero padding");
            narrow_deltas &= !(validation.flags & PackedMemberValidation::wide_delta);
        };
        bool const overlap = config.cpu_scheduler && config.cpu_scheduler->can_overlap();
        pool::Frame frame, next_frame;
        Clock::duration read_time{}, prefetched_payload_time{};
        Clock::duration payload_time{}, boundary_time{};
        auto const& fresh_progress = options.fresh_progress;
        PackedBoundaryTiming boundary_prefix;
        bool const monitor_packed = measure_first && packed_sink && reset;
        auto const feedback_path = measure_first && packed_sink ? connection->generation_path() : std::string{};
        using Phase = worker_detail::GenerationPlanning::TransferPhase;
        auto reconsider = [&](Clock::duration sample, uint64_t units, long double remaining,
                              Phase phase = worker_detail::GenerationPlanning::TransferPhase::Initial, bool early_boundary = false)
        {
            bool const partial = phase == Phase::InProgress;
            if (!partial && !early_boundary) measure_first = false;
            if (!units || remaining <= 0 || sample <= Clock::duration::zero()) return;
            auto const rate = std::chrono::duration<long double, std::nano>(sample).count() / units;
            auto const wire_left = rate * remaining;
            pool::SlowTransferTiming timing;
            if (packed_sink && connection->first_output >= work_sent)
            {
                // Packed framing gives the whole payload size. Start timing at Work to exclude waiting for a lease.
                auto const bytes = expected_boundaries * sizeof(uint32_t) + expected_words * sizeof(uint64_t);
                timing.whole_wire_ns = uint64_t(std::min(rate * bytes, static_cast<long double>(INT64_MAX)));
                timing.startup_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(connection->first_output - work_sent).count());
            }
            std::unique_lock lock(planning_mutex);
            auto now = Clock::now();
            bool const trace = phase_timing();
            auto const price = [&](bool remember) { return planning.reoffer_transfer(connection->observation(), wire_left,
                options.other_work, now, std::chrono::milliseconds(connection->lease.ttl_ms), cancel.deadline, phase,
                connection->planning_selection, remember, timing, feedback_path); };
            if ((partial || early_boundary) && now >= generation_capacity.expires)
            {
                if (!price(false)) return;
                lock.unlock();
                capacity(k, strength, cancel.deadline);
                cancel.check();
                lock.lock(); now = Clock::now();
                if (now >= generation_capacity.expires || generation_capacity.k != k ||
                    generation_capacity.strength != strength || !generation_capacity.value.control_ns) return;
            }
            auto route = price(true);
            if (trace && ((!partial && !early_boundary) || route))
            {
                auto const live = options.other_work.current(now);
                std::fprintf(stderr,
                "[grow-pool-task] phase=%s worker=%s member_id=%s remaining_wire_seconds=%.3Lf overlap_seconds=%.3f unpriced_members=%llu receivers=%u unpriced_at_submit=%llu decision=%s%s\n",
                partial ? "transfer_progress" : "first_transfer", connection->lease.worker_identity.c_str(), group_tools::hex(ids.front()).c_str(), wire_left / 1e9L,
                std::max(0., std::chrono::duration<double>(live.until - now).count()),
                static_cast<unsigned long long>(live.unpriced_members), live.receivers,
                static_cast<unsigned long long>(options.other_work.unpriced_members), route ? "reoffer" : "keep",
                early_boundary ? " source=boundary_prefix" : "");
            }
            if (!route) return;
            connection->declined = true;
            connection->rejected_wire_ns = uint64_t(std::min(wire_left, static_cast<long double>(INT64_MAX)));
            connection->rejected_timing = timing;
            if (phase_timing()) std::fprintf(stderr, "[grow-pool-task] phase=reoffer worker=%s member_id=%s preferred=%s remaining_wire_seconds=%.3Lf\n",
                connection->lease.worker_identity.c_str(), group_tools::hex(ids.front()).c_str(), route->identity.c_str(), wire_left / 1e9L);
            throw ReofferMember(std::move(*route), partial, connection->options.private_finish_by);
        };
        // Keep the previous window alongside the current one. Small frames and
        // intermittent socket waits then contribute to the same measured rate.
        struct WireSample { uint64_t bytes = 0; Clock::duration time{}; };
        WireSample previous, current;
        auto next_check = Clock::time_point::max();
        auto inspect = [&](uint64_t data, Clock::duration elapsed)
        {
            auto const now = Clock::now();
            if (now < next_check) return;
            next_check = now + pool::receive_progress_interval;
            cancel.check();
            auto const remaining = (expected_words - received_words) * sizeof(uint64_t);
            data = std::min<uint64_t>(remaining, data);
            reconsider(previous.time + current.time + elapsed, previous.bytes + current.bytes + data,
                remaining - data, Phase::InProgress);
        };
        Clock::time_point before;
        uint64_t delivery_ns = 0;
        Clock::duration checking{};
        std::function<void(size_t)> progress;
        std::function<void(size_t)> optional_progress;
        if (options.immediate_remote())
            optional_progress = [&](size_t bytes) { check_optional(); if (progress) progress(bytes); };
        auto const& read_progress = optional_progress ? optional_progress : progress;
        std::optional<OrderedWriter> reader;
        std::future<void> reading;
        // Exclude waiting for the current sink from the next socket timeout.
        // If the sink throws, the broken promise releases the reader before its buffers expire.
        std::optional<std::promise<void>> resume_read;
        std::future<void> validating;
        for (;;)
        {
            before = Clock::now(); delivery_ns = 0; checking = {};
            bool const prefetched = reading.valid();
            if (prefetched)
            {
                cancel.check(); resume_read->set_value(); reading.get();
                std::swap(frame, next_frame);
                payload_time = prefetched_payload_time;
            }
            else if (validating.valid())
            {
                // Only the validator borrows words. The wire frame can be reused
                // immediately. Deliver in order on the caller even if TLS stalls.
                auto deliver = [&]
                {
                    if (!validating.valid()) return;
                    auto const start = Clock::now();
                    validating.get(); deliver_packed({{}, words, {}}, total);
                    delivery_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                };
                try { cancel.check(); connection->channel.receive(frame, deliver, nullptr, read_progress); }
                catch (...) { deliver(); throw; }
                deliver();
            }
            else
            {
                check_optional();
                try { connection->channel.receive(frame, {}, measure_first || fresh_progress ? &payload_time : nullptr, read_progress); }
                catch (pool::TransientTransport const& error)
                {
                    if (options.future_route && std::string_view(error.what()) == "network operation timed out") check_optional();
                    throw;
                }
            }
            auto const received = Clock::now();
            auto const local_ns = delivery_ns + std::chrono::duration_cast<std::chrono::nanoseconds>(checking).count();
            connection->generation.receiver_ns += local_ns;
            if (connection->first_output != Clock::time_point{})
            {
                auto const wait = std::chrono::duration_cast<std::chrono::nanoseconds>(received - before).count() - local_ns;
                connection->generation.frame_wait_ns += wait;
                connection->generation.frame_read_ns += prefetched ?
                    uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(read_time).count()) : wait;
            }
            try { connection->check_frame(frame); }
            catch (pool::UnsupportedResources const&)
            { require(!connection->output_bytes, "compute worker rejected resources after partial output"); connection->resource_rejected = true; throw; }
            if (frame.type == pool::Message::Reply)
            {
                require(frame.payload.empty(), "invalid compute keepalive");
                if (progress)
                {
                    current.time += received - before - std::chrono::nanoseconds(delivery_ns) - checking;
                    inspect(0, {});
                }
                continue;
            }
            if (connection->first_output == Clock::time_point{}) connection->first_output = Clock::now();
            compute = receive_cpu();
            connection->output_bytes = add(connection->output_bytes, frame.payload.size());
            if (frame.type == pool::Message::End)
            {
                pool::Reader end(frame.payload);
                if (connection->channel.generation_timing())
                {
                    auto const work = end.u64(), sending = end.u64();
                    connection->worker_slots = end.u32();
                    auto const wall = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(received - connection->begin).count());
                    // Peer timings can guide scheduling only within observed
                    // owner wall time. Admission and output checks are independent.
                    if (work <= wall && sending <= wall - work)
                    { connection->generation.worker_ns = work; connection->generation.send_ns = sending; }
                }
                end.finish();
                if (packed_sink) { require(started == ids.size(), "compute batch is truncated"); complete_member(); }
                else require(next_chunk == expected_chunks, "compute contributions are truncated");
                // The socket readings exclude receiver callbacks, while the
                // worker measures sends. Use the faster side as a wire estimate.
                auto const wire = packed_sink && ids.size() == 1 && received_words && connection->lease.task.kind == pool::Kind::GenerateGpu ?
                    std::min(connection->generation.send_ns, connection->generation.frame_read_ns) : 0;
                compute.reset();
                if (options.future_route) check_optional();
                connection->delivered(ids, wire);
                return packed_sink && narrow_deltas;
            }
            pool::Reader input(frame.payload); auto const type = DataKind(input.u8());
            if (type == DataKind::Prelude)
            {
                require(bool(packed_sink) && started < ids.size(), "unexpected compute member prelude");
                if (started++) complete_member();
                delivered_prelude = false; received_words = 0; checked_words = {}; boundaries.clear();
                total = input.u64(); validation.checked_count = input.u64(); validation.flags = input.u32(); expected_boundaries = input.u64(); input.finish();
                require(total <= count_bound && total <= UINT32_MAX && expected_boundaries == PlotGroupFile::getChunkCountForK(k) + 1,
                    "compute member exceeds public parameter bound");
                require(validation.checked_count == total && !(validation.flags & ~PackedMemberValidation::known_flags) &&
                    !(validation.flags & (PackedMemberValidation::out_of_range | PackedMemberValidation::unsorted)), "invalid compute validation summary");
                expected_words = (multiply(total, k + PlotGroupFile::PROOFS_PER_CHUNK_BITS) + 63) / 64;
                // The validated prelude confirms that the sent request actually ran.
                if (packed_sent != Clock::time_point{})
                {
                    std::lock_guard lock(planning_mutex);
                    planning.receiving_packed(connection->lease, connection->planning_selection, packed_sent);
                }
                boundaries.reserve(size_t(expected_boundaries)); prelude = true;
            }
            else if (type == DataKind::Boundaries)
            {
                require(prelude && !delivered_prelude, "unexpected compute boundary window"); auto const count = input.u32();
                require(count && count <= expected_boundaries - boundaries.size(), "compute boundary window exceeds member");
                for (uint32_t i = 0; i < count; ++i) boundaries.push_back(input.u32()); input.finish();
                if (measure_first)
                {
                    boundary_time += payload_time;
                    auto const left = expected_boundaries - boundaries.size();
                    if (left)
                        if (auto sample = boundary_prefix.observe(count, packed_boundary_entries(frame_bytes), payload_time))
                        {
                            require(boundaries.front() == 0 && boundaries.back() <= total && std::is_sorted(boundaries.begin(), boundaries.end()),
                                "invalid compute member boundaries");
                            auto const remaining = left * sizeof(uint32_t) + expected_words * sizeof(uint64_t);
                            compute.reset(); reconsider(*sample, uint64_t(count) * sizeof(uint32_t), remaining, Phase::Initial, true);
                        }
                }
                if (boundaries.size() == expected_boundaries)
                {
                    require(boundaries.front() == 0 && boundaries.back() == total && std::is_sorted(boundaries.begin(), boundaries.end()),
                        "invalid compute member boundaries");
                    if (measure_first) reconsider(boundary_time, expected_boundaries * sizeof(uint32_t),
                        static_cast<long double>(expected_words) * sizeof(uint64_t));
                    if (monitor_packed)
                    {
                        previous = {expected_boundaries * sizeof(uint32_t), boundary_time};
                        next_check = Clock::now() + pool::receive_progress_interval;
                        progress = [&](size_t bytes)
                        {
                            auto const start = Clock::now();
                            // A Words frame starts with its type and 32-bit word count.
                            inspect(bytes > 5 ? bytes - 5 : 0, start - before - std::chrono::nanoseconds(delivery_ns) - checking);
                            checking += Clock::now() - start;
                        };
                    }
                    compute.reset(); deliver_packed({boundaries, {}, validation}, total); delivered_prelude = true;
                }
            }
            else if (type == DataKind::Words)
            {
                require(delivered_prelude, "compute words precede complete boundaries"); auto const count = input.u32();
                require(count && count <= expected_words - received_words && uint64_t(count) * 8 <= input.remaining(), "compute word tile exceeds member");
                words.resize(count); input.words(words); input.finish();
                auto const first_word = received_words; received_words += count;
                bool const background = overlap && config.packed_receive_overlap && !options.future_route && received_words < expected_words;
                if (!background) validate_words(first_word);
                compute.reset();
                if (progress)
                {
                    current.bytes += uint64_t(count) * sizeof(uint64_t);
                    current.time += received - before - std::chrono::nanoseconds(delivery_ns) - checking;
                    if (received_words == expected_words) progress = {};
                    else inspect(0, {});
                    if (current.time >= std::chrono::seconds(1)) { previous = current; current = {}; }
                }
                if (background) validating = config.cpu_scheduler->submit([&, first_word] { validate_words(first_word); });
                else deliver_packed({{}, words, {}}, total);
            }
            else if (type == DataKind::FreshManifest)
            {
                auto const payload = input.u64(), largest = input.u64(); auto const value = input.bytes(32); input.finish();
                std::array<uint8_t, 32> digest{};
                require(value.size() == digest.size(), "invalid fresh group digest");
                std::copy(value.begin(), value.end(), digest.begin()); compute.reset();
                receive_manifest(payload, largest, digest);
            }
            else if (type == DataKind::Contributions)
            {
                require(contribution_sink && (!manifest || received_manifest), "unexpected compute contribution stream");
                if (!measure_first && overlap && config.contribution_read_ahead && contribution_window && !options.future_route &&
                    (!manifest || options.fresh_read_ahead))
                {
                    if (!reader) reader.emplace([] {});
                    auto ready = resume_read.emplace().get_future().share();
                    reading = reader->submit([&, ready]
                    {
                        auto const start = Clock::now();
                        Clock::duration paused{};
                        connection->channel.receive(next_frame, [&]
                        { auto const begin = Clock::now(); ready.get(); paused = Clock::now() - begin; },
                            fresh_progress ? &prefetched_payload_time : nullptr);
                        read_time = Clock::now() - start - paused;
                    });
                }
                Clock::duration sink_time{};
                while (input.remaining())
                {
                    uint64_t const first = next_chunk;
                    size_t count = 0;
                    do
                    {
                        auto const ordinal = input.u64(); auto const members = input.u16(); auto const bytes = input.bytes(frame_bytes);
                        check_contribution(ordinal, members, bytes);
                        chunks[count++] = bytes;
                    } while (contribution_window && input.remaining() && count < chunks.size() &&
                        (!independent || next_chunk % chunks_per_group));
                    if (measure_first)
                    {
                        // The first callback may cover only part of a transport frame.
                        // Count that whole frame before using its payload read time.
                        auto rest = input; uint64_t frame_chunks = count;
                        while (rest.remaining())
                        {
                            require(rest.u64() == frame_chunks && rest.u16() == members_per_chunk && !rest.bytes(frame_bytes).empty(),
                                "invalid compute contribution order or membership");
                            ++frame_chunks;
                        }
                        require(frame_chunks <= expected_chunks, "compute contribution frame exceeds its member");
                        reconsider(payload_time, frame_chunks, expected_chunks - frame_chunks);
                    }
                    compute.reset();
                    auto const sink_started = fresh_progress ? Clock::now() : Clock::time_point{};
                    try
                    {
                        if (contribution_window) contribution_window(first, {chunks.data(), count}, uint16_t(members_per_chunk));
                        else contribution_sink(first, chunks[0], uint16_t(members_per_chunk));
                    }
                    catch (WorkerTaskDeclined const&) { connection->declined = true; throw; }
                    catch (TaskCancelled const&) { if (options.future_route) connection->declined = true; throw; }
                    catch (WorkerTaskTimeout const&) { if (options.future_route) connection->declined = true; throw; }
                    if (fresh_progress) sink_time += Clock::now() - sink_started;
                    compute = receive_cpu();
                }
                if (fresh_progress)
                    fresh_progress(next_chunk, frame.payload.size(), uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(payload_time).count()),
                        uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(sink_time).count()));
            }
            else throw std::runtime_error("unexpected compute generation data");
            compute.reset();
            connection->generation.receiver_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - received).count();
        }
    }
    catch (TaskCancelled const&) { if (options.immediate_remote()) throw WorkerTaskDeclined(); throw; }
    catch (pool::TransientTransport const&) { cancel.check(); throw; }
    bool generate(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
                  WorkerPackedSink const& packed_sink, WorkerContributionSink const& contribution_sink,
                  WorkerCancellation cancel, WorkerTaskIdentity identity,
                  WorkerContributionWindowSink const& contribution_window = {}, WorkerFreshManifest const& manifest = {},
                  bool independent = false, bool admitted = false, WorkerTaskOptions const& options = {},
                  std::span<WorkerGenerationReceipt const> receipts = {}, WorkerPackedReset const& reset = {},
                  std::unique_ptr<WorkerLocalGrant> private_grant = {})
    {
        cancel = cancellation(cancel);
        require(!ids.empty() && ids.size() <= pool::max_generation_batch_members,
            "invalid compute generation batch");
        if (config.local_only && options.immediate_remote()) throw WorkerTaskDeclined();
        std::optional<GenerationLease> admission;
        if (private_grant && !admitted)
        {
            // Give reserved private work only an immediately available owner
            // task slot. Once queued, ordinary pooled work can use this device.
            try { admission.emplace(*this, ids.size(), cancel, false); }
            catch (WorkerTaskDeclined const&) { private_grant.reset(); }
        }
        if (!admission && !admitted) admission.emplace(*this, ids.size(), cancel, !options.immediate_remote());
        if (config.local_only && manifest) throw WorkerTaskDeclined();
        if (config.local_only)
        {
            WorkerGenerationAssignment assignment; assignment.start(options.other_work.receipt, unsigned(ids.size()));
            generate_private(k, strength, ids, packed_sink, contribution_sink, cancel, std::move(private_grant));
            assignment.delivered(); return false;
        }
        if (identity.task_id.empty()) identity.task_id = pool::random_token();
        std::optional<FailedGpuGeneration> failed_gpu;
        std::optional<WorkerTaskOptions> reoffered;
        for (unsigned failed = 0;; ++failed)
        {
            try { return generate_once(k, strength, ids, packed_sink, contribution_sink, cancel, identity, contribution_window,
                manifest, independent, reoffered ? *reoffered : options, failed_gpu ? &*failed_gpu : nullptr,
                !reoffered, receipts, reset, std::move(private_grant)); }
            catch (ReofferMember const& move)
            {
                if (options.future_route) throw;
                cancel.check();
                if (move.partial) reset();
                reoffered = options;
                reoffered->other_work = Clock::now(); reoffered->other_work.receipt = options.other_work.receipt;
                reoffered->preferred_generation = move.preferred;
                reoffered->private_finish_by = move.private_finish_by;
            }
            catch (FailedGpuGeneration const& error)
            {
                // Abandon fences this instance for the same job and attempt
                // sequence. Take one immediately available alternative.
                if (failed_gpu || options.future_route) throw;
                failed_gpu = error; cancel.check();
            }
            catch (pool::UnsupportedResources const&)
            {
                // A refused batch may need a different shape. Its owner must
                // split it under new identities rather than silently changing
                // the body of this logical task or waiting on excluded offers.
                if (options.immediate_remote() || ids.size() > 1 || failed >= pool::max_retry_failures) throw;
                cancel.check();
            }
        }
    }

    void contribute_member(uint8_t k, uint8_t strength, std::array<uint8_t, 32> const& id,
        WorkerContributionSink const& sink, WorkerContributionWindowSink const& window,
        WorkerCancellation cancel, WorkerTaskIdentity identity, unsigned maximum, WorkerGenerationWindow other_work)
    {
        cancel = cancellation(cancel);
        GenerationLease admission(*this, 1, cancel);
        PendingMember member{k, strength, id, window, cancel, other_work};
        std::array<PendingMember*, pool::max_generation_batch_members> selected{};
        std::array<std::array<uint8_t, 32>, pool::max_generation_batch_members> ids;
        size_t count = 0;
        {
            std::unique_lock lock(pending_mutex);
            pending_members.push_back(&member);
            pending_changed.notify_all();
            while (!member.done && (sending_members || pending_members.front() != &member))
            {
                if (!member.selected)
                {
                    try { cancel.check(); }
                    catch (...) { std::erase(pending_members, &member); pending_changed.notify_all(); throw; }
                }
                pending_changed.wait_for(lock, std::chrono::milliseconds(25));
            }
            if (!member.done)
            {
                // Give simultaneously admitted receivers a single scheduling
                // turn to join. Never wait for a destination to become ready.
                if (pending_members.size() == 1)
                    pending_changed.wait_for(lock, std::chrono::milliseconds(2), [&] { return pending_members.size() > 1; });
                sending_members = true;
                while (count < maximum && !pending_members.empty())
                {
                    auto* next = pending_members.front();
                    if (next->k != k || next->strength != strength) break;
                    pending_members.pop_front(); next->selected = true;
                    selected[count] = next; ids[count++] = next->id;
                }
            }
        }
        if (count)
        {
            bool emitted = false, retry_single = false;
            std::exception_ptr failure;
            std::array<std::exception_ptr, pool::max_generation_batch_members> receiver_errors;
            try
            {
                WorkerTaskOptions options; options.other_work = selected[0]->other_work;
                for (size_t i = 0; i < count; ++i)
                {
                    cancel.deadline = std::min(cancel.deadline, selected[i]->cancel.deadline);
                    if (count > 1) options.other_work = std::min(options.other_work.priced_until(), selected[i]->other_work.priced_until());
                }
                if (count > 1)
                    options.selected = [&](WorkerTaskObservation const& assigned)
                    {
                        if (capacity(k, strength, cancel.deadline).slots < 2) return true;
                        std::lock_guard lock(planning_mutex);
                        retry_single = planning.repartition_contributions(assigned, Clock::now(), options.other_work.priced_until(), cancel.deadline) != 0;
                        return !retry_single;
                    };
                uint64_t const chunks = PlotGroupFile::getChunkCountForK(k);
                auto receive = [&](uint64_t first, std::span<std::span<uint8_t const> const> bytes, uint16_t members)
                {
                    auto const index = first / chunks;
                    auto& recipient = *selected.at(index);
                    if (receiver_errors[index]) return;
                    try {
                        recipient.cancel.check(); emitted = true;
                        recipient.window(first % chunks, bytes, members);
                    } catch (...) {
                        if (count == 1) throw;
                        // A destination can fill midway through its member.
                        // Drain that member while delivering to the other owners.
                        receiver_errors[index] = std::current_exception();
                    }
                };
                auto one = [&](uint64_t first, std::span<uint8_t const> bytes, uint16_t members)
                { receive(first, {&bytes, 1}, members); };
                std::array<WorkerGenerationReceipt, pool::max_generation_batch_members> receipts;
                if (count > 1) for (size_t i = 0; i < count; ++i) receipts[i] = selected[i]->other_work.receipt;
                generate(k, strength, std::span(ids).first(count), {}, one, cancel,
                    count == 1 ? identity : WorkerTaskIdentity{}, receive, {}, count > 1, true, options,
                    std::span(receipts).first(count > 1 ? count : 0));
            }
            catch (WorkerTaskDeclined const&)
            {
                if (!retry_single || emitted) failure = std::current_exception();
            }
            catch (pool::UnsupportedResources const&)
            {
                if (count > 1 && !emitted) retry_single = true;
                else failure = std::current_exception();
            }
            catch (...) { failure = std::current_exception(); }
            std::lock_guard lock(pending_mutex);
            for (size_t i = 0; i < count; ++i)
            {
                selected[i]->done = true; selected[i]->failure = receiver_errors[i] ? receiver_errors[i] : failure;
                selected[i]->retry_single = retry_single;
            }
            sending_members = false;
            pending_changed.notify_all();
        }
        if (member.failure)
        {
            if (other_work.receipt.progress) other_work.receipt.progress->retry(other_work.receipt.first, 1);
            std::rethrow_exception(member.failure);
        }
        if (member.retry_single) generate(k, strength, {&id, 1}, {}, sink, member.cancel, identity, window, {}, false, true,
            {.other_work = other_work});
    }
};

WorkerClient::WorkerClient(WorkerClientConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
WorkerClient::~WorkerClient() = default;
bool WorkerClient::local_available() const
{
    if (impl_->config.acquire_private_generation) return true;
    if (impl_->config.local_only) return impl_->config.local_service || impl_->config.local_service_provider;
    return bool(impl_->local_service());
}
bool WorkerClient::local_available(uint8_t k, uint8_t strength) const
{
    if (impl_->config.acquire_private_generation && impl_->config.private_generation_capacity)
        return impl_->config.private_generation_capacity(k, strength).slots != 0;
    return local_available();
}
bool WorkerClient::generate(uint8_t k, uint8_t strength, std::array<uint8_t, 32> const& id,
    WorkerPackedSink const& sink, WorkerCancellation cancel, WorkerTaskIdentity identity, WorkerGenerationWindow other_work,
    WorkerPackedReset const& reset, Clock::time_point remote_start_by, WorkerFutureRoute const* future_route)
{
    auto private_grant = other_work.private_singleton ? other_work.private_singleton->take(k, strength, id) : nullptr;
    cancel = impl_->cancellation(cancel);
    std::span<std::array<uint8_t, 32> const> ids{&id, 1};
    WorkerTaskOptions options; options.other_work = std::move(other_work); options.remote_start_by = remote_start_by;
    options.publication = impl_->publication_for(ids, false);
    if (options.publication || options.immediate_remote() || future_route) private_grant.reset();
    if (future_route)
    {
        require(future_route->output == GenerationOutput::Packed && future_route->width == 1, "invalid future packed route");
        impl_->apply_future(options, k, strength, *future_route, cancel);
    }
    try { return impl_->generate(k, strength, ids, sink, {}, cancel, std::move(identity), {}, {}, false, false, options, {}, reset,
        std::move(private_grant)); }
    catch (WorkerTaskDeclined const&) { if (options.publication) throw WorkerPublicationChanged(); throw; }
}
bool WorkerClient::generate_packed(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
    WorkerPackedSink const& sink, WorkerCancellation cancel, WorkerTaskIdentity identity, WorkerGenerationWindow other_work,
    WorkerPackedRoute const* batch_route, bool* reprice_unstarted)
{
    if (reprice_unstarted) *reprice_unstarted = false;
    if (ids.size() == 1) return generate(k, strength, ids.front(), sink, cancel, std::move(identity), other_work);
    cancel = impl_->cancellation(cancel);
    if (batch_route && batch_route->trial && batch_route->trial->width != ids.size())
    {
        if (reprice_unstarted) { *reprice_unstarted = true; return false; }
        batch_route = nullptr;
    }
    WorkerTaskOptions options; options.other_work = other_work;
    options.publication = impl_->publication_for(ids, false);
    bool split = false;
    if (ids.size() > 1 && !impl_->config.local_only)
    {
        bool const paid = batch_route && batch_route->paid_width == ids.size();
        if (batch_route && !batch_route->route.identity.empty() && (!batch_route->paid_width || paid))
            options.packed_route = batch_route;
        // The independently funded peers still explore using their own horizon.
        // Only this exact batch takes the broker's paid-route preference.
        if (paid) { options.other_work = Clock::now(); options.other_work.receipt = other_work.receipt; }
        else options.selected = [&](auto const& assigned)
        {
            std::lock_guard lock(impl_->planning_mutex);
            if (batch_route && batch_route->trial && !impl_->planning.packed_trial_current(*batch_route->trial, k, strength, Clock::now()))
                throw PackedRouteChanged();
            split = impl_->planning.needs_first_member(assigned); return !split;
        };
    }
    try { return impl_->generate(k, strength, ids, sink, {}, cancel, std::move(identity), {}, {}, false, false, options); }
    catch (WorkerPublicationChanged const&) { throw; }
    catch (PackedRouteChanged const&) { if (options.publication) throw WorkerPublicationChanged(); }
    catch (WorkerTaskDeclined const&) { if (options.publication) throw WorkerPublicationChanged(); if (!split) throw; }
    // No plot ID or output was sent. Retain ordered packed delivery and the
    // original deadline across new identities for the disjoint member sets.
    if (batch_route && batch_route->trial)
    {
        cancel.check();
        if (reprice_unstarted) { *reprice_unstarted = true; return false; }
        batch_route = nullptr;
    }
    if (batch_route && batch_route->paid_width)
    {
        {
            std::lock_guard lock(impl_->planning_mutex);
            if (impl_->independent_packed.lock() == batch_route->placement) impl_->independent_packed.reset();
        }
        cancel.check();
        if (reprice_unstarted && options.packed_route && options.packed_route->paid_width == ids.size())
        { *reprice_unstarted = true; return false; }
        // A caller with one ordered sink can retry its suffix after delivering
        // the first member. The withdrawn price never authorizes another width.
        bool checked = true;
        for (size_t i = 0; i < ids.size(); ++i)
        {
            auto const suffix = other_work.at(other_work.receipt.first + unsigned(i));
            if (i && ids.size() - i > 1)
                if (auto route = priced_packed_route(k, strength, unsigned(ids.size() - i), cancel))
                    return generate_packed(k, strength, ids.subspan(i), sink, cancel, {}, suffix, &*route) && checked;
            checked = generate(k, strength, ids[i], sink, cancel, {}, suffix) && checked;
        }
        return checked;
    }
    auto first = generate(k, strength, ids.front(), sink, cancel, {}, other_work);
    auto rest = generate_packed(k, strength, ids.subspan(1), sink, cancel, {},
        other_work.at(other_work.receipt.first + 1), batch_route);
    return first && rest;
}
void WorkerClient::contributions(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
    WorkerContributionSink const& sink, WorkerCancellation cancel, WorkerTaskIdentity identity,
    WorkerContributionWindowSink const& window, WorkerFreshManifest const& manifest, bool independent, bool coalesce_singletons,
    WorkerGenerationWindow other_work, bool fresh_read_ahead, FreshAdmission fresh, WorkerFutureRoute const* future_route)
{
    if (independent)
    {
        require(!impl_->config.local_only && !manifest && window && impl_->config.generation_kind != pool::Kind::GenerateCpu,
            "independent contributions require a pooled GPU receiver");
        impl_->generate(k, strength, ids, {}, sink, cancel, std::move(identity), window, {}, true, false, {.other_work = other_work});
        return;
    }
    if (coalesce_singletons && ids.size() == 1 && window && !manifest)
    {
        if (auto const width = independent_contribution_width(k, strength); width > 1)
        {
            impl_->contribute_member(k, strength, ids.front(), sink, window, cancel, std::move(identity), width, other_work);
            return;
        }
    }
    WorkerTaskOptions options; options.other_work = other_work; options.fresh_read_ahead = fresh_read_ahead;
    options.immediate_fresh = manifest && fresh.immediate;
    options.fresh_manifest_route = std::move(fresh.manifest_route);
    if (manifest)
    {
        options.fresh_progress = std::move(fresh.progress);
        options.accept_fresh_route = std::move(fresh.accept_route);
        options.publication = impl_->publication_for(ids, true);
    }
    if (future_route)
    {
        require(manifest && window && !independent && ids.size() > 1 && future_route->output == GenerationOutput::Fresh &&
            future_route->width == ids.size(), "invalid staged fresh route");
        impl_->apply_future(options, k, strength, *future_route, cancel);
    }
    else if (manifest && ids.size() > 1)
        options.selected = [&](auto const& assigned)
        {
            std::lock_guard lock(impl_->planning_mutex);
            auto const deadline = fresh.automatic && !options.publication ? cancel.deadline : Clock::time_point{};
            return !impl_->planning.needs_first_member(assigned, Clock::now(), deadline, fresh.measured_roster.get());
        };
    impl_->generate(k, strength, ids, {}, sink, cancel, std::move(identity), window, manifest, false, false, options);
}
unsigned WorkerClient::try_contributions(uint8_t k, uint8_t strength, std::span<std::array<uint8_t, 32> const> ids,
    WorkerContributionSink const& sink, WorkerCancellation cancel, WorkerTaskIdentity identity,
    WorkerContributionWindowSink const& window, bool independent, WorkerGenerationWindow other_work)
{
    require(ids.size() > 1 && window, "adaptive encoding requires a multi-member contribution receiver");
    unsigned first = 0;
    WorkerTaskOptions options;
    options.other_work = other_work;
    if (!independent) options.queued_generation = [&](unsigned width)
    {
        if (width < ids.size()) return true;
        std::lock_guard lock(impl_->planning_mutex);
        if (!impl_->planning.defer_queued_joint(k, strength, unsigned(ids.size()))) return true;
        first = unsigned(ids.size()); return false;
    };
    options.selected = [&](WorkerTaskObservation const& selected)
    {
        auto const capacity = independent ? generation_capacity(k, strength) : impl_->capacity(k, strength, cancel.deadline);
        // A signed joint lease can identify a second route before the
        // capacity cache includes it. The complete roster still identifies
        // whether the measured route can receive the split.
        if (capacity.slots < 2 && (independent || !capacity.roster || !capacity.roster->complete)) return true;
        std::lock_guard lock(impl_->planning_mutex);
        first = impl_->planning.repartition_contributions(selected, Clock::now(), options.other_work.priced_until(), cancel.deadline);
        return !first;
    };
    try { impl_->generate(k, strength, ids, {}, sink, cancel, std::move(identity), window, {}, independent, false, options); }
    catch (WorkerTaskDeclined const&) { if (!first) throw; }
    return first;
}
void WorkerClient::generate_local(uint8_t k, uint8_t strength, std::array<uint8_t, 32> const& id,
    WorkerPackedSink const& sink, WorkerCancellation cancel)
{
    cancel = impl_->cancellation(cancel); Impl::GenerationLease admission(*impl_, 1, cancel);
    if (impl_->config.acquire_private_generation) return impl_->generate_private(k, strength, {&id, 1}, sink, {}, cancel);
    auto local = impl_->local_service(); require(bool(local), "local compute fallback was not configured");
    local->generate_local(k, strength, id, sink, cancel, impl_->config.generation_kind, impl_->local_admission());
}
void WorkerClient::contributions_local(uint8_t k, uint8_t strength,
    std::span<std::array<uint8_t, 32> const> ids, WorkerContributionSink const& sink, WorkerCancellation cancel)
{
    require(!ids.empty() && ids.size() <= pool::max_generation_batch_members,
        "local compute fallback was not configured or exceeds its batch limit");
    cancel = impl_->cancellation(cancel); Impl::GenerationLease admission(*impl_, ids.size(), cancel);
    if (impl_->config.acquire_private_generation) return impl_->generate_private(k, strength, ids, {}, sink, cancel);
    auto local = impl_->local_service(); require(bool(local), "local compute fallback was not configured");
    local->contributions_local(k, strength, ids, sink, cancel, impl_->config.generation_kind, impl_->local_admission());
}
std::vector<std::vector<uint8_t>> WorkerClient::encode(uint8_t k, std::span<WorkerChunkInput const> chunks,
    uint64_t maximum, WorkerCancellation cancel, WorkerTaskIdentity identity, WorkerEncodedValidator const& validator,
    WorkerTaskOptions const& options)
try
{
    require(!impl_->config.local_only, "local-only compute client does not support remote encoding");
    cancel = impl_->cancellation(cancel); (void)parameters(k, 2);
    require(!chunks.empty() && chunks.size() <= impl_->config.max_window_chunks &&
        maximum && maximum <= impl_->config.max_task_bytes,
        "compute packing request exceeds configured window");
    auto compute = impl_->cpu_lease(cancel);
    pool::Writer payload(uint32_t(impl_->config.max_task_bytes)); payload.u32(uint32_t(chunks.size()));
    for (auto const& chunk : chunks)
    {
        require(chunk.contributions.size() <= UINT16_MAX && chunk.new_members.size() <= UINT16_MAX, "compute packing membership exceeds format");
        payload.u64(chunk.ordinal); payload.u16(chunk.old_members); payload.bytes(chunk.old_chunk); payload.u16(uint16_t(chunk.contributions.size()));
        for (auto const& contribution : chunk.contributions) { payload.u16(contribution.members); payload.bytes(contribution.bytes); }
        payload.u16(uint16_t(chunk.new_members.size()));
        for (auto values : chunk.new_members)
        { require(values.size() <= UINT32_MAX, "compute raw chunk exceeds bounded window"); payload.u32(uint32_t(values.size())); for (auto value : values) payload.u64(value); }
    }
    compute.reset();
    auto connection = impl_->connect(pool::Kind::Pack, k, 2, payload.data().size(),
        add(multiply(payload.data().size(), 20), ChunkCodec::estimate_work(k, 0, 0)), Operation::Encode, identity, cancel, options,
        uint32_t(chunks.size()), maximum);
    if (connection->local_direct)
    {
        std::vector<std::vector<uint8_t>> output(chunks.size());
        connection->logical_input_bytes = payload.data().size();
        try
        {
            connection->local_service->encode_assigned(connection->lease, payload.data(), maximum,
                [&](size_t index, std::span<uint8_t const> bytes)
                { require(index < output.size(), "local worker returned an invalid encoded chunk");
                  connection->logical_output_bytes = add(connection->logical_output_bytes, bytes.size());
                  output[index].assign(bytes.begin(), bytes.end()); }, cancel);
        }
        catch (pool::TransientTransport const&)
        { connection->retry_same_worker = true; throw; }
        if (validator) { compute = impl_->cpu_lease(cancel); validator(output); compute.reset(); }
        cancel.check(); connection->delivered(); return output;
    }
    auto const frame_bytes = connection->channel.max_frame_bytes();
    pool::Writer request(frame_bytes); pool::write_lease(request, connection->lease);
    request.u32(impl_->remaining_timeout(cancel));
    request.u8(uint8_t(Operation::Encode)); request.u8(k); request.u8(2); request.u64(payload.data().size()); request.u64(maximum);
    connection->input_bytes = add(request.data().size(), payload.data().size());
    connection->channel.send(pool::Message::Work, request.data());
    send_blob(connection->channel, pool::Message::Data, payload.data(), cancel);
    std::vector<std::vector<uint8_t>> output(chunks.size());
    std::vector<size_t> written(chunks.size(), 0);
    uint64_t size = 0; size_t current = 0, announced = 0;
    for (;;)
    {
        cancel.check(); auto frame = connection->channel.receive(); connection->check_frame(frame);
        if (frame.type == pool::Message::Reply) { require(frame.payload.empty(), "invalid compute keepalive"); continue; }
        if (connection->first_output == Clock::time_point{}) connection->first_output = Clock::now();
        compute = impl_->cpu_lease(cancel);
        connection->output_bytes = add(connection->output_bytes, frame.payload.size());
        if (frame.type == pool::Message::End)
        {
            require(frame.payload.empty() && announced == chunks.size() && current + 1 == chunks.size() &&
                written.back() == output.back().size(), "compute encoded window is truncated");
            compute.reset();
            if (validator) { compute = impl_->cpu_lease(cancel); validator(output); compute.reset(); }
            cancel.check(); connection->delivered(); return output;
        }
        if (frame.type == pool::Message::Result)
        {
            pool::Reader input(frame.payload); auto const index = input.u32(); auto const bytes = input.u64(); input.finish();
            require(index == announced && index < chunks.size() && bytes && bytes <= SIZE_MAX &&
                (!index || written[index - 1] == output[index - 1].size()), "invalid compute encoded block announcement");
            size = add(size, bytes); require(size <= maximum, "compute encoded output exceeds owner admission");
            output[index] = std::vector<uint8_t>(size_t(bytes));
            require(output[index].capacity() == bytes, "compute output allocator exceeded exact owner admission");
            ++announced; compute.reset(); continue;
        }
        pool::Reader input(frame.payload); require(DataKind(input.u8()) == DataKind::Encoded, "unexpected compute codec output");
        auto const index = input.u32(); auto const offset = input.u64(); auto const bytes = input.bytes(frame_bytes); input.finish();
        require(index < announced && (index == current || (index == current + 1 && written[current] == output[current].size())) &&
            offset == written[index] && !bytes.empty() && bytes.size() <= output[index].size() - written[index], "invalid compute encoded block order");
        current = index; std::copy(bytes.begin(), bytes.end(), output[index].begin() + written[index]); written[index] += bytes.size();
        compute.reset();
    }
}
catch (pool::TransientTransport const&) { cancel.check(); throw; }
WorkerStats WorkerClient::stats() const
{
    return {impl_->input_bytes.load(), impl_->output_bytes.load(), impl_->generations.load(),
        impl_->contributions.load(), impl_->codecs.load(), impl_->failures.load(),
        impl_->local_tasks.load(), impl_->task_elapsed_ns.load(),
        impl_->peak_generation_members.load(), impl_->peak_active_generation.load(), impl_->timed_generation_tasks.load(),
        {impl_->worker_ns.load(), impl_->send_ns.load(), impl_->frame_wait_ns.load(), impl_->receiver_ns.load(), impl_->frame_read_ns.load()},
        impl_->independent_tasks.load(), impl_->independent_members.load()};
}
unsigned WorkerClient::max_window_chunks() const { return impl_->config.max_window_chunks; }
WorkerGenerationEstimate WorkerClient::generation_estimate(uint8_t k, uint8_t strength, GenerationOutput output,
                                                          unsigned active, unsigned batch, uint64_t horizon_members) const
{
    (void)generation_capacity(k, strength);
    std::lock_guard lock(impl_->planning_mutex);
    return impl_->planning.estimate(k, strength, impl_->config.generation_kind, output, active, batch,
        Clock::now(), horizon_members);
}
uint64_t WorkerClient::max_task_bytes() const { return impl_->config.max_task_bytes; }
std::shared_ptr<WorkerPublication> WorkerClient::publication_route(uint8_t k, uint8_t strength,
    std::span<std::array<uint8_t, 32> const> ids) const
{
    auto& impl = *impl_;
    if (impl.config.local_only || !impl.config.generation_path || ids.empty() || ids.size() > pool::max_generation_batch_members) return {};
    auto const capacity = generation_capacity(k, strength); auto const& a = capacity.availability.admission;
    if (capacity.slots != 1 || capacity.batch < ids.size() || !capacity.roster || !capacity.roster->complete ||
        capacity.roster->routes.size() != 1 || !a) return {};
    try
    {
        WorkerCancellation cancel; cancel.deadline = Clock::now() + std::chrono::milliseconds(std::min(250u, impl.config.task_timeout_ms));
        pool::OwnerSession session;
        pool::Task task; task.compatibility = impl.config.compatibility; task.kind = impl.config.generation_kind;
        task.k = k; task.strength = strength; task.work_units = ids.size(); task.resources.cpu_threads = impl.config.generation_threads;
        auto held = impl.reserve_broker(task, capacity.roster->routes.front().identity);
        if (!held) return {};
        auto& peer = *held->peer; auto control = peer.broker.with_deadline(cancel.deadline);
        { auto lock = impl.sequence_lock(peer, cancel); impl.prepare_session_locked(peer, control, session, false); }
        auto const confirmed = control.publication_route(session, task); auto const& r = capacity.roster->routes.front();
        if (!confirmed || confirmed->identity != r.identity || confirmed->instance != r.instance || confirmed->endpoint != r.endpoint ||
            !pool::numeric_host(r.endpoint.host)) return {};
        uint32_t adapter = 0; auto const local = pool::local_address(r.endpoint, cancel.deadline, &adapter);
        // Same-host sockets have no physical ingress. A pair of identical,
        // canonical numeric loopback addresses is still an exact local path.
        bool const loopback = local == r.endpoint.host && (local == "127.0.0.1" || local == "::1");
        if (local.empty() || (!adapter && !loopback)) return {};
        auto observed = std::make_shared<WorkerPublication>(); observed->route = *confirmed;
        observed->host = r.host; observed->gpu = r.gpu_identity; observed->loopback = loopback;
        observed->path = impl.config.generation_path(r, local, adapter); if (observed->path.empty()) return {};
        observed->ids.assign(ids.begin(), ids.end()); observed->k = k; observed->strength = strength;
        { std::lock_guard lock(impl.planning_mutex); impl.publication = observed; impl.watching_publication.store(true, std::memory_order_relaxed); }
        return observed;
    }
    catch (...) { return {}; } // No optional observation can delay a real lease past its normal deadline.
}
WorkerGenerationCapacity WorkerClient::generation_capacity(uint8_t k, uint8_t strength, bool include_private) const
{
    auto result = impl_->capacity(k, strength);
    if (include_private && impl_->config.private_generation_capacity)
    {
        auto const local = impl_->config.private_generation_capacity(k, strength);
        result.private_pending = local.private_pending;
        result.private_slots = std::min(local.slots, UINT32_MAX - result.slots);
        // Independent delivery needs a pooled GPU. Leave ordinary members
        // for private slots while retaining each pooled batch width.
        if (result.private_slots)
        {
            result.batch = std::max(result.batch, local.batch);
            result.slots += result.private_slots;
            result.availability.independent_batch = 0;
        }
    }
    return result;
}
std::optional<WorkerFutureRoute> WorkerClient::future_packed_route(uint8_t k, uint8_t strength,
    Clock::time_point need_by, WorkerCancellation cancel) const
{
    return impl_->future_route(k, strength, 1, GenerationOutput::Packed, need_by, cancel);
}

std::optional<WorkerFutureRoute> WorkerClient::future_fresh_route(uint8_t k, uint8_t strength, unsigned width,
    Clock::time_point need_by, WorkerCancellation cancel, WorkerSharedFresh const& shared) const
{
    if (width <= 1 || width > pool::max_generation_batch_members) return {};
    return impl_->future_route(k, strength, width, GenerationOutput::Fresh, need_by, cancel, shared);
}

std::optional<WorkerFutureRoute> WorkerClient::Impl::future_route(uint8_t k, uint8_t strength, unsigned width, GenerationOutput output,
    Clock::time_point need_by, WorkerCancellation cancel, WorkerSharedFresh const& shared)
{
    if (config.local_only || config.generation_kind == pool::Kind::GenerateCpu || !config.generation_path ||
        config.max_active_generation < 2) return {};
    try
    {
        cancel = cancellation(cancel);
        need_by = std::min(need_by, cancel.deadline);
        auto const deadline = std::min(need_by, Clock::now() + std::chrono::milliseconds(250));
        auto const peers = broker_routes();
        if (peers.size() != 1) return {}; // Competing reservations must come from one complete snapshot.
        auto const observed = capacity(k, strength, deadline);
        if (!observed.roster || !observed.roster->complete || observed.roster->routes.size() < 2 || !observed.control_ns) return {};
        auto const status_start = Clock::now();
        auto const page = peers.front()->broker.with_deadline(deadline).status();
        using Nanoseconds = std::chrono::nanoseconds;
        auto const status_ns = uint64_t(Nanoseconds(Clock::now() - status_start).count());
        if (page.next_cursor || page.queued || page.worker_records.size() != page.workers) return {};
        using Offer = worker_detail::GenerationPlanning::FutureOffer;
        std::vector<Offer> offers; offers.reserve(page.worker_records.size());
        for (auto const& worker : page.worker_records)
        {
            Offer offer{nullptr, worker.capacity, worker.reserved, 0, {}};
            if (worker.admission == pool::WorkerAdmission::Accepting && worker.compatibility == config.compatibility &&
                (worker.capabilities & pool::capability(pool::Kind::GenerateGpu)) && pool::numeric_host(worker.endpoint.host))
            {
                auto const at = std::find_if(observed.roster->routes.begin(), observed.roster->routes.end(), [&](auto const& route)
                { return route.identity == worker.identity && route.instance == worker.instance && route.endpoint == worker.endpoint; });
                if (at != observed.roster->routes.end() && at->gpu_slots)
                {
                    auto const local = pool::local_address(worker.endpoint, deadline, &offer.ingress);
                    offer.path = config.generation_path(*at, local, offer.ingress);
                    offer.route = &*at;
                }
            }
            offers.push_back(std::move(offer));
        }
        cancel.check();
        auto const now = Clock::now();
        std::lock_guard lock(planning_mutex);
        auto const& hint = generation_capacity;
        if (hint.value.roster != observed.roster || now >= hint.expires || now >= deadline) return {};
        auto const control = std::max(observed.control_ns, status_ns);
        return planning.future_route(k, strength, offers, config.generation_threads, control,
            unsigned(active_generation.load()), config.max_active_generation, now, need_by, hint.expires, output, width, shared);
    }
    catch (std::exception const&) { return {}; } // An optional probe cannot block the foreground.
}
WorkerGenerationCapacity WorkerClient::Impl::capacity(uint8_t k, uint8_t strength, Clock::time_point deadline,
                                                      pool::Lease const* assigned)
{
    if (config.local_only) return {};
    auto& hint = generation_capacity;
    std::unique_lock refresh(capacity_refresh_mutex, std::try_to_lock);
    uint64_t before;
    {
        std::lock_guard lock(planning_mutex);
        bool const same_shape = hint.k == k && hint.strength == strength;
        // Other plotting threads can keep using the cached advisory value
        // while one fetches the next snapshot. They still acquire real leases.
        if (!refresh.owns_lock()) return same_shape ? hint.value : WorkerGenerationCapacity{};
        if (same_shape && Clock::now() < hint.expires && (!assigned || !unlisted_route(*assigned))) return hint.value;
        before = planning.selections();
    }
    WorkerGenerationCapacity result;
    auto peers = broker_routes();
    auto until = std::min(deadline, Clock::now() + std::chrono::milliseconds(250));
    std::shared_ptr<pool::GenerationRoster> roster;
    std::set<std::string> observed_pools;
    bool full_admission = true;
    if (peers.size() > 1) roster = std::make_shared<pool::GenerationRoster>();
    result.availability.codec_available = result.availability.concurrent_codec = peers.size() == 1;
    size_t const first = peers.empty() ? 0 : next_capacity_peer % peers.size();
    for (size_t index = 0; index < peers.size(); ++index)
    {
        auto now = Clock::now();
        if (now >= until) break;
        next_capacity_peer = (first + index + 1) % peers.size();
        auto& peer = *peers[(first + index) % peers.size()];
        WorkerGenerationCapacity reading;
        // Allow time for an initial TLS handshake regardless of pool count.
        // Resume at the next broker on the next refresh if one is slow.
        WorkerCancellation cancel;
        auto const slice = (until - now) / int64_t(peers.size() - index);
        cancel.deadline = std::min(until, now + std::max<Clock::duration>(slice, std::chrono::milliseconds(50)));
        auto control = peer.broker.with_deadline(cancel.deadline);
        pool::OwnerSession session;
        pool::Task prototype; prototype.compatibility = config.compatibility;
        prototype.kind = config.generation_kind; prototype.k = k; prototype.strength = strength;
        prototype.resources.cpu_threads = config.generation_threads;
        prototype.resources.host_bytes = worker_cpu_task_bytes(k, strength, 1, config.max_task_bytes, config.generation_threads);
        auto query = [&](bool refresh)
        {
            { auto lock = sequence_lock(peer, cancel); prepare_session_locked(peer, control, session, refresh); }
            auto const begin = Clock::now();
            reading.batch = control.generation_hint(session, prototype, &reading.slots, &reading.availability, config.codec_compatibility, &reading.roster);
            reading.control_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
        };
        try
        {
            try { query(false); }
            catch (pool::BrokerRestarted const&) { query(true); }
        }
        catch (std::exception const&) {} // Another pool can still supply useful work.
        {
            std::lock_guard lock(authorities_mutex);
            if (config.owner_brokers) peer.timing.capacity(reading.roster);
            peer.k = k; peer.strength = strength; peer.capacity = reading; peer.probe_failed = !reading.control_ns;
            peer.capacity_until = Clock::now() + std::chrono::seconds(std::max<size_t>(3, peers.size() + 1));
        }
    }
    // This refresh owns the only writer of per-broker capacity. Reuse the
    // most recent matching observation for peers awaiting their next turn.
    for (auto const& item : peers)
    {
        auto const& peer = *item;
        if (peer.k != k || peer.strength != strength || Clock::now() >= peer.capacity_until) continue;
        auto const& reading = peer.capacity;
        if (!roster) { result = reading; continue; }
        if (!reading.control_ns) continue;
        result.control_ns = std::max(result.control_ns, reading.control_ns);
        result.batch = std::max(result.batch, reading.batch);
        auto& a = result.availability;
        auto const& b = reading.availability;
        a.codec_available |= b.codec_available; a.concurrent_codec |= b.concurrent_codec;
        if (reading.slots)
            a.independent_batch = result.slots ? std::min(a.independent_batch, b.independent_batch) : b.independent_batch;
        bool const same_pool = !observed_pools.insert(peer.route.tls.membership_directory).second;
        bool const exact_overlap = roster->complete && reading.roster && reading.roster->complete;
        uint64_t shared_slots = 0, shared_gpu_slots = 0, shared_extra = 0, single_backend_slots = 0;
        uint32_t shared_workers = 0;
        if (reading.roster)
        {
            roster->complete &= reading.roster->complete;
            for (auto const& r : reading.roster->routes)
            {
                auto const lanes = std::max(r.cpu_slots, r.gpu_slots);
                single_backend_slots += lanes;
                auto known = std::find_if(roster->routes.begin(), roster->routes.end(), [&](auto const& saved)
                { return saved.identity == r.identity && saved.instance == r.instance; });
                if (known != roster->routes.end())
                {
                    shared_slots += lanes; shared_gpu_slots += r.gpu_slots;
                    shared_extra += std::min(r.cpu_slots, r.gpu_slots); ++shared_workers;
                    continue;
                }
                if (roster->routes.size() == pool::max_status_page_size) roster->complete = false;
                else roster->routes.push_back(r);
            }
            for (auto const& gpu : reading.roster->recovering_gpus)
                if (roster->recovering_gpus.size() < pool::max_status_page_size &&
                    std::find(roster->recovering_gpus.begin(), roster->recovering_gpus.end(), gpu) == roster->recovering_gpus.end())
                    roster->recovering_gpus.push_back(gpu);
        }
        else roster->complete = false;
        // A worker may register with several brokers in its pool. Deduct the
        // largest possible overlap at this width. Older aggregate reports
        // still establish a floor when the individual offers are unknown.
        auto combine = [&](uint32_t existing, uint32_t reported, uint64_t overlap)
        {
            uint64_t extra = reported;
            if (same_pool) extra -= std::min(extra, overlap);
            return std::max(reported, uint32_t(std::min<uint64_t>(UINT32_MAX, existing + extra)));
        };
        // The broker can fit a mix of CPU and GPU tasks beyond either
        // backend's slot count. The aggregate does not say which worker
        // supplied those extra slots. Deduct at most the shared workers' share.
        if (!exact_overlap) { shared_slots = shared_gpu_slots = UINT32_MAX; shared_workers = UINT32_MAX; }
        else if (reading.slots > single_backend_slots)
            shared_slots += std::min(shared_extra, reading.slots - single_backend_slots);
        result.slots = combine(result.slots, reading.slots, shared_slots);
        // Older brokers can report fewer aggregate slots than their CPU routes.
        for (size_t width = 1; width < a.independent_slots.size(); ++width)
            a.independent_slots[width] = std::min(result.slots,
                combine(a.independent_slots[width], b.independent_slots[width], shared_gpu_slots));
        full_admission &= b.admission.has_value();
        if (b.admission)
        {
            if (!a.admission) a.admission = b.admission;
            else
            {
                auto& total = *a.admission; auto const& observed = *b.admission;
                total.eligible = combine(total.eligible, observed.eligible, shared_workers);
                total.registered = std::max(total.eligible, combine(total.registered, observed.registered, UINT32_MAX));
                total.available_slots = combine(total.available_slots, observed.available_slots, shared_slots);
                total.other_owner_tasks = combine(total.other_owner_tasks, observed.other_owner_tasks, UINT32_MAX);
                for (size_t i = 0; i < total.waiting.size(); ++i) total.waiting[i] = combine(total.waiting[i], observed.waiting[i], UINT32_MAX);
            }
        }
    }
    if (result.control_ns && roster)
    {
        // Addresses in one enrollment can be alternatives for the same broker. A missing pool has unknown workers.
        if (std::any_of(peers.begin(), peers.end(), [&](auto const& peer)
            { return !observed_pools.contains(peer->route.tls.membership_directory); })) roster->complete = false;
        result.roster = std::move(roster);
    }
    if (!full_admission) result.availability.admission.reset();
    bool changed;
    {
        std::lock_guard lock(planning_mutex);
        result.packed_roster = result.roster;
        result.roster = planning.capacity(k, strength, std::move(result.roster), before, Clock::now(), result.slots);
        changed = hint.k != k || hint.strength != strength || hint.value.roster != result.roster ||
            hint.value.slots != result.slots || hint.value.batch != result.batch ||
            hint.value.availability.admission != result.availability.admission || bool(hint.value.control_ns) != bool(result.control_ns);
        // The publication topology omits packed widths. A smaller worker
        // can change its offer without moving the pool maximum.
        if (!changed && config.generation_capacity_changed && hint.value.packed_roster && result.packed_roster)
            changed = *hint.value.packed_roster != *result.packed_roster;
        hint = {k, strength, Clock::now() + std::chrono::seconds(1), result};
    }
    refresh.unlock();
    if (changed && config.generation_capacity_changed)
        try { config.generation_capacity_changed(k, strength, result); } catch (...) {}
    return result;
}
std::optional<WorkerPackedRoute> WorkerClient::priced_packed_route(uint8_t k, uint8_t strength, unsigned width,
    WorkerCancellation cancel) const
{
    cancel.check();
    if (impl_->config.local_only || width < 2) return {};
    auto const hint = impl_->capacity(k, strength, cancel.deadline);
    if (!hint.roster || !hint.roster->complete) return {};
    auto next = impl_->priced_packed_route(k, strength, width, *hint.roster, cancel);
    cancel.check();
    if (next) next->paid_width = width;
    return next;
}
unsigned WorkerClient::packed_generation_width(uint8_t k, uint8_t strength, unsigned ready, unsigned destinations,
                                              WorkerPackedRoute* batch_route, unsigned* singleton_limit, Clock::time_point other_work_until) const
{
    if (batch_route) *batch_route = {};
    if (singleton_limit) *singleton_limit = impl_->config.max_active_generation;
    if (ready < 2) return ready;
    auto const hint = generation_capacity(k, strength);
    // Independent destinations can each probe a share of the offered slots.
    // Leave the remaining IDs available for a newly measured or arriving worker.
    if (singleton_limit && destinations > 1 && hint.roster && hint.roster->complete && !impl_->config.local_only)
    {
        auto const slots = std::min(hint.slots, impl_->config.max_active_generation);
        *singleton_limit = 1 + (std::max(1u, slots) - 1) / destinations;
        auto const active = impl_->active_generation.load();
        if (active && active < slots && hint.availability.admission && hint.availability.admission->available_slots)
        {
            // An actual grant may be held while the expected destination has
            // no request yet. A ready compatible slot can take another probe.
            std::lock_guard lock(impl_->planning_mutex);
            if (impl_->planning.has_active_route(*hint.roster)) *singleton_limit = slots;
        }
    }
    unsigned const width = std::min(ready, unsigned(hint.batch));
    if (!hint.slots || width < 2) return 1;
    if (hint.slots == 1) return width;
    bool const priced = batch_route && hint.roster && hint.roster->complete && !impl_->config.local_only;
    auto broker_route = [&]
    {
        auto route = impl_->priced_packed_route(k, strength, width, *hint.roster, {});
        if (route) *batch_route = std::move(*route);
        return bool(route);
    };
    if (priced && destinations == 1 && other_work_until != Clock::time_point{} && other_work_until <= Clock::now() &&
        broker_route()) return width;
    std::unique_lock lock(impl_->planning_mutex);
    if (batch_route && singleton_limit && hint.availability.admission && hint.availability.admission->available_slots &&
        impl_->planning.useful_packed_singleton(k, strength, impl_->config.generation_kind, width,
            std::min(hint.slots, impl_->config.max_active_generation), Clock::now(), other_work_until, batch_route->reserved_singleton))
    { *singleton_limit = 1; return 1; }
    if (destinations <= hint.slots && batch_route &&
        impl_->planning.packed_before_singletons(k, strength, impl_->config.generation_kind, width, *batch_route)) return width;
    // First preserve the ordinary measured split, including ready newcomers.
    bool const independent = priced && singleton_limit && destinations >= 2 && impl_->config.max_active_generation >= 2;
    auto const ordinary = destinations < std::min(hint.slots, impl_->config.max_active_generation) ? 1 :
        impl_->planning.dispatch_width(k, strength, impl_->config.generation_kind, GenerationOutput::Packed,
            ready, destinations, hint.slots, width, 1, Clock::now(), 0, batch_route, independent);
    if (ordinary != 1 || !independent) return ordinary;
    if (auto pending = impl_->independent_packed.lock())
    {
        // Let the incumbent claim its priced grant before a sibling singleton
        // can take it. The real data transfer never delays another receiver.
        auto selected = pending->selected;
        pending.reset();
        lock.unlock();
        selected.wait_for(std::chrono::milliseconds(std::min(250u, impl_->config.task_timeout_ms)));
        return ordinary;
    }
    auto const& admission = hint.availability.admission;
    if (other_work_until <= Clock::now() && (!admission || admission->available_slots < 2) &&
        !impl_->planning.has_active_route(*hint.roster)) return 1;
    // Keep one measured wide route while other destinations can submit their
    // ordinary singleton probes. Several receivers can size before any grant.
    bool const local = impl_->planning.packed_before_singletons(k, strength, impl_->config.generation_kind, width, *batch_route, Clock::now(), true);
    auto trial = [&]
    {
        return impl_->planning.try_packed_width(k, strength, impl_->config.generation_kind, width, *batch_route, Clock::now(), other_work_until) ? width : 1;
    };
    auto& cached = impl_->generation_capacity;
    if (!local && (cached.k != k || cached.strength != strength || cached.value.roster != hint.roster)) return 1;
    if (!local && cached.unpriced[width]) return trial();
    auto reservation = std::make_shared<WorkerPackedRoute::Placement>();
    impl_->independent_packed = reservation;
    if (!local)
    {
        auto const snapshot = cached.expires;
        lock.unlock();
        bool const available = broker_route();
        lock.lock();
        if (!available || cached.k != k || cached.strength != strength || cached.value.roster != hint.roster)
        {
            if (!available && cached.expires == snapshot && cached.value.roster == hint.roster) cached.unpriced[width] = true;
            *batch_route = {};
            return cached.k == k && cached.strength == strength && cached.value.roster == hint.roster ? trial() : 1;
        }
    }
    batch_route->placement = std::move(reservation);
    batch_route->paid_width = width;
    return width;
}
std::optional<long double> WorkerClient::publication_trial_ns(uint8_t k, uint8_t strength, GenerationOutput output, unsigned members,
    bool joint_packed, WorkerGenerationCapacity const& capacity) const
{
    if (!members || !capacity.roster || !capacity.roster->complete) return {};
    WorkerPackedRoute route;
    auto width = members;
    if (output == GenerationOutput::Packed)
        width = joint_packed ? packed_generation_width(k, strength, members, 1, &route, nullptr, Clock::now()) : 1;
    auto const receivers = width == 1 ? suggested_generation_concurrency(k, strength, members, output) : 1u;
    std::lock_guard lock(impl_->planning_mutex);
    auto const& hint = impl_->generation_capacity;
    if (hint.k != k || hint.strength != strength || hint.value.roster != capacity.roster || hint.value.batch != capacity.batch ||
        hint.value.slots != capacity.slots || hint.value.availability.admission != capacity.availability.admission) return {};
    return impl_->planning.publication_trial_ns(k, strength, impl_->config.generation_kind, output,
        width, members, receivers, *capacity.roster, route);
}
bool WorkerClient::codec_probe_available(uint8_t k, uint64_t timeout_ns) const
{
    std::lock_guard lock(impl_->planning_mutex);
    auto const& hint = impl_->generation_capacity;
    if (hint.k != k) return true;
    auto const now = Clock::now();
    // Encoding needs a broker request and a fresh authenticated data channel.
    // On a shared single worker, even the fastest observed connection must
    // fit the local window. An expired capacity sample never reserves a slot.
    if (hint.value.slots == 1 && !hint.value.availability.concurrent_codec && impl_->data_connect_ns &&
        now < hint.expires + std::chrono::milliseconds(impl_->config.tls.timeout_ms) &&
        (hint.value.control_ns >= timeout_ns || impl_->data_connect_ns >= timeout_ns - hint.value.control_ns)) return false;
    if (now >= hint.expires) return true;
    return hint.value.control_ns < timeout_ns && hint.value.availability.codec_available &&
        (!impl_->active_generation.load() || hint.value.availability.concurrent_codec);
}
unsigned WorkerClient::independent_contribution_width(uint8_t k, uint8_t strength, unsigned ready_members,
    unsigned destinations, bool dispatch) const
{
    if (!impl_->config.contribution_read_ahead || impl_->config.max_active_generation < 2 ||
        impl_->config.local_only || impl_->config.generation_kind == pool::Kind::GenerateCpu) return 1;
    auto const hint = generation_capacity(k, strength);
    if (!hint.slots || !ready_members) return 1;
    unsigned supported = hint.availability.independent_batch;
    // Other ready destinations can supply ordinary work to a worker that
    // cannot stream this batch. Share the batch across the slots that can.
    if (hint.slots > 1 && destinations > 1)
        supported = std::max(supported, hint.availability.independent_width(std::min(ready_members, impl_->config.max_active_generation)));
    auto const width = std::max(1u, std::min(supported, impl_->config.max_active_generation));
    // A lone slot can combine ready callers from different destinations. Share
    // several slots among the ready destinations for this plot shape.
    if (hint.slots == 1) return width;
    auto const batch = std::min(width, ready_members);
    auto const offered = destinations > 1 && batch > 1 ? hint.availability.independent_slots[batch] : hint.slots;
    if (!offered) return 1;
    auto const slots = std::min(offered, impl_->config.max_active_generation);
    auto const per_destination = 1 + (slots - 1) / std::max(1u, destinations);
    auto const fallback = std::min(width, 1 + (ready_members - 1) / per_destination);
    if (!dispatch || batch < 2 || slots != offered) return fallback;
    std::lock_guard lock(impl_->planning_mutex);
    return impl_->planning.dispatch_width(k, strength, pool::Kind::GenerateGpu, GenerationOutput::Contributions, ready_members, destinations, slots, width, fallback,
        Clock::now(), offered < hint.slots ? batch : 0);
}
ContributionProbe WorkerClient::contribution_probe(uint8_t k, uint8_t strength, uint64_t* trial) const
{
    auto const hint = generation_capacity(k, strength);
    if (hint.slots < 2) { if (trial) *trial = 0; return ContributionProbe::None; }
    std::lock_guard lock(impl_->planning_mutex);
    return impl_->planning.contribution_probe(k, strength, Clock::now(), trial);
}
void WorkerClient::completed_contribution_trial(uint64_t trial)
{
    std::lock_guard lock(impl_->planning_mutex);
    impl_->planning.completed_contribution_trial(trial);
}
unsigned WorkerClient::joint_contribution_members(uint8_t k, uint8_t strength, unsigned ready_members, unsigned destination_batch,
                                                  Clock::time_point other_work_until) const
{
    auto const hint = generation_capacity(k, strength);
    auto const available = std::min(ready_members, unsigned(hint.batch));
    std::lock_guard lock(impl_->planning_mutex);
    return impl_->planning.joint_contribution_members(k, strength, available, Clock::now(),
        destination_batch == ready_members ? available : destination_batch, hint.slots > 1 ? other_work_until : Clock::time_point{});
}
unsigned WorkerClient::suggested_batch_members(uint8_t k, uint8_t strength, unsigned maximum, GenerationOutput output) const
{
    (void)parameters(k, strength); if (!maximum) return 0;
    auto const hint = generation_capacity(k, strength);
    if (hint.private_slots && hint.slots == 1) return std::max(1u, std::min(maximum, unsigned(hint.batch)));
    std::lock_guard lock(impl_->planning_mutex);
    auto const learned = impl_->planning.suggested(k, strength, impl_->config.generation_kind, output).batch;
    return std::max(1u, std::min({maximum, learned, unsigned(hint.batch)}));
}
unsigned WorkerClient::suggested_generation_concurrency(uint8_t k, uint8_t strength, unsigned maximum, GenerationOutput output,
    bool include_private) const
{
    (void)parameters(k, strength); if (!maximum) return 0;
    auto const capacity = generation_capacity(k, strength, include_private);
    if (capacity.private_slots)
        return std::min({maximum, impl_->config.max_active_generation, unsigned(capacity.slots)});
    if (impl_->config.local_only) return std::min(maximum, impl_->config.max_active_generation);
    std::lock_guard lock(impl_->planning_mutex);
    auto concurrency = impl_->planning.suggested(k, strength, impl_->config.generation_kind, output).concurrency;
    if (capacity.roster && capacity.slots > 1)
    {
        // A long-lived owner can have learned low concurrency before a new
        // executor enrolls. Give unpriced slots a chance to deliver ready work
        // and use the measured useful receiver count as evidence arrives.
        auto const estimate = impl_->planning.estimate(k, strength, impl_->config.generation_kind, output, maximum, 1, Clock::now(), maximum);
        concurrency = std::max(concurrency, estimate.receivers + capacity.slots - std::min(capacity.slots, estimate.measured_slots));
    }
    return std::max(1u, std::min({maximum, impl_->config.max_active_generation, concurrency}));
}
uint64_t WorkerClient::memory_bytes()
{
    // sizeof(Impl) includes fixed worker/route planning histories and keys.
    // Also reserve hash nodes/buckets (including replacement growth), shared
    // retry records and allocator overhead. Session TLS is per-call.
    // Bound the retained route strings/rows and their replacement snapshot.
    // Each retry cache key also carries its 64-byte local session and separator.
    auto const roster = pool::max_status_page_size * (sizeof(pool::GenerationRoute) + 256);
    auto const trial = sizeof(WorkerPackedRoute::Trial) + roster +
        pool::max_status_page_size * (sizeof(WorkerPackedRoute::Trial::SlowRoute) + 2 * 65 + 64);
    auto const spare = sizeof(WorkerFutureRoute::Placement) + roster + 2 * 65536 + pool::max_status_page_size *
        (sizeof(pool::BrokerWorkerStatus) + sizeof(worker_detail::GenerationPlanning::FutureOffer) + 64);
    // Keep the mutable packed limits separately from the cohort's roster.
    return sizeof(Impl) + 2 * (65536 + roster) + roster + trial + spare +
        pool::BrokerClient::memory_bytes() + uint64_t(worker_detail::TaskRegistry::maximum) *
        (sizeof(worker_detail::TaskState) + sizeof(worker_detail::RetryHandle) + sizeof(std::shared_ptr<worker_detail::TaskState>) + 1024 + 65);
}
} // namespace group_grow
