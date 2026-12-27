// Migration's concrete resource boundary. Discovery tightens a reviewed
// declaration; neither a saved profile nor an RPC receipt grants spare compute.
#pragma once
#include "host/GroupFarmResources.hpp"
#include "host/GroupFarmState.hpp"
#include "host/GroupFarmMigration.hpp"
#include "host/GroupOptions.hpp"
#include "host/ComputeSession.hpp"
#include "host/GroupStorage.hpp"
#include <iomanip>
#include <type_traits>
#include "gpu/GpuDeviceList.hpp"

namespace group_grow::farm
{
// Use only the reviewed physical bindings. A worker slot or a second
// graphics card on the same host cannot survive the loss of that host.
struct ReplotWorkerLoss
{
    enum class Mode { local, automatic, reviewed };
    Mode mode = Mode::local;
    size_t generation_hosts = 1;
    bool local_generation = true, remote_broker = false;

    std::string describe() const
    {
        if (mode == Mode::automatic) return "The local CPU can continue if every remote worker leaves. Completion may take longer.";
        if (mode == Mode::local) return "Generation is local. No remote worker is required.";
        std::string result;
        if (!generation_hosts)
            result = "No approved host can generate members. Check the worker requirements in the saved review.";
        else if (local_generation)
            result = "The review allows local generation if remote workers leave.";
        else if (generation_hosts == 1)
            result = "Only one remote host can generate members under this review. Restore it before resuming if it goes offline.";
        else
            result = std::to_string(generation_hosts) + " remote hosts are approved for generation. If one leaves, the others still need free resources.";
        if (remote_broker) result += " Keep the remote broker online.";
        return result;
    }
};
inline bool automatic_replot_workers(NativeRequest const& request, NativeEnvelope const& native, bool fresh_pool)
{
    // A fresh automatic plan deliberately does not enroll the local pool.
    // Both the preview and the saved adaptive policy require a CPU fallback.
    return fresh_pool || (request.compute_enabled && native.adaptive_remote_workers);
}
inline ReplotWorkerLoss replot_worker_loss(NativeRequest const& request, NativeEnvelope const& native, bool automatic)
{
    if (automatic_replot_workers(request, native, automatic)) return {ReplotWorkerLoss::Mode::automatic};
    if (!request.compute_enabled) return {};
    std::set<std::string_view> hosts;
    for (auto const& worker : native.compute_workers)
        if (worker.allowed_kinds & request.generation_kind()) hosts.insert(worker.host);
    return {ReplotWorkerLoss::Mode::reviewed, hosts.size(), hosts.contains(native.host), native.compute_broker_host != native.host};
}

// A read-only automatic preview has no broker identity yet. Match the
// policy, not that temporary difference. A deliberately local restart and
// a fixed pool with different reviewed grants need separate timing evidence.
inline void replot_compute_scope(std::ostream& scope, NativeRequest const& request,
    NativeEnvelope const& native, bool automatic)
{
    scope << " producer " << std::quoted(request.backend) << ' ' << std::quoted(request.engine)
          << ' ' << request.cpu_threads << ' ' << request.gpu_bytes << ' ' << request.batch_members;
    if (automatic_replot_workers(request, native, automatic))
        scope << " automatic";
    else if (!request.compute_enabled)
        scope << " local";
    else
    {
        scope << " reviewed " << std::quoted(native.compute_broker_identity) << ' ' << request.compute_codec_ram_bytes;
        for (auto const& worker : native.compute_workers)
            scope << '\n' << std::quoted(worker.tls_identity) << ' ' << std::quoted(worker.host) << ' '
                  << std::quoted(worker.gpu_identity) << ' ' << worker.allowed_kinds << ' ' << worker.slots
                  << ' ' << worker.host_bytes << ' ' << worker.cpu_threads << ' ' << worker.gpu_bytes;
    }
}

struct ReplotSupervision
{
    // The controller's bounded retained/working ledger, plus one separately
    // capped RPC process and its capture/parser reservations. RPC is sequential
    // with construction/proof; native declarations are complete phase totals.
    uint64_t controller_ram_bytes = 0, adapter_ram_bytes = 0, adapter_cpu_threads = 0, adapter_timeout_us = 0;
    std::vector<std::filesystem::path> source_roots;
    bool allow_missing_roots = false;
    bool supervision_only = false;
};
class ReplotResourcesUnavailable : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
template<class Matches>
void bind_replot_gpu(pos2gpu::GroupOptions& options, std::vector<pos2gpu::GpuDeviceInfo> const& devices, Matches matches)
{
    auto candidate = [&](size_t id)
    {
        return std::find_if(options.replot_gpu_devices.begin(), options.replot_gpu_devices.end(),
            [&](auto const& selected) { return size_t(selected.device) == id; });
    };
    std::optional<int> pci_device;
    if (!options.device_pci.empty() && std::any_of(devices.begin(), devices.end(), [&](auto const& device)
        { return device.physical_identity == options.device_pci; }))
        pci_device = pos2gpu::gpu_at_pci(options.device_pci, devices);
    auto allowed = [&](auto const& device)
    {
        if (device.physical_identity.empty() || !matches(device.physical_identity)) return false;
        if (!options.replot_gpu_devices.empty()) return candidate(device.id) != options.replot_gpu_devices.end();
        if (!options.device_pci.empty()) return pci_device && int(device.id) == *pci_device;
        return !options.device_set || options.device == device.id;
    };
    auto selected = std::find_if(devices.begin(), devices.end(), [&](auto const& device) { return device.auto_dispatchable && allowed(device); });
    if (selected == devices.end()) selected = std::find_if(devices.begin(), devices.end(), [&](auto const& device) {
        return allowed(device) && (!device.requires_explicit_index || options.device_set || !options.replot_gpu_devices.empty());
    });
    if (selected == devices.end())
    {
        resource_detail::require(std::none_of(devices.begin(), devices.end(), [&](auto const& device)
            { return allowed(device) && device.requires_explicit_index; }),
            "reviewed GPU requires an explicit device index for plotting");
        resource_detail::require(std::none_of(devices.begin(), devices.end(), [&](auto const& device)
            { return !device.physical_identity.empty() && matches(device.physical_identity); }),
            "the reviewed physical GPU is outside the selected devices");
        throw ReplotResourcesUnavailable("migration is waiting for its reviewed physical GPU to become available");
    }
    options.device = selected->id;
    if (auto const it = candidate(selected->id); it != options.replot_gpu_devices.end()) options.tier = it->tier;
}
struct ReplotLocalResources
{
    uint64_t ram_bytes = 0, cpu_threads = 0;
};
struct ReplotMemoryObservation { uint64_t available_bytes = 0, owned_resident_bytes = 0; };
// Build allocation limits from observed hardware and the plotter's enforced
// caps. Foreign decoder/solver costs are deliberately left unqualified.
inline void configure_adaptive_resources(Profile& profile, pos2gpu::GroupOptions const& args, FarmingConfig const& config)
{
    using namespace resource_detail;
    profile.adaptive = true; profile.source = "automatic-conservative-limits";
    auto& native = profile.native;
    uint64_t cpus = 0, ram = 0;
    for (auto& resource : profile.resources) if (resource.host == native.host)
    {
        if (resource.kind == ResourceKind::cpu)
        { resource.capacity = profile_detail::logical_cpus(); cpus = resource.capacity; resource.capacity_known = true; resource.telemetry_required = true; }
        if (resource.kind == ResourceKind::host_memory)
        { resource.capacity = profile_detail::physical_memory(); ram = resource.capacity; resource.capacity_known = true; resource.telemetry_required = true; }
    }
    require(cpus && ram, "cannot observe local CPU and RAM limits for automatic migration");
    native.k = config.k; native.strength = config.strength;
    native.reader = farming_reader_name(config.reader);
    native.backend = args.backend == "auto" ? "cpu" : args.backend;
    native.engine = args.construction;
    native.max_ram_bytes = std::min(args.max_ram, ram / 2);
    native.max_cpu_threads = std::min(args.workers ? args.workers : cpus, std::max(uint64_t(1), cpus / 2));
    native.max_group_members = args.group_members ? args.group_members : UINT16_MAX;
    native.max_batch_members = std::min(args.batch, native.max_group_members);
    native.verification_cpu_threads = 1;
    // Watchdogs bound an attempted operation, not a farming response. Paused
    // time is excluded by the existing checkpoint/retry machinery.
    native.max_construction_us = native.max_verification_us = 24ULL * 60 * 60 * 1000000;
    native.bounded = native.scope_complete = native.covers_future_filter = false;
    native.phase_totals_include_controller = true;
    native.construction.clear(); native.verification.clear(); native.supervision.clear(); native.cohorts.clear();
    NativeCohort cohort; cohort.max_members = UINT64_MAX;
    for (auto const& resource : profile.resources) if (resource.host == native.host)
    {
        Demand demand; demand.resource = resource.id; demand.bounded = true;
        if (resource.kind == ResourceKind::cpu) demand.reserved_units = std::max(uint64_t(1), cpus / 4);
        else if (resource.kind == ResourceKind::host_memory)
            demand.transient_units = std::min(ram / 4,
                std::max(uint64_t(256 * 1024 * 1024), profile_detail::available_memory() / 4));
        else continue;
        cohort.new_farming.push_back(std::move(demand));
    }
    native.cohorts.push_back(std::move(cohort));
    native.compute_services.clear();
    if (!native.compute_owner_identity.empty())
    {
        for (auto const& resource : profile.resources) if (resource.host == native.host)
        {
            Demand demand; demand.resource = resource.id; demand.bounded = true;
            if (resource.kind == ResourceKind::cpu) demand.reserved_units = 1;
            else if (resource.kind == ResourceKind::host_memory)
                demand.transient_units = add(pos2gpu::ComputeSession::memory_bytes, args.pool_codec_ram);
            else continue;
            native.compute_services.push_back(std::move(demand));
        }
    }
    profile.gate.max_cpu_busy_permille = 850;
    validate(profile);
}
inline uint64_t replot_codec_ram(Profile const& profile, resource_detail::Graph const& graph, pos2gpu::GroupOptions const& args)
{
    if (!args.pool_codec_auto || args.pool_broker.empty() || !args.pool_codec_ram) return args.pool_codec_ram;
    auto const& native = profile.native;
    if (std::none_of(native.compute_workers.begin(), native.compute_workers.end(),
        [](auto const& worker) { return worker.allowed_kinds & compute_encode; })) return 0;
    uint64_t service_ram = 0;
    for (auto const& demand : native.compute_services)
    {
        auto const& resource = graph.resources[graph.find(demand.resource)];
        if (resource.host == native.host && resource.kind == ResourceKind::host_memory)
            service_ram = resource_detail::add(service_ram, resource_detail::add(demand.resident_units, demand.transient_units));
    }
    auto const session = args.automatic_compute ? pos2gpu::ComputeSession::memory_bytes : 0;
    return std::min(args.pool_codec_ram, service_ram - std::min(service_ram, session));
}
inline ReplotMemoryObservation replot_memory_observation()
{
    auto owned = []() -> std::optional<uint64_t>
    {
#ifdef __linux__
        return profile_detail::linux_status_bytes("/proc/self/status", "RssAnon:");
#elif defined(_WIN32)
        return resource_detail::private_working_set();
#else
        return {};
#endif
    };
    auto const before = owned(); ReplotMemoryObservation result;
    result.available_bytes = profile_detail::available_memory(); auto const after = owned();
    if (before && after) result.owned_resident_bytes = std::min(*before, *after);
    return result;
}
// A grant that uses the last available page can be revoked by the very next
// sample. Spend at most half the slack above one working member on headroom.
// Only the live limit needs this adjustment. Keep static and user caps intact.
inline uint64_t replot_live_ram(uint64_t granted, uint64_t available, uint64_t minimum)
{
    if (granted <= minimum) return granted;
    return granted - std::min({available / 16, uint64_t(1) << 30, (granted - minimum) / 2});
}
// Tighten a maximum software allocation against the current reviewed cohort.
// Current free RAM can reduce the grant, never remove a farming reservation or
// promote an unbounded/unknown service declaration to an admitted policy.
inline ReplotLocalResources replot_local_resources(Profile const& profile, NativeRequest const& maximum,
    uint64_t available_memory_bytes, uint64_t inherited_cpu_lanes,
    std::vector<Remaining> const* current_remaining = nullptr, uint64_t ready_members = 0)
{
    using namespace resource_detail;
    AssessmentPreparation preparation(profile); auto const& graph = preparation.graph();
    ReplotLocalResources result{maximum.ram_bytes, std::min(maximum.cpu_threads, inherited_cpu_lanes)};
    std::vector<Remaining> remaining = current_remaining ? *current_remaining : std::vector<Remaining>{};
    if (!current_remaining) for (auto const& workload : profile.workloads) if (workload.external_service_node_id.empty())
        remaining.push_back({workload.id, workload.plot_count});
    for (bool future : {false, true})
    {
        Stage stage; stage.name = "automatic-native-allocation"; stage.remaining = remaining; stage.future_filter = future;
        bind_native_stage(preparation, maximum, ready_members, stage, true, false);
        uint64_t construction_ram = 0;
        for (auto const& demand : stage.construction)
        {
            auto const& resource = graph.resources[graph.find(demand.resource)];
            if (resource.host == maximum.host && resource.kind == ResourceKind::host_memory)
                construction_ram = add(construction_ram, add(demand.resident_units, demand.transient_units));
        }
        require(construction_ram >= maximum.ram_bytes, "native construction allocation exceeds its complete host demand");
        auto const overhead = construction_ram - maximum.ram_bytes;
        stage.construction.clear(); auto const protected_stage = assess_stage(preparation, stage);
        uint64_t incremental = overhead;
        for (auto const& workload : profile.workloads) for (auto const& use : workload.uses)
        {
            auto const& resource = graph.resources[graph.find(use.resource)];
            if (resource.host == maximum.host && resource.kind == ResourceKind::host_memory)
                incremental = add(incremental, use.transient_units);
        }
        for (auto const* values : {&stage.new_farming, &stage.proof_reserve, &stage.background})
            for (auto const& demand : *values)
            {
                auto const& resource = graph.resources[graph.find(demand.resource)];
                if (resource.host == maximum.host && resource.kind == ResourceKind::host_memory)
                    incremental = add(incremental, add(demand.resident_units, demand.transient_units));
            }
        for (size_t index = 0; index < graph.resources.size(); ++index)
        {
            auto const& resource = graph.resources[index]; auto const& margin = protected_stage.margins[index];
            if (resource.host != maximum.host) continue;
            if (resource.kind == ResourceKind::host_memory)
            {
                auto const occupied = add(margin.occupied_units, overhead);
                auto const static_room = resource.capacity_known && resource.capacity > occupied ? resource.capacity - occupied : 0;
                auto const live_room = available_memory_bytes > incremental ? available_memory_bytes - incremental : 0;
                result.ram_bytes = std::min({result.ram_bytes, static_room, live_room});
            }
            if (resource.kind == ResourceKind::cpu)
            {
                if (adaptive_cpu_sharing(profile, inherited_cpu_lanes))
                { result.cpu_threads = std::min(result.cpu_threads, uint64_t(1)); continue; }
                // Shared modeled queues keep their complete serialized timing
                // bound. Only the available physical partition determines the
                // capped producer fanout; an idle sample does not grant lanes.
                auto const occupied = resource.conditional_shared ? margin.reserved_units : margin.occupied_units;
                auto const room = resource.capacity_known && resource.capacity > occupied ? resource.capacity - occupied : 0;
                auto const app_room = room >= inherited_cpu_lanes ? room : room > 1 ? room - 1 : 0;
                result.cpu_threads = std::min(result.cpu_threads, app_room);
            }
        }
    }
    return result;
}
// Match authenticated service observations to a reviewed physical resource
// scope. Remote addresses identify peers, never spare compute or host aliases.
template<class Others>
inline void require_target_service_scope(Profile const& profile,
    std::map<std::string, std::string> const& actual_hosts, Others const& other_harvesters)
{
    using namespace resource_detail;
    validate(profile); Graph graph(profile);
    require(actual_hosts.size() == 4, "target service physical host binding set is incomplete or unsupported");
    auto host = [&](std::string const& role) -> std::string const&
    {
        auto const actual = actual_hosts.find(role);
        require(actual != actual_hosts.end() && !actual->second.empty(), "target service has no explicit physical host binding");
        auto const reviewed = profile.native.service_hosts.find(role);
        auto const& expected = reviewed == profile.native.service_hosts.end() ? profile.native.host : reviewed->second;
        require(actual->second == expected, "target service physical host differs from the reviewed resource scope");
        return actual->second;
    };
    auto const& harvester = host("harvester"); auto const& farmer = host("farmer");
    auto const& full_node = host("full_node"); auto const& solver = host("solver");
    // Authenticated physical bindings still apply. Shared remote services are
    // observed live by the adaptive policy, not assigned invented cost bounds.
    if (profile.adaptive) return;
    auto covered = [&](auto const& uses, std::string const& physical, bool proof)
    {
        bool cpu = false, ram = false, full = false;
        for (auto const& use : uses)
        {
            auto const& resource = graph.resources[graph.find(use.resource)];
            if (resource.host != physical) continue;
            if (resource.kind == ResourceKind::cpu && (use.required_units || use.reserved_units)) cpu = true;
            if (resource.kind == ResourceKind::host_memory && (use.resident_units || use.transient_units)) ram = true;
            if (resource.kind == ResourceKind::cpu || resource.kind == ResourceKind::gpu_compute || resource.kind == ResourceKind::solver)
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(use)>, Use>) full = full || use.reserved_units || use.proof_us;
                else full = full || use.reserved_units || use.work_us;
            }
        }
        require(cpu && ram && (!proof || full), "reviewed service envelope omits physical-host CPU, memory or full-proof work");
    };
    auto network = [&](auto const& uses)
    {
        return std::any_of(uses.begin(), uses.end(), [&](auto const& use)
        { return graph.resources[graph.find(use.resource)].kind == ResourceKind::network && (use.required_units || use.reserved_units); });
    };
    for (auto const& cohort : profile.native.cohorts)
    {
        covered(cohort.new_farming, harvester, false); covered(cohort.new_farming, farmer, false);
        covered(cohort.new_farming, full_node, false); covered(cohort.proof_reserve, solver, true);
        if (harvester != farmer || farmer != full_node) require(network(cohort.new_farming), "remote target farming omits its reviewed network envelope");
        if (harvester != solver || farmer != solver) require(network(cohort.proof_reserve), "remote target full proofs omit their reviewed network envelope");
    }
    std::set<std::string> observed;
    for (auto const& other : other_harvesters)
    {
        require(observed.insert(other.node_id).second, "outside harvester identity is ambiguous");
        Workload const* found = nullptr;
        for (auto const& workload : profile.workloads) if (workload.external_service_node_id == other.node_id)
        { require(!found, "outside harvester has repeated reviewed workload scopes"); found = &workload; }
        require(found && found->bounded && found->scope_complete && found->cost != CostKind::unknown,
            "outside harvester has no complete reviewed external service envelope");
        require(other.files <= found->plot_count && other.members <= found->external_service_members,
            "outside harvester inventory exceeds its reviewed maximum service population");
        covered(found->uses, found->external_service_host, false); covered(found->uses, farmer, false); covered(found->uses, solver, true);
        if (found->external_service_host != farmer || found->external_service_host != solver)
            require(network(found->uses), "outside harvester omits its reviewed shared-service network envelope");
    }
}
inline std::string replot_storage_id(StorageDevice const& device)
{ return "storage:" + device.filesystem; }
inline std::vector<std::string> replot_physical_storage(Profile const& profile,
    std::vector<std::filesystem::path> const& directories, std::string const& host)
{
    using namespace resource_detail;
    Graph graph(profile); std::set<size_t> used; std::vector<std::string> result;
    for (auto const& path : directories)
    {
        auto const device = storage_device(path); size_t const index = graph.find(replot_storage_id(device));
        auto const& resource = graph.resources[index];
        require(resource.host == host && resource.kind == ResourceKind::storage, "migration storage mapping names another host or resource kind");
        auto alias = [&](std::string const& name)
        { require(graph.find(name) == index, "migration physical storage alias differs from reviewed resource"); };
        if (device.drives.empty()) alias("storage:unknown:" + host);
        else for (auto const& drive : device.drives) alias("drive:" + drive);
        // Old reviews can predate persistent LUN aliases. A reviewed alias,
        // when present, must still resolve to the same storage resource.
        for (auto const& drive : device.aliases)
            if (graph.names.contains("drive:" + drive)) alias("drive:" + drive);
        if (used.insert(index).second) result.push_back(resource.id);
    }
    return result;
}
inline uint64_t replot_milliseconds(uint64_t microseconds)
{
    resource_detail::require(microseconds && microseconds <= uint64_t(std::chrono::milliseconds::max().count()),
                             "invalid migration operation duration envelope");
    return microseconds / 1000 + (microseconds % 1000 != 0);
}
// The RPC deadline bounds farm service requests. Content verification reads a
// whole immutable file under the existing verifier CPU, memory and I/O gates.
inline uint64_t replot_verification_window(ReplotReview const& review, NativeRequest const& request, size_t index,
    bool proof, bool adaptive)
{
    if (!review.canonical_publications) return proof ? request.verification_us : request.adapter_timeout_us;
    auto const& batch = review.batches.at(index);
    auto const storage = farming_storage_profile(review.farm.directories.at(size_t(batch.lane)).storage);
    constexpr uint64_t maximum_us = uint64_t(UINT_MAX) * 1000; // bounded worker CLI limit
    auto const read_us = std::ceil(static_cast<long double>(batch.final_bound_bytes) * 1000000 / storage.read_bytes_per_second);
    auto const limit = !adaptive && request.verification_us ? std::min(request.verification_us, maximum_us) : maximum_us;
    resource_detail::require(read_us <= limit, "The reviewed replacement exceeds its sequential-read verification window. "
        "Review a smaller group or increase max_verification_us for the destination's read rate before retiring sources");
    if (!adaptive && request.verification_us) return limit;
    // The ordinary storage model is an estimate. A watchdog without an explicit
    // verifier ceiling allows slow external storage one second per MiB as well.
    auto const slow_us = std::ceil(static_cast<long double>(batch.final_bound_bytes) * 1000000 / (1024 * 1024));
    auto const allowance = std::max(read_us, slow_us) + request.adapter_timeout_us;
    return std::max(std::min(request.verification_us, maximum_us), uint64_t(std::min<long double>(allowance, maximum_us)));
}
inline NativeRequest replot_native_request(pos2gpu::GroupOptions const& args, Profile const& profile,
    FarmingState const& state, std::string gpu_identity = {}, uint64_t gpu_bytes = 0, uint64_t verification_ram_bytes = 0,
    ReplotSupervision supervision = {}, bool legacy_verification = true)
{
    using namespace resource_detail;
    validate(profile); auto const& native = profile.native;
    NativeRequest result; result.host = profile_detail::host_name();
    result.supervision_only = supervision.supervision_only;
    result.compute_enabled = !args.pool_broker.empty();
    require(result.compute_enabled || (!args.automatic_compute && !args.compute_session && !args.pool_offer_ram &&
        !args.pool_offer_cpus && !args.pool_offer_vram && !args.pool_codec_ram), "compute service/client options have no reviewed broker scope");
    result.compute_session_ram_bytes = args.automatic_compute ? pos2gpu::ComputeSession::memory_bytes : 0;
    result.compute_codec_ram_bytes = args.pool_codec_ram;
    result.compute_offer_ram_bytes = args.pool_offer_ram;
    result.compute_offer_cpu_threads = args.pool_offer_cpus;
    result.compute_offer_gpu_bytes = args.pool_offer_vram;
    result.compute_offer_backend = args.pool_offer_backend;
    result.compute_worker_reservation = args.compute_worker_reservation;
    require(!result.host.empty(), "cannot establish migration execution host");
    result.cpu_affinity_lanes = profile_detail::affinity_cpus();
    auto const cpus = profile_detail::cgroup_cpu_limit(unsigned(result.cpu_affinity_lanes));
    require(cpus, "cannot establish the available migration CPU capacity");
    result.k = state.config.k; result.strength = state.config.strength;
    result.reader = farming_reader_name(state.config.reader);
    result.backend = args.backend; result.engine = args.construction;
    result.ram_bytes = args.max_ram;
    result.cpu_threads = args.workers ? args.workers : std::min<uint64_t>(native.max_cpu_threads, cpus);
    require(result.cpu_threads && result.cpu_threads <= cpus, "migration construction workers exceed available CPU capacity");
    result.batch_members = std::min(args.batch, native.max_batch_members);
    result.gpu_bytes = gpu_bytes; result.gpu_identity = std::move(gpu_identity);
    result.standing_gpu_bytes = args.backend == "gpu" && !result.compute_enabled && !result.supervision_only ? native.standing_gpu_bytes : 0;
    result.gpu_binding_verified = !result.gpu_identity.empty();
    require(((result.compute_enabled || result.supervision_only || args.backend == "cpu") && !gpu_bytes) ||
            (args.backend == "gpu" && gpu_bytes && result.gpu_binding_verified),
            "migration backend requires exact bounded CPU or physically identified GPU execution");
    result.construction_us = native.max_construction_us; result.verification_us = native.max_verification_us;
    // New policies install a conservative worker affinity before solver fanout.
    // Legacy absence retains its reviewed inherited-affinity interpretation.
    result.verification_cpu_threads = native.verification_cpu_threads ? native.verification_cpu_threads : legacy_verification ? result.cpu_affinity_lanes : 1;
#if !defined(__linux__) && !defined(_WIN32)
    require(!native.verification_cpu_threads, "explicit migration verifier CPU affinity is unsupported on this platform");
#endif
    result.verification_ram_bytes = verification_ram_bytes ? verification_ram_bytes : native.max_ram_bytes;
    require(result.verification_ram_bytes && result.verification_ram_bytes <= native.max_ram_bytes,
            "migration proof worker exceeds the reviewed memory cap");
    require(supervision.controller_ram_bytes && supervision.adapter_ram_bytes && supervision.adapter_cpu_threads &&
            supervision.adapter_cpu_threads <= result.cpu_affinity_lanes && supervision.adapter_timeout_us,
            "migration requires the actual bounded controller/RPC memory, CPU and deadline ledger");
    result.controller_ram_bytes = supervision.controller_ram_bytes; result.adapter_ram_bytes = supervision.adapter_ram_bytes;
    result.adapter_cpu_threads = supervision.adapter_cpu_threads; result.adapter_timeout_us = supervision.adapter_timeout_us;
    std::vector<std::filesystem::path> outputs, scratch = args.temporary;
    for (auto const& directory : state.directories)
    {
        auto const path = file_io::native_path(directory.directory);
        require(path.is_absolute() && !directory.directory_identity.empty(), "migration destination has no absolute native identity");
        std::error_code error;
        bool const matches = std::filesystem::is_directory(path, error) && farming_directory_identity(path) == directory.directory_identity;
        require(matches || supervision.allow_missing_roots, "migration destination native identity changed");
        if (matches)
        {
            outputs.push_back(path);
            if (args.destination_temp != "off") add_destination_temporary(scratch, args.destination_temp, path, storage_device(path));
        }
        if (directory.layout.files) result.group_members = std::max<uint64_t>(result.group_members,
            directory.layout.file_members(bool(directory.layout.opening_members)));
    }
    auto mappings = [&](std::vector<std::filesystem::path> paths, std::vector<std::string> const& expected)
    {
        if (!supervision.allow_missing_roots) return replot_physical_storage(profile, paths, result.host);
        std::erase_if(paths, [](auto const& path) { std::error_code error; return !std::filesystem::is_directory(path, error); });
        auto const observed = replot_physical_storage(profile, paths, result.host); Graph graph(profile);
        for (auto const& id : observed)
            require(std::any_of(expected.begin(), expected.end(), [&](auto const& saved) { return graph.find(saved) == graph.find(id); }),
                "available migration root is outside its reviewed physical resource scope");
        return expected;
    };
    result.output_resources = mappings(std::move(outputs), native.output_resources);
    result.scratch_resources = mappings(std::move(scratch), native.scratch_resources);
    result.source_resources = mappings(std::move(supervision.source_roots), native.source_resources);
    (void)replot_milliseconds(result.construction_us);
    Stage check; check.name = "native-execution-binding";
    if (!result.supervision_only) bind_native_stage(profile, result, 0, check, true, false);
    // Proof envelopes are checked only for batches selected by the saved policy.
    // A completed earlier sample cannot charge proof work to the remaining suffix.
    bind_native_stage(profile, result, 0, check, false, false);
    return result;
}
inline Clock::time_point replot_operation_deadline(uint64_t duration_us)
{
    auto const now = Clock::now(); uint64_t const ms = replot_milliseconds(duration_us);
    auto const maximum = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - now).count();
    resource_detail::require(maximum > 0 && ms <= uint64_t(maximum), "migration operation deadline overflows its monotonic clock");
    return now + std::chrono::milliseconds(ms);
}
inline uint64_t replot_verification_retry_delay(GatePolicy const& policy, uint64_t previous_ms)
{
    uint64_t const first = std::max<uint64_t>(1, policy.recovery_hold_ms);
    uint64_t const maximum = std::max(first, policy.max_age_ms);
    return previous_ms ? std::min(maximum, resource_detail::add(previous_ms, std::min(previous_ms, maximum - std::min(previous_ms, maximum)))) : first;
}
inline pos2gpu::GroupOptions replot_execution_options(pos2gpu::GroupOptions const& options, NativeRequest const& request,
    Clock::time_point until = Clock::time_point::max())
{
    auto result = options; result.max_ram = request.ram_bytes; result.workers = request.cpu_threads;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
    auto const& gpu_identity = request.compute_enabled ? request.compute_offer_gpu_identity : request.gpu_identity;
    if (!gpu_identity.empty())
    {
        bind_replot_gpu(result, pos2gpu::list_gpu_devices(),
            [&](std::string const& physical) { return gpu_identity == "host:" + request.host + '/' + physical; });
    }
#endif
    result.pool_offer_ram = request.compute_offer_ram_bytes; result.pool_offer_cpus = request.compute_offer_cpu_threads;
    result.pool_offer_vram = request.compute_offer_gpu_bytes;
    result.pool_codec_ram = request.compute_codec_ram_bytes;
    result.compute_worker_reservation = request.compute_worker_reservation;
    if (!request.compute_offer_backend.empty()) result.pool_offer_backend = request.compute_offer_backend;
    result.batch = request.batch_members; result.backend = request.backend; result.backend_set = true;
    result.construction = request.engine; result.migration_stage = true;
    result.protected_resources = true; result.protected_gpu_bytes = request.gpu_bytes;
    // The engine charges both I/O windows inside ram_bytes and only overlaps
    // final output with physically independent scratch. Keep that ordinary
    // disk pipeline while serializing generation under the farm envelope.
    result.generation_overlap = false; result.generation_overlap_auto = false;
    result.cancelled = [cancelled = options.cancelled, until] { return (cancelled && cancelled()) || Clock::now() >= until; };
    return result;
}
inline Stage replot_stage(AssessmentPreparation const& preparation, NativeRequest const& request, std::vector<Remaining> remaining,
    uint64_t ready_members, bool building, bool verifying, bool future, std::string name = {})
{
    resource_detail::require(!building || !verifying, "migration construction and proof phases must be supervised sequentially");
    Stage result; result.name = name.empty() ? building ? "construction" : verifying ? "verification" : future ? "final-future" : "checkpoint" : std::move(name);
    result.future_filter = future; result.remaining = std::move(remaining);
    bind_native_stage(preparation, request, ready_members, result, building, verifying); return result;
}
inline Stage replot_stage(Profile const& profile, NativeRequest const& request, std::vector<Remaining> remaining,
    uint64_t ready_members, bool building, bool verifying, bool future, std::string name = {})
{
    resource_detail::require(!building || !verifying, "migration construction and proof phases must be supervised sequentially");
    return replot_stage(AssessmentPreparation(profile), request, std::move(remaining), ready_members, building, verifying, future, std::move(name));
}
inline uint64_t replot_ready_members(FarmingState const& state, uint64_t ready_files)
{
    using namespace resource_detail;
    uint64_t result = 0;
    for (auto const& directory : state.directories)
    {
        auto const& layout = directory.layout; uint64_t const files = std::min(ready_files, layout.files);
        ready_files -= files;
        if (!files) continue;
        result = add(result, layout.prefix_members(files));
    }
    require(!ready_files, "migration ready prefix exceeds immutable output assignments"); return result;
}
// Forecast only work still required at this exact stopped boundary. Current
// counts are caller-authoritative after native retirement and fresh complete
// registry unload checks; this function never guesses an already-retired
// cohort away. Future whole-cohort reductions retain the ordinary forecast's
// explicit conditional unload assumption for fully observable inventories.
inline Assessment assess_replot_remaining(Profile const& profile, NativeRequest const& request, FarmInventory const& inventory,
    ReplotReview const& review, ReplotJournal const& journal, std::vector<Remaining> remaining, uint64_t ready_members,
    std::optional<ReplotVerification> verification = {})
{
    using namespace resource_detail;
    validate_replot_review(review); validate_replot_progress(review, journal);
    auto const policy = verification.value_or(replot_verification_policy(review.verification));
    require(journal.batch <= review.batches.size(),
        "remaining replot assessment exceeds its immutable boundary");
    require(journal.retired_prefix == (journal.batch < review.batches.size() ? review.batches[size_t(journal.batch)].first_source : review.sources.size()),
        "remaining replot assessment has a different retired source prefix");
    auto members = [&](size_t batch)
    { auto const& output = review.batches.at(batch); return review.farm.directories.at(size_t(output.lane)).layout.file_members(output.ordinal); };
    auto const completed_members = journal.completed_lanes.empty() ? replot_ready_members(review.farm, journal.batch) : replot_completed_members(journal);
    uint64_t exposed_members = completed_members, total_members = 0;
    for (auto const& directory : review.farm.directories) total_members = add(total_members, directory.layout.total_members);
    std::set<size_t> known_ready;
    if (journal.batch < review.batches.size() && !replot_lane_completed(review, journal, journal.batch) && (journal.verified_stage || journal.published || journal.ready))
    {
        exposed_members = add(exposed_members, members(size_t(journal.batch)));
        if (journal.published || journal.ready) known_ready.insert(size_t(journal.batch));
    }
    for (auto const& output : journal.queued) if (output.verified_stage || output.published || output.ready)
    {
        exposed_members = add(exposed_members, members(size_t(output.batch)));
        if (output.published || output.ready) known_ready.insert(size_t(output.batch));
    }
    require(ready_members >= completed_members && ready_members <= exposed_members,
        "remaining replot assessment has an unaudited ready member prefix");
    std::map<std::string, bool> can_confirm_unload;
    for (auto const& plot : inventory.plots) if (!plot.alias_of && !(plot.status == "non-plot" && !plot.header_validated && !plot.reason.empty()))
    {
        bool const known = plot.header_validated || (!plot.reader_identity.empty() && !plot.reader_version.empty());
        auto [at, fresh] = can_confirm_unload.emplace(plot.workload_id, known); if (!fresh) at->second = at->second && known;
    }
    auto workload = [&](ReplotBatch const& batch, size_t source) -> InventoryPlot const&
    { return inventory.plots.at(size_t(review.sources.at(size_t(batch.first_source) + source))); };
    auto progress = [&](size_t index) -> std::vector<ReplotCandidateProgress> const*
    {
        auto const queued = std::find_if(journal.queued.begin(), journal.queued.end(), [&](auto const& output) { return output.batch == index; });
        if (queued != journal.queued.end()) return &queued->retirements;
        return index == journal.batch ? &journal.retirements : nullptr;
    };
    uint64_t outstanding_debt = replot_pending(review, inventory, journal).early_bytes;
    require(outstanding_debt <= review.reclaim_before_bytes, "outstanding early deletions exceed the reviewed allowance");
    auto reduce = [&](std::vector<Remaining>& counts, InventoryPlot const& plot)
    {
        auto at = std::find_if(counts.begin(), counts.end(), [&](auto const& item) { return item.workload == plot.workload_id; });
        require(at != counts.end() && at->count, "remaining replot forecast lost an active source workload");
        auto known = can_confirm_unload.find(plot.workload_id);
        if (at->count > 1 || (known != can_confirm_unload.end() && known->second)) --at->count;
    };
    auto const restart_counts = remaining; AssessmentAccumulator accumulation(profile); std::string exhausted_selection;
    auto& checks = accumulation.cache();
    auto phase = [&](std::vector<Remaining> const& counts, uint64_t ready, bool building, bool verifying, std::string const& name)
    { for (bool future : {false, true}) accumulation.add(replot_stage(checks.preparation(), request, counts, ready, building, verifying, future, name)); };
    phase(remaining, ready_members, false, false, "current-confirmed-boundary-supervision");
    for (size_t index = size_t(journal.batch); index < review.batches.size(); ++index)
    {
        if (replot_lane_completed(review, journal, index)) continue;
        auto const& batch = review.batches[index]; bool const current = index == journal.batch;
        bool const proof = replot_requires_proof(policy, index);
        auto const queued = std::find_if(journal.queued.begin(), journal.queued.end(), [&](auto const& output) { return output.batch == index; });
        bool const sealed = (current && (journal.verified_stage || journal.published || journal.ready)) ||
            (queued != journal.queued.end() && (queued->verified_stage || queued->published || queued->ready));
        auto const retirements = progress(index);
        require(!retirements || retirements->size() == batch.sources, "remaining replot assessment lacks its exact pending retirement ledger");
        auto const prefix = "remaining-batch-" + std::to_string(index);
        phase(remaining, ready_members, false, false, prefix + "-conditional-before-retirement");
        std::vector<size_t> early;
        if (!sealed)
        {
            (void)replot_verification_window(review, request, index, proof, profile.adaptive);
            if (retirements) for (size_t source = 0; source < retirements->size(); ++source)
            {
                auto const candidate = (*retirements)[source];
                require(candidate.state == ReplotRetirement::active || candidate.predelete,
                    "unsealed remaining batch has an unauthorized post-publication retirement");
                if (candidate.predelete && candidate.state != ReplotRetirement::retired) early.push_back(source);
            }
            auto selected = select_replot_predeletions(size_t(batch.sources), review.reclaim_before_bytes, outstanding_debt, std::move(early),
                [&](size_t source)
                {
                    bool const active = !retirements || (*retirements)[source].state == ReplotRetirement::active;
                    auto const& plot = workload(batch, source);
                    return ReplotPredeleteCandidate{plot.identity.allocated_bytes, active && plot.identity.links == 1 && !plot.alias_of};
                }, [&](std::span<size_t const> prospective)
                {
                    auto counts = remaining; for (auto source : prospective) reduce(counts, workload(batch, source));
                    for (bool future : {false, true})
                        if (!checks.assess(replot_stage(checks.preparation(), request, counts, ready_members, true, false, future)).feasible ||
                            !checks.assess(replot_stage(checks.preparation(), request, counts, ready_members, false, proof, future)).feasible) return false;
                    return true;
                });
            if (selected.search_exhausted && exhausted_selection.empty()) exhausted_selection = prefix + ":predelete-selection-search-bound-exhausted";
            early = std::move(selected.sources);
            for (auto source : early) reduce(remaining, workload(batch, source));
            phase(remaining, ready_members, true, false, prefix + "-conditional-build-after-confirmed-unload");
            phase(remaining, ready_members, false, proof, prefix + (proof ? "-conditional-proof" : "-conditional-structure") + "-after-confirmed-unload");
        }
        if (journal.completed_lanes.empty()) ready_members = std::max(ready_members, replot_ready_members(review.farm, uint64_t(index) + 1));
        else if (!known_ready.contains(index)) ready_members = std::min(total_members, add(ready_members, members(index)));
        phase(restart_counts, ready_members, false, false, prefix + "-restart-with-unconfirmed-future-registries");
        phase(remaining, ready_members, false, false, prefix + "-conditional-replacement-overlap");
        for (size_t source = 0; source < batch.sources; ++source)
        {
            bool const retired = retirements && (*retirements)[source].state == ReplotRetirement::retired;
            if (!retired && std::find(early.begin(), early.end(), source) == early.end()) reduce(remaining, workload(batch, source));
        }
        bool const ready = queued != journal.queued.end() ? queued->ready.has_value() : current && journal.ready;
        if (retirements && !ready)
            outstanding_debt -= replot_pending_bytes(review, inventory, index, *retirements);
    }
    accumulation.add(replot_stage(checks.preparation(), request, remaining, ready_members, false, false, true,
        "remaining-final-after-conditional-confirmed-source-unload"));
    auto result = accumulation.finish();
    if (!exhausted_selection.empty()) fail(result, std::move(exhausted_selection));
    return result;
}
inline FarmingAssessment replot_native_farming_assessment(FarmingState const& state, uint64_t memory_limit)
{
    using namespace resource_detail;
    require(state.fixed_extent && !state.capacity_fill && !state.directories.empty(),
            "migration requires a fixed ordinary farming forecast");
    auto const count = state.directories.size();
    uint64_t retained = multiply(count, sizeof(StorageDevice) + sizeof(FarmingDestination) +
        sizeof(FarmingDrivePlan) + sizeof(std::vector<uint16_t>) + 8 * sizeof(size_t));
    require(retained < memory_limit / 2, "migration destinations exceed their assessment memory grant");
    std::vector<StorageDevice> devices; std::vector<FarmingDestination> destinations; std::vector<FarmingDrivePlan> layouts;
    std::vector<std::vector<uint16_t>> members;
    devices.reserve(count); destinations.reserve(count); layouts.reserve(count); members.reserve(count);
    StorageProbeCache probes;
    for (auto const& directory : state.directories)
    {
        devices.push_back(storage_device(file_io::native_path(directory.directory), nullptr, &probes));
        retained = add(retained, multiply(storage_snapshot_bytes(devices.back()) - sizeof(StorageDevice), 2));
        retained = add(retained, multiply(directory.layout.files, sizeof(uint16_t)));
        require(retained < memory_limit / 2, "migration native forecast exceeds its assessment memory grant");
        destinations.push_back(directory.storage); layouts.push_back(directory.layout); members.emplace_back();
        auto& values = members.back(); values.reserve(size_t(directory.layout.files));
        for (uint64_t file = 0; file < directory.layout.files; ++file) values.push_back(directory.layout.file_members(file));
    }
    auto const physical = farming_writer_groups(devices, state.directories);
    auto const read_ceilings = storage_read_ceilings(devices, physical);
    for (size_t i = 0; i < destinations.size(); ++i)
    {
        auto& storage = destinations[i]; storage.resource = physical[i];
        storage.opaque_backing = storage_backing_unknown(devices[i]);
        storage.read_bytes_per_second = std::min(farming_storage_profile(storage).read_bytes_per_second,
            static_cast<long double>(read_ceilings[i]));
    }
    // Keep the ordinary model's complete conditional quality/RAM admission.
    // Its eligibility-weighted CPU/I/O means never become mixed burst bounds.
    return farming_assess(state.config, destinations, layouts, members, memory_limit / 2);
}
inline void write_replot_request_json(std::ostream& out, NativeRequest const& request)
{
    out << "{\"host\":"; pos2gpu::write_json_text(out, request.host);
    out << ",\"backend\":"; pos2gpu::write_json_text(out, request.backend);
    out << ",\"engine\":"; pos2gpu::write_json_text(out, request.engine);
    out << ",\"ram_bytes\":" << request.ram_bytes << ",\"cpu_threads\":" << request.cpu_threads
        << ",\"cpu_affinity_lanes\":" << request.cpu_affinity_lanes
        << ",\"gpu_bytes\":" << request.gpu_bytes << ",\"standing_gpu_bytes\":" << request.standing_gpu_bytes
        << ",\"batch_members\":" << request.batch_members
        << ",\"group_members\":" << request.group_members
        << ",\"construction_us\":" << request.construction_us << ",\"verification_us\":" << request.verification_us
        << ",\"verification_ram_bytes\":" << request.verification_ram_bytes << ",\"verification_cpu_threads\":" << request.verification_cpu_threads
        << ",\"controller_ram_bytes\":" << request.controller_ram_bytes << ",\"adapter_ram_bytes\":" << request.adapter_ram_bytes
        << ",\"adapter_cpu_threads\":" << request.adapter_cpu_threads << ",\"adapter_timeout_us\":" << request.adapter_timeout_us
        << ",\"gpu_binding_verified\":" << (request.gpu_binding_verified ? "true" : "false") << ",\"gpu_identity\":";
    pos2gpu::write_json_text(out, request.gpu_identity);
    if (request.generation_peak_bytes) out << ",\"generation_peak_bytes\":" << request.generation_peak_bytes;
    if (request.compute_enabled)
        out << ",\"compute_enabled\":true,\"compute_session_ram_bytes\":" << request.compute_session_ram_bytes
            << ",\"compute_codec_ram_bytes\":" << request.compute_codec_ram_bytes
            << ",\"compute_offer_ram_bytes\":" << request.compute_offer_ram_bytes
            << ",\"compute_offer_cpu_threads\":" << request.compute_offer_cpu_threads
            << ",\"compute_offer_gpu_bytes\":" << request.compute_offer_gpu_bytes
            << ",\"compute_offer_owned\":" << (request.compute_offer_owned && request.compute_worker_reservation ? "true" : "false")
            << ",\"compute_offer_candidate\":" << (request.compute_offer_owned && !request.compute_worker_reservation ? "true" : "false");
    for (auto const& [name, values] : {std::pair{"output_resources", &request.output_resources}, {"scratch_resources", &request.scratch_resources}, {"source_resources", &request.source_resources}})
    {
        out << ",\"" << name << "\":["; bool comma = false;
        for (auto const& id : *values) { if (comma) out << ','; comma = true; pos2gpu::write_json_text(out, id); }
        out << ']';
    }
    out << '}';
}
class ReplotGate
{
    Profile profile_;
    AdmissionGate gate_;
    LocalPressureSampler sampler_;
    resource_detail::Graph graph_;
    std::optional<uint64_t> previous_tick_;
    std::optional<uint64_t> accepted_own_anon_;
    std::optional<uint64_t> accepted_child_anon_;
    uint64_t controller_ram_bytes_ = 0;
    // The caller reports only live/identity-reserved services it owns, never
    // all reviewed workers on this host. Phase totals still reserve all of them.
    std::function<uint64_t(bool)> owned_background_ram_;
    std::function<std::string()> farming_health_;
    Admission poll_impl(Stage const& stage, bool active, SupervisedProcess const* proof = nullptr, uint64_t proof_ram_bytes = 0)
    {
        using namespace resource_detail;
        bool const constructing = active && !proof;
        require(!proof || (active && stage.construction.empty() &&
            (!stage.verification.empty() != !stage.supervision.empty()) && proof_ram_bytes),
            "active worker monitoring requires its one capped verification or supervision phase");
        auto memory = [&](std::vector<Demand> const& demands)
        { uint64_t bytes = 0; for (auto const& d : demands)
          { auto const& r = graph_.resources[graph_.find(d.resource)];
            if (r.kind == ResourceKind::host_memory && r.host == profile_.native.host) bytes = add(bytes, add(d.resident_units, d.transient_units)); }
          return bytes; };
        auto const background = owned_background_ram_ ? owned_background_ram_(constructing) : 0;
        require(background <= memory(stage.background), "owned compute services exceed their reviewed local background demand");
        OwnMemoryCredit credit; credit.parent_limit_bytes = add(constructing ? memory(stage.construction) : controller_ram_bytes_, background);
        credit.child_limit_bytes = proof_ram_bytes;
        uint64_t lanes = 0;
        if (active || controller_ram_bytes_)
        {
            require(!constructing || (!stage.construction.empty() && stage.verification.empty() && stage.supervision.empty()),
                "active monitoring requires the running construction phase");
            auto own_cpu = [&](std::vector<Demand> const& demands) { for (auto const& d : demands)
            {
                auto const& resource = graph_.resources[graph_.find(d.resource)];
                if (resource.kind == ResourceKind::cpu && resource.host == profile_.native.host)
                    lanes = resource_detail::add(lanes, resource_detail::add(d.required_units, d.reserved_units));
            } };
            own_cpu(stage.construction); own_cpu(stage.verification); own_cpu(stage.supervision); own_cpu(stage.background);
            lanes = std::min<uint64_t>(lanes, profile_detail::logical_cpus());
            require(lanes, "owned processes have no declared CPU reservation");
        }
        std::string failure;
        try
        {
            auto reading = sampler_.sample(profile_, Clock::now(), lanes, proof, credit.parent_limit_bytes != 0); auto const now = Clock::now();
            bool const duplicate_tick = previous_tick_ && reading.producer_tick_ms <= *previous_tick_;
            if (gate_.observe(reading, now))
            { accepted_own_anon_ = sampler_.own_anon_bytes(); accepted_child_anon_ = sampler_.child_anon_bytes(); }
            else if (!duplicate_tick) failure = "unavailable-current-local-pressure";
            if (credit.parent_limit_bytes && !sampler_.own_anon_bytes()) failure = "unavailable-current-own-anonymous-memory";
            if (proof && !sampler_.child_anon_bytes()) failure = "unavailable-current-proof-anonymous-memory";
            previous_tick_ = reading.producer_tick_ms;
        }
        catch (ProcessObservationUnavailable const&) { throw; }
        catch (std::exception const&) { failure = "unavailable-current-local-pressure"; }
        if (credit.parent_limit_bytes && !accepted_own_anon_) failure = "unavailable-current-own-anonymous-memory";
        if (proof && !accepted_child_anon_) failure = "unavailable-current-proof-anonymous-memory";
        if (failure.empty() && farming_health_) failure = farming_health_();
        if (!failure.empty()) gate_.pause();
        credit.parent_resident_bytes = accepted_own_anon_.value_or(0);
        credit.child_resident_bytes = proof ? accepted_child_anon_.value_or(0) : 0;
        auto result = gate_.evaluate_owned(stage, Clock::now(), credit);
        if (!failure.empty()) { resource_detail::fail(result.assessment, failure); result.allowed = false; result.paused = true; }
        return result;
    }
public:
    explicit ReplotGate(Profile profile, std::string actual_host, uint64_t controller_ram_bytes = 0,
        std::function<uint64_t(bool)> owned_background_ram = {})
        : profile_(std::move(profile)), gate_(profile_), sampler_(actual_host), graph_(profile_),
          controller_ram_bytes_(controller_ram_bytes), owned_background_ram_(std::move(owned_background_ram))
    {
        resource_detail::require(!actual_host.empty() && actual_host == profile_detail::host_name() && actual_host == profile_.native.host,
                                 "migration runtime gate host differs from the reviewed execution host");
    }
    void farming_health(std::function<std::string()> check) { farming_health_ = std::move(check); }
    Admission poll(Stage const& stage)
    { return poll_impl(stage, false); }
    // Sole monitor caller, while the declared construction reservation is held.
    // This is not admission of new work: static envelopes remain fully charged.
    Admission poll_active(Stage const& stage) { return poll_impl(stage, true); }
    Admission poll_verification(Stage const& stage, SupervisedProcess const& proof, uint64_t proof_ram_bytes)
    { resource_detail::require(!stage.verification.empty(), "proof worker has no verification reservation"); return poll_impl(stage, true, &proof, proof_ram_bytes); }
    Admission poll_structure(Stage const& stage, SupervisedProcess const& worker, uint64_t worker_ram_bytes)
    { resource_detail::require(!stage.supervision.empty(), "structural worker has no supervision reservation"); return poll_impl(stage, true, &worker, worker_ram_bytes); }
    Admission wait(Stage const& stage, uint64_t timeout_ms, std::function<bool()> const& cancelled = {},
                   std::function<void(Admission const&)> const& on_pause = {})
    {
        resource_detail::require(timeout_ms && timeout_ms <= 3600000, "invalid migration admission wait deadline");
        auto const static_result = assess_stage(profile_, stage);
        if (!static_result.feasible)
        {
            Admission refused; refused.assessment = static_result; refused.paused = true;
            if (on_pause) on_pause(refused);
            throw std::runtime_error("migration stage does not fit its reviewed resource envelopes");
        }
        std::optional<std::string> reported_reason;
        for (;;)
        {
            resource_detail::require(!cancelled || !cancelled(), "migration resource wait cancelled");
            auto current = poll(stage); if (current.allowed) return current;
            if (on_pause)
            {
                auto const& reasons = current.assessment.reasons;
                std::string_view const reason = reasons.empty() ? std::string_view{} : reasons.front();
                if (!reported_reason || *reported_reason != reason)
                {
                    on_pause(current);
                    reported_reason.emplace(reason);
                }
            }
            // Resource pressure has no aggregate expiry. Individual work and
            // RPC attempts retain their own bounded watchdogs after admission.
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min<uint64_t>(timeout_ms, 50)));
        }
    }
    static uint64_t memory_bytes(Profile const& profile)
    { return resource_detail::add(resource_detail::multiply(profile_memory(profile), 4), AssessmentCache::memory_bytes(profile)); }
};
} // namespace group_grow::farm
