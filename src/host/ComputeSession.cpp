#include "host/ComputeSession.hpp"
#include "host/ComputeDiscovery.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeWorker.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/GroupFarmFile.hpp"
#include "host/WindowsFile.hpp"
#include "host/NumaTopology.hpp"
#include "gpu/DeviceIds.hpp"
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
#include "gpu/GpuDeviceList.hpp"
#include "host/GroupGpu.hpp"
#include "host/PlotRuntimeOptions.hpp"
#endif
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <system_error>
#include <thread>

namespace pos2gpu
{
namespace
{
namespace pool = group_grow::pool;
void require(bool value, char const* message)
{ if (!value) throw std::invalid_argument(message); }
pool::DiscoveryOptions discovery_options(pool::PoolIdentity const& identity)
{
    pool::DiscoveryOptions result; result.pool_id = identity.pool_id; result.node_id = identity.node_id;
    result.name = identity.name; result.server_name = identity.server_name; result.interfaces = identity.defaults.interfaces;
    return result;
}
pool::PoolIdentity required_pool(std::filesystem::path const& path)
{
    auto identity = pool::load_pool(path); require(bool(identity), "saved pool membership disappeared"); return std::move(*identity);
}
void prepare_automatic_offer(pool::PoolIdentity const& identity, group_grow::WorkerConfig& config,
    std::function<std::vector<pool::Endpoint>()> discover)
{
    config.server_name = identity.server_name; config.max_brokers = identity.defaults.max_brokers;
    config.idle_only = config.idle_only || identity.defaults.idle_only;
    config.tls.share_on(identity.defaults.interfaces);
    if (identity.defaults.discovery) config.discover_brokers = std::move(discover);
    group_grow::fit_worker_broker_budget(config);
}
} // namespace

struct PoolPairings::Impl
{
    pool::PoolIdentity identity;
    std::vector<pool::Endpoint> direct;
    std::unique_ptr<pool::ComputeDiscovery> discovery;
    std::string diagnostic;
    size_t next_endpoint = 0;
    std::vector<PendingPoolPairing> known;
};
PoolPairings::PoolPairings(pool::PoolIdentity identity, std::vector<pool::Endpoint> direct, bool browse) : impl_(std::make_unique<Impl>())
{
    require(identity.can_invite, "approve pairing on the machine that created this pool");
    if (direct.empty() && !identity.defaults.broker.empty()) direct.push_back(pool::parse_endpoint(identity.defaults.broker));
    if (browse && identity.defaults.discovery) impl_->discovery = std::make_unique<pool::ComputeDiscovery>(discovery_options(identity));
    impl_->identity = std::move(identity); impl_->direct = std::move(direct);
}
PoolPairings::~PoolPairings() = default;
bool PoolPairings::browsing() const { return bool(impl_->discovery); }
std::string const& PoolPairings::diagnostic() const { return impl_->diagnostic; }
pool::PairingPolicy PoolPairings::broker_policy() const { return pool::saved_broker_policy(impl_->identity); }
void PoolPairings::set_broker_policy(pool::PairingPolicy policy) { pool::configure_broker_policy(impl_->identity, policy); }
std::vector<PendingPoolPairing> PoolPairings::pending(std::chrono::steady_clock::time_point deadline)
{
    auto endpoints = impl_->direct;
    if (impl_->discovery) for (auto const& service : impl_->discovery->services())
        if (service.role == "broker" && service.pairing) endpoints.push_back(service.endpoint);
    impl_->diagnostic.clear();
    if (endpoints.empty()) impl_->diagnostic = "No pairing broker found. Start an enrolled broker or select it with --broker HOST:PORT.";
    std::set<std::string> visited;
    std::erase_if(endpoints, [&](auto const& endpoint) { return !visited.insert(pool::endpoint_text(endpoint)).second; });
    auto const now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::erase_if(impl_->known, [&](auto const& p) { return p.request.expires <= uint64_t(now) || !visited.contains(pool::endpoint_text(p.broker)); });
    for (size_t i = 0; i < endpoints.size(); ++i)
    {
        auto left = deadline - std::chrono::steady_clock::now();
        if (left <= left.zero()) break;
        impl_->next_endpoint %= endpoints.size();
        auto endpoint = endpoints[impl_->next_endpoint++];
        endpoint.server_name = impl_->identity.server_name;
        // Give other brokers a turn when a route is slow. Keep still-valid
        // observations from brokers outside this refresh's time budget.
        auto slice = std::max(std::chrono::milliseconds(100),
            std::chrono::duration_cast<std::chrono::milliseconds>(left) / int64_t(endpoints.size() - i));
        auto tls = impl_->identity.tls; tls.timeout_ms = 750; tls.max_frame_bytes = 65536; tls.read_only_membership = true;
        try
        {
            auto client = pool::BrokerClient(endpoint, tls, 1).with_deadline(std::min(deadline, std::chrono::steady_clock::now() + slice));
            auto requests = client.pairing_requests(impl_->identity.pool_id);
            std::erase_if(impl_->known, [&](auto const& p) { return p.broker == endpoint; });
            for (auto& request : requests) impl_->known.push_back({std::move(request), endpoint});
        }
        catch (std::exception const& e) { impl_->diagnostic = pool::endpoint_text(endpoint) + ": " + e.what(); }
    }
    std::set<std::string> requests;
    std::vector<PendingPoolPairing> result;
    for (auto const& p : impl_->known) if (requests.insert(p.request.digest).second) result.push_back(p);
    std::sort(result.begin(), result.end(), [](auto const& a, auto const& b) { return a.request.reference < b.request.reference; });
    return result;
}
void PoolPairings::decide(PendingPoolPairing const& selected, bool approve, std::string_view code)
{ decide(selected, approve, code, code.empty() ? pool::PairingPolicy::Approve : pool::PairingPolicy::Code); }
void PoolPairings::decide(PendingPoolPairing const& selected, bool approve, std::string_view code, pool::PairingPolicy method)
{
    auto tls = impl_->identity.tls; tls.timeout_ms = 2000; tls.max_frame_bytes = 65536;
    auto list = pool::BrokerClient(selected.broker, tls, 1).pairing_requests(impl_->identity.pool_id);
    auto found = std::find_if(list.begin(), list.end(), [&](auto const& req) { return req.digest == selected.request.digest; });
    require(found != list.end(), "pairing request is no longer pending");
    auto decision = pool::decide_pairing(impl_->identity, *found, approve, code, method);
    // A fresh mutual TLS session transfers the newly signed membership to a
    // dedicated broker before it releases the certificate to the applicant.
    pool::BrokerClient(selected.broker, tls, 1).pairing_decision(found->digest, decision);
}
std::jthread PoolPairings::serve_relays(pool::PoolIdentity const& identity, std::shared_ptr<pool::ComputeDiscovery> discovery,
    std::vector<pool::Endpoint> direct)
{
    if (!identity.can_invite || (!discovery && direct.empty())) return {};
    return std::jthread([identity, discovery = std::move(discovery), direct = std::move(direct)](std::stop_token stop)
    {
        using Clock = std::chrono::steady_clock;
        PoolPairings authority(identity, {}, false);
        std::mutex mutex; std::condition_variable_any wake; std::unique_lock lock(mutex);
        while (!stop.stop_requested())
        {
            authority.impl_->direct = direct;
            if (discovery) for (auto const& service : discovery->services())
                if (service.role == "broker" && service.pairing && !service.instance.starts_with(identity.node_id + '-'))
                    authority.impl_->direct.push_back(service.endpoint);
            try
            {
                if (!authority.impl_->direct.empty())
                {
                    auto minimum = authority.broker_policy();
                    for (auto const& entry : authority.pending(Clock::now() + std::chrono::milliseconds(500)))
                    {
                        if (stop.stop_requested()) return;
                        try
                        {
                            if (entry.request.policy < minimum)
                            {
                                auto requirement = pool::pairing_requirement(identity, entry.request);
                                auto tls = identity.tls; tls.timeout_ms = 2000; tls.max_frame_bytes = 65536;
                                pool::BrokerClient(entry.broker, tls, 1).pairing_decision(entry.request.digest, requirement);
                            }
                            else if (entry.request.policy == pool::PairingPolicy::Open)
                                authority.decide(entry, true, {}, pool::PairingPolicy::Open);
                        }
                        catch (std::exception const&) {} // Another broker can still complete its requests in this pass.
                    }
                }
            }
            catch (std::exception const&) {} // A disappearing relay or a concurrent decision is rechecked on the next refresh.
            wake.wait_for(lock, stop, std::chrono::seconds(2), [] { return false; });
        }
    });
}

std::optional<PlottingSelectionStamp> plotting_selection_stamp(std::filesystem::path const& directory)
{
    // Replacing the primary profile need not change its parent directory's
    // timestamp. Owner routing and the fill listener must see the same edits.
    std::error_code error;
    auto const modified = std::filesystem::last_write_time(private_storage_path(directory), error);
    if (error) return {};
    auto const profile = std::filesystem::last_write_time(private_storage_path(directory / "profile"), error);
    return PlottingSelectionStamp{modified, error ? std::nullopt : std::optional(profile)};
}

struct AdditionalPlottingPools::Impl
{
    using Clock = std::chrono::steady_clock;
    std::filesystem::path directory;
    Use use = Use::Plotting;
    bool include_fill_source = true;
    Clock::time_point next_scan{}, reload_profiles{};
    std::optional<PlottingSelectionStamp> stamp;
    std::optional<pool::PoolIdentity> primary;
    std::vector<pool::PoolIdentity> members;
    std::vector<pool::PoolEnrollmentIssue> issues;
    std::map<std::vector<std::string>, std::unique_ptr<pool::ComputeDiscovery>> browsers;
    bool selected(pool::PoolIdentity const& member) const
    {
        return member.defaults.plotting_source ||
            (use == Use::ComputeStatus && primary && member.pool_id == primary->defaults.worker_pool);
    }
    bool browse(pool::PoolIdentity const& member) const
    {
        // Status adds worker discovery separately, on the lending machine's
        // interfaces. A saved broker address is shared by both roles.
        return member.defaults.discovery && (use != Use::ComputeStatus || member.defaults.plotting_source);
    }
    pool::ComputeDiscovery& browser(std::vector<std::string> const& interfaces)
    {
        auto found = browsers.find(interfaces);
        if (found != browsers.end()) return *found->second;
        pool::DiscoveryOptions options; options.interfaces = interfaces;
        options.browse_workers = use == Use::JobInspection;
        auto added = browsers.emplace(interfaces, std::make_unique<pool::ComputeDiscovery>(std::move(options)));
        return *added.first->second;
    }
    void refresh()
    {
        auto const now = Clock::now();
        if (now < next_scan) return;
        next_scan = now + std::chrono::seconds(1);
        auto const current = plotting_selection_stamp(directory);
        if (current && stamp == current && now < reload_profiles) return;
        // Periodically reload credentials and nested profiles as well.
        reload_profiles = now + std::chrono::seconds(30);
        issues.clear();
        try { primary = pool::load_pool(directory); }
        catch (std::exception const& e) { primary.reset(); issues.push_back({{}, e.what()}); }
        try { members = use == Use::ComputeStatus ? pool::additional_enrollments(directory, issues) : pool::additional_plotting_pools(directory, issues); }
        catch (std::exception const& e) { members.clear(); issues.push_back({{}, e.what()}); }
        stamp = current;
        std::set<std::vector<std::string>> needed;
        for (auto const& member : members)
        {
            if (!selected(member)) continue;
            if (member.certificate_expired || member.authority_expired)
            { issues.push_back({member.pool_id, "expired compute enrollment"}); continue; }
            if (!browse(member)) continue;
            auto const& interfaces = member.defaults.interfaces;
            needed.insert(interfaces); browser(interfaces);
        }
        if (primary && primary->defaults.used_for_plotting(include_fill_source) && primary->defaults.discovery &&
            !primary->certificate_expired && !primary->authority_expired) needed.insert(primary->defaults.interfaces);
        std::erase_if(browsers, [&](auto const& item) { return !needed.contains(item.first); });
    }
};
AdditionalPlottingPools::AdditionalPlottingPools(std::filesystem::path directory, Use use, bool include_fill_source) : impl_(std::make_unique<Impl>())
{ impl_->directory = std::move(directory); impl_->use = use; impl_->include_fill_source = include_fill_source; impl_->refresh(); }
AdditionalPlottingPools::~AdditionalPlottingPools() = default;
std::optional<pool::PoolIdentity> const& AdditionalPlottingPools::primary() const { return impl_->primary; }
std::vector<pool::PoolIdentity> const& AdditionalPlottingPools::members() const { return impl_->members; }
std::vector<pool::PoolEnrollmentIssue> const& AdditionalPlottingPools::issues() const { return impl_->issues; }
bool AdditionalPlottingPools::browsing() const { return !impl_->browsers.empty(); }
pool::ComputeDiscovery const* AdditionalPlottingPools::cached_browser(pool::PoolIdentity const& member) const
{
    auto const at = impl_->browsers.find(member.defaults.interfaces);
    return impl_->browse(member) && at != impl_->browsers.end() ? at->second.get() : nullptr;
}
std::vector<pool::OwnerBrokerRoute> AdditionalPlottingPools::brokers(std::vector<pool::OwnerBrokerRoute>* direct_workers)
{
    impl_->refresh();
    std::vector<pool::OwnerBrokerRoute> routes;
    for (auto const& member : impl_->members)
    {
        if (!impl_->selected(member) || member.certificate_expired || member.authority_expired) continue;
        if (!member.defaults.broker.empty())
        {
            auto endpoint = pool::parse_endpoint(member.defaults.broker); endpoint.server_name = member.server_name;
            routes.push_back({std::move(endpoint), member.tls, {}, member.pool_id});
        }
        if (impl_->browse(member))
        {
            for (auto const& service : impl_->browsers.at(member.defaults.interfaces)->services())
            {
                if (service.pool_id != member.pool_id) continue;
                auto endpoint = service.endpoint; endpoint.server_name = member.server_name;
                if (service.role == "broker") routes.push_back({std::move(endpoint), member.tls, service.instance, member.pool_id});
                else if (direct_workers && service.role == "worker" && direct_workers->size() <= 128)
                    direct_workers->push_back({std::move(endpoint), member.tls, service.instance, member.pool_id});
            }
        }
    }
    return routes;
}

group_grow::WorkerConfig make_group_compute_offer(GroupOptions const& args, std::shared_ptr<group_grow::CodecScheduler> scheduler)
{
    require(!args.pool_broker.empty() && args.pool_offer_ram && args.pool_offer_cpus, "local compute offer has no bounded broker, CPU or RAM scope");
    group_grow::WorkerConfig config;
    // Only the presence of a broker route affects readonly transport admission.
    // The automatic session replaces this placeholder with its actual endpoint.
    config.broker = args.pool_broker == "auto" ? pool::Endpoint{"127.0.0.1", 1} : pool::parse_endpoint(args.pool_broker);
    config.broker.server_name = args.pool_server_name;
    config.tls.ca_file = args.pool_ca; config.tls.cert_file = args.pool_cert; config.tls.key_file = args.pool_key;
    if (args.automatic_compute) config.tls.membership_directory = args.pool_directory;
    config.tls.timeout_ms = unsigned(args.pool_socket_timeout_ms); config.tls.max_frame_bytes = uint32_t(args.pool_frame_bytes);
    config.listen = args.pool_listen.empty() ? pool::Endpoint{"::", 0} : pool::parse_endpoint(args.pool_listen);
    if (!args.pool_advertise.empty()) config.advertise = pool::parse_endpoint(args.pool_advertise);
    config.capacity = {uint32_t(args.pool_offer_cpus), uint32_t(args.pool_offer_slots), args.pool_offer_ram, args.pool_offer_vram};
    config.backend = args.pool_offer_backend; config.tier = args.tier; config.device = args.gpu_device_id();
    config.cpu_affinity = args.producer_cpu_affinity;
    config.require_cpu_affinity = args.protected_resources && !config.cpu_affinity.empty();
    if (!config.cpu_affinity.empty())
        config.generation_threads = unsigned(std::min<uint64_t>(config.cpu_affinity.size(), args.pool_offer_cpus));
    config.task_timeout_ms = unsigned(args.pool_timeout_ms);
    config.identity_reservation = args.compute_worker_reservation;
    // Protected migration reserves the complete executor independently of its
    // owner/client/codec partition. Reuse the worker's own bounded CPU gate;
    // ordinary jobs retain their established shared owner scheduler.
    config.cpu_scheduler = args.protected_resources ? nullptr : std::move(scheduler);
    require(args.pool_frame_bytes <= UINT64_MAX - args.window, "local compute transport bound overflows");
    config.max_task_bytes = args.window + args.pool_frame_bytes; config.admit_start = args.compute_admit_worker;
    if (args.automatic_compute)
    {
        auto const identity = required_pool(std::filesystem::path(reinterpret_cast<char8_t const*>(args.pool_directory.c_str())));
        prepare_automatic_offer(identity, config, [] { return std::vector<pool::Endpoint>{}; });
    }
    else group_grow::default_worker_resources(config);
    return config;
}

static bool has_plotting_source(pool::PoolIdentity const& primary, bool include_fill_source)
{
    auto active = [](auto const& member) { return !member.certificate_expired && !member.authority_expired; };
    if (primary.defaults.used_for_plotting(include_fill_source) && active(primary)) return true;
    std::vector<pool::PoolEnrollmentIssue> issues;
    auto const additional = pool::additional_plotting_pools(primary.directory, issues);
    return std::any_of(additional.begin(), additional.end(), active);
}
bool saved_compute_available(std::filesystem::path const& directory, std::string* storage_owner, bool include_fill_source)
{
    auto const path = directory.empty() ? pool::pool_directory() : directory;
    auto primary = pool::load_pool(path);
    bool const selected = primary && has_plotting_source(*primary, include_fill_source);
    if (storage_owner) *storage_owner = primary && (include_fill_source || !primary->defaults.fill_only || selected) ? primary->node_id : "";
    return selected;
}
bool pinned_compute_broker(GroupOptions const& args)
{
    if (args.protected_resources) return true; // Reviewed service admissions bind the owner and broker.
    auto selected = args.compute_settings.find("--compute-broker");
    return selected != args.compute_settings.end() && selected->second != "auto";
}
static bool reviewed_compute(GroupOptions const& args)
{
    return args.replot || args.protected_resources || (!args.from_plan.empty() &&
        group_grow::farm::inventory_detail::is_replot_review(args.from_plan));
}
bool include_fill_pool(GroupOptions const& args)
{
    auto const& request = args.compute_requested ? *args.compute_requested : static_cast<GroupComputeOptions const&>(args);
    return args.reviewed_fill_pool || !request.automatic_local_compute || !request.pool_broker.empty() ||
        !request.pool_listen.empty() || !request.pool_advertise.empty() || request.pool_codec_ram ||
        ((args.command == "fill" || args.command == "plan" || args.command == "status") && args.directory_farm && !reviewed_compute(args));
}
static bool automatic_fill_pool(GroupOptions const& args)
{
    auto const& request = args.compute_requested ? *args.compute_requested : static_cast<GroupComputeOptions const&>(args);
    return (args.command == "fill" || args.command == "plan") && args.directory_farm && !reviewed_compute(args) &&
        request.compute_mode == "auto" &&
        request.pool_broker.empty() && request.pool_owner.empty() && request.pool_ca.empty() && request.pool_cert.empty() &&
        request.pool_key.empty() && request.pool_listen.empty() && request.pool_advertise.empty() && !request.pool_codec_ram;
}
bool optional_fill_pool(GroupOptions const& args)
{ return args.automatic_local_compute && automatic_fill_pool(args); }
std::string selected_fill_broker_pool(GroupOptions const& args)
{
    if (!automatic_fill_pool(args)) return {};
    auto member = pool::load_pool(args.pool_directory.empty() ? pool::pool_directory() :
        std::filesystem::path(reinterpret_cast<char8_t const*>(args.pool_directory.c_str())));
    return member && !member->certificate_expired && !member->authority_expired &&
        member->defaults.broker.empty() && member->defaults.used_for_plotting(true) ? member->pool_id : std::string{};
}
bool open_fill_pool(GroupOptions const& args, std::filesystem::path const& directory)
{
    auto local = [&](std::exception const& error)
    {
        if (!args.automatic_local_compute || !args.pool_directory.empty() || pool::load_pool(directory)) throw;
        if (!args.quiet) std::cerr << "[fill] " << error.what() << ". Continuing locally. To let workers join, supply "
            "a writable private location with --compute-directory DIR.\n";
        return false;
    };
    try { (void)pool::open_or_create_pool(directory, pool::machine_name(), true); return true; }
    catch (std::filesystem::filesystem_error const& error)
    {
        if (error.code() != std::errc::read_only_file_system && error.code() != std::errc::permission_denied &&
            error.code() != std::errc::no_space_on_device) throw;
        return local(error);
    }
    catch (PrivateStorageUnavailable const& error) { return local(error); }
}
void prepare_group_compute(GroupOptions& args, bool use_saved_pool)
{
    require(args.compute_mode == "auto" || args.compute_mode == "off", "--compute requires auto or off");
    require(args.compute_mode != "off" || args.automatic_local_compute,
        "no member producer is enabled: use --compute auto for pool workers or --compute-local on for local generation");
    if (args.automatic_compute) return;
    // An explicit storage owner scopes new keys even without a broker.
    // Reconfiguring producers must leave a recovered job's scope intact.
    if (args.pool_owner_explicit && !args.seed_owner) args.seed_owner = args.pool_owner;
    args.local_compute = !args.local_devices.empty();
    if (args.devices.empty()) args.local_device_backend.clear();
    bool const limited_backend = args.pool_offer_backend_set && args.pool_offer_backend != "auto";
    bool const limited_slots = args.pool_offer_slots && args.compute_settings.contains("--offer-slots");
    if (!args.automatic_local_compute)
        require(!args.local_compute && !args.pool_offer_ram && !args.pool_offer_cpus && !args.pool_offer_vram &&
            !limited_backend && !limited_slots &&
            args.pool_listen.empty() && args.pool_advertise.empty(), "--compute-local off conflicts with local devices or compute offer options");
    bool const reviewed = reviewed_compute(args);
    bool requested_limits = args.pool_offer_ram || args.pool_offer_cpus || args.pool_offer_vram ||
        limited_backend || limited_slots;
    bool const automatic_slots = !args.pool_offer_slots || !args.compute_settings.contains("--offer-slots");
    pool::ComputeDefaults defaults;
    auto const cpus = std::clamp(group_grow::profile_detail::logical_cpus(), 1u, 1024u);
    auto const workers = args.workers ? std::min<uint64_t>(args.workers, cpus) : cpus;
    auto select_devices = [&]
    {
        args.automatic_devices.clear();
        require(!limited_backend || !args.backend_set || args.backend == "auto" ||
            args.pool_offer_backend == args.backend, "--offer-backend conflicts with the plotting backend");
        if (args.pool_offer_backend != "gpu" && (!args.backend_set || args.backend != "gpu"))
            for (auto& node : available_numa_nodes())
                args.automatic_devices.push_back({cpu_device_id(node.node_id), "auto", std::move(node.cpus)});
        auto const cpu_count = args.automatic_devices.size();
        bool inventory_complete = true;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        auto const& runtime = plot_runtime_options();
        auto const cap = pool::capped_offer(runtime.max_vram, pool::capped_offer(args.pool_offer_vram_limit, defaults.gpu_bytes));
        bool const cpu_only = cpu_count && !args.device_set && cap && cap <= runtime.vram_margin;
        if (!cpu_only && args.pool_offer_backend != "cpu" && (!args.backend_set || args.backend != "cpu"))
        {
            std::set<std::string> physical;
            try
            {
                auto const inventory = list_gpu_devices();
                auto const selected = args.device_pci.empty() ? args.device : uint64_t(gpu_at_pci(args.device_pci, inventory));
                for (auto const& gpu : inventory)
                {
                    if (args.device_set ? gpu.id != selected : !gpu.auto_dispatchable) continue;
                    if (!gpu.physical_identity.empty() && !physical.insert(gpu.physical_identity).second) continue;
                    args.automatic_devices.push_back({int(gpu.id), args.tier, {}});
                }
            }
            catch (std::exception const& error)
            {
                if (!args.device_pci.empty()) throw;
                inventory_complete = false;
                if (args.verbose) std::cerr << "[compute] Local GPU discovery: " << error.what() << '\n';
            }
        }
#endif
        // Keep the observed local backend even when one native CPU needs no
        // worker service. The requested backend still applies to pool workers.
        if (!args.device_set && inventory_complete && cpu_count)
            args.local_device_backend = args.automatic_devices.size() == cpu_count ? "cpu" : "auto";
        args.local_compute = !args.automatic_devices.empty();
    };
    auto private_resources = [&]
    {
        require(args.automatic_local_compute, "--compute-local off conflicts with selected local devices");
        require(args.pool_listen.empty() && args.pool_advertise.empty(),
            "selected local devices run for this job; remove local listener and advertise overrides");
        require((!args.pool_offer_backend_set && !args.automatic_compute && defaults.backend == "auto") || args.pool_offer_backend == "auto" ||
            std::all_of(args.local_devices.begin(), args.local_devices.end(), [&](auto const& device)
            { return is_cpu_device(device.device) == (args.pool_offer_backend == "cpu"); }),
            "--offer-backend conflicts with the selected local devices");
        args.pool_offer_cpus = pool::capped_offer(args.pool_offer_cpus, std::max<uint64_t>(1, workers - 1));
        auto host = args.max_ram;
        if (auto const bound = group_grow::profile_detail::memory_bound(); bound.observed)
        {
            auto const session = args.automatic_compute ? ComputeSession::memory_bytes : 0;
            host = std::min(host, bound.available - std::min(bound.available, session));
        }
        auto const generation = host / 4 * 3;
        args.pool_offer_ram = args.pool_offer_ram ? std::min(args.pool_offer_ram, generation) : generation;
        if (automatic_slots) args.pool_offer_slots = args.generation_devices().size();
    };
    auto cap_offer = [&]
    {
        args.pool_offer_ram_limit = pool::capped_offer(args.pool_offer_ram_limit, defaults.host_bytes);
        if (args.pool_offer_ram_limit) args.pool_offer_ram = std::min(args.pool_offer_ram, args.pool_offer_ram_limit);
        args.pool_offer_cpu_limit = pool::capped_offer(args.pool_offer_cpu_limit, defaults.cpus);
        if (args.pool_offer_cpu_limit) args.pool_offer_cpus = std::min(args.pool_offer_cpus, args.pool_offer_cpu_limit);
        if (defaults.slots)
        {
            if (args.local_compute || !automatic_slots)
                args.pool_offer_slots = std::min<uint64_t>(args.pool_offer_slots, defaults.slots);
            else args.pool_offer_slots = defaults.slots;
        }
        args.pool_offer_vram_limit = pool::capped_offer(args.pool_offer_vram_limit, defaults.gpu_bytes);
        args.pool_offer_vram = pool::capped_offer(args.pool_offer_vram, args.pool_offer_vram_limit);
    };
    auto fit_private_task = [&]
    {
        auto const cpu = [](auto const& device) { return is_cpu_device(device.device); };
        bool const single_node = args.local_devices.size() == 1 && cpu(args.local_devices.front());
        if (args.automatic_devices.empty() && !single_node) return;
        // Only directory fills reserve an enrolled producer outside its
        // worker service. Keep that service for a separate machine partition.
        bool const local = args.pool_broker.empty() && (!args.plotting_worker_identity || args.directory_farm);
        bool const native = local && !requested_limits;
        bool const native_cpu = local && (!defaults.host_bytes || args.max_ram <= defaults.host_bytes);
        if (single_node && !native_cpu) return;
#if defined(GROW_GPU_BACKEND) && GROW_GPU_BACKEND
        // A GPU lane needs its runtime in the generation partition before it can accept a member.
        if (args.pool_offer_ram <= group_grow::WorkerService::controller_bytes + group_grow::GpuProducer::runtime_host_allowance_bytes() &&
            !std::all_of(args.automatic_devices.begin(), args.automatic_devices.end(), cpu))
        {
            // A single native producer can use the whole unpartitioned budget.
            if (native && std::count_if(args.automatic_devices.begin(), args.automatic_devices.end(), cpu) <= 1)
                args.automatic_devices.clear();
            else std::erase_if(args.automatic_devices, [&](auto const& device) { return !cpu(device); });
            if (automatic_slots) args.pool_offer_slots = std::min<uint64_t>(args.pool_offer_slots, args.automatic_devices.size());
        }
#endif
        if (!std::all_of(args.automatic_devices.begin(), args.automatic_devices.end(), cpu)) return;
        // One CPU producer has no transport. Reserving a worker partition
        // here can starve the writer even as the total job budget grows.
        bool const direct_cpu = native_cpu && !args.generation_devices().empty();
        if (!direct_cpu || (args.generation_devices().size() > 1 && args.pool_offer_cpus > 1))
        {
            auto const [k, strength] = args.initial_compute_shape();
            require(args.window <= UINT64_MAX - args.pool_frame_bytes, "local compute transport bound overflows");
            auto const bytes = group_grow::minimum_cpu_task_bytes(k, strength, args.window + args.pool_frame_bytes);
            if (!args.automatic_devices.empty() && args.pool_offer_ram >= group_grow::WorkerService::controller_bytes &&
                bytes <= args.pool_offer_ram - group_grow::WorkerService::controller_bytes) return;
        }
        require(!args.pool_broker.empty() || args.create_fill_pool || native || direct_cpu,
            "local generation cannot fit a member within --offer-ram and --max-host-ram");
        if (direct_cpu) args.backend = "cpu";
        args.automatic_devices.clear(); args.local_compute = false;
        args.pool_offer_ram = args.pool_offer_cpus = args.pool_offer_vram = 0;
    };
    auto standalone = [&]
    {
        if (args.pool_broker.empty()) args.pool_owner.clear();
        bool const automatic = !args.command.empty() && args.fixtures.empty() && !args.device_set &&
            (args.devices.empty() || args.backend == "auto");
        if (!args.local_compute && (automatic || requested_limits) && !reviewed && args.pool_listen.empty() && args.pool_advertise.empty())
        {
            if (!args.pool_offer_backend_set && defaults.backend == "auto") args.pool_offer_backend = args.backend;
            select_devices();
            if (args.create_fill_pool && !args.local_compute)
                args.pool_offer_ram = args.pool_offer_cpus = args.pool_offer_vram = 0;
            else if (requested_limits)
                require(args.local_compute || !args.pool_broker.empty(), "no local device matches the requested plotting backend");
            // One native producer needs no private scheduling or transport partition.
            if (!requested_limits && args.automatic_devices.size() <= 1)
            {
                if (!args.automatic_devices.empty() && !is_cpu_device(args.automatic_devices.front().device))
                    args.device = unsigned(args.automatic_devices.front().device);
                if (args.local_device_backend == "cpu") args.backend = "cpu";
                args.local_compute = false; args.automatic_devices.clear();
            }
        }
        if (args.local_compute)
        {
            if (args.pool_broker.empty()) require(!args.pool_codec_ram, "remote encoding requires a compute broker");
            private_resources(); cap_offer(); fit_private_task();
            if (args.local_compute && args.pool_broker.empty()) args.pool_codec_auto = false;
        }
    };
    if (args.compute_mode == "off")
    {
        require(args.pool_broker.empty() && args.pool_ca.empty() && args.pool_cert.empty() && args.pool_key.empty() &&
            args.pool_listen.empty() && args.pool_advertise.empty(), "--compute off cannot be combined with connection options");
        standalone();
        return;
    }
    // Explicit credentials retain the existing direct-connection interface.
    if (!args.pool_ca.empty() || !args.pool_cert.empty() || !args.pool_key.empty())
    {
        require(!args.pool_broker.empty(), "explicit shared compute credentials require a broker");
        standalone();
        return;
    }
    auto const directory = args.pool_directory.empty() ? pool::pool_directory() :
        std::filesystem::path(reinterpret_cast<char8_t const*>(args.pool_directory.c_str()));
    auto identity = pool::load_pool(directory);
    if (!identity)
    {
        require(args.pool_broker.empty(), "shared compute needs saved pool membership; use compute create or compute plotting add-pool");
        args.create_fill_pool = use_saved_pool && !directory.empty() && automatic_fill_pool(args) &&
            args.max_ram > ComputeSession::memory_bytes + (32ULL << 20);
        require(args.automatic_local_compute || args.create_fill_pool,
            "--compute-local off requires a selected plotting pool; use compute create or compute plotting add-pool");
        if (!args.automatic_local_compute) return;
        standalone();
        return;
    }
    bool const fill_source = include_fill_pool(args);
    // A first fill does not enroll other commands or change their local seed namespace.
    bool const outside_fill = identity->defaults.fill_only && !fill_source;
    bool const no_sources = (outside_fill || (!reviewed && args.pool_broker.empty())) && !has_plotting_source(*identity, fill_source);
    bool const fill_only = outside_fill && no_sources;
    if (identity->local_fill_seed && (args.command == "fill" || args.command == "plan") &&
        !reviewed && !args.pool_owner_explicit && !args.seed_owner)
        args.seed_owner.emplace();
    if (args.automatic_local_compute && !fill_only)
    {
        args.plotting_worker_identity = std::make_shared<PlottingWorkerIdentity>(*identity);
        defaults = identity->defaults;
        if (defaults.backend != "auto")
        {
            require(!limited_backend || args.pool_offer_backend == defaults.backend,
                "--offer-backend conflicts with the configured worker backend");
            args.pool_offer_backend = defaults.backend;
        }
        requested_limits = requested_limits || defaults.cpus || defaults.host_bytes || defaults.gpu_bytes ||
            defaults.slots || defaults.backend != "auto";
    }
    if (no_sources)
        require(args.automatic_local_compute, "--compute-local off requires a selected plotting pool; use compute create or compute plotting add-pool");
    if (no_sources || !use_saved_pool || (args.max_ram <= ComputeSession::memory_bytes + (32ULL << 20) && optional_fill_pool(args)))
    {
        // Keep the storage owner's key namespace through local execution.
        if (!args.seed_owner && !fill_only) args.seed_owner = identity->node_id;
        standalone();
        return;
    }
    args.automatic_compute = true;
    auto const encoded = identity->directory.u8string();
    args.pool_directory.assign(reinterpret_cast<char const*>(encoded.data()), encoded.size());
    args.pool_ca = identity->tls.ca_file; args.pool_cert = identity->tls.cert_file; args.pool_key = identity->tls.key_file;
    args.pool_server_name = identity->server_name;
    if (args.pool_owner.empty()) args.pool_owner = identity->node_id;
    if (args.pool_broker.empty()) args.pool_broker = identity->defaults.broker.empty() ? "auto" : identity->defaults.broker;
    require(args.max_ram > ComputeSession::memory_bytes + (32ULL << 20),
        "automatic compute needs more than 160 MiB of host RAM; increase --max-host-ram or use --compute off");
    args.max_ram -= ComputeSession::memory_bytes;
    if (!args.automatic_local_compute) return;
    if (!args.pool_offer_backend_set && defaults.backend == "auto") args.pool_offer_backend = args.backend_set ? args.backend : "auto";
    // Reviewed migrations and explicit listeners admit a whole worker.
    if (!args.local_compute && !reviewed && args.pool_listen.empty() && args.pool_advertise.empty())
    {
        select_devices();
        if (!args.local_compute)
        {
            args.pool_offer_ram = args.pool_offer_cpus = args.pool_offer_vram = 0;
            return; // A matching remote producer may still join the broker.
        }
    }
    if (args.local_compute) private_resources();
    else
    {
        if (args.pool_listen.empty() && identity->defaults.worker_port)
            args.pool_listen = pool::endpoint_text({"::", identity->defaults.worker_port});
        if (!args.pool_offer_ram) args.pool_offer_ram = std::max(args.max_ram / 2, std::min(uint64_t(256) << 20, args.max_ram / 4 * 3));
    }
    if (!args.pool_offer_cpus) args.pool_offer_cpus = std::max<uint64_t>(1, workers - 1);
    cap_offer(); fit_private_task();
}

ComputeInspection inspect_group_compute(GroupOptions const& args, std::chrono::steady_clock::time_point deadline,
    std::string const& hosted_broker)
{
    using Clock = std::chrono::steady_clock;
    ComputeInspection result;
    auto const now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    if (now >= 0) result.observed_at_unix_ms = uint64_t(now);
    result.unknowns = "exact plot parameters, resource fit and new lease admission are not tested; broker pages and direct worker observations may advance during inspection";
    result.next_action = "use compute status --verbose to inspect authenticated task wait reasons";
    auto expired = [&] { return Clock::now() >= deadline || (args.cancelled && args.cancelled()); };
    auto issue = [&](std::string endpoint, std::string reason)
    {
        result.complete = false;
        if (result.issues.size() < 128) result.issues.push_back({std::move(endpoint), std::move(reason)});
    };
    try
    {
        bool const private_devices = args.local_compute || !args.local_devices.empty();
        if (args.compute_mode == "off" && !private_devices)
        {
            result.status = "disabled"; result.reason = "shared compute is disabled for this command";
            result.next_action = "continue with local execution, or select --compute auto when shared compute is intended"; return result;
        }
        bool const explicit_tls = !args.automatic_compute &&
            (!args.pool_ca.empty() || !args.pool_cert.empty() || !args.pool_key.empty());
        auto identity = explicit_tls || args.compute_mode == "off" ? std::optional<pool::PoolIdentity>{} : pool::load_pool(args.pool_directory.empty() ? pool::pool_directory() :
            std::filesystem::path(reinterpret_cast<char8_t const*>(args.pool_directory.c_str())));
        result.configured = bool(identity) || explicit_tls;
        if (!result.configured)
        {
            if (private_devices)
            {
                result.status = "local-execution-selected"; result.reason = "explicit local producers are selected";
                result.unknowns = "current selected-device and exact task admission are not tested";
                result.next_action = "continue fill when intended; execution rechecks device and task admission"; return result;
            }
            result.status = "not-configured"; result.reason = "no saved compute enrollment or explicit connection was selected";
            result.next_action = "start an ordinary fill to host a pool when resources permit, or select an existing pool with compute plotting add-pool"; return result;
        }
#ifdef _WIN32
        result.service_lifecycle = "background compute uses Task Scheduler for the logged-in user; changed defaults, executable or imported credentials require compute service restart; manager state was not queried";
#else
        result.service_lifecycle = "background compute requires an active systemd user manager and follows its login policy; changed defaults, executable or imported credentials require compute service restart; manager state was not queried";
#endif
        pool::TlsOptions tls;
        if (!explicit_tls && identity)
        {
            tls = identity->tls; result.certificate_expired = identity->certificate_expired;
            result.authority_expired = identity->authority_expired; result.certificate_expires = identity->certificate_expires;
            result.authority_expires = identity->authority_expires;
            result.worker_pool_id = identity->worker_pool_id();
            if (!result.worker_pool_id.empty()) try
            {
                auto const intent = pool::load_worker_intent(pool::saved_worker_pool(*identity));
                result.local_worker_intent = intent == pool::WorkerIntent::Paused ? "paused" : intent == pool::WorkerIntent::Draining ? "draining" : "active";
                result.local_worker_intent_action = intent == pool::WorkerIntent::Active ?
                    "saved local controls allow new tasks; this setting alone does not show whether a worker is running" :
                    "saved pause/drain settings survive service restarts; use compute resume on the intended worker to accept new tasks";
            }
            catch (std::exception const& error)
            {
                result.local_worker_intent = "unavailable";
                issue(result.worker_pool_id, error.what());
            }
        }
        else
        {
            tls.ca_file = args.pool_ca; tls.cert_file = args.pool_cert; tls.key_file = args.pool_key;
        }
        tls.read_only_membership = true; tls.max_frame_bytes = 65536; tls.deadline = deadline;
        tls.timeout_ms = 1000;
        require(args.max_ram > pool::BrokerClient::memory_bytes(1) + (4ULL << 20),
            "compute inspection transport and bounded records exceed the available host memory");
        std::vector<pool::OwnerBrokerRoute> brokers;
        std::vector<pool::OwnerBrokerRoute> direct_workers;
        std::optional<AdditionalPlottingPools> additional;
        auto server_name = args.pool_server_name.empty() && identity ? identity->server_name : args.pool_server_name;
        auto primary_route = [&](pool::Endpoint endpoint, std::string instance = {})
        {
            endpoint.server_name = server_name;
            brokers.push_back({std::move(endpoint), tls, std::move(instance), identity ? identity->pool_id : std::string{}});
        };
        bool const pinned = pinned_compute_broker(args);
        bool const fill_source = include_fill_pool(args);
        if (identity && !pinned) additional.emplace(identity->directory, AdditionalPlottingPools::Use::JobInspection, fill_source);
        bool use_primary = !identity || identity->defaults.used_for_plotting(fill_source) || pinned;
        if (identity && use_primary && (identity->authority_expired || identity->certificate_expired))
        {
            auto reason = identity->authority_expired ? "the saved pool authority has expired" : "this machine's enrolled certificate has expired";
            if (!additional || additional->members().empty())
            {
                result.status = identity->authority_expired ? "authority-expired" : "renewal-required";
                result.reason = reason; result.blocking = !private_devices;
                result.next_action = identity->authority_expired ? "create a new pool and re-enroll its members" :
                    "use compute renew-request, have the authority sign it with compute renew-sign, then use compute renew-import and restart active compute services";
                return result;
            }
            issue(identity->pool_id, reason); use_primary = false;
        }
        auto route = args.pool_broker;
        if (route.empty() && identity) route = identity->defaults.broker;
        if (use_primary && !pinned && !hosted_broker.empty()) primary_route(pool::parse_endpoint(hosted_broker));
        if (use_primary && !route.empty() && route != "auto") primary_route(pool::parse_endpoint(route));
        result.discovery = "not requested; explicit broker selected";
        std::unique_ptr<pool::ComputeDiscovery> discovery;
        if (use_primary && identity && !pinned && identity->defaults.discovery && !expired())
        {
            auto options = discovery_options(*identity);
            options.browse_workers = true;
            discovery = std::make_unique<pool::ComputeDiscovery>(std::move(options));
        }
        if (discovery || (additional && additional->browsing()))
        {
            auto const start = Clock::now();
            auto const until = std::min(start + (deadline - start) / 2, start + std::chrono::seconds(2));
            while (!expired() && Clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            result.discovery = discovery ? discovery->status() : "browsed additional plotting pools";
        }
        else if (brokers.empty()) result.discovery = "disabled in saved compute settings";
        if (discovery) for (auto const& service : discovery->services())
        {
            if (service.role == "broker") primary_route(service.endpoint, service.instance);
            else if (service.role == "worker")
            {
                auto endpoint = service.endpoint; endpoint.server_name = server_name;
                direct_workers.push_back({std::move(endpoint), tls, service.instance, identity->pool_id});
            }
        }
        if (additional)
        {
            for (auto peer : additional->brokers(&direct_workers))
            {
                peer.tls.read_only_membership = true; peer.tls.max_frame_bytes = tls.max_frame_bytes;
                peer.tls.timeout_ms = tls.timeout_ms; peer.tls.deadline = deadline;
                brokers.push_back(std::move(peer));
            }
            for (auto const& error : additional->issues()) issue(error.pool_id, error.reason);
            if (!use_primary && additional->members().empty() && additional->issues().empty())
            {
                result.status = private_devices ? "local-execution-selected" : "no-plotting-sources";
                result.reason = "no saved pool is selected to supply workers to this job";
                result.blocking = !private_devices;
                result.next_action = private_devices ? "continue using local devices, or add capacity with compute plotting add-pool" :
                    "use compute plotting add-pool to select a source for this job";
                return result;
            }
        }
        auto omitted = discovery ? discovery->omitted_routes() : pool::ComputeDiscovery::OmittedRoutes{};
        if (additional) for (auto const& member : additional->members())
            if (auto browser = additional->cached_browser(member))
            {
                auto const missing = browser->omitted_routes();
                omitted.brokers |= missing.brokers;
                omitted.workers |= missing.workers;
            }
        if (brokers.size() > 128) { brokers.resize(128); omitted.brokers = true; }
        if (omitted.brokers) issue("", "broker discovery exceeded the bounded endpoint listing");
        std::set<std::string> endpoints;
        struct WorkerRoutes
        {
            size_t row;
            uint64_t youngest_ms = UINT64_MAX, compatible = 0, accepting = 0, held = 0;
            std::optional<pool::WorkerAdmission> admission;
            bool mixed = false, mismatch = false;
            pool::Endpoint held_endpoint;
            size_t broker_index = 0;
            group_grow::WorkerHold hold = group_grow::WorkerHold::Unknown;
        };
        std::map<std::pair<std::string, std::string>, WorkerRoutes> workers;
        bool gpu_withdrawn = false;
        constexpr uint64_t gpu_kind = pool::capability(pool::Kind::GenerateGpu);
        auto const generation_kinds = pool::capability(pool::Kind::GenerateCpu) | gpu_kind;
        auto const required_generation = args.backend_set && args.backend == "cpu" ? pool::capability(pool::Kind::GenerateCpu) :
            args.backend_set && args.backend == "gpu" ? gpu_kind : generation_kinds;
        auto const codec_kind = pool::capability(pool::Kind::Pack);
        auto const generation_contract = group_grow::worker_compatibility(pool::Kind::GenerateAny);
        auto const codec_contract = group_grow::worker_compatibility(pool::Kind::Pack);
        require(!generation_contract.empty() && !codec_contract.empty(), "this build has no shared compute contract identities");
        auto record_worker = [&](auto const& worker, uint64_t offered, std::optional<uint64_t> registration_age)
        {
            auto key = std::pair{worker.identity, worker.instance};
            if (workers.size() >= 128 && !workers.contains(key)) { issue("", "worker listing exceeded the bounded combined row limit"); return; }
            auto [at, added] = workers.try_emplace(std::move(key), WorkerRoutes{result.worker_resources.size()});
            if (added) { result.worker_resources.emplace_back(); ++result.workers; }
            auto& routes = at->second;
            auto& row = result.worker_resources[routes.row];
            uint64_t const compatible = (worker.compatibility == generation_contract ? offered & generation_kinds : 0) |
                (worker.codec_compatibility == codec_contract ? offered & codec_kind : 0);
            if (registration_age)
            {
                // Each broker receives admission changes and refreshed offers
                // independently. Keep acceptance paired with its own contract.
                routes.compatible |= compatible;
                if (worker.admission == pool::WorkerAdmission::Accepting)
                {
                    // A worker keeps its GPU capability during recovery or
                    // memory pressure while still accepting CPU and codec work.
                    auto const accepting = worker.capacity.gpu_bytes ? compatible : compatible & ~gpu_kind;
                    gpu_withdrawn |= accepting != compatible;
                    routes.accepting |= accepting;
                }
                else routes.held |= compatible;
                routes.mismatch |= compatible != (offered & (generation_kinds | codec_kind));
                if (!routes.admission) routes.admission = worker.admission;
                else routes.mixed |= *routes.admission != worker.admission;
                if (!row.registered) { row.registered = true; ++result.registered_workers; }
                result.oldest_worker_registration_age_ms = std::max(result.oldest_worker_registration_age_ms, *registration_age);
                // Keep one physical partition, from the youngest registration.
                if (!added && *registration_age >= routes.youngest_ms) return;
                routes.youngest_ms = *registration_age;
            }
            else
            {
                // A direct worker can supply hardware for setup before the
                // plotting job starts its broker. It contributes no job route.
                if (!row.observed_directly) { row.observed_directly = true; ++result.direct_workers; }
                if (!added) return;
            }
            auto const& hardware = worker.hardware;
            row = {worker.identity, worker.instance, hardware.host, hardware.gpu_identity,
                pool::admission_name(worker.admission), hardware.partition.cpu_threads, hardware.partition.slots,
                hardware.partition.host_bytes, hardware.partition.gpu_bytes, hardware.standing_host_bytes,
                hardware.logical_cpus, hardware.total_host_bytes, hardware.available_host_bytes, hardware.total_gpu_bytes, compatible,
                hardware.observed_at_unix_ms, worker.gpu_recovery, row.registered, row.observed_directly};
        };
        std::set<std::pair<std::string, std::string>> authenticated_brokers;
        for (size_t i = 0; i < brokers.size(); ++i)
        {
            auto const& broker = brokers[i];
            auto const& endpoint = broker.endpoint;
            auto const address = pool::endpoint_text(endpoint);
            if (!endpoints.insert(broker.pool_id + ':' + address).second) continue;
            if (expired()) { issue(address, "overall live inspection time budget exhausted"); break; }
            try
            {
                pool::BrokerClient base(endpoint, broker.tls, 1);
                auto client = base.with_deadline(pool::route_deadline(deadline, brokers.size() - i));
                uint64_t cursor = 0; unsigned remaining = 128;
                do
                {
                    if (expired()) { issue(address, "overall live inspection time budget exhausted"); break; }
                    auto page = client.status({pool::StatusSection::Workers, cursor, std::min(remaining, pool::max_status_page_size)});
                    if (!cursor)
                    {
                        std::string broker_identity; auto epoch = client.epoch(&broker_identity);
                        require(page.identity == broker_identity, "broker identity changed during inspection");
                        if (!epoch.empty() && !authenticated_brokers.emplace(page.identity, std::move(epoch)).second) break;
                        ++result.brokers; result.checked = true;
                        result.broker_resources.push_back({page.identity, page.host});
                    }
                    require(page.worker_records.size() <= remaining && (!page.next_cursor || page.next_cursor > cursor),
                        "broker inspection exceeded its bounded status page");
                    remaining -= unsigned(page.worker_records.size()); cursor = page.next_cursor;
                    for (auto const& worker : page.worker_records)
                    {
                        record_worker(worker, worker.capabilities, worker.seen_ms);
                        auto found = workers.find({worker.identity, worker.instance});
                        if (worker.admission != pool::WorkerAdmission::Accepting && found != workers.end())
                        {
                            auto& routes = found->second;
                            routes.held_endpoint = worker.endpoint; routes.held_endpoint.server_name = endpoint.server_name;
                            routes.broker_index = i;
                        }
                    }
                    if (cursor && !remaining) issue(address, "worker listing truncated at the bounded row limit");
                } while (cursor && remaining);
            }
            catch (std::exception const& error) { issue(address, error.what()); }
        }
        bool const registry_complete = result.complete;
        if (direct_workers.size() > 128) { direct_workers.resize(128); omitted.workers = true; }
        if (omitted.workers) issue("", "worker discovery exceeded the bounded endpoint listing");
        endpoints.clear();
        for (size_t i = 0; i < direct_workers.size(); ++i)
        {
            auto const& direct = direct_workers[i];
            auto const address = pool::endpoint_text(direct.endpoint);
            if (!endpoints.insert(direct.pool_id + ':' + address).second) continue;
            if (expired()) { issue(address, "overall live inspection time budget exhausted"); break; }
            try
            {
                auto bounded = direct.tls; bounded.read_only_membership = true; bounded.max_frame_bytes = tls.max_frame_bytes;
                bounded.timeout_ms = tls.timeout_ms; bounded.deadline = pool::route_deadline(deadline, direct_workers.size() - i);
                auto worker = group_grow::WorkerService::remote_status(direct.endpoint, bounded);
                result.checked = true;
                uint64_t capabilities = pool::capability(pool::Kind::GenerateCpu) | pool::capability(pool::Kind::Pack);
                if (worker.hardware.partition.gpu_bytes) capabilities |= pool::capability(pool::Kind::GenerateGpu);
                record_worker(worker, capabilities, {});
                auto found = workers.find({worker.identity, worker.instance});
                if (found != workers.end()) found->second.hold = worker.hold;
            }
            catch (std::exception const& error) { issue(address, error.what()); }
        }
        uint64_t compatible_kinds = 0;
        for (auto const& [identity, routes] : workers)
        {
            if (!routes.admission) continue;
            auto& worker = result.worker_resources[routes.row];
            worker.capabilities = routes.compatible;
            compatible_kinds |= routes.compatible;
            worker.accepts_generation = routes.accepting & required_generation;
            worker.accepts_codec = routes.accepting & codec_kind;
            result.accepting_generation += worker.accepts_generation; result.accepting_codec += worker.accepts_codec;
            result.incompatible += routes.mismatch;
            if (routes.mixed) { worker.admission = "varies by broker"; ++result.mixed_admission; }
            else if (*routes.admission == pool::WorkerAdmission::Paused) ++result.paused;
            else if (*routes.admission == pool::WorkerAdmission::Draining) ++result.draining;
            else if (*routes.admission == pool::WorkerAdmission::Drained) ++result.drained;
        }
        if (!result.brokers)
        {
            result.status = "unavailable"; result.complete = false;
            result.reason = "no selected broker supplied an authenticated worker registry";
            result.next_action = brokers.empty() && use_primary && !pinned && (route.empty() || route == "auto") ?
                "an automatic plotting job can start its broker and workers can then register; check status --live while the job is running" :
                "check the saved broker route, enrollment and network. For a background broker, run compute service status --role broker on its host. Retry status --live";
        }
        else if (!registry_complete)
        {
            result.status = "partial"; result.reason = "the bounded live observation is incomplete; unobserved capacity remains unknown";
        }
        else if (!result.registered_workers)
        {
            result.status = "no-workers"; result.blocking = !private_devices;
            result.reason = "the authenticated brokers currently report no registered workers";
            result.next_action = "run xchplot2 compute join on a lending machine, or check its existing registration with compute status --verbose";
        }
        else if (!(compatible_kinds & required_generation) || !(compatible_kinds & codec_kind))
        {
            result.status = result.incompatible ? "incompatible-workers" : "work-capability-unavailable"; result.blocking = !private_devices;
            auto const generation = required_generation == generation_kinds ? "generation" :
                args.backend == "gpu" ? "GPU generation" : "CPU generation";
            result.reason = !(compatible_kinds & required_generation) ?
                std::string("no registered worker offers compatible ") + generation : "no registered worker offers compatible encoding";
            result.next_action = result.incompatible ? pool::wait_reason_detail(pool::WaitReason::Incompatible) :
                pool::wait_reason_detail(pool::WaitReason::UnsupportedKind);
        }
        else if (!result.accepting_generation || !result.accepting_codec)
        {
            result.status = "admission-closed"; result.blocking = !private_devices;
            result.reason = "compatible workers currently hold new work.";
            result.next_action.clear();
            using group_grow::WorkerHold;
            std::set<WorkerHold> holds;
            auto const missing = (result.accepting_generation ? 0 : required_generation) | (result.accepting_codec ? 0 : codec_kind);
            if (gpu_withdrawn && (missing & gpu_kind))
            {
                result.reason += " A compatible worker reports no current GPU capacity.";
                result.next_action = "Run compute status --verbose on the worker to check GPU memory and recovery.";
            }
            size_t remaining = workers.size();
            for (auto const& [key, routes] : workers)
            {
                auto const until = pool::route_deadline(deadline, remaining--);
                if (!(routes.held & missing)) continue;
                auto hold = routes.hold;
                if (hold == WorkerHold::Unknown && routes.held_endpoint.port && !expired()) try
                {
                    auto bounded = brokers[routes.broker_index].tls; bounded.deadline = until;
                    auto current = group_grow::WorkerService::remote_status(routes.held_endpoint, bounded, key.first);
                    if (current.instance == key.second) hold = current.hold;
                }
                catch (std::exception const&) {} // The registry proves the hold, not its cause.
                holds.insert(hold);
            }
            auto describe = [&](WorkerHold hold, char const* reason, char const* action)
            {
                if (!holds.contains(hold)) return;
                result.reason += ' '; result.reason += reason;
                if (!result.next_action.empty()) result.next_action += ' ';
                result.next_action += action;
            };
            describe(WorkerHold::Farming, "A worker is giving local farming lookups priority.", "The worker accepts new tasks when its lookup reservation or recent pressure clears.");
            describe(WorkerHold::Idle, "A worker is waiting for its host to become idle.", "Idle lending resumes automatically when the host is quiet.");
            describe(WorkerHold::Resources, "A worker is waiting for available resources.", "Check the worker's available CPUs and resource limits.");
            describe(WorkerHold::Leaving, "A worker is leaving the pool.", "Connect an available worker.");
            describe(WorkerHold::Operator, "An operator paused or drained a worker.", "Use compute resume on that worker when it should accept new work.");
            if (holds.empty() && result.next_action.empty()) holds.insert(WorkerHold::Unknown);
            describe(WorkerHold::Unknown, "A worker's hold reason is unknown.", "Inspect the worker with compute status --verbose or check its foreground output.");
        }
        else
        {
            result.status = "compatible-workers-observed";
            result.reason = "authenticated observations report accepting workers with compatible generation and codec contracts";
        }
        if (private_devices)
        {
            result.unknowns += "; the job can also use its selected local devices subject to runtime admission";
            if (!result.accepting_generation)
            {
                if (!result.next_action.ends_with('.')) result.next_action += '.';
                result.next_action += " Local execution can continue within the job's device and resource limits.";
            }
        }
    }
    catch (std::exception const& error)
    {
        result.status = "unavailable"; result.complete = false; result.reason = error.what();
        result.next_action = "inspect compute status and the selected local enrollment, then retry status --live";
    }
    return result;
}

std::vector<pool::OwnerBrokerRoute> AdditionalPlottingPools::plotting_brokers(pool::Endpoint const& primary_endpoint,
    bool host_broker, pool::PoolIdentity const* initial, pool::ComputeDiscovery const* discovery)
{
    auto routes = brokers();
    auto const& primary = impl_->primary;
    if (!primary || !primary->defaults.used_for_plotting(impl_->include_fill_source) || primary->certificate_expired || primary->authority_expired) return routes;
    bool includes_primary = host_broker && (!initial || initial->pool_id == primary->pool_id);
    if (includes_primary) routes.insert(routes.begin(), {primary_endpoint, primary->tls, {}, primary->pool_id});
    if (!primary->defaults.broker.empty())
    {
        auto endpoint = pool::parse_endpoint(primary->defaults.broker); endpoint.server_name = primary->server_name;
        includes_primary |= endpoint == primary_endpoint;
        routes.insert(routes.begin(), {std::move(endpoint), primary->tls, {}, primary->pool_id});
    }
    if (primary->defaults.discovery)
    {
        // Keep the job's bound service and advertisements on their original
        // interfaces. Owner discovery follows the current plotting enrollment.
        if (!discovery || !initial || initial->pool_id != primary->pool_id || initial->defaults.interfaces != primary->defaults.interfaces)
            discovery = &impl_->browser(primary->defaults.interfaces);
        bool const local = primary_endpoint.host == "127.0.0.1" || primary_endpoint.host == "::1" || primary_endpoint.host == "localhost";
        for (auto const& service : discovery->services())
        {
            if (service.role != "broker" || service.pool_id != primary->pool_id) continue;
            if (includes_primary && service.endpoint.port == primary_endpoint.port && (service.endpoint.host == primary_endpoint.host ||
                (local && service.instance.starts_with(primary->node_id + '-')))) continue;
            auto endpoint = service.endpoint; endpoint.server_name = primary->server_name;
            routes.push_back({std::move(endpoint), primary->tls, service.instance, primary->pool_id});
        }
    }
    return routes;
}

bool selected_plotting_worker_available(GroupOptions const& args, std::set<std::pair<uint8_t, uint8_t>> shapes)
{
    using Clock = std::chrono::steady_clock;
    auto const deadline = Clock::now() + std::chrono::seconds(2);
    std::vector<pool::OwnerBrokerRoute> routes;
    if (args.compute_session) routes = args.compute_session->owner_brokers();
    else
    {
        AdditionalPlottingPools additional(std::filesystem::path(reinterpret_cast<char8_t const*>(args.pool_directory.c_str())),
            AdditionalPlottingPools::Use::Plotting, include_fill_pool(args));
        routes = additional.plotting_brokers();
        if (additional.browsing())
        {
            auto const until = Clock::now() + std::chrono::seconds(1);
            while (Clock::now() < until && !(args.cancelled && args.cancelled()))
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            routes = additional.plotting_brokers();
        }
    }
    for (size_t i = 0; i < routes.size(); ++i)
    {
        auto& route = routes[i];
        if (Clock::now() >= deadline || (args.cancelled && args.cancelled())) break;
        group_grow::WorkerClientConfig config;
        config.broker = std::move(route.endpoint); config.tls = std::move(route.tls);
        config.tls.read_only_membership = true; config.tls.deadline = pool::route_deadline(deadline, routes.size() - i);
        config.tls.timeout_ms = 1000; config.tls.max_frame_bytes = 65536;
        config.owner_id = pool::random_token(); config.ephemeral_owner = true;
        auto const& backend = args.compute_backend();
        config.generation_kind = backend == "gpu" ? pool::Kind::GenerateGpu :
            backend == "cpu" ? pool::Kind::GenerateCpu : pool::Kind::GenerateAny;
        config.max_task_bytes = args.window + args.pool_frame_bytes;
        group_grow::WorkerClient client(std::move(config));
        std::erase_if(shapes, [&](auto const& shape) {
            auto const hint = client.generation_capacity(shape.first, shape.second);
            return hint.availability.admission ? hint.availability.admission->available_slots != 0 : hint.slots != 0;
        });
        if (shapes.empty()) return true;
    }
    return false;
}

PlottingWorkerIdentity::PlottingWorkerIdentity(pool::PoolIdentity const& primary)
    : certificate(primary.tls.cert_file), directory_(primary.directory), stamp_(pool::worker_handoff_stamp(directory_)) {}
bool PlottingWorkerIdentity::handoff_requested()
{
    std::lock_guard lock(mutex_);
    auto const now = std::chrono::steady_clock::now();
    if (now >= next_check_)
    {
        // A waiting standalone worker refreshes its process-lock timestamp.
        // Creating the file for an ordinary service command is not a request.
        auto const stamp = pool::worker_handoff_stamp(directory_);
        if (stamp && stamp_ && *stamp != *stamp_) handoff_until_ = now + std::chrono::seconds(2);
        stamp_ = stamp; next_check_ = now + std::chrono::milliseconds(250);
    }
    return now < handoff_until_;
}

struct ComputeSession::Impl
{
    pool::PoolIdentity identity;
    std::atomic<bool> stopping{false};
    std::unique_ptr<pool::BrokerServer> broker;
    std::jthread broker_thread;
    std::thread worker_thread;
    std::shared_ptr<pool::ComputeDiscovery> discovery;
    std::mutex owner_routes_mutex;
    pool::Endpoint primary_endpoint;
    std::jthread pairing_relays;
    std::optional<AdditionalPlottingPools> additional;
    std::unique_ptr<pool::ComputeDiscovery> worker_advertisement;
    std::shared_ptr<group_grow::WorkerService> worker;
    uint64_t owned_worker_bytes = 0;
    mutable std::mutex mutex;
    std::shared_ptr<PlottingWorkerIdentity> plotting_worker_identity;
    std::condition_variable changed;
    bool offering = false, closing = false, verbose = false;
    bool const include_fill_source, pinned;
    bool pairing_listener = false;
    void start_broker()
    {
        // Binding a port does not mean the broker has enough threads to
        // serve it. Report startup failures to the normal local fallback
        // before advertising an endpoint or launching any workers.
        std::promise<void> startup;
        auto ready = startup.get_future();
        try
        {
            broker_thread = std::jthread([this, startup = std::move(startup)](std::stop_token token) mutable
            {
                std::stop_callback stop(token, [this] { stopping.store(true); });
                bool serving = false;
                try { broker->serve(stopping, [&] { startup.set_value(); serving = true; }); }
                catch (...)
                {
                    stopping.store(true);
                    if (!serving) startup.set_exception(std::current_exception());
                }
            });
            ready.get();
        }
        catch (std::system_error const& error)
        {
            if (error.code() != std::errc::resource_unavailable_try_again) throw;
            throw std::system_error(error.code(), "The system cannot start the compute broker's threads. "
                "Free system resources or raise the process thread limit to share work.");
        }
    }
    explicit Impl(GroupOptions& args) : identity(required_pool(
        std::filesystem::path(reinterpret_cast<char8_t const*>(args.pool_directory.c_str())))),
        plotting_worker_identity(args.plotting_worker_identity), verbose(args.verbose), include_fill_source(include_fill_pool(args)),
        pinned(pinned_compute_broker(args))
    {
        require(!args.protected_resources || bool(args.compute_admit_session), "protected compute session has no reviewed service admission");
        if (args.compute_admit_session) args.compute_admit_session();
        if (args.pool_broker == "auto")
        {
            // Plotting members can host a broker for their pool's workers.
            // A lending-only enrollment needs only loopback coordination.
            bool const host_pool = args.protected_resources || (identity.can_invite && !identity.defaults.fill_only) ||
                identity.defaults.used_for_plotting(include_fill_source);
            pool::BrokerOptions options; options.listen = {host_pool ? "::" : "127.0.0.1", 0}; options.tls = identity.tls;
            options.admit_worker = args.compute_admit_remote;
            pairing_listener = options.tls.pairing_listener = host_pool && identity.defaults.discovery;
            options.tls.timeout_ms = 1000; options.tls.max_frame_bytes = 65536;
            if (host_pool) options.tls.share_on(identity.defaults.interfaces);
            else options.tls.listen_interfaces = {"lo"};
            // The automatic service fits within its explicit RAM partition.
            // Larger dedicated pools can configure their own registry bounds.
            options.max_connections = 32; options.max_workers = 16; options.max_owners = 32; options.max_tasks = 1024;
            broker = std::make_unique<pool::BrokerServer>(std::move(options));
            auto address = broker->local_endpoint();
            start_broker();
            args.pool_broker = pool::endpoint_text(address);
            if (identity.defaults.discovery)
            {
                auto discover = discovery_options(identity);
                if (host_pool)
                {
                    discover.role = "broker"; discover.listeners = broker->bound_endpoints(); discover.pairing = true;
                    discover.broker_policy = [member = identity] { return pool::saved_broker_policy(member); };
                }
                discovery = std::make_shared<pool::ComputeDiscovery>(std::move(discover));
            }
            if (verbose) std::cerr << "[compute] Automatic broker on port " << address.port << '\n';
        }
        else
        {
            if (identity.defaults.discovery)
                discovery = std::make_shared<pool::ComputeDiscovery>(discovery_options(identity));
            if (verbose) std::cerr << "[compute] Using broker " << args.pool_broker << '\n';
        }
        // A dedicated broker already supplies a direct route. Discovery can
        // still find alternatives without requiring a LAN configuration change.
        if (broker && discovery && discovery->status() != "LAN discovery active")
            std::cerr << "[compute] " << discovery->status() << '\n';
        primary_endpoint = pool::parse_endpoint(args.pool_broker);
        primary_endpoint.server_name = identity.server_name;
        pairing_relays = PoolPairings::serve_relays(identity, discovery, broker ? std::vector<pool::Endpoint>{} : std::vector{primary_endpoint});
    }
    std::vector<pool::OwnerBrokerRoute> owner_routes()
    {
        if (broker && stopping.load()) throw pool::TransientTransport("The automatic compute broker stopped. Resume fill to restart it.");
        std::lock_guard lock(owner_routes_mutex);
        if (!additional) additional.emplace(identity.directory, AdditionalPlottingPools::Use::Plotting, include_fill_source);
        return additional->plotting_brokers(primary_endpoint, bool(broker), &identity, discovery.get());
    }
    ~Impl()
    {
        { std::lock_guard lock(mutex); closing = true; }
        changed.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
        // The broker must still renew leases and receive completions while
        // the embedded worker is draining for a waiting standalone worker.
        worker_advertisement.reset(); worker.reset(); discovery.reset();
        { std::lock_guard lock(mutex); owned_worker_bytes = 0; }
        stopping.store(true);
        if (broker_thread.joinable()) broker_thread.join();
    }
    bool start_worker(group_grow::WorkerConfig config)
    {
        try { if (!config.identity_reservation) config.identity_reservation = group_grow::WorkerService::reserve_identity(config.tls.cert_file); }
        catch (group_grow::WorkerAlreadyRunning const&) { return false; }
        group_grow::default_worker_resources(config);
        // capacity.host_bytes already includes the complete service baseline.
        // Publish ownership before its constructor allocates transport/GPU
        // buffers, but never when a foreign worker holds this identity.
        require(group_grow::worker_service_baseline_bytes(config) < config.capacity.host_bytes,
            "automatic worker has no host capacity after its service baseline");
        { std::lock_guard lock(mutex); owned_worker_bytes = config.capacity.host_bytes; }
        try
        {
            auto candidate = std::make_shared<group_grow::WorkerService>(std::move(config)); candidate->start();
            if (identity.defaults.discovery)
            {
                auto advertise = discovery_options(identity); advertise.role = "worker"; advertise.listeners = candidate->bound_endpoints();
                worker_advertisement = std::make_unique<pool::ComputeDiscovery>(std::move(advertise));
            }
            { std::lock_guard lock(mutex); worker = std::move(candidate); }
        }
        catch (...) { std::lock_guard lock(mutex); owned_worker_bytes = 0; throw; }
        if (verbose) std::cerr << "[compute] Local compute is available to this pool while plotting\n";
        return true;
    }
    void offer(group_grow::WorkerConfig config)
    {
        if (offering) return;
        prepare_automatic_offer(identity, config, [browse = discovery] { return browse ? browse->brokers() : std::vector<pool::Endpoint>{}; });
        // A reviewed migration owns its pre-admitted reservation outside this service.
        auto handoff = config.identity_reservation ? nullptr : plotting_worker_identity;
        if (!handoff || !handoff->handoff_requested()) start_worker(config);
        offering = true;
        worker_thread = std::thread([this, config = std::move(config), handoff = std::move(handoff)]
        {
            std::unique_lock lock(mutex);
            while (!changed.wait_for(lock, std::chrono::seconds(1), [this] { return closing; }))
            {
                lock.unlock();
                try
                {
                    if (handoff && handoff->handoff_requested())
                    {
                        std::shared_ptr<group_grow::WorkerService> retiring;
                        { std::lock_guard state(mutex); retiring = std::move(worker); }
                        if (retiring)
                        {
                            worker_advertisement.reset();
                            retiring->drain_and_stop(); retiring.reset();
                            std::lock_guard state(mutex); owned_worker_bytes = 0;
                        }
                    }
                    else if (!worker) start_worker(config);
                }
                catch (std::exception const& error)
                { std::cerr << "[compute] Local compute unavailable: " << error.what() << '\n'; }
                lock.lock();
            }
        });
    }
};
ComputeSession::ComputeSession(GroupOptions& args) : impl_(std::make_unique<Impl>(args)) { attach_owner(args); }
ComputeSession::~ComputeSession() = default;
std::string ComputeSession::broker_address() const { return pool::endpoint_text(impl_->primary_endpoint); }
void ComputeSession::attach_owner(GroupOptions& args) const
{
    args.pool_broker = broker_address();
    if (!args.pool_owner_explicit)
        args.pool_session_owner = args.pool_owner + '-' + pool::random_token().substr(0, 32);
}
void ComputeSession::offer_local(group_grow::WorkerConfig config) { impl_->offer(std::move(config)); }
std::shared_ptr<group_grow::WorkerService> ComputeSession::local_worker() const
{ std::lock_guard lock(impl_->mutex); return impl_->worker; }
std::string const& ComputeSession::pool_id() const { return impl_->identity.pool_id; }
std::vector<pool::OwnerBrokerRoute> ComputeSession::owner_brokers() const { return impl_->owner_routes(); }
std::vector<pool::JobPool> ComputeSession::dashboard_pools() const
{
    std::lock_guard lock(impl_->owner_routes_mutex);
    std::vector<pool::JobPool> result;
    std::map<pool::ComputeDiscovery const*, pool::AdvertisedPools> inventories;
    auto add = [&](pool::PoolIdentity const& member, bool primary) {
        if (result.size() == pool::JobPool::limit || member.certificate_expired || member.authority_expired) return;
        auto const& id = member.pool_id;
        pool::JobPool row{id, member.can_invite ? member.name : "Pool " + id.substr(0, 12)};
        bool const bound = primary && id == impl_->identity.pool_id;
        bool const pinned = bound && impl_->pinned;
        auto const* browse = bound && impl_->discovery && member.defaults.interfaces == impl_->identity.defaults.interfaces ? impl_->discovery.get() :
            impl_->additional ? impl_->additional->cached_browser(member) : nullptr;
        if (bound && impl_->broker)
        {
            // The owner's loopback address is local to this machine. The
            // listener's assigned port is also valid on its sharing interfaces.
            row.endpoint = "HOST:" + std::to_string(impl_->primary_endpoint.port);
            row.pairing = impl_->pairing_listener && member.defaults.broker_policy != pool::PairingPolicy::Invite;
            if (impl_->pairing_listener) row.policy = pool::pairing_policy_name(member.defaults.broker_policy);
        }
        else if (pinned) row.endpoint = pool::endpoint_text(impl_->primary_endpoint);
        else row.endpoint = member.defaults.broker;
        if (browse && member.defaults.discovery)
        {
            // Reuse each interface's current announcements across enrollments.
            // A direct selection can take a label only from that exact broker.
            auto [cache, added] = inventories.try_emplace(browse);
            if (added) cache->second = browse->pools();
            auto at = cache->second.find(id);
            pool::PoolChoice choice;
            if (at != cache->second.end() && at->second.describe(choice, pool::PairingPolicy::Open, pinned ? &impl_->primary_endpoint : nullptr))
            {
                row.name = std::move(choice.name); row.endpoint = std::move(choice.endpoint);
                row.policy = std::move(choice.broker_policy); row.advertised = true; row.pairing = choice.can_join;
            }
        }
        result.push_back(std::move(row));
    };
    auto const* primary = &impl_->identity;
    if (!impl_->pinned && impl_->additional) primary = impl_->additional->primary() ? &*impl_->additional->primary() : nullptr;
    if (primary && (impl_->pinned || primary->defaults.used_for_plotting(impl_->include_fill_source))) add(*primary, true);
    if (!impl_->pinned && impl_->additional)
        for (auto const& member : impl_->additional->members())
            if (!primary || member.pool_id != primary->pool_id) add(member, false);
    return result;
}
bool ComputeSession::hosts_broker() const { return bool(impl_->broker); }
std::unique_ptr<PoolPairings> ComputeSession::pairing_authority() const
{
    if (!impl_->identity.can_invite) return {};
    return std::make_unique<PoolPairings>(impl_->identity, std::vector{impl_->primary_endpoint}, true);
}
uint64_t ComputeSession::owned_worker_bytes() const
{ std::lock_guard lock(impl_->mutex); return impl_->owned_worker_bytes; }
} // namespace pos2gpu
