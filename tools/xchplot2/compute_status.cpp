#include "group_commands.hpp"
#include "compute_output.hpp"
#include "compute_pairing.hpp"
#include "host/ComputeDiscovery.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeSession.hpp"
#include "host/ComputeWorker.hpp"
#include "host/Json.hpp"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <map>
#include <set>
#include <tuple>
#include <thread>

namespace
{
namespace pool = group_grow::pool;
using Clock = std::chrono::steady_clock;
void require(bool value, std::string const& message)
{ if (!value) throw std::invalid_argument(message); }
unsigned number(std::string_view value, std::string const& option)
{
    unsigned result = 0;
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() && result,
        option + " requires a positive integer");
    return result;
}
void string(std::string_view value)
{
    pos2gpu::write_json_text(std::cout, value);
}
void plotting_source_json(bool selected, bool fill_only)
{
    std::cout << ",\"plotting_source\":" << (selected ? "true" : "false") << ",\"plotting_scope\":";
    string(!selected ? "none" : fill_only ? "ordinary-fill" : "all");
}
void resources(pool::Resources const& value)
{
    std::cout << "{\"cpus\":" << value.cpu_threads << ",\"slots\":" << value.slots
        << ",\"host_bytes\":" << value.host_bytes << ",\"gpu_bytes\":" << value.gpu_bytes << '}';
}
char const* kind(pool::Kind value)
{
    if (value == pool::Kind::GenerateCpu) return "generate-cpu";
    if (value == pool::Kind::GenerateGpu) return "generate-gpu";
    if (value == pool::Kind::GenerateAny) return "generate";
    return "encode";
}
struct BrokerSnapshot
{
    pool::Endpoint endpoint;
    std::string epoch;
    pool::BrokerStatusPage summary;
    std::vector<pool::BrokerWorkerStatus> workers;
    std::vector<pool::BrokerOwnerStatus> owners;
    std::vector<pool::BrokerJobStatus> jobs;
    bool truncated = false;
};
BrokerSnapshot snapshot(pool::Endpoint const& endpoint, pool::TlsOptions const& tls,
    unsigned limit, Clock::time_point deadline)
{
    pool::BrokerClient base(endpoint, tls, 1); auto client = base.with_deadline(deadline);
    std::string broker_identity;
    BrokerSnapshot result; result.endpoint = endpoint; result.epoch = client.epoch(&broker_identity);
    for (auto section : {pool::StatusSection::Workers, pool::StatusSection::Owners, pool::StatusSection::Jobs})
    {
        uint64_t cursor = 0; unsigned remaining = limit;
        do
        {
            auto page = client.status({section, cursor, std::min(remaining, pool::max_status_page_size)});
            require(page.identity == broker_identity, "broker identity changed during status");
            result.summary.identity = page.identity; result.summary.host = page.host;
            result.summary.workers = page.workers; result.summary.owners = page.owners; result.summary.jobs = page.jobs;
            result.summary.queued = page.queued; result.summary.granted = page.granted;
            result.summary.running = page.running; result.summary.cancelled = page.cancelled;
            auto count = page.worker_records.size() + page.owner_records.size() + page.job_records.size();
            require(count <= remaining, "broker status exceeded requested page bound");
            result.workers.insert(result.workers.end(), page.worker_records.begin(), page.worker_records.end());
            result.owners.insert(result.owners.end(), page.owner_records.begin(), page.owner_records.end());
            result.jobs.insert(result.jobs.end(), page.job_records.begin(), page.job_records.end());
            require(!page.next_cursor || page.next_cursor > cursor, "broker status cursor did not advance");
            cursor = page.next_cursor; remaining -= unsigned(count);
            if (cursor && !remaining) result.truncated = true;
        } while (cursor && remaining);
    }
    return result;
}
void hardware_json(pool::WorkerHardware const& value)
{
    std::cout << "{\"host\":"; string(value.host);
    std::cout << ",\"gpu_identity\":"; string(value.gpu_identity);
    std::cout << ",\"partition\":"; resources(value.partition);
    std::cout << ",\"logical_cpus\":" << value.logical_cpus << ",\"total_host_bytes\":" << value.total_host_bytes
        << ",\"available_host_bytes\":" << value.available_host_bytes
        << ",\"total_gpu_bytes\":" << value.total_gpu_bytes << ",\"standing_host_bytes\":" << value.standing_host_bytes
        << ",\"observed_at_unix_ms\":" << value.observed_at_unix_ms << '}';
}
void broker_json(BrokerSnapshot const& value, std::string const& pool_id)
{
    std::cout << "{\"endpoint\":"; string(pool::endpoint_text(value.endpoint));
    std::cout << ",\"pool_id\":"; string(pool_id);
    std::cout << ",\"identity\":"; string(value.summary.identity);
    std::cout << ",\"host\":"; string(value.summary.host);
    std::cout << ",\"authenticated\":true,\"summary\":{\"workers\":" << value.summary.workers
        << ",\"owners\":" << value.summary.owners << ",\"jobs\":" << value.summary.jobs
        << ",\"queued\":" << value.summary.queued << ",\"granted\":" << value.summary.granted
        << ",\"running\":" << value.summary.running << ",\"cancelled\":" << value.summary.cancelled << "},\"workers\":[";
    bool comma = false;
    for (auto const& worker : value.workers)
    {
        if (comma) std::cout << ','; comma = true;
        std::cout << "{\"identity\":"; string(worker.identity);
        std::cout << ",\"instance\":"; string(worker.instance);
        std::cout << ",\"generation_compatibility\":"; string(worker.compatibility);
        std::cout << ",\"codec_compatibility\":"; string(worker.codec_compatibility);
        std::cout << ",\"producer_build\":"; string(worker.producer_build);
        std::cout << ",\"endpoint\":"; string(pool::endpoint_text(worker.endpoint));
        std::cout << ",\"admission\":"; string(pool::admission_name(worker.admission));
        if (!worker.gpu_recovery.empty()) { std::cout << ",\"gpu_recovery\":"; string(worker.gpu_recovery); }
        std::cout << ",\"capacity\":"; resources(worker.capacity);
        std::cout << ",\"reserved\":"; resources(worker.reserved);
        std::cout << ",\"seen_ms\":" << worker.seen_ms << ",\"hardware\":"; hardware_json(worker.hardware); std::cout << '}';
    }
    std::cout << "],\"owners\":["; comma = false;
    for (auto const& owner : value.owners)
    {
        if (comma) std::cout << ','; comma = true;
        std::cout << "{\"identity\":"; string(owner.identity);
        std::cout << ",\"owner_id\":"; string(owner.owner_id);
        std::cout << ",\"queued\":" << owner.queued << ",\"granted\":" << owner.granted
            << ",\"running\":" << owner.running << ",\"cancelled\":" << owner.cancelled << '}';
    }
    std::cout << "],\"jobs\":["; comma = false;
    for (auto const& job : value.jobs)
    {
        if (comma) std::cout << ','; comma = true;
        std::cout << "{\"id\":" << job.id << ",\"owner_id\":"; string(job.owner_id);
        std::cout << ",\"worker_identity\":"; string(job.worker_identity);
        std::cout << ",\"kind\":"; string(kind(job.kind));
        std::cout << ",\"state\":"; string(pool::job_state_name(job.state));
        std::cout << ",\"waiting\":"; string(pool::wait_reason_name(job.waiting));
        std::cout << ",\"resources\":"; resources(job.resources);
        std::cout << ",\"k\":" << unsigned(job.k) << ",\"attempt\":" << job.attempt
            << ",\"work_units\":" << job.work_units << ",\"age_ms\":" << job.age_ms << '}';
    }
    std::cout << "],\"truncated\":" << (value.truncated ? "true" : "false") << '}';
}
void worker_json(pool::Endpoint const& endpoint, group_grow::WorkerStatus const& value, std::string const& pool_id)
{
    std::cout << "{\"endpoint\":"; string(pool::endpoint_text(endpoint));
    std::cout << ",\"pool_id\":"; string(pool_id);
    std::cout << ",\"authenticated\":true,\"identity\":"; string(value.identity);
    std::cout << ",\"node_id\":"; string(value.node_id);
    std::cout << ",\"instance\":"; string(value.instance);
    std::cout << ",\"generation_compatibility\":"; string(value.compatibility);
    std::cout << ",\"codec_compatibility\":"; string(value.codec_compatibility);
    std::cout << ",\"producer_build\":"; string(value.producer_build);
    std::cout << ",\"durable_control\":" << (value.durable_control ? "true" : "false");
    std::cout << ",\"admission\":"; string(pool::admission_name(value.admission));
    if (value.admission != pool::WorkerAdmission::Accepting)
    { std::cout << ",\"hold_reason\":"; string(group_grow::worker_hold_name(value.hold)); }
    if (!value.gpu_recovery.empty()) { std::cout << ",\"gpu_recovery\":"; string(value.gpu_recovery); }
    if (value.registration_conflict) std::cout << ",\"registration_conflict\":true";
    std::cout << ",\"capacity\":"; resources(value.capacity);
    std::cout << ",\"active\":"; resources(value.active);
    std::cout << ",\"hardware\":"; hardware_json(value.hardware);
    std::cout << ",\"accepted_tasks\":" << value.accepted_tasks << ",\"waiting_cpu\":" << value.waiting_cpu
        << ",\"baseline_host_bytes\":" << value.baseline_host_bytes
        << ",\"broker_limit\":" << value.broker_limit << ",\"known_brokers\":" << value.known_brokers
        << ",\"healthy_brokers\":" << value.healthy_brokers << ",\"deferred_brokers\":" << value.deferred_brokers
        << ",\"broker_transport_bytes\":" << value.broker_transport_bytes
        << ",\"broker_saturated\":" << (value.broker_saturated ? "true" : "false") << '}';
}
void broker_text(BrokerSnapshot const& value, bool verbose)
{
    std::cout << "Broker " << pool::endpoint_text(value.endpoint) << ": " << value.summary.workers << " workers, "
        << value.summary.owners << " plotting job owners; " << value.summary.queued << " queued, " << value.summary.granted
        << " assigned, " << value.summary.running << " running\n";
    if (value.truncated) std::cerr << "Listing truncated; increase --limit to inspect more rows.\n";
    for (auto const& worker : value.workers) if (!worker.gpu_recovery.empty())
        std::cout << "  " << pool::endpoint_text(worker.endpoint) << " GPU recovering: " << worker.gpu_recovery << '\n';
    if (!verbose) return;
    for (auto const& worker : value.workers)
        std::cout << "  Worker " << worker.identity.substr(0, 12) << ' ' << pool::endpoint_text(worker.endpoint) << ' '
            << pool::admission_name(worker.admission) << ": reserved " << worker.reserved.slots << '/' << worker.capacity.slots
            << " slots, " << worker.reserved.cpu_threads << '/' << worker.capacity.cpu_threads << " CPUs, "
            << worker.reserved.host_bytes << '/' << worker.capacity.host_bytes << " host bytes, "
            << worker.reserved.gpu_bytes << '/' << worker.capacity.gpu_bytes << " GPU bytes\n"
            << "    Generation: " << worker.compatibility << "; codec: " << worker.codec_compatibility
            << "; producer: " << worker.producer_build << '\n';
    for (auto const& owner : value.owners)
        std::cout << "  Plotting job owner " << owner.owner_id << ": " << owner.queued << " queued, " << owner.granted
            << " assigned, " << owner.running << " running\n";
    for (auto const& job : value.jobs)
        std::cout << "  Task " << job.id << " owner=" << job.owner_id << ' ' << kind(job.kind) << " k=" << unsigned(job.k)
            << ' ' << pool::job_state_name(job.state) << " waiting=" << pool::wait_reason_name(job.waiting) << '\n';
}
void worker_text(pool::Endpoint const& endpoint, group_grow::WorkerStatus const& value, bool verbose)
{
    std::cout << "Worker " << pool::endpoint_text(endpoint) << ' ' << pool::admission_name(value.admission)
        << ": " << value.accepted_tasks << " accepted tasks, " << value.waiting_cpu << " waiting for CPU; active "
        << value.active.slots << '/' << value.capacity.slots << " slots, " << value.active.cpu_threads << '/' << value.capacity.cpu_threads
        << " CPUs";
    if (verbose)
        std::cout << ", " << value.active.host_bytes << '/' << value.capacity.host_bytes << " host bytes, "
            << value.active.gpu_bytes << '/' << value.capacity.gpu_bytes << " GPU bytes\n"
            << "  Brokers: " << value.healthy_brokers << " healthy, " << value.known_brokers << '/' << value.broker_limit
            << " registered, " << value.deferred_brokers << " deferred; " << value.broker_transport_bytes << " reserved transport bytes";
    std::cout << '\n';
    if (value.admission != pool::WorkerAdmission::Accepting)
        std::cout << "  New work held: " << group_grow::worker_hold_name(value.hold) << '\n';
    if (!value.gpu_recovery.empty()) std::cout << "  GPU recovering: " << value.gpu_recovery << '\n';
    if (value.registration_conflict) std::cout << "  " << pos2gpu::compute_registration_conflict_help << '\n';
    std::cout << "  Worker control setting " << (value.durable_control ? "survives service restarts." : "lasts only for this process (explicit TLS credentials without enrollment).") << '\n';
    if (verbose) std::cout << "  Generation: " << value.compatibility << "; codec: " << value.codec_compatibility
        << "; producer: " << value.producer_build << '\n';
    if (value.broker_saturated) std::cout << "  Broker limit reached; raise compute join --max-brokers to register with more brokers.\n";
}
} // namespace

int pos2gpu::run_compute_discover(int argc, char** argv) try
{
    pool::DiscoveryOptions options;
    auto directory = pool::pool_directory();
    ComputeOutputOptions output;
    unsigned timeout = 2000;
    bool json = false, tui = false, interfaces_set = false;
    group_grow::DashboardAppearanceOptions appearance;
    for (int i = 1; i < argc; ++i)
    {
        std::string option = argv[i];
        if (option == "--help" || option == "-h" || option == "--help-all")
        {
            std::cout << "Usage: xchplot2 compute discover [OPTIONS]\n"
                "List saved enrollments and broker announcements on the LAN.\n"
                "  --interface NAME   browse this interface; repeat to select several\n"
                "  --directory DIR    use this enrollment's interface defaults\n"
                "  --timeout-ms N     discovery window, 100..60000 ms; default 2000\n"
                "  --tui              browse pools and print the selected full pool ID\n" << group_grow::dashboard_appearance_help <<
                "  --json             machine-readable pool list\n" << compute_output_help;
            return 0;
        }
        if (option == "--json" || option == "--no-json") { json = option == "--json"; continue; }
        if (option == "--tui" || option == "--no-tui") { tui = option == "--tui"; continue; }
        if (output.parse(option)) continue;
        require(i + 1 < argc, "missing value for " + option); std::string value = argv[++i];
        if (group_grow::DashboardAppearanceOptions::accepts(option)) appearance.set(option, value);
        else if (option == "--interface")
        {
            interfaces_set = true;
            if (value == "auto") options.interfaces.clear(); else options.interfaces.push_back(value);
        }
        else if (option == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str()));
        else if (option == "--timeout-ms") timeout = number(value, option);
        else throw std::invalid_argument("unknown compute discover option: " + option);
    }
    output.validate();
    auto saved = saved_compute_pools(directory);
    pool::ComputeDefaults defaults = saved.empty() ? pool::ComputeDefaults{} : saved.front().defaults;
    if (!interfaces_set) options.interfaces = defaults.interfaces;
    require(timeout >= 100 && timeout <= 60000, "--timeout-ms requires 100..60000");
    require(!tui || !json, "--tui selects one pool ID; use --json to list pools for a script");
    pool::ComputeDiscovery browser(std::move(options));
    if (tui)
    {
        auto choice = pick_compute_pool(&browser, saved, defaults.join_policy, {}, true, false, appearance);
        std::cout << choice.id << '\n'; return 0;
    }
    auto status = browser.status();
    if (status == "LAN discovery active") std::this_thread::sleep_for(std::chrono::milliseconds(timeout));
    auto pools = browser.pools();
    auto rows = pool::pool_choices(pools, saved, defaults.join_policy);
    if (json) { std::cout << "{\"discovery\":"; string(status); std::cout << ",\"pools\":["; }
    else if (!output.quiet && (output.details() || rows.empty())) std::cout << status << '\n';
    bool comma = false;
    for (auto const& row : rows)
    {
        auto const& id = row.id;
        if (json)
        {
            if (comma) std::cout << ',';
            comma = true; std::cout << "{\"pool_id\":"; string(id);
            if (!row.endpoint.empty()) { std::cout << ",\"endpoint\":"; string(row.endpoint); }
            std::cout << ",\"enrolled\":" << (row.enrolled ? "true" : "false") << ",\"selectable\":" << (row.selectable() ? "true" : "false")
                      << ",\"worker_default\":" << (row.worker_default ? "true" : "false");
            plotting_source_json(row.plotting_source, row.fill_only);
            std::cout << ",\"advertised\":" << (pools.contains(id) ? "true" : "false") << ",\"brokers\":[";
        }
        else if (!output.quiet)
        {
            std::cout << "Pool " << (output.details() ? id : id.substr(0, 12)) << "  " << row.policy;
            if (!pools.contains(id)) std::cout << "  no advertisement" << (row.endpoint.empty() ? "" : "  " + row.endpoint);
            std::cout << '\n';
        }
        bool first = true;
        if (auto found = pools.find(id); found != pools.end()) for (auto const& [service, routes] : found->second.brokers)
        {
            auto const& [name, instance] = service;
            auto const& endpoints = routes.endpoints;
            if (json)
            {
                if (!first) std::cout << ',';
                std::cout << "{\"name\":"; string(name); std::cout << ",\"instance\":"; string(instance);
                std::cout << ",\"pairing\":" << (routes.pairing ? "true" : "false");
                if (routes.policy) { std::cout << ",\"broker_policy\":"; string(pool::pairing_policy_name(*routes.policy)); }
                std::cout << ",\"join_policy\":"; string(pool::pairing_policy_name(routes.pairing ?
                    std::max(defaults.join_policy, routes.policy.value_or(pool::PairingPolicy::Code)) : pool::PairingPolicy::Invite));
                std::cout << ",\"endpoints\":[";
            }
            else if (!output.quiet) std::cout << "  " << name;
            for (auto it = endpoints.begin(); it != endpoints.end(); ++it)
            {
                if (json) { if (it != endpoints.begin()) std::cout << ','; string(pool::endpoint_text(*it)); }
                else if (!output.quiet) std::cout << "  " << pool::endpoint_text(*it);
            }
            if (json) std::cout << "]}";
            else if (!output.quiet)
            {
                if (routes.policy) std::cout << "  enrollment: " << pool::pairing_policy_name(*routes.policy) << '\n';
                else std::cout << (routes.pairing ? "  pairing available\n" : "  invitation required\n");
            }
            first = false;
        }
        if (json) std::cout << "]}";
    }
    if (json) std::cout << "]}\n";
    else if (!output.quiet && rows.empty())
        std::cout << "No pools advertised. Check the broker's discovery setting and network interface, or use a direct broker address.\n";
    else if (!output.quiet) std::cout << "Lend this machine with xchplot2 compute join --pool ID.\n"
        "Use a pool's workers for plotting with xchplot2 compute plotting add-pool ID.\n";
    return 0;
}
catch (std::exception const& error) { std::cerr << "compute discover: " << error.what() << '\n'; return 1; }

int pos2gpu::run_compute_status(int argc, char** argv) try
{
    std::string const command = argv[0]; bool const control = command != "status";
    require(command == "status" || command == "pause" || command == "drain" || command == "resume", "unknown compute control");
    auto directory = pool::pool_directory(); bool json = false;
    std::string selector;
    ComputeOutputOptions output;
    unsigned timeout = 5000, limit = 128;
    std::vector<pool::Endpoint> brokers, workers;
    for (int i = 1; i < argc; ++i)
    {
        std::string const option = argv[i];
        if (option == "--help" || option == "-h" || option == "--help-all")
        {
            std::cout << "Usage: xchplot2 compute " << command << " [OPTIONS]\n";
            if (command == "pause") std::cout << "Stop this machine's running worker from accepting new tasks. Accepted tasks finish normally.\n";
            else if (command == "drain") std::cout << "Stop this machine's running worker from accepting new tasks. Its status becomes drained when accepted tasks finish.\n";
            else if (command == "resume") std::cout << "Allow this machine's running worker to accept new tasks after a pause or drain.\n";
            else std::cout << "Show saved setup and authenticated live worker, plotting job owner and task status.\n";
            std::cout << "  --directory DIR     saved pool membership\n"
                   "  --pool ID           use a specific saved pool by ID or unique prefix\n"
                   "  --broker HOST:PORT  query a broker; repeat for additional brokers\n"
                   "  --worker HOST:PORT  query or control a worker directly\n"
                   "  --timeout-ms N      network query time in milliseconds, 100..60000; default 5000\n"
                   "  --limit N           rows per broker section, default 128 (maximum 4096)\n"
                   "  --json              machine-readable status\n"
                << compute_output_help
                << "Without addresses, use saved broker settings and LAN discovery. Control commands require the worker's own enrollment.\n";
            if (control) std::cout << "Enrolled workers keep their control setting across service restarts.\n";
            if (command == "pause" || command == "drain") std::cout << "Use compute resume to accept new tasks again.\n";
            return 0;
        }
        if (option == "--json") { json = true; continue; }
        if (option == "--no-json") { json = false; continue; }
        if (output.parse(option)) continue;
        require(i + 1 < argc, "missing value for " + option); std::string value = argv[++i];
        if (option == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str()));
        else if (option == "--pool")
        { validate_compute_pool_selector(value); selector = value; }
        else if (option == "--broker") brokers.push_back(pool::parse_endpoint(value));
        else if (option == "--worker") workers.push_back(pool::parse_endpoint(value));
        else if (option == "--timeout-ms") timeout = number(value, option);
        else if (option == "--limit") limit = number(value, option);
        else throw std::invalid_argument("unknown compute status option: " + option);
    }
    output.validate();
    require(timeout >= 100 && timeout <= 60000, "--timeout-ms must be between 100 and 60000 milliseconds");
    require(limit <= 4096, "--limit must be between 1 and 4096");
    require(brokers.size() <= 128 && workers.size() <= 128, "too many explicit status endpoints");
    auto identity = pool::load_pool(directory);
    if (!identity)
    {
        require(!control && brokers.empty() && workers.empty() && selector.empty(), "shared compute is not configured; use compute create, compute join or compute plotting add-pool");
        std::cout << (json ? "{\"configured\":false}\n" : "Shared compute is not configured. A fill can host a pool automatically. "
            "Use compute join to lend this machine or compute plotting add-pool to use an existing pool.\n"); return 0;
    }
    bool const explicit_workers = !workers.empty();
    bool const explicit_endpoints = explicit_workers || !brokers.empty();
    auto const local = identity->defaults;
    auto const worker_pool_id = identity->worker_pool_id();
    if (!selector.empty() || control || explicit_workers) identity = selected_worker_pool(*identity, selector);
    auto const& limits = control || explicit_workers ? local : identity->defaults;
    bool const query_primary = control || !selector.empty() || identity->defaults.plotting_source || identity->pool_id == worker_pool_id;
    if (!explicit_endpoints && query_primary && !identity->defaults.broker.empty()) brokers.push_back(pool::parse_endpoint(identity->defaults.broker));
    auto const deadline = Clock::now() + std::chrono::milliseconds(timeout);
    auto const discovery_until = Clock::now() + std::chrono::milliseconds(std::min(2000u, timeout / 2));
    std::optional<AdditionalPlottingPools> additional;
    if (!control && !explicit_endpoints && selector.empty()) additional.emplace(directory, AdditionalPlottingPools::Use::ComputeStatus);
    std::string discovery_status = explicit_endpoints ? "explicit endpoints selected" : "discovery disabled";
    if (!explicit_endpoints && query_primary && limits.discovery)
    {
        pool::DiscoveryOptions options; options.pool_id = identity->pool_id; options.node_id = identity->node_id;
        options.name = identity->name; options.server_name = identity->server_name; options.interfaces = limits.interfaces;
        pool::ComputeDiscovery discovery(std::move(options));
        // Match live job inspection: leave time for the initial one-second
        // query retry when another browser consumed the throttled first reply.
        std::this_thread::sleep_until(discovery_until);
        for (auto const& service : discovery.services())
        {
            auto& destination = service.role == "broker" ? brokers : workers;
            if (destination.size() < 128 && (!control || !explicit_workers || service.role == "broker")) destination.push_back(service.endpoint);
        }
        discovery_status = discovery.status();
    }
    else if (additional && additional->browsing()) std::this_thread::sleep_until(discovery_until);
    auto unique = [&](std::vector<pool::Endpoint>& values)
    {
        std::set<std::string> seen;
        std::erase_if(values, [&](auto& endpoint)
        { endpoint.server_name = identity->server_name; return !seen.insert(pool::endpoint_text(endpoint)).second; });
    };
    unique(brokers); unique(workers);
    struct Error { std::string endpoint, role, message; };
    std::vector<Error> errors;
    auto tls = identity->tls; tls.max_frame_bytes = 65536; tls.timeout_ms = std::min(timeout, 1000u);
    struct WorkerRoute { pool::Endpoint endpoint; pool::TlsOptions tls; std::string pool_id, identity, instance; };
    std::vector<WorkerRoute> worker_routes;
    std::vector<pool::OwnerBrokerRoute> broker_routes;
    for (auto& endpoint : brokers) broker_routes.push_back({std::move(endpoint), tls, {}, identity->pool_id});
    for (auto& endpoint : workers) worker_routes.push_back({std::move(endpoint), tls, identity->pool_id, {}, {}});
    if (additional)
    {
        for (auto route : additional->brokers())
        {
            route.tls.max_frame_bytes = tls.max_frame_bytes; route.tls.timeout_ms = tls.timeout_ms;
            broker_routes.push_back(std::move(route));
        }
        for (auto const& issue : additional->issues()) errors.push_back({issue.pool_id, "enrollment", issue.reason});
    }
    if (!explicit_endpoints && !local.worker_arguments.empty())
    {
        auto add_worker_brokers = [&](pool::PoolIdentity const& member)
        {
            if (member.pool_id != worker_pool_id || member.certificate_expired || member.authority_expired) return;
            auto credentials = member.tls;
            credentials.max_frame_bytes = tls.max_frame_bytes; credentials.timeout_ms = tls.timeout_ms;
            for (size_t i = 0; i + 1 < local.worker_arguments.size(); i += 2)
                if (local.worker_arguments[i] == "--broker")
                {
                    auto endpoint = pool::parse_endpoint(local.worker_arguments[i + 1]); endpoint.server_name = member.server_name;
                    broker_routes.push_back({std::move(endpoint), credentials, {}, member.pool_id});
                }
        };
        add_worker_brokers(*identity);
        if (additional) for (auto const& member : additional->members()) add_worker_brokers(member);
    }
    std::set<std::pair<std::string, std::string>> addresses;
    std::erase_if(broker_routes, [&](auto const& route)
    { return !addresses.emplace(route.pool_id, pool::endpoint_text(route.endpoint)).second; });
    bool const worker_selected = local.worker_lifetime != pool::WorkerLifetime::Stopped;
    bool worker_idle = local.idle_only;
    if (!local.idle_only)
        for (size_t i = 0; i + 1 < local.worker_arguments.size(); i += 2)
            if (local.worker_arguments[i] == "--lend-when") worker_idle = local.worker_arguments[i + 1] == "idle";
    if (json)
    {
        std::cout << "{\"configured\":true,\"node_id\":"; string(identity->node_id);
        std::cout << ",\"name\":"; string(identity->name);
        std::cout << ",\"pool_id\":"; string(identity->pool_id);
        std::cout << ",\"worker_pool_id\":"; string(worker_pool_id);
        std::cout << ",\"worker_lifetime\":"; string(pool::worker_lifetime_name(local.worker_lifetime));
        std::cout << ",\"worker_lend_when\":";
        if (worker_selected) string(worker_idle ? "idle" : "available");
        else std::cout << "null";
        plotting_source_json(identity->defaults.plotting_source, identity->defaults.fill_only);
        std::cout << ",\"policy_generation\":" << identity->policy_generation
            << ",\"certificate_expired\":" << (identity->certificate_expired ? "true" : "false")
            << ",\"authority_expired\":" << (identity->authority_expired ? "true" : "false") << ",\"certificate_expires\":";
        string(identity->certificate_expires); std::cout << ",\"authority_expires\":"; string(identity->authority_expires);
        std::cout << ",\"can_invite\":" << (identity->can_invite ? "true" : "false") << ",\"defaults\":{\"broker\":";
        string(identity->defaults.broker.empty() ? "auto" : identity->defaults.broker);
        std::cout << ",\"lend_when\":"; string(local.idle_only ? "idle" : "available");
        std::cout << ",\"broker_policy\":"; string(pool::pairing_policy_name(identity->defaults.broker_policy));
        std::cout << ",\"join_policy\":"; string(pool::pairing_policy_name(identity->defaults.join_policy));
        std::cout << ",\"backend\":"; string(local.backend);
        std::cout << ",\"cpus\":" << local.cpus << ",\"host_bytes\":" << local.host_bytes
            << ",\"gpu_bytes\":" << local.gpu_bytes << ",\"slots\":" << local.slots << ",\"max_brokers\":" << local.max_brokers
            << ",\"broker_port\":" << identity->defaults.broker_port << ",\"worker_port\":" << limits.worker_port
            << ",\"discovery\":" << (limits.discovery ? "true" : "false") << ",\"interfaces\":[";
        bool comma = false;
        for (auto const& interface : limits.interfaces)
        { if (comma) std::cout << ','; comma = true; string(interface); }
        std::cout << "]},\"additional_pools\":[";
        comma = false;
        if (additional) for (auto const& member : additional->members())
        {
            if (comma) std::cout << ','; comma = true;
            std::cout << "{\"pool_id\":"; string(member.pool_id); std::cout << ",\"broker\":";
            string(member.defaults.broker.empty() ? "auto" : member.defaults.broker);
            std::cout << ",\"worker_default\":" << (member.pool_id == worker_pool_id ? "true" : "false");
            plotting_source_json(member.defaults.plotting_source, member.defaults.fill_only);
            std::cout << '}';
        }
        std::cout << "],\"brokers\":[";
    }
    else if (!output.quiet)
    {
        auto const automatic_broker = !identity->defaults.plotting_source ? "automatic discovery" :
            identity->defaults.fill_only ? "automatic for each ordinary fill" : "automatic for each plotting job";
        std::cout << "Machine: " << identity->name
            << "\nPool: " << (output.details() ? identity->pool_id : identity->pool_id.substr(0, 12))
            << (!identity->defaults.plotting_source ? "  saved enrollment" :
                identity->defaults.fill_only ? "  plotting source (ordinary fills only)" : "  plotting source")
            << "\nBroker: " << (identity->defaults.broker.empty() ? automatic_broker : identity->defaults.broker)
            << "\nWorker pool: " << (worker_pool_id.empty() ? "not selected" : worker_pool_id) << " (" << pool::worker_lifetime_name(local.worker_lifetime) << ")\n";
        if (additional) for (auto const& member : additional->members())
            std::cout << (member.defaults.plotting_source ? "Plotting source " : "Saved enrollment ")
                << (output.details() ? member.pool_id : member.pool_id.substr(0, 12))
                << (member.defaults.plotting_source && member.defaults.fill_only ? " (ordinary fills only)" : "")
                << "  " << (member.defaults.broker.empty() ? "LAN discovery" : member.defaults.broker) << '\n';
        if (output.details())
        {
            std::cout << "Node: " << identity->node_id
                << "\nMembership policy: " << identity->policy_generation
                << "\nEnrollment policies: broker " << pool::pairing_policy_name(identity->defaults.broker_policy)
                << ", joining " << pool::pairing_policy_name(identity->defaults.join_policy)
                << "\nCertificate expires: " << identity->certificate_expires << (identity->certificate_expired ? " (renewal required)" : "")
                << "\nPool authority expires: " << identity->authority_expires << (identity->authority_expired ? " (re-enrollment required)" : "") << '\n';
            auto automatic = [](uint64_t value) { return value ? std::to_string(value) : std::string("automatic"); };
            std::cout << "LAN discovery: " << (limits.discovery ? "on" : "off");
            if (worker_selected) std::cout << "\nSelected worker lending policy: " << (worker_idle ? "idle" : "available");
            std::cout << "\nOffered defaults: " << local.backend << ", lend when " << (local.idle_only ? "idle" : "available")
                << ", CPU threads " << automatic(local.cpus)
                << ", RAM (bytes) " << automatic(local.host_bytes) << ", VRAM (bytes) " << automatic(local.gpu_bytes)
                << ", task slots " << automatic(local.slots) << ", broker limit " << local.max_brokers
                << "\nListener ports: broker " << identity->defaults.broker_port << ", worker "
                << automatic(worker_selected ? local.worker_listener().port : local.worker_port) << "\nInterfaces:";
            if (limits.interfaces.empty()) std::cout << " active LAN interfaces";
            else for (auto const& interface : limits.interfaces) std::cout << ' ' << interface;
            std::cout << '\n';
        }
    }
    if (!json && identity->authority_expired)
        std::cerr << "The pool authority has expired; create a new pool and re-enroll its members.\n";
    else if (!json && identity->certificate_expired)
        std::cerr << "This machine's certificate needs renewal before it can connect.\n";
    bool comma = false; unsigned authenticated = 0, changed = 0;
    std::set<std::pair<std::string, std::string>> live_brokers;
    for (size_t i = 0; i < broker_routes.size(); ++i)
    {
        auto const& route = broker_routes[i];
        auto const& endpoint = route.endpoint;
        if (Clock::now() >= deadline) { errors.push_back({pool::endpoint_text(endpoint), "broker", "status time budget exhausted"}); continue; }
        try
        {
            auto value = snapshot(endpoint, route.tls, limit, pool::route_deadline(deadline, broker_routes.size() - i + worker_routes.size()));
            if (!value.epoch.empty() && !live_brokers.emplace(value.summary.identity, value.epoch).second) continue;
            ++authenticated;
            if (!explicit_workers)
                for (auto const& worker : value.workers) if (worker_routes.size() < 256)
                {
                    auto worker_endpoint = worker.endpoint; worker_endpoint.server_name = endpoint.server_name;
                    worker_routes.push_back({std::move(worker_endpoint), route.tls, route.pool_id, worker.identity, worker.instance});
                }
            if (json) { if (comma) std::cout << ','; comma = true; broker_json(value, route.pool_id); }
            else
            {
                if (additional && !additional->members().empty()) std::cout << "Pool " << route.pool_id.substr(0, 12) << "  ";
                broker_text(value, output.details());
            }
        }
        catch (std::exception const& error) { errors.push_back({pool::endpoint_text(endpoint), "broker", error.what()}); }
    }
    bool found_control_target = false;
    std::set<std::tuple<std::string, std::string, std::string>> seen_workers;
    std::set<std::pair<std::string, std::string>> live_workers; comma = false;
    if (json) std::cout << "],\"workers\":[";
    for (size_t i = 0; i < worker_routes.size(); ++i)
    {
        auto const& route = worker_routes[i];
        auto const& endpoint = route.endpoint;
        if (live_workers.contains({route.identity, route.instance}) ||
            !seen_workers.emplace(route.pool_id, pool::endpoint_text(endpoint), route.identity).second) continue;
        if (Clock::now() >= deadline) { errors.push_back({pool::endpoint_text(endpoint), "worker", "status time budget exhausted"}); continue; }
        try
        {
            auto bounded = route.tls;
            bounded.deadline = pool::route_deadline(deadline, worker_routes.size() - i);
            auto value = group_grow::WorkerService::remote_status(endpoint, bounded, route.identity);
            auto const worker = std::pair{value.identity, value.instance};
            if (live_workers.contains(worker)) continue;
            if (control)
            {
                if (value.node_id != identity->node_id)
                { if (explicit_workers) throw std::invalid_argument("this worker belongs to another machine"); continue; }
                found_control_target = true;
                auto action = command == "pause" ? group_grow::WorkerControl::Pause : command == "drain" ?
                    group_grow::WorkerControl::Drain : group_grow::WorkerControl::Resume;
                // An authenticated worker saves the admission change before replying.
                auto control_tls = bounded; control_tls.timeout_ms = timeout;
                try { value = group_grow::WorkerService::remote_control(endpoint, control_tls, action, value.identity); }
                catch (pool::TransientTransport const& error)
                {
                    errors.push_back({pool::endpoint_text(endpoint), "worker",
                        std::string(error.what()) + ". Check compute status for this worker's current admission before retrying."});
                    continue;
                }
                ++changed;
                if (value.admission != pool::WorkerAdmission::Accepting)
                {
                    if (action != group_grow::WorkerControl::Resume) value.hold = group_grow::WorkerHold::Operator;
                    else try
                    {
                        auto observed = group_grow::WorkerService::remote_status(endpoint, bounded, value.identity);
                        if (observed.instance == value.instance) value = std::move(observed);
                    }
                    catch (std::exception const&) {} // The control was already acknowledged.
                }
            }
            live_workers.insert(worker); ++authenticated;
            if (json) { if (comma) std::cout << ','; comma = true; worker_json(endpoint, value, route.pool_id); }
            else worker_text(endpoint, value, output.details());
        }
        catch (std::exception const& error) { errors.push_back({pool::endpoint_text(endpoint), "worker", error.what()}); }
    }
    if (control && !found_control_target) errors.push_back({"", "worker", "no reachable worker for this machine; supply --worker HOST:PORT when discovery is unavailable"});
    if (json)
    {
        std::cout << "],\"discovery\":"; string(discovery_status);
        std::cout << ",\"changed\":" << changed << ",\"errors\":["; comma = false;
        for (auto const& error : errors)
        {
            if (comma) std::cout << ','; comma = true;
            std::cout << "{\"endpoint\":"; string(error.endpoint);
            std::cout << ",\"role\":"; string(error.role);
            std::cout << ",\"message\":"; string(error.message); std::cout << '}';
        }
        std::cout << "]}\n";
    }
    else
    {
        if (!authenticated && !control) std::cout << "No authenticated live services found. " << discovery_status << '\n';
        for (auto const& error : errors) std::cerr << error.role << ' ' << error.endpoint << ": " << error.message << '\n';
    }
    return control ? (changed ? 0 : 1) : (explicit_endpoints && !authenticated ? 1 : 0);
}
catch (std::exception const& error) { std::cerr << "compute: " << error.what() << '\n'; return 1; }
