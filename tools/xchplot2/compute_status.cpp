#include "group_commands.hpp"
#include "compute_output.hpp"
#include "compute_pairing.hpp"
#include "compute_worker_dashboard.hpp"
#include "compute_broker_dashboard.hpp"
#include "host/Cancel.hpp"
#include "host/ComputeDiscovery.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeSession.hpp"
#include "host/ComputeWorker.hpp"
#include "host/Json.hpp"
#include "host/PlotParameters.hpp"
#include "host/ShellArgument.hpp"
#include <algorithm>
#include <charconv>
#include <future>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <tuple>
#include <thread>

namespace
{
namespace pool = group_grow::pool;
using Clock = std::chrono::steady_clock;
constexpr size_t max_worker_routes = 256;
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
using pos2gpu::BrokerSnapshot;
enum class BrokerQuery { full, dashboard, control };
BrokerSnapshot snapshot(pool::BrokerClient const& broker, pool::Endpoint const& endpoint,
    unsigned limit, Clock::time_point deadline, BrokerQuery query = BrokerQuery::full, std::atomic<bool> const* stop = nullptr)
{
    auto client = broker.with_deadline(deadline);
    std::string broker_identity;
    BrokerSnapshot result; result.endpoint = endpoint; result.epoch = client.epoch(&broker_identity);
    for (auto section : {pool::StatusSection::Workers, pool::StatusSection::Owners, pool::StatusSection::Jobs})
    {
        if (query == BrokerQuery::dashboard && section == pool::StatusSection::Owners) continue;
        uint64_t cursor = 0; unsigned remaining = limit;
        do
        {
            if (stop && stop->load()) throw std::runtime_error("broker observation closed");
            auto page = client.status({section, cursor, std::min(remaining, pool::max_status_page_size), query != BrokerQuery::control});
            require(page.identity == broker_identity, "broker identity changed during status");
            // The first worker page gives the headline and broker-wide totals
            // in one observation. Subsequent pages are live inventory.
            if (section == pool::StatusSection::Workers && !cursor)
            {
                result.summary.identity = page.identity; result.summary.host = page.host;
                result.summary.workers = page.workers; result.summary.owners = page.owners; result.summary.jobs = page.jobs;
                result.summary.queued = page.queued; result.summary.granted = page.granted;
                result.summary.running = page.running; result.summary.cancelled = page.cancelled;
                result.summary.performance = page.performance;
                result.summary.pairing = page.pairing; result.summary.pairing_policy = std::move(page.pairing_policy);
            }
            auto count = page.worker_records.size() + page.owner_records.size() + page.job_records.size();
            require(count <= remaining, "broker status exceeded requested page bound");
            result.workers.insert(result.workers.end(), page.worker_records.begin(), page.worker_records.end());
            result.owners.insert(result.owners.end(), page.owner_records.begin(), page.owner_records.end());
            result.jobs.insert(result.jobs.end(), page.job_records.begin(), page.job_records.end());
            require(!page.next_cursor || page.next_cursor > cursor, "broker status cursor did not advance");
            cursor = page.next_cursor; remaining -= unsigned(count);
            if (cursor && !remaining) result.truncated = true;
        } while (cursor && remaining);
        if (section == pool::StatusSection::Workers)
        {
            std::set<std::string> ids;
            for (auto const& worker : result.workers) ids.insert(worker.identity);
            result.workers_complete = !cursor && ids.size() == result.workers.size() && ids.size() == result.summary.workers;
        }
        if (section == pool::StatusSection::Jobs)
        {
            std::set<uint64_t> ids;
            for (auto const& job : result.jobs) ids.insert(job.id);
            result.jobs_complete = !cursor && ids.size() == result.jobs.size() && ids.size() == result.summary.jobs;
        }
    }
    if ((query == BrokerQuery::dashboard || result.summary.performance) && !result.epoch.empty() && !(stop && stop->load()))
    {
        std::string peer;
        require(client.epoch(&peer) == result.epoch && peer == broker_identity, "broker restarted during status");
    }
    return result;
}
void unique_endpoints(std::vector<pool::Endpoint>& values, std::string const& server_name)
{
    std::set<std::string> seen;
    std::erase_if(values, [&](auto& endpoint) {
        endpoint.server_name = server_name;
        return !seen.insert(pool::endpoint_text(endpoint)).second;
    });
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
void compatibility_json(std::string const& generation, std::string const& codec)
{
    std::cout << ",\"generation_compatibility\":"; string(generation);
    std::cout << ",\"codec_compatibility\":"; string(codec);
    std::cout << ",\"generation_compatible\":" << (pos2gpu::matches_generation(generation) ? "true" : "false")
        << ",\"codec_compatible\":" << (pos2gpu::matches_codec(codec) ? "true" : "false");
}
void broker_json(BrokerSnapshot const& value, std::string const& pool_id)
{
    std::cout << "{\"endpoint\":"; string(pool::endpoint_text(value.endpoint));
    if (!pool_id.empty()) { std::cout << ",\"pool_id\":"; string(pool_id); }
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
        compatibility_json(worker.compatibility, worker.codec_compatibility);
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
        std::cout << ",\"worker_instance\":"; string(job.worker_instance);
        std::cout << ",\"kind\":"; string(kind(job.kind));
        std::cout << ",\"state\":"; string(pool::job_state_name(job.state));
        std::cout << ",\"waiting\":"; string(pool::wait_reason_name(job.waiting));
        std::cout << ",\"resources\":"; resources(job.resources);
        std::cout << ",\"k\":" << unsigned(job.k) << ",\"attempt\":" << job.attempt
            << ",\"work_units\":" << job.work_units << ",\"age_ms\":" << job.age_ms << '}';
    }
    std::cout << "],\"truncated\":" << (value.truncated ? "true" : "false") << ",\"capacity\":";
    if (auto capacity = pos2gpu::broker_capacity(value))
        std::cout << "{\"ready_workers\":" << capacity->ready << ",\"booked_workers\":" << value.summary.workers - capacity->ready - capacity->held
            << ",\"held_workers\":" << capacity->held
            << ",\"offered_slots\":" << capacity->offered_slots << ",\"reserved_slots\":" << capacity->reserved_slots
            << ",\"open_slots\":" << capacity->open_slots << '}';
    else std::cout << "null";
    std::cout << ",\"validated_deliveries\":";
    if (auto const& reports = value.summary.performance)
        std::cout << "{\"since\":\"broker-start\",\"broker_uptime_ms\":" << reports->uptime_ms << ",\"generation_members\":" << reports->members
            << ",\"codec_chunks\":" << reports->chunks << ",\"payload_bytes\":" << reports->output_bytes << '}';
    else std::cout << "null";
    std::cout << '}';
}
void worker_json(pool::Endpoint const& endpoint, group_grow::WorkerStatus const& value, std::string const& pool_id,
                 bool report_progress = true)
{
    std::cout << "{\"endpoint\":"; string(pool::endpoint_text(endpoint));
    if (!pool_id.empty()) { std::cout << ",\"pool_id\":"; string(pool_id); }
    std::cout << ",\"authenticated\":true,\"identity\":"; string(value.identity);
    std::cout << ",\"node_id\":"; string(value.node_id);
    std::cout << ",\"instance\":"; string(value.instance);
    compatibility_json(value.compatibility, value.codec_compatibility);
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
    if (report_progress)
    {
        std::cout << ",\"progress\":";
        if (auto const& p = value.progress)
            std::cout << "{\"since\":\"worker-start\",\"accepted_members\":" << p->accepted_members
                << ",\"accepted_chunks\":" << p->accepted_chunks << ",\"active_members\":" << p->active_members()
                << ",\"active_chunks\":" << p->active_chunks() << ",\"sent_cpu_members\":" << p->sent_cpu_members
                << ",\"sent_gpu_members\":" << p->sent_gpu_members << ",\"sent_chunks\":" << p->sent_chunks
                << ",\"payload_bytes\":" << p->sent_bytes << ",\"incomplete_members\":" << p->incomplete_members
                << ",\"incomplete_chunks\":" << p->incomplete_chunks << ",\"failed_tasks\":" << p->failed_tasks << '}';
        else std::cout << "null";
    }
    std::cout << ",\"accepted_tasks\":" << value.accepted_tasks << ",\"waiting_cpu\":" << value.waiting_cpu
        << ",\"baseline_host_bytes\":" << value.baseline_host_bytes
        << ",\"broker_limit\":" << value.broker_limit << ",\"known_brokers\":" << value.known_brokers
        << ",\"healthy_brokers\":" << value.healthy_brokers << ",\"deferred_brokers\":" << value.deferred_brokers
        << ",\"broker_transport_bytes\":" << value.broker_transport_bytes
        << ",\"broker_saturated\":" << (value.broker_saturated ? "true" : "false") << '}';
}
// The same worker may appear in several pools and in a direct probe.
using CompatibilityNotices = std::set<std::pair<std::string, std::string>>;
void broker_text(BrokerSnapshot const& value, bool verbose, bool measurements, CompatibilityNotices& notices)
{
    std::cout << "Broker " << pool::endpoint_text(value.endpoint) << ": " << value.summary.workers << " workers, "
        << value.summary.owners << " plotting job owners; " << value.summary.queued << " queued, " << value.summary.granted
        << " assigned, " << value.summary.running << " running\n";
    if (measurements)
    {
        if (auto capacity = pos2gpu::broker_capacity(value))
            std::cout << "  Worker capacity: " << capacity->ready << " ready, " << value.summary.workers - capacity->ready - capacity->held
                << " booked, " << capacity->held << " held, "
                << capacity->reserved_slots << '/' << capacity->offered_slots << " slots reserved, " << capacity->open_slots << " open\n";
        else std::cout << "  Worker capacity: no complete broker-wide observation\n";
        if (auto const& reports = value.summary.performance)
            std::cout << "  Validated since broker start: " << reports->members << " generation members, " << reports->chunks
                << " codec chunks, " << reports->output_bytes << " payload bytes\n";
        else std::cout << "  Validated deliveries: unreported by this broker\n";
    }
    if (value.truncated) std::cerr << "Listing truncated; increase --limit to inspect more rows.\n";
    for (auto const& worker : value.workers)
    {
        if (auto const notice = pos2gpu::worker_compatibility_notice(worker);
            !notice.empty() && notices.emplace(worker.identity, worker.instance).second)
            std::cout << "  " << pool::endpoint_text(worker.endpoint) << "  " << notice << '\n';
        if (!worker.gpu_recovery.empty())
            std::cout << "  " << pool::endpoint_text(worker.endpoint) << " GPU recovering: " << worker.gpu_recovery << '\n';
    }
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
    {
        std::cout << "  Task " << job.id << " owner=" << job.owner_id << ' ' << kind(job.kind) << " k=" << unsigned(job.k)
            << ' ' << pool::job_state_name(job.state) << " waiting=" << pool::wait_reason_name(job.waiting) << '\n';
        if (job.waiting != pool::WaitReason::None) std::cout << "    " << pool::wait_reason_detail(job.waiting) << '\n';
    }
}
void worker_text(pool::Endpoint const& endpoint, group_grow::WorkerStatus const& value, bool verbose,
                 bool measurements, CompatibilityNotices const& notices)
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
    if (measurements)
    {
        using pos2gpu::WorkerDashboard;
        if (auto const& p = value.progress)
        {
            std::cout << "  Sent since worker start: " << WorkerDashboard::work(p->sent_cpu_members + p->sent_gpu_members, p->sent_chunks)
                << ", " << p->sent_bytes << " payload bytes\n";
            if (verbose)
                std::cout << "  Accepted: " << WorkerDashboard::work(p->accepted_members, p->accepted_chunks)
                    << ", in flight: " << WorkerDashboard::work(p->active_members(), p->active_chunks())
                    << ", CPU members sent: " << p->sent_cpu_members << ", GPU members sent: " << p->sent_gpu_members << '\n';
            if (p->incomplete_members || p->incomplete_chunks || p->failed_tasks)
                std::cout << "  Incomplete including withdrawals: " << WorkerDashboard::work(p->incomplete_members, p->incomplete_chunks)
                    << ", " << WorkerDashboard::count(p->failed_tasks, "failed task") << '\n';
        }
        else std::cout << "  Results sent: unreported by this worker\n";
    }
    if (!notices.contains({value.identity, value.instance}))
    {
        if (!pos2gpu::matches_generation(value.compatibility))
            std::cout << "  Plot or task formats differ. Use matching builds to generate members with this computer.\n";
        else if (!pos2gpu::matches_codec(value.codec_compatibility))
            std::cout << "  Different codec. Use matching builds to encode chunks for this computer.\n";
    }
    if (value.admission != pool::WorkerAdmission::Accepting)
        std::cout << "  New work held: " << group_grow::worker_hold_name(value.hold) << '\n';
    if (!value.gpu_recovery.empty()) std::cout << "  GPU recovering: " << value.gpu_recovery << '\n';
    if (value.registration_conflict) std::cout << "  " << pos2gpu::compute_registration_conflict_help << '\n';
    std::cout << "  Worker control setting " << (value.durable_control ? "survives service restarts." : "lasts only for this process (explicit TLS credentials without enrollment).") << '\n';
    if (verbose) std::cout << "  Generation: " << value.compatibility << "; codec: " << value.codec_compatibility
        << "; producer: " << value.producer_build << '\n';
    if (value.broker_saturated) std::cout << "  Broker limit reached; raise compute join --max-brokers to register with more brokers.\n";
}
bool observer_open(group_grow::DashboardTerminal& terminal)
{
    terminal.navigate();
    if (pos2gpu::cancel_requested()) terminal.suspend();
    return terminal.active() && !pos2gpu::cancel_requested();
}
void wait_for_discovery(Clock::time_point until, bool verbose)
{
    if (verbose) std::cerr << "Waiting for LAN announcements. Press Ctrl-C to cancel.\n";
    while (Clock::now() < until && !pos2gpu::cancel_requested())
        std::this_thread::sleep_until(std::min(until, Clock::now() + std::chrono::milliseconds(100)));
    require(!pos2gpu::cancel_requested(), "discovery cancelled");
}
int watch_brokers(group_grow::DashboardTerminal& terminal, std::vector<pool::Endpoint> const& routes,
    pool::TlsOptions const& tls, pool::PoolIdentity const* member, unsigned limit, unsigned timeout, bool partial = false)
{
    using Frame = group_grow::DashboardFrame;
    size_t selected = 0;
    std::vector<std::string> peers(routes.size());
    terminal.broker_routes(routes.size());
    for (;;)
    {
        auto const index = selected;
        auto const& endpoint = routes[index];
        auto const address = pool::endpoint_text(endpoint);
        Frame base; base.role = Frame::Role::broker;
        base.title = (routes.size() == 1 ? std::string("Pool broker") :
            "Broker " + std::to_string(index + 1) + "/" + std::to_string(routes.size())) + "   " + address;
        base.summary = address + (member ? "   Pool " + member->pool_id.substr(0, 12) : "   Direct TLS");
        if (routes.size() > 1) base.summary += "   Broker " + std::to_string(index + 1) + " of " + std::to_string(routes.size());
        if (partial) base.add(Frame::overview, "Partial broker list", "Use --broker HOST:PORT to check a specific broker.");
        auto notice = [&](std::string state, std::string message, std::string const& detail) {
            auto frame = base; frame.state = std::move(state);
            for (auto view : {Frame::overview, Frame::workers, Frame::stages}) frame.add(view, message, detail);
            terminal.observe(std::move(frame));
        };
        notice("Connecting", "Authenticating the broker", address);
        auto navigate = [&] {
            if (!observer_open(terminal)) return false;
            auto const direction = terminal.take_broker_change();
            if (direction > 0) selected = (selected + 1) % routes.size();
            if (direction < 0) selected = (selected ? selected : routes.size()) - 1;
            return true;
        };
        pos2gpu::BrokerDashboard display;
        pool::BrokerClient broker(endpoint, tls, 1);
        while (index == selected)
        {
            std::atomic<bool> stop{false};
            auto query = std::async(std::launch::async, [&] {
                return snapshot(broker, endpoint, limit, Clock::now() + std::chrono::milliseconds(timeout), BrokerQuery::dashboard, &stop);
            });
            while (query.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
            {
                if (!navigate()) { stop.store(true); return 0; }
                if (selected != index) { stop.store(true); break; }
            }
            if (selected != index) break;
            try
            {
                auto sample = query.get();
                require(peers[index].empty() || sample.summary.identity == peers[index],
                    "this address now authenticates a different broker; reopen status to follow it");
                peers[index] = sample.summary.identity;
                auto frame = base;
                if (member)
                {
                    auto const& id = member->pool_id;
                    if (member->can_invite) frame.summary = member->name + "   " + frame.summary;
                    frame.job_pools.push_back({id, member->can_invite ? member->name : "Pool " + id.substr(0, 12),
                        address, sample.summary.pairing_policy, false, sample.summary.pairing});
                }
                else frame.add(Frame::overview, "Add a worker", "Ask the pool operator for a private invitation or worker TLS credentials for " + address + ".");
                terminal.observe(display.render(std::move(frame), sample));
            }
            catch (std::exception const& error)
            {
                display.recent.clear();
                broker = pool::BrokerClient(endpoint, tls, 1);
                notice("Broker unavailable", "Retrying " + address, error.what());
            }
            for (int tick = 0; tick < 10 && index == selected; ++tick)
            {
                if (!navigate()) return 0;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }
}
std::optional<group_grow::WorkerStatus> query_worker(pos2gpu::WorkerDashboard* dashboard, pool::Endpoint const& endpoint,
    pool::TlsOptions const& tls, std::string const& peer, bool observe_progress = true)
{
    if (!dashboard) return group_grow::WorkerService::remote_status(endpoint, tls, peer, observe_progress);
    // The terminal stays responsive while TLS is outstanding. Closing waits
    // at most the normal per-route socket budget for the read-only request.
    auto bounded = tls;
    bounded.deadline = std::min(tls.deadline, Clock::now() + std::chrono::milliseconds(tls.timeout_ms));
    auto query = std::async(std::launch::async, [&] { return group_grow::WorkerService::remote_status(endpoint, bounded, peer, true); });
    while (query.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready)
        if (!observer_open(dashboard->terminal)) return {};
    return query.get();
}
int watch_worker(pos2gpu::WorkerDashboard& dashboard, pool::PoolIdentity const* member, pool::Endpoint endpoint,
    pool::TlsOptions tls, unsigned timeout, group_grow::WorkerStatus value, bool follow_local = false)
{
    auto const peer = value.identity, node = value.node_id;
    auto previous = value.progress; // The counters include work delivered before this observer started.
    bool registered = false, unavailable = false;
    dashboard.route = pool::endpoint_text(endpoint);
    for (;;)
    {
        if (!unavailable)
        {
            registered |= value.healthy_brokers || (value.progress && (value.progress->accepted_members || value.progress->accepted_chunks));
            dashboard.draw(member, value, registered && !value.healthy_brokers, previous);
            previous = value.progress;
        }
        for (int tick = 0; tick < 10; ++tick)
        {
            if (!observer_open(dashboard.terminal)) return 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        tls.deadline = Clock::now() + std::chrono::milliseconds(timeout);
        try
        {
            auto route = endpoint;
            std::optional<group_grow::WorkerStatus> observed;
            if (unavailable && follow_local) try
            {
                if (auto record = pool::LocalWorkerListener::read(*member))
                {
                    auto candidate = record->first; candidate.server_name = member->server_name;
                    if (candidate != endpoint)
                    {
                        auto bounded = tls; bounded.deadline = pool::route_deadline(tls.deadline, 2);
                        auto current = query_worker(&dashboard, candidate, bounded, peer);
                        if (!current) return 0;
                        if (current->instance == record->second && current->node_id == node)
                        { route = std::move(candidate); observed = std::move(current); }
                    }
                }
            }
            catch (std::exception const&) {} // The last authenticated address is still a candidate.
            if (!observed) observed = query_worker(&dashboard, endpoint, tls, peer);
            if (!observed) return 0;
            require(observed->node_id == node, "the worker at this address changed identity");
            if (observed->instance != value.instance)
            {
                previous.reset(); registered = false;
                dashboard.registration.clear(); dashboard.gpu_recovery.clear();
                dashboard.event("Worker restarted", "Delivery totals are for the new worker process");
            }
            else if (unavailable) dashboard.event("Worker reachable again", "Authenticated the same running worker");
            value = std::move(*observed);
            endpoint = std::move(route); dashboard.route = pool::endpoint_text(endpoint);
            unavailable = false;
        }
        catch (std::exception const& error)
        {
            if (!unavailable) dashboard.event("Worker unavailable", "Live observations interrupted");
            unavailable = true;
            dashboard.unavailable("Worker unavailable", "Retrying " + dashboard.route, error.what());
        }
    }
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
            std::cout << "Usage: " << shell_program() << " compute discover [OPTIONS]\n"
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
    std::string selection;
    if (!json && !tui && !output.quiet)
    {
        if (!directory.empty() && directory != pool::pool_directory())
            selection += " --directory " + shell_path(group_grow::file_io::absolute_path(directory));
        if (interfaces_set)
        {
            if (options.interfaces.empty()) selection += " --interface auto";
            for (auto const& name : options.interfaces) selection += " --interface " + shell_argument(name);
        }
    }
    pool::ComputeDiscovery browser(std::move(options));
    if (tui)
    {
        auto choice = pick_compute_pool(&browser, saved, defaults.join_policy, {}, pool::PoolPicker::List, appearance);
        std::cout << choice.id << '\n'; return 0;
    }
    auto status = browser.status();
    if (status == "LAN discovery active") wait_for_discovery(Clock::now() + std::chrono::milliseconds(timeout), output.details());
    auto pools = browser.pools();
    auto rows = pool::pool_choices(pools, saved, defaults.join_policy);
    bool const partial = browser.omitted_routes().brokers;
    if (json)
    {
        std::cout << "{\"discovery\":"; string(status);
        std::cout << ",\"broker_routes_partial\":" << (partial ? "true" : "false") << ",\"pools\":[";
    }
    else if (!output.quiet)
    {
        if (output.details() || rows.empty()) std::cout << status << '\n';
        if (partial) std::cerr << "Partial pool list. Use --interface NAME to narrow discovery or join with --broker HOST:PORT.\n";
    }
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
            std::cout << "Pool " << (output.details() ? id : id.substr(0, 12)) << "  " << row.description();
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
    else if (!output.quiet)
    {
        auto const program = shell_program();
        // Workers browse with the machine's settings. A plotting subscription
        // uses its own settings, and the pool creator can host a per-job broker.
        std::set<std::string> routed, direct_plotting;
        for (auto const& member : saved)
        {
            if (!member.defaults.broker.empty()) routed.insert(member.pool_id);
            else if (!member.defaults.discovery && (!member.can_invite || pools.contains(member.pool_id)))
                direct_plotting.insert(member.pool_id);
        }
        auto examples = [&](bool invitation, bool worker_route, bool plotting_route)
        {
            auto matches = [&](auto const& row) {
                bool const worker = !defaults.discovery && !routed.contains(row.id);
                bool const plotting = row.enrolled ? direct_plotting.contains(row.id) : worker;
                return row.selectable() != invitation && worker == worker_route && plotting == plotting_route;
            };
            auto const first = std::find_if(rows.begin(), rows.end(), matches);
            if (first == rows.end()) return;
            bool const several = std::any_of(std::next(first), rows.end(), matches);
            if (invitation) std::cout << "For an invitation-only pool, ask the operator for an invitation. Replace FILE with its path.\n";
            else if (several) std::cout << "Replace ID with the ID of a pool you can join or have already joined.\n";
            std::string route;
            if (worker_route || plotting_route)
            {
                std::cout << "With automatic discovery off, use a direct broker address.\n";
                if (several || first->endpoint.empty())
                {
                    std::cout << "Replace HOST:PORT with the chosen pool's reachable broker address and TCP port.\n";
                    route = " --broker HOST:PORT";
                }
                else route = " --broker " + shell_argument(first->endpoint);
            }
            auto const id = several ? "ID" : first->id;
            std::cout << "Lend this machine with\n  " << program << " compute join " << (invitation ? "FILE" : "--pool " + id)
                << (worker_route ? route : "") << selection << "\nUse the pool's workers for plotting with\n  "
                << program << " compute plotting add-pool " << (invitation ? "--invitation FILE" : id)
                << (plotting_route ? route : "") << selection << '\n';
        };
        for (bool worker : {false, true})
            for (bool plotting : {false, true}) examples(false, worker, plotting);
        examples(true, !defaults.discovery, !defaults.discovery);
    }
    return 0;
}
catch (std::exception const& error) { std::cerr << "compute discover: " << error.what() << '\n'; return 1; }

int pos2gpu::run_compute_status(int argc, char** argv) try
{
    std::string const command = argv[0]; bool const control = command != "status";
    require(command == "status" || command == "pause" || command == "drain" || command == "resume", "unknown compute control");
    auto directory = pool::pool_directory(); bool json = false, tui = false;
    group_grow::DashboardAppearanceOptions appearance;
    pool::TlsOptions direct_tls;
    std::string selector;
    ComputeOutputOptions output;
    unsigned timeout = 5000, limit = 128;
    std::vector<pool::Endpoint> brokers, workers;
    bool auto_broker = false;
    for (int i = 1; i < argc; ++i)
    {
        std::string const option = argv[i];
        if (option == "--help" || option == "-h" || option == "--help-all")
        {
            std::cout << "Usage: " << shell_program() << " compute " << command << " [OPTIONS]\n";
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
                << "Without addresses, check the saved local worker, broker settings and LAN discovery. Control commands require the worker's own enrollment.\n";
            if (control) std::cout << "Enrolled workers keep their control setting across service restarts.\n";
            else std::cout << "Status checks up to " << max_worker_routes << " worker routes and shows results sent since each worker started.\n"
                "  --tui               watch this machine's worker, one --worker, or the selected --broker\n"
                "  --broker auto       find brokers for the selected saved pool, including its LAN announcements\n"
                "                      [ and ] switch between brokers; q or Ctrl-C closes the observer\n"
                "                      JSON, quiet and noninteractive output report status once\n"
                "  --ca FILE --cert FILE --key FILE  query explicit brokers or one worker using direct TLS credentials\n"
                << group_grow::dashboard_appearance_help;
            if (command == "pause" || command == "drain") std::cout << "Use compute resume to accept new tasks again.\n";
            return 0;
        }
        if (option == "--json") { json = true; continue; }
        if (option == "--no-json") { json = false; continue; }
        if (!control && (option == "--tui" || option == "--no-tui")) { tui = option == "--tui"; continue; }
        if (output.parse(option)) continue;
        require(i + 1 < argc, "missing value for " + option); std::string value = argv[++i];
        if (!control && (option == "--ca" || option == "--cert" || option == "--key")) require(!value.empty(), option + " requires a file path");
        if (!control && group_grow::DashboardAppearanceOptions::accepts(option)) appearance.set(option, value);
        else if (!control && option == "--ca") direct_tls.ca_file = value;
        else if (!control && option == "--cert") direct_tls.cert_file = value;
        else if (!control && option == "--key") direct_tls.key_file = value;
        else if (option == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str()));
        else if (option == "--pool")
        { validate_compute_pool_selector(value); selector = value; }
        else if (option == "--broker")
        {
            require(!auto_broker && (value != "auto" || brokers.empty()), "--broker auto cannot be combined with direct routes");
            if (!control && value == "auto") auto_broker = true;
            else brokers.push_back(pool::parse_endpoint(value));
        }
        else if (option == "--worker") workers.push_back(pool::parse_endpoint(value));
        else if (option == "--timeout-ms") timeout = number(value, option);
        else if (option == "--limit") limit = number(value, option);
        else throw std::invalid_argument("unknown compute status option: " + option);
    }
    output.validate();
    require(timeout >= 100 && timeout <= 60000, "--timeout-ms must be between 100 and 60000 milliseconds");
    require(limit <= 4096, "--limit must be between 1 and 4096");
    require(brokers.size() <= 128 && workers.size() <= 128, "too many explicit status endpoints");
    require(!auto_broker || workers.empty(), "--broker auto cannot be combined with --worker");
    require(!auto_broker || (direct_tls.ca_file.empty() && direct_tls.cert_file.empty() && direct_tls.key_file.empty()),
        "--broker auto needs a saved enrollment; use explicit endpoints with direct TLS credentials");
    std::optional<WorkerDashboard> dashboard;
    if (tui && !json && !output.quiet)
    {
        dashboard.emplace(appearance, true);
        if (!dashboard->terminal.interactive()) dashboard.reset();
    }
    require(!dashboard || workers.size() <= 1, "choose one --worker HOST:PORT for the dashboard");
    bool const observe_progress = !control && (json || !output.quiet);
    CompatibilityNotices notices;
    if (!direct_tls.ca_file.empty() || !direct_tls.cert_file.empty() || !direct_tls.key_file.empty())
    {
        require(!direct_tls.ca_file.empty() && !direct_tls.cert_file.empty() && !direct_tls.key_file.empty() && selector.empty() &&
            ((workers.size() == 1 && brokers.empty()) || (workers.empty() && !brokers.empty())),
            "direct status requires one --worker or explicit --broker endpoints and their --ca, --cert and --key files");
        direct_tls.max_frame_bytes = 65536; direct_tls.timeout_ms = std::min(timeout, 1000u);
        if (!brokers.empty())
        {
            unique_endpoints(brokers, {});
            if (dashboard) return watch_brokers(dashboard->terminal, brokers, direct_tls, nullptr, limit, timeout);
            auto const deadline = Clock::now() + std::chrono::milliseconds(timeout);
            std::set<std::pair<std::string, std::string>> seen;
            std::vector<std::pair<std::string, std::string>> issues;
            bool found = false;
            if (json)
            {
                std::cout << "{\"credentials\":\"direct-tls\",\"plot_format\":"; string(pos2gpu::plot_format::current);
                std::cout << ",\"brokers\":[";
            }
            for (size_t i = 0; i < brokers.size(); ++i) try
            {
                auto const& endpoint = brokers[i];
                auto value = snapshot(pool::BrokerClient(endpoint, direct_tls, 1), endpoint, limit, pool::route_deadline(deadline, brokers.size() - i));
                if (!value.epoch.empty() && !seen.emplace(value.summary.identity, value.epoch).second) continue;
                if (json) { if (found) std::cout << ','; broker_json(value, {}); }
                else broker_text(value, output.details(), !output.quiet, notices);
                found = true;
            }
            catch (std::exception const& e) { issues.emplace_back(pool::endpoint_text(brokers[i]), e.what()); }
            if (json) std::cout << "],\"errors\":[";
            for (size_t i = 0; i < issues.size(); ++i)
            {
                auto const& [address, message] = issues[i];
                if (!json) { std::cerr << "broker " << address << ": " << message << '\n'; continue; }
                if (i) std::cout << ',';
                std::cout << "{\"role\":\"broker\",\"endpoint\":"; string(address);
                std::cout << ",\"message\":"; string(message); std::cout << '}';
            }
            if (json) std::cout << "]}\n";
            return found ? 0 : 1;
        }
        auto& endpoint = workers.front();
        direct_tls.deadline = Clock::now() + std::chrono::milliseconds(timeout);
        auto const address = pool::endpoint_text(endpoint);
        if (dashboard) { dashboard->route = address; dashboard->unavailable("Connecting", "Authenticating worker", address); }
        std::optional<group_grow::WorkerStatus> value; std::string issue;
        try
        {
            endpoint.server_name = pool::certificate_server_name(direct_tls.cert_file, endpoint.host);
            value = query_worker(dashboard ? &*dashboard : nullptr, endpoint, direct_tls,
                pool::certificate_identity(direct_tls.cert_file), observe_progress);
        }
        catch (std::exception const& error) { issue = error.what(); }
        if (dashboard && issue.empty()) return value ? watch_worker(*dashboard, nullptr, endpoint, direct_tls, timeout, std::move(*value)) : 0;
        if (dashboard) dashboard.reset();
        if (json)
        {
            std::cout << "{\"credentials\":\"direct-tls\",\"plot_format\":"; string(pos2gpu::plot_format::current);
            std::cout << ",\"workers\":[";
            if (value) worker_json(endpoint, *value, {});
            std::cout << "],\"errors\":[";
            if (!issue.empty())
            { std::cout << "{\"role\":\"worker\",\"endpoint\":"; string(address); std::cout << ",\"message\":"; string(issue); std::cout << '}'; }
            std::cout << "]}\n";
        }
        else if (value) worker_text(endpoint, *value, output.details(), observe_progress, notices);
        else std::cerr << "worker " << address << ": " << issue << '\n';
        return value ? 0 : 1;
    }
    auto identity = pool::load_pool(directory);
    if (!identity)
    {
        require(!auto_broker, "--broker auto needs a saved pool enrollment; select it with --directory");
        require(!dashboard, brokers.empty() ? "select the worker's saved --directory or use its direct TLS credentials with --worker" :
            "select a saved pool with --directory, or supply --ca, --cert and --key for the broker");
        require(!control && brokers.empty() && workers.empty() && selector.empty(), "shared compute is not configured; use compute create, compute join or compute plotting add-pool");
        std::cout << (json ? "{\"configured\":false}\n" : "Shared compute is not configured. A fill can host a pool automatically. "
            "Use compute join to lend this machine or compute plotting add-pool to use an existing pool.\n"); return 0;
    }
    bool const explicit_workers = !workers.empty();
    bool const explicit_endpoints = explicit_workers || !brokers.empty();
    auto const local = identity->defaults;
    auto const worker_pool_id = identity->worker_pool_id();
    if (!selector.empty() || control || explicit_workers || (dashboard && !auto_broker && brokers.empty())) identity = selected_worker_pool(*identity, selector);
    bool const worker_selected = local.worker_lifetime != pool::WorkerLifetime::Stopped;
    auto active_worker_pool = [&](pool::PoolIdentity const& member) {
        return worker_selected && member.pool_id == worker_pool_id && !member.certificate_expired && !member.authority_expired;
    };
    bool const combined = !dashboard && !control && !auto_broker && !explicit_endpoints;
    bool const worker_only = combined && active_worker_pool(*identity) && !identity->defaults.plotting_source;
    auto const& limits = control || explicit_workers || (dashboard && !auto_broker) || worker_only ? local : identity->defaults;
    auto const deadline = Clock::now() + std::chrono::milliseconds(timeout);
    auto tls = identity->tls; tls.max_frame_bytes = 65536; tls.timeout_ms = std::min(timeout, 1000u);
    if (tui) tls.read_only_membership = true;
    if (dashboard && !brokers.empty() && !explicit_workers)
    {
        unique_endpoints(brokers, identity->server_name);
        return watch_brokers(dashboard->terminal, brokers, tls, &*identity, limit, timeout);
    }
    std::string local_peer, listener_issue;
    if (dashboard && auto_broker)
    {
        group_grow::DashboardFrame frame; frame.role = group_grow::DashboardFrame::Role::broker;
        frame.title = "Pool broker"; frame.state = "Finding brokers"; frame.summary = "Pool " + identity->pool_id.substr(0, 12);
        frame.add(group_grow::DashboardFrame::overview, "Finding brokers", "Checking the saved route and this pool's LAN announcements.");
        dashboard->terminal.observe(std::move(frame));
    }
    else if (dashboard)
    {
        dashboard->unavailable("Connecting", explicit_workers ? "Authenticating worker" : "Finding this machine's worker",
            explicit_workers ? pool::endpoint_text(workers.front()) : "Checking the saved worker enrollment");
        if (!explicit_workers) local_peer = pool::certificate_identity(identity->tls.cert_file);
        if (!explicit_endpoints)
        {
            try
            {
                if (auto record = pool::LocalWorkerListener::read(*identity))
                {
                    auto& [endpoint, instance] = *record; endpoint.server_name = identity->server_name;
                    auto bounded = tls; bounded.deadline = pool::route_deadline(deadline, 2);
                    auto current = query_worker(&*dashboard, endpoint, bounded, local_peer);
                    if (!current) return 0;
                    if (current->instance == instance && current->node_id == identity->node_id)
                        return watch_worker(*dashboard, &*identity, endpoint, tls, timeout, std::move(*current), true);
                }
            }
            catch (std::exception const& error) { listener_issue = error.what(); }
            if (identity->pool_id == worker_pool_id && local.worker_lifetime != pool::WorkerLifetime::Stopped)
            {
                auto listener = local.worker_listener();
                if (listener.port)
                {
                    if (listener.host == "::") workers.push_back({"::1", listener.port});
                    if (listener.host == "::" || listener.host == "0.0.0.0") listener.host = "127.0.0.1";
                    workers.push_back(std::move(listener));
                }
            }
        }
    }
    bool const query_primary = auto_broker || dashboard || control || !selector.empty() || identity->defaults.plotting_source || identity->pool_id == worker_pool_id;
    if (!explicit_endpoints && query_primary && !identity->defaults.broker.empty()) brokers.push_back(pool::parse_endpoint(identity->defaults.broker));
    auto const discovery_until = std::min(deadline, Clock::now() + std::chrono::milliseconds(std::min(2000u, timeout / 2)));
    std::optional<AdditionalPlottingPools> additional;
    if (combined && selector.empty()) additional.emplace(directory, AdditionalPlottingPools::Use::ComputeStatus);
    // A join can use a different discovery setting or interface from a
    // plotting subscription. Share the wait and avoid a duplicate browser.
    std::optional<pool::ComputeDiscovery> worker_brokers;
    if (combined && worker_selected && local.discovery)
    {
        auto browse = [&](pool::PoolIdentity const& member, bool browsing) {
            if (!active_worker_pool(member) || browsing) return;
            pool::DiscoveryOptions options; options.pool_id = member.pool_id; options.node_id = member.node_id;
            options.name = member.name; options.server_name = member.server_name; options.interfaces = local.interfaces;
            worker_brokers.emplace(std::move(options));
        };
        if (additional) for (auto const& member : additional->members())
            browse(member, member.defaults.interfaces == local.interfaces && additional->cached_browser(member));
        else browse(*identity, limits.discovery && limits.interfaces == local.interfaces);
    }
    std::string discovery_status = explicit_endpoints ? "explicit endpoints selected" : "discovery disabled";
    bool broker_routes_partial = false, worker_routes_partial = false;
    if (!explicit_endpoints && query_primary && limits.discovery)
    {
        pool::DiscoveryOptions options; options.pool_id = identity->pool_id; options.node_id = identity->node_id;
        options.name = identity->name; options.server_name = identity->server_name; options.interfaces = limits.interfaces;
        options.browse_workers = !auto_broker;
        pool::ComputeDiscovery discovery(std::move(options));
        // Match live job inspection: leave time for the initial one-second
        // query retry when another browser consumed the throttled first reply.
        if (dashboard)
        {
            while (Clock::now() < discovery_until)
            {
                if (!observer_open(dashboard->terminal)) return 0;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        else wait_for_discovery(discovery_until, output.details());
        for (auto const& service : discovery.services())
        {
            if (auto_broker && service.role != "broker") continue;
            auto& destination = service.role == "broker" ? brokers : workers;
            if (destination.size() < 128) destination.push_back(service.endpoint);
            else if (std::none_of(destination.begin(), destination.end(), [&](auto const& endpoint) {
                return endpoint.host == service.endpoint.host && endpoint.port == service.endpoint.port;
            }))
            {
                if (service.role == "broker") broker_routes_partial = true;
                else worker_routes_partial = true;
            }
        }
        auto const omitted = discovery.omitted_routes();
        broker_routes_partial |= omitted.brokers;
        worker_routes_partial |= !auto_broker && omitted.workers;
        discovery_status = discovery.status();
    }
    else if (worker_brokers || (additional && additional->browsing())) wait_for_discovery(discovery_until, output.details());
    auto broker_discovery = [&](pool::ComputeDiscovery const& browser) {
        broker_routes_partial |= browser.omitted_routes().brokers;
        if (discovery_status != "LAN discovery active") discovery_status = browser.status();
    };
    if (worker_brokers) broker_discovery(*worker_brokers);
    unique_endpoints(brokers, identity->server_name); unique_endpoints(workers, identity->server_name);
    struct Error { std::string endpoint, role, message; };
    std::vector<Error> errors;
    if (auto_broker && brokers.empty())
    {
        std::string const issue = broker_routes_partial ?
            "The discovery list filled before finding this pool's broker. Use --broker HOST:PORT." :
            "No saved or advertised broker for pool " + identity->pool_id.substr(0, 12) +
                ". Check discovery on both machines or use --broker HOST:PORT.";
        if (dashboard) throw std::invalid_argument(issue);
        errors.push_back({{}, "broker", issue});
    }
    if (auto_broker && dashboard) return watch_brokers(dashboard->terminal, brokers, tls, &*identity, limit, timeout, broker_routes_partial);
    struct WorkerRoute { pool::Endpoint endpoint; pool::TlsOptions tls; std::string pool_id, identity, instance, local_node; };
    std::vector<WorkerRoute> worker_routes;
    std::set<std::tuple<std::string, std::string, std::string, std::string>> seen_workers;
    auto add_worker = [&](WorkerRoute route)
    {
        // The saved listener and a broker often name the same instance.
        // Count each route once when sharing the deadline and the route cap.
        if (!seen_workers.emplace(route.pool_id, pool::endpoint_text(route.endpoint), route.identity, route.instance).second) return;
        if (worker_routes.size() == max_worker_routes) worker_routes_partial = true;
        else worker_routes.push_back(std::move(route));
    };
    std::vector<pool::OwnerBrokerRoute> broker_routes;
    for (auto& endpoint : brokers) broker_routes.push_back({std::move(endpoint), tls, {}, identity->pool_id});
    if (additional)
    {
        for (auto route : additional->brokers())
        {
            route.tls.max_frame_bytes = tls.max_frame_bytes; route.tls.timeout_ms = tls.timeout_ms;
            route.tls.read_only_membership = tls.read_only_membership;
            broker_routes.push_back(std::move(route));
        }
        for (auto const& member : additional->members())
            if (auto browser = additional->cached_browser(member)) broker_discovery(*browser);
        for (auto const& issue : additional->issues()) errors.push_back({issue.pool_id, "enrollment", issue.reason});
    }
    if (!auto_broker && !explicit_endpoints)
    {
        auto add_worker_routes = [&](pool::PoolIdentity const& member)
        {
            if (member.certificate_expired || member.authority_expired) return;
            auto credentials = member.tls;
            credentials.max_frame_bytes = tls.max_frame_bytes; credentials.timeout_ms = tls.timeout_ms;
            credentials.read_only_membership = tls.read_only_membership;
            // A worker can be listening without a broker or LAN discovery.
            // The dashboard already tried this record before browsing.
            if (!dashboard && (member.pool_id == worker_pool_id || !selector.empty())) try
            {
                if (auto record = pool::LocalWorkerListener::read(member))
                {
                    auto& [endpoint, instance] = *record; endpoint.server_name = member.server_name;
                    add_worker({std::move(endpoint), credentials, member.pool_id,
                        pool::certificate_identity(credentials.cert_file), std::move(instance), member.node_id});
                }
            }
            catch (std::exception const& error) { errors.push_back({member.pool_id, "worker", error.what()}); }
            if (member.pool_id != worker_pool_id) return;
            if (worker_brokers) for (auto endpoint : worker_brokers->brokers())
                broker_routes.push_back({std::move(endpoint), credentials, {}, member.pool_id});
            for (size_t i = 0; i + 1 < local.worker_arguments.size(); i += 2)
                if (local.worker_arguments[i] == "--broker")
                {
                    auto endpoint = pool::parse_endpoint(local.worker_arguments[i + 1]); endpoint.server_name = member.server_name;
                    broker_routes.push_back({std::move(endpoint), credentials, {}, member.pool_id});
                }
        };
        add_worker_routes(*identity);
        if (additional) for (auto const& member : additional->members()) add_worker_routes(member);
    }
    for (auto& endpoint : workers) add_worker({std::move(endpoint), tls, identity->pool_id, local_peer, {}, {}});
    std::set<std::pair<std::string, std::string>> addresses;
    std::erase_if(broker_routes, [&](auto const& route)
    { return !addresses.emplace(route.pool_id, pool::endpoint_text(route.endpoint)).second; });
    bool worker_idle = local.idle_only;
    if (!local.idle_only)
        for (size_t i = 0; i + 1 < local.worker_arguments.size(); i += 2)
            if (local.worker_arguments[i] == "--lend-when") worker_idle = local.worker_arguments[i + 1] == "idle";
    if (json)
    {
        std::cout << "{\"configured\":true,\"node_id\":"; string(identity->node_id);
        std::cout << ",\"plot_format\":"; string(pos2gpu::plot_format::current);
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
    else if (!output.quiet && !dashboard)
    {
        auto const no_route = "no address configured, LAN discovery off";
        auto const automatic_broker = !identity->defaults.plotting_source ? (limits.discovery ? "automatic discovery" : no_route) :
            identity->defaults.fill_only ? "automatic for each ordinary fill" : "automatic for each plotting job";
        std::cout << "Machine: " << identity->name
            << "\nPool: " << (output.details() ? identity->pool_id : identity->pool_id.substr(0, 12))
            << (!identity->defaults.plotting_source ? "  saved enrollment" :
                identity->defaults.fill_only ? "  plotting source (fills only)" : "  plotting source")
            << "\nBroker: " << (identity->defaults.broker.empty() ? automatic_broker : identity->defaults.broker)
            << "\nWorker pool: " << (worker_pool_id.empty() ? "not selected" : worker_pool_id) << " (" << pool::worker_lifetime_name(local.worker_lifetime) << ")\n";
        if (additional) for (auto const& member : additional->members())
        {
            bool const discover = (member.defaults.plotting_source && member.defaults.discovery) ||
                (active_worker_pool(member) && local.discovery);
            std::cout << (member.defaults.plotting_source ? "Plotting source " : "Saved enrollment ")
                << (output.details() ? member.pool_id : member.pool_id.substr(0, 12))
                << (member.defaults.plotting_source && member.defaults.fill_only ? " (fills only)" : "")
                << "  " << (member.defaults.broker.empty() ? (discover ? "LAN discovery" : no_route) : member.defaults.broker) << '\n';
        }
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
    std::vector<pool::Endpoint> local_brokers;
    std::set<std::pair<std::string, std::string>> live_brokers;
    for (size_t i = 0; i < broker_routes.size(); ++i)
    {
        if (dashboard && !observer_open(dashboard->terminal)) return 0;
        if (cancel_requested()) break;
        auto const& route = broker_routes[i];
        auto const& endpoint = route.endpoint;
        if (Clock::now() >= deadline) { errors.push_back({pool::endpoint_text(endpoint), "broker", "status time budget exhausted"}); continue; }
        try
        {
            auto until = pool::route_deadline(deadline, broker_routes.size() - i + worker_routes.size());
            if (dashboard) until = std::min(until, Clock::now() + std::chrono::milliseconds(route.tls.timeout_ms));
            auto value = snapshot(pool::BrokerClient(endpoint, route.tls, 1), endpoint, limit, until,
                control || dashboard ? BrokerQuery::control : BrokerQuery::full);
            if (!value.epoch.empty() && !live_brokers.emplace(value.summary.identity, value.epoch).second) continue;
            ++authenticated;
            if (dashboard && !explicit_endpoints && !worker_selected && value.summary.identity == local_peer)
                local_brokers.push_back(endpoint);
            if (!explicit_workers)
            {
                if (!value.workers_complete) worker_routes_partial = true;
                for (auto const& worker : value.workers) if (local_peer.empty() || worker.identity == local_peer)
                {
                    if (worker_routes_partial && worker_routes.size() == max_worker_routes) break;
                    auto worker_endpoint = worker.endpoint; worker_endpoint.server_name = endpoint.server_name;
                    add_worker({std::move(worker_endpoint), route.tls, route.pool_id, worker.identity, worker.instance, {}});
                }
            }
            if (json) { if (comma) std::cout << ','; comma = true; broker_json(value, route.pool_id); }
            else if (!dashboard)
            {
                if (additional && !additional->members().empty()) std::cout << "Pool " << route.pool_id.substr(0, 12) << "  ";
                broker_text(value, output.details(), !control && !output.quiet, notices);
            }
        }
        catch (std::exception const& error) { errors.push_back({pool::endpoint_text(endpoint), "broker", error.what()}); }
    }
    bool control_attempted = false;
    std::set<std::pair<std::string, std::string>> live_workers; comma = false;
    if (json) std::cout << "],\"workers\":[";
    for (size_t i = 0; i < worker_routes.size(); ++i)
    {
        if (dashboard && !observer_open(dashboard->terminal)) return 0;
        if (cancel_requested()) break;
        auto const& route = worker_routes[i];
        auto const& endpoint = route.endpoint;
        if (live_workers.contains({route.identity, route.instance})) continue;
        if (Clock::now() >= deadline) { errors.push_back({pool::endpoint_text(endpoint), "worker", "status time budget exhausted"}); continue; }
        try
        {
            auto bounded = route.tls;
            bounded.deadline = pool::route_deadline(deadline, worker_routes.size() - i);
            auto observation = query_worker(dashboard ? &*dashboard : nullptr, endpoint, bounded, route.identity, observe_progress);
            if (!observation) return 0;
            auto& value = *observation;
            require(route.local_node.empty() || value.node_id == route.local_node, "the saved worker listener belongs to another machine");
            require(route.instance.empty() || route.instance == value.instance,
                "the worker instance changed; check its current address with compute status");
            if (dashboard)
            {
                if (!explicit_workers && value.node_id != identity->node_id) continue;
                return watch_worker(*dashboard, &*identity, endpoint, route.tls, timeout, std::move(value), !explicit_workers);
            }
            auto const worker = std::pair{value.identity, value.instance};
            if (live_workers.contains(worker)) continue;
            if (control)
            {
                if (value.node_id != identity->node_id)
                { if (explicit_workers) throw std::invalid_argument("this worker belongs to another machine"); continue; }
                auto action = command == "pause" ? group_grow::WorkerControl::Pause : command == "drain" ?
                    group_grow::WorkerControl::Drain : group_grow::WorkerControl::Resume;
                // An authenticated worker saves the admission change before replying.
                auto control_tls = bounded; control_tls.timeout_ms = timeout;
                // Once the saved local instance is confirmed, let its durable
                // acknowledgement use the remaining command budget. Other
                // advertised endpoints were alternatives for finding it.
                if (!route.local_node.empty()) control_tls.deadline = deadline;
                // A signal can arrive during the read-only lookup. Once sent,
                // finish reporting the worker's acknowledgement or uncertainty.
                if (cancel_requested()) break;
                control_attempted = true;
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
                    else if (!cancel_requested()) try
                    {
                        auto observed = group_grow::WorkerService::remote_status(endpoint, bounded, value.identity);
                        if (observed.instance == value.instance) value = std::move(observed);
                    }
                    catch (std::exception const&) {} // The control was already acknowledged.
                }
            }
            live_workers.insert(worker); ++authenticated;
            if (json) { if (comma) std::cout << ','; comma = true; worker_json(endpoint, value, route.pool_id, observe_progress); }
            else worker_text(endpoint, value, output.details(), observe_progress, notices);
        }
        catch (std::exception const& error) { errors.push_back({pool::endpoint_text(endpoint), "worker", error.what()}); }
    }
    if (dashboard)
    {
        if (!local_brokers.empty())
            return watch_brokers(dashboard->terminal, local_brokers, tls, &*identity, limit, timeout);
        dashboard.reset();
        if (!listener_issue.empty()) std::cerr << "Saved worker listener: " << listener_issue << '\n';
        for (auto const& error : errors) std::cerr << error.role << ' ' << error.endpoint << ": " << error.message << '\n';
        std::cerr << (explicit_workers ? "The selected worker is unreachable. Check its address and enrollment.\n" :
            "No reachable worker for this machine. Check its enrollment with compute status or select a worker with --worker HOST:PORT.\n");
        return 1;
    }
    bool const cancelled = cancel_requested();
    if (control && !control_attempted) errors.push_back({"", "worker", cancelled ?
        command + " cancelled before sending a worker control request" :
        "no reachable worker for this machine; supply --worker HOST:PORT when discovery is unavailable"});
    if (!control && cancelled) errors.push_back({"", "status", "status cancelled"});
    if (json)
    {
        std::cout << "],\"discovery\":"; string(discovery_status);
        if (!control)
            std::cout << ",\"broker_routes_partial\":" << (broker_routes_partial ? "true" : "false")
                << ",\"worker_routes_partial\":" << (worker_routes_partial ? "true" : "false");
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
        if (!authenticated && !control && !cancelled) std::cout << "No authenticated live services found. " << discovery_status << '\n';
        if (!control && broker_routes_partial) std::cerr << "Partial broker list. Use --broker HOST:PORT to check a specific broker.\n";
        if (!control && worker_routes_partial) std::cerr << "Worker checks may be incomplete. Use --worker HOST:PORT to check a specific worker.\n";
        for (auto const& error : errors) std::cerr << error.role << ' ' << error.endpoint << ": " << error.message << '\n';
    }
    if (control) return changed ? 0 : 1;
    return cancelled || ((explicit_endpoints || auto_broker) && !authenticated) ? 1 : 0;
}
catch (std::exception const& error) { std::cerr << "compute: " << error.what() << '\n'; return 1; }
