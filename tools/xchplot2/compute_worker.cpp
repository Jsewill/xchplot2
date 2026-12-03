#include "runtime_options.hpp"
#include "host/ComputeWorker.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeDiscovery.hpp"
#include "host/GroupDashboard.hpp"
#include "compute_output.hpp"
#include "size_options.hpp"

#include <csignal>
#include <iostream>
#include <map>
#include <thread>

#ifdef XCHPLOT2_GROUP_COMMANDS
#include "host/Cancel.hpp"
#include "group_commands.hpp"
#include "compute_pairing.hpp"
#endif

namespace
{
namespace pool = group_grow::pool;
namespace fs = std::filesystem;
using pos2gpu::ComputeOutputOptions;
using Settings = std::vector<std::pair<std::string, std::string>>;
void require(bool value, std::string const& message) { if (!value) throw std::invalid_argument(message); }
#ifdef XCHPLOT2_GROUP_COMMANDS
bool worker_stopped() { return pos2gpu::cancel_requested(); }
#else
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }
bool worker_stopped() { return stopped != 0; }
#endif
uint64_t number(char const* text, std::string const& option)
{
    std::string value(text);
    if (value.empty() || value.find_first_not_of("0123456789") != value.npos)
        throw std::runtime_error(option + " requires a nonnegative integer");
    try { return std::stoull(value); }
    catch (std::out_of_range const&) { throw std::runtime_error(option + " exceeds the maximum integer value (18446744073709551615)"); }
}
unsigned number32(char const* value, std::string const& option)
{
    auto const result = number(value, option);
    if (result > UINT32_MAX) throw std::runtime_error(option + " must be no greater than 4294967295");
    return unsigned(result);
}
void help(std::string_view command, bool all)
{
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (command == "leave")
    {
        std::cout << "Usage: xchplot2 compute leave [--pool ID] [--directory DIR]\n"
            "Stop lending to the selected pool. Finish accepted tasks and disable the background worker.\n"
            "Pool credentials and plotting subscriptions are kept for future use.\n" << pos2gpu::compute_output_help;
        return;
    }
    std::cout << "Usage: xchplot2 compute join [INVITATION] [OPTIONS]\n"
        "  Lend this machine to one pool until Ctrl-C. Use compute discover to list pools.\n"
        "  --background            lend now and at login through this user's worker service\n"
        "  --pool ID               select a pool by ID or unique prefix\n"
        "  --tui                   show worker Operations in the foreground and choose a pool if needed\n" << group_grow::dashboard_appearance_help <<
        "                          press q to close the view and keep lending\n"
        "  --invitation FILE       enroll using this private invitation (also accepted positionally)\n"
        "  --join-policy MODE      enrollment minimum: open (default), approve, code or invite\n"
        "  --name NAME             this machine's display name on first enrollment\n"
        "  --broker HOST:PORT      direct broker route; repeat for additional routes\n"
        "  --directory DIR         saved compute enrollment\n"
        "  --interface NAME        sharing/discovery interface; repeat to select several\n"
        "  --discovery on|off      LAN discovery, default from saved settings\n"
        "  --worker-port N         listener port (0 for an available port). Existing enrollments keep their saved port.\n"
        "                          A background join with no saved enrollment defaults to 18445.\n";
#else
    all = true;
    std::cout << "Usage: pos2_pr118_grow_worker --broker HOST:PORT --listen HOST:PORT\n"
        "  --interface NAME        sharing interface; repeat to select several\n";
#endif
    std::cout <<
        "  --lend-when available|idle  accept tasks as resources permit or only during idle periods\n"
        "  --offer-cpus N           CPU threads offered to the pool\n"
        "  --offer-ram SIZE         RAM offered to the pool\n"
        "  --offer-vram SIZE        GPU memory offered to the pool\n"
        "  --offer-slots N          concurrent pool tasks (0 uses the saved limit or 1)\n"
        "  --offer-backend auto|cpu|gpu  offered generation backend\n"
        "  --device N --tier NAME   GPU device and memory tier\n"
        "  --harvester local        pause new tasks during slow lookups on this worker\n";
    if (all) std::cout <<
        "  --listen HOST:PORT        override the saved worker listener address\n"
        "  --advertise HOST:PORT     address reachable by plotting hosts\n"
        "  --ca FILE --cert FILE --key FILE  foreground worker with direct mutual TLS credentials\n"
        "  --chia-root DIR          configuration of the selected local harvester\n"
        "  --farming-deadline-ms N  lookup deadline for the selected harvester\n"
        "  --generation-threads N   CPU threads per generation task, default CPUs / slots\n"
        "  --max-frame-bytes N      maximum network message size in bytes\n"
        "  --max-task-bytes N       codec window and temporary generation-data limit in bytes\n"
        "  --max-window-chunks N    maximum chunks per codec task\n"
        "  --max-batch-members N    maximum members per generation task\n"
        "  --task-timeout-ms N      maximum task duration in milliseconds\n"
        "  --tls-timeout-ms N       timeout for each TLS operation in milliseconds\n"
        "  --max-brokers N          maximum broker registrations, default 128\n";
    else std::cout << "Use --help-all for TLS, transport and task limits.\n";
    if (all) std::cout << pos2gpu::plot_runtime_help;
    std::cout << pos2gpu::compute_output_help;
}
#ifdef XCHPLOT2_GROUP_COMMANDS
pool::ComputeDefaults worker_defaults(pool::ComputeDefaults const& saved, Settings const& settings)
{
    auto defaults = pos2gpu::configured_compute_defaults(saved, settings);
    defaults.cpus = uint32_t(pool::capped_offer(defaults.cpus, saved.cpus));
    defaults.slots = uint32_t(pool::capped_offer(defaults.slots, saved.slots));
    defaults.host_bytes = pool::capped_offer(defaults.host_bytes, saved.host_bytes);
    defaults.gpu_bytes = pool::capped_offer(defaults.gpu_bytes, saved.gpu_bytes);
    defaults.idle_only = saved.idle_only || defaults.idle_only;
    if (saved.backend != "auto")
    {
        require(defaults.backend == "auto" || defaults.backend == saved.backend, "--offer-backend conflicts with the configured worker backend");
        defaults.backend = saved.backend;
    }
    return defaults;
}
#endif
struct WorkerOptions
{
    group_grow::WorkerConfig config;
    std::unique_ptr<pool::Listener> listener;
    Settings offers;
    std::optional<std::vector<std::string>> interfaces;
    fs::path chia_root;
    bool observe_farming = false, brokers_set = false;
    void parse(std::string const& option, std::string const& argument)
    {
        auto const value = argument.c_str();
        if (option.starts_with("--offer-") || option == "--lend-when") offers.emplace_back(option, argument);
        if (option == "--broker") config.brokers.push_back(pool::parse_endpoint(value));
        else if (option == "--listen") config.listen = group_grow::pool::parse_endpoint(value);
        else if (option == "--advertise") config.advertise = group_grow::pool::parse_endpoint(value);
        else if (option == "--interface")
        {
            if (!interfaces) interfaces.emplace();
            if (argument == "auto") interfaces->clear(); else interfaces->push_back(argument);
        }
        else if (option == "--ca") config.tls.ca_file = value;
        else if (option == "--cert") config.tls.cert_file = value;
        else if (option == "--key") config.tls.key_file = value;
        else if (option == "--harvester")
        {
            if (std::string_view(value) != "local") throw std::runtime_error("worker --harvester requires local");
            observe_farming = true;
        }
        else if (option == "--chia-root") chia_root = std::filesystem::path(reinterpret_cast<char8_t const*>(value));
        else if (option == "--farming-deadline-ms")
        {
            config.farming_deadline_ms = number32(value, option);
            if (!config.farming_deadline_ms) throw std::runtime_error("--farming-deadline-ms must be positive");
        }
        else if (option == "--lend-when")
        {
            require(argument == "available" || argument == "idle", "--lend-when requires available or idle");
            config.idle_only = argument == "idle";
        }
        else if (pos2gpu::group_runtime_option(option)) pos2gpu::set_plot_runtime_option(option, argument);
        else if (option == "--offer-cpus") config.capacity.cpu_threads = number32(value, option);
        else if (option == "--offer-slots")
        {
            auto slots = number32(value, option);
            if (slots > 1024) throw std::runtime_error("--offer-slots must be between 0 and 1024");
            config.capacity.slots = slots ? slots : 1;
        }
        else if (option == "--offer-ram") config.capacity.host_bytes = pos2gpu::compute_byte_size(value, option);
        else if (option == "--offer-vram") config.capacity.gpu_bytes = pos2gpu::compute_byte_size(value, option);
        else if (option == "--generation-threads") config.generation_threads = number32(value, option);
        else if (option == "--offer-backend") config.backend = value;
        else if (option == "--tier") config.tier = value;
        else if (option == "--device")
        { auto const device = number32(value, option); if (device > INT32_MAX) throw std::runtime_error("--device must be between 0 and 2147483647"); config.device = int(device); }
        else if (option == "--max-frame-bytes")
        {
            auto const bytes = pos2gpu::compute_byte_size(value, option);
            if (bytes > UINT32_MAX) throw std::runtime_error(option + " must be no greater than 4294967295");
            config.tls.max_frame_bytes = uint32_t(bytes);
        }
        else if (option == "--max-task-bytes") config.max_task_bytes = pos2gpu::compute_byte_size(value, option);
        else if (option == "--max-window-chunks") config.max_window_chunks = number32(value, option);
        else if (option == "--max-batch-members") config.max_batch_members = number32(value, option);
        else if (option == "--task-timeout-ms") config.task_timeout_ms = number32(value, option);
        else if (option == "--tls-timeout-ms") config.tls.timeout_ms = number32(value, option);
        else if (option == "--max-brokers") { config.max_brokers = number32(value, option); brokers_set = true; }
        else throw std::runtime_error("unknown worker option: " + option);
    }
    void validate()
    {
        if (observe_farming) config.local_harvester = chia_root;
        else require(chia_root.empty() && !config.farming_deadline_ms, "--chia-root and --farming-deadline-ms require --harvester local");
    }
};

void prepare_worker(WorkerOptions& options, pool::ComputeDefaults const* machine = nullptr,
    pool::PoolIdentity const* identity = nullptr, std::string const& route = {})
{
    options.validate();
    auto& config = options.config;
    if (machine)
    {
        auto local = *machine;
#ifdef XCHPLOT2_GROUP_COMMANDS
        local = worker_defaults(local, options.offers);
#endif
        config.backend = local.backend; config.idle_only = local.idle_only;
        if (!options.brokers_set) config.max_brokers = local.max_brokers;
        config.capacity = {local.cpus, local.slots ? local.slots : 1, local.host_bytes, local.gpu_bytes};
        if (!route.empty()) config.brokers.insert(config.brokers.begin(), pool::parse_endpoint(route));
        if (config.listen.host.empty()) config.listen = {"::", local.worker_port};
        config.tls.share_on(local.interfaces);
        if (local.discovery) config.discover_brokers = [] { return std::vector<pool::Endpoint>{}; };
    }
    else if (options.interfaces) config.tls.share_on(*options.interfaces);
    if (identity)
    {
        config.tls.ca_file = identity->tls.ca_file; config.tls.cert_file = identity->tls.cert_file; config.tls.key_file = identity->tls.key_file;
        config.tls.membership_directory = identity->tls.membership_directory; config.server_name = identity->server_name;
        for (auto& broker : config.brokers) broker.server_name = identity->server_name;
    }
    if (!machine && (config.brokers.empty() || !config.listen.port || config.tls.ca_file.empty() ||
        config.tls.cert_file.empty() || config.tls.key_file.empty()))
        throw std::runtime_error("worker needs saved pool membership, or explicit broker/listen endpoints and CA/cert/key");
    if (options.brokers_set) group_grow::default_worker_resources(config);
    else group_grow::fit_worker_broker_budget(config);
    group_grow::validate_worker_config(config);
}

void show_worker_progress(group_grow::WorkerProgress& previous, group_grow::WorkerProgress const& current, bool verbose)
{
    if (previous == current) return;
    auto work = [](char const* message, uint64_t members, uint64_t chunks)
    {
        if (!members && !chunks) return;
        std::cout << message;
        if (members) std::cout << members << (members == 1 ? " member" : " members");
        if (members && chunks) std::cout << " and ";
        if (chunks) std::cout << chunks << (chunks == 1 ? " codec chunk" : " codec chunks");
        std::cout << ".\n";
    };
    work("Accepted work for ", current.accepted_members - previous.accepted_members, current.accepted_chunks - previous.accepted_chunks);
    auto const cpu = current.sent_cpu_members - previous.sent_cpu_members, gpu = current.sent_gpu_members - previous.sent_gpu_members;
    work("Sent results for ", cpu + gpu, current.sent_chunks - previous.sent_chunks);
    if (verbose && current.sent_bytes != previous.sent_bytes)
        std::cerr << "Sent " << current.sent_bytes - previous.sent_bytes << " result payload bytes. This session sent "
            << current.sent_bytes << " bytes (CPU members " << current.sent_cpu_members
            << ", GPU members " << current.sent_gpu_members << ", codec chunks " << current.sent_chunks << ").\n";
    auto const failed = current.failed_tasks - previous.failed_tasks;
    if (failed) std::cout << failed << (failed == 1 ? " accepted task ended" : " accepted tasks ended")
        << " before the full result was sent.\n";
    previous = current;
    std::cout << std::flush;
}

struct WorkerDashboard
{
    using Frame = group_grow::DashboardFrame;
    explicit WorkerDashboard(group_grow::DashboardAppearanceOptions const& appearance) :
        terminal(false, group_grow::DashboardTerminal::PoolPicker::Dashboard, group_grow::resolve_dashboard_appearance(appearance)) {}
    group_grow::DashboardTerminal terminal;
    std::deque<Frame::Row> activity;
    std::string registration, route, gpu_recovery;
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();

    static std::string count(uint64_t value, char const* unit)
    {
        return std::to_string(value) + " " + unit + (value == 1 ? "" : "s");
    }
    static std::string work(uint64_t members, uint64_t chunks)
    {
        if (!chunks) return count(members, "member");
        if (!members) return count(chunks, "codec chunk");
        return count(members, "member") + ", " + count(chunks, "codec chunk");
    }
    void event(std::string label, std::string detail)
    {
        if (activity.size() == 32) activity.pop_back();
        auto const elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        activity.push_front({std::move(label), std::move(detail) + "   " + group_grow::dashboard_number(elapsed, 0) + " s since start"});
    }
    void draw(pool::PoolIdentity const* member, group_grow::WorkerStatus const& status, bool lost,
              group_grow::WorkerProgress const& previous, group_grow::WorkerProgress const& current)
    {
        Frame frame;
        frame.role = Frame::Role::worker;
        auto const& host = status.hardware.host;
        frame.title = host.empty() ? "Worker" : "Worker  " + host;
        frame.summary = member ? "Pool " + member->pool_id.substr(0, 12) : "Direct broker";
        auto const brokers = count(status.healthy_brokers, "broker");
        std::string const connection = status.healthy_brokers ? "Registered" : status.registration_conflict ? "Registration conflict" :
            lost ? "Reconnecting" : "Waiting for broker";
        auto const connection_event = connection + "   " + brokers;
        if (registration != connection_event)
        {
            event(connection, status.registration_conflict && !status.healthy_brokers ? pos2gpu::compute_registration_conflict_help :
                status.healthy_brokers ? "Authenticated with " + brokers : lost ? "Broker connection closed" : "Awaiting authenticated registration");
            registration = connection_event;
        }
        auto const accepted = current.accepted_members - previous.accepted_members, chunks = current.accepted_chunks - previous.accepted_chunks;
        if (accepted || chunks) event("Accepted " + work(accepted, chunks), "Authenticated plotting work");
        auto const cpu = current.sent_cpu_members - previous.sent_cpu_members, gpu = current.sent_gpu_members - previous.sent_gpu_members;
        auto const sent_chunks = current.sent_chunks - previous.sent_chunks;
        if (cpu || gpu || sent_chunks)
        {
            auto detail = group_grow::dashboard_bytes(current.sent_bytes - previous.sent_bytes) + " payload";
            if (cpu) detail += "   CPU " + count(cpu, "member");
            if (gpu) detail += "   GPU " + count(gpu, "member");
            event("Sent " + work(cpu + gpu, sent_chunks), std::move(detail));
        }
        if (current.failed_tasks != previous.failed_tasks)
            event("Incomplete " + work(current.failed_members - previous.failed_members, current.failed_chunks - previous.failed_chunks),
                "Accepted work ended before the full result was sent");
        auto const active_members = current.active_members(), active_chunks = current.active_chunks();
        bool const working = active_members || active_chunks || status.accepted_tasks;
        frame.state = working ? "Working" : !status.healthy_brokers ? connection :
            status.admission == pool::WorkerAdmission::Accepting ? "Waiting for work" :
            status.admission == pool::WorkerAdmission::Draining ? "Draining" :
            status.admission == pool::WorkerAdmission::Drained ? "Drained" : "Paused";
        frame.metrics[0] = {"In flight", active_members || active_chunks ? work(active_members, active_chunks) :
            status.accepted_tasks ? count(status.accepted_tasks, "task") : "None"};
        frame.metrics[1] = {"Results sent", work(current.sent_cpu_members + current.sent_gpu_members, current.sent_chunks)};
        frame.metrics[2] = {"Payload sent", group_grow::dashboard_bytes(current.sent_bytes)};
        auto& pool_panel = frame.panels[0];
        pool_panel.heading = "Connection";
        pool_panel.rows[0] = {connection, brokers};
        pool_panel.rows[1] = {"Pool", member ? member->pool_id.substr(0, 12) : "Direct TLS"};
        pool_panel.rows[2] = {"Route", route};
        std::string admission = pool::admission_name(status.admission);
        switch (status.hold)
        {
        case group_grow::WorkerHold::Farming: admission = "Waiting for local farm"; break;
        case group_grow::WorkerHold::Idle: admission = "Waiting for idle hardware"; break;
        case group_grow::WorkerHold::Resources: admission = "Waiting for resources"; break;
        case group_grow::WorkerHold::Operator: admission += " by operator"; break;
        case group_grow::WorkerHold::Leaving: admission = "Leaving pool"; break;
        case group_grow::WorkerHold::Unknown: break;
        }
        pool_panel.rows[3] = {"New work", admission};
        auto& resources = frame.panels[1];
        resources.heading = "Worker resources";
        resources.rows[0] = {"Slots in use", std::to_string(status.active.slots) + " / " + std::to_string(status.capacity.slots)};
        resources.rows[1] = {"CPU offer", count(status.capacity.cpu_threads, "thread")};
        resources.rows[2] = {"Host RAM offer", group_grow::dashboard_bytes(status.capacity.host_bytes)};
        resources.rows[3] = {"GPU offer", status.capacity.gpu_bytes ? group_grow::dashboard_bytes(status.capacity.gpu_bytes) + " VRAM" : "None"};
        if (gpu_recovery != status.gpu_recovery)
        {
            gpu_recovery = status.gpu_recovery;
            if (gpu_recovery.empty()) event("GPU available", "GPU generation recovered");
            else event("GPU recovering", gpu_recovery);
        }
        frame.add(Frame::stages, "In flight", frame.metrics[0].detail);
        frame.add(Frame::stages, "Accepted this session", work(current.accepted_members, current.accepted_chunks));
        frame.add(Frame::stages, "Results sent", frame.metrics[1].detail);
        frame.add(Frame::stages, "Session payload", frame.metrics[2].detail);
        frame.activity_start = frame.rows[Frame::stages].size();
        for (auto const& row : activity)
        {
            frame.add(Frame::overview, row.value, row.detail);
            frame.add(Frame::stages, row.value, row.detail);
        }
        terminal.draw(frame);
    }
};

int offer_worker(WorkerOptions options, ComputeOutputOptions const& output,
    pool::PoolIdentity const* primary = nullptr, pool::PoolIdentity const* identity = nullptr,
    std::function<void()> const& ready = {}, WorkerDashboard* dashboard = nullptr)
{
    if (dashboard && !dashboard->terminal.interactive()) dashboard = nullptr;
    auto& config = options.config;
    bool const discover = bool(config.discover_brokers);
    std::shared_ptr<pool::ComputeDiscovery> discovery;
    std::unique_ptr<pool::ComputeDiscovery> advertisement;
    pool::DiscoveryOptions announcement;
    if (discover)
    {
        announcement.pool_id = identity->pool_id; announcement.node_id = identity->node_id;
        announcement.name = identity->name; announcement.server_name = identity->server_name;
        announcement.interfaces = primary->defaults.interfaces;
        discovery = std::make_shared<pool::ComputeDiscovery>(announcement);
        config.discover_brokers = [discovery] { return discovery->brokers(); };
        if (discovery->status() != "LAN discovery active") std::cerr << discovery->status() << '\n';
    }
    if (identity && !discover && config.brokers.empty() && !output.quiet)
        std::cerr << "LAN discovery is off. Configure a direct broker route to register this worker.\n";
#ifndef XCHPLOT2_GROUP_COMMANDS
    std::signal(SIGINT, stop); std::signal(SIGTERM, stop);
#endif
    // A profile can offer this machine to one pool at a time, including after switching enrollments.
    std::shared_ptr<group_grow::WorkerIdentityReservation> profile_reservation;
    auto selected = [&] { return !worker_stopped() && (!primary || pool::worker_selection_current(*primary)); };
    bool waiting = false;
    while (selected()) try
    {
        if (primary && identity && primary->pool_id != identity->pool_id)
            profile_reservation = group_grow::WorkerService::reserve_identity(primary->tls.cert_file);
        config.identity_reservation = group_grow::WorkerService::reserve_identity(config.tls.cert_file);
        break;
    }
    catch (group_grow::WorkerAlreadyRunning const&)
    {
        if (!primary) throw;
        profile_reservation.reset();
        pool::request_worker_handoff(*primary);
        if (!waiting && !output.quiet) std::cout << "Waiting for this machine's current compute reservation.\n" << std::flush;
        waiting = true; std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    if (!config.identity_reservation || !selected()) return 0;
    auto capacity = config.capacity;
    if (output.details())
        std::cerr << "Worker limits: " << capacity.slots << " slots, " << capacity.gpu_bytes << " GPU bytes; backend "
            << config.backend << ", generation threads " << config.generation_threads << ", broker limit " << config.max_brokers << '\n';
    if (dashboard)
        dashboard->route = config.brokers.size() == 1 ? pool::endpoint_text(config.brokers.front()) :
            !config.brokers.empty() ? WorkerDashboard::count(config.brokers.size(), "configured route") :
            discover ? "LAN discovery" : "No route configured";
    group_grow::WorkerService worker(std::move(config)); worker.start(std::move(options.listener));
    capacity = worker.status().capacity;
    if (identity && discover)
    {
        announcement.role = "worker"; announcement.listeners = worker.bound_endpoints();
        advertisement = std::make_unique<pool::ComputeDiscovery>(std::move(announcement));
    }
    if (ready) ready();
    if (!output.quiet) std::cout << "Worker listening on port " << worker.endpoint().port << ": "
        << capacity.cpu_threads << " CPU threads, " << capacity.host_bytes / (uint64_t(1) << 20)
        << " MiB host RAM, " << capacity.gpu_bytes / (uint64_t(1) << 20) << " MiB GPU RAM.\n" << std::flush;
    uint64_t healthy = UINT64_MAX;
    bool registration_conflict = false, reported_loss = false;
    using Clock = std::chrono::steady_clock;
    std::optional<Clock::time_point> last_contact;
    group_grow::WorkerProgress previous;
    std::string gpu_recovery;
    std::optional<bool> farming_pressure, idle_wait;
    auto admission = pool::WorkerAdmission::Accepting;
    try
    {
        while (selected())
        {
            auto const status = worker.status();
            auto const progress = worker.progress();
            auto const now = Clock::now();
            if (status.healthy_brokers || (!last_contact && (progress.accepted_members || progress.accepted_chunks))) last_contact = now;
            bool const lost = !status.healthy_brokers && last_contact.has_value();
            bool const screen = dashboard && dashboard->terminal.active();
            bool const lines = !output.quiet && !(screen && dashboard->terminal.owns_stdout());
            if (screen) dashboard->draw(identity, status, lost, previous, progress);
            if (lines && status.waiting_for_idle != idle_wait)
            {
                idle_wait = status.waiting_for_idle;
                if (idle_wait) std::cout << (*idle_wait ? "Waiting for idle CPU and offered GPU activity.\n" :
                    "Idle policy permits new work.\n") << std::flush;
            }
            if (lines && options.observe_farming && (healthy == UINT64_MAX || status.farming_pressure != farming_pressure))
            {
                farming_pressure = status.farming_pressure;
                std::cout << (!farming_pressure ? "Local lookup pressure is unknown without a recent eligible or slow completion.\n" :
                    *farming_pressure ? "Slow local farming lookups are holding new worker tasks.\n" :
                    "Local farming lookups are within the target.\n") << std::flush;
            }
            if (lines && gpu_recovery != status.gpu_recovery)
            {
                gpu_recovery = status.gpu_recovery;
                if (gpu_recovery.empty()) std::cout << "GPU generation is available again.\n";
                else std::cout << "GPU recovering: " << gpu_recovery << '\n';
                std::cout << std::flush;
            }
            bool const connection_changed = healthy != status.healthy_brokers || reported_loss != lost ||
                registration_conflict != status.registration_conflict || (status.healthy_brokers && admission != status.admission);
            if (lines && connection_changed &&
                (!lost || status.registration_conflict || now - *last_contact >= std::chrono::seconds(2)))
            {
                healthy = status.healthy_brokers; admission = status.admission; registration_conflict = status.registration_conflict;
                reported_loss = lost;
                if (registration_conflict)
                    std::cout << pos2gpu::compute_registration_conflict_help << '\n';
                else if (lost)
                {
                    std::cout << "Waiting to reconnect. A broker started by fill closes when its job ends.\n";
                    if (discover) std::cout << "Discovering available brokers for this pool and retrying known routes.\n";
                    else std::cout << "Retrying the configured broker addresses. If a new fill uses a different port, update the direct broker route.\n";
                    if (output.details() || status.accepted_tasks || progress.failed_tasks || !progress.sent_bytes)
                        std::cout << "If the broker should still be running, check its address, network and firewall settings.\n";
                }
                else if (!healthy)
                    std::cout << "Waiting for an authenticated broker connection. Check broker availability, network and firewall settings.\n";
                if (healthy)
                {
                    std::cout << "Registered with " << healthy << (healthy == 1 ? " broker" : " brokers");
                    if (admission == pool::WorkerAdmission::Accepting)
                        std::cout << "; accepting plotting work. Plotting hosts must also be able to reach this worker's port.\n";
                    else std::cout << "; worker admission is " << pool::admission_name(admission) << ".\n";
                }
                std::cout << std::flush;
            }
            if (lines) show_worker_progress(previous, progress, output.details() && !screen);
            else previous = progress;
            if (screen)
            {
                for (int tick = 0; tick < 5 && !worker_stopped(); ++tick)
                {
                    if (dashboard->terminal.keys())
                    {
                        if (!dashboard->terminal.active() && !worker_stopped()) std::cerr << "Lending continues. Press Ctrl-C to stop.\n";
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }
            else std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }
    catch (...) { worker.drain_and_stop(); throw; }
    worker.drain_and_stop();
    if (dashboard) dashboard->terminal.suspend();
    auto const final = worker.progress();
    if (dashboard && dashboard->terminal.owns_stdout())
        std::cout << "Worker stopped. Sent " << WorkerDashboard::work(final.sent_cpu_members + final.sent_gpu_members, final.sent_chunks)
            << ", " << final.sent_bytes << " result payload bytes.\n" << std::flush;
    else if (!output.quiet) show_worker_progress(previous, final, output.details());
    return 0;
}

#ifdef XCHPLOT2_GROUP_COMMANDS
using Lifetime = pool::WorkerLifetime;
struct JoinOptions
{
    fs::path directory = pool::pool_directory(), invitation;
    std::string selector, name;
    bool background = false, tui = false;
    group_grow::DashboardAppearanceOptions appearance;
    Settings settings, advanced;
    std::vector<std::string> brokers;
    ComputeOutputOptions output;
};

bool saved_setting(std::string const& key)
{
    return key == "--worker-port" || key == "--interface" || key == "--discovery" || key == "--join-policy";
}
WorkerOptions worker_options(std::vector<std::string> const& arguments)
{
    require(arguments.size() % 2 == 0, "incomplete saved worker arguments");
    WorkerOptions options;
    for (size_t i = 0; i < arguments.size(); i += 2) options.parse(arguments[i], arguments[i + 1]);
    options.validate(); return options;
}
void update_arguments(std::vector<std::string>& arguments, Settings const& changes, bool broker_changed)
{
    require(arguments.size() % 2 == 0, "incomplete saved worker arguments");
    std::map<std::string, std::vector<std::string>> values;
    auto append = [&](std::string const& key, std::string const& value) {
        auto& entries = values[key];
        if (key != "--broker") entries.clear(); // Only fallback broker routes repeat.
        entries.push_back(value);
    };
    for (size_t i = 0; i < arguments.size(); i += 2) append(arguments[i], arguments[i + 1]);
    auto const previous = values;
    if (broker_changed) values.erase("--broker");
    for (auto const& change : changes) values.erase(change.first);
    for (auto const& [key, value] : changes) append(key, value);
    if (values == previous) return; // Keep a running worker with an equivalent older argument list.
    arguments.clear();
    for (auto const& [key, entries] : values)
        for (auto const& value : entries) arguments.insert(arguments.end(), {key, value});
}
void stop_lending(pool::PoolIdentity& primary)
{
    if (primary.defaults.worker_lifetime == Lifetime::Stopped) return;
    auto stopped_defaults = primary.defaults;
    stopped_defaults.worker_lifetime = Lifetime::Stopped;
    pool::configure_pool(primary, stopped_defaults); primary.defaults = std::move(stopped_defaults);
}
bool current_worker_at(pool::PoolIdentity const& primary, pool::Endpoint endpoint)
{
    auto member = pool::saved_worker_pool(primary);
    auto tls = member.tls; tls.read_only_membership = true; tls.timeout_ms = 1000;
    endpoint.server_name = member.server_name;
    auto owns = [&](std::string const& host)
    {
        auto peer = endpoint; peer.host = host;
        try { return group_grow::WorkerService::remote_status(peer, tls).node_id == member.node_id; }
        catch (std::exception const&) { return false; }
    };
    if (endpoint.host == "::") return owns("::1") || owns("127.0.0.1");
    return owns(endpoint.host == "0.0.0.0" ? "127.0.0.1" : endpoint.host);
}
std::unique_ptr<pool::Listener> replacement_listener(pool::PoolIdentity const& primary, group_grow::WorkerConfig const& config)
{
    auto const previous = primary.defaults.worker_listener();
    auto const& wanted = config.listen;
    // Wildcards and hostnames can cover several sockets on the old port.
    // Wait for all of them before binding a replacement on that port.
    if (wanted.port && wanted.port == previous.port &&
        (wanted.host == previous.host || wanted.host == "::" || wanted.host == "0.0.0.0" || !pool::numeric_host(wanted.host))) return {};
    try { return group_grow::WorkerService::bind_listener(config); }
    catch (...)
    {
        // The configured port may have changed since the running worker started.
        if (!wanted.port || !current_worker_at(primary, wanted)) throw;
        return {};
    }
}
int leave_pool(JoinOptions const& options)
{
    auto primary = pool::load_pool(options.directory);
    if (!primary)
    {
        if (!options.output.quiet) std::cout << "This machine has no saved worker enrollment.\n";
        return 0;
    }
    auto command = pool::lock_worker_command(*primary);
    primary = pool::load_pool(options.directory);
    require(bool(primary), "worker enrollment changed");
    auto const selected = primary->worker_pool_id();
    if (!options.selector.empty() && pos2gpu::selected_worker_pool(*primary, options.selector).pool_id != selected)
    {
        if (!options.output.quiet) std::cout << "This machine is not lending to that pool.\n";
        return 0;
    }
    if (selected.empty())
    {
        if (!options.output.quiet) std::cout << "This machine has no saved worker selection.\n";
        return 0;
    }
    stop_lending(*primary);
    if (!options.output.quiet) std::cout << "Leaving pool " << selected << ". Finishing accepted tasks.\n" << std::flush;
    auto running = pool::lock_running_worker(*primary, true);
    int const result = pos2gpu::manage_compute_service(options.directory, "worker", "remove", options.output);
    if (result) std::cerr << "Automatic lending is disabled. Retry compute leave to remove the worker service.\n";
    else if (!options.output.quiet) std::cout << "Stopped lending. Pool credentials are saved.\n";
    return result;
}
int service_worker(JoinOptions const& options)
{
    pool::ServiceStart startup(options.directory, "worker", pool::ServiceStart::Role::Service);
    // Old generated units used 'compute worker --directory DIR'. Only an
    // unmanaged legacy profile or a background selection can start at login.
    try
    {
        auto primary = pool::load_pool(options.directory);
        require(bool(primary), "no saved worker enrollment; use compute join");
        auto running = pool::lock_running_worker(*primary, false);
        if (!running) { startup.failed("another worker is using this enrollment"); return 0; }
        primary = pool::load_pool(options.directory);
        require(bool(primary), "worker enrollment changed");
        if (primary->defaults.worker_lifetime != Lifetime::Legacy && primary->defaults.worker_lifetime != Lifetime::Background)
        {
            startup.failed("background lending is disabled; use compute join --background");
            return 0;
        }
        auto member = pool::saved_worker_pool(*primary);
        auto launch = worker_options(primary->defaults.worker_arguments);
        prepare_worker(launch, &primary->defaults, &member, member.defaults.broker);
        return offer_worker(std::move(launch), options.output, &*primary, &member, [&] { startup.ready(); });
    }
    catch (std::exception const& error) { startup.failed(error.what()); throw; }
}
int join_pool(JoinOptions options, bool restore_service_options = false)
{
    auto& changes = options.advanced;
    WorkerOptions direct;
    for (auto const& [key, value] : changes) direct.parse(key, value);
    auto const& tls = direct.config.tls;
    if (!tls.ca_file.empty() || !tls.cert_file.empty() || !tls.key_file.empty())
    {
        require(!options.background && options.invitation.empty() && options.selector.empty(),
            "explicit TLS credentials require a foreground worker with a direct broker and listener; use saved enrollment for --background");
        for (auto const& [key, value] : options.settings)
            if (key == "--discovery") require(value == "off" || value == "false", "automatic discovery requires saved enrollment");
            else direct.parse(key, value);
        for (auto const& broker : options.brokers) direct.parse("--broker", broker);
        prepare_worker(direct);
        std::optional<WorkerDashboard> dashboard;
        if (options.tui && !options.output.quiet) dashboard.emplace(options.appearance);
        return offer_worker(std::move(direct), options.output, nullptr, nullptr, {}, dashboard ? &*dashboard : nullptr);
    }
    bool const broker_changed = !options.brokers.empty();
    auto const route = broker_changed && options.brokers.front() != "auto" ? options.brokers.front() : "";
    bool const pick_pool = options.tui && options.invitation.empty() && route.empty();
    for (size_t i = 0; i < options.brokers.size(); ++i)
    {
        if (options.brokers[i] == "auto") require(options.brokers.size() == 1, "--broker auto cannot be combined with direct routes");
        else (void)pool::parse_endpoint(options.brokers[i]);
        if (i) changes.emplace_back("--broker", options.brokers[i]);
    }
    auto primary = pool::load_pool(options.directory);
    if (restore_service_options) require(bool(primary), "the worker service requires saved enrollment; use compute join");
    auto enrollment = primary ? primary->defaults : pool::ComputeDefaults{};
    enrollment.worker_pool.clear(); enrollment.worker_arguments.clear();
    enrollment.worker_lifetime = Lifetime::Stopped; enrollment.plotting_source = false;
    enrollment.broker = options.invitation.empty() ? route : "";
    if (!primary && options.background) enrollment.worker_port = 18445;
    enrollment = pos2gpu::configured_compute_defaults(enrollment, options.settings);
    bool const saved = primary && !primary->worker_pool_id().empty() && options.invitation.empty() &&
        !pick_pool && options.selector.empty() && route.empty();
    pool::PoolIdentity member;
    if (saved) member = pool::saved_worker_pool(*primary);
    if (!saved || broker_changed || !changes.empty() || !options.settings.empty())
    {
        // Check new settings before importing an enrollment or creating the
        // worker command locks. Recheck the current profile under the lock.
        auto arguments = primary && (primary->defaults.worker_lifetime != Lifetime::Stopped || restore_service_options) ?
            primary->defaults.worker_arguments : std::vector<std::string>{};
        update_arguments(arguments, changes, broker_changed || !saved);
        auto prospective = worker_options(arguments);
        prepare_worker(prospective, &enrollment, saved ? &member : nullptr, saved && !broker_changed ? member.defaults.broker : route);
    }
    if (!options.invitation.empty())
        member = pool::join_pool(options.invitation, options.directory, pool::JoinMode::AddPool, enrollment, options.selector);
    else if (!saved)
        member = pos2gpu::pair_compute_machine(options.directory, enrollment,
            options.name.empty() ? (primary ? primary->name : pool::machine_name()) : options.name,
            "worker", options.selector, pick_pool, options.appearance);
    if (!options.invitation.empty() && !options.output.quiet) std::cout << "Delete the transferred invitation copies after joining.\n";
    if (!primary) primary = pool::load_pool(options.directory);
    require(bool(primary), "worker enrollment is unavailable");
    auto command = pool::lock_worker_command(*primary);
    auto running = pool::lock_running_worker(*primary, false);
    primary = pool::load_pool(options.directory);
    auto current_member = pool::load_pool(member.directory);
    require(primary && current_member && current_member->pool_id == member.pool_id && current_member->node_id == member.node_id,
        "worker enrollment changed during pool selection");
    member = std::move(*current_member);
    auto const previous = primary->defaults.worker_lifetime;
    auto const lifetime = options.background ? Lifetime::Background : Lifetime::Foreground;
    auto local = pos2gpu::configured_compute_defaults(primary->defaults, options.settings);
    bool const same_pool = primary->worker_pool_id() == member.pool_id;
    for (size_t i = 0; i < options.brokers.size(); ++i)
    {
        auto const& address = options.brokers[i];
        if (address == "auto" || address == member.defaults.broker) continue;
        bool known = false;
        if (i && same_pool) for (size_t j = 0; j + 1 < local.worker_arguments.size(); j += 2)
            known = known || (local.worker_arguments[j] == "--broker" && local.worker_arguments[j + 1] == address);
        if (!known) pos2gpu::verify_compute_broker(member, address);
    }
    if (!same_pool || previous == Lifetime::Stopped)
        local.worker_pool = member.pool_id == primary->pool_id && !primary->local_fill_seed ? "" : member.pool_id;
    local.worker_lifetime = lifetime;
    if (previous == Lifetime::Stopped && !restore_service_options) local.worker_arguments.clear();
    update_arguments(local.worker_arguments, changes, broker_changed || !same_pool);
    auto launch = worker_options(local.worker_arguments);
    bool const new_route = broker_changed && route != member.defaults.broker;
    if (broker_changed && primary->pool_id == member.pool_id) local.broker = route;
    pool::validate_compute_defaults(local);
    prepare_worker(launch, &local, &member, broker_changed ? route : member.defaults.broker);

    bool const changed = local != primary->defaults || new_route;
    if (!changed && !running && !options.background)
    {
        if (!options.output.quiet) std::cout << "Already lending to pool " << member.pool_id << " in the foreground.\n";
        return 0;
    }
    bool const replacing = changed && !running;
    auto const original = primary->defaults, member_defaults = member.defaults;
    bool departed = false, installing = false;
    auto restore = [&]
    {
        departed = false;
        launch.listener.reset();
        if (installing)
        {
            stop_lending(*primary);
            auto const action = previous == Lifetime::Foreground ? "remove" : "stop";
            if (pos2gpu::manage_compute_service(options.directory, "worker", action, options.output))
                std::cerr << "Could not stop the failed worker service through its manager.\n";
        }
        if (member.pool_id != primary->pool_id && member.defaults != member_defaults)
            pool::configure_pool(member, member_defaults);
        pool::configure_pool(*primary, original); primary->defaults = original;
        if (previous == Lifetime::Background || previous == Lifetime::Legacy)
        {
            running.reset();
            if (pos2gpu::manage_compute_service(options.directory, "worker", "install", options.output))
                std::cerr << "Previous worker settings restored. Resume lending with xchplot2 compute service start --directory "
                    << pos2gpu::compute_shell_path(options.directory) << '\n';
        }
    };
    try
    {
        if (changed)
        {
            if (replacing) launch.listener = replacement_listener(*primary, launch.config);
            stop_lending(*primary); departed = replacing;
            if (!running)
            {
                if (!options.output.quiet) std::cout << "Finishing accepted tasks before changing the worker.\n" << std::flush;
                running = pool::lock_running_worker(*primary, true);
            }
            if (replacing && !launch.listener) launch.listener = group_grow::WorkerService::bind_listener(launch.config);
            if (options.background || previous == Lifetime::Background || previous == Lifetime::Legacy)
            {
                auto result = pos2gpu::manage_compute_service(options.directory, "worker", options.background ? "stop" : "remove", options.output);
                if (result) { if (departed) restore(); return result; }
            }
            if (new_route && member.pool_id != primary->pool_id)
            {
                auto before = member; member.defaults.broker = route;
                pool::configure_pool(before, member.defaults);
            }
            auto before = *primary; primary->defaults = std::move(local);
            pool::configure_pool(before, primary->defaults);
            if (primary->pool_id == member.pool_id) member = *primary;
        }
        if (options.background)
        {
            launch.listener.reset(); running.reset(); installing = true;
            auto const result = pos2gpu::manage_compute_service(options.directory, "worker", "install", options.output);
            if (result && departed)
            {
                restore();
                std::cerr << "Retry the same compute join --background command after correcting the startup error.\n";
            }
            else if (result) std::cerr << "Worker settings are saved. Retry with xchplot2 compute join --background --directory "
                << pos2gpu::compute_shell_path(options.directory) << '\n';
            else if (!options.output.quiet) std::cout << "Background worker configured for pool " << member.pool_id << ". Use compute status to check registration.\n";
            return result;
        }
        if (!departed) command.reset();
        std::optional<WorkerDashboard> dashboard;
        if (options.tui && !options.output.quiet) dashboard.emplace(options.appearance);
        for (;;)
        {
            if (!options.output.quiet) std::cout << "Lending to pool " << member.pool_id << " until Ctrl-C or compute leave.\n" << std::flush;
            offer_worker(std::move(launch), options.output, &*primary, &member, [&] { departed = false; command.reset(); },
                dashboard ? &*dashboard : nullptr);
            if (departed) { restore(); return 0; }
            if (worker_stopped() || pool::worker_selection_current(*primary)) break;
            // Let the replacing command finish. If its startup failed and it
            // restored this selection, this foreground process can serve again.
            running.reset();
            command = pool::lock_worker_command(*primary);
            if (!pool::worker_selection_current(*primary)) return 0;
            running = pool::lock_running_worker(*primary, false);
            if (!running) return 0;
            primary = pool::load_pool(options.directory);
            require(bool(primary), "worker enrollment changed");
            member = pool::saved_worker_pool(*primary);
            launch = worker_options(primary->defaults.worker_arguments);
            prepare_worker(launch, &primary->defaults, &member, member.defaults.broker);
            command.reset();
        }
    }
    catch (...)
    {
        if (departed) restore();
        else if (running && !command && !options.background) pool::finish_foreground_worker(*primary);
        throw;
    }
    pool::finish_foreground_worker(*primary);
    return 0;
}
#endif
} // namespace

#ifdef XCHPLOT2_GROUP_COMMANDS
int pos2gpu::set_worker_service(fs::path const& directory, bool install, ComputeOutputOptions const& output)
{
    JoinOptions options; options.directory = directory; options.output = output; options.background = true;
    return install ? join_pool(std::move(options), true) : leave_pool(options);
}
int pos2gpu::run_compute_worker(int argc, char** argv) try
{
    std::string_view const command = argv[0];
    if (command == "worker" && argc == 4 && std::string_view(argv[1]) == "--gpu-recovery-worker")
        return group_grow::run_worker_gpu_child(argv[2], argv[3]);
    JoinOptions options;
    for (int i = 1; i < argc; ++i)
    {
        std::string const key = argv[i];
        if (key == "--help" || key == "-h" || key == "--help-all") { help(command, key == "--help-all"); return 0; }
        if (options.output.parse(key)) continue;
        if (command == "join")
        {
            if (key == "--background" || key == "--no-background") { options.background = key == "--background"; continue; }
            if (key == "--tui" || key == "--no-tui") { options.tui = key == "--tui"; continue; }
            if (key == "--no-discovery") { options.settings.emplace_back("--discovery", "off"); continue; }
            if (!key.starts_with('-'))
            {
                require(options.invitation.empty() && !key.empty(), "compute join accepts one invitation file");
                options.invitation = fs::path(reinterpret_cast<char8_t const*>(key.c_str())); continue;
            }
        }
        require(i + 1 < argc, "missing value for " + key);
        std::string value = argv[++i];
        if (key == "--directory") options.directory = fs::path(reinterpret_cast<char8_t const*>(value.c_str()));
        else if ((command == "join" || command == "leave") && key == "--pool")
        { validate_compute_pool_selector(value); options.selector = value; }
        else if (command != "join") throw std::invalid_argument("unknown compute " + std::string(command) + " option: " + key);
        else if (group_grow::DashboardAppearanceOptions::accepts(key)) options.appearance.set(key, value);
        else if (key == "--invitation")
        {
            require(options.invitation.empty() && !value.empty(), "supply one invitation file");
            options.invitation = fs::path(reinterpret_cast<char8_t const*>(value.c_str()));
        }
        else if (key == "--name") options.name = std::move(value);
        else if (key == "--broker") options.brokers.push_back(std::move(value));
        else if (saved_setting(key)) options.settings.emplace_back(key, std::move(value));
        else
        {
            if (key == "--chia-root")
            {
                auto path = fs::absolute(fs::path(reinterpret_cast<char8_t const*>(value.c_str()))).u8string();
                value.assign(reinterpret_cast<char const*>(path.data()), path.size());
            }
            options.advanced.emplace_back(key, std::move(value));
        }
    }
    options.output.validate();
    if (command == "leave") return leave_pool(options);
    pool::require_pool_directory(options.directory);
    if (command == "run" || command == "worker") return service_worker(options);
    require(command == "join", "unknown compute worker command");
    return join_pool(std::move(options));
}
catch (std::exception const& error) { std::cerr << "compute " << argv[0] << ": " << error.what() << '\n'; return 1; }
#else
int main(int argc, char** argv) try
{
    if (argc == 8 && std::string_view(argv[1]) == "compute" && std::string_view(argv[2]) == "worker" &&
        std::string_view(argv[3]) == "--config" && std::string_view(argv[5]) == "--gpu-recovery-worker")
        return group_grow::run_worker_gpu_child(argv[6], argv[7]);
    if (argc == 4 && std::string_view(argv[1]) == "--gpu-recovery-worker") return group_grow::run_worker_gpu_child(argv[2], argv[3]);
    WorkerOptions options; ComputeOutputOptions output;
    for (int i = 1; i < argc; ++i)
    {
        std::string key = argv[i];
        if (key == "--help" || key == "-h" || key == "--help-all") { help({}, true); return 0; }
        if (output.parse(key)) continue;
        require(i + 1 < argc, "missing value for " + key);
        options.parse(key, argv[++i]);
    }
    output.validate(); prepare_worker(options); return offer_worker(std::move(options), output);
}
catch (std::exception const& error) { std::cerr << "compute worker: " << error.what() << '\n'; return 1; }
#endif
