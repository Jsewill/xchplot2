// Control-only broker for shared compute.
#include "host/ComputePool.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeDiscovery.hpp"
#include "compute_output.hpp"
#include "runtime_options.hpp"
#include <charconv>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <string_view>

#ifdef XCHPLOT2_GROUP_COMMANDS
#include "group_commands.hpp"
#include "host/Cancel.hpp"
#include "host/ComputeSession.hpp"
#include "host/ShellArgument.hpp"
#endif

namespace
{
#ifdef XCHPLOT2_GROUP_COMMANDS
bool broker_stopped() noexcept { return pos2gpu::cancel_requested(); }
#else
std::atomic<bool> stopping{false};
static_assert(std::atomic<bool>::is_always_lock_free);
void stop(int) { stopping.store(true, std::memory_order_relaxed); }
bool broker_stopped() noexcept { return stopping.load(std::memory_order_relaxed); }
#endif
unsigned number(std::string_view value, std::string const& option)
{
    unsigned result = 0;
    auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || !result)
        throw std::runtime_error(option + " requires a positive integer");
    return result;
}
void help(bool all)
{
#ifndef XCHPLOT2_GROUP_COMMANDS
    all = true;
#endif
    std::cout <<
        "Schedule shared compute tasks for plotting jobs\n"
#ifdef XCHPLOT2_GROUP_COMMANDS
        "Usage: " << pos2gpu::shell_program() << " compute broker [OPTIONS]\n"
        "  --directory DIR      saved compute setup directory\n"
        "  --listen HOST:PORT   override the saved broker port (default 18444)\n"
        "  --interface NAME     sharing/discovery interface; repeat for more\n"
        "  --discovery on|off   LAN advertising, default from saved setup\n"
        "  --pairing on|off     accept enrollment requests, defaults to LAN advertising setting\n"
        "  --broker-policy MODE set saved minimum: open (default), approve, code or invite\n"
#else
        "Usage: xchplot2_compute_broker --listen HOST:PORT --tls-ca FILE --tls-cert FILE --tls-key FILE [OPTIONS]\n"
        "  --interface NAME     sharing interface; repeat for more\n"
#endif
        ;
    if (all) std::cout <<
        "  --tls-ca FILE --tls-cert FILE --tls-key FILE  explicit credentials\n"
        "  --timeout-ms N       socket/TLS/frame deadline, default 5000\n"
        "  --lease-ms N         renewable compute lease duration, default 120000\n"
        "  --worker-ms N        worker registration expiry, default 30000\n"
        "  --control-threads N  control request handlers, default 4\n"
        "  --max-connections N  active and idle control channels, default 128\n"
        "  --idle-ms N          idle control channel timeout, default 30000\n"
        "  --owner-share ID:N   relative service share for a stable owner ID\n"
        "  --max-workers N      registered workers, default 128\n"
        "  --max-owners N       plotting job owners, default 128\n"
        "  --max-tasks N        queued, active, and recent task records, default 4096\n"
        "  --phase-timing on|off  show worker choices, resource limits and expected delivery times\n"
        "Work and pool control require a trusted client certificate. Restarting invalidates existing task assignments.\n";
    else std::cout << "Use --help-all for TLS, scheduling and connection limits.\n";
    std::cout << pos2gpu::compute_output_help;
}
int run_broker(int argc, char** argv, std::optional<group_grow::pool::ServiceStart>& startup)
{
    group_grow::pool::BrokerOptions options; options.tls.timeout_ms = 5000; options.tls.max_frame_bytes = 65536;
    std::filesystem::path directory; std::vector<std::string> interfaces;
    bool discover = true, discovery_set = false, interfaces_set = false;
#ifdef XCHPLOT2_GROUP_COMMANDS
    bool managed = false;
#endif
    std::optional<bool> pairing;
    std::optional<group_grow::pool::PairingPolicy> broker_policy;
    pos2gpu::ComputeOutputOptions output;
    for (int i = 1; i < argc; ++i)
    {
        std::string const key = argv[i];
        if (key == "--help" || key == "-h" || key == "--help-all") { help(key == "--help-all"); return 0; }
        if (output.parse(key)) continue;
#ifdef XCHPLOT2_GROUP_COMMANDS
        if (key == "--service") { managed = true; continue; }
#endif
        if (key == "--no-discovery") { discover = false; discovery_set = true; continue; }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
        std::string const value = argv[++i];
        if (key == "--listen") options.listen = group_grow::pool::parse_endpoint(value);
        else if (key == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str()));
        else if (key == "--interface")
        {
            interfaces_set = true;
            if (value == "auto") interfaces.clear(); else interfaces.push_back(value);
        }
        else if (key == "--discovery")
        {
            if (value != "on" && value != "off" && value != "true" && value != "false") throw std::runtime_error("--discovery requires on or off");
            discover = value == "on" || value == "true"; discovery_set = true;
        }
        else if (key == "--pairing")
        {
            if (value != "on" && value != "off") throw std::runtime_error("--pairing requires on or off");
            pairing = value == "on";
        }
        else if (key == "--broker-policy") broker_policy = group_grow::pool::parse_pairing_policy(value);
        else if (key == "--tls-ca") options.tls.ca_file = value;
        else if (key == "--tls-cert") options.tls.cert_file = value;
        else if (key == "--tls-key") options.tls.key_file = value;
        else if (key == "--timeout-ms") options.tls.timeout_ms = number(value, key);
        else if (key == "--lease-ms") options.lease_ms = number(value, key);
        else if (key == "--worker-ms") options.worker_ms = number(value, key);
        else if (key == "--control-threads") options.control_threads = number(value, key);
        else if (key == "--max-connections") options.max_connections = number(value, key);
        else if (key == "--idle-ms") options.idle_ms = number(value, key);
        else if (key == "--owner-share")
        {
            auto const separator = value.rfind(':');
            if (separator == std::string::npos || !separator) throw std::runtime_error("--owner-share requires ID:N");
            auto const id = value.substr(0, separator), share = value.substr(separator + 1);
            if (!options.owner_shares.emplace(id, number(share, key)).second) throw std::runtime_error("duplicate owner share: " + id);
        }
        else if (key == "--max-workers") options.max_workers = number(value, key);
        else if (key == "--max-owners") options.max_owners = number(value, key);
        else if (key == "--max-tasks") options.max_tasks = number(value, key);
        else if (key == "--phase-timing") pos2gpu::set_plot_runtime_option(key, value);
        else throw std::runtime_error("unknown option: " + key);
    }
    output.validate();
    std::optional<group_grow::pool::PoolIdentity> identity;
#ifdef XCHPLOT2_GROUP_COMMANDS
    if (managed && directory.empty()) throw std::runtime_error("the broker service needs --directory DIR with saved enrollment");
    if (managed || (!directory.empty() && group_grow::pool::ServiceStart::legacy_broker_requested(directory)))
        startup.emplace(directory, "broker", group_grow::pool::ServiceStart::Role::Service, !managed);
    if (options.tls.ca_file.empty() && options.tls.cert_file.empty() && options.tls.key_file.empty())
        identity = group_grow::pool::load_pool(directory.empty() ? group_grow::pool::pool_directory() : directory);
    if (managed && !identity) throw std::runtime_error("the broker service needs saved enrollment; use compute create");
#endif
    if (identity)
    {
        options.tls.ca_file = identity->tls.ca_file; options.tls.cert_file = identity->tls.cert_file; options.tls.key_file = identity->tls.key_file;
        options.tls.membership_directory = identity->tls.membership_directory;
        if (options.listen.host.empty()) options.listen = {"::", identity->defaults.broker_port};
        if (!interfaces_set) interfaces = identity->defaults.interfaces;
        if (!discovery_set) discover = identity->defaults.discovery;
    }
    else if (discovery_set && discover)
        throw std::runtime_error("LAN discovery needs saved pool membership; use compute create on the broker host or compute join on a worker");
    if (identity || interfaces_set) options.tls.share_on(interfaces);
    if (options.listen.host.empty() || !options.listen.port)
        throw std::runtime_error("broker needs saved pool membership, or --listen and explicit TLS credentials");
#ifndef XCHPLOT2_GROUP_COMMANDS
#ifdef _WIN32
    if (std::signal(SIGINT, stop) == SIG_ERR || std::signal(SIGTERM, stop) == SIG_ERR)
#else
    struct sigaction action{}; action.sa_handler = stop; sigemptyset(&action.sa_mask);
    if (sigaction(SIGINT, &action, nullptr) || sigaction(SIGTERM, &action, nullptr))
#endif
        throw std::runtime_error("cannot install broker shutdown handlers");
#endif
    if (broker_stopped()) return 0;
    if (output.details())
        std::cerr << "Broker limits: " << options.max_workers << " workers, " << options.max_owners << " owners, "
            << options.max_tasks << " task records; lease " << options.lease_ms << " ms\n";
    if ((pairing.value_or(false) || broker_policy) && !identity) throw std::runtime_error("pairing requires a saved pool enrollment");
    bool const allow_pairing = identity && pairing.value_or(discover || broker_policy.has_value());
    options.tls.pairing_listener = allow_pairing;
    group_grow::pool::BrokerServer server(std::move(options)); auto const endpoint = server.endpoint();
    if (broker_policy) group_grow::pool::configure_broker_policy(*identity, *broker_policy);
    std::shared_ptr<group_grow::pool::ComputeDiscovery> discovery;
    if (identity && discover)
    {
        group_grow::pool::DiscoveryOptions announcement; announcement.pool_id = identity->pool_id; announcement.node_id = identity->node_id;
        announcement.name = identity->name; announcement.server_name = identity->server_name; announcement.interfaces = interfaces;
        announcement.role = "broker"; announcement.listeners = server.bound_endpoints(); announcement.pairing = allow_pairing;
        if (allow_pairing) announcement.broker_policy = [member = *identity] { return group_grow::pool::saved_broker_policy(member); };
        discovery = std::make_shared<group_grow::pool::ComputeDiscovery>(std::move(announcement));
        if (discovery->status() != "LAN discovery active") std::cerr << discovery->status() << '\n';
    }
#ifdef XCHPLOT2_GROUP_COMMANDS
    std::jthread relays;
    if (allow_pairing && identity->can_invite)
    {
        std::vector<group_grow::pool::Endpoint> direct;
        if (!identity->defaults.broker.empty())
        {
            auto route = group_grow::pool::parse_endpoint(identity->defaults.broker);
            auto const bound = server.bound_endpoints();
            bool const local = route.host == "127.0.0.1" || route.host == "::1" || route.host == "localhost" ||
                route.host == endpoint.host || route.host == endpoint.server_name ||
                std::any_of(bound.begin(), bound.end(), [&](auto const& listener) { return route.host == listener.host; });
            if (!local || route.port != endpoint.port) direct.push_back(std::move(route));
        }
        relays = pos2gpu::PoolPairings::serve_relays(*identity, discovery, std::move(direct));
    }
#endif
    if (!output.quiet)
    {
        std::cout << "Network-compute broker listening on " << group_grow::pool::endpoint_text(endpoint) << '\n';
        if (allow_pairing) std::cout << "Enrollment policy: " << group_grow::pool::pairing_policy_name(group_grow::pool::saved_broker_policy(*identity)) << '\n';
        std::cout << std::flush;
    }
    server.serve_until(broker_stopped, [&]
    {
        if (!startup) return;
        group_grow::pool::BrokerListener listener{server.local_endpoint(), discover, interfaces};
        if (identity && identity->can_invite) group_grow::pool::configure_local_broker(*identity, listener, false);
        startup->ready(std::move(listener));
    });
    return 0;
}
} // namespace
#ifdef XCHPLOT2_GROUP_COMMANDS
int pos2gpu::run_compute_broker(int argc, char** argv)
#else
int main(int argc, char** argv)
#endif
{
    std::optional<group_grow::pool::ServiceStart> startup;
    try { return run_broker(argc, argv, startup); }
    catch (std::exception const& error)
    {
        if (startup) startup->failed(error.what());
        std::cerr << "compute broker: " << error.what() << '\n'; return 1;
    }
}
