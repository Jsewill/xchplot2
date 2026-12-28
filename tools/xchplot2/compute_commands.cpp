#include "group_commands.hpp"
#include "compute_output.hpp"
#include "firewall_options.hpp"
#include "size_options.hpp"
#include "compute_pairing.hpp"
#include "host/ShellArgument.hpp"
#include "host/Cancel.hpp"
#include "host/ComputeAddress.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputePool.hpp"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <thread>

namespace
{
namespace pool = group_grow::pool;
void require(bool value, std::string const& message)
{ if (!value) throw std::invalid_argument(message); }
uint64_t number(std::string const& text, std::string const& option)
{
    uint64_t value = 0; auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size(),
        option + " requires a nonnegative integer no greater than 18446744073709551615");
    return value;
}
bool enabled(std::string const& value)
{
    require(value == "on" || value == "off" || value == "true" || value == "false", "--discovery requires on or off");
    return value == "on" || value == "true";
}
} // namespace
std::string pos2gpu::compute_shell_path(std::filesystem::path const& path) { return shell_path(path); }
std::string pos2gpu::compute_profile_options(std::filesystem::path const& directory)
{
    return " --directory " + shell_path(group_grow::file_io::absolute_path(directory)) + compute_no_config;
}
pool::ComputeDefaults pos2gpu::configured_compute_defaults(pool::ComputeDefaults defaults,
    std::vector<std::pair<std::string, std::string>> const& settings)
{
    bool interfaces = false;
    auto const loopback = defaults.local_broker_host();
    for (auto const& [key, value] : settings)
    {
        if (key == "--broker") defaults.broker = value == "auto" ? "" : value;
        else if (key == "--interface")
        {
            if (!interfaces) { defaults.interfaces.clear(); interfaces = true; }
            if (value == "auto") defaults.interfaces.clear(); else defaults.interfaces.push_back(value);
        }
        else if (key == "--discovery") defaults.discovery = enabled(value);
        else if (key == "--broker-policy") defaults.broker_policy = pool::parse_pairing_policy(value);
        else if (key == "--join-policy") defaults.join_policy = pool::parse_pairing_policy(value);
        else if (key == "--broker-port" || key == "--worker-port")
        {
            auto const port = number(value, key);
            require(port <= UINT16_MAX && (port || key == "--worker-port"),
                key + " requires a port in 1..65535; only --worker-port accepts 0 for an available port");
            if (key == "--broker-port") defaults.broker_port = uint16_t(port);
            else defaults.worker_port = uint16_t(port);
        }
        else if (key == "--lend-when")
        {
            require(value == "available" || value == "idle", "--lend-when requires available or idle");
            defaults.idle_only = value == "idle";
        }
        else if (key == "--offer-cpus")
        { auto cpus = number(value, key); require(cpus <= 1024, "--offer-cpus must be between 0 and 1024; 0 selects an automatic limit"); defaults.cpus = uint32_t(cpus); }
        else if (key == "--offer-slots")
        { auto slots = number(value, key); require(slots <= 1024, "--offer-slots must be between 0 and 1024; 0 selects the default"); defaults.slots = uint32_t(slots); }
        else if (key == "--offer-ram") defaults.host_bytes = pos2gpu::compute_byte_size(value, key);
        else if (key == "--offer-vram") defaults.gpu_bytes = pos2gpu::compute_byte_size(value, key);
        else if (key == "--offer-backend")
        { require(value == "cpu" || value == "gpu" || value == "auto", "--offer-backend requires cpu, gpu or auto"); defaults.backend = value; }
        else if (key == "--max-brokers")
        { auto count = number(value, key); require(count && count <= 4096, "--max-brokers must be between 1 and 4096"); defaults.max_brokers = uint32_t(count); }
        else throw std::invalid_argument("unknown compute setting: " + key);
    }
    if (!loopback.empty() && std::none_of(settings.begin(), settings.end(), [](auto const& setting) { return setting.first == "--broker"; }))
        defaults.broker = pool::endpoint_text({loopback, defaults.broker_port});
    pool::validate_compute_defaults(defaults); return defaults;
}
int pos2gpu::manage_compute_service(std::filesystem::path const& directory, std::string const& role,
    std::string const& action, ComputeOutputOptions const& output, bool restart_installed)
{
    auto const path = directory.u8string();
    std::vector<std::string> values{"service", action, "--role", role, "--directory",
        std::string(reinterpret_cast<char const*>(path.data()), path.size())};
    if (output.quiet) values.push_back("--quiet");
    else if (output.verbose) values.push_back("--verbose");
    std::vector<char*> arguments;
    for (auto& value : values) arguments.push_back(value.data());
    return run_compute_service(int(arguments.size()), arguments.data(), false, restart_installed);
}
static std::optional<pool::Endpoint> running_broker_route(pool::PoolIdentity const& primary,
    pool::ComputeDefaults const& defaults, bool authenticate = true)
{
    // Recent services record their actual bind while holding the readiness
    // lock. Older processes can only be identified by probing both families.
    auto bound = pool::ServiceStart::running_broker(primary.directory);
    if (bound && !bound->matches(defaults)) return {};
    if (bound && !authenticate) return bound->endpoint;
    std::vector<pool::Endpoint> candidates = bound ? std::vector{bound->endpoint} :
        std::vector<pool::Endpoint>{{"127.0.0.1", defaults.broker_port}, {"::1", defaults.broker_port}};
    auto tls = primary.tls; tls.read_only_membership = true; tls.timeout_ms = 1000;
    auto const expected = pool::certificate_identity(tls.cert_file);
    for (auto& endpoint : candidates) try
    {
        endpoint.server_name = primary.server_name;
        pool::BrokerClient client(endpoint, tls, 1);
        std::string identity; (void)client.epoch(&identity);
        if (identity == expected) return endpoint;
    }
    catch (std::exception const&) {}
    return {};
}
int pos2gpu::start_compute_service(std::filesystem::path const& directory, std::string const& role,
    std::string const& action, bool show_retry, std::function<int()> const& start, bool legacy_broker,
    pool::PoolIdentity const* running_legacy)
{
    pool::ServiceStart startup(directory, role, pool::ServiceStart::Role::Controller, legacy_broker);
    auto retry = [&]
    {
        if (show_retry) std::cerr << "Retry with " << shell_program() << " compute service " << action << " --role " << role
            << compute_profile_options(directory) << '\n';
    };
    int result;
    try { result = start(); }
    catch (std::exception const& error) { std::cerr << "compute service: " << error.what() << '\n'; result = 1; }
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(45);
    do
    {
        if (auto outcome = startup.result())
        {
            if (!outcome->empty())
            {
                std::cerr << "The background " << role << " failed during startup: " << *outcome << '\n';
                result = 1;
            }
            if (result) retry();
            return result;
        }
        if (result) { retry(); return result; }
        if (running_legacy && running_broker_route(*running_legacy, running_legacy->defaults)) return 0;
        running_legacy = nullptr;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (!cancel_requested() && std::chrono::steady_clock::now() < until);
    auto const program = shell_program();
    std::cerr << "The background " << role << " did not confirm startup. Check " << program << " compute service status --role "
        << role << " --verbose" << compute_profile_options(directory)
        << "\nAfter upgrading an already running executable, use " << program << " compute service restart --role "
        << role << compute_profile_options(directory) << '\n';
    retry();
    return 1;
}
namespace
{
void show_worker_join(std::string const& selection, bool discovery, pool::Endpoint const& broker)
{
    auto const join = "  xchplot2 compute join " + selection;
    if (discovery)
        std::cout << join << "\nIf the worker cannot find this pool, connect directly\n";
    std::cout << join << " --broker ";
    if (pool::worker_route_host(broker.host))
        std::cout << pos2gpu::shell_argument(pool::endpoint_text(broker));
    else if (broker.port)
        std::cout << "HOST:" << broker.port << "\nReplace HOST with the broker address reachable from the worker.";
    else std::cout << "HOST:PORT\nUse the broker address and TCP port reachable from the worker.";
    std::cout << '\n';
}
void help(std::string_view command)
{
    std::cout << "Usage: " << pos2gpu::shell_program() << " compute " << command;
    if (command == "invite") std::cout << " FILE";
    if (command == "plotting add-pool") std::cout << " [ID]";
    if (command == "plotting remove-pool") std::cout << " [ID | --tui]";
    std::cout << " [OPTIONS]\n";
    if (command == "create")
        std::cout << "Create this machine's pool and start its broker in the background.\n"
                     "  --name NAME             set the discovery name when creating a new pool\n"
                     "  --start                 start the broker in the background (default)\n"
                     "  --no-start              create the pool for a per-job or manually managed broker\n";
    if (command == "invite")
        std::cout << "Create a private invitation for one machine. Transfer it privately.\n"
                     "  --name NAME             invited machine's display name (required)\n";
    if (command == "plotting add-pool")
        std::cout << "Use this pool's workers for plotting on this machine, including running pooled jobs.\n"
                     "  --broker HOST:PORT      direct route when LAN discovery is unavailable\n"
                     "  --invitation FILE       enroll using a private invitation\n"
                     "  --name NAME             this machine's name on the broker\n"
                     "  --interface NAME        network interface for discovery (repeatable)\n"
                     "  --discovery on|off      use LAN discovery for this pool\n";
    if (command == "plotting remove-pool")
        std::cout << "Stop assigning new plotting work to this pool. Accepted work finishes.\n";
    if (command.starts_with("plotting "))
        std::cout << "  --pool ID               select by full ID or unique prefix of four or more characters\n"
                     "  --tui                   choose the pool interactively\n" << group_grow::dashboard_appearance_help;
    if (command == "configure" || command == "create" || command == "plotting add-pool")
        std::cout << "  --join-policy MODE      minimum for enrollment: open (default), approve, code or invite\n";
    if (command == "configure" || command == "create")
        std::cout << "  --broker-policy MODE    enroll workers with open (default), approve, code or invite\n"
                     "  --broker-port N         broker TCP listener, default 18444\n"
                     "  --worker-port N         default worker TCP port (0 for automatic, join --listen takes precedence)\n"
                     "  --interface auto|NAME   LAN by default, repeat to select interfaces\n"
                     "  --discovery on|off      LAN advertising and discovery, default on\n"
                     "  --lend-when available|idle  when this machine may lend resources (default available)\n"
                     "  --offer-cpus N          CPU threads for local compute (0 for automatic)\n"
                     "  --offer-ram SIZE        RAM limit for local compute, e.g. 8G (0 for automatic)\n"
                     "  --offer-vram SIZE       GPU memory limit, e.g. 4G (0 for automatic)\n"
                     "  --offer-slots N         concurrent tasks (0 for the default)\n"
                     "  --offer-backend auto|cpu|gpu  local compute backend\n"
                     "  --max-brokers N         maximum worker registrations with brokers, default 128\n";
    if (command == "configure") std::cout << "  --broker auto|HOST:PORT  change the route to the selected pool\n"
        "  --pool ID               pool for --broker, defaults to the saved worker pool\n";
    std::cout << "  --directory DIR    saved compute setup directory\n";
    std::cout << pos2gpu::compute_output_help;
#ifdef _WIN32
    std::cout << "Default: %LOCALAPPDATA%\\xchplot2\\compute, or $XDG_CONFIG_HOME/xchplot2/compute when set.\n";
#else
    std::cout << "Default: $XDG_CONFIG_HOME/xchplot2/compute, or $HOME/.config/xchplot2/compute.\n";
#endif
}
} // namespace

int pos2gpu::run_compute_firewall(int argc, char** argv)
{
    try
    {
        auto directory = pool::pool_directory();
        std::string firewall, zone, role, interface;
        std::vector<pool::Endpoint> listeners;
#ifdef _WIN32
        firewall = "windows";
#endif
        std::vector<std::string> sources;
        std::optional<bool> discovery;
        ComputeOutputOptions output;
        for (int i = 1; i < argc; ++i)
        {
            std::string const key = argv[i];
            if (key == "--help" || key == "-h" || key == "--help-all")
            {
                std::cout << "Usage: " << shell_program() << " compute firewall --firewall firewalld|ufw|windows --from IP[/PREFIX] [OPTIONS]\n"
                    "Print firewall commands for review. No settings are changed. Windows defaults to PowerShell.\n"
                    "  --listen IP:PORT         exact private TCP listener, e.g. 192.168.1.20:18462. Repeat for more.\n"
                    "                           Use one private IP per --from. No saved pool or discovery needed.\n"
                    "  --from IP[/PREFIX]       permitted peer or subnet; repeat for more\n"
                    "  --role broker|worker|both  use saved ports instead of --listen. Default both.\n"
                    "  --zone NAME              required firewalld zone for the LAN interface\n"
                    "  --interface NAME         UFW interface or Windows interface alias; defaults to saved interfaces\n"
                    "  --discovery on|off       include UDP 5353; default from saved setup\n"
                    "  --directory DIR          saved compute setup directory\n"
                    << compute_output_help;
                return 0;
            }
            if (output.parse(key)) continue;
            require(i + 1 < argc, "missing value for " + key); std::string const value = argv[++i];
            if (key == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str()));
            else if (key == "--firewall") firewall = value;
            else if (key == "--listen") listeners.push_back(pool::parse_endpoint(value));
            else if (key == "--from") sources.push_back(value);
            else if (key == "--role") role = value;
            else if (key == "--zone") zone = value;
            else if (key == "--interface") interface = value;
            else if (key == "--discovery") discovery = enabled(value);
            else throw std::invalid_argument("unknown firewall option: " + key);
        }
        output.validate();
        require(firewall == "firewalld" || firewall == "ufw" || firewall == "windows", "--firewall requires firewalld, ufw or windows");
        require(listeners.empty() || (role.empty() && !discovery.value_or(false)),
            "use --listen for specific TCP ports or --role and --discovery for a saved pool");
        if (role.empty()) role = "both";
        require(role == "broker" || role == "worker" || role == "both", "--role requires broker, worker or both");
        require(!sources.empty(), "--from requires a permitted peer address or subnet");
        require(firewall != "firewalld" || (pool::identifier(zone, 64) && interface.empty()),
            "firewalld requires --zone NAME; select the zone assigned to the LAN interface");
        require(firewall != "ufw" || (zone.empty() && (interface.empty() || pool::identifier(interface, 64))),
            "ufw accepts --interface NAME, not --zone");
        require(firewall != "windows" || zone.empty(), "Windows Firewall uses --interface, not --zone");
        for (auto const& source : sources) validate_firewall_source(source);
        struct Port { uint16_t number; std::string protocol; pool::ListenerAddress bind; };
        std::vector<Port> ports;
        std::vector<std::string> interfaces;
        if (!listeners.empty())
        {
            for (auto const& listener : listeners)
            {
                require(pool::private_route_address(listener.host),
                    "--listen needs this computer's private IP and TCP port, for example 192.168.1.20:18462");
                for (auto const& source : sources)
                    require(pool::private_route_address(source) && (listener.host.find(':') == listener.host.npos) == (source.find(':') == source.npos),
                        "with --listen, give a private device IP of the same address family for each --from");
                ports.push_back({listener.port, "tcp", {listener.host, {}}});
            }
        }
        else
        {
            auto identity = pool::load_pool(directory);
            require(bool(identity), "no saved pool here. Use --listen IP:PORT for the current phone, farm, worker or broker address");
            auto const& defaults = identity->defaults;
            if (role != "worker") ports.push_back({defaults.broker_port, "tcp", {}});
            if (role != "broker")
            {
                // An ordinary join from stopped starts with fresh launch arguments.
                auto const worker = defaults.worker_lifetime == pool::WorkerLifetime::Stopped ?
                    pool::Endpoint{"::", defaults.worker_port} : defaults.worker_listener();
                require(worker.port, "worker port is automatic; use --listen IP:PORT for this session or save a fixed port with compute configure --worker-port 18445 and restart the worker");
                for (auto address : pool::listener_addresses(worker, std::chrono::steady_clock::now() + std::chrono::seconds(5)))
                    ports.push_back({worker.port, "tcp", std::move(address)});
            }
            if (discovery.value_or(defaults.discovery)) ports.push_back({5353, "udp", {}});
            interfaces = defaults.interfaces;
        }
        if (!interface.empty()) interfaces = {interface};
#ifdef _WIN32
        if (firewall == "windows" && interface.empty())
            for (auto& saved : interfaces) saved = pool::windows_firewall_alias(saved);
#endif
        if (interfaces.empty()) interfaces.emplace_back();
        if (firewall == "ufw") for (auto const& selected : interfaces)
            require(selected.empty() || pool::identifier(selected, 64), "saved interface cannot be rendered as a Linux firewall command");
        if (firewall == "windows") for (auto const& selected : interfaces)
            require(valid_windows_firewall_interface(selected),
                "Windows Firewall requires an exact interface alias without wildcard characters");
        bool printed = false;
        for (auto const& source : sources) for (auto const& [port, protocol, bind] : ports)
        {
            bool const ipv6 = source.find(':') != source.npos;
            // The compute listener expands the IPv6 wildcard to both families.
            if (!bind.host.empty() && bind.host != "::" && ipv6 != (bind.host.find(':') != bind.host.npos)) continue;
            auto const destination = bind.host == "::" || bind.host == "0.0.0.0" ? std::string{} : bind.host;
            auto selected_interfaces = interfaces;
            if (!bind.interface_name.empty() && firewall != "firewalld")
            {
                if (!interfaces.front().empty() && std::find(interfaces.begin(), interfaces.end(), bind.interface_name) == interfaces.end()) continue;
                selected_interfaces = {bind.interface_name};
                require(firewall == "ufw" ? pool::identifier(bind.interface_name, 64) : valid_windows_firewall_interface(bind.interface_name),
                    "cannot render the worker listener interface as a firewall command");
            }
            if (!printed && !output.quiet) std::cout << (firewall == "windows" ? "# Run in an elevated PowerShell on this machine.\n" :
                "# Run these commands on this machine to allow the specified peers.\n");
            printed = true;
            if (firewall == "firewalld")
            {
                std::string const rule = "rule family=\"" + std::string(ipv6 ? "ipv6" : "ipv4") + "\" source address=\"" + source +
                    (destination.empty() ? "" : "\" destination address=\"" + destination) + "\" port port=\"" + std::to_string(port) +
                    "\" protocol=\"" + protocol + "\" accept";
                std::cout << "sudo firewall-cmd --zone=" << zone << " --add-rich-rule='" << rule << "'\n";
                if (listeners.empty())
                    std::cout << "sudo firewall-cmd --zone=" << zone << " --permanent --add-rich-rule='" << rule << "'\n";
                else if (!output.quiet)
                    std::cout << "# Remove after use: sudo firewall-cmd --zone=" << zone << " --remove-rich-rule='" << rule << "'\n";
            }
            else if (firewall == "windows") for (auto const& selected : selected_interfaces)
            {
                auto const name = "xchplot2-" + destination + "-" + std::to_string(port) + "-" + source;
                std::cout << "New-NetFirewallRule";
                if (!listeners.empty()) std::cout << " -Name '" << name << "'";
                std::cout << " -DisplayName 'xchplot2 " << protocol << " " << port
                    << "' -Direction Inbound -Action Allow -Profile Any -Protocol " << protocol << " -LocalPort "
                    << port << " -RemoteAddress '" << source << "'";
                if (!destination.empty()) std::cout << " -LocalAddress '" << destination << "'";
                if (!selected.empty()) std::cout << " -InterfaceAlias " << powershell_literal(selected);
                std::cout << '\n';
                if (!listeners.empty() && !output.quiet)
                    std::cout << "# Remove after use: Remove-NetFirewallRule -Name '" << name << "'\n";
            }
            else for (auto const& selected : selected_interfaces)
            {
                std::string const rule = "allow in" + (selected.empty() ? std::string{} : " on " + selected) +
                    " proto " + protocol + " from " + source + " to " + (destination.empty() ? "any" : destination) +
                    " port " + std::to_string(port);
                std::cout << "sudo ufw " << rule << '\n';
                if (!listeners.empty() && !output.quiet)
                    std::cout << "# Remove after use: sudo ufw delete " << rule << '\n';
            }
        }
        require(printed, "no saved listener matches the selected peer address family and interface");
        return 0;
    }
    catch (std::exception const& error) { std::cerr << "compute firewall: " << error.what() << '\n'; return 1; }
}

int pos2gpu::run_compute_pool_command(int argc, char** argv)
{
    try
    {
        std::string command = argv[0];
        int first = 1;
        if (command == "plotting")
        {
            if (argc < 2 || std::string_view(argv[1]).starts_with('-'))
            {
                std::cout << "Usage: " << shell_program() << " compute plotting add-pool|remove-pool [ID] [OPTIONS]\n"
                    "Select the pools that can supply workers to this machine's plotting jobs.\n";
                return argc > 1 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h" ||
                    std::string_view(argv[1]) == "--help-all") ? 0 : 1;
            }
            command += ' '; command += argv[first++];
        }
        bool const add = command == "plotting add-pool", remove = command == "plotting remove-pool";
        bool const create = command == "create", configure = command == "configure";
        require(create || configure || add || remove || command == "invite", "unknown compute command; use compute --help");
        auto directory = pool::pool_directory();
        std::string name = create || add ? pool::machine_name() : "", selector;
        std::filesystem::path file;
        bool tui = false, start = true, name_set = false;
        group_grow::DashboardAppearanceOptions appearance;
        std::vector<std::pair<std::string, std::string>> settings;
        ComputeOutputOptions output;
        auto select = [&](std::string const& value)
        {
            require(selector.empty(), "supply one pool ID"); validate_compute_pool_selector(value); selector = value;
        };
        for (int i = first; i < argc; ++i)
        {
            std::string key = argv[i];
            if (key == "--help" || key == "-h" || key == "--help-all") { help(command); return 0; }
            if (output.parse(key)) continue;
            if (create && (key == "--start" || key == "--no-start")) { start = key == "--start"; continue; }
            if ((add || remove) && (key == "--tui" || key == "--no-tui")) { tui = key == "--tui"; continue; }
            if (!key.starts_with('-'))
            {
                if (add || remove) { select(key); continue; }
                require(command == "invite" && file.empty(), "unexpected argument: " + key);
                file = std::filesystem::path(reinterpret_cast<char8_t const*>(key.c_str())); continue;
            }
            require(i + 1 < argc, "missing value for " + key); std::string value = argv[++i];
            if ((add || remove) && group_grow::DashboardAppearanceOptions::accepts(key)) appearance.set(key, value);
            else if (key == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str()));
            else if (key == "--name" && (create || add || command == "invite")) { name = value; name_set = true; }
            else if (key == "--invitation" && add)
            { require(!value.empty() && file.empty(), "supply one invitation"); file = std::filesystem::path(reinterpret_cast<char8_t const*>(value.c_str())); }
            else if (key == "--pool" && (configure || add || remove)) select(value);
            else
            {
                require(configure || (create && key != "--broker") ||
                    (add && (key == "--broker" || key == "--interface" || key == "--join-policy" || key == "--discovery")),
                    "unknown option: " + key + "; use compute " + command + " --help");
                settings.emplace_back(std::move(key), std::move(value));
            }
        }
        output.validate();
        pool::require_pool_directory(directory);
        bool const broker_selected = std::any_of(settings.begin(), settings.end(), [](auto const& setting) { return setting.first == "--broker"; });
        auto identity = pool::load_pool(directory);
        if (create)
        {
            require(!identity || identity->can_invite, "this directory is enrolled with another broker; use a separate --directory to create a pool");
            auto defaults = configured_compute_defaults(identity ? identity->defaults : pool::ComputeDefaults{}, settings);
            auto const existing = identity.has_value();
            if (!identity)
            {
                identity = pool::open_or_create_pool(directory, name, false);
                require(identity->can_invite, "this directory is enrolled with another broker; use a separate --directory to create a pool");
                defaults = configured_compute_defaults(identity->defaults, settings);
            }
            require(!name_set || name == identity->name, "--name must match the saved name (" + identity->name +
                "). Omit --name to reuse this pool or choose a separate --directory for a new pool");
            defaults.plotting_source = identity->defaults.plotting_source;
            bool const restart = start && existing && (defaults.broker_port != identity->defaults.broker_port ||
                defaults.interfaces != identity->defaults.interfaces || defaults.discovery != identity->defaults.discovery ||
                !running_broker_route(*identity, defaults, false));
            if (defaults != identity->defaults) pool::configure_pool(*identity, defaults);
            std::cout << (existing ? "Pool " : "Created pool ") << identity->pool_id << " (" << identity->name << ").\n";
            if (!start) return 0;
            auto result = manage_compute_service(directory, "broker", "install", output, restart);
            if (!result)
            {
                auto address = running_broker_route(*identity, defaults);
                if (!address)
                {
                    std::cerr << "Cannot authenticate this machine's broker on TCP port " << defaults.broker_port << ".\n";
                    result = 1;
                }
                else pool::configure_local_broker(*identity, {*address, defaults.discovery, defaults.interfaces}, true);
            }
            if (result) std::cerr << "Pool settings are saved. Retry broker startup with " << shell_program()
                << " compute create" << compute_profile_options(directory) << '\n';
            else if (!output.quiet)
            {
                std::cout << "Broker TCP port " << defaults.broker_port << ".\n";
                if (!defaults.discovery || defaults.broker_policy == pool::PairingPolicy::Invite)
                {
                    std::cout << "Create a private invitation on this machine for each new worker.\n  "
                              << shell_program() << " compute invite FILE --name NAME";
                    if (directory != pool::pool_directory()) std::cout << " --directory " << compute_shell_path(identity->directory);
                    std::cout << "\nTransfer FILE privately to the worker, then run there\n";
                    show_worker_join("FILE", defaults.discovery, {"", defaults.broker_port});
                    std::cout << "For a worker already enrolled in this pool, replace FILE with --pool " << identity->pool_id << '\n';
                }
                else
                {
                    std::cout << "On a worker, run\n";
                    show_worker_join("--pool " + identity->pool_id, true, {"", defaults.broker_port});
                }
            }
            return result;
        }
        if (add)
        {
            require(!tui || (file.empty() && !broker_selected && selector.empty()), "--tui chooses a pool; omit the pool ID, direct broker and invitation");
            require(file.empty() || selector.empty(), "select a pool by invitation or ID");
            pool::ComputeDefaults initial;
            if (identity)
            {
                initial.interfaces = identity->defaults.interfaces; initial.join_policy = identity->defaults.join_policy;
                initial.discovery = identity->defaults.discovery;
            }
            initial = configured_compute_defaults(initial, settings);
            // An invitation authenticates the enrollment offline. Select the
            // source and save a newly supplied direct route only after checking it.
            initial.plotting_source = file.empty();
            if (!file.empty()) initial.broker.clear();
            auto member = file.empty() ? pair_compute_machine(directory, initial, name, pool::PoolPicker::Plot, selector, tui, appearance) :
                pool::join_pool(file, directory, pool::JoinMode::AddPool, initial);
            auto defaults = configured_compute_defaults(member.defaults, settings);
            if (!defaults.broker.empty() && defaults.broker != member.defaults.broker)
                verify_compute_broker(member, defaults.broker);
            if (defaults != member.defaults) pool::configure_pool(member, defaults);
            pool::set_plotting_source(identity ? *identity : member, member, true);
            std::cout << "Using pool " << member.pool_id << " for plotting on this machine.\n";
            if (!file.empty() && !output.quiet) std::cout << "Delete the transferred invitation copies after enrollment.\n";
            return 0;
        }
        require(bool(identity), "shared compute is not configured; use compute create, compute join or compute plotting add-pool");
        if (remove)
        {
            require(!tui || selector.empty(), "--tui chooses the pool to remove; omit the pool ID");
            if (tui)
            {
                auto const saved = saved_compute_pools(directory);
                require(std::any_of(saved.begin(), saved.end(), [](auto const& value) { return value.defaults.plotting_source; }),
                    "this machine has no plotting pools to remove");
                selector = pick_compute_pool(nullptr, saved, identity->defaults.join_policy, {}, pool::PoolPicker::Remove, appearance).id;
            }
            require(!selector.empty(), "choose a plotting pool with an ID or --tui");
            auto member = selected_worker_pool(*identity, selector);
            pool::set_plotting_source(*identity, member, false);
            std::cout << "Removed pool " << member.pool_id << " from plotting on this machine. Accepted work can finish.\n";
            return 0;
        }
        if (command == "invite")
        {
            require(!file.empty() && !name.empty(), "compute invite requires FILE and --name NAME");
            pool::invite_pool(*identity, file, name);
            std::cout << "Created a private invitation for " << name << ". Transfer it privately to that machine, then run there\n";
            auto const& defaults = identity->defaults;
            show_worker_join(compute_shell_path(file.filename()), defaults.discovery,
                defaults.broker.empty() ? pool::Endpoint{} : pool::parse_endpoint(defaults.broker));
        }
        else if (command == "configure")
        {
            require(!settings.empty(), "compute configure needs at least one setting");
            require(selector.empty() || broker_selected, "--pool selects the saved route to change with --broker");
            auto report_worker_port = [&](pool::ComputeDefaults const& defaults) {
                if (output.quiet || defaults.worker_lifetime == pool::WorkerLifetime::Stopped ||
                    std::none_of(settings.begin(), settings.end(), [](auto const& setting) { return setting.first == "--worker-port"; })) return;
                auto const listener = defaults.worker_listener();
                if (listener.port != defaults.worker_port)
                    std::cout << "The saved worker listener " << pool::endpoint_text(listener)
                              << " takes precedence. To use the configured port, run compute leave and then rejoin with the default listener.\n";
            };
            if (broker_selected)
            {
                auto member = selected_worker_pool(*identity, selector);
                if (member.pool_id != identity->pool_id)
                {
                    std::vector<std::pair<std::string, std::string>> route;
                    for (auto const& setting : settings) if (setting.first == "--broker") route.push_back(setting);
                    std::erase_if(settings, [](auto const& setting) { return setting.first == "--broker"; });
                    auto member_defaults = configured_compute_defaults(member.defaults, route);
                    auto machine_defaults = configured_compute_defaults(identity->defaults, settings);
                    if (machine_defaults != identity->defaults) pool::configure_pool(*identity, machine_defaults);
                    if (member_defaults != member.defaults) pool::configure_pool(member, member_defaults);
                    std::cout << "Saved broker route for pool " << member.pool_id << ".\n";
                    report_worker_port(machine_defaults);
                    return 0;
                }
            }
            auto defaults = configured_compute_defaults(identity->defaults, settings);
            pool::configure_pool(*identity, defaults); std::cout << "Saved compute defaults for " << identity->name << ".\n";
            report_worker_port(defaults);
        }
        return 0;
    }
    catch (std::exception const& error) { std::cerr << "compute: " << error.what() << '\n'; return 1; }
}
