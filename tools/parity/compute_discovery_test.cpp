#include "host/ComputeDiscovery.hpp"
#include "host/ComputeAddress.hpp"
#include "host/ComputePool.hpp"
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include "compute_pool_fixture.hpp"
#include <algorithm>
#include <chrono>
#include <future>
#include <iostream>
#include <thread>

using namespace group_grow::pool;
namespace
{
enum class Records { both, srv, txt };
// Send an independent DNS-SD response, without an announcer refreshing its
// lease. Loopback's subnet supplies separate source routes for one instance.
void response(std::string const& source, std::string const& pool, std::string const& instance,
    uint32_t ttl = 1, int hops = 255, uint16_t source_port = 5353, Records records = Records::both)
{
    std::vector<uint8_t> bytes{0, 0, 0x84, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    auto word = [&](uint16_t value) { bytes.push_back(uint8_t(value >> 8)); bytes.push_back(uint8_t(value)); };
    auto name = [&](std::string const& value)
    {
        size_t begin = 0;
        while (begin < value.size())
        {
            auto end = value.find('.', begin); if (end == value.npos) end = value.size();
            bytes.push_back(uint8_t(end - begin));
            bytes.insert(bytes.end(), value.begin() + begin, value.begin() + end); begin = end + 1;
        }
        bytes.push_back(0);
    };
    auto record = [&](uint16_t type, uint16_t size)
    { ++bytes[7]; name(instance); word(type); word(1); word(uint16_t(ttl >> 16)); word(uint16_t(ttl)); word(size); };
    if (records != Records::txt)
    {
        std::string const target = "xchplot2-test.local.";
        record(33, uint16_t(6 + target.size() + 1)); word(0); word(0); word(18447); name(target);
    }
    if (records != Records::srv)
    {
        std::string const pool_field = "pool=" + pool, version_field = "version=" + std::to_string(protocol_version),
            name_field = "name=route test";
        record(16, uint16_t(pool_field.size() + version_field.size() + name_field.size() + 3));
        for (auto const& field : {pool_field, version_field, name_field})
        { bytes.push_back(uint8_t(field.size())); bytes.insert(bytes.end(), field.begin(), field.end()); }
    }
    auto fd = ::socket(AF_INET, SOCK_DGRAM, 0);
#ifdef _WIN32
    if (fd == INVALID_SOCKET) throw std::runtime_error("cannot create discovery fixture socket");
    struct Close { SOCKET fd; ~Close() { ::closesocket(fd); } } close{fd};
    auto option = [&](int key, auto const& value)
    { return ::setsockopt(fd, IPPROTO_IP, key, reinterpret_cast<char const*>(&value), int(sizeof(value))); };
    int yes = 1; ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<char const*>(&yes), sizeof(yes));
#else
    if (fd < 0) throw std::runtime_error("cannot create discovery fixture socket");
    struct Close { int fd; ~Close() { ::close(fd); } } close{fd};
    int yes = 1; ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    auto option = [&](int key, auto const& value)
    { return ::setsockopt(fd, IPPROTO_IP, key, &value, sizeof(value)); };
#endif
    sockaddr_in local{}; local.sin_family = AF_INET; local.sin_port = htons(source_port);
    ::inet_pton(AF_INET, source.c_str(), &local.sin_addr);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&local), sizeof(local)) ||
        option(IP_MULTICAST_IF, local.sin_addr) || option(IP_MULTICAST_TTL, hops))
        throw std::runtime_error("cannot bind discovery fixture route");
    sockaddr_in group{}; group.sin_family = AF_INET; group.sin_port = htons(5353);
    ::inet_pton(AF_INET, "224.0.0.251", &group.sin_addr);
#ifdef _WIN32
    if (::sendto(fd, reinterpret_cast<char const*>(bytes.data()), int(bytes.size()), 0,
        reinterpret_cast<sockaddr*>(&group), sizeof(group)) != int(bytes.size()))
#else
    if (::sendto(fd, bytes.data(), bytes.size(), 0, reinterpret_cast<sockaddr*>(&group), sizeof(group)) != ssize_t(bytes.size()))
#endif
        throw std::runtime_error("cannot send discovery fixture response");
}
}
template <typename F> void eventually(F&& condition, char const* message)
{
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!condition())
    {
        if (std::chrono::steady_clock::now() >= until) throw std::runtime_error(message);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}
int main()
{
    try
    {
        for (auto host : {"192.168.4.25", "orchard.local", "fd00::19", "2001:db8::123", "::ffff:10.1.2.3"})
            if (!worker_route_host(host)) throw std::runtime_error("worker setup discarded a usable broker address");
        for (auto host : {"localhost", "LOCALHOST.", "0.0.0.0", "127.7.5.2", "127.1", "0x7f000001", "::", "::1",
                          "::ffff:127.0.0.1", "fe80::2%3", "fe80::2", "224.0.0.1", "host name", "farm..", "auto;echo"})
            if (worker_route_host(host)) throw std::runtime_error("worker setup copied a local or invalid broker address");
        DiscoveryOptions options; options.pool_id = random_token(); options.node_id = random_token().substr(0, 32);
        auto const enrolled_pool = options.pool_id;
        options.name = "test storage"; options.server_name = "pool.local"; options.interfaces = {"lo"};
        {
            pool_test::Directory directory;
            auto ca = pool_test::issue(directory.path, "ca");
            auto node = pool_test::issue(directory.path, "broker", &ca);
            auto tls = pool_test::tls(ca, node);
            tls.share_on({"lo"});
            Listener listener({"localhost", 0}, tls);
#ifdef _WIN32
            DWORD index = 0;
            auto const alias = windows_firewall_alias("lo");
            if (::GetBestInterface(htonl(INADDR_LOOPBACK), &index) != NO_ERROR || !index ||
                windows_firewall_alias(std::to_string(index)) != alias || windows_firewall_alias(alias) != alias)
                throw std::runtime_error("Windows firewall rules lost the saved loopback adapter alias or interface index");
#endif
            auto bound = listener.bound_endpoints();
            for (auto const& route : bound)
            {
                if (!numeric_host(route.host) || route.port != listener.endpoint().port || route.server_name != "localhost")
                    throw std::runtime_error("hostname listener lost its bound route or certificate name");
                auto accept = std::async(std::launch::async, [&] { return listener.accept(1500); });
                auto peer = Channel::connect(route, tls);
                if (!accept.get()) throw std::runtime_error("hostname listener rejected its bound route");
            }
            ComputeDiscovery browser(options);
            auto named = options; named.role = "broker"; named.listeners = bound;
            ComputeDiscovery announcer(named);
            eventually([&] { return !browser.brokers().empty(); }, "hostname broker was not discovered over loopback");
            for (auto const& route : browser.brokers())
                if (std::none_of(bound.begin(), bound.end(), [&](auto const& local) { return local.host == route.host && local.port == route.port; }))
                    throw std::runtime_error("hostname broker advertised an unbound route");
            if (bound.size() > 1)
            {
                Listener occupied({bound.front().host, 0}, tls);
                Listener partial({"localhost", occupied.endpoint().port}, tls);
                for (auto const& route : partial.bound_endpoints())
                    if (route.host == occupied.endpoint().host || route.port != occupied.endpoint().port)
                        throw std::runtime_error("hostname listener reported an occupied address");
                for (auto const& busy : bound)
                {
                    bool const busy_ipv6 = busy.host.find(':') != std::string::npos;
                    auto other = std::find_if(bound.begin(), bound.end(), [&](auto const& route)
                    { return (route.host.find(':') != std::string::npos) != busy_ipv6; });
                    if (other == bound.end()) continue;
                    Listener blocker({busy.host, 0}, tls);
                    auto const port = blocker.endpoint().port;
                    Listener wildcard({"::", port}, tls);
                    if (wildcard.bound_endpoints() != std::vector<Endpoint>{{busy_ipv6 ? "0.0.0.0" : "::", port}})
                        throw std::runtime_error("wildcard listener lost an available family or reported an occupied family");
                    auto const local = wildcard.route_address(blocker.endpoint(), std::chrono::steady_clock::now() + std::chrono::seconds(1));
                    if (local != other->host) throw std::runtime_error("worker route used the occupied address family");
                    auto accept = std::async(std::launch::async, [&] { return wildcard.accept(1500); });
                    auto peer = Channel::connect({other->host, port, other->server_name}, tls);
                    if (!accept.get()) throw std::runtime_error("single-family wildcard rejected its available route");
                }
            }
        }
        auto inspection = options;
        inspection.browse_workers = true;
        ComputeDiscovery browser(inspection);
        if (browser.status() != "LAN discovery active") throw std::runtime_error(browser.status());
        options.role = "broker"; options.listeners = {{"127.0.0.1", 18444}};
        auto first = std::make_unique<ComputeDiscovery>(options);
        eventually([&] { return browser.brokers().size() == 1; }, "broker was not discovered over loopback multicast");
        auto endpoint = browser.brokers().front();
        if (endpoint.host != "127.0.0.1" || endpoint.port != 18444 || endpoint.server_name != "pool.local")
            throw std::runtime_error("discovery changed the route or trusted TLS name");
        options.listeners.front().port = 18445;
        auto second = std::make_unique<ComputeDiscovery>(options);
        eventually([&] { return browser.brokers().size() == 2; }, "concurrent brokers on one machine collided");
        options.pool_id = random_token(); options.listeners.front().port = 18446; options.pairing = true;
        options.broker_policy = [] { return PairingPolicy::Code; };
        ComputeDiscovery other_pool(options);
        DiscoveryOptions public_options; public_options.interfaces = {"lo"};
        ComputeDiscovery public_browser(public_options);
        auto paid = public_options;
        paid.market_network = "simulator";
        ComputeDiscovery market(paid);
        paid.market_network = "testnet11";
        ComputeDiscovery different_network(paid);
        paid.market_network = "simulator";
        paid.name = "local sellers";
        paid.role = "market";
        paid.pool_id = random_token();
        paid.node_id = paid.pool_id.substr(0, 32);
        paid.listeners = {{"127.0.0.1", 18460}};
        ComputeDiscovery listing(paid);
        eventually([&] {
            auto const entries = market.services();
            return entries.size() == 1 && entries[0].name == paid.name && entries[0].pool_id == paid.pool_id &&
                entries[0].role == "market" && entries[0].endpoint.port == 18460 && !entries[0].pairing;
        }, "paid discovery must show only the selected market");
        if (!different_network.services().empty() || !market.pools().empty())
            throw std::runtime_error("paid discovery crossed networks or appeared as a volunteer pool");
        eventually([&]
        {
            bool enrolled = false, other = false;
            for (auto const& service : public_browser.services())
            {
                if (service.role != "broker" || !service.endpoint.server_name.empty())
                    throw std::runtime_error("public discovery supplied a trusted route");
                enrolled |= service.pool_id == enrolled_pool && service.endpoint.port == 18445 && !service.pairing;
                other |= service.pool_id == options.pool_id && service.endpoint.port == 18446 && service.pairing &&
                    service.policy == PairingPolicy::Code;
            }
            return enrolled && other;
        }, "public discovery did not find both independent pools");
        eventually([&] {
            auto const advertised = other_pool.announcement(), closed = second->announcement();
            return advertised && advertised->pool_id == options.pool_id && advertised->endpoint.host == "127.0.0.1" &&
                advertised->endpoint.port == 18446 && advertised->pairing && advertised->policy == PairingPolicy::Code &&
                closed && closed->pool_id == enrolled_pool && !closed->pairing && !public_browser.announcement();
        }, "displayed pool identity, listener or consent differs from the actual announcement");
        auto inventory = public_browser.pools();
        auto choices = pool_choices(inventory, {}, PairingPolicy::Invite);
        for (auto const& id : {enrolled_pool, options.pool_id})
            if (std::count_if(choices.begin(), choices.end(), [&](auto const& p) { return p.id == id; }) != 1)
                throw std::runtime_error("public discovery did not provide one choice for each advertised test pool");
        if (std::any_of(choices.begin(), choices.end(), [](auto const& p) { return p.selectable(); }))
            throw std::runtime_error("a private-invitation minimum allowed a first-time join");
        auto announced = std::find_if(choices.begin(), choices.end(), [&](auto const& p) { return p.id == options.pool_id; });
        if (announced == choices.end() || !announced->advertised() || announced->broker_policy != "code" || announced->join_policy != "invite")
            throw std::runtime_error("chooser confused the broker's announced policy with the local enrollment minimum");
        AdvertisedPool mixed;
        Endpoint first_route{"127.0.0.1", 2001}, second_route{"127.0.0.1", 2002}, unseen{"127.0.0.1", 2003};
        mixed.brokers[{"First pool", "first broker"}] = {{first_route}, true, PairingPolicy::Open};
        mixed.brokers[{"Second pool", "second broker"}] = {{second_route}, true, PairingPolicy::Code};
        PoolChoice display;
        if (!mixed.describe(display, PairingPolicy::Open) || display.name != "First pool" ||
            display.endpoint != endpoint_text(first_route) || display.broker_policy != "varies by broker" ||
            !mixed.describe(display, PairingPolicy::Open, &second_route) || display.name != "Second pool" ||
            display.endpoint != endpoint_text(second_route) || display.broker_policy != "code" ||
            mixed.describe(display, PairingPolicy::Open, &unseen))
            throw std::runtime_error("announced pool name or enrollment policy belonged to a different selected route");
        PoolIdentity member; member.pool_id = enrolled_pool; member.defaults.plotting_source = true;
        auto saved = pool_choices(inventory, std::span(&member, 1), PairingPolicy::Invite);
        auto selected = std::find_if(saved.begin(), saved.end(), [&](auto const& p) { return p.id == enrolled_pool; });
        if (selected == saved.end() || !selected->enrolled || !selected->worker_default || !selected->plotting_source || !selected->selectable())
            throw std::runtime_error("a private advertised pool hid a usable saved enrollment");
        member.defaults.fill_only = true;
        auto ordinary = pool_choices({}, std::span(&member, 1));
        auto other_job = pool_choices({}, std::span(&member, 1), PairingPolicy::Invite, false);
        if (ordinary.front().advertised() || !ordinary.front().plotting_source || !ordinary.front().fill_only || other_job.front().plotting_source ||
            !other_job.front().fill_only || !other_job.front().selectable())
            throw std::runtime_error("a fill-only selection must allow withdrawal during fills and promotion during other jobs");
        if (!public_browser.brokers().empty()) throw std::runtime_error("public announcements entered authenticated broker selection");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        if (browser.brokers().size() != 2) throw std::runtime_error("discovery included a foreign pool");
        first.reset();
        eventually([&] { return browser.brokers().size() == 1 && browser.brokers().front().port == 18445; },
            "departing broker was not removed");
        second.reset(); eventually([&] { return browser.brokers().empty(); }, "last broker remained after goodbye");
        auto const route_instance = "route-" + options.node_id + "._xchplot2-broker._tcp.local.";
        response("127.0.0.2", options.pool_id, route_instance, 30);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        if (!browser.brokers().empty()) throw std::runtime_error("discovery included a foreign packet pool");
        response("127.0.0.4", enrolled_pool, route_instance, 30, 254);
        response("127.0.0.5", enrolled_pool, route_instance, 30, 255, 15353);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        if (!browser.brokers().empty()) throw std::runtime_error("discovery accepted a routed or wrong-port response");
        response("127.0.0.2", enrolled_pool, route_instance);
        response("127.0.0.3", enrolled_pool, route_instance);
        eventually([&] { return browser.brokers().size() == 2; }, "alternate routes for one broker were discarded");
        for (auto const& route : browser.brokers())
            if ((route.host != "127.0.0.2" && route.host != "127.0.0.3") || route.server_name != "pool.local")
                throw std::runtime_error("alternate route changed the trusted TLS name");
        eventually([&] { return browser.brokers().empty(); }, "silent broker advertisements did not expire");
        // A job waiting to join should see a broker even when the status
        // browser's shared table is full of worker announcements.
        inspection.browse_workers = false;
        ComputeDiscovery joining(inspection);
        auto const worker_instance = "route-" + options.node_id + "._xchplot2-worker._tcp.local.";
        unsigned serial = 0;
        eventually([&] {
            if (browser.omitted_routes().workers) return true;
            for (unsigned i = 0; i < 8; ++i)
                response("127.0.0.2", enrolled_pool, std::to_string(serial++) + worker_instance);
            return false;
        }, "discovery did not report omitted workers");
        if (browser.services().size() > 128 || browser.omitted_routes().brokers)
            throw std::runtime_error("worker overflow grew the table or reported a missing broker");
        response("127.0.0.2", options.pool_id, route_instance);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (browser.omitted_routes().brokers) throw std::runtime_error("a foreign pool made broker discovery partial");
        eventually([&] {
            if (browser.omitted_routes().brokers && !joining.brokers().empty()) return true;
            response("127.0.0.2", enrolled_pool, std::to_string(serial++) + route_instance);
            return false;
        }, "discovery did not report a broker omitted by a full worker table");
        if (joining.omitted_routes().workers || joining.omitted_routes().brokers ||
            std::ranges::any_of(joining.services(), [](auto const& peer) { return peer.role != "broker"; }))
            throw std::runtime_error("worker announcements displaced a broker during enrollment");
        eventually([&] {
            auto const omitted = browser.omitted_routes();
            return !omitted.workers && !omitted.brokers;
        }, "expired advertisements kept discovery partial");
        // A public browser lists every pool. Saved pools must retain split
        // responses across the same burst and still admit a new broker.
        response("127.0.0.2", enrolled_pool, route_instance, 30, 255, 5353, Records::srv);
        response("127.0.0.3", enrolled_pool, route_instance, 30, 255, 5353, Records::txt);
        eventually([&] {
            if (public_browser.omitted_routes().brokers) return true;
            for (unsigned i = 0; i < 8; ++i)
                response("127.0.0.2", options.pool_id, std::to_string(serial++) + route_instance, 30);
            return false;
        }, "public discovery did not report a full broker table");
        if (public_browser.services().size() > 128 || !joining.brokers().empty() || !browser.brokers().empty())
            throw std::runtime_error("foreign brokers exceeded the table bound or entered a saved pool");
        response("127.0.0.2", enrolled_pool, route_instance, 30, 255, 5353, Records::txt);
        response("127.0.0.3", enrolled_pool, route_instance, 30, 255, 5353, Records::srv);
        response("127.0.0.4", enrolled_pool, "new-" + route_instance, 30);
        eventually([&] { return joining.brokers().size() == 3 && browser.brokers().size() == 3; },
            "foreign pools displaced an enrolled broker or split responses were discarded");
        if (joining.omitted_routes().brokers || browser.omitted_routes().brokers)
            throw std::runtime_error("foreign pools made enrolled broker discovery partial");
        std::cout << "LAN discovery, concurrent brokers, pool filtering, alternate routes and expiry passed\n";
        return 0;
    }
    catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
