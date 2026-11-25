#include "compute_pairing.hpp"
#include "compute_output.hpp"
#include "host/ComputeDiscovery.hpp"
#include "host/ComputeSession.hpp"
#include "host/Json.hpp"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <map>
#include <thread>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace pos2gpu
{
namespace
{
namespace pool = group_grow::pool;
using Clock = std::chrono::steady_clock;
void require(bool ok, std::string const& message) { if (!ok) throw std::runtime_error(message); }
bool terminal_input()
{
#ifdef _WIN32
    return ::_isatty(::_fileno(stdin)) && ::_isatty(::_fileno(stderr));
#else
    return ::isatty(STDIN_FILENO) && ::isatty(STDERR_FILENO);
#endif
}
struct Candidate { std::string id, name; std::vector<pool::Endpoint> routes; };
Candidate choose(pool::ComputeDefaults const& defaults, std::string const& selector)
{
    require(selector.empty() || (selector.size() >= 4 && selector.size() <= 64 && selector.find_first_not_of("0123456789abcdef") == selector.npos),
        "--pool requires a full pool ID or a unique prefix of at least four hexadecimal characters");
    if (!defaults.broker.empty()) return {selector.size() == 64 ? selector : "", defaults.broker, {pool::parse_endpoint(defaults.broker)}};
    require(defaults.discovery, "LAN discovery is off; select a pairing broker with --broker HOST:PORT");
    pool::DiscoveryOptions options; options.interfaces = defaults.interfaces; pool::ComputeDiscovery browse(std::move(options));
    require(browse.status() == "LAN discovery active", browse.status() + ". Select a pairing broker with --broker HOST:PORT.");
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::map<std::string, Candidate> groups;
    for (auto const& service : browse.services())
    {
        if (!service.pairing || !service.pool_id.starts_with(selector)) continue;
        auto& candidate = groups[service.pool_id]; candidate.id = service.pool_id;
        if (candidate.name.empty()) candidate.name = service.name;
        if (std::find(candidate.routes.begin(), candidate.routes.end(), service.endpoint) == candidate.routes.end()) candidate.routes.push_back(service.endpoint);
    }
    require(!groups.empty(), "No matching pool advertised pairing. On the pool creator run xchplot2 compute setup. Check the network interface and UDP 5353, or select a broker with --broker HOST:PORT. A private invitation also works.");
    if (groups.size() == 1) return std::move(groups.begin()->second);
    unsigned number = 0; std::cerr << "Choose a compute pool\n";
    for (auto const& [id, candidate] : groups)
        std::cerr << "  " << ++number << ". " << candidate.name << "  " << id.substr(0, 12) << "  " << pool::endpoint_text(candidate.routes.front()) << '\n';
    require(terminal_input(), "several pools are available; repeat with --pool ID from the list");
    std::cerr << "Pool number (Enter to cancel): " << std::flush;
    std::string line; std::getline(std::cin, line); auto parsed = std::from_chars(line.data(), line.data() + line.size(), number);
    require(parsed.ec == std::errc{} && parsed.ptr == line.data() + line.size() && number && number <= groups.size(), "pool selection cancelled");
    return std::move(std::next(groups.begin(), number - 1)->second);
}
std::string canonical_code(std::string text)
{
    std::erase(text, '-');
    for (auto& c : text) if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
    return text;
}
}
pool::PoolIdentity pair_compute_machine(std::filesystem::path const& directory, pool::ComputeDefaults const& defaults,
    std::string const& name, std::string const& purpose, std::string const& selector)
{
    auto target = choose(defaults, selector);
    auto deadline = Clock::now() + std::chrono::minutes(5);
    pool::Channel channel; std::string error;
    pool::Endpoint selected;
    for (auto const& route : target.routes)
    {
        try { channel = pool::Channel::connect_pairing(route, target.id, deadline); selected = route; break; }
        catch (std::exception const& e) { error = e.what(); }
    }
    require(bool(channel), "Cannot pair with " + target.name + ". " + error +
        ". Check the broker's TCP port and pairing setting, or use a private invitation.");
    auto id = channel.pairing_pool();
    require(id.starts_with(selector), "the direct broker belongs to a different pool from --pool");
    if (auto existing = pool::load_pool(directory))
    {
        if (existing->pool_id == id) return *existing;
        require(purpose == "plotter", "this worker already has an enrollment");
        if (auto member = pool::load_pool(directory / ("pool-" + id)))
        { require(member->pool_id == id, "saved enrollment belongs to another pool"); return *member; }
    }
    auto applicant = pool::prepare_pairing(directory, id, name, purpose);
    bool announced = false;
    pool::Writer query(pool::pairing_query_limit); query.string(applicant.ticket); query.bytes(applicant.request.encoded);
    auto acknowledge = [&]
    {
        // A lost acknowledgement only retains the receipt until its expiry.
        try
        {
            auto ack = pool::Channel::connect_pairing(selected, id, Clock::now() + std::chrono::milliseconds(750));
            pool::Writer message(80); message.string(applicant.ticket); message.bytes({});
            ack.send(pool::Message::Pairing, message.data()); (void)ack.receive();
        }
        catch (std::exception const&) {}
    };
    while (Clock::now() < deadline)
    {
        auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        if (uint64_t(now) >= applicant.request.expires) break;
        try
        {
            if (!channel) channel = pool::Channel::connect_pairing(selected, id, deadline);
            channel.send(pool::Message::Pairing, query.data());
            auto frame = channel.receive(); pool::Reader response(frame.payload); auto state = pool::PairingReply(response.u8());
            if (state == pool::PairingReply::Error) throw std::runtime_error(response.string(240));
            if (state == pool::PairingReply::Decided)
            {
                auto decision = response.bytes(pool::pairing_decision_limit), policy = response.bytes(pool::policy_limit); response.finish();
                try
                {
                    auto member = pool::finish_pairing(applicant, directory, purpose == "worker" ? pool::JoinMode::Reuse : pool::JoinMode::AddPool,
                        defaults, channel.pairing_authority(), decision, policy);
                    acknowledge(); return member;
                }
                catch (pool::PairingDeclined const&) { acknowledge(); throw; }
            }
            require(state == pool::PairingReply::Pending, "unknown pairing reply"); response.finish();
            if (!announced)
            {
                std::cerr << "Pairing " << name << " with " << target.name << " (pool " << id.substr(0, 12) << ")\n"
                    << "Request " << applicant.request.reference << "\nPairing code: " << applicant.code
                    << "\nOn the pool creator enter this code in the plotting dashboard (a) or run\n"
                    << "  xchplot2 compute approve " << applicant.code << "\nWaiting for approval. The code expires in "
                    << applicant.request.expires - uint64_t(now) << " seconds.\n" << std::flush;
                announced = true;
            }
        }
        catch (pool::TransientTransport const& e) { error = e.what(); }
        channel.close(); std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    throw std::runtime_error("pairing expired; run the command again to request a new code" + (error.empty() ? "" : ". " + error));
}
int run_compute_approval(int argc, char** argv) try
{
    ComputeOutputOptions output; std::string code;
    bool const approve = std::string_view(argv[0]) == "approve";
    bool json = false;
    auto directory = pool::pool_directory(); std::vector<pool::Endpoint> brokers;
    for (int i = 1; i < argc; ++i)
    {
        std::string option = argv[i];
        if (option == "--help" || option == "-h" || option == "--help-all")
        {
            std::cout << "Usage: xchplot2 compute " << argv[0] << (approve ? " [CODE]" : " [REQUEST]")
                << " [--broker HOST:PORT] [--directory DIR] [--json]\n"
                "List pending machines on the pool creator. Approve with the code from the requesting machine. Decline with its request ID.\n"; return 0;
        }
        if (output.parse(option)) continue;
        if (option == "--json" || option == "--no-json") { json = option == "--json"; continue; }
        if (!option.starts_with('-') && code.empty()) { code = canonical_code(option); continue; }
        require(i + 1 < argc, "missing value for " + option); auto value = argv[++i];
        if (option == "--broker") brokers.push_back(pool::parse_endpoint(value));
        else if (option == "--directory") directory = std::filesystem::path(reinterpret_cast<char8_t const*>(value));
        else throw std::invalid_argument("unknown approval option: " + option);
    }
    output.validate();
    require(code.empty() || code.size() == 16 || (!approve && code.size() == 12), "use the complete pairing code to approve or the listed request ID to decline");
    auto member = pool::load_pool(directory); require(bool(member) && member->can_invite, "run this command on the machine that created the pool");
    bool browse = brokers.empty(); PoolPairings authority(*member, std::move(brokers), browse);
    if (authority.browsing()) std::this_thread::sleep_for(std::chrono::seconds(2));
    auto pending = authority.pending(Clock::now() + std::chrono::seconds(3));
    if (code.empty())
    {
        if (json) std::cout << "{\"pending\":[";
        for (size_t i = 0; i < pending.size(); ++i)
        {
            auto const& req = pending[i].request;
            if (json)
            {
                if (i) std::cout << ',';
                std::cout << "{\"request\":"; write_json_string(std::cout, req.reference); std::cout << ",\"name\":"; write_json_string(std::cout, req.name);
                std::cout << ",\"purpose\":"; write_json_string(std::cout, req.purpose); std::cout << ",\"expires\":" << req.expires << '}';
            }
            else std::cout << req.reference << "  " << req.name << "  " << req.purpose << '\n';
        }
        if (json) { std::cout << "],\"diagnostic\":"; write_json_string(std::cout, authority.diagnostic()); std::cout << "}\n"; }
        else
        {
            if (pending.empty()) std::cout << "No pending machines. On the helper run xchplot2 compute worker.\n";
            else std::cout << "Use xchplot2 compute approve CODE with the requesting machine's code, or xchplot2 compute deny REQUEST with its listed ID.\n";
            if (!authority.diagnostic().empty()) std::cerr << authority.diagnostic() << '\n';
        }
        return 0;
    }
    auto matches = [&](auto const& entry) { return pool::matches_pairing_code(entry.request, code) ||
        (!approve && canonical_code(entry.request.reference) == code); };
    auto found = std::find_if(pending.begin(), pending.end(), matches);
    require(found != pending.end(), "no pending request matches. Check the code on the requesting machine. " + authority.diagnostic());
    require(std::count_if(pending.begin(), pending.end(), matches) == 1, "several requests match; start pairing again");
    authority.decide(*found, approve, code);
    if (json) std::cout << "{\"approved\":" << (approve ? "true" : "false") << "}\n";
    else std::cout << (approve ? "Approved " : "Declined ") << found->request.name << ".\n";
    return 0;
}
catch (std::exception const& e) { std::cerr << "compute pairing: " << e.what() << '\n'; return 1; }
} // namespace pos2gpu
