#include "compute_pairing.hpp"
#include "group_commands.hpp"
#include "compute_output.hpp"
#include "host/Cancel.hpp"
#include "host/ComputeDiscovery.hpp"
#include "host/ComputePool.hpp"
#include "host/ComputeSession.hpp"
#include "host/GroupDashboard.hpp"
#include "host/Json.hpp"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <map>
#include <thread>
#ifdef _WIN32
#include "windows_pool_input.hpp"
#include <io.h>
#else
#include <cerrno>
#include <poll.h>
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
#ifndef _WIN32
std::string pool_number_input()
{
    std::string line;
    pollfd input{STDIN_FILENO, POLLIN, 0};
    while (!cancel_requested())
    {
        int const ready = ::poll(&input, 1, 100);
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        require(ready > 0, "cannot read pool selection");
        char c;
        auto const count = ::read(STDIN_FILENO, &c, 1);
        if (count < 0 && errno == EINTR) continue;
        require(count >= 0, "cannot read pool selection");
        if (!count || c == '\n') break;
        line.push_back(c);
    }
    require(!cancel_requested(), "pool selection cancelled");
    return line;
}
#endif
struct Candidate { std::string id, name; std::vector<pool::Endpoint> routes; };
std::vector<pool::PoolChoice> matching_pools(pool::AdvertisedPools const& advertised, std::span<pool::PoolIdentity const> saved,
    pool::PairingPolicy minimum, std::string const& selector)
{
    auto rows = pool::pool_choices(advertised, saved, minimum);
    std::erase_if(rows, [&](auto const& row) { return !row.id.starts_with(selector); });
    return rows;
}
Candidate choose(pool::ComputeDefaults const& defaults, std::string const& selector, std::span<pool::PoolIdentity const> saved, bool tui, pool::PoolPicker mode,
    group_grow::DashboardAppearanceOptions& appearance)
{
    if (!tui && !selector.empty())
    {
        auto matches = [&](auto const& member) { return member.pool_id.starts_with(selector); };
        require(std::count_if(saved.begin(), saved.end(), matches) <= 1, "ambiguous --pool ID; supply a longer prefix");
        auto member = std::find_if(saved.begin(), saved.end(), matches);
        if (member != saved.end() && (member->pool_id == selector || !defaults.broker.empty()))
            return {member->pool_id, member->name, {}};
    }
    if (!defaults.broker.empty())
    {
        if (selector.empty())
        {
            auto matches = [&](auto const& member) { return member.defaults.broker == defaults.broker; };
            auto member = std::find_if(saved.begin(), saved.end(), matches);
            if (member != saved.end())
            {
                require(std::none_of(std::next(member), saved.end(), matches),
                    "several saved pools use this broker address; select one with --pool ID");
                return {member->pool_id, member->name, {}};
            }
        }
        return {selector.size() == 64 ? selector : "", defaults.broker, {pool::parse_endpoint(defaults.broker)}};
    }
    std::unique_ptr<pool::ComputeDiscovery> browser;
    if (defaults.discovery)
    {
        pool::DiscoveryOptions options; options.interfaces = defaults.interfaces;
        browser = std::make_unique<pool::ComputeDiscovery>(std::move(options));
    }
    pool::AdvertisedPools advertised; pool::PoolChoice selected;
    if (tui)
    {
        selected = pick_compute_pool(browser.get(), saved, defaults.join_policy, selector, mode, appearance);
        if (browser) advertised = browser->pools();
    }
    else
    {
        if (browser && browser->status() == "LAN discovery active") std::this_thread::sleep_for(std::chrono::seconds(2));
        require(!cancel_requested(), "pool selection cancelled");
        if (browser) advertised = browser->pools();
        auto rows = matching_pools(advertised, saved, defaults.join_policy, selector);
        bool const worker = mode != pool::PoolPicker::Plot;
        if (worker && selector.empty() && !saved.empty() && saved.front().worker_pool_id().empty())
            std::erase_if(rows, [&](auto const& row) { return !advertised.contains(row.id); });
        require(!rows.empty(), (browser ? browser->status() : "LAN discovery is off") +
            ". No matching pool. Use compute discover to list pools, --pool ID for a saved pool or --broker HOST:PORT for a direct route.");
        if (!selector.empty() && rows.size() > 1)
            throw std::runtime_error("ambiguous --pool ID; use compute discover --verbose and supply a longer prefix");
        std::erase_if(rows, [](auto const& row) { return !row.selectable(); });
        require(!rows.empty(), worker ? "the matching pools require a private invitation; use compute join FILE" :
            "the matching pools require a private invitation; use compute plotting add-pool --invitation FILE");
        size_t number = 1;
        if (rows.size() > 1)
        {
            std::cerr << (worker ? "Choose a pool to lend this machine to\n" : "Choose a pool for plotting on this machine\n");
            for (size_t i = 0; i < rows.size(); ++i)
                std::cerr << "  " << i + 1 << ". " << group_grow::DashboardTerminal::label(rows[i].name) << "  " << rows[i].id.substr(0, 12)
                          << "  " << rows[i].endpoint << "  " << rows[i].description() << '\n';
            require(terminal_input(), "several pools are available; repeat with --pool ID from the list");
            for (;;)
            {
                std::cerr << "Pool number (Enter to cancel): " << std::flush;
                auto const line = pool_number_input();
                auto const first = line.find_first_not_of(" \t\r");
                require(first != line.npos, "pool selection cancelled");
                auto const end = line.data() + line.find_last_not_of(" \t\r") + 1;
                auto const parsed = std::from_chars(line.data() + first, end, number);
                if (parsed.ec == std::errc{} && parsed.ptr == end && number && number <= rows.size()) break;
                std::cerr << "Enter a number from 1 to " << rows.size() << ".\n";
            }
        }
        selected = std::move(rows[number - 1]);
    }
    if (selected.enrolled) return {selected.id, selected.name, {}};
    auto found = advertised.find(selected.id);
    require(found != advertised.end(), "the selected pool stopped advertising; select a pool again");
    auto routes = found->second.pairing_routes();
    require(!routes.empty(), "the selected pool stopped accepting enrollment; use a private invitation or select another pool");
    return {selected.id, selected.name, std::move(routes)};
}
std::string canonical_code(std::string text)
{
    std::erase(text, '-');
    for (auto& c : text) if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
    return text;
}
}
void validate_compute_pool_selector(std::string_view selector)
{
    require(selector.size() >= 4 && selector.size() <= 64 && selector.find_first_not_of("0123456789abcdef") == selector.npos,
        "--pool requires a full pool ID or a unique prefix of at least four hexadecimal characters");
}
void verify_compute_broker(pool::PoolIdentity const& member, std::string const& route)
{
    auto endpoint = pool::parse_endpoint(route); endpoint.server_name = member.server_name;
    auto tls = member.tls; tls.read_only_membership = true;
    tls.deadline = Clock::now() + std::chrono::seconds(3);
    try { (void)pool::BrokerClient(endpoint, tls, 1).status({pool::StatusSection::Workers, 0, 1}); }
    catch (std::exception const& error)
    { throw std::runtime_error("cannot authenticate broker " + route + " for pool " + member.pool_id + ": " + error.what() +
        ". Enrollment is saved. Check the address and retry with --pool " + member.pool_id + " --broker HOST:PORT."); }
}
std::vector<pool::PoolIdentity> saved_compute_pools(std::filesystem::path const& directory)
{
    auto primary = pool::load_pool(directory);
    if (!primary) return {};
    std::vector<pool::PoolEnrollmentIssue> issues;
    auto result = pool::additional_enrollments(directory, issues);
    for (auto const& issue : issues) std::cerr << "Skipped saved compute pool " << issue.pool_id << ": " << issue.reason << '\n';
    result.insert(result.begin(), std::move(*primary)); return result;
}
pool::PoolIdentity selected_worker_pool(pool::PoolIdentity const& primary, std::string const& selector)
{
    if (selector.empty()) return pool::saved_worker_pool(primary);
    auto saved = saved_compute_pools(primary.directory);
    std::erase_if(saved, [&](auto const& member) { return !member.pool_id.starts_with(selector); });
    require(saved.size() == 1, saved.empty() ? "no saved enrollment matches --pool" : "ambiguous --pool ID; supply a longer prefix");
    return std::move(saved.front());
}
pool::PoolChoice pick_compute_pool(pool::ComputeDiscovery* browser, std::span<pool::PoolIdentity const> saved,
    pool::PairingPolicy minimum, std::string const& selector, pool::PoolPicker mode,
    group_grow::DashboardAppearanceOptions& appearance)
{
    using Terminal = group_grow::DashboardTerminal;
    Terminal terminal(false, mode, group_grow::resolve_dashboard_appearance(appearance));
    require(terminal.interactive(), "--tui needs an interactive terminal; list pools with compute discover and select with --pool ID");
    group_grow::DashboardFrame frame;
    while (terminal.browsing_pools())
    {
        require(!cancel_requested(), "pool selection cancelled");
        auto status = browser ? browser->status() : mode == pool::PoolPicker::Remove ? "No pool is selected for plotting." :
            "LAN discovery is off. Use --broker HOST:PORT for a direct route.";
        if (status == "LAN discovery active") status = "Looking for LAN pools. Check the broker's discovery setting or use --broker HOST:PORT.";
        auto advertised = browser ? browser->pools() : pool::AdvertisedPools{};
        auto choices = matching_pools(advertised, saved, minimum, selector);
        if (mode == pool::PoolPicker::Remove) std::erase_if(choices, [](auto const& row) { return !row.plotting_source; });
        bool changed = terminal.pool_choices(std::move(choices), std::move(status));
        if (terminal.keys() || changed) terminal.draw(frame);
        if (terminal.browsing_pools()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    auto result = terminal.chosen_pool();
    require(bool(result), "pool selection cancelled");
    auto const chosen = terminal.appearance();
    appearance = {chosen.layout, chosen.theme};
    return std::move(*result);
}
pool::PoolIdentity pair_compute_machine(std::filesystem::path const& directory, pool::ComputeDefaults const& defaults,
    std::string const& name, pool::PoolPicker mode, std::string const& selector, bool tui,
    group_grow::DashboardAppearanceOptions& appearance, std::stop_token stop, std::function<void(std::string)> const& notice)
{
    pool::require_pool_directory(directory);
    auto saved = saved_compute_pools(directory);
    std::string const purpose = mode == pool::PoolPicker::Plot ? "plotter" : "worker";
    std::string const invitation = mode == pool::PoolPicker::Plot ? "compute plotting add-pool --invitation FILE" : "compute join FILE";
    auto const invite_only = "this machine requires a private invitation; use " + invitation;
    require(tui || !saved.empty() || defaults.join_policy != pool::PairingPolicy::Invite, invite_only);
    auto target = choose(defaults, selector, saved, tui, mode, appearance);
    if (target.routes.empty())
        for (auto const& member : saved) if (member.pool_id == target.id) return member;
    if (!defaults.broker.empty() && !target.routes.empty())
    {
        // A known pool can move its broker while enrollment is disabled.
        // Authenticate the new route before requesting another membership.
        for (auto const& member : saved)
        {
            require(!stop.stop_requested() && !cancel_requested(), "pool selection cancelled");
            if (!member.pool_id.starts_with(selector) || (!target.id.empty() && member.pool_id != target.id)) continue;
            try { verify_compute_broker(member, defaults.broker); return member; }
            catch (std::exception const&) { /* Another saved pool or a new enrollment may match. */ }
        }
    }
    auto deadline = Clock::now() + std::chrono::minutes(5);
    auto attempt_deadline = [&] { return stop.stop_possible() ? std::min(deadline, Clock::now() + std::chrono::seconds(3)) : deadline; };
    pool::Channel channel; std::string error;
    pool::Endpoint selected;
    for (auto const& route : target.routes)
    {
        require(!stop.stop_requested() && !cancel_requested(), "pool enrollment cancelled");
        try { channel = pool::Channel::connect_pairing(route, target.id, attempt_deadline()); selected = route; break; }
        catch (std::exception const& e) { error = e.what(); }
    }
    require(bool(channel), "Cannot pair with " + target.name + ". " + error +
        ". Check the broker's TCP port and pairing setting, or use a private invitation.");
    auto id = channel.pairing_pool();
    require(id.starts_with(selector), "the direct broker belongs to a different pool from --pool");
    for (auto const& member : saved) if (member.pool_id == id) return member;
    require(defaults.join_policy != pool::PairingPolicy::Invite, invite_only);
    // A code-only broker predates the policy query and answers an empty
    // frame with its normal framing error. Its original exchange still works.
    channel.send(pool::Message::Pairing, {});
    auto frame = channel.receive(); pool::Reader offered(frame.payload);
    auto reply = pool::PairingReply(offered.u8());
    auto minimum = pool::PairingPolicy::Code;
    bool signs_here = false;
    if (reply == pool::PairingReply::Error)
    {
        auto reason = offered.string(240);
        require(reason == "truncated network message", reason);
    }
    else
    {
        require(reply == pool::PairingReply::Policy, "unexpected broker enrollment response");
        minimum = pool::PairingPolicy(offered.u8()); signs_here = offered.u8() != 0;
        require(minimum <= pool::PairingPolicy::Invite, "unknown broker enrollment policy");
    }
    offered.finish(); channel.close();
    require(minimum != pool::PairingPolicy::Invite, "this broker requires a private invitation; use " + invitation);
    auto policy = std::max(defaults.join_policy, minimum);
    auto applicant = pool::prepare_pairing(directory, id, name, purpose, policy);
    policy = applicant.request.policy;
    bool announced = false;
    auto strengthen = [&](pool::PairingPolicy required)
    {
        require(required > policy && required <= pool::PairingPolicy::Invite, "invalid change to broker enrollment policy");
        require(required != pool::PairingPolicy::Invite, "this broker requires a private invitation; use " + invitation);
        applicant = pool::prepare_pairing(directory, id, name, purpose, required); policy = applicant.request.policy;
        announced = false;
    };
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
        require(!stop.stop_requested() && !cancel_requested(), "pool enrollment cancelled");
        auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        if (uint64_t(now) >= applicant.request.expires) break;
        try
        {
            if (!channel) channel = pool::Channel::connect_pairing(selected, id, attempt_deadline());
            pool::Writer query(pool::pairing_query_limit); query.string(applicant.ticket); query.bytes(applicant.request.encoded);
            channel.send(pool::Message::Pairing, query.data());
            auto frame = channel.receive(); pool::Reader response(frame.payload); auto state = pool::PairingReply(response.u8());
            if (state == pool::PairingReply::Error) throw std::runtime_error(response.string(240));
            if (state == pool::PairingReply::Policy)
            {
                auto required = pool::PairingPolicy(response.u8()); signs_here = response.u8() != 0; response.finish();
                channel.close(); strengthen(required); continue;
            }
            if (state == pool::PairingReply::Decided)
            {
                auto decision = response.bytes(pool::pairing_decision_limit), policy = response.bytes(pool::policy_limit); response.finish();
                try
                {
                    auto member = pool::finish_pairing(applicant, directory, pool::JoinMode::AddPool,
                        defaults, channel.pairing_authority(), decision, policy);
                    acknowledge(); return member;
                }
                catch (pool::PairingDeclined const&) { acknowledge(); throw; }
                catch (pool::PairingRequirement const& required)
                { acknowledge(); channel.close(); strengthen(required.policy); continue; }
            }
            require(state == pool::PairingReply::Pending, "unknown pairing reply"); response.finish();
            if (!announced)
            {
                std::ostringstream message;
                message << "Pairing " << name << " with " << target.name << " (pool " << id.substr(0, 12) << ")\n"
                    << "Request " << applicant.request.reference << '\n';
                if (policy == pool::PairingPolicy::Code)
                    message << "Pairing code: " << applicant.code << "\nOn the broker enter this code in the plotting dashboard (a) or run\n"
                        << "  xchplot2 compute approve " << applicant.code << '\n';
                else if (policy == pool::PairingPolicy::Approve)
                    message << "On the broker approve this machine in the plotting dashboard (a) or run\n"
                        << "  xchplot2 compute approve " << applicant.request.reference << '\n';
                if (!signs_here && policy == pool::PairingPolicy::Open)
                    message << "Waiting for the pool's signing broker to enroll this machine.\n";
                message << "Request expires in " << applicant.request.expires - uint64_t(now) << " seconds.\n";
                if (notice)
                {
                    auto text = message.str();
                    std::replace(text.begin(), text.end(), '\n', ' ');
                    notice(std::move(text));
                }
                else std::cerr << message.str() << std::flush;
                announced = true;
            }
        }
        catch (pool::TransientTransport const& e) { error = e.what(); }
        channel.close(); std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    throw std::runtime_error("pairing expired; run the command again to request enrollment" + (error.empty() ? "" : ". " + error));
}
void change_dashboard_plotting_pool(std::filesystem::path const& directory, std::string const& id, bool use,
    std::stop_token stop, std::function<void(std::string)> const& notice)
{
    auto primary = pool::load_pool(directory);
    if (!use)
    {
        require(bool(primary), "No saved pool to remove.");
        auto member = selected_worker_pool(*primary, id);
        pool::set_plotting_source(*primary, member, false);
        return;
    }
    pool::ComputeDefaults defaults;
    if (primary)
    {
        defaults.discovery = primary->defaults.discovery; defaults.interfaces = primary->defaults.interfaces;
        defaults.join_policy = primary->defaults.join_policy;
    }
    defaults.plotting_source = true;
    group_grow::DashboardAppearanceOptions appearance;
    auto member = pair_compute_machine(directory, defaults, primary ? primary->name : pool::machine_name(),
        pool::PoolPicker::Plot, id, false, appearance, stop, notice);
    pool::set_plotting_source(primary ? *primary : member, member, true);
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
            std::cout << "Usage: xchplot2 compute " << argv[0] << (approve ? " [REQUEST|CODE]" : " [REQUEST]")
                << " [--broker HOST:PORT] [--directory DIR] [--json]\n"
                "List pending machines on the broker. Use the listed request ID for approval or refusal. Code policy requires the code from the requesting machine.\n"; return 0;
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
    require(code.empty() || code.size() == 16 || code.size() == 12, "use the listed request ID or the complete pairing code");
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
                std::cout << "{\"request\":"; write_json_text(std::cout, req.reference); std::cout << ",\"name\":"; write_json_text(std::cout, req.name);
                std::cout << ",\"purpose\":"; write_json_text(std::cout, req.purpose);
                std::cout << ",\"policy\":"; write_json_text(std::cout, pool::pairing_policy_name(std::max(req.policy, member->defaults.broker_policy)));
                std::cout << ",\"expires\":" << req.expires << '}';
            }
            else std::cout << req.reference << "  " << req.name << "  " << req.purpose << "  "
                << pool::pairing_policy_name(std::max(req.policy, member->defaults.broker_policy)) << '\n';
        }
        if (json) { std::cout << "],\"diagnostic\":"; write_json_text(std::cout, authority.diagnostic()); std::cout << "}\n"; }
        else
        {
            if (pending.empty()) std::cout << "No pending machines. On the worker run xchplot2 compute join.\n";
            else std::cout << "Use xchplot2 compute approve REQUEST (or approve CODE for code policy), or xchplot2 compute deny REQUEST.\n";
            if (!authority.diagnostic().empty()) std::cerr << authority.diagnostic() << '\n';
        }
        return 0;
    }
    auto matches = [&](auto const& entry) { return code.size() == 12 ? canonical_code(entry.request.reference) == code :
        pool::matches_pairing_code(entry.request, code); };
    auto found = std::find_if(pending.begin(), pending.end(), matches);
    require(found != pending.end(), "no pending request matches. Check the code on the requesting machine. " + authority.diagnostic());
    require(std::count_if(pending.begin(), pending.end(), matches) == 1, "several requests match; start pairing again");
    authority.decide(*found, approve, code.size() == 12 ? std::string_view{} : code);
    if (json) std::cout << "{\"approved\":" << (approve ? "true" : "false") << "}\n";
    else std::cout << (approve ? "Approved " : "Declined ") << found->request.name << ".\n";
    return 0;
}
catch (std::exception const& e) { std::cerr << "compute pairing: " << e.what() << '\n'; return 1; }
} // namespace pos2gpu
