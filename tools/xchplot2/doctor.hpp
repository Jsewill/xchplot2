// Owner-side, read-only diagnostics. The ordinary planner and harvester
// checks remain authoritative for the work the user actually starts.
#pragma once
#include "gpu/DeviceIds.hpp"
#include "gpu/GpuDeviceList.hpp"
#include "host/GroupFarmFile.hpp"
#include "host/GroupFarmMetadata.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/GroupPlotter.hpp"
#include "host/ShellArgument.hpp"
#include "host/GroupDashboard.hpp"
#include "host/Json.hpp"
#include "host/PlotNames.hpp"
#include "host/PlotParameters.hpp"
#include "device_options.hpp"
#include "plot_directory.hpp"
#include "pos2_keygen.h"
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
#include "host/ComputeIdentity.hpp"
#include "host/ComputeSession.hpp"
#endif
#include <cerrno>
#include <map>
#include <set>

namespace pos2gpu::doctor
{
struct Check
{
    std::string name, status, detail;
};
struct Report
{
    std::vector<Check> checks;
    bool failed = false;
    void add(std::string name, std::string status, std::string detail)
    {
        failed |= status == "error";
        checks.push_back({std::move(name), std::move(status), std::move(detail)});
    }
    int print(bool json, bool quiet) const
    {
        if (json)
        {
            std::cout << "{\"ok\":" << (failed ? "false" : "true") << ",\"plot_format\":";
            write_json_text(std::cout, plot_format::current);
            std::cout << ",\"gpu_build\":";
            write_json_text(std::cout, gpu_build);
            std::cout << ",\"checks\":[";
        }
        bool first = true;
        for (auto const& check : checks)
        {
            if (json)
            {
                if (!first) std::cout << ',';
                first = false;
                std::cout << "{\"name\":"; write_json_text(std::cout, check.name);
                std::cout << ",\"status\":"; write_json_text(std::cout, check.status);
                std::cout << ",\"detail\":"; write_json_text(std::cout, check.detail);
                std::cout << '}';
            }
            else if (!quiet || check.status == "error" || check.status == "warning")
            {
                std::cout << '[' << check.status << "] " << check.name << "  ";
                for (unsigned char c : check.detail) std::cout << (c < 32 || c == 127 ? '?' : char(c));
                std::cout << '\n';
            }
        }
        if (json) std::cout << "]}\n";
        return failed ? 2 : 0;
    }
};

// Compare one RPC snapshot with the requested local directories. Never
// open a path received from the harvester or infer proof validity from it.
inline void compare_paths(Report& report, std::vector<std::filesystem::path> const& roots,
                          std::vector<group_grow::LoadedPlot> const& plots, uint64_t expected, bool verbose, bool inspect)
{
    namespace fs = std::filesystem;
    namespace io = group_grow::file_io;
    std::map<fs::path, group_grow::LoadedPlot const*> loaded;
    for (auto const& plot : plots)
    {
        auto const& name = plot.path;
        if (name.find('\0') != std::string::npos) continue;
        auto const path = io::native_path(name);
        if (path.is_absolute()) loaded.emplace(path.lexically_normal(), &plot);
    }
    if (loaded.size() != expected)
    {
        report.add("Plot paths", "warning", "The harvester did not report a unique absolute path for every plot. Skipped comparison.");
        return;
    }
    size_t matched = 0, absent = 0, unreadable = 0, stale = 0, different = 0;
    auto warn = [&](size_t& count, char const* name, fs::path const& path, std::string message = {}) {
        if (++count <= 3 || verbose) report.add(name, "warning", io::path_text(path) + message);
    };
    auto const changed = plot_directory::walk(roots, true, [&](fs::path const& path, io::Stat const&) {
        auto entry = loaded.extract(path);
        if (entry.empty()) { warn(absent, "Not listed by Chia", path); return true; }
#ifdef XCHPLOT2_GROUP_COMMANDS
        if (inspect)
        {
            auto const field = inspect_loaded_plot(path, *entry.mapped());
            if (!field.empty())
            {
                warn(different, "Harvester mismatch", path, "  Different " + field + ". Check the original file and let Chia refresh.");
                return true;
            }
        }
#endif
        ++matched;
        return true;
    }, [&](fs::path const& path, char const* reason) {
        warn(unreadable, "Scan incomplete", path, std::string("  ") + reason);
    });
    if (cancel_requested()) { report.add("Plot paths", "error", "Scan interrupted."); return; }
    if (!changed.empty()) warn(unreadable, "Scan incomplete", changed,
        "  Directory contents changed during the scan. Retry after moves or plotting finish.");
    std::set<fs::path> selected(roots.begin(), roots.end());
    for (auto const& [path, plot] : loaded)
    {
        for (auto dir = path.parent_path(); !dir.empty(); dir = dir.parent_path())
        {
            if (selected.contains(dir)) { warn(stale, "Listed but not seen in scan", path); break; }
            if (dir == dir.root_path()) break;
        }
    }
    bool const incomplete = absent || unreadable || stale || different;
    auto detail = std::to_string(matched) + " matched, " + std::to_string(absent) + " unlisted, " +
        std::to_string(stale) + " listed but unseen, " + std::to_string(unreadable) + " scan errors.";
    if (inspect) detail += " " + std::to_string(different) + " header mismatches.";
    if (incomplete) detail += " Check mounts, directory aliases and Chia plot directories. Repeat after the next refresh.";
    if (!verbose && std::max({absent, unreadable, stale, different}) > 3) detail += " Use --verbose to see all paths.";
    report.add("Plot paths", incomplete ? "warning" : "info", detail);
}

struct NvmeHealth
{
    unsigned used, warning;
    std::optional<uint64_t> host_bytes;
};

// Keep only the standard NVMe counters. Vendor-specific ATA attributes
// don't have portable units. A partial log cannot establish a healthy drive.
inline std::optional<NvmeHealth> nvme_health(std::string_view output)
{
    using namespace group_grow::profile_detail;
    try
    {
        auto const document = JsonReader(output, 4 << 20).read();
        auto const log = field(document, "nvme_smart_health_information_log");
        if (!log) return {};
        auto const used = field(*log, "percentage_used"), warning = field(*log, "critical_warning");
        if (!used || !warning || integer(*used) > 255 || integer(*warning) > 255) return {};
        NvmeHealth result{unsigned(integer(*used)), unsigned(integer(*warning)), {}};
        if (auto const written = field(*log, "data_units_written"))
        {
            constexpr uint64_t unit = 512000;
            auto const units = integer(*written);
            if (units <= UINT64_MAX / unit) result.host_bytes = units * unit;
        }
        return result;
    }
    catch (std::runtime_error const&) { return {}; }
}

// The SMART host count and the endurance-group count have different
// scopes and units. Read both counters from one Endurance Group log (09h)
// for the group identified by this namespace, never a guessed group.
template<class Query>
std::string nvme_amplification(std::string const& path, Query const& query)
{
    auto const ns = query({"id-ns", path, "--output-format=binary"}, 4096);
    if (ns.size() != 4096) return {};
    auto const group = uint8_t(ns[102]) | (unsigned(uint8_t(ns[103])) << 8);
    if (!group || group == 0xffff) return {};
    auto const log = query({"endurance-log", path, "--group-id=" + std::to_string(group), "--output-format=binary"}, 512);
    if (log.size() != 512) return {};
    // The two little-endian 128-bit totals are rounded up to whole GB.
    // Zero means unavailable. Suppress saturated or too coarse readings.
    auto count = [&](size_t offset)
    {
        double value = 0;
        bool saturated = true;
        for (size_t i = 16; i; --i)
        {
            auto const byte = uint8_t(log[offset + i - 1]);
            saturated &= byte == 0xff;
            value = value * 256 + byte;
        }
        return saturated ? 0.0 : value;
    };
    auto const host = count(64), media = count(80);
    if (host <= 1 || media < host) return {};
    auto const low = group_grow::dashboard_number((media - 1) / host, 1);
    if (low != group_grow::dashboard_number(media / (host - 1), 1)) return {};
    return "Estimated lifetime write amplification " + low + "x for endurance group " + std::to_string(group) + ".";
}

#if defined(__linux__) && defined(XCHPLOT2_GROUP_COMMANDS)
inline void drive_health(Report& report, std::vector<std::filesystem::path> const& roots)
{
    using namespace group_grow;
    std::set<std::string> seen;
    std::filesystem::path smartctl;
    for (auto path : {"/usr/sbin/smartctl", "/usr/bin/smartctl", "/usr/local/sbin/smartctl"})
        if (!::access(path, X_OK)) { smartctl = path; break; }
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (auto const& root : roots)
    {
        if (cancel_requested()) return;
        try
        {
            for (auto const& path : local_nvme_devices(root))
            {
                if (!seen.insert(path).second) continue;
                if (smartctl.empty())
                {
                    if (seen.size() == 1) report.add("NVMe", "info", "Install smartmontools to check drive endurance.");
                    continue;
                }
                auto const left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
                if (cancel_requested()) return;
                if (left.count() <= 0 || ::access(path.c_str(), R_OK))
                {
                    report.add("NVMe", "info", path + (left.count() <= 0 ? "  Health check timed out." : "  SMART unavailable to this account."));
                    continue;
                }
                auto const query = profile_detail::run_query(smartctl, {"-j", "-A", "-H", path}, left, 256 << 10);
                auto const health = nvme_health(query.output);
                if (!query.started || query.timed_out || query.limit_exceeded || !health)
                {
                    report.add("NVMe", "info", path + "  No readable SMART health log.");
                    continue;
                }
                auto message = path + "  " + std::to_string(health->used) + "% endurance used.";
                if (health->host_bytes) message += " Lifetime host writes " + dashboard_bytes(*health->host_bytes) + ".";
                if (health->warning) message += " Critical warning " + std::to_string(health->warning) + ".";
                bool const attention = query.exit_code || health->warning || health->used >= 100;
                if (attention) message += " Review the drive's SMART report before using it for scratch.";
                report.add("NVMe", attention ? "warning" : "info", message);
            }
        }
        catch (std::exception const&) { report.add("NVMe", "info", "Drive health unavailable for " + file_io::path_text(root)); }
    }
    // Use only the time left after checking basic health on every drive.
    std::filesystem::path nvme;
    for (auto path : {"/usr/sbin/nvme", "/usr/bin/nvme", "/usr/local/sbin/nvme"})
        if (!::access(path, X_OK)) { nvme = path; break; }
    if (nvme.empty()) return;
    for (auto const& path : seen)
    {
        if (cancel_requested() || std::chrono::steady_clock::now() >= deadline) return;
        if (::access(path.c_str(), R_OK)) continue;
        auto message = nvme_amplification(path, [&](std::vector<std::filesystem::path> const& args, size_t size) -> std::string
        {
            auto const left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            if (cancel_requested() || left.count() <= 0) return {};
            auto result = profile_detail::run_query(nvme, args, left, size);
            if (!result.started || result.exit_code || result.timed_out || result.limit_exceeded) return {};
            return std::move(result.output);
        });
        if (!message.empty()) report.add("NVMe", "info", path + "  " + message);
    }
}
#endif

#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
inline void check_compute(Report& report, std::string const& directory, bool live, bool verbose, uint64_t available,
                          std::chrono::steady_clock::time_point deadline)
{
    using namespace group_grow;
    auto missing = [&]
    {
        if (directory.empty())
            report.add("Compute", "info", "No saved pool. A new automatic fill can create one.");
        else
            report.add("Compute", "warning", "No saved pool in " + directory + ". Check --compute-directory or start a new automatic fill.");
    };
    if (!live)
    {
        auto const identity = pool::load_pool(directory.empty() ? pool::pool_directory() : file_io::native_path(directory));
        if (!identity) return missing();
        report.add("Compute", "info", "Saved pool found. Add --live to check brokers and workers.");
        return;
    }
    // Inspect the same sources a new fill can use. The bounded status
    // query never launches a service or claims a worker lease.
    GroupOptions query;
    query.command = "status"; query.directory_farm = true; query.backend = "auto";
    query.max_ram = available;
    query.pool_directory = directory;
    query.cancelled = [] { return cancel_requested(); };
    auto const observed = inspect_group_compute(query, deadline);
    if (observed.status == "not-configured") return missing();
    bool const ready = observed.complete && observed.status == "compatible-workers-observed";
    std::string detail;
    if (observed.brokers)
        detail = "Brokers reached " + std::to_string(observed.brokers) + ". Registered workers " +
            std::to_string(observed.registered_workers) + ". Accepting generation " +
            std::to_string(observed.accepting_generation) + ", encoding " + std::to_string(observed.accepting_codec) + ". ";
    if (ready)
        detail += "Fill checks each worker's resources before assigning work.";
    else
    {
        detail += observed.reason;
        if (!detail.empty() && !detail.ends_with('.')) detail += '.';
        if (!observed.next_action.empty()) detail += " Next step: " + observed.next_action;
    }
    report.add("Compute", ready ? "ok" : "warning", std::move(detail));
    if (verbose) for (auto const& issue : observed.issues)
        report.add("Compute route", "warning", issue.endpoint + "  " + issue.reason);
}
#endif

inline std::filesystem::path check_chia_config(Report& report, std::filesystem::path const& supplied, bool required)
{
    using namespace group_grow;
    namespace fs = std::filesystem;
    std::error_code error;
    fs::path root, file;
    try
    {
        root = profile_detail::chia_root(supplied);
        if (!root.empty()) file = root / "config/config.yaml";
    }
    catch (fs::filesystem_error const& e) { file = e.path1(); error = e.code(); }
    if (!root.empty() && fs::is_regular_file(file, error) && std::ifstream(file))
    {
        report.add("Chia config", "ok", file_io::path_text(root));
        return root;
    }
    if (!required && supplied.empty() && (file.empty() || error == std::errc::no_such_file_or_directory))
        report.add("Chia config", "info", "No local configuration found. You can still plot with fill DIR -f FARMER_KEY -c POOL_ADDRESS.");
    else
    {
        auto detail = file.empty() ? "No Chia root found" : file_io::path_text(file) + "  " +
            (error ? error.message() : "Cannot read the configuration file");
        report.add("Chia config", required || !supplied.empty() ? "error" : "warning",
            detail + ". Check the path and permissions or set --chia-root DIR for the local Chia farm.");
    }
    return {};
}

inline std::filesystem::path check_chia_cli(Report& report, std::filesystem::path const& supplied, bool required)
{
    using namespace group_grow;
    namespace fs = std::filesystem;
    std::error_code error;
    auto const executable = supplied.empty() ? profile_detail::find_chia_executable() : fs::canonical(supplied, error);
    bool found = !executable.empty() && fs::is_regular_file(executable, error);
#ifndef _WIN32
    if (found && ::access(executable.c_str(), X_OK))
    {
        error = {errno, std::generic_category()};
        found = false;
    }
#endif
    if (found)
    {
        report.add("Chia CLI", "ok", file_io::path_text(executable));
        return executable;
    }
    if (!supplied.empty())
        report.add("Chia CLI", "error", file_io::path_text(supplied) + "  " +
            (error ? error.message() : "Expected a regular file") +
            ". Check that this account can execute the file or set --chia-executable FILE to the installed Chia CLI.");
    else
        report.add("Chia CLI", required ? "error" : "info", required ? profile_detail::chia_executable_not_found :
            "No Chia CLI found. It's optional for a new plot destination. Replotting and live checks use the harvester.");
    return {};
}

inline void check_solver(Report& report, group_grow::ChiaDetectionOptions const& options,
                         std::filesystem::path const& root, group_grow::profile_detail::ChiaConfig const& config)
{
    using namespace group_grow::profile_detail;
    auto mismatch = [&](std::string reason) {
        report.add("PoS2 solver", "error", std::move(reason) +
            " Check farmer.selected_network and solver.selected_network in config/config.yaml, then restart the affected services.");
    };
    // get_network_info can use the shared network configuration even when a
    // service has a different selected_network. Check both sources separately.
    if (!config.farmer_network.empty() && !config.solver_network.empty() && config.farmer_network != config.solver_network)
        return mismatch("The farmer is configured for " + config.farmer_network + " and the solver for " + config.solver_network + ".");

    auto const until = std::chrono::steady_clock::now() + options.timeout;
    std::string service;
    auto query = [&](char const* target, char const* endpoint) {
        service = target;
        auto const remaining = std::chrono::duration_cast<std::chrono::milliseconds>(until - std::chrono::steady_clock::now());
        profile_require(remaining.count() > 0 && !cancel_requested(), "solver check stopped");
        auto const result = run_query(options.executable, {"--root-path", root, "rpc", target, endpoint}, remaining, options.max_output_bytes);
        profile_require(process_status(result).empty(), "service unavailable");
        auto document = JsonReader(result.output, options.max_memory_bytes).read();
        profile_require(group_grow::profile_detail::boolean(required_field(document, "success")), "RPC unsuccessful");
        return document;
    };
    auto network = [&](char const* target) {
        auto const doc = query(target, "get_network_info");
        auto const name = text(required_field(doc, "network_name"));
        profile_require(!name.empty() && network_scalar(name) == name, "unsupported network name");
        return std::pair{name, hex_string(required_field(doc, "genesis_challenge"), 32)};
    };
    try
    {
        auto const farmer = network("farmer");
        auto const solver = network("solver");
        if (farmer.first != solver.first)
            return mismatch("The farmer reports " + farmer.first + " and the solver reports " + solver.first + ".");
        if (farmer.second != solver.second)
            return mismatch("The farmer and solver report different genesis challenges for " + farmer.first + ".");
        if ((!config.farmer_network.empty() && config.farmer_network != farmer.first) ||
            (!config.solver_network.empty() && config.solver_network != solver.first))
            return mismatch("The running services report " + farmer.first + ", which differs from the configured network.");
        if (!group_grow::profile_detail::boolean(required_field(query("solver", "get_state"), "started")))
            return report.add("PoS2 solver", "warning", "The solver has not finished starting. Check the solver log and retry.");
        auto const peers = query("farmer", "get_connections");
        auto const& connections = required_field(peers, "connections");
        profile_require(connections.kind == Json::array, "unsupported connection list");
        for (auto const& peer : connections.items)
            if (integer(required_field(peer, "type")) == 8) // Chia NodeType.SOLVER
                return report.add("PoS2 solver", "ok", "Farmer and solver report " + farmer.first +
                    ". The solver is running and the farmer has a solver connection.");
        report.add("PoS2 solver", "warning", "The farmer has no solver connection. Check farmer.solver_peers and the solver log.");
    }
    catch (std::runtime_error const&)
    {
        // Do not include RPC output, peer addresses or parser excerpts.
        report.add("PoS2 solver", "warning", "Could not check the local " + service +
            " RPC. Check that service or run doctor --live on the host running it.");
    }
}

inline void check_contract(Report& report, group_grow::ChiaDetectionOptions const& options,
                           std::filesystem::path const& root, std::string const& hash)
{
    using namespace group_grow::profile_detail;
    auto const result = run_query(options.executable, {"--root-path", root, "rpc", "farmer", "get_pool_state"},
        options.timeout, options.max_output_bytes);
    if (auto status = process_status(result); !status.empty())
    {
        report.add("Plot NFT", "error", "Farmer " + status + ". Check the farmer service or run this check on the farmer host.");
        return;
    }
    // A pool-state response can contain private data. Report only the match
    // and public configuration, never response text or parser excerpts.
    try
    {
        auto const document = JsonReader(result.output, options.max_memory_bytes).read();
        if (!group_grow::profile_detail::boolean(required_field(document, "success")))
        {
            report.add("Plot NFT", "error", "The farmer could not list its Plot NFTs. Check the farmer service and selected Chia root.");
            return;
        }
        auto const route = farmer_contract(document, hash, [] {});
        if (!route)
        {
            report.add("Plot NFT", "error", "The farmer has no matching contract. Check the Chia network and the Pool contract address in chia plotnft show.");
            return;
        }
        auto const mode = text(required_field(route->config, "pool_url")).empty() ? "self-pooling" : "external pool";
        std::string detail = std::string("Contract found on the farmer (") + mode + "). ";
        if (!route->version) report.add("Plot NFT", "warning", detail + unknown_plot_nft);
        else if (*route->version == 1) report.add("Plot NFT", "error", detail + legacy_plot_nft);
        else report.add("Plot NFT", "ok", detail + "The farmer reports a v2 Plot NFT.");
    }
    catch (std::runtime_error const&)
    {
        report.add("Plot NFT", "error", "The farmer returned incomplete, inconsistent or unsupported pool data. Check the farmer version and chia plotnft show.");
    }
}

template<class Help>
int run(std::span<std::string const> tokens, Help help)
{
    using namespace group_grow;
    namespace fs = std::filesystem;
    bool json = false, quiet = false, verbose = false, replot = false, live = false, inspect = false, literal = false;
    std::vector<fs::path> destinations, roots;
    std::set<fs::path> supplied;
    std::string contract;
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
    std::string compute_directory;
#endif
    ChiaDetectionOptions options;
    options.timeout = std::chrono::seconds(5);
    for (size_t i = 0; i < tokens.size(); ++i)
    {
        auto const& key = tokens[i];
        if (!literal && key == "--") { literal = true; continue; }
        if (literal || !key.starts_with('-')) { destinations.push_back(file_io::native_path(key)); continue; }
        if (help(key)) return 0;
        if (key == "--json" || key == "--no-json") json = key == "--json";
        else if (key == "--replot" || key == "--no-replot") replot = key == "--replot";
        else if (key == "--live" || key == "--no-live") live = key == "--live";
        else if (key == "--inspect" || key == "--no-inspect") inspect = key == "--inspect";
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
        else if (key == "--compute-directory")
        {
            if (++i >= tokens.size() || tokens[i].empty()) throw std::invalid_argument("missing value for " + key);
            compute_directory = tokens[i];
        }
#endif
        else if (key == "-q" || key == "--quiet" || key == "--no-quiet") quiet = key != "--no-quiet";
        else if (key == "-v" || key == "--verbose" || key == "--no-verbose") { verbose = key != "--no-verbose"; if (verbose) quiet = false; }
        else if (key == "--chia-root" || key == "--chia-executable" || key == "-c" || key == "--pool-contract-address")
        {
            if (++i >= tokens.size() || tokens[i].empty()) throw std::invalid_argument("missing value for " + key);
            if (key == "--chia-root") options.root = file_io::native_path(tokens[i]);
            else if (key == "--chia-executable") options.executable = file_io::native_path(tokens[i]);
            else contract = tokens[i];
        }
        else throw std::invalid_argument("unknown doctor option " + key);
    }
    if (inspect && (!live || destinations.empty()))
        throw std::invalid_argument("doctor --inspect needs --live and a directory to compare with Chia");
#ifndef XCHPLOT2_GROUP_COMMANDS
    if (inspect) throw std::invalid_argument("doctor --inspect needs a build with farm support");
#endif
    Report report;
    if (!json) {
        report.add("GPU build", "info", gpu_build);
        report.add("Plot format", "info", std::string(plot_format::current));
    }
    auto const memory = profile_detail::memory_bound();
    auto const visible = profile_detail::affinity_cpus();
    double allowance = 0;
    auto const threads = profile_detail::cgroup_cpu_limit(visible, &allowance);
    report.add("Host", "info", std::to_string(visible) + (visible == 1 ? " logical CPU visible. " : " logical CPUs visible. ") +
        (memory.observed ? dashboard_bytes(memory.available) + " RAM available." : "Available RAM could not be determined."));
    if (allowance < visible)
        report.add("CPU limit", "info", "This process shares a Linux quota of " +
            (allowance < 0.01 ? std::string("less than 0.01") : dashboard_number(allowance, allowance == threads ? 0 : 2)) +
            (allowance == 1 ? " CPU. " : " CPUs. ") + "Automatic CPU plotting uses up to " + std::to_string(threads) +
            (threads == 1 ? " thread." : " threads."));
    if (memory.reclaim_limited)
        report.add("Memory limit", "info", "Linux memory.high limits the available RAM shown here. "
            "Check MemoryHigh for this service or its parent slice if you expected more.");
    try
    {
        auto const devices = list_gpu_devices();
        if (devices.empty()) report.add("GPU", "info", "No visible GPUs. Use --devices cpu for CPU plotting.");
        for (auto const& d : devices)
        {
            auto const label = device_label(int(d.id));
            auto detail = d.name + " (" + d.backend + ")  ";
            if (d.free_memory_bytes) detail += dashboard_bytes(*d.free_memory_bytes) + " free of ";
            detail += dashboard_bytes(d.vram_bytes);
            if (d.host_unified_memory.value_or(false)) detail += d.backend == "metal" ? " unified working set" : " shared memory";
            if (!d.physical_identity.empty()) detail += "  " + d.physical_identity;
            if (!d.plotting_error.empty()) detail += ". " + d.plotting_error;
            else if (!d.free_memory_bytes) detail += ". Cannot check free device memory. Check the driver with " + pos2gpu::shell_program() + " devices -v.";
            else if (!*d.free_memory_bytes) detail += ". No device memory is free. Wait for other GPU work to finish or use --devices cpu.";
            else if (!d.auto_dispatchable) detail += ". Outside automatic selection. Check " + pos2gpu::shell_program() + " devices -v.";
            bool const ready = d.auto_dispatchable && d.free_memory_bytes.value_or(0) && d.plotting_error.empty();
            report.add(label, ready ? "ok" : "warning", detail);
        }
    }
    catch (std::exception const& e) { report.add("GPU", "warning", std::string(e.what()) + ". CPU plotting is still available."); }
    for (auto const& path : destinations)
    {
        try
        {
            auto const root = file_io::resolved_path(path);
            if (!fs::is_directory(private_storage_path(root))) throw std::runtime_error("expected a directory");
            if (supplied.insert(root).second) roots.push_back(root);
        }
        catch (std::exception const& e)
        { report.add("Storage", "error", file_io::path_text(path) + "  " + e.what() + ". Confirm the mount and access permissions."); }
    }
    std::vector<FillStorageCheck> selected;
#ifdef XCHPLOT2_GROUP_COMMANDS
    try
    {
        selected = inspect_fill_storage(roots, memory.observed ? memory.available : options.max_memory_bytes);
    }
    catch (std::exception const& error)
    {
        report.add("Fill selection", "warning", std::string(error.what()) +
            " Showing only the supplied directories. Check the drive selection with " + pos2gpu::shell_program() + " plan.");
    }
#endif
    if (selected.empty()) for (auto const& path : roots) selected.push_back({path, {}});
    std::vector<fs::path> drives;
    for (auto const& entry : selected)
    {
        auto const& path = entry.path;
        if (entry.skipped)
        {
            report.add("Skipped by fill", "warning", file_io::path_text(path) + "  " + entry.issue);
            continue;
        }
        try
        {
            auto const space = fs::space(private_storage_path(path));
            auto detail = file_io::path_text(path) + "  " + dashboard_bytes(space.available) + " available.";
            if (!entry.issue.empty()) detail += " " + entry.issue + ". Check mount options and directory permissions.";
            report.add(supplied.contains(path) ? "Storage" : "Storage selected by fill",
                       space.available && entry.issue.empty() ? "info" : "warning", detail);
            if (!entry.saved_job.empty())
                report.add("Saved job", entry.needs_attention ? "warning" : "info", file_io::path_text(path) + "  " + entry.saved_job);
            drives.push_back(path);
        }
        catch (std::exception const& error)
        { report.add("Storage", "error", file_io::path_text(path) + "  " + error.what() + ". Check the original mount."); }
    }
#if defined(__linux__) && defined(XCHPLOT2_GROUP_COMMANDS)
    if (live && !drives.empty()) drive_health(report, drives);
#endif
    std::string contract_hash;
    if (!contract.empty())
    {
        std::array<uint8_t, 32> decoded{};
        bool const valid = pos2_keygen_decode_address(contract.c_str(), decoded.data()) == POS2_OK;
        if (valid && live) contract_hash = plot_id_hex(decoded);
        else report.add("Plot NFT", valid ? "info" : "error", valid ?
            "Address format is valid. PoS2 requires a v2 Plot NFT. Add --live to check the contract and NFT version with the farmer." :
            "Use the Pool contract address from chia plotnft show instead of a wallet address or launcher ID.");
    }
    try
    {
        auto const root = check_chia_config(report, options.root, replot || live);
        auto const executable = check_chia_cli(report, options.executable, replot || live);
        bool const ready = !root.empty() && !executable.empty();
        if (live && ready)
        {
            options.executable = executable;
            std::vector<LoadedPlot> loaded;
            profile_detail::ChiaConfig settings;
            auto const farm = detect_farming_profile(options, roots.empty() ? nullptr : &loaded, &settings);
            if (settings.local_rpc)
            {
                check_solver(report, options, root, settings);
                if (!contract_hash.empty()) check_contract(report, options, root, contract_hash);
            }
            else if (!contract_hash.empty())
                report.add("Plot NFT", "warning", "Use a local Chia root on the farmer host to check the contract.");
            if (!farm.inventory_available)
                report.add("Harvester", "error", farm.inventory_status + ". Check the local Chia harvester and selected network.");
            else
                report.add("Harvester", farm.inventory_failed_files || farm.inventory_no_key_files ? "warning" : "ok",
                    std::to_string(farm.inventory_v1_files) + " PoS1 files, " + std::to_string(farm.inventory_v2_files) +
                    " PoS2 files, " + std::to_string(farm.inventory_failed_files) + " failed to open, " +
                    std::to_string(farm.inventory_no_key_files) + " without keys.");
            if (farm.inventory_available && !roots.empty())
                compare_paths(report, roots, loaded, farm.inventory_v1_files + farm.inventory_v2_files, verbose, inspect);
        }
        else if (replot && ready) report.add("Harvester", "info", "Use --live to check loaded plots.");
        else if (!contract_hash.empty()) report.add("Plot NFT", "warning", "Address format is valid. Restore access to Chia to check the contract.");
    }
    catch (std::exception const& e)
    { report.add("Chia", replot || live || !options.executable.empty() || !options.root.empty() ? "error" : "warning", e.what()); }
#if defined(GROW_POOL_NETWORK) && GROW_POOL_NETWORK
    try
    {
        if (!compute_directory.empty())
            compute_directory = file_io::path_text(file_io::absolute_path(file_io::native_path(compute_directory)));
        check_compute(report, compute_directory, live, verbose, memory.observed ? memory.available : options.max_memory_bytes,
            std::chrono::steady_clock::now() + options.timeout);
    }
    catch (std::exception const& e)
    {
        auto command = shell_program() + " compute status";
        if (!compute_directory.empty()) command += " --directory " + shell_argument(compute_directory);
        report.add("Compute", "warning", std::string(e.what()) + ". For a local fill, add --compute off. Check the pool with " + command);
    }
#endif
    if (replot) report.add("Replot", "info", "Run " + pos2gpu::shell_program() + " plan --replot with the same paths to review deletion and storage limits.");
    return report.print(json, quiet);
}
}
