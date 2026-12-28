#pragma once

#include "device_options.hpp"
#include "firewall_options.hpp"
#include "group_commands.hpp"
#include "pace_options.hpp"
#include "runtime_options.hpp"
#include "host/ConfigFile.hpp"
#include "host/ComputePool.hpp"
#include "host/GroupOptions.hpp"
#include "host/PlotParameters.hpp"
#include "pos2_keygen.h"
#include <array>
#include <cerrno>
#include <charconv>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace pos2gpu {
namespace config_detail {

inline bool has_word(std::string_view words, std::string_view word)
{
    if (word.empty() || word.find(' ') != word.npos) return false;
    while (!words.empty()) {
        auto end = words.find(' ');
        if (words.substr(0, end) == word) return true;
        if (end == words.npos) break;
        words.remove_prefix(end + 1);
    }
    return false;
}

// A parent section such as [compute] can supply any of its children's options.
// Final admission and checks involving multiple options belong to the chosen command.
inline bool applies(std::string_view sections, std::string_view section)
{
    if (section.empty() || section == "defaults") return true;
    auto parent_of = [](std::string_view parent, std::string_view child) {
        return child.starts_with(parent) && (parent.size() == child.size() || child[parent.size()] == '.');
    };
    while (!sections.empty()) {
        auto end = sections.find(' ');
        auto name = sections.substr(0, end);
        if (parent_of(name, section) || parent_of(section, name)) return true;
        if (end == sections.npos) break;
        sections.remove_prefix(end + 1);
    }
    return false;
}

enum class Value { flag, text, filename, integer, bytes, choice, hex, plot_k, device, devices, verify_devices, runtime, decimal,
    address, tiers, pool_id, endpoint, pace, scratch_limit, alternatives, owner_share, identifier, printable_name,
    saved_interface, firewall_source, firewall_interface };
struct Rule {
    std::string_view names, sections;
    Value type;
    std::string_view choices{};
    uint64_t minimum = 0, maximum = UINT64_MAX;
};

constexpr std::string_view batch = "plot batch", plots = "plot batch bench", farm = "plan fill",
    build_group = "plot batch plan fill grow", plot_resources = "plot batch bench plan fill grow",
    farm_control = "pause drain resume retire", status = "compute.status compute.pause compute.drain compute.resume",
    dashboards = "plot batch plan fill grow status compute.join compute.status compute.plotting.add-pool compute.plotting.remove-pool compute.discover",
    public_commands = "plot batch bench test doctor verify devices parity-check plan fill grow status pause drain resume retire compute";
constexpr Rule rules[] = {
    {"verbose quiet", public_commands, Value::flag},
    {"progress", "plot batch bench plan fill grow verify", Value::flag},
    {"tui", dashboards, Value::flag},
    {"tui-layout", dashboards, Value::choice, "instrument explorer"},
    {"tui-theme", dashboards, Value::choice, "auto mint amber light terminal mono"},
    {"json", "bench doctor verify plan fill grow status pause drain resume retire compute.status compute.pause compute.drain compute.resume compute.discover compute.approve compute.deny", Value::flag},
    {"resume", "plot batch plan fill grow", Value::flag}, {"skip-existing continue-on-error host-bounce", batch, Value::flag},
    {"auto-spill cpu shard-plot pipeline-plot", plots, Value::flag},
    {"testnet", "plot bench test", Value::flag}, {"gpu-all profile raw", "test", Value::flag},
    {"full recursive idle-only", "verify", Value::flag}, {"incremental", "verify", Value::text},
    {"keep compute-only", "bench", Value::flag},
    {"replot discover-farm directory-only extend update allow-missing plan-only", farm, Value::flag},
    {"metadata-only assess-jobs inventory calibrate revalidate upgrade-job compare", "plan", Value::flag},
    {"cancel-update", "fill", Value::flag}, {"policy-only", farm_control, Value::flag},
    {"status watch inspect live", "plan fill status", Value::flag},
    {"web", "status", Value::flag}, {"web-dir", "status", Value::text}, {"live replot inspect", "doctor", Value::flag},
    {"start", "compute.create", Value::flag}, {"background", "compute.join", Value::flag},
    {"harvester-log relocate", farm, Value::text},
    {"k", "plot bench plan fill grow", Value::plot_k},
    {"strength", "plot bench plan fill grow", Value::integer, {}, plot_format::min_strength, plot_format::max_strength},
    {"num", "plot bench", Value::integer, {}, 1, INT_MAX}, {"warmup", "bench", Value::integer, {}, 0, INT_MAX},
    {"trials", "verify", Value::integer, {}, 1, LONG_MAX}, {"target-size", "bench", Value::decimal},
    {"plot-index", "plot", Value::integer, {}, 0, 0}, {"collection", "plot plan fill grow", Value::integer, {}, 0, 255},
    {"out", "plot test bench", Value::text}, {"dir", "parity-check", Value::text}, {"out-name", "test", Value::filename},
    {"collection-set", "plot", Value::text, {}, 1, 64},
    {"manifest", "plot plan fill status pause drain resume retire", Value::text},
    {"farmer-pk pool-pk", "plot plan fill grow", Value::hex, {}, 48, 48},
    {"pool-ph seed", "plot plan fill grow", Value::hex, {}, 32, 32},
    {"pool-contract-address", "plot plan fill grow doctor", Value::address},
    {"memo", "test grow", Value::hex, {}, 0, 255}, {"group-id", "grow", Value::hex, {}, 32, 32},
    {"devices", plot_resources, Value::devices}, {"devices", "verify", Value::verify_devices},
    {"cpu-workers", plots, Value::integer, "auto max off none", 0, 64},
    {"tier", "plot batch plan fill grow compute.join", Value::choice, group_grow::gpu_tier_names},
    {"tier", "bench", Value::choice, group_grow::streaming_tier_names},
    {"strategy", batch, Value::choice, "auto work-queue workqueue pipeline pipeline-plot shard shard-plot"},
    {"pipeline-depth", batch, Value::integer, {}, 1, INT_MAX}, {"pipeline-stage-tiers", batch, Value::tiers},
    {"max-host-ram", plots, Value::bytes, "min"},
    {"max-host-ram", "plan fill grow status pause drain resume retire", Value::bytes, {}, 16ULL << 20},
    {"phase-timing", "plot batch bench test plan fill grow compute.join compute.broker", Value::runtime},
    {"gpu-trace max-vram vram-margin", "plot batch bench test plan fill grow compute.join", Value::runtime},
    {"host-guard", "plot batch bench test", Value::runtime},
#ifdef XCHPLOT2_NATIVE_CUDA
    {"check-vram reserve-ram drain-slots spill-io-threads allow-ram-temp adaptive-cpu pipeline-peer-copy", plots, Value::runtime},
#else
    {"check-vram reserve-ram drain-slots spill-io-threads allow-ram-temp adaptive-cpu pipeline-peer-copy sycl-cpu-test", plots, Value::runtime},
#endif
    {"temp-dir", plot_resources, Value::text}, {"temp-dirs", "plan fill grow", Value::text},
    {"capacity-bytes temp-capacity-bytes window-bytes", build_group, Value::bytes, {}, 1},
    {"scratch-write-limit", build_group, Value::scratch_limit},
    {"leave-free headroom-bytes", build_group, Value::bytes},
    {"checkpoint-bytes", build_group, Value::bytes, "auto", 1},
    {"destination-temp", build_group, Value::choice, "on off hdd ssd"},
    {"construction", build_group, Value::choice, "auto incremental staged merged external"},
    {"member-storage", build_group, Value::choice, "raw compact"},
    {"io-overlap cache-release", build_group, Value::choice, "on off"},
    {"generation-overlap", build_group, Value::choice, "auto on off"},
    {"backend", build_group, Value::choice, "auto gpu cpu"},
    {"device", "plot batch plan fill grow compute.join", Value::device, {}, 0, INT_MAX},
    {"workers", build_group, Value::integer, {}, 0, 1024},
    {"batch-members", build_group, Value::integer, {}, 1, 65535},
    {"max-members", "grow", Value::integer, {}, 1, 65535},
    {"group-members", "plot", Value::integer, {}, 1, 65535}, {"group-members", farm, Value::integer, "auto", 1, 65535},
    {"max-groups max-total-members", farm, Value::integer, {}, 1},
    {"pace", "fill", Value::pace},
    {"alternative", "plan", Value::alternatives},
    {"destination", farm_control, Value::text},
    {"from-plan", "plan fill status pause drain resume retire", Value::text},
    {"save-plan paths-from paths0-from discover-drives mounts-under farm-config", farm, Value::text},
    {"exclude-destination", "plan fill resume retire", Value::text},
    {"save-profile", "plan", Value::text}, {"resource-setting", farm, Value::text},
    {"farming-reader", farm, Value::choice, "cached sparse stateless"}, {"farming-objective", farm, Value::choice, "auto idle latency energy"},
    {"farming-standby-seconds farming-wake-ms", farm, Value::integer, {}, 0, UINT32_MAX},
    {"farming-cores farming-lookup-workers", farm, Value::integer, {}, 1, 1024},
    {"farming-filter-bits farming-future-filter-bits", farm, Value::integer, {}, 0, 13},
    {"farming-memory-bytes", farm, Value::bytes, {}, 1}, {"farming-index-cache-bytes", farm, Value::bytes},
    {"farming-cpu-work-weight farming-io-work-weight farming-chain-us-per-member farming-max-eligible-groups", farm, Value::integer, {}, 1},
    {"farming-index-ns-per-entry", farm, Value::integer},
    {"farming-deadline-ms", farm, Value::integer, {}, 1},
    {"farming-deadline-ms", "compute.join", Value::integer, {}, 1, UINT_MAX},
    {"harvester chia-root chia-executable", "plan fill status", Value::text},
    {"chia-root chia-executable", "doctor", Value::text},
    {"farm-adapter", "plan fill status", Value::choice, "chia gigahorse drchia"},
    {"harvester", "compute.join", Value::choice, "local"}, {"chia-root", "compute.join", Value::text},
    {"farm-adapter-timeout-ms", farm, Value::integer, {}, 1, 3600000},
    {"replot-verification", farm, Value::choice, "structural sampled strict"},
    {"replot-confirmation", farm, Value::choice, "directory file"},
    {"replot-proof-first-groups replot-proof-every-groups", farm, Value::integer},
    {"replot-inventory replot-source-root replot-exclude-root", farm, Value::text},
    {"replot-objective", farm, Value::choice, "balanced continuity fastest efficient"},
    {"replot-max-source-files", farm, Value::integer, {}, 1}, {"replot-max-source-bytes", farm, Value::bytes, {}, 1},
    {"replot-delete-ahead", farm, Value::bytes, "auto off"}, {"reclaim-before-bytes", farm, Value::bytes},
    {"calibration-samples", "plan", Value::integer, {}, 1, 1024},
    {"calibration-timeout-ms", "plan", Value::integer, {}, 1, UINT_MAX}, {"calibration-memory-bytes", "plan", Value::bytes, {}, 1},
    {"compute", "plot batch plan fill grow status", Value::choice, "auto off"},
    {"compute-local", build_group, Value::choice, "on off"},
    {"compute-directory", "plot batch plan fill grow status doctor", Value::text, {}, 1, 4096},
    {"compute-broker", "plot batch plan fill grow status", Value::endpoint, "auto", 1, 4096},
    {"compute-listen compute-advertise", build_group, Value::endpoint, {}, 1, 4096},
    {"compute-ca compute-cert compute-key", build_group, Value::text, {}, 1, 4096},
    {"compute-owner-id", build_group, Value::text, {}, 1, 128},
    {"compute-output", build_group, Value::choice, "auto packed encoded"},
    {"compute-writers", build_group, Value::integer, "auto", 1, 1024},
    {"compute-inflight", build_group, Value::integer, {}, 1, 1024},
    {"compute-timeout-ms", build_group, Value::integer, {}, 1, UINT_MAX},
    {"compute-socket-timeout-ms", build_group, Value::integer, {}, 1, group_grow::pool::max_socket_timeout_ms},
    {"compute-frame-bytes", build_group, Value::bytes, {}, group_grow::pool::min_worker_frame_bytes, 16ULL << 20},
    {"compute-codec-ram", build_group, Value::bytes, "auto"},
    {"offer-cpus offer-slots", "plot batch plan fill grow compute.create compute.configure compute.join", Value::integer, {}, 0, 1024},
    {"offer-ram offer-vram", "plot batch plan fill grow compute.create compute.configure compute.join", Value::bytes},
    {"offer-backend", "plot batch plan fill grow compute.create compute.configure compute.join", Value::choice, "auto cpu gpu"},
    {"directory", "compute", Value::text},
    {"name", "compute.create compute.invite compute.join compute.plotting.add-pool", Value::printable_name, {}, 1, 64},
    {"invitation", "compute.join compute.plotting.add-pool", Value::text},
    {"pool", "compute.configure compute.join compute.leave compute.plotting compute.status compute.pause compute.drain compute.resume", Value::pool_id},
    {"join-policy", "compute.create compute.configure compute.join compute.plotting.add-pool", Value::choice, "open approve code invite"},
    {"broker-policy", "compute.create compute.configure compute.broker", Value::choice, "open approve code invite"},
    {"interface", "compute.create compute.configure compute.join compute.plotting.add-pool", Value::saved_interface, "auto"},
    {"interface", "compute.broker compute.discover", Value::text},
    {"interface", "compute.firewall", Value::firewall_interface},
    {"discovery", "compute.create compute.configure compute.join compute.plotting.add-pool compute.broker compute.firewall", Value::choice, "on off true false"},
    {"pairing", "compute.broker", Value::choice, "on off"},
    {"lend-when", "compute.create compute.configure compute.join", Value::choice, "available idle"},
    {"broker-port", "compute.configure compute.create", Value::integer, {}, 1, UINT16_MAX},
    {"worker-port", "compute.configure compute.create compute.join", Value::integer, {}, 0, UINT16_MAX},
    {"max-brokers", "compute.configure compute.create compute.join", Value::integer, {}, 1, 4096},
    {"broker", "compute.configure compute.join compute.plotting.add-pool compute.status", Value::endpoint, "auto"},
    {"broker", "compute.approve compute.deny compute.pause compute.drain compute.resume", Value::endpoint},
    {"worker", status, Value::endpoint}, {"listen", "compute.join compute.broker compute.firewall", Value::endpoint},
    {"advertise", "compute.join", Value::endpoint}, {"ca cert key", "compute.join compute.status", Value::text},
    {"tls-ca tls-cert tls-key", "compute.broker", Value::text},
    {"max-frame-bytes", "compute.join", Value::bytes, {}, group_grow::pool::min_worker_frame_bytes, group_grow::pool::max_network_frame_bytes},
    {"max-task-bytes", "compute.join", Value::bytes, {}, group_grow::pool::min_worker_frame_bytes, UINT32_MAX},
    {"generation-threads", "compute.join", Value::integer, {}, 0, 1024},
    {"max-window-chunks task-timeout-ms", "compute.join", Value::integer, {}, 1, UINT_MAX},
    {"max-batch-members", "compute.join", Value::integer, {}, 1, group_grow::pool::max_generation_batch_members},
    {"tls-timeout-ms", "compute.join", Value::integer, {}, 1, group_grow::pool::max_socket_timeout_ms},
    {"timeout-ms", "plan fill status", Value::integer, {}, 100, 3600000},
    {"timeout-ms", "compute.discover compute.status compute.pause compute.drain compute.resume", Value::integer, {}, 100, 60000},
    {"timeout-ms lease-ms worker-ms idle-ms", "compute.broker", Value::integer, {}, 1, 3600000},
    {"limit", status, Value::integer, {}, 1, 4096},
    {"max-connections max-workers max-owners", "compute.broker", Value::integer, {}, 1, 4096},
    {"control-threads", "compute.broker", Value::integer, {}, 1, 64},
    {"max-tasks", "compute.broker", Value::integer, {}, 1, 1048576}, {"owner-share", "compute.broker", Value::owner_share},
    {"firewall", "compute.firewall", Value::choice, "ufw firewalld windows"},
    {"role", "compute.firewall", Value::choice, "worker broker both"}, {"role", "compute.service", Value::choice, "worker broker"},
    {"from", "compute.firewall", Value::firewall_source}, {"zone", "compute.firewall", Value::identifier, {}, 1, 64},
};

inline std::string_view long_option(std::string_view key, std::string_view section)
{
    if (key.starts_with("--")) return key.substr(2);
    if (!key.starts_with('-')) return key;
    // A shared short option is interpreted by the command that consumes it.
    // At the top level validate the wider of its two accepted types.
    bool const defaults = section.empty() || section == "defaults";
    if (key == "-n") return (defaults || section == "verify") ? "trials" : "num";
    if (key == "-d") return (defaults || section == "parity-check") ? "dir" : "devices";
    static constexpr std::pair<std::string_view, std::string_view> aliases[] = {
        {"-v","verbose"}, {"-q","quiet"}, {"-r","resume"}, {"-G","gpu-all"}, {"-P","profile"}, {"-T","testnet"},
        {"-k","k"}, {"-s","strength"}, {"-g","collection"}, {"-i","plot-index"}, {"-o","out"},
        {"-f","farmer-pk"}, {"-p","pool-pk"}, {"-c","pool-contract-address"}, {"-S","seed"},
        {"-M","max-host-ram"}, {"-t","temp-dir"}, {"-j","workers"}, {"-F","from-plan"},
        {"-m","memo"}, {"-N","out-name"}
    };
    for (auto [alias, name] : aliases) if (key == alias) return name;
    return {};
}

inline bool integer(std::string_view text, uint64_t& number, bool signed_syntax)
{
    if (signed_syntax) {
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.remove_prefix(1);
        bool const negative = text.starts_with('-');
        if (negative || text.starts_with('+')) text.remove_prefix(1);
        if (negative && text.find_first_not_of('0') != text.npos) return false;
    }
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), number);
    return ec == std::errc{} && end == text.data() + text.size();
}

inline bool valid_scalar(Rule const& rule, std::string_view section, std::string const& flag, std::string const& value)
{
    if (has_word(rule.choices, value)) return true;
    uint64_t number = 0;
    bool const signed_syntax = !rule.sections.starts_with("compute") && !flag.starts_with("--compute-") &&
        !flag.starts_with("--offer-") && (section.empty() || section == "defaults" || section == "plot" ||
        section == "batch" || section == "bench" || section == "verify");
    switch (rule.type) {
    case Value::text: return !value.empty() && value.size() <= rule.maximum;
    case Value::filename:
        if (!value.empty()) validate_batch_output_name(value);
        return true;
    case Value::choice: return false;
    case Value::device:
        if (value.starts_with("pci:")) return !pci_identity(std::string_view(value).substr(4)).empty();
        [[fallthrough]];
    case Value::integer:
        return integer(value, number, signed_syntax) && number >= rule.minimum && number <= rule.maximum;
    case Value::bytes:
        return parse_byte_size(value, number, has_word(rule.choices, "min")) && number >= rule.minimum && number <= rule.maximum;
    case Value::plot_k: return integer(value, number, signed_syntax) && supported_plot_k(number);
    case Value::devices:
    case Value::verify_devices: {
        BatchOptions selection;
        return rule.type == Value::verify_devices ? parse_verify_devices_arg(value, selection) : parse_devices_arg(value, selection);
    }
    case Value::runtime: {
        PlotRuntimeOptions options;
        set_plot_runtime_option(flag, value, options);
        return true;
    }
    case Value::hex: {
        auto const digits = flag == "--pool-ph" ? pool_puzzle_hash_hex(value) : std::string_view(value);
        return digits.size() % 2 == 0 && digits.size() / 2 >= rule.minimum && digits.size() / 2 <= rule.maximum &&
            digits.find_first_not_of("0123456789ABCDEFabcdef") == digits.npos;
    }
    case Value::decimal: {
        char* end = nullptr;
        errno = 0;
        auto size = std::strtod(value.c_str(), &end);
        return end == value.data() + value.size() && errno != ERANGE && std::isfinite(size) && size > 0;
    }
    case Value::address: {
        std::array<uint8_t, 32> hash{};
        return pos2_keygen_decode_address(value.c_str(), hash.data()) == POS2_OK;
    }
    case Value::tiers: parse_pipeline_tiers(value); return true;
    case Value::pace: parse_fill_pace(value); return true;
    case Value::scratch_limit: {
        bool daily = false;
        return parse_scratch_write_limit(value, number, daily);
    }
    case Value::alternatives: farming_alternative_names(value); return true;
    case Value::endpoint:
        if (value.size() > rule.maximum) return false;
        group_grow::pool::parse_endpoint(value); return true;
    case Value::identifier: return group_grow::pool::identifier(value, rule.maximum);
    case Value::printable_name: return group_grow::pool::printable_name(value, rule.maximum);
    case Value::saved_interface: return group_grow::pool::valid_saved_interface(value);
    case Value::firewall_source: validate_firewall_source(value); return true;
    case Value::firewall_interface: return !value.empty() && valid_windows_firewall_interface(value);
    case Value::pool_id:
        return value.size() >= 4 && value.size() <= 64 && value.find_first_not_of("0123456789abcdef") == value.npos;
    case Value::owner_share: {
        auto split = value.rfind(':');
        return split != value.npos && group_grow::pool::identifier(std::string_view(value).substr(0, split), 256)
            && integer(std::string_view(value).substr(split + 1), number, false)
            && number >= 1 && number <= 1000000;
    }
    case Value::flag: break;
    }
    return false;
}

struct Argument {
    std::string flag;
    std::optional<std::string> value;
};

// Resolve choices whose *earlier* spelling would otherwise be validated
// by the wrong parser, add an unwanted scratch path or select two pool keys.
// Keep repeatable settings within one layer and leave farm safety limits
// to their dedicated checks.
inline std::string_view selection(std::string_view key, std::string_view command)
{
    auto const name = long_option(key, command);
    if (command == "plan" || command == "fill") {
        if (name == "resume" || name == "no-resume") return "resume";
        if (name == "replot" || name == "no-replot") return "replot";
        if (name == "replot-objective") return name;
    }
    if (name == "pool-pk" || name == "pool-ph" || name == "pool-contract-address") return "pool-contract-address";
    if (name == "temp-dirs") return "temp-dir";
    if (name == "quiet" || name == "verbose") return "verbosity";
    if (has_word(status, command) && (name == "worker" || name == "broker")) return "routes";
    if (has_word("devices temp-dir max-host-ram group-members tier harvester farming-deadline-ms timeout-ms "
                 "num trials interface broker compute", name)) return name;
    return {};
}

inline bool connection_option(std::string_view key)
{
    if (key.starts_with("--compute-")) key.remove_prefix(10);
    else if (key.starts_with("--pool-")) key.remove_prefix(7);
    else return false;
    return has_word("broker ca cert key listen advertise", key);
}

// When walking explicit arguments, do not treat a filename or another
// option's value as an override. Farm path lists have their own parser.
inline unsigned option_values(std::string_view key, std::string_view command)
{
    if (!key.starts_with('-') || key == "--no-incremental" || key == "--no-discovery") return 0;
    auto name = long_option(key, command);
    if (name.starts_with("no-")) name.remove_prefix(3);
    for (auto const& rule : rules)
        if (rule.type == Value::flag && has_word(rule.names, name) && applies(rule.sections, command)) return 0;
    return 1;
}

// Shared sections are validated against the whole command family. Resolve
// overloaded short options again in the command that will consume them.
inline bool accepts(std::string_view command, Argument const& argument)
{
    auto name = long_option(argument.flag, command);
    if (name.starts_with("no-")) name.remove_prefix(3);
    std::string alias;
    if (name.starts_with("pool-") && is_group_command(command))
        alias = "compute-" + std::string(name.substr(5));
    for (auto const& rule : rules)
        if ((has_word(rule.names, name) || has_word(rule.names, alias)) && applies(rule.sections, command))
            // Worker controls and approvals only accept concrete broker addresses.
            return rule.type != Value::endpoint || argument.value != "auto" || has_word(rule.choices, "auto");
    return false;
}

inline Argument argument(ConfigFile const& config, std::string const& section, std::string const& key, std::string const& value)
{
    auto name = long_option(key, section);
    bool const negated = name.starts_with("no-");
    if (negated) name.remove_prefix(3);
    auto const flag = "--" + std::string(name);
    // Group commands also accept their original --pool-* compute options.
    // Preserve configurations using the same spelling as the command line.
    std::string compute_name;
    if (name.starts_with("pool-") && (section.empty() || section == "defaults" || is_group_command(section)))
        compute_name = "compute-" + std::string(name.substr(5));
    bool known = false;
    for (auto const& rule : rules) {
        if ((!has_word(rule.names, name) && !has_word(rule.names, compute_name)) || !applies(rule.sections, section)) continue;
        if (group_option_values(flag) > 1)
            throw std::invalid_argument(flag + " requires two separate paths. Supply both on the command line or in an argument file");
        if (rule.type == Value::flag || (negated && name == "discovery")) {
            auto enabled = config.get_bool(section, key);
            if (!enabled) throw std::invalid_argument(flag + " requires a boolean value");
            if (negated) *enabled = !*enabled;
            if (name == "testnet" && *enabled) throw std::invalid_argument("PoS2 1.0 removed testnet-specific plots");
            if (name == "discovery") return {flag, *enabled ? "on" : "off"};
            return {*enabled ? flag : "--no-" + std::string(name), {}};
        }
        if (negated) continue;
        known = true;
        if (valid_scalar(rule, section, flag, value))
            return {key.starts_with('-') ? key : flag, value};
    }
    if (!known) throw std::invalid_argument("unknown configuration option " + key);
    throw std::invalid_argument("invalid value for " + flag);
}

} // namespace config_detail
} // namespace pos2gpu
