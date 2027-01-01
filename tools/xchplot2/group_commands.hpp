#pragma once

#include "host/GroupPlotter.hpp"
#include "size_options.hpp"
#include <filesystem>
#include <optional>

namespace pos2gpu {
inline constexpr std::string_view plot_format_warning =
    "WARNING: This format works on testnet11. These plots will not be valid on Chia mainnet.\n";
inline constexpr std::string_view plot_nft_notice =
    "PoS2 requires a v2 Plot NFT, even for self-pooling. Check current.version with chia plotnft inspect -i ID on the wallet machine.\n";
inline constexpr std::string_view og_plot_notice =
    "OG pool keys are for legacy tests only. For PoS2, use -c POOL_ADDRESS from a v2 Plot NFT, even for self-pooling.\n";
inline constexpr std::string_view replot_warning =
    "Replotting can permanently delete old plots. Keep mainnet plots out of replot jobs.\n";

inline constexpr std::string_view scratch_limit_help =
    "  --scratch-write-limit SIZE  external scratch across drives (new jobs default to unlimited)\n"
    "                           2TiB or unlimited applies to one run. 2TiB/day rolls over 24 hours.\n"
    "                           Saved fills remember the daily limit on this account.\n";
inline constexpr std::string_view construction_help =
    "  --destination-temp off|on|ssd|hdd  allow temporary files on destinations\n"
    "                           default on without --temp-dir; otherwise off\n"
    "  --temp-capacity-bytes N   temporary capacity per filesystem\n"
    "  --construction auto|incremental|staged|merged|external\n"
    "  --member-storage compact|raw  temporary member storage format\n"
    "  --window-bytes N          I/O window size in bytes\n";
inline constexpr std::string_view construction_io_help =
    "  --checkpoint-bytes SIZE|auto  bytes between recovery checkpoints (default auto)\n"
    "  --io-overlap on|off       overlap encoding and file I/O, default on\n"
    "  --generation-overlap auto|on|off  overlap GPU/CPU work within admitted budgets, default auto\n"
    "  --cache-release on|off    request early release of clean file pages (on) or skip it (off)\n"
    "                           Linux may cache SSD scratch for packing by default\n";
inline constexpr std::string_view shared_compute_help =
    "  --compute auto|off        use shared compute (auto) or run locally (off)\n"
    "  --compute-local on|off    use this machine for local generation, default on\n"
    "  --compute-directory DIR  saved pool membership directory\n"
    "  --compute-broker HOST:PORT --compute-owner-id ID\n"
    "  --compute-ca FILE --compute-cert FILE --compute-key FILE\n"
    "  --compute-inflight N --compute-codec-ram auto|N\n"
    "  --compute-output auto|packed|encoded --compute-writers auto|N\n"
    "  --compute-timeout-ms N --compute-socket-timeout-ms N --compute-frame-bytes N\n"
    "  --compute-listen HOST:PORT --compute-advertise HOST:PORT\n"
    "  --offer-ram SIZE          optional local generation RAM cap within --max-host-ram (default automatic)\n"
    "  --offer-vram SIZE         optional local generation GPU memory cap\n"
    "  --offer-cpus N            optional local generation thread limit\n"
    "  --offer-slots N           maximum concurrent local generation tasks, 0 selects the default\n"
    "  --offer-backend auto|cpu|gpu  choose the local compute backend\n";

// chia plotnft inspect prints p2_singleton_puzzle_hash with a 0x prefix.
// Keep other hex options (keys, seeds and IDs) on their existing syntax.
inline std::string_view pool_puzzle_hash_hex(std::string_view value)
{
    if (value.size() == 66 && (value.starts_with("0x") || value.starts_with("0X"))) value.remove_prefix(2);
    return value;
}
inline bool is_group_command(std::string_view command)
{
    return command == "plan" || command == "fill" || command == "grow" || command == "status" ||
        command == "pause" || command == "drain" || command == "resume" || command == "retire";
}
inline unsigned group_option_values(std::string_view option)
{
    if (option == "--relocate" || option == "--harvester-log") return 2;
    if (option == "--" || !option.starts_with('-') || option == "--resume" || option == "-r" ||
        option == "--compare" || option == "--no-compare" ||
        option == "--no-resume" || option == "--plan-only" || option == "--no-plan-only" ||
        option == "--directory-only" || option == "--no-directory-only" ||
        option == "--metadata-only" || option == "--no-metadata-only" ||
        option == "--assess-jobs" || option == "--no-assess-jobs" ||
        option == "--inventory" || option == "--no-inventory" ||
        option == "--replot" || option == "--no-replot" || option == "--discover-farm" || option == "--no-discover-farm" ||
        option == "--status" || option == "--no-status" || option == "--revalidate" || option == "--no-revalidate" ||
        option == "--watch" || option == "--no-watch" || option == "--inspect" || option == "--no-inspect" ||
        option == "--web" || option == "--no-web" ||
        option == "--live" || option == "--no-live" ||
        option == "--calibrate" || option == "--no-calibrate" || option == "--calibration-worker" || option == "--replot-proof-worker" || option == "--replot-structure-worker" || option == "--replot-content-digest" ||
        option == "--json" || option == "--no-json" || option == "--quiet" || option == "--no-quiet" ||
        option == "-q" || option == "--verbose" || option == "--no-verbose" || option == "-v" ||
        option == "--tui" || option == "--no-tui" || option == "--progress" || option == "--no-progress" || option == "--progress-json" || option == "--help" || option == "--help-all" || option == "-h" ||
        option == "--extend" || option == "--no-extend" || option == "--update" || option == "--no-update" ||
        option == "--cancel-update" || option == "--no-cancel-update" ||
        option == "--policy-only" || option == "--no-policy-only" || option == "--upgrade-job" || option == "--no-upgrade-job" ||
        option == "--allow-missing" || option == "--no-allow-missing" || option == "--repair-only") return 0;
    return 1;
}
inline bool group_path_list_option(std::string_view option)
{
    return option == "--temp-dirs" || option == "--exclude-destination" || option == "--farm-config";
}
inline bool replot_delete_ahead_option(std::string_view option)
{
    return option == "--replot-delete-ahead" || option == "--reclaim-before-bytes";
}
inline std::optional<uint64_t> replot_delete_ahead_limit(std::string const& option, std::string const& value)
{
    if (option == "--reclaim-before-bytes") return compute_byte_size(value, option);
    if (value == "auto") return {};
    if (value == "off") return 0;
    uint64_t bytes = 0;
    if (!parse_byte_size(value, bytes)) throw std::invalid_argument(option + " requires auto, off or a size such as 8G");
    return bytes;
}
struct FarmOptionScope
{
    explicit FarmOptionScope(std::string_view command) : status_command(command == "status"),
        action(command == "pause" || command == "drain" || command == "resume" || command == "retire"),
        status(status_command) {}
    bool status_command, action, status, live = false, replot = false, replot_disabled = false;
    bool metadata_only = false, assess_jobs = false, calibrate = false, calibration_worker = false, inventory = false;

    void select(std::string_view key)
    {
        if (key == "--replot" || key == "--replot-inventory" || key == "--no-replot")
        {
            replot_disabled = key == "--no-replot";
            replot = !replot_disabled;
        }
        if (key == "--status" || key == "--no-status") status = status_command || key == "--status";
        else if (key == "--live" || key == "--no-live") live = key == "--live";
        else if (key == "--metadata-only" || key == "--no-metadata-only") metadata_only = key == "--metadata-only";
        else if (key == "--assess-jobs" || key == "--no-assess-jobs") assess_jobs = key == "--assess-jobs";
        else if (key == "--calibrate" || key == "--no-calibrate") calibrate = key == "--calibrate";
        else if (key == "--calibration-worker") calibration_worker = true;
        else if (key == "--inventory" || key == "--no-inventory") inventory = key == "--inventory";
    }
    bool inspection() const { return metadata_only || assess_jobs || calibrate || inventory; }
    // Only active configured mode switches need to reach the parser. Keep
    // conflicting active switches together so it can diagnose the conflict.
    std::optional<bool> configured_mode(std::string_view key) const
    {
        if (key == "--status" || key == "--no-status") return status && key == "--status";
        if (key == "--metadata-only" || key == "--no-metadata-only") return metadata_only && key == "--metadata-only";
        if (key == "--assess-jobs" || key == "--no-assess-jobs") return assess_jobs && key == "--assess-jobs";
        if (key == "--calibrate" || key == "--no-calibrate") return calibrate && key == "--calibrate";
        if (key == "--inventory" || key == "--no-inventory") return inventory && key == "--inventory";
        return {};
    }
    char const* restriction(std::string_view key) const
    {
        if (!status && !action && !inspection()) return nullptr;
        if (key == "--json" || (!calibration_worker && (key == "--max-host-ram" || key == "-M" || key == "--no-json" ||
            key == "--quiet" || key == "--no-quiet" || key == "-q" || key == "--verbose" || key == "--no-verbose" || key == "-v")))
            return nullptr;
        if (status || action)
        {
            if (key == "--timeout-ms" && status && !live) return "--timeout-ms requires status --live";
            bool const status_input = status && (key == "--status" || key == "--no-status" || key == "--watch" ||
                key == "--web" || key == "--no-web" || key == "--web-dir" ||
                key == "--no-watch" || key == "--progress-json" || key == "--tui" || key == "--no-tui" || group_grow::DashboardAppearanceOptions::accepts(key) || key == "--inspect" || key == "--no-inspect" ||
                key == "--live" || key == "--no-live" || key == "--timeout-ms" || (live && (key == "--compute" ||
                key == "--compute-directory" || key == "--compute-broker" || key == "--harvester" || key == "--farm-adapter" ||
                key == "--chia-root" || key == "--chia-executable")));
            bool const action_input = action && (key == "--destination" || key == "--exclude-destination" ||
                key == "--policy-only" || key == "--no-policy-only" || key == "--if-scope");
            if (!status_input && !action_input && key != "--from-plan" && key != "-F" && key != "--manifest")
                return action ? "farm control accepts one job selector, --destination, --policy-only, display or memory controls and, for resume or retire, --exclude-destination" :
                    "farm status accepts a job selector, display or memory controls, and explicit --live query inputs";
        }
        if (inspection())
        {
            bool const worker_option = key == "--calibration-worker" || key == "--calibration-samples" ||
                key == "--calibration-timeout-ms" || key == "--calibration-memory-bytes" || key == "--replot-proof-worker" ||
                key == "--replot-structure-worker" || key == "--replot-content-digest" || key == "--replot-proof-cpus" || key == "--replot-proof-solves";
            bool const calibration_input = !calibration_worker && (key == "--save-profile" || key == "--harvester" ||
                key == "--chia-root" || key == "--chia-executable" || key.starts_with("--farming-"));
            bool const inventory_input = inventory && (key == "--inventory" || key == "--no-inventory" || key == "--save-plan" ||
                key == "--paths-from" || key == "--paths0-from" || key == "--harvester" || key == "--chia-root" || key == "--chia-executable" ||
                key == "--discover-farm" || key == "--no-discover-farm" || key == "--farm-config" || key == "--resource-setting" ||
                key == "--save-profile" || key == "--farm-adapter" || key == "--farm-adapter-timeout-ms");
            if (!(key == "--metadata-only" || key == "--no-metadata-only" || key == "--assess-jobs" || key == "--no-assess-jobs" ||
                key == "--calibrate" || key == "--no-calibrate" || (calibrate && (worker_option || calibration_input)) ||
                inventory_input || (metadata_only && (key == "--from-plan" || key == "-F" || key == "--manifest"))))
                return "saved metadata, joint assessment and calibration modes accept only their explicit inputs and controls";
        }
        return nullptr;
    }
};
// Keep defaults that depend on the resolved job separate from explicit
// flags. A positional file may still turn out to be a saved plan.
struct GroupCommandDefaults
{
    std::string config_path, save_plan, replay_inventory;
    std::optional<uint64_t> replot_delete_ahead;
    std::vector<std::pair<std::string, std::string>> resume_checks;
    bool replot_disabled = false;
    bool inherited_chia_paths = false;
};
GroupOptions parse_group_options(int argc, char** argv, std::string_view command = {},
    GroupCommandDefaults const& defaults = {});
GroupOptions group_batch_options(BatchOptions const&, std::vector<std::string>, size_t devices_position = 0);
int run_group_command(std::string_view program, std::string_view command, std::vector<std::string> const&, std::chrono::steady_clock::time_point started,
    GroupCommandDefaults const& defaults);
int run_compute_broker(int argc, char** argv);
int run_compute_worker(int argc, char** argv, std::string_view program = "xchplot2");
int run_compute_pool_command(int argc, char** argv);
int run_compute_firewall(int argc, char** argv);
void change_dashboard_plotting_pool(std::filesystem::path const&, std::string const&, bool,
    std::stop_token, std::function<void(std::string)> const&);
int run_compute_membership(int argc, char** argv);
int run_compute_discover(int argc, char** argv);
int run_compute_approval(int argc, char** argv);
int run_compute_status(int argc, char** argv);
struct ComputeOutputOptions;
int set_worker_service(std::filesystem::path const&, bool install, ComputeOutputOptions const&);
int run_compute_service(int argc, char** argv, bool manage_worker_lifetime = true, bool restart_installed = false);
} // namespace pos2gpu
