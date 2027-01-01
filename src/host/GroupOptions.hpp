#pragma once
#include "host/DashboardAppearance.hpp"
#include "host/GroupFarmPace.hpp"
#include "host/GroupScratchBudget.hpp"
#include "host/PlotParameters.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace group_grow { struct FarmingProfile; struct WorkerConfig; struct WorkerTaskAdmission; struct ProgressRegistry; class DiskIoGovernor; struct WorkerIdentityReservation; class DashboardTerminal; class DashboardJob; class DashboardWeb; }

namespace group_grow::pool { struct WorkerHardware; }

namespace pos2gpu {
inline std::vector<std::string> farming_alternative_names(std::string const& requested)
{
    std::vector<std::string> result;
    size_t first = 0;
    while (first < requested.size())
    {
        auto const comma = requested.find(',', first);
        auto name = requested.substr(first, comma == std::string::npos ? std::string::npos : comma - first);
        bool const known = name == "capacity" || name == "memory" || name == "eligible-groups" ||
            name == "deadline" || name == "cpu-cores" || name == "lookup-workers";
        if (!known || std::find(result.begin(), result.end(), name) != result.end())
            throw std::invalid_argument("--alternative requires distinct assessed resource names, or capacity alone");
        result.push_back(std::move(name));
        if (comma == std::string::npos) break;
        first = comma + 1;
        if (first == requested.size()) throw std::invalid_argument("--alternative has an empty name");
    }
    if (result.empty() || (result.size() > 1 && std::find(result.begin(), result.end(), "capacity") != result.end()))
        throw std::invalid_argument("capacity must be selected alone; resource alternatives can be comma-separated");
    return result;
}

class ComputeSession;
class PlottingWorkerIdentity;
struct GroupLocalDevice
{
    int device = 0;
    std::string tier = "auto";
    std::vector<int> cpu_affinity;
};

struct GroupComputeOptions
{
    std::string pool_broker, pool_owner, pool_ca, pool_cert, pool_key, pool_listen, pool_advertise;
    std::string compute_mode = "auto", pool_directory, pool_server_name, pool_session_owner;
    bool automatic_compute = false, automatic_local_compute = true, pool_owner_explicit = false;
    bool create_fill_pool = false;
    std::shared_ptr<ComputeSession> compute_session;
    std::shared_ptr<PlottingWorkerIdentity> plotting_worker_identity;
    std::shared_ptr<group_grow::WorkerIdentityReservation> compute_worker_reservation;
    std::function<void()> compute_admit_session;
    std::function<void(group_grow::WorkerConfig const&)> compute_admit_worker;
    std::function<void(std::string const&, group_grow::pool::WorkerHardware const&)> compute_admit_remote;
    std::function<void(group_grow::WorkerTaskAdmission const&)> compute_admit_task;
    std::string pool_offer_backend = "cpu", pool_output = "auto";
    std::vector<GroupLocalDevice> automatic_devices;
    unsigned pool_writers = 0;
    uint64_t pool_offer_ram = 0, pool_offer_cpus = 0, pool_offer_vram = 0, pool_offer_slots = 1, pool_inflight = 64;
    uint64_t pool_offer_ram_limit = 0, pool_offer_cpu_limit = 0, pool_offer_vram_limit = 0;
    uint64_t pool_timeout_ms = 3600000, pool_socket_timeout_ms = 30000, pool_frame_bytes = 1024 * 1024;
    uint64_t pool_codec_ram = 0;
    bool pool_codec_auto = true, pool_offer_backend_set = false;
};

struct GroupOptions : GroupComputeOptions
{
    std::function<void(std::filesystem::path const&, std::string const&, bool, std::stop_token,
        std::function<void(std::string)> const&)> change_plotting_pool;
    std::string command, program = "xchplot2", config_path;
    // Keep invocation-only controls out of the portable farm review.
    std::map<std::string, std::string> runtime_settings;
    std::set<std::string> specified;
    bool json = false, quiet = false, verbose = false, progress = false, report_metrics = true;
    bool progress_json = false;
    group_grow::DashboardStart tui = group_grow::DashboardStart::off;
    group_grow::DashboardAppearanceOptions appearance;
    std::chrono::steady_clock::time_point command_started = std::chrono::steady_clock::now();
    std::shared_ptr<group_grow::DashboardTerminal> dashboard;
    std::shared_ptr<group_grow::DashboardWeb> web;
    std::shared_ptr<group_grow::DashboardJob> dashboard_job;
    std::shared_ptr<group_grow::ProgressRegistry> parent_progress;
    uint64_t parent_assembled = 0;
    std::function<bool()> cancelled;
    std::function<void(std::filesystem::path const&, uint16_t, uint64_t, bool)> on_output;
    // Migration constructs at a private stage and publishes through its journal.
    bool migration_stage = false;
    group_grow::FillPace pace;
    std::filesystem::path target, fixtures, manifest, save_plan, from_plan, save_profile;
    std::filesystem::path replot_inventory;
    bool replot = false, replot_disabled = false, discover_farm = false, discover_farm_set = false;
    std::vector<std::filesystem::path> farm_configs, excluded_destinations, inventory_roots;
    std::string farm_adapter = "chia";
    uint64_t farm_adapter_timeout_ms = 180000;
    bool farm_adapter_set = false, farm_adapter_timeout_set = false;
    bool chia_root_set = false, chia_executable_set = false, farming_profile_set = false;
    bool inherited_chia_paths = false;
    bool deferred_reader_selection = false;
    std::optional<uint64_t> replot_delete_ahead_bytes; // automatic when unset, replacement-first when zero
    std::string replot_objective = "balanced";
    std::vector<std::filesystem::path> replot_source_roots, replot_exclude_roots;
    uint64_t replot_max_source_files = 0, replot_max_source_bytes = 0;
    bool replot_status = false, replot_revalidate = false;
    bool status_watch = false, status_inspect = false, status_live = false, status_web = false;
    std::filesystem::path status_web_directory;
    uint64_t status_timeout_ms = 5000;
    std::string farm_action;
    std::string expected_scope;
    std::string farming_alternative;
    std::vector<std::string> farming_resource_settings;
    bool policy_only = false, upgrade_job = false;
    bool control_starts_work() const
    {
        // Retirement may need to finish partially constructed files.
        return !policy_only && (farm_action == "resume" || farm_action == "retire");
    }
    std::vector<std::filesystem::path> action_destinations;
    std::optional<std::string> replot_verification;
    std::optional<std::string> replot_confirmation;
    std::optional<uint64_t> replot_proof_first_groups, replot_proof_every_groups;
    std::vector<std::filesystem::path> assessment_plans;
    std::vector<std::filesystem::path> calibration_plots;
    uint64_t calibration_samples = 16, calibration_timeout_ms = 30000, calibration_memory_bytes = 512 * 1024 * 1024;
    std::vector<std::filesystem::path> destinations, temporary, mounts_under;
    std::vector<size_t> positional_destination_indices;
    std::vector<std::filesystem::path> positional_mount_roots;
    // After selection, positional indices no longer address the expanded list.
    std::set<std::filesystem::path> positional_fallbacks;
    std::string parent_farming_job; // A management command stays with the job selected through its recorded parent.
    std::map<std::filesystem::path, std::string> implicit_mount_destinations;
    // Includes explicit --discover-drives roots even when used for inventory only.
    std::map<std::filesystem::path, std::pair<std::string, uint64_t>> discovered_mounts;
    bool directory_only = false;
    std::vector<std::pair<std::filesystem::path, uint64_t>> full_destinations;
    std::map<std::filesystem::path, std::string> skipped_destinations;
    std::set<std::filesystem::path> skipped_farm_config_paths;
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> relocations;
    std::optional<std::string> group, memo;
    std::optional<std::string> farmer, pool_pk, pool_ph, pool_address, seed;
    std::optional<std::string> seed_owner;
    std::optional<uint64_t> k, strength, collection;
    // A saved job can supply k after compute discovery. Probe with the
    // smallest compatible member until we know which shapes it needs.
    std::pair<uint8_t, uint8_t> initial_compute_shape() const
    {
        auto const s = strength.value_or(plot_format::min_strength);
        if (!k)
            for (auto size : plot_format::sizes)
                if (supported_plot_strength(size, s)) return {size, uint8_t(s)};
        auto const size = k.value_or(plot_format::farming_k);
        validate_plot_parameters(size, s);
        return {uint8_t(size), uint8_t(s)};
    }
    bool fixed_collection = false; // Saved fixed assignments and the standalone reference runner.
    bool k_set = false, strength_set = false, collection_set = false;
    // Zero is resolved from available host memory before planning or plotting.
    uint64_t max_ram = 0;
    // Preserve an explicit combined budget while migration re-observes its
    // effective allocation at stopped construction boundaries.
    bool max_ram_set = false, workers_set = false, device_set = false;
    uint64_t max_ram_limit = 0;
    uint64_t capacity = 0, headroom = 64 * 1024 * 1024, temporary_capacity = 0;
    std::shared_ptr<group_grow::ScratchWriteBudget> scratch_writes;
    bool scratch_unlimited = false;
    std::string scratch_write_setting() const
    {
        if (scratch_unlimited) return "unlimited";
        return scratch_writes ? scratch_writes->setting() : std::string{};
    }
    uint64_t window = 16 * 1024 * 1024, workers = 0, batch = 65535, max_members = 65535;
    uint64_t group_members = 0, max_groups = UINT64_MAX, max_total_members = UINT64_MAX;
    static constexpr uint64_t default_checkpoint_bytes = 256ull * 1024 * 1024;
    uint64_t checkpoint_bytes = default_checkpoint_bytes, device = 0;
    // Protected runs have already bound their reviewed physical GPU.
    std::string device_pci;
    int gpu_device_id() const;
    std::string devices, local_device_backend;
    std::vector<GroupLocalDevice> local_devices;
    auto const& generation_devices() const { return local_devices.empty() ? automatic_devices : local_devices; }
    // A reviewed migration runs a single producer. Its CPU generator can
    // inherit the union of the selected NUMA nodes within that same grant.
    std::vector<int> producer_cpu_affinity;
    auto const& native_cpu_affinity() const
    {
        // Keep the original selection available if a pool attaches later.
        if (!local_compute && local_devices.size() == 1 && !local_devices.front().cpu_affinity.empty())
            return local_devices.front().cpu_affinity;
        return producer_cpu_affinity;
    }
    std::vector<GroupLocalDevice> replot_gpu_devices;
    bool local_compute = false;
    std::string backend = "cpu";
    std::string tier = "auto";
    std::string member_storage = "compact";
    std::string construction = "auto";
    // The CLI resolves its default after reading explicit temporary directories.
    std::string destination_temp = "off";
    bool destination_temp_set = false;
    bool temporary_from_policy = false;
    std::string_view destination_temp_for(bool separate_scratch) const
    {
        if (destination_temp_set || temporary_from_policy) return destination_temp;
        return separate_scratch ? "off" : "on";
    }
    void check_fresh_scratch_limit() const
    {
        if (temporary_capacity && temporary.empty() && destination_temp == "off")
            throw std::runtime_error("--temp-capacity-bytes requires --temp-dir DIR or --destination-temp on. "
                "To plot without scratch, omit --temp-capacity-bytes.");
    }
    std::filesystem::path unavailable_scratch;
    bool io_overlap = true, generation_overlap = true, cache_release = true;
    bool window_set = false, checkpoint_set = false, generation_overlap_auto = true;
    bool backend_set = false;
    bool resume = false, group_auto = false, plan_only = false, directory_farm = false, metadata_only = false, assess_jobs = false;
    bool compare = false;
    bool resume_set = false;
    bool calibrate = false, calibration_worker = false;
    bool replot_proof_worker = false, replot_structure_worker = false, replot_content_check = false;
    uint64_t replot_proof_cpus = 0, replot_proof_solves = 1;
    bool protected_resources = false;
    bool reuse_scratch_cache() const
    {
        return cache_release && io_overlap && !protected_resources && !specified.contains("--cache-release");
    }
    std::shared_ptr<group_grow::DiskIoGovernor> disk_io;
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> harvester_logs;
    uint64_t protected_gpu_bytes = 0;
    bool inventory = false;
    bool extend = false, update = false, cancel_update = false, allow_missing = false;
    bool repair_only = false;
    std::filesystem::path repair_damaged;
    bool capacity_set = false, headroom_set = false, group_members_set = false, max_groups_set = false, max_total_members_set = false;
    std::optional<std::string> farming_reader, farming_objective;
    std::optional<uint64_t> farming_standby_seconds, farming_wake_ms;
    std::optional<uint64_t> farming_cores, farming_lookup_workers, farming_memory, farming_index_cache, farming_filter_bits, farming_future_filter_bits, farming_deadline_ms, farming_chain_us, farming_index_ns;
    std::optional<uint64_t> farming_cpu_work_weight, farming_io_work_weight, farming_max_eligible_groups;
    std::filesystem::path farming_profile_path, chia_root, chia_executable;
    bool farming_detect_local = false, farming_observation_off = false;
    std::optional<std::pair<uint8_t, uint8_t>> farming_observed_filter;
    std::shared_ptr<group_grow::FarmingProfile const> farming_profile;
    std::shared_ptr<std::string const> replot_local_profile;
    std::string replot_local_destination_temp;
    // Explicit connection choices survive local profile/job continuation.
    // The snapshot precedes enrollment/default resolution and RAM partitioning.
    std::map<std::string, std::string> compute_settings;
    std::optional<GroupComputeOptions> compute_requested;
    bool reviewed_fill_pool = false; // The saved migration reserves shared compute.
    bool automatic_replot_pool = false; // New direct review, before a saved policy exists.
    bool retry_unpooled_generation = false; // This ordinary fill can retry with its original local budget.
    uint64_t compute_reserved_ram = 0;
    std::string compute_requested_backend;
    // Protected construction reserves the local CPU. The broker can still
    // select a GPU on an independent worker for an automatic request.
    std::string const& compute_backend() const
    { return compute_admit_remote && compute_requested_backend == "auto" ? compute_requested_backend : backend; }
};

// Resolve saved plotting sources and local offers before validating the job budget.
bool saved_compute_available(std::filesystem::path const& directory = {}, std::string* storage_owner = nullptr,
    bool include_fill_source = true);
void prepare_group_compute(GroupOptions&, bool use_saved_pool = true);
void configure_group_compute(GroupOptions&, bool use_saved_pool = true);
void configure_group_reader_options(GroupOptions&, bool migration);

} // namespace pos2gpu
