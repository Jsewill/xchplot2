// Resolve positional parents, mounted drives and configured roots before
// selecting a job. Keep explicit mount identities for the writer's recheck.
#pragma once
#include "host/GroupFarmParent.hpp"
#include "host/GroupFarmReplotReview.hpp"

namespace group_grow::controller
{
inline farm::FarmAdapterTable replot_adapter_table(Arguments const& args)
{
    if (args.replot_local_profile)
    {
        std::istringstream file(*args.replot_local_profile);
        return farm::read_farm_adapters(file, replot_inventory_limits(args));
    }
    if (args.farming_profile_path.empty()) return {};
    auto file = replot_text_file(args.farming_profile_path);
    return farm::read_farm_adapters(file, replot_inventory_limits(args));
}

inline void check_discovered_mounts(Arguments const& args)
{
    for (auto const& [path, selection] : args.discovered_mounts)
        require_discovered_mount(path, selection);
}

// A path named both directly and through a parent is still a checked
// mount. It cannot fall back to its bare mountpoint if the drive vanishes.
inline bool positional_farming_fallback(Arguments const& args, fs::path const& path)
{
    return !args.positional_fallbacks.empty() && !args.discovered_mounts.contains(path) &&
        args.positional_fallbacks.contains(farming_mount_path(path));
}

inline bool check_system_destination(Arguments const& args, fs::path const& path, StorageDevice const& device,
    std::optional<StorageDevice>& system)
{
    if (!system) system = farming_system_storage();
    if (!shares_system_space(device, *system)) return false;
    // The app (and reviewed CLI starts) bind approval to the exact directory
    // identities in fill_scope. A changed drive invalidates that approval.
    if (!args.plan_only && args.expected_scope.empty())
        throw std::runtime_error("No drives are mounted beneath " + file_io::path_text(path) +
            ". Filling this folder could fill the system filesystem. Mount the intended drives and retry, "
            "or use --discover-drives DIR to require mounted drives. To use the folder itself, "
            "confirm with --directory-only and reserve space with --leave-free SIZE.");
    return true;
}

// A positional directory may be a saved member, an ordinary destination,
// or a container of mounted drives. File lists and reviewed inputs are exact.
inline void select_positional_farming_mounts(Arguments& args, std::map<fs::path, std::string>& explicit_mounts)
{
    bool const explicit_resume = (args.command == "plan" || args.command == "fill") && args.resume_set && args.resume;
    bool const management = args.replot_status || !args.farm_action.empty() || args.update || args.extend || args.cancel_update || explicit_resume;
    if ((!management && args.command != "plan" && args.command != "fill") ||
        !args.from_plan.empty() || !args.manifest.empty() || args.inventory || args.replot || args.metadata_only ||
        args.assess_jobs || args.calibrate || !args.relocations.empty() || args.upgrade_job || !args.farming_alternative.empty()) return;

    auto positions = args.positional_destination_indices;
    // A selectorless control addresses the current directory. Keep that
    // member for exclusions and private reviews even without a parent map.
    if (management && args.target.empty() && args.destinations.empty() && args.mounts_under.empty() &&
        !args.discover_farm && args.farm_configs.empty())
    {
        args.target = fs::current_path();
        positions.push_back(0);
    }
    if (args.directory_only || positions.empty()) return;
    std::vector<fs::path> inputs;
    if (!args.target.empty()) inputs.push_back(args.target);
    inputs.insert(inputs.end(), args.destinations.begin(), args.destinations.end());
    FarmingPathExclusions const exclusions(args.excluded_destinations);
    std::vector<fs::path> roots;
    std::vector<fs::path> parent(inputs.size());
    for (auto index : positions)
    {
        auto const& input = inputs.at(index);
        std::error_code error;
        if (!fs::is_directory(input, error) || farming_metadata_namespace(input) || exclusions.contains(input)) continue;
        parent[index] = farming_mount_path(file_io::resolved_path(input));
        roots.push_back(parent[index]);
    }
    if (roots.empty()) return;
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    args.positional_fallbacks.insert(roots.begin(), roots.end());
    std::map<fs::path, farming_parent_detail::Selection> saved;
    for (auto const& root : roots)
        if (auto record = saved_farming_parent(root, args.max_ram)) saved.emplace(root, std::move(*record));
    if (management && saved.empty()) return; // Explicit member directories and unregistered parents stay literal.
    auto const mounted = farming_destination_discovery(roots, true, !saved.empty(), args.max_ram);
    std::vector<fs::path> alternatives;
    for (auto const& path : mounted.selected)
        if (!exclusions.contains(path)) alternatives.push_back(path);
    for (auto const& [path, identity] : mounted.read_only)
        if (!exclusions.contains(path)) alternatives.push_back(path);
    for (auto const& path : inputs)
    {
        std::error_code error;
        if (fs::is_directory(path, error) && !exclusions.contains(path)) alternatives.push_back(path);
    }
    std::set<fs::path> expanded, chosen;
    for (auto const& root : roots)
    {
        auto below = [&](fs::path const& path) { return farming_mount_below(path, root); };
        std::vector<fs::path> children;
        bool has_mounts = false;
        for (auto const& mount : mounted.selected) if (below(mount))
        {
            has_mounts = true;
            if (!exclusions.contains(mount)) children.push_back(mount);
        }
        auto const record = saved.find(root);
        std::optional<std::vector<fs::path>> remembered;
        if (record != saved.end())
        {
            for (auto const& [path, identity] : mounted.read_only)
                if (below(path) && !exclusions.contains(path)) children.push_back(path);
            remembered = remembered_farming_parent(root, record->second, children, args.max_ram, alternatives, management);
            if (management && remembered)
            {
                require(args.parent_farming_job.empty() || args.parent_farming_job == record->second.job,
                    "the recorded parents select different farming jobs. Supply one job's member or manifest");
                args.parent_farming_job = record->second.job;
            }
        }
        if (!remembered)
        {
            if (management) continue;
            if (!has_mounts && std::none_of(mounted.skipped.begin(), mounted.skipped.end(),
                [&](auto const& skip) { return below(skip.first); })) continue;
            if (FarmingMetadataDirectory(root).recorded) continue;
        }
        expanded.insert(root);
        args.positional_fallbacks.erase(root);
        for (auto const& [path, reason] : mounted.skipped)
            if (below(path) && !exclusions.contains(path)) args.skipped_destinations.emplace(path, reason);
        if (remembered)
        {
            chosen.insert(remembered->begin(), remembered->end());
            for (auto const& path : children)
                if (std::find(remembered->begin(), remembered->end(), path) == remembered->end())
                    args.skipped_destinations.emplace(path, "outside the saved job. Supply this drive explicitly alongside a saved member to review adding it");
        }
        else chosen.insert(children.begin(), children.end());
        if ((!management || explicit_resume) && (remembered || !children.empty())) args.positional_mount_roots.push_back(root);
    }
    if (expanded.empty()) return;
    std::vector<fs::path> selected;
    std::set<fs::path> exact;
    for (size_t i = 0; i < inputs.size(); ++i) if (!expanded.contains(parent[i]))
    {
        selected.push_back(inputs[i]);
        exact.insert(file_io::resolved_path(inputs[i]));
    }
    for (auto const& path : chosen)
    {
        args.skipped_destinations.erase(path);
        auto const resolved = file_io::resolved_path(path);
        auto const blocked = mounted.read_only.find(path);
        if (blocked != mounted.read_only.end())
            require(args.plan_only || args.replot_status, "The saved farm drive is read-only: " + file_io::path_text(path) +
                ". Restore write access to the original drive and retry. Inspect the job with " +
                farming_next_command({"status", "--", file_io::path_text(path)}));
        auto const& identities = blocked == mounted.read_only.end() ? mounted.identities : mounted.read_only;
        auto const at = identities.find(path);
        if (at != identities.end()) args.discovered_mounts.emplace(resolved, mounted.selection(path));
        if (!exact.insert(resolved).second)
        {
            if (at != identities.end()) explicit_mounts.emplace(path, at->second);
            continue;
        }
        if (at != identities.end())
        {
            args.implicit_mount_destinations.emplace(path, at->second);
            if (resolved != path) args.implicit_mount_destinations.emplace(resolved, at->second);
        }
        selected.push_back(resolved);
    }
    if (selected.empty() && args.mounts_under.empty() && args.farm_configs.empty() && !args.discover_farm)
    {
        auto const root = file_io::path_text(*expanded.begin());
        std::string message = "no eligible mounted drives beneath " + root +
            ". Check mounts, permissions and exclusions, then repeat the command. To target the parent itself, preview it with " +
            farming_next_command({"plan", "--directory-only", "--", root});
        for (auto const& [path, reason] : args.skipped_destinations)
            message += "\n  " + file_io::path_text(path) + ": " + reason;
        throw std::runtime_error(message);
    }
    args.target = selected.empty() ? fs::path{} : selected.front();
    args.destinations.assign(selected.empty() ? selected.end() : std::next(selected.begin()), selected.end());
}


inline void discover_farm_destinations(Arguments& args, std::map<fs::path, std::string>& explicit_mounts)
{
    bool const configured = args.discover_farm || !args.farm_configs.empty() ||
        (args.replot && args.replot_inventory.empty() && !args.discover_farm_set);
    if (!configured && args.mounts_under.empty() && args.excluded_destinations.empty() && args.positional_mount_roots.empty()) return;
    // Exclusions protect a saved selection too. Only its loader knows the
    // recorded destinations and scratch roots, including any offline members.
    if (!configured && args.mounts_under.empty() && args.target.empty() && args.destinations.empty() &&
        (!args.from_plan.empty() || !args.manifest.empty())) return;
    std::vector<fs::path> roots;
    std::set<std::string> identities;
    bool const inventory_scope = args.inventory || args.replot;
    FarmingPathExclusions const exclusions(args.excluded_destinations);
    auto add = [&](fs::path const& input, bool from_config = false)
    {
        check_cancel(args); auto const path = file_io::resolved_path(input);
        bool const excluded = !inventory_scope && exclusions.contains(input);
        std::error_code error;
        bool const present = !excluded && fs::is_directory(path, error);
        if (excluded || (from_config && !inventory_scope && !present))
        {
            if (from_config)
            {
                args.skipped_destinations.emplace(path, excluded ? "excluded by --exclude-destination" :
                    "configured plot directory is unavailable. Check its path, permissions and original mount, then repeat discovery");
                args.skipped_farm_config_paths.insert(path);
            }
            return;
        }
        if (present)
        {
            if (!identities.insert(farming_directory_identity(path)).second) return;
        }
        else require(!inventory_scope, "farm directory is unavailable: " + file_io::path_text(input) +
            ". Reconnect the original drive so the complete farm workload can be inventoried");
        roots.push_back(path);
    };
    if (!args.target.empty()) add(args.target);
    for (auto const& path : args.destinations) add(path);
    std::map<fs::path, bool> configs;
    if (configured)
    {
        auto config = [&](fs::path path, bool required)
        {
            if (fs::is_directory(path)) path /= "config/config.yaml";
            path = file_io::resolved_path(path); configs[path] = configs[path] || required;
        };
        for (auto const& path : args.farm_configs) config(path, true);
        auto const adapters = replot_adapter_table(args);
        for (auto const& route : adapters.routes) config(route.options.root, true);
        if (!args.chia_root.empty()) config(args.chia_root, true);
        else if (adapters.routes.empty() && args.farm_configs.empty())
        {
            auto const root = profile_detail::chia_root({});
            if (!root.empty()) config(root / "config/config.yaml", false);
        }
        for (auto const& [path, required] : configs)
        {
            if (!required && !fs::exists(path)) continue;
            auto input = replot_text_file(path);
            auto const memory = args.max_ram / 16;
            auto const text = profile_detail::read_text(input, memory / 4);
            auto const dirs = farm::adapter_detail::RetirementConfigReader(text, memory).read(false);
            for (auto const& directory : dirs.directories) add(profile_detail::chia_root(file_io::native_path(directory)), true);
        }
    }
    for (auto const& root : args.mounts_under)
    {
        auto const found = farming_destination_discovery(root, args.max_ram);
        if (args.verbose) for (auto const& [path, reason] : found.skipped)
            std::cerr << "[fill] skipped " << file_io::path_text(path) << ": " << reason << '\n';
        for (auto const& path : found.selected)
        {
            add(path);
            if (inventory_scope || !exclusions.contains(path))
                args.discovered_mounts.emplace(file_io::resolved_path(path), found.selection(path));
            if (!inventory_scope && args.command == "fill" && !args.plan_only && !exclusions.contains(path))
                explicit_mounts.emplace(path, found.identities.at(path));
        }
    }
    if (inventory_scope)
    {
        args.inventory_roots = roots;
        std::erase_if(roots, [&](auto const& path) { return exclusions.contains(path); });
    }
    if (std::erase_if(args.temporary, [&](auto const& path) { return exclusions.excludes_directory(path); }) && args.temporary.empty())
        args.destination_temp_set = true; // An explicitly empty selection must survive saved-policy restoration.
    if (roots.empty() && !(args.inventory && !args.inventory_roots.empty()))
    {
        auto const preview = pos2gpu::shell_program() + (args.replot ?
            " plan --replot --no-discover-farm DIR" : " plan --directory-only DIR");
        if (!configured && args.excluded_destinations.empty() && !args.mounts_under.empty())
        {
            std::vector<std::string> inspect{"plan", "--verbose"};
            if (args.replot) inspect.insert(inspect.end(), {"--replot", "--no-discover-farm"});
            for (auto const& scope : args.mounts_under)
                inspect.insert(inspect.end(), {"--discover-drives", file_io::path_text(scope)});
            throw std::runtime_error("no eligible drives found. Check that the intended drives are mounted. "
                "To inspect the selection, run " + farming_next_command(inspect) +
                ". To preview a specific plot directory, use " + preview);
        }
        std::string message = "no eligible farm directories. ";
        if (args.replot)
        {
            if (configs.size() == 1) message += "Check the harvester plot directories in " + file_io::path_text(configs.begin()->first) + ". ";
            else if (!configs.empty()) message += "Check the plot directories in the selected farm configurations. ";
            if (!args.excluded_destinations.empty()) message += "Check --exclude-destination. ";
            message += "If your Chia data is elsewhere, set --chia-root DIR. To preview a specific plot directory, use " + preview;
        }
        else message += "Check --exclude-destination and the plot paths in your selected farm configuration, or use " + preview +
            " with an existing plot directory";
        for (auto const& [path, reason] : args.skipped_destinations)
            message += "\n  " + file_io::path_text(path) + ": " + reason;
        throw std::runtime_error(message);
    }
    args.target = roots.empty() ? fs::path{} : roots.front();
    args.destinations.assign(roots.empty() ? roots.end() : std::next(roots.begin()), roots.end());
}
} // namespace group_grow::controller
