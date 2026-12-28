// Resolve ordinary and migration jobs before preview, status or execution.
// Selection reads the saved scope. It never acquires ownership or writes state.
#pragma once
#include "host/GroupFarmDestinations.hpp"
#include "host/GroupComputeSettings.hpp"

namespace group_grow::controller
{
inline bool replot_handoff_complete(ReplotJournalSet const& journal)
{
    return journal.present && journal.state.phase == ReplotPhase::complete &&
        (!journal.authority || !journal.publication_pending(*journal.authority)) &&
        std::all_of(journal.replicas.begin(), journal.replicas.end(), [&](auto const& replica)
        { return !replica.available || !journal.publication_pending(replica); });
}

inline void require_external_replot_review(Arguments const& args, FarmingMetadataDirectory const& metadata, bool ordinary)
{
    for (auto const* name : {"grow-replot.plan.next", "grow-replot.plan"})
    {
        auto const path = metadata.path / name;
        if (!farm_metadata_detail::present(path)) continue;
        auto const directory = file_io::path_text(metadata.root);
        std::string help = "A saved migration journal is present at " + directory +
            ". Inspect the original review with " + pos2gpu::shell_program() + " status --from-plan REVIEW";
        bool needs_review = !ordinary;
        try
        {
            auto const file = read_farming_state(path, args.max_ram / 4);
            auto const state = parse_replot_journal(file.body, args.max_ram / 4);
            auto const identity = metadata.directory_identity();
            require(std::any_of(state.farm.directories.begin(), state.farm.directories.end(),
                [&](auto const& drive) { return drive.directory_identity == identity; }),
                "the migration journal belongs to a different native destination. Restore the original drive");
            if (ordinary)
            {
                // The ordinary manifest is staged before the final journal revision.
                // A later ordinary revision belongs to ordinary recovery.
                if (state.phase < ReplotPhase::handoff) return;
                auto const digest = stream_state::digest(farming_state_text(state.farm));
                for (auto const* plan : {"grow-farm.plan", "grow-farm.plan.next"})
                {
                    auto const manifest = metadata.path / plan;
                    if (farm_metadata_detail::present(manifest) && read_farming_state(manifest, args.max_ram / 4).digest != digest) return;
                }
                needs_review = state.phase == ReplotPhase::handoff || path.extension() == ".next";
                // A completed member can still have a peer awaiting publication.
                if (!needs_review && state.farm.directories.size() == 1) return;
            }
            if (!state.authority_directory.empty())
            {
                auto const controller = replot_authority_directory(state.review_digest);
                require_replot_authority(state, controller);
                auto inspect = args;
                inspect.max_ram -= args.max_ram / 4;
                inspect.from_plan = FarmingMetadataDirectory(controller).path / "grow-replot.review";
                auto const review = load_replot_review(inspect);
                require(review.digest == state.review_digest && review.review.farm.job_id == state.farm.job_id,
                    "the controller review does not match this destination's journal");
                auto const saved = file_io::path_text(inspect.from_plan);
                help = "This destination has a reviewed migration at " + directory + ". Inspect it with " +
                    farming_next_command({"status", "--from-plan", saved});
                auto const current = load_replot_journals(review.review, review.digest, inspect.max_ram - review.memory_bytes, true);
                if (ordinary && current.present) needs_review = !replot_handoff_complete(current);
                if (current.present && current.state.policy_digest == review.policy_digest)
                    help += ". To resume that reviewed job, run " + farming_next_command({"fill", "--from-plan", saved});
                else if (current.present)
                    help += ". To resume, use " + pos2gpu::shell_program() + " fill --from-plan with the saved successor matching active policy " +
                        current.state.policy_digest;
            }
        }
        catch (std::runtime_error const& error) { help += ". "; help += error.what(); }
        if (!needs_review) return;
        throw std::runtime_error(help);
    }
}

inline void check_replot_selectors(Arguments const& args, FarmingState const& farm, std::span<fs::path const> selectors)
{
    for (auto const& selected : selectors)
    {
        auto const path = file_io::resolved_path(selected);
        if (std::any_of(farm.directories.begin(), farm.directories.end(), [&](auto const& directory)
        { return path == file_io::native_path(directory.directory) ||
            (fs::is_directory(selected) && farming_directory_identity(selected) == directory.directory_identity); })) continue;
        require(args.implicit_mount_destinations.contains(path) && !FarmingMetadataDirectory(path).recorded,
            "supplied directories do not all belong to the saved migration job. Select one job through a member directory or its saved review: " +
            file_io::path_text(path));
    }
}

inline std::optional<ReplotInputs> discover_saved_replot(Arguments& args)
{
    std::vector<fs::path> selectors = args.destinations;
    if (!args.target.empty()) selectors.insert(selectors.begin(), args.target);
    for (auto const& root : selectors)
    {
        // Private records belong to their enclosing job. Ordinary discovery
        // checks whether a reserved path is itself a saved legacy member.
        if (!fs::is_directory(root) || farming_metadata_namespace(root)) continue;
        auto const moved = std::find_if(args.relocations.begin(), args.relocations.end(), [&](auto const& entry) {
            std::error_code error; return fs::equivalent(root, entry.second, error) && !error;
        });
        FarmingMetadataDirectory metadata(file_io::resolved_path(root), {}, true,
            moved == args.relocations.end() ? fs::path{} : file_io::resolved_path(moved->first));
        auto const path = metadata.path / "grow-replot.review";
        if (!fs::exists(path))
        {
            // Let the ordinary job identify its remaining replicas before
            // inspecting bookkeeping at any further mountpoint.
            bool const ordinary = fs::exists(metadata.path / "grow-farm.plan") || fs::exists(metadata.path / "grow-farm.plan.next");
            if (metadata.recorded) require_external_replot_review(args, metadata, ordinary);
            if (ordinary) break;
            continue;
        }
        auto inspect = args; inspect.from_plan = path;
#ifdef XCHPLOT2_GROUP_COMMANDS
        // An ordinary fill may discover its reviewed admission only after
        // reading this destination. Restore its complete command budget.
        if (!inspect.deferred_reader_selection)
        {
            if (inspect.local_compute && !inspect.workers_set) inspect.workers = 0;
            pos2gpu::restore_group_compute_request(inspect);
            pos2gpu::configure_group_compute(inspect);
        }
#endif
        auto const budget = inspect.max_ram;
        auto saved = load_replot_review(inspect);
        require(args.parent_farming_job.empty() || saved.review.farm.job_id == args.parent_farming_job,
            "The mounted destination belongs to a different job than its recorded parent. Restore an original drive and retry");
        if (!args.replot_status && replot_handoff_complete(
                load_replot_journals(saved.review, saved.digest, budget - saved.memory_bytes, true)))
        {
            // The completed handoff belongs to ordinary fill recovery.
            args.replot = false; args.replot_inventory.clear();
            return std::nullopt;
        }
        require(!args.extend && !args.update && !args.cancel_update && args.relocations.empty() && !args.allow_missing,
            "migration jobs resume their saved scope; use a reviewed revalidation to change it");
        for (auto const& directory : args.skipped_farm_config_paths)
            require(fs::is_directory(directory), "farm directory is unavailable: " + file_io::path_text(directory) +
                ". Reconnect the original drive to check the complete configured farm for this migration");
        if (inspect.deferred_reader_selection) pos2gpu::configure_group_reader_options(inspect, true);
        check_replot_selectors(inspect, saved.review.farm, selectors);
        inspect.target.clear(); inspect.destinations.clear(); inspect.replot = false;
#ifdef XCHPLOT2_GROUP_COMMANDS
        if (inspect.local_compute || !inspect.local_devices.empty()) pos2gpu::configure_group_compute(inspect);
#endif
        // A deferred profile can tighten the budget. Release the first catalog
        // before parsing under the new limit. Never switch jobs after checking
        // the parent and the other selected drives.
        auto const stamp = saved.stamp;
        if (inspect.max_ram < budget)
        {
            saved = {};
            saved = load_replot_review(inspect);
        }
        require(stamp == saved.stamp && stamp == stream_state::stamp(path),
            "saved migration changed during discovery. Check its status and retry");
        args = std::move(inspect);
        return saved;
    }
    return std::nullopt;
}

struct FarmSelection
{
    Arguments options;
    std::map<fs::path, std::string> explicit_mounts;
    std::optional<ReplotInputs> migration;
};

inline FarmSelection resolve_farm_selection(Arguments const& supplied)
{
    FarmSelection result{supplied};
    auto& args = result.options;
    select_positional_farming_mounts(args, result.explicit_mounts);
    discover_farm_destinations(args, result.explicit_mounts);
    check_discovered_mounts(args);
    if ((!args.farm_action.empty() || args.replot_status) && !args.manifest.empty() &&
        (args.manifest.filename() == "grow-replot.plan" || args.manifest.filename() == "grow-replot.plan.next"))
    {
        args.from_plan = args.manifest.parent_path() / "grow-replot.review";
        require(fs::exists(args.from_plan), "migration manifest requires its saved private review beside the journal");
        args.manifest.clear();
    }
    if (args.from_plan.empty() && args.manifest.empty() &&
        (args.command == "fill" || args.command == "plan" || args.replot_status || !args.farm_action.empty()) && !args.inventory &&
        !args.metadata_only && !args.assess_jobs && !args.calibrate)
        result.migration = discover_saved_replot(args);
    if (args.deferred_reader_selection) pos2gpu::configure_group_reader_options(args, false);
    if (!result.migration && !args.inventory && !args.replot && !args.from_plan.empty() &&
        farm::inventory_detail::is_replot_review(args.from_plan))
    {
#ifdef XCHPLOT2_GROUP_COMMANDS
        if (args.local_compute || !args.local_devices.empty()) pos2gpu::configure_group_compute(args);
#endif
        result.migration = load_replot_review(args);
    }
    if (result.migration) check_saved_replot_request(args, *result.migration);
    return result;
}
} // namespace group_grow::controller
