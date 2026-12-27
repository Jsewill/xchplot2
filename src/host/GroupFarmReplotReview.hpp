// Bounded loading and validation of public reviews, private jobs and successors.
// A review describes the allowed work. Execution must still pin the live files.
#pragma once
#include "host/GroupFarmOptions.hpp"
#include "host/GroupFarmAdapters.hpp"
#include "host/GroupFarmCoverage.hpp"
#include "host/GroupFarmReplotResources.hpp"
#include "host/GroupFarmReplotWorkloads.hpp"
#include <fstream>

namespace group_grow::controller
{
using farm::ReplotMetadataFile;

class ReplotContentCache
{
    struct Entry
    {
        stream_state::Stamp stamp;
        file_io::DurableIdentity owner;
        std::string digest;
    };
    std::map<uint64_t, Entry> files_;
    size_t limit_ = 0;
public:
    uint64_t allowance(uint64_t groups, uint64_t available)
    {
        // One map node, two bounded native ID strings and a SHA-256 string.
        constexpr uint64_t entry_bytes = 1024;
        limit_ = size_t(std::min({groups, available / entry_bytes, uint64_t(256)}));
        if (files_.size() > limit_) files_.clear();
        return limit_ * entry_bytes;
    }
    bool contains(uint64_t batch, stream_state::Stamp const& stamp, file_io::DurableIdentity const& owner, std::string_view digest) const
    {
        auto const it = files_.find(batch);
        return it != files_.end() && it->second.stamp == stamp && it->second.owner == owner && it->second.digest == digest;
    }
    void remember(uint64_t batch, stream_state::Stamp const& stamp, file_io::DurableIdentity const& owner, std::string_view digest)
    {
        if (files_.size() < limit_ || files_.contains(batch))
            files_.insert_or_assign(batch, Entry{stamp, owner, std::string(digest)});
    }
};

struct ReplotInputs
{
    ReplotReview review;
    farm::FarmInventory inventory;
    farm::Profile resources;
    std::optional<farm::Profile> execution_resources;
    struct StorageBinding
    {
        std::string path, reviewed_filesystem;
        StorageDevice current;
        uint64_t reviewed_device = 0, current_device = 0, inode = 0;
        size_t owner = 0;
        bool owned = false;
    };
    std::vector<StorageBinding> storage_bindings;
    std::map<std::string, std::string> current_filesystems;
    std::map<std::string, std::string> saved_subvolumes;
    std::string digest;
    std::string policy_digest;
    std::string origin_review_body;
    std::string native_scope_error;
    bool allow_missing_roots = false;
    std::optional<ReplotRevalidation> revalidation;
    std::optional<stream_state::Stamp> stamp;
    std::optional<ReplotJob> job;
    std::vector<uint64_t> private_job_allocations;
    std::optional<ReplotMetadataFile> preparation_binding;
    uint64_t memory_bytes = 0, control_memory_bytes = 0;
    bool mapping_search_exhausted = false;
    // Advisory for the fresh preview only. The reviewed batches determine
    // the actual order on disk and after a restart.
    std::string opening_reason;
    mutable ReplotContentCache verified_content;

    // Keep one exact copy of the original bytes. A private job already
    // owns them, and a successor carries the immutable origin separately.
    std::string const& origin_review() const
    {
        if (revalidation) return revalidation->origin_review;
        return job ? job->review : origin_review_body;
    }
};

inline farm::Profile const& replot_resources(ReplotInputs const& inputs)
{ return inputs.execution_resources ? *inputs.execution_resources : inputs.resources; }
inline std::optional<ReplotVerification> const& replot_verification_override(ReplotInputs const& inputs)
{ return inputs.revalidation && inputs.revalidation->verification ? inputs.revalidation->verification : inputs.review.verification; }
inline ReplotVerification replot_verification(ReplotInputs const& inputs)
{ return replot_verification_policy(replot_verification_override(inputs)); }
inline ReplotVerification requested_replot_verification(Arguments const& args)
{
    ReplotVerification result;
    if (args.replot_verification == "strict") result.mode = ReplotVerificationMode::strict;
    else if (args.replot_verification == "sampled")
    {
        result.mode = ReplotVerificationMode::sampled;
        result.first_groups = args.replot_proof_first_groups.value_or(1);
        result.every_groups = args.replot_proof_every_groups.value_or(0);
    }
    validate_replot_verification(result); return result;
}

inline farm::InventoryLimits replot_inventory_limits(Arguments const& args)
{
    farm::InventoryLimits limits;
    limits.timeout_ms = args.farm_adapter_timeout_ms;
    if (!args.farm_adapter_timeout_set) limits.rpc_timeout_ms = 30000;
    limits.memory_bytes = args.max_ram / 8;
    limits.max_output_bytes = limits.memory_bytes / 4;
    limits.max_files = limits.memory_bytes / 1024;
    limits.cancelled = args.cancelled; return limits;
}

inline std::ifstream replot_text_file(fs::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    require(file.is_open(), "cannot open migration text input: " + file_io::path_text(path));
    file.exceptions(std::ios::badbit); return file;
}

inline std::vector<bool> replot_source_roots(Arguments const& args, farm::FarmInventory const& inventory)
{
    auto normalize = [](fs::path const& input)
    {
        auto path = file_io::normalized_absolute(input);
        if (path != path.root_path() && path.filename().empty()) path = path.parent_path();
        return path;
    };
    auto selected = std::vector<bool>(inventory.roots.size(), args.replot_source_roots.empty());
    if (args.replot_source_roots.empty() && args.replot_exclude_roots.empty()) return selected;
    std::map<fs::path, size_t> roots;
    for (size_t i = 0; i < inventory.roots.size(); ++i)
        roots.try_emplace(file_io::native_path(inventory.roots[i].path), i);
    std::vector<bool> included(inventory.roots.size(), false);
    auto resolve = [&](std::vector<fs::path> const& paths, bool value)
    {
        for (auto const& path : paths)
        {
            auto const normalized = normalize(path);
            auto const at = roots.find(normalized);
            require(at != roots.end(), "replot source selector is not an exact inventory root: " + file_io::path_text(normalized));
            auto const index = at->second;
            require(value || !included[index], "an inventory root cannot be both selected and excluded");
            if (value) included[index] = true;
            selected[index] = value;
        }
    };
    resolve(args.replot_source_roots, true); resolve(args.replot_exclude_roots, false);
    return selected;
}

inline void check_private_replot_record(FarmingMetadataDirectory const& metadata,
    stream_state::Stamp const& stamp, std::string const& label)
{
    require(bool(metadata.private_pin), label + " requires its private native directory");
    farm::inventory_detail::SourceHandle source(*metadata.private_pin, "grow-replot.review");
    auto const info = farm::inventory_detail::stat(source.handle);
#ifdef _WIN32
    pos2gpu::validate_private_file_handle(file_io::handle(source.handle.fd), false);
#else
    require(info.st_uid == ::geteuid() && !(info.st_mode & 0077), label + " must have owner-only permissions");
#endif
    require(info.st_nlink == 1 && farm::inventory_detail::stamp(info) == stamp, label + " changed while loading");
}

// A private job envelope and its embedded public review have separate checksums.
// The journal always refers to the original review and its assignment, even
// when a controller or a destination supplies its protected local envelope.
inline FarmingStateFile read_replot_review_record(fs::path const& path, uint64_t memory_limit,
    std::optional<ReplotJob>& job, fs::path& private_review)
{
    auto file = read_farming_state(path, memory_limit);
    if (file.body.starts_with("ordinary-group-replot-job-v1\n"))
    {
        farm::inventory_detail::RootHandle parent(path.parent_path());
        private_review = parent.path / path.filename();
        FarmingMetadataDirectory metadata(parent.path.parent_path(), false);
        require(metadata.path / "grow-replot.review" == private_review && metadata.private_pin,
            "private migration jobs must be opened through their destination's .xchplot2/grow-replot.review");
        check_private_replot_record(metadata, file.stamp, "private migration job");
        job = parse_replot_job(file.body, memory_limit);
        file.body = job->review; file.digest = job->bindings.review_digest;
        metadata.check();
    }
    return file;
}

inline void replot_input_memory(ReplotInputs& inputs, Arguments const& args)
{
    inputs.memory_bytes = sum(farm::farm_inventory_memory(inputs.inventory),
        farm::profile_memory(inputs.resources));
    if (inputs.execution_resources) inputs.memory_bytes = sum(inputs.memory_bytes, farm::profile_memory(*inputs.execution_resources));
    inputs.memory_bytes = sum(inputs.memory_bytes, product(inputs.storage_bindings.capacity(), sizeof(ReplotInputs::StorageBinding)));
    inputs.memory_bytes = sum(inputs.memory_bytes, product(inputs.private_job_allocations.capacity(), sizeof(uint64_t)));
    for (auto const& binding : inputs.storage_bindings)
    {
        inputs.memory_bytes = sum(inputs.memory_bytes, product(binding.path.capacity() + binding.reviewed_filesystem.capacity() +
            storage_snapshot_bytes(binding.current) - sizeof(StorageDevice), 4));
    }
    for (auto const& [reviewed, current] : inputs.current_filesystems)
        inputs.memory_bytes = sum(inputs.memory_bytes, sum(256, product(reviewed.capacity() + current.capacity(), 4)));
    for (auto const& [path, volume] : inputs.saved_subvolumes)
        inputs.memory_bytes = sum(inputs.memory_bytes, sum(256, product(path.capacity() + volume.capacity(), 4)));
    inputs.memory_bytes = sum(inputs.memory_bytes, product(inputs.review.inventory_json.capacity() + inputs.review.resources_json.capacity(), 4));
    inputs.memory_bytes = sum(inputs.memory_bytes, sum(product(inputs.review.sources.capacity(), 16), product(inputs.review.batches.capacity(), sizeof(ReplotBatch) * 4)));
    inputs.memory_bytes = sum(inputs.memory_bytes, product(inputs.review.farm.directories.size(), mib));
    for (auto const& directory : inputs.review.farm.directories)
        inputs.memory_bytes = sum(inputs.memory_bytes, farming_metadata_memory_bound(
            file_io::native_path(directory.directory), inputs.review.farm.job_id));
    inputs.memory_bytes = sum(inputs.memory_bytes, product(replot_native_root_memory(inputs.review), 4));
    inputs.memory_bytes = sum(inputs.memory_bytes, product(sum(inputs.origin_review_body.capacity(), inputs.native_scope_error.capacity()), 4));
    if (inputs.revalidation)
    {
        auto const& value = *inputs.revalidation;
        uint64_t retained = sum(value.origin_review.capacity(), sum(value.inventory_json.capacity(), value.resources_json.capacity()));
        retained = sum(retained, product(value.readers.capacity(), sizeof(farm::ReplotReaderObservation)));
        for (auto const& reader : value.readers)
            for (auto const* text : {&reader.reader, &reader.version, &reader.identity, &reader.source, &reader.captured_at}) retained = sum(retained, text->capacity());
        if (value.construction) require(sum(value.construction->engine.capacity(),
            sum(value.construction->source_build.capacity(), value.construction->inspection_digest.capacity())) <= 1024,
            "construction checkpoint binding exceeds its retained string allowance");
        retained = sum(retained, sizeof(ReplotConstructionEvidence) + 1024);
        inputs.memory_bytes = sum(inputs.memory_bytes, product(retained, 4));
        inputs.memory_bytes = sum(inputs.memory_bytes, farm::RevalidationReaderAllowance::memory_bound(
            inputs.inventory, value.readers, inputs.review.sources));
    }
    if (inputs.job) inputs.memory_bytes = sum(inputs.memory_bytes,
        product(sum(sum(inputs.job->review.capacity(), inputs.job->profile.capacity()), sum(8192, inputs.job->bindings.compute_settings.capacity())), 4));
    require(inputs.memory_bytes < args.max_ram / 2, "retained migration review and planner inputs exceed --max-host-ram");
    if (inputs.review.canonical_publications)
        inputs.memory_bytes = sum(inputs.memory_bytes, inputs.verified_content.allowance(inputs.review.batches.size(),
            (args.max_ram / 2 - inputs.memory_bytes) / 8));
}

inline ReplotInputs load_replot_review(Arguments const& args)
{
    ReplotInputs result; fs::path private_review;
    auto const mode = args.plan_only && args.metadata_only ? FarmingStateLoad::metadata_only : FarmingStateLoad::recovery;
    auto file = read_replot_review_record(args.from_plan, args.max_ram, result.job, private_review);
    if (file.body.starts_with("ordinary-group-replot-revalidation-"))
    {
        result.revalidation = parse_replot_revalidation(file.body, args.max_ram);
        result.policy_digest = file.digest; result.digest = stream_state::digest(result.revalidation->origin_review);
        result.review = parse_replot_review(result.revalidation->origin_review, args.max_ram, mode);
        auto const original = farm::parse_farm_inventory(result.review.inventory_json, replot_inventory_limits(args));
        result.inventory = farm::parse_farm_inventory(result.revalidation->inventory_json, replot_inventory_limits(args));
        validate_replot_reader_changes(original, result.inventory, replot_inventory_limits(args));
        for (auto const& reader : result.revalidation->readers) require(reader.root < result.inventory.roots.size(), "revalidation reader selects an absent original root");
    }
    else
    {
        result.review = parse_replot_review(file.body, args.max_ram, mode);
        result.inventory = farm::parse_farm_inventory(result.review.inventory_json, replot_inventory_limits(args));
        result.digest = file.digest;
        if (!result.job) result.origin_review_body = std::move(file.body);
        else std::string{}.swap(file.body);
    }
    std::istringstream resources(result.revalidation ? result.revalidation->resources_json : result.review.resources_json);
    result.resources = farm::read_profile(resources, args.max_ram / 8);
    result.stamp = file.stamp; replot_input_memory(result, args);
    if (result.job)
    {
        auto const owns_review = [&](fs::path const& root)
        {
            auto const marker = root / ".xchplot2";
            if (marker / "grow-replot.review" == private_review) return true;
            file_io::Stat info{};
            if (file_io::inspect_link(marker, &info, file_io::FileUse::ordinary) || !file_io::is_regular(info.st_mode)) return false;
            // A destination may keep its protected review behind its bound account locator.
            return farming_metadata_path(root, "grow-replot.review", false) == private_review;
        };
        require(result.job->bindings.job_id == result.review.farm.job_id &&
            (owns_review(file_io::normalized_absolute(replot_authority_directory(result.digest))) ||
                std::any_of(result.review.farm.directories.begin(), result.review.farm.directories.end(), [&](auto const& directory)
                { return owns_review(file_io::native_path(directory.directory)); })),
            "private migration job is outside its saved destinations");
    }
    auto const limits = replot_inventory_limits(args);
    farm::require_public_inventory(result.inventory, limits, args.max_ram / 2 - result.memory_bytes);
    for (auto index : result.review.sources)
        require(index < result.inventory.plots.size(), "replot review selects an absent inventory entry");
    farm::validate_inventory_coverage(result.resources, replot_inventory_counts(result.inventory));
    return result;
}

inline void check_saved_replot_request(Arguments const& args, ReplotInputs const& inputs)
{
    auto const& review = inputs.review;
    auto compatible = [](bool ok, std::string_view option) {
        if (!ok) throw std::runtime_error(std::string(option) +
            " conflicts with the saved migration. Inspect it with the status subcommand. "
            "Resume its original selection or review a new job before changing it.");
    };
    compatible(!args.replot_disabled, "--no-replot");
    compatible(!inputs.job || !args.resume_set || args.resume, "--no-resume");
    if (auto cap = args.replot_delete_ahead_bytes; cap && review.reclaim_before_bytes > *cap)
        throw std::runtime_error("the saved job permits " + std::to_string(review.reclaim_before_bytes) +
            " allocated bytes of early deletion, exceeding the requested --replot-delete-ahead " +
            (*cap ? std::to_string(*cap) : "off") + ". Inspect the saved policy with the status subcommand");
    if (args.replot_confirmation)
        compatible((*args.replot_confirmation == "directory") == review.directory_confirmation, "--replot-confirmation");
    if (!args.replot_revalidate && args.replot_verification)
        compatible(requested_replot_verification(args) == replot_verification(inputs), "--replot-verification or proof schedule");
    if (!args.replot_inventory.empty())
    {
        auto file = replot_text_file(args.replot_inventory);
        auto const limits = replot_inventory_limits(args);
        auto supplied = farm::read_farm_inventory(file, limits);
        supplied.resource_template.reset(); supplied.resource_preparation.reset();
        compatible(farm::farm_inventory_text(supplied, limits) == review.inventory_json, "--replot-inventory");
    }
    compatible(!args.replot_max_source_files || review.sources.size() <= args.replot_max_source_files,
        "--replot-max-source-files");
    FarmingPathExclusions const exclusions(args.excluded_destinations);
    if (!exclusions.empty())
    {
        auto conflict = [](char const* use, std::string const& path)
        {
            throw std::runtime_error(std::string("saved migration ") + use + " is excluded: " + path +
                ". Check --exclude-destination and inspect the saved selection with status before resuming");
        };
        for (auto const& directory : review.farm.directories)
            if (exclusions.excludes_directory(file_io::native_path(directory.directory)))
                conflict("destination", directory.directory);
        for (auto const& path : review.scratch_directories)
            if (exclusions.excludes_directory(file_io::native_path(path))) conflict("scratch", path);
        std::map<size_t, FilePlacement> placements;
        for (auto index : review.sources)
        {
            auto const& plot = inputs.inventory.plots.at(size_t(index));
            auto const root = file_io::native_path(inputs.inventory.roots.at(plot.root).path);
            auto const relative = file_io::native_path(plot.relative_path);
            auto [at, first] = placements.try_emplace(plot.root);
            if (first) at->second = file_placement(root);
            if (exclusions.contains(root / relative) || exclusions.excludes_backing(at->second, relative))
                conflict("source", file_io::path_text(root / relative));
        }
    }
    if (args.replot_max_source_bytes || !args.replot_source_roots.empty() || !args.replot_exclude_roots.empty())
    {
        auto const roots = replot_source_roots(args, inputs.inventory);
        uint64_t bytes = 0;
        for (auto index : review.sources)
        {
            auto const& plot = inputs.inventory.plots.at(size_t(index));
            compatible(roots.at(plot.root), "--replot-source-root or --replot-exclude-root");
            bytes = sum(bytes, plot.identity.allocated_bytes);
        }
        compatible(!args.replot_max_source_bytes || bytes <= args.replot_max_source_bytes, "--replot-max-source-bytes");
    }
}

inline Arguments replot_review_options(Arguments const& supplied, ReplotReview const& review)
{
    auto args = supplied;
    restore_observed_farming_policy(args, review.farm.config);
    farming_requested(args, review.farm.config);
    args.max_ram = std::min(args.max_ram, review.memory_limit_bytes);
    if (!args.max_ram_set)
    {
        auto const available = profile_detail::available_memory();
        if (available < 16 * mib) throw farm::ReplotResourcesUnavailable("migration is waiting for RAM to inspect its saved state");
        args.max_ram = std::min(args.max_ram, available);
    }
    require(args.max_ram >= 16 * mib, "saved migration workspace or requested --max-host-ram is too small");
    auto same_limit = [](bool specified, uint64_t requested, uint64_t saved, char const* name)
    { require(!specified || requested == saved, std::string(name) + " differs from the reviewed migration"); };
    same_limit(args.capacity_set, args.capacity, review.farm.capacity, "--capacity-bytes");
    same_limit(args.headroom_set, args.headroom, review.farm.headroom, "--headroom-bytes");
    same_limit(args.max_groups_set, args.max_groups, review.farm.max_groups, "--max-groups");
    same_limit(args.max_total_members_set, args.max_total_members, review.farm.max_total_members, "--max-total-members");
    args.k = review.farm.config.k; args.strength = review.farm.config.strength; args.headroom = review.farm.headroom;
    restore_farming_collection(args, review.farm.config);
    if (!args.from_plan.empty() && args.temporary.empty() && !args.destination_temp_set)
    {
        if (!review.owned_roots.empty())
        {
            for (auto const& path : review.scratch_directories) args.temporary.push_back(file_io::native_path(path));
            args.destination_temp = "off";
        }
        else args.destination_temp = args.replot_local_destination_temp.empty() ? "off" : args.replot_local_destination_temp;
    }
    return args;
}
} // namespace group_grow::controller
