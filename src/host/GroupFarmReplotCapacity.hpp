// Bind reviewed storage to today's mounts and check every prefix of the
// replacement schedule. A source's allocation caps deletion debt while its
// native extents determine the space that can actually be reclaimed.
#pragma once
#include "host/GroupFarmReplotReview.hpp"
#include "host/GroupFarmUpdate.hpp"
#include "host/GroupFarmOwner.hpp"

namespace group_grow::controller
{
using ReplotStorageCapacity = std::function<bool(size_t, std::map<std::string, uint64_t> const&, std::span<uint64_t const>)>;

inline std::string const& replot_filesystem(ReplotInputs const& inputs, std::string const& reviewed)
{
    auto const at = inputs.current_filesystems.find(reviewed);
    return at == inputs.current_filesystems.end() ? reviewed : at->second;
}
inline std::string const& replot_filesystem(ReplotInputs const& inputs, std::string const& path, std::string const& filesystem)
{
    auto const at = inputs.saved_subvolumes.find(path);
    return replot_filesystem(inputs, at == inputs.saved_subvolumes.end() ? filesystem : at->second);
}
inline std::string const& replot_filesystem(ReplotInputs const& inputs, FarmingDirectory const& directory)
{ return replot_filesystem(inputs, directory.directory, directory.filesystem); }
inline std::string const& replot_filesystem(ReplotInputs const& inputs, farm::InventoryRoot const& root)
{ return replot_filesystem(inputs, root.path, root.storage.filesystem); }
inline uint64_t replot_receipt_native_memory(ReplotReview const& review)
{ return review.owned_roots.empty() ? 0 : product(review.batches.size(), 2048); }

// The last reader check and the ordinary farm audit run in sequence. Even
// an empty destination needs its ordinary lane, directory pins and copies
// of the manifest. Do not size this phase from the RPC response alone.
inline uint64_t replot_handoff_memory(FarmingState const& farm, std::string_view farm_text)
{
    auto retained = product(farming_extent_memory(farm), 2);
    uint64_t receipts = 0, outputs = 0;
    for (auto const& directory : farm.directories)
    {
        auto const root = file_io::native_path(directory.directory);
        retained = sum(retained, sum(mib, farming_owner_memory_bound(root)));
        receipts = sum(receipts, product(directory.layout.files, 2048));
        // Public header index, memo and output locator, including native paths.
        auto const entry = sum(4096, product(farm_metadata_detail::path_memory(root), 2));
        outputs = sum(outputs, product(directory.layout.files, entry));
    }
    // FarmingMigrationOutputs gives a record one eighth of the remaining
    // RAM. Its journal parser in turn admits text up to one eighth of that.
    auto const escaped = std::count_if(farm_text.begin(), farm_text.end(), [](char c) { return c == '"' || c == '\\'; });
    auto const journal = sum(sum(farm_text.size(), escaped), sum(16384, product(farm.directories.size(), 256)));
    auto const records = sum(retained, product(8, std::max(receipts, product(8, journal))));
    // The public index has a quarter of the remainder. All retained output
    // metadata together must also fit in half of the ordinary farm budget.
    retained = sum(retained, receipts);
    return std::max({records, sum(retained, product(outputs, 4)), product(sum(retained, outputs), 2)});
}

inline void bind_replot_execution_resources(Arguments const& args, ReplotInputs& inputs)
{
    using namespace farm;
    inputs.execution_resources.reset(); inputs.storage_bindings.clear(); inputs.current_filesystems.clear(); inputs.saved_subvolumes.clear();
    resource_detail::Graph original(inputs.resources);
    uint64_t alias_bytes = 0;
    auto saved_volume = [&](std::string const& path, std::string const& filesystem, std::string const& identity) -> std::string const&
    {
        auto volume = capacity_detail::saved_btrfs_subvolume(filesystem, identity);
        if (!volume) return filesystem;
        auto [at, fresh] = inputs.saved_subvolumes.try_emplace(path, std::move(*volume));
        if (fresh)
        {
            alias_bytes = sum(alias_bytes, sum(256, product(at->first.capacity() + at->second.capacity(), 4)));
            require(alias_bytes < args.max_ram, "saved Btrfs subvolume bindings exceed --max-host-ram");
        }
        return at->second;
    };
    auto bind = [&](InventoryRoot const& saved, size_t owner, bool owned)
    {
        check_cancel(args);
        if (inputs.allow_missing_roots && !replot_root_available(saved))
        { saved_volume(saved.path, saved.storage.filesystem, saved.directory_identity); return; }
        inventory_detail::RootHandle pin(file_io::native_path(saved.path)); pin.matches(saved);
        auto const current = inventory_detail::stat(pin.handle); auto storage = storage_device(pin.path); pin.matches(saved);
        auto const& scope = saved.storage.filesystem == storage.filesystem ? saved.storage.filesystem :
            saved_volume(saved.path, saved.storage.filesystem, saved.directory_identity);
        auto [pool, fresh] = inputs.current_filesystems.emplace(scope, storage.filesystem);
        require(fresh || pool->second == storage.filesystem, "one reviewed filesystem resolved to different current physical pools");
        auto const found = std::find_if(inputs.storage_bindings.begin(), inputs.storage_bindings.end(), [&](auto const& item) { return item.path == saved.path; });
        if (found != inputs.storage_bindings.end())
        {
            require(found->current_device == uint64_t(current.st_dev) && found->inode == uint64_t(current.st_ino) &&
                found->current.filesystem == storage.filesystem && found->current.drives == storage.drives,
                "reviewed root roles resolved to different native objects or storage");
        }
        auto const resource = original.find("storage:" + saved.storage.filesystem);
        auto const& physical = original.resources.at(resource);
        require(physical.kind == ResourceKind::storage && physical.host == inputs.resources.native.host,
            "reviewed root storage belongs to another physical host or resource kind");
        auto alias = [&](std::string name)
        {
            auto const at = original.names.find(name);
            if (at != original.names.end() && at->second == resource) return;
            if (!inputs.execution_resources) inputs.execution_resources = inputs.resources;
            auto& values = inputs.execution_resources->resources;
            auto target = std::find_if(values.begin(), values.end(), [&](auto const& item) { return item.id == physical.id; });
            require(target != values.end(), "reviewed storage resource disappeared while binding current native roots");
            if (std::find(target->aliases.begin(), target->aliases.end(), name) == target->aliases.end())
            {
                alias_bytes = sum(alias_bytes, sum(2 * sizeof(std::string) + 64, name.capacity()));
                require(alias_bytes < args.max_ram, "current native storage aliases exceed --max-host-ram");
                target->aliases.push_back(std::move(name));
            }
        };
        alias("storage:" + storage.filesystem);
        if (storage.drives.empty()) alias("storage:unknown:" + inputs.resources.native.host);
        else for (auto const& drive : storage.drives) alias("drive:" + drive);
        for (auto const& drive : storage.aliases) alias("drive:" + drive);
        if (found == inputs.storage_bindings.end()) inputs.storage_bindings.push_back({saved.path, saved.storage.filesystem, std::move(storage), saved.device,
            uint64_t(current.st_dev), uint64_t(current.st_ino), owner, owned});
    };
    for (size_t index = 0; index < inputs.inventory.roots.size(); ++index) bind(inputs.inventory.roots[index], index, false);
    for (size_t index = 0; index < inputs.review.owned_roots.size(); ++index) bind(inputs.review.owned_roots[index], index, true);
    for (size_t lane = 0; lane < inputs.review.farm.directories.size(); ++lane)
    {
        auto const& directory = inputs.review.farm.directories[lane];
        if (inputs.allow_missing_roots && (!fs::is_directory(file_io::native_path(directory.directory)) ||
            farming_directory_identity(file_io::native_path(directory.directory)) != directory.directory_identity))
        { saved_volume(directory.directory, directory.filesystem, directory.directory_identity); continue; }
        require(farming_directory_identity(file_io::native_path(directory.directory)) == directory.directory_identity,
            "reviewed destination directory changed");
        if (inputs.review.owned_roots.empty())
        {
            auto const current = storage_device(file_io::native_path(directory.directory)).filesystem;
            if (current != directory.filesystem) saved_volume(directory.directory, directory.filesystem, directory.directory_identity);
            require(capacity_detail::same_saved_volume(directory.filesystem, directory.directory_identity, current),
                "legacy destination has no prospective native owner for changed storage; restore its original mount before recovery");
        }
    }
    if (inputs.resources.native.adaptive_remote_workers && args.compute_mode == "off")
    {
        // Drop the optional service reservations for this execution only.
        // The original review still owns the keys, farming limits, proof
        // schedule, and the broker identity if the user brings it back.
        if (!inputs.execution_resources) inputs.execution_resources = inputs.resources;
        auto& local = inputs.execution_resources->native;
        local.adaptive_remote_workers = false;
        local.compute_owner_identity.clear(); local.compute_broker_identity.clear(); local.compute_broker_host.clear();
        local.compute_workers.clear(); local.compute_services.clear();
    }
    if (inputs.execution_resources) resource_detail::validate(*inputs.execution_resources);
}
inline void check_replot_execution_resources(Arguments const& args, ReplotInputs const& inputs,
    std::set<std::string_view>* deferred_roots = nullptr)
{
    using namespace farm;
    auto unavailable = [&](InventoryRoot const& root)
    {
        if (!inputs.allow_missing_roots || replot_root_available(root)) return false;
        if (deferred_roots) deferred_roots->insert(root.directory_identity);
        return true;
    };
    for (auto const& root : inputs.inventory.roots)
    { check_cancel(args); if (unavailable(root)) continue;
      inventory_detail::RootHandle pin(file_io::native_path(root.path)); pin.matches(root); }
    for (auto const& root : inputs.review.owned_roots)
    { check_cancel(args); if (unavailable(root)) continue;
      inventory_detail::RootHandle pin(file_io::native_path(root.path)); pin.matches(root); }
    for (auto const& binding : inputs.storage_bindings)
    {
        check_cancel(args); auto const& owner = binding.owned ? inputs.review.owned_roots.at(binding.owner) : inputs.inventory.roots.at(binding.owner);
        if (inputs.allow_missing_roots && !replot_root_available(owner)) continue;
        inventory_detail::RootHandle pin(file_io::native_path(binding.path)); pin.matches(owner); auto const current = inventory_detail::stat(pin.handle);
        auto const storage = storage_device(pin.path); pin.matches(owner);
        require(uint64_t(current.st_dev) == binding.current_device && uint64_t(current.st_ino) == binding.inode &&
            storage.filesystem == binding.current.filesystem && storage.drives == binding.current.drives &&
            storage.nonrotating == binding.current.nonrotating && storage.rotating == binding.current.rotating,
            "migration native root or physical storage changed during execution; stop and resume from its reviewed plan");
    }
}

inline uint64_t replot_metadata_allowance(FarmingState const& state, uint64_t alignment)
{
    auto const farm_bytes = farming_state_text(state).size();
    auto const auxiliary = sum(farming_control_reservation(state, alignment), farming_owner_reservation(alignment));
    return sum(sum(product(sum(product(sum(farm_bytes, 512), 2), 16384), 4), product(alignment, 8)), auxiliary);
}
inline uint64_t replot_large_retirement_allowance(ReplotReview const& review)
{
    auto const largest = replot_largest_source_batch(review);
    // Older reviews included the fixed active retirement journal in their
    // allowance. Keep their exact reservation when checking saved plans.
    if (largest <= 1024) return 0;
    auto const slots = std::min<uint64_t>(review.sources.size(), product(largest, replot_pending_output_limit));
    // Staged revisions, including per-source native directory evidence.
    return product(slots, 4 * 80);
}
inline std::pair<uint64_t, uint64_t> replot_receipt_allowances(uint64_t unit, bool canonical)
{
    auto const restored = canonical ? farming_update_aligned(replot_restored_binding_bytes, unit) : 0;
    return {sum(product(unit, 5), restored), sum(unit, restored)};
}
inline uint64_t replot_workspace_bound(std::string_view engine, uint16_t members, uint64_t final_bytes, uint64_t alignment, uint64_t memory_limit)
{
    if (engine == "staged" || engine == "merged") return sum(memory_limit, final_bytes);
    if (engine != "incremental" || members != 1 || final_bytes >= memory_limit) return memory_limit;
    return std::min(memory_limit, std::max(16 * mib, Engine::single_member_workspace_bytes(final_bytes, alignment)));
}

// Source allocation determines deletion debt. A fresh native extent check
// can establish a smaller amount that would actually become available.
struct ReplotReclaim
{
    std::map<uint64_t, uint64_t> reductions;
    void observe(uint64_t source, uint64_t allocation, uint64_t released)
    { if (released < allocation) reductions.emplace(source, released); }
    uint64_t bytes(uint64_t source, uint64_t allocation) const
    {
        auto const at = reductions.find(source);
        return at == reductions.end() ? allocation : at->second;
    }
};

struct ReplotFileCapacity
{
    std::vector<FilePlacement> destinations;
    std::vector<uint64_t> thin_room;
    std::map<uint64_t, uint64_t> source_disks;
    ReplotReclaim reclaim;
};
inline ReplotFileCapacity inspect_replot_file_capacity(ReplotInputs const& inputs, bool recovering)
{
    ReplotFileCapacity result;
    std::set<std::string> pooled;
    std::map<std::string, uint64_t> thin;
    StorageProbeCache probes;
    for (auto const& lane : inputs.review.farm.directories)
    {
        auto const path = file_io::native_path(lane.directory);
        auto const& fs = replot_filesystem(inputs, lane);
        auto [at, first] = thin.try_emplace(fs);
        if (first)
        {
            file_io::Space space{};
            require(!file_io::space_path(path, &space), "Cannot read free space for the replacement on " + lane.directory +
                ". Check that the drive is mounted and accessible");
            at->second = thin_allocation_room(storage_backing(path, storage_device(path, nullptr, &probes), space, &probes));
        }
        result.thin_room.push_back(at->second);
        result.destinations.push_back(file_placement(path));
        if (result.destinations.back().pool != FilePlacement::Pool::ordinary) pooled.insert(fs);
    }
    std::map<size_t, FilePlacement> roots;
    for (auto index : inputs.review.sources)
    {
        auto const& plot = inputs.inventory.plots.at(size_t(index));
        auto const& root = inputs.inventory.roots.at(plot.root);
        auto const path = file_io::native_path(root.path);
        // A previously claimed or retired file earns no prospective space.
        // The execution journal separately checks the exact claim it holds.
        if (recovering)
        {
            file_io::Stat info{};
            if (file_io::inspect_link(path / file_io::native_path(plot.relative_path), &info) && errno == ENOENT)
            { result.reclaim.observe(index, plot.identity.allocated_bytes, 0); continue; }
        }
        farm::inventory_detail::RootHandle directory(path);
        directory.matches(root);
        farm::inventory_detail::SourceHandle source(directory, plot.relative_path);
        if (!stream_state::same_output(farm::inventory_detail::stamp(farm::inventory_detail::stat(source.handle)), plot.identity.stamp))
        { result.reclaim.observe(index, plot.identity.allocated_bytes, 0); continue; }
        result.reclaim.observe(index, plot.identity.allocated_bytes, farm::replot_reclaimable_bytes(source.handle.fd, plot.identity.allocated_bytes));
        if (pooled.contains(replot_filesystem(inputs, root)))
        {
            auto [at, first] = roots.try_emplace(plot.root);
            if (first) at->second = file_placement(path);
            if (auto disk = at->second.backing_device(source.handle.fd)) result.source_disks.emplace(index, *disk);
        }
    }
    return result;
}

inline std::string replot_record_space_shortfall(std::string const& directory, uint64_t available, uint64_t needed)
{
    auto const missing = needed - available;
    return "Replot recovery records need " + farming_size(needed) + " free on the filesystem containing " +
        directory + ". It has " + farming_size(available) + " available. Free at least " +
        std::to_string(missing) + (missing == 1 ? " more byte" : " more bytes") + " on this filesystem and retry. "
        "The recovery records must be saved before an old plot can be deleted";
}
// Read only. Neither the one-member admission check nor a scratch grant
// measured here reserves resources for a future migration.
struct ReplotWorkingSet
{
    uint64_t member_ram = 0, scratch = 0;
    void include(ReplotWorkingSet const& step)
    {
        member_ram = std::max(member_ram, step.member_ram);
        scratch = std::max(scratch, step.scratch);
    }
    std::string describe(uint64_t construction_ram) const
    {
        return "RAM to admit one member: " + farming_size(member_ram) + " of " + farming_size(construction_ram) +
            " for construction. Largest external scratch reservation for one group: " + farming_size(scratch) + ".";
    }
};

struct ReplotProjection
{
    struct Handoff
    {
        uint64_t old_left = 0, ready_members = 0, early = 0, released_elsewhere = 0;
        std::string describe() const
        {
            return farming_count(ready_members, "new member", "new members") + " ready, " +
                farming_count(old_left, "selected old file", "selected old files") + " remaining. These replacements retire " +
                farming_count(early, "old file", "old files") + " early and cover " +
                farming_count(released_elsewhere, "file", "files") + " on other filesystems.";
        }
    };
    std::vector<Handoff> handoffs;
    struct Dependency
    {
        std::string directory;
        uint64_t first = 0, last = 0, groups = 0, sources = 0;
        uint64_t indirect = 0, first_shortage = 0, shortage_bytes = 0;
        void include(uint64_t step, std::string const& path)
        {
            if (last == step) return; // Multiple old files or a shared destination in this group.
            if (!groups) { first = step; directory = path; }
            last = step;
            ++groups;
        }
        std::string describe() const
        {
            auto detail = std::to_string(groups) + (groups == 1 ? " group needs" : " groups need") +
                " this filesystem, first at step " + std::to_string(first) + ". " +
                farming_count(sources, "selected old file", "selected old files") + " here.";
            if (indirect) detail += " Another " + std::to_string(indirect) +
                (indirect == 1 ? " group would wait" : " groups would wait") + " for space or an earlier group.";
            if (first_shortage) detail += " Step " + std::to_string(first_shortage) + " would be short by " +
                farming_size(shortage_bytes) + " without the earlier releases.";
            return detail;
        }
    };
    std::map<std::string, Dependency> dependencies;
    uint64_t early = 0, early_bytes = 0, cross_drive = 0, workspace = 0, peak_early_group = 0, peak_step = 0;
    std::string exposure(uint64_t selected, uint64_t limit) const
    {
        std::string text = "With one group at a time, ";
        if (peak_step) text += "up to " + farming_size(peak_early_group) + " would await replacement at step " +
            std::to_string(peak_step) + ". At least " + farming_size(selected - peak_early_group) + " of " +
            farming_size(selected) + " selected would remain in place or have a confirmed replacement.";
        else text += "no allocated space would await replacement.";
        if (limit) text += " Across all drives the policy allows up to " +
            farming_size(std::min(limit, selected)) + " to await replacement at once.";
        return text;
    }
    std::string summary(size_t files) const
    {
        return farming_count(files - early, "old file", "old files") + " after replacement, " + std::to_string(early) +
            " before replacement. " + std::to_string(cross_drive) + " mapped to another filesystem.";
    }
};

inline ReplotProjection replot_projection(ReplotInputs const& inputs, std::span<std::vector<uint64_t> const> early,
    std::span<uint64_t const> spare, ReplotFileCapacity const& storage)
{
    ReplotProjection result;
    auto const& review = inputs.review;
    require(early.size() == review.batches.size() && spare.size() == early.size(), "incomplete migration projection");
    result.handoffs.resize(review.farm.directories.size());
    // Replay one unavailable filesystem at a time against the same approved
    // order and early retirements. Keep only differences from the successful
    // capacity walk, and only for volumes with a later destination. A skipped
    // group both withholds source credit and avoids a destination allocation.
    using Dependency = ReplotProjection::Dependency;
    struct Difference { uint64_t withheld = 0, unspent = 0; };
    struct Volume
    {
        size_t last_lane;
        std::map<Dependency*, Difference> changes;
    };
    std::map<std::string, Volume> later;
    for (size_t lane = 0; lane < review.farm.directories.size(); ++lane)
        later[replot_filesystem(inputs, review.farm.directories[lane])].last_lane = lane;
    std::set<Dependency*> waiting;
    uint64_t remaining = review.sources.size(), ready = 0;
    for (size_t i = 0; i < review.batches.size(); ++i)
    {
        auto const& batch = review.batches[i];
        auto const& directory = review.farm.directories.at(size_t(batch.lane));
        auto const& target = replot_filesystem(inputs, directory);
        auto& destination = result.dependencies[target];
        destination.include(i + 1, directory.directory);
        if (!batch.ordinal) waiting.clear();
        waiting.insert(&destination);
        std::map<Volume*, uint64_t> releases;
        auto& handoff = result.handoffs.at(size_t(batch.lane));
        result.workspace = std::max(result.workspace, batch.workspace_bound_bytes);
        require(batch.sources <= remaining && early[i].size() <= batch.sources, "migration projection exceeds selected sources");
        remaining -= batch.sources;
        result.early = sum(result.early, early[i].size());
        handoff.early = sum(handoff.early, early[i].size());
        uint64_t group_bytes = 0;
        for (auto source : early[i])
            group_bytes = sum(group_bytes, inputs.inventory.plots.at(size_t(source)).identity.allocated_bytes);
        result.early_bytes = sum(result.early_bytes, group_bytes);
        if (group_bytes > result.peak_early_group)
        {
            result.peak_early_group = group_bytes;
            result.peak_step = i + 1;
        }
        for (uint64_t n = 0; n < batch.sources; ++n)
        {
            auto const index = review.sources.at(size_t(batch.first_source + n));
            auto const& plot = inputs.inventory.plots.at(size_t(index));
            auto const& root = inputs.inventory.roots.at(plot.root);
            auto const& filesystem = replot_filesystem(inputs, root);
            auto& source = result.dependencies[filesystem];
            source.include(i + 1, root.path);
            waiting.insert(&source);
            if (auto volume = later.find(filesystem); volume != later.end() && volume->second.last_lane > batch.lane)
            {
                auto& credit = releases[&volume->second];
                credit = sum(credit, storage.reclaim.bytes(index, plot.identity.allocated_bytes));
            }
            ++source.sources;
            if (filesystem != target)
            { ++result.cross_drive; ++handoff.released_elsewhere; }
        }
        // A delayed ordinal holds the rest of its lane. Another directory
        // on the same filesystem can still use any unspent allowance.
        auto& volume = later.at(target);
        for (auto const& [offline, delta] : volume.changes)
            if (!waiting.contains(offline) && delta.withheld > delta.unspent && delta.withheld - delta.unspent > spare[i])
            {
                waiting.insert(offline);
                if (!offline->first_shortage)
                {
                    offline->first_shortage = i + 1;
                    offline->shortage_bytes = delta.withheld - delta.unspent - spare[i];
                }
            }
        for (auto* offline : waiting)
        {
            if (offline->last != i + 1) ++offline->indirect;
            if (volume.last_lane > batch.lane && offline != &destination)
            {
                auto& unspent = volume.changes[offline].unspent;
                unspent = sum(unspent, sum(batch.final_bound_bytes, batch.receipt_allowance_bytes));
            }
            for (auto const& [disk, bytes] : releases)
            {
                auto& withheld = disk->changes[offline].withheld;
                withheld = sum(withheld, bytes);
            }
        }
        // Lanes have contiguous output ordinals in a reviewed migration.
        // Report the sequential checkpoints, never impute proof weight from
        // the files' compressed byte sizes or assume a live service response.
        if (i + 1 == review.batches.size() || review.batches[i + 1].lane != batch.lane)
        {
            ready = sum(ready, directory.layout.total_members);
            handoff.old_left = remaining;
            handoff.ready_members = ready;
            if (volume.last_lane == batch.lane) later.erase(target);
        }
    }
    return result;
}

struct ReplotRecordReservation
{
    size_t lane;
    uint64_t journals = 0, private_jobs = 0;
};
inline std::map<std::string, ReplotRecordReservation> replot_record_reservations(ReplotInputs const& inputs)
{
    auto const& review = inputs.review;
    std::map<std::string, ReplotRecordReservation> reservations;
    for (size_t lane = 0; lane < review.farm.directories.size(); ++lane)
    {
        auto const& filesystem = replot_filesystem(inputs, review.farm.directories[lane]);
        auto& record = reservations.try_emplace(filesystem, ReplotRecordReservation{lane}).first->second;
        record.journals = sum(record.journals, review.space[lane].metadata_allowance_bytes);
        if (!inputs.private_job_allocations.empty()) record.private_jobs = sum(record.private_jobs, inputs.private_job_allocations.at(lane));
    }
    return reservations;
}
inline std::vector<std::string> replot_prefix_capacity(ReplotInputs const& inputs,
    ReplotStorageCapacity const& extra_capacity = {},
    std::set<std::string> const& construction_filesystems = {}, std::vector<std::vector<uint64_t>>* early_retirements = nullptr,
    ReplotFileCapacity const& storage = {}, std::vector<uint64_t>* spare = nullptr)
{
    auto const& review = inputs.review; auto const& state = review.farm;
    std::map<std::string, uint64_t> available; std::vector<std::string> reasons;
    FilePlacement const ordinary;
    FilePlacement::Credit reclaimed, published;
    if (early_retirements) early_retirements->assign(review.batches.size(), {});
    if (spare) spare->clear();
    for (size_t lane = 0; lane < state.directories.size(); ++lane)
    {
        auto const& filesystem = replot_filesystem(inputs, state.directories[lane]);
        auto [at, fresh] = available.emplace(filesystem, review.space[lane].free_bytes);
        if (!fresh) at->second = std::min(at->second, review.space[lane].free_bytes);
    }
    if (extra_capacity) for (auto const& root : inputs.inventory.roots)
    {
        if (!construction_filesystems.contains(replot_filesystem(inputs, root)) || std::any_of(state.directories.begin(), state.directories.end(),
            [&](auto const& directory) { return replot_filesystem(inputs, directory) == replot_filesystem(inputs, root); })) continue;
        file_io::Space space{}; require(!file_io::space_path(file_io::native_path(root.path), &space), "cannot inspect projected source filesystem space");
        auto const bytes = product(space.f_bavail, space.f_frsize);
        auto [at, fresh] = available.emplace(replot_filesystem(inputs, root), bytes);
        if (!fresh) at->second = std::min(at->second, bytes);
    }
    for (auto const& [filesystem, reservation] : replot_record_reservations(inputs))
    {
        auto const needed = sum(reservation.journals, reservation.private_jobs);
        auto& bytes = available.at(filesystem);
        if (bytes < needed)
            reasons.push_back(replot_record_space_shortfall(state.directories[reservation.lane].directory, bytes, needed));
        else bytes -= needed;
    }
    if (!reasons.empty()) return reasons;
    for (size_t index = 0; index < review.batches.size(); ++index)
    {
        auto const& batch = review.batches[index]; auto const& filesystem = replot_filesystem(inputs, state.directories[size_t(batch.lane)]);
        uint64_t const needed = sum(state.headroom, sum(sum(batch.final_bound_bytes, batch.workspace_bound_bytes), sum(batch.receipt_allowance_bytes, batch.receipt_staging_bytes)));
        std::vector<bool> predeleted(size_t(batch.sources), false); std::vector<uint64_t> early; early.reserve(size_t(batch.sources));
        auto const& destination = storage.destinations.empty() ? ordinary : storage.destinations.at(size_t(batch.lane));
        auto const thin_room = storage.thin_room.empty() ? UINT64_MAX : storage.thin_room.at(size_t(batch.lane));
        auto add_branch_credit = [&](auto& credit, size_t source, uint64_t bytes) {
            auto const disk = storage.source_disks.find(review.sources.at(size_t(batch.first_source) + source));
            if (disk != storage.source_disks.end()) credit[disk->second] = sum(credit[disk->second], bytes);
        };
        std::optional<uint64_t> selected_disk;
        bool branch_shortfall = false;
        auto candidate = [&](size_t source)
        {
            auto const& plot = inputs.inventory.plots.at(size_t(review.sources.at(size_t(batch.first_source) + source)));
            auto const& root = inputs.inventory.roots.at(plot.root);
            return ReplotPredeleteCandidate{plot.identity.allocated_bytes,
                replot_filesystem(inputs, root) == filesystem || (extra_capacity && construction_filesystems.contains(replot_filesystem(inputs, root)))};
        };
        auto fits = [&](std::span<size_t const> selected)
        {
            auto projected = available;
            auto branch_credit = reclaimed;
            early.clear();
            for (auto source : selected)
            {
                auto const source_index = review.sources.at(size_t(batch.first_source) + source);
                auto const& plot = inputs.inventory.plots.at(size_t(source_index));
                auto const& source_fs = replot_filesystem(inputs, inputs.inventory.roots.at(plot.root));
                auto const released = storage.reclaim.bytes(source_index, plot.identity.allocated_bytes);
                projected[source_fs] = sum(projected[source_fs], released);
                add_branch_credit(branch_credit, source, released);
                early.push_back(source_index);
            }
            auto const room = destination.file_room(branch_credit, {}, published, &selected_disk, needed - batch.final_bound_bytes);
            branch_shortfall = room ? *room < batch.final_bound_bytes && (!selected.empty() ||
                !destination.could_place(batch.final_bound_bytes, needed - batch.final_bound_bytes, published)) :
                destination.pool != FilePlacement::Pool::ordinary && !selected.empty();
            return !branch_shortfall && (selected.empty() || needed <= thin_room) &&
                projected[filesystem] >= needed && (!extra_capacity || extra_capacity(index, projected, early));
        };
        auto const selection = select_replot_predeletions(size_t(batch.sources), review.reclaim_before_bytes, 0, {}, candidate, fits);
        if (!selection.feasible)
        {
            auto const group = "Replacement group " + std::to_string(batch.ordinal + 1) + " on " +
                state.directories[size_t(batch.lane)].directory;
            auto const free = available.at(filesystem);
            auto const space = group + " needs " + farming_size(needed) + " including workspace and headroom. It has " +
                farming_size(free) + " available after reservations. ";
            if (needed > thin_room)
            {
                reasons.push_back(group + " needs " + farming_size(needed) +
                    " in the thin-provisioned storage pool before early deletion. Check the pool's physical free space and snapshots, "
                    "free or add backing space, or use a different destination");
                return reasons;
            }
            if (branch_shortfall)
            {
                reasons.push_back(group + " needs " + farming_size(batch.final_bound_bytes) +
                    " on one eligible backing drive. The share cannot confirm that space after the selected retirements. "
                    "Free space on one eligible drive, select a directory on an individual drive, or preview a smaller group");
                return reasons;
            }
            if (!review.reclaim_before_bytes && free < needed)
            {
                reasons.push_back(space + "Early deletion is off. Free space to keep the old plots until their "
                    "replacement is ready, or preview a new plan with --replot-delete-ahead auto to allow early deletion");
                return reasons;
            }
            uint64_t local_credit = 0;
            for (uint64_t n = 0; n < batch.sources; ++n)
            {
                auto const& plot = inputs.inventory.plots.at(size_t(review.sources.at(size_t(batch.first_source + n))));
                auto const& source = inputs.inventory.roots.at(plot.root);
                if (replot_filesystem(inputs, source) == filesystem && plot.identity.allocated_bytes <= review.reclaim_before_bytes)
                    local_credit += std::min(storage.reclaim.bytes(review.sources.at(size_t(batch.first_source + n)), plot.identity.allocated_bytes),
                        review.reclaim_before_bytes - local_credit);
            }
            if (free < needed && needed - free > local_credit)
            {
                auto const missing = needed - free - local_credit;
                reasons.push_back(space + "The --replot-delete-ahead allowance is " + farming_size(review.reclaim_before_bytes) +
                    ". The assigned whole old plots can free at most " + farming_size(local_credit) + " on this filesystem. Free at least " +
                    std::to_string(missing) + (missing == 1 ? " more byte" : " more bytes") +
                    " here, or preview a new plan with a different group size or deletion allowance");
            }
            else if (selection.search_exhausted)
                reasons.push_back(group + " reached the search limit while choosing whole old plots to retire. Free more space on the destination or preview a smaller group");
            else reasons.push_back(group + " cannot start within the reviewed storage, farming and early-deletion limits. Check the farming resource assessment and available space, or preview a different group size or --replot-delete-ahead allowance");
            return reasons;
        }
        early.clear();
        for (auto source : selection.sources)
        {
            auto const source_index = review.sources.at(size_t(batch.first_source) + source);
            auto const& plot = inputs.inventory.plots.at(size_t(source_index));
            auto const& source_fs = replot_filesystem(inputs, inputs.inventory.roots.at(plot.root));
            auto const released = storage.reclaim.bytes(source_index, plot.identity.allocated_bytes);
            available[source_fs] = sum(available[source_fs], released); predeleted[source] = true;
            add_branch_credit(reclaimed, source, released);
            early.push_back(source_index);
        }
        if (early_retirements) (*early_retirements)[index] = std::move(early);
        if (spare) spare->push_back(available[filesystem] - needed);
        if (selected_disk) published[*selected_disk] = sum(published[*selected_disk], batch.final_bound_bytes);
        available[filesystem] -= sum(batch.final_bound_bytes, batch.receipt_allowance_bytes);
        // This credit becomes available only after this mapped replacement is
        // genuinely ready. Physical release remains conditional on live probes.
        for (size_t source = 0; source < batch.sources; ++source) if (!predeleted[source])
        {
            auto const& plot = inputs.inventory.plots.at(size_t(review.sources.at(size_t(batch.first_source) + source)));
            auto const& source_fs = replot_filesystem(inputs, inputs.inventory.roots.at(plot.root));
            auto const released = storage.reclaim.bytes(review.sources.at(size_t(batch.first_source) + source), plot.identity.allocated_bytes);
            available[source_fs] = sum(available[source_fs], released);
            add_branch_credit(reclaimed, source, released);
        }
    }
    return reasons;
}
inline bool replot_private_layout_shortfall(ReplotInputs const& inputs, std::map<std::string, uint64_t>& reserved,
    ReplotFileCapacity const& storage)
{
    auto const& review = inputs.review;
    struct Publication { uint64_t quota = 0, journals = 0, durable = 0, staging = 0; };
    std::map<std::string, Publication> volumes;
    for (auto const& directory : review.farm.directories)
    {
        auto& volume = volumes[replot_filesystem(inputs, directory)];
        volume.quota = sum(volume.quota, directory.storage.capacity_bytes);
        volume.journals = sum(volume.journals, review.farm.manifest_reserved_bytes);
    }
    for (auto const& batch : review.batches)
    {
        auto& volume = volumes.at(replot_filesystem(inputs, review.farm.directories.at(size_t(batch.lane))));
        volume.durable = sum(volume.durable, sum(batch.final_bound_bytes, batch.receipt_allowance_bytes));
        auto const extra = batch.workspace_bound_bytes - std::min(batch.workspace_bound_bytes, review.memory_limit_bytes);
        volume.staging = std::max(volume.staging, sum(batch.receipt_staging_bytes, extra));
    }
    auto proposed = reserved; bool shortfall = false;
    for (auto const& [filesystem, record] : replot_record_reservations(inputs))
    {
        // Record creation precedes reclaim. Preserve the exact shortfall when
        // the operator needs to free space before any replacement can start.
        if (review.space[record.lane].free_bytes < sum(record.journals, record.private_jobs)) return false;
        auto const& volume = volumes.at(filesystem);
        auto const needed = sum(record.private_jobs, record.journals - std::min(record.journals, volume.journals));
        auto const increase = needed - std::min(needed, reserved.at(filesystem));
        proposed.at(filesystem) = std::max(needed, reserved.at(filesystem));
        if (sum(volume.durable, volume.staging) > volume.quota - std::min(volume.quota, increase)) shortfall = true;
    }
    if (proposed == reserved || (!shortfall && replot_prefix_capacity(inputs, {}, {}, nullptr, storage).empty())) return false;
    reserved = std::move(proposed);
    return true;
}
} // namespace group_grow::controller
