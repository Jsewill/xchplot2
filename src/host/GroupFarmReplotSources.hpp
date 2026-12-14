// Select and rank reviewed source files, then assign them to replacement
// batches within the storage, memory and harvester budgets.
#pragma once
#include "host/GroupFarmReplotCapacity.hpp"

namespace group_grow::controller
{
// Order the destinations before creating any durable lane identities.
// An opening estimate never grants space or authorizes a retirement.
struct ReplotOpening
{
    uint64_t room, need;
    bool local_sources;
    long double storage_rate;
    unsigned write_samples = 0;
    uint64_t early_credit = 0;
    size_t lane = 0;
    unsigned priority() const
    {
        if (room >= need) return 0;
        // Prefer a drive that can start with its own eligible old plots
        // over one that needs a confirmed replacement on another drive.
        return early_credit >= need - room ? 1 : 2;
    }
    std::string explain(std::string_view objective) const
    {
        if (priority() == 1)
            return "No drive had enough free space. Selected old plots here can cover the estimated shortfall within the early-deletion limit.";
        if (room < need)
            return "No drive met the initial space estimate. Check the projected deletion timing before starting.";
        if (objective == "fastest")
            return "Highest estimated write rate among drives with room, " +
                farming_size(uint64_t(std::min<long double>(storage_rate, UINT64_MAX))) + "/s from " +
                (write_samples ? std::to_string(write_samples) + " recent publications." : "the drive type.");
        if (objective == "continuity") return "Most space left after the initial reservation. Old plots stay until replacements are ready.";
        if (objective == "efficient") return local_sources ?
            "Room for a replacement and old plots on the same filesystem." :
            "Most space left among drives with room. None of them has selected old plots.";
        return "First destination with room for the initial reservation.";
    }
};

template<class Exchange>
bool order_replot_drives(std::span<ReplotOpening> drives, std::string_view objective, Exchange exchange)
{
    require(!drives.empty(), "replot needs a destination");
    for (size_t i = 0; i < drives.size(); ++i) drives[i].lane = i;
    std::sort(drives.begin(), drives.end(), [&](auto const& a, auto const& b)
    {
        if (a.priority() != b.priority()) return a.priority() < b.priority();
        if (objective == "fastest" && a.storage_rate != b.storage_rate)
            return a.storage_rate > b.storage_rate;
        if (objective == "efficient" && a.local_sources != b.local_sources) return a.local_sources;
        if (a.room < a.need && a.need - a.room != b.need - b.room)
            return a.need - a.room < b.need - b.room;
        if (a.room >= a.need && (objective == "continuity" || objective == "efficient") &&
            a.room - a.need != b.room - b.need) return a.room - a.need > b.room - b.need;
        return a.lane < b.lane;
    });

    // Apply each cycle to all per-lane records in lockstep. Repeated
    // rotations would copy long drive lists quadratically.
    bool changed = false;
    for (size_t start = 0; start < drives.size(); ++start)
    {
        size_t at = start;
        while (drives[at].lane != start)
        {
            auto const from = drives[at].lane;
            exchange(at, from);
            drives[at].lane = at;
            at = from;
            changed = true;
        }
        drives[at].lane = at;
    }
    return changed;
}

inline bool replot_source_candidate(farm::InventoryPlot const& plot)
{
    return plot.algorithm == farm::PlotAlgorithm::pos1 &&
        ((plot.header_validated && plot.status == "observed") || (plot.native_identified && plot.status == "native-observed")) &&
        !plot.alias_of && plot.identity.links == 1;
}

inline std::vector<uint64_t> limit_replot_sources(Arguments const& args, farm::FarmInventory const& inventory,
    std::vector<uint64_t> const& ranked)
{
    std::vector<uint64_t> result; result.reserve(ranked.size()); uint64_t bytes = 0;
    for (auto index : ranked)
    {
        if (args.replot_max_source_files && result.size() >= args.replot_max_source_files) break;
        auto const allocated = inventory.plots.at(size_t(index)).identity.allocated_bytes;
        if (args.replot_max_source_bytes && allocated > args.replot_max_source_bytes - bytes) continue;
        bytes = sum(bytes, allocated); result.push_back(index);
    }
    return result;
}
inline void recheck_replot_source(Arguments const& args, farm::InventoryRoot const& root,
    farm::InventoryPlot const& plot, std::string const& claim = {})
{
    using namespace farm;
    auto const limits = replot_inventory_limits(args);
    auto current = observe_inventory_file(root, claim.empty() ? plot.relative_path : claim, limits);
    if (!matches_inventory_identity(plot.identity, current.identity, !claim.empty()))
        replot_source_identity_changed(root, current.relative_path, "reviewed retirement source changed");
    if (plot.header_validated)
        require(current.header_validated && current.algorithm == PlotAlgorithm::pos1 && current.container == plot.container &&
            current.k == plot.k && current.plot_id == plot.plot_id && current.farmer_public_key == plot.farmer_public_key &&
            current.pool_public_key == plot.pool_public_key && current.pool_contract_puzzle_hash == plot.pool_contract_puzzle_hash &&
            current.compression_level == plot.compression_level, "reviewed source public metadata differs from its actual header");
}

inline std::vector<uint64_t> rank_replot_sources(farm::Profile const& profile,
    farm::FarmInventory const& inventory, std::vector<uint64_t> const& candidates, uint64_t memory_limit,
    uint64_t maximum_batch_files = UINT64_MAX, uint64_t maximum_bytes = 0)
{
    using namespace farm;
    // Exact index reservations cover the input, partitions, result and the
    // largest stable-sort scratch. Profile-sized assessment data and workload
    // maps/victim copies have separate conservative allowances.
    uint64_t memory = sum(sum(product(candidates.capacity(), sizeof(uint64_t)), product(candidates.size(), 3 * sizeof(uint64_t))),
        product(profile_memory(profile), 4));
    require(memory < memory_limit, "migration ranking exceeds its bounded memory grant");
    struct Partition { size_t count = 0; bool ranked = false; std::vector<uint64_t> indices; };
    std::map<std::string, Partition> partitions;
    for (auto index : candidates) ++partitions[inventory.plots.at(size_t(index)).workload_id].count;
    for (auto& [workload, partition] : partitions)
    {
        memory = sum(memory, sum(sizeof(decltype(partitions)::value_type) + 64 + 4 * sizeof(Victim) + 4 * sizeof(RankedVictim) + 256,
            product(workload.capacity() + 1, 16)));
        require(memory < memory_limit, "migration workload ranking exceeds its bounded memory grant");
        partition.indices.reserve(partition.count);
    }
    for (auto index : candidates) partitions.at(inventory.plots.at(size_t(index)).workload_id).indices.push_back(index);
    Stage stage; stage.name = "existing-farm-ranking"; stage.scope_complete = true; stage.remaining = replot_inventory_counts(inventory);
    auto const assessed = assess_stage(profile, stage); std::string bottleneck; long double worst = -1;
    for (auto const& margin : assessed.margins)
    {
        long double const occupancy = margin.capacity ? static_cast<long double>(margin.occupied_units) / margin.capacity : 2;
        uint64_t const deadline = margin.deadline_us ? margin.deadline_us : margin.period_us;
        long double const service = deadline ? static_cast<long double>(margin.drain_us) / deadline : 0;
        long double const pressure = std::max(occupancy, service);
        if (pressure > worst) { worst = pressure; bottleneck = margin.resource; }
    }
    // Score the relief available in one replacement batch. All candidates
    // remain in the ranked result for the subsequent batch assignments.
    require(maximum_batch_files, "migration ranking requires a positive actionable source count");
    std::vector<Victim> victims; victims.reserve(partitions.size());
    for (auto& [workload, partition] : partitions)
    {
        auto& indices = partition.indices;
        std::stable_sort(indices.begin(), indices.end(), [&](uint64_t a, uint64_t b)
        { return inventory.plots[size_t(a)].identity.allocated_bytes > inventory.plots[size_t(b)].identity.allocated_bytes; });
        Victim victim; victim.id = victim.workload = workload; victim.count = 0; bool allocated = false;
        for (auto index : indices)
        {
            auto const bytes = inventory.plots[size_t(index)].identity.allocated_bytes; allocated = allocated || bytes;
            if (victim.count == maximum_batch_files || (maximum_bytes && bytes > maximum_bytes - victim.physical_bytes)) continue;
            victim.physical_bytes = sum(victim.physical_bytes, bytes); ++victim.count;
        }
        require(allocated, "retirement candidates include files without independently allocated bytes");
        if (victim.physical_bytes) victims.push_back(std::move(victim));
    }
    auto const ranked = rank_victims(profile, stage, victims, bottleneck); std::vector<uint64_t> result; result.reserve(candidates.size());
    for (auto const& group : ranked)
    {
        auto& indices = partitions.at(group.victim.workload).indices;
        partitions.at(group.victim.workload).ranked = true;
        result.insert(result.end(), indices.begin(), indices.end());
    }
    for (auto const& [workload, partition] : partitions) if (!partition.ranked)
        result.insert(result.end(), partition.indices.begin(), partition.indices.end());
    require(result.size() == candidates.size(), "retirement candidates include files without independently allocated bytes"); return result;
}

using ReplotMappingCapacity = std::function<bool(size_t, std::span<uint64_t const>, std::span<uint64_t const>)>;

inline ReplotMappingCapacity replot_mapping_capacity(farm::Profile const& profile,
    farm::FarmInventory const& inventory, ReplotReview const& review,
    farm::NativeRequest request, std::function<void()> check = {})
{
    using namespace farm;
    auto cache = std::make_shared<AssessmentCache>(profile);
    // Validate optional proof bindings while the caller can still fall back to
    // ordinary mapping and report the final assessment's structured refusal.
    auto const verification = replot_verification_policy(review.verification);
    for (size_t batch = 0; batch < review.batches.size(); ++batch)
        if (replot_requires_proof(verification, batch))
        {
            Stage proof_binding;
            bind_native_stage(cache->preparation(), request, 0, proof_binding, false, true);
            break;
        }
    auto remaining = replot_inventory_counts(inventory); std::map<std::string, bool> can_confirm_unload;
    for (auto const& plot : inventory.plots) if (!plot.alias_of && !replot_nonplot(plot))
    {
        bool const known = plot.header_validated || (!plot.reader_identity.empty() && !plot.reader_version.empty());
        auto [at, fresh] = can_confirm_unload.emplace(plot.workload_id, known); if (!fresh) at->second = at->second && known;
    }
    return [&, cache = std::move(cache), request = std::move(request), check = std::move(check), remaining = std::move(remaining),
        can_confirm_unload = std::move(can_confirm_unload), consumed = size_t(0)]
        (size_t batch, std::span<uint64_t const> completed, std::span<uint64_t const> early) mutable
    {
        if (check) check();
        require(batch < review.batches.size() && completed.size() >= consumed,
            "resource-aware mapping lost its committed source prefix");
        auto reduce = [&](std::vector<Remaining>& counts, uint64_t source)
        {
            auto const& workload = inventory.plots.at(size_t(source)).workload_id;
            auto at = std::find_if(counts.begin(), counts.end(), [&](auto const& item) { return item.workload == workload; });
            require(at != counts.end() && at->count, "resource-aware mapping lost an active source workload");
            if (at->count > 1 || can_confirm_unload.at(workload)) --at->count;
        };
        while (consumed < completed.size()) reduce(remaining, completed[consumed++]);
        auto counts = remaining; for (auto source : early) reduce(counts, source);
        auto const ready = replot_ready_members(review.farm, batch);
        for (bool future : {false, true})
        {
            if (check) check();
            if (!cache->assess(replot_stage(cache->preparation(), request, counts, ready, true, false, future)).feasible ||
                !cache->assess(replot_stage(cache->preparation(), request, counts, ready, false,
                    replot_requires_proof(replot_verification_policy(review.verification), batch), future)).feasible) return false;
        }
        return true;
    };
}

inline void map_replot_sources(ReplotReview& review, farm::FarmInventory const& inventory,
    std::vector<uint64_t> const& ranked, uint64_t memory_limit, ReplotMappingCapacity const& resource_capacity = {},
    bool* search_exhausted = nullptr, bool finish_ranked_workloads = true, std::span<uint64_t const> private_jobs = {},
    std::span<uint16_t const> suffix_extent = {}, ReplotReclaim const& reclaim = {})
{
    require(private_jobs.empty() || private_jobs.size() == review.space.size(), "private job allocation count differs from destination count");
    if (search_exhausted) *search_exhausted = false;
    struct Sources
    {
        std::vector<size_t> ranks;
        size_t next = 0, count = 0;
        uint64_t weight = 0, output_files = 0, output_bytes = 0;
    };
    std::map<std::string, Sources> pools;
    // Pace replacement by the old plots' allocation. A sparse or shared
    // plot still needs a replacement even when retiring it frees no space.
    auto source_weight = [](auto const& plot) { return std::max<uint64_t>(1, plot.identity.allocated_bytes); };
    for (auto index : ranked)
    {
        auto const& plot = inventory.plots.at(size_t(index)); auto& pool = pools[inventory.roots.at(plot.root).storage.filesystem];
        ++pool.count; pool.weight = sum(pool.weight, source_weight(plot));
    }
    for (auto const& batch : review.batches)
    {
        auto& pool = pools[review.farm.directories.at(size_t(batch.lane)).filesystem];
        ++pool.output_files; pool.output_bytes = sum(pool.output_bytes, batch.final_bound_bytes);
    }
    uint64_t memory = sum(sum(product(ranked.capacity(), sizeof(uint64_t)), product(ranked.size(), 2 * sizeof(uint64_t))),
        replot_predelete_memory_bound(0));
    require(memory < memory_limit, "migration source mapping exceeds its bounded memory grant");
    for (auto& [filesystem, pool] : pools)
    {
        memory = sum(memory, sum(sizeof(decltype(pools)::value_type) + 256, product(filesystem.capacity() + 1, 4)));
        if (resource_capacity) memory = sum(memory, sizeof(std::pair<Sources*, size_t>));
        require(memory < memory_limit, "migration source mapping exceeds its bounded memory grant");
        pool.ranks.reserve(pool.count);
    }
    for (size_t rank = 0; rank < ranked.size(); ++rank)
    {
        auto const& plot = inventory.plots.at(size_t(ranked[rank]));
        pools.at(inventory.roots.at(plot.root).storage.filesystem).ranks.push_back(rank);
    }
    std::map<std::string, uint64_t> available;
    for (size_t lane = 0; lane < review.farm.directories.size(); ++lane)
    {
        auto const& filesystem = review.farm.directories[lane].filesystem;
        auto [at, fresh] = available.emplace(filesystem, review.space[lane].free_bytes);
        if (!fresh) at->second = std::min(at->second, review.space[lane].free_bytes);
    }
    for (size_t lane = 0; lane < review.farm.directories.size(); ++lane)
    {
        auto& bytes = available[review.farm.directories[lane].filesystem];
        bytes -= std::min(bytes, sum(review.space[lane].metadata_allowance_bytes, private_jobs.empty() ? 0 : private_jobs[lane]));
    }
    size_t remaining = ranked.size(); uint64_t remaining_output = 0;
    for (auto const& batch : review.batches) remaining_output = sum(remaining_output, batch.final_bound_bytes);
    auto const per_source = sum((resource_capacity ? 3 : 2) * sizeof(uint64_t),
        replot_predelete_memory_bound(1) - replot_predelete_memory_bound(0));
    auto const batch_limit = size_t(std::min<uint64_t>(remaining, (memory_limit - memory) / per_source));
    require(!remaining || (batch_limit && farming_detail::ceiling(remaining, batch_limit) <= review.batches.size()),
        "migration source assignments exceed the mapping memory grant. Increase --max-host-ram or select more replacement outputs");
    review.sources.clear(); review.sources.reserve(ranked.size());
    for (size_t index = 0; index < review.batches.size(); ++index)
    {
        auto& batch = review.batches[index]; auto const& filesystem = review.farm.directories.at(size_t(batch.lane)).filesystem;
        auto& local = pools.at(filesystem); std::vector<uint64_t> selected; selected.reserve(std::min(remaining, batch_limit));
        uint64_t local_weight = 0, remote_weight = 0, local_released = 0;
        auto take = [&](Sources& pool)
        {
            auto const source = ranked.at(pool.ranks.at(pool.next++)); auto const& plot = inventory.plots.at(size_t(source));
            auto const weight = source_weight(plot);
            pool.weight -= weight; --pool.count; --remaining; selected.push_back(source);
            if (&pool == &local)
            {
                local_weight = sum(local_weight, weight);
                local_released = sum(local_released, reclaim.bytes(source, plot.identity.allocated_bytes));
            }
            else remote_weight = sum(remote_weight, weight);
        };
        auto first_pool = [&](bool remote_only) -> Sources*
        {
            Sources* best = nullptr;
            for (auto& [source_fs, pool] : pools)
                if (pool.count && (!remote_only || !pool.output_files) &&
                    (!best || pool.ranks[pool.next] < best->ranks[best->next])) best = &pool;
            return best;
        };
        long double const local_goal = local.output_bytes ? static_cast<long double>(local.weight) * batch.final_bound_bytes / local.output_bytes : 0;
        uint64_t remote_remaining = 0;
        for (auto const& [source_fs, pool] : pools) if (!pool.output_files) remote_remaining = sum(remote_remaining, pool.weight);
        long double const remote_goal = remaining_output ? static_cast<long double>(remote_remaining) * batch.final_bound_bytes / remaining_output : 0;
        if (resource_capacity && review.reclaim_before_bytes && !resource_capacity(index, review.sources, {}))
        {
            // Resource release can be needed on a different filesystem from
            // this output, even when its own destination is scheduled later.
            // Merge the bounded global ranked frontier before locality fill.
            std::vector<std::pair<Sources*, size_t>> cursor; cursor.reserve(pools.size());
            for (auto& [source_fs, pool] : pools) if (pool.count) cursor.emplace_back(&pool, pool.next);
            std::vector<size_t> frontier; frontier.reserve(std::min(remaining, batch_limit));
            while (frontier.size() < batch_limit)
            {
                auto best = cursor.end();
                for (auto at = cursor.begin(); at != cursor.end(); ++at) if (at->second < at->first->ranks.size() &&
                    (best == cursor.end() || at->first->ranks[at->second] < best->first->ranks[best->second])) best = at;
                if (best == cursor.end()) break;
                frontier.push_back(best->first->ranks[best->second++]);
            }
            std::vector<uint64_t> early; early.reserve(frontier.size());
            auto picked = select_replot_predeletions(frontier.size(), review.reclaim_before_bytes, 0, {},
                [&](size_t source)
                { return ReplotPredeleteCandidate{inventory.plots.at(size_t(ranked[frontier[source]])).identity.allocated_bytes, true}; },
                [&](std::span<size_t const> prospective)
                {
                    if (prospective.empty()) return false; // The empty phase was assessed above.
                    early.clear(); for (auto source : prospective) early.push_back(ranked[frontier[source]]);
                    return resource_capacity(index, review.sources, early);
                });
            if (picked.feasible) for (auto source : picked.sources)
            {
                auto const rank = frontier[source]; auto const& plot = inventory.plots.at(size_t(ranked[rank]));
                auto& pool = pools.at(inventory.roots.at(plot.root).storage.filesystem);
                while (pool.count && pool.ranks[pool.next] <= rank) take(pool);
            }
            else if (search_exhausted && (picked.search_exhausted || frontier.size() < remaining)) *search_exhausted = true;
        }
        auto finish_cohort = [&](Sources& pool)
        {
            // A declared workload can release a fixed service demand when its last
            // plot retires. An adaptive farm keeps farming the remaining plots and
            // takes additional sources only for a measured resource or space need.
            if (!finish_ranked_workloads || selected.empty() || !pool.count) return;
            auto const& workload = inventory.plots.at(size_t(selected.back())).workload_id; size_t end = pool.next;
            auto const room = batch_limit - selected.size();
            while (end < pool.ranks.size() && end - pool.next <= room &&
                inventory.plots.at(size_t(ranked[pool.ranks[end]])).workload_id == workload) ++end;
            if (end - pool.next <= room) while (pool.next < end) take(pool);
        };
        while (local.count && selected.size() < batch_limit && local_weight < local_goal) take(local);
        finish_cohort(local);
        while (selected.size() < batch_limit && remote_weight < remote_goal)
        { auto* pool = first_pool(true); if (!pool) break; take(*pool); finish_cohort(*pool); }
        uint64_t const needed = sum(review.farm.headroom, sum(sum(batch.final_bound_bytes, batch.workspace_bound_bytes),
            sum(batch.receipt_allowance_bytes, batch.receipt_staging_bytes)));
        if (available[filesystem] < needed && review.reclaim_before_bytes)
        {
            // Project the bounded local pool once. A later output cannot lend
            // credit to this prefix, and impossible debt must not cause repeated
            // scans of successively larger candidate lists.
            auto prospective = selected; prospective.reserve(std::min(batch_limit, remaining + selected.size()));
            for (size_t next = local.next; next < local.ranks.size() && prospective.size() < batch_limit; ++next)
                prospective.push_back(ranked[local.ranks[next]]);
            auto const picked = select_replot_predeletions(prospective.size(), review.reclaim_before_bytes, 0, {},
                [&](size_t source)
                {
                    auto const& plot = inventory.plots.at(size_t(prospective[source]));
                    return ReplotPredeleteCandidate{plot.identity.allocated_bytes, inventory.roots.at(plot.root).storage.filesystem == filesystem};
                }, [&](std::span<size_t const> early)
                {
                    uint64_t projected = available[filesystem];
                    for (auto source : early) projected = sum(projected, reclaim.bytes(prospective[source],
                        inventory.plots.at(size_t(prospective[source])).identity.allocated_bytes));
                    return projected >= needed;
                });
            size_t required = selected.size();
            if (picked.feasible) for (auto source : picked.sources) required = std::max(required, source + 1);
            else if (search_exhausted && (picked.search_exhausted || prospective.size() < selected.size() + local.count)) *search_exhausted = true;
            while (selected.size() < required) take(local);
        }
        finish_cohort(local);
        if (index + 1 < review.batches.size())
        {
            auto const& next = review.batches[index + 1];
            auto const& next_fs = review.farm.directories.at(size_t(next.lane)).filesystem;
            auto const next_bytes = sum(sum(next.final_bound_bytes, next.workspace_bound_bytes),
                sum(next.receipt_allowance_bytes, next.receipt_staging_bytes));
            auto const opening = sum(review.farm.headroom, next_bytes);
            if (next_fs != filesystem && available.at(next_fs) < opening)
            {
                // A replacement on the spare can open the next drive. Charge
                // only space independently recoverable there, once this group
                // is ready. Never lend that space to the current group.
                auto& target = pools.at(next_fs);
                uint64_t projected = available.at(next_fs);
                for (auto source : selected)
                {
                    auto const& plot = inventory.plots.at(size_t(source));
                    if (inventory.roots.at(plot.root).storage.filesystem == next_fs)
                        projected = sum(projected, reclaim.bytes(source, plot.identity.allocated_bytes));
                }
                size_t cursor = target.next;
                while (projected < opening && cursor < target.ranks.size() && cursor - target.next < batch_limit - selected.size())
                {
                    auto const source = ranked.at(target.ranks[cursor++]);
                    projected = sum(projected, reclaim.bytes(source, inventory.plots.at(size_t(source)).identity.allocated_bytes));
                }
                if (projected >= opening) while (target.next < cursor) take(target);
            }
            else if (next_fs == filesystem && (!review.reclaim_before_bytes ||
                (!suffix_extent.empty() && suffix_extent[batch.lane] && next.lane == batch.lane)))
            {
                auto const needed_after_ready = sum(opening, sum(batch.final_bound_bytes, batch.receipt_allowance_bytes));
                while (local.count && selected.size() < batch_limit)
                {
                    auto const source = ranked.at(local.ranks[local.next]);
                    auto const bytes = inventory.plots.at(size_t(source)).identity.allocated_bytes;
                    auto const credit = bytes <= review.reclaim_before_bytes ? reclaim.bytes(source, bytes) : 0;
                    if (sum(sum(available[filesystem], local_released), credit) >= needed_after_ready) break;
                    take(local);
                }
            }
        }
        auto const future = review.batches.size() - index - 1;
        auto const future_slots = future > ranked.size() / std::max<size_t>(1, batch_limit) ? ranked.size() : future * batch_limit;
        while (remaining > future_slots && selected.size() < batch_limit)
        { auto* pool = local.count ? &local : first_pool(false); require(pool, "migration source pool lost a reviewed candidate"); take(*pool); }
        require(remaining <= future_slots, "migration source mapping stranded candidates beyond its remaining batch slots");
        batch.first_source = review.sources.size(); batch.sources = selected.size();
        for (auto source : selected)
        {
            auto const& plot = inventory.plots.at(size_t(source)); auto const& source_fs = inventory.roots.at(plot.root).storage.filesystem;
            available[source_fs] = sum(available[source_fs], reclaim.bytes(source, plot.identity.allocated_bytes)); review.sources.push_back(source);
        }
        auto& bytes = available[filesystem]; auto const retained = sum(batch.final_bound_bytes, batch.receipt_allowance_bytes);
        bytes -= std::min(bytes, retained); --local.output_files; local.output_bytes -= batch.final_bound_bytes; remaining_output -= batch.final_bound_bytes;
    }
    require(!remaining && review.sources.size() == ranked.size(), "migration source mapping did not retain every selected candidate");
}
} // namespace group_grow::controller
