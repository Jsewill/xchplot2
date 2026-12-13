// Translate saved migration progress into remaining harvester demand. A removed
// file can still have a loaded reader, so live admission needs unload evidence.
#pragma once
#include "host/GroupFarmMigration.hpp"

namespace group_grow::farm
{
// Count only unstarted groups. Independent completions can be ahead of
// the global receipt cursor. A queued group can also be at that cursor.
template<class Eligible>
uint64_t replot_unstarted_members(ReplotReview const& review, ReplotJournal const& state,
    bool head_started, Eligible eligible)
{
    uint64_t remaining = 0, first = 0;
    for (size_t lane = 0; lane < review.farm.directories.size(); ++lane)
    {
        auto const& layout = review.farm.directories[lane].layout;
        auto const end = grow_add(first, layout.files);
        if (end > state.batch && eligible(lane))
        {
            auto const through = state.batch > first ? state.batch - first : 0;
            auto const complete = state.completed_lanes.empty() ? through :
                std::max(through, state.completed_lanes.at(lane).files);
            auto pending = layout.total_members - layout.prefix_members(complete);
            for (auto const& output : state.queued)
                if (output.batch >= first + complete && output.batch < end)
                    pending -= layout.file_members(output.batch - first);
            if (head_started && !replot_cursor_queued(state) && state.batch >= first + complete)
                pending -= layout.file_members(state.batch - first);
            remaining = grow_add(remaining, pending);
        }
        first = end;
    }
    return remaining;
}

inline bool replot_replacement_owed(ReplotJournal const& state)
{
    return state.verified_stage || state.published || replot_cursor_queued(state) ||
        std::any_of(state.retirements.begin(), state.retirements.end(), [](auto const& source) {
            return source.predelete || source.state != ReplotRetirement::active;
        });
}

inline std::vector<Remaining> replot_inventory_counts(FarmInventory const& inventory)
{
    std::map<std::string, uint64_t> counts;
    for (auto const& plot : inventory.plots) if (!plot.alias_of && !replot_nonplot(plot))
    {
        require(!plot.workload_id.empty(), "every plot or opaque data entry requires a reviewed farm_resources workload assignment");
        ++counts[plot.workload_id];
    }
    std::vector<Remaining> result;
    for (auto const& [workload, count] : counts) result.push_back({workload, count});
    return result;
}

// Each lane covers a contiguous range of batches. Skip the global receipt
// prefix, even if a later destination finished while an earlier one was offline.
template<class Visit>
void visit_replot_completed_sources(ReplotReview const& review, ReplotJournal const& journal, Visit visit)
{
    uint64_t first = 0;
    for (size_t lane = 0; lane < journal.completed_lanes.size(); ++lane)
    {
        auto const end = grow_add(first, journal.completed_lanes[lane].files);
        for (auto batch = std::max(first, journal.batch); batch < end; ++batch)
        {
            auto const& plan = review.batches.at(size_t(batch));
            for (uint64_t offset = 0; offset < plan.sources; ++offset)
                visit(review.sources.at(size_t(plan.first_source + offset)));
        }
        first = grow_add(first, journal.farm.directories.at(lane).layout.files);
    }
}

// Visit each started retirement once. A pending claim can affect reader
// configuration, but only a durable retirement releases per-file demand.
template<class Visit>
void visit_replot_retirements(ReplotReview const& review, ReplotJournal const& journal, Visit visit)
{
    auto retired = [&](uint64_t index) { visit(index, ReplotRetirement::retired); };
    for (uint64_t position = 0; position < journal.retired_prefix; ++position)
        retired(review.sources.at(size_t(position)));
    auto pending = [&](uint64_t batch, std::vector<ReplotCandidateProgress> const& progress)
    {
        auto const first = review.batches.at(size_t(batch)).first_source;
        for (size_t offset = 0; offset < progress.size(); ++offset)
            if (progress[offset].state != ReplotRetirement::active)
                visit(review.sources.at(size_t(first) + offset), progress[offset].state);
    };
    if (journal.batch < review.batches.size() && !replot_lane_completed(journal, journal.batch))
        pending(journal.batch, journal.retirements);
    for (auto const& output : journal.queued) pending(output.batch, output.retirements);
    visit_replot_completed_sources(review, journal, retired);
}

class ReplotWorkloads
{
    // All views, including the returned unload candidates, borrow the immutable inventory.
    FarmInventory const& inventory_;
    std::vector<Remaining> original_;
    std::map<std::string_view, uint64_t> retired_;

public:
    ReplotWorkloads(FarmInventory const& inventory, ReplotReview const& review, ReplotJournal const& journal)
        : inventory_(inventory), original_(replot_inventory_counts(inventory))
    {
        visit_replot_retirements(review, journal, [&](uint64_t index, ReplotRetirement state)
        { if (state == ReplotRetirement::retired) record_retired(index); });
    }
    void record_retired(uint64_t index) { ++retired_[inventory_.plots.at(size_t(index)).workload_id]; }

    std::set<std::string_view> unload_candidates() const
    {
        std::set<std::string_view> result;
        for (auto const& count : original_)
            if (auto at = retired_.find(count.workload); at != retired_.end() && at->second == count.count)
                result.insert(at->first);
        return result;
    }
    bool pending_unload(std::set<std::string_view> const& confirmed) const
    {
        for (auto const& count : original_)
            if (auto at = retired_.find(count.workload); at != retired_.end() && at->second == count.count &&
                !confirmed.contains(count.workload)) return true;
        return false;
    }
    std::vector<Remaining> remaining(std::set<std::string_view> const& confirmed) const
    {
        auto counts = original_;
        for (auto& count : counts) if (auto at = retired_.find(count.workload); at != retired_.end())
        {
            require(at->second <= count.count, "migration retirement count exceeds its workload");
            count.count -= at->second;
            // Keep the burst until all routes have confirmed complete unload.
            if (!count.count && !confirmed.contains(count.workload)) count.count = 1;
        }
        return counts;
    }
    // Early-deletion forecasts may assume eventual unload. They never grant live admission.
    std::vector<Remaining> projected(ReplotReview const& review, ReplotBatch const& batch,
        std::span<size_t const> prospective) const
    {
        auto counts = original_;
        auto removed = retired_;
        for (auto source : prospective)
            ++removed[inventory_.plots.at(size_t(review.sources.at(size_t(batch.first_source) + source))).workload_id];
        for (auto& count : counts) if (auto at = removed.find(count.workload); at != removed.end())
        {
            require(at->second <= count.count, "projected retirement exceeds its reviewed workload population");
            count.count -= at->second;
        }
        return counts;
    }
};
} // namespace group_grow::farm
