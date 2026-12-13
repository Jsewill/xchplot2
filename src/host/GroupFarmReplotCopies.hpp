// Private migration reviews are replicated under the existing destination and
// controller locks. Track each path with the stamp that admitted its contents.
#pragma once
#include "host/GroupFarmReplotReview.hpp"

namespace group_grow::controller
{
inline std::optional<stream_state::Stamp> check_replot_handoff(ReplotJournalSet const& saved,
    fs::path const& path, uint64_t max_ram)
{
    if (!replot_journal_stamp(path)) return {};
    require(saved.present && (saved.state.phase == ReplotPhase::handoff || saved.state.phase == ReplotPhase::complete),
        "ordinary farming metadata appeared before migration handoff");
    auto const file = read_farming_state(path, max_ram / 8);
    require(file.digest == stream_state::digest(farming_state_text(saved.state.farm)),
        "unrelated farming metadata cannot supply migration allocation credit");
    return file.stamp;
}

class ReplotReviewCopies
{
    ReplotInputs const& inputs_;
    std::vector<ReplotMetadataFile> destinations_;
    std::optional<ReplotMetadataFile> authority_;

    explicit ReplotReviewCopies(ReplotInputs const& inputs) : inputs_(inputs) {}

    void load_authority(Arguments const& args, ReplotJournalSet const& journal)
    {
        auto const& metadata = *journal.authority->metadata;
        auto const path = metadata.path / "grow-replot.review";
        auto local = read_farming_state(path, args.max_ram);
        check_private_replot_record(metadata, local.stamp, "migration controller review");
        if (inputs_.job) require(local.body == replot_job_text(*inputs_.job), "migration controller review differs from its selected immutable job");
        if (local.body.starts_with("ordinary-group-replot-job-v1\n"))
        {
            auto job = parse_replot_job(local.body, args.max_ram); auto const& farm = journal.state.farm;
            require(job.bindings.review_digest == inputs_.digest && job.bindings.job_id == inputs_.review.farm.job_id &&
                job.seed == farm.seed && job.seed_owner == farm.seed_owner && job.farmer == farm.farmer &&
                job.pool == farm.pool && job.pool_public_key == farm.pool_public_key,
                "migration controller job differs from its private saved identity");
            local.body = std::move(job.review);
        }
        if (local.body.starts_with("ordinary-group-replot-revalidation-"))
            local.body = parse_replot_revalidation(local.body, args.max_ram).origin_review;
        // A successor changes policy. The controller retains the immutable origin.
        require(local.body == (inputs_.revalidation ? inputs_.revalidation->origin_review : inputs_.origin_review_body) &&
            stream_state::digest(local.body) == inputs_.digest, "migration controller review differs from its selected immutable origin");
        metadata.check();
        authority_.emplace(path, local.stamp);
    }

public:
    // A first start may have written the private job to only one drive.
    // Check every existing record before copying keys to missing replicas.
    static ReplotReviewCopies restore(Arguments const& args, ReplotInputs const& inputs, ReplotJournalSet const& journal)
    {
        ReplotReviewCopies copies(inputs);
        if (journal.authority) copies.load_authority(args, journal);
        auto const body = inputs.job ? replot_job_text(*inputs.job) : std::string{};
        auto const digest = inputs.job ? stream_state::digest(body) : std::string{};
        if (inputs.job) copies.destinations_.resize(inputs.review.farm.directories.size());
        for (size_t lane = 0; lane < inputs.review.farm.directories.size(); ++lane)
        {
            auto const& replica = journal.replicas.at(lane);
            if (!replica.available) { require(inputs.allow_missing_roots, "migration destination is unavailable"); continue; }
            check_cancel(args);
            auto const& metadata = *replica.metadata;
            metadata.check();
            for (auto const* name : {"grow-farm.plan", "grow-farm.plan.next"})
                check_replot_handoff(journal, metadata.path / name, args.max_ram);
            if (!inputs.job) continue;
            metadata.require_fresh();
            auto const path = metadata.path / "grow-replot.review";
            if (!replot_journal_stamp(path)) continue;
            auto const file = read_farming_state(path, args.max_ram);
            require(file.digest == digest, "private migration job copies conflict; preserve them and restore the matching job");
            check_private_replot_record(metadata, file.stamp, "private migration job");
            copies.destinations_[lane] = {path, file.stamp};
        }
        for (size_t lane = 0; lane < copies.destinations_.size(); ++lane)
        {
            auto const& replica = journal.replicas[lane];
            if (!replica.available || !copies.destinations_[lane].first.empty()) continue;
            check_cancel(args);
            auto& metadata = *replica.metadata;
            metadata.require_fresh(); metadata.create();
            auto const path = metadata.path / "grow-replot.review";
            stream_state::atomic_save(path, body + digest + '\n', false);
            copies.destinations_[lane] = {path, stream_state::stamp(path)}; metadata.check();
        }
        return copies;
    }

    std::span<ReplotMetadataFile const> destinations() const { return destinations_; }

    fs::path retain_authority(Arguments const& args, FarmingMetadataDirectory const& metadata)
    {
        auto const path = metadata.path / "grow-replot.review";
        auto const saved = read_farming_state(args.from_plan, args.max_ram);
        require(saved.stamp == inputs_.stamp, "migration review changed during execution");
        stream_state::Stamp stamp;
        if (fs::exists(path))
        {
            auto const copy = read_farming_state(path, args.max_ram);
            require(copy.body == saved.body, "controller review conflicts with the selected job");
            stamp = copy.stamp;
        }
        else
        {
            stream_state::atomic_save(path, saved.body + saved.digest + '\n', false);
            stamp = stream_state::stamp(path);
        }
        check_private_replot_record(metadata, stamp, "migration controller review");
        authority_.emplace(path, stamp);
        return path;
    }

    void check_authority() const
    {
        if (authority_) require(stream_state::stamp(authority_->first) == authority_->second,
            "migration controller review changed during execution");
    }
    void check_destination(size_t lane) const
    {
        if (destinations_.empty()) return;
        auto const& [path, stamp] = destinations_.at(lane);
        if (path.empty() || (inputs_.allow_missing_roots && !replot_destination_available(inputs_.review, lane))) return;
        if (fs::exists(path)) require(stream_state::stamp(path) == stamp, "private migration job copy changed during execution");
        else require(inputs_.allow_missing_roots, "private migration job copy disappeared before controller authority");
    }
    void check(fs::path const& selected, bool available) const
    {
        if (available) require(stream_state::stamp(selected) == inputs_.stamp, "migration review changed during execution");
        else require(authority_.has_value(), "migration review became unavailable before controller authority retained it");
        check_authority();
        for (size_t lane = 0; lane < destinations_.size(); ++lane) check_destination(lane);
    }
};
} // namespace group_grow::controller
