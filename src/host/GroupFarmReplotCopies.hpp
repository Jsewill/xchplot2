// Private migration reviews are replicated under the existing destination and
// controller locks. Track each path with the stamp that admitted its contents.
#pragma once
#include "host/GroupFarmReplotReview.hpp"
#include "host/ShellArgument.hpp"
#include <algorithm>

namespace group_grow::controller
{
inline std::optional<stream_state::Stamp> check_replot_handoff(ReplotJournalSet const& saved,
    FarmingMetadataDirectory const& metadata, bool pending, uint64_t read_limit, std::string_view expected = {})
{
    auto const path = metadata.path / (pending ? "grow-farm.plan.next" : "grow-farm.plan");
    if (!replot_journal_stamp(path)) return {};
    auto conflict = [&]
    {
        return std::runtime_error("A different saved fill job occupies " + pos2gpu::shell_path(path) +
            ". Keep both jobs intact. Before resuming the replot, check the drive with " +
            pos2gpu::shell_program() + " status " + pos2gpu::shell_path(metadata.root));
    };
    if (!saved.present || (saved.state.phase != ReplotPhase::handoff && saved.state.phase != ReplotPhase::complete))
        throw conflict();
    auto const file = read_farming_state(path, read_limit);
    if (file.digest != (expected.empty() ? stream_state::digest(farming_state_text(saved.state.farm)) : expected))
        throw conflict();
    return file.stamp;
}

inline void check_replot_job_origin(ReplotJob const& job, ReplotInputs const& inputs, FarmingState const& farm)
{
    require(job.bindings.review_digest == inputs.digest && job.bindings.job_id == inputs.review.farm.job_id &&
        job.review == inputs.origin_review() && job.seed == farm.seed && job.seed_owner == farm.seed_owner &&
        job.farmer == farm.farmer && job.pool == farm.pool && job.pool_public_key == farm.pool_public_key,
        "The private migration job differs from the saved identity. Restore the matching review before resuming.");
}

// A new policy file contains the original public review, never the private
// job. Until the controller has its own copy, an original member supplies
// that envelope. Only accept it against the already loaded journal.
inline std::optional<FarmingStateFile> replot_preparing_job(ReplotInputs const& inputs,
    ReplotJournalSet const& journal, uint64_t memory)
{
    if (inputs.job || !inputs.revalidation || !journal.present || journal.authority ||
        !journal.state.authority_directory.empty()) return {};
    for (auto const& replica : journal.replicas)
    {
        if (!replica.available) continue;
        auto const& metadata = *replica.metadata;
        auto const path = metadata.path / "grow-replot.review";
        if (!replot_journal_stamp(path)) continue;
        auto saved = read_farming_state(path, memory);
        check_private_replot_record(metadata, saved.stamp, "private migration job");
        check_replot_job_origin(parse_replot_job(saved.body, memory), inputs, journal.state.farm);
        metadata.check();
        return saved;
    }
    return {};
}

class ReplotReviewCopies
{
    ReplotInputs const& inputs_;
    std::vector<ReplotMetadataFile> destinations_;
    std::optional<ReplotMetadataFile> authority_;
    std::string private_digest_;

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
            private_digest_ = local.digest;
            auto job = parse_replot_job(local.body, args.max_ram);
            check_replot_job_origin(job, inputs_, journal.state.farm);
            local.body = std::move(job.review);
        }
        if (local.body.starts_with("ordinary-group-replot-revalidation-"))
            local.body = parse_replot_revalidation(local.body, args.max_ram).origin_review;
        // A successor changes policy. The controller retains the immutable origin.
        require(local.body == inputs_.origin_review() &&
            stream_state::digest(local.body) == inputs_.digest, "migration controller review differs from its selected immutable origin");
        metadata.check();
        authority_.emplace(path, local.stamp);
    }

    ReplotMetadataFile inspect(Arguments const& args, ReplotJournalSet const& journal, size_t lane) const
    {
        check_cancel(args);
        auto const& metadata = *journal.replicas.at(lane).metadata;
        metadata.check();
        for (bool pending : {false, true}) check_replot_handoff(journal, metadata, pending, args.max_ram / 8);
        if (private_digest_.empty()) return {};
        metadata.require_fresh();
        auto const path = metadata.path / "grow-replot.review";
        if (!replot_journal_stamp(path)) return {};
        auto const file = read_farming_state(path, args.max_ram);
        if (file.digest != private_digest_)
            throw std::runtime_error("The saved replot job at " + pos2gpu::shell_path(path) +
                " differs from the controller copy. Preserve both copies and restore the matching job before resuming.");
        check_private_replot_record(metadata, file.stamp, "private migration job");
        return {path, file.stamp};
    }

    void restore_missing(Arguments const& args, ReplotJournalSet const& journal, size_t lane, std::string& body)
    {
        if (destinations_.empty() || !destinations_.at(lane).first.empty()) return;
        check_cancel(args);
        if (body.empty())
        {
            if (inputs_.job) body = replot_job_text(*inputs_.job);
            else
            {
                // A successor changes reader policy, but a direct job must
                // retain the original private identity on every drive.
                require(authority_.has_value(), "missing controller copy of the private migration job");
                check_authority();
                auto saved = read_farming_state(authority_->first, args.max_ram);
                require(saved.stamp == authority_->second && saved.digest == private_digest_,
                    "migration controller review changed during recovery");
                body = std::move(saved.body);
            }
        }
        auto& metadata = *journal.replicas.at(lane).metadata;
        metadata.require_fresh(); metadata.create();
        auto const path = metadata.path / "grow-replot.review";
        stream_state::atomic_save(path, body + private_digest_ + '\n', false);
        destinations_[lane] = {path, stream_state::stamp(path)}; metadata.check();
    }

public:
    // A first start may have written the private job to only one drive.
    // Check every existing record before copying keys to missing replicas.
    static ReplotReviewCopies restore(Arguments const& args, ReplotInputs const& inputs, ReplotJournalSet const& journal)
    {
        ReplotReviewCopies copies(inputs);
        if (journal.authority) copies.load_authority(args, journal);
        std::string body;
        if (inputs.job && copies.private_digest_.empty())
        {
            body = replot_job_text(*inputs.job);
            copies.private_digest_ = stream_state::digest(body);
        }
        else if (auto origin = replot_preparing_job(inputs, journal, args.max_ram - inputs.memory_bytes))
        {
            copies.private_digest_ = std::move(origin->digest);
            body = std::move(origin->body);
        }
        if (!copies.private_digest_.empty()) copies.destinations_.resize(inputs.review.farm.directories.size());
        for (size_t lane = 0; lane < inputs.review.farm.directories.size(); ++lane)
        {
            auto const& replica = journal.replicas.at(lane);
            if (!replica.available) { require(inputs.allow_missing_roots, "migration destination is unavailable"); continue; }
            auto copy = copies.inspect(args, journal, lane);
            if (!copies.destinations_.empty()) copies.destinations_[lane] = std::move(copy);
        }
        for (size_t lane = 0; lane < copies.destinations_.size(); ++lane)
        {
            if (journal.replicas[lane].available) copies.restore_missing(args, journal, lane, body);
        }
        return copies;
    }

    std::span<ReplotMetadataFile const> destinations() const { return destinations_; }

    // Called after reacquiring the reviewed native drive and checking the
    // controller journal. A conflicting copy must never be overwritten.
    void reconnect(Arguments const& args, ReplotJournalSet const& journal, size_t lane)
    {
        check_authority();
        auto copy = inspect(args, journal, lane);
        if (destinations_.empty()) return;
        destinations_.at(lane) = std::move(copy);
        std::string body;
        restore_missing(args, journal, lane, body);
    }

    // The ordinary handoff reopens the journal and receipt chains. Reuse the
    // potentially large review only through a copy verified under these locks.
    ReplotReview const* handoff_review(fs::path const& path, std::string const& digest) const
    {
        auto matching = [&](ReplotMetadataFile const& copy)
        {
            if (copy.first != path) return false;
            require(copy.second == stream_state::stamp(path), "migration review changed during ordinary farm handoff");
            return true;
        };
        if (!(authority_ && matching(*authority_)) && !std::any_of(destinations_.begin(), destinations_.end(), matching)) return nullptr;
        require(inputs_.digest == digest, "migration review differs from the completed journal");
        return &inputs_.review;
    }

    ReplotMetadataFile controller_source(Arguments const& args) const
    {
        if (!destinations_.empty())
        {
            require(!destinations_.front().first.empty(), "Reconnect the first destination before saving the controller review.");
            return destinations_.front();
        }
        return {args.from_plan, *inputs_.stamp};
    }
    fs::path retain_authority(Arguments const& args, FarmingMetadataDirectory const& metadata, ReplotMetadataFile const& source)
    {
        auto const path = metadata.path / "grow-replot.review";
        auto const saved = read_farming_state(source.first, args.max_ram);
        require(saved.stamp == source.second && (private_digest_.empty() || saved.digest == private_digest_),
            "migration review changed during execution");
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
        auto const current = replot_journal_stamp(path);
        if (!current || *current != stamp)
            throw std::runtime_error("The private replot review is missing or changed at " + file_io::path_text(path) +
                ". Preserve the job records and check status on another original drive or the controller.");
    }
    void check(fs::path const& selected, bool available) const
    {
        check_authority();
        auto const private_path = available && inputs_.job ? file_io::normalized_absolute(selected) : fs::path{};
        bool private_selection = false;
        for (size_t lane = 0; lane < destinations_.size(); ++lane)
        {
            check_destination(lane);
            // A returning copy of the selected private job may have a new
            // inode. Its exact body was checked before accepting that stamp.
            if (!private_path.empty() && destinations_[lane].first == private_path) private_selection = true;
        }
        if (!available) require(authority_.has_value(), "migration review became unavailable before controller authority retained it");
        else if (!private_selection) require(stream_state::stamp(selected) == inputs_.stamp, "migration review changed during execution");
    }
};
} // namespace group_grow::controller
