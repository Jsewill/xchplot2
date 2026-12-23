#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace group_grow
{
class WorkerGenerationProgress
{
public:
    using Clock = std::chrono::steady_clock;
    struct Remaining { uint64_t ready = 0; bool funded = false; Clock::time_point due{}; };

    explicit WorkerGenerationProgress(unsigned members, unsigned committed = 0) : limit_(members), committed_(committed) {}

    void extent(unsigned members)
    {
        std::lock_guard lock(mutex_);
        limit_ = members;
        if (members < committed_ + members_.size()) members_.resize(members - std::min(committed_, members));
    }
    void admit(unsigned first, unsigned count, Clock::time_point due = {})
    {
        std::lock_guard lock(mutex_);
        admitted_first_ = first; admitted_end_ = first + count; admitted_due_ = due;
        auto const end = std::min(limit_, admitted_end_);
        if (end > committed_ + members_.size()) members_.resize(end - committed_);
    }
    void assigned(unsigned first, unsigned count)
    { update(first, count, Unassigned, Assigned); }
    void retry(unsigned first, unsigned count)
    { update(first, count, Assigned, Unassigned); }
    void received(unsigned first, unsigned count)
    {
        std::lock_guard lock(mutex_);
        for (unsigned i = std::max(first, committed_); i < end_of(first, count); ++i)
            members_[i - committed_] = Usable;
    }
    void commit(unsigned prefix)
    {
        std::lock_guard lock(mutex_);
        if (prefix < committed_) members_.clear();
        else members_.erase(members_.begin(), members_.begin() + std::min<std::size_t>(prefix - committed_, members_.size()));
        committed_ = prefix;
    }
    void retire(unsigned first, unsigned count, unsigned kept = 0)
    {
        std::lock_guard lock(mutex_);
        if (first == admitted_first_ && first + count == admitted_end_) admitted_end_ = admitted_first_;
        for (unsigned i = std::max(first + kept, committed_); i < end_of(first, count); ++i)
            members_[i - committed_] = Unassigned;
    }
    void close()
    {
        std::lock_guard lock(mutex_);
        closed_ = true;
    }
    Remaining remaining(unsigned first, unsigned count) const
    {
        std::lock_guard lock(mutex_);
        Remaining result;
        if (closed_) return result;
        auto const begin = std::max(first, committed_);
        auto const end = std::min(limit_, first + count);
        result.ready = end - std::min(end, begin);
        for (unsigned i = begin; i < end_of(first, count); ++i)
        {
            auto const state = members_[i - committed_];
            result.ready -= state != Unassigned;
            if (state == Usable) continue;
            bool const admitted = i >= admitted_first_ && i < admitted_end_;
            result.funded |= state == Assigned || admitted;
            if (admitted) result.due = admitted_due_;
        }
        return result;
    }
    std::size_t storage_bytes() const
    {
        std::lock_guard lock(mutex_);
        return members_.capacity() * sizeof(State);
    }

private:
    enum State : uint8_t { Unassigned, Assigned, Usable };
    unsigned end_of(unsigned first, unsigned count) const
    { return std::min(first + count, committed_ + unsigned(members_.size())); }

    void update(unsigned first, unsigned count, State old, State next)
    {
        std::lock_guard lock(mutex_);
        for (unsigned i = std::max(first, committed_); i < end_of(first, count); ++i)
            if (members_[i - committed_] == old) members_[i - committed_] = next;
    }

    mutable std::mutex mutex_;
    std::vector<State> members_;
    unsigned limit_, committed_, admitted_first_ = 0, admitted_end_ = 0;
    Clock::time_point admitted_due_{};
    bool closed_ = false;
};

struct WorkerGenerationReceipt
{
    std::shared_ptr<WorkerGenerationProgress> progress;
    unsigned first = 0;

    void received(unsigned count) const { if (progress) progress->received(first, count); }
    void retire(unsigned count, unsigned kept = 0) const { if (progress) progress->retire(first, count, kept); }
};

// Assign only while the task owns the member. A validated delivery stays
// assigned until the destination can use it, for example after scratch seals.
class WorkerGenerationAssignment
{
public:
    WorkerGenerationAssignment() = default;
    WorkerGenerationAssignment(WorkerGenerationAssignment const&) = delete;
    WorkerGenerationAssignment& operator=(WorkerGenerationAssignment const&) = delete;
    void start(WorkerGenerationReceipt value, unsigned count)
    {
        receipt_ = std::move(value); count_ = count;
        if (receipt_.progress) receipt_.progress->assigned(receipt_.first, count_);
    }
    void delivered() { count_ = 0; }
    void release()
    {
        if (count_ && receipt_.progress) receipt_.progress->retry(receipt_.first, count_);
        count_ = 0;
    }
    ~WorkerGenerationAssignment() { release(); }

private:
    WorkerGenerationReceipt receipt_;
    unsigned count_ = 0;
};

class WorkerPrivateSingleton;

// Other destinations can hide a transfer until their funded work finishes.
// At startup the controller can count fitting members before it can time them.
struct WorkerGenerationWindow
{
    using Clock = std::chrono::steady_clock;
    struct Covered
    {
        std::weak_ptr<const WorkerGenerationProgress> group;
        unsigned first, members;
    };
    Clock::time_point until{};
    uint64_t unpriced_members = 0;
    unsigned receivers = 1;
    std::shared_ptr<const std::vector<Covered>> covered;
    WorkerGenerationReceipt receipt;
    std::shared_ptr<WorkerPrivateSingleton> private_singleton;
    // A producer with another source may take back its own queued request.
    // This is only consulted before a lease, never after starting work.
    std::function<bool()> withdraw_queued;

    WorkerGenerationWindow(Clock::time_point end = {}, uint64_t members = 0, unsigned funded_receivers = 1)
        : until(end), unpriced_members(members), receivers(funded_receivers) {}

    Clock::time_point priced_until() const
    {
        return unpriced_members ? Clock::time_point{} : until;
    }

    WorkerGenerationWindow current(Clock::time_point now) const
    {
        if (!covered) return {until, unpriced_members, receivers};
        auto due = now;
        uint64_t ready = 0;
        unsigned funded = 1;
        for (auto const& work : *covered)
            if (auto group = work.group.lock())
            {
                auto const remaining = group->remaining(work.first, work.members);
                ready += remaining.ready;
                due = std::max(due, remaining.due);
                funded += remaining.funded;
            }
        return {due, ready, std::min(receivers, funded)};
    }

    WorkerGenerationWindow at(unsigned first) const
    {
        auto work = *this; work.receipt.first = first; return work;
    }
};
}
