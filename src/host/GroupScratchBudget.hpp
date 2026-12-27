#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace group_grow
{
struct ScratchWriteLimit : std::runtime_error
{
    using std::runtime_error::runtime_error;
    // Only a temporary shortfall in a rolling window can change on its own.
    uint64_t retry_bytes = 0;
    bool interrupted_write = false;
};

// An invocation shares one allowance across all external scratch files,
// including concurrent writers, merge passes and reservation fallbacks.
// The destination and filesystem metadata are outside this logical I/O count.
class ScratchWriteBudget
{
public:
    using Clock = std::chrono::steady_clock;
    using Minute = std::chrono::time_point<Clock, std::chrono::minutes>;
    using History = std::deque<std::pair<Minute, uint64_t>>;
    using Checkpoint = std::function<void(History const&, Minute, uint64_t)>;
private:
    // Retain the oldest minute until its last possible write is 24 hours
    // old. This bounds the log at 1441 entries even under continuous I/O.
    struct Day
    {
        enum class Recovery { ordinary, waiting, retrying };
        Recovery recovery = Recovery::ordinary;
        Clock::time_point (*now)();
        History issued;
        uint64_t used = 0;
        std::string job;
        Clock::duration epoch{};
        Minute reserved_at{};
        uint64_t reserved = 0;
        Checkpoint checkpoint;
        bool written = false;
        explicit Day(Clock::time_point (*clock)()) : now(clock) {}
        ~Day()
        {
            // Release any unused advance on a clean exit. The last durable
            // checkpoint already covers all writes if finalization fails.
            if (written) try { checkpoint(issued, {}, 0); } catch (...) {}
        }
        void reserve(Minute minute, uint64_t bytes, uint64_t left)
        {
            if (!checkpoint || !bytes) return;
            if (minute != reserved_at || reserved < bytes)
            {
                // Amortize the durability barrier across sequential writes.
                // An advance can only be spent in the minute it was recorded.
                auto const advance = std::min(left, std::max(bytes, uint64_t(256) << 20));
                checkpoint(issued, minute, advance);
                reserved_at = minute; reserved = advance; written = true;
            }
            reserved -= bytes;
        }
        Minute expire()
        {
            auto const minute = std::chrono::floor<std::chrono::minutes>(now() + epoch);
            while (!issued.empty() && minute - issued.front().first > std::chrono::hours(24))
            {
                used -= issued.front().second;
                issued.pop_front();
            }
            return minute;
        }
    };
    struct Device
    {
        std::string directory;
        std::atomic<uint64_t> written{};
    };
    std::atomic<uint64_t> left_;
    std::unique_ptr<Day> const day_;
    mutable std::mutex mutex_;
    std::map<uint64_t, Device> devices_;
    uint64_t reserved_bytes_ = 0, peak_reserved_bytes_ = 0;
public:
    uint64_t const limit;
    // A live group's expected traffic, shared by its scratch segments. Only
    // claim() and refund() change the actual allowance and recovery history.
    struct Forecast
    {
        std::atomic<uint64_t> expected;
        std::atomic<uint64_t> written{};
        uint64_t const incoming;
        explicit Forecast(uint64_t bytes, uint64_t input = 0) : expected(bytes), incoming(input) {}
        uint64_t remaining() const
        {
            auto const total = expected.load(std::memory_order_acquire);
            return total - std::min(total, written.load(std::memory_order_acquire));
        }
        void revise(uint64_t remaining)
        {
            auto const spent = written.load(std::memory_order_acquire);
            expected.store(spent + std::min(UINT64_MAX - spent, remaining), std::memory_order_release);
        }
        void finish() { expected.store(0, std::memory_order_release); }
    };
    explicit ScratchWriteBudget(uint64_t bytes, bool daily = false, Clock::time_point (*clock)() = Clock::now)
        : left_(bytes), day_(daily ? std::make_unique<Day>(clock) : nullptr), limit(bytes) {}
    bool daily() const { return bool(day_); }
    // The fill controller binds the job before admitting any scratch writer.
    // Retries and changes to the drive list keep the same shared allowance.
    bool bound(std::string const& job) const
    {
        std::lock_guard lock(mutex_);
        return day_ && !job.empty() && day_->job == job;
    }
    void bind(std::string job, History saved, Checkpoint checkpoint,
        std::chrono::system_clock::time_point wall = std::chrono::system_clock::now())
    {
        using namespace std::chrono;
        std::lock_guard lock(mutex_);
        if (!day_ || job.empty() || !day_->job.empty() || day_->used)
            throw ScratchWriteLimit("cannot change the daily scratch budget of a running job");
        // Anchor once. A wall clock adjustment while plotting cannot renew
        // any credit early. Persist the minute number for the next process.
        auto const epoch = duration_cast<Clock::duration>(wall.time_since_epoch()) - day_->now().time_since_epoch();
        auto const minute = Minute(floor<minutes>(wall.time_since_epoch()));
        uint64_t used = 0;
        Minute last{};
        for (auto const& [at, bytes] : saved)
        {
            if (at <= last || !bytes || at > minute || bytes > UINT64_MAX - used)
                throw ScratchWriteLimit("invalid daily scratch history. Check the system clock and restore the saved usage record");
            last = at; used += bytes;
        }
        day_->job = std::move(job); day_->epoch = epoch; day_->issued = std::move(saved);
        day_->used = used; day_->checkpoint = std::move(checkpoint);
        day_->expire();
    }
    std::string setting() const { return std::to_string(limit) + (daily() ? "/day" : ""); }
    uint64_t remaining() const
    {
        if (!day_) return left_.load(std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        day_->expire();
        return limit - std::min(limit, day_->used);
    }
    // Grants can refer to multiple directories on a single filesystem.
    // Register at admission. The map keeps counters stable for all writers.
    std::atomic<uint64_t>* counter(uint64_t device, std::string const& directory)
    {
        std::lock_guard lock(mutex_);
        auto& item = devices_[device];
        if (item.directory.empty()) item.directory = directory;
        return &item.written;
    }
    std::vector<std::pair<std::string, uint64_t>> writes() const
    {
        std::vector<std::pair<std::string, uint64_t>> result;
        std::lock_guard lock(mutex_);
        for (auto const& [_, item] : devices_)
            if (auto const bytes = item.written.load(std::memory_order_relaxed))
                result.emplace_back(item.directory, bytes);
        return result;
    }
    // Count space held simultaneously by admitted writers. Trimming or
    // reclaiming a segment frees space without refunding any write credit.
    void reserve_space(uint64_t bytes)
    {
        std::lock_guard lock(mutex_);
        reserved_bytes_ += std::min(bytes, UINT64_MAX - reserved_bytes_);
        peak_reserved_bytes_ = std::max(peak_reserved_bytes_, reserved_bytes_);
    }
    void release_space(uint64_t bytes)
    {
        std::lock_guard lock(mutex_);
        reserved_bytes_ -= std::min(bytes, reserved_bytes_);
    }
    // A restored writer owns its files even while waiting for an engine.
    // The exclusive engine takes over the existing charge while open.
    struct RetainedSpace
    {
        std::shared_ptr<ScratchWriteBudget> budget;
        uint64_t bytes;
        RetainedSpace(std::shared_ptr<ScratchWriteBudget> const& owner, uint64_t reserved)
            : budget(owner), bytes(reserved) { budget->reserve_space(bytes); }
        RetainedSpace(RetainedSpace const&) = delete;
        RetainedSpace& operator=(RetainedSpace const&) = delete;
        ~RetainedSpace() { if (bytes) budget->release_space(bytes); }
        void resume(uint64_t current)
        {
            if (current > bytes) budget->reserve_space(current - bytes);
            else if (current < bytes) budget->release_space(bytes - current);
            bytes = 0;
        }
    };
    uint64_t peak_reserved_bytes() const
    {
        std::lock_guard lock(mutex_);
        return peak_reserved_bytes_;
    }
private:
    // Daily callers hold mutex_ and have expired the old charges.
    Minute available_at(uint64_t required, Minute minute) const
    {
        // The first expiry may not free enough, especially if the operator
        // has lowered the allowance since the last run.
        auto used = day_->used;
        if (used <= limit - required) return minute;
        for (auto const& [at, bytes] : day_->issued)
        {
            used -= bytes;
            if (used <= limit - required) return at + std::chrono::hours(24) + std::chrono::minutes(1);
        }
        throw ScratchWriteLimit("inconsistent daily scratch history");
    }
    [[noreturn]] void exhausted(uint64_t left, uint64_t required, Minute minute = {}, bool writing = false) const
    {
        std::string action = !daily() ? "Increase --scratch-write-limit in the resume command. " :
            required > limit ? "This exceeds the entire daily limit. Waiting won't help. Resume with a larger limit if the drive allows it. " :
            "Resume after earlier writes leave the 24-hour window. ";
        if (daily() && required <= limit)
        {
            auto const delay = (available_at(required, minute) - minute).count();
            action += "With no further writes, retry in about " + std::to_string(delay / 60) +
                " h " + std::to_string(delay % 60) + " min. ";
        }
        ScratchWriteLimit error("External scratch needs at least " + std::to_string(required) + " bytes for this operation. " +
            std::to_string(left) + " bytes remain under --scratch-write-limit. Keep any checkpoint. " + action +
            "For new groups, --construction incremental avoids external scratch");
        if (daily() && required <= limit)
        {
            // An interrupted merge may have to redo more than the single
            // blocked write. Start its recovery with a full allowance.
            error.retry_bytes = writing ? limit : required;
            error.interrupted_write = writing;
        }
        throw error;
    }
    uint64_t daily_available(Minute minute, uint64_t required, bool writing = false) const
    {
        auto const left = limit - std::min(limit, day_->used);
        if (required && day_->recovery == Day::Recovery::waiting) required = std::max(required, limit);
        if (required > left) exhausted(left, required, minute, writing);
        return left;
    }
public:
    // Only the controller, after all writers have drained, schedules a
    // retry. Keep the full-window requirement across pauses or a new plan.
    bool retry_interrupted_write()
    {
        std::lock_guard lock(mutex_);
        if (!day_ || day_->recovery == Day::Recovery::retrying) return false;
        day_->recovery = Day::Recovery::waiting;
        return true;
    }
    void checkpoint_advanced()
    {
        if (!day_) return;
        std::lock_guard lock(mutex_);
        if (day_->recovery == Day::Recovery::retrying) day_->recovery = Day::Recovery::ordinary;
    }
    std::chrono::seconds retry_delay(uint64_t required) const
    {
        if (!day_ || !required || required > limit) return {};
        std::lock_guard lock(mutex_);
        auto const at = available_at(required, day_->expire());
        return std::max(std::chrono::seconds::zero(),
            std::chrono::ceil<std::chrono::seconds>(at - (day_->now() + day_->epoch)));
    }
    void require_available(uint64_t required) const
    {
        if (day_)
        {
            std::lock_guard lock(mutex_);
            daily_available(day_->expire(), required);
        }
        else if (auto const left = remaining(); required > left) exhausted(left, required);
    }
    Minute claim(uint64_t bytes)
    {
        if (day_)
        {
            std::lock_guard lock(mutex_);
            auto const minute = day_->expire();
            auto const left = daily_available(minute, bytes, true);
            day_->reserve(minute, bytes, left);
            if (!bytes) return minute;
            if (day_->recovery == Day::Recovery::waiting) day_->recovery = Day::Recovery::retrying;
            if (day_->issued.empty() || day_->issued.back().first != minute)
                day_->issued.emplace_back(minute, 0);
            day_->issued.back().second += bytes;
            day_->used += bytes;
            return minute;
        }
        auto left = remaining();
        do { if (bytes > left) exhausted(left, bytes); }
        while (!left_.compare_exchange_weak(left, left - bytes, std::memory_order_relaxed));
        return {};
    }
    void refund(uint64_t bytes, Minute minute)
    {
        if (!day_) { left_.fetch_add(bytes, std::memory_order_relaxed); return; }
        std::lock_guard lock(mutex_);
        // A delayed short write can only return its own unexpired credit.
        for (auto it = day_->issued.begin(); it != day_->issued.end(); ++it) if (it->first == minute)
        {
            it->second -= bytes;
            day_->used -= bytes;
            if (!it->second) day_->issued.erase(it);
            return;
        }
    }
};
}
