// Run policy only. Pacing never changes a saved layout or authorizes retirement.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace group_grow
{
struct FillPace
{
    enum class Kind { unlimited, transition, members, bytes, duration, deadline };
    Kind kind = Kind::unlimited;
    // Seconds per unit, duration in seconds, or UTC seconds since the epoch.
    long double seconds = 0;
    std::string label = "unlimited";
};

// The saved lane and file ordinal survive changes to the set of online writers.
using FillGroup = std::pair<size_t, uint64_t>;

// A single coordinator charges a group once, when it actually starts. There is
// no accumulated credit for idle time. Finishing an admitted group is always free.
class FillSchedule
{
    using Kind = FillPace::Kind;
    using Clock = std::chrono::steady_clock;
    FillPace pace_;
    Clock::time_point start_, last_{};
    std::optional<FillGroup> last_group_;
    long double charge_ = 0;
public:
    explicit FillSchedule(FillPace pace, Clock::time_point start) : pace_(std::move(pace)), start_(start) {}
    void reset() { last_group_.reset(); charge_ = 0; }
    void admit(Clock::time_point now, FillGroup group, uint64_t members, long double bytes)
    {
        last_ = now;
        last_group_ = group;
        charge_ = pace_.kind == Kind::bytes ? bytes : members;
    }
    // Groups may publish out of order. Only the most recent start sets the
    // next interval. Correct its estimate without restarting that interval.
    void published(FillGroup group, uint64_t members, uint64_t bytes)
    {
        if (last_group_ != group) return;
        charge_ = pace_.kind == Kind::bytes ? bytes : members;
        last_group_.reset();
    }
    long double delay(Clock::time_point now, long double utc, uint64_t remaining,
                      long double transition_seconds = 0) const
    {
        using Seconds = std::chrono::duration<long double>;
        if (!charge_ || pace_.kind == Kind::unlimited) return 0;
        auto const elapsed = Seconds(now - last_).count();
        if (pace_.kind == Kind::members || pace_.kind == Kind::bytes)
            return std::max(0.L, charge_ * pace_.seconds - elapsed);
        auto const left = pace_.kind == Kind::transition ? transition_seconds :
            pace_.kind == Kind::deadline ? pace_.seconds - utc : pace_.seconds - Seconds(now - start_).count();
        if (left <= 0 || !remaining) return 0;
        // A proportional slot for the last group. Reprice its unspent part
        // whenever the target moves or the remaining destination set changes.
        return std::max(0.L, (charge_ * left - remaining * elapsed) / (charge_ + remaining));
    }
};
}
