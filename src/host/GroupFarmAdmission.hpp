// Admission belongs to the fill coordinator. No worker, writer or scratch lease
// is acquired to wait for a future start.
#pragma once
#include "host/GroupDashboard.hpp"
#include "host/GroupFarmAdapters.hpp"
#include "host/GroupPlotterLimits.hpp"
#include <cmath>
#include <iostream>

namespace group_grow::controller
{
class FarmAdmission
{
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<long double>;
    using Kind = FillPace::Kind;
    FillSchedule schedule_;
    Clock::time_point observed_{}, refresh_{};
    long double window_ = 0;
    std::string notice_;
    uint64_t countdown_ = 0;

    static void print_notice(Arguments const& args, std::string const& message)
    {
        if (args.quiet) return;
        auto print = [&] { std::cerr << "[fill] " << message << '\n'; };
        if (args.dashboard) args.dashboard->while_hidden(print);
        else print();
    }

    template<class Reader>
    void transition(Arguments const& args, Reader reader)
    {
        std::string notice;
        try
        {
            auto options = reader();
            if (options.executable.empty()) options.executable = profile_detail::find_chia_executable();
            options.limits.timeout_ms = std::min<uint64_t>(options.limits.timeout_ms, 5000);
            options.limits.cancelled = args.cancelled;
            window_ = options.executable.empty() ? 0 : farm::adapter_detail::observe_transition(options);
            notice = options.executable.empty() ? "Chia executable unavailable, continuing at full speed" :
                window_ ? "Matching Chia's PoS1 phase-out" : "Outside the PoS1 transition, continuing at full speed";
        }
        catch (std::exception const&)
        {
            // A target is optional. Replot separately enforces its mandatory
            // live reader, service, proof and retirement checks.
            window_ = 0;
            notice = "No recent synced Chia transition data, continuing at full speed and retrying in one minute";
        }
        check_cancel(args);
        observed_ = Clock::now();
        refresh_ = observed_ + std::chrono::minutes(1);
        if (!window_) schedule_.reset();
        if (notice_ == notice) return;
        notice_ = notice;
        print_notice(args, "--pace transition: " + notice + ".");
        if (args.dashboard_job) args.dashboard_job->decision("Transition pacing", notice);
    }
public:
    explicit FarmAdmission(Arguments const& args) : schedule_(args.pace, args.command_started) {}

    // A missing target restores normal speculative execution as well.
    bool active(Arguments const& args) const
    {
        switch (args.pace.kind)
        {
        case Kind::unlimited: return false;
        case Kind::transition: return window_ > Seconds(Clock::now() - observed_).count();
        case Kind::deadline: return args.pace.seconds > Seconds(std::chrono::system_clock::now().time_since_epoch()).count();
        case Kind::duration: return args.pace.seconds > Seconds(Clock::now() - args.command_started).count();
        default: return true;
        }
    }
    template<class Reader, class Remaining>
    long double delay(Arguments const& args, Reader reader, Remaining remaining)
    {
        if (args.pace.kind == Kind::transition && Clock::now() >= refresh_) transition(args, reader);
        if (!active(args)) return 0;
        auto const now = Clock::now();
        auto const timed = args.pace.kind != Kind::members && args.pace.kind != Kind::bytes;
        auto const utc = Seconds(std::chrono::system_clock::now().time_since_epoch()).count();
        return schedule_.delay(now, utc, timed ? remaining() : 0, window_ - Seconds(now - observed_).count());
    }
    void admitted(Arguments const& args, uint64_t group, uint64_t members, long double bytes)
    {
        if (active(args)) schedule_.admit(Clock::now(), group, members, bytes);
    }
    void published(uint64_t group, uint64_t members, uint64_t bytes)
    {
        schedule_.published(group, members, bytes);
    }
    // Recheck controls, cancellation and changing resources even on long waits.
    static std::chrono::milliseconds poll_interval(long double delay)
    {
        return std::chrono::milliseconds(int(std::clamp(std::ceil(delay * 1000), 1.L, 500.L)));
    }
    bool waiting() const { return countdown_ != 0; }
    void report(Arguments const& args, long double delay)
    {
        auto const seconds = uint64_t(std::min<long double>(std::ceil(delay), INT64_MAX));
        if (seconds == countdown_) return;
        std::string message;
        if (seconds)
        {
            message = "Pacing " + args.pace.label + "   Next group in ";
            if (seconds >= 86400) message += std::to_string(seconds / 86400) + "d ";
            message += dashboard_clock(seconds % 86400);
        }
        if (args.dashboard_job) args.dashboard_job->pacing(message);
        if (seconds && !waiting())
            print_notice(args, message + " (estimate). Ctrl-C stops safely. Resume with --pace unlimited for full speed.");
        countdown_ = seconds;
    }
};
}
