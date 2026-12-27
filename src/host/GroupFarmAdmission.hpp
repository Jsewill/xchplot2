// Admission belongs to the fill coordinator. No worker, writer or scratch lease
// is acquired to wait for a future start.
#pragma once
#include "host/GroupDashboard.hpp"
#include "host/GroupFarmAdapters.hpp"
#include "host/GroupFarming.hpp"
#include "host/GroupPlotterLimits.hpp"
#include "host/HostMemory.hpp"
#include <cmath>
#include <iostream>
#include <thread>

namespace group_grow::controller
{
// Record only live pressure on work that already fits the configured budget.
// Of several blocked destinations, any one with enough headroom can progress.
struct HostMemoryNeed
{
    uint64_t growth = 0, available = 0;
    bool fits(uint64_t bytes, std::optional<uint64_t> free)
    {
        if (!free || bytes <= *free) return true;
        if (!growth || bytes - *free < growth - available) *this = {bytes, *free};
        return false;
    }
    void consider(HostMemoryNeed const& other) { fits(other.growth, other.available); }
};

class HostMemoryPressure : public FarmingResourceError
{
public:
    static constexpr std::string_view condition = "There is too little free host RAM for the next plotting step.";
    static constexpr std::string_view next = "Free host RAM or let competing work finish. Fill retries for up to five minutes.";
    HostMemoryNeed const need;
    explicit HostMemoryPressure(HostMemoryNeed observed) :
        FarmingResourceError("The next plotting step needs " + farming_size(observed.growth) +
            " of free host RAM. " + farming_size(observed.available) + " is available. Free at least " +
            farming_size(observed.growth - observed.available) + " or wait for competing work to finish.", true),
        need(observed) {}
};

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
    bool paced_ = false;
    Clock::duration memory_waited_{};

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
    bool paced() const { return paced_; }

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
    void admitted(Arguments const& args, FillGroup group, uint64_t members, long double bytes)
    {
        if (!active(args)) return;
        paced_ = true;
        schedule_.admit(Clock::now(), group, members, bytes);
    }
    void published(FillGroup group, uint64_t members, uint64_t bytes, bool new_output = true)
    {
        if (new_output) memory_waited_ = {};
        schedule_.published(group, members, bytes);
    }
    // Recheck controls, cancellation and changing resources even on long waits.
    static std::chrono::milliseconds poll_interval(long double delay)
    {
        return std::chrono::milliseconds(int(std::clamp(std::ceil(delay * 1000), 1.L, 500.L)));
    }
    bool waiting() const { return countdown_ != 0; }
    // Retrying releases the old workspace. Free RAM alone can therefore look
    // sufficient on every retry. Bound total waiting until a group is published.
    template<class Poll>
    void wait_for_memory(Arguments const& args, HostMemoryPressure const& pressure, Poll poll)
    {
        constexpr auto limit = std::chrono::minutes(5);
        auto exhausted = [](HostMemoryPressure const& shortage) {
            return FarmingResourceError("Still short of RAM after five minutes of waiting. " +
                std::string(shortage.what()) + " Resume the saved job with fill.", true);
        };
        if (memory_waited_ >= limit) throw exhausted(pressure);
        bool const first = !memory_waited_.count();
        if (first)
            print_notice(args, std::string(pressure.what()) + " Retrying for up to five minutes. Ctrl-C stops safely.");
        paced_ = true;
        countdown_ = 0;
        auto const start = Clock::now();
        auto const deadline = start + (limit - memory_waited_);
        auto const retry = start + std::chrono::seconds(first ? 1 : 5);
        auto available = pressure.need.available;
        while (Clock::now() < deadline && poll())
        {
            if (args.dashboard_job)
                args.dashboard_job->pacing("Waiting for host RAM   " + farming_size(pressure.need.growth) + " needed, " +
                    farming_size(available) + " free", DashboardJob::Wait::memory);
            std::this_thread::sleep_for(poll_interval(0.5L));
            // Keep drive and control polling live without repeatedly opening
            // the job, starting workers or printing the same plan.
            auto const memory = profile_detail::memory_bound();
            if (memory.observed) available = memory.available;
            if (Clock::now() >= retry && (!memory.observed || available >= pressure.need.growth)) break;
        }
        memory_waited_ += Clock::now() - start;
        if (args.dashboard_job) args.dashboard_job->pacing({});
        // A fresh admission still has a chance if the last sample was
        // sufficient. Otherwise keep the saved job closed at the deadline.
        if (memory_waited_ >= limit && available < pressure.need.growth && poll())
            throw exhausted(HostMemoryPressure({pressure.need.growth, available}));
    }
    // Call only after draining construction. Do not sleep in a disk permit,
    // GPU operation or worker lease. Polling keeps normal job controls live.
    template<class Poll>
    bool wait_for_scratch(Arguments const& args, ScratchWriteLimit const& error, Poll poll)
    {
        auto const& budget = args.scratch_writes;
        if (!budget || !budget->daily() || !error.retry_bytes || error.retry_bytes > budget->limit) return false;
        if (error.interrupted_write && !budget->retry_interrupted_write())
            throw ScratchWriteLimit("Recovery spent another daily scratch allowance without advancing the checkpoint. "
                "Keep the checkpoint and increase --scratch-write-limit if the drive allows it.");
        paced_ = true;
        countdown_ = 0;
        bool announced = false;
        std::chrono::seconds last{};
        for (;;)
        {
            auto const delay = budget->retry_delay(error.retry_bytes);
            if (!delay.count()) break;
            if (delay != last)
            {
                auto const seconds = uint64_t(delay.count());
                auto const message = std::string("Daily scratch limit   Retrying in ") + dashboard_clock(seconds);
                if (args.dashboard_job) args.dashboard_job->pacing(message, DashboardJob::Wait::scratch);
                if (!announced) print_notice(args, message + ". Ctrl-C stops safely. Resume on this account to keep the daily limit.");
                announced = true;
                last = delay;
            }
            if (!poll()) break;
            std::this_thread::sleep_for(poll_interval(delay.count()));
        }
        if (args.dashboard_job) args.dashboard_job->pacing({});
        return true;
    }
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
