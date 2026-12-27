#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <limits>
#include <locale>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace group_grow
{
inline std::string local_display_time(std::time_t when, char const* format = "%Y-%m-%d %H:%M:%S")
{
    std::tm local{};
#ifdef _WIN32
    if (localtime_s(&local, &when)) return {};
#else
    if (!localtime_r(&when, &local)) return {};
#endif
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::put_time(&local, format);
    return out.str();
}

// Counts refer to new durable members in the remaining job. For an open
// fill, the layout count is conditional on compressed sizes and admission.
struct FillMemberTarget
{
    uint64_t expected = 0, minimum = 0;
    std::optional<uint64_t> maximum = 0;
    std::optional<std::pair<uint64_t, uint64_t>> at_observed_sizes;
    bool open = false, waiting = false;

    FillMemberTarget after(uint64_t published) const
    {
        auto next = *this;
        auto subtract = [published](uint64_t count) { return count - std::min(published, count); };
        next.expected = subtract(expected);
        next.minimum = subtract(minimum);
        if (maximum) next.maximum = subtract(*maximum);
        if (at_observed_sizes) next.at_observed_sizes = std::pair{subtract(at_observed_sizes->first), subtract(at_observed_sizes->second)};
        return next;
    }
};

struct FillRate
{
    double fast = 0, slow = 0; // Observed seconds per newly durable member.
    unsigned samples = 0;
    uint64_t oldest_utc = 0;
    bool scaled = false;
    uint64_t active_destinations = 0, delivery_routes = 0;
    char const* limiting_resource = "unmeasured";
};

// Parallel stages overlap. A faster resource changes only its own service
// requirement. The slowest remaining requirement still bounds completion.
struct FillService
{
    static constexpr std::array<std::string_view, 5> names{
        "generation and delivery", "assembly CPU", "disk service", "shared links", "committed work"};
    std::array<double, names.size()> seconds{};
    bool partial = false;
    double worker_wire_saved = 0, upgraded_link = 0;
    // Keep validated deliveries in one stable roster window. Holding the
    // other rates fixed makes this an estimate of additional service, never
    // a promise about the effects of contention or a reason to reject work.
    std::optional<double> delay_without(uint64_t delivered, uint64_t total, uint64_t members) const
    {
        if (partial || !members || !seconds[0] || !delivered || delivered >= total || total < 4) return {};
        auto const slower = seconds[0] * (double(total) / (total - delivered));
        return members * std::max(0., slower - floor());
    }
    double floor(size_t faster = names.size(), double capacity = 2) const
    {
        double bound = 0;
        for (size_t i = 0; i < seconds.size(); ++i)
            bound = std::max(bound, seconds[i] / (i == faster ? capacity : 1));
        return bound;
    }
    // Preserve observed startup, drain and unpriced work. Only credit the
    // change in the bottleneck. Inconsistent samples cannot support an ETA.
    std::optional<std::pair<double, double>> duration(size_t faster, FillRate const& rate, uint64_t members) const
    {
        auto const required = floor();
        if (!members || !required || !rate.samples || rate.fast < required || rate.slow < rate.fast) return {};
        auto const saving = required - floor(faster);
        return std::pair{(rate.fast - saving) * members, (rate.slow - saving) * members};
    }
};

// Model each run before taking ranges. Averaging unrelated stage timings
// can hide a bottleneck that moved from generation to disk between fills.
struct FillComparison
{
    struct Range
    {
        double low = 0, high = 0;
        void add(double value, bool first)
        {
            low = first ? value : std::min(low, value);
            high = std::max(high, value);
        }
        void print(std::ostream& out, double scale = 1) const
        {
            out << low * scale;
            if (high > low) out << " to " << high * scale;
        }
        void elapsed(std::ostream& out, uint64_t members) const
        {
            auto const seconds = high * members;
            auto const unit = seconds >= 86400 ? 86400 : seconds >= 3600 ? 3600 : seconds >= 60 ? 60 : 1;
            print(out, double(members) / unit);
            out << (unit == 86400 ? " d" : unit == 3600 ? " h" : unit == 60 ? " min" : " s");
        }
    };
    struct Scenario
    {
        Range service, minimum, duration, saving, percent;
    };
    Range baseline;
    std::array<Scenario, FillService::names.size() - 1> doubled{};
    // Count only fills whose entire production can be attributed to one
    // unchanged set of routes. Each endpoint comes from the same fill as
    // its bound and elapsed time.
    struct WorkerChange
    {
        unsigned samples = 0;
        Range difference, duration;
        void record(double elapsed, double low, double high, bool adding)
        {
            difference.add(low, !samples);
            difference.add(high, false);
            duration.add(adding ? elapsed - high : elapsed + low, !samples);
            duration.add(adding ? elapsed - low : elapsed + high, false);
            ++samples;
        }
        std::string estimate(uint64_t members, bool adding) const
        {
            std::ostringstream out;
            out << std::fixed << std::setprecision(2);
            if (difference.high == 0) out << "Another stage still sets the minimum";
            else
            {
                out << (adding ? "Estimated time saved " : "Estimated extra time ");
                difference.elapsed(out, members);
            }
            out << ". Estimated total ";
            duration.elapsed(out, members);
            out << " based on " << samples << (samples == 1 ? " matching fill." : " matching fills.");
            return out.str();
        }
    };
    WorkerChange added, removed, faster_link;
    unsigned sole = 0;
    unsigned samples = 0;
    bool partial = false, consistent = true;
    // Observations under other grants are comparisons, not interchangeable
    // timing inputs to the scheduler. Keep the complete grant together.
    struct Profile
    {
        uint64_t ram, threads, destinations, routes, latest;
        Range seconds;
        unsigned count = 0;
        std::string description() const
        {
            std::ostringstream out;
            out << ram / (1 << 20) << " MiB RAM, " << threads << " CPU thread" << (threads == 1 ? "" : "s")
                << ", " << destinations << " active destination" << (destinations == 1 ? "" : "s");
            if (routes) out << ", " << routes << " delivery route" << (routes == 1 ? "" : "s");
            return out.str();
        }
        std::string result(uint64_t members) const
        {
            std::ostringstream out;
            out << std::fixed << std::setprecision(3);
            seconds.print(out);
            out << " s/member over " << count << (count == 1 ? " fill" : " fills");
            if (members) { out << " ("; seconds.elapsed(out, members); out << " total)"; }
            return out.str();
        }
    };
    std::vector<Profile> profiles;
    // Older grants and mixed worker sets still describe what happened.
    // Pair two configurations only within a matching execution environment.
    // A scratch trial carries the actual layout ID so two different drives
    // of the same type cannot count as repeated trials of the same setup.
    enum class Scratch : uint64_t { none, hdd, ssd, nvme };
    static std::string_view medium(Scratch scratch)
    {
        switch (scratch) {
        case Scratch::hdd: return "HDD";
        case Scratch::ssd: return "SSD";
        case Scratch::nvme: return "NVMe";
        default: return {};
        }
    }
    struct Trial
    {
        Profile grant;
        std::array<uint64_t, 2> context;
        Scratch scratch;
        std::string layout;
    };
    std::vector<Trial> trials;
    struct MeasuredChange
    {
        uint64_t before, after;
        Scratch scratch;
        bool threads;
        Range duration, difference;
        std::string result(uint64_t members) const
        {
            std::ostringstream out;
            out << std::fixed << std::setprecision(3);
            duration.elapsed(out, members);
            out << " to finish. ";
            if (difference.low > 0) { difference.elapsed(out, members); out << " faster"; }
            else if (difference.high < 0)
            { Range{-difference.high, -difference.low}.elapsed(out, members); out << " slower"; }
            else out << "Overlapping times. No clear benefit";
            return out.str();
        }
    };
    std::vector<MeasuredChange> ram_changes, thread_changes, scratch_changes;
    void record(uint64_t at, uint64_t elapsed, uint64_t ram, uint64_t threads, uint64_t destinations, uint64_t routes,
        std::array<uint64_t, 2> context = {}, Scratch scratch = Scratch::none, std::string const& layout = {})
    {
        if (!at || !elapsed || !ram || !threads || !destinations) return;
        if (scratch != Scratch::none && (medium(scratch).empty() || layout.empty())) return;
        auto same = [&](Profile const& p)
        { return ram == p.ram && threads == p.threads && destinations == p.destinations && routes == p.routes; };
        auto add = [&](Profile& p) {
            p.latest = std::max(at, p.latest);
            p.seconds.add(double(elapsed) / 1e9, !p.count);
            ++p.count;
        };
        if (scratch == Scratch::none)
        {
            auto it = std::find_if(profiles.begin(), profiles.end(), same);
            if (it == profiles.end())
            {
                profiles.push_back({ram, threads, destinations, routes, at, {}});
                it = profiles.end() - 1;
            }
            add(*it);
        }
        if (!context[0] || !context[1]) return;
        auto trial = std::find_if(trials.begin(), trials.end(), [&](Trial const& t)
        { return t.context == context && scratch == t.scratch && layout == t.layout && same(t.grant); });
        if (trial == trials.end())
        {
            trials.push_back({{ram, threads, destinations, routes, at, {}}, context, scratch, layout});
            trial = trials.end() - 1;
        }
        add(trial->grant);
    }
    void compare_hardware(uint64_t selected, uint64_t threads)
    {
        ram_changes.clear();
        thread_changes.clear();
        scratch_changes.clear();
        for (auto const& trial : trials)
        {
            if (trial.scratch != Scratch::none) continue;
            auto const& current = trial.grant;
            if (current.count < 2 || current.ram != selected || current.threads != threads) continue;
            for (auto const& candidate : trials)
            {
                auto const& other = candidate.grant;
                if (trial.context != candidate.context || other.count < 2 ||
                    other.destinations != current.destinations || other.routes != current.routes) continue;
                bool const extra_drive = candidate.scratch != Scratch::none;
                bool const cpu = other.threads != threads;
                // Change one resource at a time.
                if (unsigned(cpu) + unsigned(extra_drive) + unsigned(other.ram != selected) != 1) continue;
                auto const after = cpu ? other.threads : other.ram;
                auto& changes = cpu ? thread_changes : extra_drive ? scratch_changes : ram_changes;
                auto it = std::find_if(changes.begin(), changes.end(), [&](auto const& r)
                { return r.after == after && r.scratch == candidate.scratch; });
                // Subtract within each matched pair before combining ranges.
                // A fast worker in one pair cannot accelerate another pair.
                Range const difference{current.seconds.low - other.seconds.high, current.seconds.high - other.seconds.low};
                if (it == changes.end())
                    changes.push_back({cpu ? threads : selected, after, candidate.scratch, cpu, other.seconds, difference});
                else
                {
                    it->duration.add(other.seconds.low, false); it->duration.add(other.seconds.high, false);
                    it->difference.add(difference.low, false); it->difference.add(difference.high, false);
                }
            }
        }
    }

    void observe(FillService const& model, double elapsed, uint64_t members = 0, uint64_t least = 0, uint64_t most = 0)
    {
        auto const bound = model.floor();
        if (!bound) return;
        baseline.add(bound, !samples);
        partial |= model.partial;
        for (size_t i = 0; i < doubled.size(); ++i)
        {
            auto& change = doubled[i];
            change.service.add(model.seconds[i], !samples);
            change.minimum.add(model.floor(i), !samples);
            if (auto duration = model.duration(i, {elapsed, elapsed, 1}, 1))
            {
                change.duration.add(duration->first, !samples);
                auto const saved = bound - model.floor(i);
                change.saving.add(saved, !samples);
                change.percent.add(100 * saved / elapsed, !samples);
            }
            else consistent = false;
        }
        ++samples;
        if (model.partial || elapsed < bound || !model.seconds[0] || members < 4 ||
            !least || least > most || most > members || (most == members ? least != most : least > members - most)) return;
        if (model.worker_wire_saved > 0 && model.upgraded_link > 0 && model.upgraded_link <= model.seconds[3])
        {
            // Delivery time includes both production and transport. Price
            // both complete overlap and fully serial transfer. Recompute
            // the bottleneck once per endpoint to avoid double counting.
            auto upgraded = model;
            upgraded.seconds[3] = model.upgraded_link;
            auto const low = bound - upgraded.floor();
            upgraded.seconds[0] = std::max(0., model.seconds[0] - model.worker_wire_saved);
            faster_link.record(elapsed, low, bound - upgraded.floor(), true);
        }
        auto saving = [&](uint64_t count) { return bound - model.floor(0, 1 + double(count) / members); };
        added.record(elapsed, saving(least), saving(most), true);
        if (most == members) ++sole;
        else
        {
            auto const low = model.delay_without(least, members, 1), high = model.delay_without(most, members, 1);
            if (low && high) removed.record(elapsed, *low, *high, false);
        }
    }

    std::string summary() const
    {
        if (!samples)
            return profiles.empty() ? "No matching measurements. Complete a fill on this setup to compare hardware." :
                "Only whole-job timings are available. Stage estimates need matching measurements on this setup.";
        std::ostringstream out;
        out << std::fixed << std::setprecision(3) << "Modeled minimum ";
        baseline.print(out);
        out << " s/member across " << samples << (samples == 1 ? " matching fill." : " matching fills.");
        if (partial) out << " Only measured stages are included.";
        if (!consistent) out << " Stage timings exceed observed time in some fills. Savings are unavailable.";
        return out.str();
    }
    std::string scenario(size_t i, uint64_t members) const
    {
        auto const& change = doubled[i];
        std::ostringstream out;
        out << std::fixed << std::setprecision(3);
        change.minimum.print(out);
        out << " s/member minimum";
        if (members && consistent && !partial)
        {
            if (change.saving.high == 0) out << ". Another stage still sets the minimum";
            else
            {
                out << ". Estimated time saved ";
                change.saving.elapsed(out, members);
                out << " (" << std::setprecision(1);
                change.percent.print(out);
                out << "%), leaving " << std::setprecision(3);
                change.duration.elapsed(out, members);
                out << " to finish";
            }
        }
        out << '.';
        return out.str();
    }
    template<typename Show>
    void workers(uint64_t members, Show show) const
    {
        if (!members || !added.samples) return;
        show("Add one comparable worker", added.estimate(members, true) +
            " Assumes a rate in the range of observed deliveries and unchanged shared bandwidth.");
        if (removed.samples) show("Lose one worker", removed.estimate(members, false) +
            " The remaining workers keep their measured rates.");
        if (sole) show("Only one source of work", std::to_string(sole) +
            (sole == 1 ? " fill had" : " fills had") + " a single producer. Losing it leaves no measured rate.");
        if (faster_link.samples) show("Upgrade worker links to 10 GbE", faster_link.estimate(members, true) +
            " Only slower receive links change. The range allows for overlap between plotting and transfer.");
    }
    template<class Show>
    void measured_options(uint64_t members, Show show) const
    {
        for (auto const& change : ram_changes)
            show("RAM limit " + std::to_string(change.before >> 20) + " to " + std::to_string(change.after >> 20) + " MiB",
                change.result(members) + ". Based on repeated fills with matching hardware and workers. Load may differ.");
        for (auto const& change : thread_changes)
            show("CPU threads " + std::to_string(change.before) + " to " + std::to_string(change.after),
                change.result(members) + ". Based on repeated fills with the same RAM, drives and producers. Load may differ.");
        for (auto const& change : scratch_changes)
            show("Add separate " + std::string(medium(change.scratch)) + " scratch",
                change.result(members) + ". Based on repeated fills that wrote to the extra drive. Load may differ.");
    }
    std::string comparison(uint64_t members) const
    {
        std::ostringstream out;
        out << summary();
        workers(members, [&](auto label, auto const& detail) { out << "\n  " << label << "   " << detail; });
        for (size_t i = 0; i < doubled.size(); ++i)
            if (doubled[i].service.low)
                out << "\n  Double " << FillService::names[i] << " capacity   " << scenario(i, members);
        if (samples) out << "\n  Each comparison holds other costs steady.";
        measured_options(members, [&](auto label, auto const& detail) { out << "\n  " << label << "   " << detail; });
        if (!profiles.empty()) out << "\nObserved on this layout in the last 30 days (load may differ)";
        for (auto const& profile : profiles)
            out << "\n  " << profile.description() << "   " << profile.result(members);
        return out.str();
    }
    static void changes_json(std::ostream& out, uint64_t members, std::vector<MeasuredChange> const& changes)
    {
        out << '[';
        for (auto const& change : changes)
        {
            if (&change != changes.data()) out << ',';
            if (change.threads)
                out << "{\"from_cpu_threads\":" << change.before << ",\"to_cpu_threads\":" << change.after;
            else if (change.scratch == Scratch::none)
                out << "{\"from_host_ram_bytes\":" << change.before << ",\"to_host_ram_bytes\":" << change.after;
            else out << "{\"scratch_medium\":\"" << medium(change.scratch) << '"';
            out << ",\"estimated_seconds_low\":" << change.duration.low * members
                << ",\"estimated_seconds_high\":" << change.duration.high * members
                << ",\"seconds_saved_low\":" << change.difference.low * members
                << ",\"seconds_saved_high\":" << change.difference.high * members << '}';
        }
        out << ']';
    }
    void profiles_json(std::ostream& out) const
    {
        out << '[';
        for (auto const& profile : profiles)
        {
            if (&profile != profiles.data()) out << ',';
            out << "{\"host_ram_bytes\":" << profile.ram << ",\"cpu_threads\":" << profile.threads
                << ",\"active_destinations\":" << profile.destinations << ",\"delivery_routes\":" << profile.routes
                << ",\"latest_utc_seconds\":" << profile.latest << ",\"samples\":" << profile.count
                << ",\"seconds_per_member_low\":" << profile.seconds.low << ",\"seconds_per_member_high\":" << profile.seconds.high << '}';
        }
        out << ']';
    }
    void json(std::ostream& out, uint64_t members) const
    {
        if (!samples) { out << "null"; return; }
        auto minimum = [&](Range const& range)
        {
            out << "\"minimum_seconds_per_member\":" << range.low
                << ",\"minimum_seconds_per_member_high\":" << range.high;
        };
        out << '{'; minimum(baseline);
        out << ",\"partial\":" << (partial ? "true" : "false") << ",\"samples\":" << samples
            << ",\"double_capacity\":[";
        bool first = true;
        for (size_t i = 0; i < doubled.size(); ++i)
        {
            auto const& change = doubled[i];
            if (!change.service.low) continue;
            if (!first) out << ',';
            first = false;
            out << "{\"resource\":\"" << FillService::names[i] << "\",";
            minimum(change.minimum);
            if (members && consistent && !partial)
                out << ",\"estimated_seconds_low\":" << change.duration.low * members
                    << ",\"estimated_seconds_high\":" << change.duration.high * members
                    << ",\"seconds_saved_low\":" << change.saving.low * members
                    << ",\"seconds_saved_high\":" << change.saving.high * members
                    << ",\"percent_saved_low\":" << change.percent.low
                    << ",\"percent_saved_high\":" << change.percent.high;
            out << '}';
        }
        out << ']';
        if (members && added.samples)
        {
            auto worker = [&](char const* name, WorkerChange const& change, char const* difference)
            {
                out << ",\"" << name << "\":{\"samples\":" << change.samples
                    << ",\"estimated_seconds_low\":" << change.duration.low * members
                    << ",\"estimated_seconds_high\":" << change.duration.high * members
                    << ",\"" << difference << "_low\":" << change.difference.low * members
                    << ",\"" << difference << "_high\":" << change.difference.high * members << '}';
            };
            worker("with_another_worker", added, "seconds_saved");
            if (removed.samples) worker("without_one_worker", removed, "extra_seconds");
            if (faster_link.samples) worker("worker_links_10gbe", faster_link, "seconds_saved");
            out << ",\"single_producer_samples\":" << sole;
        }
        out << '}';
    }
};

struct FillCompletionForecast
{
    static std::string advice(std::string_view limit)
    {
        if (limit == "local generation")
            return "Check the plotting device and thread allowance in Resources. Another worker may help.";
        if (limit == "generation and delivery")
            return "Compare compute and transfer times in Workers. If generation takes longer, another worker may help.";
        if (limit == "owner codec CPU")
            return "Assembly is waiting on this machine's CPU. Check CPU load and the thread allowance in Resources.";
        if (limit == "physical disk")
            return "Check the active drives in Resources. A destination on another physical disk may help.";
        if (limit == "shared storage bandwidth")
            return "Check for drives and workers sharing one controller or network link.";
        if (limit == "worker network bandwidth")
            return "Check receive traffic in Resources. Workers using the same adapter share its bandwidth.";
        if (limit == "committed work")
            return "Current groups are still finishing. New work can start when their resources become available.";
        return {};
    }
    std::string finish_time() const
    {
        if (paced || !seconds || !std::isfinite(*seconds) || *seconds <= 0 || *seconds > 1e9 || members.waiting) return {};
        using Clock = std::chrono::system_clock;
        auto const when = Clock::to_time_t(Clock::now() + std::chrono::seconds(int64_t(std::ceil(*seconds))));
        return local_display_time(when, "%Y-%m-%d %H:%M");
    }
    static constexpr std::array<std::string_view, 5> policies{"auto", "incremental", "external", "merged", "staged"};
    static constexpr std::array<std::string_view, 2> output_names{"packed members", "encoded groups"};
    FillMemberTarget members;
    FillComparison service;
    std::array<FillRate, policies.size()> history{};
    std::array<FillRate, output_names.size()> worker_outputs{};
    FillRate local_history;
    size_t policy = 0;
    std::optional<size_t> faster_policy;
    std::optional<size_t> requested_worker_output;
    char const* source = "unmeasured";
    char const* limiting_resource = "unmeasured";
    std::string unmeasured_costs = "generation and delivery, owner encoding, destination writes and sync";
    std::optional<double> seconds, low, high, lower_bound;
    bool conditional_pool = false, paced = false;
    bool schedule_observed = false, shared_storage_unmeasured = false;
    uint64_t scheduled_members = 0;
    size_t unmeasured_lanes = 0;

    static size_t policy_index(std::string_view name)
    {
        return size_t(std::find(policies.begin(), policies.end(), name) - policies.begin());
    }
    // The longer-lived hardware profile supports a display estimate only.
    // Never use it as a current scheduler observation or extrapolate it to
    // a different group layout, worker pool or member count.
    void observe_hardware(uint64_t at, uint64_t elapsed)
    {
        auto& rate = local_history;
        auto const time = double(elapsed) / 1e9;
        rate.fast = rate.samples ? std::min(rate.fast, time) : time;
        rate.slow = std::max(rate.slow, time);
        rate.oldest_utc = rate.samples ? std::min(rate.oldest_utc, at) : at;
        ++rate.samples;
    }
    // With one sample we have a point observation but no observed variation.
    // Even with several samples this range is conditional on the layout count.
    void project(FillRate const& rate, char const* evidence)
    {
        if (!rate.samples || members.waiting || !members.expected) return;
        source = evidence;
        seconds = members.expected * (rate.fast + rate.slow) / 2;
        low.reset(); high.reset();
        if (rate.samples > 1 || members.at_observed_sizes)
        {
            auto counts = members.at_observed_sizes.value_or(std::pair{members.expected, members.expected});
            low = std::min(counts.first, members.expected) * rate.fast;
            high = std::max(counts.second, members.expected) * rate.slow;
        }
    }
    void use_history()
    {
        if (members.waiting) return;
        if (!members.expected && !members.maximum.value_or(1))
        {
            source = "complete"; unmeasured_costs.clear(); conditional_pool = false;
            seconds = low = high = 0; return;
        }
        if (policy >= history.size()) return;
        if (history[policy].samples)
        {
            limiting_resource = history[policy].limiting_resource;
            if (service.samples)
                unmeasured_costs = service.partial ? "shared links and overlap between stages" : "";
            project(history[policy], history[policy].scaled ? "previous-fills-scaled-by-member-count" : "previous-fills");
        }
        else if (policy == 0 && history[1].samples && history[2].samples)
        {
            auto const& ram = history[1]; auto const& scratch = history[2];
            project({std::min(ram.fast, scratch.fast), std::max(ram.slow, scratch.slow), 2},
                "observed-ram-and-scratch-policies");
        }
        else if (policy == policy_index("incremental") && conditional_pool)
        {
            if (requested_worker_output)
                project(worker_outputs[*requested_worker_output], "observed-worker-output");
            else if (worker_outputs[0].samples && worker_outputs[1].samples)
                project({std::min(worker_outputs[0].fast, worker_outputs[1].fast),
                         std::max(worker_outputs[0].slow, worker_outputs[1].slow), 2}, "observed-worker-output-range");
        }
        else if (!conditional_pool && local_history.samples >= 2)
            project(local_history, "local-hardware-history");
    }
    static void number(std::ostream& out, std::optional<double> value)
    {
        if (value && std::isfinite(*value)) out << *value;
        else out << "null";
    }
    bool complete() const { return std::string_view(source) == "complete"; }
    std::string evidence_description() const
    {
        std::string_view const evidence(source);
        if (complete()) return "The target or available space limits this fill.";
        if (evidence == "live-schedule") return "Based on the current generation and storage schedule.";
        if (evidence == "live-publications") return "Based on members published during this fill.";
        if (evidence == "awaiting-publication") return "The point estimate has elapsed and the fill is still running.";
        if (evidence == "previous-fills") return "Based on comparable completed fills.";
        if (evidence == "local-hardware-history")
            return "Based on " + std::to_string(local_history.samples) +
                " matching local fills in the last 30 days. Current load may differ.";
        if (evidence == "previous-fills-scaled-by-member-count")
            return "Based on comparable fills, adjusted for the remaining member count.";
        if (evidence == "observed-ram-and-scratch-policies") return "Based on previous RAM and scratch fills.";
        if (evidence == "observed-worker-output") return "Based on fills that completed with this worker output.";
        if (evidence == "observed-worker-output-range") return "Spans comparable fills using packed members and encoded groups.";
        return members.waiting ? "Timing depends on the destination or policy becoming available." :
            "Timing requires a comparable fill or observations from plotting.";
    }
    static std::string observation(std::string_view name, FillRate const& rate)
    {
        std::ostringstream out;
        out << name << ", " << std::fixed << std::setprecision(2) << rate.fast;
        if (rate.samples > 1 && rate.slow > rate.fast) out << " to " << rate.slow;
        out << " s/durable member across " << rate.samples << " comparable fill" << (rate.samples == 1 ? "" : "s");
        if (rate.scaled) out << ", adjusted for member count";
        if (rate.active_destinations) out << ", peak active destinations " << rate.active_destinations;
        if (rate.delivery_routes) out << ", validated delivery routes " << rate.delivery_routes;
        return out.str();
    }
    std::string policy_observation(size_t index) const
    { return observation(std::string(policies[index]) + " construction", history[index]); }
    std::string output_observation(size_t index) const
    { return observation(std::string(output_names[index]) + " with incremental construction", worker_outputs[index]); }
    std::string description() const
    {
        if (members.waiting && !members.expected)
            return "Completion unconfirmed. Waiting for a destination or policy change";
        if (complete()) return "No additional members are needed under the current limits";
        std::ostringstream out;
        out << members.expected << " remaining member" << (members.expected == 1 ? "" : "s")
            << (members.open ? " at forecast sizes" : "");
        if (members.open)
        {
            out << " (" << members.minimum << " committed";
            if (members.maximum) out << ", up to " << *members.maximum << " within the limits";
            else out << ", final count depends on available space";
            if (members.at_observed_sizes) out << ", " << members.at_observed_sizes->first << " to " << members.at_observed_sizes->second << " at observed file sizes";
            out << ')';
        }
        if (members.waiting) return out.str() + ", waiting for a destination or policy change";
        if (!seconds)
        {
            if (std::string_view(source) == "awaiting-publication")
            {
                out << ", waiting for the next durable publication";
                if (high) out << " (observed range extends another " << std::fixed << std::setprecision(1) << *high << " s)";
                return out.str();
            }
            out << ", time through generation, transfer and durable writing is unmeasured";
            if (lower_bound) out << " (modeled lower bound " << std::fixed << std::setprecision(1) << *lower_bound << " s)";
            return out.str();
        }
        out << std::fixed << std::setprecision(2) << ", ";
        FillComparison::Range duration{*seconds, *seconds};
        if (low && high && *high > *low) duration = {*low, *high};
        duration.elapsed(out, 1);
        out << " to final publication";
        if (members.expected) out << " (" << *seconds / members.expected << " s/member)";
        if (paced) out << ". The selected pace can delay publication";
        return out.str();
    }
    void json(std::ostream& out) const
    {
        out << "{\"remaining_members\":" << members.expected << ",\"committed_remaining_members\":" << members.minimum
            << ",\"remaining_member_limit\":";
        if (members.maximum) out << *members.maximum; else out << "null";
        out << ",\"remaining_members_at_observed_sizes\":";
        if (members.at_observed_sizes) out << '[' << members.at_observed_sizes->first << ',' << members.at_observed_sizes->second << ']';
        else out << "null";
        out << ",\"open_capacity\":" << (members.open ? "true" : "false")
            << ",\"waiting\":" << (members.waiting ? "true" : "false")
            << ",\"paced\":" << (paced ? "true" : "false")
            << ",\"source\":\"" << source << "\",\"limiting_resource\":\"" << limiting_resource
            << "\",\"unmeasured_costs\":\"" << unmeasured_costs
            << "\",\"pool_capacity_unconfirmed\":" << (conditional_pool ? "true" : "false") << ",\"seconds\":";
        number(out, seconds);
        auto const finish = finish_time();
        out << ",\"estimated_completion_local\":";
        if (finish.empty()) out << "null"; else out << std::quoted(finish);
        out << ",\"seconds_low\":"; number(out, low);
        out << ",\"seconds_high\":"; number(out, high);
        out << ",\"modeled_lower_bound_seconds\":"; number(out, lower_bound);
        out << ",\"schedule_observed\":" << (schedule_observed ? "true" : "false")
            << ",\"scheduled_remaining_members\":";
        if (schedule_observed) out << scheduled_members; else out << "null";
        out << ",\"unmeasured_lanes\":";
        if (schedule_observed) out << unmeasured_lanes; else out << "null";
        out << ",\"shared_storage_bandwidth_unmeasured\":";
        if (schedule_observed) out << (shared_storage_unmeasured ? "true" : "false"); else out << "null";
        out << ",\"faster_observed_policy\":";
        if (faster_policy) out << '"' << policies[*faster_policy] << '"'; else out << "null";
        out << ",\"seconds_per_durable_member\":";
        number(out, members.expected && seconds ? std::optional(*seconds / members.expected) : std::nullopt);
        auto rate_json = [&](FillRate const& rate)
        {
            out << "{\"samples\":" << rate.samples;
            if (rate.samples)
            {
                out << ",\"fast_seconds_per_member\":" << rate.fast << ",\"slow_seconds_per_member\":"
                    << rate.slow << ",\"oldest_utc_seconds\":" << rate.oldest_utc << ",\"scaled_by_member_count\":" << (rate.scaled ? "true" : "false");
                if (rate.active_destinations) out << ",\"peak_active_destinations\":" << rate.active_destinations;
                if (rate.delivery_routes) out << ",\"validated_delivery_routes\":" << rate.delivery_routes;
                out << ",\"limiting_resource\":\"" << rate.limiting_resource << '"';
            }
            out << '}';
        };
        out << ",\"local_hardware_history\":"; rate_json(local_history);
        out << ",\"construction_history\":{";
        for (size_t i = 0; i < history.size(); ++i)
        {
            if (i) out << ',';
            out << '"' << policies[i] << "\":"; rate_json(history[i]);
        }
        out << "},\"incremental_worker_output_history\":{\"packed\":"; rate_json(worker_outputs[0]);
        out << ",\"encoded\":"; rate_json(worker_outputs[1]);
        out << "}}";
    }
};
}
