#pragma once
#include "host/GroupFillForecast.hpp"
#include "host/ComputePoolChoice.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace group_grow
{
struct DashboardFrame
{
    struct Row
    {
        std::string value, detail;
    };
    enum View : size_t
    {
        overview,
        resources,
        workers,
        decisions,
        farm,
        stages,
        count
    };
    enum class Sharing : uint8_t
    {
        unknown,
        local,
        enrolled
    };
    enum class Role : uint8_t { general, fill, worker };
    struct Panel
    {
        std::string heading;
        std::array<Row, 4> rows;
    };
    struct Ledger
    {
        std::string path, state;
        bool inspected = false;
        std::optional<uint64_t> files, members, missing_files, missing_members, planned_files, planned_members;
    };
    Sharing sharing = Sharing::unknown;
    Role role = Role::general;
    std::string title, summary, state, latest_output;
    std::array<Row, 3> metrics;
    std::array<Panel, 2> panels;
    std::optional<std::pair<uint64_t, uint64_t>> progress;
    std::optional<std::pair<uint64_t, uint64_t>> member_limit_progress;
    std::optional<uint64_t> elapsed_seconds;
    // Stage readings precede this row. Activity from here is newest first.
    std::optional<uint64_t> activity_start;
    std::vector<Ledger> ledger;
    size_t omitted_destinations = 0;
    void add_destination(Ledger destination)
    {
        if (ledger.size() < 256) ledger.push_back(std::move(destination));
        else ++omitted_destinations;
    }
    std::array<std::vector<Row>, count> rows;
    std::array<size_t, count> omitted{};
    void add(View tab, std::string value, std::string detail = {})
    {
        if (rows[tab].size() < 256) rows[tab].push_back({std::move(value), std::move(detail)});
        else ++omitted[tab];
    }
};

inline std::string dashboard_number(double value, unsigned precision = 2)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::fixed << std::setprecision(int(precision)) << value;
    return out.str();
}

inline std::string dashboard_group_prefix(std::optional<uint64_t> ordinal)
{
    return ordinal ? "Group " + std::to_string(*ordinal + 1) + "   " : "";
}

inline std::string dashboard_clock(uint64_t seconds)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setfill('0');
    if (seconds >= 3600) out << seconds / 3600 << ':' << std::setw(2);
    out << seconds / 60 % 60 << ':' << std::setw(2) << seconds % 60;
    return out.str();
}

inline std::string dashboard_bytes(uint64_t bytes)
{
    constexpr std::array units{"B", "KiB", "MiB", "GiB", "TiB", "PiB", "EiB"};
    uint64_t scale = 1;
    size_t unit = 0;
    while (bytes / scale >= 1024 && unit + 1 < units.size()) { scale *= 1024; ++unit; }
    auto value = bytes % scale ? dashboard_number(double(bytes) / double(scale), bytes / scale < 10 ? 2 : 1) :
        std::to_string(bytes / scale);
    return value + " " + units[unit];
}

class DashboardJob
{
  public:
    struct Farm
    {
        std::vector<DashboardFrame::Ledger> destinations;
        size_t omitted = 0;
        std::optional<uint64_t> member_limit;
        uint64_t observed_files = 0, observed_members = 0;
        // An unfinished group can already have a verified, publicly readable prefix.
        std::map<size_t, std::pair<uint64_t, uint64_t>> visible_prefixes;
    };
  private:
    using Clock = std::chrono::steady_clock;
    struct Delivery
    {
        std::string worker, instance, local_device;
        uint64_t members = 0, bytes = 0;
        double last_seconds = 0;
        uint64_t last_units = 0, last_bytes = 0, worker_ns = 0, send_ns = 0, receiver_ns = 0;
        uint32_t ingress = 0;
        uint64_t failures = 0;
        std::string last_failure;
    };
    mutable std::mutex mutex_;
    Clock::time_point const started_;
    Clock::time_point first_publication_{}, last_publication_{};
    std::deque<std::pair<Clock::time_point, uint64_t>> publications_;
    std::string latest_output_, latest_delivery_;
    struct Event { Clock::time_point at; std::string action, detail; };
    std::deque<Event> events_;
    void event(std::string action, std::string detail)
    {
        if (events_.size() == 12) events_.pop_front();
        events_.push_back({Clock::now(), std::move(action), std::move(detail)});
    }
    std::deque<Delivery> deliveries_;
    std::deque<DashboardFrame::Row> decisions_;
    std::vector<DashboardFrame::Row> roster_;
    std::vector<DashboardFrame::Row> admission_rows_;
    DashboardFrame::Row pool_wait_;
    std::map<std::string, DashboardFrame::Row> local_gpu_status_;
    std::optional<unsigned> registered_;
    std::string roster_state_;
    struct Grant
    {
        std::string description;
        Clock::time_point since;
        double expected;
        std::optional<uint64_t> ordinal;
    };
    std::map<std::string, Grant> grants_;
    struct AdmissionWait
    {
        Clock::time_point since;
        std::string resource, holder;
    };
    std::map<std::string, AdmissionWait> waiting_;
    uint64_t decision_count_ = 0;
    uint64_t fresh_ = 0, inherited_ = 0, files_ = 0, first_fresh_ = 0;
    // Contiguous ordinals need a single range. A missing sealed group can
    // publish after both its neighbours. Only a range's last file may grow.
    struct PublishedRange { uint64_t last, members_in_last; };
    std::map<size_t, std::map<uint64_t, PublishedRange>> lane_publications_;
    Farm farm_;
    bool fill_exact_ = false;
    std::optional<FillCompletionForecast> fill_forecast_;
    uint64_t forecast_start_members_ = 0;
    Clock::time_point forecast_start_{}, schedule_at_{};
    uint64_t scheduled_members_ = 0, scheduled_at_members_ = 0;
    double scheduled_seconds_ = 0, schedule_bound_ = 0;
    char const* schedule_resource_ = "unmeasured";
    std::string schedule_missing_;
    size_t schedule_unmeasured_ = 0;
    bool storage_unmeasured_ = false;
    bool fill_pool_changed_ = false;

    FillCompletionForecast remaining_fill(Clock::time_point now) const
    {
        auto result = *fill_forecast_;
        result.seconds.reset(); result.low.reset(); result.high.reset(); result.lower_bound.reset();
        result.source = "unmeasured";
        result.members = result.members.after(fresh_ - forecast_start_members_);
        if (!fill_pool_changed_ || !result.members.expected) result.use_history();
        if (result.members.waiting || !result.members.expected) return result;
        if (fresh_ > forecast_start_members_)
        {
            auto const count = fresh_ - forecast_start_members_;
            auto const whole = std::chrono::duration<double>(last_publication_ - forecast_start_).count() / count;
            FillRate rate{whole, whole, 1};
            // Average complete windows. Individual intervals can approach zero
            // when independent HDDs publish at the same instant.
            auto first = std::find_if(publications_.begin(), publications_.end(),
                [&](auto const& point) { return point.second > forecast_start_members_; });
            if (first != publications_.end() && publications_.end() - first >= 3)
            {
                auto middle = first + (publications_.end() - first) / 2;
                if (middle->second < fresh_)
                {
                    auto const recent = std::chrono::duration<double>(last_publication_ - middle->first).count() /
                        (fresh_ - middle->second);
                    rate = {std::min(whole, recent), std::max(whole, recent), 2};
                }
            }
            result.low.reset(); result.high.reset();
            result.project(rate, "live-publications");
        }
        if (result.seconds)
        {
            auto const since = fresh_ > forecast_start_members_ ? last_publication_ : forecast_start_;
            auto const age = std::chrono::duration<double>(now - since).count();
            if (result.high) result.high = std::max(0., *result.high - age);
            if (result.low) result.low = std::max(0., *result.low - age);
            if (age < *result.seconds) *result.seconds -= age;
            else
            {
                result.source = "awaiting-publication"; result.seconds.reset(); result.low.reset();
                if (result.high == 0) result.high.reset();
            }
        }
        bool const covers_all = scheduled_members_ == result.members.expected;
        if (scheduled_at_members_ == fresh_ && schedule_at_ != Clock::time_point{} &&
            (covers_all || (result.members.open && scheduled_members_ && scheduled_members_ < result.members.expected)))
        {
            auto const age = std::chrono::duration<double>(now - schedule_at_).count();
            result.schedule_observed = true; result.unmeasured_lanes = schedule_unmeasured_;
            result.scheduled_members = scheduled_members_;
            result.shared_storage_unmeasured = storage_unmeasured_;
            result.unmeasured_costs = schedule_missing_;
            result.conditional_pool = false;
            if (schedule_bound_ > age) result.lower_bound = schedule_bound_ - age;
            if (covers_all) result.limiting_resource = schedule_resource_;
            else
            {
                if (!result.unmeasured_costs.empty()) result.unmeasured_costs += ", ";
                result.unmeasured_costs += "later groups outside the current schedule";
            }
            if (covers_all && scheduled_seconds_ > age)
            {
                result.seconds = scheduled_seconds_ - age;
                result.source = "live-schedule";
                if (result.low) result.low = std::min(*result.low, *result.seconds);
                if (result.high) result.high = std::max(*result.high, *result.seconds);
            }
        }
        return result;
    }

    Delivery& worker_record(std::string const& id, std::string const& instance, std::string local_device)
    {
        auto const at = std::find_if(deliveries_.begin(), deliveries_.end(), [&](auto const& d)
            { return d.worker == id && d.instance == instance && d.local_device == local_device; });
        if (at != deliveries_.end()) return *at;
        if (deliveries_.size() == 128) deliveries_.pop_front();
        return deliveries_.emplace_back(Delivery{id, instance, std::move(local_device)});
    }

  public:
    explicit DashboardJob(Clock::time_point started = Clock::now()) : started_(started) {}
    struct Route
    {
        std::string id, instance, host, gpu, endpoint;
        unsigned slots;
        bool operator==(Route const&) const = default;
    };
    struct Progress
    {
        uint64_t fresh, inherited, files;
        double first_seconds, last_seconds, elapsed_seconds;
        uint64_t first_fresh, delivery_routes;
    };
    using LaneFile = std::pair<size_t, uint64_t>;
    void rebind_output(std::string const& previous, std::string const& current)
    {
        std::lock_guard lock(mutex_);
        if (latest_output_ == previous) latest_output_ = current;
    }
    void plan_fill(FillCompletionForecast forecast) { plan_fill(std::move(forecast), {}); }
    void plan_fill(FillCompletionForecast forecast, Farm farm)
    {
        std::lock_guard lock(mutex_);
        farm_ = std::move(farm);
        fill_exact_ = !forecast.members.open && !forecast.members.waiting;
        fill_forecast_ = std::move(forecast); forecast_start_members_ = fresh_;
        forecast_start_ = fresh_ ? Clock::now() : started_; schedule_at_ = {}; fill_pool_changed_ = false;
    }
    void schedule_fill(uint64_t remaining, double seconds, double lower_bound, char const* resource,
                       size_t unmeasured, bool storage_unmeasured, std::string missing, bool open_extent)
    {
        std::lock_guard lock(mutex_);
        if (!fill_forecast_) return;
        schedule_at_ = Clock::now(); scheduled_at_members_ = fresh_; scheduled_members_ = remaining;
        scheduled_seconds_ = seconds; schedule_bound_ = lower_bound; schedule_resource_ = resource;
        schedule_unmeasured_ = unmeasured; storage_unmeasured_ = storage_unmeasured;
        schedule_missing_ = std::move(missing);
        auto& target = fill_forecast_->members;
        auto const published = fresh_ - forecast_start_members_;
        if (target.open && !target.waiting && remaining && remaining <= UINT64_MAX - published)
        {
            auto const revised = remaining + published;
            if ((!open_extent || revised > target.expected) && revised >= target.minimum &&
                (!target.maximum || revised <= *target.maximum)) target.expected = revised;
        }
    }
    void completed_fill()
    {
        std::lock_guard lock(mutex_);
        if (!fill_forecast_) return;
        fill_forecast_->members = {}; forecast_start_members_ = fresh_; schedule_at_ = {};
    }
    std::optional<FillCompletionForecast> fill_prediction() const
    {
        std::lock_guard lock(mutex_);
        if (fill_forecast_) return remaining_fill(Clock::now());
        return {};
    }
    // A coordinator can audit the same sealed group again after an internal reload.
    // Return whether the command has learned of a new file or a longer membership.
    bool published(uint64_t members, uint64_t inherited, std::optional<LaneFile> file = {},
                   std::string path = {}, std::optional<std::string> restored_state = {})
    {
        if (!members) return false;
        std::lock_guard lock(mutex_);
        inherited = std::min(members, inherited);
        bool new_file = true;
        if (file)
        {
            auto& ranges = lane_publications_[file->first];
            auto const ordinal = file->second;
            auto next = ranges.upper_bound(ordinal);
            auto previous = next == ranges.begin() ? ranges.end() : std::prev(next);
            if (previous != ranges.end() && ordinal <= previous->second.last)
            {
                auto& range = previous->second;
                if (ordinal != range.last || members <= range.members_in_last) return false;
                new_file = false;
                auto const credited = range.members_in_last;
                range.members_in_last = members;
                members -= credited;
                inherited -= std::min(inherited, credited);
            }
            else
            {
                if (previous != ranges.end() && ordinal - previous->second.last == 1)
                    previous->second = {ordinal, members};
                else previous = ranges.emplace_hint(next, ordinal, PublishedRange{ordinal, members});
                if (next != ranges.end() && next->first - ordinal == 1)
                {
                    previous->second = next->second;
                    ranges.erase(next);
                }
            }
        }
        if (!path.empty())
        {
            latest_output_ = std::move(path);
            event(restored_state ? "Restored group" : "Published group",
                  (file ? dashboard_group_prefix(file->second) : "") + latest_output_);
            if (file && fill_forecast_)
            {
                bool new_visible_file = new_file;
                uint64_t new_visible_members = members;
                auto prefix = farm_.visible_prefixes.find(file->first);
                if (prefix != farm_.visible_prefixes.end() && prefix->second.first == file->second)
                {
                    new_visible_file = false;
                    if (new_file) new_visible_members -= std::min(new_visible_members, prefix->second.second);
                    farm_.visible_prefixes.erase(prefix);
                }
                farm_.observed_files += new_visible_file;
                farm_.observed_members += new_visible_members;
                if (file->first < farm_.destinations.size())
                {
                    auto& d = farm_.destinations[file->first];
                    if (d.files && new_visible_file) ++*d.files;
                    if (d.members) *d.members += new_visible_members;
                    if (restored_state)
                    {
                        d.state = std::move(*restored_state);
                        if (d.missing_files && *d.missing_files) --*d.missing_files;
                        if (d.missing_members) *d.missing_members -= std::min(*d.missing_members, members);
                    }
                }
            }
        }
        if (new_file) ++files_;
        inherited_ += inherited;
        if (members == inherited) return true;
        fresh_ += members - inherited;
        last_publication_ = Clock::now();
        if (first_publication_ == Clock::time_point{}) { first_publication_ = last_publication_; first_fresh_ = fresh_; }
        publications_.emplace_back(last_publication_, fresh_);
        if (publications_.size() > 32) publications_.pop_front();
        return true;
    }
    Progress progress() const
    {
        std::lock_guard lock(mutex_);
        return {fresh_, inherited_, files_,
                fresh_ ? std::chrono::duration<double>(first_publication_ - started_).count() : 0,
                fresh_ ? std::chrono::duration<double>(last_publication_ - started_).count() : 0,
                std::chrono::duration<double>(Clock::now() - started_).count(), first_fresh_,
                uint64_t(std::count_if(deliveries_.begin(), deliveries_.end(), [](auto const& d) { return d.members > 0; }))};
    }
    void inherited_snapshot(uint64_t files, uint64_t members)
    {
        std::lock_guard lock(mutex_);
        inherited_ += members;
        files_ += files;
    }
    void granted(std::string target, std::string description, double expected_seconds, std::optional<uint64_t> ordinal = {})
    {
        std::lock_guard lock(mutex_);
        waiting_.erase(target);
        event("Construction admitted", dashboard_group_prefix(ordinal) + description + "   " + target);
        if (grants_.size() < 256)
            grants_.insert_or_assign(std::move(target), Grant{std::move(description), Clock::now(), expected_seconds, ordinal});
    }
    void waiting(std::string target, std::string resource, std::string holder)
    {
        std::lock_guard lock(mutex_);
        if (auto it = waiting_.find(target); it != waiting_.end())
        {
            it->second.resource = std::move(resource);
            it->second.holder = std::move(holder);
        }
        else if (waiting_.size() < 256)
            waiting_.emplace(std::move(target), AdmissionWait{Clock::now(), std::move(resource), std::move(holder)});
    }
    void released(std::string const& target, std::string const& published_path)
    {
        std::lock_guard lock(mutex_);
        waiting_.erase(target);
        auto const it = grants_.find(target);
        if (it == grants_.end()) return;
        if (!published_path.empty())
        {
            auto const actual = std::chrono::duration<double>(Clock::now() - it->second.since).count();
            if (decisions_.size() == 32) decisions_.pop_front();
            ++decision_count_;
            std::string detail = dashboard_group_prefix(it->second.ordinal) + dashboard_number(actual) + " s from grant to publication";
            if (it->second.expected > 0) detail += "   forecast " + dashboard_number(it->second.expected) + " s";
            decisions_.push_back({"Published", detail + "   " + published_path});
        }
        grants_.erase(it);
    }
    void finish_admissions()
    {
        std::lock_guard lock(mutex_);
        grants_.clear();
        waiting_.clear();
    }
    std::optional<std::string> delivery(std::string const& id, std::string const& instance, uint64_t members,
                                        uint64_t bytes, uint64_t ns, uint64_t worker_ns, uint64_t send_ns,
                                        uint64_t receiver_ns, uint32_t ingress, std::string local_device = {})
    {
        std::lock_guard lock(mutex_);
        auto& record = worker_record(id, instance, std::move(local_device));
        bool const first = !record.members;
        record.members += members;
        record.bytes += bytes;
        record.last_seconds = double(ns) / 1e9;
        record.last_units = members;
        record.last_bytes = bytes;
        record.worker_ns = worker_ns;
        record.send_ns = send_ns;
        record.receiver_ns = receiver_ns;
        record.ingress = ingress;
        auto const route = std::find_if(previous_routes_.begin(), previous_routes_.end(),
                                        [&](auto const& r) { return r.id == id && r.instance == instance; });
        auto const source = !record.local_device.empty() ? "Local " + record.local_device :
            route == previous_routes_.end() || route->host.empty() ? id : route->host;
        latest_delivery_ = source + "   " + std::to_string(members) + (members == 1 ? " member" : " members");
        event("Accepted delivery", latest_delivery_);
        if (first) return source;
        return {};
    }
    std::string roster(uint8_t k, uint8_t strength, unsigned slots, bool sampled, bool observed, bool complete,
                       std::vector<Route> const& routes, std::optional<unsigned> registered = {},
                       std::vector<DashboardFrame::Row> admission = {}, DashboardFrame::Row wait = {})
    {
        std::lock_guard lock(mutex_);
        std::string change;
        bool changed_supply = last_k_ && (roster_complete_ != (observed && complete) ||
            k != last_k_ || strength != last_strength_);
        if (observed && complete && roster_complete_ && k == last_k_ && strength == last_strength_)
        {
            unsigned joined = 0, left = 0;
            auto has = [](auto const& list, Route const& candidate) {
                return std::any_of(list.begin(), list.end(), [&](auto const& r) {
                    return r.id == candidate.id && r.instance == candidate.instance;
                });
            };
            std::string first;
            for (auto const& route : routes)
                if (!has(previous_routes_, route))
                {
                    if (!joined++) first = route.host.empty() ? route.id : route.host;
                }
            for (auto const& route : previous_routes_)
                if (!has(routes, route)) ++left;
            changed_supply = joined || left || slots != last_slots_ || std::any_of(routes.begin(), routes.end(),
                [&](auto const& route) { return std::find(previous_routes_.begin(), previous_routes_.end(), route) == previous_routes_.end(); });
            if (joined)
                change = (joined == 1 ? first : std::to_string(joined) + " workers") + " now eligible for new work";
            if (left)
                change += (change.empty() ? "" : ". ") + std::to_string(left) +
                          (left == 1 ? " worker left the eligible pool" : " workers left the eligible pool");
        }
        if (fill_forecast_ && changed_supply)
        {
            // Preserve durable progress when a route changes or a complete
            // observation becomes unavailable. New timings start at this boundary.
            fill_forecast_->members = fill_forecast_->members.after(fresh_ - forecast_start_members_);
            forecast_start_members_ = fresh_; forecast_start_ = Clock::now();
            fill_pool_changed_ = true; schedule_at_ = {};
        }
        if (change.empty() && registered && registered_ && *registered > *registered_)
            change = "Worker registered. Waiting for an eligible assignment.";
        if (!wait.value.empty() && wait.value != pool_wait_.value)
        {
            if (!change.empty()) change += ". ";
            change += wait.value + ". " + wait.detail;
        }
        pool_wait_ = std::move(wait);
        registered_ = registered;
        admission_rows_ = std::move(admission);
        previous_routes_ = routes;
        last_slots_ = slots;
        roster_complete_ = observed && complete;
        last_k_ = k;
        last_strength_ = strength;
        roster_state_ = std::to_string(slots) + (slots == 1 ? " eligible slot for k" : " eligible slots for k") + std::to_string(k) + " strength " +
                        std::to_string(strength);
        if (!sampled)
            roster_state_ = "Broker capacity unavailable. Waiting for a fresh observation.";
        else if (!observed)
            roster_state_ += "   roster unavailable";
        else if (!complete)
            roster_state_ += "   partial roster";
        roster_.clear();
        for (auto const& route : routes)
            roster_.push_back({route.host.empty() ? route.id : route.host,
                               (route.gpu.empty() ? "CPU" : route.gpu) + "   " + std::to_string(route.slots) +
                                   (route.slots == 1 ? " eligible slot   " : " eligible slots   ") +
                                   route.endpoint + "   worker " + route.id});
        if (!change.empty())
        {
            ++decision_count_;
            if (decisions_.size() == 32) decisions_.pop_front();
            decisions_.push_back({"Worker availability", change + "   Existing grants finish. The owner re-evaluates remaining work."});
        }
        return change;
    }
    void failed_delivery(std::string const& id, std::string const& instance, std::string_view cause)
    {
        std::lock_guard lock(mutex_);
        auto& record = worker_record(id, instance, {});
        ++record.failures;
        record.last_failure = cause;
    }
    void local_gpu_health(std::string const& device, std::string const& cause, bool waiting_for_memory)
    {
        std::lock_guard lock(mutex_);
        if (!cause.empty()) local_gpu_status_[device] = {"GPU recovering", cause};
        else if (waiting_for_memory) local_gpu_status_[device] = {"Waiting for GPU memory", {}};
        else local_gpu_status_.erase(device);
    }
    void decision(std::string chosen, std::string why)
    {
        std::lock_guard lock(mutex_);
        if (!decisions_.empty() && decisions_.back().value == chosen && decisions_.back().detail == why) return;
        ++decision_count_;
        if (decisions_.size() == 32) decisions_.pop_front();
        decisions_.push_back({std::move(chosen), std::move(why)});
    }
    void fill(DashboardFrame& frame, bool shared, uint64_t target = 0, bool exact_target = false,
              std::span<DashboardFrame::Row const> phase_readings = {}) const
    {
        std::lock_guard lock(mutex_);
        frame.sharing = shared ? DashboardFrame::Sharing::enrolled : DashboardFrame::Sharing::local;
        auto const now = Clock::now();
        auto const elapsed = std::chrono::duration<double>(now - started_).count();
        auto const last = std::chrono::duration<double>(last_publication_ - started_).count();
        frame.role = DashboardFrame::Role::fill;
        frame.elapsed_seconds = uint64_t(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::seconds>(now - started_).count()));
        frame.latest_output = latest_output_;
        frame.ledger = farm_.destinations;
        frame.omitted_destinations = farm_.omitted;
        // The writer can begin drawing before it replays the audited paths.
        // Pending and unavailable files have contributed to neither count.
        auto const durable = std::max(fresh_ + inherited_, farm_.observed_members);
        auto const files = std::max(files_, farm_.observed_files);
        auto const limit = fill_forecast_ ? farm_.member_limit : target ? std::optional{target} : std::nullopt;
        if (fill_forecast_) exact_target = fill_exact_;
        frame.metrics[0] = {"Per new member", fresh_ ? dashboard_number(elapsed / fresh_, 1) + " s/member" : "Awaiting publication"};
        frame.metrics[1] = {"Members on disk", std::to_string(durable)};
        frame.progress.reset(); frame.member_limit_progress.reset();
        if (limit && *limit && durable <= *limit)
        {
            frame.metrics[1].detail += (exact_target ? " / " : "   up to ") + std::to_string(*limit);
            (exact_target ? frame.progress : frame.member_limit_progress).emplace(durable, *limit);
        }
        frame.metrics[2] = {"Groups published", std::to_string(files)};
        if (fill_forecast_ && exact_target && !farm_.destinations.empty() && !farm_.omitted)
        {
            std::optional<uint64_t> planned = 0;
            for (auto const& drive : farm_.destinations)
            {
                if (!drive.planned_files || *drive.planned_files > UINT64_MAX - *planned) { planned.reset(); break; }
                *planned += *drive.planned_files;
            }
            if (planned && *planned && files <= *planned) frame.metrics[2].detail += " / " + std::to_string(*planned);
        }
        auto& compute = frame.panels[0]; compute.heading = "Compute";
        if (shared && roster_complete_ && previous_routes_.size() == 1)
        {
            auto const& route = previous_routes_.front();
            compute.rows[0] = {"Eligible worker", route.host.empty() ? route.id : route.host};
        }
        else compute.rows[0] = {"Source", !shared ? "Local plotting" : roster_complete_ ?
            std::to_string(previous_routes_.size()) + " eligible workers" : "Awaiting full worker roster"};
        compute.rows[1] = {"Last delivery", latest_delivery_.empty() ? "None observed" : latest_delivery_};
        compute.rows[2] = {"Construction", std::to_string(grants_.size()) + (grants_.size() == 1 ? " active group" : " active groups")};
        if (!waiting_.empty()) compute.rows[2].detail += "   " + std::to_string(waiting_.size()) + " waiting";
        if (shared) compute.rows[3] = {"Pool capacity", !pool_wait_.value.empty() ? pool_wait_.value :
            roster_state_.empty() ? "Awaiting capacity observation" : roster_state_};
        else if (!local_gpu_status_.empty())
            compute.rows[3] = {local_gpu_status_.begin()->first, local_gpu_status_.begin()->second.value};
        auto& destination = frame.panels[1]; destination.heading = "Destination";
        auto const count = farm_.destinations.size() + farm_.omitted;
        if (count) destination.rows[0] = {"Storage", count == 1 && !farm_.destinations.empty() ?
            farm_.destinations.front().path : std::to_string(count) + " destinations"};
        else if (!grants_.empty()) destination.rows[0] = {"Output", grants_.begin()->first};
        if (count == 1 && !farm_.destinations.empty()) destination.rows[1] = {"State", farm_.destinations.front().state};
        else if (count)
        {
            auto const inspected = std::count_if(farm_.destinations.begin(), farm_.destinations.end(),
                [](auto const& drive) { return drive.inspected; });
            destination.rows[1] = {"Inspected", (farm_.omitted ? "At least " : "") + std::to_string(inspected) + " / " + std::to_string(count)};
        }
        if (!waiting_.empty() && !count) destination.rows[1] = {"Waiting for", waiting_.begin()->second.resource};
        destination.rows[2] = {"Members", std::to_string(fresh_) + " new   " + std::to_string(durable - fresh_) + " inherited"};
        destination.rows[3] = {"Last new publication", fresh_ ?
            dashboard_number(std::chrono::duration<double>(now - last_publication_).count(), 1) + " s ago" : "None this run"};
        frame.add(DashboardFrame::stages, "Publish", std::to_string(files) + (files == 1 ? " durable group   " : " durable groups   ") +
            std::to_string(fresh_) + " new members   " + std::to_string(durable - fresh_) + " inherited");
        for (auto const& row : phase_readings) frame.add(DashboardFrame::stages, row.value, row.detail);
        frame.activity_start = frame.rows[DashboardFrame::stages].size();
        for (auto it = events_.rbegin(); it != events_.rend(); ++it)
            frame.add(DashboardFrame::stages, it->action, dashboard_number(std::chrono::duration<double>(it->at - started_).count(), 1) +
                " s from start   " + it->detail);
        if (frame.state.empty()) frame.state = !grants_.empty() ? "Constructing" :
            !waiting_.empty() ? "Waiting for admission" : "Observing";
        frame.summary = std::to_string(fresh_) + " new durable members   " +
                        (fresh_ ? dashboard_number(elapsed / fresh_) + " s/member since start"
                                : "Waiting for first new publication");
        frame.add(DashboardFrame::overview,
                  std::to_string(files) + " published files   " + std::to_string(durable - fresh_) + " inherited members");
        frame.add(DashboardFrame::overview,
                  "Elapsed  " + dashboard_number(elapsed, 1) + " s" +
                      (fresh_ ? "    Last new publication  " + dashboard_number(last, 1) + " s" : ""),
                  fresh_
                      ? "First new publication at " +
                            dashboard_number(std::chrono::duration<double>(first_publication_ - started_).count(), 1) +
                            " s"
                      : "");
        auto release = [&](Grant const& grant) {
            if (!grant.expected) return std::string("Release time unmeasured");
            auto const remaining = grant.expected - std::chrono::duration<double>(now - grant.since).count();
            return remaining > 0 ? "Estimated release in " + dashboard_number(remaining, 1) + " s"
                                 : std::string("Past estimated release");
        };
        if (!waiting_.empty())
        {
            auto const& [target, wait] =
                *std::min_element(waiting_.begin(), waiting_.end(),
                                  [](auto const& a, auto const& b) { return a.second.since < b.second.since; });
            std::string detail = wait.resource + "   ";
            auto const held = grants_.find(wait.holder);
            if (held != grants_.end())
                detail += release(held->second) + "   Held by " + held->first;
            else
                detail += "Holder and release time unmeasured";
            detail += "   Waiting assignment   " + target;
            frame.add(DashboardFrame::overview,
                      "Oldest waiting admission   " + wait.resource + "   " +
                          dashboard_number(std::chrono::duration<double>(now - wait.since).count(), 1) + " s",
                      detail);
            frame.add(DashboardFrame::decisions, "Waiting for admission", detail);
        }
        size_t shown_grants = 0;
        for (auto const& [target, grant] : grants_)
        {
            if (shown_grants++ == 32)
            {
                frame.add(DashboardFrame::decisions, std::to_string(grants_.size() - 32) + " more active grants");
                break;
            }
            frame.add(DashboardFrame::decisions, "Active grant",
                      dashboard_group_prefix(grant.ordinal) + grant.description + "   held " +
                          dashboard_number(std::chrono::duration<double>(now - grant.since).count(), 1) + " s. " +
                          release(grant) + "   " + target);
        }
        if (fill_forecast_)
        {
            auto const forecast = remaining_fill(now);
            if (forecast.members.waiting) frame.summary = "Waiting for a destination or policy change";
            else if (forecast.seconds) frame.summary = "Estimated " + dashboard_number(*forecast.seconds, 0) + " s to final publication";
            else if (forecast.members.expected) frame.summary = fresh_ ? "Awaiting next publication" : "Awaiting first publication";
            std::string detail = forecast.evidence_description();
            std::string_view const limit = forecast.limiting_resource;
            if (forecast.schedule_observed && forecast.scheduled_members < forecast.members.expected)
                detail += " The current schedule covers " + std::to_string(forecast.scheduled_members) + " members.";
            if (forecast.members.expected && limit != "unknown" && limit != "unmeasured")
                detail += " Limited by " + std::string(limit) + ".";
            if (forecast.conditional_pool && !fresh_) detail += " Plotting checks the current pool capacity.";
            if (forecast.unmeasured_lanes) detail += " Destinations with unmeasured costs: " + std::to_string(forecast.unmeasured_lanes) + ".";
            if (forecast.shared_storage_unmeasured) detail += " Shared storage bandwidth is unmeasured.";
            if (!forecast.unmeasured_costs.empty()) detail += " Still unmeasured: " + forecast.unmeasured_costs + ".";
            frame.add(DashboardFrame::overview, forecast.description(), std::move(detail));
        }
        if (publications_.size() > 1)
        {
            auto const& first = publications_.front();
            auto const rate =
                std::chrono::duration<double>(last_publication_ - first.first).count() / (fresh_ - first.second);
            frame.add(DashboardFrame::overview, "Recent  " + dashboard_number(rate) + " s/member across " +
                                                    std::to_string(fresh_ - first.second) + " members");
            if (publications_.size() >= 3)
            {
                std::vector<double> intervals;
                for (size_t i = 1; i < publications_.size(); ++i)
                {
                    auto const& [at, count] = publications_[i];
                    auto const& [before, previous_count] = publications_[i - 1];
                    intervals.push_back(std::chrono::duration<double>(at - before).count() / (count - previous_count));
                }
                auto const [low, high] = std::minmax_element(intervals.begin(), intervals.end());
                auto const remaining = target > fresh_ + inherited_ ? target - fresh_ - inherited_ : 0;
                frame.add(DashboardFrame::overview,
                          "Publication intervals  " + dashboard_number(*low) + " to " + dashboard_number(*high) +
                              " s/member",
                          std::to_string(intervals.size()) +
                              " observed intervals. Concurrent files can publish close together." +
                              (remaining ? " At those rates the remaining " + std::to_string(remaining) +
                                               " members take " + dashboard_number(remaining * *low, 0) + " to " +
                                               dashboard_number(remaining * *high, 0) + " s."
                                         : ""));
            }
            if (!fill_forecast_ && target > fresh_ + inherited_)
                frame.add(DashboardFrame::overview, "Estimated remaining at recent rate  " +
                                                        dashboard_number((target - fresh_ - inherited_) * rate, 0) +
                                                        " s");
        }
        if (target) frame.add(DashboardFrame::overview, "Target  " + std::to_string(target) + " members");
        if (shared)
            frame.add(DashboardFrame::workers, "Pool capacity",
                      roster_state_.empty() ? "Waiting for a broker capacity observation" : roster_state_);
        else
            frame.add(DashboardFrame::workers, "Local plotting", "This job is using local resources");
        if (shared)
        {
            if (!pool_wait_.value.empty())
            {
                frame.add(DashboardFrame::overview, pool_wait_.value, pool_wait_.detail);
                frame.add(DashboardFrame::workers, pool_wait_.value, pool_wait_.detail);
            }
            for (auto const& row : admission_rows_)
                frame.add(DashboardFrame::workers, row.value, row.detail);
        }
        for (auto const& [device, status] : local_gpu_status_)
            frame.add(DashboardFrame::workers, "Local " + device,
                      status.value + (status.detail.empty() ? "" : "   " + status.detail));
        auto delivered = [&](Delivery const& d, std::string const& name) {
            if (d.failures)
                frame.add(DashboardFrame::workers, name, std::to_string(d.failures) +
                    (d.failures == 1 ? " failed assignment   " : " failed assignments   ") + d.last_failure);
            if (!d.members) return;
            auto const delivery = std::to_string(d.members) + " delivered   last " + dashboard_number(d.last_seconds) +
                " s for " + std::to_string(d.last_units) + (d.last_units == 1 ? " member" : " members");
            if (!d.local_device.empty())
            {
                frame.add(DashboardFrame::workers, "Local " + d.local_device,
                          delivery + ". Owner elapsed includes admission and in-process delivery.");
                return;
            }
            frame.add(DashboardFrame::workers, name, delivery + " / " +
                          dashboard_number(double(d.last_bytes) / (1u << 20), 1) + " MiB. Worker " +
                          dashboard_number(double(d.worker_ns) / 1e9) + " s, send " +
                          dashboard_number(double(d.send_ns) / 1e9) + " s, receiver " +
                          dashboard_number(double(d.receiver_ns) / 1e9) + " s (may overlap)." +
                          (d.ingress ? " Owner interface index " + std::to_string(d.ingress) + "." : "") +
                          " Total validated " + dashboard_number(double(d.bytes) / (1u << 20), 1) + " MiB.");
        };
        for (size_t i = 0; i < previous_routes_.size(); ++i)
        {
            auto const& r = previous_routes_[i];
            frame.add(DashboardFrame::workers, roster_[i].value, roster_[i].detail);
            auto const d = std::find_if(deliveries_.begin(), deliveries_.end(), [&](auto const& entry) {
                return entry.local_device.empty() && entry.worker == r.id && entry.instance == r.instance;
            });
            if (d != deliveries_.end()) delivered(*d, r.host.empty() ? r.id : r.host);
        }
        for (auto const& d : deliveries_)
            if (!d.local_device.empty() || std::none_of(previous_routes_.begin(), previous_routes_.end(),
                             [&](auto const& r) { return r.id == d.worker && r.instance == d.instance; }))
                delivered(d, d.worker);
        if (shared) frame.add(DashboardFrame::workers, "Worker setup", "Press a for worker setup");
        if (decisions_.empty() && waiting_.empty() && grants_.empty())
            frame.add(DashboardFrame::decisions, "Construction", "Waiting for a construction decision");
        for (auto it = decisions_.rbegin(); it != decisions_.rend(); ++it)
            frame.add(DashboardFrame::decisions, it->value, it->detail);
        if (decision_count_ > decisions_.size())
            frame.add(DashboardFrame::decisions,
                      std::to_string(decision_count_ - decisions_.size()) + " earlier decisions outside this window");
        if (!decisions_.empty())
            frame.add(DashboardFrame::overview, "Latest decision  " + decisions_.back().value,
                      decisions_.back().detail);
    }

  private:
    std::vector<Route> previous_routes_;
    unsigned last_slots_ = 0;
    bool roster_complete_ = false;
    uint8_t last_k_ = 0, last_strength_ = 0;
};

// This terminal is an observer. Only stdin belonging to the same foreground
// terminal supplies keys. In particular a piped plan or password is never read.
struct DashboardPairing
{
    std::string id, reference, name, purpose;
    bool needs_code = true;
};
struct DashboardPairingDecision
{
    std::string id;
    bool approve;
    std::string code;
};

class DashboardTerminal
{
  public:
    enum class PoolPicker { Dashboard, List, Lend, Plot, Remove };
  private:
    std::mutex mutex_;
    bool enabled_ = false, input_ = false, screen_ = false, stdout_on_screen_ = false, help_ = false, adding_ = false, details_ = false,
         filtering_ = false;
    enum class ColorDepth { plain, basic, indexed, rgb };
    ColorDepth colors_ = ColorDepth::basic;
    bool worker_view_ = false;
    std::vector<std::string> last_lines_;
    std::string last_path_;
    std::array<std::string, DashboardFrame::count> filters_;
    std::string previous_filter_;
    struct RowDetails
    {
        DashboardFrame::Row text;
        std::optional<std::string> drive_state;
        size_t tab, row, count;
    };
    std::optional<RowDetails> selected_details_;
    size_t tab_ = 0, row_ = 0, scroll_ = 0;
    std::pair<unsigned, unsigned> dimensions_{};
    DashboardFrame attached_frame_;
    std::vector<DashboardPairing> pairings_;
    std::string pairing_status_, selected_pairing_, displayed_pairing_, review_pairing_, entered_code_;
    std::optional<DashboardPairingDecision> pairing_decision_;
    std::string broker_policy_;
    std::optional<std::string> policy_change_;
    bool pairing_authority_ = false, declining_ = false, needs_code_ = true, choosing_policy_ = false;
    PoolPicker pool_picker_;
    bool pool_browser_available_ = false, browsing_pools_ = false, standalone_picker_ = false;
    std::vector<pool::PoolChoice> pools_;
    std::string pool_cursor_, displayed_pool_, pool_status_, pool_notice_;
    std::optional<pool::PoolChoice> chosen_pool_, pool_action_;
    std::string pool_action_status_;
    bool can_change_pool_ = false, changing_pool_ = false;
    static constexpr std::array<std::string_view, DashboardFrame::count> views{"Operations", "Resources", "Workers", "Decisions", "Farm", "Stages"};
    static constexpr std::array<std::string_view, 2> worker_views{"Operations", "Activity"};
#ifdef _WIN32
    HANDLE output_ = INVALID_HANDLE_VALUE;
    HANDLE console_input_ = INVALID_HANDLE_VALUE;
    DWORD old_mode_ = 0, old_input_mode_ = 0;
    int repeated_key_ = 0;
    WORD repeats_left_ = 0;
#else
    termios old_input_{};
    unsigned escape_ = 0;
    int queued_key_ = -1;
    std::chrono::steady_clock::time_point escape_time_{};
#endif
    void leave()
    {
        if (screen_)
        {
            std::cerr << "\033[?25h\033[?1049l" << std::flush;
            screen_ = false;
        }
        if (!last_path_.empty())
        {
            std::cout << last_path_ << '\n' << std::flush;
            last_path_.clear();
        }
    }
    void present(std::vector<std::string> lines)
    {
        if (screen_ && lines == last_lines_) return;
        std::ostringstream out;
        if (!screen_) out << "\033[?1049h\033[?25l";
        if (!screen_ || last_lines_.empty())
        {
            out << "\033[H\033[J";
            for (size_t i = 0; i < lines.size(); ++i)
                out << (i ? "\r\n" : "") << lines[i];
        }
        else
        {
            for (size_t i = 0; i < lines.size(); ++i)
                if (i >= last_lines_.size() || lines[i] != last_lines_[i])
                    out << "\033[" << i + 1 << ";1H" << lines[i];
            if (lines.size() < last_lines_.size()) out << "\033[" << lines.size() + 1 << ";1H\033[J";
        }
        std::cerr << out.str() << std::flush;
        screen_ = true;
        last_lines_ = std::move(lines);
    }
    void stop()
    {
        leave();
#ifdef _WIN32
        if (input_) ::SetConsoleMode(console_input_, old_input_mode_);
        if (enabled_) ::SetConsoleMode(output_, old_mode_);
#else
        if (input_) ::tcsetattr(STDIN_FILENO, TCSANOW, &old_input_);
#endif
        enabled_ = input_ = false;
    }
    // Strip terminal controls in paths, worker names and status reasons. Keep
    // complete UTF-8 characters and use a conservative byte-width limit.
    static std::string printable(std::string_view source, size_t width)
    {
        std::string out;
        for (size_t i = 0; i < source.size() && out.size() < width;)
        {
            unsigned char c = source[i];
            size_t len = c < 128                  ? 1
                         : c >= 0xc2 && c <= 0xdf ? 2
                         : c >= 0xe0 && c <= 0xef ? 3
                         : c >= 0xf0 && c <= 0xf4 ? 4
                                                  : 0;
            if (len && i + len <= source.size() && c >= 32 && c != 127 &&
                !(c == 0xc2 && uint8_t(source[i + 1]) <= 0x9f) &&
                std::all_of(source.begin() + i + 1, source.begin() + i + len,
                            [](unsigned char b) { return (b & 0xc0) == 0x80; }))
            {
                if (len > width - out.size()) break;
                out.append(source.substr(i, len));
                i += len;
            }
            else
            {
                out += '?';
                ++i;
            }
        }
        return out;
    }
    static void wrap_lines(std::string_view text, size_t columns, size_t limit, std::vector<std::string>& lines)
    {
        if (!columns || lines.size() >= limit) return;
        auto const room = limit - lines.size();
        auto const clean = printable(text, room > text.size() / columns ? text.size() : room * columns);
        std::string_view rest(clean);
        while (!rest.empty() && lines.size() < limit)
        {
            auto length = std::min(columns, rest.size());
            if (length < rest.size())
            {
                auto const space = rest.rfind(' ', length);
                if (space != rest.npos && space) length = space;
                else while (length && (uint8_t(rest[length]) & 0xc0) == 0x80) --length;
            }
            if (length) lines.emplace_back(rest.substr(0, length));
            else
            {
                // A complete multibyte character can be wider than a tiny pane.
                lines.emplace_back("?");
                do { ++length; } while (length < rest.size() && (uint8_t(rest[length]) & 0xc0) == 0x80);
            }
            rest.remove_prefix(length);
            while (rest.starts_with(' ')) rest.remove_prefix(1);
        }
    }
    std::pair<unsigned, unsigned> size() const
    {
#ifdef _WIN32
        CONSOLE_SCREEN_BUFFER_INFO info{};
        if (::GetConsoleScreenBufferInfo(output_, &info))
            return {unsigned(info.srWindow.Right - info.srWindow.Left + 1),
                    unsigned(info.srWindow.Bottom - info.srWindow.Top + 1)};
#else
        winsize info{};
        if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &info) == 0 && info.ws_col && info.ws_row)
            return {info.ws_col, info.ws_row};
#endif
        return {80, 24};
    }

  public:
    static std::string label(std::string_view value) { return printable(value, 240); }
    static bool plain_terminal()
    {
        auto const* term = std::getenv("TERM");
        return term && std::string_view(term) == "dumb";
    }
    explicit DashboardTerminal(bool json, PoolPicker mode = PoolPicker::Dashboard) :
        pool_picker_(mode), browsing_pools_(mode != PoolPicker::Dashboard), standalone_picker_(browsing_pools_)
    {
        if (plain_terminal()) return;
        auto const no_color = std::getenv("NO_COLOR");
        auto const env = [](char const* name) -> std::string_view {
            auto value = std::getenv(name); return value ? value : "";
        };
        auto term = env("TERM"), color_term = env("COLORTERM");
        if (no_color && *no_color) colors_ = ColorDepth::plain;
        else if (color_term == "truecolor" || color_term == "24bit" || term.ends_with("-direct") ||
                 term == "xterm-kitty" || term == "xterm-ghostty" || !env("WT_SESSION").empty())
            colors_ = ColorDepth::rgb;
        else if (term.find("256color") != term.npos) colors_ = ColorDepth::indexed;
#ifdef _WIN32
        if (!::_isatty(::_fileno(stderr))) return;
        DWORD stdout_mode = 0;
        stdout_on_screen_ = ::GetConsoleMode(::GetStdHandle(STD_OUTPUT_HANDLE), &stdout_mode) != 0;
        if (json && stdout_on_screen_) return;
        output_ = ::GetStdHandle(STD_ERROR_HANDLE);
        enabled_ = ::GetConsoleMode(output_, &old_mode_) &&
                   ::SetConsoleMode(output_, old_mode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        console_input_ = ::GetStdHandle(STD_INPUT_HANDLE);
        input_ = enabled_ && ::GetConsoleMode(console_input_, &old_input_mode_) &&
                 ::SetConsoleMode(console_input_, old_input_mode_ & ~(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT |
                     (standalone_picker_ ? ENABLE_PROCESSED_INPUT : 0)));
#else
        if (!::isatty(STDERR_FILENO)) return;
        struct stat dst{}, in{}, out{};
        if (::fstat(STDERR_FILENO, &dst)) return;
        stdout_on_screen_ = ::isatty(STDOUT_FILENO) && !::fstat(STDOUT_FILENO, &out) && dst.st_rdev == out.st_rdev;
        if (json && stdout_on_screen_) return;
        enabled_ = true;
        if (::isatty(STDIN_FILENO) && !::fstat(STDIN_FILENO, &in) && in.st_rdev == dst.st_rdev &&
            ::tcgetpgrp(STDIN_FILENO) == ::getpgrp() && !::tcgetattr(STDIN_FILENO, &old_input_))
        {
            auto mode = old_input_;
            mode.c_lflag &= ~(ICANON | ECHO);
            if (standalone_picker_) mode.c_lflag &= ~ISIG;
            mode.c_cc[VMIN] = 0;
            mode.c_cc[VTIME] = 0;
            input_ = ::tcsetattr(STDIN_FILENO, TCSANOW, &mode) == 0;
        }
#endif
    }
    ~DashboardTerminal() { stop(); }
    bool active()
    {
        std::lock_guard lock(mutex_);
        return enabled_;
    }
    bool owns_stdout()
    {
        std::lock_guard lock(mutex_);
        return enabled_ && stdout_on_screen_;
    }
    bool interactive()
    {
        std::lock_guard lock(mutex_);
        return input_;
    }
    void enable_pool_browser(bool can_change = false)
    {
        std::lock_guard lock(mutex_); pool_browser_available_ = true; can_change_pool_ = can_change;
    }
    bool browsing_pools()
    {
        std::lock_guard lock(mutex_); return browsing_pools_;
    }
    bool pool_choices(std::vector<pool::PoolChoice> rows, std::string status)
    {
        std::lock_guard lock(mutex_);
        bool changed = pools_ != rows || status != pool_status_ || size() != dimensions_;
        if (pools_ != rows)
        {
            auto cursor = std::find_if(rows.begin(), rows.end(), [&](auto const& p) { return p.id == pool_cursor_; });
            if (cursor == rows.end() && !pool_cursor_.empty())
            { pool_cursor_.clear(); pool_notice_ = "The selected pool disappeared. Choose another pool."; }
            if (pool_cursor_.empty() && pool_notice_.empty() && !rows.empty())
            {
                auto preferred = std::find_if(rows.begin(), rows.end(), [](auto const& row) { return row.worker_default; });
                pool_cursor_ = preferred == rows.end() ? rows.front().id : preferred->id;
            }
            pools_ = std::move(rows);
        }
        pool_status_ = std::move(status); return changed;
    }
    std::optional<pool::PoolChoice> chosen_pool()
    {
        std::lock_guard lock(mutex_); return chosen_pool_;
    }
    std::optional<pool::PoolChoice> take_pool_action()
    {
        std::lock_guard lock(mutex_); return std::exchange(pool_action_, std::nullopt);
    }
    void pool_action_status(std::string status, bool finished = false, bool changed = false)
    {
        std::lock_guard lock(mutex_); pool_action_status_ = std::move(status);
        if (finished) changing_pool_ = false;
        if (changed) chosen_pool_.reset();
    }
    void pairing_requests(std::vector<DashboardPairing> requests, std::string status, std::string policy = {})
    {
        std::lock_guard lock(mutex_);
        pairing_authority_ = true;
        pairings_ = std::move(requests);
        pairing_status_ = std::move(status);
        broker_policy_ = std::move(policy);
    }
    std::optional<std::string> take_broker_policy()
    {
        std::lock_guard lock(mutex_);
        return std::exchange(policy_change_, std::nullopt);
    }
    std::optional<DashboardPairingDecision> take_pairing_decision()
    {
        std::lock_guard lock(mutex_);
        return std::exchange(pairing_decision_, std::nullopt);
    }
    // Warnings and final reports belong on the normal screen.
    void suspend()
    {
        std::lock_guard lock(mutex_);
        leave();
    }
    template <class Print> void output(Print print)
    {
        std::lock_guard lock(mutex_);
        leave();
        print();
    }
    void output_path(std::string const& path, bool existing = false, std::string_view previous = {})
    {
        std::lock_guard lock(mutex_);
        if (!enabled_ || !stdout_on_screen_) std::cout << path << '\n' << std::flush;
        else if (!existing || (!previous.empty() && last_path_ == previous)) last_path_ = path;
    }
    bool keys()
    {
        std::lock_guard lock(mutex_);
        if (!input_) return false;
        bool changed = false;
        enum { up = 256, down, left, right };
        for (unsigned i = 0; i < 32; ++i)
        {
            int c;
#ifdef _WIN32
            if (!repeats_left_)
            {
                // A pending release or resize is not a pending character.
                // Consume only queued records, including non-key events.
                DWORD pending = 0, read = 0;
                INPUT_RECORD record{};
                if (!::GetNumberOfConsoleInputEvents(console_input_, &pending) || !pending ||
                    !::ReadConsoleInputA(console_input_, &record, 1, &read) || !read) break;
                if (record.EventType != KEY_EVENT || !record.Event.KeyEvent.bKeyDown) continue;
                auto const& key = record.Event.KeyEvent;
                switch (key.wVirtualKeyCode)
                {
                    case VK_UP: repeated_key_ = up; break;
                    case VK_DOWN: repeated_key_ = down; break;
                    case VK_LEFT: repeated_key_ = left; break;
                    case VK_RIGHT: repeated_key_ = right; break;
                    default: repeated_key_ = uint8_t(key.uChar.AsciiChar); break;
                }
                if (!repeated_key_) continue;
                repeats_left_ = std::max<WORD>(1, key.wRepeatCount);
            }
            --repeats_left_;
            c = repeated_key_;
#else
            pollfd fd{STDIN_FILENO, POLLIN, 0};
            unsigned char byte;
            c = std::exchange(queued_key_, -1);
            if (c < 0 && ::poll(&fd, 1, 0) > 0 && (fd.revents & POLLIN) && ::read(STDIN_FILENO, &byte, 1) == 1) c = byte;
            if (c < 0)
            {
                if (escape_ != 1 || std::chrono::steady_clock::now() - escape_time_ < std::chrono::milliseconds(60)) break;
                c = 27; escape_ = 0;
            }
            else if (escape_ == 1 && (c == '[' || c == 'O')) { escape_ = 2; continue; }
            else if (escape_ == 1) { queued_key_ = c; c = 27; escape_ = 0; }
            else if (escape_ == 2)
            {
                if (c >= 0x20 && c < 0x40) continue;
                c = c == 'A' ? up : c == 'B' ? down : c == 'D' || c == 'Z' ? left : c == 'C' ? right : 0;
                escape_ = 0;
            }
            else if (c == 27) { escape_ = 1; escape_time_ = std::chrono::steady_clock::now(); continue; }
#endif
            if (c >= up && c <= right)
            {
                // Navigation keys must not become printable filter or pairing-code text.
                if (filtering_ || (!review_pairing_.empty() && needs_code_ && !declining_)) continue;
                c = c == up ? 'k' : c == down ? 'j' : c == left ? 'h' : 'l';
            }
            changed = true;
            if (browsing_pools_)
            {
                auto cursor = std::find_if(pools_.begin(), pools_.end(), [&](auto const& p) { return p.id == pool_cursor_; });
                if (c == 'q' || c == 'Q' || c == 27 || c == 3 || c == 4)
                {
                    browsing_pools_ = false;
                    if (standalone_picker_) stop();
                }
                else if (!pools_.empty() && (c == 'j' || c == 'k'))
                {
                    if (cursor == pools_.end()) cursor = pools_.begin();
                    else if (c == 'j' && std::next(cursor) != pools_.end()) ++cursor;
                    else if (c == 'k' && cursor != pools_.begin()) --cursor;
                    pool_cursor_ = cursor->id; pool_notice_.clear();
                }
                else if ((c == '\r' || c == '\n') && cursor != pools_.end() && cursor->id == displayed_pool_)
                {
                    if ((pool_picker_ == PoolPicker::Lend || pool_picker_ == PoolPicker::Plot) && !cursor->selectable()) pool_notice_ = "Get a private invitation from the broker to enroll in this pool.";
                    else
                    {
                        chosen_pool_ = *cursor; browsing_pools_ = false;
                        if (standalone_picker_) stop();
                    }
                }
                break;
            }
            if (c == 27)
            {
                if (filtering_) { filters_[tab_] = std::move(previous_filter_); filtering_ = false; }
                else if (!review_pairing_.empty()) { review_pairing_.clear(); entered_code_.clear(); }
                else if (choosing_policy_) choosing_policy_ = false;
                else if (chosen_pool_) chosen_pool_.reset();
                else { help_ = details_ = false; }
                scroll_ = 0;
                break;
            }
            if (help_ && adding_ && c == 'b' && pool_browser_available_ && review_pairing_.empty() && !choosing_policy_)
            {
                browsing_pools_ = true; pool_notice_.clear(); displayed_pool_.clear(); chosen_pool_.reset(); break;
            }
            if (help_ && adding_ && chosen_pool_ && c == 's' && can_change_pool_ && !changing_pool_ &&
                (chosen_pool_->selectable() || chosen_pool_->plotting_source))
            {
                changing_pool_ = true; pool_action_ = chosen_pool_; pool_action_status_ = "Updating plotting pools…"; break;
            }
            if (help_ && adding_ && chosen_pool_ && (c == '\r' || c == '\n' || c == 'a'))
            { chosen_pool_.reset(); break; }
            if (help_ && adding_ && choosing_policy_)
            {
                if (c == 'o') policy_change_ = "open";
                else if (c == 'a') policy_change_ = "approve";
                else if (c == 'c') policy_change_ = "code";
                else if (c == 'i') policy_change_ = "invite";
                choosing_policy_ = false; break;
            }
            if (help_ && adding_ && !review_pairing_.empty())
            {
                if (declining_ || !needs_code_)
                {
                    if (c == 'y') pairing_decision_ = DashboardPairingDecision{review_pairing_, !declining_, {}};
                    review_pairing_.clear(); break;
                }
                if (c == 7) { review_pairing_.clear(); entered_code_.clear(); break; }
                if (c == 21) entered_code_.clear();
                else if ((c == 8 || c == 127) && !entered_code_.empty()) entered_code_.pop_back();
                else if (c == '\r' || c == '\n')
                {
                    if (entered_code_.size() == 16)
                    {
                        pairing_decision_ = DashboardPairingDecision{review_pairing_, true, std::move(entered_code_)};
                        entered_code_.clear(); review_pairing_.clear();
                    }
                    break;
                }
                else
                {
                    if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
                    if (c > 0 && c <= 127 && entered_code_.size() < 16 &&
                        std::string_view("0123456789ABCDEFGHJKMNPQRSTVWXYZ").find(char(c)) != std::string_view::npos)
                        entered_code_.push_back(char(c));
                }
                continue;
            }
            if (help_ && adding_ && !chosen_pool_ && c == 'p' && !broker_policy_.empty())
            { choosing_policy_ = true; break; }
            if (help_ && adding_ && !displayed_pairing_.empty())
            {
                auto selected = std::find_if(pairings_.begin(), pairings_.end(), [&](auto const& p) { return p.id == displayed_pairing_; });
                if (c == '\r' || c == '\n' || c == 'd')
                {
                    if (selected != pairings_.end()) { review_pairing_ = selected->id; needs_code_ = selected->needs_code; }
                    declining_ = c == 'd'; entered_code_.clear();
                    break;
                }
                if (selected != pairings_.end() && (c == 'j' || c == 'k'))
                {
                    if (c == 'j' && std::next(selected) != pairings_.end()) ++selected;
                    if (c == 'k' && selected != pairings_.begin()) --selected;
                    selected_pairing_ = selected->id;
                    break;
                }
            }
            if (filtering_)
            {
                auto& filter = filters_[tab_];
                if (c == '\r' || c == '\n')
                    filtering_ = false;
                else if (c == 21)
                    filter.clear();
                else if ((c == 8 || c == 127) && !filter.empty())
                {
                    auto end = filter.size() - 1;
                    while (end && (uint8_t(filter[end]) & 0xc0) == 0x80)
                        --end;
                    filter.resize(end);
                }
                else if (c >= 32 && c != 127 && c <= 255 && filter.size() < 80)
                    filter.push_back(char(c));
                row_ = 0;
                continue;
            }
            if (c == '/')
            {
                previous_filter_ = std::move(filters_[tab_]);
                filters_[tab_].clear();
                filtering_ = true;
                help_ = details_ = false;
                row_ = 0;
                continue;
            }
            if (c == 'q' || c == 'Q')
            {
                stop();
                break;
            }
            if (c == '?' || (c == 'a' && !worker_view_))
            {
                bool const add = c == 'a';
                help_ = !help_ || adding_ != add;
                adding_ = add;
                chosen_pool_.reset();
                review_pairing_.clear();
                details_ = false;
                scroll_ = 0;
                break;
            }
            if (c == '\r' || c == '\n')
            {
                if (help_)
                    help_ = false;
                else
                {
                    details_ = !details_;
                    if (!details_ || (selected_details_ && (selected_details_->tab != tab_ || selected_details_->row != row_)))
                        selected_details_.reset();
                }
                scroll_ = 0;
                continue;
            }
            if ((details_ || help_) && (c == 'j' || c == 'k'))
            {
                if (c == 'j')
                    ++scroll_;
                else if (scroll_)
                    --scroll_;
                continue;
            }
            if (c == 'j')
            {
                row_ = std::min<size_t>(511, row_ + 1);
                details_ = false;
                continue;
            }
            if (c == 'k')
            {
                if (row_) --row_;
                details_ = false;
                continue;
            }
            auto const pages = worker_view_ ? worker_views.size() : views.size();
            if (c >= '1' && size_t(c - '1') < pages)
                tab_ = size_t(c - '1');
            else if (c == '\t' || c == 'l')
                tab_ = (tab_ + 1) % pages;
            else if (c == 'h')
                tab_ = (tab_ + pages - 1) % pages;
            else
                continue;
            row_ = scroll_ = 0;
            details_ = help_ = false;
            selected_details_.reset();
        }
        return changed;
    }
    void observe(DashboardFrame frame)
    {
        attached_frame_ = std::move(frame);
        draw(attached_frame_, true);
    }
    void navigate()
    {
        bool changed = keys();
        {
            std::lock_guard lock(mutex_);
            changed = enabled_ && (changed || size() != dimensions_);
        }
        if (changed) draw(attached_frame_, true);
    }
    void draw(DashboardFrame const& frame, bool attached = false)
    {
        std::lock_guard lock(mutex_);
        if (!enabled_) return;
        auto [cols, rows] = size();
        if (dimensions_ != std::pair{cols, rows}) last_lines_.clear();
        dimensions_ = {cols, rows};
        unsigned width = std::clamp(cols, 2u, 240u) - 1, height = std::clamp(rows, 2u, 100u);
        worker_view_ = frame.role == DashboardFrame::Role::worker;
        auto const pages = worker_view_ ? worker_views.size() : views.size();
        if (tab_ >= pages) { tab_ = row_ = scroll_ = 0; details_ = false; }
        auto const view = worker_view_ && tab_ == 1 ? DashboardFrame::stages : DashboardFrame::View(tab_);
        enum Tone { plain, banner, heading, emphasis, selected, keys_color, muted, rule, track, filled, panel_value, attention };
        // Supply both foreground and background. A user's 16-color theme may map cyan to white.
        // Basic consoles and NO_COLOR still have the same layout and selection cues.
        constexpr std::array rgb{
            "\033[0;38;2;229;236;232;48;2;17;24;32m", "\033[0;1;38;2;16;36;31;48;2;140;230;197m",
            "\033[0;1;38;2;140;230;197;48;2;17;24;32m", "\033[0;1;38;2;229;236;232;48;2;17;24;32m",
            "\033[0;1;38;2;140;230;197;48;2;32;61;57m", "\033[0;38;2;192;209;210;48;2;28;42;48m",
            "\033[0;38;2;169;185;189;48;2;17;24;32m", "\033[0;38;2;65;80;87;48;2;17;24;32m",
            "\033[0;48;2;65;80;87m", "\033[0;48;2;140;230;197m",
            "\033[0;1;38;2;229;236;232;48;2;28;42;48m", "\033[0;1;38;2;247;200;130;48;2;17;24;32m"};
        constexpr std::array indexed{
            "\033[0;38;5;254;48;5;233m", "\033[0;1;38;5;233;48;5;115m",
            "\033[0;1;38;5;115;48;5;233m", "\033[0;1;38;5;254;48;5;233m",
            "\033[0;1;38;5;158;48;5;23m", "\033[0;38;5;250;48;5;236m",
            "\033[0;38;5;249;48;5;233m", "\033[0;38;5;240;48;5;233m", "\033[0;48;5;240m", "\033[0;48;5;115m",
            "\033[0;1;38;5;254;48;5;236m", "\033[0;1;38;5;222;48;5;233m"};
        constexpr std::array basic{
            "\033[0m", "\033[0;1;30;46m", "\033[0;1;36m", "\033[0;1m", "\033[0;7m",
            "\033[0;36m", "\033[0m", "\033[0;36m", "\033[0;47m", "\033[0;46m", "\033[0;1m", "\033[0;1;33m"};
        bool const color = colors_ != ColorDepth::plain;
        auto const& ink = colors_ == ColorDepth::rgb ? rgb : colors_ == ColorDepth::indexed ? indexed : basic;
        std::vector<std::string> lines;
        lines.reserve(height);
        unsigned used = 0;
        auto line = [&](std::string_view text, Tone tone = plain) {
            if (used == height) return;
            ++used;
            auto s = printable(text, width);
            if (!color) lines.emplace_back(s + "\033[K");
            else lines.emplace_back(std::string(ink[tone]) + s + "\033[K\033[0m");
        };
        struct Cell { unsigned col; std::string_view value; Tone tone = plain; };
        // Position columns with the terminal's own cursor. UTF-8 input is
        // sanitized before any trusted styling or positioning sequence.
        auto paint_cells = [&](auto const& cells, Tone background, unsigned selection_width = 0, unsigned panel_column = 0) {
            if (used == height) return;
            ++used;
            std::ostringstream out;
            if (color) out << ink[background];
            out << "\033[2K";
            if (color && panel_column && panel_column < width)
                out << ink[keys_color] << "\033[" << panel_column + 1 << 'G' << std::string(width - panel_column, ' ') << "\033[1G";
            if (color && selection_width) out << ink[selected] << std::string(selection_width, ' ') << "\033[1G";
            for (auto it = cells.begin(); it != cells.end() && it->col < width; ++it)
            {
                auto const next = it + 1;
                auto end = next == cells.end() ? width : std::min(width, next->col);
                if (end <= it->col) continue;
                if (it->col) out << "\033[" << it->col + 1 << 'G';
                if (color) out << ink[it->tone];
                out << printable(it->value, end - it->col);
            }
            if (color) out << "\033[0m";
            lines.push_back(std::move(out).str());
        };
        auto cells = [&](std::initializer_list<Cell> parts, Tone background = plain) { paint_cells(parts, background); };
        unsigned const pad = width >= 72 ? 2u : width >= 24 ? 1u : 0u;
        unsigned const inside = width - 2 * pad;
        auto right = [&](std::string_view value, unsigned earliest) {
            return width - pad > value.size() ? std::max(earliest, width - pad - unsigned(value.size())) : earliest;
        };
        auto compact = [&](std::string_view value, unsigned columns) {
            auto clean = printable(value, 4096);
            if (clean.size() <= columns || columns < 8) return printable(clean, columns);
            auto const front = (columns - 3) / 2, back = columns - front - 3;
            auto tail = clean.size() - back;
            while (tail < clean.size() && (uint8_t(clean[tail]) & 0xc0) == 0x80) ++tail;
            return printable(clean, front) + "..." + clean.substr(tail);
        };
        auto excerpt = [&](std::string_view value, unsigned columns) {
            if (value.size() <= columns || columns < 5) return printable(value, columns);
            auto text = printable(value, columns - 3);
            auto const boundary = text.find_last_of(' ');
            if (boundary != text.npos && text.size() - boundary <= 7 && boundary > columns / 2) text.resize(boundary);
            while (text.ends_with(' ')) text.pop_back();
            return text + "...";
        };
        auto section = [&](std::string_view name, std::string_view detail = {}) {
            cells({{pad, name, heading}, {right(detail, pad + unsigned(name.size()) + 2), detail, muted}});
        };
        auto footer = [&](std::string_view keys) {
            while (used + 1 < height) line("");
            cells({{pad, keys, keys_color}}, keys_color);
        };
        auto navigation_footer = [&](std::initializer_list<std::string_view> hints) {
            std::string exit_key = attached ? "q Close" : "q Detach";
            for (auto hint : hints)
                if (hint.size() + 2 + exit_key.size() <= width)
                {
                    footer(std::string(hint) + "  " + exit_key);
                    return;
                }
            footer(exit_key);
        };
        if (browsing_pools_)
        {
            std::string_view title = "Choose a compute pool";
            if (pool_picker_ == PoolPicker::Lend) title = "Lend this machine to a pool";
            if (pool_picker_ == PoolPicker::Plot) title = "Use a pool for plotting";
            if (pool_picker_ == PoolPicker::Remove) title = "Remove a pool from plotting";
            cells({{pad, title, banner}}, banner);
            auto const selected_pool = std::find_if(pools_.begin(), pools_.end(), [&](auto const& p) { return p.id == pool_cursor_; });
            std::vector<std::string> detail;
            if (!pool_notice_.empty()) wrap_lines(pool_notice_, width, height, detail);
            if (selected_pool != pools_.end())
            {
                auto const& pool = *selected_pool;
                if (!pool.endpoint.empty()) wrap_lines("Broker  " + pool.endpoint, width, height, detail);
                wrap_lines(pool.id, width, height, detail);
                if (height >= 12)
                {
                    wrap_lines("Enrollment  " + pool.policy, width, height, detail);
                    if ((pool_picker_ == PoolPicker::Lend || pool_picker_ == PoolPicker::Plot) && !pool.selectable())
                        wrap_lines("Ask the broker for a private invitation.", width, height, detail);
                }
            }
            if (pools_.empty() && !pool_status_.empty()) wrap_lines(pool_status_, width, height, detail);
            bool const table = width >= 60;
            if (!pools_.empty() && height >= 9)
            {
                if (table) cells({{pad, "Pool", heading}, {width * 4 / 10, "ID prefix", heading}, {width * 7 / 10, "Enrollment", heading}});
                else section("Pools");
            }
            auto const index = selected_pool == pools_.end() ? size_t(0) : size_t(selected_pool - pools_.begin());
            size_t const room = height > used + 1 ? std::max<size_t>(1, height - used - 1 -
                std::min<size_t>(detail.size(), height - used - 2)) : 0;
            auto const first = room && index >= room ? index - room + 1 : 0;
            displayed_pool_.clear();
            for (size_t i = first; i < pools_.size() && i - first < room; ++i)
            {
                auto const& pool = pools_[i];
                bool const current = pool.id == pool_cursor_;
                auto const tone = current ? Tone::selected : plain;
                auto const name = std::string(current ? "> " : "  ") + pool.name;
                if (table) cells({{pad, name, tone}, {width * 4 / 10, pool.id.substr(0, 12), tone}, {width * 7 / 10, pool.policy, tone}}, tone);
                else line(name + "  " + pool.id.substr(0, 12), tone);
                if (current) displayed_pool_ = pool.id;
            }
            for (auto const& row : detail) if (used + 1 < height) line(row);
            if (width >= 48) footer(standalone_picker_ ? "Up/Down Select  Enter Choose  Esc or q Cancel" :
                "Up/Down Select  Enter Pool actions  Esc or q Back");
            else footer(standalone_picker_ ? "j/k Select  Enter Choose  q Cancel" : "j/k Select  Enter Actions  q Back");
            present(std::move(lines));
            return;
        }
        std::vector<std::string> overlay;
        auto wrap = [&](std::string_view text) { wrap_lines(text, width, 256, overlay); };
        auto title = "xchplot2  " + frame.title;
        auto state = printable(frame.state, width / 2);
        if (state.empty() || width < 30) cells({{pad, title, banner}}, banner);
        else cells({{pad, title, banner}, {right(state, pad + 12), state, banner}}, banner);
        std::array<std::string, DashboardFrame::count> labels;
        std::vector<Cell> tabs;
        unsigned column = pad;
        auto name = [&](size_t i) { return worker_view_ ? worker_views[i] : views[i]; };
        for (size_t i = 0; i < pages; ++i)
        {
            auto& label = labels[i];
            label = " " + std::to_string(i + 1) + " ";
            if (i == tab_ && !color) label += '[';
            label += name(i);
            if (i == tab_ && !color) label += ']';
            label += ' ';
            tabs.push_back({column, label, i == tab_ ? selected : muted});
            column += unsigned(label.size()) + 1;
        }
        if (column <= width + 1) paint_cells(tabs, plain);
        else cells({{pad, labels[tab_], selected}, {pad + unsigned(labels[tab_].size()) + 2, "Tab to change view", muted}});
        displayed_pairing_.clear();
        bool const operations = view == DashboardFrame::overview && !filtering_ && filters_[tab_].empty() &&
            !frame.metrics.front().value.empty() && height >= 8;
        bool const fill_home = operations && frame.role == DashboardFrame::Role::fill;
        if (!help_ && !details_)
        {
            if (operations)
            {
                bool const spacious = height >= 26;
                if (height >= 18) line("");
                if (height >= 14) section(worker_view_ ? "WORKER ACTIVITY" : "FILL PROGRESS",
                    width >= 56 ? compact(frame.summary, inside - 19) : "");
                if (spacious) line("");
                auto const& m = frame.metrics;
                if (width >= 64)
                {
                    unsigned const b = pad + inside * 4 / 10, c = pad + inside * 7 / 10;
                    cells({{pad, m[0].value, muted}, {b, m[1].value, muted}, {c, m[2].value, muted}});
                    cells({{pad, m[0].detail, heading}, {b, m[1].detail, heading}, {c, m[2].detail, heading}});
                }
                else
                    for (auto const& metric : m) if (!metric.value.empty())
                        cells({{pad, metric.value, muted}, {std::max(width / 2, pad + unsigned(metric.value.size()) + 1), metric.detail, emphasis}});
                auto const& progress = frame.progress ? frame.progress : frame.member_limit_progress;
                if (progress && progress->second && height >= 12 && width >= 24)
                {
                    auto const [done, total] = *progress;
                    long double ratio = static_cast<long double>(std::min(done, total)) / total;
                    unsigned const completed = unsigned(ratio * inside);
                    std::string bar_done(completed, color ? ' ' : '#'), bar_left(inside - completed, color ? ' ' : '-');
                    if (spacious) line("");
                    cells({{pad, bar_done, filled}, {pad + completed, bar_left, track}});
                    auto pct = std::to_string(unsigned(ratio * 100)) + (frame.progress ? "% complete" : "% of member limit");
                    auto elapsed = frame.elapsed_seconds ? dashboard_clock(*frame.elapsed_seconds) + " elapsed" : std::string{};
                    cells({{pad, elapsed, muted}, {right(pct, pad), pct, muted}});
                }
                else if (frame.elapsed_seconds && height >= 16)
                    cells({{pad, dashboard_clock(*frame.elapsed_seconds) + " elapsed", muted}});
                if (height >= 16 && !frame.panels[0].heading.empty())
                {
                    auto const& a = frame.panels[0]; auto const& b = frame.panels[1];
                    if (height >= 21) line("");
                    if (width >= 68)
                    {
                        auto const gap = width >= 100 ? 4u : 2u, half = (inside - gap) / 2, split = pad + half + gap;
                        cells({{pad, a.heading, heading}, {split, b.heading, heading}});
                        auto divider = std::string(half, '-');
                        cells({{pad, divider, rule}, {split, divider, rule}});
                        auto value = [&](DashboardFrame::Row const& r, unsigned columns) {
                            auto label = printable(r.value, columns / 2);
                            return compact(r.detail, columns - unsigned(label.size()) - 1);
                        };
                        for (size_t i = 0; i < a.rows.size(); ++i)
                        {
                            auto const& left = a.rows[i]; auto const& right_row = b.rows[i];
                            if (left.value.empty() && right_row.value.empty()) continue;
                            auto lv = value(left, half), rv = value(right_row, width - pad - split);
                            cells({{pad, left.value, muted}, {pad + half - unsigned(lv.size()), lv, emphasis},
                                {split, right_row.value, muted}, {width - pad - unsigned(rv.size()), rv, emphasis}});
                        }
                    }
                    else for (auto const& panel : frame.panels) if (!panel.heading.empty() && used + 3 < height)
                    {
                        section(panel.heading);
                        for (auto const& r : panel.rows) if (!r.value.empty() && used + 3 < height)
                        {
                            auto val = compact(r.detail, inside - std::min<unsigned>(inside / 2, unsigned(r.value.size())) - 1);
                            cells({{pad, r.value, muted}, {right(val, pad + 1), val, emphasis}});
                        }
                    }
                }
            }
            else if (view == DashboardFrame::overview && !frame.summary.empty()) line(frame.summary, emphasis);
            auto const& path = last_path_.empty() ? frame.latest_output : last_path_;
            if (view == DashboardFrame::overview && !path.empty() && used + 2 < height)
            {
                constexpr unsigned label_width = 16;
                if (height >= 22 && used + 3 < height) line("");
                std::string_view output(path);
                auto slash = output.find_last_of("/\\");
                if (slash != output.npos) output.remove_prefix(slash + 1);
                auto shortened = compact(output, inside > label_width ? std::min(inside - label_width, 72u) : 1u);
                cells({{pad, "> Latest output", selected}, {pad + label_width, shortened, selected}}, selected);
            }
            if (operations && worker_view_ && used + 3 < height) { line(""); section("RECENT ACTIVITY"); }
            if (fill_home && height >= 30 && width >= 64 && !frame.rows[DashboardFrame::stages].empty())
            {
                line("");
                section("WORK STAGES", "6  Stages");
                unsigned const next = pad + std::min(inside / 3, 22u);
                auto const& stages = frame.rows[DashboardFrame::stages];
                for (auto const& step : std::span(stages).first(std::min<size_t>(3, stages.size())))
                    cells({{pad, step.value, muted}, {next, compact(step.detail, width - pad - next), plain}});
            }
            if (view != DashboardFrame::overview)
            {
                constexpr std::array titles{"", "Hardware and storage", "Compute workers", "Construction decisions", "Farm ledger", "Work stages"};
                if (height >= 16) line("");
                std::string context;
                auto const total = frame.rows[view].size() + (view == DashboardFrame::farm ? frame.ledger.size() : 0);
                if (total > height / 2 && filters_[tab_].empty())
                    context = "Row " + std::to_string(std::min(row_, total - 1) + 1) + " of " + std::to_string(total);
                else if (view == DashboardFrame::farm && !frame.ledger.empty())
                {
                    auto drives = frame.ledger.size() + frame.omitted_destinations;
                    context = std::to_string(drives) + (drives == 1 ? " destination" : " destinations");
                }
                if (frame.elapsed_seconds && (context.empty() || width >= 72))
                    context += (context.empty() ? "" : "   ") + dashboard_clock(*frame.elapsed_seconds) + " elapsed";
                section(worker_view_ ? "Worker activity" : titles[view], context);
                if (height >= 20) line("");
            }
            if (!attached && !pairings_.empty()) line(std::to_string(pairings_.size()) + " pending compute pairing   a Review");
            if (frame.omitted[view]) line(std::to_string(frame.omitted[view]) + " additional rows beyond this view");
        }
        if (help_ && !adding_)
        {
            section("Dashboard help");
            wrap(worker_view_ ? "1 Operations   2 Activity" :
                "1 Operations   2 Resources   3 Workers   4 Decisions   5 Farm   6 Stages");
            wrap("Tab / Right / Left    Switch views");
            wrap("Up / Down or j/k      Select a row or scroll its details");
            wrap("Enter                 Show the full row and its action");
            wrap("/                     Find text in names, paths and details");
            wrap("Enter applies a filter. Esc cancels an edit. Use / then Enter to show all rows.");
            if (!worker_view_) wrap(can_change_pool_ && !attached ? "a                     Select plotting pools or review workers" :
                "a                     Worker and pairing instructions");
            wrap("Esc                   Return from details or help");
            wrap(attached ? "q or Ctrl-C           Close this observer" : worker_view_ ?
                "q returns to ordinary worker output. Ctrl-C stops lending." : "q returns to progress. Ctrl-C stops plotting.");
        }
        else if (help_ && chosen_pool_ && !attached)
        {
            wrap(chosen_pool_->name + "  " + chosen_pool_->policy);
            wrap(chosen_pool_->can_join ? "Run on the worker" : "Run on an enrolled worker");
            wrap("xchplot2 compute join --pool " + chosen_pool_->id);
            if (!chosen_pool_->can_join) wrap("For a new worker, get a private invitation from this pool and run xchplot2 compute join FILE.");
            if (can_change_pool_ && (chosen_pool_->selectable() || chosen_pool_->plotting_source))
            {
                if (chosen_pool_->fill_only)
                    wrap(chosen_pool_->plotting_source ? "s Stop using this pool for ordinary fills" : "s Use this pool for all plotting jobs");
                else wrap(chosen_pool_->plotting_source ? "s Stop using this pool for plotting" : "s Use this pool for plotting");
            }
            else if (!chosen_pool_->enrolled && !chosen_pool_->can_join)
                wrap("For plotting, enroll with compute plotting add-pool --invitation FILE.");
            else if (!chosen_pool_->plotting_source)
                wrap("To use this pool for plotting, run xchplot2 compute plotting add-pool " + chosen_pool_->id);
            if (!pool_action_status_.empty()) wrap(pool_action_status_);
            wrap("b Browse pools   Enter Back");
        }
        else if (help_)
        {
            if (!attached && !pool_action_status_.empty()) wrap(pool_action_status_);
            if (!attached && pool_browser_available_) wrap("b Browse compute pools");
            if (!attached && !broker_policy_.empty()) wrap("Broker enrollment: " + broker_policy_ + "   p Change");
            if (!attached && choosing_policy_)
            {
                wrap("Choose the minimum for new enrollments. A machine can require a stricter policy.");
                wrap("o Open: automatically admit machines that choose open.");
                wrap("a Approve: review each machine on the broker.");
                wrap("c Code: enter the requesting machine's code.");
                wrap("i Invite: use a private invitation file.");
            }
            else if (!attached && pairing_authority_ && !pairings_.empty())
            {
                auto id = review_pairing_.empty() ? selected_pairing_ : review_pairing_;
                auto selected = std::find_if(pairings_.begin(), pairings_.end(), [&](auto const& p) { return p.id == id; });
                if (selected == pairings_.end())
                {
                    review_pairing_.clear();
                    selected = pairings_.begin();
                }
                selected_pairing_ = displayed_pairing_ = selected->id;
                wrap(selected->name + "  (" + selected->purpose + ")");
                wrap("Request " + selected->reference + "   " + std::to_string(selected - pairings_.begin() + 1) + " of " + std::to_string(pairings_.size()));
                if (!review_pairing_.empty())
                {
                    if (declining_) wrap("Decline this request?");
                    else if (!needs_code_) wrap("Approve this machine?");
                    else
                    {
                        wrap("Enter the pairing code shown on the requesting machine");
                        std::string code;
                        for (auto c : entered_code_) { if (code.size() == 4 || code.size() == 9 || code.size() == 14) code += '-'; code += c; }
                        wrap("Code  " + code + "_");
                    }
                }
                else wrap(selected->needs_code ? "Use the code from the requesting machine to approve it." : "Press Enter to review this machine.");
            }
            else if (frame.sharing == DashboardFrame::Sharing::local)
            {
                wrap("This job uses local compute.");
                if (can_change_pool_ && !attached) wrap("Browse pools to select workers for plotting on this host.");
                else wrap("An ordinary fill can advertise a pool while plotting. Use xchplot2 compute create for a persistent broker.");
            }
            else
            {
                review_pairing_.clear();
                wrap("Add a worker during plotting");
                if (broker_policy_ == "invite") wrap("Create a private invitation with xchplot2 compute invite FILE --name NAME. On the worker run xchplot2 compute join FILE.");
                else wrap("On the worker run xchplot2 compute join for this session, or xchplot2 compute join --background to keep lending at login.");
                if (pairing_authority_ && !attached) wrap("Machines that need approval appear here.");
                else wrap("The broker can review pending machines with xchplot2 compute approve.");
                wrap("Open Workers to see registration and delivery.");
            }
            if (!attached && !pairing_status_.empty()) wrap(pairing_status_);
        }
        else if (fill_home)
        {
            if (details_)
            {
                section("Run details");
                auto const& last = last_path_.empty() ? frame.latest_output : last_path_;
                if (!last.empty()) { wrap("Latest output"); wrap(last); }
                for (auto const& item : frame.rows[DashboardFrame::overview])
                {
                    wrap(item.value);
                    if (!item.detail.empty()) wrap(item.detail);
                }
            }
        }
        else
        {
            auto const& query = filters_[tab_];
            enum class Band { observations, drives, farm_service, live, activity };
            struct Item { DashboardFrame::Row const* row; DashboardFrame::Ledger const* drive; Band band; };
            std::vector<Item> items;
            std::vector<DashboardFrame::Row> destinations;
            auto matches = [&](std::string const& value) {
                auto folded = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : int(c); };
                return std::search(value.begin(), value.end(), query.begin(), query.end(),
                                   [&](char x, char y) { return folded(x) == folded(y); }) != value.end();
            };
            auto add = [&](DashboardFrame::Row const& item, Band band, DashboardFrame::Ledger const* drive = nullptr) {
                if (query.empty() || matches(item.value) || matches(item.detail)) items.push_back({&item, drive, band});
            };
            auto number = [](std::optional<uint64_t> n) { return n ? std::to_string(*n) : std::string("-"); };
            auto groups = [&](std::optional<uint64_t> files, std::optional<uint64_t> members) {
                if (!files && !members) return std::string("Unobserved");
                return number(files) + (files == 1 ? " group / " : " groups / ") +
                    number(members) + (members == 1 ? " member" : " members");
            };
            if (view == DashboardFrame::farm)
            {
                destinations.reserve(frame.ledger.size());
                for (auto const& d : frame.ledger)
                {
                    std::string counts = d.inspected ? "Present  " : "Saved  ";
                    counts += groups(d.files, d.members) + ". Missing  " + groups(d.missing_files, d.missing_members) +
                        ". Planned  " + groups(d.planned_files, d.planned_members) + ".";
                    destinations.push_back({d.path + "   " + d.state, std::move(counts)});
                    add(destinations.back(), Band::drives, &d);
                }
                if (frame.omitted_destinations && !details_)
                    line(std::to_string(frame.omitted_destinations) + " further destinations", muted);
            }
            size_t index = 0;
            for (auto const& item : frame.rows[view])
            {
                Band band = Band::observations;
                if (view == DashboardFrame::farm) band = Band::farm_service;
                if (view == DashboardFrame::stages && frame.activity_start)
                    band = index < *frame.activity_start ? Band::live : Band::activity;
                add(item, band);
                ++index;
            }
            if (filtering_ || !query.empty())
            {
                auto const matches = details_ ? std::string{} :
                    std::to_string(items.size()) + (items.size() == 1 ? " match" : " matches");
                section("Filter  " + query + (filtering_ ? "_" : ""), matches);
            }
            row_ = items.empty() ? 0 : std::min(row_, items.size() - 1);
            // The open row is the one the operator saw, even when new events
            // prepend to the live list or the selected worker disappears.
            if (!details_ || !selected_details_)
            {
                if (items.empty()) selected_details_.reset();
                else
                {
                    auto const& item = items[row_];
                    selected_details_.emplace(RowDetails{{item.drive ? item.drive->path : item.row->value, item.row->detail},
                        item.drive ? std::optional(item.drive->state) : std::nullopt, tab_, row_, items.size()});
                }
            }
            if (details_ && selected_details_)
            {
                auto const& opened = *selected_details_;
                section(opened.drive_state ? "Destination details" : "Row details",
                    std::to_string(opened.row + 1) + " of " + std::to_string(opened.count));
                wrap(opened.text.value);
                if (opened.drive_state) wrap("State  " + *opened.drive_state);
                if (!opened.text.detail.empty()) wrap(opened.text.detail);
            }
            else if (items.empty())
            {
                if (!query.empty()) line("No matching rows");
                else
                {
                    constexpr std::array empty{"", "No resource readings available", "No worker observations available",
                        "Waiting for a construction decision", "No destination observations available", "No work stages observed"};
                    line(worker_view_ ? "Waiting for worker activity" : empty[view], muted);
                }
            }
            else
            {
                auto const& current = items[row_];
                bool const spacious = height >= 17 && width >= 56 && !filtering_ && query.empty();
                auto cards = [&](std::span<DashboardFrame::Row const> data, std::optional<size_t> first_row) {
                    unsigned const span = inside / unsigned(data.size());
                    std::vector<std::string> labels;
                    std::vector<std::vector<std::string>> readings(data.size());
                    for (size_t i = 0; i < data.size(); ++i)
                    {
                        labels.push_back((first_row && row_ == *first_row + i ? "> " : "") + data[i].value);
                        wrap_lines(data[i].detail, span - 2, 4, readings[i]);
                        if (readings[i].size() == 4)
                        {
                            readings[i].resize(3);
                            readings[i].back() = excerpt(readings[i].back() + "...", span - 2);
                        }
                    }
                    size_t depth = 1;
                    for (auto const& reading : readings) depth = std::max(depth, reading.size());
                    for (size_t y = 0; y <= depth; ++y)
                    {
                        std::vector<Cell> columns;
                        for (size_t i = 0; i < data.size(); ++i)
                        {
                            auto text = !y ? std::string_view(labels[i]) : y <= readings[i].size() ?
                                std::string_view(readings[i][y - 1]) : std::string_view{};
                            columns.push_back({pad + unsigned(i) * span, text, y ? panel_value : keys_color});
                        }
                        paint_cells(columns, keys_color);
                    }
                };
                size_t card_count = 0;
                if (spacious && view == DashboardFrame::farm && !frame.ledger.empty())
                {
                    auto const& d = current.drive ? *current.drive : frame.ledger.front();
                    auto const path = compact(d.path, inside);
                    cells({{pad, path, emphasis}});
                    std::array<DashboardFrame::Row, 3> values{{
                        {d.inspected ? "On disk" : "Saved progress", groups(d.files, d.members)},
                        {"Missing", groups(d.missing_files, d.missing_members)},
                        {"Planned", groups(d.planned_files, d.planned_members)}}};
                    cards(values, {});
                    line("");
                }
                if (spacious && view == DashboardFrame::stages && frame.activity_start && *frame.activity_start)
                {
                    card_count = std::min({size_t(*frame.activity_start), items.size(), size_t(4)});
                    if (card_count)
                    {
                        size_t const per_row = inside >= 104 ? 4 : 2;
                        for (size_t i = 0; i < card_count; i += per_row)
                            cards(std::span(frame.rows[view]).subspan(i, std::min(per_row, card_count - i)), i);
                        line("");
                    }
                }
                bool const facts = view == DashboardFrame::resources || view == DashboardFrame::workers || view == DashboardFrame::decisions;
                bool const sidebar = facts && width >= 110 && height >= 14;
                unsigned const left = sidebar ? (width * 63 / 100) : width;
                unsigned const reading_col = left >= 56 ? pad + (left - 2 * pad) * 40 / 100 : pad + (left - 2 * pad) / 2;
                std::vector<std::string> detail_lines;
                size_t detail_value_end = 0;
                if (sidebar)
                {
                    unsigned const columns = width - left - pad - 3;
                    wrap_lines(current.row->value, columns, height, detail_lines);
                    detail_value_end = detail_lines.size();
                    if (!current.row->detail.empty())
                    {
                        detail_lines.emplace_back();
                        wrap_lines(current.row->detail, columns, height, detail_lines);
                    }
                }
                unsigned const top = used;
                auto table_line = [&](std::initializer_list<Cell> body, bool focused = false) {
                    std::vector<Cell> columns(body);
                    if (sidebar)
                    {
                        unsigned const y = used - top;
                        columns.push_back({left, color ? "" : "|", rule});
                        if (y == 0) columns.push_back({left + 3, "Selection details", panel_value});
                        else if (y - 1 < detail_lines.size()) columns.push_back({left + 3, detail_lines[y - 1],
                            y - 1 < detail_value_end ? panel_value : keys_color});
                    }
                    paint_cells(columns, plain, focused ? left : 0, sidebar ? left + 1 : 0);
                };
                auto drive_line = [&](DashboardFrame::Ledger const* d, bool focused) {
                    bool const wide = width >= 104;
                    unsigned const state_col = wide ? width / 3 : width * 4 / 10;
                    auto const tone = !d ? heading : focused ? selected : plain;
                    auto const path = d ? (focused ? "> " : "  ") + compact(d->path, state_col - pad - 3) : "Destination";
                    auto const state = d ? d->state : "State";
                    auto const files = d ? number(d->files) : "Groups";
                    auto const missing = d ? number(d->missing_files) : "Missing";
                    auto const missing_tone = d && d->missing_files.value_or(0) && !focused ? attention : tone;
                    std::string_view basis = "Basis";
                    if (d) basis = d->inspected ? "Disk" : (d->files || d->members) ? "Saved" :
                        (d->planned_files || d->planned_members) ? "Plan" : "-";
                    if (wide)
                        table_line({{pad, path, tone}, {state_col, state, tone}, {width * 53 / 100, files, tone},
                            {width * 63 / 100, d ? number(d->members) : "Members", tone}, {width * 74 / 100, missing, missing_tone},
                            {width * 84 / 100, d ? number(d->planned_files) : "Planned", tone}, {width * 94 / 100, basis, tone}}, focused);
                    else
                        table_line({{pad, path, tone}, {state_col, state, tone}, {width * 7 / 10, files, tone},
                            {width * 8 / 10, missing, missing_tone}, {width * 9 / 10, basis, tone}}, focused);
                };
                auto table_head = [&](Band band) {
                    if (band == Band::drives && width >= 70) { drive_line(nullptr, false); return; }
                    std::string_view label = views[view], reading = "Observation";
                    if (view == DashboardFrame::resources) { label = "Resource"; reading = "Reading or limit"; }
                    else if (view == DashboardFrame::workers) { label = "Worker / pool"; reading = "Availability and work"; }
                    else if (view == DashboardFrame::decisions) { label = "Decision"; reading = "Reason or next action"; }
                    else if (band == Band::drives) { label = "Destination"; reading = "State"; }
                    else if (band == Band::farm_service) { label = "Farm observations"; reading = "Reader / lookup status"; }
                    else if (band == Band::activity) { label = "Recent activity"; reading = "Newest first"; }
                    else if (view == DashboardFrame::stages) label = worker_view_ ? "Activity" : "Stage";
                    table_line({{pad, label, heading}, {reading_col, reading, heading}});
                };
                struct ListLine { size_t item; bool header; };
                std::vector<ListLine> entries;
                size_t selected_line = 0;
                for (size_t i = card_count; i < items.size(); ++i)
                {
                    if (view != DashboardFrame::overview && (i == card_count || items[i - 1].band != items[i].band))
                        entries.push_back({i, true});
                    if (row_ == i) selected_line = entries.size();
                    entries.push_back({i, false});
                }
                bool const preview = !sidebar && facts && height >= 17 && width >= 33 && !current.row->detail.empty();
                unsigned const footer_rows = preview ? 5 : 1;
                unsigned const room = height > used + footer_rows ? height - used - footer_rows : 0;
                size_t const first = room && selected_line >= room ? selected_line - room + 1 : 0;
                for (size_t n = first; n < entries.size() && used - top < room; ++n)
                {
                    auto const [i, header] = entries[n];
                    if (header) { table_head(items[i].band); continue; }
                    auto const& item = *items[i].row;
                    auto const* d = items[i].drive;
                    bool const focused = row_ == i;
                    auto const prefix = focused ? "> " : "  ";
                    Tone const tone = focused ? selected : plain;
                    if (d && width >= 70) drive_line(d, focused);
                    else if (view == DashboardFrame::overview && !(operations && worker_view_))
                        table_line({{pad, prefix + item.value, tone}}, focused);
                    else if (item.detail.empty() && !d)
                        table_line({{pad, prefix + compact(item.value, left - pad - std::min(2u, left - pad)), tone}}, focused);
                    else
                    {
                        auto const label = compact(d ? d->path : item.value, reading_col > pad + 3 ? reading_col - pad - 3 : 1);
                        auto const reading = excerpt(d ? d->state : item.detail, left - reading_col - pad);
                        table_line({{pad, prefix + label, tone}, {reading_col, reading, focused ? selected : muted}}, focused);
                    }
                }
                while (sidebar && used + 1 < height && used - top < detail_lines.size() + 1) table_line({});
                if (preview && used + 3 < height)
                {
                    line("");
                    section("Selection details", "Enter  Full text");
                    wrap_lines(current.row->detail, inside, std::min(3u, height - used - 1), detail_lines);
                    for (auto const& s : detail_lines) cells({{pad, s, muted}});
                }
                if (card_count && card_count == items.size() && used + 2 < height)
                    cells({{pad, worker_view_ ? "Waiting for worker activity" : "No recent activity", muted}});
            }
        }
        if (help_ || details_)
        {
            auto room = height > used + 1 ? height - used - 1 : 0;
            scroll_ = std::min(scroll_, overlay.size() > room ? overlay.size() - room : 0);
            for (size_t i = scroll_; i < overlay.size() && used + 1 < height; ++i)
                line(overlay[i]);
            if (input_ && help_ && adding_ && choosing_policy_) footer("o Open  a Approve  c Code  i Invite  Other key Back");
            else if (input_ && help_ && adding_ && !displayed_pairing_.empty())
                footer(review_pairing_.empty() ? "Up/Down Select  Enter Approve  d Decline  a Back" :
                     declining_ ? "y Decline  Other key Back" : !needs_code_ ? "y Approve  Other key Back" : "Enter Submit  Ctrl-U Clear  Ctrl-G Back");
            else if (input_) navigation_footer({"Up/Down Scroll  Enter Back  Esc Back", "Enter Back", "Esc Back"});
        }
        else if (filtering_)
            footer(width >= 35 ? "Enter Apply  Esc Cancel  Ctrl-U Clear" : "Enter Apply  Esc Cancel");
        else if (input_ && worker_view_)
            navigation_footer({"1 Operations  2 Activity  Enter Details  / Filter  ? Help", "Tab Views  Enter Details  / Filter  ? Help", "/ Filter  ? Help", "? Help"});
        else if (input_ && fill_home)
            navigation_footer({"1-6 Views  Enter Run details  / Filter  a Add worker  ? Help", "Tab Views  Enter Details  ? Help", "? Help"});
        else if (input_)
            navigation_footer({"1-6 Views  Arrows Browse  Enter Details  / Filter  a Add  ? Help",
                "Tab Views  / Filter  a Add  ? Help", "Tab Views  ? Help", "? Help"});
        present(std::move(lines));
    }
};
} // namespace group_grow
