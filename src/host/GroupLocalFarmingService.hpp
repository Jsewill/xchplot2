#pragma once
#include "host/GroupFarmFilterScope.hpp"
#include "host/GroupFarmFilterReader.hpp"
#include "host/GroupFarmFilterSchedule.hpp"
#include <exception>

namespace group_grow::farm
{
class FarmingLookupObserver
{
    mutable std::mutex mutex_;
    std::shared_ptr<FarmingFilterReader> reader_;
    FarmingFilterSchedule schedule_;
    uint64_t grant_ = 0;
    bool announced_ = false;
public:
    bool start(HarvesterAdapterOptions options, uint64_t available, bool background = true,
               std::shared_ptr<FarmingFilterScope const> scope = {})
    {
        std::lock_guard lock(mutex_);
        // Reuse the existing cap for a single local farming service; leave
        // room for a mount snapshot and counts per volume and filter position.
        auto const budget = std::min(available, farming_health_memory_bytes);
        if (options.executable.empty()) options.executable = profile_detail::find_chia_executable();
        reader_ = FarmingFilterReader::start(std::move(options), budget - budget / 16, background, std::move(scope));
        grant_ = reader_ ? budget : 0;
        return bool(reader_);
    }
    uint64_t memory_bytes() const { std::lock_guard lock(mutex_); return grant_; }
    void release()
    {
        std::lock_guard lock(mutex_);
        reader_.reset(); schedule_ = {}; grant_ = 0;
    }
    void observe(FarmingSignagePoint const& point) { std::lock_guard lock(mutex_); if (reader_) reader_->observe(point); }
    void invalidate() { std::lock_guard lock(mutex_); if (reader_) reader_->invalidate(); }
    void refresh_pending(std::stop_token stop, std::function<void()> const& poll = {})
    {
        std::shared_ptr<FarmingFilterReader> reader;
        { std::lock_guard lock(mutex_); reader = reader_; }
        if (reader) reader->refresh_pending(stop, poll);
    }
    void apply(DiskIoGovernor& governor, size_t source, uint64_t deadline, FarmingLogSampler::Clock::time_point now)
    {
        std::lock_guard lock(mutex_);
        try
        {
            if (reader_ && reader_->visit([&](auto const& anchor, auto plots, auto const& volumes) {
                    schedule_.update(governor, source, deadline, anchor, plots, grant_ / 16, volumes);
                }, now)) { announced_ = true; return; }
        }
        catch (std::exception const&) { reader_->invalidate(); }
        if (announced_)
        {
            governor.clear_farming_forecast(source);
            schedule_.clear(); announced_ = false;
        }
    }
};

class FarmingHealthMonitor
{
    using Clock = std::chrono::steady_clock;
    mutable std::mutex mutex_;
    bool healthy_ = false;
    std::exception_ptr contract_error_;
    Clock::time_point observed_{}, slow_until_{};
    std::jthread thread_;
public:
    FarmingHealthMonitor(HarvesterAdapterOptions options, NetworkProjection reviewed, uint8_t k, uint8_t strength,
        TargetServiceExpectation expected, FarmingLookupObserver* lookahead = nullptr,
        std::function<void(FarmingHealthMonitor&)> sample = {})
    {
        options.retirement = nullptr; options.revalidation = nullptr;
        // Health has its own CPU reservation. Leave the first inherited lane to foreground RPCs.
        options.background_health = true;
        options.limits.memory_bytes = farming_health_memory_bytes;
        options.limits.max_output_bytes = options.limits.memory_bytes / 64;
        thread_ = std::jthread([this, options = std::move(options), reviewed = std::move(reviewed), k, strength, lookahead,
            expected = std::move(expected), sample = std::move(sample)](std::stop_token stop) mutable
        {
            auto const cancelled = options.limits.cancelled;
            options.limits.cancelled = [stop, cancelled] { return stop.stop_requested() || (cancelled && cancelled()); };
            Clock::time_point retry_lookahead{}, next_sample{};
            auto poll = [&] {
                auto const now = Clock::now();
                if (!sample || now < next_sample) return;
                next_sample = now + farming_log_poll_interval;
                try { sample(*this); }
                catch (std::exception const&) {} // An unavailable log must not interrupt the required RPC health check.
            };
            auto health = options;
            health.limits.cancelled = [&] {
                if (options.limits.cancelled()) return true;
                poll(); return false;
            };
            while (!options.limits.cancelled())
            {
                bool healthy = false;
                std::exception_ptr contract_error;
                auto observe = [&](uint64_t cap) {
                    health.limits.memory_bytes = cap;
                    health.limits.max_output_bytes = cap / 64;
                    try { observe_farming_health(health, reviewed, k, strength, expected); return true; }
                    catch (profile_detail::IncompatiblePlotNft const&) { contract_error = std::current_exception(); return false; }
                    catch (std::exception const&) { return false; }
                };
                if (lookahead && (lookahead->memory_bytes() || Clock::now() >= retry_lookahead))
                {
                    healthy = observe(farming_health_memory_bytes / 2);
                    if (!healthy) lookahead->release(); // Give required health checks their entire original grant.
                    else if (!lookahead->memory_bytes())
                    {
                        try { lookahead->start(options, farming_health_memory_bytes, false); }
                        catch (std::exception const&) {}
                    }
                    if (!lookahead->memory_bytes()) retry_lookahead = Clock::now() + std::chrono::minutes(1);
                }
                if (!healthy && !contract_error && !options.limits.cancelled()) healthy = observe(farming_health_memory_bytes);
                // The replacement identity is immutable. Retrying a confirmed
                // mismatch as resource pressure would hide the remedy forever.
                if (contract_error) { std::lock_guard lock(mutex_); contract_error_ = contract_error; return; }
                { std::lock_guard lock(mutex_); healthy_ = healthy; observed_ = Clock::now(); }
                auto const next = Clock::now() + std::chrono::seconds(5);
                if (healthy && lookahead) lookahead->refresh_pending(stop, poll);
                while (!options.limits.cancelled() && Clock::now() < next)
                { poll(); std::this_thread::sleep_for(std::chrono::milliseconds(100)); }
            }
        });
    }
    void observe_latency(uint64_t elapsed_ns, uint64_t deadline_ns)
    {
        if (!deadline_ns || elapsed_ns < deadline_ns / 2) return;
        std::lock_guard lock(mutex_); slow_until_ = Clock::now() + std::chrono::seconds(30);
    }
    std::string reason() const
    {
        std::lock_guard lock(mutex_); auto const now = Clock::now();
        if (contract_error_) std::rethrow_exception(contract_error_);
        if (!healthy_ || now < observed_ || now - observed_ > std::chrono::seconds(40)) return "unavailable-farming-health";
        if (now < slow_until_) return "degraded-farming-response";
        return {};
    }
};

// An ordinary fill owner can observe its selected reader.
// The scheduler and every dashboard share these observations.
class LocalFarmingService
{
public:
    std::shared_ptr<DiskIoGovernor> const governor;
private:
    using Clock = FarmingLogSampler::Clock;
    std::vector<FarmingLogSampler> samplers_;
    uint64_t deadline_ns_;
    std::optional<size_t> local_reader_;
    FarmingLookupObserver lookahead_;
    std::jthread thread_;
    using Destinations = std::map<std::filesystem::path, size_t>;
    static std::shared_ptr<FarmingFilterScope const> automatic_scope(std::vector<StorageDevice>& scope,
        std::vector<std::string> const& directories, Destinations const& paths, std::span<StorageDevice const> destinations,
        uint64_t forecast_budget)
    {
        using Scope = FarmingFilterScope;
        Scope::Locations allowed;
        uint64_t room = forecast_budget - std::min(forecast_budget, Scope::initial_bytes());
        auto admit = [&](Scope::Location const& value) {
            auto const cost = Scope::location_bytes(value);
            if (cost > room) return;
#ifdef __linux__
            if (allowed.try_emplace(value).second) room -= cost;
#else
            if (allowed.insert(value).second) room -= cost;
#endif
        };
        // The owner has already inspected these exact output paths. This also
        // works on Windows without traversing drive mappings or reparse points.
        std::set<size_t> selected;
        for (auto const& [path, index] : paths)
            if (std::binary_search(directories.begin(), directories.end(), file_io::path_text(path)))
            {
                selected.insert(index);
#ifndef __linux__
                admit(path.native());
#endif
            }
#ifdef __linux__
        auto generation = Scope::watch_mounts();
        if (generation.fd >= 0 && (room || selected.size() < paths.size()) && !directories.empty())
        {
            // Bound temporary state within the sampler's existing parse workspace.
            constexpr size_t limit = FarmingLogSampler::memory_bytes / 2048;
            auto const until = Clock::now() + farming_log_poll_interval;
            std::set<uint64_t> readers;
            std::map<size_t, uint64_t> writers;
            std::map<uint64_t, std::string> mounts;
            for (auto const& [path, index] : paths)
            {
                if (writers.size() >= limit || Clock::now() >= until) break;
                if (auto id = farming_cached_directory_mount(path))
                {
                    writers.emplace(index, *id); mounts.try_emplace(*id);
                    if (selected.contains(index)) { readers.insert(*id); admit(*id); }
                }
            }
            for (auto const& name : directories)
            {
                if (readers.size() >= limit || Clock::now() >= until) break;
                if (auto id = farming_cached_directory_mount(file_io::native_path(name)))
                { readers.insert(*id); mounts.try_emplace(*id); }
            }
            std::set<size_t> detected;
            for (auto const& [index, id] : writers) if (readers.contains(id)) { detected.insert(index); admit(id); }
            if (!readers.empty() && (room || detected.size() < paths.size()) && Clock::now() < until)
            {
                // Bind mounts may have different IDs for the same filesystem;
                // separate partitions may use one disk. Inspect only kernel
                // mount and block metadata, never the configured filesystem.
                try {
                    std::ifstream table("/proc/self/mountinfo");
                    visit_farming_mounts(table, [&](auto id, auto, auto const& device, auto const&, auto const&, auto const&) {
                        if (auto i = mounts.find(id); i != mounts.end()) i->second = device;
                    }, [&] { require(Clock::now() < until, "automatic farm mount observation expired"); });
                    for (auto id : readers)
                    {
                        if (Clock::now() >= until) break;
                        auto const& device = mounts.at(id);
                        if (device.empty()) continue;
                        auto sys = std::filesystem::path("/sys/dev/block") / device;
                        if (!storage_detail::attribute(sys / "partition").empty()) sys /= "..";
                        auto const leaf = storage_detail::attribute(sys / "dev");
                        auto const nqn = storage_detail::attribute(sys / ".." / "subsysnqn");
                        auto const subsystem = nqn.empty() ? std::string{} : "nvme:" + nqn;
                        for (auto const& [path, index] : paths)
                        {
                            if (Clock::now() >= until) break;
                            auto writer = writers.find(index);
                            auto const& drives = destinations[index].drives;
                            if ((writer != writers.end() && mounts.at(writer->second) == device) ||
                                std::any_of(drives.begin(), drives.end(), [&](auto const& drive) {
                                    return !drive.empty() && (drive == leaf || drive == subsystem);
                                }))
                            { detected.insert(index); admit(id); }
                        }
                    }
                }
                catch (std::runtime_error const&) {} // Exact paths and confirmed mount IDs still apply.
            }
            Scope::identify_mounts(allowed, until);
            if (Scope::current(generation.fd)) selected.merge(detected);
            else allowed.clear();
        }
#endif
        for (auto index : selected)
        {
            auto const& device = destinations[index];
            if (std::none_of(scope.begin(), scope.end(), [&](auto const& saved)
                { return saved.filesystem == device.filesystem && saved.drives == device.drives; })) scope.push_back(device);
        }
        if (allowed.empty()) return {};
#ifdef __linux__
        return std::make_shared<Scope>(std::move(allowed), std::move(generation));
#else
        return std::make_shared<Scope>(std::move(allowed));
#endif
    }
    LocalFarmingService(std::vector<FarmingLogSampler> samplers, uint64_t deadline_ns, std::vector<DiskIoGovernor::FarmingScope> scopes)
        : governor(std::make_shared<DiskIoGovernor>(DiskIoGovernor::sample_device, 4096,
              DiskIoGovernor::Mode::observed_farm, std::move(scopes))), samplers_(std::move(samplers)), deadline_ns_(deadline_ns) {}
    bool sample()
    {
        bool seen = false;
        std::optional<FarmingServiceRecord> slowest;
        auto const now = Clock::now();
        auto const wall = std::chrono::system_clock::now();
        for (size_t i = 0; i < samplers_.size(); ++i)
        {
            bool const local = local_reader_ == i && lookahead_.memory_bytes();
            auto receive = [&](FarmingServiceRecord const& record) {
                governor->record_farming_service(record, deadline_ns_, i);
                if (local && record.gap) lookahead_.invalidate();
                seen |= record.log_seen;
                if (governor->scoped() || record.log_seen || record.gap || record.filter_pass) return;
                // A fast empty lookup cannot establish spare throughput.
                if ((record.counts_known && record.eligible) || (deadline_ns_ && record.response_ns >= deadline_ns_ / 2))
                    if (!slowest || record.response_ns >= slowest->response_ns) slowest = record;
            };
            if (local)
            {
                samplers_[i].sample(now, wall, receive, [&](auto const& point) { lookahead_.observe(point); });
                lookahead_.apply(*governor, i, deadline_ns_, now);
            }
            else samplers_[i].sample(now, wall, receive);
        }
        if (slowest) governor->observe_farming(slowest->response_ns, deadline_ns_, false, slowest->at);
        if (governor->scoped()) governor->refresh_farming_sources(now);
        return seen;
    }
public:
    std::filesystem::path const& local_log() const { return samplers_.front().path(); }
    static uint64_t memory_bound(size_t readers = 1) { return FarmingLogSampler::memory_bound(readers) + sizeof(LocalFarmingService); }
    uint64_t memory_bytes() const { return memory_bound(samplers_.size()) + lookahead_.memory_bytes(); }
    bool forecasting() const { return lookahead_.memory_bytes() != 0; }
    static std::unique_ptr<LocalFarmingService> start(std::optional<std::filesystem::path> const& local_root, uint64_t deadline_ns,
        uint64_t grant, std::vector<DiskIoGovernor::FarmingScope> scopes = {}, std::span<StorageDevice const> destinations = {},
        HarvesterAdapterOptions const* forecast_options = nullptr, Destinations const* automatic = nullptr) noexcept
    {
        try
        {
            bool const scoped = !scopes.empty() || automatic;
            auto const initial = memory_bound(scopes.size() + size_t(local_root.has_value())) + DiskIoGovernor::initial_memory_bytes();
            if (grant < initial) return {};
            std::shared_ptr<FarmingFilterScope const> inspection;
            std::optional<FarmingLogSampler> local;
            if (local_root)
            {
                HarvesterAdapterOptions options; options.root = profile_detail::chia_root(*local_root);
                std::vector<std::string> directories;
                local.emplace(options, true, scoped ? &directories : nullptr);
                if (local->path().empty() && (!scoped || automatic)) return {};
                if (local && scoped)
                {
                    auto source = std::find_if(scopes.begin(), scopes.end(), [&](auto const& s) { return s.log == local->path(); });
                    if (source == scopes.end()) source = scopes.insert(scopes.end(), {local->path(), {}});
                    if (automatic) inspection = automatic_scope(source->devices, directories, *automatic, destinations,
                        forecast_options ? std::min(grant - initial, farming_health_memory_bytes) : 0);
                    else for (auto const& name : directories)
                    {
                        auto path = file_io::native_path(name); std::error_code error;
                        if (!std::filesystem::is_directory(path, error)) continue;
                        StorageDevice device;
                        try { device = storage_device(path); }
                        catch (std::runtime_error const&) { continue; } // Other configured directories may still have proven coverage.
                        for (auto const& candidate : destinations)
                            if (DiskIoGovernor::shares_storage(device, candidate) &&
                                std::none_of(source->devices.begin(), source->devices.end(), [&](auto const& saved)
                                    { return saved.filesystem == candidate.filesystem && saved.drives == candidate.drives; }))
                                source->devices.push_back(candidate);
                    }
                    if (automatic && source->devices.empty()) return {};
                }
            }
            std::vector<FarmingLogSampler> samplers;
            std::optional<size_t> local_reader;
            if (scoped)
            {
                samplers.reserve(scopes.size());
                for (auto const& scope : scopes)
                {
                    if (local && local->path() == scope.log) { local_reader = samplers.size(); samplers.push_back(std::move(*local)); }
                    else samplers.emplace_back(scope.log);
                }
            }
            else if (local) { local_reader = 0; samplers.push_back(std::move(*local)); }
            if (samplers.empty()) return {};
            std::unique_ptr<LocalFarmingService> result(new LocalFarmingService(std::move(samplers), deadline_ns, std::move(scopes)));
            if (result->governor->memory_bytes() > grant - result->memory_bytes()) return {};
            if (!result->sample() && (!scoped || automatic)) return {};
            if (local_reader && forecast_options && (!automatic || inspection) && !result->samplers_[*local_reader].path().empty())
            {
                auto const spare = grant - result->memory_bytes() - result->governor->memory_bytes();
                try {
                    if (result->lookahead_.start(*forecast_options, spare, true, std::move(inspection))) result->local_reader_ = local_reader;
                }
                catch (std::exception const&) {} // Ordinary log monitoring retains its own grant.
            }
            result->thread_ = std::jthread([service = result.get()](std::stop_token stop)
            {
                try
                {
                    std::mutex mutex; std::condition_variable_any wake; std::unique_lock lock(mutex);
                    while (!stop.stop_requested())
                    {
                        wake.wait_for(lock, stop, farming_log_poll_interval, [] { return false; });
                        if (!stop.stop_requested()) service->sample();
                    }
                }
                catch (std::exception const&) {} // A lost observer expires from the governor.
            });
            return result;
        }
        catch (std::exception const&) { return {}; }
    }
};
} // namespace group_grow::farm
