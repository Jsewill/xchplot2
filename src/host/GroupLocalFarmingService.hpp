#pragma once
#include "host/GroupFarmFilterReader.hpp"
#include "host/GroupFarmFilterSchedule.hpp"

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
    bool start(HarvesterAdapterOptions options, uint64_t available, bool background = true)
    {
        std::lock_guard lock(mutex_);
        // Reuse the existing cap for a single local farming service; leave
        // room for a mount snapshot and counts per volume and filter position.
        auto const budget = std::min(available, farming_health_memory_bytes);
        if (options.executable.empty()) options.executable = profile_detail::find_chia_executable();
        reader_ = FarmingFilterReader::start(std::move(options), budget - budget / 16, background);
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
                auto observe = [&](uint64_t cap) {
                    health.limits.memory_bytes = cap;
                    health.limits.max_output_bytes = cap / 64;
                    try { observe_farming_health(health, reviewed, k, strength, expected); return true; }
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
                if (!healthy && !options.limits.cancelled()) healthy = observe(farming_health_memory_bytes);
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
        HarvesterAdapterOptions const* forecast_options = nullptr, bool matching_local_only = false) noexcept
    {
        try
        {
            bool const scoped = !scopes.empty() || matching_local_only;
            if (grant < memory_bound(scopes.size() + size_t(local_root.has_value())) + DiskIoGovernor::initial_memory_bytes()) return {};
            std::optional<FarmingLogSampler> local;
            if (local_root)
            {
                HarvesterAdapterOptions options; options.root = profile_detail::chia_root(*local_root);
                std::vector<std::string> directories;
                local.emplace(options, true, scoped ? &directories : nullptr);
                if (local->path().empty() && (!scoped || matching_local_only)) return {};
                if (local && scoped)
                {
                    auto source = std::find_if(scopes.begin(), scopes.end(), [&](auto const& s) { return s.log == local->path(); });
                    if (source == scopes.end()) source = scopes.insert(scopes.end(), {local->path(), {}});
                    for (auto const& name : directories)
                    {
                        auto path = file_io::native_path(name); std::error_code error;
                        if (!std::filesystem::is_directory(path, error)) continue;
                        StorageDevice device;
                        try { device = storage_device(path); }
                        catch (std::runtime_error const&) { continue; } // Other configured directories may still have proven coverage.
                        for (auto const& candidate : destinations)
                            if ((matching_local_only ? (device.filesystem == candidate.filesystem ||
                                    (!device.drives.empty() && !candidate.drives.empty() && storage_may_overlap(device, candidate))) :
                                    DiskIoGovernor::shares_storage(device, candidate)) &&
                                std::none_of(source->devices.begin(), source->devices.end(), [&](auto const& saved)
                                    { return saved.filesystem == candidate.filesystem && saved.drives == candidate.drives; }))
                                source->devices.push_back(candidate);
                    }
                    if (matching_local_only && source->devices.empty()) return {};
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
            if (!result->sample() && (!scoped || matching_local_only)) return {};
            if (local_reader && forecast_options && !result->samplers_[*local_reader].path().empty())
            {
                auto const spare = grant - result->memory_bytes() - result->governor->memory_bytes();
                try {
                    if (result->lookahead_.start(*forecast_options, spare)) result->local_reader_ = local_reader;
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
