#pragma once
#include "host/ComputeIdentity.hpp"
#include "host/ComputePoolChoice.hpp"
#include "host/GroupOptions.hpp"
#include <chrono>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

namespace group_grow { struct WorkerConfig; class WorkerService; class CodecScheduler; }
namespace group_grow::pool { class ComputeDiscovery; }
namespace pos2gpu
{
struct PendingPoolPairing
{
    group_grow::pool::PairingRequest request;
    group_grow::pool::Endpoint broker;
};
class PoolPairings
{
public:
    PoolPairings(group_grow::pool::PoolIdentity identity, std::vector<group_grow::pool::Endpoint> direct, bool browse);
    ~PoolPairings();
    std::vector<PendingPoolPairing> pending(std::chrono::steady_clock::time_point deadline);
    void decide(PendingPoolPairing const&, bool approve, std::string_view code);
    group_grow::pool::PairingPolicy broker_policy() const;
    void set_broker_policy(group_grow::pool::PairingPolicy);
    static std::jthread serve_relays(group_grow::pool::PoolIdentity const&,
        std::shared_ptr<group_grow::pool::ComputeDiscovery>, std::vector<group_grow::pool::Endpoint> direct = {});
    bool browsing() const;
    std::string const& diagnostic() const;
private:
    void decide(PendingPoolPairing const&, bool, std::string_view, group_grow::pool::PairingPolicy);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
// Reuse the same saved routes and discovery policy in a running job and in
// read-only status. Each route carries the credentials for its own authority.
class AdditionalPlottingPools
{
public:
    enum class Use { Plotting, JobInspection, ComputeStatus };
    explicit AdditionalPlottingPools(std::filesystem::path directory, Use = Use::Plotting, bool include_fill_source = true);
    ~AdditionalPlottingPools();
    std::vector<group_grow::pool::OwnerBrokerRoute> brokers(std::vector<group_grow::pool::OwnerBrokerRoute>* direct_workers = nullptr);
    std::vector<group_grow::pool::OwnerBrokerRoute> plotting_brokers(group_grow::pool::Endpoint const& primary_endpoint = {},
        bool host_broker = false, group_grow::pool::PoolIdentity const* initial = nullptr,
        group_grow::pool::ComputeDiscovery const* discovery = nullptr);
    std::optional<group_grow::pool::PoolIdentity> const& primary() const;
    std::vector<group_grow::pool::PoolIdentity> const& members() const;
    std::vector<group_grow::pool::PoolEnrollmentIssue> const& issues() const;
    bool browsing() const;
    group_grow::pool::ComputeDiscovery const* cached_browser(group_grow::pool::PoolIdentity const&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
bool pinned_compute_broker(GroupOptions const&);
bool include_fill_pool(GroupOptions const&);
bool optional_fill_pool(GroupOptions const&);
struct PlottingSelectionStamp
{
    std::filesystem::file_time_type directory;
    std::optional<std::filesystem::file_time_type> profile;
    bool operator==(PlottingSelectionStamp const&) const = default;
};
std::optional<PlottingSelectionStamp> plotting_selection_stamp(std::filesystem::path const& directory);
// A fill can retain its own selected primary broker between construction attempts.
std::string selected_fill_broker_pool(GroupOptions const&);
bool open_fill_pool(GroupOptions const&, std::filesystem::path const&);
// Read-only construction of the same finalized offer used by the backend.
// Saved membership, broker transport limits and default resources are resolved;
// no listener, worker, discovery service or GPU executor is started.
group_grow::WorkerConfig make_group_compute_offer(GroupOptions const&,
    std::shared_ptr<group_grow::CodecScheduler> = {});
struct ComputeInspection
{
    struct Issue { std::string endpoint, reason; };
    struct Worker
    {
        std::string identity, instance, host, gpu_identity, admission;
        uint64_t cpus = 0, slots = 0, host_bytes = 0, gpu_bytes = 0, standing_host_bytes = 0;
        uint64_t logical_cpus = 0, total_host_bytes = 0, available_host_bytes = 0, total_gpu_bytes = 0, capabilities = 0, observed_at_unix_ms = 0;
        std::string gpu_recovery;
        bool registered = false, observed_directly = false;
        bool accepts_generation = false, accepts_codec = false;
    };
    struct Broker { std::string identity, host; };
    std::string status = "not-queried", reason, next_action, unknowns, discovery = "not-queried";
    std::string certificate_expires, authority_expires, service_lifecycle, local_worker_intent = "not-selected", local_worker_intent_action;
    std::string worker_pool_id;
    std::vector<Issue> issues;
    std::vector<Worker> worker_resources;
    std::vector<Broker> broker_resources;
    uint64_t observed_at_unix_ms = 0, brokers = 0, workers = 0, oldest_worker_registration_age_ms = 0;
    uint64_t registered_workers = 0, direct_workers = 0;
    uint64_t accepting_generation = 0, accepting_codec = 0, paused = 0, draining = 0, drained = 0, mixed_admission = 0, incompatible = 0;
    bool configured = false, checked = false, complete = true, blocking = false;
    bool certificate_expired = false, authority_expired = false;
};
// Bounded advisory inspection only: saved membership, selected broker routes,
// authenticated worker registrations and admission intent. No owner session,
// lease, service, saved-policy import or compute executor is created. The
// caller shares one deadline with any other live diagnostics.
ComputeInspection inspect_group_compute(GroupOptions const&, std::chrono::steady_clock::time_point deadline,
    std::string const& hosted_broker = {});
// Probe selected brokers off the construction path. A temporary owner requests
// capacity hints for the pending member shapes without acquiring a lease.
bool selected_plotting_worker_available(GroupOptions const&, std::set<std::pair<uint8_t, uint8_t>> shapes);
// A plotting job shares the machine's worker reservation even when it has no broker.
class PlottingWorkerIdentity
{
public:
    explicit PlottingWorkerIdentity(group_grow::pool::PoolIdentity const&);
    std::string const certificate;
    bool handoff_requested();
private:
    std::filesystem::path directory_;
    std::mutex mutex_;
    std::optional<std::filesystem::file_time_type> stamp_;
    std::chrono::steady_clock::time_point next_check_{}, handoff_until_{};
};
class ComputeSession
{
public:
    // Assigns the active broker and execution session to these options.
    explicit ComputeSession(GroupOptions&);
    ~ComputeSession();
    ComputeSession(ComputeSession const&) = delete;
    ComputeSession& operator=(ComputeSession const&) = delete;
    void offer_local(group_grow::WorkerConfig);
    std::shared_ptr<group_grow::WorkerService> local_worker() const;
    std::string const& pool_id() const;
    std::string broker_address() const;
    void attach_owner(GroupOptions&) const;
    std::vector<group_grow::pool::OwnerBrokerRoute> owner_brokers() const;
    // Snapshot the job's enrolled sources and existing announcements without opening a route.
    std::vector<group_grow::pool::JobPool> dashboard_pools() const;
    bool hosts_broker() const;
    std::unique_ptr<PoolPairings> pairing_authority() const;
    // Total partition, including service baseline, only while this session
    // owns the worker identity and its startup/live allocations.
    uint64_t owned_worker_bytes() const;
    static constexpr uint64_t memory_bytes = 128ULL << 20;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace pos2gpu
