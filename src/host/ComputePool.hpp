// Broker control plane. Bulk results travel directly from worker to owner.
#pragma once
#include "host/ComputeNetwork.hpp"
#include "host/PlotParameters.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace group_grow::pool
{
struct PairingRequest;
inline bool identifier(std::string_view value, size_t limit)
{
    return !value.empty() && value.size() <= limit &&
        value.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-") == value.npos;
}
inline bool printable_name(std::string_view value, size_t limit)
{
    return !value.empty() && value.size() <= limit &&
        std::all_of(value.begin(), value.end(), [](unsigned char c) { return c >= 32 && c != 127; });
}
inline bool valid_saved_interface(std::string_view name)
{
#ifdef _WIN32
    return printable_name(name, 256);
#else
    return identifier(name, 15);
#endif
}
inline constexpr uint32_t protocol_version = 8;
inline constexpr size_t max_retry_failures = 16;
inline constexpr uint32_t max_generation_batch_members = 8;
inline constexpr size_t max_generation_profiles = 512;
inline constexpr unsigned control_channel_limit = 4;
inline constexpr uint32_t default_max_codec_chunks = 1024;
inline constexpr uint64_t default_codec_task_bytes = uint64_t(64) << 20;
// A serialized codec window begins with its count. Each chunk then carries
// ordinal, old membership/blob length and contribution/new-member counts.
inline constexpr uint32_t codec_window_header_bytes = 4, codec_chunk_header_bytes = 18;
enum class FailureCode : uint8_t { UnsupportedResources = 1, RefusedBeforeBegin };
class WorkerRegistrationConflict : public std::runtime_error { using std::runtime_error::runtime_error; };
class CapacityReserved : public std::runtime_error { using std::runtime_error::runtime_error; };
class TaskTableFull : public std::runtime_error { using std::runtime_error::runtime_error; };
class UnsupportedResources : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
class StaleOwnerSession : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
class BrokerRestarted : public StaleOwnerSession
{
public:
    using StaleOwnerSession::StaleOwnerSession;
};
class StaleDelivery : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
class StaleLease : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
class LeaseWithdrawn : public StaleLease
{
public:
    using StaleLease::StaleLease;
};
enum class Kind : uint8_t { GenerateCpu = 1, GenerateGpu = 2, Pack = 3, GenerateAny = 4 };
inline constexpr uint32_t capability(Kind kind) { return 1u << uint8_t(kind); }
enum class GenerationOutput : uint8_t { Packed, Contributions, Fresh };
struct Resources
{
    // Generation requests may use zero for the selected worker's configured
    // generation policy. Concrete grants always carry positive CPU counts.
    uint32_t cpu_threads = 0, slots = 1;
    // Offers advertise active leasable budgets after fixed service overhead.
    // CPU/codec requests contain their conservative host bound. Generation
    // profiles refine the selected worker's exact conservative task demand.
    uint64_t host_bytes = 0, gpu_bytes = 0;
    bool operator==(Resources const&) const = default;
    uint32_t parallel_tasks(Resources const& demand) const
    {
        auto const lanes = slots / std::max(1u, demand.slots);
        auto count = std::min(lanes, cpu_threads / std::max(1u, demand.cpu_threads));
        if (demand.host_bytes) count = uint32_t(std::min<uint64_t>(count, host_bytes / demand.host_bytes));
        if (demand.gpu_bytes) count = uint32_t(std::min<uint64_t>(count, gpu_bytes / demand.gpu_bytes));
        return count;
    }
};
struct GenerationProfile
{
    Kind kind = Kind::GenerateGpu;
    uint8_t k = 18, strength = 2;
    uint32_t cpu_threads = 1;
    // Single member's dynamic peak, excluding retained service allocations
    // already removed from offer.capacity. Smaller thread grants retain this
    // conservative host allowance. Each extra member adds its incremental
    // peak, including any table memory it can reclaim from the singleton.
    Resources resources;
    uint64_t member_host_bytes = 0;
    uint32_t max_batch_members = 1;
    // A worker can retain its V8 pooled-k capability while this generation
    // profile temporarily requires a streaming tier.
    bool independent_unavailable = false;
    bool operator==(GenerationProfile const&) const = default;
};
struct CodecLimits
{
    uint32_t max_chunks = default_max_codec_chunks;
    uint64_t max_task_bytes = default_codec_task_bytes;
    bool operator==(CodecLimits const&) const = default;
};
enum class WorkerAdmission : uint8_t { Accepting = 1, Paused, Draining, Drained };
// Authenticated worker observations used by farm setup. The configured
// partition bounds this executor; hardware availability is a dated observation,
// not a reservation or evidence about another service's workload.
struct WorkerHardware
{
    std::string host, gpu_identity;
    Resources partition;
    uint32_t logical_cpus = 0;
    uint64_t total_host_bytes = 0, available_host_bytes = 0, total_gpu_bytes = 0, standing_host_bytes = 0, observed_at_unix_ms = 0;
    bool operator==(WorkerHardware const&) const = default;
};
std::string worker_diagnostic(std::string);
void write_worker_hardware(Writer&, WorkerHardware const&);
WorkerHardware read_worker_hardware(Reader&);
struct WorkerOffer
{
    std::string instance, compatibility;
    // Generation and codec contracts are negotiated independently. The
    // producer's source identity is retained as provenance, never eligibility.
    std::string codec_compatibility, producer_build;
    Endpoint endpoint;
    Resources capacity;
    uint64_t capacity_revision = 1;
    uint32_t generation_threads = 1, capabilities = 0;
    uint8_t min_k = pos2gpu::plot_format::smallest_k, max_k = pos2gpu::plot_format::largest_k;
    std::vector<GenerationProfile> generation_profiles;
    CodecLimits codec_limits;
    WorkerAdmission admission = WorkerAdmission::Accepting;
    WorkerHardware hardware;
    uint32_t independent_k_mask = 0;
    std::string gpu_recovery; // bounded authenticated device-loss diagnostic, optional on V8
};
struct Task
{
    std::string task_id, compatibility;
    uint64_t attempt = 1, sequence = 1;
    // Generation members or exact serialized codec input bytes. Normalizes
    // observed delivery cost and checks each codec worker's input bound.
    uint64_t work_units = 1;
    Kind kind = Kind::GenerateCpu;
    uint8_t k = 18, strength = 2;
    Resources resources;
    // Pack's exact serialized input chunk count and requested receive bound.
    // Generation tasks leave both zero. Retries preserve these fields.
    uint32_t chunk_count = 0;
    uint64_t max_output_bytes = 0;
    GenerationOutput generation_output = GenerationOutput::Packed;
    // Independently framed members share one generation slot and reuse its
    // singleton working set. This output contract is bound to the lease.
    bool independent_members = false;
    bool operator==(Task const&) const = default;
};
struct OwnerSession
{
    std::string owner_id, token, epoch;
    uint64_t generation = 0;
};
struct SlowTransferTiming
{
    // Full payload at the observed receive rate and time from Work to the first output.
    uint64_t whole_wire_ns = 0, startup_ns = 0;
};
struct Lease
{
    std::string token, epoch, owner_identity, owner_id, owner_session;
    // Authority is pinned to the authenticated TLS leaf, independently of its
    // restart epoch. A different enrolled broker cannot assert this identity.
    std::string broker_identity, broker_node_id;
    uint64_t owner_generation = 0;
    std::string worker_identity, worker_instance;
    Endpoint endpoint;
    // Concrete backend/resources may differ from the requested GenerateAny.
    Task task;
    unsigned ttl_ms = 0;
};
struct CapacityUpdate
{
    Resources capacity;
    uint64_t revision = 0;
    std::optional<std::vector<GenerationProfile>> generation_profiles = {};
    // A full worker snapshot can omit the profiles once this broker has
    // acknowledged the same revision for this worker instance.
    CapacityUpdate for_broker(uint64_t registered_revision) const
    {
        if (revision == registered_revision) return {capacity, revision, {}};
        return *this;
    }
};
struct DeliveryObservation
{
    // Owner time from worker selection to validated delivery.
    uint64_t elapsed_ns = 0, input_bytes = 0, output_bytes = 0;
    // Optimistic wire time for a validated remote packed GPU singleton.
    uint64_t wire_ns = 0;
};
void write_lease(Writer&, Lease const&);
Lease read_lease(Reader&);

struct ControlMetrics
{
    uint64_t requests = 0, connections = 0, reused = 0;
    uint64_t request_bytes = 0, response_bytes = 0, wait_ns = 0;
};
inline constexpr uint32_t max_status_page_size = 32;
enum class StatusSection : uint8_t { Workers = 1, Owners, Jobs };
enum class JobState : uint8_t { Queued = 1, Granted, Running, Cancelled, Finished, Expired };
enum class WaitReason : uint8_t
{
    None, NoWorkers, Incompatible, UnsupportedKind, UnsupportedParameters,
    RetryExcluded, CpuCapacity, HostCapacity, GpuCapacity, SlotCapacity,
    WorkerPaused, WorkerDraining, ResourcesReserved, FairQueue, OwnerCancelled,
    CpuReserved, HostReserved, GpuReserved, SlotReserved
};
char const* admission_name(WorkerAdmission);
char const* job_state_name(JobState);
char const* wait_reason_name(WaitReason);
// Keep the stable names in JSON and traces. Give a person looking at a
// queue the distinction between a temporary reservation and a hard limit.
char const* wait_reason_detail(WaitReason);
struct StatusRequest
{
    StatusSection section = StatusSection::Workers;
    uint64_t cursor = 0;
    uint32_t limit = max_status_page_size;
    bool performance = false;
};
struct BrokerWorkerStatus
{
    std::string identity, instance, compatibility;
    std::string codec_compatibility, producer_build;
    uint32_t capabilities = 0;
    Endpoint endpoint;
    Resources capacity, reserved{0, 0, 0, 0};
    WorkerAdmission admission = WorkerAdmission::Accepting;
    uint64_t seen_ms = 0;
    WorkerHardware hardware;
    std::string gpu_recovery;
};
struct BrokerOwnerStatus
{
    std::string identity, owner_id;
    uint64_t queued = 0, granted = 0, running = 0, cancelled = 0;
};
struct BrokerJobStatus
{
    // Broker-local diagnostic sequence, never a session or lease token.
    uint64_t id = 0;
    std::string owner_identity, owner_id, worker_identity, worker_instance;
    Kind kind = Kind::GenerateCpu;
    JobState state = JobState::Queued;
    WaitReason waiting = WaitReason::None;
    Resources resources;
    uint64_t attempt = 0, work_units = 0, age_ms = 0;
    uint8_t k = 0, strength = 0;
};
struct BrokerPerformance
{
    uint64_t ready = 0, held = 0, offered_slots = 0, reserved_slots = 0, open_slots = 0;
    // Only authenticated owner acknowledgements count. Members and codec
    // chunks are separate units, and a delivery does not imply publication.
    uint64_t members = 0, chunks = 0, output_bytes = 0, uptime_ms = 0;
};
struct BrokerStatusPage
{
    // Live pages may change between calls. next_cursor == 0 ends this section.
    StatusSection section = StatusSection::Workers;
    uint64_t next_cursor = 0, workers = 0, owners = 0, jobs = 0;
    uint64_t queued = 0, granted = 0, running = 0, cancelled = 0;
    std::string identity, host;
    std::vector<BrokerWorkerStatus> worker_records;
    std::vector<BrokerOwnerStatus> owner_records;
    std::vector<BrokerJobStatus> job_records;
    std::optional<BrokerPerformance> performance;
    std::optional<bool> pairing;
    std::string pairing_policy;
};
// Eligible singleton generation routes for this owner request. CPU and GPU
// figures on the same worker draw from the same partition. Like a capacity
// hint, this snapshot does not reserve any worker or change its admission.
struct GenerationRoute
{
    std::string identity, instance;
    Endpoint endpoint;
    std::string host, gpu_identity;
    uint32_t cpu_slots = 0, gpu_slots = 0;
    // Offered packed widths include busy slots. Older brokers and queries
    // for other output types leave them unknown.
    std::optional<uint32_t> cpu_packed_batch = {}, gpu_packed_batch = {};
    bool operator==(GenerationRoute const&) const = default;
};
// A replacement for an unstarted member can wait for this measured route
// while it remains eligible and would still finish before the original.
struct GenerationPreference
{
    std::string identity, instance;
    Endpoint endpoint;
    std::chrono::steady_clock::time_point until;
    // A staged fresh input needs this exact worker and a separate timing class.
    bool staged_fresh = false;
};
struct PublicationRoute
{
    std::string identity, instance;
    Endpoint endpoint;
    Kind kind = Kind::GenerateAny;
    Resources resources;
};
struct GenerationRoster
{
    // At most one ordinary status page. Aggregate slot counts still cover
    // the whole registry when additional rows do not fit this observation.
    std::vector<GenerationRoute> routes;
    bool complete = true;
    struct RecoveringGpu
    {
        std::string host, cause;
        bool operator==(RecoveringGpu const&) const = default;
    };
    std::vector<RecoveringGpu> recovering_gpus;
    bool operator==(GenerationRoster const&) const = default;
};
struct GenerationAdmission
{
    uint32_t registered = 0, eligible = 0, available_slots = 0, other_owner_tasks = 0;
    // Registered workers unable to start this singleton at observation time.
    // The broker can still defer an available slot for another owner or grant.
    std::array<uint32_t, size_t(WaitReason::SlotReserved) + 1> waiting{};
    WaitReason common_wait() const;
    bool operator==(GenerationAdmission const&) const = default;
};
// Bounded persistent TLS channels, shared by copies and per-task deadlines.
// A channel has one request in flight. A failed request is never replayed.
// Control frames use a fixed 65536-byte bound independent of bulk-data frames.
// Calls throw on authentication, protocol, broker restart, stale session, or
// stale attempt.
// acquire() returns empty while queued or a previous attempt still holds a
// reservation; callers wait with cancellation checks. New tasks submit strictly
// increasing sequences. Retry keeps task_id/sequence/body and raises attempt.
// Queued tasks expire after a lease interval without a matching acquire poll;
// a later retry needs a newer attempt, as for an expired grant.
// For deadline-bound codec and generation requests, supporting
// brokers also expire queued and unclaimed work at the start deadline.
// Running work follows the usual lease.
class BrokerClient
{
public:
    BrokerClient(Endpoint endpoint, TlsOptions tls, unsigned channels = control_channel_limit);
    // Independent broker and trust identity within this owner's existing
    // control-channel budget. Idle connections can be reused by their issuer.
    BrokerClient for_peer(Endpoint endpoint, TlsOptions tls) const;
    // Independent per-task copy; concurrent callers keep the shared base
    // client unchanged. A nested bound can only shorten its parent deadline.
    BrokerClient with_deadline(std::chrono::steady_clock::time_point) const;
    // Route changes are shared by task copies. The caller first authenticates
    // the alternate as the same broker epoch; requests are never replayed.
    void reroute(Endpoint const&);
    // Executor registry entries retain transport reservations while task
    // copies still share their channels, including during broker outages.
    bool shared() const noexcept;
    void disconnect_idle();
    OwnerSession open_owner(std::string const& owner_id, bool ephemeral = false, std::string* broker_identity = nullptr);
    // Authenticated process identity, empty for older brokers. Probe a known
    // epoch on those peers without opening or fencing an owner there.
    std::string epoch(std::string* broker_identity = nullptr);
    bool matches_epoch(std::string const& epoch, std::string const& broker_identity);
    std::vector<PairingRequest> pairing_requests(std::string const& pool_id);
    void pairing_decision(std::string const& request, std::span<uint8_t const> signed_decision);
    void close_owner(OwnerSession const&);
    // A shorter reply bound leaves the task's original start deadline intact.
    std::optional<Lease> acquire(OwnerSession const&, Task const&,
        std::chrono::steady_clock::time_point other_work_until = {}, GenerationPreference const* preferred = nullptr,
        std::chrono::steady_clock::time_point reply_by = std::chrono::steady_clock::time_point::max());
    // Largest supported batch against each offer's total dynamic capacity,
    // independent of active leases. Advisory only; acquire still queues fairly.
    using GenerationPaths = std::vector<std::pair<std::string, std::string>>;
    bool generation_paths(OwnerSession const&, GenerationPaths const&);
    std::optional<std::pair<std::string, Kind>> finite_packed_route(OwnerSession const&, Task const&);
    // Whole delivery forecast for this submitted, unstarted packed singleton.
    // Zero means no fresh forecast or an older broker. It does not reserve a route.
    uint64_t queued_packed_finish_ns(OwnerSession const&, std::string const& task_id, uint64_t attempt);
    std::optional<PublicationRoute> publication_route(OwnerSession const&, Task const&);
    struct GenerationAvailability
    {
        // Common width for planning, or the largest eligible width when
        // checking a task that already requests independent members.
        uint32_t independent_batch = 0;
        bool codec_available = true, concurrent_codec = true;
        // Total eligible slots for an independent request of each width.
        std::array<uint32_t, max_generation_batch_members + 1> independent_slots{};
        std::optional<GenerationAdmission> admission;
        unsigned independent_width(unsigned limit) const
        {
            if (limit > max_generation_batch_members) limit = max_generation_batch_members;
            while (limit && !independent_slots[limit]) --limit;
            return limit;
        }
    };
    uint32_t generation_hint(OwnerSession const&, Task const&, uint32_t* slots = nullptr,
        GenerationAvailability* availability = nullptr, std::string const& codec = {},
        std::shared_ptr<GenerationRoster const>* roster = nullptr);
    void cancel(OwnerSession const&, std::string const& task_id, uint64_t attempt);
    // Only the worker renews Running work; unused grants have a fixed TTL.
    void renew(Lease const&);
    // The authenticated broker epoch selects the correct authority when one
    // executor accepts work from several independent brokers.
    std::string register_worker(WorkerOffer const&, std::string* peer_identity = nullptr, std::string* peer_node_id = nullptr);
    // On a newly observed broker route, retain the endpoint that this worker
    // instance already advertises to that authority. Returns it in the offer.
    std::string register_worker_route(WorkerOffer&, std::string* peer_identity, std::string* peer_node_id);
    void unregister_worker(std::string const& instance);
    // Graceful rotation never releases granted or accepted work. False keeps
    // this authority and its transport reservation until the leases finish.
    bool retire_worker(std::string const& instance);
    // Refresh only a matching live instance/revision. A false response needs
    // full registration; it never revives an expired or replaced process.
    bool heartbeat(std::string const& instance, uint64_t capacity_revision, std::optional<WorkerAdmission> admission = {});
    void worker_admission(std::string const& instance, WorkerAdmission);
    BrokerStatusPage status(StatusRequest const& = {});
    // Worker calls begin before admitting work and compares the direct TLS
    // owner's certificate identity. Only that worker can finish running work.
    bool begin(Lease const&, std::string const& direct_owner_identity, bool* awaiting_admission = nullptr);
    void finish(Lease const&, std::optional<CapacityUpdate> const& update = {});
    // Owner reports successful receipt and validation, independently of local
    // durable plot commit. Failure to report must not discard accepted data.
    void delivered(Lease const&, DeliveryObservation const&, std::string const& generation_path = {});
    // Owner withdraws a singleton before accepting its output. The projected
    // wire time is scoped to this owner and path, separate from receipts.
    bool decline_slow_transfer(Lease const&, uint64_t remaining_ns, uint32_t valid_ms, std::string const& generation_path,
        SlowTransferTiming timing = {});
    // Worker rejects unsupported admission before starting compute or output.
    // A retry of this logical task skips that concrete worker/backend pair.
    void reject(Lease const&, FailureCode, std::optional<CapacityUpdate> const& update = {});
    // Owner abandons a failed direct connection. Running reservations remain
    // held until worker finish/expiry; retry skips the failed worker instance.
    void abandon(Lease const&);
    ControlMetrics metrics() const;
    static uint64_t memory_bytes(unsigned channels = control_channel_limit);
private:
    std::optional<std::pair<std::string, Endpoint>> register_recovering_gpu(WorkerOffer const&, bool retain_route,
        std::string* peer_identity, std::string* peer_node_id);
    struct Connections;
    std::vector<uint8_t> call_profiles(std::span<GenerationProfile const>, std::function<Writer(bool)> const&,
        std::string* peer_identity = nullptr, std::string* peer_node_id = nullptr);
    enum class Request { Mutation, Observation, Acquisition };
    std::vector<uint8_t> call(Writer const&, std::string* peer_identity = nullptr, std::string* peer_node_id = nullptr,
        Request = Request::Mutation, std::chrono::steady_clock::time_point reply_by = std::chrono::steady_clock::time_point::max());
    std::vector<uint8_t> observe(Writer const& writer, std::string* peer_identity = nullptr)
    { return call(writer, peer_identity, nullptr, Request::Observation); }
    Endpoint endpoint_;
    TlsOptions tls_;
    std::shared_ptr<Connections> connections_;
};
struct BrokerOptions
{
    Endpoint listen;
    TlsOptions tls;
    unsigned lease_ms = 120000, worker_ms = 30000;
    size_t max_workers = 128, max_owners = 128, max_tasks = 4096;
    unsigned control_threads = 4;
    size_t max_connections = 128;
    unsigned idle_ms = 30000;
    // Relative virtual service: generation members or Pack windows, divided
    // by this stable owner ID's share. This is not a wall-time guarantee.
    std::map<std::string, uint32_t> owner_shares;
    // Optional host policy of a broker running inside a migration. Checked
    // for each registration and refresh before a worker can receive leases.
    std::function<void(std::string const&, WorkerHardware const&)> admit_worker;
};
// In-memory leases are fenced by a fresh restart epoch. Owner plot commits and
// recovery remain local; a lease/transport acknowledgement is never a commit.
// Idle persistent channels occupy a bounded registry, never a control thread.
// A stalled handshake/frame occupies one fixed handler; process() holds no
// network waits. max_connections includes accepted and in-flight channels.
class BrokerServer
{
public:
    explicit BrokerServer(BrokerOptions);
    ~BrokerServer();
    BrokerServer(BrokerServer const&) = delete;
    BrokerServer& operator=(BrokerServer const&) = delete;
    Endpoint endpoint() const;
    Endpoint local_endpoint() const;
    std::vector<Endpoint> bound_endpoints() const;
    // Stop and join the serving thread before destroying this object.
    void serve(std::atomic<bool> const& stop, std::function<void()> const& ready = {});
    // Called by each control thread. The predicate must be thread-safe and non-throwing.
    void serve_until(std::function<bool()> const& stopped, std::function<void()> const& ready);
    // Useful for embedding in an existing service loop.
    void serve_once();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace group_grow::pool
