#pragma once
#include "host/ComputeNetwork.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <optional>
#include <utility>

struct ssl_ctx_st;

namespace group_grow::pool
{
// In order of increasing restrictions, so either end can require more.
enum class PairingPolicy : uint8_t { Open, Approve, Code, Invite };
// Older enrollments keep their existing service-manager startup behavior.
enum class WorkerLifetime : uint8_t { Legacy, Foreground, Background, Stopped };
char const* worker_lifetime_name(WorkerLifetime);
// Zero leaves the offer automatic unless the other setting supplies a ceiling.
inline uint64_t capped_offer(uint64_t requested, uint64_t saved)
{ return !requested ? saved : !saved ? requested : std::min(requested, saved); }
char const* pairing_policy_name(PairingPolicy);
PairingPolicy parse_pairing_policy(std::string_view);
struct ComputeDefaults
{
    std::string broker;
    std::string worker_pool; // An explicit worker choice, or the primary for older lending profiles.
    WorkerLifetime worker_lifetime = WorkerLifetime::Stopped;
    std::vector<std::string> worker_arguments;
    std::vector<std::string> interfaces;
    uint32_t cpus = 0, slots = 0;
    uint32_t max_brokers = 128;
    uint16_t broker_port = 18444, worker_port = 0;
    uint64_t host_bytes = 0, gpu_bytes = 0;
    std::string backend = "auto";
    bool discovery = true;
    bool idle_only = false; // A join can narrow this machine-wide lending policy.
    bool plotting_source = false; // This pool can supply workers to plotting jobs started here.
    bool fill_only = false; // First-fill pool, also usable for new automatic replots.
    PairingPolicy broker_policy = PairingPolicy::Open, join_policy = PairingPolicy::Open;
    std::string local_broker_host() const;
    bool used_for_plotting(bool include_fill_source) const { return plotting_source && (include_fill_source || !fill_only); }
    Endpoint worker_listener() const;
    bool operator==(ComputeDefaults const&) const = default;
};
struct BrokerListener
{
    Endpoint endpoint;
    bool discovery;
    std::vector<std::string> interfaces;
    bool matches(ComputeDefaults const& defaults) const
    { return endpoint.port == defaults.broker_port && discovery == defaults.discovery && interfaces == defaults.interfaces; }
};
struct PoolIdentity
{
    std::filesystem::path directory;
    std::string name, node_id, pool_id, server_name;
    TlsOptions tls;
    ComputeDefaults defaults;
    bool can_invite = false;
    bool local_fill_seed = false; // Implicitly hosted fills keep their original local key namespace.
    bool legacy_worker_selection = false; // Version 9 could leave a previous primary worker selection implicit.
    bool certificate_expired = false;
    bool authority_expired = false;
    std::string certificate_expires, authority_expires;
    uint64_t policy_generation = 0;
    std::string const& worker_pool_id() const;
};
struct PoolMember
{
    std::string node_id, name, certificate;
    bool revoked = false;
};
enum class WorkerIntent : uint8_t { Active = 1, Paused, Draining };
// Local operator intent is bound to the enrolled pool/node, not a renewable
// certificate or transient worker instance. Only the owning worker applies it.
WorkerIntent load_worker_intent(PoolIdentity const&);
void save_worker_intent(PoolIdentity const&, WorkerIntent);
// Serialize join/leave operations separately from the lifetime of their local worker.
// The running lock is released by the OS on process exit, including after a crash.
std::shared_ptr<void> lock_worker_command(PoolIdentity const& primary);
std::shared_ptr<void> lock_running_worker(PoolIdentity const& primary, bool wait);
// A listener hint for the enrolled standalone worker, including an automatically
// assigned port. Authenticate the node and instance before displaying live data.
class LocalWorkerListener
{
public:
    LocalWorkerListener(PoolIdentity const& member, Endpoint const& endpoint, std::string const& instance);
    ~LocalWorkerListener();
    LocalWorkerListener(LocalWorkerListener const&) = delete;
    LocalWorkerListener& operator=(LocalWorkerListener const&) = delete;
    static std::optional<std::pair<Endpoint, std::string>> read(PoolIdentity const& member);
private:
    std::filesystem::path path_;
};
// A manager can accept a start before the process binds, or reuse a running
// instance. The private receipt carries startup errors back to its controller.
class ServiceStart
{
public:
    enum class Role { Controller, Service };
    ServiceStart(std::filesystem::path const& directory, std::string const& service, Role, bool legacy_broker = false);
    static bool legacy_broker_requested(std::filesystem::path const& directory);
    static std::optional<BrokerListener> running_broker(std::filesystem::path const& directory);
    ServiceStart(ServiceStart const&) = delete;
    ServiceStart& operator=(ServiceStart const&) = delete;
    ~ServiceStart();
    // Pending, ready (empty), or the service's startup error.
    std::optional<std::string> result() const;
    void ready(std::optional<BrokerListener> broker = {});
    void failed(std::string const& error) noexcept;
private:
    void report(std::string const& outcome);
    std::filesystem::path path_, endpoint_path_;
    std::string service_, attempt_;
    std::shared_ptr<void> command_, ready_;
    Role role_;
    bool reported_ = false;
};
// Signal a waiting worker without competing for the join/leave process lock.
void request_worker_handoff(PoolIdentity const& primary);
std::optional<std::filesystem::file_time_type> worker_handoff_stamp(std::filesystem::path const& directory);
bool worker_selection_current(PoolIdentity const& primary);
void finish_foreground_worker(PoolIdentity const& primary);
// An absent account default is an unenrolled machine for read-only discovery.
std::filesystem::path pool_directory();
std::string machine_name();
void require_pool_directory(std::filesystem::path const&);
std::optional<PoolIdentity> load_pool(std::filesystem::path const&);
PoolIdentity saved_worker_pool(PoolIdentity const& primary);
PoolIdentity create_pool(std::filesystem::path const&, std::string const& name);
PoolIdentity open_or_create_pool(std::filesystem::path const&, std::string const& name, bool local_fill_seed);
void invite_pool(PoolIdentity const&, std::filesystem::path const& invitation, std::string const& name);
enum class JoinMode { Create, Reuse, AddPool };
PoolIdentity join_pool(std::filesystem::path const& invitation, std::filesystem::path const& directory,
    JoinMode = JoinMode::Create, ComputeDefaults const& initial = {}, std::string_view pool_selector = {});
struct PoolEnrollmentIssue { std::string pool_id, reason; };
std::vector<PoolIdentity> additional_enrollments(std::filesystem::path const& directory, std::vector<PoolEnrollmentIssue>&);
std::vector<PoolIdentity> additional_plotting_pools(std::filesystem::path const& directory, std::vector<PoolEnrollmentIssue>&);
void set_plotting_source(PoolIdentity const& primary, PoolIdentity const& member, bool enabled);
void configure_pool(PoolIdentity const&, ComputeDefaults const&);
void configure_local_broker(PoolIdentity const&, BrokerListener const&, bool select);
PairingPolicy saved_broker_policy(PoolIdentity const&);
void configure_broker_policy(PoolIdentity const&, PairingPolicy);
void validate_compute_defaults(ComputeDefaults const&);
// Pairing carries a signed public-key request and an authority-signed
// decision. Only the applicant holds its key. Its polling ticket is shared
// with the selected broker over the pairing TLS connection.
struct PairingRequest
{
    std::string pool_id, name, purpose, digest, reference, binding, commitment;
    PairingPolicy policy = PairingPolicy::Code;
    uint64_t expires = 0;
    std::vector<uint8_t> encoded;
};
struct PairingApplicant
{
    PairingRequest request;
    std::string private_key, ticket, code;
    std::filesystem::path pending;
};
struct PairingDeclined : std::runtime_error { using std::runtime_error::runtime_error; };
struct PairingRequirement : std::runtime_error
{
    explicit PairingRequirement(PairingPolicy value) : std::runtime_error(std::string("the signing broker requires enrollment policy ") + pairing_policy_name(value)), policy(value) {}
    PairingPolicy policy;
};
inline constexpr uint32_t policy_limit = 262144, pairing_request_limit = 2048, pairing_decision_limit = 4096;
inline constexpr uint32_t pairing_query_limit = 4 + 64 + 4 + pairing_request_limit;
inline constexpr uint32_t pairing_reply_limit = 1 + 4 + pairing_decision_limit + 4 + policy_limit;
enum class PairingReply : uint8_t { Pending, Decided, Error, Policy };
PairingRequest read_pairing_request(std::span<uint8_t const>, std::string const& pool_id);
PairingApplicant prepare_pairing(std::filesystem::path const& directory, std::string const& pool_id,
    std::string const& name, std::string const& purpose, PairingPolicy = PairingPolicy::Code);
bool matches_pairing_code(PairingRequest const&, std::string_view code);
std::vector<uint8_t> decide_pairing(PoolIdentity const&, PairingRequest const&, bool approve, std::string_view code = {},
    PairingPolicy method = PairingPolicy::Code);
std::vector<uint8_t> pairing_requirement(PoolIdentity const&, PairingRequest const&);
std::string verify_pairing_decision(std::string const& ca_pem, PairingRequest const&, std::span<uint8_t const>,
    std::string_view applicant_code = {}, PairingPolicy minimum = PairingPolicy::Open);
PoolIdentity finish_pairing(PairingApplicant const&, std::filesystem::path const&, JoinMode, ComputeDefaults const&,
    std::string const& ca_pem, std::span<uint8_t const> decision, std::span<uint8_t const> policy);
// UI-independent enrollment over an already selected pairing channel.
// Only expose the displayed code to a local view when code approval is required.
struct Enrollment
{
    Endpoint broker;
    std::string name, purpose;
    std::chrono::steady_clock::time_point deadline;
    bool interruptible = true;
    std::function<bool()> cancelled;
    std::function<void(PairingRequest const&, std::string const&, bool, uint64_t)> pending;
    PoolIdentity join(Channel, std::filesystem::path const&, ComputeDefaults const&) const;
};
std::string public_pool_authority(PoolIdentity const&);
bool load_bundled_tls_identity(TlsOptions const&, ssl_ctx_st*);
std::vector<PoolMember> pool_members(PoolIdentity const&);
void revoke_pool_member(PoolIdentity const&, std::string const& node);
void export_pool_policy(PoolIdentity const&, std::filesystem::path const&);
void import_pool_policy(PoolIdentity const&, std::filesystem::path const&);
void request_pool_renewal(PoolIdentity const&, std::filesystem::path const&);
void sign_pool_renewal(PoolIdentity const&, std::filesystem::path const& request,
                       std::filesystem::path const& replacement);
void import_pool_renewal(PoolIdentity const&, std::filesystem::path const& replacement);
// Transport integration: signed policy bytes only; never exports a private key.
std::vector<uint8_t> pool_policy(std::string const& directory);
void accept_pool_policy(std::string const& directory, std::span<uint8_t const>);
void check_pool_peer(std::string const& directory, std::string const& node, std::string const& certificate);
// A channel has two fixed TLS identities. Check the saved files on every
// transfer and verify both identities together whenever their policy changes.
class ChannelMembership
{
public:
    using Peer = std::pair<std::string, std::string>; // node ID and certificate fingerprint
    ChannelMembership(std::string const& directory, Peer remote, Peer local);
    void check();
    std::vector<uint8_t> const& encoded() const { return encoded_; }
    static uint64_t cache_bytes();
private:
    std::filesystem::path directory_;
    std::array<Peer, 2> peers_;
    std::string authority_pem_, policy_text_;
    std::vector<uint8_t> encoded_;
};
} // namespace group_grow::pool
