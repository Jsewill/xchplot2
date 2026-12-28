#include "host/ComputePool.hpp"
#include "host/SharedSnapshot.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/PlotParameters.hpp"
#include "host/PlotRuntimeOptions.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <exception>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string_view>
#include <thread>
#include <stdexcept>
#include <utility>

namespace group_grow::pool
{
std::string worker_diagnostic(std::string text)
{
    // Worker diagnostics are printed on terminals on the owner as well as the worker.
    // Keep a bounded ASCII line even when a peer sends arbitrary diagnostics.
    if (text.size() > 240) text.erase(0, text.size() - 240);
    for (char& c : text) if (static_cast<unsigned char>(c) < 32 || static_cast<unsigned char>(c) > 126) c = ' ';
    return text;
}
void write_worker_hardware(Writer& out, WorkerHardware const& value)
{
    out.string(value.host); out.string(value.gpu_identity);
    out.u32(value.partition.cpu_threads); out.u32(value.partition.slots);
    out.u64(value.partition.host_bytes); out.u64(value.partition.gpu_bytes);
    out.u32(value.logical_cpus); out.u64(value.total_host_bytes); out.u64(value.available_host_bytes); out.u64(value.total_gpu_bytes);
    out.u64(value.standing_host_bytes); out.u64(value.observed_at_unix_ms);
}
WorkerHardware read_worker_hardware(Reader& in)
{
    WorkerHardware value; value.host = in.string(255); value.gpu_identity = in.string(255);
    value.partition.cpu_threads = in.u32(); value.partition.slots = in.u32();
    value.partition.host_bytes = in.u64(); value.partition.gpu_bytes = in.u64();
    value.logical_cpus = in.u32(); value.total_host_bytes = in.u64(); value.available_host_bytes = in.u64(); value.total_gpu_bytes = in.u64();
    value.standing_host_bytes = in.u64(); value.observed_at_unix_ms = in.u64(); return value;
}
namespace
{
using Clock = std::chrono::steady_clock;
constexpr char broker_restarted[] = "broker restarted; open a new owner session";
constexpr char lease_withdrawn[] = "compute lease withdrawn by its owner";
void require(bool value, char const* message) { if (!value) throw std::runtime_error(message); }
enum class ErrorCode : uint8_t { Invalid = 1, StaleOwner = 2, StaleDelivery = 3, StaleLease = 4 };
constexpr char worker_registration_conflict[] = "another worker instance already uses this node certificate";
constexpr char task_table_full[] = "broker task capacity is full";
enum class BeginResult : uint8_t { Stale, Running, AwaitingAdmission };
enum class Operation : uint8_t { OpenOwner = 1, Acquire, Cancel, Renew, Register, Begin, Finish, Delivered, Reject, Abandon, GenerationHint, Heartbeat, Unregister, CloseOwner, Status, WorkerAdmission, RetireWorker, GenerationAvailability, GenerationRoutes, RegisterWorkerRoute, RegisterGpuRecovery, StatusGpuRecovery, GenerationRoutesGpuRecovery, AcquireFiniteGeneration, FinitePackedRoute, GenerationPaths, DeliveredOnPath, PublicationRoute, PairingList, PairingDecision, Epoch, StatusPerformance, AcquireFiniteContributions, AcquirePreferredGeneration, DeclineSlowTransfer, GenerationRoutesPackedWidths, DeclineSlowTransferTiming, DeliveredOnPathTiming, QueuedPackedFinish, AcquireStagedFresh };
constexpr size_t max_pairing_requests = 16;
class UnknownOperation : public std::runtime_error { using std::runtime_error::runtime_error; };
class UnsupportedProfiles : public std::runtime_error { using std::runtime_error::runtime_error; };
class UnsupportedBacklog : public std::runtime_error { using std::runtime_error::runtime_error; };
constexpr uint8_t independent_flag = 0x80;
void write_endpoint(Writer& writer, Endpoint const& endpoint)
{ writer.string(endpoint.host); writer.u16(endpoint.port); writer.string(endpoint.server_name); }
Endpoint read_endpoint(Reader& reader)
{ Endpoint result; result.host = reader.string(253); result.port = reader.u16(); result.server_name = reader.string(253); return result; }
void write_resources(Writer& writer, Resources const& value)
{ writer.u32(value.cpu_threads); writer.u32(value.slots); writer.u64(value.host_bytes); writer.u64(value.gpu_bytes); }
Resources read_resources(Reader& reader)
{
    Resources result; result.cpu_threads = reader.u32(); result.slots = reader.u32();
    result.host_bytes = reader.u64(); result.gpu_bytes = reader.u64(); return result;
}
void write_task(Writer& writer, Task const& task)
{
    writer.string(task.task_id); writer.string(task.compatibility); writer.u64(task.attempt); writer.u64(task.sequence); writer.u64(task.work_units);
    writer.u8(uint8_t(task.kind) | (task.independent_members ? independent_flag : 0)); writer.u8(uint8_t(task.generation_output));
    writer.u8(task.k); writer.u8(task.strength); write_resources(writer, task.resources);
    writer.u32(task.chunk_count); writer.u64(task.max_output_bytes);
}
Task read_task(Reader& reader)
{
    Task result; result.task_id = reader.string(256); result.compatibility = reader.string(256);
    result.attempt = reader.u64(); result.sequence = reader.u64(); result.work_units = reader.u64();
    auto const kind = reader.u8(); result.kind = Kind(kind & ~independent_flag); result.independent_members = kind & independent_flag;
    result.generation_output = GenerationOutput(reader.u8());
    require(result.generation_output <= GenerationOutput::Fresh &&
        (!result.independent_members || result.generation_output == GenerationOutput::Contributions) &&
        (result.kind != Kind::Pack || result.generation_output == GenerationOutput::Packed), "invalid generation output");
    result.k = reader.u8(); result.strength = reader.u8(); result.resources = read_resources(reader);
    result.chunk_count = reader.u32(); result.max_output_bytes = reader.u64(); return result;
}
void write_session(Writer& writer, OwnerSession const& session)
{
    writer.string(session.owner_id); writer.string(session.token); writer.string(session.epoch); writer.u64(session.generation);
}
OwnerSession read_session(Reader& reader)
{
    OwnerSession result; result.owner_id = reader.string(256); result.token = reader.string(64);
    result.epoch = reader.string(64); result.generation = reader.u64(); return result;
}
void write_profiles(Writer& writer, std::vector<GenerationProfile> const& profiles, bool extended)
{
    require(profiles.size() <= max_generation_profiles, "too many generation profiles");
    writer.u32(uint32_t(profiles.size()));
    for (auto const& profile : profiles)
    {
        writer.u8(uint8_t(profile.kind) | (extended && profile.independent_unavailable ? independent_flag : 0)); writer.u8(profile.k); writer.u8(profile.strength); writer.u32(profile.cpu_threads);
        write_resources(writer, profile.resources); writer.u64(profile.member_host_bytes); writer.u32(!extended && profile.independent_unavailable ? 1 : profile.max_batch_members);
    }
}
std::vector<GenerationProfile> read_profiles(Reader& reader)
{
    auto const count = reader.u32(); require(count <= max_generation_profiles, "too many generation profiles");
    std::vector<GenerationProfile> profiles; profiles.reserve(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        GenerationProfile profile; auto const kind = reader.u8(); profile.kind = Kind(kind & ~independent_flag);
        profile.independent_unavailable = kind & independent_flag; profile.k = reader.u8(); profile.strength = reader.u8();
        profile.cpu_threads = reader.u32(); profile.resources = read_resources(reader);
        profile.member_host_bytes = reader.u64(); profile.max_batch_members = reader.u32(); profiles.push_back(profile);
    }
    return profiles;
}
void write_offer(Writer& writer, WorkerOffer const& offer, bool extended)
{
    writer.string(offer.instance); writer.string(offer.compatibility); writer.string(offer.codec_compatibility);
    writer.string(offer.producer_build); write_endpoint(writer, offer.endpoint);
    write_resources(writer, offer.capacity); writer.u64(offer.capacity_revision); writer.u32(offer.generation_threads); writer.u32(offer.capabilities); writer.u8(offer.min_k); writer.u8(offer.max_k);
    write_profiles(writer, offer.generation_profiles, extended);
    writer.u32(offer.codec_limits.max_chunks); writer.u64(offer.codec_limits.max_task_bytes); writer.u8(uint8_t(offer.admission));
    write_worker_hardware(writer, offer.hardware); writer.u32(offer.independent_k_mask);
}
WorkerOffer read_offer(Reader& reader)
{
    WorkerOffer result; result.instance = reader.string(64); result.compatibility = reader.string(256);
    result.codec_compatibility = reader.string(256); result.producer_build = reader.string(128);
    result.endpoint = read_endpoint(reader); result.capacity = read_resources(reader); result.capacity_revision = reader.u64(); result.generation_threads = reader.u32(); result.capabilities = reader.u32();
    result.min_k = reader.u8(); result.max_k = reader.u8(); result.generation_profiles = read_profiles(reader);
    result.codec_limits.max_chunks = reader.u32(); result.codec_limits.max_task_bytes = reader.u64();
    result.admission = WorkerAdmission(reader.u8()); result.hardware = read_worker_hardware(reader);
    result.independent_k_mask = reader.u32(); return result;
}
void write_update(Writer& writer, std::optional<CapacityUpdate> const& update, bool extended)
{
    writer.u8(bool(update)); if (update)
    {
        writer.u64(update->revision); write_resources(writer, update->capacity);
        writer.u8(bool(update->generation_profiles));
        if (update->generation_profiles) write_profiles(writer, *update->generation_profiles, extended);
    }
}
std::optional<CapacityUpdate> read_update(Reader& reader)
{
    auto const present = reader.u8(); require(present <= 1, "invalid capacity update flag");
    if (!present) return {};
    CapacityUpdate result; result.revision = reader.u64(); result.capacity = read_resources(reader);
    auto const profiles = reader.u8(); require(profiles <= 1, "invalid profile update flag");
    if (profiles) result.generation_profiles = read_profiles(reader);
    return result;
}
bool fits(Resources const& value, Resources const& capacity)
{
    return value.cpu_threads <= capacity.cpu_threads && value.slots <= capacity.slots &&
        value.host_bytes <= capacity.host_bytes && value.gpu_bytes <= capacity.gpu_bytes;
}
void subtract(Resources& value, Resources const& other)
{
    require(fits(other, value), "broker resource accounting underflow");
    value.cpu_threads -= other.cpu_threads; value.slots -= other.slots;
    value.host_bytes -= other.host_bytes; value.gpu_bytes -= other.gpu_bytes;
}
std::string owner_key(std::string const& identity, std::string const& owner_id)
{ return identity + ':' + owner_id; }
std::string task_key(std::string const& owner, std::string const& session, std::string const& task)
{ return owner + '/' + session + '/' + task; }
bool valid_generation_path(std::string_view path)
{ return path.size() == 64 && path.find_first_not_of("0123456789abcdef") == path.npos; }
Writer request(Operation operation)
{ Writer writer(65536); writer.u32(protocol_version); writer.u8(uint8_t(operation)); return writer; }
} // namespace
void write_lease(Writer& writer, Lease const& lease)
{
    writer.string(lease.token); writer.string(lease.epoch); writer.string(lease.owner_identity);
    writer.string(lease.broker_identity); writer.string(lease.broker_node_id);
    writer.string(lease.owner_id); writer.string(lease.owner_session); writer.u64(lease.owner_generation);
    writer.string(lease.worker_identity); writer.string(lease.worker_instance); write_endpoint(writer, lease.endpoint);
    write_task(writer, lease.task); writer.u32(lease.ttl_ms);
}
Lease read_lease(Reader& reader)
{
    Lease result; result.token = reader.string(64); result.epoch = reader.string(64); result.owner_identity = reader.string(64);
    result.broker_identity = reader.string(64); result.broker_node_id = reader.string(64);
    result.owner_id = reader.string(256); result.owner_session = reader.string(64); result.owner_generation = reader.u64();
    result.worker_identity = reader.string(64); result.worker_instance = reader.string(64); result.endpoint = read_endpoint(reader);
    result.task = read_task(reader); result.ttl_ms = reader.u32(); return result;
}
struct BrokerClient::Connections
{
    struct Slot
    {
        Channel channel;
        std::weak_ptr<Connections> peer;
        uint64_t route_revision = 0;
        Clock::time_point last_used{};
        bool busy = false;
    };
    struct Channels
    {
        std::array<Slot, control_channel_limit> slots;
        unsigned limit;
        std::mutex mutex;
        std::condition_variable changed;
        ControlMetrics metrics;
        explicit Channels(unsigned count) : limit(count)
        { require(limit && limit <= control_channel_limit, "invalid broker control channel limit"); }
    };
    std::shared_ptr<Channels> channels;
    TlsOptions creator_tls;
    Endpoint endpoint;
    uint64_t route_revision = 1;
    // Each request records unsupported operations against the broker it queried.
    // An older reply in flight must not disable them on the replacement.
    struct GenerationApi
    {
        std::atomic<bool> routes{true}, backlog{true}, gpu_recovery{true}, finite{true}, paths{true}, tier_profiles{true}, publication{true}, performance{true};
        std::atomic<bool> finite_contributions{true}, preferred_generation{true}, slow_transfer{true}, packed_widths{true}, slow_transfer_timing{true};
        std::atomic<bool> delivery_timing{true}, queued_packed_finish{true}, staged_fresh{true};
    };
    SharedSnapshot<GenerationApi> generation_api{std::make_shared<GenerationApi>()};
    explicit Connections(Endpoint route, TlsOptions value, std::shared_ptr<Channels> budget) :
        channels(std::move(budget)), creator_tls(std::move(value)), endpoint(std::move(route))
    {
        // Control messages have their own fixed bound. A worker's smaller
        // bulk-transfer window must still carry its bounded resource profiles.
        creator_tls.max_frame_bytes = 65536;
    }
};
BrokerClient::BrokerClient(Endpoint endpoint, TlsOptions tls, unsigned channels) : endpoint_(std::move(endpoint)), tls_(std::move(tls)),
    connections_(std::make_shared<Connections>(endpoint_, tls_, std::make_shared<Connections::Channels>(channels))) {}
BrokerClient BrokerClient::for_peer(Endpoint endpoint, TlsOptions tls) const
{
    auto result = *this; result.endpoint_ = std::move(endpoint); result.tls_ = std::move(tls);
    result.connections_ = std::make_shared<Connections>(result.endpoint_, result.tls_, connections_->channels);
    return result;
}
BrokerClient BrokerClient::with_deadline(std::chrono::steady_clock::time_point until) const
{
    auto result = *this; result.tls_.deadline = std::min(tls_.deadline, until); return result;
}
void BrokerClient::reroute(Endpoint const& endpoint)
{
    std::lock_guard lock(connections_->channels->mutex);
    if (connections_->endpoint == endpoint) return;
    require(connections_->route_revision != UINT64_MAX, "broker route revision exhausted");
    connections_->endpoint = endpoint; ++connections_->route_revision;
    connections_->generation_api.store(std::make_shared<Connections::GenerationApi>());
}
bool BrokerClient::shared() const noexcept { return connections_.use_count() != 1; }
void BrokerClient::disconnect_idle()
{
    auto& shared = *connections_->channels;
    std::lock_guard lock(shared.mutex);
    for (auto const& slot : shared.slots) if (slot.peer.lock() == connections_)
        require(!slot.busy, "broker control request is still active");
    for (auto& slot : shared.slots) if (slot.peer.lock() == connections_) slot.channel.close();
}
std::vector<uint8_t> BrokerClient::call(Writer const& writer, std::string* peer_identity, std::string* peer_node_id,
                                        Request request, Clock::time_point reply_by)
{
    require(writer.data().size() <= 65536, "broker request is too large");
    auto const started = Clock::now();
    auto const until = std::min({reply_by, tls_.deadline, started + std::chrono::milliseconds(tls_.timeout_ms)});
    auto& shared = *connections_->channels;
    std::unique_lock lock(shared.mutex);
    auto idle = [&]() -> Connections::Slot*
    {
        // Retain warm connections across interleaved pools. A different
        // issuer always closes the old TLS channel before authenticating.
        Connections::Slot* oldest = nullptr;
        for (auto& slot : std::span(shared.slots).first(shared.limit))
        {
            if (slot.busy) continue;
            if (slot.channel && slot.peer.lock() == connections_ && slot.route_revision == connections_->route_revision) return &slot;
            if (!oldest || slot.last_used < oldest->last_used) oldest = &slot;
        }
        return oldest;
    };
    Connections::Slot* slot = nullptr;
    while (!(slot = idle()))
        if (shared.changed.wait_until(lock, until) == std::cv_status::timeout)
            throw TransientTransport("broker control admission timed out");
    if (Clock::now() >= until) throw TransientTransport("broker control request timed out");
    slot->busy = true;
    auto const endpoint = connections_->endpoint;
    bool const replace = slot->peer.lock() != connections_ || slot->route_revision != connections_->route_revision;
    slot->peer = connections_; slot->route_revision = connections_->route_revision;
    shared.metrics.wait_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());
    ++shared.metrics.requests; shared.metrics.request_bytes += writer.data().size();
    lock.unlock();
    Frame frame;
    try
    {
        if (replace) slot->channel.close();
        if (slot->channel && slot->channel.peer_closed()) slot->channel.close();
        auto exchange = [&]
        {
            slot->channel.reset_deadline(until);
            slot->channel.send(Message::Control, writer.data()); frame = slot->channel.receive();
        };
        if (slot->channel)
        {
            { std::lock_guard guard(shared.mutex); ++shared.metrics.reused; }
            try { exchange(); }
            catch (TransientTransport const&)
            {
                // An idle channel can be reclaimed after the EOF probe. Only
                // observations can repeat after an ambiguous send or reply.
                if (request != Request::Observation || Clock::now() >= until) throw;
                slot->channel.close();
                std::lock_guard guard(shared.mutex); ++shared.metrics.requests; shared.metrics.request_bytes += writer.data().size();
            }
        }
        if (!slot->channel)
        {
            slot->channel = Channel::connect(endpoint, connections_->creator_tls, {}, until);
            { std::lock_guard guard(shared.mutex); ++shared.metrics.connections; }
            exchange();
        }
        if (peer_identity) *peer_identity = slot->channel.peer_identity();
        if (peer_node_id) *peer_node_id = slot->channel.peer_node_id();
    }
    catch (...)
    {
        slot->channel.close();
        { std::lock_guard guard(shared.mutex); slot->busy = false; }
        shared.changed.notify_one(); throw;
    }
    {
        std::lock_guard guard(shared.mutex); shared.metrics.response_bytes += frame.payload.size(); slot->last_used = Clock::now(); slot->busy = false;
    }
    shared.changed.notify_one();
    if (frame.type == Message::Error)
    {
        Reader reader(frame.payload); auto const code = ErrorCode(reader.u8()); auto message = reader.string(512); reader.finish();
        require(code == ErrorCode::Invalid || code == ErrorCode::StaleOwner || code == ErrorCode::StaleDelivery ||
            code == ErrorCode::StaleLease, "invalid broker error code");
        if (code == ErrorCode::StaleOwner && message == broker_restarted) throw BrokerRestarted("compute broker: " + message);
        if (code == ErrorCode::StaleOwner) throw StaleOwnerSession("compute broker: " + message);
        if (code == ErrorCode::StaleDelivery) throw StaleDelivery("compute broker: " + message);
        if (code == ErrorCode::StaleLease && message == lease_withdrawn) throw LeaseWithdrawn("compute broker: " + message);
        if (code == ErrorCode::StaleLease) throw StaleLease("compute broker: " + message);
        // V8 brokers refuse a full table before creating the row or consuming
        // its sequence. Only that authenticated Acquire response proves it safe to resubmit.
        if (request == Request::Acquisition && code == ErrorCode::Invalid && message == task_table_full)
            throw TaskTableFull("compute broker: " + message);
        if (code == ErrorCode::Invalid && message == worker_registration_conflict)
            throw WorkerRegistrationConflict("compute broker: " + message);
        if (message == "unknown broker operation") throw UnknownOperation("compute broker: " + message);
        if (message == "broker resource accounting underflow") throw CapacityReserved("compute broker: " + message);
        if (message == "invalid generation resource profile" || message == "independent members require a GPU profile")
            throw UnsupportedProfiles("compute broker: " + message);
        if (message == "invalid generation backlog") throw UnsupportedBacklog("compute broker: " + message);
        throw std::runtime_error("compute broker: " + message);
    }
    require(frame.type == Message::Reply && frame.payload.size() <= 65536, "invalid broker response");
    return std::move(frame.payload);
}
ControlMetrics BrokerClient::metrics() const
{ std::lock_guard lock(connections_->channels->mutex); return connections_->channels->metrics; }
uint64_t BrokerClient::memory_bytes(unsigned channels)
{
    require(channels && channels <= control_channel_limit, "invalid broker control channel limit");
    return channels * (Channel::memory_bytes(65536) + 131072);
}
std::vector<PairingRequest> BrokerClient::pairing_requests(std::string const& pool_id)
{
    Writer out; out.u32(protocol_version); out.u8(uint8_t(Operation::PairingList)); auto data = observe(out); Reader in(data);
    auto count = in.u8(); require(count <= max_pairing_requests, "invalid pending pairing count");
    std::vector<PairingRequest> result;
    for (unsigned i = 0; i < count; ++i) result.push_back(read_pairing_request(in.bytes(pairing_request_limit), pool_id));
    in.finish(); return result;
}
void BrokerClient::pairing_decision(std::string const& request, std::span<uint8_t const> signed_decision)
{
    Writer out; out.u32(protocol_version); out.u8(uint8_t(Operation::PairingDecision)); out.string(request); out.bytes(signed_decision);
    auto data = call(out); Reader in(data); in.finish();
}
OwnerSession BrokerClient::open_owner(std::string const& owner_id, bool ephemeral, std::string* broker_identity)
{
    auto writer = request(Operation::OpenOwner); writer.string(owner_id); writer.u8(ephemeral); auto bytes = call(writer, broker_identity);
    Reader reader(bytes); auto result = read_session(reader); reader.finish();
    connections_->generation_api.store(std::make_shared<Connections::GenerationApi>()); return result;
}
std::string BrokerClient::epoch(std::string* broker_identity)
{
    try
    {
        auto bytes = observe(request(Operation::Epoch), broker_identity); Reader in(bytes); auto value = in.string(64); in.finish();
        require(!value.empty(), "broker omitted its epoch"); return value;
    }
    catch (UnknownOperation const&) { return {}; }
}
bool BrokerClient::matches_epoch(std::string const& epoch, std::string const& broker_identity)
{
    // Older brokers check the restart epoch before the owner token on their
    // read-only generation hint. Send no session secret to a prospective alias.
    auto probe = request(Operation::GenerationHint);
    write_session(probe, {{}, {}, epoch, 0}); write_task(probe, {});
    std::string peer;
    try { (void)observe(probe, &peer); }
    catch (BrokerRestarted const&) { return false; }
    catch (StaleOwnerSession const&) { return peer == broker_identity; }
    throw std::runtime_error("broker accepted an empty owner token");
}
void BrokerClient::close_owner(OwnerSession const& session)
{ auto writer = request(Operation::CloseOwner); write_session(writer, session); auto bytes = call(writer); Reader(bytes).finish(); }
std::optional<Lease> BrokerClient::acquire(OwnerSession const& owner, Task const& task, Clock::time_point other_work_until,
                                           GenerationPreference const* preferred, Clock::time_point reply_by)
{
    auto const now = Clock::now();
    auto const api = connections_->generation_api.load();
    bool const contributions = task.generation_output == GenerationOutput::Contributions;
    auto& supports_finite = contributions ? api->finite_contributions : api->finite;
    bool const finite = other_work_until != Clock::time_point{} && other_work_until <= now && task.kind != Kind::Pack && supports_finite.load();
    auto const finite_operation = contributions ? Operation::AcquireFiniteContributions : Operation::AcquireFiniteGeneration;
    bool const staged_fresh = preferred && preferred->staged_fresh;
    bool const prefer = finite && preferred && preferred->until > now &&
        (staged_fresh ? api->staged_fresh.load() : api->preferred_generation.load());
    if (staged_fresh && !prefer) return {};
    auto writer = request(staged_fresh ? Operation::AcquireStagedFresh :
        prefer ? Operation::AcquirePreferredGeneration : finite ? finite_operation : Operation::Acquire);
    write_session(writer, owner); write_task(writer, task);
    uint32_t remaining = 0, backlog = 0;
    if (tls_.deadline != Clock::time_point::max())
    {
        auto const left = std::chrono::ceil<std::chrono::milliseconds>(tls_.deadline - now).count();
        if (left <= 0) throw TransientTransport("broker control request timed out");
        remaining = uint32_t(std::min<int64_t>(left, UINT32_MAX));
        if (!staged_fresh && task.kind != Kind::Pack && (task.independent_members || api->backlog.load()) && other_work_until > now)
        {
            auto const ahead = std::chrono::ceil<std::chrono::milliseconds>(other_work_until - now).count();
            backlog = uint32_t(std::min<int64_t>(remaining, ahead));
        }
    }
    writer.u32(remaining); writer.u32(backlog);
    if (prefer)
    {
        auto const budget = std::chrono::ceil<std::chrono::milliseconds>(preferred->until - now).count();
        writer.string(preferred->identity); writer.string(preferred->instance); write_endpoint(writer, preferred->endpoint);
        writer.u32(uint32_t(std::min<int64_t>(budget, remaining ? remaining : UINT32_MAX)));
    }
    std::string peer, node; std::vector<uint8_t> bytes;
    try { bytes = call(writer, &peer, &node, Request::Acquisition, reply_by); }
    catch (UnknownOperation const&)
    {
        if (staged_fresh) { api->staged_fresh.store(false); return {}; }
        if (prefer) { api->preferred_generation.store(false); return acquire(owner, task, other_work_until, nullptr, reply_by); }
        if (!finite) throw;
        supports_finite.store(false); return acquire(owner, task, other_work_until, nullptr, reply_by);
    }
    catch (UnsupportedBacklog const&)
    {
        // Older protocol-8 brokers reject this optional field before opening
        // or granting the job. Only that explicit rejection permits fallback.
        if (task.independent_members || !backlog) throw;
        api->backlog.store(false); return acquire(owner, task, {}, nullptr, reply_by);
    }
    Reader reader(bytes); auto const present = reader.u8(); require(present <= 1, "invalid broker grant flag");
    std::optional<Lease> result; if (present)
    {
        result = read_lease(reader);
        require(result->broker_identity == peer, "lease authority differs from authenticated broker");
        require(node.empty() || result->broker_node_id == node, "lease node differs from authenticated broker");
    }
    reader.finish(); return result;
}
bool BrokerClient::generation_paths(OwnerSession const& owner, GenerationPaths const& paths)
{
    auto const api = connections_->generation_api.load();
    if (!api->paths.load()) return false;
    require(paths.size() <= max_status_page_size, "excessive generation paths");
    auto writer = request(Operation::GenerationPaths); write_session(writer, owner); writer.u8(uint8_t(paths.size()));
    for (auto const& [worker, path] : paths) { writer.string(worker); writer.string(path); }
    try { auto bytes = call(writer); Reader(bytes).finish(); }
    catch (UnknownOperation const&) { api->paths.store(false); return false; }
    return true;
}
std::optional<std::pair<std::string, Kind>> BrokerClient::finite_packed_route(OwnerSession const& owner, Task const& task)
{
    auto const api = connections_->generation_api.load();
    if (!api->finite.load()) return {};
    auto writer = request(Operation::FinitePackedRoute); write_session(writer, owner); write_task(writer, task);
    std::vector<uint8_t> bytes;
    try { bytes = observe(writer); }
    catch (UnknownOperation const&) { api->finite.store(false); return {}; }
    Reader reader(bytes); auto const identity = reader.string(64);
    if (identity.empty()) { reader.finish(); return {}; }
    auto const kind = Kind(reader.u8()); reader.finish();
    require(identifier(identity, 64) && (kind == Kind::GenerateCpu || kind == Kind::GenerateGpu), "invalid finite generation route");
    return std::pair{identity, kind};
}
uint64_t BrokerClient::queued_packed_finish_ns(OwnerSession const& owner, std::string const& task_id, uint64_t attempt)
{
    auto const api = connections_->generation_api.load();
    if (!api->queued_packed_finish.load()) return 0;
    auto writer = request(Operation::QueuedPackedFinish); write_session(writer, owner); writer.string(task_id); writer.u64(attempt);
    std::vector<uint8_t> bytes;
    try { bytes = observe(writer); }
    catch (UnknownOperation const&) { api->queued_packed_finish.store(false); return 0; }
    Reader reader(bytes); auto const ns = reader.u64(); reader.finish();
    require(ns <= uint64_t(std::chrono::nanoseconds(std::chrono::hours(1)).count()), "invalid queued generation finish");
    return ns;
}
std::optional<PublicationRoute> BrokerClient::publication_route(OwnerSession const& owner, Task const& task)
{
    auto const api = connections_->generation_api.load();
    if (!api->publication.load()) return {};
    auto writer = request(Operation::PublicationRoute); write_session(writer, owner); write_task(writer, task);
    std::vector<uint8_t> bytes;
    try { bytes = observe(writer); }
    catch (UnknownOperation const&) { api->publication.store(false); return {}; }
    Reader in(bytes); PublicationRoute route; route.identity = in.string(64);
    if (route.identity.empty()) { in.finish(); return {}; }
    route.instance = in.string(64); route.endpoint = read_endpoint(in); route.kind = Kind(in.u8());
    route.resources = read_resources(in); in.finish();
    require(identifier(route.identity, 64) && identifier(route.instance, 64) && !route.endpoint.host.empty() && route.endpoint.port &&
        (route.kind == Kind::GenerateGpu || route.kind == Kind::GenerateCpu) && route.resources.slots == 1 &&
        route.resources.cpu_threads && route.resources.host_bytes, "invalid publication route");
    return route;
}
uint32_t BrokerClient::generation_hint(OwnerSession const& owner, Task const& task, uint32_t* slots,
    GenerationAvailability* availability, std::string const& codec, std::shared_ptr<GenerationRoster const>* roster)
{
    require(!roster || availability, "worker roster requires a detailed capacity hint");
    auto query = [&](Operation op)
    {
        auto writer = request(op); write_session(writer, owner); write_task(writer, task);
        if (availability) writer.string(codec);
        return observe(writer);
    };
    auto const api = connections_->generation_api.load();
    bool routes = roster && api->routes.load();
    std::vector<uint8_t> bytes;
    bool packed_widths = routes && api->packed_widths.load() && task.generation_output == GenerationOutput::Packed && !task.independent_members;
    if (packed_widths) try { bytes = query(Operation::GenerationRoutesPackedWidths); }
    catch (UnknownOperation const&) { api->packed_widths.store(false); packed_widths = false; }
    bool recovery = packed_widths || (routes && api->gpu_recovery.load());
    if (recovery && !packed_widths) try { bytes = query(Operation::GenerationRoutesGpuRecovery); }
    catch (UnknownOperation const&) { api->gpu_recovery.store(false); recovery = false; }
    if (routes && !recovery) try { bytes = query(Operation::GenerationRoutes); }
    catch (UnknownOperation const&)
    {
        // Older compatible brokers still supply the aggregate capacity. Only
        // an explicitly unknown advisory operation selects this fallback.
        api->routes.store(false); routes = false;
    }
    if (!routes) bytes = query(availability ? Operation::GenerationAvailability : Operation::GenerationHint);
    Reader reader(bytes); auto const result = reader.u32(), parallel = reader.u32();
    if (availability)
    {
        availability->admission.reset();
        availability->independent_batch = reader.u32();
        auto const available = reader.u8();
        require(availability->independent_batch <= max_generation_batch_members &&
            (available == 0 || available == 1 || available == 3), "invalid worker availability");
        availability->codec_available = available & 1;
        availability->concurrent_codec = available & 2;
        auto previous = parallel;
        for (auto& count : std::span(availability->independent_slots).subspan(1))
        {
            count = reader.u32();
            require(count <= previous, "invalid independent generation slot count");
            previous = count;
        }
    }
    if (roster)
    {
        roster->reset();
        if (routes)
        {
            auto snapshot = std::make_shared<GenerationRoster>();
            auto const complete = reader.u8(), count = reader.u8();
            require(complete <= 1 && count <= max_status_page_size && (complete || count == max_status_page_size),
                "invalid generation roster size");
            snapshot->complete = complete; snapshot->routes.reserve(count);
            for (unsigned i = 0; i < count; ++i)
            {
                GenerationRoute route; route.identity = reader.string(64); route.instance = reader.string(64);
                route.endpoint = read_endpoint(reader); route.host = reader.string(255); route.gpu_identity = reader.string(255);
                route.cpu_slots = reader.u32(); route.gpu_slots = reader.u32();
                require(identifier(route.identity, 64) && identifier(route.instance, 64) &&
                    !route.endpoint.host.empty() && route.endpoint.port && (route.cpu_slots || route.gpu_slots) &&
                    (snapshot->routes.empty() || snapshot->routes.back().identity < route.identity), "invalid generation route");
                if (packed_widths)
                {
                    auto const cpu = reader.u8(), gpu = reader.u8();
                    require(cpu <= max_generation_batch_members && gpu <= max_generation_batch_members && cpu <= result && gpu <= result &&
                        bool(cpu) == bool(route.cpu_slots) && bool(gpu) == bool(route.gpu_slots), "invalid packed generation widths");
                    route.cpu_packed_batch = cpu; route.gpu_packed_batch = gpu;
                }
                snapshot->routes.push_back(std::move(route));
            }
            GenerationAdmission admission;
            admission.registered = reader.u32(); admission.eligible = reader.u32();
            admission.available_slots = reader.u32(); admission.other_owner_tasks = reader.u32();
            uint64_t waiting = 0;
            for (auto& number : admission.waiting) { number = reader.u32(); waiting += number; }
            require(admission.eligible <= admission.registered && admission.available_slots <= parallel &&
                count == std::min<uint32_t>(admission.eligible, max_status_page_size) &&
                snapshot->complete == (admission.eligible == count) &&
                waiting >= admission.registered - admission.eligible && waiting <= admission.registered,
                "invalid generation admission");
            if (recovery)
            {
                auto count = reader.u8(); require(count <= max_status_page_size && count <= admission.registered,
                    "invalid GPU recovery count");
                while (count--) snapshot->recovering_gpus.push_back({reader.string(255), worker_diagnostic(reader.string(240))});
            }
            availability->admission = admission;
            *roster = std::move(snapshot);
        }
    }
    reader.finish();
    if (slots) *slots = parallel;
    return result;
}
void BrokerClient::cancel(OwnerSession const& owner, std::string const& task, uint64_t attempt)
{
    auto writer = request(Operation::Cancel); write_session(writer, owner); writer.string(task); writer.u64(attempt);
    auto bytes = call(writer); Reader(bytes).finish();
}
void BrokerClient::renew(Lease const& lease)
{
    auto writer = request(Operation::Renew); write_lease(writer, lease);
    std::string identity, node;
    try { auto bytes = call(writer, &identity, &node); Reader(bytes).finish(); }
    catch (LeaseWithdrawn const&)
    {
        if (identity != lease.broker_identity || (!node.empty() && node != lease.broker_node_id))
            throw StaleLease("withdrawal reply differs from authenticated lease authority");
        throw;
    }
}
std::vector<uint8_t> BrokerClient::call_profiles(std::span<GenerationProfile const> profiles,
    std::function<Writer(bool)> const& encode, std::string* peer_identity, std::string* peer_node_id)
{
    auto const api = connections_->generation_api.load();
    if (api->tier_profiles.load() && std::ranges::any_of(profiles, &GenerationProfile::independent_unavailable))
    {
        try { return call(encode(true), peer_identity, peer_node_id); }
        catch (UnsupportedProfiles const&) { api->tier_profiles.store(false); }
    }
    // An older V8 broker rejects flagged profile kinds before applying the
    // registration or releasing the lease. Its single width applies to both
    // output modes, so it can safely accept singletons on these streaming ks.
    return call(encode(false), peer_identity, peer_node_id);
}
std::optional<std::pair<std::string, Endpoint>> BrokerClient::register_recovering_gpu(WorkerOffer const& offer,
    bool retain_route, std::string* peer_identity, std::string* peer_node_id)
{
    if (offer.gpu_recovery.empty()) return {};
    auto const api = connections_->generation_api.load();
    if (!api->gpu_recovery.load()) return {};
    try
    {
        auto bytes = call_profiles(offer.generation_profiles, [&](bool extended) {
            auto writer = request(Operation::RegisterGpuRecovery); write_offer(writer, offer, extended);
            writer.u8(retain_route); writer.string(offer.gpu_recovery); return writer;
        }, peer_identity, peer_node_id);
        Reader in(bytes); auto epoch = in.string(64); auto endpoint = read_endpoint(in); in.finish();
        require(!epoch.empty() && endpoint.port, "invalid GPU recovery registration");
        return std::pair{std::move(epoch), std::move(endpoint)};
    }
    catch (UnknownOperation const&) { api->gpu_recovery.store(false); return {}; }
}
std::string BrokerClient::register_worker(WorkerOffer const& offer, std::string* peer_identity, std::string* peer_node_id)
{
    if (auto received = register_recovering_gpu(offer, false, peer_identity, peer_node_id)) return received->first;
    auto bytes = call_profiles(offer.generation_profiles, [&](bool extended) {
        auto writer = request(Operation::Register); write_offer(writer, offer, extended); return writer;
    }, peer_identity, peer_node_id);
    Reader reader(bytes); auto epoch = reader.string(64); reader.finish();
    require(!epoch.empty(), "broker registration omitted its epoch"); return epoch;
}
std::string BrokerClient::register_worker_route(WorkerOffer& offer, std::string* peer_identity, std::string* peer_node_id)
{
    if (auto received = register_recovering_gpu(offer, true, peer_identity, peer_node_id))
    { offer.endpoint = std::move(received->second); return received->first; }
    try
    {
        auto bytes = call_profiles(offer.generation_profiles, [&](bool extended) {
            auto writer = request(Operation::RegisterWorkerRoute); write_offer(writer, offer, extended); return writer;
        }, peer_identity, peer_node_id);
        Reader reader(bytes); auto epoch = reader.string(64); auto endpoint = read_endpoint(reader); reader.finish();
        require(!epoch.empty() && !endpoint.host.empty() && endpoint.port, "broker route registration omitted its endpoint or epoch");
        offer.endpoint = std::move(endpoint); return epoch;
    }
    catch (UnknownOperation const&) {}
    // Older brokers can expose the same worker's current endpoint through
    // authenticated status. The caller's registration deadline bounds every page.
    auto const identity = certificate_identity(tls_.cert_file);
    StatusRequest query;
    for (;;)
    {
        auto page = status(query);
        auto found = std::find_if(page.worker_records.begin(), page.worker_records.end(),
            [&](auto const& worker) { return worker.identity == identity && worker.instance == offer.instance; });
        if (found != page.worker_records.end()) { offer.endpoint = found->endpoint; break; }
        if (!page.next_cursor) break;
        require(page.next_cursor > query.cursor && page.next_cursor <= 4096, "invalid broker worker status cursor");
        query.cursor = page.next_cursor;
    }
    return register_worker(offer, peer_identity, peer_node_id);
}
void BrokerClient::unregister_worker(std::string const& instance)
{ auto writer = request(Operation::Unregister); writer.string(instance); auto bytes = call(writer); Reader(bytes).finish(); }
bool BrokerClient::retire_worker(std::string const& instance)
{
    auto writer = request(Operation::RetireWorker); writer.string(instance); auto bytes = call(writer); Reader reader(bytes);
    auto const idle = reader.u8(); require(idle <= 1, "invalid worker retirement flag"); reader.finish(); return idle;
}
bool BrokerClient::heartbeat(std::string const& instance, uint64_t revision, std::optional<WorkerAdmission> admission)
{
    auto writer = request(Operation::Heartbeat); writer.string(instance); writer.u64(revision);
    writer.u8(admission ? uint8_t(*admission) : 0); auto bytes = call(writer);
    Reader reader(bytes); auto const current = reader.u8(); require(current <= 1, "invalid broker heartbeat flag");
    reader.finish(); return current;
}
bool BrokerClient::begin(Lease const& lease, std::string const& owner, bool* awaiting_admission)
{
    auto writer = request(Operation::Begin); write_lease(writer, lease); writer.string(owner); auto bytes = call(writer);
    Reader reader(bytes); auto const result = BeginResult(reader.u8());
    require(result <= BeginResult::AwaitingAdmission, "invalid broker begin result"); reader.finish();
    if (awaiting_admission) *awaiting_admission = result == BeginResult::AwaitingAdmission;
    return result == BeginResult::Running;
}
void BrokerClient::finish(Lease const& lease, std::optional<CapacityUpdate> const& update)
{
    std::span<GenerationProfile const> profiles;
    if (update && update->generation_profiles) profiles = *update->generation_profiles;
    auto bytes = call_profiles(profiles, [&](bool extended) {
        auto writer = request(Operation::Finish); write_lease(writer, lease); write_update(writer, update, extended); return writer;
    });
    Reader(bytes).finish();
}
void BrokerClient::delivered(Lease const& lease, DeliveryObservation const& observation, std::string const& generation_path)
{
    auto const api = connections_->generation_api.load();
    auto report = [&](Operation operation)
    {
        auto writer = request(operation);
        write_lease(writer, lease); writer.u64(observation.elapsed_ns); writer.u64(observation.input_bytes); writer.u64(observation.output_bytes);
        if (operation != Operation::Delivered) writer.string(generation_path);
        if (operation == Operation::DeliveredOnPathTiming) writer.u64(observation.wire_ns);
        auto bytes = call(writer); Reader(bytes).finish();
    };
    if (!generation_path.empty() && api->paths.load())
    {
        if (observation.wire_ns && api->delivery_timing.load())
        {
            try { report(Operation::DeliveredOnPathTiming); return; }
            catch (UnknownOperation const&) { api->delivery_timing.store(false); }
        }
        try { report(Operation::DeliveredOnPath); return; }
        catch (UnknownOperation const&) { api->paths.store(false); }
    }
    report(Operation::Delivered);
}

bool BrokerClient::decline_slow_transfer(Lease const& lease, uint64_t remaining_ns, uint32_t valid_ms,
    std::string const& generation_path, SlowTransferTiming timing)
{
    auto const api = connections_->generation_api.load();
    if (!api->paths.load() || !api->slow_transfer.load() || generation_path.empty()) return false;
    auto report = [&](bool full)
    {
        auto writer = request(full ? Operation::DeclineSlowTransferTiming : Operation::DeclineSlowTransfer);
        write_lease(writer, lease); writer.u64(remaining_ns); writer.u32(valid_ms); writer.string(generation_path);
        if (full) { writer.u64(timing.whole_wire_ns); writer.u64(timing.startup_ns); }
        auto bytes = call(writer); Reader(bytes).finish();
    };
    if (timing.whole_wire_ns && api->slow_transfer_timing.load())
    {
        try { report(true); return true; }
        catch (UnknownOperation const&) { api->slow_transfer_timing.store(false); }
    }
    try { report(false); }
    catch (UnknownOperation const&) { api->slow_transfer.store(false); return false; }
    return true;
}

void BrokerClient::reject(Lease const& lease, FailureCode reason, std::optional<CapacityUpdate> const& update)
{
    std::span<GenerationProfile const> profiles;
    if (update && update->generation_profiles) profiles = *update->generation_profiles;
    auto bytes = call_profiles(profiles, [&](bool extended) {
        auto writer = request(Operation::Reject); write_lease(writer, lease); writer.u8(uint8_t(reason)); write_update(writer, update, extended); return writer;
    });
    Reader(bytes).finish();
}
void BrokerClient::abandon(Lease const& lease)
{ auto writer = request(Operation::Abandon); write_lease(writer, lease); auto bytes = call(writer); Reader(bytes).finish(); }
void BrokerClient::worker_admission(std::string const& instance, WorkerAdmission admission)
{
    auto writer = request(Operation::WorkerAdmission); writer.string(instance); writer.u8(uint8_t(admission));
    auto bytes = call(writer); Reader(bytes).finish();
}
BrokerStatusPage BrokerClient::status(StatusRequest const& query)
{
    BrokerStatusPage result;
    auto page = [&](Operation op)
    {
        auto writer = request(op); writer.u8(uint8_t(query.section)); writer.u64(query.cursor); writer.u32(query.limit);
        return observe(writer, &result.identity);
    };
    auto const api = connections_->generation_api.load();
    bool recovery = query.section == StatusSection::Workers && api->gpu_recovery.load();
    bool performance = query.performance && query.section == StatusSection::Workers && !query.cursor && api->performance.load();
    std::vector<uint8_t> bytes;
    if (performance) try { bytes = page(Operation::StatusPerformance); recovery = true; }
    catch (UnknownOperation const&) { api->performance.store(false); performance = false; }
    if (!performance && recovery) try { bytes = page(Operation::StatusGpuRecovery); }
    catch (UnknownOperation const&) { api->gpu_recovery.store(false); recovery = false; }
    if (!recovery) bytes = page(Operation::Status);
    Reader in(bytes); result.section = StatusSection(in.u8());
    require(result.section == query.section, "broker status section mismatch");
    result.host = in.string(255);
    result.next_cursor = in.u64(); result.workers = in.u64(); result.owners = in.u64(); result.jobs = in.u64();
    result.queued = in.u64(); result.granted = in.u64(); result.running = in.u64(); result.cancelled = in.u64();
    auto const count = in.u32(); require(count <= query.limit && count <= max_status_page_size, "broker status page exceeds limit");
    for (uint32_t index = 0; index < count; ++index)
    {
        if (result.section == StatusSection::Workers)
        {
            BrokerWorkerStatus value; value.identity = in.string(64); value.instance = in.string(64); value.compatibility = in.string(256);
            value.codec_compatibility = in.string(256); value.producer_build = in.string(128);
            value.capabilities = in.u32();
            value.endpoint = read_endpoint(in);
            value.capacity = read_resources(in); value.reserved = read_resources(in); value.admission = WorkerAdmission(in.u8()); value.seen_ms = in.u64();
            value.hardware = read_worker_hardware(in);
            if (recovery) value.gpu_recovery = worker_diagnostic(in.string(240));
            result.worker_records.push_back(std::move(value));
        }
        else if (result.section == StatusSection::Owners)
        {
            BrokerOwnerStatus value; value.identity = in.string(64); value.owner_id = in.string(256);
            value.queued = in.u64(); value.granted = in.u64(); value.running = in.u64(); value.cancelled = in.u64();
            result.owner_records.push_back(std::move(value));
        }
        else
        {
            BrokerJobStatus value; value.id = in.u64(); value.owner_identity = in.string(64); value.owner_id = in.string(256);
            value.worker_identity = in.string(64); value.worker_instance = in.string(64);
            value.kind = Kind(in.u8()); value.state = JobState(in.u8()); value.waiting = WaitReason(in.u8());
            value.resources = read_resources(in); value.attempt = in.u64(); value.work_units = in.u64(); value.age_ms = in.u64();
            value.k = in.u8(); value.strength = in.u8(); result.job_records.push_back(std::move(value));
        }
    }
    if (performance)
    {
        auto& summary = result.performance.emplace();
        summary.ready = in.u64(); summary.held = in.u64(); summary.offered_slots = in.u64();
        summary.reserved_slots = in.u64(); summary.open_slots = in.u64();
        summary.members = in.u64(); summary.chunks = in.u64(); summary.output_bytes = in.u64(); summary.uptime_ms = in.u64();
        require(summary.held <= result.workers && summary.ready <= result.workers - summary.held &&
            summary.reserved_slots <= summary.offered_slots && summary.open_slots <= summary.offered_slots - summary.reserved_slots,
            "invalid broker performance summary");
        auto const pairing = in.u8(); require(pairing <= 1, "invalid broker pairing availability");
        result.pairing = bool(pairing);
        auto const policy = in.u8();
        if (policy != UINT8_MAX)
        {
            require(pairing && policy <= uint8_t(PairingPolicy::Invite), "invalid broker enrollment policy");
            result.pairing_policy = pairing_policy_name(PairingPolicy(policy));
        }
    }
    in.finish(); return result;
}
char const* admission_name(WorkerAdmission value)
{
    switch (value) { case WorkerAdmission::Accepting: return "accepting"; case WorkerAdmission::Paused: return "paused";
        case WorkerAdmission::Draining: return "draining"; case WorkerAdmission::Drained: return "drained"; }
    return "unknown";
}
char const* job_state_name(JobState value)
{
    switch (value) { case JobState::Queued: return "queued"; case JobState::Granted: return "granted";
        case JobState::Running: return "running"; case JobState::Cancelled: return "cancelled";
        case JobState::Finished: return "finished"; case JobState::Expired: return "expired"; }
    return "unknown";
}
char const* wait_reason_name(WaitReason value)
{
    switch (value)
    {
    case WaitReason::None: return "none"; case WaitReason::NoWorkers: return "no_workers";
    case WaitReason::Incompatible: return "incompatible"; case WaitReason::UnsupportedKind: return "unsupported_kind";
    case WaitReason::UnsupportedParameters: return "unsupported_parameters"; case WaitReason::RetryExcluded: return "retry_excluded";
    case WaitReason::CpuCapacity: return "cpu_capacity"; case WaitReason::HostCapacity: return "host_capacity";
    case WaitReason::GpuCapacity: return "gpu_capacity"; case WaitReason::SlotCapacity: return "slot_capacity";
    case WaitReason::WorkerPaused: return "worker_paused"; case WaitReason::WorkerDraining: return "worker_draining";
    case WaitReason::ResourcesReserved: return "resources_reserved"; case WaitReason::FairQueue: return "fair_queue";
    case WaitReason::OwnerCancelled: return "owner_cancelled";
    case WaitReason::CpuReserved: return "cpu_reserved"; case WaitReason::HostReserved: return "host_reserved";
    case WaitReason::GpuReserved: return "gpu_reserved"; case WaitReason::SlotReserved: return "slot_reserved";
    }
    return "unknown";
}

char const* wait_reason_detail(WaitReason value)
{
    switch (value)
    {
    case WaitReason::None: return "";
    case WaitReason::NoWorkers: return "Run xchplot2 compute join on a lending machine.";
    case WaitReason::Incompatible: return "Plot or task formats differ. Use compatible xchplot2 builds on the plotting machine and worker.";
    case WaitReason::UnsupportedKind: return "The worker does not offer this type of work. Check the selected devices and task settings.";
    case WaitReason::UnsupportedParameters: return "Check the worker's plot size, strength and batch or task limits.";
    case WaitReason::RetryExcluded: return "A previous attempt failed on this worker. Waiting for another worker.";
    case WaitReason::CpuCapacity: return "The task needs more CPU threads than the worker offers.";
    case WaitReason::HostCapacity: return "The task needs more host RAM than the worker offers.";
    case WaitReason::GpuCapacity: return "The task needs more GPU memory than the worker offers.";
    case WaitReason::SlotCapacity: return "The task needs more concurrent slots than the worker offers.";
    case WaitReason::WorkerPaused: return "The worker is paused. Check its screen or run xchplot2 compute status --verbose on the worker computer.";
    case WaitReason::WorkerDraining: return "The worker has stopped accepting new tasks.";
    case WaitReason::ResourcesReserved: return "Another task is using the resources this task needs.";
    case WaitReason::FairQueue: return "Another plotting job has the next turn.";
    case WaitReason::OwnerCancelled: return "The plotting machine cancelled this task.";
    case WaitReason::CpuReserved: return "Another task is using the CPU threads this task needs.";
    case WaitReason::HostReserved: return "Another task is using the host RAM this task needs.";
    case WaitReason::GpuReserved: return "Another task is using the GPU memory this task needs.";
    case WaitReason::SlotReserved: return "Waiting for a worker slot to become free.";
    }
    return "Check the broker and worker with xchplot2 compute status --verbose.";
}

WaitReason GenerationAdmission::common_wait() const
{
    if (!registered || eligible) return WaitReason::None;
    auto reason = WaitReason::None;
    for (size_t i = 1; i < waiting.size(); ++i) if (waiting[i])
    {
        if (reason != WaitReason::None || waiting[i] != registered) return WaitReason::None;
        reason = WaitReason(i);
    }
    return reason;
}

struct BrokerServer::Impl
{
    struct PendingPair
    {
        std::string ticket;
        PairingRequest request;
        std::vector<uint8_t> decision;
        bool approved = false;
    };
    std::mutex pairing_mutex;
    std::vector<PendingPair> pairing_requests;
    std::optional<PoolIdentity> pairing_identity;
    std::string pairing_ca;
    void expire_pairing()
    {
        auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        std::erase_if(pairing_requests, [&](auto const& item) { return item.request.expires <= uint64_t(now); });
    }
    Writer poll_pairing(std::span<uint8_t const> message)
    {
        Writer out(pairing_reply_limit);
        auto minimum = saved_broker_policy(*pairing_identity);
        auto offer_policy = [&]
        {
            out.u8(uint8_t(PairingReply::Policy)); out.u8(uint8_t(minimum)); out.u8(pairing_identity->can_invite);
        };
        if (message.empty()) { offer_policy(); return out; }
        Reader in(message); auto ticket = in.string(64); auto encoded = in.bytes(pairing_request_limit); in.finish();
        require(ticket.size() == 64 && ticket.find_first_not_of("0123456789abcdef") == ticket.npos, "invalid pairing ticket");
        std::lock_guard lock(pairing_mutex); expire_pairing();
        auto existing = std::find_if(pairing_requests.begin(), pairing_requests.end(), [&](auto const& item) { return item.ticket == ticket; });
        if (encoded.empty())
        {
            require(existing != pairing_requests.end() && !existing->decision.empty(), "no completed pairing for this ticket");
            pairing_requests.erase(existing); out.u8(uint8_t(PairingReply::Pending));
            return out;
        }
        if (existing == pairing_requests.end())
        {
            require(pairing_requests.size() < max_pairing_requests, "the pending pairing list is full; try again in five minutes");
            auto request = read_pairing_request(encoded, pairing_identity->pool_id);
            if (request.policy < minimum) { offer_policy(); return out; }
            require(std::none_of(pairing_requests.begin(), pairing_requests.end(), [&](auto const& item)
                { return item.request.digest == request.digest; }), "pairing request already has a ticket");
            pairing_requests.push_back({std::move(ticket), std::move(request), {}, false});
            existing = std::prev(pairing_requests.end());
        }
        else require(std::ranges::equal(existing->request.encoded, encoded), "pairing ticket belongs to a different request");
        if (existing->decision.empty())
        {
            if (existing->request.policy < minimum)
            { pairing_requests.erase(existing); offer_policy(); return out; }
            if (pairing_identity->can_invite && existing->request.policy == PairingPolicy::Open)
            {
                try { existing->decision = decide_pairing(*pairing_identity, existing->request, true, {}, PairingPolicy::Open); }
                catch (PairingRequirement const& required)
                { minimum = required.policy; pairing_requests.erase(existing); offer_policy(); return out; }
                existing->approved = true;
            }
        }
        if (existing->decision.empty()) out.u8(uint8_t(PairingReply::Pending));
        else
        {
            out.u8(uint8_t(PairingReply::Decided)); out.bytes(existing->decision);
            out.bytes(existing->approved ? pool_policy(options.tls.membership_directory) : std::vector<uint8_t>{});
        }
        return out;
    }
    using State = JobState;
    struct History
    {
        Kind kind;
        uint8_t k, strength;
        uint32_t cpu_threads;
        std::string owner;
        GenerationOutput output;
        bool independent;
        struct Sample { uint64_t elapsed_ns = 0, units = 0; };
        std::array<Sample, 8> samples{};
        size_t count = 0, next = 0;
        uint64_t assigned = 0;
        // Other widths cannot replace a still-current price for this exact
        // request. Allocate receipt storage only for widths the worker delivers.
        struct Price { uint64_t elapsed_ns; Clock::time_point at; Resources resources; std::string origin; uint64_t wire_ns; };
        std::array<std::vector<Price>, max_generation_batch_members> prices;
        struct SlowTransfer
        {
            uint64_t remaining_ns, owner_generation;
            Clock::time_point until;
            std::string origin;
            SlowTransferTiming timing;
            Resources grant;
        };
        std::optional<SlowTransfer> slow_transfer{};
        bool matches_output(Task const& task, Kind selected, std::string const& source) const
        { return owner == source && kind == selected && k == task.k && strength == task.strength && output == task.generation_output; }
        bool matches(Task const& task, Kind selected, std::string const& source, uint32_t threads, bool framing = true) const
        { return matches_output(task, selected, source) && cpu_threads == threads && (!framing || independent == task.independent_members); }
        long double cost(uint64_t units, bool singletons = false) const
        {
            long double total = 0, same = 0; size_t used = 0, exact = 0;
            for (size_t i = 0; i < count; ++i)
                if (!singletons || samples[i].units == 1)
                {
                    auto const elapsed = samples[i].elapsed_ns;
                    if (samples[i].units == units) { same += elapsed; ++exact; }
                    total += static_cast<long double>(elapsed) / samples[i].units; ++used;
                }
            // A pipeline pays setup once. Its measured duration at this width
            // is more informative than scaling other widths by member count.
            if (exact) return same / exact;
            return used ? total / used * units : std::numeric_limits<long double>::max();
        }
        long double remaining_ns(uint64_t units, long double elapsed, bool strictly_larger = false) const
        {
            uint64_t width = UINT64_MAX, lower = UINT64_MAX, upper = 0;
            size_t observations = 0;
            for (size_t i = 0; i < count; ++i)
            {
                auto const& sample = samples[i];
                // A smaller joint batch also pays for setup and its final
                // delivery. Its first overrun can still fall inside a wider
                // measured batch of the same framing. An ordinary singleton
                // has no joint encoding, so it keeps its own service class.
                if (sample.units < units || (!independent && units == 1 && sample.units != units)) continue;
                if (strictly_larger && sample.units == units) continue;
                if (sample.units < width) { width = sample.units; lower = UINT64_MAX; upper = 0; observations = 0; }
                if (sample.units != width) continue;
                auto const ns = sample.elapsed_ns;
                lower = std::min(lower, ns); upper = std::max(upper, ns); ++observations;
            }
            long double remaining = upper - elapsed;
            // A live HDD flush can run just beyond the slowest recent
            // delivery. Bound its extension by the variation at this width.
            if (remaining <= 0 && width == units && observations >= 3) remaining += upper - lower;
            return remaining;
        }
        void add(DeliveryObservation observation, uint64_t units, Resources const& resources, std::string origin)
        {
            if (kind != Kind::Pack)
            {
                auto& width = prices.at(size_t(units - 1));
                Price price{observation.elapsed_ns, Clock::now(), resources, std::move(origin), observation.wire_ns};
                if (width.size() < samples.size()) width.push_back(std::move(price));
                else *std::min_element(width.begin(), width.end(), [](auto const& a, auto const& b)
                    { return a.at < b.at; }) = std::move(price);
            }
            samples[next] = {observation.elapsed_ns, units};
            next = (next + 1) % samples.size(); count = std::min(count + 1, samples.size());
        }
    };
    struct Worker
    {
        WorkerOffer offer;
        Clock::time_point seen;
        std::vector<History> histories;
        Clock::time_point route_since = seen;
    };
    struct Owner
    {
        std::string identity;
        OwnerSession session;
        uint64_t highest_sequence = 0;
        long double service = 0;
        bool ephemeral = false;
        Clock::time_point seen = Clock::now();
        BrokerClient::GenerationPaths paths;
    };
    struct Job
    {
        std::string owner;
        uint64_t status_id = 0;
        uint64_t assignment = 0;
        long double owner_service = 0;
        Task requested;
        std::optional<Lease> lease;
        State state = State::Queued;
        Clock::time_point expires, touched, granted_at, start_by = Clock::time_point::max();
        Clock::time_point other_work_until{};
        std::optional<GenerationPreference> preferred;
        Clock::time_point created = Clock::now();
        Clock::time_point unreported_finish{};
        bool observed = false, finite = false, abandoned = false, withdrawn = false, transfer_declined = false, staged_fresh = false;
        struct Failure { std::string worker, instance; Kind kind; };
        std::vector<Failure> failures;
    };
    BrokerOptions options;
    Listener listener;
    std::string epoch = random_token(), last_owner, last_worker, broker_identity, broker_node_id;
    uint64_t generation = 0, assignments = 0, next_status_id = 0;
    uint64_t delivered_members = 0, delivered_chunks = 0, delivered_bytes = 0;
    Clock::time_point started = Clock::now();
    long double service_floor = 0;
    std::mutex mutex;
    struct IdleChannel { Channel channel; Clock::time_point touched; };
    std::deque<IdleChannel> idle_channels;
    size_t connections = 0;
    bool prefer_new_connection = false;
    Clock::time_point next_maintenance{};
    std::map<std::string, Worker> workers;
    std::map<std::string, Owner> owners;
    std::map<std::string, Job> jobs;
    explicit Impl(BrokerOptions value) : options(std::move(value)), listener(options.listen, options.tls)
    {
        broker_identity = certificate_identity(options.tls.cert_file);
        broker_node_id = certificate_node_id(options.tls.cert_file);
        if (options.tls.pairing_listener)
        {
            pairing_identity = load_pool(std::filesystem::path(reinterpret_cast<char8_t const*>(options.tls.membership_directory.c_str())));
            require(bool(pairing_identity), "pairing broker needs saved enrollment"); pairing_ca = public_pool_authority(*pairing_identity);
        }
        require(options.lease_ms && options.lease_ms <= 3600000 && options.worker_ms && options.worker_ms <= 3600000 &&
            options.max_workers && options.max_workers <= 4096 && options.max_owners && options.max_owners <= 4096 &&
            options.max_tasks && options.max_tasks <= 1048576 && options.control_threads && options.control_threads <= 64 &&
            options.max_connections >= options.control_threads && options.max_connections <= 4096 &&
            options.idle_ms && options.idle_ms <= 3600000, "invalid broker limits");
        require(options.tls.max_frame_bytes >= 65536 && options.tls.max_frame_bytes <= 1048576,
                "broker frame limit must be between control bounds");
        for (auto const& [id, share] : options.owner_shares)
            require(identifier(id, 256) && share && share <= 1000000, "invalid owner share");
    }
    bool reserved(Job const& job) const
    { return job.lease && (job.state == State::Granted || job.state == State::Running || job.state == State::Cancelled); }
    void release_unstarted(Job& job)
    {
        // A cold batch that never began learned nothing about its worker.
        auto const& lease = *job.lease;
        auto worker = workers.find(lease.worker_identity);
        if (job.requested.work_units > 1 && worker != workers.end() && worker->second.offer.instance == lease.worker_instance)
            for (auto& sample : worker->second.histories)
                if (!sample.count && sample.assigned == job.assignment) sample.assigned = 0;
        job.state = State::Finished;
    }
    long double retire_owner_jobs(std::string const& key)
    {
        // Reopening and closing both fence Begin. Only work a worker has
        // already started needs its reservation until Finish or expiry.
        auto service = service_floor;
        for (auto& [task, job] : jobs) if (job.owner == key)
        {
            service = std::max(service, job.owner_service);
            if (job.state == State::Granted) release_unstarted(job);
            else job.state = reserved(job) ? State::Cancelled : State::Finished;
            job.touched = Clock::now();
        }
        return service;
    }
    void expire()
    {
        auto const now = Clock::now();
        for (auto& [key, job] : jobs)
        {
            // An owner's deadline can also prevent its final Cancel request.
            // Polls keep queued work alive; abandoned requests must become
            // evictable and stop consuming grants when workers return.
            if (((job.state == State::Queued || job.state == State::Granted) && now >= job.start_by) ||
                (reserved(job) && now >= job.expires) ||
                (job.state == State::Queued && now - job.touched >= std::chrono::milliseconds(options.lease_ms)))
            { job.state = State::Expired; job.touched = now; }
        }
        for (auto it = workers.begin(); it != workers.end();)
        {
            if (now - it->second.seen < std::chrono::milliseconds(options.worker_ms)) { ++it; continue; }
            // A disappeared worker cannot be reassigned under its old instance.
            // Its already-running capacity remains fenced until lease expiry.
            it = workers.erase(it);
        }
        std::erase_if(owners, [&](auto const& item)
        { return item.second.ephemeral && idle_owner(item.first, item.second, now); });
    }
    bool idle_owner(std::string const& key, Owner const& owner, Clock::time_point now) const
    {
        return now - owner.seen >= std::chrono::milliseconds(options.lease_ms) &&
            std::none_of(jobs.begin(), jobs.end(), [&](auto const& job)
            { return job.second.owner == key && (reserved(job.second) || job.second.state == State::Queued); });
    }
    Owner& owner(std::string const& identity, OwnerSession const& session)
    {
        if (session.epoch != epoch) throw StaleOwnerSession(broker_restarted);
        auto it = owners.find(owner_key(identity, session.owner_id));
        if (it == owners.end() || it->second.session.token != session.token ||
            it->second.session.generation != session.generation) throw StaleOwnerSession("stale owner session");
        it->second.seen = Clock::now(); return it->second;
    }
    Job& lease_job(Lease const& lease)
    {
        if (lease.epoch != epoch) throw StaleLease("stale broker epoch");
        auto const key = task_key(owner_key(lease.owner_identity, lease.owner_id), lease.owner_session, lease.task.task_id);
        auto it = jobs.find(key);
        if (it == jobs.end() || !it->second.lease || it->second.lease->token != lease.token)
            it = jobs.find(key + '/' + lease.token);
        if (it == jobs.end() || !it->second.lease) throw StaleLease("compute lease is no longer registered");
        require(it->second.lease->token == lease.token &&
            it->second.lease->broker_identity == lease.broker_identity && it->second.lease->broker_node_id == lease.broker_node_id &&
            it->second.lease->owner_session == lease.owner_session &&
            it->second.lease->owner_generation == lease.owner_generation &&
            it->second.lease->worker_identity == lease.worker_identity &&
            it->second.lease->worker_instance == lease.worker_instance &&
            it->second.lease->task == lease.task && it->second.lease->endpoint == lease.endpoint &&
            it->second.lease->ttl_ms == lease.ttl_ms,
            "stale or altered compute lease");
        return it->second;
    }
    bool active_owner(Job const& job) const
    {
        auto it = owners.find(job.owner);
        return it != owners.end() && job.lease && it->second.session.token == job.lease->owner_session &&
            it->second.session.generation == job.lease->owner_generation;
    }
    using Availability = std::map<std::string, Resources>;
    Availability available(std::string const& observer = {}, uint32_t* other_owner_tasks = nullptr) const
    {
        Availability result;
        for (auto const& [identity, worker] : workers) result.emplace(identity, worker.offer.capacity);
        for (auto const& [key, job] : jobs)
            if (reserved(job))
            {
                // Reservations fence the node identity, including cancelled
                // work whose original worker process has disappeared.
                auto at = result.find(job.lease->worker_identity);
                if (at == result.end()) continue;
                if (other_owner_tasks && job.owner != observer) ++*other_owner_tasks;
                if (!fits(job.lease->task.resources, at->second)) at->second = Resources{0, 0, 0, 0};
                else subtract(at->second, job.lease->task.resources);
            }
        return result;
    }
    struct Candidate { Kind kind; Resources resources; };
    static bool preferred_route(GenerationPreference const& preferred, std::string const& identity, WorkerOffer const& offer)
    { return identity == preferred.identity && offer.instance == preferred.instance && offer.endpoint == preferred.endpoint; }
    std::optional<Candidate> eligible(Job const& job, std::string const& identity, Worker const& worker, Resources const& capacity,
                                      std::optional<Kind> backend = {}, WaitReason* reason = nullptr,
                                      std::optional<Resources>* rejected_resources = nullptr) const
    {
        auto const& task = job.requested;
        auto const& offer = worker.offer;
        auto reject = [&](WaitReason value, Resources const* demand = nullptr) -> std::optional<Candidate>
        {
            if (reason)
            {
                *reason = value;
                if (rejected_resources && demand) *rejected_resources = *demand;
            }
            return {};
        };
        if (task.compatibility != (task.kind == Kind::Pack ? offer.codec_compatibility : offer.compatibility))
            return reject(WaitReason::Incompatible);
        if (task.k < offer.min_k || task.k > offer.max_k ||
            (task.kind != Kind::Pack && !pos2gpu::supported_plot_parameters(task.k, task.strength)))
            return reject(WaitReason::UnsupportedParameters);
        auto candidate = [&](Kind kind) -> std::optional<Candidate>
        {
            if (!(offer.capabilities & capability(kind))) return reject(WaitReason::UnsupportedKind);
            if (task.independent_members && (kind != Kind::GenerateGpu || !(offer.independent_k_mask & (1u << task.k)) ||
                (task.resources.cpu_threads ? task.resources.cpu_threads : offer.generation_threads) < 2))
                return reject(WaitReason::UnsupportedKind);
            for (auto const& failure : job.failures)
                if (failure.worker == identity && failure.instance == offer.instance &&
                    (failure.kind == kind || failure.kind == Kind::GenerateAny)) return reject(WaitReason::RetryExcluded);
            auto demand = task.resources;
            if (kind == Kind::Pack && (task.chunk_count > offer.codec_limits.max_chunks ||
                task.work_units > offer.codec_limits.max_task_bytes || task.max_output_bytes > offer.codec_limits.max_task_bytes)) return reject(WaitReason::UnsupportedParameters);
            if (kind != Kind::Pack)
            {
                if (!demand.cpu_threads) demand.cpu_threads = offer.generation_threads;
                if (demand.cpu_threads > offer.generation_threads) return reject(WaitReason::CpuCapacity);
                auto profile = std::find_if(offer.generation_profiles.begin(), offer.generation_profiles.end(),
                    [&](GenerationProfile const& value)
                    { return value.kind == kind && value.k == task.k && value.strength == task.strength &&
                        value.cpu_threads == offer.generation_threads; });
                if (profile != offer.generation_profiles.end())
                {
                    if (task.independent_members && task.work_units > 1 && profile->independent_unavailable) return reject(WaitReason::UnsupportedKind);
                    if (task.work_units > profile->max_batch_members) return reject(WaitReason::UnsupportedParameters);
                    auto const extra = task.independent_members ? 0 : task.work_units - 1;
                    if (profile->member_host_bytes && extra > (UINT64_MAX - profile->resources.host_bytes) / profile->member_host_bytes) return reject(WaitReason::HostCapacity);
                    auto const threads = demand.cpu_threads;
                    demand = profile->resources; demand.cpu_threads = threads;
                    demand.host_bytes += extra * profile->member_host_bytes;
                    if (task.resources.gpu_bytes > demand.gpu_bytes) return reject(WaitReason::GpuCapacity);
                }
                else if (kind == Kind::GenerateGpu || task.work_units != 1) return reject(WaitReason::UnsupportedParameters);
            }
            if (kind != Kind::GenerateGpu && demand.gpu_bytes) return reject(WaitReason::GpuCapacity);
            // A paused worker can withdraw its capacity in the same update.
            // Report its admission state consistently with the worker summary.
            if (offer.admission != WorkerAdmission::Accepting)
                return reject(offer.admission == WorkerAdmission::Paused ? WaitReason::WorkerPaused : WaitReason::WorkerDraining, &demand);
            if (demand.cpu_threads > capacity.cpu_threads) return reject(WaitReason::CpuCapacity, &demand);
            if (demand.host_bytes > capacity.host_bytes) return reject(WaitReason::HostCapacity, &demand);
            if (demand.gpu_bytes > capacity.gpu_bytes) return reject(WaitReason::GpuCapacity, &demand);
            if (demand.slots > capacity.slots) return reject(WaitReason::SlotCapacity, &demand);
            if (reason) *reason = WaitReason::None;
            return Candidate{kind, demand};
        };
        if (task.kind == Kind::GenerateAny)
        {
            if (backend) return *backend == Kind::Pack ? std::nullopt : candidate(*backend);
            if (auto gpu = candidate(Kind::GenerateGpu)) return gpu;
            auto const gpu_reason = reason ? *reason : WaitReason::None;
            auto cpu = candidate(Kind::GenerateCpu);
            if (!cpu && reason && *reason == WaitReason::UnsupportedKind && gpu_reason != WaitReason::None) *reason = gpu_reason;
            return cpu;
        }
        if (backend && *backend != task.kind) return {};
        return candidate(task.kind);
    }
    struct GenerationSlots { uint32_t cpu, gpu, total; };
    GenerationSlots generation_slots(Job const& job, std::string const& identity, Worker const& worker,
                                     Resources capacity, Candidate const& first) const
    {
        auto const& demand = first.resources;
        auto const count = capacity.parallel_tasks(demand);
        if (first.kind == Kind::GenerateCpu) return {count, 0, count};
        auto const cpu = eligible(job, identity, worker, capacity, Kind::GenerateCpu);
        if (!cpu) return {0, count, count};
        // Both profiles share the same thread grant and slot. If the GPU
        // saves host RAM, fill its VRAM first. Otherwise CPU alone can do
        // at least as much in parallel.
        auto const cpus = capacity.parallel_tasks(cpu->resources);
        subtract(capacity, {count * demand.cpu_threads, count * demand.slots,
            count * demand.host_bytes, count * demand.gpu_bytes});
        return {cpus, count, std::max(cpus, count + capacity.parallel_tasks(cpu->resources))};
    }
    void advance_service_floor()
    {
        auto minimum = std::numeric_limits<long double>::max();
        for (auto const& [key, job] : jobs)
        {
            auto owner = owners.find(job.owner);
            // A closed owner can leave a cancelled reservation until its
            // worker acknowledges cancellation. It has no scheduling share.
            if (owner == owners.end()) continue;
            auto const service = std::max(service_floor, owner->second.service);
            if (service >= minimum) continue;
            bool const waiting = job.state == State::Queued &&
                std::any_of(workers.begin(), workers.end(), [&](auto const& worker)
                { return eligible(job, worker.first, worker.second, worker.second.offer.capacity).has_value(); });
            if (reserved(job) || waiting) minimum = service;
        }
        // Preserve virtual time when the pool becomes idle. Unsupported work
        // cannot freeze it while other owners lend their idle capacity.
        if (minimum != std::numeric_limits<long double>::max()) service_floor = std::max(service_floor, minimum);
        for (auto& [key, owner] : owners) owner.service = std::max(owner.service, service_floor);
    }
    History& history(Worker& worker, Task const& task, Kind selected, std::string const& owner, uint32_t threads)
    {
        auto it = std::find_if(worker.histories.begin(), worker.histories.end(),
            [&](History const& item) { return item.matches(task, selected, owner, threads); });
        if (it != worker.histories.end()) return *it;
        if (worker.histories.size() == 64)
        {
            it = std::min_element(worker.histories.begin(), worker.histories.end(),
                [](History const& a, History const& b) { return a.assigned < b.assigned; });
            *it = History{selected, task.k, task.strength, threads, owner, task.generation_output, task.independent_members}; return *it;
        }
        worker.histories.push_back(History{selected, task.k, task.strength, threads, owner, task.generation_output, task.independent_members});
        return worker.histories.back();
    }
    struct DatedCost
    {
        uint64_t low = UINT64_MAX, high = 0;
        unsigned samples = 0;
        void observe(Clock::time_point at, Clock::time_point now, uint64_t elapsed)
        {
            // Use the same one-day limit as the owner's construction calibration.
            if (at > now || now - at >= std::chrono::hours(24)) return;
            low = std::min(low, elapsed); high = std::max(high, elapsed); ++samples;
        }
    };
    struct DatedRoutes
    {
        DatedCost fastest;
        uint64_t other_low = UINT64_MAX;
        std::string const* worker = nullptr;
        Candidate route{};
        void observe(std::string const& id, Candidate candidate, DatedCost const& cost)
        {
            if (cost.samples >= 2 && (!worker || cost.high < fastest.high))
            {
                other_low = std::min(other_low, fastest.low);
                fastest = cost; worker = &id; route = candidate;
            }
            else other_low = std::min(other_low, cost.low);
        }
        bool separated() const { return worker && fastest.high < other_low; }
    };
    long double recent_cost(std::string const& identity, Worker const& worker, Task const& task, Kind kind, std::string const& owner,
                            Resources const& resources, Clock::time_point now, bool lower = false, DatedCost* dated = nullptr,
                            long double elapsed = 0, bool require_path = false) const
    {
        if (!task.work_units || task.work_units > max_generation_batch_members) return std::numeric_limits<long double>::max();
        auto const since = now - std::chrono::milliseconds(std::max(options.lease_ms, options.worker_ms));
        uint64_t result = 0;
        auto const& source = owners.at(owner);
        auto const path = std::find_if(source.paths.begin(), source.paths.end(), [&](auto const& item)
            { return item.first == identity; });
        auto fresh = [&](History const& history, History::Price const& sample, bool bound)
        {
            return sample.at > since && (bound || (!require_path && history.owner == owner &&
                (sample.origin.empty() || path == source.paths.end())));
        };
        for (auto const& history : worker.histories)
            if ((path != source.paths.end() || history.owner == owner) && history.matches(task, kind, history.owner, resources.cpu_threads))
                for (auto const& sample : history.prices[size_t(task.work_units - 1)])
                    if (sample.resources == resources)
                    {
                        bool const bound = path != source.paths.end() && sample.origin == path->second;
                        if (fresh(history, sample, bound))
                            result = lower && result ? std::min(result, sample.elapsed_ns) : std::max(result, sample.elapsed_ns);
                        else if (bound && dated) dated->observe(sample.at, now, sample.elapsed_ns);
                    }
        if (result > elapsed) return result;
        auto upper = std::numeric_limits<long double>::max();
        if (!lower && kind == Kind::GenerateGpu && task.generation_output == GenerationOutput::Contributions &&
            (task.work_units == 1 || task.independent_members))
            for (auto const& history : worker.histories)
            {
                if (!history.independent || (path == source.paths.end() && history.owner != owner) ||
                    !history.matches(task, kind, history.owner, resources.cpu_threads, false)) continue;
                // An independent stream sent every member separately. Its
                // entire measured delivery bounds a shorter request on this
                // route, including a singleton already past its exact estimate.
                for (size_t i = size_t(task.work_units - 1); i < history.prices.size(); ++i)
                {
                    uint64_t whole = 0;
                    for (auto const& sample : history.prices[i])
                        if (sample.resources == resources && fresh(history, sample, path != source.paths.end() && sample.origin == path->second))
                            whole = std::max(whole, sample.elapsed_ns);
                    if (whole > elapsed) upper = std::min(upper, static_cast<long double>(whole));
                }
            }
        return upper;
    }
    uint32_t fresh_cpu_change(std::string const& identity, Worker const& worker, Job const& job,
                              Candidate const& grant, Clock::time_point now) const
    {
        if (grant.kind != Kind::GenerateGpu || job.requested.resources.cpu_threads || job.requested.independent_members)
            return UINT32_MAX;
        auto const& paths = owners.at(job.owner).paths;
        auto const path = std::find_if(paths.begin(), paths.end(), [&](auto const& entry) { return entry.first == identity; });
        if (path == paths.end()) return UINT32_MAX;
        auto const since = now - std::chrono::milliseconds(std::max(options.lease_ms, options.worker_ms));
        auto best = UINT32_MAX;
        for (auto const& history : worker.histories)
            if (history.cpu_threads != grant.resources.cpu_threads &&
                history.matches(job.requested, grant.kind, history.owner, history.cpu_threads))
            {
                auto previous = grant.resources; previous.cpu_threads = history.cpu_threads;
                auto const change = std::max(previous.cpu_threads, grant.resources.cpu_threads) -
                    std::min(previous.cpu_threads, grant.resources.cpu_threads);
                if (change >= best) continue;
                for (auto const& sample : history.prices[size_t(job.requested.work_units - 1)])
                    if (sample.at > since && sample.resources == previous && sample.origin == path->second)
                    { best = change; break; }
            }
        return best;
    }
    long double dispatch_cost(std::string const& identity, Worker const& worker, Task const& task, Kind kind, std::string const& owner,
                              Resources const& resources, Clock::time_point now, bool lower = false, DatedCost* dated = nullptr,
                              long double elapsed = 0) const
    {
        auto cost = recent_cost(identity, worker, task, kind, owner, resources, now, lower, dated, elapsed);
        if (cost != std::numeric_limits<long double>::max() || lower || kind != Kind::GenerateGpu ||
            task.generation_output != GenerationOutput::Packed || !task.work_units || task.work_units >= max_generation_batch_members)
            return cost;
        // Packed batches deliver each member in order. A complete larger
        // delivery bounds a shorter one on this route, including its setup.
        // Check each width's real grant: retained member RAM grows with width.
        Job wider; wider.requested = task;
        auto const grant = eligible(wider, identity, worker, worker.offer.capacity, kind);
        if (!grant || grant->resources != resources) return cost;
        while (++wider.requested.work_units <= max_generation_batch_members)
        {
            auto const next = eligible(wider, identity, worker, worker.offer.capacity, kind);
            if (!next) break;
            cost = std::min(cost, recent_cost(identity, worker, wider.requested, kind, owner, next->resources,
                now, false, nullptr, elapsed));
        }
        return cost;
    }
    struct SlowTransferPrice
    {
        long double wire_ns = 0, startup_ns = 0;
        bool complete = false;
    };
    SlowTransferPrice slow_transfer_cost(std::string const& identity, Worker const& worker, Job const& job, Kind kind,
        Clock::time_point now, Resources const* grant = nullptr) const
    {
        if (kind != Kind::GenerateGpu || job.requested.generation_output == GenerationOutput::Fresh) return {};
        auto const& source = owners.at(job.owner);
        auto const path = std::find_if(source.paths.begin(), source.paths.end(), [&](auto const& item) { return item.first == identity; });
        if (path == source.paths.end()) return {};
        for (auto const& history : worker.histories)
            if (auto const& hint = history.slow_transfer; hint && now < hint->until &&
                hint->owner_generation == source.session.generation && hint->origin == path->second &&
                history.matches_output(job.requested, kind, job.owner))
            {
                bool const whole = hint->timing.whole_wire_ns != 0;
                bool const complete = whole && grant && job.requested.work_units == 1 && !job.requested.independent_members &&
                    *grant == hint->grant;
                auto const wire = whole ? hint->timing.whole_wire_ns : hint->remaining_ns;
                return {static_cast<long double>(wire), complete ? static_cast<long double>(hint->timing.startup_ns) : 0, complete};
            }
        return {};
    }
    uint64_t packed_singleton_wire(std::string const& identity, Worker const& worker, Job const& single, Kind kind,
        Clock::time_point now) const
    {
        if (kind != Kind::GenerateGpu) return 0;
        auto const& paths = owners.at(single.owner).paths;
        auto const path = std::find_if(paths.begin(), paths.end(), [&](auto const& item) { return item.first == identity; });
        if (path == paths.end()) return 0;
        auto const since = now - std::chrono::milliseconds(std::max(options.lease_ms, options.worker_ms));
        History::Price const* latest = nullptr;
        for (auto const& history : worker.histories)
            if (history.matches_output(single.requested, kind, single.owner))
                for (auto const& sample : history.prices.front())
                    if (sample.origin == path->second && sample.at > since && (!latest || sample.at > latest->at))
                        latest = &sample;
        // Keep the latest delivery across grant changes. An untimed delivery
        // also supersedes an older wire estimate on this path.
        return latest ? latest->wire_ns : 0;
    }
    long double packed_service_estimate(std::string const& identity, Worker const& worker, Job const& job, Kind kind,
                                       Resources const& capacity, Clock::time_point now) const
    {
        auto const unknown = std::numeric_limits<long double>::max();
        auto const width = job.requested.work_units;
        if (kind != Kind::GenerateGpu || job.requested.generation_output != GenerationOutput::Packed ||
            job.requested.independent_members || width < 2 || width > max_generation_batch_members) return unknown;

        // Packed work delivers each member in order. Price the missing width as
        // serial measured deliveries, including each smaller lease's setup.
        // Each component needs a matching receipt for its data path and current resource grant.
        std::array<long double, max_generation_batch_members + 1> finish;
        finish.fill(unknown); finish[0] = 0;
        Job smaller; smaller.requested = job.requested;
        for (unsigned members = 1; members < width; ++members)
        {
            smaller.requested.work_units = members;
            auto const grant = eligible(smaller, identity, worker, capacity, kind);
            if (!grant) continue;
            auto const cost = recent_cost(identity, worker, smaller.requested, kind, job.owner, grant->resources,
                now, false, nullptr, 0, /*require_path=*/true);
            if (cost == unknown) continue;
            for (unsigned covered = members; covered <= width; ++covered)
                if (finish[covered - members] != unknown)
                    finish[covered] = std::min(finish[covered], finish[covered - members] + cost);
        }
        return finish[width];
    }
    static void clear_slow_transfer(Worker& worker, Lease const& lease, std::string const& owner, std::string const& origin)
    {
        // A measured payload crosses the same path after a CPU grant changes.
        // Keep one wire observation for that path across all generation timings.
        for (auto& history : worker.histories)
            if (auto const& hint = history.slow_transfer; hint && hint->owner_generation == lease.owner_generation &&
                hint->origin == origin && history.matches_output(lease.task, lease.task.kind, owner))
                history.slow_transfer.reset();
    }
    struct DeliveryCost { long double ns = std::numeric_limits<long double>::max(); uint64_t assigned = 0; };
    static DeliveryCost delivery_cost(Worker const& worker, Task const& task, Kind kind, std::string const& owner, uint32_t threads)
    {
        DeliveryCost exact, prior;
        for (auto const& sample : worker.histories)
        {
            if (!sample.matches(task, kind, owner, threads, false)) continue;
            if (sample.independent == task.independent_members)
            {
                exact = {sample.cost(task.work_units), sample.assigned};
                if (sample.count) return exact;
            }
            // An ordinary contribution singleton and an independent stream
            // deliver the same chunks. Joint encoding has its own cost.
            else if (kind == Kind::GenerateGpu && (task.independent_members || task.work_units == 1))
                prior = {sample.cost(task.work_units, !sample.independent), sample.assigned};
        }
        if (prior.ns < exact.ns) return {prior.ns, std::max(prior.assigned, exact.assigned)};
        return exact;
    }
    using Nanoseconds = std::chrono::duration<long double, std::nano>;
    static long double pending_delivery_cost(std::vector<Job const*> const& deliveries, Worker const& worker,
                                             Job const& waiting, Candidate const& candidate, Clock::time_point now, bool& active)
    {
        auto const& task = waiting.requested;
        Job const* latest = nullptr;
        long double elapsed = 0;
        for (auto const* job : deliveries)
        {
            auto const& lease = *job->lease;
            auto const& completed = lease.task;
            if (job->owner != waiting.owner || job->granted_at < worker.route_since ||
                lease.worker_instance != worker.offer.instance || lease.endpoint != worker.offer.endpoint ||
                completed.kind != candidate.kind || completed.compatibility != task.compatibility ||
                completed.resources.cpu_threads != candidate.resources.cpu_threads || completed.k != task.k ||
                completed.strength != task.strength || completed.generation_output != task.generation_output) continue;
            // Packed batches and independent contributions send each member
            // separately. A pending singleton can bound a wider delivery.
            bool const serial_members = task.generation_output == GenerationOutput::Packed || task.independent_members;
            if (!(serial_members && completed.work_units == 1) &&
                (completed.independent_members != task.independent_members || completed.work_units != task.work_units)) continue;
            if (job->state == State::Finished)
            {
                if (!latest || job->unreported_finish > latest->unreported_finish) latest = job;
            }
            else { active = true; elapsed = std::max(elapsed, Nanoseconds(now - job->granted_at).count()); }
        }
        if (latest) return std::max(elapsed, Nanoseconds(latest->unreported_finish - latest->granted_at).count());
        return active ? elapsed : std::numeric_limits<long double>::max();
    }
    static long double remaining_on_lease(Worker const& worker, Job const& waiting, Job const& running, Clock::time_point now)
    {
        auto const& lease = *running.lease;
        auto const& held = lease.task.resources;
        auto const active_ns = delivery_cost(worker, lease.task, lease.task.kind, running.owner, held.cpu_threads).ns;
        auto const elapsed = Nanoseconds(now - running.granted_at).count();
        auto finish = active_ns - elapsed;
        if (finish <= 0)
        {
            // A shorter pipeline still pays setup for the whole lease. Allow
            // observed variation before spilling to a slower idle worker.
            auto const sample = std::find_if(worker.histories.begin(), worker.histories.end(), [&](auto const& item)
                { return item.matches(lease.task, lease.task.kind, running.owner, held.cpu_threads); });
            if (sample != worker.histories.end()) finish = sample->remaining_ns(lease.task.work_units, elapsed);
            if (finish <= 0 && sample != worker.histories.end() && !lease.task.independent_members && lease.task.work_units > 1)
                finish = sample->remaining_ns(lease.task.work_units, elapsed, true);
            if (finish <= 0 && lease.task.kind == Kind::GenerateGpu && lease.task.work_units > 1 &&
                (!lease.task.independent_members || (waiting.requested.independent_members && waiting.requested.work_units > 1)))
            {
                // A late batch can still be delivering its last member. Before
                // committing another whole pipeline, allow one measured
                // singleton on the running route to bound that wait.
                auto const ordinary = std::find_if(worker.histories.begin(), worker.histories.end(), [&](auto const& item)
                    { return !item.independent && item.matches(lease.task, lease.task.kind, running.owner, held.cpu_threads, false); });
                if (ordinary != worker.histories.end())
                {
                    auto const member = ordinary->cost(1, true);
                    if (member < std::numeric_limits<long double>::max()) finish = active_ns - elapsed + member;
                }
            }
            if (finish <= 0 && lease.task.kind == Kind::GenerateGpu && (lease.task.independent_members || lease.task.work_units == 1))
            {
                // A singleton delivers the same chunks as one member of an
                // independent pipeline. The next larger measured lease can
                // still bound its completion after its own samples run out.
                auto const pipeline = std::find_if(worker.histories.begin(), worker.histories.end(), [&](auto const& item)
                    { return item.independent && item.matches(lease.task, lease.task.kind, running.owner, held.cpu_threads, false); });
                if (pipeline != worker.histories.end()) finish = pipeline->remaining_ns(lease.task.work_units, elapsed, true);
            }
        }
        return finish;
    }
    struct PackedRelease
    {
        std::string const* worker = nullptr;
        Kind kind = Kind::GenerateGpu;
        long double ready_ns = 0, finish_ns = 0;
    };
    bool earlier_on_release(std::vector<Job*> const& queue, Job const& waiting, std::vector<Job const*> const& active,
        Availability const& free, std::string const& idle, Kind idle_kind, long double idle_ns, Clock::time_point now,
        bool slow_path, bool recent, long double* waiting_service, std::ostream* trace, PackedRelease* packed = nullptr,
        long double exact_idle_ns = 0, bool exact_packed_queue = false) const
    {
        struct Route
        {
            std::string const* identity;
            Worker const* worker;
            Resources held, capacity;
            Kind kind;
            long double ready;
            bool recheck;
        };
        std::vector<Route> routes;
        auto const unknown = std::numeric_limits<long double>::max();
        auto forecast = [&](std::string const& id, Worker const& worker, Task const& task, Kind kind,
                            std::string const& owner, Resources const& resources, long double elapsed = 0)
        {
            auto const cost = dispatch_cost(id, worker, task, kind, owner, resources, now, false, nullptr, elapsed);
            if (cost != unknown || !slow_path || kind != Kind::GenerateGpu || task.work_units <= 1 ||
                !task.independent_members || task.generation_output != GenerationOutput::Contributions) return cost;
            // Each independent member uses the singleton's resources and wire
            // format. Price a first batch as serial deliveries on this route
            // when the alternative already has a measured slow transfer.
            auto single = task; single.work_units = 1; single.independent_members = false;
            auto const member = recent_cost(id, worker, single, kind, owner, resources, now);
            return member == unknown ? unknown : member * task.work_units;
        };
        if (trace) *trace << " releases=" << (recent ? "recent" : "history");
        for (auto const* running : active)
        {
            auto const& lease = *running->lease;
            if (lease.worker_identity == idle && lease.task.kind == idle_kind) continue;
            auto const at = workers.find(lease.worker_identity);
            if (at == workers.end() || at->second.offer.instance != lease.worker_instance ||
                at->second.offer.endpoint != lease.endpoint || running->granted_at < at->second.route_since) continue;
            // The current owner's delivery predicts when the lease releases.
            // Each queued owner still needs its own estimate on this route.
            auto const& held = lease.task.resources;
            long double ready;
            bool recheck = false;
            if (exact_packed_queue)
            {
                // A private comparison cannot spend unmeasured time on an
                // old route, another owner's reservation, or a revised grant.
                if (running->owner != waiting.owner || running->staged_fresh || at->second.offer.capacity.slots != 1 ||
                    !fits(held, at->second.offer.capacity) ||
                    slow_transfer_cost(at->first, at->second, *running, lease.task.kind, now).wire_ns) continue;
                auto const elapsed = running->state == State::Running ? Nanoseconds(now - running->granted_at).count() : 0;
                auto const upper = recent_cost(at->first, at->second, lease.task, lease.task.kind,
                    running->owner, held, now, false, nullptr, elapsed, true);
                ready = upper == unknown ? unknown : upper - elapsed;
            }
            else if (recent)
            {
                auto const elapsed = Nanoseconds(now - running->granted_at).count();
                auto upper = forecast(at->first, at->second, lease.task, lease.task.kind, running->owner, held,
                    lease.task.work_units == 1 ? elapsed : 0);
                bool const packed = lease.task.generation_output == GenerationOutput::Packed;
                if (exact_idle_ns && packed && lease.task.kind == Kind::GenerateGpu && running->state == State::Running &&
                    (upper == unknown || upper <= elapsed))
                {
                    auto const observed = recent_cost(at->first, at->second, lease.task, lease.task.kind, running->owner,
                        held, now, false, nullptr, 0, true);
                    if (observed != unknown && observed <= elapsed)
                    {
                        // The task has missed its measured release. Recheck
                        // only within the spread actually seen on this grant.
                        auto const fastest = recent_cost(at->first, at->second, lease.task, lease.task.kind, running->owner,
                            held, now, true, nullptr, 0, true);
                        auto const bound = observed + (observed - fastest);
                        if (bound > elapsed) { upper = bound; recheck = true; }
                    }
                }
                bool const first_joint = upper == unknown && !lease.task.independent_members;
                if ((first_joint || upper <= elapsed) && lease.task.kind == Kind::GenerateGpu &&
                    (lease.task.generation_output == GenerationOutput::Contributions || packed) && lease.task.work_units > 1)
                {
                    // A first joint batch has no exact duration. Allow time for
                    // its members on this GPU before moving critical work to
                    // another route. A measured batch can still be sending its last member.
                    Job single; single.requested = running->requested;
                    single.requested.work_units = 1; single.requested.independent_members = false;
                    if (auto grant = eligible(single, at->first, at->second, held, lease.task.kind))
                    {
                        auto const member = dispatch_cost(at->first, at->second, single.requested, lease.task.kind,
                            running->owner, grant->resources, now, !packed && !first_joint);
                        if (member != unknown) upper = first_joint ? member * lease.task.work_units : upper + member;
                    }
                }
                ready = upper == unknown ? unknown : upper - elapsed;
            }
            else ready = remaining_on_lease(at->second, waiting, *running, now);
            bool const usable = ready > 0 && ready < idle_ns && ready < Nanoseconds(running->expires - now).count();
            if (trace) *trace << " active_release={worker=" << at->first << " job=" << running->status_id
                << " members=" << lease.task.work_units << " cpus=" << held.cpu_threads
                << " host_bytes=" << held.host_bytes << " gpu_bytes=" << held.gpu_bytes
                << " remaining_ns=" << (ready == unknown ? -1 : ready) << " usable=" << usable << '}';
            if (!usable) continue;
            auto capacity = free.at(at->first);
            capacity.slots += held.slots; capacity.cpu_threads += held.cpu_threads;
            capacity.host_bytes += held.host_bytes; capacity.gpu_bytes += held.gpu_bytes;
            routes.push_back({&at->first, &at->second, held, capacity, lease.task.kind, ready, recheck});
        }
        // Predict the owner's ready queue on the routes that can release
        // capacity before this idle worker would deliver. Reuse each lease's
        // resources and use a worker's unreserved capacity only once.
        bool earlier_singleton = false;
        for (auto const* job : queue)
        {
            if (job->staged_fresh) continue;
            bool const quote = packed && job == &waiting;
            auto const* preferred = job->preferred && now < job->preferred->until ? &*job->preferred : nullptr;
            if (packed && preferred && !(quote && exact_packed_queue)) return false;
            bool const later_shape = earlier_singleton && (job->requested.work_units != waiting.requested.work_units ||
                job->requested.generation_output != waiting.requested.generation_output);
            bool priced = false, unpriced = false;
            auto const* pinned = quote && exact_packed_queue ? preferred : nullptr;
            auto const deadline = Nanoseconds((pinned ? std::min(job->start_by, pinned->until) : job->start_by) - now).count();
            auto best = routes.end();
            auto finish = idle_ns;
            Resources required;
            for (auto at = routes.begin(); at != routes.end(); ++at)
            {
                if (pinned && (at->kind != Kind::GenerateGpu ||
                    !preferred_route(*pinned, *at->identity, at->worker->offer))) continue;
                auto const limit = at->recheck ? std::min({finish, exact_idle_ns, deadline}) : finish;
                bool const can_start = at->ready < deadline && at->ready < limit;
                if (!can_start && !later_shape) continue;
                WaitReason reason = WaitReason::None;
                auto const next = eligible(*job, *at->identity, *at->worker, at->capacity, at->kind, trace ? &reason : nullptr);
                if (!next)
                {
                    if (trace) *trace << " ineligible={job=" << job->status_id << " worker=" << *at->identity
                        << " reason=" << unsigned(reason) << '}';
                    continue;
                }
                // A released reservation may be larger than the worker's revised offer.
                auto const& offered = at->worker->offer.capacity;
                if ((packed || at->recheck) && !fits(next->resources, offered)) continue;
                if ((quote || exact_packed_queue) &&
                    (offered.slots != 1 || slow_transfer_cost(*at->identity, *at->worker, *job, next->kind, now).wire_ns)) continue;
                auto cost = quote || at->recheck || exact_packed_queue ? recent_cost(*at->identity, *at->worker, job->requested,
                    next->kind, job->owner, next->resources, now, false, nullptr, 0, at->recheck || exact_packed_queue) :
                    recent ? forecast(*at->identity, *at->worker, job->requested, next->kind, job->owner, next->resources) :
                    delivery_cost(*at->worker, job->requested, next->kind, job->owner, next->resources.cpu_threads).ns;
                bool estimated = false;
                if (!quote && !at->recheck && !exact_packed_queue && recent && cost == unknown && job->finite &&
                    job->requested.generation_output == GenerationOutput::Packed &&
                    !slow_transfer_cost(*at->identity, *at->worker, *job, next->kind, now).wire_ns)
                {
                    cost = packed_service_estimate(*at->identity, *at->worker, *job, next->kind, at->capacity, now);
                    estimated = cost != unknown;
                }
                if (trace) *trace << " queued_route={job=" << job->status_id << " worker=" << *at->identity
                    << " cpus=" << next->resources.cpu_threads << " host_bytes=" << next->resources.host_bytes
                    << " cost_ns=" << (cost == unknown ? -1 : cost) << (estimated ? " estimated=1}" : "}");
                priced |= cost != unknown; unpriced |= cost == unknown;
                if (!can_start || cost >= limit - at->ready) continue;
                best = at; finish = at->ready + cost; required = next->resources;
            }
            if (best == routes.end())
            {
                // Give a later shape without a service price its own dispatch
                // decision after establishing this singleton's earlier finish.
                if (later_shape && unpriced && !priced) continue;
                if (trace) *trace << " queue_blocker={job=" << job->status_id << " members=" << job->requested.work_units
                    << " output=" << unsigned(job->requested.generation_output) << " deadline_ns=" << deadline << '}';
                return false;
            }
            if (job == &waiting)
            {
                if (quote) { *packed = {best->identity, best->kind, best->ready, finish}; return true; }
                if (waiting_service) *waiting_service = finish - best->ready;
                // This request and the work ahead of it fit before the slow
                // transfer would finish. Later jobs get their own choice of route.
                if (slow_path) return true;
                earlier_singleton = idle_ns != unknown && waiting.requested.work_units == 1 &&
                    (waiting.finite || waiting.other_work_until != Clock::time_point{});
            }
            best->ready = finish;
            if (!fits(required, best->held))
                for (auto& route : routes)
                    if (&route != &*best && route.worker == best->worker) route.capacity = route.held;
        }
        return true;
    }
    long double packed_cost(Job const& job, std::string const& id, Worker const& worker, Candidate const& grant,
        Clock::time_point now, bool lower, bool dated_sample) const
    {
        DatedCost dated;
        auto const cost = recent_cost(id, worker, job.requested, grant.kind, job.owner, grant.resources, now, lower,
            dated_sample ? &dated : nullptr);
        // An older full-batch upper bound must beat the possible split.
        return cost == std::numeric_limits<long double>::max() && dated.samples ? static_cast<long double>(dated.low) : cost;
    }
    bool faster_packed_split(Job const& job, std::string const& id, Resources const& free,
        long double finish, Clock::time_point now, bool dated_sample = false) const
    {
        // A worker can offer several slots. Compare smaller leases in waves that fit its resources.
        auto const width = uint32_t(job.requested.work_units);
        auto const& worker = workers.at(id);
        Job smaller; smaller.owner = job.owner; smaller.requested = job.requested;
        std::array<long double, max_generation_batch_members + 1> split;
        split.fill(finish); split[0] = 0;
        for (uint32_t members = 1; members < width; ++members)
        {
            smaller.requested.work_units = members;
            for (auto kind : {Kind::GenerateGpu, Kind::GenerateCpu})
                if (auto grant = eligible(smaller, id, worker, free, kind))
                {
                    auto const cost = packed_cost(smaller, id, worker, *grant, now, false, dated_sample);
                    if (cost >= finish) continue;
                    auto const lanes = free.parallel_tasks(grant->resources);
                    for (uint32_t filled = members; filled <= width; ++filled)
                        for (uint32_t count = 1; count <= std::min(lanes, filled / members); ++count)
                            split[filled] = std::min(split[filled], split[filled - count * members] + cost);
                }
        }
        return split[width] < finish;
    }
    std::vector<Job*> packed_release_queue(Job& job, std::vector<Job const*>& active, bool submitted = false)
    {
        std::vector<Job*> queue;
        for (auto& [key, other] : jobs)
        {
            if (&other == &job) continue;
            if (other.state == State::Queued && owners.contains(other.owner))
            {
                if (other.owner != job.owner) return {};
                if (submitted && other.requested.sequence > job.requested.sequence) continue;
                if (queue.size() == max_status_page_size) return {};
                queue.push_back(&other);
            }
            else if ((other.state == State::Granted || other.state == State::Running) &&
                other.lease->task.kind != Kind::Pack && active_owner(other)) active.push_back(&other);
        }
        std::sort(queue.begin(), queue.end(), [](auto const* a, auto const* b)
        { return a->requested.sequence < b->requested.sequence; });
        queue.push_back(&job);
        return queue;
    }
    uint64_t queued_packed_finish(Job& job, Clock::time_point now)
    {
        auto const& task = job.requested;
        if (task.kind == Kind::Pack || task.generation_output != GenerationOutput::Packed || task.independent_members ||
            task.work_units != 1 || job.start_by <= now || (job.preferred && now >= job.preferred->until)) return 0;
        auto const horizon = Nanoseconds(std::chrono::milliseconds(options.lease_ms)).count();
        if (job.state == State::Granted)
        {
            // The broker can grant between Acquire returning queued and the
            // observation. Price that exact unstarted grant when it still fits.
            auto const& lease = *job.lease;
            auto const at = workers.find(lease.worker_identity);
            if (at == workers.end() || !active_owner(job) || now >= job.expires ||
                at->second.offer.instance != lease.worker_instance || at->second.offer.endpoint != lease.endpoint ||
                job.granted_at < at->second.route_since ||
                (job.preferred && (lease.task.kind != Kind::GenerateGpu ||
                    !preferred_route(*job.preferred, at->first, at->second.offer))) ||
                slow_transfer_cost(at->first, at->second, job, lease.task.kind, now).wire_ns) return 0;
            auto const grant = eligible(job, at->first, at->second, at->second.offer.capacity, lease.task.kind);
            if (!grant || grant->resources != lease.task.resources) return 0;
            auto const finish = recent_cost(at->first, at->second, task, grant->kind, job.owner, grant->resources,
                now, false, nullptr, 0, true);
            return finish < horizon ? uint64_t(std::ceil(finish)) : 0;
        }
        if (job.state != State::Queued) return 0;
        std::vector<Job const*> active;
        auto const queue = packed_release_queue(job, active, true);
        PackedRelease result;
        if (queue.empty() || !earlier_on_release(queue, job, active, available(), {}, Kind::GenerateAny, horizon,
                now, false, true, nullptr, nullptr, &result, 0, true)) return 0;
        return uint64_t(std::ceil(result.finish_ns));
    }
    std::optional<PackedRelease> packed_route_on_release(Job& job, Availability const& free,
        Clock::time_point now, std::ostream* trace)
    {
        std::vector<Job const*> active;
        auto const queue = packed_release_queue(job, active);
        if (queue.empty()) return {};
        auto const horizon = std::chrono::milliseconds(options.lease_ms);
        job.start_by = now + horizon;
        PackedRelease result;
        if (!earlier_on_release(queue, job, active, free, {}, Kind::GenerateAny, Nanoseconds(horizon).count(),
                now, false, true, nullptr, trace, &result)) return {};
        if (faster_packed_split(job, *result.worker, workers.at(*result.worker).offer.capacity,
                result.finish_ns - result.ready_ns, now)) return {};

        Job single; single.owner = job.owner; single.requested = job.requested; single.requested.work_units = 1;
        auto const unknown = std::numeric_limits<long double>::max();
        for (auto const& [id, worker] : workers)
        {
            if (id == *result.worker) continue;
            auto const& offered = worker.offer.capacity;
            long double delay = 0;
            if (offered.slots == 1 && !free.at(id).slots)
            {
                long double earliest = unknown;
                for (auto const* running : active)
                {
                    auto const& lease = *running->lease;
                    if (lease.worker_identity != id || lease.worker_instance != worker.offer.instance ||
                        lease.endpoint != worker.offer.endpoint || running->granted_at < worker.route_since) continue;
                    auto const elapsed = Nanoseconds(now - running->granted_at).count();
                    auto const price = running->state == State::Running && !running->observed ?
                        recent_cost(id, worker, lease.task, lease.task.kind, running->owner, lease.task.resources, now, true) : unknown;
                    auto const left = price == unknown ? 0 : std::min(price - elapsed, Nanoseconds(running->expires - now).count());
                    earliest = std::min(earliest, std::max(0.L, left));
                }
                if (earliest != unknown) delay = earliest;
            }
            for (auto kind : {Kind::GenerateGpu, Kind::GenerateCpu})
                if (auto grant = eligible(single, id, worker, offered, kind))
                {
                    auto const measured = packed_cost(single, id, worker, *grant, now, true, false);
                    auto const hint = slow_transfer_cost(id, worker, single, kind, now).wire_ns;
                    auto const delivered = measured == unknown && !hint ? packed_singleton_wire(id, worker, single, kind, now) : 0;
                    auto const wire = hint ? hint : static_cast<long double>(delivered);
                    auto const service = std::max(measured == unknown ? 0 : measured, wire);
                    if (trace) *trace << " singleton={worker=" << id << " kind=" << unsigned(kind) << " wait_ns=" << delay
                        << " measured_ns=" << (measured == unknown ? -1 : measured) << " wire_ns=" << wire
                        << (delivered ? " wire_source=delivery}" : "}");
                    // Leave unmeasured workers available for exploration unless their live link already rules out a useful singleton.
                    if (!service || delay + service <= result.finish_ns) return {};
                }
        }
        return result;
    }
    void schedule()
    {
        auto capacity = available();
        std::map<std::string, std::vector<Job*>> queued;
        std::vector<Job const*> active_generation;
        std::map<std::string, std::vector<Job const*>> pending_delivery;
        auto const recent = Clock::now() - std::chrono::milliseconds(options.lease_ms);
        for (auto& [key, job] : jobs)
            if (job.state == State::Queued && owners.contains(job.owner)) queued[job.owner].push_back(&job);
            else if ((job.state == State::Granted || job.state == State::Running) &&
                job.lease->task.kind != Kind::Pack && !job.staged_fresh && active_owner(job))
            {
                active_generation.push_back(&job);
                if (!job.observed) pending_delivery[job.lease->worker_identity].push_back(&job);
            }
            else if (job.state == State::Finished && job.unreported_finish != Clock::time_point{} &&
                job.lease->task.kind != Kind::Pack && !job.staged_fresh && job.unreported_finish > recent && active_owner(job))
                pending_delivery[job.lease->worker_identity].push_back(&job);
        for (auto& [owner, queue] : queued)
            std::sort(queue.begin(), queue.end(), [](Job const* a, Job const* b)
            { return a->requested.sequence < b->requested.sequence; });
        // Weighted virtual service chooses among ready owners. Idle shares are
        // lent immediately; queued incompatible work does not block peers.
        for (;;)
        {
            advance_service_floor();
            std::vector<std::string> waiting;
            for (auto const& [key, queue] : queued) if (!queue.empty()) waiting.push_back(key);
            if (waiting.empty()) return;
            auto start = std::upper_bound(waiting.begin(), waiting.end(), last_owner);
            std::rotate(waiting.begin(), start, waiting.end());
            std::stable_sort(waiting.begin(), waiting.end(), [&](std::string const& a, std::string const& b)
            { return owners.at(a).service < owners.at(b).service; });
            bool granted = false;
            for (auto const& owner_id : waiting)
            {
                auto& queue = queued.at(owner_id);
                std::vector<std::string> candidates;
                for (auto const& [identity, worker] : workers) candidates.push_back(identity);
                auto worker_start = std::upper_bound(candidates.begin(), candidates.end(), last_worker);
                std::rotate(candidates.begin(), worker_start, candidates.end());
                std::string chosen;
                Kind chosen_kind = Kind::GenerateCpu;
                Resources chosen_resources;
                auto const now = Clock::now();
                // A wide request can wait for the busy GPU while a smaller
                // request from the same owner finishes on the idle GPU.
                auto job_it = std::find_if(queue.begin(), queue.end(), [&](Job const* job)
                {
                    chosen.clear();
                    auto const unknown = std::numeric_limits<long double>::max();
                    auto const other_work = Nanoseconds(job->other_work_until - now).count();
                    bool const bounded = job->other_work_until != Clock::time_point{};
                    long double best_cost = unknown, measured_cost = unknown;
                    SlowTransferPrice transfer;
                    uint64_t oldest_age = 0;
                    std::optional<std::ostringstream> trace;
                    if (pos2gpu::plot_runtime_options().phase_timing && job->requested.kind != Kind::Pack)
                        trace.emplace() << std::fixed << std::setprecision(0);
                    bool const trace_candidates = trace && job->finite;
                    auto const trace_candidate = [&](std::string const& identity, Worker const& worker, Kind kind, Resources const* demand)
                    {
                        *trace << " candidate={worker=" << identity << " kind=" << unsigned(kind)
                            << " capacity_revision=" << worker.offer.capacity_revision;
                        if (demand) *trace << " cpus=" << demand->cpu_threads << " host_bytes=" << demand->host_bytes
                            << " gpu_bytes=" << demand->gpu_bytes << " slots=" << demand->slots;
                    };
                    auto const grant = [&](char const* reason)
                    {
                        if (trace)
                        {
                            static constexpr std::array outputs{"packed", "contributions", "fresh"};
                            *trace << " at_ns=" << Nanoseconds(now.time_since_epoch()).count() << " job=" << job->status_id
                                << " worker=" << chosen << " kind=" << unsigned(chosen_kind) << " members=" << job->requested.work_units
                                << " output=" << outputs.at(size_t(job->requested.generation_output))
                                << " cpus=" << chosen_resources.cpu_threads << " host_bytes=" << chosen_resources.host_bytes
                                << " gpu_bytes=" << chosen_resources.gpu_bytes << " other_work_ns=" << (bounded ? other_work : -1)
                                << " cost_ns=" << (best_cost == unknown ? -1 : best_cost)
                                << " measured_ns=" << (measured_cost == unknown ? -1 : measured_cost)
                                << " wire_ns=" << transfer.wire_ns << " assignment_age=" << oldest_age
                                << " finite=" << job->finite << " decision=" << reason;
                            if (transfer.wire_ns) *trace << " startup_ns=" << transfer.startup_ns << " full_transfer_price=" << transfer.complete;
                            std::fprintf(stderr, "[grow-broker-timing] phase=grant%s\n", trace->str().c_str());
                        }
                        return true;
                    };
                    auto const earlier = [&](long double cost, bool recent = false, long double* service = nullptr)
                    {
                        long double exact_idle_ns = 0;
                        if (recent && (job->finite || bounded) && cost != unknown && chosen_kind == Kind::GenerateGpu &&
                            job->requested.generation_output == GenerationOutput::Packed && job->requested.work_units == 1)
                        {
                            auto const direct = recent_cost(chosen, workers.at(chosen), job->requested, chosen_kind,
                                job->owner, chosen_resources, now, true, nullptr, 0, true);
                            if (direct != unknown) exact_idle_ns = direct;
                            if (transfer.complete) exact_idle_ns = std::max(exact_idle_ns, transfer.wire_ns + transfer.startup_ns);
                        }
                        return earlier_on_release(queue, *job, active_generation, capacity, chosen, chosen_kind,
                            cost, now, transfer.wire_ns > 0, recent, service, trace ? &*trace : nullptr, nullptr, exact_idle_ns);
                    };
                    // Prefetch may take its own idle lane only when every
                    // submitted ordinary request has already been considered.
                    if (job->staged_fresh && (waiting.size() != 1 || queue.size() != 1)) return false;
                    if (job->preferred && now < job->preferred->until)
                    {
                        auto const& preferred = *job->preferred;
                        auto target = workers.find(preferred.identity);
                        if (target != workers.end() && preferred_route(preferred, target->first, target->second.offer))
                        {
                            auto const& worker = target->second;
                            auto const& available = capacity.at(target->first);
                            if (auto selected = eligible(*job, target->first, worker, available, Kind::GenerateGpu))
                            {
                                chosen = target->first; chosen_kind = selected->kind; chosen_resources = selected->resources;
                                if (trace_candidates)
                                {
                                    trace_candidate(target->first, worker, chosen_kind, &chosen_resources);
                                    *trace << " pricing=preferred}";
                                }
                                return grant(job->staged_fresh ? "staged_fresh" : "preferred");
                            }
                            // A busy target holds only this member. A paused or
                            // resized offer releases the preference immediately.
                            if (eligible(*job, target->first, worker, worker.offer.capacity, Kind::GenerateGpu)) return false;
                        }
                    }
                    if (job->staged_fresh) return false;
                    bool const gpu = job->requested.kind == Kind::GenerateGpu || job->requested.kind == Kind::GenerateAny;
                    bool explore = false, awaiting_first = false, incumbent = false;
                    DatedRoutes dated_routes;
                    std::optional<Job> fresh_singleton;
                    if (job->finite && job->requested.generation_output == GenerationOutput::Fresh &&
                        job->requested.work_units > 1 && queue.size() == 1 && waiting.size() == 1)
                    {
                        auto& member = fresh_singleton.emplace().requested;
                        member = job->requested; member.work_units = 1;
                        member.generation_output = GenerationOutput::Packed;
                    }
                    long double fresh_trial_ns = unknown;
                    uint32_t fresh_trial_cpu_change = UINT32_MAX;
                    std::string const* fresh_trial_worker = nullptr;
                    Candidate fresh_trial{};
                    for (auto const& identity : candidates)
                    {
                        auto& worker = workers.at(identity);
                        for (auto const kind : {Kind::GenerateGpu, Kind::GenerateCpu, Kind::Pack})
                        {
                            auto const& available = capacity.at(identity);
                            bool const trace_route = trace_candidates && (job->requested.kind == kind || (job->requested.kind == Kind::GenerateAny &&
                                kind != Kind::Pack && (!job->requested.independent_members || kind == Kind::GenerateGpu) &&
                                (worker.offer.capabilities & capability(kind))));
                            WaitReason rejected = WaitReason::None;
                            std::optional<Resources> rejected_resources;
                            auto selected = eligible(*job, identity, worker, available, kind,
                                trace_route ? &rejected : nullptr, trace_route ? &rejected_resources : nullptr);
                            if (!selected)
                            {
                                if (trace_route)
                                {
                                    if (rejected_resources && worker.offer.admission == WorkerAdmission::Accepting &&
                                        fits(*rejected_resources, worker.offer.capacity)) rejected = reserved_reason(rejected);
                                    trace_candidate(identity, worker, kind, rejected_resources ? &*rejected_resources : nullptr);
                                    *trace << " reason=" << wait_reason_name(rejected) << " free_cpus=" << available.cpu_threads
                                        << " free_host_bytes=" << available.host_bytes << " free_gpu_bytes=" << available.gpu_bytes
                                        << " free_slots=" << available.slots << '}';
                                }
                                continue;
                            }
                            auto const sample = delivery_cost(worker, job->requested, selected->kind, job->owner, selected->resources.cpu_threads);
                            auto const slow = slow_transfer_cost(identity, worker, *job, selected->kind, now, &selected->resources);
                            auto const wire = slow.wire_ns;
                            auto cost = sample.ns;
                            bool exceeds_overlap = false;
                            if (job->finite || bounded)
                            {
                                DatedCost dated;
                                auto const prior = dispatch_cost(identity, worker, job->requested, selected->kind, job->owner,
                                    selected->resources, now, bounded, pending_delivery.contains(identity) ? nullptr : &dated);
                                auto const estimate = job->finite && !wire && prior == unknown ?
                                    packed_service_estimate(identity, worker, *job, selected->kind, available, now) : unknown;
                                auto member_ns = unknown;
                                auto cpu_change = UINT32_MAX;
                                if (fresh_singleton && prior == unknown && !incumbent && !pending_delivery.contains(identity))
                                {
                                    if (available == worker.offer.capacity)
                                        cpu_change = fresh_cpu_change(identity, worker, *job, *selected, now);
                                    if (cpu_change < fresh_trial_cpu_change)
                                    { fresh_trial_cpu_change = cpu_change; fresh_trial_worker = &identity; fresh_trial = *selected; }
                                    else if (fresh_trial_cpu_change == UINT32_MAX)
                                        if (auto member = eligible(*fresh_singleton, identity, worker, available, selected->kind))
                                        {
                                            member_ns = recent_cost(identity, worker, fresh_singleton->requested, member->kind,
                                                job->owner, member->resources, now, false, nullptr, 0, /*require_path=*/true);
                                            if (member_ns < fresh_trial_ns)
                                            { fresh_trial_ns = member_ns; fresh_trial_worker = &identity; fresh_trial = *selected; }
                                        }
                                }
                                if (trace_route)
                                {
                                    trace_candidate(identity, worker, selected->kind, &selected->resources);
                                    *trace << " recent_ns=" << (prior == unknown ? -1 : prior)
                                        << " history_ns=" << (sample.ns == unknown ? -1 : sample.ns) << " wire_ns=" << wire;
                                    if (estimate != unknown) *trace << " estimate_ns=" << estimate;
                                    if (member_ns != unknown) *trace << " packed_singleton_ns=" << member_ns;
                                    if (cpu_change != UINT32_MAX) *trace << " fresh_cpu_change=" << cpu_change;
                                    if (dated.samples) *trace << " dated_low_ns=" << dated.low
                                        << " dated_high_ns=" << dated.high << " dated_samples=" << dated.samples;
                                    *trace << '}';
                                }
                                if (auto const service = prior != unknown ? prior : estimate; job->finite && !wire && service != unknown)
                                {
                                    if (!incumbent || service < best_cost)
                                    {
                                        incumbent = true; chosen = identity; chosen_kind = selected->kind;
                                        chosen_resources = selected->resources; best_cost = service; measured_cost = prior; transfer = {};
                                        explore = awaiting_first = false;
                                    }
                                    continue;
                                }
                                if (job->finite)
                                {
                                    if (incumbent) continue;
                                    if (!wire) dated_routes.observe(identity, *selected, dated);
                                }
                                else
                                {
                                    // A new job may have a little parallel work, but too little
                                    // to hide even this route's fastest matching delivery.
                                    auto const lower = prior < std::numeric_limits<long double>::max() ? prior :
                                        dated.samples >= 2 ? static_cast<long double>(dated.low) : std::numeric_limits<long double>::max();
                                    exceeds_overlap = lower < std::numeric_limits<long double>::max() && lower > other_work;
                                    if (exceeds_overlap) cost = sample.ns == std::numeric_limits<long double>::max() ? lower : std::max(cost, lower);
                                }
                            }
                            uint64_t const age = assignments - sample.assigned;
                            bool const unmeasured = sample.ns == std::numeric_limits<long double>::max();
                            if (wire)
                            {
                                auto const fresh = wire + slow.startup_ns;
                                cost = cost == unknown ? fresh : std::max(cost, fresh);
                            }
                            // A worker with spare slots can still be sending
                            // its first delivery. Finish can free the last
                            // slot before the owner accepts the last frame.
                            bool active_trial = false;
                            if (unmeasured && !wire && !exceeds_overlap && !pending_delivery.empty())
                            {
                                auto const pending = pending_delivery.find(identity);
                                if (pending != pending_delivery.end())
                                    cost = pending_delivery_cost(pending->second, worker, *job, *selected, now, active_trial);
                            }
                            bool const provisional = cost != sample.ns;
                            // Revisit measured GPU routes during enough
                            // parallel work to cover their delivery time.
                            bool const trial = !wire && !provisional && !exceeds_overlap && (!sample.assigned || (unmeasured && age >= 8) ||
                                (age >= 32 && (!gpu || cost <= other_work)));
                            if (chosen.empty() || (trial && (!explore || age > oldest_age)) ||
                                (!trial && !explore && std::pair(active_trial, cost) < std::pair(awaiting_first, best_cost)))
                            { chosen = identity; chosen_kind = selected->kind; chosen_resources = selected->resources;
                            best_cost = cost; measured_cost = sample.ns; transfer = slow; oldest_age = age;
                            explore = trial; awaiting_first = active_trial; }
                        }
                    }
                    if (chosen.empty()) return false;
                    // A finite group has no independent delivery to hide a new route's trial.
                    // A recent exact-width route can release in time for every ready request.
                    if (job->finite)
                    {
                        if (waiting.size() == 1 && earlier(incumbent || transfer.wire_ns > 0 ? best_cost : unknown, true)) return false;
                        // Older receipts only compare immediately available workers.
                        // Overlapping intervals leave the ordinary trial order in place.
                        if (!incumbent && dated_routes.separated())
                        {
                            chosen = *dated_routes.worker; chosen_kind = dated_routes.route.kind; chosen_resources = dated_routes.route.resources;
                            best_cost = measured_cost = dated_routes.fastest.high; transfer = {};
                        }
                        else if (!incumbent && fresh_trial_worker)
                        {
                            // A comparable whole receipt or a validated singleton guides this ready grant.
                            // Neither prices this whole group on its current grant.
                            chosen = *fresh_trial_worker; chosen_kind = fresh_trial.kind; chosen_resources = fresh_trial.resources;
                            best_cost = measured_cost = unknown; oldest_age = 0;
                            return grant(fresh_trial_cpu_change == UINT32_MAX ? "finite_fresh_trial" : "finite_fresh_cpu_change");
                        }
                        return grant("finite");
                    }
                    // The owner can see planned fill work beyond the ready queue. A partial transfer
                    // bounds only the wire and cannot establish that the next whole delivery fits.
                    if (!awaiting_first && (!transfer.wire_ns || transfer.complete) && best_cost <= other_work)
                        return grant("covered_by_other_work");
                    // Elapsed time on an unfinished first task is a floor,
                    // not evidence that its other slots are quicker. Let a
                    // measured route serve a queue it can handle before the
                    // jobs' deadlines. Other owners retain normal admission.
                    if (awaiting_first && waiting.size() == 1)
                        return !earlier(unknown) && grant("first_delivery_pending");
                    if (chosen_kind == Kind::Pack || waiting.size() != 1) return grant("shared_queue");
                    if (best_cost == std::numeric_limits<long double>::max())
                    {
                        // A newcomer may need an entire member to establish its link rate.
                        // Try it when the owner can overlap a measured member, or when
                        // the established GPUs cannot clear this owner's ready queue.
                        long double service = 0;
                        return (!bounded || chosen_kind != Kind::GenerateGpu || job->requested.work_units != 1 ||
                            job->requested.generation_output != GenerationOutput::Contributions ||
                            !earlier(best_cost, true, &service) || service <= other_work) && grant("unmeasured");
                    }
                    if (explore) return grant("trial");
                    return !earlier(best_cost) && (!bounded || !earlier(best_cost, true)) && grant("no_earlier_release");
                });
                if (job_it != queue.end())
                {
                    auto& job = **job_it;
                    auto const& identity = chosen;
                    auto& worker = workers.at(identity);
                    if (assignments == UINT64_MAX)
                    {
                        assignments = 0;
                        for (auto& [id, value] : workers) for (auto& sample : value.histories) sample.assigned = 0;
                    }
                    job.assignment = ++assignments;
                    if (!job.staged_fresh)
                        history(worker, job.requested, chosen_kind, job.owner, chosen_resources.cpu_threads).assigned = job.assignment;
                    auto& owner = owners.at(owner_id);
                    Lease lease; lease.token = random_token(); lease.epoch = epoch; lease.owner_identity = owner.identity;
                    lease.broker_identity = broker_identity; lease.broker_node_id = broker_node_id;
                    lease.owner_id = owner.session.owner_id; lease.owner_session = owner.session.token;
                    lease.owner_generation = owner.session.generation; lease.worker_identity = identity;
                    lease.worker_instance = worker.offer.instance; lease.endpoint = worker.offer.endpoint;
                    lease.task = job.requested; lease.task.kind = chosen_kind; lease.task.resources = chosen_resources; lease.ttl_ms = options.lease_ms;
                    job.lease = std::move(lease); job.state = State::Granted;
                    subtract(capacity.at(identity), chosen_resources); queue.erase(job_it);
                    job.granted_at = job.touched = now;
                    job.expires = now + std::chrono::milliseconds(options.lease_ms);
                    if (chosen_kind != Kind::Pack && !job.staged_fresh)
                    { active_generation.push_back(&job); pending_delivery[identity].push_back(&job); }
                    last_owner = owner_id; last_worker = identity; granted = true;
                    auto const share = options.owner_shares.find(owner.session.owner_id);
                    owner.service += static_cast<long double>(job.requested.kind == Kind::Pack ? 1 : job.requested.work_units) /
                        (share == options.owner_shares.end() ? 1 : share->second);
                    job.owner_service = owner.service;
                    // Reconsider all waiting owners after every assignment.
                    break;
                }
            }
            if (!granted) return;
        }
    }
    void check_host_partitions(std::string const& identity, WorkerHardware const& hardware) const
    {
        if (!options.admit_worker) return;
        options.admit_worker(identity, hardware);
        // A second executor (often a second GPU) shares the host, but not
        // the first executor's slots. Charge the whole service partition,
        // including currently idle memory, once per registered identity.
        auto used = hardware.partition;
        used.slots = 0;
        Resources bound{hardware.logical_cpus, 0, hardware.total_host_bytes, hardware.total_gpu_bytes};
        for (auto const& [peer, worker] : workers)
        {
            auto const& h = worker.offer.hardware;
            if (peer == identity || h.host != hardware.host) continue;
            bound.cpu_threads = std::min(bound.cpu_threads, h.logical_cpus);
            bound.host_bytes = std::min(bound.host_bytes, h.total_host_bytes);
            auto share = h.partition;
            share.slots = 0;
            if (h.gpu_identity != hardware.gpu_identity) share.gpu_bytes = 0;
            else bound.gpu_bytes = std::min(bound.gpu_bytes, h.total_gpu_bytes);
            auto available = bound;
            require(fits(used, available), "worker hardware changed. Check the other offers on this host");
            subtract(available, used);
            require(fits(share, available), "combined worker offers exceed this host's CPU, RAM or GPU memory. Reduce the offers or stop a worker on this host");
            used.cpu_threads += share.cpu_threads;
            used.host_bytes += share.host_bytes;
            used.gpu_bytes += share.gpu_bytes;
        }
    }
    void check_capacity(std::string const& identity, Resources capacity, Job const* releasing = nullptr) const
    {
        require(capacity.slots && capacity.host_bytes, "invalid refreshed worker capacity");
        for (auto const& [key, job] : jobs)
            if (&job != releasing && reserved(job) && job.lease->worker_identity == identity)
                subtract(capacity, job.lease->task.resources);
    }
    void check_profiles(WorkerOffer const& offer, std::vector<GenerationProfile> const& profiles, uint32_t threads = 0) const
    {
        require(profiles.size() <= max_generation_profiles, "too many generation profiles");
        for (auto it = profiles.begin(); it != profiles.end(); ++it)
        {
            auto const& value = *it;
            require((value.kind == Kind::GenerateCpu || value.kind == Kind::GenerateGpu) &&
                (offer.capabilities & capability(value.kind)) && value.k >= offer.min_k && value.k <= offer.max_k &&
                pos2gpu::supported_plot_parameters(value.k, value.strength) && value.cpu_threads == (threads ? threads : offer.generation_threads) &&
                value.resources.cpu_threads == value.cpu_threads && value.resources.slots == 1 && value.resources.host_bytes &&
                (value.kind == Kind::GenerateGpu || (!value.resources.gpu_bytes && !value.independent_unavailable)) &&
                value.max_batch_members && value.max_batch_members <= max_generation_batch_members,
                "invalid generation resource profile");
            require(std::none_of(profiles.begin(), it, [&](GenerationProfile const& old)
                { return old.kind == value.kind && old.k == value.k && old.strength == value.strength && old.cpu_threads == value.cpu_threads; }),
                "duplicate generation resource profile");
        }
    }
    void update_capacity(Lease const& lease, std::optional<CapacityUpdate> const& update, Job const& releasing)
    {
        if (!update) return;
        auto worker = workers.find(lease.worker_identity);
        require(worker != workers.end() && worker->second.offer.instance == lease.worker_instance,
                "capacity update targets a stale worker instance");
        auto& offer = worker->second.offer;
        require(update->revision, "capacity update revision must be positive");
        if (update->revision < offer.capacity_revision) return;
        if (update->revision == offer.capacity_revision)
        {
            require(update->capacity == offer.capacity && (!update->generation_profiles ||
                *update->generation_profiles == offer.generation_profiles), "capacity revision changed its value"); return;
        }
        auto const threads = update->generation_profiles && !update->generation_profiles->empty() ?
            update->generation_profiles->front().cpu_threads : std::min(offer.generation_threads, std::max(1u, update->capacity.cpu_threads));
        require(threads && threads <= std::max(1u, update->capacity.cpu_threads),
            "capacity is below the worker generation CPU policy");
        if (update->generation_profiles) check_profiles(offer, *update->generation_profiles, threads);
        else check_profiles(offer, offer.generation_profiles, threads);
        check_capacity(lease.worker_identity, update->capacity, &releasing);
        offer.capacity = update->capacity; offer.capacity_revision = update->revision;
        if (offer.capacity.gpu_bytes) offer.gpu_recovery.clear();
        offer.generation_threads = threads;
        if (update->generation_profiles) offer.generation_profiles = *update->generation_profiles;
        worker->second.seen = Clock::now();
    }
    bool make_room()
    {
        if (jobs.size() < options.max_tasks) return true;
        auto oldest = jobs.end();
        for (auto it = jobs.begin(); it != jobs.end(); ++it)
            if (!reserved(it->second) && it->second.state != State::Queued &&
                (oldest == jobs.end() || it->second.touched < oldest->second.touched)) oldest = it;
        if (oldest == jobs.end()) return false;
        jobs.erase(oldest); return true;
    }
    static WaitReason reserved_reason(WaitReason reason)
    {
        switch (reason)
        {
        case WaitReason::CpuCapacity: return WaitReason::CpuReserved;
        case WaitReason::HostCapacity: return WaitReason::HostReserved;
        case WaitReason::GpuCapacity: return WaitReason::GpuReserved;
        case WaitReason::SlotCapacity: return WaitReason::SlotReserved;
        default: return WaitReason::ResourcesReserved;
        }
    }
    WaitReason waiting(Job const& job, Availability const& capacity) const
    {
        if (job.state == State::Cancelled) return WaitReason::OwnerCancelled;
        if (job.state != State::Queued) return WaitReason::None;
        WaitReason reason = WaitReason::NoWorkers, busy = WaitReason::None;
        for (auto const& [identity, worker] : workers)
        {
            WaitReason candidate = WaitReason::None;
            if (eligible(job, identity, worker, worker.offer.capacity, {}, &candidate))
            {
                if (eligible(job, identity, worker, capacity.at(identity), {}, &candidate)) return WaitReason::FairQueue;
                busy = reserved_reason(candidate);
                continue;
            }
            if (uint8_t(candidate) > uint8_t(reason)) reason = candidate;
        }
        return busy != WaitReason::None ? busy : reason;
    }
    void status(Reader& reader, Writer& response, bool recovery, bool performance)
    {
        auto const section = StatusSection(reader.u8()); auto const cursor = reader.u64(); auto const limit = reader.u32(); reader.finish();
        require(section >= StatusSection::Workers && section <= StatusSection::Jobs && limit && limit <= max_status_page_size,
            "invalid broker status page request");
        require(!performance || (section == StatusSection::Workers && !cursor), "invalid broker performance page");
        uint64_t queued = 0, granted = 0, running = 0, cancelled = 0;
        auto const capacity = section == StatusSection::Owners ? Availability{} : available();
        std::map<std::string, std::array<uint64_t, 4>> owner_counts;
        if (section == StatusSection::Owners)
            for (auto const& [key, owner] : owners) owner_counts.emplace(key, std::array<uint64_t, 4>{});
        for (auto const& [key, job] : jobs)
        {
            queued += job.state == State::Queued; granted += job.state == State::Granted;
            running += job.state == State::Running; cancelled += job.state == State::Cancelled;
            if (auto at = owner_counts.find(job.owner); at != owner_counts.end())
            {
                auto& counts = at->second;
                counts[0] += job.state == State::Queued; counts[1] += job.state == State::Granted;
                counts[2] += job.state == State::Running; counts[3] += job.state == State::Cancelled;
            }
        }
        auto const total = section == StatusSection::Workers ? workers.size() : section == StatusSection::Owners ? owners.size() : jobs.size();
        auto const count = cursor >= total ? 0 : std::min<uint64_t>(limit, total - cursor);
        response.u8(uint8_t(section)); response.string(profile_detail::host_name());
        response.u64(cursor < total && count < total - cursor ? cursor + count : 0);
        response.u64(workers.size()); response.u64(owners.size()); response.u64(jobs.size());
        response.u64(queued); response.u64(granted); response.u64(running); response.u64(cancelled); response.u32(uint32_t(count));
        uint64_t index = 0;
        auto selected = [&] { return index >= cursor && index - cursor < count; };
        if (section == StatusSection::Workers) for (auto const& [identity, worker] : workers)
        {
            if (selected())
            {
                auto reserved_capacity = worker.offer.capacity; subtract(reserved_capacity, capacity.at(identity));
                response.string(identity); response.string(worker.offer.instance); response.string(worker.offer.compatibility);
                response.string(worker.offer.codec_compatibility); response.string(worker.offer.producer_build);
                response.u32(worker.offer.capabilities);
                write_endpoint(response, worker.offer.endpoint);
                write_resources(response, worker.offer.capacity); write_resources(response, reserved_capacity);
                response.u8(uint8_t(worker.offer.admission));
                response.u64(uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - worker.seen).count()));
                write_worker_hardware(response, worker.offer.hardware);
                if (recovery) response.string(worker.offer.gpu_recovery);
            }
            ++index; if (index >= cursor && index - cursor >= count) break;
        }
        else if (section == StatusSection::Owners) for (auto const& [key, owner] : owners)
        {
            if (selected())
            {
                auto const& counts = owner_counts.at(key);
                response.string(owner.identity); response.string(owner.session.owner_id); response.u64(counts[0]);
                response.u64(counts[1]); response.u64(counts[2]); response.u64(counts[3]);
            }
            ++index; if (index >= cursor && index - cursor >= count) break;
        }
        // Paginate active work first. The dashboard omits terminal tasks,
        // but status clients can still page through the entire history.
        else for (bool history : {false, true}) for (auto const& [key, job] : jobs)
        {
            if (index >= cursor && index - cursor >= count) break;
            if ((job.state == State::Finished || job.state == State::Expired) != history) continue;
            if (selected())
            {
                auto owner = owners.find(job.owner);
                response.u64(job.status_id);
                response.string(owner != owners.end() ? owner->second.identity : job.lease ? job.lease->owner_identity : "");
                response.string(owner != owners.end() ? owner->second.session.owner_id : job.lease ? job.lease->owner_id : "");
                response.string(job.lease ? job.lease->worker_identity : ""); response.string(job.lease ? job.lease->worker_instance : "");
                auto const& task = job.lease ? job.lease->task : job.requested;
                response.u8(uint8_t(task.kind)); response.u8(uint8_t(job.state)); response.u8(uint8_t(waiting(job, capacity)));
                write_resources(response, task.resources); response.u64(task.attempt); response.u64(task.work_units);
                response.u64(uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - job.created).count()));
                response.u8(task.k); response.u8(task.strength);
            }
            ++index;
        }
        if (performance)
        {
            uint64_t ready = 0, held = 0, offered = 0, reserved = 0, open = 0;
            for (auto const& [id, worker] : workers)
            {
                auto const slots = worker.offer.capacity.slots, free = capacity.at(id).slots;
                offered += slots; reserved += slots - free;
                if (worker.offer.admission == WorkerAdmission::Accepting) { ready += free != 0; open += free; }
                else ++held;
            }
            response.u64(ready); response.u64(held); response.u64(offered); response.u64(reserved); response.u64(open);
            response.u64(delivered_members); response.u64(delivered_chunks); response.u64(delivered_bytes);
            response.u64(uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count()));
            response.u8(options.tls.pairing_listener);
            uint8_t policy = UINT8_MAX;
            if (pairing_identity) try { policy = uint8_t(saved_broker_policy(*pairing_identity)); }
            catch (std::exception const&) {} // The rest of the observation is available while the profile is unreadable.
            response.u8(policy);
        }
    }
    Writer process(std::string const& identity, std::span<uint8_t const> payload)
    {
        require(payload.size() <= 65536, "broker control request is too large");
        Reader reader(payload); require(reader.u32() == protocol_version, "incompatible broker protocol");
        auto const operation = Operation(reader.u8()); Writer response(65536); expire();
        switch (operation)
        {
        case Operation::PairingList:
        {
            require(options.tls.pairing_listener, "broker pairing is off; use a private invitation or start the broker with --pairing on");
            reader.finish(); std::lock_guard lock(pairing_mutex); expire_pairing();
            auto minimum = saved_broker_policy(*pairing_identity);
            auto pending = [&](auto const& p) { return p.decision.empty() && p.request.policy >= minimum; };
            response.u8(uint8_t(std::count_if(pairing_requests.begin(), pairing_requests.end(), pending)));
            for (auto const& p : pairing_requests) if (pending(p)) response.bytes(p.request.encoded);
            break;
        }
        case Operation::PairingDecision:
        {
            auto id = reader.string(64); auto decision = reader.bytes(pairing_decision_limit); reader.finish();
            std::lock_guard lock(pairing_mutex); expire_pairing();
            auto p = std::find_if(pairing_requests.begin(), pairing_requests.end(), [&](auto const& entry) { return entry.request.digest == id; });
            require(p != pairing_requests.end(), "pairing request expired or belongs to another broker");
            bool approved = false;
            try { approved = !verify_pairing_decision(pairing_ca, p->request, decision, {}, saved_broker_policy(*pairing_identity)).empty(); }
            catch (PairingRequirement const&) {} // Forward the signed requirement without issuing membership.
            require(p->decision.empty() || p->approved == approved, "this pairing request was already decided");
            p->approved = approved; p->decision.assign(decision.begin(), decision.end()); break;
        }
        case Operation::Status:
        case Operation::StatusGpuRecovery:
        case Operation::StatusPerformance: status(reader, response, operation != Operation::Status, operation == Operation::StatusPerformance); break;
        case Operation::Epoch: reader.finish(); response.string(epoch); break;
        case Operation::WorkerAdmission:
        {
            auto const instance = reader.string(64); auto const admission = WorkerAdmission(reader.u8()); reader.finish();
            require(admission >= WorkerAdmission::Accepting && admission <= WorkerAdmission::Drained, "invalid worker admission state");
            auto worker = workers.find(identity);
            require(worker != workers.end() && worker->second.offer.instance == instance, "worker admission targets a stale instance");
            worker->second.offer.admission = admission; worker->second.seen = Clock::now(); schedule(); break;
        }
        case Operation::OpenOwner:
        {
            auto id = reader.string(256); auto ephemeral = reader.u8(); reader.finish();
            require(identifier(id, 256) && ephemeral <= 1, "invalid coordinator identity");
            auto const key = owner_key(identity, id);
            auto const previous = owners.find(key);
            auto oldest = owners.end();
            if (previous == owners.end() && owners.size() == options.max_owners)
            {
                // Idle named sessions can reconnect until another owner needs the slot.
                auto const now = Clock::now();
                for (auto it = owners.begin(); it != owners.end(); ++it)
                    if ((oldest == owners.end() || it->second.seen < oldest->second.seen) && idle_owner(it->first, it->second, now))
                        oldest = it;
                require(oldest != owners.end(), "broker owner capacity is full");
            }
            require(generation != UINT64_MAX, "broker owner generation exhausted");
            OwnerSession session{id, random_token(), epoch, ++generation};
            // Returning owners retain their recent scheduling charges after closing a session.
            auto service = retire_owner_jobs(key);
            if (previous != owners.end()) service = std::max(previous->second.service, service);
            owners[key] = Owner{identity, session, 0, service, bool(ephemeral)};
            if (oldest != owners.end()) owners.erase(oldest);
            if (previous != owners.end()) schedule();
            write_session(response, session); break;
        }
        case Operation::CloseOwner:
        {
            auto session = read_session(reader); reader.finish(); (void)owner(identity, session);
            auto key = owner_key(identity, session.owner_id);
            retire_owner_jobs(key);
            owners.erase(key); schedule(); break;
        }
        case Operation::Acquire:
        case Operation::AcquireFiniteGeneration:
        case Operation::AcquireFiniteContributions:
        case Operation::AcquirePreferredGeneration:
        case Operation::AcquireStagedFresh:
        {
            auto session = read_session(reader); auto task = read_task(reader);
            auto const remaining = reader.u32(), ahead = reader.u32();
            auto const now = Clock::now();
            std::optional<GenerationPreference> preferred;
            bool const staged_fresh = operation == Operation::AcquireStagedFresh;
            if (operation == Operation::AcquirePreferredGeneration || staged_fresh)
            {
                auto& route = preferred.emplace();
                route.identity = reader.string(64); route.instance = reader.string(64); route.endpoint = read_endpoint(reader);
                auto const wait = reader.u32();
                require(identifier(route.identity, 64) && identifier(route.instance, 64) && !route.endpoint.host.empty() &&
                    route.endpoint.port && wait && (!remaining || wait <= remaining) &&
                    (task.kind == Kind::GenerateGpu || task.kind == Kind::GenerateAny) &&
                    (staged_fresh ? task.work_units > 1 && task.generation_output == GenerationOutput::Fresh :
                        task.work_units == 1 && (task.generation_output == GenerationOutput::Packed ||
                            task.generation_output == GenerationOutput::Contributions)),
                    "invalid preferred generation route");
                route.until = now + std::chrono::milliseconds(wait); route.staged_fresh = staged_fresh;
            }
            reader.finish();
            require(!ahead || (task.kind != Kind::Pack && ahead <= remaining), "invalid generation backlog");
            bool const finite = operation != Operation::Acquire;
            require(!finite || (!ahead && task.kind != Kind::Pack &&
                (preferred || (operation == Operation::AcquireFiniteContributions) == (task.generation_output == GenerationOutput::Contributions))),
                "invalid finite generation request");
            auto const start_by = remaining ? now + std::chrono::milliseconds(remaining) : Clock::time_point::max();
            auto const other_work_until = ahead ? now + std::chrono::milliseconds(ahead) : Clock::time_point{};
            auto& source = owner(identity, session);
            require(identifier(task.task_id, 256) && identifier(task.compatibility, 256) && task.attempt && task.sequence && task.work_units &&
                pos2gpu::supported_plot_k(task.k) && (task.kind == Kind::Pack ? task.strength <= 32 :
                    pos2gpu::supported_plot_strength(task.k, task.strength)) && task.resources.slots &&
                task.resources.host_bytes && (task.kind == Kind::GenerateCpu || task.kind == Kind::GenerateGpu ||
                    task.kind == Kind::GenerateAny || task.kind == Kind::Pack) &&
                (task.kind != Kind::Pack || task.resources.cpu_threads == 1) &&
                (task.kind == Kind::Pack || task.work_units <= max_generation_batch_members), "invalid compute task");
            require((task.kind != Kind::GenerateCpu && task.kind != Kind::Pack) || !task.resources.gpu_bytes,
                    "CPU task cannot reserve GPU memory");
            require(!task.independent_members || task.kind == Kind::GenerateGpu, "independent members require GPU generation");
            if (task.kind == Kind::Pack)
                require(task.chunk_count && task.max_output_bytes && task.max_output_bytes <= UINT32_MAX &&
                    task.work_units <= UINT32_MAX && task.work_units >= codec_window_header_bytes &&
                    task.chunk_count <= (task.work_units - codec_window_header_bytes) / codec_chunk_header_bytes,
                    "invalid codec task window");
            else require(!task.chunk_count && !task.max_output_bytes, "generation task cannot carry codec window bounds");
            auto const key = task_key(owner_key(identity, session.owner_id), session.token, task.task_id);
            auto it = jobs.find(key);
            if (it == jobs.end())
            {
                require(task.sequence > source.highest_sequence, "stale task sequence");
                require(make_room(), task_table_full);
                source.highest_sequence = task.sequence;
                require(next_status_id != UINT64_MAX, "broker diagnostic sequence exhausted");
                Job job; job.status_id = ++next_status_id; job.owner = owner_key(identity, session.owner_id);
                job.requested = task; job.touched = Clock::now(); job.staged_fresh = staged_fresh;
                it = jobs.emplace(key, std::move(job)).first;
            }
            else
            {
                auto& job = it->second;
                require(job.owner == owner_key(identity, session.owner_id) && job.requested.sequence == task.sequence &&
                    job.staged_fresh == staged_fresh,
                        "task identity has been reused");
                if (task.attempt > job.requested.attempt)
                {
                    auto same_task = task; same_task.attempt = job.requested.attempt;
                    require(same_task == job.requested, "retry changes task body");
                    require(job.failures.size() < max_retry_failures, "task retry capacity is exhausted");
                    if (reserved(job))
                    {
                        if (job.state != State::Cancelled || (!job.abandoned && !job.transfer_declined) || !make_room())
                        { response.u8(0); return response; }
                        // Keep the retired attempt's exact reservation through Finish or expiry.
                        // The retry can already compete for another worker's unreserved resources.
                        require(next_status_id != UINT64_MAX, "broker diagnostic sequence exhausted");
                        require(jobs.emplace(key + '/' + job.lease->token, job).second, "duplicate retired lease");
                        job.status_id = ++next_status_id;
                    }
                    job.requested = task; job.lease.reset(); job.state = State::Queued;
                    job.observed = job.abandoned = job.withdrawn = job.transfer_declined = false; job.unreported_finish = {};
                    job.start_by = Clock::time_point::max(); job.preferred.reset();
                }
                else require(task == job.requested, "stale or changed task attempt");
                require(job.state == State::Queued || job.state == State::Granted, "task needs a new attempt");
                job.touched = Clock::now();
            }
            auto& job = it->second; job.start_by = std::min(job.start_by, start_by);
            if (preferred && job.preferred) preferred->until = std::min(preferred->until, job.preferred->until);
            job.preferred = std::move(preferred);
            job.other_work_until = other_work_until; job.finite = finite; schedule();
            response.u8(job.state == State::Granted); if (job.state == State::Granted) write_lease(response, *job.lease); break;
        }
        case Operation::Cancel:
        {
            auto session = read_session(reader); auto id = reader.string(256); auto attempt = reader.u64(); reader.finish();
            (void)owner(identity, session); auto it = jobs.find(task_key(owner_key(identity, session.owner_id), session.token, id));
            if (it != jobs.end())
            {
                require(it->second.requested.attempt == attempt, "stale cancellation attempt");
                auto& job = it->second;
                if (job.state == State::Granted) release_unstarted(job);
                else if (job.state == State::Running) { job.state = State::Cancelled; job.withdrawn = true; }
                else if (job.state == State::Queued) job.state = State::Finished;
                job.unreported_finish = {}; job.touched = Clock::now();
            }
            schedule(); break;
        }
        case Operation::Register:
        case Operation::RegisterWorkerRoute:
        case Operation::RegisterGpuRecovery:
        {
            auto offer = read_offer(reader);
            bool retain_route = operation == Operation::RegisterWorkerRoute;
            if (operation == Operation::RegisterGpuRecovery)
            {
                auto const flag = reader.u8(); offer.gpu_recovery = worker_diagnostic(reader.string(240));
                require(flag <= 1 && !offer.capacity.gpu_bytes && !offer.gpu_recovery.empty() &&
                    (offer.capabilities & capability(Kind::GenerateGpu)), "invalid withdrawn GPU registration");
                retain_route = flag;
            }
            if (offer.independent_k_mask)
            {
                static_assert(pos2gpu::plot_format::largest_k < 32, "The worker protocol uses a 32-bit size mask");
                uint32_t supported = 0;
                for (auto const& profile : offer.generation_profiles)
                    if (profile.kind == Kind::GenerateGpu && pos2gpu::supported_plot_k(profile.k)) supported |= 1u << profile.k;
                require(!(offer.independent_k_mask & ~supported) &&
                    (offer.capabilities & capability(Kind::GenerateGpu)), "independent members require a GPU profile");
            }
            reader.finish();
            require(identifier(offer.instance, 64) && identifier(offer.compatibility, 256) &&
                (!(offer.capabilities & capability(Kind::Pack)) || identifier(offer.codec_compatibility, 256)) &&
                offer.producer_build.size() <= 128 && !offer.endpoint.host.empty() &&
                offer.endpoint.port && offer.endpoint.host != "0.0.0.0" && offer.endpoint.host != "::" &&
                offer.capacity.slots && offer.capacity.host_bytes && offer.capacity_revision &&
                offer.admission >= WorkerAdmission::Accepting && offer.admission <= WorkerAdmission::Drained &&
                offer.generation_threads && offer.generation_threads <= std::max(1u, offer.capacity.cpu_threads) &&
                pos2gpu::supported_plot_k(offer.min_k) && pos2gpu::supported_plot_k(offer.max_k) && offer.min_k <= offer.max_k &&
                offer.capabilities && !(offer.capabilities & ~(capability(Kind::GenerateCpu) | capability(Kind::GenerateGpu) |
                    capability(Kind::Pack))), "invalid worker offer");
            require(!(offer.capabilities & capability(Kind::Pack)) || (offer.codec_limits.max_chunks &&
                offer.codec_limits.max_task_bytes >= codec_window_header_bytes + codec_chunk_header_bytes &&
                offer.codec_limits.max_task_bytes <= UINT32_MAX), "invalid worker codec limits");
            check_profiles(offer, offer.generation_profiles);
            if (!offer.hardware.host.empty())
                require((offer.hardware.logical_cpus || !offer.capacity.cpu_threads) && offer.hardware.partition.cpu_threads >= offer.capacity.cpu_threads &&
                    offer.hardware.partition.slots >= offer.capacity.slots &&
                    offer.hardware.partition.host_bytes >= offer.capacity.host_bytes &&
                    offer.hardware.partition.gpu_bytes >= offer.capacity.gpu_bytes &&
                    offer.hardware.standing_host_bytes < offer.hardware.partition.host_bytes &&
                    offer.hardware.observed_at_unix_ms, "invalid worker hardware observation");
            require(!(offer.capabilities & capability(Kind::GenerateGpu)) ||
                std::any_of(offer.generation_profiles.begin(), offer.generation_profiles.end(),
                    [](GenerationProfile const& profile) { return profile.kind == Kind::GenerateGpu; }),
                "GPU offer needs a generation resource profile");
            check_host_partitions(identity, offer.hardware);
            auto it = workers.find(identity);
            if (it == workers.end()) require(workers.size() < options.max_workers, "broker worker capacity is full");
            else require(it->second.offer.instance == offer.instance, worker_registration_conflict);
            if (it == workers.end())
            {
                check_capacity(identity, offer.capacity);
                workers.emplace(identity, Worker{std::move(offer), Clock::now(), {}});
            }
            else
            {
                auto& saved = it->second.offer;
                if (retain_route) offer.endpoint = saved.endpoint;
                require(saved.compatibility == offer.compatibility && saved.codec_compatibility == offer.codec_compatibility &&
                    saved.capabilities == offer.capabilities && saved.independent_k_mask == offer.independent_k_mask &&
                    saved.min_k == offer.min_k && saved.max_k == offer.max_k && saved.codec_limits == offer.codec_limits,
                    "worker registration changed without a new instance");
                require(saved.hardware.host == offer.hardware.host && saved.hardware.gpu_identity == offer.hardware.gpu_identity,
                    "worker physical binding changed without a new instance");
                if (offer.capacity_revision > saved.capacity_revision)
                {
                    check_capacity(identity, offer.capacity); saved.capacity = offer.capacity;
                    saved.capacity_revision = offer.capacity_revision; saved.generation_profiles = offer.generation_profiles;
                    saved.generation_threads = offer.generation_threads;
                    // Existing leases retain their original route and identity.
                    // New grants start fresh delivery history on the new route.
                    if (saved.endpoint != offer.endpoint)
                    { it->second.histories.clear(); it->second.route_since = Clock::now(); }
                    saved.endpoint = offer.endpoint;
                }
                else if (offer.capacity_revision == saved.capacity_revision)
                    require(saved.capacity == offer.capacity && saved.generation_profiles == offer.generation_profiles &&
                        saved.generation_threads == offer.generation_threads &&
                        saved.endpoint == offer.endpoint, "capacity revision changed its value");
                if (saved.capacity_revision == offer.capacity_revision) saved.gpu_recovery = std::move(offer.gpu_recovery);
                saved.admission = offer.admission; saved.producer_build = offer.producer_build;
                saved.hardware = std::move(offer.hardware); it->second.seen = Clock::now();
            }
            response.string(epoch);
            if (operation != Operation::Register) write_endpoint(response, workers.at(identity).offer.endpoint);
            schedule(); break;
        }
        case Operation::Unregister:
        {
            auto instance = reader.string(64); reader.finish();
            require(identifier(instance, 64), "invalid worker departure");
            auto worker = workers.find(identity);
            if (worker != workers.end() && worker->second.offer.instance == instance)
            {
                // This authenticated process has stopped admitting and joined
                // its work. Unlike a lost heartbeat, departure releases leases.
                for (auto& [key, job] : jobs)
                    if (reserved(job) && job.lease->worker_identity == identity && job.lease->worker_instance == instance)
                    { job.state = State::Expired; job.touched = Clock::now(); }
                worker->second.seen = Clock::now() - std::chrono::milliseconds(options.worker_ms);
                expire(); schedule();
            }
            break;
        }
        case Operation::RetireWorker:
        {
            auto const instance = reader.string(64); reader.finish(); require(identifier(instance, 64), "invalid worker retirement");
            bool const idle = std::none_of(jobs.begin(), jobs.end(), [&](auto const& entry)
            { auto const& job = entry.second; return reserved(job) && job.lease->worker_identity == identity && job.lease->worker_instance == instance; });
            if (idle)
            {
                auto worker = workers.find(identity);
                if (worker != workers.end() && worker->second.offer.instance == instance) workers.erase(worker);
                schedule();
            }
            response.u8(idle); break;
        }
        case Operation::Begin:
        {
            auto lease = read_lease(reader); auto direct_owner = reader.string(64); reader.finish();
            require(identity == lease.worker_identity && direct_owner == lease.owner_identity, "lease peer identity mismatch");
            auto& job = lease_job(lease);
            auto worker = workers.find(identity);
            auto result = BeginResult::Stale;
            if (job.state == State::Granted && active_owner(job) && worker != workers.end() &&
                worker->second.offer.instance == lease.worker_instance)
            {
                if (worker->second.offer.admission != WorkerAdmission::Accepting) result = BeginResult::AwaitingAdmission;
                else
                {
                    result = BeginResult::Running; job.state = State::Running;
                    job.expires = Clock::now() + std::chrono::milliseconds(options.lease_ms);
                }
            }
            response.u8(uint8_t(result)); break;
        }
        case Operation::Heartbeat:
        {
            auto instance = reader.string(64); auto revision = reader.u64(); auto const admission = reader.u8(); reader.finish();
            require(identifier(instance, 64) && revision && admission <= uint8_t(WorkerAdmission::Drained), "invalid worker heartbeat");
            auto worker = workers.find(identity);
            bool const current = worker != workers.end() && worker->second.offer.instance == instance &&
                worker->second.offer.capacity_revision == revision;
            if (current)
            {
                worker->second.seen = Clock::now();
                if (admission && WorkerAdmission(admission) != worker->second.offer.admission)
                { worker->second.offer.admission = WorkerAdmission(admission); schedule(); }
            }
            response.u8(current); break;
        }
        case Operation::Renew:
        {
            auto lease = read_lease(reader); reader.finish();
            require(identity == lease.worker_identity, "only worker may renew running work");
            auto& job = lease_job(lease);
            if (job.withdrawn) throw LeaseWithdrawn(lease_withdrawn);
            if (job.state != State::Running || !active_owner(job)) throw StaleLease("compute lease is not running or its owner was fenced");
            job.expires = Clock::now() + std::chrono::milliseconds(options.lease_ms); break;
        }
        case Operation::Finish:
        {
            auto lease = read_lease(reader); auto update = read_update(reader); reader.finish();
            require(identity == lease.worker_identity, "only worker may finish a compute lease");
            auto& job = lease_job(lease);
            if (job.state != State::Running && job.state != State::Cancelled && job.state != State::Finished)
                throw StaleLease("compute lease is not running");
            if (job.state != State::Finished)
            {
                update_capacity(lease, update, job);
                // Leave the owner its delivery window after a long-running lease.
                if (active_owner(job)) owners.at(job.owner).seen = Clock::now();
                if (job.state == State::Running && !job.observed)
                    job.unreported_finish = Clock::now();
            }
            job.state = State::Finished; job.touched = Clock::now(); schedule(); break;
        }
        case Operation::Reject:
        {
            auto lease = read_lease(reader); auto reason = FailureCode(reader.u8()); auto update = read_update(reader);
            reader.finish();
            require(identity == lease.worker_identity && (reason == FailureCode::UnsupportedResources ||
                (reason == FailureCode::RefusedBeforeBegin && !update)), "invalid worker admission rejection");
            auto& job = lease_job(lease);
            if (reason == FailureCode::RefusedBeforeBegin)
            {
                if (job.state != State::Granted || !active_owner(job)) throw StaleLease("worker refusal needs a current unstarted grant");
                release_unstarted(job);
                // The worker attested that it never began this exact lease.
                // An owner whose upload connection closed cannot abandon it later.
                job.lease.reset(); job.touched = Clock::now(); schedule(); break;
            }
            if (job.state != State::Running) throw StaleLease("rejected compute lease is not running");
            update_capacity(lease, update, job);
            job.state = State::Finished; job.touched = Clock::now();
            bool const known = std::any_of(job.failures.begin(), job.failures.end(), [&](Job::Failure const& failure)
            { return failure.worker == lease.worker_identity && failure.instance == lease.worker_instance && failure.kind == lease.task.kind; });
            if (!known && job.failures.size() < max_retry_failures)
                job.failures.push_back({lease.worker_identity, lease.worker_instance, lease.task.kind});
            schedule(); break;
        }
        case Operation::Abandon:
        {
            auto lease = read_lease(reader); reader.finish();
            require(identity == lease.owner_identity, "abandoned lease owner mismatch");
            auto& job = lease_job(lease);
            if (!active_owner(job)) throw StaleLease("abandoned lease owner was fenced");
            if (job.state == State::Running) job.state = State::Cancelled;
            else if (job.state == State::Granted) job.state = State::Finished;
            job.abandoned = true; job.unreported_finish = {}; job.touched = Clock::now();
            bool const known = std::any_of(job.failures.begin(), job.failures.end(), [&](Job::Failure const& failure)
            { return failure.worker == lease.worker_identity && failure.instance == lease.worker_instance && failure.kind == Kind::GenerateAny; });
            if (!known && job.failures.size() < max_retry_failures)
                job.failures.push_back({lease.worker_identity, lease.worker_instance, Kind::GenerateAny});
            schedule(); break;
        }
        case Operation::DeclineSlowTransfer:
        case Operation::DeclineSlowTransferTiming:
        {
            auto lease = read_lease(reader); auto const remaining = reader.u64(); auto const valid_ms = reader.u32();
            auto const path = reader.string(64);
            SlowTransferTiming timing;
            if (operation == Operation::DeclineSlowTransferTiming)
            {
                timing = {reader.u64(), reader.u64()};
                require(timing.whole_wire_ns && timing.whole_wire_ns >= remaining, "invalid slow transfer timing");
            }
            reader.finish();
            require(identity == lease.owner_identity && lease.task.kind == Kind::GenerateGpu && lease.task.work_units == 1 &&
                lease.task.generation_output < GenerationOutput::Fresh && remaining && valid_ms && valid_generation_path(path),
                "invalid declined generation transfer");
            auto& job = lease_job(lease);
            if (!active_owner(job) || job.observed || (job.state != State::Running &&
                (job.state != State::Finished || job.unreported_finish == Clock::time_point{})))
                throw StaleLease("declined generation transfer needs a current lease with unaccepted output");
            auto const now = Clock::now();
            auto worker = workers.find(lease.worker_identity);
            if (worker != workers.end() && worker->second.offer.instance == lease.worker_instance &&
                worker->second.offer.endpoint == lease.endpoint && job.granted_at >= worker->second.route_since)
            {
                auto origin = identity + ':' + path;
                clear_slow_transfer(worker->second, lease, job.owner, origin);
                auto& hint = history(worker->second, lease.task, lease.task.kind, job.owner, lease.task.resources.cpu_threads).slow_transfer;
                auto const limit = uint64_t(std::chrono::nanoseconds(std::chrono::hours(1)).count());
                auto const until = now + std::chrono::milliseconds(std::min(valid_ms, lease.ttl_ms));
                timing = {std::min(timing.whole_wire_ns, limit), std::min(timing.startup_ns, limit)};
                hint = History::SlowTransfer{std::min(remaining, limit), lease.owner_generation, until, std::move(origin), timing, lease.task.resources};
            }
            // Apply the hint before freeing capacity or scheduling another job.
            // A running worker still owns its reservation through Finish.
            if (job.state == State::Running)
            { job.state = State::Cancelled; job.withdrawn = job.transfer_declined = true; }
            job.unreported_finish = {}; job.touched = now;
            schedule(); break;
        }
        case Operation::Delivered:
        case Operation::DeliveredOnPath:
        case Operation::DeliveredOnPathTiming:
        {
            auto lease = read_lease(reader);
            DeliveryObservation observation{reader.u64(), reader.u64(), reader.u64()};
            std::string origin;
            if (operation != Operation::Delivered)
            {
                auto path = reader.string(64);
                require(valid_generation_path(path), "invalid generation path");
                origin = identity + ':' + path;
            }
            if (operation == Operation::DeliveredOnPathTiming)
            {
                observation.wire_ns = reader.u64();
                require(lease.task.kind == Kind::GenerateGpu && lease.task.generation_output == GenerationOutput::Packed &&
                    lease.task.work_units == 1 && observation.wire_ns && observation.wire_ns <= observation.elapsed_ns,
                    "invalid packed singleton wire timing");
            }
            reader.finish(); require(identity == lease.owner_identity, "delivery observation owner mismatch");
            try
            {
                auto& job = lease_job(lease);
                if (!active_owner(job) || job.abandoned || (job.state != State::Running && job.state != State::Finished))
                    throw StaleDelivery("delivery observation owner or lease was fenced");
                require(observation.elapsed_ns && observation.output_bytes && !job.observed, "invalid or repeated delivery observation");
                auto worker = workers.find(lease.worker_identity);
                bool const current = worker != workers.end() && worker->second.offer.instance == lease.worker_instance;
                // A drained worker can leave after Finish while its owner is validating the result.
                if (job.state == State::Finished && job.unreported_finish == Clock::time_point{})
                    throw StaleDelivery("compute lease finished without a pending result");
                if (job.state == State::Running && !current) throw StaleDelivery("delivery worker registration expired");
                if (current && worker->second.offer.endpoint == lease.endpoint && job.granted_at >= worker->second.route_since)
                {
                    // A validated RAM receipt counts once, but excludes the
                    // destination writer's work from its measured duration.
                    if (!job.staged_fresh)
                    {
                        clear_slow_transfer(worker->second, lease, job.owner, origin);
                        history(worker->second, lease.task, lease.task.kind, job.owner, lease.task.resources.cpu_threads).add(
                            observation, lease.task.work_units, lease.task.resources, std::move(origin));
                    }
                }
                auto add = [](uint64_t& count, uint64_t amount) { count += std::min(amount, UINT64_MAX - count); };
                if (lease.task.kind == Kind::Pack) add(delivered_chunks, lease.task.chunk_count);
                else add(delivered_members, lease.task.work_units);
                add(delivered_bytes, observation.output_bytes);
                job.observed = true; job.unreported_finish = {}; break;
            }
            catch (StaleLease const& error) { throw StaleDelivery(error.what()); }
        }
        case Operation::GenerationPaths:
        {
            auto const session = read_session(reader); auto& source = owner(identity, session);
            auto const count = reader.u8(); require(count <= max_status_page_size, "excessive generation paths");
            BrokerClient::GenerationPaths paths; paths.reserve(count);
            for (unsigned i = 0; i < count; ++i)
            {
                auto worker = reader.string(64), path = reader.string(64);
                require((paths.empty() || paths.back().first < worker) && identifier(worker, 64) && valid_generation_path(path),
                    "invalid generation path");
                paths.emplace_back(std::move(worker), identity + ':' + path);
            }
            reader.finish(); source.paths = std::move(paths); break;
        }
        case Operation::QueuedPackedFinish:
        {
            auto const session = read_session(reader); auto const id = reader.string(256); auto const attempt = reader.u64();
            reader.finish(); (void)owner(identity, session);
            auto at = jobs.find(task_key(owner_key(identity, session.owner_id), session.token, id));
            response.u64(at != jobs.end() && at->second.requested.attempt == attempt ?
                queued_packed_finish(at->second, Clock::now()) : 0);
            break;
        }
        case Operation::PublicationRoute:
        {
            auto session = read_session(reader); Job job; job.requested = read_task(reader); reader.finish();
            (void)owner(identity, session); job.owner = owner_key(identity, session.owner_id);
            auto& t = job.requested; auto const members = t.work_units;
            require(t.kind != Kind::Pack && t.generation_output == GenerationOutput::Packed && !t.independent_members &&
                members && members <= max_generation_batch_members, "invalid publication width");
            uint32_t other_owner_tasks = 0; auto const room = available(job.owner, &other_owner_tasks);
            if (other_owner_tasks) { response.string(""); break; }
            std::optional<PublicationRoute> route;
            uint64_t lanes = 0;
            if (std::any_of(jobs.begin(), jobs.end(), [](auto const& job) { return job.second.state == State::Queued; }))
            { response.string(""); break; }
            for (auto const& [id, worker] : workers)
            {
                t.work_units = 1; t.generation_output = GenerationOutput::Packed;
                auto const& capacity = worker.offer.capacity;
                auto const single = eligible(job, id, worker, capacity);
                if (!single) continue;
                lanes += generation_slots(job, id, worker, capacity, *single).total;
                if (lanes > 1) break;
                if (room.at(id) != capacity) continue;
                t.work_units = members;
                auto const packed = eligible(job, id, worker, capacity);
                t.generation_output = GenerationOutput::Fresh;
                auto const fresh = eligible(job, id, worker, capacity);
                if (packed && fresh && packed->kind == fresh->kind && packed->resources == fresh->resources)
                    route = PublicationRoute{id, worker.offer.instance, worker.offer.endpoint, packed->kind, packed->resources};
            }
            if (lanes != 1 || !route) { response.string(""); break; }
            response.string(route->identity); response.string(route->instance); write_endpoint(response, route->endpoint);
            response.u8(uint8_t(route->kind)); write_resources(response, route->resources); break;
        }
        case Operation::FinitePackedRoute:
        {
            auto session = read_session(reader); Job job; job.requested = read_task(reader); reader.finish();
            (void)owner(identity, session); job.owner = owner_key(identity, session.owner_id);
            auto const& t = job.requested;
            require(t.kind != Kind::Pack && t.generation_output == GenerationOutput::Packed && !t.independent_members &&
                t.work_units > 1 && t.work_units <= max_generation_batch_members, "invalid finite packed width");
            auto const room = available(); auto const now = Clock::now();
            std::pair<std::string, Kind> best; long double finish = std::numeric_limits<long double>::max();
            DatedRoutes dated_routes;
            for (auto const& [id, worker] : workers)
                for (auto kind : {Kind::GenerateGpu, Kind::GenerateCpu})
                    if (auto ready = eligible(job, id, worker, room.at(id), kind))
                    {
                        DatedCost dated;
                        auto const cost = recent_cost(id, worker, t, kind, job.owner, ready->resources, now, false,
                            room.at(id) == worker.offer.capacity ? &dated : nullptr);
                        if (cost < finish) { finish = cost; best = {id, kind}; }
                        dated_routes.observe(id, *ready, dated);
                    }
            bool const dated_batch = best.first.empty() && dated_routes.separated();
            if (dated_batch)
            {
                best = {*dated_routes.worker, dated_routes.route.kind};
                finish = dated_routes.fastest.high;
            }
            if (!best.first.empty() && faster_packed_split(job, best.first, room.at(best.first), finish, now, dated_batch))
                best.first.clear();
            // If another route can deliver an actual singleton no later than the
            // whole batch, keep those IDs available for ordinary split placement.
            if (!best.first.empty())
            {
                Job single; single.owner = job.owner; single.requested = t; single.requested.work_units = 1;
                for (auto const& [id, worker] : workers)
                    for (auto kind : {Kind::GenerateGpu, Kind::GenerateCpu})
                        if (id != best.first)
                            if (auto next = eligible(single, id, worker, dated_batch ? room.at(id) : worker.offer.capacity, kind))
                                if (packed_cost(single, id, worker, *next, now, true, dated_batch) <= finish)
                                    best.first.clear();
            }
            std::optional<std::ostringstream> trace;
            if (pos2gpu::plot_runtime_options().phase_timing) trace.emplace() << std::fixed << std::setprecision(0);
            long double ready = 0;
            if (best.first.empty())
                if (auto release = packed_route_on_release(job, room, now, trace ? &*trace : nullptr))
                {
                    best = {*release->worker, release->kind};
                    ready = release->ready_ns; finish = release->finish_ns;
                }
            if (trace)
            {
                *trace << " at_ns=" << Nanoseconds(now.time_since_epoch()).count() << " members=" << t.work_units
                    << " decision=" << (best.first.empty() ? "no_route" : ready ? "queued" : "idle");
                if (!best.first.empty()) *trace << " worker=" << best.first << " wait_ns=" << ready << " finish_ns=" << finish;
                std::fprintf(stderr, "[grow-broker-timing] phase=finite_packed_quote%s\n", trace->str().c_str());
            }
            response.string(best.first); if (!best.first.empty()) response.u8(uint8_t(best.second)); break;
        }
        case Operation::GenerationHint:
        case Operation::GenerationAvailability:
        case Operation::GenerationRoutes:
        case Operation::GenerationRoutesGpuRecovery:
        case Operation::GenerationRoutesPackedWidths:
        {
            auto session = read_session(reader); auto task = read_task(reader);
            bool const detailed = operation != Operation::GenerationHint;
            auto const codec = detailed ? reader.string(256) : std::string{};
            reader.finish(); (void)owner(identity, session);
            require(task.kind == Kind::GenerateCpu || task.kind == Kind::GenerateGpu || task.kind == Kind::GenerateAny,
                "generation hint requires a generation task");
            bool const independent_request = task.independent_members;
            auto const requested_output = task.generation_output;
            bool const packed_widths = operation == Operation::GenerationRoutesPackedWidths;
            require(!packed_widths || (!independent_request && requested_output == GenerationOutput::Packed), "invalid packed generation hint");
            Job job;
            if (task.attempt > 1)
            {
                // Size the exact queued retry against the same eligible instances
                // as Acquire. Unrelated members can still use these workers.
                auto const at = jobs.find(task_key(owner_key(identity, session.owner_id), session.token, task.task_id));
                if (at != jobs.end() && (at->second.state == State::Queued || at->second.state == State::Granted) &&
                    at->second.requested == task)
                    job.failures = at->second.failures;
            }
            job.requested = std::move(task); uint32_t maximum = 0, slots = 0;
            uint32_t independent = independent_request ? 0 : max_generation_batch_members;
            std::array<uint32_t, max_generation_batch_members + 1> independent_slots{};
            GenerationRoster roster;
            bool const recovery = packed_widths || operation == Operation::GenerationRoutesGpuRecovery;
            bool const report_routes = operation == Operation::GenerationRoutes || recovery;
            GenerationAdmission admission; admission.registered = uint32_t(workers.size());
            bool codec_available = false, concurrent_codec = false;
            auto const free = report_routes ? available(owner_key(identity, session.owner_id), &admission.other_owner_tasks) :
                detailed ? available() : Availability{};
            for (auto const& [identity, worker] : workers)
            {
                auto const& capacity = worker.offer.capacity;
                if (recovery && !worker.offer.gpu_recovery.empty() && roster.recovering_gpus.size() < max_status_page_size)
                    roster.recovering_gpus.push_back({worker.offer.hardware.host.empty() ? identity : worker.offer.hardware.host,
                        worker.offer.gpu_recovery});
                job.requested.independent_members = false;
                job.requested.generation_output = requested_output;
                bool const codec_room = detailed && worker.offer.admission == WorkerAdmission::Accepting && worker.offer.codec_compatibility == codec &&
                    (worker.offer.capabilities & capability(Kind::Pack)) && free.at(identity).slots &&
                    free.at(identity).cpu_threads && free.at(identity).host_bytes;
                job.requested.work_units = 1;
                WaitReason reason = WaitReason::None;
                auto candidate = eligible(job, identity, worker, capacity, {}, report_routes ? &reason : nullptr);
                if (codec_room)
                {
                    codec_available = true;
                    concurrent_codec |= !candidate || (capacity.slots > candidate->resources.slots &&
                        capacity.cpu_threads > candidate->resources.cpu_threads && capacity.host_bytes > candidate->resources.host_bytes);
                }
                if (!candidate)
                {
                    if (report_routes)
                    {
                        if (worker.offer.admission == WorkerAdmission::Paused) reason = WaitReason::WorkerPaused;
                        else if (worker.offer.admission != WorkerAdmission::Accepting) reason = WaitReason::WorkerDraining;
                        ++admission.waiting[size_t(reason)];
                    }
                    continue;
                }
                auto const parallel = generation_slots(job, identity, worker, capacity, *candidate);
                slots += std::min(UINT32_MAX - slots, parallel.total);
                auto const widest = [&](std::optional<Kind> kind, uint32_t minimum)
                {
                    for (uint32_t count = max_generation_batch_members; count > minimum; --count)
                    {
                        job.requested.work_units = count;
                        if (eligible(job, identity, worker, capacity, kind)) return count;
                    }
                    return minimum;
                };
                if (report_routes)
                {
                    ++admission.eligible;
                    auto const& remaining = free.at(identity);
                    auto const ready = remaining == capacity ? candidate : eligible(job, identity, worker, remaining, {}, &reason);
                    if (ready)
                    {
                        auto const open = remaining == capacity ? parallel : generation_slots(job, identity, worker, remaining, *ready);
                        admission.available_slots += std::min({parallel.total, open.total, UINT32_MAX - admission.available_slots});
                    }
                    else ++admission.waiting[size_t(reserved_reason(reason))];
                    if (roster.routes.size() == max_status_page_size) roster.complete = false;
                    else
                    {
                        auto const& offer = worker.offer;
                        GenerationRoute route{identity, offer.instance, offer.endpoint, offer.hardware.host,
                            offer.hardware.gpu_identity, parallel.cpu, parallel.gpu};
                        if (packed_widths)
                        {
                            route.cpu_packed_batch = route.cpu_slots ? widest(Kind::GenerateCpu, 1) : 0;
                            route.gpu_packed_batch = route.gpu_slots ? widest(Kind::GenerateGpu, 1) : 0;
                            maximum = std::max({maximum, *route.cpu_packed_batch, *route.gpu_packed_batch});
                        }
                        roster.routes.push_back(std::move(route));
                    }
                }
                if (!packed_widths || !roster.complete) maximum = widest({}, maximum);
                if (!detailed) continue;
                uint32_t width = 0;
                if (job.requested.kind != Kind::GenerateCpu && worker.offer.independent_k_mask)
                {
                    job.requested.independent_members = true;
                    job.requested.generation_output = GenerationOutput::Contributions;
                    for (uint32_t count = max_generation_batch_members; count; --count)
                    {
                        job.requested.work_units = count;
                        if (eligible(job, identity, worker, capacity, Kind::GenerateGpu)) { width = count; break; }
                    }
                }
                // Planning shares work over all eligible lanes. A formed
                // independent request needs only one matching worker.
                independent = independent_request ? std::max(independent, width) :
                    parallel.gpu == parallel.total ? std::min(independent, width) : 0;
                // Independent batches reuse the ordinary GPU singleton's resources.
                for (uint32_t n = 1; n <= width; ++n)
                    independent_slots[n] += std::min(UINT32_MAX - independent_slots[n], parallel.gpu);
            }
            response.u32(maximum); response.u32(slots);
            if (detailed)
            {
                response.u32(slots ? independent : 0);
                response.u8(uint8_t(codec_available) | (uint8_t(concurrent_codec) << 1));
                for (auto n : std::span(independent_slots).subspan(1)) response.u32(n);
            }
            if (report_routes)
            {
                response.u8(roster.complete); response.u8(uint8_t(roster.routes.size()));
                for (auto const& route : roster.routes)
                {
                    response.string(route.identity); response.string(route.instance); write_endpoint(response, route.endpoint);
                    response.string(route.host); response.string(route.gpu_identity);
                    response.u32(route.cpu_slots); response.u32(route.gpu_slots);
                    if (packed_widths)
                    {
                        response.u8(uint8_t(*route.cpu_packed_batch)); response.u8(uint8_t(*route.gpu_packed_batch));
                    }
                }
                response.u32(admission.registered); response.u32(admission.eligible);
                response.u32(admission.available_slots); response.u32(admission.other_owner_tasks);
                for (auto number : admission.waiting) response.u32(number);
                if (recovery)
                {
                    response.u8(uint8_t(roster.recovering_gpus.size()));
                    for (auto const& gpu : roster.recovering_gpus) { response.string(gpu.host); response.string(gpu.cause); }
                }
            }
            break;
        }
        default: throw std::runtime_error("unknown broker operation");
        }
        return response;
    }
};
BrokerServer::BrokerServer(BrokerOptions options) : impl_(std::make_unique<Impl>(std::move(options))) {}
BrokerServer::~BrokerServer() = default;
Endpoint BrokerServer::endpoint() const { return impl_->listener.endpoint(); }
Endpoint BrokerServer::local_endpoint() const
{ return impl_->listener.local_endpoint(); }
std::vector<Endpoint> BrokerServer::bound_endpoints() const { return impl_->listener.bound_endpoints(); }
void BrokerServer::serve_once()
{
    Channel channel;
    bool counted = false, reusable = false, yield_connection = false;
    try
    {
        {
            std::lock_guard lock(impl_->mutex);
            auto const now = Clock::now();
            if (now >= impl_->next_maintenance)
            { impl_->expire(); impl_->next_maintenance = now + std::chrono::milliseconds(100); }
            std::array<Channel const*, 4096> channels;
            size_t count = 0;
            for (auto it = impl_->idle_channels.begin(); it != impl_->idle_channels.end();)
            {
                if (now - it->touched >= std::chrono::milliseconds(impl_->options.idle_ms))
                { it = impl_->idle_channels.erase(it); --impl_->connections; continue; }
                channels[count++] = &it->channel; ++it;
            }
            auto const ready = Channel::first_readable(std::span(channels).first(count));
            bool const pending = count && (ready == count || impl_->prefer_new_connection) && impl_->listener.pending();
            bool const full = impl_->connections == impl_->options.max_connections;
            if (ready < count && (!pending || (full && ready == 0)))
            {
                auto selected = impl_->idle_channels.begin() + ready;
                channel = std::move(selected->channel); impl_->idle_channels.erase(selected); counted = true;
                // The oldest channel already has a request. Deliver its reply
                // before releasing the slot to the waiting connection.
                yield_connection = pending && full;
                impl_->prefer_new_connection = true;
            }
            else if (!full || pending)
            {
                // Recycle the least recently used idle channel only on demand.
                // Close it before accepting, even with a one-connection limit.
                if (full) impl_->idle_channels.pop_front();
                else ++impl_->connections;
                counted = true; impl_->prefer_new_connection = false;
            }
        }
        if (!counted) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); return; }
        if (!channel) channel = impl_->listener.accept(2);
        if (!channel)
        { std::lock_guard lock(impl_->mutex); --impl_->connections; return; }
        channel.reset_deadline(Clock::time_point::max());
        auto frame = channel.receive();
        if (channel.pairing())
        {
            Writer reply(pairing_reply_limit);
            try { reply = impl_->poll_pairing(frame.payload); }
            catch (std::exception const& error) { reply.u8(uint8_t(PairingReply::Error)); reply.string(std::string(error.what()).substr(0, 240)); }
            channel.send(Message::Pairing, reply.data());
            channel.close();
            std::lock_guard lock(impl_->mutex); --impl_->connections; return;
        }
        require(frame.type == Message::Control, "broker requires a control frame");
        reusable = true;
        Writer response(65536);
        { std::lock_guard lock(impl_->mutex); response = impl_->process(channel.peer_identity(), frame.payload); }
        reusable = false; channel.send(Message::Reply, response.data()); reusable = true;
    }
    catch (std::exception const& error)
    {
        if (channel && reusable) try
        {
            Writer message(1024); message.u8(uint8_t(dynamic_cast<StaleOwnerSession const*>(&error) ?
                ErrorCode::StaleOwner : dynamic_cast<StaleDelivery const*>(&error) ? ErrorCode::StaleDelivery :
                dynamic_cast<StaleLease const*>(&error) ? ErrorCode::StaleLease : ErrorCode::Invalid));
            message.string(std::string(error.what()).substr(0, 512)); channel.send(Message::Error, message.data());
        }
        catch (...) { reusable = false; }
    }
    std::lock_guard lock(impl_->mutex);
    if (channel && reusable && !yield_connection) impl_->idle_channels.push_back({std::move(channel), Clock::now()});
    else if (counted) { channel.close(); --impl_->connections; }
}
void BrokerServer::serve(std::atomic<bool> const& stop, std::function<void()> const& ready)
{
    serve_until([&] { return stop.load(std::memory_order_relaxed); }, ready);
}
void BrokerServer::serve_until(std::function<bool()> const& stopped, std::function<void()> const& ready)
{
    std::atomic<bool> failed{false};
    std::exception_ptr failure;
    auto fail = [&]
    {
        // Only the first failing thread records its exception. The caller
        // reads it after all handlers have stopped using the listener.
        if (!failed.exchange(true, std::memory_order_relaxed)) failure = std::current_exception();
    };
    std::vector<std::thread> handlers;
    handlers.reserve(impl_->options.control_threads);
    try
    {
        for (unsigned i = 0; i < impl_->options.control_threads; ++i) handlers.emplace_back([&]
        {
            try { while (!failed.load(std::memory_order_relaxed) && !stopped()) serve_once(); }
            catch (...) { fail(); }
        });
        if (ready && !failed.load(std::memory_order_relaxed)) ready();
    }
    catch (...) { fail(); }
    for (auto& handler : handlers) handler.join();
    if (failure) std::rethrow_exception(failure);
}
} // namespace group_grow::pool
