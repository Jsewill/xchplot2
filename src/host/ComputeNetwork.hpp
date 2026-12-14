// Bounded authenticated transport for shared compute.
#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace group_grow::pool
{
// A connection failure or progress timeout may be retried by the owner under
// its original task deadline. Authentication, TLS alerts, framing and content
// errors use permanent exceptions. No transport operation replays a request.
class TransientTransport : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
struct Endpoint
{
    std::string host;
    uint16_t port = 0;
    // Discovery can supply a numeric route separately from the certificate's
    // stable DNS identity. This name is still verified against the pool CA.
    std::string server_name;
    bool operator==(Endpoint const&) const = default;
};
struct TlsOptions
{
    std::string ca_file, cert_file, key_file;
    // Per-operation timeout, including hostname resolution and TLS setup.
    unsigned timeout_ms = 30000;
    uint32_t max_frame_bytes = 1048576;
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
    // When set, accepted connections must arrive on one of these interfaces.
    // Client connections are unaffected. Loopback can be included explicitly.
    std::vector<std::string> listen_interfaces;
    // Evaluate active LAN interfaces on each accept so automatic sharing
    // follows interface changes. Explicit names above are also allowed.
    bool listen_lan = false;
    void share_on(std::vector<std::string> const& interfaces)
    {
        listen_lan = interfaces.empty();
        listen_interfaces = interfaces;
        listen_interfaces.push_back("lo");
    }
    // Saved enrollment enforces local revocation; policies are exchanged when
    // both authenticated peers advertise saved enrollment.
    std::string membership_directory;
    // Diagnostic probes enforce saved membership without learning/persisting
    // peer policies. No policy exchange is negotiated on these channels.
    bool read_only_membership = false;
    // Direct task channels negotiate the smaller frame and execution limits.
    // Broker, diagnostic and enrollment channels use zero.
    uint32_t worker_task_timeout_ms = 0;
    // Only an enrolled broker listener may negotiate the isolated enrollment protocol.
    bool pairing_listener = false;
};
inline constexpr uint32_t max_socket_timeout_ms = 3600000;
inline constexpr uint32_t max_network_frame_bytes = 67108864;
inline constexpr uint32_t min_worker_frame_bytes = 4096;
inline void validate_transport_limits(uint64_t timeout_ms, uint64_t frame_bytes)
{
    if (!timeout_ms || timeout_ms > max_socket_timeout_ms)
        throw std::runtime_error("network socket timeout must be between 1 and 3600000 milliseconds");
    if (!frame_bytes || frame_bytes > max_network_frame_bytes)
        throw std::runtime_error("network frame limit must be between 1 and 67108864 bytes");
}
// A plotting owner selects the endpoint and its enrollment together. Multiple
// addresses within a pool can describe alternate routes to the same broker.
struct OwnerBrokerRoute
{
    Endpoint endpoint;
    TlsOptions tls;
    std::string instance, pool_id;
};
// Leave a share of the overall deadline for each untried route.
inline auto route_deadline(std::chrono::steady_clock::time_point deadline, size_t remaining)
{
    auto const now = std::chrono::steady_clock::now();
    return remaining <= 1 || now >= deadline ? deadline : now + (deadline - now) / int64_t(remaining);
}
// A numeric route avoids a hostname lookup. Scoped IPv6
// interface suffixes are local routing information and are accepted here.
bool numeric_host(std::string const&);
// Network integers are big-endian. Strings and blobs carry bounded lengths;
// decoders must call finish() to reject unrecognized trailing fields.
class Writer
{
public:
    explicit Writer(uint32_t limit = 1048576) : limit_(limit) {}
    void u8(uint8_t value);
    void u16(uint16_t value);
    void u32(uint32_t value);
    void u64(uint64_t value);
    void words(std::span<uint64_t const> values);
    void bytes(std::span<uint8_t const> value);
    void string(std::string const& value);
    std::vector<uint8_t> const& data() const { return data_; }
    void clear() { data_.clear(); }
private:
    template <typename T> void integer(T value);
    void reserve(size_t bytes);
    uint32_t limit_;
    std::vector<uint8_t> data_;
};
class Reader
{
public:
    explicit Reader(std::span<uint8_t const> data) : data_(data) {}
    uint8_t u8();
    uint16_t u16();
    uint32_t u32();
    uint64_t u64();
    void words(std::span<uint64_t> values);
    std::span<uint8_t const> bytes(uint32_t limit);
    std::string string(uint32_t limit = 4096);
    void finish() const;
    size_t remaining() const { return data_.size() - position_; }
private:
    template <typename T> T integer();
    std::span<uint8_t const> take(size_t bytes);
    std::span<uint8_t const> data_;
    size_t position_ = 0;
};
enum class Message : uint16_t
{
    Control = 1, Reply = 2, Error = 3, Policy = 4, Pairing = 5,
    Work = 16, Result = 17, Data = 18, End = 19, Cancel = 20
};
struct Frame { Message type; std::vector<uint8_t> payload; };
inline constexpr auto receive_progress_interval = std::chrono::milliseconds(250);
// One owner thread per channel; move it to transfer ownership.
class Channel
{
public:
    Channel();
    ~Channel();
    Channel(Channel&&) noexcept;
    Channel& operator=(Channel&&) noexcept;
    Channel(Channel const&) = delete;
    Channel& operator=(Channel const&) = delete;
    // Hostname/IP SAN verification is mandatory. A granted worker connection
    // also pins the fingerprint from its authenticated broker registration.
    static Channel connect(Endpoint const&, TlsOptions const&,
                           std::string const& expected_peer = {},
                           std::chrono::steady_clock::time_point connect_deadline = std::chrono::steady_clock::time_point::max());
    static Channel connect_pairing(Endpoint const&, std::string const& expected_pool, std::chrono::steady_clock::time_point deadline);
    bool pairing() const;
    std::string const& pairing_pool() const;
    std::string const& pairing_authority() const;
    void send(Message, std::span<uint8_t const> payload);
    Frame receive();
    // Run the callback before the first socket wait or before returning a
    // ready frame. The final membership check follows local delivery.
    // When requested, time the payload after its header arrives. This excludes
    // the worker's time to produce the frame and time spent in the callback.
    // During a long read, report how many payload bytes of the current Data
    // frame have arrived. A stalled socket reports progress under the same deadline.
    void receive(Frame& frame, std::function<void()> const& before_wait = {},
                 std::chrono::steady_clock::duration* payload_time = nullptr,
                 std::function<void(size_t)> const& on_progress = {});
    // Shorten future operations on an exclusively owned channel; never extend
    // a deadline already imposed by its creator or an earlier task boundary.
    void set_deadline(std::chrono::steady_clock::time_point);
    // Reusable control channels get a fresh request deadline. Their immutable
    // creator deadline remains a ceiling; direct task channels use set_deadline.
    void reset_deadline(std::chrono::steady_clock::time_point);
    // A nonblocking readiness probe; receiving an incomplete frame still uses
    // the ordinary bounded frame deadline.
    bool readable() const;
    // Returns channels.size() if none is ready; one poll covers the registry.
    static size_t first_readable(std::span<Channel const* const> channels);
    // Detect a peer EOF already available on the nonblocking socket. This does
    // not consume application bytes or wait for a request/response.
    bool peer_closed();
    std::string const& peer_identity() const;
    // Physical adapter associated with this socket's local address, when
    // unique. Virtual, ambiguous and unavailable paths return zero.
    uint32_t ingress_interface() const noexcept;
    std::string local_address() const;
    bool generation_timing() const;
    uint32_t worker_task_timeout_ms() const;
    std::string const& peer_node_id() const;
    explicit operator bool() const noexcept { return bool(impl_); }
    uint32_t max_frame_bytes() const;
    // A reusable frame may also hold an enrolled policy update.
    static uint32_t frame_buffer_bytes(uint32_t max_frame_bytes);
    static uint64_t memory_bytes(uint32_t max_frame_bytes);
    void close() noexcept;
private:
    static Channel connect_impl(Endpoint const&, TlsOptions const&, std::string const& pin,
        std::chrono::steady_clock::time_point deadline, bool pairing);
    struct Impl;
    explicit Channel(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
    friend class Listener;
};
class Listener
{
public:
    Listener(Endpoint const&, TlsOptions const&, unsigned backlog = 32);
    ~Listener();
    Listener(Listener const&) = delete;
    Listener& operator=(Listener const&) = delete;
    // Polling accept returns an empty channel on timeout, allowing shutdown.
    // Each accepted handshake and each frame has one absolute deadline.
    Channel accept(unsigned poll_ms = 250);
    bool pending() const;
    Endpoint endpoint() const;
    // Numeric addresses and the common port for successful binds.
    std::vector<Endpoint> bound_endpoints() const;
    Endpoint local_endpoint() const; // A bound address that another process on this host can connect to.
    // Select a bound, permitted address on the interface used to reach a peer.
    std::string route_address(Endpoint const& peer, std::chrono::steady_clock::time_point deadline) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
std::string random_token();
std::string certificate_identity(std::string const& cert_file);
// A name covered by a pinned worker certificate for a local observation (the
// worker's reachable loopback socket need not itself appear in its SANs).
std::string certificate_server_name(std::string const& cert_file, std::string const& host);
// Load the ordinary TLS context and matching credentials without opening a
// listener or connection, for deterministic embedding preflight.
void validate_tls_credentials(TlsOptions const&);
std::string certificate_node_id(std::string const& cert_file);
std::string endpoint_text(Endpoint const&);
#ifdef _WIN32
std::string windows_firewall_alias(std::string const& saved_interface);
#endif
struct ListenerAddress
{
    std::string host, interface_name;
};
// Resolve the configured bind for printed firewall rules without opening a
// listener. A scoped IPv6 address carries its interface separately.
std::vector<ListenerAddress> listener_addresses(Endpoint const&, std::chrono::steady_clock::time_point deadline);
// Receive ceiling for a resolved physical adapter. Zero means unavailable.
uint64_t ingress_bytes_per_second(uint32_t index) noexcept;
inline Endpoint parse_endpoint(std::string const& value)
{
    auto require = [](bool ok, char const* message) { if (!ok) throw std::runtime_error(message); };
    size_t delimiter = value.rfind(':');
    require(delimiter != std::string::npos && delimiter && delimiter + 1 < value.size() && value.size() - delimiter - 1 <= 5, "endpoint must be HOST:PORT");
    std::string host = value.substr(0, delimiter);
    if (host.front() == '[')
    { require(host.back() == ']', "invalid bracketed endpoint"); host = host.substr(1, host.size() - 2); }
    else require(host.find(':') == std::string::npos, "IPv6 endpoint must use brackets");
    uint32_t port = 0;
    for (size_t i = delimiter + 1; i < value.size(); ++i)
    {
        require(value[i] >= '0' && value[i] <= '9', "invalid endpoint port");
        port = port * 10 + uint32_t(value[i] - '0'); require(port <= UINT16_MAX, "endpoint port out of range");
    }
    require(!host.empty() && port, "endpoint requires host and nonzero port");
    return {std::move(host), uint16_t(port)};
}
// Address of the local interface used to reach this peer; sends no data.
std::string local_address(Endpoint const&, std::chrono::steady_clock::time_point deadline,
                          uint32_t* physical_interface = nullptr);
} // namespace group_grow::pool
