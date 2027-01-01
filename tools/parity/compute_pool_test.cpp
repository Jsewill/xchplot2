#include "host/ComputePool.hpp"
#include "host/PlotParameters.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#endif
#include "compute_pool_fixture.hpp"
#include <openssl/pem.h>
#include <openssl/x509v3.h>
#include <openssl/ssl.h>
#ifndef _WIN32
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

#ifdef GROW_TEST_WRAP_GETADDRINFO
#include <netdb.h>
static std::atomic<unsigned> slow_lookups{0};
extern "C" int __real_getaddrinfo(char const*, char const*, addrinfo const*, addrinfo**);
extern "C" int __wrap_getaddrinfo(char const* host, char const* port, addrinfo const* hints, addrinfo** result)
{
    if (host && std::string_view(host).starts_with("slow-resolver-"))
    {
        ++slow_lookups;
        std::this_thread::sleep_for(std::chrono::seconds(2));
        return EAI_AGAIN;
    }
    return __real_getaddrinfo(host, port, hints, result);
}
#endif

using namespace group_grow::pool;
namespace fs = std::filesystem;
namespace
{
#ifdef _WIN32
using TestSocket = SOCKET;
constexpr TestSocket invalid_test_socket = INVALID_SOCKET;
void close_test_socket(TestSocket socket) { ::closesocket(socket); }
#else
using TestSocket = int;
constexpr TestSocket invalid_test_socket = -1;
void close_test_socket(TestSocket socket) { ::close(socket); }
#endif
void require(bool value, char const* message) { if (!value) throw std::runtime_error(message); }
template <typename F> void rejects(F&& operation)
{
    bool rejected = false;
    try { operation(); } catch (std::runtime_error const&) { rejected = true; }
    require(rejected, "invalid pool operation was accepted");
}
template <typename F> void transient_rejects(F&& operation)
{
    try { operation(); } catch (TransientTransport const&) { return; }
    throw std::runtime_error("transport failure did not have a transient category");
}
template <typename F> void stale_lease_rejects(F&& operation)
{
    try { operation(); }
    catch (LeaseWithdrawn const&) { throw std::runtime_error("a stale lease was reported as an owner withdrawal"); }
    catch (StaleLease const&) { return; }
    throw std::runtime_error("fenced compute lease did not have a stale category");
}
template <typename F> void permanent_rejects(F&& operation, char const* expected = nullptr)
{
    try { operation(); }
    catch (TransientTransport const& error) { throw std::runtime_error("permanent failure was classified as transient transport: " + std::string(error.what())); }
    catch (StaleLease const& error) { throw std::runtime_error("permanent failure was classified as a stale lease: " + std::string(error.what())); }
    catch (StaleDelivery const& error) { throw std::runtime_error("permanent failure was classified as a stale delivery: " + std::string(error.what())); }
    catch (std::runtime_error const& error)
    {
        require(!expected || error.what() == std::string(expected), "permanent failure had an unexpected cause"); return;
    }
    throw std::runtime_error("permanent failure was accepted");
}
using pool_test::Directory;
using pool_test::Identity;
using pool_test::issue;
using pool_test::tls;
struct RunningBroker
{
    BrokerServer server;
    std::atomic<bool> stop{false};
    std::thread thread;
    explicit RunningBroker(BrokerOptions options) : server(std::move(options)), thread([this] { server.serve(stop); }) {}
    ~RunningBroker() { stop.store(true); thread.join(); }
};
Task task(std::string id, uint64_t sequence = 1)
{
    Task result; result.task_id = std::move(id); result.compatibility = "test-format"; result.sequence = sequence;
    result.resources = {1, 1, 1024, 0}; return result;
}
Task pack_task(std::string id, uint64_t sequence = 1)
{
    auto result = task(std::move(id), sequence); result.kind = Kind::Pack;
    result.work_units = codec_window_header_bytes + codec_chunk_header_bytes;
    result.chunk_count = 1; result.max_output_bytes = 1024; return result;
}
WorkerOffer offer(std::string instance, uint16_t port)
{
    WorkerOffer result; result.instance = std::move(instance); result.compatibility = "test-format";
    result.codec_compatibility = "test-format";
    result.endpoint = {"127.0.0.1", port}; result.capacity = {2, 1, 4096, 0};
    result.capabilities = capability(Kind::GenerateCpu) | capability(Kind::Pack); return result;
}
GenerationProfile profile(Kind kind, uint64_t host = 1024, uint64_t gpu = 2048)
{
    GenerationProfile result; result.kind = kind; result.resources = {1, 1, host, kind == Kind::GenerateGpu ? gpu : 0};
    return result;
}
void codecs()
{
    Writer writer(128); writer.u8(0xab); writer.u16(0xcdef); writer.u32(0x12345678); writer.u64(0x0123456789abcdef);
    require(writer.data() == std::vector<uint8_t>{0xab, 0xcd, 0xef, 0x12, 0x34, 0x56, 0x78,
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef}, "wire integer byte order changed");
    writer.string("hello"); Reader reader(writer.data());
    require(reader.u8() == 0xab && reader.u16() == 0xcdef && reader.u32() == 0x12345678 &&
        reader.u64() == 0x0123456789abcdef && reader.string() == "hello", "wire integer round trip changed"); reader.finish();
    std::array<uint64_t, 3> const words{0, 0x0123456789abcdef, UINT64_MAX};
    Writer bulk(25), scalar(25); bulk.u8(1); scalar.u8(1);
    bulk.words(words); for (auto word : words) scalar.u64(word);
    require(bulk.data() == scalar.data(), "packed word frames differ from scalar wire format");
    Reader packed(scalar.data()); (void)packed.u8(); std::array<uint64_t, 3> decoded{};
    packed.words(decoded); packed.finish();
    require(decoded == words, "packed word frame changed payload");
    rejects([&] { bulk.words(words); }); rejects([&] { packed.words(decoded); });
    rejects([&] { Reader short_reader(std::span(writer.data()).first(1)); (void)short_reader.u16(); });
    rejects([&] { Reader trailing(writer.data()); trailing.finish(); });
    rejects([&] { Writer limited(3); limited.u32(1); });
    rejects([&] { Writer blob; blob.string("hello"); Reader input(blob.data()); (void)input.string(4); });
    rejects([&] { Writer nul; nul.string(std::string("a\0b", 3)); Reader input(nul.data()); (void)input.string(); });
    require(parse_endpoint("[::1]:443") == Endpoint{"::1", 443}, "IPv6 endpoint changed");
    require(numeric_host("127.0.0.1") && numeric_host("::1") && numeric_host("fe80::1%lo") &&
        !numeric_host("localhost") && !numeric_host("::1%") && !numeric_host("127.0.0.1%lo"), "numeric diagnostic routes changed");
    rejects([] { (void)parse_endpoint("::1:443"); }); rejects([] { (void)parse_endpoint("host:65536"); });
    rejects([] { (void)parse_endpoint("host:000000000000000000000000000000000000000000000000000000000000000000000000001"); });
}
// Raw authenticated connection injects frames the public Channel forbids.
enum class FrameEnd { malformed, incomplete, idle, orderly, reset };
void raw_frame(Listener& listener, TlsOptions const& options, std::span<uint8_t const> bytes,
               FrameEnd end = FrameEnd::malformed)
{
    std::unique_ptr<SSL_CTX, decltype(&SSL_CTX_free)> context(SSL_CTX_new(TLS_client_method()), SSL_CTX_free);
    require(context && SSL_CTX_load_verify_locations(context.get(), options.ca_file.c_str(), nullptr) == 1 &&
        SSL_CTX_use_certificate_file(context.get(), options.cert_file.c_str(), SSL_FILETYPE_PEM) == 1 &&
        SSL_CTX_use_PrivateKey_file(context.get(), options.key_file.c_str(), SSL_FILETYPE_PEM) == 1, "raw TLS setup failed");
    SSL_CTX_set_verify(context.get(), SSL_VERIFY_PEER, nullptr);
    std::future<void> peer;
    auto const endpoint = listener.endpoint();
    TestSocket socket = ::socket(AF_INET, SOCK_STREAM, 0); require(socket != invalid_test_socket, "raw socket failed");
    struct Close
    {
        TestSocket& fd;
        ~Close() { if (fd != invalid_test_socket) close_test_socket(fd); }
    } close{socket};
    sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons(endpoint.port);
    require(::inet_pton(AF_INET, endpoint.host.c_str(), &address.sin_addr) == 1 &&
        ::connect(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "raw connect failed");
    // Queue the loopback connection before starting the accept timeout.
    // Otherwise slow fixture setup can leave SSL_connect with no peer.
    peer = std::async(std::launch::async, [&listener, end]
    {
        auto incoming = listener.accept(1000); require(bool(incoming), "raw connection missing");
        if (end == FrameEnd::malformed) permanent_rejects([&] { (void)incoming.receive(); });
        else transient_rejects([&] { (void)incoming.receive(); });
    });
    std::unique_ptr<SSL, decltype(&SSL_free)> ssl(SSL_new(context.get()), SSL_free);
    require(ssl && SSL_set_fd(ssl.get(), int(socket)) == 1 && SSL_connect(ssl.get()) == 1, "raw handshake failed");
    Writer offer(5); offer.u32(0x47504d34); offer.u8(0);
    require(SSL_write(ssl.get(), offer.data().data(), int(offer.data().size())) == int(offer.data().size()), "raw membership offer failed");
    std::array<uint8_t, 5> accepted{}; size_t position = 0;
    while (position < accepted.size())
    {
        auto count = SSL_read(ssl.get(), accepted.data() + position, int(accepted.size() - position));
        require(count > 0, "raw membership reply failed"); position += size_t(count);
    }
    Reader capability(accepted);
    require(capability.u32() == 0x47504d34 && capability.u8() <= 1, "raw membership reply changed"); capability.finish();
    if (!bytes.empty()) require(SSL_write(ssl.get(), bytes.data(), int(bytes.size())) == int(bytes.size()), "raw send failed");
    if (end == FrameEnd::idle) std::this_thread::sleep_for(std::chrono::milliseconds(600));
    if (end == FrameEnd::orderly) (void)SSL_shutdown(ssl.get());
    if (end == FrameEnd::reset)
    { linger value{1, 0}; require(::setsockopt(socket, SOL_SOCKET, SO_LINGER, reinterpret_cast<char const*>(&value), sizeof(value)) == 0, "raw reset setup failed"); }
    ssl.reset(); close_test_socket(socket); socket = invalid_test_socket;
    peer.get();
}
void transport(TlsOptions server_tls, TlsOptions const& client_tls, TlsOptions const& rogue_tls, std::string const& identity)
{
    Listener listener({"127.0.0.1", 0}, server_tls);
    auto echo = std::async(std::launch::async, [&]
    {
        auto channel = pool_test::accept_peer(listener, 1000); require(bool(channel), "echo connection missing");
        auto frame = channel.receive(); channel.send(frame.type, frame.payload); return channel.peer_identity();
    });
    // A rejected peer must not consume the fixture's one authenticated request.
    rejects([&] { (void)Channel::connect(listener.endpoint(), rogue_tls); });
    auto channel = Channel::connect(listener.endpoint(), client_tls, identity);
    uint32_t ingress = UINT32_MAX;
    require(local_address(listener.endpoint(), std::chrono::steady_clock::now() + std::chrono::seconds(1), &ingress) ==
            channel.local_address() && ingress == channel.ingress_interface(),
        "the route forecast did not match the authenticated loopback socket");
    Writer message; message.string("direct result");
    channel.send(Message::Data, message.data()); auto frame = channel.receive();
    require(frame.type == Message::Data && frame.payload == message.data(), "direct payload changed");
    require(echo.get() == certificate_identity(client_tls.cert_file), "direct owner identity changed"); channel.close();
    for (auto [server_offers, client_offers] : {std::pair{true, false}, std::pair{false, true}, std::pair{true, true}})
    {
        auto server = server_tls, client = client_tls;
        server.worker_task_timeout_ms = server_offers ? 1000 : 0;
        client.worker_task_timeout_ms = client_offers ? 2000 : 0;
        client.max_frame_bytes = 4096;
        Listener peer({"127.0.0.1", 0}, server);
        auto accepted = std::async(std::launch::async, [&]
        { return peer.accept(1000); });
        auto connection = Channel::connect(peer.endpoint(), client, identity);
        auto incoming = accepted.get(); bool const negotiated = server_offers && client_offers;
        require(incoming && incoming.generation_timing() == negotiated && connection.generation_timing() == negotiated &&
            incoming.max_frame_bytes() == (negotiated ? client.max_frame_bytes : server.max_frame_bytes) &&
            connection.worker_task_timeout_ms() == (negotiated ? server.worker_task_timeout_ms : client.worker_task_timeout_ms),
            "worker timing and task limits did not follow mutual protocol negotiation");
    }
    auto closed_peer = std::async(std::launch::async, [&] { auto incoming = listener.accept(1000); incoming.close(); });
    auto broken = Channel::connect(listener.endpoint(), client_tls, identity); closed_peer.get();
    transient_rejects([&]
    {
        for (unsigned attempt = 0; attempt < 64; ++attempt) broken.send(Message::Data, message.data());
        (void)broken.receive();
    });
    // Check the permanent error at the peer that verifies the credential.
    // Its counterpart may receive a TLS alert or simply see the connection close.
    auto wrong_pin = std::async(std::launch::async, [&] { rejects([&] { (void)listener.accept(1000); }); });
    permanent_rejects([&] { (void)Channel::connect(listener.endpoint(), client_tls, std::string(64, '0')); },
        "network worker certificate differs from its lease");
    wrong_pin.get();
    auto untrusted_client = std::async(std::launch::async, [&] {
        permanent_rejects([&] { (void)listener.accept(1000); }, "network certificate verification failed");
    });
    rejects([&] { (void)Channel::connect(listener.endpoint(), rogue_tls); });
    untrusted_client.get();
    auto corrupt = [&](std::span<uint8_t const> data) { raw_frame(listener, client_tls, data); };
    Writer over(12); over.u32(0x47504331); over.u16(1); over.u16(uint16_t(Message::Data)); over.u32(65537); corrupt(over.data());
    Writer unknown(12); unknown.u32(0x47504331); unknown.u16(1); unknown.u16(65535); unknown.u32(0); corrupt(unknown.data());
    Writer wrong(12); wrong.u32(0x47504331); wrong.u16(2); wrong.u16(uint16_t(Message::Data)); wrong.u32(0); corrupt(wrong.data());
    Writer short_payload(12); short_payload.u32(0x47504331); short_payload.u16(1); short_payload.u16(uint16_t(Message::Data)); short_payload.u32(1);
    raw_frame(listener, client_tls, short_payload.data(), FrameEnd::incomplete);
    for (auto end : {FrameEnd::idle, FrameEnd::reset, FrameEnd::orderly})
        raw_frame(listener, client_tls, {}, end);
    Endpoint absent;
    { Listener reserved({"127.0.0.1", 0}, server_tls); absent = reserved.endpoint(); }
    transient_rejects([&] { (void)Channel::connect(absent, client_tls); });
    auto invalid_tls = client_tls; invalid_tls.ca_file += ".missing";
    permanent_rejects([&] { (void)Channel::connect(absent, invalid_tls); });
}
void cn_only(TlsOptions const& server_tls, TlsOptions const& client_tls)
{
    Listener listener({"127.0.0.1", 0}, server_tls);
    auto server = std::async(std::launch::async, [&] { try { auto incoming = listener.accept(1000); } catch (...) {} });
    // Verify the DNS name without depending on localhost's address-family order.
    auto endpoint = listener.endpoint(); endpoint.server_name = "localhost";
    permanent_rejects([&] { (void)Channel::connect(endpoint, client_tls); }, "network certificate verification failed"); server.get();
}
void task_deadlines(TlsOptions server_tls, TlsOptions client_tls)
{
#ifdef GROW_TEST_WRAP_GETADDRINFO
    {
        using Clock = std::chrono::steady_clock;
        auto const start = Clock::now();
        transient_rejects([&] { (void)local_address({"slow-resolver-a", 1}, Clock::now() + std::chrono::milliseconds(50)); });
        for (auto host : {"slow-resolver-a", "slow-resolver-b", "slow-resolver-c", "slow-resolver-d", "slow-resolver-e"})
        {
            auto bounded = client_tls; bounded.deadline = Clock::now() + std::chrono::milliseconds(50);
            transient_rejects([&] { (void)Channel::connect({host, 1}, bounded); });
        }
        require(Clock::now() - start < std::chrono::seconds(1) && slow_lookups == 4,
            "timed-out hostname lookups blocked the caller or escaped the resolver limit");
        BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = server_tls;
        RunningBroker broker(std::move(options));
        require(!BrokerClient(broker.server.endpoint(), client_tls).status().identity.empty(),
            "busy hostname lookups prevented a numeric fallback from authenticating");
        auto hostname = broker.server.endpoint(); hostname.host = "localhost";
        auto resolving_tls = client_tls; resolving_tls.timeout_ms = 4000;
        auto client = BrokerClient(hostname, resolving_tls).with_deadline(Clock::now() + std::chrono::seconds(4));
        require(!client.status().identity.empty(), "a healthy hostname did not recover a resolver slot within its deadline");
    }
#endif
    // A queued tile must reach its caller while the peer is idle. Time spent
    // delivering it is local work, including when it exceeds the socket timeout.
    {
        auto local = client_tls; local.timeout_ms = 500;
        Listener listener({"127.0.0.1", 0}, server_tls);
        std::promise<void> delivered; auto signal = delivered.get_future();
        auto peer = std::async(std::launch::async, [&]
        {
            auto channel = listener.accept(3000);
            require(signal.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
                "packed delivery waited for the following frame");
            channel.send(Message::Reply, {});
            channel.send(Message::Data, {});
        });
        auto channel = Channel::connect(listener.endpoint(), local);
        Frame frame;
        channel.receive(frame, [&]
        {
            delivered.set_value();
            std::this_thread::sleep_for(std::chrono::milliseconds(600));
        });
        require(frame.type == Message::Reply && frame.payload.empty(), "packed delivery lost the following frame");
        peer.get();
        unsigned deliveries = 0;
        channel.receive(frame, [&] { ++deliveries; });
        require(deliveries == 1 && frame.type == Message::Data,
            "a ready frame bypassed or repeated local delivery");
    }
    using Clock = std::chrono::steady_clock;
    server_tls.timeout_ms = client_tls.timeout_ms = 3000;
    server_tls.max_frame_bytes = client_tls.max_frame_bytes = 1048576;
    // A connected TCP listener that never starts TLS cannot extend a task's
    // handshake deadline to the longer socket timeout.
    {
        Listener listener({"127.0.0.1", 0}, server_tls);
        auto bounded = client_tls; bounded.deadline = Clock::now() + std::chrono::milliseconds(100);
        auto connecting = std::async(std::launch::async, [&]
        { transient_rejects([&] { (void)Channel::connect(listener.endpoint(), bounded); }); });
        require(connecting.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
                "client TLS handshake ignored the task deadline"); connecting.get();
    }
    // The accepted side applies the same bound to an incomplete handshake.
    {
        auto bounded = server_tls; bounded.deadline = Clock::now() + std::chrono::milliseconds(100);
        Listener listener({"127.0.0.1", 0}, bounded);
        TestSocket socket = ::socket(AF_INET, SOCK_STREAM, 0); require(socket != invalid_test_socket, "deadline socket failed");
        sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons(listener.endpoint().port);
        ::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
        require(::connect(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "deadline connect failed");
        auto accepting = std::async(std::launch::async, [&] { transient_rejects([&] { (void)listener.accept(3000); }); });
        auto const status = accepting.wait_for(std::chrono::seconds(1)); close_test_socket(socket); accepting.get();
        require(status == std::future_status::ready, "server TLS handshake ignored the task deadline");
    }
    for (bool writing : {false, true})
    {
        Listener listener({"127.0.0.1", 0}, server_tls);
        std::promise<void> authenticated, release;
        auto ready = authenticated.get_future(), released = release.get_future();
        auto peer = std::async(std::launch::async, [&]
        {
            auto incoming = listener.accept(1000); require(bool(incoming), "deadline peer did not connect");
            authenticated.set_value(); (void)released.wait_for(std::chrono::seconds(5));
        });
        auto channel = Channel::connect(listener.endpoint(), client_tls);
        auto const auth_status = ready.wait_for(std::chrono::seconds(1));
        if (auth_status != std::future_status::ready) { release.set_value(); peer.get(); }
        require(auth_status == std::future_status::ready, "deadline peer was not authenticated");
        channel.set_deadline(Clock::now() + std::chrono::milliseconds(100));
        channel.set_deadline(Clock::time_point::max()); // A later boundary cannot extend it.
        std::vector<uint8_t> payload(client_tls.max_frame_bytes, 0x5a);
        auto transfer = std::async(std::launch::async, [&]
        {
            rejects([&]
            {
                if (!writing) (void)channel.receive();
                else for (unsigned frame = 0; frame < 64; ++frame) channel.send(Message::Data, payload);
            });
        });
        auto const status = transfer.wait_for(std::chrono::seconds(1)); release.set_value();
        transfer.get(); peer.get();
        require(status == std::future_status::ready, writing ? "stalled authenticated send ignored the task deadline" :
            "stalled authenticated receive ignored the task deadline");
    }
    {
        Listener listener({"127.0.0.1", 0}, server_tls);
        BrokerClient original(listener.endpoint(), client_tls);
        std::promise<void> received, release;
        auto ready = received.get_future(), released = release.get_future();
        auto peer = std::async(std::launch::async, [&]
        {
            auto incoming = listener.accept(1000); require(bool(incoming), "deadline control peer did not connect");
            require(incoming.receive().type == Message::Control, "deadline control request missing");
            received.set_value(); (void)released.wait_for(std::chrono::seconds(5));
        });
        auto bounded = original.with_deadline(Clock::now() + std::chrono::milliseconds(200))
            .with_deadline(Clock::now() + std::chrono::seconds(3));
        auto calling = std::async(std::launch::async, [&] { rejects([&] { (void)bounded.open_owner("bounded-owner"); }); });
        auto const auth_status = ready.wait_for(std::chrono::seconds(1));
        auto const status = calling.wait_for(std::chrono::seconds(1)); release.set_value(); calling.get(); peer.get();
        require(auth_status == std::future_status::ready, "deadline control peer was not authenticated");
        require(status == std::future_status::ready, "broker call ignored its absolute task deadline");
        // A later call on the shared base must still work after the bounded
        // copy has expired. Its task deadline was never mutated.
        auto healthy = std::async(std::launch::async, [&]
        {
            auto incoming = listener.accept(1000); require(bool(incoming), "unbounded control peer did not connect");
            require(incoming.receive().type == Message::Control, "unbounded control request missing");
            Writer response; response.string("healthy-owner"); response.string(random_token()); response.string(random_token()); response.u64(1);
            incoming.send(Message::Reply, response.data());
        });
        auto session = original.open_owner("healthy-owner"); healthy.get();
        require(session.owner_id == "healthy-owner", "bounded copy changed the shared broker client deadline");
    }
}
void broker(BrokerOptions options, TlsOptions const& a_tls, TlsOptions const& b_tls,
            TlsOptions const& wa_tls, TlsOptions const& wb_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient a(endpoint, a_tls), b(endpoint, b_tls), wa(endpoint, wa_tls), wb(endpoint, wb_tls);
    wa.register_worker(offer("worker-a", 42001)); wb.register_worker(offer("worker-b", 42002));
    std::string peer;
    auto owner_a = a.open_owner("jbod-a", false, &peer), owner_b = b.open_owner("jbod-b");
    require(peer == certificate_identity(options.tls.cert_file) && a.epoch() == owner_a.epoch &&
        a.matches_epoch(owner_a.epoch, peer) && !a.matches_epoch(random_token(), peer) &&
        !a.matches_epoch(owner_a.epoch, certificate_identity(b_tls.cert_file)),
        "the legacy epoch probe did not bind the broker process and certificate");
    auto a1 = a.acquire(owner_a, task("a1", 1)); auto a2 = a.acquire(owner_a, task("a2", 2));
    require(a1 && a2 && a1->worker_identity != a2->worker_identity, "owner could not draw from every eligible worker");
    auto worker = [&](Lease const& lease) -> BrokerClient&
    { return lease.worker_identity == certificate_identity(wa_tls.cert_file) ? wa : wb; };
    require(worker(*a1).begin(*a1, a1->owner_identity) && worker(*a2).begin(*a2, a2->owner_identity), "valid lease did not begin");
    require(!worker(*a1).begin(*a1, a1->owner_identity), "lease began twice");
    rejects([&] { a.finish(*a1); }); rejects([&] { worker(*a1).begin(*a1, a2->worker_identity); });
    auto changed = *a1; changed.task.resources.host_bytes = 1; permanent_rejects([&] { worker(*a1).renew(changed); });
    require(!b.acquire(owner_b, task("b1")), "full workers admitted another job");
    require(!a.acquire(owner_a, task("a3", 3)), "owner bypassed full worker capacity");
    worker(*a1).finish(*a1);
    require(!a.acquire(owner_a, task("a3", 3)), "rapid owner polling bypassed waiting peer");
    auto b1 = b.acquire(owner_b, task("b1")); require(b1 && b1->worker_identity == a1->worker_identity, "waiting peer did not receive released worker");
    require(worker(*b1).begin(*b1, b1->owner_identity), "peer lease did not begin");
    worker(*a2).finish(*a2); auto a3 = a.acquire(owner_a, task("a3", 3)); require(bool(a3), "owner queue did not advance");
    a.cancel(owner_a, "a3", 1); require(!worker(*a3).begin(*a3, a3->owner_identity), "cancelled grant began");
    auto retry = task("a3", 3); retry.attempt = 2; auto retried = a.acquire(owner_a, retry); require(bool(retried), "cancelled task could not retry");
    rejects([&] { (void)a.acquire(owner_a, task("a3", 3)); });
    require(worker(*retried).begin(*retried, retried->owner_identity), "retry did not begin");
    auto new_owner = a.open_owner("jbod-a"); rejects([&] { a.renew(*retried); });
    stale_lease_rejects([&] { worker(*retried).renew(*retried); });
    rejects([&] { (void)a.acquire(owner_a, task("stale", 4)); });
    auto renewed_task = task("a1"); require(!a.acquire(new_owner, renewed_task), "new owner ignored still-running old reservation");
    worker(*retried).finish(*retried); auto replacement = a.acquire(new_owner, renewed_task); require(bool(replacement), "new session could not reuse its task namespace");
    a.cancel(new_owner, "a1", 1); worker(*b1).finish(*b1);
    auto any = task("any", 2); any.kind = Kind::GenerateAny;
    auto selected = a.acquire(new_owner, any); require(selected && selected->task.kind == Kind::GenerateCpu, "generation-any did not select an eligible CPU");
    require(worker(*selected).begin(*selected, selected->owner_identity), "generation-any lease did not begin");
    worker(*selected).renew(*selected);
    // An unauthenticated peer holding a handshake slot must not block healthy
    // registrations, owner control, or worker lease renewals in other slots.
    TestSocket idle = ::socket(AF_INET, SOCK_STREAM, 0); require(idle != invalid_test_socket, "idle socket failed");
    sockaddr_in address{}; address.sin_family = AF_INET; address.sin_port = htons(endpoint.port);
    ::inet_pton(AF_INET, endpoint.host.c_str(), &address.sin_addr);
    require(::connect(idle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "idle connect failed");
    worker(*selected).renew(*selected); wb.register_worker(offer("worker-b", 42002));
    auto healthy = b.acquire(owner_b, task("b2", 2)); require(bool(healthy), "idle handshake blocked healthy owner");
    close_test_socket(idle); b.cancel(owner_b, "b2", 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(options.lease_ms + 30));
    require(!worker(*selected).begin(*selected, selected->owner_identity), "expired lease restarted");
    stale_lease_rejects([&] { worker(*selected).renew(*selected); });
    auto expired_retry = any; expired_retry.attempt = 2;
    auto new_lease = a.acquire(new_owner, expired_retry); require(bool(new_lease), "expired lease capacity was not recovered");
    rejects([&] { (void)worker(*selected).begin(*selected, selected->owner_identity); });
    a.cancel(new_owner, "any", 2);
    auto incompatible = task("bad-format", 3); incompatible.compatibility = "wrong-format";
    require(!a.acquire(new_owner, incompatible), "incompatible worker accepted task"); a.cancel(new_owner, "bad-format", 1);
}
void older_generation_hints(TlsOptions const& server_tls, TlsOptions const& client_tls)
{
    Listener listener({"127.0.0.1", 0}, server_tls);
    auto legacy = std::async(std::launch::async, [&]
    {
        auto channel = pool_test::accept_peer(listener, 3000);
        for (auto operation : {36, 23, 19, 18, 18, 2, 2, 2, 25, 2, 34, 33, 2, 2, 39, 1, 24, 2, 39, 35, 26, 8, 36, 23, 19, 18, 2, 2, 32, 15, 15})
        {
            auto frame = channel.receive(); Reader input(frame.payload); Writer reply;
            require(frame.type == Message::Control && input.u32() == 8 && input.u8() == operation,
                "client repeated an unsupported broker operation");
            if (operation == 23 || operation == 19 || operation == 24 || operation == 25 || operation == 26 || operation == 32 ||
                operation == 33 || operation == 34 || operation == 35 || operation == 36 || operation == 39)
            { reply.u8(1); reply.string("unknown broker operation"); channel.send(Message::Error, reply.data()); }
            else if (operation == 8)
                channel.send(Message::Reply, reply.data());
            else if (operation == 1)
            {
                reply.string("new-owner"); reply.string("new-session"); reply.string("epoch"); reply.u64(2);
                channel.send(Message::Reply, reply.data());
            }
            else if (operation == 15)
            {
                reply.u8(uint8_t(StatusSection::Workers)); reply.string("legacy broker");
                for (unsigned i = 0; i < 8; ++i) reply.u64(0);
                reply.u32(0); channel.send(Message::Reply, reply.data());
            }
            else if (operation == 18)
            {
                reply.u32(3); reply.u32(1); reply.u32(0); reply.u8(1);
                for (unsigned n = 1; n <= max_generation_batch_members; ++n) reply.u32(0);
                channel.send(Message::Reply, reply.data());
            }
            else
            {
                Reader backlog(std::span<uint8_t const>(frame.payload).last(4));
                if (backlog.u32())
                { reply.u8(1); reply.string("invalid generation backlog"); channel.send(Message::Error, reply.data()); }
                else { reply.u8(0); channel.send(Message::Reply, reply.data()); }
            }
        }
    });
    BrokerClient owner(listener.endpoint(), client_tls); OwnerSession session{"old-owner", "session", "epoch", 1};
    BrokerClient::GenerationAvailability availability; uint32_t slots = 0;
    std::shared_ptr<GenerationRoster const> roster; auto request = task("older");
    for (unsigned n = 0; n < 2; ++n)
        require(owner.generation_hint(session, request, &slots, &availability, {}, &roster) == 3 && slots == 1 &&
            !roster && !availability.admission,
            "older broker lost its ordinary aggregate capacity hint");
    auto const until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    auto bounded = owner.with_deadline(until);
    require(!bounded.acquire(session, request, until) && !bounded.acquire(session, request, until),
        "older broker backlog fallback changed queued work");
    auto const finite = std::chrono::steady_clock::now();
    auto packed = request; packed.work_units = 3;
    require(!owner.finite_packed_route(session, packed) && !owner.acquire(session, request, finite),
        "older broker lost ordinary placement after declining finite pricing");
    auto scratch = request; scratch.generation_output = GenerationOutput::Contributions;
    scratch.kind = Kind::GenerateGpu;
    GenerationPreference preferred{"old-worker", "instance", {"127.0.0.1", 45678}, until};
    require(!owner.acquire(session, scratch, finite, &preferred) && !owner.acquire(session, scratch, finite, &preferred),
        "older broker lost ordinary scratch placement after declining finite contribution pricing");
    require(!owner.queued_packed_finish_ns(session, request.task_id, request.attempt) &&
        !owner.queued_packed_finish_ns(session, request.task_id, request.attempt), "older broker quoted a queued singleton");
    session = owner.open_owner("new-owner");
    require(!owner.acquire(session, request, finite) && !owner.finite_packed_route(session, packed),
        "finite generation did not renegotiate on a new owner session");
    require(!owner.queued_packed_finish_ns(session, request.task_id, request.attempt), "new session lost the older broker's queue fallback");
    std::string const path(64, 'd');
    require(!owner.decline_slow_transfer(Lease{}, 1000, 500, path) && !owner.decline_slow_transfer(Lease{}, 1000, 500, path),
        "an older broker did not fall back from an unsupported slow transfer report");
    require(!owner.generation_paths(session, {{"old-worker", path}}), "an older broker accepted scoped paths");
    Lease timed_delivery; timed_delivery.task.kind = Kind::GenerateGpu;
    owner.delivered(timed_delivery, {1, 4, 32, 1}, path);
    require(owner.generation_hint(session, request, &slots, &availability, {}, &roster) == 3 && !roster &&
        !bounded.acquire(session, request, until), "new session lost the older broker's capacity fallback");
    for (unsigned i = 0; i < 2; ++i)
    {
        auto page = owner.status({StatusSection::Workers, 0, 1, true});
        require(page.host == "legacy broker" && !page.performance, "legacy broker reported unsupported performance counters");
    }
    legacy.get();
    Listener successor({"127.0.0.1", 0}, server_tls);
    auto upgraded = std::async(std::launch::async, [&]
    {
        auto channel = pool_test::accept_peer(successor, 3000); auto frame = channel.receive(); Reader input(frame.payload); Writer reply;
        require(frame.type == Message::Control && input.u32() == 8 && input.u8() == 25, "new endpoint skipped finite pricing");
        reply.string("known-worker"); reply.u8(uint8_t(Kind::GenerateGpu)); channel.send(Message::Reply, reply.data());
        frame = channel.receive(); Reader widths(frame.payload);
        require(widths.u32() == 8 && widths.u8() == 36, "new endpoint skipped packed width admission");
        reply.clear(); reply.u8(1); reply.string("unknown broker operation"); channel.send(Message::Error, reply.data());
        frame = channel.receive(); Reader hints(frame.payload);
        require(hints.u32() == 8 && hints.u8() == 23, "new endpoint skipped detailed worker admission");
        reply.clear(); reply.u32(3); reply.u32(1); reply.u32(0); reply.u8(0);
        for (unsigned n = 1; n <= max_generation_batch_members; ++n) reply.u32(0);
        reply.u8(1); reply.u8(1); // complete roster with one eligible route
        reply.string("known-worker"); reply.string("instance"); reply.string("127.0.0.1"); reply.u16(47001); reply.string("");
        reply.string(""); reply.string(""); reply.u32(1); reply.u32(0);
        reply.u32(1); reply.u32(1); reply.u32(1); reply.u32(0);
        for (auto count : GenerationAdmission{}.waiting) reply.u32(count);
        reply.u8(0); channel.send(Message::Reply, reply.data());
        frame = channel.receive(); Reader acquire(frame.payload), backlog(std::span<uint8_t const>(frame.payload).last(4));
        require(acquire.u32() == 8 && acquire.u8() == 2 && backlog.u32() > 0, "new endpoint lost the owner's work horizon");
        reply.clear(); reply.u8(0); channel.send(Message::Reply, reply.data());
        // This broker understands the old decline but has no full timing operation.
        for (unsigned operation : {37, 35, 35})
        {
            frame = channel.receive(); Reader decline(frame.payload);
            require(decline.u32() == 8 && decline.u8() == operation, "slow transfer timing did not cache the legacy fallback");
            (void)read_lease(decline);
            require(decline.u64() == 1000 && decline.u32() == 500 && decline.string(64) == path,
                "slow transfer fallback changed its remaining wire observation");
            reply.clear();
            if (operation == 37)
            {
                require(decline.u64() == 2000 && decline.u64() == 300, "slow transfer timing order changed");
                reply.u8(1); reply.string("unknown broker operation"); channel.send(Message::Error, reply.data());
            }
            else channel.send(Message::Reply, reply.data());
            decline.finish();
        }
        // This warm broker supports scoped receipts without the optional wire time.
        for (unsigned operation : {38, 27, 27})
        {
            frame = channel.receive(); Reader delivery(frame.payload);
            require(delivery.u32() == 8 && delivery.u8() == operation, "delivery timing did not cache the scoped fallback");
            require(read_lease(delivery).task.kind == Kind::GenerateGpu && delivery.u64() == 2000 &&
                delivery.u64() == 4 && delivery.u64() == 32 && delivery.string(64) == path,
                "delivery timing fallback changed the scoped receipt");
            reply.clear();
            if (operation == 38)
            {
                require(delivery.u64() == 1000, "successful transfer timing changed on the wire");
                reply.u8(1); reply.string("unknown broker operation"); channel.send(Message::Error, reply.data());
            }
            else channel.send(Message::Reply, reply.data());
            delivery.finish();
        }
        frame = channel.receive(); Reader staged(frame.payload);
        require(staged.u32() == 8 && staged.u8() > 38, "the optional stage used an ordinary acquire on an older broker");
        reply.clear(); reply.u8(1); reply.string("unknown broker operation"); channel.send(Message::Error, reply.data());
        frame = channel.receive(); Reader ordinary(frame.payload);
        require(ordinary.u32() == 8 && ordinary.u8() == 2, "an older broker lost ordinary acquisition after declining staging");
        for (unsigned i = 0; i < 3; ++i) (void)ordinary.string(256);
        (void)ordinary.u64();
        require(ordinary.string(256) == "older", "a refused stage was replayed as an ordinary foreground job");
        reply.clear(); reply.u8(0); channel.send(Message::Reply, reply.data());
    });
    owner.reroute(successor.endpoint());
    auto choice = owner.finite_packed_route(session, packed);
    require(choice && choice->first == "known-worker", "an old broker disabled its replacement's placement API");
    auto const horizon = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    require(owner.generation_hint(session, request, &slots, &availability, {}, &roster) == 3 && slots == 1 &&
        roster && roster->complete && roster->routes.size() == 1 && !roster->routes.front().cpu_packed_batch &&
        !roster->routes.front().gpu_packed_batch && availability.admission && !owner.with_deadline(horizon).acquire(session, request, horizon),
        "a rerouted owner lost its broker's ordinary roster or interpreted an unknown packed width as a limit");
    require(owner.decline_slow_transfer(Lease{}, 1000, 500, path, {2000, 300}) &&
        owner.decline_slow_transfer(Lease{}, 1000, 500, path, {2000, 300}), "legacy slow transfer guidance was lost");
    owner.delivered(timed_delivery, {2000, 4, 32, 1000}, path);
    owner.with_deadline(horizon).delivered(timed_delivery, {2000, 4, 32, 1000}, path);
    auto proposed = packed; proposed.task_id = "staged"; proposed.kind = Kind::GenerateGpu;
    proposed.generation_output = GenerationOutput::Fresh;
    GenerationPreference const target{"known-worker", "instance", {"127.0.0.1", 47001}, horizon, true};
    require(!owner.acquire(session, proposed, finite, &target) && !owner.acquire(session, proposed, finite, &target) &&
        !owner.acquire(session, request), "legacy broker staging fallback was not isolated");
    upgraded.get();
}

void shared_host(BrokerOptions options, TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    options.admit_worker = [](auto const&, auto const& hw) { require(hw.host == "remote", "unexpected host"); };
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient first(endpoint, first_tls), second(endpoint, second_tls);
    auto a = offer("first", 43001), b = offer("second", 43002);
    for (auto worker : {&a, &b})
    {
        auto& h = worker->hardware; h.host = "remote"; h.gpu_identity = "gpu0";
        h.partition = {2, 1, 4608, 3072}; h.standing_host_bytes = 512;
        h.logical_cpus = 4; h.total_host_bytes = 9216; h.total_gpu_bytes = 4096; h.observed_at_unix_ms = 1;
    }
    first.register_worker(a);
    rejects([&] { second.register_worker(b); }); // Same GPU.
    b.hardware.gpu_identity = "gpu1";
    b.hardware.partition.host_bytes++;
    rejects([&] { second.register_worker(b); });
    b.hardware.partition.host_bytes--;
    b.hardware.partition.cpu_threads++;
    rejects([&] { second.register_worker(b); });
    b.hardware.partition.cpu_threads--;
    second.register_worker(b);
    first.register_worker(a); // A refresh replaces the original offer.
    b.hardware.partition.host_bytes++;
    rejects([&] { second.register_worker(b); });
    first.unregister_worker(a.instance);
    second.register_worker(b);
}
void selection(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls);
    first.register_worker(offer("first", 43001)); second.register_worker(offer("second", 43002));
    auto session = owner.open_owner("selection"); std::string fast, slow;
    auto worker = [&](Lease const& lease) -> BrokerClient&
    { return lease.worker_identity == certificate_identity(first_tls.cert_file) ? first : second; };
    for (uint64_t sequence = 1; sequence <= 2; ++sequence)
    {
        auto lease = owner.acquire(session, task("sample-" + std::to_string(sequence), sequence));
        require(bool(lease) && worker(*lease).begin(*lease, lease->owner_identity), "cost sample did not begin");
        worker(*lease).finish(*lease);
        if (sequence == 1) { slow = lease->worker_identity; owner.delivered(*lease, {1000000000, 32, 1024}); }
        else { fast = lease->worker_identity; owner.delivered(*lease, {1000000, 32, 1024}); }
        rejects([&] { owner.delivered(*lease, {1000000, 32, 1024}); });
        rejects([&] { worker(*lease).delivered(*lease, {1000000, 32, 1024}); });
    }
    require(fast != slow, "cold exploration skipped an eligible worker");
    auto preferred = owner.acquire(session, task("preferred", 3));
    require(preferred && preferred->worker_identity == fast, "measured completion cost did not prefer faster worker");
    require(worker(*preferred).begin(*preferred, preferred->owner_identity), "preferred task did not begin");
    std::this_thread::sleep_for(std::chrono::milliseconds(3)); // The measured 1 ms service is now overdue.
    auto spill = owner.acquire(session, task("spill", 4));
    require(spill && spill->worker_identity == slow, "busy fast worker prevented available slow-worker admission");
    owner.cancel(session, "spill", 1); worker(*preferred).finish(*preferred);
    for (uint64_t sequence = 5; sequence <= 64; ++sequence)
    {
        auto lease = owner.acquire(session, task("age-" + std::to_string(sequence), sequence));
        require(bool(lease) && worker(*lease).begin(*lease, lease->owner_identity), "age-fair task did not begin");
        worker(*lease).finish(*lease);
        owner.delivered(*lease, {lease->worker_identity == fast ? 1000000ull : 1000000000ull, 32, 1024});
        if (lease->worker_identity == slow) return;
    }
    throw std::runtime_error("measured worker age fairness did not revisit slow worker");
}
void concrete_resources(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto advertised = offer("concrete", 45001); advertised.capacity = {2, 2, 4096, 8192};
    advertised.capabilities |= capability(Kind::GenerateGpu); advertised.generation_profiles = {profile(Kind::GenerateGpu)};
    worker.register_worker(advertised);
    auto session = owner.open_owner("concrete");
    auto cpu = task("cpu", 1); auto first = owner.acquire(session, cpu); require(bool(first), "CPU resource lease missing");
    auto cpu_second = task("cpu-second", 2); auto second = owner.acquire(session, cpu_second);
    require(second && first->task.resources == cpu.resources && second->task.resources == cpu_second.resources,
            "CPU admission did not preserve exact concurrent grants");
    owner.cancel(session, "cpu", 1); owner.cancel(session, "cpu-second", 1);
    auto any = task("gpu", 3); any.kind = Kind::GenerateAny; any.resources.host_bytes = 65536;
    auto gpu = owner.acquire(session, any);
    require(gpu && gpu->task.kind == Kind::GenerateGpu && gpu->task.resources == advertised.generation_profiles.front().resources,
        "heterogeneous GPU lease did not negotiate the selected profile");
    auto repeated = owner.acquire(session, any); require(repeated && repeated->token == gpu->token, "concrete GPU lease polling changed request identity");
    auto pack = pack_task("pack", 4);
    auto concurrent = owner.acquire(session, pack);
    require(concurrent && concurrent->task.resources == pack.resources, "GPU profile monopolized unrelated host/CPU capacity");
    auto blocked = task("blocked", 5);
    require(!owner.acquire(session, blocked), "profile grants overcommitted worker slots");
    owner.cancel(session, "blocked", 1); owner.cancel(session, "gpu", 1);
    owner.cancel(session, "pack", 1);
    auto missing = task("unspecified", 6); missing.resources.host_bytes = 0;
    rejects([&] { (void)owner.acquire(session, missing); });
}
void publication_route(BrokerOptions options, TlsOptions const& owner_tls,
                       TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls);
    auto const session = owner.open_owner("publication-route");
    auto hybrid = offer("hybrid", 45001); hybrid.capacity = {2, 1, 8192, 4096};
    hybrid.capabilities |= capability(Kind::GenerateGpu);
    hybrid.generation_profiles = {profile(Kind::GenerateGpu), profile(Kind::GenerateCpu)};
    for (auto& profile : hybrid.generation_profiles) { profile.max_batch_members = 3; profile.member_host_bytes = 512; }
    first.register_worker(hybrid);
    auto request = task("terminal"); request.kind = Kind::GenerateAny; request.work_units = 3;
    auto const quote = owner.publication_route(session, request);
    require(quote && quote->instance == hybrid.instance && quote->endpoint == hybrid.endpoint &&
        quote->kind == Kind::GenerateGpu && quote->resources == Resources{1, 1, 2048, 2048},
        "a single-slot hybrid did not quote its eligible full-width default generation shape");
    request.generation_output = GenerationOutput::Fresh;
    auto const lease = owner.acquire(session, request);
    require(lease && lease->worker_identity == quote->identity && lease->task.kind == quote->kind &&
        lease->task.resources == quote->resources, "a cold paid grant did not match its full-width publication quote");
    request.generation_output = GenerationOutput::Packed;
    require(!owner.publication_route(session, request), "a live signed lease was priced as idle capacity");
    owner.cancel(session, request.task_id, request.attempt);
    ++hybrid.capacity_revision; hybrid.generation_profiles.front().max_batch_members = 1;
    first.register_worker(hybrid);
    auto const cpu = owner.publication_route(session, request);
    require(cpu && cpu->kind == Kind::GenerateCpu && cpu->resources == Resources{1, 1, 2048, 0},
        "a full-width CPU offer was hidden by an ineligible single-member GPU tier");
    second.register_worker(offer("another-lane", 45002));
    require(!owner.publication_route(session, request), "a competing worker lane was priced as a single paid route");
    second.unregister_worker("another-lane");
    ++hybrid.capacity_revision; hybrid.capacity.slots = 2; hybrid.capacity.gpu_bytes = 2048;
    first.register_worker(hybrid);
    require(!owner.publication_route(session, request), "a VRAM-limited GPU hid an independent CPU lane on the same worker");
    auto gpu = task("concurrent-gpu", 2); gpu.kind = Kind::GenerateGpu;
    auto cpu_task = task("concurrent-cpu", 3);
    require(owner.acquire(session, gpu) && owner.acquire(session, cpu_task), "the quoted multi-lane worker could not run CPU and GPU together");
    owner.cancel(session, gpu.task_id, gpu.attempt); owner.cancel(session, cpu_task.task_id, cpu_task.attempt);
    ++hybrid.capacity_revision; hybrid.capacity.host_bytes = 2048;
    for (auto& profile : hybrid.generation_profiles) { profile.resources.host_bytes = 1400; profile.member_host_bytes = 128; }
    first.register_worker(hybrid);
    auto constrained = owner.publication_route(session, request);
    require(constrained && constrained->kind == Kind::GenerateCpu && constrained->resources.host_bytes == 1656,
        "a second nominal slot without RAM for a second task hid the only feasible publication lane");
    ++hybrid.capacity_revision; hybrid.capacity.host_bytes = 8192; hybrid.capacity.gpu_bytes = 4096;
    first.register_worker(hybrid);
    require(!owner.publication_route(session, request), "parallel GPU reservations were priced as a single paid route");
}
void codec_window_limits(BrokerOptions options, TlsOptions const& owner_tls,
                         TlsOptions const& small_tls, TlsOptions const& large_tls)
{
    for (unsigned limit = 0; limit < 3; ++limit)
    {
        RunningBroker running(options); auto endpoint = running.server.endpoint();
        BrokerClient owner(endpoint, owner_tls), small_worker(endpoint, small_tls), large(endpoint, large_tls);
        auto restricted = offer("codec-small", 45002); restricted.codec_limits = {64, 4096};
        auto invalid = restricted; invalid.codec_limits.max_chunks = 0;
        rejects([&] { small_worker.register_worker(invalid); });
        invalid = restricted; invalid.codec_limits.max_task_bytes = 0;
        rejects([&] { small_worker.register_worker(invalid); });
        invalid = restricted; invalid.codec_limits.max_task_bytes = UINT64_MAX;
        rejects([&] { small_worker.register_worker(invalid); });
        small_worker.register_worker(restricted); auto session = owner.open_owner("codec-limits");
        auto request = pack_task("codec-window");
        if (limit == 0)
        {
            request.chunk_count = default_max_codec_chunks;
            request.work_units = codec_window_header_bytes + uint64_t(request.chunk_count) * codec_chunk_header_bytes;
        }
        else if (limit == 1) request.work_units = restricted.codec_limits.max_task_bytes + 1;
        else request.max_output_bytes = restricted.codec_limits.max_task_bytes + 1;
        auto malformed = request; malformed.chunk_count = 0;
        rejects([&] { (void)owner.acquire(session, malformed); });
        malformed = request; malformed.max_output_bytes = 0;
        rejects([&] { (void)owner.acquire(session, malformed); });
        malformed = request; malformed.work_units = codec_window_header_bytes;
        rejects([&] { (void)owner.acquire(session, malformed); });
        malformed = request; malformed.work_units = UINT64_MAX;
        rejects([&] { (void)owner.acquire(session, malformed); });
        malformed = request; malformed.max_output_bytes = UINT64_MAX;
        rejects([&] { (void)owner.acquire(session, malformed); });
        malformed = task("generation-with-codec-bounds"); malformed.chunk_count = 1;
        rejects([&] { (void)owner.acquire(session, malformed); });
        malformed = task("generation-with-codec-bounds"); malformed.max_output_bytes = 1;
        rejects([&] { (void)owner.acquire(session, malformed); });
        require(!owner.acquire(session, request), "codec task ignored a worker's count/input/output bound");
        auto fitting = offer("codec-large", 45003); large.register_worker(fitting);
        auto lease = owner.acquire(session, request);
        require(lease && lease->worker_identity == certificate_identity(large_tls.cert_file) && lease->task == request &&
            large.begin(*lease, lease->owner_identity), "codec task did not select a worker supporting its exact window");
        auto changed = *lease; ++changed.task.chunk_count;
        rejects([&] { large.renew(changed); });
        changed = *lease; ++changed.task.max_output_bytes;
        rejects([&] { large.renew(changed); });
        auto changed_offer = fitting; ++changed_offer.codec_limits.max_chunks; ++changed_offer.capacity_revision;
        rejects([&] { large.register_worker(changed_offer); });
        large.finish(*lease);
        auto changed_retry = request; ++changed_retry.attempt; ++changed_retry.max_output_bytes;
        rejects([&] { (void)owner.acquire(session, changed_retry); });
    }
}
void retry_eligibility(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    options.lease_ms = 5000;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls);
    auto gpu_offer = offer("gpu-rejection", 46001); gpu_offer.capacity.gpu_bytes = 8192;
    gpu_offer.capabilities |= capability(Kind::GenerateGpu); gpu_offer.generation_profiles = {profile(Kind::GenerateGpu)};
    first.register_worker(gpu_offer);
    auto session = owner.open_owner("retry"); auto any = task("member", 1); any.kind = Kind::GenerateAny;
    auto gpu = owner.acquire(session, any); require(gpu && gpu->task.kind == Kind::GenerateGpu, "initial GPU probe missing");
    require(first.begin(*gpu, gpu->owner_identity), "GPU probe did not begin");
    rejects([&] { owner.reject(*gpu, FailureCode::UnsupportedResources); });
    first.reject(*gpu, FailureCode::UnsupportedResources);
    any.attempt = 2; auto cpu = owner.acquire(session, any);
    require(cpu && cpu->task.kind == Kind::GenerateCpu && cpu->worker_identity == gpu->worker_identity,
            "unsupported GPU did not fall back to same worker CPU");
    require(first.begin(*cpu, cpu->owner_identity), "CPU fallback did not begin"); first.finish(*cpu);
    auto refusal_owner = owner.open_owner("unstarted-refusal");
    auto refused = pack_task("unstarted", 1);
    auto unstarted = owner.acquire(refusal_owner, refused); require(bool(unstarted), "unstarted codec grant missing");
    rejects([&] { second.reject(*unstarted, FailureCode::RefusedBeforeBegin); });
    auto altered = *unstarted; ++altered.task.attempt;
    rejects([&] { first.reject(altered, FailureCode::RefusedBeforeBegin); });
    first.reject(*unstarted, FailureCode::RefusedBeforeBegin);
    rejects([&] { owner.abandon(*unstarted); });
    ++refused.attempt; auto retry = owner.acquire(refusal_owner, refused);
    require(retry && retry->worker_identity == unstarted->worker_identity && first.begin(*retry, retry->owner_identity),
        "unread temporary refusal excluded the worker from the retry");
    rejects([&] { first.reject(*unstarted, FailureCode::RefusedBeforeBegin); });
    rejects([&] { first.reject(*retry, FailureCode::RefusedBeforeBegin); });
    first.renew(*retry); first.finish(*retry);
    auto interrupted = task("interrupted", 2);
    auto transfer = owner.acquire(refusal_owner, interrupted);
    require(transfer && first.begin(*transfer, transfer->owner_identity), "lost transfer did not begin");
    owner.abandon(*transfer); first.finish(*transfer); ++interrupted.attempt;
    require(!owner.acquire(refusal_owner, interrupted), "abandoned worker was reused for its own retry");
    uint32_t slots = 0;
    require(!owner.generation_hint(refusal_owner, interrupted, &slots) && !slots,
        "a queued retry advertised the worker that lost its transfer");
    require(owner.generation_hint(refusal_owner, task("probe"), &slots) && slots == 1,
        "excluding one retry hid its worker from unrelated work");
    second.register_worker(offer("network-retry", 46002));
    require(owner.generation_hint(refusal_owner, interrupted, &slots) && slots == 1,
        "a fresh worker did not become eligible for the queued retry");
    owner.cancel(refusal_owner, interrupted.task_id, interrupted.attempt);
    auto request = task("network", 2); auto disconnected = owner.acquire(session, request); require(bool(disconnected), "network retry lease missing");
    auto worker = [&](Lease const& lease) -> BrokerClient&
    { return lease.worker_identity == certificate_identity(first_tls.cert_file) ? first : second; };
    require(worker(*disconnected).begin(*disconnected, disconnected->owner_identity), "network retry lease did not begin");
    owner.abandon(*disconnected); request.attempt = 2;
    auto replacement = owner.acquire(session, request);
    require(replacement && replacement->worker_identity != disconnected->worker_identity &&
        worker(*replacement).begin(*replacement, replacement->owner_identity), "network retry waited for the lost worker's lease");
    auto third = owner.open_owner("competing-owner"); auto waiting = task("waiting");
    require(!owner.acquire(third, waiting), "retry released the lost worker's physical reservation early");
    stale_lease_rejects([&] { worker(*disconnected).renew(*disconnected); });
    worker(*disconnected).finish(*disconnected);
    bool stale = false;
    try { owner.delivered(*disconnected, {1000000, 0, 1024}); } catch (StaleDelivery const&) { stale = true; }
    require(stale, "late output from the abandoned worker was accepted");
    auto next = owner.acquire(third, waiting);
    require(next && next->worker_identity == disconnected->worker_identity, "old Finish changed the replacement reservation");
    rejects([&] { owner.cancel(session, request.task_id, 1); });
    worker(*replacement).renew(*replacement); worker(*replacement).finish(*replacement);
    owner.delivered(*replacement, {1000000, 0, 1024}); owner.cancel(third, waiting.task_id, 1);

    auto cancelled = task("ordinary-cancellation", 3); auto original = owner.acquire(session, cancelled);
    require(original && worker(*original).begin(*original, original->owner_identity), "ordinary cancellation did not begin");
    owner.cancel(session, cancelled.task_id, cancelled.attempt); ++cancelled.attempt;
    require(!owner.acquire(session, cancelled), "ordinary cancellation detached an unacknowledged lease");
    worker(*original).finish(*original);
    require(bool(owner.acquire(session, cancelled)), "completed cancellation retained its reservation");

    // A second attempt also needs space for its own broker record. At the
    // configured limit the same retry waits for the lost reservation to expire.
    options.max_tasks = 1; options.lease_ms = 800;
    RunningBroker limited(options); auto address = limited.server.endpoint();
    BrokerClient client(address, owner_tls), lost(address, first_tls), survivor(address, second_tls);
    lost.register_worker(offer("bounded-lost", 46003)); auto active = client.open_owner("bounded-retry");
    auto work = task("bounded"); auto held = client.acquire(active, work);
    require(held && lost.begin(*held, held->owner_identity), "bounded lost worker did not begin");
    survivor.register_worker(offer("bounded-survivor", 46004)); client.abandon(*held); ++work.attempt;
    require(!client.acquire(active, work) && client.status({StatusSection::Jobs}).jobs == 1, "retry exceeded the broker task limit");
    std::this_thread::sleep_for(std::chrono::milliseconds(options.lease_ms + 100));
    auto resumed = client.acquire(active, work);
    require(resumed && resumed->worker_instance == "bounded-survivor" && client.status({StatusSection::Jobs}).jobs == 1,
        "expired physical reservation prevented the bounded retry");
}
void queued_eligibility(BrokerOptions options, TlsOptions const& owner_tls,
                        TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    for (bool incompatible : {false, true})
    {
        RunningBroker running(options); auto endpoint = running.server.endpoint();
        BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls);
        first.register_worker(offer("small-worker", 48001)); auto session = owner.open_owner("queued-eligibility");
        auto heavy = task("heavy-first", 1); heavy.resources.host_bytes = 8192;
        if (incompatible) heavy.compatibility = "other-format";
        require(!owner.acquire(session, heavy), "blocked generation unexpectedly fit the small worker");
        auto cpu = task("fitting-cpu", 2); auto cpu_lease = owner.acquire(session, cpu);
        require(cpu_lease && first.begin(*cpu_lease, cpu_lease->owner_identity), "blocked generation prevented a fitting CPU task");
        auto pack = pack_task("fitting-pack", 3);
        require(!owner.acquire(session, pack), "fitting pack task ignored the running CPU reservation");
        require(!owner.acquire(session, heavy), "blocked generation left its queue prematurely");
        first.finish(*cpu_lease); auto pack_lease = owner.acquire(session, pack);
        require(pack_lease && first.begin(*pack_lease, pack_lease->owner_identity), "blocked generation prevented a fitting pack task");
        auto later_heavy = heavy; later_heavy.task_id = "heavy-later"; later_heavy.sequence = 4;
        require(!owner.acquire(session, later_heavy), "later heavy task unexpectedly fit an existing worker");
        auto large = offer("large-worker", 48002); large.capacity.host_bytes = 16384; large.compatibility = heavy.compatibility;
        second.register_worker(large);
        auto resumed = owner.acquire(session, heavy);
        require(resumed && resumed->worker_identity == certificate_identity(second_tls.cert_file),
                "oldest blocked generation did not resume when a fitting worker registered");
        require(!owner.acquire(session, later_heavy), "later generation bypassed the older eligible task");
        require(second.begin(*resumed, resumed->owner_identity), "resumed generation did not begin"); second.finish(*resumed);
        auto next = owner.acquire(session, later_heavy);
        require(next && second.begin(*next, next->owner_identity), "eligible generation FIFO did not advance");
        second.finish(*next); first.finish(*pack_lease);
    }
}
void automatic_generation_cpus(BrokerOptions options, TlsOptions const& owner_tls,
                               TlsOptions const& small_tls, TlsOptions const& large_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), small_worker(endpoint, small_tls), large(endpoint, large_tls);
    auto small_offer = offer("small-cpu-policy", 49001); small_offer.capacity = {2, 2, 4096, 0}; small_offer.generation_threads = 2;
    auto large_offer = offer("large-cpu-policy", 49002); large_offer.capacity = {8, 1, 4096, 0}; large_offer.generation_threads = 6;
    auto invalid_offer = small_offer; invalid_offer.generation_threads = 0;
    rejects([&] { small_worker.register_worker(invalid_offer); }); invalid_offer.generation_threads = 3;
    rejects([&] { small_worker.register_worker(invalid_offer); });
    small_worker.register_worker(small_offer); large.register_worker(large_offer); auto session = owner.open_owner("automatic-cpus");
    auto first_request = task("auto-first", 1); first_request.resources.cpu_threads = 0;
    auto second_request = task("auto-second", 2); second_request.resources.cpu_threads = 0;
    auto first = owner.acquire(session, first_request), second = owner.acquire(session, second_request);
    require(first && second && first->worker_identity != second->worker_identity, "automatic CPU tasks did not use both worker sizes");
    auto const small_identity = certificate_identity(small_tls.cert_file);
    auto small_lease = first->worker_identity == small_identity ? *first : *second;
    auto large_lease = first->worker_identity == small_identity ? *second : *first;
    require(small_lease.task.resources.cpu_threads == small_offer.generation_threads &&
        large_lease.task.resources.cpu_threads == large_offer.generation_threads,
        "automatic CPU grants did not honor each worker generation policy");
    require(small_worker.begin(small_lease, small_lease.owner_identity) && large.begin(large_lease, large_lease.owner_identity),
            "automatic CPU leases did not begin");
    small_worker.finish(small_lease); owner.delivered(small_lease, {1000000000, 32, 1024});
    auto explicit_request = task("explicit-small", 3); auto explicit_lease = owner.acquire(session, explicit_request);
    require(explicit_lease && explicit_lease->worker_identity == small_identity && explicit_lease->task.resources.cpu_threads == 1 &&
        small_worker.begin(*explicit_lease, explicit_lease->owner_identity), "explicit smaller CPU request was not preserved");
    auto waiting_request = task("auto-waiting", 4); waiting_request.resources.cpu_threads = 0;
    require(!owner.acquire(session, waiting_request), "automatic CPU policy was silently reduced to available threads");
    auto pack_request = pack_task("single-codec", 5);
    auto pack = owner.acquire(session, pack_request);
    require(pack && pack->task.resources.cpu_threads == 1, "codec did not retain its single-thread grant");
    owner.cancel(session, "single-codec", 1);
    require(!owner.acquire(session, waiting_request), "automatic CPU job overlapped an incomplete policy grant");
    small_worker.finish(*explicit_lease); auto full_policy = owner.acquire(session, waiting_request);
    require(full_policy && full_policy->task.resources.cpu_threads == small_offer.generation_threads,
            "automatic CPU job did not resume with its full worker policy");
    auto repeated = owner.acquire(session, waiting_request);
    require(repeated && repeated->token == full_policy->token, "automatic CPU request polling changed its canonical lease");
    owner.cancel(session, "auto-waiting", 1);
    large.finish(large_lease); owner.delivered(large_lease, {1000000, 32, 1024});
    auto explicit_large = task("explicit-large", 6); explicit_large.resources.cpu_threads = 3;
    auto bounded = owner.acquire(session, explicit_large);
    require(bounded && bounded->worker_identity == large_lease.worker_identity && bounded->task.resources.cpu_threads == 3 &&
        large.begin(*bounded, bounded->owner_identity), "explicit CPU request ignored the selected worker policy bound");
    large.finish(*bounded);
    auto invalid_pack = pack_task("invalid-codec", 7); invalid_pack.resources.cpu_threads = 0;
    rejects([&] { (void)owner.acquire(session, invalid_pack); });
    auto excessive = task("excessive-cpus", 7); excessive.resources.cpu_threads = 7;
    require(!owner.acquire(session, excessive), "explicit CPU request exceeded all worker generation policies"); owner.cancel(session, "excessive-cpus", 1);
    auto preferred = task("measured-auto", 8); preferred.resources.cpu_threads = 0;
    auto measured = owner.acquire(session, preferred);
    require(measured && measured->worker_identity == large_lease.worker_identity && measured->task.resources.cpu_threads == large_offer.generation_threads,
            "automatic CPU scheduling did not reuse observations for the concrete grant");
    owner.cancel(session, "measured-auto", 1);
}
void capacity_refresh(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto original = offer("capacity", 47001); original.capacity.slots = 2; worker.register_worker(original);
    auto session = owner.open_owner("capacity");
    auto first = owner.acquire(session, task("retained", 1)); require(bool(first), "capacity lease missing");
    require(worker.begin(*first, first->owner_identity), "capacity lease did not begin");
    auto smaller = original.capacity; smaller.host_bytes = 2048;
    worker.finish(*first, CapacityUpdate{smaller, 2});
    // An older heartbeat arriving after completion cannot restore the old cap.
    worker.register_worker(original);
    auto large = task("large", 2); large.resources.host_bytes = 4096;
    require(!owner.acquire(session, large), "stale heartbeat inflated retained-memory capacity");
    // A repeated finish also cannot apply a newer-looking stale capacity.
    worker.finish(*first, CapacityUpdate{original.capacity, 3});
    require(!owner.acquire(session, large), "duplicate finish changed current worker capacity");
    original.capacity_revision = 3; worker.register_worker(original);
    auto admitted = owner.acquire(session, large); require(bool(admitted), "new capacity revision did not admit waiting work");
    owner.cancel(session, "large", 1);
    auto probe = owner.acquire(session, task("reject", 3)); require(bool(probe), "capacity rejection lease missing");
    require(worker.begin(*probe, probe->owner_identity), "capacity rejection lease did not begin");
    worker.reject(*probe, FailureCode::UnsupportedResources, CapacityUpdate{smaller, 4});
    original.capacity_revision = 3; worker.register_worker(original);
    auto last = task("still-large", 4); last.resources.host_bytes = 4096;
    require(!owner.acquire(session, last), "admission rejection did not atomically refresh capacity");
    owner.cancel(session, "still-large", 1);
}
void adaptive_generation_capacity(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto original = offer("adaptive-generation", 47003); original.generation_threads = 2;
    auto initial = profile(Kind::GenerateCpu); initial.cpu_threads = initial.resources.cpu_threads = 2;
    original.generation_profiles = {initial}; worker.register_worker(original);
    auto session = owner.open_owner("adaptive-generation");
    auto request = task("before-pressure"); request.resources.cpu_threads = 0;
    auto first = owner.acquire(session, request);
    require(first && first->task.resources.cpu_threads == 2 && worker.begin(*first, first->owner_identity),
        "worker did not start with its advertised generation fanout");
    auto reduced = original.capacity; reduced.cpu_threads = 1;
    auto reduced_profile = initial; reduced_profile.cpu_threads = reduced_profile.resources.cpu_threads = 1;
    worker.finish(*first, CapacityUpdate{reduced, 2, std::vector{reduced_profile}});
    worker.register_worker(original);
    request = task("under-pressure", 2); request.resources.cpu_threads = 0;
    auto smaller = owner.acquire(session, request);
    require(smaller && smaller->task.resources.cpu_threads == 1 && worker.begin(*smaller, smaller->owner_identity),
        "worker capacity revision did not lower generation fanout or stale registration restored it");
    worker.finish(*smaller, CapacityUpdate{original.capacity, 3, std::vector{initial}});
    request = task("after-pressure", 3); request.resources.cpu_threads = 0;
    auto restored = owner.acquire(session, request);
    require(restored && restored->task.resources.cpu_threads == 2, "worker capacity revision did not restore generation fanout");
    require(worker.begin(*restored, restored->owner_identity), "restored generation lease did not begin"); worker.finish(*restored);
    original.capacity_revision = 3; original.generation_threads = 1; original.generation_profiles = {reduced_profile};
    rejects([&] { worker.register_worker(original); });
    original.capacity_revision = 4; worker.register_worker(original);
    request = task("registered-pressure", 4); request.resources.cpu_threads = 0;
    auto registered = owner.acquire(session, request);
    require(registered && registered->task.resources.cpu_threads == 1, "new registered capacity revision retained stale generation fanout");
    require(worker.begin(*registered, registered->owner_identity), "registered generation lease did not begin");
    auto withdrawn = original; withdrawn.capacity.cpu_threads = 0; ++withdrawn.capacity_revision;
    worker.finish(*registered, CapacityUpdate{withdrawn.capacity, withdrawn.capacity_revision, withdrawn.generation_profiles});
    request = task("withdrawn-cpus", 5); request.resources.cpu_threads = 0;
    require(!owner.generation_hint(session, request) && !owner.acquire(session, request),
        "zero CPU capacity update allowed new work between worker heartbeats");
    auto const queued_for = [&](WaitReason reason)
    {
        auto const page = owner.status({StatusSection::Jobs});
        return std::any_of(page.job_records.begin(), page.job_records.end(), [&](auto const& job)
            { return job.state == JobState::Queued && job.waiting == reason; });
    };
    require(queued_for(WaitReason::CpuCapacity), "worker capacity withdrawal was not visible to the queued job");
    withdrawn.admission = WorkerAdmission::Paused; worker.register_worker(withdrawn);
    auto const status = worker.status().worker_records.at(0);
    require(!status.capacity.cpu_threads && status.admission == WorkerAdmission::Paused, "broker concealed zero CPU capacity");
    require(queued_for(WaitReason::WorkerPaused), "zero CPU capacity obscured the worker pause");
    original.capacity_revision = withdrawn.capacity_revision + 1; worker.register_worker(original);
    require(bool(owner.acquire(session, request)), "zero CPU offer did not recover its pending job");
    owner.cancel(session, request.task_id, request.attempt);
}

void worker_route_change(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto original = offer("route-change", 47002); original.capacity.slots = 2;
    worker.register_worker(original); auto session = owner.open_owner("route-change");
    auto first = owner.acquire(session, task("old-route", 1));
    require(first && worker.begin(*first, first->owner_identity), "old-route lease did not begin");
    auto updated = original; updated.endpoint.port = 47003;
    permanent_rejects([&] { worker.register_worker(updated); });
    auto alias = updated; alias.endpoint.host = "::1";
    auto const epoch = worker.register_worker_route(alias, nullptr, nullptr);
    require(epoch == first->epoch && alias.endpoint == original.endpoint,
        "an alternate control route changed the primary endpoint at the same revision");
    alias = updated; ++alias.capacity_revision; alias.endpoint.host = "::1";
    require(worker.register_worker_route(alias, nullptr, nullptr) == epoch && alias.endpoint == original.endpoint &&
        worker.status().worker_records.at(0).endpoint == original.endpoint,
        "an alternate control address replaced the working endpoint with a newer capacity revision");
    updated.capacity_revision = alias.capacity_revision;
    ++updated.capacity_revision; worker.register_worker(updated);
    worker.renew(*first);
    auto second = owner.acquire(session, task("new-route", 2));
    require(second && second->endpoint == updated.endpoint, "new lease retained an obsolete worker route");
    auto changed = *first; changed.endpoint = updated.endpoint;
    permanent_rejects([&] { worker.renew(changed); });
    worker.finish(*first); owner.cancel(session, "new-route", 1);
    worker.register_worker(original);
    auto last = owner.acquire(session, task("current-route", 3));
    require(last && last->endpoint == updated.endpoint, "late registration restored the old worker route");
}
void listen_interfaces(BrokerOptions options, TlsOptions const& owner_tls)
{
#ifdef _WIN32
    DWORD loopback = 0; require(::GetBestInterface(::inet_addr("127.0.0.1"), &loopback) == NO_ERROR, "cannot find loopback interface");
    options.tls.listen_interfaces = {std::to_string(loopback)};
#else
    options.tls.listen_interfaces = {"lo"};
#endif
    options.tls.listen_lan = true;
    {
        RunningBroker running(options); BrokerClient owner(running.server.endpoint(), owner_tls);
        owner.open_owner("allowed-loopback");
    }
    options.tls.listen_interfaces = {"nonexistent-test-interface"}; options.tls.listen_lan = false;
    RunningBroker running(options); BrokerClient owner(running.server.endpoint(), owner_tls);
    rejects([&] { owner.open_owner("blocked-loopback"); });
}
void mixed_backend_selection(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto mixed = offer("mixed-backends", 49501); mixed.capacity.slots = 2;
    mixed.capabilities |= capability(Kind::GenerateGpu); mixed.generation_profiles = {profile(Kind::GenerateGpu)};
    mixed.capacity.gpu_bytes = mixed.generation_profiles.front().resources.gpu_bytes;
    worker.register_worker(mixed); auto session = owner.open_owner("mixed-backends");
    for (uint64_t sequence = 1; sequence <= 3; ++sequence)
    {
        auto request = task("mixed-" + std::to_string(sequence), sequence); request.kind = Kind::GenerateAny;
        auto grant = owner.acquire(session, request);
        require(grant && worker.begin(*grant, grant->owner_identity), "mixed backend sample did not begin");
        require(grant->task.kind == (sequence == 1 ? Kind::GenerateGpu : Kind::GenerateCpu),
            "auto did not compare CPU and GPU candidates on the same offer");
        worker.finish(*grant);
        owner.delivered(*grant, {grant->task.kind == Kind::GenerateGpu ? 1000000000ull : 1000000ull, 32, 1024});
    }
    session = owner.open_owner("mixed-queue");
    for (auto kind : {Kind::GenerateGpu, Kind::GenerateCpu})
    {
        auto sample = task(kind == Kind::GenerateGpu ? "gpu" : "cpu", kind == Kind::GenerateGpu ? 1 : 2); sample.kind = kind;
        auto grant = owner.acquire(session, sample);
        require(grant && worker.begin(*grant, grant->owner_identity), "mixed queue calibration did not start");
        worker.finish(*grant); owner.delivered(*grant, {kind == Kind::GenerateGpu ? 300000000ull : 2000000000ull, 32, 1024});
    }
    auto active = task("active-gpu", 3); active.kind = Kind::GenerateGpu;
    auto gpu = owner.acquire(session, active);
    require(gpu && worker.begin(*gpu, gpu->owner_identity), "mixed queue GPU did not start");
    auto tail = task("either-backend", 4); tail.kind = Kind::GenerateAny;
    require(!owner.acquire(session, tail), "idle CPU took a member the occupied GPU could finish sooner");
    owner.cancel(session, tail.task_id, 1);
    auto cpu = owner.acquire(session, task("cpu-only", 5));
    require(cpu && cpu->task.kind == Kind::GenerateCpu && worker.begin(*cpu, cpu->owner_identity),
        "incompatible GPU delayed an explicit CPU request");
    worker.finish(*cpu); worker.finish(*gpu);
}
void mixed_generation_slots(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto mixed = offer("mixed-slots", 49501); mixed.capacity = {6, 3, 5120, 2048};
    mixed.capabilities |= capability(Kind::GenerateGpu); mixed.generation_threads = 2;
    mixed.generation_profiles = {profile(Kind::GenerateGpu), profile(Kind::GenerateCpu, 2048)};
    for (auto& p : mixed.generation_profiles) p.cpu_threads = p.resources.cpu_threads = mixed.generation_threads;
    mixed.generation_profiles.front().max_batch_members = 4;
    mixed.independent_k_mask = 1u << mixed.min_k;
    worker.register_worker(mixed);
    auto session = owner.open_owner("mixed-slots");
    auto request = task("mixed"); request.kind = Kind::GenerateAny; request.resources.cpu_threads = 0;
    auto check = [&](unsigned total, unsigned free)
    {
        uint32_t slots = 0;
        BrokerClient::GenerationAvailability availability; std::shared_ptr<GenerationRoster const> roster;
        owner.generation_hint(session, request, &slots, &availability, "test-format", &roster);
        require(slots == total && availability.admission && availability.admission->available_slots == free &&
            roster && roster->routes.size() == 1 && roster->routes.front().cpu_slots == 2 && roster->routes.front().gpu_slots == 1,
            "mixed generation capacity lost a fitting worker slot or counted a reservation twice");
        require(!availability.independent_batch && availability.independent_slots[4] == 1,
            "CPU slots were counted as independent GPU pipelines");
        owner.generation_hint(session, request, &slots);
        require(slots == total, "ordinary and detailed generation hints disagreed on mixed slots");
    };
    check(3, 3);
    auto gpu = request; gpu.kind = Kind::GenerateGpu;
    auto held = owner.acquire(session, gpu);
    require(held && worker.begin(*held, held->owner_identity), "mixed worker GPU did not start");
    check(3, 2);
    auto reduced = mixed.capacity; reduced.host_bytes = 4096;
    worker.finish(*held, CapacityUpdate{reduced, 2});
    check(2, 2);
}
void batched_profiles(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto batch = offer("batch-profile", 49502); batch.capacity = {2, 2, 4096, 0};
    auto generic = batch; generic.instance = "without-generation-profiles"; worker.register_worker(generic);
    auto bounds = owner.open_owner("generation-parameters");
    for (auto const& [k, strength] : {std::pair{18, 0}, {18, 1}, {18, 16}, {28, 18}})
    {
        auto request = task("impossible"); request.k = uint8_t(k); request.strength = uint8_t(strength);
        auto invalid = profile(Kind::GenerateCpu); invalid.k = request.k; invalid.strength = request.strength;
        auto advertised = batch; advertised.generation_profiles = {invalid};
        permanent_rejects([&] { worker.register_worker(advertised); }, "compute broker: invalid generation resource profile");
        permanent_rejects([&] { (void)owner.acquire(bounds, request); }, "compute broker: invalid compute task");
        require(!owner.generation_hint(bounds, request), "unprofiled CPU reported capacity for impossible generation");
    }
    uint64_t sequence = 0;
    for (auto const& [k, strength] : {std::pair{18, 15}, {28, 17}})
    {
        auto request = task("permitted-" + std::to_string(k), ++sequence); request.k = uint8_t(k); request.strength = uint8_t(strength);
        auto lease = owner.acquire(bounds, request);
        require(lease && worker.begin(*lease, lease->owner_identity), "unprofiled CPU rejected the highest supported strength");
        worker.finish(*lease);
    }
    auto codec = pack_task("legacy-codec", ++sequence); codec.strength = 0;
    auto encoded = owner.acquire(bounds, codec);
    require(encoded && worker.begin(*encoded, encoded->owner_identity), "codec request required a generation strength");
    worker.finish(*encoded); owner.close_owner(bounds); worker.unregister_worker(generic.instance);
    auto model = profile(Kind::GenerateCpu); model.member_host_bytes = 512; model.max_batch_members = 4;
    batch.generation_profiles = {model};
    auto invalid = batch; invalid.generation_profiles.push_back(model);
    rejects([&] { worker.register_worker(invalid); });
    invalid = batch; invalid.generation_profiles.front().max_batch_members = max_generation_batch_members + 1;
    rejects([&] { worker.register_worker(invalid); });
    worker.register_worker(batch); auto session = owner.open_owner("batch-profile");
    auto request = task("batch", 1); request.work_units = 4;
    require(owner.generation_hint(session, request) == 4, "batch hint ignored the advertised maximum");
    auto grant = owner.acquire(session, request);
    require(grant && grant->task.work_units == request.work_units && grant->task.resources.host_bytes == 2560 &&
        worker.begin(*grant, grant->owner_identity), "batch profile did not reserve the exact immutable count");
    require(owner.generation_hint(session, request) == 4, "busy workers hid their supported batch shape");
    auto full = task("second-batch", 2); full.work_units = 4;
    require(!owner.acquire(session, full), "batches overcommitted host memory");
    auto changed = request; changed.work_units = 2; changed.attempt = 2;
    rejects([&] { (void)owner.acquire(session, changed); });
    auto updated = batch.generation_profiles; updated.front().resources.host_bytes = 512;
    auto capacity = batch.capacity; capacity.host_bytes = 2048;
    CapacityUpdate const warm{capacity, 2, updated};
    require(!warm.for_broker(warm.revision).generation_profiles, "acknowledged revision retransmitted its generation profiles");
    // The heartbeat can cache the warm revision locally while this broker
    // still holds the cold offer. Finish must reprice its already queued job.
    worker.finish(*grant, warm.for_broker(batch.capacity_revision));
    worker.register_worker(batch);
    auto next = owner.acquire(session, full);
    require(next && next->task.work_units == 4 && next->task.resources.host_bytes == 2048,
        "retained capacity/profile update was not applied atomically");
    owner.cancel(session, full.task_id, full.attempt);
    auto unavailable = task("too-many", 3); unavailable.work_units = 5;
    require(!owner.acquire(session, unavailable), "batch exceeded the worker profile maximum");
    owner.cancel(session, unavailable.task_id, unavailable.attempt);
}
void packed_route_widths(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls);
    auto const first_id = certificate_identity(first_tls.cert_file), second_id = certificate_identity(second_tls.cert_file);
    auto first_offer = offer("narrowing-packed", 49503); first_offer.capacity = {2, 1, 3072, 2048};
    first_offer.capabilities |= capability(Kind::GenerateGpu);
    auto cpu = profile(Kind::GenerateCpu), gpu = profile(Kind::GenerateGpu);
    cpu.max_batch_members = gpu.max_batch_members = 4;
    cpu.member_host_bytes = 512; gpu.member_host_bytes = 1024;
    first_offer.generation_profiles = {cpu, gpu};
    first.register_worker(first_offer);
    auto session = owner.open_owner("packed-route-widths");
    auto singleton = task("active-singleton"); singleton.kind = Kind::GenerateGpu;
    auto lease = owner.acquire(session, singleton);
    require(lease && first.begin(*lease, lease->owner_identity), "packed width fixture did not reserve its first worker");
    auto second_offer = first_offer; second_offer.instance = "wide-packed"; second_offer.endpoint.port = 49504;
    second_offer.capacity.host_bytes = 4096; second_offer.capabilities &= ~capability(Kind::GenerateCpu);
    second_offer.generation_profiles = {gpu}; second.register_worker(second_offer);

    auto request = task("packed-widths", 2); request.kind = Kind::GenerateAny;
    BrokerClient::GenerationAvailability availability; std::shared_ptr<GenerationRoster const> roster;
    auto query = [&]
    {
        require(owner.generation_hint(session, request, nullptr, &availability, "test-format", &roster) == 4 &&
            roster && roster->complete && roster->routes.size() == 2 && availability.admission,
            "packed width observations changed the ordinary aggregate hint");
    };
    auto route = [&](std::string const& identity) -> GenerationRoute const&
    {
        auto const at = std::find_if(roster->routes.begin(), roster->routes.end(), [&](auto const& candidate)
            { return candidate.identity == identity; });
        require(at != roster->routes.end(), "packed width observation lost an eligible route");
        return *at;
    };
    query();
    require(availability.admission->available_slots == 1 && route(first_id).gpu_packed_batch == 3 &&
        route(first_id).cpu_packed_batch == 4 && route(second_id).gpu_packed_batch == 4 && route(second_id).cpu_packed_batch == 0,
        "packed widths confused full offers with reservations or mixed worker backends");

    auto reduced = first_offer.capacity; reduced.host_bytes = 2048;
    first.finish(*lease, CapacityUpdate{reduced, 2});
    query();
    auto const& narrower = route(first_id);
    require(availability.admission->available_slots == 2 && narrower.instance == first_offer.instance &&
        narrower.endpoint == first_offer.endpoint && narrower.gpu_packed_batch == 2 && narrower.cpu_packed_batch == 3 &&
        route(second_id).gpu_packed_batch == 4, "a live capacity revision changed the wrong packed width");
    request.kind = Kind::GenerateGpu; request.work_units = 3;
    auto wide = owner.acquire(session, request);
    require(wide && wide->worker_identity == second_id, "the broker admitted a width beyond its reported route capacity");
    owner.cancel(session, request.task_id, request.attempt);
    request.generation_output = GenerationOutput::Contributions;
    query();
    require(!route(first_id).cpu_packed_batch && !route(first_id).gpu_packed_batch,
        "a non-packed query reported packed route widths");
}
void independent_members(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls,
                         TlsOptions const& second_tls)
{
    options.lease_ms = 5000; options.worker_ms = 10000; options.max_tasks = 8;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto batch = offer("pinned-output", 49502);
    batch.capacity = {2, 1, 1024, 2048}; batch.generation_threads = 2;
    batch.capabilities |= capability(Kind::GenerateGpu);
    auto model = profile(Kind::GenerateGpu); model.cpu_threads = model.resources.cpu_threads = 2; model.member_host_bytes = 1024; model.max_batch_members = 4;
    batch.generation_profiles = {model};
    worker.register_worker(batch);
    auto session = owner.open_owner("independent-receivers");
    auto request = task("separate-streams"); request.kind = Kind::GenerateGpu; request.work_units = 4; request.resources.cpu_threads = 2;
    request.generation_output = GenerationOutput::Contributions;
    BrokerClient::GenerationAvailability availability;
    uint32_t slots = 0;
    auto hint = [&] { return owner.generation_hint(session, request, &slots, &availability, "test-format"); };
    require(hint() == 1 && slots == 1 && !availability.independent_batch &&
        availability.independent_slots[1] == 0,
        "an ordinary worker advertised an independent output slot");
    worker.unregister_worker(batch.instance);
    batch.independent_k_mask = 1u << model.k; worker.register_worker(batch);
    require(hint() == 1 && availability.independent_batch == 4 && availability.codec_available && !availability.concurrent_codec,
        "single-buffer capacity was charged for retained batch members");
    request.independent_members = true;
    auto grant = owner.acquire(session, request);
    require(grant && grant->task.independent_members && grant->task.resources.host_bytes == 1024 &&
        worker.begin(*grant, grant->owner_identity), "independent generation was not leased at singleton cost");
    require(hint() == 1 && !availability.codec_available && availability.independent_slots[4] == 1,
        "an active lease changed the offered batch slots or attracted a codec probe");
    auto altered = *grant; altered.task.independent_members = false;
    rejects([&] { worker.finish(altered); });
    worker.finish(*grant);
    require(hint() == 1 && availability.codec_available, "codec capacity did not return after generation");

    BrokerClient second(endpoint, second_tls);
    batch.instance = "ordinary-output"; batch.endpoint.port = 49503; batch.independent_k_mask = 0;
    second.register_worker(batch);
    request.independent_members = false;
    require(hint() == 1 && slots == 2 && !availability.independent_batch && availability.independent_slots[4] == 1,
        "pool-wide batches stranded a worker that accepts singleton requests");
    request.independent_members = true;
    require(hint() == 1 && slots == 2 && availability.independent_batch == 4 && availability.independent_slots[4] == 1,
        "a ready independent request lost its capable worker");
    second.unregister_worker(batch.instance);
    batch.independent_k_mask = 1u << model.k; batch.generation_profiles.front().max_batch_members = 2;
    second.register_worker(batch); request.independent_members = false;
    require(hint() == 1 && slots == 2 && availability.independent_batch == 2 &&
        availability.independent_slots[2] == 2 && availability.independent_slots[3] == 1 && !availability.independent_slots[5],
        "the pool-wide width exceeded the smaller independent worker");

    session = owner.open_owner("gpu-delegation");
    std::string fast;
    auto execute = [&](Lease const& lease) -> BrokerClient&
    { return lease.worker_identity == certificate_identity(worker_tls.cert_file) ? worker : second; };
    for (uint64_t i = 1; i <= 2; ++i)
    {
        request.task_id = "singleton-" + std::to_string(i); request.sequence = i; request.work_units = 1;
        auto probe = owner.acquire(session, request);
        require(probe && execute(*probe).begin(*probe, probe->owner_identity), "singleton route probe did not start");
        execute(*probe).finish(*probe); owner.delivered(*probe, {i == 1 ? 8000000000ULL : 1500000000ULL, 32, 1024});
        if (i == 2) fast = probe->worker_identity;
    }
    request.sequence = 3; request.task_id = "pipeline"; request.work_units = 2; request.independent_members = true;
    auto pipeline = owner.acquire(session, request);
    require(pipeline && pipeline->worker_identity == fast,
        "the first independent batch ignored measured singleton delivery rates");
    request.sequence = 4; request.task_id = "alongside"; request.work_units = 1; request.independent_members = false;
    require(!owner.acquire(session, request), "a back-to-back request ignored the faster GPU's connecting lease");
    require(execute(*pipeline).begin(*pipeline, pipeline->owner_identity), "the faster GPU did not start its pipeline");
    require(!owner.acquire(session, request), "a lone tail was sent to a GPU predicted to finish later");
    auto queued = request; queued.sequence = 5; queued.task_id = "backlog";
    require(!owner.acquire(session, queued), "a short queue finishing sooner on the busy GPU was split");
    auto third = request; third.sequence = 6; third.task_id = "third";
    require(!owner.acquire(session, third), "the predicted time of the ready backlog was overcharged");
    auto fourth = request; fourth.sequence = 7; fourth.task_id = "fourth";
    (void)owner.acquire(session, fourth);
    auto alongside = owner.acquire(session, request);
    require(alongside && alongside->worker_identity != fast && execute(*alongside).begin(*alongside, alongside->owner_identity),
        "a running fast batch prevented useful work on the other GPU");
    owner.cancel(session, third.task_id, 1); owner.cancel(session, fourth.task_id, 1);
    execute(*pipeline).finish(*pipeline);
    auto following = owner.acquire(session, queued);
    require(following && following->worker_identity == fast && execute(*following).begin(*following, following->owner_identity),
        "the next member did not start when the faster GPU finished");
    execute(*alongside).finish(*alongside);
    auto urgent = request; urgent.sequence = 8; urgent.task_id = "short-deadline";
    auto deadline = owner.with_deadline(std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
    auto immediate = deadline.acquire(session, urgent);
    require(immediate && immediate->worker_identity != fast, "finish-time planning exceeded a short admission deadline");
    owner.cancel(session, urgent.task_id, 1); execute(*following).finish(*following);

    auto large = request; large.sequence = 9; large.task_id = "active-pair";
    large.independent_members = true; large.work_units = 2;
    auto running_pair = owner.acquire(session, large);
    require(running_pair && running_pair->worker_identity == fast &&
        execute(*running_pair).begin(*running_pair, running_pair->owner_identity), "fast pipeline did not start");
    large.sequence = 10; large.task_id = "waiting-pair";
    require(!owner.acquire(session, large), "idle GPU claimed a pair that would finish earlier on the busy GPU");
    auto waiting_single = request; waiting_single.sequence = 11; waiting_single.task_id = "waiting-single";
    require(!owner.acquire(session, waiting_single), "short queue was overestimated");
    auto last = waiting_single; last.sequence = 12; last.task_id = "last-single";
    (void)owner.acquire(session, last);
    auto useful = owner.acquire(session, waiting_single);
    require(useful && useful->worker_identity != fast && execute(*useful).begin(*useful, useful->owner_identity),
        "a deferred pair blocked useful singleton work on the idle GPU");
    owner.cancel(session, last.task_id, 1); execute(*running_pair).finish(*running_pair);
    auto waiting_pair = owner.acquire(session, large);
    require(waiting_pair && waiting_pair->worker_identity == fast &&
        execute(*waiting_pair).begin(*waiting_pair, waiting_pair->owner_identity), "deferred pair lost FIFO priority");
    execute(*waiting_pair).finish(*waiting_pair); execute(*useful).finish(*useful);

    large.sequence = 13; large.task_id = "busy-with-backlog";
    auto busy = owner.acquire(session, large);
    require(busy && busy->worker_identity == fast && execute(*busy).begin(*busy, busy->owner_identity),
        "fast GPU failed to start the backlog fixture");
    auto const now = std::chrono::steady_clock::now();
    auto timed = owner.with_deadline(now + std::chrono::minutes(1));
    large.sequence = 14; large.task_id = "independent-backlog";
    require(!timed.acquire(session, large, now + std::chrono::seconds(1)),
        "a short fill backlog sent a wide job to the slower GPU");
    auto spare = timed.acquire(session, large, now + std::chrono::seconds(30));
    require(spare && spare->worker_identity != fast && execute(*spare).begin(*spare, spare->owner_identity),
        "an idle GPU could not deliver a full independent batch during planned work");
    execute(*spare).finish(*spare); execute(*busy).finish(*busy);

    session = owner.open_owner("pipeline-duration");
    request.sequence = 1; request.task_id = "three"; request.work_units = 3; request.independent_members = true;
    auto three = owner.acquire(session, request);
    require(three && execute(*three).begin(*three, three->owner_identity), "larger pipeline sample did not start");
    execute(*three).finish(*three); owner.delivered(*three, {900000000, 32, 1024});
    request.sequence = 2; request.task_id = "slow"; request.work_units = 1; request.independent_members = false;
    auto slow = owner.acquire(session, request);
    require(slow && slow->worker_identity != three->worker_identity && execute(*slow).begin(*slow, slow->owner_identity),
        "unmeasured singleton route did not start");
    execute(*slow).finish(*slow); owner.delivered(*slow, {3000000000ULL, 32, 1024});
    request.sequence = 3; request.task_id = "pair"; request.work_units = 2; request.independent_members = true;
    auto pair = owner.acquire(session, request);
    require(pair && pair->worker_identity == three->worker_identity && execute(*pair).begin(*pair, pair->owner_identity),
        "shorter pipeline did not acquire the fast route");
    auto const started = std::chrono::steady_clock::now();
    request.sequence = 4; request.task_id = "tail"; request.work_units = 1; request.independent_members = false;
    std::this_thread::sleep_until(started + std::chrono::milliseconds(650));
    require(!owner.acquire(session, request), "an average overrun spilled before the observed pipeline duration");
    std::this_thread::sleep_until(started + std::chrono::milliseconds(950));
    auto spill = owner.acquire(session, request);
    require(spill && spill->worker_identity == slow->worker_identity, "a stalled pipeline held the idle worker past its observed duration");
    owner.cancel(session, request.task_id, 1); execute(*pair).finish(*pair);

    session = owner.open_owner("delivery-at-requested-width"); request.sequence = 0;
    auto sample_width = [&](unsigned units, uint64_t elapsed)
    {
        request.task_id = "width-" + std::to_string(++request.sequence);
        request.work_units = units; request.independent_members = true;
        auto lease = owner.acquire(session, request);
        require(lease && execute(*lease).begin(*lease, lease->owner_identity), "could not start a pipeline width sample");
        execute(*lease).finish(*lease); owner.delivered(*lease, {elapsed, 32, 1024});
        return lease->worker_identity;
    };
    auto const wide = sample_width(4, 800000000);
    auto const quick_pair = sample_width(2, 660000000);
    require(quick_pair != wide, "the second pipeline route was not sampled");
    second.worker_admission(batch.instance, WorkerAdmission::Paused);
    require(sample_width(2, 750000000) == wide, "the paused worker received a pipeline sample");
    second.worker_admission(batch.instance, WorkerAdmission::Accepting);
    require(sample_width(2, 660000000) == quick_pair,
        "an efficient four-member pipeline displaced the faster measured worker for a pair");

    session = owner.open_owner("variable-delivery"); request.sequence = 0;
    for (auto ns : {150000000u, 300000000u, 450000000u}) sample_width(4, ns);
    request.sequence++; request.task_id = "slow"; request.work_units = 1; request.independent_members = false;
    slow = owner.acquire(session, request);
    require(slow && slow->worker_identity != wide && execute(*slow).begin(*slow, slow->owner_identity), "idle route did not start");
    execute(*slow).finish(*slow); owner.delivered(*slow, {2000000000ULL, 32, 1024});
    request.sequence++; request.task_id = "variable"; request.work_units = 4; request.independent_members = true;
    auto variable = owner.acquire(session, request);
    require(variable && variable->worker_identity == wide && execute(*variable).begin(*variable, variable->owner_identity),
        "variable pipeline did not start");
    auto const acquired = std::chrono::steady_clock::now();
    request.sequence++; request.task_id = "tail"; request.work_units = 1; request.independent_members = false;
    std::this_thread::sleep_until(acquired + std::chrono::milliseconds(500));
    require(!owner.acquire(session, request), "normal delivery variation spilled a short queue to a slower route");
    std::this_thread::sleep_until(acquired + std::chrono::milliseconds(800));
    spill = owner.acquire(session, request);
    require(spill && spill->worker_identity == slow->worker_identity, "a stalled delivery exceeded its bounded variation");
    owner.cancel(session, request.task_id, 1); execute(*variable).finish(*variable);

    session = owner.open_owner("singleton-pipeline-duration"); request.sequence = 0;
    require(sample_width(4, 900000000) == wide, "larger independent pipeline did not start");
    request.sequence++; request.task_id = "slow"; request.work_units = 1; request.independent_members = false;
    slow = owner.acquire(session, request);
    require(slow && slow->worker_identity != wide && execute(*slow).begin(*slow, slow->owner_identity),
        "idle singleton route did not start");
    execute(*slow).finish(*slow); owner.delivered(*slow, {2000000000, 32, 1024});
    request.sequence++; request.task_id = "fast";
    auto singleton = owner.acquire(session, request);
    require(singleton && singleton->worker_identity == wide && execute(*singleton).begin(*singleton, singleton->owner_identity),
        "faster singleton route was not sampled");
    execute(*singleton).finish(*singleton); owner.delivered(*singleton, {150000000, 32, 1024});
    request.sequence++; request.task_id = "late";
    singleton = owner.acquire(session, request);
    require(singleton && singleton->worker_identity == wide && execute(*singleton).begin(*singleton, singleton->owner_identity),
        "measured singleton did not start");
    auto const singleton_started = std::chrono::steady_clock::now();
    request.sequence++; request.task_id = "tail";
    std::this_thread::sleep_until(singleton_started + std::chrono::milliseconds(300));
    require(!owner.acquire(session, request), "a late singleton ignored a longer independent delivery on its worker");
    std::this_thread::sleep_until(singleton_started + std::chrono::milliseconds(1000));
    spill = owner.acquire(session, request);
    require(spill && spill->worker_identity == slow->worker_identity, "a stalled singleton held work beyond the longer delivery");
    owner.cancel(session, request.task_id, 1); execute(*singleton).finish(*singleton);

    request.sequence++; request.task_id = "last-member-sample";
    singleton = owner.acquire(session, request);
    require(singleton && singleton->worker_identity == wide && execute(*singleton).begin(*singleton, singleton->owner_identity),
        "fast singleton delivery was not available");
    execute(*singleton).finish(*singleton); owner.delivered(*singleton, {950000000, 32, 1024});
    request.sequence++; request.task_id = "draining-pipeline"; request.independent_members = true; request.work_units = 4;
    auto draining = owner.acquire(session, request);
    require(draining && draining->worker_identity == wide && execute(*draining).begin(*draining, draining->owner_identity),
        "wide independent delivery did not start");
    auto const draining_started = std::chrono::steady_clock::now();
    request.sequence++; request.task_id = "whole-tail"; request.work_units = 2;
    std::this_thread::sleep_until(draining_started + std::chrono::milliseconds(1050));
    require(!owner.acquire(session, request), "a whole batch spilled while the fast pipeline could still drain its last member");
    std::this_thread::sleep_until(draining_started + std::chrono::milliseconds(1600));
    spill = owner.acquire(session, request);
    require(spill && spill->worker_identity == slow->worker_identity, "an overdue independent pipeline held the whole tail indefinitely");
    owner.cancel(session, request.task_id, 1); execute(*draining).finish(*draining);

    worker.unregister_worker("pinned-output");
    auto packed = batch; packed.instance = "resident-pair"; packed.endpoint.port = 49502;
    packed.capacity.host_bytes = 2048; worker.register_worker(packed);
    session = owner.open_owner("packed-duration");
    request.sequence = 1; request.task_id = "fast"; request.work_units = 1; request.independent_members = false;
    request.generation_output = GenerationOutput::Packed;
    second.worker_admission(batch.instance, WorkerAdmission::Paused);
    singleton = owner.acquire(session, request);
    require(singleton && worker.begin(*singleton, singleton->owner_identity), "fast packed sample did not start");
    worker.finish(*singleton); owner.delivered(*singleton, {400000000, 32, 1024});
    second.worker_admission(batch.instance, WorkerAdmission::Accepting);
    request.sequence++; request.task_id = "slow";
    slow = owner.acquire(session, request);
    require(slow && second.begin(*slow, slow->owner_identity), "slow packed sample did not start");
    second.finish(*slow); owner.delivered(*slow, {2000000000, 32, 1024});
    request.sequence++; request.task_id = "pair"; request.work_units = 2;
    auto packed_pair = owner.acquire(session, request);
    require(packed_pair && worker.begin(*packed_pair, packed_pair->owner_identity), "ordinary packed pair did not start");
    auto const packed_started = std::chrono::steady_clock::now();
    request.sequence++; request.task_id = "tail"; request.work_units = 1;
    std::this_thread::sleep_until(packed_started + std::chrono::milliseconds(950));
    require(!owner.acquire(session, request), "a nearly complete packed batch spilled its tail early");
    std::this_thread::sleep_until(packed_started + std::chrono::milliseconds(1300));
    spill = owner.acquire(session, request);
    require(spill && spill->worker_identity == slow->worker_identity, "a stalled packed batch outwaited its last member");
    owner.cancel(session, request.task_id, 1); worker.finish(*packed_pair);

    // The tail of a live fill had an RTX finishing its first joint pair
    // while a second Wi-Fi singleton and another independent triple waited.
    // Proportional pricing of a joint triple underestimated its pair's drain.
    worker.unregister_worker(packed.instance); packed.instance = "joint-tail";
    packed.capacity.host_bytes = 4096; packed.generation_profiles = {model}; worker.register_worker(packed);
    session = owner.open_owner("joint-pair-tail");
    request.generation_output = GenerationOutput::Contributions;
    auto sample = [&](bool independent, unsigned units, uint64_t elapsed)
    {
        request.independent_members = independent; request.work_units = units;
        request.task_id = "joint-tail-" + std::to_string(++request.sequence);
        auto granted = owner.acquire(session, request);
        require(granted && execute(*granted).begin(*granted, granted->owner_identity), "could not calibrate the tail");
        execute(*granted).finish(*granted); owner.delivered(*granted, {elapsed, 32, 1024}); return granted->worker_identity;
    };
    second.worker_admission(batch.instance, WorkerAdmission::Paused);
    auto const wired = sample(false, 3, 900000000);
    require(sample(true, 3, 600000000) == wired, "independent calibration chose a different route");
    second.worker_admission(batch.instance, WorkerAdmission::Accepting);
    require(sample(false, 1, 7000000000ULL) != wired, "a newly available singleton was not calibrated");
    request.sequence++; request.task_id = "first-joint-pair"; request.work_units = 2;
    auto pair_tail = owner.acquire(session, request);
    require(pair_tail && pair_tail->worker_identity == wired && worker.begin(*pair_tail, pair_tail->owner_identity),
        "joint pair missed the fast worker");
    auto const joint_started = std::chrono::steady_clock::now();
    request.sequence++; request.task_id = "waiting-singleton"; request.work_units = 1;
    auto triple_tail = request; triple_tail.sequence++; triple_tail.task_id = "next-independent-triple";
    triple_tail.work_units = 3; triple_tail.independent_members = true;
    require(!owner.acquire(session, request) && !owner.acquire(session, triple_tail), "a known slow worker claimed the initial tail");
    std::this_thread::sleep_until(joint_started + std::chrono::milliseconds(730));
    require(!owner.acquire(session, request), "a joint pair overrun dispatched the last singleton to the slow worker");
    worker.finish(*pair_tail);
    auto last_single = owner.acquire(session, request);
    require(last_single && last_single->worker_identity == wired, "the waiting singleton failed to follow the joint pair");
    owner.close_owner(session);
}
void parallel_generation_tail(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& first_tls,
                              TlsOptions const& second_tls, TlsOptions const& third_tls)
{
    options.lease_ms = 60000; options.worker_ms = 60000; options.max_tasks = 64;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls), third(endpoint, third_tls);
    auto session = owner.open_owner("parallel-tail");
    auto request = task("sample"); request.kind = Kind::GenerateGpu; request.resources.cpu_threads = 2; request.sequence = 0;
    request.generation_output = GenerationOutput::Contributions;
    auto produce = [&](BrokerClient& worker, char const* instance, uint16_t port, bool independent, uint64_t elapsed)
    {
        auto advertised = offer(instance, port);
        advertised.capabilities |= capability(Kind::GenerateGpu); advertised.generation_threads = 2;
        auto model = profile(Kind::GenerateGpu); model.resources.cpu_threads = model.cpu_threads = 2;
        model.max_batch_members = independent ? 2 : 1; advertised.generation_profiles = {model};
        advertised.capacity.gpu_bytes = model.resources.gpu_bytes;
        if (independent) advertised.independent_k_mask = 1u << model.k;
        worker.register_worker(advertised);
        request.task_id = instance; ++request.sequence;
        auto lease = owner.acquire(session, request);
        require(lease && worker.begin(*lease, lease->owner_identity), "parallel tail calibration did not begin");
        worker.finish(*lease); owner.delivered(*lease, {elapsed, 32, 1024});
        worker.worker_admission(instance, WorkerAdmission::Paused);
    };
    produce(first, "wide-fast", 49502, true, 9000000000ULL);
    produce(second, "narrow-fast", 49503, false, 10000000000ULL);
    produce(third, "late", 49504, false, 38000000000ULL);
    first.worker_admission("wide-fast", WorkerAdmission::Accepting);
    second.worker_admission("narrow-fast", WorkerAdmission::Accepting);
    third.worker_admission("late", WorkerAdmission::Accepting);
    auto submit = [&](std::string id)
    { request.task_id = std::move(id); ++request.sequence; return owner.acquire(session, request); };
    for (unsigned i = 0; i < 32; ++i)
    {
        auto preferred = submit("preferred-" + std::to_string(i));
        require(preferred && first.begin(*preferred, preferred->owner_identity),
            "an aged GPU displaced the measured faster worker at the tail");
        first.finish(*preferred); owner.delivered(*preferred, {9000000000ULL, 32, 1024});
    }
    auto active_first = submit("active-first"), active_second = submit("active-second");
    require(active_first && first.begin(*active_first, active_first->owner_identity) &&
        active_second && second.begin(*active_second, active_second->owner_identity), "fast parallel tail routes did not start");
    request.independent_members = true; request.work_units = 2;
    require(!submit("wide"), "wide work escaped its only eligible busy worker");
    request.independent_members = false; request.work_units = 1;
    require(!submit("first-single"), "a late worker took a member the fast routes could finish sooner");
    auto single = request;
    require(!submit("second-single") && !submit("third-single"), "the forecast ignored parallel delivery of a mixed-width tail");
    (void)submit("fourth-single");
    auto extra = owner.acquire(session, single);
    require(extra && third.begin(*extra, extra->owner_identity), "an idle third worker was held after it could shorten delivery");
    third.finish(*extra); first.finish(*active_first); second.finish(*active_second);
}
void other_owner_generation_release(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                                    TlsOptions const& slow_tls)
{
    options.lease_ms = 120000; options.worker_ms = 30000; options.max_tasks = 32;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), slow(endpoint, slow_tls);
    auto batch = owner.open_owner("batch-destination"), single = owner.open_owner("single-destination");
    auto enroll = [&](BrokerClient& worker, char const* instance, uint16_t port, unsigned members)
    {
        auto advertised = offer(instance, port); auto model = profile(Kind::GenerateGpu);
        model.k = 28; model.max_batch_members = members; advertised.generation_profiles = {model};
        advertised.capabilities |= capability(Kind::GenerateGpu); advertised.capacity.gpu_bytes = model.resources.gpu_bytes;
        worker.register_worker(advertised);
    };
    enroll(fast, "wide", 49502, 4); enroll(slow, "narrow", 49503, 1);
    auto generation = [](uint64_t sequence, unsigned members)
    {
        auto request = task("generation-" + std::to_string(sequence), sequence); request.kind = Kind::GenerateGpu;
        request.k = 28; request.work_units = members; request.generation_output = GenerationOutput::Fresh;
        return request;
    };
    auto start = [&](BrokerClient& worker, OwnerSession const& session, Task const& request)
    {
        auto lease = owner.acquire(session, request);
        require(lease && worker.begin(*lease, lease->owner_identity), "generation did not start on its expected worker");
        return *lease;
    };
    auto complete = [&](BrokerClient& worker, Lease const& lease, uint64_t elapsed)
    { worker.finish(lease); owner.delivered(lease, {elapsed, 32, 1024}); };

    // The receiver first measures the idle route. Even with the batch
    // owner's timings, it still needs its own delivery on the wide worker.
    for (uint64_t sequence = 1; sequence <= 2; ++sequence)
    {
        auto active = start(fast, batch, generation(sequence, 4));
        auto first = start(slow, single, generation(sequence, 1));
        complete(slow, first, 96000000000ULL); complete(fast, active, 19000000000ULL);
    }
    auto measured = start(fast, single, generation(3, 1)); complete(fast, measured, 6000000000ULL);

    auto active = start(fast, batch, generation(3, 4)); auto waiting = generation(4, 1);
    require(!owner.acquire(single, waiting), "an idle worker took a measured singleton that would finish sooner after another owner's lease");
    complete(fast, active, 19000000000ULL);
    auto released = start(fast, single, waiting); complete(fast, released, 6000000000ULL);

    active = start(fast, batch, generation(4, 4)); auto urgent = generation(5, 1);
    auto bounded = owner.with_deadline(std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
    auto immediate = bounded.acquire(single, urgent);
    require(immediate && slow.begin(*immediate, immediate->owner_identity), "another owner's predicted release exceeded the start deadline");
    complete(slow, *immediate, 96000000000ULL);
    waiting = generation(6, 1);
    require(!owner.acquire(single, waiting), "a measured lone owner did not wait for the busy route");
    auto competing = generation(5, 4);
    require(!owner.acquire(batch, competing), "a queued competing batch overcommitted its worker");
    auto shared = start(slow, single, waiting);
    owner.cancel(batch, competing.task_id, competing.attempt); slow.finish(shared); fast.finish(active);
}
void generation_pending_delivery(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& slow_tls,
                                 TlsOptions const& fast_tls, TlsOptions const& spare_tls)
{
    options.lease_ms = 10000; options.worker_ms = 10000; options.max_tasks = 32;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), slow(endpoint, slow_tls), fast(endpoint, fast_tls), spare(endpoint, spare_tls);
    auto session = owner.open_owner("pending-generation-delivery");
    auto request = task("probe"); request.kind = Kind::GenerateGpu; request.sequence = 0;
    auto enroll = [&](BrokerClient& worker, char const* instance, uint16_t port)
    {
        auto advertised = offer(instance, port);
        advertised.capabilities |= capability(Kind::GenerateGpu);
        advertised.generation_profiles = {profile(Kind::GenerateGpu)};
        advertised.generation_profiles.front().max_batch_members = 2;
        // Leave a spare slot on the cold worker while it delivers its first
        // job. Repeated work on the measured worker must not trigger another
        // blind sample just because the assignment sequence advances.
        if (&worker == &slow) advertised.capacity.slots = 2;
        advertised.capacity.gpu_bytes = advertised.capacity.slots * advertised.generation_profiles.front().resources.gpu_bytes;
        worker.register_worker(advertised);
    };
    auto submit = [&](std::string id)
    { request.task_id = std::move(id); ++request.sequence; return owner.acquire(session, request); };
    auto start = [&](BrokerClient& worker, std::string id)
    {
        auto lease = submit(std::move(id));
        require(lease && worker.begin(*lease, lease->owner_identity), "pending-delivery fixture did not start on the expected GPU");
        return *lease;
    };
    auto measure = [&](BrokerClient& worker, std::string id, uint64_t elapsed)
    {
        auto lease = start(worker, std::move(id));
        worker.finish(lease); owner.delivered(lease, {elapsed, 32, 1024});
    };

    enroll(slow, "pending-slow", 49502);
    auto const pending = start(slow, "unmeasured-slow");
    auto const started = std::chrono::steady_clock::now();
    enroll(fast, "pending-fast", 49503); measure(fast, "fast-sample", 500000000);
    enroll(spare, "pending-spare", 49504); measure(spare, "spare-sample", 2000000000);
    // Let the cold lease age past the normal unmeasured route retry threshold.
    for (unsigned i = 0; i < 7; ++i) measure(fast, "fast-repeat-" + std::to_string(i), 500000000);
    std::this_thread::sleep_until(started + std::chrono::milliseconds(2300));

    auto const active = start(fast, "fast-running");
    require(!submit("queued"), "idle measured spare displaced a sooner fast delivery");
    slow.finish(pending);
    require(!owner.acquire(session, request), "worker Finish reopened a blind probe before owner delivery");
    spare.worker_admission("pending-spare", WorkerAdmission::Paused);
    require(!owner.acquire(session, request), "finished work was costed as unmeasured while the only faster GPU was busy");
    auto wide = request; wide.task_id = "queued-packed-pair"; ++wide.sequence; wide.work_units = 2;
    require(!owner.acquire(session, wide), "a packed pair blindly probed a GPU still delivering its slow singleton");
    owner.cancel(session, wide.task_id, wide.attempt);
    fast.finish(active);
    auto queued = owner.acquire(session, request);
    require(queued && fast.begin(*queued, queued->owner_identity), "queued work did not take the faster released GPU");

    fast.worker_admission("pending-fast", WorkerAdmission::Paused);
    request.sequence = wide.sequence;
    auto const idle = start(slow, "only-available");
    owner.cancel(session, idle.task.task_id, idle.task.attempt);
    slow.finish(idle);
    owner.delivered(pending, {100000000, 32, 1024});
    fast.worker_admission("pending-fast", WorkerAdmission::Accepting);
    spare.worker_admission("pending-spare", WorkerAdmission::Accepting);
    fast.finish(*queued);
    auto const preferred = start(slow, "authoritative");
    slow.finish(preferred);
}
void declined_generation_transfer(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                                  TlsOptions const& second_tls, TlsOptions const& slow_tls)
{
    using Clock = std::chrono::steady_clock;
    options.lease_ms = options.worker_ms = 30000; options.max_tasks = 64;
    RunningBroker running(options); auto const endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), second(endpoint, second_tls), slow(endpoint, slow_tls);
    auto const session = owner.open_owner("slow-transfer");
    auto const fast_id = certificate_identity(fast_tls.cert_file), second_id = certificate_identity(second_tls.cert_file),
        slow_id = certificate_identity(slow_tls.cert_file);
    std::string const fast_path(64, 'a'), second_path(64, 'b'), slow_path(64, 'c'), new_path(64, 'd');
    uint64_t sequence = 0;
    auto next = [&](unsigned width)
    {
        ++sequence;
        auto work = task("slow-transfer-" + std::to_string(sequence), sequence);
        work.kind = Kind::GenerateGpu; work.generation_output = GenerationOutput::Contributions;
        work.resources.cpu_threads = 0; work.work_units = width; work.independent_members = width > 1;
        return work;
    };
    auto model = profile(Kind::GenerateGpu); model.cpu_threads = model.resources.cpu_threads = 2; model.max_batch_members = 4;
    auto make_offer = [&](std::string instance, uint16_t port)
    {
        auto advertised = offer(std::move(instance), port); advertised.generation_threads = model.cpu_threads;
        advertised.capabilities |= capability(model.kind); advertised.generation_profiles = {model};
        advertised.capacity.gpu_bytes = model.resources.gpu_bytes; advertised.independent_k_mask = 1u << model.k;
        return advertised;
    };
    auto a = make_offer("fast-transfer", 49472), b = make_offer("second-transfer", 49473), c = make_offer("cold-transfer", 49474);
    auto resize_slow = [&](uint32_t threads)
    {
        c.capacity.cpu_threads = c.generation_threads = threads;
        c.generation_profiles.front().cpu_threads = c.generation_profiles.front().resources.cpu_threads = threads;
        ++c.capacity_revision; slow.register_worker(c);
    };
    auto bind_paths = [&](OwnerSession const& scope, std::string const& path)
    {
        BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {second_id, second_path}, {slow_id, path}};
        std::sort(paths.begin(), paths.end());
        require(owner.generation_paths(scope, paths), "could not bind the feedback receipt paths");
    };
    auto learn = [&](OwnerSession const& scope, BrokerClient& worker, std::string const& path, uint64_t per_member_ns)
    {
        for (unsigned width : {1u, 2u, 3u})
        {
            auto lease = owner.acquire(scope, next(width));
            require(lease && worker.begin(*lease, lease->owner_identity), "feedback fixture did not start the measured worker");
            worker.finish(*lease); owner.delivered(*lease, {width * per_member_ns, 32, 1024}, path);
        }
    };
    fast.register_worker(a); learn(session, fast, fast_path, 3000000000ULL);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    second.register_worker(b); learn(session, second, second_path, 4000000000ULL);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    slow.register_worker(c); bind_paths(session, slow_path);
    auto sample = next(1);
    auto trial = owner.acquire(session, sample);
    require(trial && slow.begin(*trial, trial->owner_identity), "feedback fixture did not explore the slow worker");
    auto performance = [&] { return owner.status({StatusSection::Workers, 0, 1, true}).performance.value(); };
    auto const delivered = performance();
    permanent_rejects([&] { (void)fast.decline_slow_transfer(*trial, 90000000000ULL, options.lease_ms, slow_path); });
    require(owner.decline_slow_transfer(*trial, 90000000000ULL, options.lease_ms, slow_path), "broker did not accept the owner transfer decline");
    bool withdrawn = false;
    try { slow.renew(*trial); } catch (LeaseWithdrawn const&) { withdrawn = true; }
    require(withdrawn, "the authenticated worker missed the exact withdrawn lease");
    ++sample.attempt;
    auto const now_reoffered = Clock::now();
    GenerationPreference preferred{fast_id, a.instance, a.endpoint, now_reoffered + std::chrono::seconds(5)};
    auto replacement = owner.acquire(session, sample, now_reoffered, &preferred);
    require(replacement && replacement->worker_identity == fast_id && replacement->task.task_id == sample.task_id &&
        replacement->task.sequence == sample.sequence && replacement->task.attempt == sample.attempt &&
        fast.begin(*replacement, replacement->owner_identity), "a declined transfer blocked its preferred retry until Finish");
    auto reservation = [&](std::string const& identity)
    {
        auto const page = owner.status();
        auto const worker = std::ranges::find(page.worker_records, identity, &BrokerWorkerStatus::identity);
        require(worker != page.worker_records.end(), "the broker lost a worker while reoffering the member");
        return worker->reserved;
    };
    require(reservation(slow_id) == trial->task.resources && reservation(fast_id) == replacement->task.resources,
        "the replacement prematurely released the withdrawn lease's resources");
    withdrawn = false;
    try { slow.renew(*trial); } catch (LeaseWithdrawn const&) { withdrawn = true; }
    require(withdrawn, "the later attempt lost the exact withdrawal notice");
    slow.finish(*trial);
    require(reservation(slow_id) == Resources{0, 0, 0, 0} && reservation(fast_id) == replacement->task.resources,
        "finishing the old attempt released the replacement's reservation");
    require(performance().members == delivered.members && performance().output_bytes == delivered.output_bytes,
        "a partial transfer was recorded as a validated receipt");
    fast.finish(*replacement); owner.delivered(*replacement, {3000000000ULL, 32, 1024}, fast_path);

    resize_slow(3);
    auto pair = owner.acquire(session, next(2));
    require(pair && pair->worker_identity == fast_id && fast.begin(*pair, pair->owner_identity),
        "a changed CPU offer lost the slow transfer on the same GPU path");
    auto const finite = Clock::now();
    auto alternate = owner.acquire(session, next(2), finite);
    require(alternate && second.begin(*alternate, alternate->owner_identity), "the other eligible GPU lost a finite independent batch");
    auto waiting = next(2), tail = next(2);
    require(!owner.acquire(session, waiting) && !owner.acquire(session, tail, finite),
        "the slow worker broke a wide batch that two measured lanes could finish earlier");
    fast.finish(*pair);
    pair = owner.acquire(session, waiting);
    require(pair && fast.begin(*pair, pair->owner_identity), "the ordinary wide grant lost the measured route when it released");
    second.finish(*alternate);
    alternate = owner.acquire(session, tail, finite);
    require(alternate && second.begin(*alternate, alternate->owner_identity), "the finite wide grant lost the other measured route when it released");

    // Queue both requests before reopening the idle lane. The later output
    // has no delivery history on the two measured contribution routes.
    slow.worker_admission(c.instance, WorkerAdmission::Paused);
    auto const range = next(3);
    auto later = next(1); later.generation_output = GenerationOutput::Fresh;
    auto const now = Clock::now(), overlap = now + std::chrono::seconds(2);
    auto bounded = owner.with_deadline(now + std::chrono::seconds(15));
    require(!bounded.acquire(session, range, overlap) && !bounded.acquire(session, later, overlap),
        "the blocked contribution range and fresh request did not leave both measured grants busy");
    slow.worker_admission(c.instance, WorkerAdmission::Accepting);
    require(!bounded.acquire(session, range, overlap), "a later unpriced output sent a measured contribution range to the slow link");
    auto spare = bounded.acquire(session, later, overlap);
    require(spare && spare->worker_identity == slow_id && slow.begin(*spare, spare->owner_identity),
        "the unpriced fresh request missed the eligible idle worker");
    fast.finish(*pair);
    auto released = bounded.acquire(session, range, overlap);
    require(released && released->worker_identity == fast_id && released->task.work_units == range.work_units &&
        released->task.independent_members && fast.begin(*released, released->owner_identity),
        "the measured worker did not receive the intact contribution range on release");
    fast.finish(*released); second.finish(*alternate); slow.finish(*spare);

    // Neither worker has delivered a four-member independent stream. A
    // singleton on the fast route uses the same wire format and grant.
    second.worker_admission(b.instance, WorkerAdmission::Paused);
    slow.worker_admission(c.instance, WorkerAdmission::Paused);
    auto first_wide = owner.acquire(session, next(4));
    require(first_wide && fast.begin(*first_wide, first_wide->owner_identity), "the first independent batch did not start");
    slow.worker_admission(c.instance, WorkerAdmission::Accepting);
    auto next_wide = next(4);
    require(!owner.acquire(session, next_wide, Clock::now()),
        "a first independent batch ignored the measured singleton route in favor of a slow transfer");
    auto joint = next(4); joint.independent_members = false;
    auto different = owner.acquire(session, joint, Clock::now());
    require(different && different->worker_identity == slow_id && slow.begin(*different, different->owner_identity),
        "a joint batch incorrectly used an independent stream's serial estimate");
    fast.finish(*first_wide);
    auto intact = owner.acquire(session, next_wide, Clock::now());
    require(intact && intact->worker_identity == fast_id && intact->task.work_units == 4 &&
        fast.begin(*intact, intact->owner_identity), "the first independent width lost its measured worker on release");
    fast.finish(*intact); slow.finish(*different);
    second.worker_admission(b.instance, WorkerAdmission::Accepting);

    auto explore = [&](OwnerSession const& scope)
    {
        auto work = next(2); auto grant = owner.acquire(scope, work);
        require(grant && grant->worker_identity == slow_id, "another path or owner inherited the slow transfer feedback");
        owner.cancel(scope, work.task_id, work.attempt);
    };
    bind_paths(session, new_path); explore(session); bind_paths(session, slow_path);
    second.worker_admission(b.instance, WorkerAdmission::Paused);
    slow.worker_admission(c.instance, WorkerAdmission::Paused);
    auto const other = owner.open_owner("unrelated-transfer"); bind_paths(other, slow_path);
    learn(other, fast, fast_path, 3000000000ULL);
    slow.worker_admission(c.instance, WorkerAdmission::Accepting); explore(other); owner.close_owner(other);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    auto sole = owner.acquire(session, next(2), finite);
    require(sole && slow.begin(*sole, sole->owner_identity), "the only eligible worker was held by transfer feedback");
    slow.finish(*sole); owner.delivered(*sole, {2000000000, 32, 1024}, slow_path);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    sole = owner.acquire(session, next(2));
    require(sole && slow.begin(*sole, sole->owner_identity), "a validated faster delivery did not retire the transfer hint");
    slow.finish(*sole);

    slow.worker_admission(c.instance, WorkerAdmission::Paused);
    auto busy = owner.acquire(session, next(1));
    require(busy && fast.begin(*busy, busy->owner_identity), "the measured GPU did not start its next singleton");
    resize_slow(2);
    auto recovered = owner.acquire(session, next(1));
    require(recovered && recovered->worker_identity == slow_id && slow.begin(*recovered, recovered->owner_identity),
        "returning to the original CPU offer revived cleared transfer feedback");
    slow.finish(*recovered); fast.finish(*busy);
}
void packed_transfer_prices(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                            TlsOptions const& spare_tls)
{
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    options.lease_ms = options.worker_ms = 60000;
    RunningBroker running(options); auto const endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), spare(endpoint, spare_tls);
    auto a = offer("priced-transfer-fast", 49450);
    auto gpu = profile(Kind::GenerateGpu);
    a.capacity.slots = 1; a.capacity.gpu_bytes = gpu.resources.gpu_bytes;
    a.capabilities |= capability(gpu.kind); a.generation_profiles = {gpu};
    auto b = a; b.instance = "priced-transfer-spare"; ++b.endpoint.port;
    auto const fast_id = certificate_identity(fast_tls.cert_file), spare_id = certificate_identity(spare_tls.cert_file);
    std::string const fast_path(64, 'a'), spare_path(64, 'b');
    auto const session = owner.open_owner("priced-transfer");
    BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {spare_id, spare_path}};
    std::sort(paths.begin(), paths.end());
    require(owner.generation_paths(session, paths), "could not bind the packed transfer paths");
    uint64_t sequence = 0;
    auto next = [&]
    {
        ++sequence;
        auto work = task("priced-transfer-" + std::to_string(sequence), sequence);
        work.kind = Kind::GenerateGpu; work.resources.cpu_threads = 0;
        return work;
    };
    auto start = [&](BrokerClient& worker)
    {
        auto lease = owner.acquire(session, next());
        require(lease && worker.begin(*lease, lease->owner_identity), "the transfer fixture did not start on its expected worker");
        return *lease;
    };

    fast.register_worker(a);
    auto const measured = start(fast);
    fast.finish(measured); owner.delivered(measured, {16'000'000'000, 32, 1024}, fast_path);
    auto const busy = start(fast);
    spare.register_worker(b);
    auto const trial = start(spare);
    require(owner.decline_slow_transfer(trial, 18'000'000'000, options.lease_ms, spare_path, {24'000'000'000, 16'000'000'000}),
        "the broker rejected a whole transfer estimate");
    spare.finish(trial);

    auto const now = Clock::now();
    auto control = owner.with_deadline(now + 1200s);
    auto const short_window = next();
    require(!control.acquire(session, short_window, now + 28s), "a new member was priced as only the remaining wire time");
    owner.cancel(session, short_window.task_id, short_window.attempt);
    auto const long_window = control.acquire(session, next(), now + 1000s);
    require(long_window && long_window->worker_identity == spare_id, "a genuinely long window lost the second worker");
    owner.cancel(session, long_window->task.task_id, long_window->task.attempt);

    b.generation_threads = 2;
    b.generation_profiles.front().cpu_threads = b.generation_profiles.front().resources.cpu_threads = 2;
    ++b.capacity_revision; spare.register_worker(b);
    fast.finish(busy);
    auto const faster = control.acquire(session, next(), now + 28s);
    require(faster && fast.begin(*faster, faster->owner_identity), "a revised CPU grant lost the route's wire price");
    auto const changed = control.acquire(session, next(), now + 28s);
    require(changed && changed->task.resources.cpu_threads == 2 && spare.begin(*changed, changed->owner_identity),
        "a revised CPU grant inherited the previous grant's startup time");
    spare.finish(*changed); fast.finish(*faster);
}
void first_finite_fresh_route(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls, TlsOptions const& spare_tls)
{
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    options.lease_ms = options.worker_ms = 3000; options.max_tasks = 64;
    RunningBroker running(options); auto const endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), spare(endpoint, spare_tls);
    auto a = offer("validated", 49476), b = offer("unseen", 49477);
    auto gpu = profile(Kind::GenerateGpu); gpu.max_batch_members = 3; gpu.member_host_bytes = 96;
    auto cpu = profile(Kind::GenerateCpu, 1536); cpu.max_batch_members = 3; cpu.member_host_bytes = 64;
    gpu.cpu_threads = gpu.resources.cpu_threads = cpu.cpu_threads = cpu.resources.cpu_threads = 8;
    for (auto* worker : {&a, &b})
    {
        worker->capabilities = capability(Kind::GenerateGpu) | capability(Kind::Pack);
        worker->capacity.cpu_threads = worker->generation_threads = 8;
        worker->capacity.gpu_bytes = gpu.resources.gpu_bytes; worker->generation_profiles = {gpu};
    }
    a.capabilities |= capability(Kind::GenerateCpu); a.generation_profiles.push_back(cpu);
    auto const fast_id = certificate_identity(fast_tls.cert_file), spare_id = certificate_identity(spare_tls.cert_file);
    fast.register_worker(a); spare.register_worker(b);
    auto session = owner.open_owner("fresh-trial");
    std::string const fast_path(64, 'a'), spare_path(64, 'b'), moved_path(64, 'c');
    auto bind = [&](BrokerClient& issuer, OwnerSession const& source, std::string const& path)
    {
        BrokerClient::GenerationPaths paths{{fast_id, path}, {spare_id, spare_path}};
        std::sort(paths.begin(), paths.end()); issuer.generation_paths(source, paths);
    };
    bind(owner, session, fast_path);
    uint64_t sequence = 0;
    auto request = [&](GenerationOutput output, unsigned width, Kind kind = Kind::GenerateGpu)
    {
        ++sequence; auto job = task("fresh-route-" + std::to_string(sequence), sequence);
        job.kind = kind; job.work_units = width; job.generation_output = output; job.resources.cpu_threads = 0; return job;
    };
    auto rotate = [&]
    {
        spare.worker_admission(b.instance, WorkerAdmission::Paused);
        ++sequence; auto marker = owner.acquire(session, pack_task("fresh-marker-" + std::to_string(sequence), sequence));
        require(marker && marker->worker_identity == fast_id, "could not set the ordinary fresh trial order");
        owner.cancel(session, marker->task.task_id, marker->task.attempt);
        spare.worker_admission(b.instance, WorkerAdmission::Accepting);
    };
    auto learn = [&](BrokerClient& worker, GenerationOutput output, unsigned width, std::string const& path, uint64_t elapsed,
                     Kind kind = Kind::GenerateGpu)
    {
        auto& other = &worker == &fast ? spare : fast;
        auto const& other_instance = &worker == &fast ? b.instance : a.instance;
        other.worker_admission(other_instance, WorkerAdmission::Paused);
        auto lease = owner.acquire(session, request(output, width, kind));
        require(lease && worker.begin(*lease, lease->owner_identity), "could not validate a fresh trial route observation");
        worker.finish(*lease); owner.delivered(*lease, {elapsed, 32 * width, 1024 * width}, path);
        other.worker_admission(other_instance, WorkerAdmission::Accepting);
    };
    auto selected = [&](BrokerClient& issuer, std::string const& path, std::string const& expected, char const* reason,
                        Kind kind = Kind::GenerateGpu, Kind concrete = Kind::GenerateGpu, unsigned width = 3)
    {
        auto const job = request(GenerationOutput::Fresh, width, kind);
        auto const source = issuer.open_owner(job.task_id); bind(issuer, source, path);
        auto lease = issuer.acquire(source, job, Clock::now());
        require(lease && lease->worker_identity == expected && lease->task.kind == concrete, reason);
        auto const& profiles = (expected == fast_id ? a : b).generation_profiles;
        auto const profile = std::ranges::find(profiles, concrete, &GenerationProfile::kind);
        require(profile != profiles.end(), "selected worker did not advertise the granted backend");
        auto demand = profile->resources; demand.host_bytes += (width - 1) * profile->member_host_bytes;
        require(lease->task.resources == demand && lease->task.generation_output == GenerationOutput::Fresh,
            "preferring a route changed the signed whole group grant");
        issuer.close_owner(source);
    };
    rotate(); selected(owner, fast_path, spare_id, "the all-cold Fresh trial lost its ordinary route");
    learn(fast, GenerationOutput::Packed, 1, fast_path, 100000000);
    rotate(); selected(owner, fast_path, fast_id, "an untested worker displaced the available validated route for the first Fresh group");
    learn(fast, GenerationOutput::Packed, 1, fast_path, 80000000, Kind::GenerateCpu);
    rotate(); selected(owner, fast_path, fast_id, "the comparable CPU singleton was not considered", Kind::GenerateAny, Kind::GenerateCpu);

    auto const unrelated = [&]
    { auto job = request(GenerationOutput::Packed, 1); job.k = 28; return job; }();
    require(!owner.acquire(session, unrelated), "the incompatible job did not remain queued");
    rotate(); selected(owner, fast_path, spare_id, "the Fresh tie-break displaced existing queued work");
    owner.cancel(session, unrelated.task_id, unrelated.attempt);
    spare.worker_admission(b.instance, WorkerAdmission::Paused);
    auto held = owner.acquire(session, request(GenerationOutput::Packed, 1));
    require(held && fast.begin(*held, held->owner_identity), "the comparison worker was not occupied");
    spare.worker_admission(b.instance, WorkerAdmission::Accepting);
    selected(owner, fast_path, spare_id, "an immediately eligible Fresh grant waited on a busy singleton route");
    fast.finish(*held); owner.delivered(*held, {100000000, 32, 1024}, fast_path);

    rotate(); selected(owner, moved_path, spare_id, "an old data path pinned the first Fresh group");
    rotate(); selected(spare, fast_path, spare_id, "another TLS owner inherited the Fresh tie-break");
    a.generation_profiles.front().max_batch_members = 2; ++a.capacity_revision; fast.register_worker(a);
    rotate(); selected(owner, fast_path, spare_id, "a singleton preferred a worker unable to grant the whole group");
    a.generation_profiles.front() = gpu; ++a.generation_profiles.front().resources.host_bytes;
    ++a.capacity_revision; fast.register_worker(a);
    rotate(); selected(owner, fast_path, spare_id, "changed singleton resources inherited an old receipt");
    a.generation_profiles.front() = gpu; ++a.capacity_revision; fast.register_worker(a);

    auto resize = [&](uint32_t threads)
    {
        a.capacity.cpu_threads = a.generation_threads = threads;
        for (auto& profile : a.generation_profiles) profile.cpu_threads = profile.resources.cpu_threads = threads;
        ++a.capacity_revision; fast.register_worker(a);
    };
    learn(fast, GenerationOutput::Fresh, 3, fast_path, 400000000);
    resize(7);
    rotate(); selected(owner, fast_path, fast_id, "an unpriced worker displaced a validated Fresh route after its CPU grant changed");
    resize(5);
    rotate(); selected(owner, fast_path, fast_id, "the Fresh preference assumed a single-CPU adjustment");
    rotate(); selected(owner, moved_path, spare_id, "a changed path inherited the CPU-adjusted Fresh preference");
    rotate(); selected(owner, fast_path, spare_id, "another width inherited the CPU-adjusted Fresh preference",
        Kind::GenerateGpu, Kind::GenerateGpu, 2);
    ++a.generation_profiles.front().resources.host_bytes; ++a.capacity_revision; fast.register_worker(a);
    rotate(); selected(owner, fast_path, spare_id, "a changed memory grant inherited the CPU-adjusted Fresh preference");
    --a.generation_profiles.front().resources.host_bytes; ++a.capacity_revision; fast.register_worker(a);
    spare.worker_admission(b.instance, WorkerAdmission::Paused);
    held = owner.acquire(session, request(GenerationOutput::Fresh, 3));
    require(held && fast.begin(*held, held->owner_identity), "the reprofiled worker was not occupied");
    spare.worker_admission(b.instance, WorkerAdmission::Accepting);
    selected(owner, fast_path, spare_id, "the CPU-adjusted Fresh preference held work for an occupied worker");
    fast.finish(*held); owner.delivered(*held, {400000000, 96, 3072}, fast_path);
    resize(7);

    auto const expiry = Clock::now() + std::chrono::milliseconds(options.lease_ms) + 100ms;
    do
    {
        require(fast.heartbeat(a.instance, a.capacity_revision) && spare.heartbeat(b.instance, b.capacity_revision),
            "a worker expired while its singleton evidence aged");
        std::this_thread::sleep_for(100ms);
    }
    while (Clock::now() < expiry);
    rotate(); selected(owner, fast_path, spare_id, "expired Fresh timings retained the CPU-adjusted preference");
    resize(8);
    rotate(); selected(owner, fast_path, spare_id, "expired singleton timings pinned a Fresh grant");
    learn(fast, GenerationOutput::Packed, 1, fast_path, 100000000);
    ++a.endpoint.port; ++a.capacity_revision; fast.register_worker(a);
    rotate(); selected(owner, fast_path, spare_id, "a replaced worker endpoint reused the prior singleton timing");
    learn(fast, GenerationOutput::Packed, 1, fast_path, 100000000);
    learn(spare, GenerationOutput::Packed, 1, spare_path, 600000000);
    rotate(); selected(owner, fast_path, fast_id, "the slower comparable singleton displaced the faster validated route");
    learn(spare, GenerationOutput::Fresh, 3, spare_path, 900000000);
    rotate(); selected(owner, fast_path, spare_id, "a singleton tie-break displaced a recent whole Fresh receipt");

    learn(fast, GenerationOutput::Fresh, 3, fast_path, 400000000);
    resize(6);
    rotate(); selected(owner, fast_path, spare_id, "a CPU-adjusted preference displaced an exact recent Fresh receipt");
    resize(8);
    auto const before = owner.status({StatusSection::Workers, 0, max_status_page_size, true}).performance;
    auto const deadline = Clock::now() + 2s;
    auto staging = owner.with_deadline(deadline);
    GenerationPreference const target{spare_id, b.instance, b.endpoint, deadline, true};
    spare.worker_admission(b.instance, WorkerAdmission::Paused);
    auto staged = request(GenerationOutput::Fresh, 3);
    require(!staging.acquire(session, staged, Clock::now(), &target), "an unavailable staging target borrowed the primary worker");
    owner.cancel(session, staged.task_id, staged.attempt);
    spare.worker_admission(b.instance, WorkerAdmission::Accepting);
    staged = request(GenerationOutput::Fresh, 3);
    auto lease = staging.acquire(session, staged, Clock::now(), &target);
    require(lease && lease->worker_identity == spare_id && spare.begin(*lease, lease->owner_identity),
        "the spare could not start a strictly targeted complete Fresh stream");
    spare.finish(*lease); owner.delivered(*lease, {10000000, 96, 3072}, spare_path);
    rejects([&] { owner.delivered(*lease, {10000000, 96, 3072}, spare_path); });
    auto const after = owner.status({StatusSection::Workers, 0, max_status_page_size, true}).performance;
    require(before && after && after->members == before->members + 3,
        "a whole validated stage did not count exactly once");
    rotate(); selected(owner, fast_path, fast_id, "the quicker RAM buffer was used as ordinary Fresh publication service");
}

void finite_generation(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls, TlsOptions const& entrant_tls)
{
    options.lease_ms = 5000; options.worker_ms = 10000;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), entrant(endpoint, entrant_tls);
    auto offer_a = offer("established", 49452);
    auto gpu = profile(Kind::GenerateGpu); gpu.max_batch_members = 3;
    offer_a.generation_profiles = {gpu}; offer_a.capacity.gpu_bytes = gpu.resources.gpu_bytes;
    offer_a.capabilities |= capability(Kind::GenerateGpu);
    auto offer_b = offer_a; offer_b.instance = "arriving"; ++offer_b.endpoint.port;
    fast.register_worker(offer_a);
    auto session = owner.open_owner("finite-job");
    std::string const path_a(64, 'a'), path_b(64, 'b');
    auto job = task("finite"); job.kind = Kind::GenerateGpu; job.sequence = 0;
    auto next = [&](GenerationOutput output, unsigned width)
    {
        job.generation_output = output; job.work_units = width;
        job.task_id = "finite-" + std::to_string(++job.sequence);
    };
    auto accepted = [&](GenerationOutput output, unsigned width, uint64_t elapsed)
    {
        next(output, width); auto lease = owner.acquire(session, job);
        require(lease && fast.begin(*lease, lease->owner_identity), "finite incumbent calibration did not begin");
        fast.finish(*lease); owner.delivered(*lease, {elapsed, 32 * width, 1024 * width}, path_a);
    };
    accepted(GenerationOutput::Fresh, 3, 900000000);
    accepted(GenerationOutput::Packed, 1, 300000000);
    // A farm can fill the fast worker with wide batches before the final
    // singletons compete for its slot. Its singleton delivery is still fresh.
    for (unsigned i = 0; i < 8; ++i) accepted(GenerationOutput::Packed, 3, 700000000);
    owner.close_owner(session); session = owner.open_owner("finite-job");
    entrant.register_worker(offer_b);
    auto const finite = std::chrono::steady_clock::now();
    next(GenerationOutput::Fresh, 3); auto whole = owner.acquire(session, job, finite);
    require(whole && fast.begin(*whole, whole->owner_identity), "a new worker displaced a measured indivisible fresh group");
    fast.finish(*whole);
    next(GenerationOutput::Packed, 3); auto route = owner.finite_packed_route(session, job);
    require(route && route->first == whole->worker_identity, "an unpriced arrival broke the measured final packed batch");
    next(GenerationOutput::Packed, 1); auto first = owner.acquire(session, job, finite);
    require(first && first->worker_instance == offer_a.instance && fast.begin(*first, first->owner_identity),
        "wide deliveries evicted the measured terminal singleton route");
    next(GenerationOutput::Packed, 1);
    require(!owner.acquire(session, job, finite), "an unpriced terminal member outranked a measured imminent release");
    fast.finish(*first); auto last = owner.acquire(session, job, finite);
    require(last && fast.begin(*last, last->owner_identity), "the terminal member did not resume on release"); fast.finish(*last);
    next(GenerationOutput::Fresh, 3);
    auto parallel = owner.with_deadline(std::chrono::steady_clock::now() + std::chrono::seconds(5)).acquire(session, job,
        std::chrono::steady_clock::now() + std::chrono::seconds(4));
    require(parallel && entrant.begin(*parallel, parallel->owner_identity), "independent work stopped exploring an unpriced worker");
    entrant.finish(*parallel);
    auto different_job = owner.open_owner("different-logical-job");
    next(GenerationOutput::Packed, 3);
    owner.generation_paths(different_job, {{whole->worker_identity, path_a}});
    require(owner.finite_packed_route(different_job, job).has_value(),
        "the same authenticated host and direct route lost a recent incumbent across logical jobs");
    owner.generation_paths(different_job, {{whole->worker_identity, path_b}});
    require(!owner.finite_packed_route(different_job, job), "a changed data path reused another route's incumbent");
    auto different_principal = entrant.open_owner("other-plotting-host");
    entrant.generation_paths(different_principal, {{whole->worker_identity, path_a}});
    require(!entrant.finite_packed_route(different_principal, job), "another TLS principal inherited the plotting host's incumbent");
    // A second slot only shortens the finite batch when both grants fit.
    offer_a.capacity.slots = 2; ++offer_a.capacity_revision; fast.register_worker(offer_a);
    require(owner.finite_packed_route(session, job).has_value(), "two slots sharing one GPU grant broke the measured packed batch");
    offer_a.capacity.gpu_bytes *= 2; ++offer_a.capacity_revision; fast.register_worker(offer_a);
    require(!owner.finite_packed_route(session, job), "one worker's two available grants were forced into a slower packed batch");
    next(GenerationOutput::Packed, 1); auto busy = owner.acquire(session, job, finite);
    require(busy && fast.begin(*busy, busy->owner_identity), "the first of two finite grants did not begin");
    next(GenerationOutput::Packed, 3);
    require(owner.finite_packed_route(session, job).has_value(), "an occupied grant was counted towards a finite split");
    fast.finish(*busy);
    offer_a.capacity.slots = 1; ++offer_a.capacity_revision; fast.register_worker(offer_a);
    entrant.worker_admission(offer_b.instance, WorkerAdmission::Paused);
    accepted(GenerationOutput::Packed, 2, 300000000);
    next(GenerationOutput::Packed, 3);
    require(!owner.finite_packed_route(session, job), "a slower whole batch displaced its measured smaller batches");
    ++offer_a.capacity_revision; offer_a.endpoint.port += 2; fast.register_worker(offer_a);
    next(GenerationOutput::Packed, 3);
    require(!owner.finite_packed_route(session, job), "a moved worker inherited its former finite placement");
}
void finite_packed_queue_route(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                               TlsOptions const& spare_tls)
{
    using Clock = std::chrono::steady_clock;
    options.lease_ms = options.worker_ms = 60000;
    RunningBroker running(options); auto const endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), spare(endpoint, spare_tls);
    auto a = offer("queued-packed-fast", 49452);
    auto gpu = profile(Kind::GenerateGpu); gpu.max_batch_members = 3; gpu.member_host_bytes = 512;
    a.capacity.slots = 1; a.capacity.gpu_bytes = gpu.resources.gpu_bytes;
    a.capabilities |= capability(gpu.kind); a.generation_profiles = {gpu};
    auto b = a; b.instance = "queued-packed-spare"; ++b.endpoint.port;
    auto const fast_id = certificate_identity(fast_tls.cert_file), spare_id = certificate_identity(spare_tls.cert_file);
    std::string const fast_path(64, 'a'), spare_path(64, 'b');
    auto const session = owner.open_owner("queued-packed-quote");
    uint64_t sequence = 0;
    auto next = [&](unsigned members)
    {
        ++sequence;
        auto work = task("queued-packed-" + std::to_string(sequence), sequence);
        work.kind = Kind::GenerateGpu; work.work_units = members;
        return work;
    };
    auto start = [&](BrokerClient& worker, Task const& work)
    {
        auto lease = owner.acquire(session, work, Clock::now());
        require(lease && worker.begin(*lease, lease->owner_identity), "packed quote fixture did not start on its expected worker");
        return *lease;
    };
    auto learn = [&](BrokerClient& worker, unsigned width, uint64_t duration, std::string const& path)
    {
        auto const lease = start(worker, next(width));
        worker.finish(lease); owner.delivered(lease, {duration, 32 * width, 1024 * width}, path);
    };
    auto quote = [&](unsigned width = 3) { return owner.finite_packed_route(session, next(width)); };
    auto bind = [&](std::string const& path)
    {
        BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {spare_id, path}};
        std::sort(paths.begin(), paths.end());
        require(owner.generation_paths(session, paths), "could not bind packed quote paths");
    };

    fast.register_worker(a); bind(spare_path);
    learn(fast, 1, 12'000'000'000, fast_path);
    learn(fast, 3, 21'000'000'000, fast_path);
    auto held = start(fast, next(1));
    spare.register_worker(b);
    require(!quote(), "a busy packed quote displaced a genuinely unmeasured entrant");
    fast.finish(held);

    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    auto const trial = start(spare, next(1));
    require(owner.decline_slow_transfer(trial, 38'000'000'000, options.lease_ms, spare_path), "packed quote fixture lost its slow path bound");
    spare.finish(trial);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    held = start(fast, next(1));
    auto const offered = quote();
    require(offered && offered->first == fast_id && !quote(2),
        "a short busy release lost its exact packed price or quoted an unmeasured width");
    bind(std::string(64, 'c'));
    require(!quote(), "a busy packed quote inherited a different path's transfer bound");
    bind(spare_path);
    auto const full = a.capacity.host_bytes;
    a.capacity.host_bytes = gpu.resources.host_bytes + gpu.member_host_bytes; ++a.capacity_revision;
    fast.register_worker(a);
    require(!quote(), "a queued packed width exceeded its worker's revised offer");
    a.capacity.host_bytes = full; ++a.capacity_revision;
    fast.register_worker(a);

    auto const ahead = next(1);
    require(!owner.acquire(session, ahead, Clock::now()), "the predecessor did not queue on its measured incumbent");
    require(!quote(), "the packed quote ignored a predecessor that makes a split finish earlier");
    owner.cancel(session, ahead.task_id, ahead.attempt);
    auto const whole = next(3);
    require(!owner.acquire(session, whole, Clock::now()), "the intact packed request did not wait for its earlier release");
    fast.finish(held);
    auto const received = start(fast, whole);
    require(received.task.work_units == 3, "the packed quote changed the acquired work width");
    fast.finish(received);

    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    auto const brief = start(spare, next(1));
    unsigned const valid_ms = 50;
    require(owner.decline_slow_transfer(brief, 38'000'000'000, valid_ms, spare_path), "could not replace the expiring transfer bound");
    auto const expired = Clock::now() + std::chrono::milliseconds(valid_ms);
    spare.finish(brief);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    held = start(fast, next(1));
    std::this_thread::sleep_until(expired);
    require(!quote(), "an expired transfer bound continued to suppress exploration");
    fast.finish(held);

    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    learn(spare, 1, 24'000'000'000, spare_path);
    spare.worker_admission(b.instance, WorkerAdmission::Paused);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    held = start(fast, next(1));
    spare.worker_admission(b.instance, WorkerAdmission::Accepting);
    require(!quote(), "a faster idle singleton lost to a queued packed route");
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    auto const occupied = start(spare, next(1));
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    auto const both_busy = quote();
    require(both_busy && both_busy->first == fast_id, "the packed quote counted a busy singleton route as idle");
    spare.finish(occupied); fast.finish(held);
}
void queued_packed_singleton_finish(BrokerOptions options, TlsOptions const& owner_tls,
    TlsOptions const& other_tls, TlsOptions const& worker_tls)
{
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    options.lease_ms = options.worker_ms = 30000; options.max_tasks = 16;
    RunningBroker broker(options);
    auto const endpoint = broker.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), other(endpoint, other_tls), worker(endpoint, worker_tls);
    auto a = offer("private-comparison", 49479);
    auto gpu = profile(Kind::GenerateGpu);
    a.capabilities |= capability(gpu.kind); a.capacity.gpu_bytes = gpu.resources.gpu_bytes;
    a.generation_profiles = {profile(Kind::GenerateCpu), gpu};
    worker.register_worker(a);
    auto const worker_id = certificate_identity(worker_tls.cert_file);
    auto const session = owner.open_owner("private-comparison"), competing = other.open_owner("competing");
    std::string const path(64, 'a'), changed_path(64, 'b');
    require(owner.generation_paths(session, {{worker_id, path}}), "could not bind the singleton quote path");
    uint64_t sequence = 0;
    auto next = [&]
    {
        ++sequence; return task("queued-singleton-" + std::to_string(sequence), sequence);
    };
    auto start = [&](Task const& work)
    {
        auto lease = owner.acquire(session, work);
        if (!lease || !worker.begin(*lease, lease->owner_identity))
            throw std::runtime_error("could not start " + work.task_id + " on the comparison worker");
        return *lease;
    };
    constexpr uint64_t service = 4'000'000'000;
    auto const calibration = start(next());
    auto const probe = next();
    require(!owner.acquire(session, probe) && !owner.queued_packed_finish_ns(session, probe.task_id, probe.attempt),
        "a queued quote invented a delivery before a completed receipt");
    owner.cancel(session, probe.task_id, probe.attempt);
    worker.finish(calibration); owner.delivered(calibration, {service, 32, 8192}, path);
    auto const busy = start(next());
    auto const ahead = next(), target = next();
    auto bounded = owner.with_deadline(Clock::now() + 10s);
    require(!bounded.acquire(session, ahead) && !bounded.acquire(session, target, {}, nullptr, Clock::now() + 1s),
        "the quote fixture lost the active singleton reservation");
    auto quote = [&] { return owner.queued_packed_finish_ns(session, target.task_id, target.attempt); };
    auto const finish = quote();
    require(finish > 2 * service && finish <= 3 * service &&
        !owner.queued_packed_finish_ns(session, target.task_id, target.attempt + 1),
        "the singleton forecast lost active work, queue order, or the submitted attempt");
    require(owner.generation_paths(session, {{worker_id, changed_path}}) && !quote(), "a changed path inherited a pooled delivery price");
    require(owner.generation_paths(session, {{worker_id, path}}), "could not restore the measured path");
    auto const foreign = task("foreign");
    require(!other.acquire(competing, foreign) && !quote(), "the private comparison assumed priority over another owner");
    other.cancel(competing, foreign.task_id, foreign.attempt);
    worker.worker_admission(a.instance, WorkerAdmission::Paused);
    require(!quote(), "a paused worker retained a useful release quote");
    worker.worker_admission(a.instance, WorkerAdmission::Accepting);
    owner.cancel(session, ahead.task_id, ahead.attempt);
    worker.finish(busy);
    require(quote() == service, "an unclaimed real grant lost its exact singleton receipt");
    owner.cancel(session, target.task_id, target.attempt);
    require(!quote(), "a cancelled task kept its pooled quote");

    auto gpu_work = [&] { auto work = next(); work.kind = Kind::GenerateGpu; return work; };
    auto trained = start(gpu_work());
    worker.finish(trained); owner.delivered(trained, {service, 32, 8192}, path);
    auto b = a; b.instance = "private-comparison-spare"; b.endpoint.port += 2;
    auto const spare_id = certificate_identity(other_tls.cert_file);
    std::string const spare_path(64, 'c');
    BrokerClient::GenerationPaths paths{{worker_id, path}, {spare_id, spare_path}};
    std::sort(paths.begin(), paths.end());
    require(owner.generation_paths(session, paths), "could not bind the preferred singleton's paths");
    worker.worker_admission(a.instance, WorkerAdmission::Paused); other.register_worker(b);
    auto spare_held = owner.acquire(session, gpu_work());
    require(spare_held && other.begin(*spare_held, spare_held->owner_identity), "could not validate the alternate GPU");
    other.finish(*spare_held); owner.delivered(*spare_held, {service / 2, 32, 8192}, spare_path);
    spare_held = owner.acquire(session, gpu_work());
    require(spare_held && other.begin(*spare_held, spare_held->owner_identity), "could not occupy the alternate GPU");
    other.worker_admission(b.instance, WorkerAdmission::Paused);
    worker.worker_admission(a.instance, WorkerAdmission::Accepting);
    auto preferred_held = start(gpu_work());
    other.worker_admission(b.instance, WorkerAdmission::Accepting);

    auto short_request = gpu_work();
    GenerationPreference preferred{worker_id, a.instance, a.endpoint, Clock::now() + 1s};
    require(!bounded.acquire(session, short_request, Clock::now(), &preferred), "preferred request did not queue");
    preferred.until = Clock::now() + 8s;
    require(!bounded.acquire(session, short_request, Clock::now(), &preferred) &&
        !owner.queued_packed_finish_ns(session, short_request.task_id, short_request.attempt),
        "polling extended an unaffordable preferred release budget");
    owner.cancel(session, short_request.task_id, short_request.attempt);

    auto wanted = gpu_work();
    require(!bounded.acquire(session, wanted, Clock::now(), &preferred), "the preferred GPU was unexpectedly idle");
    auto pinned_quote = [&] { return owner.queued_packed_finish_ns(session, wanted.task_id, wanted.attempt); };
    auto const pinned_finish = pinned_quote();
    require(pinned_finish > service && pinned_finish <= 2 * service,
        "the queued reoffer lost its exact preferred quote or borrowed the quicker nonpreferred GPU");
    ++a.endpoint.port; ++a.capacity_revision; worker.register_worker(a);
    require(!pinned_quote(), "the preferred quote survived a worker endpoint change");
    worker.finish(preferred_held);
    require(!pinned_quote(), "a raced grant on a changed endpoint inherited the preferred comparison");
    owner.cancel(session, wanted.task_id, wanted.attempt); other.finish(*spare_held);
}
void successful_packed_transfer_quote(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                                      TlsOptions const& spare_tls)
{
    using Clock = std::chrono::steady_clock;
    options.lease_ms = options.worker_ms = 2500; options.max_tasks = 32;
    RunningBroker running(options); auto const endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), spare(endpoint, spare_tls);
    auto gpu = profile(Kind::GenerateGpu); gpu.max_batch_members = 3; gpu.member_host_bytes = 512;
    auto a = offer("timed-packed-fast", 49480); a.capabilities |= capability(gpu.kind);
    a.capacity.gpu_bytes = gpu.resources.gpu_bytes; a.generation_profiles = {gpu};
    auto b = a; b.instance = "timed-packed-spare"; ++b.endpoint.port; b.generation_profiles.front().max_batch_members = 1;
    auto const fast_id = certificate_identity(fast_tls.cert_file), spare_id = certificate_identity(spare_tls.cert_file);
    std::string const fast_path(64, 'a'), spare_path(64, 'b');
    auto const session = owner.open_owner("timed-packed-quote");
    uint64_t sequence = 0;
    auto next = [&](unsigned members)
    {
        ++sequence; auto work = task("timed-packed-" + std::to_string(sequence), sequence);
        work.kind = Kind::GenerateGpu; work.work_units = members; work.resources.cpu_threads = 0;
        return work;
    };
    auto start = [&](BrokerClient& worker, unsigned width)
    {
        auto lease = owner.acquire(session, next(width));
        require(lease && worker.begin(*lease, lease->owner_identity), "timed quote fixture did not start on the expected worker");
        return *lease;
    };
    auto learn = [&](BrokerClient& worker, unsigned width, std::string const& path, DeliveryObservation observation)
    {
        auto lease = start(worker, width); worker.finish(lease); owner.delivered(lease, observation, path);
    };
    auto bind = [&](OwnerSession const& scope, std::string const& path)
    {
        BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {spare_id, path}};
        std::sort(paths.begin(), paths.end());
        require(owner.generation_paths(scope, paths), "could not bind timed packed quote paths");
    };
    auto quote = [&](OwnerSession const& scope) { return owner.finite_packed_route(scope, next(3)); };
    auto occupies_fast = [&]
    {
        spare.worker_admission(b.instance, WorkerAdmission::Paused);
        fast.worker_admission(a.instance, WorkerAdmission::Accepting);
        auto held = start(fast, 1);
        spare.worker_admission(b.instance, WorkerAdmission::Accepting);
        return held;
    };
    auto resize = [&]
    {
        auto& grant = b.generation_profiles.front().resources;
        b.capacity.gpu_bytes = ++grant.gpu_bytes;
        ++b.capacity_revision; spare.register_worker(b);
    };
    auto learn_fast = [&]
    {
        learn(fast, 1, fast_path, {650'000'000, 32, 1024});
        learn(fast, 3, fast_path, {750'000'000, 32, 3072});
    };
    auto const slow = DeliveryObservation{2'000'000'000, 32, 1024, 1'800'000'000};
    fast.register_worker(a); bind(session, spare_path); learn_fast();
    auto held = start(fast, 1);
    spare.register_worker(b);
    require(!quote(session), "a busy packed route displaced an unmeasured worker");
    fast.finish(held);

    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    auto const initial = start(spare, 1); spare.finish(initial);
    permanent_rejects([&] { owner.delivered(initial, {slow.elapsed_ns, 32, 0, slow.wire_ns}, spare_path); },
        "compute broker: invalid or repeated delivery observation");
    permanent_rejects([&] { owner.delivered(initial, {slow.elapsed_ns, 32, 1024, slow.elapsed_ns + 1}, spare_path); },
        "compute broker: invalid packed singleton wire timing");
    owner.delivered(initial, slow, spare_path);
    resize();
    held = occupies_fast();
    auto choice = quote(session);
    require(choice && choice->first == fast_id, "a changed VRAM grant lost the wire estimate from a successful member");
    bind(session, std::string(64, 'c'));
    require(!quote(session), "a successful wire estimate was reused on a changed path");
    bind(session, spare_path);
    auto const other = owner.open_owner("other-timed-packed-owner");
    bind(other, spare_path);
    require(!quote(other), "a different owner inherited the successful wire estimate");
    owner.close_owner(other);
    fast.finish(held);

    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    learn(spare, 1, spare_path, {200'000'000, 32, 1024, 150'000'000});
    b.generation_threads = b.generation_profiles.front().cpu_threads = b.generation_profiles.front().resources.cpu_threads = 2;
    resize();
    held = occupies_fast();
    require(!quote(session), "a newer faster wire observation did not restore singleton exploration");
    fast.finish(held);

    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    learn(spare, 1, spare_path, slow);
    auto const expires = Clock::now() + std::chrono::milliseconds(options.lease_ms);
    resize();
    held = occupies_fast();
    choice = quote(session);
    require(choice && choice->first == fast_id, "a refreshed slow wire observation did not restore the packed quote");
    fast.finish(held);
    std::this_thread::sleep_until(expires - std::chrono::milliseconds(options.worker_ms / 2));
    require(spare.heartbeat(b.instance, b.capacity_revision) && fast.heartbeat(a.instance, a.capacity_revision),
        "timed quote fixture lost a worker before the observation expired");
    std::this_thread::sleep_until(expires);
    spare.worker_admission(b.instance, WorkerAdmission::Paused);
    learn_fast();
    held = occupies_fast();
    require(!quote(session), "an expired successful wire observation continued to suppress exploration");
    fast.finish(held);
}
void finite_packed_service_estimate(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                                    TlsOptions const& slow_tls)
{
    using Clock = std::chrono::steady_clock;
    options.lease_ms = options.worker_ms = 20000; options.max_tasks = 16;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), slow(endpoint, slow_tls);
    auto a = offer("packed-fast", 49456); auto gpu = profile(Kind::GenerateGpu);
    a.generation_threads = gpu.cpu_threads = gpu.resources.cpu_threads = 2;
    gpu.max_batch_members = 3; gpu.member_host_bytes = 512;
    a.capabilities |= capability(gpu.kind); a.capacity.gpu_bytes = gpu.resources.gpu_bytes; a.generation_profiles = {gpu};
    auto b = a; b.instance = "packed-slow"; ++b.endpoint.port;
    auto const session = owner.open_owner("finite-packed-estimate");
    auto const fast_id = certificate_identity(fast_tls.cert_file), slow_id = certificate_identity(slow_tls.cert_file);
    std::string const fast_path(64, 'a'), slow_path(64, 'b'), changed_path(64, 'c');
    auto bind = [&](std::string const& path)
    {
        BrokerClient::GenerationPaths paths{{fast_id, path}, {slow_id, slow_path}};
        std::sort(paths.begin(), paths.end()); require(owner.generation_paths(session, paths), "missing signed generation paths");
    };
    bind(fast_path);
    uint64_t sequence = 0;
    auto request = [&](unsigned members)
    {
        ++sequence; auto result = task("estimate-" + std::to_string(sequence), sequence);
        result.kind = gpu.kind; result.resources.cpu_threads = 0; result.work_units = members;
        return result;
    };
    auto start = [&](BrokerClient& worker, Task const& work, Clock::time_point horizon = {})
    {
        auto lease = owner.acquire(session, work, horizon);
        require(lease && worker.begin(*lease, lease->owner_identity), "packed estimate fixture missed the expected worker");
        return *lease;
    };
    auto learn = [&](BrokerClient& worker, unsigned members, uint64_t service, std::string const& path)
    {
        auto lease = start(worker, request(members));
        worker.finish(lease); owner.delivered(lease, {service, 32 * members, 1024 * members}, path);
    };
    auto expect_slow = [&](char const* failure)
    {
        auto const lease = owner.acquire(session, request(3), Clock::now());
        require(lease && lease->worker_identity == slow_id && slow.begin(*lease, lease->owner_identity), failure);
        slow.finish(*lease);
    };
    fast.register_worker(a);
    learn(fast, 2, 5000000000ULL, fast_path);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    slow.register_worker(b);
    learn(slow, 3, 16000000000ULL, slow_path);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    expect_slow("a pair alone priced an odd width");

    slow.worker_admission(b.instance, WorkerAdmission::Paused);
    learn(fast, 1, 4000000000ULL, fast_path);
    auto const terminal = request(3);
    require(!owner.finite_packed_route(session, terminal), "an estimated width was advertised as a measured packed route");
    auto const active = start(fast, request(2));
    slow.worker_admission(b.instance, WorkerAdmission::Accepting);
    // The measured pair plus a singleton can finish earlier after the fast GPU
    // releases. Three singletons after the same release would take longer.
    auto const waiting = request(3);
    require(!owner.acquire(session, waiting, Clock::now()), "a slower idle GPU displaced the earlier packed release");
    fast.finish(active);
    auto const packed = start(fast, waiting, Clock::now());
    require(packed.task.work_units == 3 && packed.task.resources.cpu_threads == 2 &&
        packed.task.resources.host_bytes == gpu.resources.host_bytes + 2 * gpu.member_host_bytes,
        "forecasting packed service changed the original grant");
    fast.finish(packed);

    bind(changed_path);
    expect_slow("a changed data path inherited the packed estimate");
    bind(fast_path);
    a.generation_profiles.front().resources.host_bytes += 256; ++a.capacity_revision;
    fast.register_worker(a);
    expect_slow("changed host demand inherited the packed estimate");
    a.generation_profiles = {gpu}; ++a.capacity_revision; fast.register_worker(a);
    slow.worker_admission(b.instance, WorkerAdmission::Paused);
    learn(fast, 3, 18000000000ULL, fast_path);
    slow.worker_admission(b.instance, WorkerAdmission::Accepting);
    expect_slow("a split estimate displaced a direct measurement on its own route");
}
void measured_singleton_before_unpriced_batch(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls,
                                              TlsOptions const& slow_tls, bool finite)
{
    using Clock = std::chrono::steady_clock;
    options.lease_ms = options.worker_ms = 10000; options.max_tasks = 16;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), slow(endpoint, slow_tls);
    auto a = offer("measured-singleton", 49458); auto gpu = profile(Kind::GenerateGpu); gpu.max_batch_members = 2;
    a.capabilities |= capability(gpu.kind); a.capacity.gpu_bytes = gpu.resources.gpu_bytes; a.generation_profiles = {gpu};
    auto b = a; b.instance = "measured-batch"; ++b.endpoint.port;
    auto const session = owner.open_owner("finite-singleton-before-batch");
    auto const fast_id = certificate_identity(fast_tls.cert_file), slow_id = certificate_identity(slow_tls.cert_file);
    std::string const fast_path(64, 'a'), slow_path(64, 'b');
    BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {slow_id, slow_path}};
    std::sort(paths.begin(), paths.end()); owner.generation_paths(session, paths);
    uint64_t sequence = 0;
    auto request = [&](char const* name, unsigned members = 1, GenerationOutput output = GenerationOutput::Packed)
    {
        auto result = task(name, ++sequence); result.kind = Kind::GenerateGpu; result.work_units = members;
        result.generation_output = output; return result;
    };
    auto start = [&](BrokerClient& worker, Task const& work)
    {
        auto lease = owner.acquire(session, work);
        require(lease && worker.begin(*lease, lease->owner_identity), "finite queue fixture did not start on the expected worker");
        return *lease;
    };
    auto learn = [&](BrokerClient& worker, Task const& work, uint64_t elapsed, std::string const& path)
    {
        auto lease = start(worker, work);
        worker.finish(lease); owner.delivered(lease, {elapsed, 32, 1024}, path);
    };
    fast.register_worker(a);
    learn(fast, request("fast-singleton-early"), 100'000'000, fast_path);
    learn(fast, request("fast-singleton-late"), 800'000'000, fast_path);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    slow.register_worker(b);
    if (finite) learn(slow, request("slow-singleton"), 20'000'000'000, slow_path);
    else
    {
        auto const trial = start(slow, request("slow-singleton"));
        require(owner.decline_slow_transfer(trial, 18'000'000'000, options.lease_ms, slow_path,
            {18'000'000'000, 2'000'000'000}), "could not observe the first slow transfer");
        slow.finish(trial);
    }
    auto const output = finite ? GenerationOutput::Packed : GenerationOutput::Fresh;
    learn(slow, request("slow-batch", 2, output), 12'000'000'000, slow_path);

    slow.worker_admission(b.instance, WorkerAdmission::Paused);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    auto const active = start(fast, request("held"));
    auto const started = Clock::now();
    // The active lease is beyond its last exact duration, but within the
    // variation on that grant. The unstarted singleton can wait for release.
    std::this_thread::sleep_until(started + std::chrono::milliseconds(950));
    auto const singleton = request("measured-singleton"), batch = request("queued-batch", 2, output);
    auto const now = Clock::now();
    auto const horizon = finite ? now : now + std::chrono::seconds(4);
    auto control = owner.with_deadline(now + std::chrono::seconds(30));
    require(!control.acquire(session, singleton, horizon) && !control.acquire(session, batch, horizon),
        "the queued finite tasks overcommitted the busy worker");
    slow.worker_admission(b.instance, WorkerAdmission::Accepting);
    require(!control.acquire(session, singleton, horizon), "an unpriced later shape sent an earlier measured singleton to the slower worker");
    auto later = control.acquire(session, batch, horizon);
    require(later && slow.begin(*later, later->owner_identity), "the later packed batch missed its own available route");
    slow.finish(*later);
    if (finite) fast.finish(active);
    else std::this_thread::sleep_until(started + std::chrono::milliseconds(1600));
    auto sooner = control.acquire(session, singleton, horizon);
    auto& expected = finite ? fast : slow;
    require(sooner && expected.begin(*sooner, sooner->owner_identity),
        finite ? "the finite singleton missed its earlier measured release" : "the expired release bound stranded the singleton");
    expected.finish(*sooner);
    if (!finite) fast.finish(active);
}
void dated_finite_generation(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& fast_tls, TlsOptions const& slow_tls)
{
    using Clock = std::chrono::steady_clock;
    options.lease_ms = options.worker_ms = 1500; options.max_tasks = 64;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), fast(endpoint, fast_tls), slow(endpoint, slow_tls);
    auto gpu = profile(Kind::GenerateGpu); gpu.max_batch_members = 3; gpu.member_host_bytes = 64;
    auto a = offer("idle-fast", 49462); a.capabilities |= capability(gpu.kind);
    a.generation_threads = gpu.cpu_threads = gpu.resources.cpu_threads = 2;
    a.independent_k_mask = 1u << gpu.k;
    a.capacity.gpu_bytes = gpu.resources.gpu_bytes; a.generation_profiles = {gpu};
    auto b = a; b.instance = "idle-slow"; ++b.endpoint.port;
    auto const training = owner.open_owner("training"); uint64_t sequence = 0;
    std::string const fast_path(64, 'a'), slow_path(64, 'b');
    auto const fast_id = certificate_identity(fast_tls.cert_file), slow_id = certificate_identity(slow_tls.cert_file);
    auto request = [&](GenerationOutput output, unsigned members)
    {
        ++sequence; auto t = task("idle-" + std::to_string(sequence), sequence); t.kind = gpu.kind;
        if (output == GenerationOutput::Contributions) t.resources.cpu_threads = 2;
        t.generation_output = output; t.work_units = members; return t;
    };
    auto learn = [&](BrokerClient& worker, GenerationOutput output, unsigned members, uint64_t elapsed, std::string const& path)
    {
        auto lease = owner.acquire(training, request(output, members));
        require(lease && worker.begin(*lease, lease->owner_identity), "long-idle generation sample did not begin");
        worker.finish(*lease); owner.delivered(*lease, {elapsed, 32, 4096}, path);
    };
    // A retry has seen the actual data link. Scope its preference to one member,
    // one worker incarnation and the time that waiting would still save.
    fast.register_worker(a);
    slow.register_worker(b);
    // Real workers refresh registration independently of plotting. Preserve
    // that behavior while the fixture deliberately ages delivery estimates.
    std::exception_ptr heartbeat_error;
    std::jthread heartbeats([&](std::stop_token stop) {
        try
        {
            BrokerClient fast_control(endpoint, fast_tls), slow_control(endpoint, slow_tls);
            while (!stop.stop_requested())
            {
                fast_control.heartbeat(a.instance, a.capacity_revision);
                slow_control.heartbeat(b.instance, b.capacity_revision);
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
        }
        catch (...) { heartbeat_error = std::current_exception(); }
    });
    {
        auto retry = owner.open_owner("first-transfer-retry");
        auto background = owner.open_owner("overlapping-job");
        auto const now = Clock::now();
        GenerationPreference target{fast_id, a.instance, a.endpoint, now + std::chrono::seconds(1)};
        auto first = request(GenerationOutput::Packed, 1);
        auto held = owner.acquire(retry, first, now, &target);
        require(held && held->worker_identity == fast_id && fast.begin(*held, held->owner_identity),
            "a reoffered packed member lost the available measured GPU");
        auto next = request(GenerationOutput::Contributions, 1);
        require(!owner.acquire(retry, next, now, &target), "a reoffered member returned immediately to its slow link");
        auto independent = owner.acquire(background, request(GenerationOutput::Packed, 1));
        require(independent && independent->worker_identity == slow_id && slow.begin(*independent, independent->owner_identity),
            "waiting for the measured GPU blocked unrelated work");
        slow.finish(*independent); fast.finish(*held);
        auto lease = owner.acquire(retry, next, now, &target);
        require(lease && lease->worker_identity == fast_id && fast.begin(*lease, lease->owner_identity),
            "a reoffered contribution did not follow the released measured GPU");
        next = request(GenerationOutput::Packed, 1); target.until = Clock::now() + std::chrono::milliseconds(80);
        require(!owner.acquire(retry, next, now, &target), "a bounded replacement did not wait for a busy GPU");
        std::this_thread::sleep_until(target.until + std::chrono::milliseconds(5));
        auto fallback = owner.acquire(retry, next, now, &target);
        require(fallback && fallback->worker_identity == slow_id && slow.begin(*fallback, fallback->owner_identity),
            "an expired preference stranded a member");
        slow.finish(*fallback); fast.finish(*lease);
        fast.worker_admission(a.instance, WorkerAdmission::Paused);
        next = request(GenerationOutput::Contributions, 1); target.until = Clock::now() + std::chrono::seconds(1);
        fallback = owner.acquire(retry, next, now, &target);
        require(fallback && fallback->worker_identity == slow_id && slow.begin(*fallback, fallback->owner_identity),
            "a paused measured GPU held a useful member");
        slow.finish(*fallback); fast.worker_admission(a.instance, WorkerAdmission::Accepting);
        slow.unregister_worker(b.instance); owner.close_owner(background); owner.close_owner(retry);
    }
    {
        auto train_stream = request(GenerationOutput::Contributions, 3); train_stream.independent_members = true;
        auto full = owner.acquire(training, train_stream);
        require(full && fast.begin(*full, full->owner_identity), "the independent reference stream did not start");
        fast.finish(*full); owner.delivered(*full, {100000000, 32, 12288}, fast_path);
        fast.worker_admission(a.instance, WorkerAdmission::Paused); slow.register_worker(b);
        learn(slow, GenerationOutput::Contributions, 1, 800000000, slow_path);
        fast.worker_admission(a.instance, WorkerAdmission::Accepting);
        auto tail = owner.open_owner("scratch-tail");
        BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {slow_id, slow_path}};
        std::sort(paths.begin(), paths.end()); owner.generation_paths(tail, paths);
        auto shortest = request(GenerationOutput::Contributions, 1);
        auto choice = owner.acquire(tail, shortest, Clock::now());
        require(choice && choice->worker_instance == a.instance && fast.begin(*choice, choice->owner_identity),
            "a finite singleton ignored the faster GPU's complete independent delivery");
        fast.finish(*choice); owner.close_owner(tail);
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        auto next_stream = request(GenerationOutput::Contributions, 3); next_stream.independent_members = true;
        auto occupied = owner.acquire(training, next_stream);
        require(occupied && fast.begin(*occupied, occupied->owner_identity), "the priced pipeline did not start");
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
        auto queued = owner.open_owner("scratch-tail-waiting"); owner.generation_paths(queued, paths);
        auto last = request(GenerationOutput::Contributions, 1);
        require(!owner.acquire(queued, last, Clock::now()),
            "an idle slow singleton prevented waiting for a faster independent pipeline already running");
        fast.finish(*occupied); owner.delivered(*occupied, {100000000, 32, 12288}, fast_path);
        choice = owner.acquire(queued, last, Clock::now());
        require(choice && choice->worker_instance == a.instance && fast.begin(*choice, choice->owner_identity),
            "a finite singleton did not start when the priced pipeline became free");
        fast.finish(*choice); owner.close_owner(queued);
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        learn(fast, GenerationOutput::Contributions, 1, 100000000, fast_path);
        auto joint = owner.acquire(training, request(GenerationOutput::Contributions, 3));
        require(joint && joint->task.resources.host_bytes > gpu.resources.host_bytes && fast.begin(*joint, joint->owner_identity),
            "the first joint batch did not use its wider generation grant");
        auto const joint_started = Clock::now();
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
        auto unknown = owner.open_owner("first-joint-new-route");
        owner.generation_paths(unknown, {{fast_id, fast_path}});
        last = request(GenerationOutput::Contributions, 1);
        require(!owner.acquire(unknown, last, Clock::now()),
            "an unmeasured route took the last member while the incumbent was finishing its first joint batch");
        owner.close_owner(unknown);
        auto tail_job = owner.open_owner("first-joint-tail"); owner.generation_paths(tail_job, paths);
        last = request(GenerationOutput::Contributions, 1);
        require(!owner.acquire(tail_job, last, Clock::now()),
            "the first joint batch sent a finite singleton to a measured slower GPU");
        std::this_thread::sleep_until(joint_started + std::chrono::milliseconds(390));
        choice = owner.acquire(tail_job, last, Clock::now());
        require(choice && choice->worker_instance == b.instance && slow.begin(*choice, choice->owner_identity),
            "an unmeasured joint batch held a finite singleton beyond its measured service allowance");
        slow.finish(*choice); fast.finish(*joint); owner.close_owner(tail_job);
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        learn(fast, GenerationOutput::Contributions, 1, 300000000, fast_path);
        next_stream = request(GenerationOutput::Contributions, 3); next_stream.independent_members = true;
        occupied = owner.acquire(training, next_stream);
        require(occupied && fast.begin(*occupied, occupied->owner_identity), "the final independent stream did not start");
        auto const began = Clock::now();
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
        auto finish = owner.open_owner("scratch-final-delivery"); owner.generation_paths(finish, paths);
        last = request(GenerationOutput::Contributions, 1);
        std::this_thread::sleep_until(began + std::chrono::milliseconds(130));
        require(!owner.acquire(finish, last, Clock::now()),
            "a finite member moved to a slower GPU while the faster stream was within its measured last-member time");
        std::this_thread::sleep_until(began + std::chrono::milliseconds(450));
        choice = owner.acquire(finish, last, Clock::now());
        require(choice && choice->worker_instance == b.instance && slow.begin(*choice, choice->owner_identity),
            "a stalled stream kept a finite member from its available worker after the last-member time expired");
        slow.finish(*choice); fast.finish(*occupied); owner.close_owner(finish);
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        auto pair = request(GenerationOutput::Contributions, 2); pair.independent_members = true;
        auto paired = owner.acquire(training, pair);
        require(paired && fast.begin(*paired, paired->owner_identity), "the longer independent delivery did not start");
        fast.finish(*paired); owner.delivered(*paired, {700000000, 32, 8192}, fast_path);
        learn(fast, GenerationOutput::Contributions, 1, 200000000, fast_path);
        auto single = owner.acquire(training, request(GenerationOutput::Contributions, 1));
        require(single && fast.begin(*single, single->owner_identity), "the singleton overrun did not start");
        auto const singleton_started = Clock::now();
        require(fast.heartbeat(a.instance, a.capacity_revision), "the delivering GPU lost its registration");
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
        auto late = owner.open_owner("singleton-overrun"); owner.generation_paths(late, paths);
        last = request(GenerationOutput::Contributions, 1);
        std::this_thread::sleep_until(singleton_started + std::chrono::milliseconds(380));
        require(!owner.acquire(late, last, Clock::now()),
            "an overdue singleton ignored a still-current longer independent delivery on the same route");
        std::this_thread::sleep_until(singleton_started + std::chrono::milliseconds(800));
        choice = owner.acquire(late, last, Clock::now());
        require(choice && slow.begin(*choice, choice->owner_identity), "an expired stream estimate held up a free GPU");
        slow.finish(*choice); fast.finish(*single); owner.close_owner(late);
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        learn(fast, GenerationOutput::Contributions, 1, 300000000, fast_path);
        auto active = owner.acquire(training, request(GenerationOutput::Contributions, 1));
        require(active && fast.begin(*active, active->owner_identity), "the measured scratch worker did not start");
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
        auto window = owner.open_owner("first-scratch-window");
        owner.generation_paths(window, {{fast_id, fast_path}});
        auto limited = owner.with_deadline(Clock::now() + std::chrono::seconds(3));
        last = request(GenerationOutput::Contributions, 1);
        require(!limited.acquire(window, last, Clock::now() + std::chrono::milliseconds(20)),
            "a short overlap committed a whole first member while a measured GPU could clear the queue");
        owner.cancel(window, last.task_id, last.attempt);
        choice = limited.acquire(window, request(GenerationOutput::Contributions, 1), Clock::now() + std::chrono::seconds(1));
        require(choice && choice->worker_instance == b.instance && slow.begin(*choice, choice->owner_identity),
            "a longer independent window failed to try a new worker");
        slow.finish(*choice); fast.finish(*active); owner.close_owner(window);
        slow.unregister_worker(b.instance);
    }
    // A packed batch sends each member independently. Its complete delivery
    // can bound the time for a shorter packed request on the same route.
    {
        auto session = owner.open_owner("packed-prefix");
        BrokerClient::GenerationPaths paths{{fast_id, fast_path}, {slow_id, slow_path}};
        std::sort(paths.begin(), paths.end()); owner.generation_paths(session, paths);
        auto run = [&](BrokerClient& worker, unsigned n, uint64_t ns, std::string const& path)
        {
            auto lease = owner.acquire(session, request(GenerationOutput::Packed, n));
            require(lease && worker.begin(*lease, lease->owner_identity), "packed prefix training used the wrong worker");
            worker.finish(*lease); owner.delivered(*lease, {ns, 32, 1024 * n}, path);
        };
        run(fast, 3, 150000000, fast_path);
        fast.worker_admission(a.instance, WorkerAdmission::Paused); slow.register_worker(b);
        run(slow, 1, 1200000000, slow_path);
        slow.worker_admission(b.instance, WorkerAdmission::Paused); fast.worker_admission(a.instance, WorkerAdmission::Accepting);
        auto batch = owner.acquire(session, request(GenerationOutput::Packed, 3));
        require(batch && fast.begin(*batch, batch->owner_identity), "the measured packed batch did not start");
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
        auto last = request(GenerationOutput::Packed, 1);
        auto const now = Clock::now();
        auto bounded = owner.with_deadline(now + std::chrono::seconds(1));
        require(!bounded.acquire(session, last, now + std::chrono::milliseconds(10)),
            "a short overlap sent a packed member beyond the measured batch completion");
        require(!owner.acquire(session, last, Clock::now()),
            "a slow singleton displaced a sooner complete packed delivery and its funded prefix");
        fast.finish(*batch); owner.delivered(*batch, {150000000, 32, 3072}, fast_path);
        auto next = owner.acquire(session, last, Clock::now());
        require(next && fast.begin(*next, next->owner_identity), "the shorter packed member missed its measured route on release");
        fast.finish(*next);
        auto changed = a; ++changed.capacity_revision; changed.generation_profiles.front().resources.host_bytes += 64;
        fast.register_worker(changed);
        auto incompatible = owner.acquire(session, request(GenerationOutput::Packed, 1), Clock::now());
        require(incompatible && slow.begin(*incompatible, incompatible->owner_identity),
            "a wider packed receipt priced a different resource grant");
        slow.finish(*incompatible); owner.close_owner(session);
        slow.unregister_worker(b.instance); fast.unregister_worker(a.instance); fast.register_worker(a);
    }
    for (auto cost : {100000000, 120000000}) learn(fast, GenerationOutput::Fresh, 3, cost, fast_path);
    for (auto cost : {70000000, 90000000}) learn(fast, GenerationOutput::Packed, 2, cost, fast_path);
    for (auto cost : {70000000, 90000000}) learn(fast, GenerationOutput::Contributions, 1, cost, fast_path);
    for (unsigned i = 0; i < 4; ++i)
        for (auto cost : {100000000, 300000000}) learn(fast, GenerationOutput::Packed, 3, cost, fast_path);
    learn(fast, GenerationOutput::Fresh, 2, 100000000, fast_path);
    for (auto cost : {100000000, 120000000}) learn(fast, GenerationOutput::Fresh, 1, cost, fast_path);
    fast.worker_admission(a.instance, WorkerAdmission::Paused); slow.register_worker(b);
    for (auto cost : {180000000, 230000000}) learn(slow, GenerationOutput::Packed, 3, cost, slow_path);
    for (auto cost : {350000000, 400000000}) learn(slow, GenerationOutput::Packed, 2, cost, slow_path);
    for (auto cost : {350000000, 400000000}) learn(slow, GenerationOutput::Contributions, 1, cost, slow_path);
    learn(slow, GenerationOutput::Fresh, 1, 800000000, slow_path);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    auto const until = Clock::now() + std::chrono::milliseconds(options.lease_ms + 80);
    do {
        require(fast.heartbeat(a.instance, a.capacity_revision) && slow.heartbeat(b.instance, b.capacity_revision),
            "a live worker expired during the repeat-job interval");
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (Clock::now() < until);
    // Make the slow worker the next ordinary trial regardless of certificate order.
    auto rotate = [&]
    {
        require(fast.heartbeat(a.instance, a.capacity_revision) && slow.heartbeat(b.instance, b.capacity_revision),
            "a live worker expired during repeat-job placement");
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        ++sequence; auto marker = pack_task("marker-" + std::to_string(sequence), sequence);
        auto lease = owner.acquire(training, marker);
        require(lease && fast.begin(*lease, lease->owner_identity), "could not set the next ordinary worker trial");
        fast.finish(*lease); owner.delivered(*lease, {1000, 32, 64});
        slow.worker_admission(b.instance, WorkerAdmission::Accepting);
    };
    auto repeat = [&](GenerationOutput output, unsigned members, bool finite, std::string const& path,
                      BrokerClient* different = nullptr, std::chrono::milliseconds overlap = std::chrono::seconds(4))
    {
        auto& issuer = different ? *different : owner;
        auto repeat_job = issuer.open_owner("repeat-" + std::to_string(sequence));
        BrokerClient::GenerationPaths paths{{fast_id, path}, {slow_id, slow_path}};
        std::sort(paths.begin(), paths.end()); issuer.generation_paths(repeat_job, paths);
        auto control = issuer.with_deadline(Clock::now() + std::chrono::seconds(5));
        auto lease = control.acquire(repeat_job, request(output, members), finite ? Clock::now() : Clock::now() + overlap);
        require(bool(lease), "a dated finite route delayed an immediately available grant");
        auto& worker = lease->worker_instance == a.instance ? fast : slow;
        require(worker.begin(*lease, lease->owner_identity), "repeat-job grant did not begin");
        worker.finish(*lease); issuer.close_owner(repeat_job); return lease->worker_instance;
    };
    auto packed_batch = [&](unsigned members, std::string const& origin)
    {
        auto session = owner.open_owner("price-" + std::to_string(sequence));
        BrokerClient::GenerationPaths paths{{fast_id, origin}, {slow_id, slow_path}};
        std::sort(paths.begin(), paths.end()); owner.generation_paths(session, paths);
        auto route = owner.finite_packed_route(session, request(GenerationOutput::Packed, members));
        owner.close_owner(session); return route;
    };
    auto full = packed_batch(2, fast_path);
    require(full && full->first == fast_id && full->second == Kind::GenerateGpu,
        "a finite packed group split into unpriced singleton trials after its whole-batch receipts aged");
    require(!packed_batch(3, fast_path), "overlapping dated batch times pinned a packed route");
    auto moved = packed_batch(2, slow_path);
    require(!moved || moved->first != fast_id, "a new receiving path reused an old packed-batch estimate");
    rotate(); require(repeat(GenerationOutput::Fresh, 3, true, fast_path) == a.instance,
        "a finite repeat job lost two matching whole deliveries after the fresh interval");
    rotate(); require(repeat(GenerationOutput::Packed, 2, true, fast_path) == a.instance,
        "separate dated intervals lost the faster available route");
    rotate(); require(repeat(GenerationOutput::Packed, 2, false, fast_path, nullptr, std::chrono::milliseconds(160)) == a.instance,
        "a repeat job gave a short overlap window to a worker whose fastest matching delivery exceeded it");
    rotate(); require(repeat(GenerationOutput::Packed, 2, false, fast_path) == b.instance,
        "a worker was denied a new trial that fit inside the available overlap");
    rotate(); require(repeat(GenerationOutput::Contributions, 1, true, fast_path) == a.instance,
        "a scratch contribution with no independent work lost its measured receiving route");
    rotate(); require(repeat(GenerationOutput::Packed, 3, true, fast_path) == b.instance,
        "overlapping dated intervals overruled ordinary placement");
    rotate(); require(repeat(GenerationOutput::Fresh, 2, true, fast_path) == b.instance,
        "one dated delivery pinned the initial finite request");
    rotate(); require(repeat(GenerationOutput::Fresh, 3, false, fast_path) == b.instance,
        "dated service suppressed an independent-work trial");
    rotate(); require(repeat(GenerationOutput::Fresh, 3, true, slow_path) == b.instance, "a changed path reused the dated bound");
    rotate(); require(repeat(GenerationOutput::Fresh, 3, true, fast_path, &slow) == b.instance, "a different TLS principal reused the dated bound");
    a.generation_profiles.front().member_host_bytes = 128; ++a.capacity_revision; fast.register_worker(a);
    rotate(); require(repeat(GenerationOutput::Fresh, 3, true, fast_path) == b.instance, "changed generation RAM demand reused old elapsed times");
    a.generation_profiles.front().member_host_bytes = gpu.member_host_bytes; ++a.capacity_revision; fast.register_worker(a);
    auto occupy = [&](unsigned width)
    {
        slow.worker_admission(b.instance, WorkerAdmission::Paused);
        auto lease = owner.acquire(training, request(GenerationOutput::Fresh, width));
        require(lease && fast.begin(*lease, lease->owner_identity), "could not occupy the repeat-job route");
        slow.worker_admission(b.instance, WorkerAdmission::Accepting); return *lease;
    };
    auto held = occupy(3);
    auto busy = packed_batch(2, fast_path);
    require(!busy || busy->first != fast_id, "dated packed pricing waited on a busy worker");
    require(repeat(GenerationOutput::Fresh, 3, true, fast_path) == b.instance, "an idle worker waited for dated history on a busy peer");
    fast.finish(held);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    learn(slow, GenerationOutput::Fresh, 3, 400000000, slow_path);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    require(repeat(GenerationOutput::Fresh, 3, true, fast_path) == b.instance, "an older faster estimate displaced a fresh receipt");
    BrokerClient::GenerationPaths same_paths{{fast_id, fast_path}, {slow_id, slow_path}};
    std::sort(same_paths.begin(), same_paths.end()); owner.generation_paths(training, same_paths);
    auto singleton = [&](char const* failure)
    {
        auto immediate = owner.acquire(training, request(GenerationOutput::Fresh, 1), Clock::now());
        require(immediate && slow.begin(*immediate, immediate->owner_identity), failure); slow.finish(*immediate);
    };
    held = occupy(1); singleton("a stable owner's finite grant waited on expired release timings"); fast.finish(held);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    learn(slow, GenerationOutput::Fresh, 1, 800000000, slow_path);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    slow.worker_admission(b.instance, WorkerAdmission::Paused);
    learn(fast, GenerationOutput::Fresh, 1, 80000000, fast_path);
    learn(fast, GenerationOutput::Fresh, 2, 1000000000, fast_path);
    held = occupy(2); singleton("an older short delivery overruled the current running width's slower release"); fast.finish(held);
    fast.worker_admission(a.instance, WorkerAdmission::Paused);
    slow.worker_admission(b.instance, WorkerAdmission::Accepting);
    learn(slow, GenerationOutput::Packed, 1, 30000000, slow_path);
    fast.worker_admission(a.instance, WorkerAdmission::Accepting);
    require(!packed_batch(2, fast_path), "a slower dated batch displaced a measured idle singleton");
    heartbeats.request_stop(); heartbeats.join();
    if (heartbeat_error) std::rethrow_exception(heartbeat_error);
}
void generation_output_selection(BrokerOptions options, TlsOptions const& owner_tls,
                                 TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    options.lease_ms = 5000; options.worker_ms = 10000; options.max_tasks = 16;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), first(endpoint, first_tls), second(endpoint, second_tls);
    auto advertised = offer("first-shape", 49502);
    auto model = profile(Kind::GenerateGpu); model.max_batch_members = 2;
    advertised.generation_profiles = {model}; advertised.capacity.gpu_bytes = model.resources.gpu_bytes;
    advertised.capabilities |= capability(Kind::GenerateGpu);
    auto other = advertised; other.instance = "second-shape"; other.endpoint.port = 49503;
    first.register_worker(advertised); second.register_worker(other);
    auto session = owner.open_owner("generation-output");
    auto request = task("shape"); request.kind = Kind::GenerateGpu; request.sequence = 0; request.work_units = 2;
    auto submit = [&](GenerationOutput output)
    {
        request.task_id = "shape-" + std::to_string(++request.sequence);
        request.generation_output = output;
        auto lease = owner.acquire(session, request);
        require(lease && lease->task.generation_output == output, "generation output was lost from the lease");
        return *lease;
    };
    auto calibrate = [&](GenerationOutput output, uint64_t first_ns, uint64_t second_ns)
    {
        second.worker_admission(other.instance, WorkerAdmission::Paused);
        auto a = submit(output);
        require(first.begin(a, a.owner_identity), "first generation output calibration did not begin");
        first.finish(a); owner.delivered(a, {first_ns, 32, 1024});
        second.worker_admission(other.instance, WorkerAdmission::Accepting);
        first.worker_admission(advertised.instance, WorkerAdmission::Paused);
        auto b = submit(output);
        require(second.begin(b, b.owner_identity), "second generation output calibration did not begin");
        second.finish(b); owner.delivered(b, {second_ns, 32, 1024});
        first.worker_admission(advertised.instance, WorkerAdmission::Accepting);
    };
    auto verify = [&](GenerationOutput output, BrokerClient& worker)
    {
        auto lease = submit(output);
        auto altered = lease; altered.task.generation_output = output == GenerationOutput::Packed ?
            GenerationOutput::Contributions : GenerationOutput::Packed;
        permanent_rejects([&] { (void)worker.begin(altered, altered.owner_identity); });
        require(worker.begin(lease, lease.owner_identity), "other generation output displaced the measured route");
        worker.finish(lease);
    };
    calibrate(GenerationOutput::Packed, 100000000ULL, 3000000000ULL);
    calibrate(GenerationOutput::Contributions, 2000000000ULL, 200000000ULL);
    calibrate(GenerationOutput::Fresh, 2000000000ULL, 200000000ULL);
    verify(GenerationOutput::Packed, first);
    verify(GenerationOutput::Fresh, second);
    request.work_units = 1;
    calibrate(GenerationOutput::Fresh, 100000000ULL, 3000000000ULL);
    verify(GenerationOutput::Packed, first);
    verify(GenerationOutput::Contributions, second);
    verify(GenerationOutput::Fresh, first);

    second.worker_admission(other.instance, WorkerAdmission::Paused);
    auto old_route = submit(GenerationOutput::Contributions);
    require(first.begin(old_route, old_route.owner_identity), "old route did not begin before the address changed");
    ++advertised.capacity_revision; advertised.endpoint.port = 49504;
    first.register_worker(advertised);
    first.finish(old_route); owner.delivered(old_route, {2000000000ULL, 32, 1024});
    second.worker_admission(other.instance, WorkerAdmission::Accepting);
    auto fresh_route = submit(GenerationOutput::Contributions);
    require(fresh_route.endpoint == advertised.endpoint && first.begin(fresh_route, fresh_route.owner_identity),
        "previous endpoint timings prevented probing the changed route");
    first.finish(fresh_route); owner.delivered(fresh_route, {10000000ULL, 32, 1024});
    auto preferred = submit(GenerationOutput::Contributions);
    require(first.begin(preferred, preferred.owner_identity), "a late delivery altered the new route's cost");
    first.finish(preferred);

    second.worker_admission(other.instance, WorkerAdmission::Paused);
    auto departing = submit(GenerationOutput::Contributions);
    require(first.begin(departing, departing.owner_identity), "lease did not start before the route round trip");
    auto const original_endpoint = advertised.endpoint;
    ++advertised.capacity_revision; advertised.endpoint.port = 49505;
    first.register_worker(advertised);
    ++advertised.capacity_revision; advertised.endpoint = original_endpoint;
    first.register_worker(advertised);
    first.finish(departing); owner.delivered(departing, {2000000000ULL, 32, 1024});
    second.worker_admission(other.instance, WorkerAdmission::Accepting);
    auto returned = submit(GenerationOutput::Contributions);
    require(first.begin(returned, returned.owner_identity), "a delayed owner receipt priced a previously departed route");
    first.finish(returned);
}
void weighted_shares(BrokerOptions options, TlsOptions const& first_tls, TlsOptions const& second_tls,
                     TlsOptions const& worker_tls, uint64_t heavy_members = 1)
{
    // Keep queued requests live through the full scheduling-order check.
    options.lease_ms = 10000; options.max_tasks = 64; options.owner_shares = {{"heavy", 3}, {"light", 1}};
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient first(endpoint, first_tls), second(endpoint, second_tls), worker(endpoint, worker_tls);
    auto advertised = offer("weighted", 49503); auto model = profile(Kind::GenerateCpu); model.max_batch_members = 3;
    advertised.generation_profiles = {model}; worker.register_worker(advertised);
    auto heavy = first.open_owner("heavy"), light = second.open_owner("light");
    auto heavy_task = [&](std::string id, uint64_t sequence)
    { auto result = task(std::move(id), sequence); result.work_units = heavy_members; return result; };
    auto initial = first.acquire(heavy, heavy_task("initial", 1));
    require(initial && worker.begin(*initial, initial->owner_identity), "weighted initial task missing");
    for (uint64_t sequence = 2; sequence <= 17; ++sequence)
    {
        require(!first.acquire(heavy, heavy_task("heavy-" + std::to_string(sequence), sequence)), "busy weighted worker granted heavy task");
        require(!second.acquire(light, task("light-" + std::to_string(sequence), sequence)), "busy weighted worker granted light task");
    }
    worker.finish(*initial);
    uint64_t heavy_sequence = 2, light_sequence = 2;
    unsigned heavy_count = 0, light_count = 0;
    for (unsigned sample = 0; sample < 16; ++sample)
    {
        auto a = first.acquire(heavy, heavy_task("heavy-" + std::to_string(heavy_sequence), heavy_sequence));
        auto b = second.acquire(light, task("light-" + std::to_string(light_sequence), light_sequence));
        require(bool(a) != bool(b), "weighted scheduler failed to reserve exactly one slot");
        auto const& grant = a ? *a : *b;
        require(worker.begin(grant, grant.owner_identity), "weighted task did not begin");
        if (a) { ++heavy_count; ++heavy_sequence; } else { ++light_count; ++light_sequence; }
        worker.finish(grant);
    }
    require(heavy_count == (heavy_members == 1 ? 12 : 8) && light_count == (heavy_members == 1 ? 4 : 8),
        "configured owner shares did not provide weighted member progress across batch lengths");
    for (; heavy_sequence <= 17; ++heavy_sequence) first.cancel(heavy, "heavy-" + std::to_string(heavy_sequence), 1);
    for (; light_sequence <= 17; ++light_sequence) second.cancel(light, "light-" + std::to_string(light_sequence), 1);
    auto lent = second.acquire(light, task("idle-share-lent", 18));
    require(lent && worker.begin(*lent, lent->owner_identity), "idle owner share was not lent to waiting work"); worker.finish(*lent);
}
void idle_lending_fairness(BrokerOptions options, TlsOptions const& first_tls, TlsOptions const& second_tls,
                          TlsOptions const& worker_tls)
{
    options.lease_ms = 10000;
    for (bool blocked : {false, true})
    {
        options.max_tasks = 64;
        RunningBroker running(options); auto endpoint = running.server.endpoint();
        BrokerClient first(endpoint, first_tls), second(endpoint, second_tls), worker(endpoint, worker_tls);
        worker.register_worker(offer("idle-lending", 49507)); auto lender = first.open_owner("lender");
        OwnerSession peer; uint64_t peer_sequence = 1;
        if (blocked)
        {
            peer = second.open_owner("peer"); auto incompatible = task("incompatible", peer_sequence++);
            incompatible.compatibility = "other-format";
            require(!second.acquire(peer, incompatible), "incompatible peer unexpectedly received idle capacity");
        }
        uint64_t next = 1;
        for (; next <= 12; ++next)
        {
            auto request = task("loan-" + std::to_string(next), next); auto grant = first.acquire(lender, request);
            require(grant && worker.begin(*grant, grant->owner_identity), "owner could not use lent idle capacity");
            worker.finish(*grant);
        }
        if (blocked) second.cancel(peer, "incompatible", 1);
        else peer = second.open_owner("peer");
        auto active_request = task("peer-active", peer_sequence++);
        auto queued_request = task("peer-queued", peer_sequence++);
        auto later_request = task("peer-later", peer_sequence++);
        auto active = second.acquire(peer, active_request);
        require(active && worker.begin(*active, active->owner_identity), "peer did not receive the idle worker");
        require(!second.acquire(peer, queued_request) && !second.acquire(peer, later_request), "peer overcommitted the worker");
        auto returning = task("returning-lender", next);
        require(!first.acquire(lender, returning), "returning lender bypassed running peer work");
        worker.finish(*active);
        auto resumed = first.acquire(lender, returning);
        require(resumed && worker.begin(*resumed, resumed->owner_identity),
            "idle-capacity lending left historical service debt against a later owner");
        worker.finish(*resumed);
        second.cancel(peer, queued_request.task_id, queued_request.attempt);
        second.cancel(peer, later_request.task_id, later_request.attempt);
    }
}
void brief_idle_preserves_debt(BrokerOptions options, TlsOptions const& first_tls, TlsOptions const& second_tls,
                               TlsOptions const& worker_tls)
{
    options.lease_ms = 10000; options.max_tasks = 64;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient batch(endpoint, first_tls), steady(endpoint, second_tls), worker(endpoint, worker_tls);
    auto advertised = offer("brief-idle", 49508); auto model = profile(Kind::GenerateCpu);
    model.max_batch_members = max_generation_batch_members; advertised.generation_profiles = {model}; worker.register_worker(advertised);
    auto batch_owner = batch.open_owner("batch"), steady_owner = steady.open_owner("steady");
    auto initial = steady.acquire(steady_owner, task("steady-1"));
    require(initial && worker.begin(*initial, initial->owner_identity), "steady initial task missing");
    auto large = task("batch-first"); large.work_units = max_generation_batch_members;
    require(!batch.acquire(batch_owner, large), "batch bypassed running steady work");
    for (uint64_t sequence = 2; sequence <= 9; ++sequence)
        require(!steady.acquire(steady_owner, task("steady-" + std::to_string(sequence), sequence)), "steady work overcommitted the worker");
    worker.finish(*initial); auto granted = batch.acquire(batch_owner, large);
    require(granted && worker.begin(*granted, granted->owner_identity), "waiting batch did not begin"); worker.finish(*granted);
    // The batch owner is now briefly idle, while the peer still has work.
    auto returning = large; returning.task_id = "batch-returning"; ++returning.sequence;
    require(!batch.acquire(batch_owner, returning), "briefly idle batch bypassed the steady reservation");
    for (uint64_t sequence = 2; sequence <= 5; ++sequence)
    {
        auto request = task("steady-" + std::to_string(sequence), sequence); auto grant = steady.acquire(steady_owner, request);
        require(grant && worker.begin(*grant, grant->owner_identity), "brief idle erased batch service debt");
        if (sequence == 3) { batch.close_owner(batch_owner); batch_owner = batch.open_owner("batch"); }
        require(!batch.acquire(batch_owner, returning), "batch owner evaded its member charge by becoming idle"); worker.finish(*grant);
    }
    for (uint64_t sequence = 6; sequence <= 9; ++sequence) steady.cancel(steady_owner, "steady-" + std::to_string(sequence), 1);
    batch.cancel(batch_owner, returning.task_id, returning.attempt);
}
void persistent_control(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    options.control_threads = 2; options.max_connections = 16;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    std::vector<BrokerClient> idle;
    for (unsigned i = 0; i < 8; ++i)
    { idle.emplace_back(endpoint, owner_tls); (void)idle.back().open_owner("idle-" + std::to_string(i)); }
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    worker.register_worker(offer("persistent", 49504)); auto session = owner.open_owner("persistent");
    auto request = task("probe");
    {
        BrokerClient first(endpoint, owner_tls, 1);
        auto second = first.for_peer(endpoint, worker_tls);
        auto a = first.open_owner("single-channel-owner");
        auto b = second.open_owner("single-channel-peer");
        require(second.generation_hint(b, request) == 1, "second identity could not reuse its control channel");
        rejects([&] { (void)second.generation_hint(a, request); });
        require(first.generation_hint(a, request) == 1 && first.metrics().connections == 3,
            "switching identity on a shared slot did not establish three separately authenticated connections");
    }
    for (unsigned i = 0; i < 32; ++i) require(owner.generation_hint(session, request) == 1, "idle channels occupied control handlers");
    auto short_task = owner.with_deadline(std::chrono::steady_clock::now() + std::chrono::milliseconds(100));
    require(short_task.generation_hint(session, request) == 1, "bounded persistent request failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    require(owner.generation_hint(session, request) == 1, "earlier task deadline poisoned reused control channel");
    transient_rejects([&] { (void)short_task.generation_hint(session, request); });
    auto metrics = owner.metrics();
    require(metrics.connections == 1 && metrics.reused + 1 == metrics.requests && metrics.request_bytes && metrics.response_bytes,
        "sequential control requests did not reuse one authenticated channel");
    std::cout << "persistent control requests=" << metrics.requests << " connections=" << metrics.connections <<
        " request_bytes=" << metrics.request_bytes << " response_bytes=" << metrics.response_bytes << '\n';
    auto small_frames = worker_tls; small_frames.max_frame_bytes = 4096;
    BrokerClient small_worker(endpoint, small_frames);
    auto profiled = offer("persistent", 49504);
    for (uint8_t k = 18; k <= 28; k += 2)
        for (uint8_t strength = 2; pos2gpu::supported_plot_strength(k, strength); ++strength)
        { auto value = profile(Kind::GenerateCpu); value.k = k; value.strength = strength; profiled.generation_profiles.push_back(value); }
    profiled.capacity_revision = 2;
    small_worker.register_worker(profiled);
    require(small_worker.metrics().request_bytes > small_frames.max_frame_bytes,
        "small data frames did not exercise independent control profile bounds");
}
void saturated_control(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& first_tls, TlsOptions const& second_tls)
{
    options.control_threads = 1; options.max_workers = 2;
    for (unsigned limit : {1u, 2u})
    {
        options.max_connections = limit;
        RunningBroker running(options); auto endpoint = running.server.endpoint();
        BrokerClient first(endpoint, first_tls), second(endpoint, second_tls), owner(endpoint, owner_tls);
        auto a = offer("first", 49504), b = offer("second", 49505);
        first.register_worker(a);
        require(first.heartbeat(a.instance, a.capacity_revision) && first.metrics().connections == 1,
            "broker discarded an idle channel without demand for another connection");
        second.register_worker(b);
        require(owner.status().workers == 2, "persistent worker channels blocked a new status client");
        auto session = owner.open_owner("saturated");
        auto lease = owner.acquire(session, task("generate"));
        require(bool(lease), "persistent workers blocked owner submission");
        auto& worker = lease->worker_instance == a.instance ? first : second;
        require(worker.begin(*lease, lease->owner_identity), "worker could not reconnect to start its lease");
        worker.renew(*lease); worker.finish(*lease);
        require(first.heartbeat(a.instance, a.capacity_revision) && second.heartbeat(b.instance, b.capacity_revision) &&
            owner.status().workers == 2, "connection rotation lost a worker registration");
        auto snapshots = [&]
        {
            for (unsigned i = 0; i < 8; ++i)
            {
                BrokerClient status(endpoint, owner_tls, 1);
                require(!status.epoch().empty() && status.status().workers == 2,
                    "a competing status query could not finish on the bounded broker");
            }
        };
        auto competing = std::async(std::launch::async, snapshots);
        snapshots(); competing.get();
    }
}
void control_faults(BrokerOptions options, TlsOptions const& client_tls)
{
    using Clock = std::chrono::steady_clock;
    {
        Listener listener({"127.0.0.1", 0}, options.tls); BrokerClient client(listener.endpoint(), client_tls);
        auto epoch = random_token();
        auto peer = std::async(std::launch::async, [&]
        {
            Writer reply; reply.string(epoch);
            auto warm = pool_test::accept_peer(listener, 1000);
            require(warm && warm.receive().type == Message::Control, "missing initial epoch query");
            warm.send(Message::Reply, reply.data());
            require(warm.receive().type == Message::Control, "missing reused epoch query");
            warm.close();
            auto fresh = pool_test::accept_peer(listener, 1000);
            require(fresh && fresh.receive().type == Message::Control, "read-only query did not reconnect");
            fresh.send(Message::Reply, reply.data());
        });
        require(client.epoch() == epoch && client.epoch() == epoch, "read-only query lost a reclaimed control channel");
        peer.get();
    }
    {
        options.idle_ms = 20;
        RunningBroker running(options); BrokerClient client(running.server.endpoint(), client_tls);
        auto session = client.open_owner("idle-reconnect");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        require(client.generation_hint(session, task("probe")) == 0 && client.metrics().connections == 2,
            "closed idle channel did not reconnect before sending a new request");
    }
    {
        Listener listener({"127.0.0.1", 0}, options.tls); BrokerClient client(listener.endpoint(), client_tls);
        std::promise<void> received, release; auto ready = received.get_future(), released = release.get_future();
        auto peer = std::async(std::launch::async, [&]
        {
            auto stalled = pool_test::accept_peer(listener, 1000); require(stalled && stalled.receive().type == Message::Control, "stalled control request missing");
            received.set_value();
            auto healthy = pool_test::accept_peer(listener, 1000); require(healthy && healthy.receive().type == Message::Control, "independent control request missing");
            Writer response; response.string("independent"); response.string(random_token()); response.string(random_token()); response.u64(1);
            healthy.send(Message::Reply, response.data()); released.wait();
        });
        auto stalled = std::async(std::launch::async, [&]
        { transient_rejects([&] { client.with_deadline(Clock::now() + std::chrono::milliseconds(200)).open_owner("stalled"); }); });
        ready.wait();
        auto independent = client.open_owner("independent");
        require(independent.owner_id == "independent", "stalled request blocked another control channel");
        stalled.get(); release.set_value(); peer.get();
        require(client.metrics().connections == 2 && client.metrics().requests == 2,
            "failed non-idempotent control request was replayed");
    }
    {
        Listener listener({"127.0.0.1", 0}, options.tls); BrokerClient client(listener.endpoint(), client_tls);
        std::promise<void> full, release; auto ready = full.get_future(), released = release.get_future();
        auto peer = std::async(std::launch::async, [&]
        {
            std::vector<Channel> channels;
            for (unsigned i = 0; i < control_channel_limit; ++i)
            {
                channels.push_back(pool_test::accept_peer(listener, 1000));
                require(channels.back() && channels.back().receive().type == Message::Control, "bounded control request missing");
            }
            full.set_value(); released.wait();
        });
        std::vector<std::future<void>> calls;
        for (unsigned i = 0; i < control_channel_limit; ++i) calls.push_back(std::async(std::launch::async, [&]
        { rejects([&] { client.open_owner("bounded"); }); }));
        ready.wait();
        transient_rejects([&] { client.with_deadline(Clock::now() + std::chrono::milliseconds(30)).open_owner("excess"); });
        require(client.metrics().connections == control_channel_limit, "control pool exceeded its connection budget");
        release.set_value(); peer.get(); for (auto& call : calls) call.get();
    }
}
void stale_delivery(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    worker.register_worker(offer("stale-delivery", 49505)); auto session = owner.open_owner("stale-delivery");
    auto stale = [&](Lease const& lease)
    {
        try { owner.delivered(lease, {1000000, 32, 1024}); } catch (StaleDelivery const&) { return true; }
        return false;
    };
    auto duplicate = [&](Lease const& lease)
    {
        permanent_rejects([&] { owner.delivered(lease, {1000000, 32, 1024}); },
            "compute broker: invalid or repeated delivery observation");
    };
    auto grant = owner.acquire(session, task("stale"));
    require(grant && worker.begin(*grant, grant->owner_identity), "stale delivery task did not begin");
    owner.open_owner("stale-delivery");
    require(stale(*grant), "fenced delivery was indistinguishable from a transient broker outage");
    worker.finish(*grant);

    session = owner.open_owner("worker-handoff");
    auto finished = owner.acquire(session, task("completed", 1));
    require(finished && worker.begin(*finished, finished->owner_identity), "handoff task did not begin");
    worker.finish(*finished);
    auto unfinished = owner.acquire(session, task("unfinished", 2));
    require(unfinished && worker.begin(*unfinished, unfinished->owner_identity), "unfinished handoff task did not begin");
    worker.unregister_worker(finished->worker_instance);
    auto replacement = offer("replacement", 49505);
    worker.register_worker(replacement);
    auto altered = *finished; altered.worker_instance = replacement.instance;
    rejects([&] { owner.delivered(altered, {1000000, 32, 1024}); });
    rejects([&] { worker.delivered(*finished, {1000000, 32, 1024}); });
    require(stale(*unfinished), "unfinished lease survived worker departure");
    owner.delivered(*finished, {1000000, 32, 1024}, std::string(64, 'd'));
    duplicate(*finished);

    auto early = owner.acquire(session, task("early-receipt", 3));
    require(early && worker.begin(*early, early->owner_identity), "early receipt task did not begin");
    owner.delivered(*early, {1000000, 32, 1024}); worker.finish(*early);
    duplicate(*early);
    auto rejected = owner.acquire(session, task("rejected", 4));
    require(rejected && rejected->worker_instance == replacement.instance && worker.begin(*rejected, rejected->owner_identity),
        "replacement did not receive its own lease");
    worker.reject(*rejected, FailureCode::UnsupportedResources);
    auto cancelled = owner.acquire(session, task("cancelled", 5));
    require(bool(cancelled), "unstarted cancellation grant missing");
    owner.cancel(session, cancelled->task.task_id, cancelled->task.attempt);
    require(stale(*rejected) && stale(*cancelled), "unfinished results were accepted from a registered worker");
    worker.unregister_worker(replacement.instance);
    require(stale(*rejected) && stale(*cancelled), "unfinished results were accepted after worker departure");
}
void compact_heartbeat(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    options.worker_ms = 160;
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto advertised = offer("heartbeat-original", 49506);
    for (uint8_t k = 18; k <= 28; k += 2)
        for (uint8_t strength = 2; pos2gpu::supported_plot_strength(k, strength); ++strength)
        { auto value = profile(Kind::GenerateCpu); value.k = k; value.strength = strength; advertised.generation_profiles.push_back(value); }
    require(!worker.heartbeat(advertised.instance, 1), "unknown heartbeat registered a worker implicitly");
    worker.register_worker(advertised); auto before = worker.metrics();
    for (unsigned i = 0; i < 6; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        require(worker.heartbeat(advertised.instance, advertised.capacity_revision), "current heartbeat did not preserve worker liveness");
    }
    auto after = worker.metrics();
    require(after.request_bytes - before.request_bytes < before.request_bytes,
        "compact heartbeats resent the resource profile table");
    require(!worker.heartbeat(advertised.instance, 2), "heartbeat revision mismatch was accepted");
    auto session = owner.open_owner("heartbeat");
    auto lease = owner.acquire(session, task("live")); require(bool(lease), "live compact-heartbeat worker was unavailable");
    owner.cancel(session, lease->task.task_id, lease->task.attempt);
    // A different process using the certificate cannot replace or refresh this instance.
    auto replacement = advertised; replacement.instance = "heartbeat-replacement";
    bool conflict = false;
    try { worker.register_worker(replacement); } catch (WorkerRegistrationConflict const&) { conflict = true; }
    require(conflict, "a live worker registration must identify a conflicting replacement");
    for (unsigned i = 0; i < 6; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        require(!worker.heartbeat("heartbeat-replacement", 1), "another instance refreshed the worker registration");
    }
    require(!worker.heartbeat(advertised.instance, 1), "expired worker was revived by a heartbeat");
    advertised.instance = "heartbeat-replacement"; worker.register_worker(advertised);
    for (unsigned i = 0; i < 6; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        require(!worker.heartbeat("heartbeat-original", 1), "old process refreshed its replacement instance");
    }
    require(!worker.heartbeat(advertised.instance, 1), "old process kept its replacement alive");
    worker.register_worker(advertised);
    require(worker.heartbeat(advertised.instance, 1), "full registration did not restore expired worker liveness");
}
void queued_expiry(BrokerOptions options, TlsOptions const& owner_tls,
                   TlsOptions const& other_tls, TlsOptions const& worker_tls)
{
    {
        RunningBroker running(options); auto endpoint = running.server.endpoint();
        BrokerClient abandoned(endpoint, owner_tls), live(endpoint, other_tls), worker(endpoint, worker_tls);
        auto lost = abandoned.open_owner("abandoned-queue"), active = live.open_owner("active-queue");
        auto missing = task("expired-request"), waiting = task("polled-request");
        require(!abandoned.acquire(lost, missing), "unregistered worker received a task");
        rejects([&] { abandoned.with_deadline(std::chrono::steady_clock::now()).cancel(lost, missing.task_id, 1); });
        require(!live.acquire(active, waiting), "unregistered worker received a live task");
        auto same_owner = task("same-owner-expired", 2);
        require(!live.acquire(active, same_owner), "unregistered worker received a second task");
        auto const until = std::chrono::steady_clock::now() + std::chrono::milliseconds(options.lease_ms * 2);
        do
        {
            require(!live.acquire(active, waiting), "unregistered worker received a polled task");
            std::this_thread::sleep_for(std::chrono::milliseconds(options.lease_ms / 4));
        } while (std::chrono::steady_clock::now() < until);
        rejects([&] { (void)abandoned.acquire(lost, missing); });
        rejects([&] { (void)live.acquire(active, same_owner); });
        worker.register_worker(offer("returned-worker", 49003));
        auto granted = live.acquire(active, waiting);
        require(granted && worker.begin(*granted, granted->owner_identity),
            "abandoned queued work consumed the returning worker's capacity");
        missing.attempt = 2;
        require(!abandoned.acquire(lost, missing), "queued retry bypassed the running owner's reservation");
        worker.finish(*granted);
        auto retry = abandoned.acquire(lost, missing);
        require(retry && worker.begin(*retry, retry->owner_identity), "expired queued task could not retry with a new attempt");
        rejects([&] { abandoned.cancel(lost, missing.task_id, 1); });
        worker.renew(*retry);
        worker.finish(*retry);
    }
    {
        options.max_tasks = 1;
        RunningBroker running(options);
        BrokerClient owner(running.server.endpoint(), owner_tls);
        auto session = owner.open_owner("expired-queue-capacity");
        require(!owner.acquire(session, task("abandoned")), "workerless task was granted");
        std::this_thread::sleep_for(std::chrono::milliseconds(options.lease_ms + 100));
        require(!owner.acquire(session, task("fresh", 2)), "workerless replacement task was granted");
        rejects([&] { (void)owner.acquire(session, task("abandoned")); });
    }
}
void codec_start_deadline(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    using namespace std::chrono_literals;
    options.lease_ms = 10000;
    RunningBroker running(options);
    BrokerClient owner(running.server.endpoint(), owner_tls), worker(running.server.endpoint(), worker_tls);
    auto session = owner.open_owner("codec-deadline");
    worker.register_worker(offer("one-slot", 49003));
    auto first = pack_task("unclaimed"), second = pack_task("queued", 2);
    auto until = std::chrono::steady_clock::now() + 500ms;
    auto timed = owner.with_deadline(until);
    auto unclaimed = timed.acquire(session, first);
    require(unclaimed && !timed.acquire(session, second), "codec requests did not occupy and queue for one slot");
    auto generate = task("next-member", 3);
    require(!owner.acquire(session, generate), "generation bypassed a live codec grant");
    std::this_thread::sleep_until(until + 100ms);
    auto available = owner.acquire(session, generate);
    require(available && !worker.begin(*unclaimed, unclaimed->owner_identity) &&
        worker.begin(*available, available->owner_identity), "abandoned codec requests blocked the next member");
    worker.finish(*available);
    ++first.attempt;
    until = std::chrono::steady_clock::now() + 500ms;
    auto retry = owner.with_deadline(until).acquire(session, first);
    require(retry && worker.begin(*retry, retry->owner_identity), "fresh codec attempt inherited an expired start deadline");
    std::this_thread::sleep_until(until + 100ms);
    require(!owner.acquire(session, task("while-running", 4)), "codec start deadline released a running worker");
    worker.renew(*retry); worker.finish(*retry);
}
void replaced_owner(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    RunningBroker running(options); auto endpoint = running.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto offered = offer("owner-reconnect", 44001); offered.capacity.slots = 2;
    worker.register_worker(offered);
    auto previous = owner.open_owner("returning"), other = owner.open_owner("waiting");
    auto busy = owner.acquire(previous, task("running"));
    auto pending = owner.acquire(previous, task("pending", 2));
    require(busy && pending && worker.begin(*busy, busy->owner_identity) && !owner.acquire(other, task("waiting")),
        "owner reconnect fixture did not reserve both worker slots");
    auto current = owner.open_owner("returning");
    auto page = owner.status();
    require(page.cancelled == 1 && page.granted == 1 && !page.queued && !worker.begin(*pending, pending->owner_identity),
        "replacing a session kept an unstarted grant or released a running lease");
    require(!owner.acquire(current, task("running")), "returning owner reused a running reservation");
    worker.finish(*busy);
    auto next = owner.acquire(current, task("running"));
    require(next && worker.begin(*next, next->owner_identity), "returning owner did not regain the finished slot");
    worker.finish(*next);
}
void automatic_lifecycle(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    options.max_owners = 1; options.lease_ms = 500;
    RunningBroker running(options);
    BrokerClient owner(running.server.endpoint(), owner_tls), worker(running.server.endpoint(), worker_tls);
    auto first = owner.open_owner("automatic-first", true);
    owner.close_owner(first);
    auto abandoned = owner.open_owner("automatic-abandoned", true);
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    auto current = owner.open_owner("automatic-current", true);
    rejects([&] { owner.close_owner(abandoned); });
    worker.register_worker(offer("departing", 44001));
    auto granted = owner.acquire(current, task("departing-task"));
    require(granted && worker.begin(*granted, granted->owner_identity), "departing worker task was not running");
    worker.unregister_worker("unrelated-instance");
    worker.renew(*granted); // A stale shutdown must not revoke a newer process.
    worker.unregister_worker("departing");
    require(!worker.heartbeat("departing", 1), "graceful worker departure retained registration");
    worker.register_worker(offer("replacement", 44002));
    auto next = owner.acquire(current, task("replacement-task", 2));
    require(next && next->worker_instance == "replacement", "departing worker retained capacity after shutdown");
    stale_lease_rejects([&] { worker.renew(*granted); });
    owner.close_owner(current);
    auto persistent = owner.open_owner("persistent");
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    (void)owner.generation_hint(persistent, task("hint"));
    rejects([&] { (void)owner.open_owner("new-job"); });
    auto busy = owner.acquire(persistent, task("running"));
    require(busy && worker.begin(*busy, busy->owner_identity), "named owner never started its task");
    for (int i = 0; i < 3; ++i)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        worker.renew(*busy);
    }
    rejects([&] { (void)owner.open_owner("new-job"); });
    worker.finish(*busy);
    rejects([&] { (void)owner.open_owner("new-job"); }); // Delivery can still arrive.
    std::this_thread::sleep_for(std::chrono::milliseconds(650));
    auto replacement = owner.open_owner("new-job");
    rejects([&] { owner.close_owner(persistent); });
    (void)owner.generation_hint(replacement, task("hint"));
}
void restart(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    OwnerSession session; Lease lease;
    {
        RunningBroker running(options); options.listen = running.server.endpoint();
        BrokerClient owner(options.listen, owner_tls), worker(options.listen, worker_tls);
        worker.register_worker(offer("before-restart", 44001)); session = owner.open_owner("restart");
        auto granted = owner.acquire(session, task("member")); require(bool(granted), "pre-restart lease missing"); lease = *granted;
        require(worker.begin(lease, lease.owner_identity), "pre-restart lease did not begin");
    }
    RunningBroker running(options);
    BrokerClient owner(options.listen, owner_tls), worker(options.listen, worker_tls);
    require(!worker.heartbeat("before-restart", 1), "restarted broker retained an old worker registry");
    worker.register_worker(offer("after-restart", 44001));
    bool stale_session = false;
    try { (void)owner.acquire(session, task("member")); } catch (StaleOwnerSession const&) { stale_session = true; }
    require(stale_session, "broker restart did not produce a typed stale owner session");
    permanent_rejects([&] { (void)owner.begin(lease, lease.owner_identity); });
    stale_lease_rejects([&] { (void)worker.begin(lease, lease.owner_identity); });
    auto next = owner.open_owner("restart"); auto granted = owner.acquire(next, task("member"));
    require(granted && granted->epoch != lease.epoch && worker.begin(*granted, granted->owner_identity), "restart did not fence and reconcile work");
    worker.finish(*granted);
}
void live_status(BrokerOptions options, TlsOptions const& owner_tls, TlsOptions const& worker_tls)
{
    options.max_tasks = 128; options.max_owners = 128; options.lease_ms = 10000;
    RunningBroker live(options); auto endpoint = live.server.endpoint();
    BrokerClient owner(endpoint, owner_tls), worker(endpoint, worker_tls);
    auto session = owner.open_owner("status-owner");
    require(!owner.acquire(session, task("private-task-input")), "workerless status task unexpectedly ran");
    auto page = owner.status({StatusSection::Jobs});
    require(page.queued == 1 && page.job_records.size() == 1 && page.job_records.front().waiting == WaitReason::NoWorkers,
        "workerless queue status omitted its reason");
    auto performance = [&] { return owner.status({StatusSection::Workers, 0, 1, true}).performance.value(); };
    auto offered = offer("status-worker", 9999); auto const first_epoch = worker.register_worker(offered);
    auto alternate = endpoint; alternate.server_name = "localhost";
    BrokerClient routed(alternate, worker_tls);
    require(routed.register_worker(offered) == first_epoch, "alternate route changed authenticated broker epoch");
    offered.producer_build = "source-build-a"; worker.register_worker(offered);
    offered.producer_build = "source-build-b"; worker.register_worker(offered);
    require(owner.status().worker_records.front().producer_build == offered.producer_build,
        "source provenance became a registration gate or was not retained for diagnostics");
    auto task_control = worker.with_deadline(std::chrono::steady_clock::now() + std::chrono::seconds(5));
    auto const before_reroute = worker.metrics().connections; worker.reroute(alternate);
    require(task_control.heartbeat(offered.instance, offered.capacity_revision) && worker.metrics().connections == before_reroute + 1,
        "task control copy did not follow authenticated broker route replacement");
    auto lease = owner.acquire(session, task("private-task-input")); require(bool(lease), "status fixture was not granted");
    require(!worker.retire_worker(offered.instance), "idle rotation revoked an unused granted lease");
    require(lease->broker_identity == certificate_identity(options.tls.cert_file), "lease omitted its authenticated broker authority");
    auto altered_authority = *lease; altered_authority.broker_identity = certificate_identity(owner_tls.cert_file);
    permanent_rejects([&] { worker.begin(altered_authority, altered_authority.owner_identity); });
    altered_authority = *lease; altered_authority.broker_node_id = "altered-node";
    permanent_rejects([&] { worker.begin(altered_authority, altered_authority.owner_identity); });
    auto second = task("second-status-task", 2); require(!owner.acquire(session, second), "status fixture exceeded one slot");
    auto admission = [&](OwnerSession const& observer, Task const& request)
    {
        BrokerClient::GenerationAvailability available; std::shared_ptr<GenerationRoster const> roster;
        (void)owner.generation_hint(observer, request, nullptr, &available, {}, &roster);
        require(roster && roster->complete && available.admission && available.admission->eligible == roster->routes.size(),
            "generation registration counts differed from the eligible roster");
        return *available.admission;
    };
    auto const busy = admission(session, second);
    require(busy.registered == 1 && busy.eligible == 1 && !busy.available_slots && !busy.other_owner_tasks &&
        busy.waiting[size_t(WaitReason::SlotReserved)] == 1, "an occupied worker appeared ready for a second grant");
    auto observer = owner.open_owner("other-observer", true);
    require(admission(observer, second).other_owner_tasks == 1, "another owner's reservation was invisible");
    owner.close_owner(observer);
    auto incompatible = second; incompatible.compatibility = "unrelated-format";
    auto const mismatch = admission(session, incompatible);
    require(mismatch.registered == 1 && !mismatch.eligible && mismatch.common_wait() == WaitReason::Incompatible,
        "a registered incompatible worker disappeared from the admission summary");
    require(std::string_view(wait_reason_name(mismatch.common_wait())) == "incompatible" &&
        std::string_view(wait_reason_detail(mismatch.common_wait())).find("compatible xchplot2 builds") != std::string_view::npos,
        "incompatible worker lost its stable reason or recovery instructions");
    auto mixed = mismatch;
    ++mixed.registered;
    require(mixed.common_wait() == WaitReason::None, "partial registration data supplied a common failure");
    mixed.waiting[size_t(WaitReason::HostCapacity)] = 1;
    require(mixed.common_wait() == WaitReason::None, "different resource and compatibility failures were conflated");
    mixed.waiting[size_t(WaitReason::HostCapacity)] = 0;
    mixed.eligible = 1;
    require(mixed.common_wait() == WaitReason::None, "an eligible worker was treated as incompatible");
    page = owner.status({StatusSection::Jobs}); bool found_reserved = false;
    for (auto const& job : page.job_records) found_reserved |= job.state == JobState::Queued && job.waiting == WaitReason::SlotReserved;
    require(found_reserved, "status did not identify the reserved slot");
    auto workers = owner.status(); require(workers.worker_records.size() == 1 && workers.worker_records[0].reserved == lease->task.resources &&
        workers.worker_records[0].capacity == offered.capacity && workers.worker_records[0].endpoint == offered.endpoint,
        "status confused broker reservations with registered worker capacity");
    worker.worker_admission(offered.instance, WorkerAdmission::Paused);
    auto const held = performance();
    require(held.held == 1 && !held.ready && !held.open_slots && held.offered_slots == 1 && held.reserved_slots == 1,
        "broker performance confused held or reserved slots with available capacity");
    auto const paused = admission(session, second);
    require(paused.registered == 1 && !paused.eligible && paused.waiting[size_t(WaitReason::WorkerPaused)] == 1,
        "a paused worker looked unregistered or available");
    bool awaiting_admission = false;
    require(!worker.begin(*lease, lease->owner_identity, &awaiting_admission) && awaiting_admission,
        "paused broker lost the live grant or admitted it prematurely");
    page = owner.status({StatusSection::Jobs}); bool found_paused = false;
    for (auto const& job : page.job_records) found_paused |= job.state == JobState::Queued && job.waiting == WaitReason::WorkerPaused;
    require(found_paused, "paused queue status omitted its reason");
    rejects([&] { owner.worker_admission(offered.instance, WorkerAdmission::Accepting); });
    require(worker.heartbeat(offered.instance, offered.capacity_revision, WorkerAdmission::Accepting),
        "resumed worker heartbeat lost its registration");
    require(worker.begin(*lease, lease->owner_identity, &awaiting_admission) && !awaiting_admission,
        "resumed broker did not admit existing grant");
    require(!worker.begin(*lease, lease->owner_identity, &awaiting_admission) && !awaiting_admission,
        "a consumed grant was reported as waiting for admission");
    require(!worker.retire_worker(offered.instance), "idle rotation revoked running work");
    page = owner.status({StatusSection::Jobs}); require(page.running == 1 && page.queued == 1, "live status lost running work");
    // The diagnostic wire must never expose the private lease/session keys or
    // task identifiers, even though this authenticated peer may read status.
    auto channel = Channel::connect(endpoint, owner_tls); Writer query(65536);
    query.u32(protocol_version); query.u8(15); query.u8(uint8_t(StatusSection::Jobs)); query.u64(0); query.u32(max_status_page_size);
    channel.send(Message::Control, query.data()); auto raw = channel.receive(); require(raw.type == Message::Reply, "status wire request failed");
    std::string encoded(raw.payload.begin(), raw.payload.end());
    require(encoded.find(session.token) == std::string::npos && encoded.find(lease->token) == std::string::npos &&
        encoded.find(lease->epoch) == std::string::npos && encoded.find("private-task-input") == std::string::npos,
        "status leaked private task or authorization material");
    worker.finish(*lease);
    require(!performance().members, "a worker finish was counted as a validated generation delivery");
    owner.delivered(*lease, {1000000, 16, 1024});
    rejects([&] { owner.delivered(*lease, {1000000, 16, 1024}); });
    owner.cancel(session, second.task_id, second.attempt);
    auto codec = owner.acquire(session, pack_task("status-codec", 3));
    require(codec && worker.begin(*codec, codec->owner_identity), "status codec task was not admitted");
    worker.finish(*codec); owner.delivered(*codec, {1000000, 24, 128});
    auto const totals = performance();
    require(totals.members == lease->task.work_units && totals.chunks == codec->task.chunk_count &&
        totals.output_bytes == 1152 && totals.ready == 1 && totals.open_slots == 1 && !totals.held && !totals.reserved_slots,
        "broker delivery telemetry mixed codec units, repeated an observation, or lost released capacity");
    require(admission(session, second).available_slots == 1, "a released worker still appeared occupied");
    require(worker.retire_worker(offered.instance) && owner.status().worker_records.empty(), "idle authority did not retire after reservations finished");
    require(!admission(session, second).registered, "a withdrawn worker remained visible as registered");
    auto newest = task("z-waiting-for-worker", 4);
    require(!owner.acquire(session, newest), "workerless pagination fixture unexpectedly ran");
    auto active = owner.status({StatusSection::Jobs, 0, 1});
    require(active.queued == 1 && active.next_cursor == 1 && active.job_records.size() == 1 &&
        active.job_records.front().state == JobState::Queued && active.job_records.front().waiting == WaitReason::NoWorkers,
        "a bounded broker task page hid active work behind completed tasks");
    auto history = owner.status({StatusSection::Jobs, active.next_cursor, max_status_page_size});
    require(!history.next_cursor && history.job_records.size() + 1 == active.jobs &&
        std::all_of(history.job_records.begin(), history.job_records.end(), [](auto const& job) { return job.state == JobState::Finished; }),
        "active-first pagination lost terminal history or repeated the active task");
    owner.cancel(session, newest.task_id, newest.attempt);
    for (unsigned index = 0; index < 40; ++index) owner.open_owner("paged-owner-" + std::to_string(index));
    uint64_t cursor = 0, seen = 0;
    do { auto owners = owner.status({StatusSection::Owners, cursor, 7}); require(owners.owner_records.size() <= 7, "unbounded owner status page");
        seen += owners.owner_records.size(); cursor = owners.next_cursor; } while (cursor);
    require(seen == 41, "status pagination omitted or repeated owners");
    rejects([&] { owner.status({StatusSection::Jobs, 0, max_status_page_size + 1}); });
    rejects([&] { owner.status({StatusSection::Jobs, 0, 0}); });
    require(owner.status({StatusSection::Jobs, UINT64_MAX}).job_records.empty(), "status cursor overflow was not bounded");
}
void queued_capacity_status(BrokerOptions options, TlsOptions const& first_tls, TlsOptions const& second_tls,
                            TlsOptions const& worker_tls)
{
    options.lease_ms = 10000; options.worker_ms = 1000; options.max_tasks = 64;
    RunningBroker live(options); auto endpoint = live.server.endpoint();
    BrokerClient first(endpoint, first_tls), second(endpoint, second_tls), worker(endpoint, worker_tls);
    auto a = first.open_owner("queued-capacity-a"), b = second.open_owner("queued-capacity-b");
    struct Request { BrokerClient* client; OwnerSession owner; Task task; };
    std::vector<Request> requests;
    for (uint64_t sequence = 1; sequence <= 3; ++sequence)
    {
        requests.push_back({&first, a, task("a-" + std::to_string(sequence), sequence)});
        requests.push_back({&second, b, task("b-" + std::to_string(sequence), sequence)});
    }
    for (auto const& request : requests)
        require(!request.client->acquire(request.owner, request.task), "workerless queue unexpectedly received a grant");
    auto advertised = offer("queued-capacity-worker", 49509); advertised.capacity = {3, 3, 3072, 0};
    worker.register_worker(advertised);
    auto check_status = [&]
    {
        auto page = first.status();
        require(page.worker_records.size() == 1 && page.worker_records.front().reserved == advertised.capacity,
            "scheduling a queued wave lost or exceeded the worker's reservations");
        auto owners = first.status({StatusSection::Owners});
        uint64_t queued = 0, granted = 0, running = 0, cancelled = 0;
        for (auto const& owner : owners.owner_records)
        { queued += owner.queued; granted += owner.granted; running += owner.running; cancelled += owner.cancelled; }
        require(owners.owner_records.size() == 2 && queued == page.queued && granted == page.granted &&
            running == page.running && cancelled == page.cancelled,
            "owner status counters disagree with live reservations");
        return page;
    };
    auto page = check_status();
    require(page.granted == 3 && page.queued == 3, "one scheduling pass overcommitted a queued wave");
    std::vector<std::pair<Request const*, Lease>> running;
    for (auto const& request : requests)
        if (auto grant = request.client->acquire(request.owner, request.task))
        {
            require(worker.begin(*grant, grant->owner_identity), "queued wave grant did not begin");
            running.emplace_back(&request, *grant);
        }
    require(running.size() == 3, "queued wave did not fill the advertised capacity");
    auto const& [request, cancelled] = running.front();
    request->client->cancel(request->owner, request->task.task_id, request->task.attempt);
    page = check_status();
    require(page.cancelled == 1 && page.running == 2 && page.queued == 3,
        "cancelled running work released capacity before worker acknowledgement");
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    advertised.instance = "queued-capacity-replacement"; worker.register_worker(advertised);
    page = check_status();
    require(page.cancelled == 1 && page.running == 2 && page.queued == 3,
        "a replacement worker escaped the old incarnation's live reservations");
    worker.finish(cancelled); page = check_status();
    require(!page.cancelled && page.running == 2 && page.granted == 1 && page.queued == 2,
        "worker acknowledgement did not replenish exactly the released reservation");
    auto jobs = first.status({StatusSection::Jobs});
    for (auto const& job : jobs.job_records)
        if (job.state == JobState::Granted)
            require(job.worker_instance == advertised.instance, "new grant reused a departed worker incarnation");
    auto const closed = running.back().first;
    closed->client->close_owner(closed->owner);
    auto owners = first.status({StatusSection::Owners}); jobs = first.status({StatusSection::Jobs});
    auto const survivor = closed->owner.owner_id == a.owner_id ? b.owner_id : a.owner_id;
    require(owners.owner_records.size() == 1 && owners.owner_records.front().owner_id == survivor,
        "closed owner retained live diagnostic counters");
    std::array<uint64_t, 4> counts{}; bool fenced = false;
    for (auto const& job : jobs.job_records)
    {
        if (job.owner_id == survivor)
        { counts[0] += job.state == JobState::Queued; counts[1] += job.state == JobState::Granted;
          counts[2] += job.state == JobState::Running; counts[3] += job.state == JobState::Cancelled; }
        if (job.owner_id == closed->owner.owner_id && job.state == JobState::Cancelled) fenced = true;
    }
    auto const& owner = owners.owner_records.front();
    require(fenced && owner.queued == counts[0] && owner.granted == counts[1] && owner.running == counts[2] && owner.cancelled == counts[3],
        "closed-owner reservations leaked into the surviving owner's status counters");
}
} // namespace
int main() try
{
    codecs(); Directory directory;
    auto ca = issue(directory.path, "ca"); auto broker_id = issue(directory.path, "broker", &ca);
    auto a = issue(directory.path, "owner-a", &ca), b = issue(directory.path, "owner-b", &ca);
    auto wa = issue(directory.path, "worker-a", &ca), wb = issue(directory.path, "worker-b", &ca);
    auto rogue_ca = issue(directory.path, "rogue-ca"), rogue = issue(directory.path, "rogue", &rogue_ca);
    auto cn = issue(directory.path, "localhost", &ca, false);
    auto broker_tls = tls(ca, broker_id), a_tls = tls(ca, a), b_tls = tls(ca, b);
    transport(broker_tls, a_tls, tls(ca, rogue), certificate_identity(broker_tls.cert_file));
    cn_only(tls(ca, cn), a_tls);
    task_deadlines(broker_tls, a_tls);
    older_generation_hints(broker_tls, a_tls);
    BrokerOptions options; options.listen = {"127.0.0.1", 0}; options.tls = broker_tls;
    options.lease_ms = 800; options.worker_ms = 3000; options.max_tasks = 4;
    {
        BrokerServer server(options);
        permanent_rejects([&] { server.serve_until([]() -> bool { throw std::runtime_error("handler failed"); }, {}); },
            "handler failed");
        permanent_rejects([&] { server.serve_until([] { return false; }, [] { throw std::runtime_error("startup failed"); }); },
            "startup failed");
    }
    broker(options, a_tls, b_tls, tls(ca, wa), tls(ca, wb));
    shared_host(options, tls(ca, wa), tls(ca, wb));
    selection(options, a_tls, tls(ca, wa), tls(ca, wb));
    concrete_resources(options, a_tls, tls(ca, wa));
    publication_route(options, a_tls, tls(ca, wa), tls(ca, wb));
    codec_window_limits(options, a_tls, tls(ca, wa), tls(ca, wb));
    retry_eligibility(options, a_tls, tls(ca, wa), tls(ca, wb));
    queued_eligibility(options, a_tls, tls(ca, wa), tls(ca, wb));
    automatic_generation_cpus(options, a_tls, tls(ca, wa), tls(ca, wb));
    capacity_refresh(options, a_tls, tls(ca, wa));
    adaptive_generation_capacity(options, a_tls, tls(ca, wa));
    worker_route_change(options, a_tls, tls(ca, wa));
    listen_interfaces(options, a_tls);
    mixed_backend_selection(options, a_tls, tls(ca, wa));
    mixed_generation_slots(options, a_tls, tls(ca, wa));
    batched_profiles(options, a_tls, tls(ca, wa));
    packed_route_widths(options, a_tls, tls(ca, wa), tls(ca, wb));
    independent_members(options, a_tls, tls(ca, wa), tls(ca, wb));
    parallel_generation_tail(options, a_tls, tls(ca, wa), tls(ca, wb), b_tls);
    other_owner_generation_release(options, a_tls, tls(ca, wa), tls(ca, wb));
    generation_pending_delivery(options, a_tls, tls(ca, wa), tls(ca, wb), b_tls);
    declined_generation_transfer(options, a_tls, tls(ca, wa), tls(ca, wb), b_tls);
    packed_transfer_prices(options, a_tls, tls(ca, wa), tls(ca, wb));
    first_finite_fresh_route(options, a_tls, tls(ca, wa), tls(ca, wb));
    finite_generation(options, a_tls, tls(ca, wa), tls(ca, wb));
    finite_packed_queue_route(options, a_tls, tls(ca, wa), tls(ca, wb));
    queued_packed_singleton_finish(options, a_tls, b_tls, tls(ca, wa));
    successful_packed_transfer_quote(options, a_tls, tls(ca, wa), tls(ca, wb));
    finite_packed_service_estimate(options, a_tls, tls(ca, wa), tls(ca, wb));
    measured_singleton_before_unpriced_batch(options, a_tls, tls(ca, wa), tls(ca, wb), true);
    measured_singleton_before_unpriced_batch(options, a_tls, tls(ca, wa), tls(ca, wb), false);
    dated_finite_generation(options, a_tls, tls(ca, wa), tls(ca, wb));
    generation_output_selection(options, a_tls, tls(ca, wa), tls(ca, wb));
    weighted_shares(options, a_tls, b_tls, tls(ca, wa));
    weighted_shares(options, a_tls, b_tls, tls(ca, wa), 3);
    idle_lending_fairness(options, a_tls, b_tls, tls(ca, wa));
    brief_idle_preserves_debt(options, a_tls, b_tls, tls(ca, wa));
    persistent_control(options, a_tls, tls(ca, wa));
    saturated_control(options, a_tls, tls(ca, wa), tls(ca, wb));
    control_faults(options, a_tls);
    stale_delivery(options, a_tls, tls(ca, wa));
    compact_heartbeat(options, a_tls, tls(ca, wa));
    queued_expiry(options, a_tls, b_tls, tls(ca, wa));
    codec_start_deadline(options, a_tls, tls(ca, wa));
    replaced_owner(options, a_tls, tls(ca, wa));
    automatic_lifecycle(options, a_tls, tls(ca, wa));
    restart(options, a_tls, tls(ca, wa));
    live_status(options, a_tls, tls(ca, wa));
    queued_capacity_status(options, a_tls, b_tls, tls(ca, wa));
    std::cout << "network pool transport, authentication, fairness, fencing, and recovery tests passed\n"; return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
