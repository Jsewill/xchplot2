#include "host/ComputeNetwork.hpp"
#include "host/ComputeIdentity.hpp"
#include "host/ComputeAddress.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include "host/GroupFile.hpp"
#ifdef interface
#undef interface
#endif
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <net/if.h>
#include <ifaddrs.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fcntl.h>
#endif
#include <openssl/err.h>
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace group_grow::pool
{
namespace
{
constexpr std::string_view pairing_protocol = "xchplot2-pair/1";
constexpr std::string_view worker_protocol = "xchplot2-work/1";
constexpr std::string_view timed_generation_protocol = "xchplot2-generation-time/1";
bool protocol_selected(SSL* ssl, std::string_view name)
{
    unsigned char const* selected = nullptr; unsigned size = 0;
    SSL_get0_alpn_selected(ssl, &selected, &size);
    return size == name.size() && std::equal(name.begin(), name.end(), selected);
}
constexpr auto worker_protocols = []
{
    std::array<unsigned char, 2 + worker_protocol.size() + timed_generation_protocol.size()> list{};
    auto at = list.begin();
    for (auto name : {worker_protocol, timed_generation_protocol})
    {
        *at++ = static_cast<unsigned char>(name.size());
        at = std::copy(name.begin(), name.end(), at);
    }
    return list;
}();
void require(bool condition, char const* message)
{ if (!condition) throw std::runtime_error(message); }
void transport_require(bool condition, char const* message)
{ if (!condition) throw TransientTransport(message); }
#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle invalid_socket = INVALID_SOCKET;
using PollFd = WSAPOLLFD;
using AddressSize = int;
int socket_error() { return ::WSAGetLastError(); }
bool interrupted(int error) { return error == WSAEINTR; }
bool retry_socket(int error) { return error == WSAEWOULDBLOCK || error == WSAEINTR || error == WSAEINPROGRESS; }
void clear_socket_error() { ::WSASetLastError(0); errno = 0; }
void close_socket(SocketHandle socket) { ::closesocket(socket); }
int poll_sockets(PollFd* items, size_t count, int timeout)
{ if (!count) return 0; return ::WSAPoll(items, ULONG(count), timeout); }
void initialize_sockets()
{
    struct Winsock
    {
        Winsock() { WSADATA data{}; require(::WSAStartup(MAKEWORD(2, 2), &data) == 0, "cannot initialize Windows network sockets"); }
        ~Winsock() { ::WSACleanup(); }
    };
    static Winsock state;
}
#else
using SocketHandle = int;
constexpr SocketHandle invalid_socket = -1;
using PollFd = pollfd;
using AddressSize = socklen_t;
int socket_error() { return errno; }
bool interrupted(int error) { return error == EINTR; }
bool retry_socket(int error) { return error == EAGAIN || error == EWOULDBLOCK || error == EINTR || error == EINPROGRESS; }
void clear_socket_error() { errno = 0; }
void close_socket(SocketHandle socket) { ::close(socket); }
int poll_sockets(PollFd* items, size_t count, int timeout) { return ::poll(items, count, timeout); }
void initialize_sockets() {}
#endif
bool transient_errno(int error)
{
    switch (error)
    {
#ifdef _WIN32
    case WSAEWOULDBLOCK: case WSAECONNABORTED: case WSAECONNREFUSED: case WSAECONNRESET:
    case WSAEHOSTDOWN: case WSAEHOSTUNREACH: case WSAENETDOWN: case WSAENETRESET:
    case WSAENETUNREACH: case WSAENOBUFS: case WSAETIMEDOUT: case WSAEMFILE:
    case WSAENOTCONN: case WSAESHUTDOWN: return true;
#else
    case EAGAIN: case ECONNABORTED: case ECONNREFUSED: case ECONNRESET:
    case EHOSTDOWN: case EHOSTUNREACH: case ENETDOWN: case ENETRESET:
    case ENETUNREACH: case ENOBUFS: case EPIPE: case ETIMEDOUT:
    case EMFILE: case ENFILE: case ENOMEM: return true;
#endif
    default: return false;
    }
}
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
Deadline deadline(unsigned milliseconds)
{ return Clock::now() + std::chrono::milliseconds(milliseconds); }
Deadline operation_deadline(TlsOptions const& options)
{ return std::min(deadline(options.timeout_ms), options.deadline); }
void check_deadline(Deadline until)
{ transport_require(Clock::now() < until, "network operation timed out"); }
using Addresses = std::shared_ptr<addrinfo>;
Addresses resolve_endpoint(Endpoint const& endpoint, Deadline until)
{
    check_deadline(until);
    auto const numeric = numeric_host(endpoint.host);
    auto lookup = [host = endpoint.host, port = endpoint.port, numeric]
    {
        addrinfo hints{}; hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM;
        hints.ai_flags = AI_NUMERICSERV | (numeric ? AI_NUMERICHOST : 0);
        addrinfo* addresses = nullptr;
        int const resolved = ::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &addresses);
        if (resolved == EAI_AGAIN
#ifndef _WIN32
            || (resolved == EAI_SYSTEM && transient_errno(errno))
#endif
           ) throw TransientTransport("cannot resolve network endpoint temporarily");
        require(resolved == 0, "cannot resolve network endpoint");
        return Addresses(addresses, freeaddrinfo);
    };
    if (numeric) return lookup();

    // The system resolver may outlive the caller's deadline. Share in-flight
    // lookups, bound their total number, and never retain a caller's transport.
    using Lookup = std::shared_future<Addresses>;
    struct Resolver
    {
        std::mutex mutex;
        std::condition_variable available;
        std::map<std::pair<std::string, uint16_t>, Lookup> pending;
    };
    static auto const resolver = std::make_shared<Resolver>();
    Lookup result;
    {
        auto key = std::pair{endpoint.host, endpoint.port};
        std::unique_lock lock(resolver->mutex);
        auto& pending = resolver->pending;
        transport_require(resolver->available.wait_until(lock, until, [&] { return pending.size() < 4 || pending.contains(key); }),
            "hostname resolver is busy");
        check_deadline(until);
        if (auto found = pending.find(key); found != pending.end()) result = found->second;
        else
        {
            std::packaged_task<Addresses()> task(std::move(lookup));
            result = task.get_future().share();
            auto entry = pending.emplace(key, result).first;
            try
            {
                std::thread([state = resolver, key = std::move(key), work = std::move(task)]() mutable {
                    work();
                    { std::lock_guard lock(state->mutex); state->pending.erase(key); }
                    state->available.notify_all();
                }).detach();
            }
            catch (...) { pending.erase(entry); resolver->available.notify_all(); throw; }
        }
    }
    transport_require(result.wait_until(until) == std::future_status::ready, "hostname resolution timed out");
    return result.get();
}
SocketHandle wait_sockets(std::span<PollFd> sockets, Deadline until, bool optional)
{
    for (;;)
    {
        auto const left = std::chrono::ceil<std::chrono::milliseconds>(until - Clock::now()).count();
        if (left <= 0)
        {
            if (optional) return invalid_socket;
            throw TransientTransport("network operation timed out");
        }
        int const result = poll_sockets(sockets.data(), sockets.size(), int(std::min<int64_t>(left, INT_MAX)));
        if (result < 0 && interrupted(socket_error())) continue;
        transport_require(result >= 0, "network poll failed");
        if (!result) continue;
        for (auto const& item : sockets)
        {
            transport_require(!(item.revents & POLLNVAL), "network socket is closed");
            if (item.revents & (item.events | POLLERR | POLLHUP)) return item.fd;
        }
    }
}
bool wait_fd(SocketHandle fd, short events, Deadline until, bool optional = false)
{
    PollFd item{fd, events, 0};
    return wait_sockets({&item, 1}, until, optional) != invalid_socket;
}
void nonblocking(SocketHandle fd)
{
#ifdef _WIN32
    u_long enabled = 1; int const no_delay = 1;
    require(::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<char const*>(&no_delay), sizeof(no_delay)) == 0 &&
        ::ioctlsocket(fd, FIONBIO, &enabled) == 0 && ::SetHandleInformation(reinterpret_cast<HANDLE>(fd), HANDLE_FLAG_INHERIT, 0),
        "cannot configure network socket");
#else
    int const flags = ::fcntl(fd, F_GETFL);
    int const no_delay = 1;
    require(::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &no_delay, sizeof(no_delay)) == 0,
            "cannot configure network TCP latency");
    require(flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 &&
        ::fcntl(fd, F_SETFD, FD_CLOEXEC) == 0, "cannot configure network socket");
#endif
}
struct Socket
{
    SocketHandle value = invalid_socket;
    explicit Socket(SocketHandle fd = invalid_socket) : value(fd) {}
    Socket(Socket&& other) noexcept : value(other.release()) {}
    ~Socket() { if (value != invalid_socket) close_socket(value); }
    SocketHandle release() { auto const result = value; value = invalid_socket; return result; }
};
template<class Inspect> bool visit_interface_addresses(Inspect inspect)
{
#ifdef _WIN32
    ULONG bytes = 16384; std::vector<uint8_t> storage(bytes); ULONG result = ERROR_BUFFER_OVERFLOW;
    for (unsigned attempt = 0; attempt < 3 && result == ERROR_BUFFER_OVERFLOW; ++attempt)
    {
        if (bytes > 1048576) return false;
        storage.resize(bytes);
        result = ::GetAdaptersAddresses(AF_UNSPEC, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER,
            nullptr, reinterpret_cast<IP_ADAPTER_ADDRESSES*>(storage.data()), &bytes);
    }
    if (result != NO_ERROR) return false;
    for (auto item = reinterpret_cast<IP_ADAPTER_ADDRESSES*>(storage.data()); item; item = item->Next)
    {
        for (auto address = item->FirstUnicastAddress; address; address = address->Next)
            if (inspect(*item, address->Address.lpSockaddr)) return true;
    }
#else
    ifaddrs* interfaces = nullptr;
    if (::getifaddrs(&interfaces)) return false;
    std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> cleanup(interfaces, freeifaddrs);
    for (auto item = interfaces; item; item = item->ifa_next)
    {
        if (inspect(*item, item->ifa_addr)) return true;
    }
#endif
    return false;
}
template<class Match> bool socket_interface(SocketHandle fd, Match match, bool* local_peer = nullptr)
{
    sockaddr_storage local{}; AddressSize size = sizeof(local);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &size)) return false;
    auto normalize = [](sockaddr_storage& value)
    {
        if (value.ss_family != AF_INET6 || !IN6_IS_ADDR_V4MAPPED(&reinterpret_cast<sockaddr_in6&>(value).sin6_addr)) return;
        in_addr ipv4{}; std::memcpy(&ipv4, reinterpret_cast<sockaddr_in6&>(value).sin6_addr.s6_addr + 12, sizeof(ipv4));
        value = {}; auto& address = reinterpret_cast<sockaddr_in&>(value); address.sin_family = AF_INET; address.sin_addr = ipv4;
    };
    normalize(local);
    sockaddr_storage peer{};
    if (local_peer)
    {
        size = sizeof(peer);
        if (::getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &size)) return false;
        normalize(peer);
    }
    auto same_address = [](sockaddr_storage const& value, sockaddr const* address, auto const& item)
    {
        if (!address || address->sa_family != value.ss_family) return false;
        if (value.ss_family == AF_INET) return reinterpret_cast<sockaddr_in const&>(value).sin_addr.s_addr ==
            reinterpret_cast<sockaddr_in const*>(address)->sin_addr.s_addr;
        if (value.ss_family != AF_INET6) return false;
        auto const& ip = reinterpret_cast<sockaddr_in6 const&>(value);
        if (std::memcmp(&ip.sin6_addr, &reinterpret_cast<sockaddr_in6 const*>(address)->sin6_addr, sizeof(in6_addr))) return false;
        if (!IN6_IS_ADDR_LINKLOCAL(&ip.sin6_addr)) return true;
#ifdef _WIN32
        return ip.sin6_scope_id && ip.sin6_scope_id == item.Ipv6IfIndex;
#else
        return ip.sin6_scope_id && ip.sin6_scope_id == ::if_nametoindex(item.ifa_name);
#endif
    };
    auto inspect = [&](auto const& item, sockaddr const* address)
    {
        if (local_peer && same_address(peer, address, item)) { *local_peer = true; return true; }
        return same_address(local, address, item) && match(item, local.ss_family);
    };
    return visit_interface_addresses(inspect);
}
#ifdef _WIN32
std::string interface_alias(IP_ADAPTER_ADDRESSES const& item)
{
    std::string friendly;
    if (item.FriendlyName)
    {
        auto size = ::WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, item.FriendlyName, -1, nullptr, 0, nullptr, nullptr);
        if (size > 0 && size <= 1024)
        { friendly.resize(size_t(size)); ::WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, item.FriendlyName, -1, friendly.data(), size, nullptr, nullptr); friendly.pop_back(); }
    }
    return friendly;
}
#endif
bool allowed_interface_address(auto const& item, int family, TlsOptions const& options)
{
    auto const& names = options.listen_interfaces;
    if (names.empty() && !options.listen_lan) return true;
#ifdef _WIN32
    auto const friendly = interface_alias(item);
    bool const lan = options.listen_lan && item.OperStatus == IfOperStatusUp && !(item.Flags & IP_ADAPTER_NO_MULTICAST) &&
        item.IfType != IF_TYPE_SOFTWARE_LOOPBACK && item.IfType != IF_TYPE_PPP && item.IfType != IF_TYPE_TUNNEL;
    auto index = std::to_string(family == AF_INET6 ? item.Ipv6IfIndex : item.IfIndex);
    return lan || std::any_of(names.begin(), names.end(), [&](auto const& name)
    { return name == item.AdapterName || name == friendly || name == index || (name == "lo" && item.IfType == IF_TYPE_SOFTWARE_LOOPBACK); });
#else
    (void)family;
    bool const lan = options.listen_lan && (item.ifa_flags & IFF_UP) &&
        (item.ifa_flags & IFF_MULTICAST) && !(item.ifa_flags & (IFF_LOOPBACK | IFF_POINTOPOINT));
    return lan || std::find(names.begin(), names.end(), item.ifa_name) != names.end();
#endif
}
bool allowed_interface(SocketHandle fd, TlsOptions const& options)
{
    return (options.listen_interfaces.empty() && !options.listen_lan) || socket_interface(fd,
        [&](auto const& item, int family) { return allowed_interface_address(item, family, options); });
}
// OpenSSL's default socket BIO writes can raise SIGPIPE on Linux. Use the
// socket flag here so the library does not change the process signal policy.
int socket_bio_write(BIO* bio, char const* bytes, int count)
{
    BIO_clear_retry_flags(bio);
    auto const fd = SocketHandle(reinterpret_cast<uintptr_t>(BIO_get_data(bio)));
#ifdef _WIN32
    int const result = ::send(fd, bytes, count, 0);
#else
    int const result = int(::send(fd, bytes, size_t(count), MSG_NOSIGNAL));
#endif
    if (result < 0 && retry_socket(socket_error())) BIO_set_retry_write(bio);
    return result;
}
int socket_bio_read(BIO* bio, char* bytes, int count)
{
    BIO_clear_retry_flags(bio);
    auto const fd = SocketHandle(reinterpret_cast<uintptr_t>(BIO_get_data(bio)));
    int const result = int(::recv(fd, bytes, count, 0));
    if (result < 0 && retry_socket(socket_error())) BIO_set_retry_read(bio);
    return result;
}
long socket_bio_control(BIO* bio, int command, long, void* pointer)
{
    if (command == BIO_C_GET_FD)
    {
        int const fd = int(reinterpret_cast<uintptr_t>(BIO_get_data(bio)));
        if (pointer) *static_cast<int*>(pointer) = fd;
        return fd;
    }
    if (command == BIO_CTRL_FLUSH) return 1;
    return 0;
}
BIO_METHOD const* socket_bio_method()
{
    static std::unique_ptr<BIO_METHOD, decltype(&BIO_meth_free)> method([]
    {
        auto result = BIO_meth_new(BIO_TYPE_SOURCE_SINK | BIO_TYPE_DESCRIPTOR | BIO_get_new_index(), "pool socket");
        if (!result) return static_cast<BIO_METHOD*>(nullptr);
        if (BIO_meth_set_write(result, socket_bio_write) != 1 || BIO_meth_set_read(result, socket_bio_read) != 1 ||
            BIO_meth_set_ctrl(result, socket_bio_control) != 1)
        { BIO_meth_free(result); return static_cast<BIO_METHOD*>(nullptr); }
        return result;
    }(), BIO_meth_free);
    require(bool(method), "cannot create TLS socket transport"); return method.get();
}
void set_socket(SSL* ssl, SocketHandle fd)
{
    BIO* bio = BIO_new(socket_bio_method()); require(bio, "cannot create TLS socket transport");
    BIO_set_data(bio, reinterpret_cast<void*>(uintptr_t(fd))); BIO_set_init(bio, 1);
    SSL_set_bio(ssl, bio, bio);
}
using Context = std::shared_ptr<SSL_CTX>;
#ifdef _WIN32
std::string tls_filename(std::string const& path)
{ return file_io::path_text(pos2gpu::private_storage_path(file_io::native_path(path))); }
#else
std::string const& tls_filename(std::string const& path) { return path; }
#endif
std::unique_ptr<X509, decltype(&X509_free)> certificate_from_file(std::string const& path)
{
#ifdef _WIN32
    // OpenSSL's filename BIO uses the CRT, which omits FILE_SHARE_DELETE.
    // Supply a buffered reader so a fingerprint lookup can keep reading the
    // old certificate while an enrollment publishes its replacement.
    struct File { HANDLE value; ~File() { if (value != INVALID_HANDLE_VALUE) ::CloseHandle(value); } };
    auto const name = pos2gpu::private_storage_path(file_io::native_path(path));
    File handle{::CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr)};
    require(handle.value != INVALID_HANDLE_VALUE, "cannot read network certificate");
    static std::unique_ptr<BIO_METHOD, decltype(&BIO_meth_free)> method([]
    {
        auto result = BIO_meth_new(BIO_TYPE_SOURCE_SINK | BIO_get_new_index(), "pool certificate file");
        if (result && BIO_meth_set_read(result, [](BIO* bio, char* data, int size)
            { DWORD count = 0; return ::ReadFile(BIO_get_data(bio), data, DWORD(size), &count, nullptr) ? int(count) : -1; }) == 1 &&
            BIO_meth_set_ctrl(result, [](BIO*, int command, long, void*) -> long { return command == BIO_CTRL_FLUSH; }) == 1)
            return result;
        BIO_meth_free(result); return static_cast<BIO_METHOD*>(nullptr);
    }(), BIO_meth_free);
    std::unique_ptr<BIO, decltype(&BIO_free_all)> file(BIO_new(BIO_f_buffer()), BIO_free_all);
    std::unique_ptr<BIO, decltype(&BIO_free)> input(method ? BIO_new(method.get()) : nullptr, BIO_free);
    require(file && input, "cannot read network certificate");
    BIO_set_data(input.get(), handle.value); BIO_set_init(input.get(), 1); BIO_push(file.get(), input.release());
#else
    std::unique_ptr<BIO, decltype(&BIO_free)> file(BIO_new_file(path.c_str(), "r"), BIO_free);
    require(bool(file), "cannot read network certificate");
#endif
    return {PEM_read_bio_X509(file.get(), nullptr, nullptr, nullptr), X509_free};
}
Context context(TlsOptions const& options, bool server, bool applicant = false)
{
    require(applicant || (!options.ca_file.empty() && !options.cert_file.empty() && !options.key_file.empty()),
            "network TLS requires CA, certificate, and private-key files");
    validate_transport_limits(options.timeout_ms, options.max_frame_bytes);
    Context result(SSL_CTX_new(TLS_method()), SSL_CTX_free);
    require(bool(result), "cannot create TLS context");
    require(SSL_CTX_set_min_proto_version(result.get(), TLS1_3_VERSION) == 1,
            "cannot require TLS 1.3");
    SSL_CTX_set_verify(result.get(), SSL_VERIFY_PEER |
        (server ? SSL_VERIFY_FAIL_IF_NO_PEER_CERT : 0), nullptr);
    SSL_CTX_set_verify_depth(result.get(), 4);
    SSL_CTX_set_max_cert_list(result.get(), 65536);
    SSL_CTX_set_options(result.get(), SSL_OP_NO_COMPRESSION | SSL_OP_NO_RENEGOTIATION);
    SSL_CTX_set_session_cache_mode(result.get(), SSL_SESS_CACHE_OFF);
    if (applicant)
    {
        std::string protocol(1, char(pairing_protocol.size())); protocol += pairing_protocol;
        require(SSL_CTX_set_alpn_protos(result.get(), reinterpret_cast<unsigned char const*>(protocol.data()), unsigned(protocol.size())) == 0,
            "cannot offer pool pairing");
        // This fresh context is exclusively for enrollment. Validate the
        // broker's complete chain with its presented root, then pin that root
        // and its pool-specific SAN before any application bytes are sent.
        SSL_CTX_set_cert_verify_callback(result.get(), [](X509_STORE_CTX* store, void*) -> int
        {
            auto chain = X509_STORE_CTX_get0_untrusted(store);
            int count = chain ? sk_X509_num(chain) : 0;
            auto root = count >= 2 && count <= 5 ? sk_X509_value(chain, count - 1) : nullptr;
            if (!root || X509_check_ca(root) <= 0 || X509_self_signed(root, 1) != 1 ||
                X509_STORE_add_cert(X509_STORE_CTX_get0_store(store), root) != 1)
            { X509_STORE_CTX_set_error(store, X509_V_ERR_CERT_REJECTED); return 0; }
            return X509_verify_cert(store);
        }, nullptr);
        return result;
    }
    if (server && options.pairing_listener)
    {
        require(!options.membership_directory.empty() && !options.worker_task_timeout_ms, "pairing requires an enrolled broker listener");
        require(SSL_CTX_set_num_tickets(result.get(), 0) == 1, "cannot disable pairing session tickets");
        SSL_CTX_set_alpn_select_cb(result.get(), [](SSL* ssl, unsigned char const** out, unsigned char* length,
            unsigned char const* offered, unsigned size, void*) -> int
        {
            if (size != pairing_protocol.size() + 1 || offered[0] != pairing_protocol.size() ||
                !std::equal(pairing_protocol.begin(), pairing_protocol.end(), offered + 1)) return SSL_TLSEXT_ERR_NOACK;
            SSL_set_verify(ssl, SSL_VERIFY_NONE, nullptr);
            *out = offered + 1; *length = offered[0]; return SSL_TLSEXT_ERR_OK;
        }, nullptr);
    }
    else if (options.worker_task_timeout_ms)
    {
        if (server) SSL_CTX_set_alpn_select_cb(result.get(),
            [](SSL*, unsigned char const** out, unsigned char* length, unsigned char const* offered,
               unsigned int size, void*)
            {
                unsigned char* selected = nullptr;
                if (SSL_select_next_proto(&selected, length, worker_protocols.data(),
                    worker_protocols.size(), offered, size) != OPENSSL_NPN_NEGOTIATED)
                    return SSL_TLSEXT_ERR_NOACK;
                *out = selected; return SSL_TLSEXT_ERR_OK;
            }, nullptr);
        else require(SSL_CTX_set_alpn_protos(result.get(), worker_protocols.data(),
            worker_protocols.size()) == 0, "cannot offer worker protocols");
    }
    require(SSL_CTX_load_verify_locations(result.get(), tls_filename(options.ca_file).c_str(), nullptr) == 1,
            "cannot load network TLS CA");
    require((load_bundled_tls_identity(options, result.get()) ||
        (SSL_CTX_use_certificate_chain_file(result.get(), tls_filename(options.cert_file).c_str()) == 1 &&
         SSL_CTX_use_PrivateKey_file(result.get(), tls_filename(options.key_file).c_str(), SSL_FILETYPE_PEM) == 1)) &&
        SSL_CTX_check_private_key(result.get()) == 1, "cannot load matching network TLS certificate and key");
    if (server && options.pairing_listener)
    {
        auto ca = certificate_from_file(options.ca_file);
        require(SSL_CTX_add1_chain_cert(result.get(), ca.get()) == 1, "cannot provide the public pairing authority");
    }
    return result;
}
std::string hex(std::span<unsigned char const> bytes)
{
    static constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(bytes.size() * 2);
    for (auto value : bytes) { result.push_back(digits[value >> 4]); result.push_back(digits[value & 15]); }
    return result;
}
std::string fingerprint(X509* certificate)
{
    require(certificate, "network peer has no certificate");
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned bytes = 0;
    require(X509_digest(certificate, EVP_sha256(), digest.data(), &bytes) == 1,
            "cannot identify network certificate");
    return hex(std::span(digest).first(bytes));
}
std::string node_identity(X509* certificate)
{
    require(certificate, "network peer has no certificate");
    auto name = X509_get_subject_name(certificate); auto index = X509_NAME_get_index_by_NID(name, NID_commonName, -1);
    if (index < 0 || X509_NAME_get_index_by_NID(name, NID_commonName, index) >= 0) return {};
    auto value = X509_NAME_ENTRY_get_data(X509_NAME_get_entry(name, index));
    auto data = ASN1_STRING_get0_data(value); auto size = ASN1_STRING_length(value);
    if (size != 32) return {};
    std::string node(reinterpret_cast<char const*>(data), size_t(size));
    if (node.find_first_not_of("0123456789abcdef") != node.npos) return {};
    auto host = "xchplot2-" + node + ".local";
    if (X509_check_host(certificate, host.c_str(), host.size(), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT, nullptr) != 1) return {};
    return node;
}
[[noreturn]] void ssl_failure(SSL* ssl, int result, int error, int socket_error)
{
    require(SSL_get_verify_result(ssl) == X509_V_OK, "network certificate verification failed");
    if (error == SSL_ERROR_ZERO_RETURN)
        throw TransientTransport("authenticated network connection failed or closed");
    if (error == SSL_ERROR_SSL || error == SSL_ERROR_SYSCALL)
    {
        // OpenSSL 3 reports an unauthenticated TCP EOF through its SSL error
        // queue. Explicit TLS alerts and other protocol errors stay permanent.
        bool eof = false, system = false, other = false;
        while (auto const code = ERR_get_error())
        {
            if (ERR_GET_LIB(code) == ERR_LIB_SSL && ERR_GET_REASON(code) == SSL_R_UNEXPECTED_EOF_WHILE_READING) eof = true;
            else if (ERR_GET_LIB(code) == ERR_LIB_SYS && transient_errno(ERR_GET_REASON(code))) system = true;
            else other = true;
        }
        if (eof && !other) throw TransientTransport("authenticated network connection closed unexpectedly");
        if (error == SSL_ERROR_SYSCALL && !other && (result == 0 || system || transient_errno(socket_error)))
            throw TransientTransport("authenticated network connection failed or closed");
    }
    throw std::runtime_error("authenticated network TLS connection failed");
}
struct ReadProgress
{
    std::function<void(size_t)> const& notify;
    Deadline& until;
    Deadline const limit;
    Clock::duration& callback_time;
    Deadline next = Clock::now() + receive_progress_interval;
    void observe(size_t bytes)
    {
        auto const now = Clock::now();
        if (now < next) return;
        notify(bytes);
        auto const done = Clock::now();
        callback_time += done - now;
        until += std::min(done - now, limit - until);
        next = done + receive_progress_interval;
    }
};
void ssl_wait(SSL* ssl, int result, Deadline const& until, std::function<void()> const& before_wait = {},
    ReadProgress* progress = nullptr, size_t bytes = 0)
{
    int const error_number = socket_error();
    int const error = SSL_get_error(ssl, result);
    auto socket = SocketHandle(reinterpret_cast<uintptr_t>(BIO_get_data(SSL_get_rbio(ssl))));
    if (error == SSL_ERROR_WANT_READ || error == SSL_ERROR_WANT_WRITE)
    {
        if (before_wait) before_wait();
        auto const events = error == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT;
        if (!progress) { wait_fd(socket, events, until); return; }
        for (;;)
        {
            check_deadline(until);
            progress->observe(bytes);
            if (wait_fd(socket, events, std::min(progress->next, until), true)) return;
        }
    }
    ssl_failure(ssl, result, error, error_number);
}
void handshake(SSL* ssl, bool server, Deadline until)
{
    for (;;)
    {
        check_deadline(until); ERR_clear_error(); clear_socket_error();
        int const result = server ? SSL_accept(ssl) : SSL_connect(ssl);
        if (result == 1) { check_deadline(until); break; }
        ssl_wait(ssl, result, until);
    }
    require(SSL_get_verify_result(ssl) == X509_V_OK, "network certificate verification failed");
}
bool valid_message(uint16_t value)
{
    switch (Message(value))
    {
    case Message::Control: case Message::Reply: case Message::Error: case Message::Policy: case Message::Pairing:
    case Message::Work: case Message::Result: case Message::Data: case Message::End: case Message::Cancel:
        return true;
    }
    return false;
}
} // namespace

void Writer::reserve(size_t bytes)
{
    require(bytes <= limit_ && data_.size() <= limit_ - bytes, "network message exceeds its byte limit");
    auto const required = data_.size() + bytes;
    if (required > data_.capacity())
    {
        auto const grown = std::min<size_t>(limit_, std::max<size_t>(64, data_.capacity() * 2));
        data_.reserve(std::max(required, grown));
    }
}
void Writer::u8(uint8_t value) { reserve(1); data_.push_back(value); }
static uint64_t swap_word(uint64_t value)
{
#ifdef _MSC_VER
    return _byteswap_uint64(value);
#else
    return __builtin_bswap64(value);
#endif
}
template <typename T> static void encode_integer(uint8_t* bytes, T value)
{
    if constexpr (sizeof(T) == 8 && std::endian::native == std::endian::little)
    {
        auto word = swap_word(value);
        std::memcpy(bytes, &word, sizeof(word));
        return;
    }
    for (size_t i = sizeof(T); i > 0; --i) { bytes[i - 1] = uint8_t(value); value >>= 8; }
}
template <typename T> void Writer::integer(T value)
{
    std::array<uint8_t, sizeof(T)> encoded;
    reserve(encoded.size());
    encode_integer(encoded.data(), value);
    data_.insert(data_.end(), encoded.begin(), encoded.end());
}
void Writer::u16(uint16_t value) { integer(value); }
void Writer::u32(uint32_t value) { integer(value); }
void Writer::u64(uint64_t value) { integer(value); }
void Writer::words(std::span<uint64_t const> values)
{
    require(values.size() <= limit_ / sizeof(uint64_t), "network message exceeds its byte limit");
    size_t const start = data_.size();
    reserve(values.size_bytes());
    data_.resize(start + values.size_bytes());
    // Baseline x86 has BSWAP. Clang's SSE2 shuffles cost more until SSSE3
    // provides a byte shuffle for the whole vector. The same applies on read.
#if defined(__clang__) && (defined(__i386__) || defined(__x86_64__)) && !defined(__SSSE3__)
#pragma clang loop vectorize(disable)
#endif
    for (size_t i = 0; i < values.size(); ++i)
        encode_integer(data_.data() + start + i * sizeof(uint64_t), values[i]);
}
void Writer::bytes(std::span<uint8_t const> value)
{
    require(value.size() <= UINT32_MAX, "network blob is too large");
    reserve(value.size() + 4); u32(uint32_t(value.size()));
    data_.insert(data_.end(), value.begin(), value.end());
}
void Writer::string(std::string const& value)
{ bytes({reinterpret_cast<uint8_t const*>(value.data()), value.size()}); }
std::span<uint8_t const> Reader::take(size_t bytes)
{
    require(bytes <= remaining(), "truncated network message");
    auto result = data_.subspan(position_, bytes); position_ += bytes; return result;
}
uint8_t Reader::u8() { return take(1)[0]; }
template <typename T> static T decode_integer(uint8_t const* bytes)
{
    if constexpr (sizeof(T) == 8 && std::endian::native == std::endian::little)
    {
        uint64_t word;
        std::memcpy(&word, bytes, sizeof(word));
        return swap_word(word);
    }
    T value = 0;
    for (size_t i = 0; i < sizeof(T); ++i) value = T((value << 8) | bytes[i]);
    return value;
}
template <typename T> T Reader::integer() { return decode_integer<T>(take(sizeof(T)).data()); }
uint16_t Reader::u16() { return integer<uint16_t>(); }
uint32_t Reader::u32() { return integer<uint32_t>(); }
uint64_t Reader::u64() { return integer<uint64_t>(); }
void Reader::words(std::span<uint64_t> values)
{
    auto const bytes = take(values.size_bytes());
#if defined(__clang__) && (defined(__i386__) || defined(__x86_64__)) && !defined(__SSSE3__)
#pragma clang loop vectorize(disable)
#endif
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = decode_integer<uint64_t>(bytes.data() + i * sizeof(uint64_t));
}
std::span<uint8_t const> Reader::bytes(uint32_t limit)
{ uint32_t const size = u32(); require(size <= limit, "network blob exceeds its byte limit"); return take(size); }
std::string Reader::string(uint32_t limit)
{
    auto const value = bytes(limit);
    require(std::find(value.begin(), value.end(), uint8_t(0)) == value.end(), "network string contains NUL");
    if (value.empty()) return {};
    return {reinterpret_cast<char const*>(value.data()), value.size()};
}
void Reader::finish() const { require(!remaining(), "network message has trailing bytes"); }

struct Channel::Impl
{
    Context context;
    SSL* ssl = nullptr;
    SocketHandle fd = invalid_socket;
    TlsOptions options;
    Deadline creator_deadline = Deadline::max();
    std::string peer;
    std::string peer_node;
    bool pairing = false;
    std::string pairing_pool, pairing_ca;
    std::optional<ChannelMembership> membership;
    std::vector<uint8_t> sent_policy;
    bool policy_exchange = false;
    ~Impl() { if (ssl) SSL_free(ssl); if (fd != invalid_socket) close_socket(fd); }
    void transfer(std::span<uint8_t> bytes, bool write, Deadline const& until, std::function<void()> const& before_wait = {},
        ReadProgress* progress = nullptr, bool data = false)
    {
        size_t position = 0;
        while (position < bytes.size())
        {
            if (membership) membership->check();
            check_deadline(until); size_t moved = 0;
            ERR_clear_error(); clear_socket_error();
            int const result = write ? SSL_write_ex(ssl, bytes.data() + position, bytes.size() - position, &moved) :
                SSL_read_ex(ssl, bytes.data() + position, bytes.size() - position, &moved);
            if (result == 1) { transport_require(moved, "network transfer made no progress"); position += moved; }
            else ssl_wait(ssl, result, until, before_wait, progress, data ? position : 0);
            transport_require(Clock::now() <= until, "network operation timed out");
            if (progress) progress->observe(data ? position : 0);
        }
    }
    void policy_blob(bool write, Deadline until)
    {
        std::array<uint8_t, 4> header{};
        if (write)
        {
            auto policy = pool_policy(options.membership_directory); Writer size(4); size.u32(uint32_t(policy.size()));
            transfer({const_cast<uint8_t*>(size.data().data()), size.data().size()}, true, until);
            transfer(policy, true, until); sent_policy = std::move(policy);
        }
        else
        {
            transfer(header, false, until); Reader input(header); auto size = input.u32();
            require(size <= policy_limit, "network pool policy exceeds its byte limit");
            std::vector<uint8_t> policy(size); transfer(policy, false, until); accept_pool_policy(options.membership_directory, policy);
        }
    }
    void enroll(bool server, Deadline until)
    {
        std::unique_ptr<X509, decltype(&X509_free)> certificate(SSL_get1_peer_certificate(ssl), X509_free);
        peer_node = node_identity(certificate.get());
        // Learn a newer signed policy before applying its revocations. A peer
        // cannot relax the pinned authority's policy, even with expired data.
        // An old local policy may reject a peer that has just rotated. Defer
        // membership checks only during this bounded signed-policy exchange.
        bool const exchange = !options.membership_directory.empty() && !options.read_only_membership;
        bool const limits = protocol_selected(ssl, worker_protocol);
        Writer offer(13); offer.u32(0x47504d34); offer.u8(exchange);
        if (limits) { offer.u32(options.max_frame_bytes); offer.u32(options.worker_task_timeout_ms); }
        std::array<uint8_t, 13> storage{};
        auto remote = std::span(storage).first(offer.data().size());
        auto send_offer = [&] { transfer({const_cast<uint8_t*>(offer.data().data()), offer.data().size()}, true, until); };
        if (server) { transfer(remote, false, until); send_offer(); }
        else { send_offer(); transfer(remote, false, until); }
        Reader input(remote); require(input.u32() == 0x47504d34, "incompatible network membership protocol");
        auto saved = input.u8(); require(saved <= 1, "invalid network membership capability");
        if (limits)
        {
            auto const frame = input.u32(), timeout = input.u32();
            require(frame >= min_worker_frame_bytes && timeout, "invalid worker transport limits");
            options.max_frame_bytes = std::min(options.max_frame_bytes, frame);
            options.worker_task_timeout_ms = std::min(options.worker_task_timeout_ms, timeout);
        }
        input.finish();
        policy_exchange = saved && exchange;
        if (policy_exchange)
        {
            auto policy = pool_policy(options.membership_directory);
            std::array<uint8_t, 32> local_digest{}, remote_digest{}; unsigned size = 0;
            require(EVP_Digest(policy.data(), policy.size(), local_digest.data(), &size, EVP_sha256(), nullptr) == 1 && size == local_digest.size(),
                "cannot identify signed pool policy");
            if (server) { transfer(remote_digest, false, until); transfer(local_digest, true, until); }
            else { transfer(local_digest, true, until); transfer(remote_digest, false, until); }
            if (local_digest != remote_digest) { policy_blob(!server, until); policy_blob(server, until); }
            else sent_policy = std::move(policy);
        }
        if (!options.membership_directory.empty())
        {
            auto local = SSL_get_certificate(ssl);
            membership.emplace(options.membership_directory, ChannelMembership::Peer{peer_node, peer},
                ChannelMembership::Peer{node_identity(local), fingerprint(local)});
            membership->check();
        }
    }
};
Channel::Channel() = default;
Channel::Channel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Channel::~Channel() = default;
Channel::Channel(Channel&&) noexcept = default;
Channel& Channel::operator=(Channel&&) noexcept = default;
Channel Channel::connect(Endpoint const& endpoint, TlsOptions const& options, std::string const& expected_peer, Deadline connect_deadline)
{
    in6_addr address{};
    if (expected_peer.empty() || ::inet_pton(AF_INET6, endpoint.host.c_str(), &address) != 1 || !IN6_IS_ADDR_LINKLOCAL(&address))
        return connect_impl(endpoint, options, expected_peer, connect_deadline, false);

    // A broker can relay a worker's link-local address, but only the owner
    // knows its own zone indices. The same address can exist on several links.
    auto const until = std::min(operation_deadline(options), connect_deadline);
    initialize_sockets();
    std::vector<unsigned> zones;
    visit_interface_addresses([&](auto const& item, sockaddr const* local)
    {
        if (!local || local->sa_family != AF_INET6 ||
            !IN6_IS_ADDR_LINKLOCAL(&reinterpret_cast<sockaddr_in6 const*>(local)->sin6_addr)) return false;
#ifdef _WIN32
        unsigned index = item.OperStatus == IfOperStatusUp ? item.Ipv6IfIndex : 0;
#else
        unsigned index = (item.ifa_flags & IFF_UP) ? ::if_nametoindex(item.ifa_name) : 0;
#endif
        if (index && std::find(zones.begin(), zones.end(), index) == zones.end()) zones.push_back(index);
        return false;
    });
    for (size_t i = 0; i < zones.size(); ++i)
    {
        auto route = endpoint; route.host += '%' + std::to_string(zones[i]);
        try { return connect_impl(route, options, expected_peer, route_deadline(until, zones.size() - i), false); }
        catch (std::runtime_error const&) { if (i + 1 == zones.size()) throw; }
    }
    throw TransientTransport("no active IPv6 link for the registered worker");
}
Channel Channel::connect_pairing(Endpoint const& endpoint, std::string const& pool, Deadline deadline)
{
    TlsOptions options; options.deadline = deadline; options.timeout_ms = 3000; options.max_frame_bytes = pairing_reply_limit;
    return connect_impl(endpoint, options, pool, deadline, true);
}
Channel Channel::connect_impl(Endpoint const& endpoint, TlsOptions const& options, std::string const& expected_peer, Deadline connect_deadline, bool applicant)
{
    require(!endpoint.host.empty() && endpoint.port, "network endpoint requires host and port");
    initialize_sockets();
    auto const until = std::min(operation_deadline(options), connect_deadline);
    check_deadline(until);
    auto impl = std::make_unique<Impl>(); impl->options = options; impl->creator_deadline = options.deadline;
    impl->context = context(options, false, applicant);
    check_deadline(until);
    auto addresses = resolve_endpoint(endpoint, until);
    bool temporary = false;
    size_t remaining = 0;
    for (auto item = addresses.get(); item; item = item->ai_next) ++remaining;
    for (auto item = addresses.get(); item; item = item->ai_next, --remaining)
    {
        check_deadline(until);
        Socket socket{::socket(item->ai_family, item->ai_socktype, item->ai_protocol)};
        if (socket.value == invalid_socket) { temporary = temporary || transient_errno(socket_error()); continue; }
        nonblocking(socket.value);
        if (::connect(socket.value, item->ai_addr, item->ai_addrlen) != 0)
        {
            if (!retry_socket(socket_error())) { temporary = temporary || transient_errno(socket_error()); continue; }
            if (!wait_fd(socket.value, POLLOUT, route_deadline(until, remaining), true)) { temporary = true; continue; }
            int error = 0; AddressSize size = sizeof(error);
            if (::getsockopt(socket.value, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&error), &size) != 0)
            { temporary = temporary || transient_errno(socket_error()); continue; }
            if (error) { temporary = temporary || transient_errno(error); continue; }
        }
        impl->fd = socket.release(); break;
    }
    if (impl->fd == invalid_socket && temporary) throw TransientTransport("cannot connect to network endpoint");
    require(impl->fd != invalid_socket, "cannot connect to network endpoint");
    impl->ssl = SSL_new(impl->context.get());
    require(impl->ssl, "cannot initialize TLS connection"); set_socket(impl->ssl, impl->fd);
    auto const& server_name = endpoint.server_name.empty() ? endpoint.host : endpoint.server_name;
    if (!applicant && numeric_host(server_name))
        require(X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(impl->ssl), server_name.substr(0, server_name.find('%')).c_str()) == 1,
                "cannot set TLS IP verification");
    else if (!applicant)
    {
        X509_VERIFY_PARAM_set_hostflags(SSL_get0_param(impl->ssl), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT);
        require(SSL_set_tlsext_host_name(impl->ssl, server_name.c_str()) == 1 &&
            SSL_set1_host(impl->ssl, server_name.c_str()) == 1, "cannot set TLS hostname verification");
    }
    handshake(impl->ssl, false, until);
    std::unique_ptr<X509, decltype(&X509_free)> peer(SSL_get1_peer_certificate(impl->ssl), X509_free);
    impl->peer = fingerprint(peer.get());
    if (applicant)
    {
        require(protocol_selected(impl->ssl, pairing_protocol), "broker does not offer pairing; use an invitation or enable pairing on the broker");
        auto chain = SSL_get0_verified_chain(impl->ssl); require(chain && sk_X509_num(chain) >= 2, "pairing broker has no verified pool authority");
        auto ca = sk_X509_value(chain, sk_X509_num(chain) - 1); impl->pairing_pool = fingerprint(ca);
        require(expected_peer.empty() || expected_peer == impl->pairing_pool, "pairing broker belongs to a different pool");
        auto dns = "xchplot2-pool-" + impl->pairing_pool.substr(0, 32) + ".local";
        require(X509_check_host(peer.get(), dns.c_str(), dns.size(), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT, nullptr) == 1,
            "pairing broker certificate has a different pool name");
        std::unique_ptr<BIO, decltype(&BIO_free)> pem(BIO_new(BIO_s_mem()), BIO_free);
        require(pem && PEM_write_bio_X509(pem.get(), ca) == 1, "cannot read public pairing authority");
        char* data = nullptr; auto length = BIO_get_mem_data(pem.get(), &data);
        impl->pairing_ca.assign(data, size_t(length)); impl->pairing = true;
        return Channel(std::move(impl));
    }
    require(expected_peer.empty() || expected_peer == impl->peer, "network worker certificate differs from its lease");
    impl->enroll(false, until);
    check_deadline(until); return Channel(std::move(impl));
}
void Channel::send(Message type, std::span<uint8_t const> payload)
{
    require(bool(impl_), "network channel is closed");
    require((type == Message::Pairing) == impl_->pairing, "incorrect protocol for this channel");
    auto const until = operation_deadline(impl_->options);
    require(payload.size() <= impl_->options.max_frame_bytes && valid_message(uint16_t(type)) && type != Message::Policy, "invalid network frame");
    if (impl_->membership) impl_->membership->check();
    if (impl_->policy_exchange && impl_->membership->encoded() != impl_->sent_policy)
    {
        // transfer() refreshes membership between TLS records. Keep the
        // announced bytes stable if another policy arrives during the write.
        auto policy = impl_->membership->encoded();
        Writer update(12); update.u32(0x47504331); update.u16(1); update.u16(uint16_t(Message::Policy)); update.u32(uint32_t(policy.size()));
        impl_->transfer({const_cast<uint8_t*>(update.data().data()), update.data().size()}, true, until);
        impl_->transfer(policy, true, until); impl_->sent_policy = std::move(policy);
    }
    Writer header(12); header.u32(0x47504331); header.u16(1); header.u16(uint16_t(type)); header.u32(uint32_t(payload.size()));
    // Control frames fit one TLS write without a heap allocation. Bulk frames
    // keep their existing no-copy payload path.
    if (payload.size() <= 4096)
    {
        std::array<uint8_t, 4108> bytes;
        std::copy(header.data().begin(), header.data().end(), bytes.begin());
        std::copy(payload.begin(), payload.end(), bytes.begin() + header.data().size());
        impl_->transfer(std::span(bytes).first(header.data().size() + payload.size()), true, until); return;
    }
    impl_->transfer({const_cast<uint8_t*>(header.data().data()), header.data().size()}, true, until);
    impl_->transfer({const_cast<uint8_t*>(payload.data()), payload.size()}, true, until);
}
Frame Channel::receive()
{
    Frame frame; receive(frame); return frame;
}
void Channel::receive(Frame& frame, std::function<void()> const& before_wait, Clock::duration* payload_time,
    std::function<void(size_t)> const& on_progress)
{
    require(bool(impl_), "network channel is closed");
    auto until = operation_deadline(impl_->options);
    bool published = false;
    Clock::duration callback_time{};
    std::function<void()> publish;
    if (before_wait) publish = [&]
    {
        if (published) return;
        auto const start = Clock::now(); before_wait(); published = true;
        // Local delivery consumes no socket budget. The task deadline still applies.
        auto const elapsed = Clock::now() - start;
        callback_time += elapsed;
        until += std::min(elapsed, impl_->options.deadline - until);
    };
    unsigned updates = 0;
    std::optional<ReadProgress> progress;
    if (on_progress) progress.emplace(ReadProgress{on_progress, until, impl_->options.deadline, callback_time});
    for (;;)
    {
        if (impl_->membership) impl_->membership->check();
        std::array<uint8_t, 12> header{};
        impl_->transfer(header, false, until, publish, progress ? &*progress : nullptr);
        Reader reader(header);
        require(reader.u32() == 0x47504331 && reader.u16() == 1, "incompatible network frame protocol");
        auto const type = reader.u16(); auto const bytes = reader.u32(); reader.finish();
        bool const policy = Message(type) == Message::Policy;
        require((Message(type) == Message::Pairing) == impl_->pairing && valid_message(type) &&
            bytes <= (impl_->pairing && impl_->pairing_ca.empty() ? pairing_query_limit : policy ? policy_limit : impl_->options.max_frame_bytes) &&
            (!policy || (impl_->policy_exchange && ++updates <= 4)), "invalid network frame type or size");
        frame.type = Message(type);
        if (bytes > frame.payload.capacity()) std::vector<uint8_t>().swap(frame.payload);
        frame.payload.resize(bytes);
        auto const start = payload_time ? Clock::now() : Clock::time_point{};
        auto const paused = callback_time;
        impl_->transfer(frame.payload, false, until, publish, progress ? &*progress : nullptr, frame.type == Message::Data);
        check_deadline(until);
        if (payload_time) *payload_time = Clock::now() - start - (callback_time - paused);
        if (policy) { accept_pool_policy(impl_->options.membership_directory, frame.payload); impl_->membership->check(); continue; }
        if (publish) { publish(); check_deadline(until); }
        if (impl_->membership) impl_->membership->check();
        return;
    }
}
void Channel::set_deadline(std::chrono::steady_clock::time_point until)
{
    require(bool(impl_), "network channel is closed");
    impl_->options.deadline = std::min(impl_->options.deadline, until);
}
void Channel::reset_deadline(Deadline until)
{
    require(bool(impl_), "network channel is closed");
    impl_->options.deadline = std::min(impl_->creator_deadline, until);
}
bool Channel::readable() const
{
    Channel const* channel = this; return first_readable({&channel, 1}) == 0;
}
static size_t first_ready_socket(std::span<PollFd> items)
{
    int result;
    do { result = poll_sockets(items.data(), items.size(), 0); } while (result < 0 && interrupted(socket_error()));
    transport_require(result >= 0, "network readiness poll failed");
    if (result) for (size_t i = 0; i < items.size(); ++i) if (items[i].revents) return i;
    return items.size();
}
size_t Channel::first_readable(std::span<Channel const* const> channels)
{
    require(channels.size() <= 4096, "too many channels in readiness poll");
    std::array<PollFd, 4096> items;
    for (size_t i = 0; i < channels.size(); ++i)
    {
        require(channels[i] && channels[i]->impl_, "network channel is closed");
        // Preserve queue order when a later channel has a buffered TLS frame
        // and an earlier one is readable on the underlying socket.
        if (SSL_pending(channels[i]->impl_->ssl)) return first_ready_socket(std::span(items).first(i));
        items[i] = {channels[i]->impl_->fd, POLLIN, 0};
    }
    return first_ready_socket(std::span(items).first(channels.size()));
}
bool Channel::peer_closed()
{
    if (!readable()) return false;
    uint8_t byte; size_t count = 0; ERR_clear_error(); clear_socket_error();
    int const result = SSL_peek_ex(impl_->ssl, &byte, 1, &count);
    if (result == 1) return false;
    int const error_number = socket_error();
    int const error = SSL_get_error(impl_->ssl, result);
    if (error == SSL_ERROR_WANT_READ || error == SSL_ERROR_WANT_WRITE) return false;
    try { ssl_failure(impl_->ssl, result, error, error_number); }
    catch (TransientTransport const&) { return true; }
}
static uint32_t socket_ingress(SocketHandle fd) noexcept
{
    try
    {
        uint32_t index = 0; bool ambiguous = false, local_peer = false;
        socket_interface(fd, [&](auto const& item, int)
        {
            uint32_t physical = 0;
#ifdef _WIN32
            MIB_IF_ROW2 row{}; row.InterfaceLuid = item.Luid;
            if (::GetIfEntry2(&row) == NO_ERROR && row.InterfaceAndOperStatusFlags.HardwareInterface &&
                row.InterfaceAndOperStatusFlags.ConnectorPresent) physical = row.InterfaceIndex;
#else
            std::string name(item.ifa_name);
            if (auto alias = name.find(':'); alias != name.npos) name.resize(alias);
            auto const device = std::filesystem::path("/sys/class/net") / name / "device";
            std::error_code error;
            if (std::filesystem::exists(device, error) && !std::filesystem::exists(device / "physfn", error) && !error)
                physical = ::if_nametoindex(name.c_str());
#endif
            ambiguous |= !physical || (index && physical != index); index = physical;
            return ambiguous;
        }, &local_peer);
        // A socket to another address owned by this host does not consume
        // that network adapter, even when both ends use its unicast address.
        return ambiguous || local_peer ? 0 : index;
    }
    catch (...) { return 0; }
}
uint32_t Channel::ingress_interface() const noexcept
{ return impl_ ? socket_ingress(impl_->fd) : 0; }
uint64_t ingress_bytes_per_second(uint32_t index) noexcept
{
    if (!index) return 0;
    // One dispatch can compare many schedules for the same physical route.
    // Refresh even on a long-lived connection, e.g. after renegotiation.
    using Clock = std::chrono::steady_clock;
    struct Sample { uint32_t index = 0; uint64_t rate = 0; Clock::time_point expires; };
    static thread_local std::array<Sample, 8> samples{};
    auto const now = Clock::now();
    auto& sample = samples[index % samples.size()];
    if (sample.index == index && now < sample.expires) return sample.rate;
    sample = {index, 0, now + std::chrono::seconds(1)};
    try
    {
#ifdef _WIN32
        MIB_IF_ROW2 row{}; row.InterfaceIndex = index;
        if (::GetIfEntry2(&row) == NO_ERROR && row.OperStatus == IfOperStatusUp &&
            row.InterfaceAndOperStatusFlags.HardwareInterface && row.InterfaceAndOperStatusFlags.ConnectorPresent &&
            row.ReceiveLinkSpeed != UINT64_MAX)
            sample.rate = row.ReceiveLinkSpeed / 8;
#elif defined(__linux__)
        char name[IF_NAMESIZE];
        if (::if_indextoname(index, name))
        {
            std::ifstream input(std::filesystem::path("/sys/class/net") / name / "speed");
            int64_t mbps = 0;
            if (input >> mbps && mbps > 0 && mbps < UINT32_MAX) sample.rate = uint64_t(mbps) * 125000;
        }
#endif
    }
    catch (...) {} // Scheduling can use observed delivery times on their own.
    return sample.rate;
}
static std::string socket_local_address(SocketHandle fd)
{
    sockaddr_storage address{}; AddressSize length = sizeof(address);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length)) return {};
    auto const scope = address.ss_family == AF_INET6 ? reinterpret_cast<sockaddr_in6 const&>(address).sin6_scope_id : 0;
    return numeric_address(address, scope);
}
std::string Channel::local_address() const
{ return impl_ ? socket_local_address(impl_->fd) : std::string{}; }
bool Channel::generation_timing() const
{ return impl_ && (protocol_selected(impl_->ssl, worker_protocol) || protocol_selected(impl_->ssl, timed_generation_protocol)); }
uint32_t Channel::worker_task_timeout_ms() const
{ require(bool(impl_), "network channel is closed"); return impl_->options.worker_task_timeout_ms; }
bool Channel::pairing() const { return impl_ && impl_->pairing; }
std::string const& Channel::pairing_pool() const { return impl_->pairing_pool; }
std::string const& Channel::pairing_authority() const { return impl_->pairing_ca; }
std::string const& Channel::peer_identity() const
{ require(bool(impl_), "network channel is closed"); return impl_->peer; }
std::string const& Channel::peer_node_id() const
{ require(bool(impl_), "network channel is closed"); return impl_->peer_node; }
uint32_t Channel::max_frame_bytes() const
{ require(bool(impl_), "network channel is closed"); return impl_->options.max_frame_bytes; }
uint32_t Channel::frame_buffer_bytes(uint32_t bytes) { return std::max(bytes, policy_limit); }
uint64_t Channel::memory_bytes(uint32_t bytes)
{
    // Budget one full receive frame and TLS/socket/certificate scratch. Chain
    // size and depth are bounded in context(); reserve additional scratch for
    // the saved credential bundle, signed policy and member registry. This is
    // admission allowance, rather than a measurement of OpenSSL resident pages.
    return uint64_t(bytes) + 4194304 + ChannelMembership::cache_bytes();
}
void Channel::close() noexcept { impl_.reset(); }
struct Listener::Impl
{
    Context context;
    std::vector<Socket> sockets;
    std::vector<Endpoint> bound;
    Endpoint endpoint;
    TlsOptions options;
    std::atomic<size_t> next{0};
    SocketHandle ready(Deadline until)
    {
        if (sockets.size() == 1)
            return wait_fd(sockets.front().value, POLLIN, until, true) ? sockets.front().value : invalid_socket;
        // Broker and worker handlers accept concurrently. Each poll owns its
        // readiness flags and rotates priority across continuously ready sockets.
        auto const first = next.fetch_add(1, std::memory_order_relaxed) % sockets.size();
        std::vector<PollFd> items; items.reserve(sockets.size());
        for (size_t i = 0; i < sockets.size(); ++i) items.push_back({sockets[(first + i) % sockets.size()].value, POLLIN, 0});
        return wait_sockets(items, until, true);
    }
};
Listener::Listener(Endpoint const& endpoint, TlsOptions const& options, unsigned backlog) : impl_(std::make_unique<Impl>())
{
    require(backlog && backlog <= 4096, "invalid network listener backlog");
    initialize_sockets();
    impl_->options = options; impl_->context = context(options, true); impl_->endpoint = endpoint;
    // A literal private bind selects one address even on a point-to-point
    // adapter that can't advertise mDNS. Keep automatic LAN filtering for
    // wildcards and DNS names, and always honor a named interface policy.
    if (options.listen_lan && options.listen_interfaces == std::vector<std::string>{"lo"} &&
        private_route_address(endpoint.host))
    {
        impl_->options.listen_lan = false;
        impl_->options.listen_interfaces.clear();
    }
    auto bind_address = [&](sockaddr* address, AddressSize size)
    {
        int const family = address->sa_family;
        if (family != AF_INET && family != AF_INET6) return;
        Socket socket{::socket(family, SOCK_STREAM, IPPROTO_TCP)};
        if (socket.value == invalid_socket) return;
        int reuse = 1;
#ifdef _WIN32
        // Windows SO_REUSEADDR permits another process to hijack a listening
        // address. Exclusive binding preserves the POSIX listener ownership.
        require(::setsockopt(socket.value, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<char const*>(&reuse), sizeof(reuse)) == 0,
            "cannot require exclusive network listener ownership");
#else
        ::setsockopt(socket.value, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
        bool covers_ipv4 = false;
        if (family == AF_INET6 && IN6_IS_ADDR_UNSPECIFIED(&reinterpret_cast<sockaddr_in6 const*>(address)->sin6_addr))
        {
            // Independent wildcards keep the other family usable if one is
            // unavailable or its port is occupied. Some stacks fix this mode.
            int only = 1;
            if (::setsockopt(socket.value, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<char const*>(&only), sizeof(only)))
            {
                AddressSize bytes = sizeof(only);
                covers_ipv4 = !::getsockopt(socket.value, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<char*>(&only), &bytes) && !only;
            }
        }
        nonblocking(socket.value);
        // A zero port is chosen by the first successful bind. Every route for
        // this service then accepts the same port, including alternate families.
        if (family == AF_INET) reinterpret_cast<sockaddr_in*>(address)->sin_port = htons(impl_->endpoint.port);
        else reinterpret_cast<sockaddr_in6*>(address)->sin6_port = htons(impl_->endpoint.port);
        if (::bind(socket.value, address, size) || ::listen(socket.value, int(backlog))) return;
        sockaddr_storage local{}; AddressSize length = sizeof(local);
        require(!::getsockname(socket.value, reinterpret_cast<sockaddr*>(&local), &length), "cannot inspect network listener");
        auto const& v6 = reinterpret_cast<sockaddr_in6 const&>(local);
        auto const port = ntohs(family == AF_INET ? reinterpret_cast<sockaddr_in const&>(local).sin_port : v6.sin6_port);
        auto host = numeric_address(local, family == AF_INET6 ? v6.sin6_scope_id : 0);
        require(!host.empty(), "cannot inspect network listener address");
        auto name = endpoint.server_name;
        if (name.empty() && host != endpoint.host && host != "::" && host != "0.0.0.0") name = endpoint.host;
        impl_->bound.push_back({std::move(host), port, std::move(name)});
        if (covers_ipv4) impl_->bound.push_back({"0.0.0.0", port, endpoint.server_name});
        impl_->sockets.push_back(std::move(socket));
        impl_->endpoint.port = port;
    };
    in6_addr numeric{};
    bool const wildcard = endpoint.host.empty() ||
        (::inet_pton(AF_INET6, endpoint.host.c_str(), &numeric) == 1 && IN6_IS_ADDR_UNSPECIFIED(&numeric));
    if (wildcard)
    {
        sockaddr_in6 v6{}; v6.sin6_family = AF_INET6;
        bind_address(reinterpret_cast<sockaddr*>(&v6), sizeof(v6));
        if (std::none_of(impl_->bound.begin(), impl_->bound.end(), [](auto const& listener) { return listener.host == "0.0.0.0"; }))
        {
            sockaddr_in v4{}; v4.sin_family = AF_INET;
            bind_address(reinterpret_cast<sockaddr*>(&v4), sizeof(v4));
        }
    }
    else
    {
        addrinfo hints{}; hints.ai_family = AF_UNSPEC; hints.ai_socktype = SOCK_STREAM; hints.ai_flags = AI_PASSIVE;
        addrinfo* addresses = nullptr;
        require(::getaddrinfo(endpoint.host.c_str(), std::to_string(endpoint.port).c_str(), &hints, &addresses) == 0,
            "cannot resolve listener address");
        std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> cleanup(addresses, freeaddrinfo);
        for (auto item = addresses; item; item = item->ai_next) bind_address(item->ai_addr, AddressSize(item->ai_addrlen));
    }
    if (impl_->sockets.empty())
        throw std::runtime_error("cannot bind network listener at " + endpoint_text(endpoint) +
            (endpoint.port ? ". Check that this address is assigned to the machine and choose an available port." :
             ". The system could not assign a TCP port. Check local listening permissions and available ephemeral ports, then retry."));
    if (wildcard || impl_->bound.size() == 1) impl_->endpoint = impl_->bound.front();
}
Listener::~Listener() = default;
bool Listener::pending() const
{
    return std::any_of(impl_->sockets.begin(), impl_->sockets.end(), [](auto const& socket) {
        PollFd item{socket.value, POLLIN, 0};
        return first_ready_socket({&item, 1}) == 0;
    });
}
Channel Listener::accept(unsigned poll_ms)
{
    require(poll_ms, "network accept poll must be positive");
    check_deadline(impl_->options.deadline);
    auto const ready = impl_->ready(std::min(deadline(poll_ms), impl_->options.deadline));
    if (ready == invalid_socket)
    { check_deadline(impl_->options.deadline); return {}; }
    Socket socket{::accept(ready, nullptr, nullptr)};
    if (socket.value == invalid_socket && retry_socket(socket_error())) return {};
    require(socket.value != invalid_socket, "cannot accept network connection"); nonblocking(socket.value);
    if (!allowed_interface(socket.value, impl_->options)) return {};
    auto channel = std::make_unique<Channel::Impl>();
    channel->context = impl_->options.membership_directory.empty() ? impl_->context : context(impl_->options, true);
    channel->fd = socket.release(); channel->options = impl_->options; channel->creator_deadline = impl_->options.deadline;
    channel->ssl = SSL_new(channel->context.get());
    require(channel->ssl, "cannot initialize accepted TLS connection"); set_socket(channel->ssl, channel->fd);
    auto const until = operation_deadline(impl_->options); handshake(channel->ssl, true, until);
    if (impl_->options.pairing_listener && protocol_selected(channel->ssl, pairing_protocol))
    {
        channel->pairing = true; channel->options.max_frame_bytes = pairing_reply_limit;
        return Channel(std::move(channel));
    }
    std::unique_ptr<X509, decltype(&X509_free)> peer(SSL_get1_peer_certificate(channel->ssl), X509_free);
    channel->peer = fingerprint(peer.get()); channel->enroll(true, until); check_deadline(until); return Channel(std::move(channel));
}
Endpoint Listener::endpoint() const { return impl_->endpoint; }
Endpoint Listener::local_endpoint() const
{
    auto const& bound = impl_->bound;
    auto ipv4 = std::find_if(bound.begin(), bound.end(), [](auto const& e) { return e.host == "0.0.0.0"; });
    auto local = ipv4 == bound.end() ? bound.front() : *ipv4;
    if (local.host == "::") local.host = "::1";
    else if (local.host == "0.0.0.0") local.host = "127.0.0.1";
    return local;
}
std::vector<Endpoint> Listener::bound_endpoints() const { return impl_->bound; }
std::string random_token()
{
    std::array<unsigned char, 32> value{};
    require(RAND_bytes(value.data(), int(value.size())) == 1, "cannot create network lease identity");
    return hex(value);
}
std::string certificate_identity(std::string const& path)
{
    return fingerprint(certificate_from_file(path).get());
}
std::string certificate_server_name(std::string const& path, std::string const& host)
{
    auto cert = certificate_from_file(path);
    if (numeric_host(host) ? X509_check_ip_asc(cert.get(), host.substr(0, host.find('%')).c_str(), 0) == 1 :
        X509_check_host(cert.get(), host.c_str(), host.size(), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT, nullptr) == 1) return host;
    auto names = static_cast<GENERAL_NAMES*>(X509_get_ext_d2i(cert.get(), NID_subject_alt_name, nullptr, nullptr));
    std::unique_ptr<GENERAL_NAMES, decltype(&GENERAL_NAMES_free)> held(names, GENERAL_NAMES_free);
    for (int i = 0; i < sk_GENERAL_NAME_num(names); ++i)
    {
        auto const* name = sk_GENERAL_NAME_value(names, i);
        if (name->type == GEN_DNS)
        {
            auto dns = name->d.dNSName;
            std::string value(reinterpret_cast<char const*>(ASN1_STRING_get0_data(dns)), size_t(ASN1_STRING_length(dns)));
            if (value.starts_with("*.")) value.replace(0, 1, "worker");
            if (!value.empty() && value.find('\0') == value.npos &&
                X509_check_host(cert.get(), value.c_str(), value.size(), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT, nullptr) == 1) return value;
        }
        else if (name->type == GEN_IPADD)
        {
            auto ip = name->d.iPAddress; auto size = ASN1_STRING_length(ip); char address[INET6_ADDRSTRLEN]{};
            if ((size == 4 || size == 16) && ::inet_ntop(size == 4 ? AF_INET : AF_INET6, ASN1_STRING_get0_data(ip), address, sizeof(address))) return address;
        }
    }
    return host; // The normal TLS name check will explain an unsuitable certificate.
}
void validate_tls_credentials(TlsOptions const& options)
{ (void)context(options, false); }
std::string certificate_node_id(std::string const& path)
{
    return node_identity(certificate_from_file(path).get());
}
bool numeric_host(std::string const& value)
{
    std::array<uint8_t, 16> binary{};
    auto const scope = value.find('%');
    if (scope != value.npos)
        return scope + 1 < value.size() && value.find('%', scope + 1) == value.npos &&
            ::inet_pton(AF_INET6, value.substr(0, scope).c_str(), binary.data()) == 1;
    return ::inet_pton(AF_INET, value.c_str(), binary.data()) == 1 || ::inet_pton(AF_INET6, value.c_str(), binary.data()) == 1;
}
std::string endpoint_text(Endpoint const& endpoint)
{ return (endpoint.host.find(':') == endpoint.host.npos ? endpoint.host : '[' + endpoint.host + ']') + ':' + std::to_string(endpoint.port); }
#ifdef _WIN32
std::string windows_firewall_alias(std::string const& selected)
{
    // The worker accepts an adapter name, interface index or "lo". A
    // PowerShell firewall rule accepts the adapter's friendly name.
    TlsOptions options; options.listen_interfaces = {selected};
    std::string alias;
    visit_interface_addresses([&](auto const& adapter, sockaddr const* address) {
        if (!address || (address->sa_family != AF_INET && address->sa_family != AF_INET6) ||
            !allowed_interface_address(adapter, address->sa_family, options)) return false;
        alias = interface_alias(adapter); return !alias.empty();
    });
    if (!alias.empty()) return alias;
    require(selected != "lo" && !selected.starts_with('{') && selected.find_first_not_of("0123456789") != selected.npos,
        "cannot resolve the saved Windows interface to an adapter alias; select an exact alias with compute firewall --interface");
    return selected;
}
#endif
std::vector<ListenerAddress> listener_addresses(Endpoint const& endpoint, Deadline until)
{
    initialize_sockets();
    auto addresses = resolve_endpoint(endpoint, until);
    std::vector<ListenerAddress> result;
    for (auto item = addresses.get(); item; item = item->ai_next)
    {
        if ((item->ai_family != AF_INET && item->ai_family != AF_INET6) || item->ai_addrlen > sizeof(sockaddr_storage)) continue;
        sockaddr_storage address{}; std::memcpy(&address, item->ai_addr, item->ai_addrlen);
        auto const scope = item->ai_family == AF_INET6 ? reinterpret_cast<sockaddr_in6 const&>(address).sin6_scope_id : 0;
        ListenerAddress bind{numeric_address(address, scope), {}};
        if (auto zone = bind.host.find('%'); zone != bind.host.npos)
        {
            bind.host.resize(zone);
            visit_interface_addresses([&](auto const& adapter, sockaddr const*) {
#ifdef _WIN32
                if (adapter.Ipv6IfIndex == scope) bind.interface_name = interface_alias(adapter);
#else
                if (::if_nametoindex(adapter.ifa_name) == scope) bind.interface_name = adapter.ifa_name;
#endif
                return !bind.interface_name.empty();
            });
            require(!bind.interface_name.empty(), "cannot determine the interface for the link-local worker listener");
        }
        if (!bind.host.empty() && std::none_of(result.begin(), result.end(), [&](auto const& found)
            { return found.host == bind.host && found.interface_name == bind.interface_name; }))
            result.push_back(std::move(bind));
    }
    require(!result.empty(), "cannot resolve the saved worker listener");
    return result;
}
template<class Select> static std::string local_route(Endpoint const& endpoint, Deadline until, Select select)
{
    initialize_sockets();
    auto addresses = resolve_endpoint(endpoint, until);
    for (auto item = addresses.get(); item; item = item->ai_next)
    {
        check_deadline(until);
#ifdef _WIN32
        Socket socket{::socket(item->ai_family, SOCK_DGRAM, 0)};
        if (socket.value != invalid_socket && !::SetHandleInformation(reinterpret_cast<HANDLE>(socket.value), HANDLE_FLAG_INHERIT, 0)) continue;
#else
        Socket socket{::socket(item->ai_family, SOCK_DGRAM | SOCK_CLOEXEC, 0)};
#endif
        if (socket.value == invalid_socket || ::connect(socket.value, item->ai_addr, item->ai_addrlen)) continue;
        auto local = select(socket.value);
        if (!local.empty()) return local;
    }
    throw TransientTransport("cannot determine local route to broker");
}
std::string local_address(Endpoint const& endpoint, Deadline until, uint32_t* physical_interface)
{
    return local_route(endpoint, until, [&](SocketHandle socket)
    {
        if (physical_interface) *physical_interface = socket_ingress(socket);
        return socket_local_address(socket);
    });
}
std::string Listener::route_address(Endpoint const& peer, Deadline until) const
{
    return local_route(peer, until, [&](SocketHandle socket)
    {
        auto bound = [&](std::string const& host)
        {
            auto wildcard = host.find(':') == host.npos ? "0.0.0.0" : "::";
            return std::any_of(impl_->bound.begin(), impl_->bound.end(),
                [&](auto const& endpoint) { return endpoint.host == host || endpoint.host == wildcard; });
        };
        auto source = socket_local_address(socket);
        std::string link_local;
        if (!source.empty() && bound(source) && allowed_interface(socket, impl_->options))
        {
            auto zone = source.find('%');
            if (zone == source.npos) return source;
            // The worker's zone has no meaning on the host consuming its lease.
            link_local = source.substr(0, zone);
        }
        // The control connection and the data listener can use different
        // families. Only advertise another address belonging to the same link.
        auto name = [](auto const& item)
        {
#ifdef _WIN32
            return item.AdapterName;
#else
            return item.ifa_name;
#endif
        };
        std::string outgoing, address;
        if (!socket_interface(socket, [&](auto const& item, int) { outgoing = name(item); return true; })) return link_local;
        visit_interface_addresses([&](auto const& item, sockaddr const* ip)
        {
            if (!ip || outgoing != name(item) || (ip->sa_family != AF_INET && ip->sa_family != AF_INET6) ||
                !allowed_interface_address(item, ip->sa_family, impl_->options)) return false;
            sockaddr_storage local{};
            std::memcpy(&local, ip, ip->sa_family == AF_INET ? sizeof(sockaddr_in) : sizeof(sockaddr_in6));
#ifdef _WIN32
            unsigned index = item.Ipv6IfIndex;
#else
            unsigned index = ::if_nametoindex(item.ifa_name);
#endif
            auto host = numeric_address(local, index);
            if (host.empty() || !bound(host)) return false;
            if (auto zone = host.find('%'); zone != host.npos)
            {
                if (link_local.empty()) link_local = host.substr(0, zone);
                return false;
            }
            bool const same_family = (source.find(':') == source.npos) == (ip->sa_family == AF_INET);
            if (same_family || address.empty()) address = std::move(host);
            return same_family;
        });
        return address.empty() ? link_local : address;
    });
}
} // namespace group_grow::pool
