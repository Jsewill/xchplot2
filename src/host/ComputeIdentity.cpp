#include "host/ComputeIdentity.hpp"
#include "host/ComputePool.hpp"
#include "host/GroupFile.hpp"
#include "host/WindowsFile.hpp"
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include <openssl/pem.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include <array>
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <limits>
#include <map>
#include <thread>

namespace group_grow::pool
{
char const* pairing_policy_name(PairingPolicy policy)
{
    switch (policy)
    {
    case PairingPolicy::Open: return "open";
    case PairingPolicy::Approve: return "approve";
    case PairingPolicy::Code: return "code";
    case PairingPolicy::Invite: return "invite";
    }
    throw std::invalid_argument("invalid pairing policy");
}
PairingPolicy parse_pairing_policy(std::string_view text)
{
    for (auto policy : {PairingPolicy::Open, PairingPolicy::Approve, PairingPolicy::Code, PairingPolicy::Invite})
        if (text == pairing_policy_name(policy)) return policy;
    throw std::invalid_argument("pairing policy must be open, approve, code or invite");
}
char const* worker_lifetime_name(WorkerLifetime lifetime)
{
    switch (lifetime)
    {
    case WorkerLifetime::Legacy: return "legacy";
    case WorkerLifetime::Foreground: return "foreground";
    case WorkerLifetime::Background: return "background";
    case WorkerLifetime::Stopped: return "stopped";
    }
    throw std::invalid_argument("invalid saved worker lifetime");
}
namespace
{
namespace fs = std::filesystem;
using pos2gpu::private_storage_path;
bool storage_exists(fs::path const& path) { return fs::exists(private_storage_path(path)); }
std::string path_text(fs::path const& path)
{
    auto value = path.u8string(); return {reinterpret_cast<char const*>(value.data()), value.size()};
}
fs::path path_from_text(std::string const& value)
{ return fs::path(reinterpret_cast<char8_t const*>(value.c_str())); }
void require(bool value, char const* message)
{ if (!value) throw std::runtime_error(message); }
using Key = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
using Certificate = std::unique_ptr<X509, decltype(&X509_free)>;
using Bio = std::unique_ptr<BIO, decltype(&BIO_free)>;
struct Identity
{
    Key key{nullptr, EVP_PKEY_free};
    Certificate cert{nullptr, X509_free};
};
struct File
{
#ifdef _WIN32
    HANDLE fd = INVALID_HANDLE_VALUE;
    ~File() { if (fd != INVALID_HANDLE_VALUE) ::CloseHandle(fd); }
#else
    int fd;
    ~File() { if (fd >= 0) ::close(fd); }
#endif
};
#ifndef _WIN32
bool owner_only(struct stat const& status)
{ return status.st_uid == ::geteuid() && !(status.st_mode & 0077); }
void sync_directory(fs::path const& path)
{
    File directory{::open(path.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW)};
    require(directory.fd >= 0 && !file_io::flush(directory.fd), "cannot sync pool configuration directory");
}
#endif
void remove_file(fs::path const& path, bool optional = true)
{
#ifdef _WIN32
    auto const native = private_storage_path(path);
    if (!::DeleteFileW(native.c_str()))
    {
        auto const error = ::GetLastError();
        if (optional && error == ERROR_FILE_NOT_FOUND) return;
        throw fs::filesystem_error("remove pool file", path, {static_cast<int>(error), std::system_category()});
    }
#else
    require(!::unlink(path.c_str()) || (optional && errno == ENOENT), "cannot remove pool file");
#endif
}
void replace_file(fs::path const& temporary, fs::path const& destination)
{
#ifdef _WIN32
    pos2gpu::move_private_path(temporary, destination, true);
#else
    require(!::rename(temporary.c_str(), destination.c_str()), "cannot replace pool file");
    sync_directory(destination.parent_path());
#endif
}
using StagedPoolFiles = std::map<fs::path, file_io::Stat>;
void write_private(fs::path const& path, std::span<uint8_t const> bytes, StagedPoolFiles* staged = nullptr)
{
#ifdef _WIN32
    (void)staged;
    File file{pos2gpu::create_private_file_handle(path)};
    while (!bytes.empty())
    {
        DWORD count = 0;
        require(::WriteFile(file.fd, bytes.data(), DWORD(std::min<size_t>(bytes.size(), MAXDWORD)), &count, nullptr) && count,
            "cannot write private pool file"); bytes = bytes.subspan(count);
    }
    require(::FlushFileBuffers(file.fd), "cannot sync private pool file");
#else
    File file{::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600)};
    require(file.fd >= 0, "cannot create private pool file (destination must not exist)");
    struct stat status{};
    if (::fstat(file.fd, &status))
        throw fs::filesystem_error("inspect new private pool file", path, {errno, std::generic_category()});
    if (staged) staged->emplace(path.filename(), status);
    if (!S_ISREG(status.st_mode) || status.st_nlink != 1 || !owner_only(status))
        throw pos2gpu::PrivateStorageUnavailable("cannot protect pool credentials in " + path_text(path.parent_path()) +
            ". Choose a directory that supports owner-only files");
    while (!bytes.empty())
    {
        auto count = ::write(file.fd, bytes.data(), bytes.size());
        if (count < 0 && errno == EINTR) continue;
        require(count > 0, "cannot write private pool file"); bytes = bytes.subspan(size_t(count));
    }
    require(!file_io::flush(file.fd), "cannot sync private pool file");
#endif
}
void write_private(fs::path const& path, std::string const& value, StagedPoolFiles* staged = nullptr)
{ write_private(path, {reinterpret_cast<uint8_t const*>(value.data()), value.size()}, staged); }
constexpr uint32_t private_file_limit = 1048576;
std::string read_private(fs::path const& path, bool allow_missing = false)
{
#ifdef _WIN32
    File file;
    try { file.fd = pos2gpu::create_private_file_handle(path, GENERIC_READ, OPEN_EXISTING); }
    catch (fs::filesystem_error const& e)
    {
        if (allow_missing && (e.code().value() == ERROR_FILE_NOT_FOUND || e.code().value() == ERROR_PATH_NOT_FOUND)) return {};
        throw;
    }
    LARGE_INTEGER size{};
    require(::GetFileSizeEx(file.fd, &size) && size.QuadPart > 0 && size.QuadPart <= private_file_limit,
        "private pool files must contain at most 1 MiB");
    std::string result(size_t(size.QuadPart), '\0'); size_t position = 0;
    while (position < result.size())
    {
        DWORD count = 0;
        require(::ReadFile(file.fd, result.data() + position, DWORD(result.size() - position), &count, nullptr) && count,
            "cannot read private pool file"); position += count;
    }
    return result;
#else
    File file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW)};
    if (allow_missing && file.fd < 0 && errno == ENOENT) return {};
    struct stat status{};
    require(file.fd >= 0 && !::fstat(file.fd, &status) && S_ISREG(status.st_mode) &&
        owner_only(status) && status.st_size > 0 && status.st_size <= private_file_limit,
        "pool files must be owned by this user, private (mode 600), and at most 1 MiB");
    std::string result(size_t(status.st_size), '\0'); size_t position = 0;
    while (position < result.size())
    {
        auto count = ::read(file.fd, result.data() + position, result.size() - position);
        if (count < 0 && errno == EINTR) continue;
        require(count > 0, "cannot read private pool file"); position += size_t(count);
    }
    return result;
#endif
}
std::string pem(X509* value)
{
    Bio output(BIO_new(BIO_s_mem()), BIO_free);
    require(output && PEM_write_bio_X509(output.get(), value) == 1, "cannot encode pool certificate");
    char* bytes = nullptr; auto size = BIO_get_mem_data(output.get(), &bytes); return {bytes, size_t(size)};
}
std::string pem(EVP_PKEY* value)
{
    Bio output(BIO_new(BIO_s_mem()), BIO_free);
    require(output && PEM_write_bio_PrivateKey(output.get(), value, nullptr, nullptr, 0, nullptr, nullptr) == 1,
        "cannot encode pool key");
    char* bytes = nullptr; auto size = BIO_get_mem_data(output.get(), &bytes); return {bytes, size_t(size)};
}
std::string expires(X509* value)
{
    Bio output(BIO_new(BIO_s_mem()), BIO_free);
    require(output && ASN1_TIME_print(output.get(), X509_get0_notAfter(value)) == 1, "cannot read pool certificate expiry");
    char* data = nullptr; auto size = BIO_get_mem_data(output.get(), &data);
    require(size > 0 && size <= 128, "invalid pool certificate expiry"); return {data, size_t(size)};
}
Certificate read_certificate(std::string const& value)
{
    Bio input(BIO_new_mem_buf(value.data(), int(value.size())), BIO_free);
    Certificate result(input ? PEM_read_bio_X509(input.get(), nullptr, nullptr, nullptr) : nullptr, X509_free);
    require(bool(result), "invalid pool certificate"); return result;
}
Key read_key(std::string const& value)
{
    Bio input(BIO_new_mem_buf(value.data(), int(value.size())), BIO_free);
    Key result(input ? PEM_read_bio_PrivateKey(input.get(), nullptr,
        [](char*, int, int, void*) { return 0; }, nullptr) : nullptr, EVP_PKEY_free);
    require(bool(result), "invalid pool key"); return result;
}
std::string fingerprint(X509* certificate)
{
    std::array<uint8_t, 32> digest{}; unsigned size = 0;
    require(X509_digest(certificate, EVP_sha256(), digest.data(), &size) == 1 && size == digest.size(),
        "cannot identify pool authority");
    std::string result;
    for (auto byte : digest) { result += "0123456789abcdef"[byte >> 4]; result += "0123456789abcdef"[byte & 15]; }
    return result;
}
std::string server_name(std::string const& pool_id)
{ return "xchplot2-pool-" + pool_id.substr(0, 32) + ".local"; }
void extension(X509* certificate, X509* issuer, int id, std::string const& value)
{
    X509V3_CTX context{}; X509V3_set_ctx(&context, issuer, certificate, nullptr, nullptr, 0);
    std::unique_ptr<X509_EXTENSION, decltype(&X509_EXTENSION_free)> item(
        X509V3_EXT_conf_nid(nullptr, &context, id, const_cast<char*>(value.c_str())), X509_EXTENSION_free);
    require(item && X509_add_ext(certificate, item.get(), -1) == 1, "cannot create pool certificate extension");
}
Identity issue(std::string const& node, Identity const* authority = nullptr, EVP_PKEY* public_key = nullptr)
{
    Identity result; result.key.reset(EVP_EC_gen("prime256v1")); result.cert.reset(X509_new());
    require(result.key && result.cert, "cannot create pool identity");
    std::array<unsigned char, 20> serial{};
    require(RAND_bytes(serial.data(), serial.size()) == 1, "cannot create pool certificate serial");
    serial[0] &= 0x7f;
    std::unique_ptr<BIGNUM, decltype(&BN_free)> number(BN_bin2bn(serial.data(), serial.size(), nullptr), BN_free);
    require(number && BN_to_ASN1_INTEGER(number.get(), X509_get_serialNumber(result.cert.get())) &&
        X509_set_version(result.cert.get(), 2) == 1 &&
        X509_gmtime_adj(X509_getm_notBefore(result.cert.get()), -300) &&
        X509_gmtime_adj(X509_getm_notAfter(result.cert.get()), (authority ? 1L : 10L) * 365 * 24 * 3600) &&
        X509_set_pubkey(result.cert.get(), public_key ? public_key : result.key.get()) == 1, "cannot prepare pool identity");
    if (authority && ASN1_TIME_compare(X509_get0_notAfter(result.cert.get()), X509_get0_notAfter(authority->cert.get())) > 0)
        require(X509_set1_notAfter(result.cert.get(), X509_get0_notAfter(authority->cert.get())) == 1, "cannot bound node certificate by pool authority validity");
    std::unique_ptr<X509_NAME, decltype(&X509_NAME_free)> subject(X509_NAME_new(), X509_NAME_free);
    require(subject && X509_NAME_add_entry_by_txt(subject.get(), "CN", MBSTRING_ASC,
        reinterpret_cast<unsigned char const*>(node.c_str()), -1, -1, 0) == 1 &&
        X509_set_subject_name(result.cert.get(), subject.get()) == 1, "cannot name pool certificate");
    auto issuer = authority ? authority->cert.get() : result.cert.get();
    auto signing_key = authority ? authority->key.get() : result.key.get();
    require(X509_set_issuer_name(result.cert.get(), X509_get_subject_name(issuer)) == 1, "cannot set pool issuer");
    extension(result.cert.get(), issuer, NID_basic_constraints, authority ? "critical,CA:FALSE" : "critical,CA:TRUE,pathlen:0");
    extension(result.cert.get(), issuer, NID_key_usage, authority ? "critical,digitalSignature" : "critical,keyCertSign,cRLSign");
    extension(result.cert.get(), issuer, NID_subject_key_identifier, "hash");
    if (authority)
    {
        extension(result.cert.get(), issuer, NID_ext_key_usage, "serverAuth,clientAuth");
        extension(result.cert.get(), issuer, NID_authority_key_identifier, "keyid:always");
        extension(result.cert.get(), issuer, NID_subject_alt_name,
            "DNS:xchplot2-" + node + ".local,DNS:" + server_name(fingerprint(issuer)));
    }
    require(X509_sign(result.cert.get(), signing_key, EVP_sha256()) > 0, "cannot sign pool certificate");
    return result;
}
void validate_name(std::string const& name)
{
    require(printable_name(name, 64), "pool machine name must contain 1..64 printable bytes");
}
void validate_node(std::string const& node)
{ require(node.size() == 32 && node.find_first_not_of("0123456789abcdef") == node.npos, "invalid pool node identity"); }
void validate_defaults(ComputeDefaults const& value)
{
    require(value.worker_pool.empty() || (value.worker_pool.size() == 64 &&
        value.worker_pool.find_first_not_of("0123456789abcdef") == value.worker_pool.npos), "invalid saved worker pool ID");
    require(value.broker_policy <= PairingPolicy::Invite && value.join_policy <= PairingPolicy::Invite, "invalid saved enrollment policy");
    require(value.worker_lifetime <= WorkerLifetime::Stopped && value.worker_arguments.size() <= 128 &&
        std::all_of(value.worker_arguments.begin(), value.worker_arguments.end(), [](auto const& argument)
        { return argument.size() <= 4096 && argument.find('\0') == argument.npos; }), "invalid saved worker launch arguments");
    if (!value.broker.empty()) (void)parse_endpoint(value.broker);
    require(value.cpus <= 1024 && value.slots <= 1024 && value.max_brokers && value.max_brokers <= 4096 &&
        value.broker_port && (!value.worker_port || value.worker_port != value.broker_port) &&
        (value.backend == "auto" || value.backend == "cpu" || value.backend == "gpu"),
        "invalid saved compute resources");
    require(value.interfaces.size() <= 32, "too many compute network interfaces");
    for (auto const& name : value.interfaces)
        require(valid_saved_interface(name), "invalid compute network interface name");
}
std::string profile(std::string const& name, std::string const& node, ComputeDefaults const& defaults, bool local_fill_seed, bool legacy_worker_selection = false)
{
    validate_name(name); validate_node(node); validate_defaults(defaults);
    std::ostringstream output;
    auto const version = local_fill_seed ? (legacy_worker_selection ? 9 : 10) : 8;
    output << "xchplot2-compute-" << version << '\n' << std::quoted(name) << ' ' << node << '\n'
        << std::quoted(defaults.broker) << ' ' << defaults.cpus << ' ' << defaults.host_bytes << ' '
        << defaults.gpu_bytes << ' ' << defaults.backend << ' ' << defaults.discovery << ' ' << defaults.max_brokers
        << ' ' << defaults.broker_port << ' ' << defaults.worker_port
        << ' ' << pairing_policy_name(defaults.broker_policy) << ' ' << pairing_policy_name(defaults.join_policy)
        << ' ' << std::quoted(defaults.worker_pool) << ' ' << defaults.slots
        << ' ' << defaults.plotting_source << ' ' << worker_lifetime_name(defaults.worker_lifetime)
        << ' ' << defaults.worker_arguments.size() << ' ' << defaults.idle_only;
    if (local_fill_seed) output << (defaults.fill_only ? " local-fill-seed" : " selected-local-fill-seed");
    output << '\n';
    for (auto const& argument : defaults.worker_arguments) output << std::quoted(argument) << '\n';
    for (auto const& item : defaults.interfaces) output << std::quoted(item) << '\n';
    auto encoded = std::move(output).str();
    require(encoded.size() <= private_file_limit, "saved worker arguments exceed the compute profile size limit");
    return encoded;
}
void validate_identity(X509* ca, Identity const& identity, std::string const& node, bool allow_expired = false)
{
    require(X509_check_ca(ca) > 0 && X509_check_private_key(identity.cert.get(), identity.key.get()) == 1,
        "pool certificate and key do not match");
    std::unique_ptr<X509_STORE, decltype(&X509_STORE_free)> store(X509_STORE_new(), X509_STORE_free);
    std::unique_ptr<X509_STORE_CTX, decltype(&X509_STORE_CTX_free)> context(X509_STORE_CTX_new(), X509_STORE_CTX_free);
    require(store && context && X509_STORE_add_cert(store.get(), ca) == 1 &&
        X509_STORE_CTX_init(context.get(), store.get(), identity.cert.get(), nullptr) == 1,
        "cannot verify pool invitation");
    X509_STORE_CTX_set_purpose(context.get(), X509_PURPOSE_SSL_CLIENT);
    if (allow_expired) X509_VERIFY_PARAM_set_flags(X509_STORE_CTX_get0_param(context.get()), X509_V_FLAG_NO_CHECK_TIME);
    auto const host = server_name(fingerprint(ca)), node_host = "xchplot2-" + node + ".local";
    require(X509_verify_cert(context.get()) == 1 &&
        X509_check_host(identity.cert.get(), host.c_str(), host.size(), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT, nullptr) == 1 &&
        X509_check_host(identity.cert.get(), node_host.c_str(), node_host.size(), X509_CHECK_FLAG_NEVER_CHECK_SUBJECT, nullptr) == 1,
        "pool certificate is expired, untrusted, or belongs to another node");
}
constexpr uint32_t member_limit = 1024;
constexpr char policy_marker[] = "\n# xchplot2-compute-policy-1 ";
constexpr char request_marker[] = "\n# xchplot2-compute-renewal-request-1 ";
struct Policy
{
    uint64_t generation = 0;
    std::vector<PoolMember> members;
    std::vector<uint8_t> encoded;
};
std::span<uint8_t const> bytes(std::string const& value)
{ return {reinterpret_cast<uint8_t const*>(value.data()), value.size()}; }
std::vector<uint8_t> signature(EVP_PKEY* key, std::span<uint8_t const> data)
{
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    size_t size = 0;
    require(context && EVP_DigestSignInit(context.get(), nullptr, EVP_sha256(), nullptr, key) == 1 &&
        EVP_DigestSign(context.get(), nullptr, &size, data.data(), data.size()) == 1 && size <= 1024,
        "cannot sign pool membership data");
    std::vector<uint8_t> result(size);
    require(EVP_DigestSign(context.get(), result.data(), &size, data.data(), data.size()) == 1,
        "cannot sign pool membership data");
    result.resize(size); return result;
}
void verify_signature(EVP_PKEY* key, std::span<uint8_t const> data, std::span<uint8_t const> signed_data)
{
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(context && EVP_DigestVerifyInit(context.get(), nullptr, EVP_sha256(), nullptr, key) == 1 &&
        EVP_DigestVerify(context.get(), signed_data.data(), signed_data.size(), data.data(), data.size()) == 1,
        "invalid pool membership signature");
}
std::vector<uint8_t> signed_data(std::span<uint8_t const> payload, EVP_PKEY* key)
{
    Writer output(policy_limit); output.bytes(payload); output.bytes(signature(key, payload)); return output.data();
}
std::string hex(std::span<uint8_t const> data)
{
    std::string result; result.reserve(data.size() * 2);
    for (auto value : data) { result += "0123456789abcdef"[value >> 4]; result += "0123456789abcdef"[value & 15]; }
    return result;
}
std::string digest(std::span<uint8_t const> data)
{
    std::array<uint8_t, 32> value{}; unsigned size = 0;
    require(EVP_Digest(data.data(), data.size(), value.data(), &size, EVP_sha256(), nullptr) == 1 && size == value.size(),
        "cannot identify pool renewal request"); return hex(value);
}
std::vector<uint8_t> unhex(std::string_view value)
{
    require(value.size() <= policy_limit * 2 && !(value.size() & 1), "invalid saved pool policy");
    std::vector<uint8_t> result; result.reserve(value.size() / 2);
    auto digit = [](char c) -> uint8_t
    {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        require(c >= 'a' && c <= 'f', "invalid saved pool policy"); return uint8_t(c - 'a' + 10);
    };
    for (size_t i = 0; i < value.size(); i += 2) result.push_back(uint8_t((digit(value[i]) << 4) | digit(value[i + 1])));
    return result;
}
Policy decode_policy(std::span<uint8_t const> encoded, X509* ca)
{
    Policy result;
    if (encoded.empty()) return result;
    require(encoded.size() <= policy_limit, "pool policy exceeds its byte limit");
    Reader envelope(encoded); auto payload = envelope.bytes(policy_limit); auto signed_bytes = envelope.bytes(1024); envelope.finish();
    Key key(X509_get_pubkey(ca), EVP_PKEY_free); verify_signature(key.get(), payload, signed_bytes);
    Reader input(payload);
    require(input.string(64) == "xchplot2-compute-policy-1" && input.string(64) == fingerprint(ca), "pool policy belongs to another authority");
    result.generation = input.u64(); auto count = input.u32();
    require(result.generation && count && count <= member_limit, "invalid pool policy generation or member count");
    for (uint32_t i = 0; i < count; ++i)
    {
        PoolMember member{input.string(32), input.string(64), input.string(64), false}; auto revoked = input.u8();
        validate_node(member.node_id); validate_name(member.name);
        require(member.certificate.size() == 64 && member.certificate.find_first_not_of("0123456789abcdef") == member.certificate.npos && revoked <= 1 &&
            (result.members.empty() || result.members.back().node_id < member.node_id), "invalid or unordered pool member");
        member.revoked = revoked; result.members.push_back(std::move(member));
    }
    input.finish(); result.encoded.assign(encoded.begin(), encoded.end()); return result;
}
void sign_policy(Policy& policy, Identity const& authority)
{
    require(policy.generation < std::numeric_limits<uint64_t>::max() && policy.members.size() <= member_limit, "pool policy capacity exhausted");
    std::sort(policy.members.begin(), policy.members.end(), [](auto const& a, auto const& b) { return a.node_id < b.node_id; });
    Writer payload(policy_limit); payload.string("xchplot2-compute-policy-1"); payload.string(fingerprint(authority.cert.get()));
    payload.u64(++policy.generation); payload.u32(uint32_t(policy.members.size()));
    for (auto const& member : policy.members)
    { payload.string(member.node_id); payload.string(member.name); payload.string(member.certificate); payload.u8(member.revoked); }
    policy.encoded = signed_data(payload.data(), authority.key.get());
}
std::string credential_text(fs::path const& directory)
{
    auto credentials = read_private(directory / "credentials.pem", true);
    if (!credentials.empty()) return credentials;
    return read_private(directory / "cert.pem") + read_private(directory / "key.pem");
}
std::string_view policy_text(std::string const& text)
{
    auto position = text.find(policy_marker);
    if (position == text.npos) return {};
    auto encoded = std::string_view(text).substr(position + sizeof(policy_marker) - 1);
    require(!encoded.empty() && encoded.back() == '\n', "invalid saved pool policy"); encoded.remove_suffix(1);
    return encoded;
}
Policy saved_policy(fs::path const& directory, X509* ca)
{
    auto credentials = credential_text(directory);
    return decode_policy(unhex(policy_text(credentials)), ca);
}
void check_member(Policy const& policy, std::string const& node, std::string const& certificate)
{
    validate_node(node);
    auto found = std::lower_bound(policy.members.begin(), policy.members.end(), node,
        [](PoolMember const& member, std::string const& id) { return member.node_id < id; });
    require(found == policy.members.end() || found->node_id != node || (!found->revoked && found->certificate == certificate),
        "pool member or certificate has been revoked");
}
Identity saved_identity(fs::path const& directory)
{
    auto text = credential_text(directory); Identity identity;
    identity.cert = read_certificate(text); identity.key = read_key(text); return identity;
}
void save_credentials(fs::path const& directory, Identity const& identity, Policy const& policy)
{
    auto temporary = directory / ("credentials.partial." + random_token());
    try
    {
        auto encoded = pem(identity.cert.get()) + pem(identity.key.get());
        if (!policy.encoded.empty()) encoded += policy_marker + hex(policy.encoded) + '\n';
        write_private(temporary, encoded);
        replace_file(temporary, directory / "credentials.pem");
    }
    catch (...) { std::error_code ignored; fs::remove(private_storage_path(temporary), ignored); throw; }
}
struct PoolLock
{
    File file;
    bool held = false;
#ifdef _WIN32
    explicit PoolLock(fs::path const& directory, char const* name = "membership.lock", bool wait = true) :
        file{pos2gpu::create_private_file_handle(directory / name, GENERIC_READ | GENERIC_WRITE, OPEN_ALWAYS, 0, FILE_SHARE_READ | FILE_SHARE_WRITE)}
    {
        OVERLAPPED position{};
        held = ::LockFileEx(file.fd, LOCKFILE_EXCLUSIVE_LOCK | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY), 0, 1, 0, &position);
        require(held || (!wait && ::GetLastError() == ERROR_LOCK_VIOLATION), "cannot lock private pool state");
    }
#else
    explicit PoolLock(fs::path const& directory, char const* name = "membership.lock", bool wait = true) :
        file{::open((directory / name).c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600)}
    {
        struct stat status{};
        require(file.fd >= 0 && !::fstat(file.fd, &status) && S_ISREG(status.st_mode) && owner_only(status),
            "cannot open private pool lock");
        int result; do { result = ::flock(file.fd, LOCK_EX | (wait ? 0 : LOCK_NB)); } while (result && errno == EINTR);
        held = !result;
        require(held || (!wait && (errno == EAGAIN || errno == EWOULDBLOCK)), "cannot lock private pool state");
    }
#endif
};
Identity authority_identity(PoolIdentity const& pool)
{
    require(pool.can_invite, "run this command on the machine that initialized the pool");
    Identity result; result.cert = read_certificate(read_private(pool.directory / "ca.pem")); result.key = read_key(read_private(pool.directory / "authority.key"));
    require(X509_check_private_key(result.cert.get(), result.key.get()) == 1, "pool authority key does not match");
    require(X509_cmp_current_time(X509_get0_notAfter(result.cert.get())) > 0 && X509_cmp_current_time(X509_get0_notBefore(result.cert.get())) <= 0,
        "pool authority certificate is expired or not yet valid; create a new pool and re-enroll its members"); return result;
}
void register_member(Policy& policy, std::string const& node, std::string const& name, X509* certificate)
{
    auto found = std::find_if(policy.members.begin(), policy.members.end(), [&](auto const& member) { return member.node_id == node; });
    if (found == policy.members.end())
    { require(policy.members.size() < member_limit, "pool membership registry is full"); policy.members.push_back({node, name, fingerprint(certificate), false}); }
    else { require(!found->revoked, "pool member has been revoked"); found->certificate = fingerprint(certificate); }
}
Policy authority_policy(PoolIdentity const& pool, Identity const& authority)
{
    require(!storage_exists(pool.directory / "invitation.pending"), "finish the pending compute invite export before changing pool membership");
    require(!storage_exists(pool.directory / "renewal.pending"), "finish the pending compute renew-sign export before changing pool membership");
    auto result = saved_policy(pool.directory, authority.cert.get());
    if (!result.generation)
    {
        auto identity = saved_identity(pool.directory); register_member(result, pool.node_id, pool.name, identity.cert.get());
    }
    return result;
}
bool active_member(Policy const& policy, std::string const& node, std::string const& certificate)
{
    auto found = std::find_if(policy.members.begin(), policy.members.end(), [&](auto const& member) { return member.node_id == node; });
    return found != policy.members.end() && !found->revoked && found->certificate == certificate;
}
struct Renewal
{
    Identity identity;
    Policy policy;
    std::string request;
};
Renewal decode_renewal(std::span<uint8_t const> encoded, X509* ca, std::string const& pool, std::string const& node)
{
    Reader envelope(encoded); auto payload = envelope.bytes(policy_limit); auto signed_bytes = envelope.bytes(1024); envelope.finish();
    Key authority(X509_get_pubkey(ca), EVP_PKEY_free); verify_signature(authority.get(), payload, signed_bytes);
    Reader input(payload); Renewal result;
    require(input.string(64) == "xchplot2-compute-renewal-2" && input.string(64) == pool && input.string(32) == node,
        "replacement credentials belong to another pool or node");
    result.request = input.string(64);
    require(result.request.size() == 64 && result.request.find_first_not_of("0123456789abcdef") == result.request.npos,
        "invalid replacement renewal request identity");
    result.identity.cert = read_certificate(input.string(65536)); result.identity.key.reset(X509_get_pubkey(result.identity.cert.get()));
    result.policy = decode_policy(input.bytes(policy_limit), ca); input.finish(); validate_identity(ca, result.identity, node);
    require(active_member(result.policy, node, fingerprint(result.identity.cert.get())), "replacement certificate is not active in its signed policy");
    return result;
}
void export_private(fs::path const& destination, std::span<uint8_t const> value, bool* published = nullptr)
{
    auto const temporary = destination.parent_path() / (".partial." + random_token());
    try
    {
        write_private(temporary, value);
#ifdef _WIN32
        pos2gpu::move_private_path(temporary, destination, false);
        if (published) *published = true;
#else
        if (file_io::publish_temporary_file(temporary, destination, false, published))
            throw fs::filesystem_error("publish pool export", destination, {errno, std::generic_category()});
        sync_directory(destination.has_parent_path() ? destination.parent_path() : fs::path("."));
#endif
    }
    catch (...) { std::error_code ignored; fs::remove(private_storage_path(temporary), ignored); throw; }
}
PoolIdentity publish(fs::path const& directory, std::string const& name, std::string const& node,
    std::string const& ca, Identity const& identity, std::string const& authority = {}, Policy const& policy = {},
    ComputeDefaults const& defaults = {}, bool local_fill_seed = false)
{
    require(!directory.empty() && !directory.filename().empty() && directory.filename() != "." && directory.filename() != "..",
        "pool directory must have a name");
    auto const parent = directory.has_parent_path() ? directory.parent_path() : fs::path(".");
    fs::create_directories(private_storage_path(parent, true));
#ifdef _WIN32
    auto const temporary = parent / (".partial." + random_token());
    pos2gpu::create_private_directory(temporary);
#else
    std::string temporary = (parent / ".partial.XXXXXX").string();
    if (!::mkdtemp(temporary.data()))
        throw fs::filesystem_error("create private pool configuration directory", parent, {errno, std::generic_category()});
    File held{::open(temporary.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW)};
    struct stat status{};
    if (held.fd < 0 || ::fstat(held.fd, &status)) {
        int const error = errno;
        throw fs::filesystem_error("inspect new private pool directory", temporary, {error, std::generic_category()});
    }
    if (!owner_only(status)) {
        struct stat named{};
        if (!::lstat(temporary.c_str(), &named) && file_io::same_file(status, named)) ::rmdir(temporary.c_str());
        throw pos2gpu::PrivateStorageUnavailable("cannot protect pool credentials in " + path_text(parent) +
            ". Use the default account directory or choose a location that supports owner-only directories");
    }
#endif
    StagedPoolFiles staged;
    try
    {
        write_private(fs::path(temporary) / "ca.pem", ca, &staged);
        auto encoded = pem(identity.cert.get()) + pem(identity.key.get());
        if (!policy.encoded.empty()) encoded += policy_marker + hex(policy.encoded) + '\n';
        write_private(fs::path(temporary) / "credentials.pem", encoded, &staged);
        if (!authority.empty()) write_private(fs::path(temporary) / "authority.key", authority, &staged);
        write_private(fs::path(temporary) / "profile", profile(name, node, defaults, local_fill_seed), &staged);
#ifdef _WIN32
        pos2gpu::move_private_path(temporary, directory, false);
#else
        sync_directory(temporary);
        if (file_io::rename_file(fs::path(temporary), directory, false)) {
            int const error = errno;
            if (error == EOPNOTSUPP || error == ENOSYS || error == EINVAL)
                throw std::runtime_error("cannot publish the pool configuration in " + path_text(parent) +
                    ". Use the default account directory or choose a filesystem with exclusive directory rename");
            throw fs::filesystem_error("publish pool configuration", directory, {error, std::generic_category()});
        }
        sync_directory(parent);
#endif
    }
    catch (...) {
#ifdef _WIN32
        pos2gpu::discard_private_tree(temporary);
#else
        struct stat named{};
        if (!::lstat(temporary.c_str(), &named) && file_io::same_file(status, named)) {
            // The parent can be shared. Unlink only the files this writer created.
            for (auto const& [filename, created] : staged)
                if (!::fstatat(held.fd, filename.c_str(), &named, AT_SYMLINK_NOFOLLOW) && file_io::same_file(created, named))
                    (void)::unlinkat(held.fd, filename.c_str(), 0);
            // Preserve the original setup error. If writeback fails, retain
            // the directory so its blocks cannot be reused with pending entries.
            if (!file_io::flush(held.fd) && !::lstat(temporary.c_str(), &named) && file_io::same_file(status, named))
                (void)::rmdir(temporary.c_str());
        }
#endif
        throw;
    }
    return *load_pool(directory);
}
} // namespace

std::filesystem::path pool_directory()
{
#ifdef _WIN32
    auto value = ::_wgetenv(L"XDG_CONFIG_HOME");
    if (value && fs::path(value).is_absolute()) return fs::path(value) / "xchplot2/compute";
    value = ::_wgetenv(L"LOCALAPPDATA");
    if (value && fs::path(value).is_absolute()) return fs::path(value) / "xchplot2/compute";
#else
    auto value = std::getenv("XDG_CONFIG_HOME");
    if (value && fs::path(value).is_absolute()) return fs::path(value) / "xchplot2/compute";
    value = std::getenv("HOME");
    if (value && fs::path(value).is_absolute()) return fs::path(value) / ".config/xchplot2/compute";
#endif
    return {};
}
std::string machine_name()
{
#ifdef _WIN32
    wchar_t name[256]{}; DWORD size = 256;
    if (!::GetComputerNameW(name, &size)) return "this machine";
    auto text = fs::path(std::wstring(name, size)).u8string();
    return std::string(reinterpret_cast<char const*>(text.data()), text.size()).substr(0, 64);
#else
    char name[256]{}; if (::gethostname(name, sizeof(name) - 1)) return "this machine";
    return std::string(name).substr(0, 64);
#endif
}
void require_pool_directory(fs::path const& directory)
{
    require(!directory.empty(), "no per-account directory for saved compute setup; specify --directory DIR "
        "(--compute-directory DIR on plotting commands)");
}
static bool private_directory_exists(fs::path const& directory)
{
#ifdef _WIN32
    try { File saved{pos2gpu::open_private_directory(directory)}; }
    catch (fs::filesystem_error const& e)
    {
        if (e.code().value() == ERROR_FILE_NOT_FOUND || e.code().value() == ERROR_PATH_NOT_FOUND) return false;
        throw;
    }
#else
    struct stat status{};
    if (::lstat(directory.c_str(), &status))
    { if (errno == ENOENT) return {}; throw std::runtime_error("cannot inspect pool configuration directory"); }
    require(S_ISDIR(status.st_mode) && owner_only(status),
        "pool configuration directory must be owned by this user and private (mode 700)");
#endif
    return true;
}
static PoolIdentity read_profile(fs::path const& directory)
{
    PoolIdentity result; result.directory = directory;
    std::istringstream input(read_private(directory / "profile")); std::string version;
    auto& defaults = result.defaults;
    require(bool(input >> version >> std::quoted(result.name) >> result.node_id >> std::quoted(defaults.broker)
        >> defaults.cpus >> defaults.host_bytes >> defaults.gpu_bytes >> defaults.backend >> defaults.discovery) &&
        (version == "xchplot2-compute-10" || (version.size() == std::string_view("xchplot2-compute-1").size() &&
        version.starts_with("xchplot2-compute-") && version.back() >= '1' && version.back() <= '9')), "invalid saved pool profile");
    auto const format = version == "xchplot2-compute-10" ? 10 : version.back() - '0';
    result.legacy_worker_selection = format == 9;
    if (format >= 2) require(bool(input >> defaults.max_brokers), "invalid saved compute broker limit");
    if (format >= 3)
        require(bool(input >> defaults.broker_port >> defaults.worker_port), "invalid saved compute listener ports");
    if (format >= 4)
    {
        std::string broker, join; require(bool(input >> broker >> join), "missing saved enrollment policy");
        defaults.broker_policy = parse_pairing_policy(broker); defaults.join_policy = parse_pairing_policy(join);
    }
    if (format >= 5)
        require(bool(input >> std::quoted(defaults.worker_pool)), "missing saved worker pool");
    if (format >= 6) require(bool(input >> defaults.slots), "missing saved worker slot limit");
    if (format >= 7)
    {
        std::string lifetime; unsigned count;
        require(bool(input >> defaults.plotting_source >> lifetime >> count) && count <= 128, "invalid saved compute roles");
        if (format >= 8) require(bool(input >> defaults.idle_only), "invalid worker idle policy");
        if (format >= 9)
        {
            std::string scope;
            require(bool(input >> scope) && (scope == "local-fill-seed" || scope == "selected-local-fill-seed"), "invalid fill seed namespace");
            result.local_fill_seed = true;
            defaults.fill_only = scope == "local-fill-seed";
        }
        for (auto value : {WorkerLifetime::Legacy, WorkerLifetime::Foreground, WorkerLifetime::Background, WorkerLifetime::Stopped})
            if (lifetime == worker_lifetime_name(value)) defaults.worker_lifetime = value;
        require(lifetime == worker_lifetime_name(defaults.worker_lifetime), "invalid saved worker lifetime");
        for (unsigned i = 0; i < count; ++i)
        {
            std::string argument; require(bool(input >> std::quoted(argument)), "missing saved worker launch argument");
            defaults.worker_arguments.push_back(std::move(argument));
        }
    }
    else
    {
        defaults.plotting_source = true; // Earlier plotting jobs used every enrollment.
        defaults.worker_lifetime = WorkerLifetime::Legacy;
    }
    input >> std::ws;
    while (input.peek() != std::char_traits<char>::eof())
    {
        std::string name; require(bool(input >> std::quoted(name)), "invalid saved pool interface");
        defaults.interfaces.push_back(std::move(name)); input >> std::ws;
    }
    validate_name(result.name); validate_node(result.node_id); validate_defaults(defaults);
    return result;
}
static fs::path enrollment_directory(fs::path const& path)
{
    require_pool_directory(path);
#ifdef _WIN32
    auto directory = pos2gpu::full_windows_path(path);
#else
    auto directory = file_io::normalized_absolute(path);
#endif
    // Keep the final name visible to lstat / OPEN_REPARSE_POINT even when
    // the caller appended a directory separator.
    return directory.has_filename() ? directory : directory.parent_path();
}
std::optional<PoolIdentity> load_pool(fs::path const& path)
{
    if (path.empty()) return {};
    auto const directory = enrollment_directory(path);
    if (!private_directory_exists(directory)) return {};
    auto result = read_profile(directory);
    auto ca = read_certificate(read_private(directory / "ca.pem"));
    auto identity = saved_identity(directory); validate_identity(ca.get(), identity, result.node_id, true);
    result.certificate_expired = X509_cmp_current_time(X509_get0_notAfter(identity.cert.get())) <= 0 ||
        X509_cmp_current_time(X509_get0_notBefore(identity.cert.get())) > 0;
    result.authority_expired = X509_cmp_current_time(X509_get0_notAfter(ca.get())) <= 0 || X509_cmp_current_time(X509_get0_notBefore(ca.get())) > 0;
    result.certificate_expires = expires(identity.cert.get()); result.authority_expires = expires(ca.get());
    result.pool_id = fingerprint(ca.get()); result.server_name = server_name(result.pool_id);
    auto bundled = storage_exists(directory / "credentials.pem");
    result.tls = {path_text(directory / "ca.pem"), path_text(directory / (bundled ? "credentials.pem" : "cert.pem")),
        path_text(directory / (bundled ? "credentials.pem" : "key.pem"))};
    result.tls.membership_directory = path_text(directory); result.policy_generation = saved_policy(directory, ca.get()).generation;
    result.can_invite = storage_exists(directory / "authority.key"); return result;
}
std::string const& PoolIdentity::worker_pool_id() const
{
    if (!defaults.worker_pool.empty() || (local_fill_seed && !legacy_worker_selection)) return defaults.worker_pool;
    // Older workers left the primary ID implicit, including after a foreground worker stopped.
    if (!local_fill_seed || defaults.worker_lifetime != WorkerLifetime::Stopped || !defaults.worker_arguments.empty() ||
        (!directory.empty() && storage_exists(directory / "worker-command.lock") && storage_exists(directory / "worker-running.lock")))
        return pool_id;
    return defaults.worker_pool;
}
PoolIdentity saved_worker_pool(PoolIdentity const& primary)
{
    auto const& id = primary.defaults.worker_pool;
    if (id.empty() || id == primary.pool_id) return primary;
    auto member = load_pool(primary.directory / ("pool-" + id));
    require(member && member->pool_id == id, "saved worker pool is unavailable; select a pool with compute join --tui");
    return std::move(*member);
}
static PoolIdentity issue_pool(fs::path const& directory, std::string const& name, bool local_fill_seed)
{
    validate_name(name); auto ca = issue("xchplot2 compute pool");
    auto node = random_token().substr(0, 32); auto identity = issue(node, &ca);
    Policy policy; register_member(policy, node, name, identity.cert.get()); sign_policy(policy, ca);
    ComputeDefaults defaults; defaults.plotting_source = true; defaults.fill_only = local_fill_seed;
    return publish(directory, name, node, pem(ca.cert.get()), identity, pem(ca.key.get()), policy, defaults, local_fill_seed);
}
PoolIdentity create_pool(fs::path const& directory, std::string const& name)
{ return issue_pool(directory, name, false); }
PoolIdentity open_or_create_pool(fs::path const& directory, std::string const& name, bool local_fill_seed)
{
    if (auto saved = load_pool(directory)) return std::move(*saved);
    try { return issue_pool(enrollment_directory(directory), name, local_fill_seed); }
    catch (fs::filesystem_error const& error)
    {
        if (error.code() != std::errc::file_exists && error.code() != std::errc::directory_not_empty) throw;
        // A simultaneous fill, create or enrollment published first. Authenticate its complete profile.
        if (auto saved = load_pool(directory)) return std::move(*saved);
        throw;
    }
}
namespace
{
struct Invitation
{
    std::string name, node, ca_text;
    Identity identity;
    Policy policy;
};
Invitation decode_invitation(std::span<uint8_t const> encoded, std::string_view selector)
{
    Reader input(encoded); auto version = input.string(64);
    require(version == "xchplot2-compute-invitation-1" || version == "xchplot2-compute-invitation-2", "unsupported pool invitation");
    Invitation result;
    result.name = input.string(64); result.node = input.string(32); validate_name(result.name); validate_node(result.node);
    result.ca_text = input.string(65536); auto ca = read_certificate(result.ca_text);
    require(selector.empty() || fingerprint(ca.get()).starts_with(selector), "invitation belongs to a different pool from --pool");
    result.identity.cert = read_certificate(input.string(65536)); result.identity.key = read_key(input.string(65536));
    if (version == "xchplot2-compute-invitation-2") result.policy = decode_policy(input.bytes(policy_limit), ca.get());
    input.finish(); return result;
}
}
static bool journal_path(fs::path const& destination, fs::path const& journal)
{
#ifdef _WIN32
    auto const target = pos2gpu::full_windows_path(destination);
    auto const name = target.filename().native(), reserved = journal.filename().native();
    if (::CompareStringOrdinal(name.c_str(), -1, reserved.c_str(), -1, TRUE) != CSTR_EQUAL) return false;
    auto const parent = target.parent_path(), issuer = journal.parent_path();
    std::error_code error;
    if (!fs::equivalent(private_storage_path(parent), private_storage_path(issuer), error))
    {
        if (error && error != std::errc::no_such_file_or_directory && error != std::errc::not_a_directory)
            throw fs::filesystem_error("compare issuance directory", parent, issuer, error);
        return false;
    }
    if (name == reserved) return true;
    File directory{pos2gpu::open_private_directory(issuer)};
    FILE_CASE_SENSITIVE_INFO info{};
    // FileCaseSensitiveInfo is missing from older SDK enumeration definitions.
    if (::GetFileInformationByHandleEx(directory.fd, FILE_INFO_BY_HANDLE_CLASS(23), &info, sizeof(info)))
        return !(info.Flags & FILE_CS_FLAG_CASE_SENSITIVE_DIR);
    auto const status = ::GetLastError();
    if (status == ERROR_INVALID_PARAMETER || status == ERROR_NOT_SUPPORTED || status == ERROR_INVALID_FUNCTION)
        return false; // The existing-file identity comparison below also covers these volumes.
    throw fs::filesystem_error("inspect issuance directory case sensitivity", issuer, {static_cast<int>(status), std::system_category()});
#else
    return fs::weakly_canonical(destination) == fs::weakly_canonical(journal);
#endif
}
static void check_issuance_destination(fs::path const& directory, fs::path const& destination)
{
    for (auto name : {"invitation.pending", "renewal.pending"})
        require(!journal_path(destination, directory / name), "export destination overlaps a membership issuance journal");
}
static void clear_issuance(fs::path const& journal)
{
    remove_file(journal, false);
#ifndef _WIN32
    sync_directory(journal.parent_path());
#endif
}
static void begin_issuance(fs::path const& journal, std::span<uint8_t const> record)
{
    bool published = false;
    try { export_private(journal, record, &published); }
    catch (...)
    {
        if (published) clear_issuance(journal); // The export has not started.
        throw;
    }
}
static void finish_issuance(PoolIdentity const& pool, X509* ca, Policy const& policy,
    fs::path const& journal, fs::path const& destination, std::span<uint8_t const> response, bool fresh)
{
    auto const current = saved_policy(pool.directory, ca);
    require((current.generation < UINT64_MAX && policy.generation == current.generation + 1) ||
        policy.encoded == current.encoded, "pending issuance conflicts with current policy");
    bool const existing = !fresh && storage_exists(destination);
    if (existing)
    {
        require(!fs::equivalent(private_storage_path(destination), private_storage_path(journal)),
            "export destination overlaps the issuance journal");
        require(std::ranges::equal(bytes(read_private(destination)), response), "export destination contains different data");
#ifndef _WIN32
        sync_directory(destination.has_parent_path() ? destination.parent_path() : fs::path("."));
#endif
    }
    else
    {
        bool published = false;
        try { export_private(destination, response, &published); }
        catch (...)
        {
            // A competing destination never received this response. Keep the
            // journal only for recovery of a prior or uncertain publication.
            if (fresh && !published) clear_issuance(journal);
            throw;
        }
    }
    if (policy.encoded != current.encoded)
    {
        try { save_credentials(pool.directory, saved_identity(pool.directory), policy); }
        catch (...)
        {
            if (!existing && saved_policy(pool.directory, ca).encoded == current.encoded &&
                std::ranges::equal(bytes(read_private(destination, true)), response)) remove_file(destination, false);
            throw;
        }
    }
    clear_issuance(journal);
}
void invite_pool(PoolIdentity const& pool, fs::path const& invitation, std::string const& name)
{
    validate_name(name); PoolLock lock(pool.directory); auto ca = authority_identity(pool);
    auto const journal = pool.directory / "invitation.pending";
    check_issuance_destination(pool.directory, invitation);
    auto saved = read_private(journal, true);
    bool const fresh = saved.empty();
    Policy policy;
    if (fresh)
    {
        policy = authority_policy(pool, ca);
        if (storage_exists(invitation))
        {
            require(fs::is_regular_file(fs::symlink_status(private_storage_path(invitation))), "invitation destination already exists");
            auto issued = decode_invitation(bytes(read_private(invitation)), pool.pool_id);
            validate_identity(ca.cert.get(), issued.identity, issued.node);
            auto const cert = fingerprint(issued.identity.cert.get());
            require(issued.name == name && issued.policy.generation && issued.policy.generation <= policy.generation &&
                (issued.policy.generation != policy.generation || issued.policy.encoded == policy.encoded) &&
                active_member(issued.policy, issued.node, cert) && active_member(policy, issued.node, cert) &&
                std::any_of(policy.members.begin(), policy.members.end(), [&](auto const& member) {
                    return member.node_id == issued.node && member.name == name;
                }), "invitation destination does not match this active member");
            return;
        }
        auto node = random_token().substr(0, 32); auto identity = issue(node, &ca);
        register_member(policy, node, name, identity.cert.get()); sign_policy(policy, ca);
        Writer output; output.string("xchplot2-compute-invitation-2"); output.string(name); output.string(node);
        output.string(pem(ca.cert.get())); output.string(pem(identity.cert.get())); output.string(pem(identity.key.get()));
        output.bytes(policy.encoded);
        saved.assign(reinterpret_cast<char const*>(output.data().data()), output.data().size());
        begin_issuance(journal, bytes(saved));
    }
    else
    {
        auto pending = decode_invitation(bytes(saved), pool.pool_id);
        require(pending.name == name, "finish the pending compute invite with its original member name");
        validate_identity(ca.cert.get(), pending.identity, pending.node);
        require(active_member(pending.policy, pending.node, fingerprint(pending.identity.cert.get())),
            "pending invitation has no active membership");
        policy = std::move(pending.policy);
    }

    finish_issuance(pool, ca.cert.get(), policy, journal, invitation, bytes(saved), fresh);
}
static PoolIdentity install_member(fs::path const& directory, JoinMode mode, ComputeDefaults const& initial,
    std::string const& name, std::string const& node, std::string const& ca_text, Identity const& identity, Policy const& policy)
{
    auto ca = read_certificate(ca_text); validate_identity(ca.get(), identity, node);
    auto member = std::find_if(policy.members.begin(), policy.members.end(), [&](auto const& value) { return value.node_id == node; });
    require(!policy.generation || (member != policy.members.end() && !member->revoked && member->certificate == fingerprint(identity.cert.get())),
        "invitation is not an active member of its signed policy");
    auto destination = directory;
    if (mode != JoinMode::Create)
    {
        auto const id = fingerprint(ca.get());
        auto saved = load_pool(directory);
        if (mode == JoinMode::AddPool && saved && saved->pool_id != id)
        {
            destination = directory / ("pool-" + id);
            saved = load_pool(destination);
        }
        if (saved)
        {
            require(saved->pool_id == id && saved->node_id == node,
                "invitation differs from this machine's saved compute enrollment");
            return std::move(*saved);
        }
    }
    return publish(destination, name, node, ca_text, identity, {}, policy, initial);
}
PoolIdentity join_pool(fs::path const& invitation, fs::path const& directory, JoinMode mode, ComputeDefaults const& initial,
    std::string_view pool_selector)
{
    auto saved = decode_invitation(bytes(read_private(invitation)), pool_selector);
    return install_member(directory, mode, initial, saved.name, saved.node, saved.ca_text, saved.identity, saved.policy);
}

namespace
{
uint64_t pairing_now()
{ return uint64_t(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count()); }
void check_pairing_time(uint64_t expires)
{
    auto now = pairing_now();
    require(expires > now && expires <= now + 360, "pairing request expired or clocks disagree; check the clocks and start pairing again");
}
std::string pairing_code(std::string const& hash)
{
    constexpr char alphabet[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    std::string result; unsigned bits = 0, value = 0;
    for (auto byte : unhex(hash.substr(0, 20)))
    {
        value = (value << 8) | byte; bits += 8;
        while (bits >= 5)
        {
            if (result.size() == 4 || result.size() == 9 || result.size() == 14) result += '-';
            bits -= 5; result += alphabet[(value >> bits) & 31];
        }
    }
    return result;
}
// Separate commitments for selecting the signed request and proving that the
// authority received the code from the operator. Neither reveals the code to
// the relay. Bind both to the exact applicant key, pool and request lifetime.
std::string pairing_confirmation(std::string_view domain, std::string const& binding, std::string_view input)
{
    std::string code;
    for (char c : input)
    {
        if (c == '-') continue;
        if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
        code += c;
    }
    if (code.size() != 16 || code.find_first_not_of("0123456789ABCDEFGHJKMNPQRSTVWXYZ") != code.npos) return {};
    Writer value(256); value.string(std::string(domain)); value.string(binding); value.string(code);
    return digest(value.data());
}
PairingRequest decode_pairing(std::span<uint8_t const> encoded, std::string const& pool_id, Key* public_key = nullptr)
{
    require(encoded.size() <= pairing_request_limit, "oversized pairing request");
    Reader envelope(encoded); auto body = envelope.bytes(pairing_request_limit); auto sig = envelope.bytes(128); envelope.finish();
    Reader in(body); PairingRequest result;
    auto version = in.string(32);
    require((version == "xchplot2-pair-1" || version == "xchplot2-pair-2") && in.string(64) == pool_id, "pairing request belongs to another pool");
    result.pool_id = pool_id; result.name = in.string(64); validate_name(result.name);
    result.purpose = in.string(16); require(result.purpose == "worker" || result.purpose == "plotter", "invalid pairing purpose");
    result.expires = in.u64(); check_pairing_time(result.expires);
    if (version == "xchplot2-pair-2") result.policy = PairingPolicy(in.u8());
    require(result.policy < PairingPolicy::Invite, "invalid policy for network enrollment");
    auto der = in.bytes(256); result.binding = digest(body.first(body.size() - in.remaining()));
    result.commitment = in.string(64); in.finish();
    require(result.commitment.size() == 64 && result.commitment.find_first_not_of("0123456789abcdef") == result.commitment.npos, "invalid pairing commitment");
    auto p = der.data();
    Key key(d2i_PUBKEY(nullptr, &p, long(der.size())), EVP_PKEY_free);
    char group[32]{}; size_t size = 0;
    require(key && p == der.data() + der.size() && EVP_PKEY_get_group_name(key.get(), group, sizeof(group), &size) == 1 &&
        std::string_view(group) == "prime256v1", "pairing requires a P-256 public key");
    verify_signature(key.get(), body, sig);
    result.digest = digest(body); result.reference = result.digest.substr(0, 12); result.encoded.assign(encoded.begin(), encoded.end());
    if (public_key) *public_key = std::move(key);
    return result;
}
}
PairingRequest read_pairing_request(std::span<uint8_t const> encoded, std::string const& pool_id)
{ return decode_pairing(encoded, pool_id); }
bool matches_pairing_code(PairingRequest const& request, std::string_view code)
{ return pairing_confirmation("xchplot2-pair-request", request.binding, code) == request.commitment; }
std::string public_pool_authority(PoolIdentity const& member)
{ return read_private(member.directory / "ca.pem"); }
static void ensure_pairing_directory(fs::path const& state)
{
    if (private_directory_exists(state)) return;
#ifdef _WIN32
    try { pos2gpu::create_private_directory(state); }
    catch (...) { if (!private_directory_exists(state)) throw; }
#else
    require(!::mkdir(state.c_str(), 0700) || errno == EEXIST, "cannot create private pairing directory");
#endif
    require(private_directory_exists(state), "cannot open private pairing directory");
}
static bool pairing_name_too_long(fs::path const& state)
{
#ifdef _WIN32
    auto const parent = private_storage_path(state.parent_path());
    File directory{::CreateFileW(parent.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr)};
    DWORD limit = 0;
    if (directory.fd == INVALID_HANDLE_VALUE || !::GetVolumeInformationByHandleW(directory.fd, nullptr, 0, nullptr, &limit, nullptr, nullptr, 0)) return false;
#else
    auto const limit = ::pathconf(state.parent_path().c_str(), _PC_NAME_MAX);
#endif
    return limit > 0 && state.filename().native().size() > size_t(limit);
}
PairingApplicant prepare_pairing(fs::path const& directory, std::string const& pool_id, std::string const& name, std::string const& purpose, PairingPolicy policy)
{
    validate_name(name);
    require(policy < PairingPolicy::Invite, "invitation required for enrollment");
    require(pool_id.size() == 64 && pool_id.find_first_not_of("0123456789abcdef") == pool_id.npos, "invalid pairing pool ID");
    auto const target = enrollment_directory(directory);
    require(target.has_filename(), "select a compute enrollment directory below the filesystem root");
    fs::create_directories(private_storage_path(target.parent_path(), true));
    auto state = target; state += ".pairing";
    try { ensure_pairing_directory(state); }
    catch (...)
    {
        if (!pairing_name_too_long(state)) throw;
        // Keep the complete enrollment name under a private parent when the
        // traditional sibling cannot fit in a single filesystem component.
        auto const parent = target.parent_path() / ".xchplot2-pairing";
        ensure_pairing_directory(parent);
        state = parent / target.filename();
        ensure_pairing_directory(state);
    }
    PoolLock lock(state); PairingApplicant applicant; applicant.pending = state / pool_id;
    auto saved = read_private(applicant.pending, true);
    if (!saved.empty())
    {
        Reader in(bytes(saved)); auto expires = in.u64();
        if (expires > pairing_now())
        {
            applicant.private_key = in.string(2048); applicant.ticket = in.string(64);
            applicant.request = read_pairing_request(in.bytes(pairing_request_limit), pool_id); applicant.code = in.string(19); in.finish();
            require(matches_pairing_code(applicant.request, applicant.code), "saved pairing code belongs to another request");
            require(applicant.request.name == name && applicant.request.purpose == purpose, "another pairing request for this pool is pending on this machine");
            if (applicant.request.policy >= policy) return applicant;
        }
        remove_file(applicant.pending);
    }
    Key key(EVP_EC_gen("prime256v1"), EVP_PKEY_free); require(bool(key), "cannot generate pairing key");
    std::array<unsigned char, 256> der{}; auto dest = der.data();
    auto size = i2d_PUBKEY(key.get(), nullptr); require(size > 0 && size <= int(der.size()) && i2d_PUBKEY(key.get(), &dest) == size, "cannot encode pairing public key");
    Writer body(pairing_request_limit); body.string(policy == PairingPolicy::Code ? "xchplot2-pair-1" : "xchplot2-pair-2");
    body.string(pool_id); body.string(name); body.string(purpose); body.u64(pairing_now() + 300);
    if (policy != PairingPolicy::Code) body.u8(uint8_t(policy));
    body.bytes(std::span(der).first(size));
    applicant.code = pairing_code(random_token());
    body.string(pairing_confirmation("xchplot2-pair-request", digest(body.data()), applicant.code));
    applicant.request = read_pairing_request(signed_data(body.data(), key.get()), pool_id);
    applicant.private_key = pem(key.get()); applicant.ticket = random_token();
    Writer record(8192); record.u64(applicant.request.expires); record.string(applicant.private_key);
    record.string(applicant.ticket); record.bytes(applicant.request.encoded); record.string(applicant.code); export_private(applicant.pending, record.data());
    return applicant;
}
std::vector<uint8_t> decide_pairing(PoolIdentity const& pool, PairingRequest const& offered, bool approve, std::string_view code, PairingPolicy method)
{
    Key key(nullptr, EVP_PKEY_free); auto request = decode_pairing(offered.encoded, pool.pool_id, &key);
    require(!approve || (method >= request.policy && method < PairingPolicy::Invite), "approval does not meet the machine's enrollment policy");
    require(!approve || method != PairingPolicy::Code || matches_pairing_code(request, code), "the code does not match this machine's pairing request");
    PoolLock lock(pool.directory); auto ca = authority_identity(pool);
    if (approve)
    {
        auto minimum = saved_broker_policy(pool);
        if (method < minimum) throw PairingRequirement(minimum);
    }
    auto const node = request.digest.substr(0, 32);
    auto const path = pool.directory / ("paired-" + node);
    auto leaf = read_private(path, true);
    constexpr std::string_view declined = "declined\n";
    if (approve)
    {
        require(leaf != declined, "this pairing request was already declined");
        auto policy = authority_policy(pool, ca);
        if (leaf.empty())
        {
            require(policy.members.size() < member_limit && std::none_of(policy.members.begin(), policy.members.end(),
                [&](auto const& member) { return member.node_id == node; }), "pairing node already exists or the pool is full");
            auto issued = issue(node, &ca, key.get()); leaf = pem(issued.cert.get());
            // Publish the public certificate first so a retry after a lost
            // approval or a crash signs the same membership exactly once.
            export_private(path, bytes(leaf));
        }
        auto cert = read_certificate(leaf); auto id = fingerprint(cert.get());
        require(EVP_PKEY_eq(key.get(), X509_get0_pubkey(cert.get())) == 1, "paired certificate belongs to a different key");
        check_member(policy, node, id);
        if (!active_member(policy, node, id))
        {
            register_member(policy, node, request.name, cert.get()); sign_policy(policy, ca);
            save_credentials(pool.directory, saved_identity(pool.directory), policy);
        }
    }
    else
    {
        require(leaf.empty() || leaf == declined, "this pairing request was already approved");
        if (leaf.empty()) export_private(path, bytes(std::string(declined)));
        leaf.clear();
    }
    Writer decision(pairing_decision_limit);
    bool with_code = !approve || method == PairingPolicy::Code;
    decision.string(with_code ? "xchplot2-pair-decision-1" : "xchplot2-pair-decision-2"); decision.string(pool.pool_id);
    decision.string(request.digest); decision.string(leaf);
    if (!with_code) decision.u8(uint8_t(method));
    decision.string(approve && with_code ? pairing_confirmation("xchplot2-pair-approved", request.digest, code) : "");
    return signed_data(decision.data(), ca.key.get());
}
std::vector<uint8_t> pairing_requirement(PoolIdentity const& pool, PairingRequest const& offered)
{
    auto request = read_pairing_request(offered.encoded, pool.pool_id);
    PoolLock lock(pool.directory); auto minimum = saved_broker_policy(pool);
    require(minimum > request.policy, "the request already meets the signing broker's enrollment policy");
    Writer out(pairing_decision_limit); out.string("xchplot2-pair-requirement-1"); out.string(pool.pool_id);
    out.string(request.digest); out.u8(uint8_t(minimum));
    return signed_data(out.data(), authority_identity(pool).key.get());
}
std::string verify_pairing_decision(std::string const& ca_pem, PairingRequest const& request, std::span<uint8_t const> encoded,
    std::string_view applicant_code, PairingPolicy minimum)
{
    auto ca = read_certificate(ca_pem); Reader envelope(encoded);
    auto body = envelope.bytes(pairing_decision_limit); auto sig = envelope.bytes(128); envelope.finish();
    verify_signature(X509_get0_pubkey(ca.get()), body, sig);
    Reader in(body);
    auto version = in.string(32);
    require((version == "xchplot2-pair-decision-1" || version == "xchplot2-pair-decision-2" || version == "xchplot2-pair-requirement-1") && in.string(64) == fingerprint(ca.get()) &&
        request.pool_id == fingerprint(ca.get()) && in.string(64) == request.digest, "decision belongs to another pool or pairing request");
    if (version == "xchplot2-pair-requirement-1")
    {
        auto required = PairingPolicy(in.u8()); in.finish();
        require(required > request.policy && required <= PairingPolicy::Invite, "invalid signing broker enrollment requirement");
        throw PairingRequirement(required);
    }
    auto leaf = in.string(2048); auto method = version == "xchplot2-pair-decision-1" ? PairingPolicy::Code : PairingPolicy(in.u8());
    auto proof = in.string(64); in.finish();
    require(method < PairingPolicy::Invite && proof.size() == (!leaf.empty() && method == PairingPolicy::Code ? 64u : 0u), "invalid pairing decision");
    require(leaf.empty() || method >= std::max(minimum, request.policy), "approval does not meet the required enrollment policy");
    if (!leaf.empty() && method == PairingPolicy::Code && !applicant_code.empty())
        require(proof == pairing_confirmation("xchplot2-pair-approved", request.digest, applicant_code),
            "the pool did not confirm the code displayed on this machine");
    return leaf;
}
PoolIdentity finish_pairing(PairingApplicant const& applicant, fs::path const& directory, JoinMode mode, ComputeDefaults const& defaults,
    std::string const& ca_pem, std::span<uint8_t const> decision, std::span<uint8_t const> policy_bytes)
{
    auto const& req = applicant.request; check_pairing_time(req.expires);
    require(matches_pairing_code(req, applicant.code), "missing or incorrect local pairing code");
    auto leaf = verify_pairing_decision(ca_pem, req, decision, applicant.code, defaults.join_policy);
    PoolLock lock(applicant.pending.parent_path());
    auto saved = read_private(applicant.pending, true);
    if (!saved.empty())
    {
        Reader in(bytes(saved)); (void)in.u64(); (void)in.string(2048);
        require(in.string(64) == applicant.ticket, "this pairing request was replaced");
    }
    if (leaf.empty()) { remove_file(applicant.pending); throw PairingDeclined("the pool owner declined this pairing request"); }
    Identity identity; identity.cert = read_certificate(leaf); identity.key = read_key(applicant.private_key);
    auto ca = read_certificate(ca_pem); auto policy = decode_policy(policy_bytes, ca.get()); auto node = req.digest.substr(0, 32);
    require(active_member(policy, node, fingerprint(identity.cert.get())), "approved certificate is missing from the signed active membership");
    auto member = install_member(directory, mode, defaults, req.name, node, ca_pem, identity, policy);
    remove_file(applicant.pending); return member;
}
PoolIdentity Enrollment::join(Channel channel, fs::path const& directory, ComputeDefaults const& defaults) const
{
    using Clock = std::chrono::steady_clock;
    auto check_cancel = [&] { require(!cancelled || !cancelled(), "pool enrollment cancelled"); };
    check_cancel();
    auto const id = channel.pairing_pool();
    std::string error;
    std::string const invite_only = purpose == "plotter" ?
        "this broker requires a private invitation; use compute plotting add-pool --invitation FILE" :
        "this broker requires a private invitation; use compute join FILE";
    if (defaults.join_policy == PairingPolicy::Invite) throw std::runtime_error(invite_only);
    // A code-only broker predates the policy query and answers an empty
    // frame with its normal framing error. Its original exchange still works.
    channel.send(Message::Pairing, {});
    auto frame = channel.receive(); check_cancel();
    Reader offered(frame.payload);
    auto reply = PairingReply(offered.u8());
    auto minimum = PairingPolicy::Code;
    bool signs_here = false;
    if (reply == PairingReply::Error)
    {
        auto reason = offered.string(240);
        if (reason != "truncated network message") throw std::runtime_error(reason);
    }
    else
    {
        require(reply == PairingReply::Policy, "unexpected broker enrollment response");
        minimum = PairingPolicy(offered.u8()); signs_here = offered.u8() != 0;
        require(minimum <= PairingPolicy::Invite, "unknown broker enrollment policy");
    }
    offered.finish(); channel.close();
    if (minimum == PairingPolicy::Invite) throw std::runtime_error(invite_only);
    auto policy = std::max(defaults.join_policy, minimum);
    auto applicant = prepare_pairing(directory, id, name, purpose, policy);
    policy = applicant.request.policy;
    bool announced = false;
    auto strengthen = [&](PairingPolicy required)
    {
        require(required > policy && required <= PairingPolicy::Invite, "invalid change to broker enrollment policy");
        if (required == PairingPolicy::Invite) throw std::runtime_error(invite_only);
        applicant = prepare_pairing(directory, id, name, purpose, required); policy = applicant.request.policy;
        announced = false;
    };
    auto acknowledge = [&]
    {
        // A lost acknowledgement only retains the receipt until its expiry.
        try
        {
            auto ack = Channel::connect_pairing(broker, id, Clock::now() + std::chrono::milliseconds(750));
            Writer message(80); message.string(applicant.ticket); message.bytes({});
            ack.send(Message::Pairing, message.data()); (void)ack.receive();
        }
        catch (std::exception const&) {}
    };
    while (Clock::now() < deadline)
    {
        check_cancel();
        auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        if (uint64_t(now) >= applicant.request.expires) break;
        try
        {
            if (!channel) channel = Channel::connect_pairing(broker, id, interruptible ? std::min(deadline, Clock::now() + std::chrono::seconds(3)) : deadline);
            Writer query(pairing_query_limit); query.string(applicant.ticket); query.bytes(applicant.request.encoded);
            channel.send(Message::Pairing, query.data());
            auto frame = channel.receive();
            // An approval can arrive while the local user stops pairing.
            // Keep the request resumable, but never install it on that stop.
            check_cancel();
            Reader response(frame.payload); auto state = PairingReply(response.u8());
            if (state == PairingReply::Error) throw std::runtime_error(response.string(240));
            if (state == PairingReply::Policy)
            {
                auto required = PairingPolicy(response.u8()); signs_here = response.u8() != 0; response.finish();
                channel.close(); strengthen(required); continue;
            }
            if (state == PairingReply::Decided)
            {
                auto decision = response.bytes(pairing_decision_limit), policy = response.bytes(policy_limit); response.finish();
                try
                {
                    auto member = finish_pairing(applicant, directory, JoinMode::AddPool,
                        defaults, channel.pairing_authority(), decision, policy);
                    acknowledge(); return member;
                }
                catch (PairingDeclined const&) { acknowledge(); throw; }
                catch (PairingRequirement const& required)
                { acknowledge(); channel.close(); strengthen(required.policy); continue; }
            }
            require(state == PairingReply::Pending, "unknown pairing reply"); response.finish();
            if (!announced)
            {
                if (pending) pending(applicant.request, applicant.code, signs_here, applicant.request.expires - uint64_t(now));
                announced = true;
            }
        }
        catch (TransientTransport const& e) { error = e.what(); }
        channel.close(); std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    throw std::runtime_error("pairing expired; run the command again to request enrollment" + (error.empty() ? "" : ". " + error));
}
std::vector<PoolIdentity> additional_enrollments(fs::path const& directory, std::vector<PoolEnrollmentIssue>& issues)
{
    std::vector<PoolIdentity> result;
    pos2gpu::for_each_private_entry(directory, [&](fs::path const& filename)
    {
        auto name = path_text(filename);
        if (!name.starts_with("pool-") || name.size() != 69 || name.find_first_not_of("0123456789abcdef", 5) != name.npos) return;
        try
        {
            auto identity = load_pool(directory / filename);
            if (!identity) return;
            require(identity->pool_id == name.substr(5), "additional compute enrollment has a different pool identity");
            result.push_back(std::move(*identity));
        }
        catch (std::exception const& error) { issues.push_back({name.substr(5), error.what()}); }
    });
    std::sort(result.begin(), result.end(), [](auto const& a, auto const& b) { return a.pool_id < b.pool_id; });
    return result;
}
std::vector<PoolIdentity> additional_plotting_pools(fs::path const& directory, std::vector<PoolEnrollmentIssue>& issues)
{
    auto result = additional_enrollments(directory, issues);
    std::erase_if(result, [](auto const& member) { return !member.defaults.plotting_source; });
    return result;
}
void validate_compute_defaults(ComputeDefaults const& defaults) { validate_defaults(defaults); }
bool load_bundled_tls_identity(TlsOptions const& options, SSL_CTX* context)
{
    if (options.membership_directory.empty() || options.cert_file != options.key_file) return false;
    auto const path = path_from_text(options.cert_file);
    if (path != path_from_text(options.membership_directory) / "credentials.pem") return false;
    // A renewal publishes the node's certificate and key in one file. Use the
    // same private, delete-sharing snapshot for both halves of the TLS identity.
    auto const text = read_private(path);
    auto cert = read_certificate(text); auto key = read_key(text);
    require(SSL_CTX_use_cert_and_key(context, cert.get(), key.get(), nullptr, 1) == 1,
        "cannot load matching network TLS certificate and key");
    return true;
}
static void replace_private(fs::path const& path, std::string const& encoded)
{
    auto temporary = path;
    temporary += ".partial." + random_token();
    try
    {
        write_private(temporary, encoded);
        replace_file(temporary, path);
    }
    catch (...) { std::error_code ignored; fs::remove(private_storage_path(temporary), ignored); throw; }
}
static void write_profile(PoolIdentity const& pool, ComputeDefaults const& defaults)
{ replace_private(pool.directory / "profile", profile(pool.name, pool.node_id, defaults, pool.local_fill_seed, pool.legacy_worker_selection)); }
std::string ComputeDefaults::local_broker_host() const
{
    for (auto host : {"127.0.0.1", "::1"})
        if (broker == endpoint_text({host, broker_port})) return host;
    return {};
}
Endpoint ComputeDefaults::worker_listener() const
{
    Endpoint listen{"::", worker_port};
    for (size_t i = 0; i + 1 < worker_arguments.size(); i += 2)
        if (worker_arguments[i] == "--listen") listen = parse_endpoint(worker_arguments[i + 1]);
    return listen;
}
void configure_local_broker(PoolIdentity const& pool, BrokerListener const& listener, bool select)
{
    PoolLock lock(pool.directory);
    auto current = read_profile(pool.directory);
    bool const matches = current.node_id == pool.node_id && listener.matches(current.defaults);
    if (!select && (!matches || current.defaults.local_broker_host().empty())) return;
    require(matches, "saved broker settings changed during startup; retry compute create");
    auto address = endpoint_text(listener.endpoint);
    if (current.defaults.broker == address) return;
    current.defaults.broker = std::move(address);
    write_profile(current, current.defaults);
}
void configure_pool(PoolIdentity const& pool, ComputeDefaults const& defaults)
{
    PoolLock lock(pool.directory);
    auto saved = read_profile(pool.directory);
    auto& current = saved.defaults;
    // Apply the caller's changes to the latest profile. A source toggle,
    // resource edit or worker shutdown may have occurred since its snapshot.
    auto update = [&](auto field) { if (defaults.*field != pool.defaults.*field) current.*field = defaults.*field; };
    update(&ComputeDefaults::broker); update(&ComputeDefaults::interfaces); update(&ComputeDefaults::discovery);
    update(&ComputeDefaults::cpus); update(&ComputeDefaults::slots); update(&ComputeDefaults::backend);
    update(&ComputeDefaults::host_bytes); update(&ComputeDefaults::gpu_bytes); update(&ComputeDefaults::max_brokers);
    update(&ComputeDefaults::broker_port); update(&ComputeDefaults::worker_port);
    update(&ComputeDefaults::broker_policy); update(&ComputeDefaults::join_policy); update(&ComputeDefaults::plotting_source); update(&ComputeDefaults::idle_only);
    if (defaults.worker_pool != pool.defaults.worker_pool || defaults.worker_lifetime != pool.defaults.worker_lifetime ||
        defaults.worker_arguments != pool.defaults.worker_arguments)
    {
        current.worker_pool = defaults.worker_pool; current.worker_lifetime = defaults.worker_lifetime;
        current.worker_arguments = defaults.worker_arguments;
    }
    write_profile(saved, current);
}
void set_plotting_source(PoolIdentity const& primary, PoolIdentity const& member, bool enabled)
{
    auto const path = member.pool_id == primary.pool_id ? primary.directory : primary.directory / ("pool-" + member.pool_id);
    PoolLock lock(path);
    auto current = read_profile(path);
    require(current.node_id == member.node_id, "plotting source belongs to another enrollment");
    if (current.defaults.plotting_source != enabled || (enabled && current.defaults.fill_only))
    {
        current.defaults.plotting_source = enabled;
        if (enabled) current.defaults.fill_only = false;
        write_profile(current, current.defaults);
    }
    // A retry must notify running plots even if the earlier profile write
    // succeeded and its notification did not.
    if (path == primary.directory) return;
#ifdef _WIN32
    File directory{pos2gpu::open_private_directory(primary.directory, FILE_WRITE_ATTRIBUTES)};
    FILETIME stamp; ::GetSystemTimePreciseAsFileTime(&stamp);
    if (!::SetFileTime(directory.fd, nullptr, nullptr, &stamp))
    {
        auto const error = ::GetLastError();
        throw fs::filesystem_error("update compute directory timestamp", primary.directory, {static_cast<int>(error), std::system_category()});
    }
#else
    fs::last_write_time(primary.directory, fs::file_time_type::clock::now());
#endif
}
PairingPolicy saved_broker_policy(PoolIdentity const& pool)
{ return read_profile(pool.directory).defaults.broker_policy; }
void configure_broker_policy(PoolIdentity const& pool, PairingPolicy policy)
{
    PoolLock lock(pool.directory);
    auto current = read_profile(pool.directory); current.defaults.broker_policy = policy;
    write_profile(current, current.defaults);
}
WorkerIntent load_worker_intent(PoolIdentity const& pool)
{
    auto const path = pool.directory / "worker-control";
    if (!fs::exists(fs::symlink_status(private_storage_path(path)))) return WorkerIntent::Active;
    std::istringstream input(read_private(path));
    std::string version, pool_id, node, intent;
    require(bool(input >> version >> pool_id >> node >> intent) && version == "xchplot2-compute-control-1" &&
        pool_id == pool.pool_id && node == pool.node_id, "worker control belongs to another pool or node");
    input >> std::ws; require(input.eof(), "invalid saved worker control");
    if (intent == "active") return WorkerIntent::Active;
    if (intent == "paused") return WorkerIntent::Paused;
    require(intent == "draining", "invalid saved worker intent"); return WorkerIntent::Draining;
}
// Historical first-fill profiles inferred a stopped primary worker from the
// original command and process locks. Preserve that choice before a new
// lifecycle command creates either lock, including a disabled service startup.
static void preserve_legacy_worker_selection(PoolIdentity const& primary)
{
    if (!primary.legacy_worker_selection || primary.defaults.worker_lifetime != WorkerLifetime::Stopped) return;
    PoolLock guard(primary.directory);
    auto current = read_profile(primary.directory);
    if (!current.legacy_worker_selection || current.defaults.worker_lifetime != WorkerLifetime::Stopped) return;
    require(current.node_id == primary.node_id, "worker enrollment changed before preserving its selection");
    current.pool_id = primary.pool_id;
    current.defaults.worker_pool = current.worker_pool_id();
    current.legacy_worker_selection = false;
    write_profile(current, current.defaults);
}
std::shared_ptr<void> lock_worker_command(PoolIdentity const& primary)
{
    preserve_legacy_worker_selection(primary);
    return std::make_shared<PoolLock>(primary.directory, "worker-command.lock");
}
std::shared_ptr<void> lock_running_worker(PoolIdentity const& primary, bool wait)
{
    preserve_legacy_worker_selection(primary);
    auto lock = std::make_shared<PoolLock>(primary.directory, "worker-running.lock", wait);
    return lock->held ? lock : nullptr;
}
LocalWorkerListener::LocalWorkerListener(PoolIdentity const& member, Endpoint const& endpoint, std::string const& instance) :
    path_(member.directory / "worker-endpoint")
{
    replace_private(path_, endpoint_text(endpoint) + ' ' + instance + '\n');
}
LocalWorkerListener::~LocalWorkerListener()
{
    // The worker still owns its lifetime lock. After a crash, the next worker
    // replaces the record and observers reject the stale instance.
    try { remove_file(path_); } catch (...) {}
}
std::optional<std::pair<Endpoint, std::string>> LocalWorkerListener::read(PoolIdentity const& member)
{
    auto const record = read_private(member.directory / "worker-endpoint", true);
    if (record.empty()) return {};
    std::istringstream input(record); std::string address, instance;
    require(bool(input >> address >> instance) && (input >> std::ws).eof() &&
        instance.size() == 64 && instance.find_first_not_of("0123456789abcdef") == instance.npos,
        "invalid saved worker listener");
    return std::pair{parse_endpoint(address), std::move(instance)};
}
static bool pending_start(std::string_view request)
{ return request.size() == 64 && request.find_first_not_of("0123456789abcdef") == request.npos; }
ServiceStart::ServiceStart(fs::path const& directory, std::string const& service, Role role, bool legacy_broker) :
    path_(directory / (service + (legacy_broker ? "-legacy-startup" : "-startup"))),
    service_(service + (legacy_broker ? "-legacy" : "")), role_(role)
{
    if (role == Role::Controller)
    {
        // Concurrent start/install/restart commands must not replace each
        // other's request while the manager is still starting its process.
        command_ = std::make_shared<PoolLock>(directory, (service + "-startup.lock").c_str());
        PoolLock lock(directory);
        attempt_ = random_token();
        replace_private(path_, attempt_);
    }
    else
    {
        auto request = read_private(path_, true);
        if (pending_start(request)) attempt_ = std::move(request);
    }
}
bool ServiceStart::legacy_broker_requested(fs::path const& directory)
{ return pending_start(read_private(directory / "broker-legacy-startup", true)); }
std::optional<BrokerListener> ServiceStart::running_broker(fs::path const& directory)
{
    PoolLock lock(directory);
    for (std::string const service : {"broker", "broker-legacy"})
    {
        auto record = read_private(directory / (service + "-endpoint"), true);
        if (record.empty() || PoolLock(directory, (service + "-ready.lock").c_str(), false).held) continue;
        std::istringstream input(record);
        BrokerListener broker; std::string address;
        require(bool(input >> address >> broker.discovery), "invalid running broker listener");
        broker.endpoint = parse_endpoint(address);
        while (input >> std::ws && !input.eof())
        {
            std::string name;
            require(bool(input >> std::quoted(name)), "invalid running broker interface");
            broker.interfaces.push_back(std::move(name));
        }
        return broker;
    }
    return {};
}
void ServiceStart::report(std::string const& outcome)
{
    if (reported_) return;
    auto const request = read_private(path_, true);
    if (pending_start(request) && (attempt_.empty() || request == attempt_))
        replace_private(path_, request + ' ' + outcome);
    reported_ = true;
}
void ServiceStart::ready(std::optional<BrokerListener> broker)
{
    // The OS releases readiness on exit, including a crash. An already
    // running service need not poll the profile for future start requests.
    PoolLock lock(path_.parent_path());
    auto ready = std::make_shared<PoolLock>(path_.parent_path(), (service_ + "-ready.lock").c_str(), false);
    require(ready->held, "another instance of this compute service is already running");
    if (broker)
    {
        std::ostringstream record;
        record << endpoint_text(broker->endpoint) << ' ' << broker->discovery << '\n';
        for (auto const& name : broker->interfaces) record << std::quoted(name) << '\n';
        auto endpoint = path_.parent_path() / (service_ + "-endpoint");
        replace_private(endpoint, record.str());
        endpoint_path_ = std::move(endpoint);
    }
    report("ready");
    ready_ = std::move(ready);
}
void ServiceStart::failed(std::string const& error) noexcept
{
    if (reported_) return;
    try
    {
        if (!pending_start(read_private(path_, true))) { reported_ = true; return; }
        PoolLock lock(path_.parent_path());
        report(error.empty() ? "failed service exited before confirming startup" : "failed " + error);
    }
    catch (...) {} // Preserve the startup error in the service log if the receipt cannot be written.
}
std::optional<std::string> ServiceStart::result() const
{
    PoolLock lock(path_.parent_path());
    auto record = read_private(path_, true);
    if (record == attempt_ + " ready") return "";
    auto const prefix = attempt_ + " failed ";
    if (record.starts_with(prefix)) return record.substr(prefix.size());
    // Older worker executables used a receipt without a diagnostic.
    if (record == attempt_ + " failed") return "check the worker service log";
    require(record == attempt_, "compute service startup request changed");
    if (!PoolLock(path_.parent_path(), (service_ + "-ready.lock").c_str(), false).held) return "";
    return {};
}
ServiceStart::~ServiceStart()
{
    try
    {
        if (role_ == Role::Service)
        {
            failed("service exited before confirming startup");
            if (ready_ && !endpoint_path_.empty()) { PoolLock lock(path_.parent_path()); remove_file(endpoint_path_); }
            return;
        }
        PoolLock lock(path_.parent_path());
        if (read_private(path_, true).starts_with(attempt_)) remove_file(path_);
    }
    catch (...) {} // A later controller replaces a receipt left by an interrupted handoff.
}
void request_worker_handoff(PoolIdentity const& primary)
{ fs::last_write_time(private_storage_path(primary.directory / "worker-running.lock"), fs::file_time_type::clock::now()); }
std::optional<fs::file_time_type> worker_handoff_stamp(fs::path const& directory)
{
    std::error_code error;
    auto const observed = fs::last_write_time(private_storage_path(directory / "worker-running.lock"), error);
    return error ? std::nullopt : std::optional(observed);
}
bool worker_selection_current(PoolIdentity const& primary)
{
    auto current = read_profile(primary.directory);
    return current.node_id == primary.node_id && current.defaults.worker_pool == primary.defaults.worker_pool &&
        current.defaults.worker_lifetime == primary.defaults.worker_lifetime;
}
void finish_foreground_worker(PoolIdentity const& primary)
{
    PoolLock lock(primary.directory);
    auto current = read_profile(primary.directory);
    if (current.node_id == primary.node_id && current.defaults.worker_lifetime == WorkerLifetime::Foreground &&
        current.defaults.worker_pool == primary.defaults.worker_pool)
    {
        current.defaults.worker_lifetime = WorkerLifetime::Stopped;
        write_profile(current, current.defaults);
    }
}
void save_worker_intent(PoolIdentity const& pool, WorkerIntent intent)
{
    require(intent >= WorkerIntent::Active && intent <= WorkerIntent::Draining, "invalid worker intent");
    PoolLock lock(pool.directory);
    auto const current = load_pool(pool.directory);
    require(current && current->pool_id == pool.pool_id && current->node_id == pool.node_id,
        "worker control enrollment changed");
    auto const value = intent == WorkerIntent::Active ? "active" : intent == WorkerIntent::Paused ? "paused" : "draining";
    auto const encoded = "xchplot2-compute-control-1\n" + pool.pool_id + '\n' + pool.node_id + '\n' + value + '\n';
    replace_private(pool.directory / "worker-control", encoded);
}
std::vector<PoolMember> pool_members(PoolIdentity const& pool)
{
    auto ca = read_certificate(read_private(pool.directory / "ca.pem")); return saved_policy(pool.directory, ca.get()).members;
}
void revoke_pool_member(PoolIdentity const& pool, std::string const& node)
{
    validate_node(node); PoolLock lock(pool.directory); auto authority = authority_identity(pool);
    auto policy = authority_policy(pool, authority);
    require(node != pool.node_id, "the pool authority cannot revoke its own node");
    auto found = std::find_if(policy.members.begin(), policy.members.end(), [&](auto const& value) { return value.node_id == node; });
    // Legacy members were never recorded by the original invitation format.
    if (found == policy.members.end())
    {
        require(policy.members.size() < member_limit, "pool membership registry is full");
        policy.members.push_back({node, "legacy member", std::string(64, '0'), true});
    }
    else { require(!found->revoked, "pool member is already revoked"); found->revoked = true; }
    sign_policy(policy, authority); auto identity = saved_identity(pool.directory); save_credentials(pool.directory, identity, policy);
}
std::vector<uint8_t> pool_policy(std::string const& directory)
{
    auto saved = path_from_text(directory);
    auto ca = read_certificate(read_private(saved / "ca.pem")); return saved_policy(saved, ca.get()).encoded;
}
void accept_pool_policy(std::string const& directory, std::span<uint8_t const> encoded)
{
    if (encoded.empty()) return;
    auto saved = path_from_text(directory); PoolLock lock(saved); auto ca = read_certificate(read_private(saved / "ca.pem"));
    auto incoming = decode_policy(encoded, ca.get()); auto current = saved_policy(saved, ca.get());
    if (incoming.generation < current.generation) return; // Peers may legitimately lag; never roll back.
    require(incoming.generation != current.generation || incoming.encoded == current.encoded, "conflicting pool policies have the same generation");
    if (incoming.generation == current.generation) return;
    auto identity = saved_identity(saved); save_credentials(saved, identity, incoming);
}
ChannelMembership::ChannelMembership(std::string const& directory, Peer remote, Peer local)
    : directory_(path_from_text(directory)), peers_{std::move(remote), std::move(local)} {}
uint64_t ChannelMembership::cache_bytes()
{
    // One public CA, the signed policy in hex, and its wire representation.
    return private_file_limit + 3 * policy_limit;
}
void ChannelMembership::check()
{
    auto authority = read_private(directory_ / "ca.pem"); auto credentials = credential_text(directory_);
    auto text = policy_text(credentials);
    if (authority == authority_pem_ && text == policy_text_) return;
    auto ca = read_certificate(authority); auto policy = decode_policy(unhex(text), ca.get());
    for (auto const& [node, certificate] : peers_) check_member(policy, node, certificate);
    // Only retain public data. A differently formatted CA is still accepted
    // by the usual PEM reader and simply misses the canonical-byte fast path.
    auto public_ca = authority == pem(ca.get()) ? std::move(authority) : std::string{};
    std::string public_policy(text);
    encoded_ = std::move(policy.encoded);
    authority_pem_ = std::move(public_ca); policy_text_ = std::move(public_policy);
}
void check_pool_peer(std::string const& directory, std::string const& node, std::string const& certificate)
{
    auto saved = path_from_text(directory); auto ca = read_certificate(read_private(saved / "ca.pem"));
    check_member(saved_policy(saved, ca.get()), node, certificate);
}
void export_pool_policy(PoolIdentity const& pool, fs::path const& destination)
{
    PoolLock lock(pool.directory); auto ca = read_certificate(read_private(pool.directory / "ca.pem")); auto policy = saved_policy(pool.directory, ca.get());
    if (!policy.generation)
    {
        auto authority = authority_identity(pool); policy = authority_policy(pool, authority); sign_policy(policy, authority);
        auto identity = saved_identity(pool.directory); save_credentials(pool.directory, identity, policy);
    }
    export_private(destination, policy.encoded);
}
void import_pool_policy(PoolIdentity const& pool, fs::path const& source)
{
    auto encoded = read_private(source); PoolLock lock(pool.directory);
    auto ca = read_certificate(read_private(pool.directory / "ca.pem")); auto incoming = decode_policy(bytes(encoded), ca.get());
    auto current = saved_policy(pool.directory, ca.get()); require(incoming.generation > current.generation, "pool policy is stale or already installed");
    auto identity = saved_identity(pool.directory); save_credentials(pool.directory, identity, incoming);
}
void request_pool_renewal(PoolIdentity const& pool, fs::path const& destination)
{
    PoolLock lock(pool.directory); auto pending = pool.directory / "renewal.key";
    std::vector<uint8_t> request;
    if (storage_exists(pending))
    {
        auto candidate = read_key(read_private(pending)); auto current = saved_identity(pool.directory);
        // A completed import may have exited before removing its duplicate
        // pending key. The atomic credential bundle proves it is installed.
        if (EVP_PKEY_eq(candidate.get(), current.key.get()) == 1) remove_file(pending, false);
    }
    if (storage_exists(pending))
    {
        auto saved = read_private(pending); auto position = saved.find(request_marker);
        require(position != saved.npos && saved.back() == '\n', "pending renewal key has no recoverable request");
        auto encoded = std::string_view(saved).substr(position + sizeof(request_marker) - 1); encoded.remove_suffix(1);
        request = unhex(encoded);
    }
    else
    {
        auto identity = saved_identity(pool.directory);
        Key replacement(EVP_EC_gen("prime256v1"), EVP_PKEY_free); require(bool(replacement), "cannot generate replacement pool key");
        Bio public_key(BIO_new(BIO_s_mem()), BIO_free);
        require(public_key && PEM_write_bio_PUBKEY(public_key.get(), replacement.get()) == 1, "cannot encode replacement public key");
        char* data = nullptr; auto size = BIO_get_mem_data(public_key.get(), &data);
        Writer payload(policy_limit); payload.string("xchplot2-compute-renewal-request-1"); payload.string(pool.pool_id);
        payload.string(pool.node_id); payload.string(pool.name); payload.string(pem(identity.cert.get())); payload.string({data, size_t(size)});
        request = signed_data(payload.data(), identity.key.get());
        auto encoded = pem(replacement.get()) + request_marker + hex(request) + '\n'; export_private(pending, bytes(encoded));
    }
    if (storage_exists(destination)) require(std::ranges::equal(bytes(read_private(destination)), request), "renewal request destination contains different data");
    else export_private(destination, request);
}
void sign_pool_renewal(PoolIdentity const& pool, fs::path const& request, fs::path const& replacement)
{
    auto encoded = read_private(request); Reader envelope(bytes(encoded)); auto payload = envelope.bytes(policy_limit); auto signed_bytes = envelope.bytes(1024); envelope.finish();
    Reader input(payload);
    require(input.string(64) == "xchplot2-compute-renewal-request-1" && input.string(64) == pool.pool_id, "renewal request belongs to another pool");
    auto node = input.string(32), name = input.string(64); validate_node(node); validate_name(name);
    Identity old; old.cert = read_certificate(input.string(65536)); old.key.reset(X509_get_pubkey(old.cert.get()));
    auto public_text = input.string(65536); input.finish(); verify_signature(old.key.get(), payload, signed_bytes);
    Bio public_input(BIO_new_mem_buf(public_text.data(), int(public_text.size())), BIO_free);
    Key public_key(public_input ? PEM_read_bio_PUBKEY(public_input.get(), nullptr, nullptr, nullptr) : nullptr, EVP_PKEY_free);
    require(public_key && EVP_PKEY_is_a(public_key.get(), "EC") && EVP_PKEY_get_bits(public_key.get()) == 256, "invalid replacement pool public key");
    PoolLock lock(pool.directory); auto authority = authority_identity(pool); validate_identity(authority.cert.get(), old, node, true);
    auto journal = pool.directory / "renewal.pending";
    check_issuance_destination(pool.directory, replacement);
    if (storage_exists(journal))
    {
        auto pending = read_private(journal); Reader record(bytes(pending));
        auto original = record.bytes(policy_limit), response = record.bytes(policy_limit); record.finish();
        require(std::ranges::equal(original, bytes(encoded)), "finish the pending renewal request before signing another");
        auto recovery = decode_renewal(response, authority.cert.get(), pool.pool_id, node);
        require(recovery.request == digest(bytes(encoded)) && EVP_PKEY_eq(recovery.identity.key.get(), public_key.get()) == 1,
            "pending replacement does not match its renewal request");
        finish_issuance(pool, authority.cert.get(), recovery.policy, journal, replacement, response, false);
        return;
    }
    auto policy = authority_policy(pool, authority);
    if (storage_exists(replacement))
    {
        auto completed = read_private(replacement); auto response = decode_renewal(bytes(completed), authority.cert.get(), pool.pool_id, node);
        require(response.request == digest(bytes(encoded)) && EVP_PKEY_eq(response.identity.key.get(), public_key.get()) == 1,
            "replacement destination belongs to another renewal request");
        require(response.policy.generation <= policy.generation &&
            (response.policy.generation != policy.generation || response.policy.encoded == policy.encoded) &&
            active_member(policy, node, fingerprint(response.identity.cert.get())), "replacement credentials have been revoked or superseded");
        return;
    }
    auto found = std::find_if(policy.members.begin(), policy.members.end(), [&](auto const& value) { return value.node_id == node; });
    require(found == policy.members.end() || (!found->revoked && found->certificate == fingerprint(old.cert.get())), "renewal request uses revoked or superseded credentials");
    auto next = issue(node, &authority, public_key.get()); register_member(policy, node, name, next.cert.get()); sign_policy(policy, authority);
    Writer output(policy_limit); output.string("xchplot2-compute-renewal-2"); output.string(pool.pool_id); output.string(node); output.string(digest(bytes(encoded)));
    output.string(pem(next.cert.get())); output.bytes(policy.encoded);
    auto response = signed_data(output.data(), authority.key.get()); Writer record;
    record.bytes(bytes(encoded)); record.bytes(response); begin_issuance(journal, record.data());
    finish_issuance(pool, authority.cert.get(), policy, journal, replacement, response, true);
}
void import_pool_renewal(PoolIdentity const& pool, fs::path const& replacement)
{
    auto encoded = read_private(replacement);
    PoolLock lock(pool.directory); auto ca = read_certificate(read_private(pool.directory / "ca.pem"));
    auto response = decode_renewal(bytes(encoded), ca.get(), pool.pool_id, pool.node_id);
    auto& identity = response.identity; auto& policy = response.policy;
    auto pending = pool.directory / "renewal.key";
    if (storage_exists(pending)) identity.key = read_key(read_private(pending));
    else identity.key = std::move(saved_identity(pool.directory).key);
    validate_identity(ca.get(), identity, pool.node_id);
    auto current = saved_policy(pool.directory, ca.get());
    require(policy.generation != current.generation || policy.encoded == current.encoded, "replacement pool policy is conflicting");
    // A later unrelated enrollment or revocation must not strand an already
    // signed replacement. Keep the newer policy and verify it still grants
    // this exact replacement certificate; never install the older policy.
    if (policy.generation < current.generation) policy = std::move(current);
    require(active_member(policy, pool.node_id, fingerprint(identity.cert.get())), "replacement certificate is not active in its policy");
    save_credentials(pool.directory, identity, policy);
    remove_file(pending);
    for (auto name : {"cert.pem", "key.pem"})
        remove_file(pool.directory / name);
#ifndef _WIN32
    sync_directory(pool.directory);
#endif
}
} // namespace group_grow::pool
