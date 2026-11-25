#include "host/ComputeIdentity.hpp"
#include "compute_pool_fixture.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#ifdef _WIN32
#include "host/WindowsFile.hpp"
#else
#include <sys/stat.h>
#endif

using namespace group_grow::pool;
using pool_test::require;
template <typename F> void rejects(F&& operation)
{
    try { operation(); } catch (std::exception const&) { return; }
    throw std::runtime_error("invalid pool setup was accepted");
}
int main()
{
    try
    {
        pool_test::Directory directory;
        auto root = directory.path / std::filesystem::path(u8"enrollment-\u03bb-\u5b58"); std::filesystem::create_directory(root);
        {
            auto issuer = create_pool(root / "pairing-issuer", "creator");
            auto path = root / "paired-helper";
            auto request = prepare_pairing(path, issuer.pool_id, "new helper", "worker");
            auto resumed = prepare_pairing(path / "", issuer.pool_id, "new helper", "worker");
            require(resumed.code == request.code && resumed.ticket == request.ticket &&
                resumed.private_key == request.private_key && request.code.size() == 19 && !load_pool(path),
                "interrupted pairing lost the original request or installed credentials before approval");
            auto denied = prepare_pairing(root / "declined", issuer.pool_id, "other helper", "worker");
            auto ca = public_pool_authority(issuer);
            auto denial = decide_pairing(issuer, denied.request, false);
            rejects([&] { (void)decide_pairing(issuer, denied.request, true, denied.code); });
            rejects([&] { (void)verify_pairing_decision(ca, request.request, denial); });
            rejects([&] { (void)finish_pairing(denied, root / "declined", JoinMode::Reuse, {}, ca, denial, {}); });
            require(!load_pool(root / "declined") && !std::filesystem::exists(denied.pending), "decline installed or retained credentials");
            auto invalid = request.request.encoded; invalid.back() ^= 1;
            rejects([&] { (void)read_pairing_request(invalid, issuer.pool_id); });
            rejects([&] { (void)read_pairing_request(request.request.encoded, random_token()); });
            auto before = pool_policy(issuer.tls.membership_directory);
            require(matches_pairing_code(request.request, request.code) && !matches_pairing_code(request.request, denied.code) &&
                std::string(request.request.encoded.begin(), request.request.encoded.end()).find(request.code) == std::string::npos,
                "public request disclosed the approval code or accepted another applicant's code");
            rejects([&] { (void)decide_pairing(issuer, request.request, true, denied.code); });
            require(before == pool_policy(issuer.tls.membership_directory), "wrong code changed signed membership");
            auto decision = decide_pairing(issuer, request.request, true, request.code);
            rejects([&] { (void)verify_pairing_decision(ca, request.request, decision, denied.code); });
            auto policy = pool_policy(issuer.tls.membership_directory);
            auto repeated = decide_pairing(issuer, request.request, true, request.code);
            require(verify_pairing_decision(ca, request.request, decision) == verify_pairing_decision(ca, request.request, repeated) &&
                policy == pool_policy(issuer.tls.membership_directory), "repeated approval reissued the certificate or membership");
            rejects([&] { (void)decide_pairing(issuer, request.request, false); });
            rejects([&] { (void)finish_pairing(request, path, JoinMode::Reuse, {}, ca, decision, before); });
            auto wrong_key = request; wrong_key.private_key = denied.private_key;
            rejects([&] { (void)finish_pairing(wrong_key, path, JoinMode::Reuse, {}, ca, decision, policy); });
            auto member = finish_pairing(request, path, JoinMode::Reuse, {}, ca, decision, policy);
            validate_tls_credentials(member.tls);
            require(member.name == "new helper" && !member.can_invite && !std::filesystem::exists(request.pending),
                "paired helper did not install its own credentials and clear the pending key");
            rejects([&] { (void)decide_pairing(member, request.request, true, request.code); });
            revoke_pool_member(issuer, member.node_id);
            rejects([&] { (void)decide_pairing(issuer, request.request, true, request.code); });
        }
        require(!load_pool(root / "missing"), "read-only pool lookup created a profile");
        auto authority = create_pool(root / "authority", "storage machine");
        require(authority.can_invite && !authority.node_id.empty() && !authority.authority_expired && !authority.certificate_expired &&
            !authority.certificate_expires.empty() && !authority.authority_expires.empty(), "pool initialization omitted authority, identity or validity");
        rejects([&] { (void)create_pool(root / "authority", "replacement"); });
        auto invitation = root / "worker.invite";
        {
#ifdef _WIN32
            struct Reader { HANDLE file; ~Reader() { ::CloseHandle(file); } };
            auto const path = authority.directory / "credentials.pem";
            Reader old{pos2gpu::create_private_file_handle(path, GENERIC_READ | DELETE, OPEN_EXISTING)};
            BY_HANDLE_FILE_INFORMATION before{};
            require(::GetFileInformationByHandle(old.file, &before), "cannot inspect held credential bundle");
            validate_tls_credentials(authority.tls);
            require(!certificate_identity(authority.tls.cert_file).empty() && certificate_node_id(authority.tls.cert_file) == authority.node_id,
                "certificate lookup denied a delete-sharing reader");
#endif
            invite_pool(authority, invitation, "shared worker");
#ifdef _WIN32
            Reader current{pos2gpu::create_private_file_handle(path, GENERIC_READ, OPEN_EXISTING)};
            BY_HANDLE_FILE_INFORMATION after{}, held{};
            require(::GetFileInformationByHandle(current.file, &after) && ::GetFileInformationByHandle(old.file, &held) &&
                (before.nFileIndexLow != after.nFileIndexLow || before.nFileIndexHigh != after.nFileIndexHigh) &&
                before.nFileIndexLow == held.nFileIndexLow && before.nFileIndexHigh == held.nFileIndexHigh,
                "credential publication did not preserve the old reader and expose the new bundle");
#endif
        }
#ifdef _WIN32
        {
            auto const path = authority.directory / "credentials.pem";
            auto held = pos2gpu::create_private_file_handle(path, GENERIC_READ, OPEN_EXISTING, 0, FILE_SHARE_READ | FILE_SHARE_WRITE);
            auto const generation = load_pool(authority.directory)->policy_generation;
            rejects([&] { invite_pool(authority, root / "blocked.invite", "blocked"); });
            ::CloseHandle(held);
            require(load_pool(authority.directory)->policy_generation == generation && !std::filesystem::exists(root / "blocked.invite"),
                "denied credential replacement changed enrollment");
        }
#endif
        rejects([&] { invite_pool(authority, invitation, "replacement"); });
        auto worker = join_pool(invitation, root / "worker");
        require(load_worker_intent(worker) == WorkerIntent::Active && !std::filesystem::exists(worker.directory / "worker-control"),
            "default worker intent was not read-only or accepting");
        save_worker_intent(worker, WorkerIntent::Paused);
        require(load_worker_intent(*load_pool(worker.directory)) == WorkerIntent::Paused,
            "private worker control did not survive enrollment reload");
        rejects([&] { save_worker_intent(worker, WorkerIntent(0)); });
        require(load_worker_intent(worker) == WorkerIntent::Paused, "invalid control changed saved intent");
        std::filesystem::copy_file(worker.directory / "worker-control", authority.directory / "worker-control");
        rejects([&] { (void)load_worker_intent(authority); });
        std::filesystem::remove(authority.directory / "worker-control");
        require(worker.pool_id == authority.pool_id && worker.server_name == authority.server_name &&
            worker.node_id != authority.node_id && worker.name == "shared worker" && !worker.can_invite &&
            certificate_identity(worker.tls.cert_file) != certificate_identity(authority.tls.cert_file),
            "invitation did not create an independent member of the same pool");
        require(!std::filesystem::exists(root / "worker/authority.key"), "invitation copied the signing authority");
        rejects([&] { invite_pool(worker, root / "unauthorized.invite", "another worker"); });
        rejects([&] { (void)join_pool(invitation, root / "worker"); });
        auto defaults = worker.defaults; defaults.broker = "127.0.0.1:12345";
        defaults.cpus = 2; defaults.host_bytes = 1ULL << 30; defaults.interfaces = {"eth0", "wlan0"}; defaults.max_brokers = 256;
        defaults.broker_port = 23456; defaults.worker_port = 23457;
        configure_pool(worker, defaults); auto reloaded = *load_pool(worker.directory);
        require(reloaded.defaults.broker == defaults.broker && reloaded.defaults.cpus == 2 &&
            reloaded.defaults.host_bytes == defaults.host_bytes && reloaded.defaults.interfaces == defaults.interfaces &&
            reloaded.defaults.max_brokers == defaults.max_brokers && reloaded.node_id == worker.node_id &&
            reloaded.defaults.broker_port == defaults.broker_port && reloaded.defaults.worker_port == defaults.worker_port,
            "saved defaults changed membership or did not persist");
        defaults.backend = "invalid"; rejects([&] { configure_pool(worker, defaults); });
        require(load_pool(worker.directory)->defaults.backend == "auto", "rejected defaults changed the profile");
        defaults.backend = "auto"; defaults.max_brokers = 0; rejects([&] { configure_pool(worker, defaults); });
        defaults.max_brokers = 4097; rejects([&] { configure_pool(worker, defaults); });
        defaults.max_brokers = 256; defaults.worker_port = defaults.broker_port;
        rejects([&] { configure_pool(worker, defaults); });
        defaults.worker_port = 0;
        std::ostringstream original;
        original << "xchplot2-compute-1\n" << std::quoted(worker.name) << ' ' << worker.node_id << '\n'
            << std::quoted(defaults.broker) << ' ' << defaults.cpus << ' ' << defaults.host_bytes << ' '
            << defaults.gpu_bytes << ' ' << defaults.backend << ' ' << defaults.discovery << '\n';
        for (auto const& interface : defaults.interfaces) original << std::quoted(interface) << '\n';
        { std::ofstream output(worker.directory / "profile"); output << original.str(); }
        auto legacy = *load_pool(worker.directory);
        require(legacy.defaults.max_brokers == 128 && legacy.defaults.broker_port == 18444 && legacy.defaults.worker_port == 0,
            "original profile changed its listener behavior or broker limit");
        std::string v2 = original.str(); v2.replace(0, 18, "xchplot2-compute-2");
        auto const interfaces = v2.find('\n', v2.find('\n') + 1);
        auto const resources = v2.find('\n', interfaces + 1);
        v2.insert(resources, " 256");
        { std::ofstream output(worker.directory / "profile"); output << v2; }
        legacy = *load_pool(worker.directory);
        require(legacy.defaults.max_brokers == 256 && legacy.defaults.broker_port == 18444 && legacy.defaults.worker_port == 0,
            "v2 profile changed its listener behavior");
#ifdef _WIN32
        auto key_path = std::filesystem::path(reinterpret_cast<char8_t const*>(worker.tls.key_file.c_str()));
        auto key = pos2gpu::create_private_file_handle(key_path, GENERIC_READ, OPEN_EXISTING); ::CloseHandle(key);
        PSECURITY_DESCRIPTOR public_access = nullptr;
        require(::ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;FA;;;WD)", SDDL_REVISION_1, &public_access, nullptr) &&
            ::SetFileSecurityW(invitation.c_str(), DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, public_access),
            "cannot make public invitation ACL fixture");
        ::LocalFree(public_access);
#else
        struct stat status{};
        require(!::stat(worker.tls.key_file.c_str(), &status) && (status.st_mode & 0777) == 0600 &&
            !::stat(worker.directory.c_str(), &status) && (status.st_mode & 0777) == 0700,
            "pool credentials were published with public permissions");
        ::chmod(invitation.c_str(), 0644);
#endif
        rejects([&] { (void)join_pool(invitation, root / "public-invitation"); });
#ifdef _WIN32
        pos2gpu::PrivateFileSecurity private_access;
        require(::SetFileSecurityW(invitation.c_str(), DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, private_access.descriptor),
            "cannot restore private invitation ACL");
#else
        ::chmod(invitation.c_str(), 0600);
#endif
        auto bytes = std::filesystem::file_size(invitation);
        std::filesystem::resize_file(invitation, bytes - 1);
        rejects([&] { (void)join_pool(invitation, root / "truncated"); });
        require(!std::filesystem::exists(root / "truncated"), "invalid invitation left a partial setup");
        auto credential_path = std::filesystem::path(reinterpret_cast<char8_t const*>(worker.tls.key_file.c_str()));
        std::filesystem::remove(credential_path);
#ifdef _WIN32
        pos2gpu::create_private_directory(credential_path);
#else
        std::filesystem::create_symlink(authority.tls.key_file, credential_path);
#endif
        rejects([&] { (void)load_pool(worker.directory); });
        std::cout << "pool enrollment, private publication, validation and saved defaults passed\n";
        return 0;
    }
    catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
}
