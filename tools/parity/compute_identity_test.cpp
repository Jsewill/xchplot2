#include "host/ComputeIdentity.hpp"
#include "compute_pool_fixture.hpp"
#include <fstream>
#include <future>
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
#ifdef _WIN32
void long_enrollment(std::filesystem::path const& root, PoolIdentity const& issuer)
{
    namespace fs = std::filesystem;
    struct Handle { HANDLE value; ~Handle() { ::CloseHandle(value); } };
    auto parent = root;
    while (parent.native().size() < MAX_PATH) parent /= "nested-enrollment-directory";
    auto const path = parent / "paired-worker";
    auto request = prepare_pairing(parent / "unused" / ".." / L"paired-worker. ", issuer.pool_id, "long worker", "worker");
    auto resumed = prepare_pairing(path, issuer.pool_id, "long worker", "worker");
    require(request.pending.native().size() >= MAX_PATH && request.ticket == resumed.ticket,
        "a long pairing path did not resume its original key");
    auto decision = decide_pairing(issuer, resumed.request, true, resumed.code);
    auto joined = finish_pairing(resumed, path, JoinMode::Reuse, {}, public_pool_authority(issuer),
        decision, pool_policy(issuer.tls.membership_directory));
    require(joined.directory == path && load_pool(path)->node_id == joined.node_id &&
        !fs::exists(pos2gpu::private_storage_path(request.pending)), "long enrollment did not publish and clear its pending key");
    validate_tls_credentials(joined.tls);
    require(certificate_node_id(joined.tls.cert_file) == joined.node_id, "cannot read a long enrollment certificate");
    auto const other = create_pool(parent / "issuer", "another authority");
    auto const alias = other.directory / "INVITATION.PENDING";
    if (fs::exists(pos2gpu::private_storage_path(other.directory / "PROFILE")))
    {
        rejects([&] { invite_pool(other, alias, "overlap"); });
        require(!fs::exists(pos2gpu::private_storage_path(other.directory / "invitation.pending")) &&
            load_pool(other.directory)->policy_generation == other.policy_generation, "a journal alias blocked subsequent invitations");
    }
    else invite_pool(other, alias, "distinct invitation");
    auto const invitation = parent / std::wstring(240, L'i');
    {
        Handle old{pos2gpu::create_private_file_handle(other.directory / "credentials.pem", GENERIC_READ | DELETE, OPEN_EXISTING)};
        invite_pool(other, invitation, "another worker");
    }
    invite_pool(other, invitation, "another worker");
    rejects([&] { export_pool_policy(other, invitation); });
    auto nested = join_pool(invitation, path, JoinMode::AddPool);
    std::vector<PoolEnrollmentIssue> issues;
    auto members = additional_enrollments(path, issues);
    require(issues.empty() && members.size() == 1 && members.front().directory == nested.directory &&
        members.front().node_id == nested.node_id, "nested enrollment could not be reopened at its long path");
    validate_tls_credentials(members.front().tls);
    save_worker_intent(nested, WorkerIntent::Paused);
    require(load_worker_intent(*load_pool(nested.directory)) == WorkerIntent::Paused, "long enrollment lost its worker control");
    Handle primary{pos2gpu::open_private_directory(path, WRITE_DAC)};
    FILETIME before{}, after{};
    pos2gpu::PrivateFileSecurity owner;
    // The null SID belongs to no user, but its allow ACE still violates the
    // enrollment's owner-only DACL and is rejected even by a privileged caller.
    auto const sddl = L"D:P(A;;FA;;;" + std::wstring(owner.sid_text) + L")(A;;FR;;;S-1-0-0)";
    PSECURITY_DESCRIPTOR unexpected = nullptr;
    require(::ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &unexpected, nullptr),
        "cannot construct a test directory DACL");
    DWORD const dacl = DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION;
    require(::SetKernelObjectSecurity(primary.value, dacl, unexpected), "cannot set the test directory DACL");
    ::LocalFree(unexpected);
    bool refused = false;
    try { set_plotting_source(joined, nested, true); }
    catch (std::runtime_error const& error) { refused = std::string_view(error.what()).find("DACL") != std::string_view::npos; }
    require(::SetKernelObjectSecurity(primary.value, dacl, owner.descriptor), "cannot restore private directory access");
    require(refused && load_pool(nested.directory)->defaults.plotting_source, "failed directory notification lost its profile change");
    require(::GetFileTime(primary.value, nullptr, nullptr, &before), "cannot read primary enrollment timestamp");
    set_plotting_source(joined, nested, true);
    require(::GetFileTime(primary.value, nullptr, nullptr, &after) && ::CompareFileTime(&before, &after) != 0,
        "retrying an unchanged enrollment did not deliver its directory notification");
    rejects([&] { (void)create_pool(path, "existing"); });
    pos2gpu::for_each_private_entry(parent, [](fs::path const& name) {
        require(!name.native().starts_with(L".partial."), "failed long enrollment left a private staging directory");
    });
}
#endif
int main()
{
    try
    {
        pool_test::Directory directory;
        auto root = directory.path / std::filesystem::path(u8"enrollment-\u03bb-\u5b58"); std::filesystem::create_directory(root);
        {
            auto issuer = create_pool(root / "pairing-issuer", "creator");
#ifdef _WIN32
            long_enrollment(root, issuer);
#endif
            auto const wide = root / std::string(250, 'w');
            auto original = prepare_pairing(wide, issuer.pool_id, "wide worker", "worker");
            auto retry = prepare_pairing(wide, issuer.pool_id, "wide worker", "worker");
            require(original.ticket == retry.ticket, "a near-limit enrollment name lost its pending pairing");
            auto approval = decide_pairing(issuer, retry.request, true, retry.code);
            auto installed = finish_pairing(retry, wide, JoinMode::Reuse, {}, public_pool_authority(issuer), approval,
                pool_policy(issuer.tls.membership_directory));
            require(load_pool(wide)->node_id == installed.node_id, "a near-limit enrollment name failed to publish");
            auto path = root / "paired-worker";
            auto request = prepare_pairing(path, issuer.pool_id, "new worker", "worker");
#ifndef _WIN32
            auto physical = root / "physical";
            std::filesystem::create_directories(physical / "child");
            std::filesystem::create_directory_symlink(physical / "child", root / "alias");
            auto via_parent = root / "alias" / ".." / "paired-worker";
            auto nested = prepare_pairing(via_parent, issuer.pool_id, "nested worker", "worker");
            require(nested.pending == physical / "paired-worker.pairing" / issuer.pool_id &&
                nested.ticket != request.ticket, "distinct enrollment directories shared pending credentials");
            std::filesystem::create_directory_symlink(issuer.directory, physical / "enrollment-link");
            rejects([&] { (void)load_pool(root / "alias" / ".." / "enrollment-link" / ""); });
#endif
            auto resumed = prepare_pairing(path / "", issuer.pool_id, "new worker", "worker");
            require(resumed.code == request.code && resumed.ticket == request.ticket &&
                resumed.private_key == request.private_key && request.code.size() == 19 && !load_pool(path),
                "interrupted pairing lost the original request or installed credentials before approval");
            auto denied = prepare_pairing(root / "declined", issuer.pool_id, "other worker", "worker");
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
            require(member.name == "new worker" && !member.can_invite && !std::filesystem::exists(request.pending),
                "paired worker did not install its own credentials and clear the pending key");
            rejects([&] { (void)decide_pairing(member, request.request, true, request.code); });
            revoke_pool_member(issuer, member.node_id);
            rejects([&] { (void)decide_pairing(issuer, request.request, true, request.code); });
        }
        {
            auto issuer = create_pool(root / "open-issuer", "broker");
            auto path = root / "open-worker";
            auto ca = public_pool_authority(issuer);
            auto open = prepare_pairing(path, issuer.pool_id, "worker", "worker", PairingPolicy::Open);
            auto signed_open = decide_pairing(issuer, open.request, true, {}, PairingPolicy::Open);
            ComputeDefaults stricter; stricter.join_policy = PairingPolicy::Approve;
            rejects([&] { (void)finish_pairing(open, path, JoinMode::Reuse, stricter, ca, signed_open, pool_policy(issuer.tls.membership_directory)); });
            auto guarded = prepare_pairing(path, issuer.pool_id, "worker", "worker", PairingPolicy::Approve);
            require(guarded.ticket != open.ticket && guarded.request.policy == PairingPolicy::Approve, "changed enrollment reused a weaker request");
            rejects([&] { (void)finish_pairing(open, path, JoinMode::Reuse, {}, ca, signed_open, pool_policy(issuer.tls.membership_directory)); });
            auto altered = guarded.request; altered.policy = PairingPolicy::Open;
            rejects([&] { (void)decide_pairing(issuer, altered, true, {}, PairingPolicy::Open); });
            configure_broker_policy(issuer, PairingPolicy::Code);
            auto resources = issuer.defaults; resources.cpus = 1; configure_pool(issuer, resources);
            resources.cpus = 2; configure_pool(issuer, resources);
            require(saved_broker_policy(issuer) == PairingPolicy::Code && load_pool(issuer.directory)->defaults.cpus == 2,
                "editing resources changed the live enrollment policy");
            rejects([&] { (void)decide_pairing(issuer, guarded.request, true, {}, PairingPolicy::Approve); });
            configure_broker_policy(issuer, PairingPolicy::Invite);
            rejects([&] { (void)decide_pairing(issuer, guarded.request, true, guarded.code); });
            configure_broker_policy(issuer, PairingPolicy::Approve);
            auto approval = decide_pairing(issuer, guarded.request, true, {}, PairingPolicy::Approve);
            auto member = finish_pairing(guarded, path, JoinMode::Reuse, stricter, ca, approval, pool_policy(issuer.tls.membership_directory));
            require(member.defaults.join_policy == PairingPolicy::Approve, "joined machine lost its local minimum");
        }
        require(!load_pool(root / "missing"), "read-only pool lookup created a profile");
        {
            auto const path = root / "first-fill";
            std::promise<void> start;
            auto ready = start.get_future().share();
            auto open = [&] { ready.wait(); return open_or_create_pool(path, "storage machine", true); };
            auto first = std::async(std::launch::async, open);
            auto second = std::async(std::launch::async, open);
            start.set_value();
            auto host = first.get(), concurrent = second.get();
            require(host.pool_id == concurrent.pool_id && host.node_id == concurrent.node_id && host.local_fill_seed,
                "concurrent first fills published different pool or seed identities");
            auto settings = host.defaults; settings.discovery = false;
            configure_pool(host, settings);
            auto reused = open_or_create_pool(path, "configure persistent broker", false);
            require(reused.pool_id == host.pool_id && reused.local_fill_seed && !reused.defaults.discovery &&
                reused.defaults.used_for_plotting(true) && !reused.defaults.used_for_plotting(false),
                "opening an automatic fill pool lost the original seed scope or settings");
            set_plotting_source(reused, reused, true);
            // A concurrent configuration update must preserve an explicit source selection.
            auto stale = reused.defaults; stale.cpus = 1; configure_pool(reused, stale);
            auto selected = *load_pool(path);
            require(selected.local_fill_seed && selected.defaults.used_for_plotting(false),
                "explicitly selecting the first-fill source lost its scope or seed identity");
            set_plotting_source(selected, selected, false);
            require(!load_pool(path)->defaults.used_for_plotting(true), "withdrawing the source left it enabled for fill");
        }
        auto authority = create_pool(root / "authority", "storage machine");
        for (bool lent : {false, true})
        {
            auto host = open_or_create_pool(root / (lent ? "old-lender" : "old-plotter"), "old fill", true);
            if (lent) { (void)lock_worker_command(host); (void)lock_running_worker(host, true); }
            auto const profile = host.directory / "profile";
            std::ifstream input(profile, std::ios::binary);
            std::string text{std::istreambuf_iterator<char>(input), {}}; input.close();
            auto const header = text.find('\n');
            require(text.substr(0, header) == "xchplot2-compute-10", "unexpected new first-fill profile");
            text.replace(0, header, "xchplot2-compute-9");
            { std::ofstream saved(profile, std::ios::binary); saved << text; }
            auto old = *load_pool(host.directory);
            auto const expected = lent ? host.pool_id : std::string{};
            require(old.worker_pool_id() == expected, "historical first-fill worker selection changed");
            if (lent)
            {
                auto active = old.defaults; active.worker_lifetime = WorkerLifetime::Foreground;
                configure_pool(old, active);
                auto running = *load_pool(host.directory);
                (void)lock_worker_command(running);
                require(load_pool(host.directory)->legacy_worker_selection, "an active older worker was forced to change its profile");
                configure_pool(running, old.defaults);
            }
            (void)lock_running_worker(old, true); (void)lock_worker_command(old);
            auto current = *load_pool(host.directory);
            require(!current.legacy_worker_selection && current.worker_pool_id() == expected && current.defaults.worker_pool == expected,
                "worker lifecycle changed the historical lending preference");
        }
        require(!open_or_create_pool(authority.directory, "fill", true).local_fill_seed,
            "automatic fill replaced an explicitly created pool's seed scope");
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
            invite_pool(authority, root / "blocked.invite", "blocked");
            require(load_pool(authority.directory)->policy_generation == generation + 1,
                "retrying a denied credential replacement changed more than one membership");
        }
#endif
        rejects([&] { invite_pool(authority, invitation, "replacement"); });
        auto worker = join_pool(invitation, root / "worker");
        require(authority.defaults.plotting_source && !worker.defaults.plotting_source &&
            authority.defaults.worker_lifetime == WorkerLifetime::Stopped,
            "creating a pool or joining as a worker selected the wrong plotting role");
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
        require(legacy.defaults.max_brokers == 128 && legacy.defaults.broker_port == 18444 && legacy.defaults.worker_port == 0 &&
            legacy.defaults.plotting_source && legacy.defaults.worker_lifetime == WorkerLifetime::Legacy,
            "original profile changed its listener, broker limit or plotting role");
        std::string v2 = original.str(); v2.replace(0, 18, "xchplot2-compute-2");
        auto const interfaces = v2.find('\n', v2.find('\n') + 1);
        auto const resources = v2.find('\n', interfaces + 1);
        v2.insert(resources, " 256");
        { std::ofstream output(worker.directory / "profile"); output << v2; }
        legacy = *load_pool(worker.directory);
        require(legacy.defaults.max_brokers == 256 && legacy.defaults.broker_port == 18444 && legacy.defaults.worker_port == 0,
            "v2 profile changed its listener behavior");
        auto v3 = v2; v3.replace(0, 18, "xchplot2-compute-3"); v3.insert(resources + 4, " 23456 23457");
        { std::ofstream output(worker.directory / "profile"); output << v3; }
        legacy = *load_pool(worker.directory);
        require(legacy.defaults.broker_policy == PairingPolicy::Open && legacy.defaults.join_policy == PairingPolicy::Open &&
            legacy.defaults.broker_port == 23456 && legacy.defaults.worker_port == 23457 && legacy.defaults.interfaces == defaults.interfaces,
            "v3 profile lost routes or did not inherit open enrollment");
        auto v4 = v3; v4.replace(0, 18, "xchplot2-compute-4"); v4.insert(v4.find('\n', resources), " approve code");
        { std::ofstream output(worker.directory / "profile"); output << v4; }
        legacy = *load_pool(worker.directory);
        require(saved_worker_pool(legacy).pool_id == worker.pool_id && legacy.defaults.join_policy == PairingPolicy::Code &&
            legacy.defaults.broker_policy == PairingPolicy::Approve && legacy.defaults.interfaces == defaults.interfaces,
            "v4 profile changed its worker pool, enrollment restrictions or interfaces");
        auto other = create_pool(root / "other-pool", "other");
        auto second_invitation = root / "other-worker.invite"; invite_pool(other, second_invitation, worker.name);
        auto secondary = join_pool(second_invitation, worker.directory, JoinMode::AddPool);
        std::vector<PoolEnrollmentIssue> issues;
        require(additional_plotting_pools(worker.directory, issues).empty() &&
            additional_enrollments(worker.directory, issues).front().node_id == secondary.node_id && issues.empty(),
            "a second worker enrollment became a plotting source");
        auto preferred = legacy.defaults; preferred.worker_pool = secondary.pool_id;
        preferred.worker_lifetime = WorkerLifetime::Background;
        preferred.worker_arguments = {"--harvester-root", "farm with spaces and \"quotes\""};
        configure_pool(legacy, preferred);
        require(saved_worker_pool(*load_pool(worker.directory)).node_id == secondary.node_id &&
            load_pool(worker.directory)->node_id == worker.node_id, "saved worker selection replaced the primary identity");
        auto const fingerprint = certificate_identity(secondary.tls.cert_file);
        set_plotting_source(worker, secondary, true);
        set_plotting_source(worker, secondary, true);
        require(additional_plotting_pools(worker.directory, issues).front().pool_id == secondary.pool_id,
            "a saved worker enrollment could not be used for plotting");
        set_plotting_source(worker, worker, false);
        set_plotting_source(worker, secondary, false);
        set_plotting_source(worker, secondary, false);
        // Apply a resource edit that started before the source and worker selections changed.
        auto concurrent = legacy.defaults; concurrent.slots = 3; configure_pool(legacy, concurrent);
        auto current = *load_pool(worker.directory);
        require(!current.defaults.plotting_source && current.defaults.worker_lifetime == preferred.worker_lifetime &&
            current.defaults.worker_arguments == preferred.worker_arguments && saved_worker_pool(current).node_id == secondary.node_id &&
            additional_plotting_pools(worker.directory, issues).empty() && certificate_identity(secondary.tls.cert_file) == fingerprint &&
            load_worker_intent(current) == WorkerIntent::Paused, "editing plotting sources changed worker settings or credentials");
        preferred.worker_pool = "../other-pool"; rejects([&] { configure_pool(legacy, preferred); });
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
