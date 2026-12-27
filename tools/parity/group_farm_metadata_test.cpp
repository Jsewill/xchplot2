#include "host/GroupPublication.hpp"
#include <fstream>
#include <iostream>
#include <random>

using namespace group_grow;
namespace fs = std::filesystem;
void check(bool value, char const* message) { if (!value) throw std::runtime_error(message); }
template<class Function> void rejects(Function action, char const* message)
{
    bool rejected = false;
    try { action(); } catch (std::runtime_error const&) { rejected = true; }
    check(rejected, message);
}
struct Directory
{
    fs::path path;
    std::vector<fs::path> nested;
    Directory()
    {
        std::random_device random;
        for (unsigned attempt = 0; attempt < 32; ++attempt)
        {
            path = fs::temp_directory_path() / ("group-farm-metadata-test-" + std::to_string(random()) + '-' + std::to_string(random()));
            if (!file_io::make_directory(path)) return;
            check(errno == EEXIST, "cannot create metadata test directory");
        }
        throw std::runtime_error("cannot create unique metadata test directory");
    }
    ~Directory()
    {
        for (auto it = nested.rbegin(); it != nested.rend(); ++it) file_io::remove_directory(*it);
        std::error_code error; fs::remove_all(path, error);
    }
};
#ifdef _WIN32
struct IndexTestAccount
{
    std::wstring previous;
    explicit IndexTestAccount(fs::path const& state) {
        if (auto const* value = ::_wgetenv(L"LOCALAPPDATA")) previous = value;
        check(!::_wputenv_s(L"LOCALAPPDATA", state.c_str()), "cannot isolate group index account state");
    }
    ~IndexTestAccount() { ::_wputenv_s(L"LOCALAPPDATA", previous.c_str()); }
};
void group_index_ownership(fs::path const& fixture)
{
    auto const state = fixture / "index-account";
    fs::create_directory(state);
    IndexTestAccount account(state);
    pos2gpu::PrivateFileSecurity owner, names(true);
    auto const parent = fixture / "private-index-parent", shared = fixture / "shared-index-parent";
    pos2gpu::create_private_directory(parent);
    check(::CreateDirectoryW(shared.c_str(), &names.attributes), "cannot create shared index parent");
    pos2gpu::create_private_directory(parent / "first");
    pos2gpu::create_private_directory(parent / "second");
    pos2gpu::create_private_directory(shared / "private");
    farm::inventory_detail::RootHandle root(parent), visible(shared), first(parent / "first"),
        second(parent / "second"), hidden(shared / "private");
    auto const handle = [](auto const& dir) { return file_io::handle(dir.handle.fd); };
    publication::validate_name_index(handle(first), handle(root), nullptr);
    rejects([&] { publication::validate_name_index(handle(hidden), handle(visible), nullptr); },
        "a private name index concealed claims on a shared destination");
    rejects([&] { (void)publication::bound_index_owner(root, handle(first)); }, "cold lookup adopted an unbound directory");
    check(!fs::exists(state / "xchplot2"), "read-only index lookup created private state");
    (void)publication::bound_index_owner(root, handle(first), owner.sid());
    auto const records = farm_metadata_detail::account_state_directory("group-indexes", false);
    auto const a = fs::directory_iterator(records)->path();
    auto cold = publication::bound_index_owner(root, handle(first));
    check(::EqualSid(cold.data(), owner.sid()), "cold lookup lost its creating account");
    rejects([&] { (void)publication::bound_index_owner(visible, handle(first)); }, "index receipt accepted another parent");
    rejects([&] { (void)publication::bound_index_owner(root, handle(second)); }, "index receipt accepted another directory");
    (void)publication::bound_index_owner(root, handle(second), owner.sid());
    for (auto const& entry : fs::directory_iterator(records)) if (entry.path() != a) {
        auto const copied = farm_metadata_detail::read_location_record(a, 256 * 1024);
        std::ofstream(entry.path(), std::ios::binary | std::ios::trunc).write(copied.data(), std::streamsize(copied.size()));
    }
    rejects([&] { (void)publication::bound_index_owner(root, handle(second)); }, "a copied private receipt claimed a different index");
    PACL acl = nullptr; BOOL present = FALSE, inherited = FALSE;
    check(::GetSecurityDescriptorDacl(names.descriptor, &present, &acl, &inherited) && present, "expected public name ACL");
    auto writable = a.native();
    check(::SetNamedSecurityInfoW(writable.data(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
        nullptr, nullptr, acl, nullptr) == ERROR_SUCCESS, "cannot expose the disposable index receipt");
    rejects([&] { (void)publication::bound_index_owner(root, handle(first)); }, "unprotected local index receipt was trusted");
}
void redirected_group_index(fs::path const& root, fs::path const& alias)
{
    Directory account;
    IndexTestAccount settings(account.path);
    auto const name = "group-index-" + farm_metadata_detail::state_nonce();
    auto const target = root / name / "member.gplot", other = alias / name / target.filename();
    check(fs::create_directory(target.parent_path()), "cannot create SMB group index fixture");
    auto const index = target.parent_path() / farm_metadata_detail::group_index_name();
    check(publication::pin_work_directory(target, true, nullptr, true).has_value(), "cannot create remote plot key");
    check(publication::pin_work_directory(other, false).has_value(), "SMB alias lost its authenticated plot key");
    fs::rename(account.path / "xchplot2", account.path / "saved");
    rejects([&] { (void)publication::pin_work_directory(other, false); }, "cold lookup adopted a key without its private receipt");
    rejects([&] { (void)publication::pin_work_directory(other, true, nullptr, true); }, "writer adopted a key without its private receipt");
    check(!fs::exists(account.path / "xchplot2"), "existing SMB index created a replacement private ownership record");
    check(fs::remove(index / target.filename()) && fs::remove(index) && fs::remove(target.parent_path()),
        "cannot clean the temporary SMB plot claim");
}
#endif
void record(fs::path const& path)
{ std::ofstream file(path); file << "unchanged legacy bytes\n"; check(bool(file), "cannot write metadata test record"); }
#ifdef XCHPLOT2_GROUP_MOVE_FAULTS
bool disable_exclusive_rename = false, disable_links = false, interrupt_unlink = false, disable_attributes = false;
std::string no_rename_root;
bool interrupt_locator = false, occupy_locator = false;
int probe_error = 0;
bool fail_probe_sync = false;
fs::path failed_directory, failed_account_parent;
extern "C" int __real_fsync(int);
extern "C" int __wrap_fsync(int fd)
{
    if (fail_probe_sync || !failed_directory.empty() || !failed_account_parent.empty()) {
        auto const path = fs::read_symlink("/proc/self/fd/" + std::to_string(fd));
        if ((fail_probe_sync && path.filename().native().starts_with(".xchplot2-index-")) || path == failed_directory ||
            (!failed_account_parent.empty() && path.parent_path() == failed_account_parent && path.filename().native().size() == 64 && fs::is_empty(path))) {
            errno = EIO;
            return -1;
        }
    }
    return __real_fsync(fd);
}
extern "C" int __real_renameat2(int, char const*, int, char const*, unsigned);
extern "C" int __wrap_renameat2(int a, char const* from, int b, char const* to, unsigned flags)
{
    if (flags == RENAME_NOREPLACE && disable_exclusive_rename) { errno = EOPNOTSUPP; return -1; }
    if (flags == RENAME_NOREPLACE && !no_rename_root.empty()) {
        auto source = fs::path(from);
        if (!source.is_absolute() && a != AT_FDCWD) source = fs::read_symlink("/proc/self/fd/" + std::to_string(a)) / source;
        if (source.native().starts_with(no_rename_root)) { errno = probe_error ? probe_error : EINVAL; return -1; }
    }
    return __real_renameat2(a, from, b, to, flags);
}
extern "C" int __real_linkat(int, char const*, int, char const*, int);
extern "C" int __wrap_linkat(int a, char const* from, int b, char const* to, int flags)
{
    if (disable_links) { errno = EOPNOTSUPP; return -1; }
    if (occupy_locator && std::string_view(to) == ".xchplot2") {
        int const fd = ::openat(b, to, O_WRONLY | O_CREAT | O_EXCL, 0600);
        check(fd >= 0 && ::write(fd, "occupied", 8) == 8 && !::close(fd), "cannot occupy fixture locator");
    }
    return __real_linkat(a, from, b, to, flags);
}
extern "C" int __real_unlinkat(int, char const*, int);
extern "C" int __wrap_unlinkat(int fd, char const* name, int flags)
{
    if (!flags && (interrupt_unlink || (interrupt_locator && std::string_view(name).starts_with("plot.partial.")))) {
        errno = EIO; return -1;
    }
    return __real_unlinkat(fd, name, flags);
}
extern "C" int __real_fsetxattr(int, char const*, void const*, size_t, int);
extern "C" int __wrap_fsetxattr(int fd, char const* name, void const* bytes, size_t length, int flags)
{
    if (disable_attributes && !std::strcmp(name, publication::linked_move::attribute)) { errno = EOPNOTSUPP; return -1; }
    return __real_fsetxattr(fd, name, bytes, length, flags);
}
void recoverable_publication(fs::path const& directory)
{
    fs::create_directory(directory);
    auto const released = directory / "former-claim"; fs::create_directory(released);
    record(released / "entry"); fs::remove(released / "entry");
    failed_directory = released;
    try { publication::remove_empty_directory(released); throw std::runtime_error("group directory writeback was skipped"); }
    catch (fs::filesystem_error const& error) { check(error.code().value() == EIO, "group cleanup changed the underlying error"); }
    failed_directory.clear();
    check(fs::is_directory(released) && publication::remove_empty_directory(released), "failed writeback recycled a group directory");
    disable_exclusive_rename = true;
    auto const unsupported = directory / "unsupported.gplot";
    disable_links = true;
    rejects([&] { publication::open(unsupported, file_io::create | file_io::exclusive | file_io::read_write, true); },
        "unsupported publication was admitted for construction");
    disable_links = false;
    check(fs::is_empty(directory), "publication preflight created a group or left a failed probe");
    for (auto const& name : {std::string("compact.gplot"), std::string(publication::component_limit(directory), 'L')})
    {
        auto const target = directory / name;
        int fd = publication::open(target, file_io::create | file_io::exclusive | file_io::read_write, true);
        char const payload[] = "the completed members";
        check(fd >= 0 && ::write(fd, payload, sizeof(payload)) == sizeof(payload) && !file_io::close_file(fd), "cannot make fallback publication fixture");
        fs::path const hidden = publication::partial(target);
        auto const intact = [&](fs::path const& path) {
            std::ifstream f(path, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(f), {}) == std::string(payload, sizeof(payload));
        };
        auto const occupied = directory / "occupied-final.gplot";
        record(occupied);
        try { publication::publish(target, nullptr, occupied); throw std::runtime_error("occupied final name was replaced"); }
        catch (fs::filesystem_error const& error) {
            check(error.code() == std::errc::file_exists && error.path1() == occupied &&
                std::string(error.what()).find("resume the same job") != std::string::npos,
                "publication conflict omitted its path or recovery action");
        }
        check(intact(hidden) && fs::exists(occupied), "publication conflict lost the staged or occupied file");
        fs::remove(occupied);
        record(target); // Independently occupied destination. Never overwrite.
        rejects([&] { publication::publish(target); }, "occupied publication target was replaced");
        check(intact(hidden) && !intact(target), "collision damaged a group publication");
        check(fs::remove(target), "cannot remove competing test group");
        disable_attributes = true;
        rejects([&] { publication::publish(target); }, "missing publication receipts were ignored");
        disable_attributes = false;
        check(intact(hidden) && !fs::exists(target), "missing attributes exposed an incomplete group");
        disable_links = true;
        rejects([&] { publication::publish(target); }, "missing publication hard links were ignored");
        disable_links = false;
        check(intact(hidden) && !fs::exists(target), "missing hard links overwrote the source");
        publication::recover(target); // An intent written before linking can resume.
        check(intact(target) && !fs::exists(hidden), "original publication did not resume");
        for (bool hide : {true, false})
        {
            interrupt_unlink = true;
            rejects([&] { if (hide) publication::hide(target); else publication::publish(target); }, "interrupted namespace move reported success");
            interrupt_unlink = false;
            check(fs::equivalent(target, hidden) && fs::hard_link_count(hidden) == 2, "interruption did not retain both original names");
            rejects([&] { (void)publication::path(target); }, "read-only group lookup silently repaired the move");
            auto const extra = directory / "independent-link";
            fs::create_hard_link(hidden, extra);
            rejects([&] { publication::recover(target); }, "an unrecorded third alias was removed");
            check(fs::hard_link_count(extra) == 3 && fs::remove(extra), "unexpected alias changed during recovery");
            int owner = ::open(target.c_str(), O_RDONLY | O_CLOEXEC);
            check(owner >= 0 && !::flock(owner, LOCK_EX | LOCK_NB), "cannot acquire group fixture lease");
            rejects([&] { publication::recover(target); }, "recovery changed a locked publisher's group");
            ::close(owner);
            if (name == "compact.gplot" && hide) {
                auto const copy = directory.parent_path() / "copied-publication";
                fs::create_directory(copy); fs::copy_file(target, copy / name);
                auto const alternate = copy / (name + ".partial");
                fs::create_hard_link(copy / name, alternate);
                std::array<char, 4096> intent{};
                auto const bytes = ::getxattr(target.c_str(), publication::linked_move::attribute, intent.data(), intent.size());
                check(bytes > 0 && !::setxattr(alternate.c_str(), publication::linked_move::attribute, intent.data(), size_t(bytes), XATTR_CREATE),
                    "could not reproduce a copied publication receipt");
                rejects([&] { publication::recover(copy / name); }, "a replacement directory adopted the original move");
                check(fs::equivalent(copy / name, alternate) && intact(alternate), "copy recovery changed an unrelated group");
                auto const moved = directory.parent_path() / "renamed-publication";
                fs::rename(directory, moved);
                publication::recover(moved / name);
                fs::rename(moved, directory);
            } else publication::recover(target);
            check(intact(hide ? hidden : target) && !fs::exists(hide ? target : hidden), "recovery used the wrong direction");
        }
        fs::create_hard_link(target, hidden);
        publication::recover(target);
        rejects([&] { (void)publication::path(target); }, "an unmarked pair was treated as a pending move");
        check(fs::equivalent(hidden, target) && intact(target), "recovery consumed an unmarked file");
        check(fs::remove(hidden) && fs::remove(target), "could not release the protected group test");
        // A directory job chooses its final name only after it knows the
        // actual membership. Exercise the three durable link-move boundaries.
        auto const actual = directory / "actual-count.gplot";
        for (unsigned step = 0; step != 3; ++step)
        {
            int const output = publication::open(target, file_io::create | file_io::exclusive | file_io::read_write, true);
            check(output >= 0 && ::write(output, payload, sizeof(payload)) == sizeof(payload) && !::close(output),
                "could not create a private group with its old work key");
            disable_links = step == 0; interrupt_unlink = step != 0;
            rejects([&] { publication::publish(target, nullptr, actual); }, "counted publication fault was ignored");
            disable_links = interrupt_unlink = false;
            if (step == 2)
            {
                check(fs::remove(hidden) && intact(actual), "could not simulate the interrupted final directory sync");
                publication::recover(actual);
            }
            else publication::recover(target, actual);
            check(intact(actual) && !fs::exists(hidden) && !fs::exists(target) && !publication::linked_move::marked(actual),
                "counted publication lost its private origin, member bytes or final name");
            check(fs::remove(actual), "could not release the counted publication");
        }
    }
    // A migration knows its exact stage, public name and sealed bytes from
    // the private journal. A receipt alone cannot move an unverified file.
    {
        auto const stage = directory / ".migration-stage", output = directory / "replacement.gplot";
        std::string const expected = "verified replacement";
        { std::ofstream file(stage); file << expected; }
        interrupt_unlink = true;
        rejects([&] { publication::rename(stage.string(), output.string()); }, "migration publication ignored an interruption");
        interrupt_unlink = false;
        rejects([&] { publication::linked_move::recover(output, {}, stage, [](int) { throw std::runtime_error("wrong seal"); }); },
            "a recovery rejected by the content verifier was committed");
        check(fs::equivalent(stage, output), "a rejected seal removed one of the reviewed names");
        bool verified = false;
        publication::linked_move::recover(output, {}, stage, [&](int fd) {
            std::string bytes(expected.size(), '\0');
            check(::pread(fd, bytes.data(), bytes.size(), 0) == ssize_t(bytes.size()) && bytes == expected, "the sealed bytes changed");
            verified = true;
        });
        check(verified && !fs::exists(stage) && !publication::linked_move::marked(output) && fs::remove(output),
            "the sealed migration move did not finish at its reviewed public name");
    }
    // A previously visible group can keep either its chosen name or its
    // automatic name in a native key, even when the adjacent suffix fits.
    for (auto const* payload : {publication::literal_partial, "group.partial"})
    {
        auto const target = directory / "retained.gplot";
        auto const sibling = directory / "retained.gplot.partial";
        { std::ofstream file(target); file << "PoS2" << std::string(64, 'x'); }
        record(sibling);
        auto const bytes = fs::file_size(target);
        disable_links = true;
        rejects([&] { publication::hide(target, nullptr, payload); }, "failed indexed hide was ignored");
        disable_links = false;
        publication::recover(target);
        fs::path const hidden = publication::partial(target);
        check(hidden.filename() == payload && !fs::exists(target) && fs::file_size(hidden) == bytes,
            "source-only group move failed to recover its saved name");
        interrupt_unlink = true;
        rejects([&] { publication::publish(target); }, "failed indexed publication was ignored");
        interrupt_unlink = false;
        check(fs::equivalent(hidden, target), "indexed move did not retain both authorized names");
        if (std::string_view(payload) == "group.partial")
            check(fs::remove(hidden), "could not simulate the interrupted indexed directory sync");
        publication::recover(target);
        check(!publication::linked_move::marked(target) && fs::file_size(target) == bytes && fs::remove(target) &&
            fs::file_size(sibling) == std::string_view("unchanged legacy bytes\n").size() && fs::remove(sibling),
            "destination-only indexed publication failed to recover its visible name");
    }
    disable_exclusive_rename = false;
}
#endif
#ifdef GROUP_METADATA_TEST_PUBLIC_STORAGE
// A fixed-mode mount ignores the requested permissions and gives the root a
// new inode on remount. Limit the syscall substitutions to one test directory.
static std::string public_fixture;
static fs::path nfs_publication_fixture;
static bool renumber_fixture = false, force_public_files = true;
extern "C" int __real_mkostemp(char*, int);
extern "C" int __wrap_mkostemp(char* pattern, int flags)
{
    int const fd = __real_mkostemp(pattern, flags);
    if (fd >= 0 && force_public_files && !public_fixture.empty() && fs::path(pattern).parent_path() == public_fixture)
        check(!::fchmod(fd, 0666), "cannot simulate public volume file permissions");
    return fd;
}
extern "C" int __real_fstatfs(int, struct statfs*);
extern "C" int __wrap_fstatfs(int fd, struct statfs* result)
{
    int const code = __real_fstatfs(fd, result);
    if (!code && (!public_fixture.empty() || !nfs_publication_fixture.empty())) {
        std::error_code ec;
        auto const path = fs::read_symlink("/proc/self/fd/" + std::to_string(fd), ec);
        if (!ec && !public_fixture.empty() && path == public_fixture) result->f_type = file_io::exfat_magic;
        if (!ec && !nfs_publication_fixture.empty() && path.parent_path() == nfs_publication_fixture) result->f_type = NFS_SUPER_MAGIC;
    }
    return code;
}
extern "C" int __real_stat(char const*, struct stat*);
extern "C" int __real_statx(int, char const*, int, unsigned, struct statx*);
extern "C" int __wrap_statx(int dirfd, char const* path, int flags, unsigned mask, struct statx* value)
{
    int const code = __real_statx(dirfd, path, flags, mask, value);
    // On exFAT, renaming a child advances the parent directory's creation time.
    if (!code && renumber_fixture && !public_fixture.empty() && fs::path(path) == fs::path(public_fixture) / ".xchplot2" &&
        S_ISDIR(value->stx_mode)) value->stx_btime.tv_sec += 60;
    return code;
}
extern "C" int __wrap_stat(char const* path, struct stat* value)
{
    int const code = __real_stat(path, value);
    if (!code && renumber_fixture && public_fixture == path) value->st_ino += 123;
    return code;
}
#ifdef XCHPLOT2_GROUP_MOVE_FAULTS
void nfs_writer_lease(fs::path const& scratch)
{
    nfs_publication_fixture = scratch / "server-links"; fs::create_directory(nfs_publication_fixture);
    farm::inventory_detail::RootHandle root(nfs_publication_fixture);
    farm::inventory_detail::Handle owner, contender;
    auto const lock = [&](int mode, auto& handle) { return lock_nfs_farming_directory(root.handle.fd,
        mode | LOCK_NB, file_io::FileUse::group, handle); };
    check(!lock(LOCK_EX, owner) && lock(LOCK_SH, contender) && errno == EWOULDBLOCK, "NFS coordinator did not exclude an independent writer");
    owner = {};
    check(!lock(LOCK_SH, contender), "released NFS directory lock could not be reused"); contender = {};
    auto const sentinel = nfs_publication_fixture / ".xchplot2.directory.lock";
    record(sentinel);
    rejects([&] { (void)lock(LOCK_EX, owner); }, "NFS publication adopted a foreign directory lock file");
    check(fs::file_size(sentinel) == std::string_view("unchanged legacy bytes\n").size(), "NFS lock handling changed a foreign file");
    auto const output = nfs_publication_fixture / "test.gplot";
    fs::path const source = publication::partial(output);
    record(source);
    int writer = ::open(source.c_str(), O_RDWR | O_CLOEXEC);
    check(writer >= 0 && !::flock(writer, LOCK_EX | LOCK_NB), "cannot acquire fallback writer lease");
    disable_exclusive_rename = true; interrupt_unlink = true;
    rejects([&] { publication::publish(output, &writer); }, "interrupted NFS publication reported success");
    interrupt_unlink = false;
    check(fs::equivalent(source, output) && fs::read_symlink("/proc/self/fd/" + std::to_string(writer)) == output,
        "NFS writer did not move its lease to the surviving name before unlinking");
    rejects([&] { publication::recover(output); }, "recovery bypassed the transferred NFS writer lease");
    ::close(writer); publication::recover(output);
    check(!fs::exists(source) && fs::hard_link_count(output) == 1, "NFS publication did not recover under a single surviving name");
    writer = ::open(output.c_str(), O_RDWR | O_CLOEXEC);
    check(writer >= 0 && !::flock(writer, LOCK_EX | LOCK_NB), "cannot reopen published NFS fixture");
    publication::hide(output, &writer);
    check(!fs::exists(output) && fs::hard_link_count(source) == 1 &&
        fs::read_symlink("/proc/self/fd/" + std::to_string(writer)) == source, "NFS growth did not retain its private writer lease");
    ::close(writer); disable_exclusive_rename = false; nfs_publication_fixture.clear();
}
#endif
void public_state(fs::path const& scratch)
{
#ifdef XCHPLOT2_GROUP_MOVE_FAULTS
    nfs_writer_lease(scratch);
#endif
    check(farming_path_on_mount("/old/plots", "/old", "/") == farming_path_on_mount("/new/plots", "/new", "/") &&
        farming_path_on_mount("/bind", "/bind", "/plots") == fs::path("/plots"),
        "remount and bind spellings lost the same directory on its volume");
    rejects([] { (void)farming_path_on_mount("/other/plots", "/old", "/"); }, "unrelated path identified a mount directory");
    auto const output = scratch / "public-farm", copy = scratch / "public-copy", account = scratch / "account-state";
    fs::create_directory(output); fs::create_directory(copy);
    public_fixture = output.string();
    auto const* previous = std::getenv("XDG_STATE_HOME");
    std::optional<std::string> saved = previous ? std::optional<std::string>{previous} : std::nullopt;
    struct Restore {
        std::optional<std::string>& state;
        ~Restore() {
            if (state) ::setenv("XDG_STATE_HOME", state->c_str(), 1); else ::unsetenv("XDG_STATE_HOME");
            public_fixture.clear(); renumber_fixture = false; force_public_files = true;
        }
    } restore{saved};
    check(!::setenv("XDG_STATE_HOME", account.c_str(), 1), "cannot select fixture account");
    rejects([&] { pos2gpu::PlotOutputTemp record(output / "keys.tsv", pos2gpu::OutputAccess::private_record); },
        "fixed public permissions admitted a private file");
    check(fs::is_empty(output), "refusing a public private record left a temporary or destination");
    auto const initial = farm_metadata_detail::native_directory_identity(output);
    FarmingMetadataDirectory first(output);
    first.require_fresh();
    {
        struct RestoreMask { mode_t mask = ::umask(0); ~RestoreMask() { ::umask(mask); } } mask;
        first.create();
    }
    first.check();
    auto const app = account / "xchplot2";
    struct stat app_info{};
    check(!::stat(app.c_str(), &app_info) && !(app_info.st_mode & 0077), "permissive umask exposed the account state namespace");
    check(!::chmod(app.c_str(), 0777), "cannot simulate writable account namespace");
    rejects([&] { (void)farm_metadata_detail::account_state_directory("new-private-area", true); },
        "writable account namespace accepted a private location");
    check(!fs::exists(app / "new-private-area") && !::chmod(app.c_str(), 0700), "unsafe account state was not refused before creation");
    check(first.account_pin && first.path.parent_path().parent_path() == account / "xchplot2/farms",
        "public farm records escaped protected account storage");
    record(first.path / "grow-farm.plan");
    auto const locator = output / ".xchplot2";
    check(farm_metadata_detail::location_key(locator).size() == 64 && !fs::exists(output / "grow-farm.plan"),
        "public destination exposed a private farm plan");
    FarmingMetadataDirectory again(output);
    check(again.recorded && again.path == first.path, "immediate farm recovery lost its first private plan");
    renumber_fixture = true;
    check(farm_metadata_detail::native_directory_identity(output) != initial &&
        farm_metadata_detail::farm_account_binding(output).second == initial,
        "remount recovery used a transient directory inode for the saved job");
    FarmingMetadataDirectory remounted(output); remounted.check();
    fs::copy_file(locator, copy / ".xchplot2");
    rejects([&] { FarmingMetadataDirectory foreign(copy); }, "copying a public locator transferred its private farm");

    auto const secured = scratch / "owned-farm";
    fs::create_directory(secured);
    public_fixture = secured.string(); force_public_files = false; renumber_fixture = false;
    auto const before = farm_metadata_detail::native_directory_identity(secured);
    FarmingMetadataDirectory owned(secured); owned.create(); owned.require_fresh();
    check(!owned.account_pin && owned.on_volume_identity == before, "owner-only volume lost its local farm identity");
    renumber_fixture = true;
    FarmingMetadataDirectory same_disk(secured); same_disk.require_fresh();
    check(farm_metadata_detail::native_directory_identity(secured) != before && same_disk.on_volume_identity == before,
        "owner-only farm identity did not survive regenerated inode numbers");
    auto copied = scratch / "owned-copy";
    fs::create_directory(copied);
    fs::copy(owned.path, copied / ".xchplot2", fs::copy_options::recursive);
    rejects([&] { FarmingMetadataDirectory wrong(copied); }, "copied private records took over a different farm");
    for (auto const& [source, replacement] : {std::pair{output, copy}, std::pair{secured, copied}}) {
        rejects([&] { FarmingMetadataDirectory online(replacement, false, true, source); },
            "an online source authorized a copied farming binding");
        fs::rename(source, fs::path(source.string() + "-offline"));
        FarmingMetadataDirectory review(replacement, false, true, source);
        check(review.relocation && review.relocation->source_identity == (source == output ? initial : before),
            "relocation review lost the original saved identity");
        auto const binding = review.relocation->binding;
        auto const original = farm_metadata_detail::read_location_record(binding, 256 * 1024);
        check(review.directory_identity() == farm_metadata_detail::native_directory_identity(replacement) &&
            farm_metadata_detail::read_location_record(binding, 256 * 1024) == original, "read-only review updated the binding");
        rejects([&] { FarmingMetadataDirectory ordinary(replacement); }, "ordinary lookup inherited a reviewer's access");
        auto lock = review.lock_relocation(); review.publish_relocation();
        FarmingMetadataDirectory accepted(replacement);
        check(accepted.directory_identity() == review.directory_identity() &&
            farm_metadata_detail::read_location_record(binding, 256 * 1024) != original, "reviewed binding was not published");
    }
#ifdef XCHPLOT2_GROUP_MOVE_FAULTS
    auto const share = scratch / "no-exclusive-rename";
    fs::create_directory(share);
    no_rename_root = share.string() + '/';
    auto const interrupted = share / "interrupted";
    fs::create_directory(interrupted);
    FarmingMetadataDirectory publishing(interrupted);
    interrupt_locator = true;
    rejects([&] { publishing.create(); }, "interrupted farm locator reported success");
    interrupt_locator = false;
    auto const marker = interrupted / ".xchplot2";
    check(fs::hard_link_count(marker) == 2, "missing interrupted locator names");
    FarmingMetadataDirectory recovering(interrupted);
    check(recovering.account_pin && !recovering.recorded && recovering.allocation(), "exclusive-rename refusal lost protected farm state");
    fs::path sibling;
    for (auto const& entry : fs::directory_iterator(interrupted))
        if (entry.path() != marker && fs::equivalent(entry.path(), marker)) sibling = entry.path();
    check(!sibling.empty(), "read-only lookup removed the temporary locator");
    auto const receipt = recovering.account_pin->path / farm_metadata_detail::locator_receipt_name;
    auto const preserved = recovering.account_pin->path / "preserved-receipt";
    fs::rename(receipt, preserved);
    rejects([&] { recovering.create(); }, "unrecorded locator aliases were accepted");
    check(fs::equivalent(sibling, marker), "unrecorded locator aliases changed");
    fs::rename(preserved, receipt);
    auto const extra = interrupted / "unrelated";
    fs::create_hard_link(marker, extra);
    rejects([&] { recovering.create(); }, "a third locator link was accepted");
    check(fs::hard_link_count(marker) == 3 && fs::remove(extra), "recovery discarded an unowned alias");
    fs::rename(sibling, extra);
    rejects([&] { recovering.create(); }, "recovery accepted a different second name");
    check(fs::equivalent(extra, marker), "recovery consumed a different second name");
    fs::rename(extra, sibling);
    auto const original = interrupted / "preserved";
    fs::rename(marker, original); fs::remove(sibling);
    fs::copy_file(original, marker); fs::create_hard_link(marker, sibling);
    rejects([&] { recovering.create(); }, "copied public contents forged a two-name receipt");
    check(fs::hard_link_count(marker) == 2, "a substituted locator was modified");
    fs::remove(sibling); fs::remove(marker); fs::rename(original, marker); fs::create_hard_link(marker, sibling);
    recovering.create();
    check(fs::hard_link_count(marker) == 1 && !fs::exists(sibling), "writer did not finish the authenticated publication");
    fs::create_hard_link(marker, sibling);
    rejects([&] { recovering.create(); }, "an already consumed receipt authorized another unlink");
    check(fs::hard_link_count(marker) == 2 && fs::remove(sibling), "a replayed locator alias changed");
    record(recovering.path / "grow-farm.plan");
    FarmingMetadataDirectory resumed(interrupted);
    check(resumed.recorded && resumed.path == recovering.path, "the recovered journal moved");

    auto const occupied = share / "occupied"; fs::create_directory(occupied);
    occupy_locator = true;
    rejects([&] { FarmingMetadataDirectory(occupied).create(); }, "a competing locator was overwritten");
    occupy_locator = false;
    check(farm_metadata_detail::read_location_record(occupied / ".xchplot2", 8) == "occupied", "competing locator changed");
    auto const unsupported = share / "unsupported"; fs::create_directory(unsupported);
    probe_error = EIO;
    try { FarmingMetadataDirectory(unsupported).create(); throw std::runtime_error("journal probe hid an I/O failure"); }
    catch (fs::filesystem_error const& error) { check(error.code().value() == EIO, "journal probe changed its I/O error"); }
    probe_error = 0;
    check(fs::is_empty(unsupported), "failed journal probe left temporary files");
    fail_probe_sync = true;
    try { FarmingMetadataDirectory(unsupported).create(); throw std::runtime_error("journal probe skipped its directory writeback"); }
    catch (fs::filesystem_error const& error) { check(error.code().value() == EIO, "journal probe hid a directory sync failure"); }
    fail_probe_sync = false;
    auto remaining = fs::directory_iterator(unsupported);
    check(remaining != fs::directory_iterator{}, "failed directory writeback recycled the probe");
    auto const probe = remaining->path();
    check(probe.filename().native().starts_with(".xchplot2-index-") && fs::is_empty(probe) && ++remaining == fs::directory_iterator{},
        "failed directory writeback recycled the probe or published farm state");
    fs::remove(probe);
    auto const farms = account / "xchplot2/farms";
    auto const accounts = std::distance(fs::directory_iterator(farms), fs::directory_iterator{});
    disable_links = true;
    rejects([&] { FarmingMetadataDirectory(unsupported).create(); }, "a locator with no exclusive publication was admitted");
    disable_links = false;
    check(fs::is_empty(unsupported) && std::distance(fs::directory_iterator(farms), fs::directory_iterator{}) == accounts,
        "failed locator publication leaked its destination or private records");
    failed_account_parent = farms; disable_links = true;
    try { FarmingMetadataDirectory(unsupported).create(); throw std::runtime_error("unavailable locator publication succeeded"); }
    catch (fs::filesystem_error const& error) { check(error.code().value() == EOPNOTSUPP, "failed account cleanup changed the publication error"); }
    failed_account_parent.clear(); disable_links = false;
    check(fs::is_empty(unsupported) && std::distance(fs::directory_iterator(farms), fs::directory_iterator{}) == accounts + 1,
        "failed writeback recycled the private account directory");
    disable_exclusive_rename = true;
    rejects([&] { FarmingMetadataDirectory(unsupported).create(); }, "an incapable account filesystem was admitted");
    disable_exclusive_rename = false;
    check(fs::is_empty(unsupported), "unsupported account storage left a published farm");
    no_rename_root.clear();
#endif
}
#endif

void shared_checkpoints(fs::path const& directory)
{
    fs::create_directory(directory);
    auto const target = directory / std::string(publication::component_limit(directory), 'p');
    auto const name = target.filename(), own = directory / farm_metadata_detail::group_index_name();
    auto const foreign = directory / (own.filename() == ".xchplot2-work-42" ? ".xchplot2-work-43" : ".xchplot2-work-42");
    auto const legacy = directory / farm_metadata_detail::group_work_directory;
    auto const staged = directory / ".xchplot2-index-1rJ2k3";
    fs::create_directory(staged);
    rejects([&] { require_unmanaged_group_output(staged / "plot"); }, "writer entered an unfinished name index");
    require_unmanaged_group_output(directory / ".xchplot2-index-1234567" / "plot");
    bool visited = false;
    publication::for_each_entry(directory, [](auto const&) { return true; }, [&](auto const&, auto const&) { visited = true; });
    check(!visited, "unfinished index was inspected as a checkpoint or output");
    check(!file_io::make_directory(foreign) && !file_io::make_directory(foreign / "other"), "cannot create shared fixture");
    rejects([&] { require_unmanaged_group_output(foreign / "other" / "group.partial"); }, "writer entered another owner's workspace");
    auto create = [&] {
        int fd = publication::open(target, file_io::create | file_io::exclusive | file_io::read_write, true);
        check(fd >= 0 && !file_io::close_file(fd), "unrelated workspace blocked a new private checkpoint");
    };
    create();
    check(file_io::native_path(publication::path(target)) == own / name / "group.partial", "new checkpoint used the wrong index");
#ifdef _WIN32
    std::wstring short_name(32768, L'\0');
    DWORD const length = ::GetShortPathNameW(pos2gpu::private_storage_path(own).c_str(), short_name.data(), DWORD(short_name.size()));
    check(length && length < short_name.size(), "cannot query native spelling of group filename index");
    short_name.resize(length);
    rejects([&] { require_unmanaged_group_output(fs::path(short_name) / "other"); }, "short name escaped the group filename index");
#endif
    publication::publish(target);
    check(!farm_metadata_detail::present(own / name) && farm_metadata_detail::present(target), "empty publication claim was retained");
    check(!file_io::unlink_file(target) && !file_io::make_directory(foreign / name), "cannot create competing claim");
    rejects([&] { (void)publication::path(target); }, "foreign target claim was ignored");
    check(!file_io::remove_directory(foreign / name) && !file_io::make_directory(legacy) &&
        !file_io::make_directory(legacy / name), "cannot create legacy workspace");
    create();
    check(file_io::native_path(publication::path(target)) == legacy / name / "group.partial", "older checkpoint moved to a new index");
    check(!file_io::make_directory(own / name), "cannot create conflicting workspace");
    rejects([&] { (void)publication::path(target); }, "simultaneous new and legacy claims were accepted");
    check(!file_io::remove_directory(own / name), "cannot restore legacy fixture");
    publication::publish(target);
    check(farm_metadata_detail::present(target) && !farm_metadata_detail::present(legacy / name / "group.partial"),
        "legacy checkpoint could not be published");
    check(!file_io::unlink_file(target), "cannot remove completed metadata fixture");
}
#ifdef __linux__
void casefolded_checkpoints(fs::path const& path)
{
    fs::create_directory(path);
    farm::inventory_detail::Handle directory(::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    int flags = 0;
    if (::ioctl(directory.fd, FS_IOC_GETFLAGS, &flags)) return;
    flags |= FS_CASEFOLD_FL;
    if (::ioctl(directory.fd, FS_IOC_SETFLAGS, &flags)) return;
    fs::create_directory(path / ".xchplot2-index-K12345");
    rejects([&] { require_unmanaged_group_output(path / ".xchplot2-index-K12345" / "plot"); },
        "case-folded spelling exposed an unfinished name index");
    record(path / "unrelated.partial");
    for (bool long_first : {false, true})
    {
        auto const stem = std::string(237, long_first ? 'a' : 'b');
        auto const short_name = path / (stem + "KK.gplot"), long_name = path / (stem + "KK.gplot");
        auto const& original = long_first ? long_name : short_name;
        auto const& alias = long_first ? short_name : long_name;
        int fd = publication::open(original, file_io::create | file_io::exclusive | file_io::read_write, true);
        check(fd >= 0 && !file_io::close_file(fd), "cannot create case-folded checkpoint");
        check(publication::pending(alias) && fs::equivalent(publication::path(alias), publication::path(original)),
            "case-folded spellings selected different checkpoints");
        publication::publish(alias);
        check(fs::equivalent(original, alias) && !publication::pending(original), "case-folded publication lost its original name");
    }
}
#endif
#ifdef _WIN32
void redirected_farm(fs::path const& root, fs::path const& alias)
{
    check(fs::equivalent(root, alias), "mapped and UNC fixtures must name the same directory");
    pos2gpu::PrivateFileSecurity local;
    pos2gpu::DestinationStorageOwner connected(root);
    check(connected.sid() && !::EqualSid(connected.sid(), local.sid()), "SMB farm fixture requires an alternate account");
    auto const name = L"farm-metadata-" + std::to_wstring(std::random_device{}());
    auto const target = root / name;
    check(fs::create_directory(target), "cannot create fresh SMB farm fixture");
    fs::path records, account;
    {
        FarmingMetadataDirectory farm(target);
        farm.create();
        check(farm.private_pin && farm.account_pin && fs::is_regular_file(target / L".xchplot2"),
            "the SMB destination did not receive its account-storage locator");
        account = farm.account_pin->path; records = farm.path;
        auto const record = records / L"grow-farm.plan";
        pos2gpu::PlotOutputTemp temp(record, pos2gpu::OutputAccess::private_record);
        check(farm_metadata_detail::publish_new_record(temp, record, "permission fixture\n"), "cannot publish fixture's private farm record");
        auto file = pos2gpu::create_private_file_handle(record, GENERIC_READ, OPEN_EXISTING);
        ::CloseHandle(file);
    }
    {
        FarmingMetadataDirectory reopened(alias / name);
        check(reopened.recorded && reopened.account_pin && reopened.path == records &&
            farm_metadata_detail::location_key(target / L".xchplot2") == reopened.account_key,
            "reopening the SMB farm by its other spelling lost its private records");
        reopened.check();
    }
    check(fs::remove(target / L".xchplot2") && fs::remove(target), "the SMB farm left more than its public locator");
    check(fs::remove(records / L"grow-farm.plan") && fs::remove(records) && fs::remove(account / L"destination") && fs::remove(account),
        "cannot clean the private SMB farm test records");
}
#endif
int main([[maybe_unused]] int argc, [[maybe_unused]] char** argv) try
{
#ifdef _WIN32
    auto const identity = R"(\\Server\Share\:123:456)";
    check(farm_metadata_detail::same_directory_identity(identity, R"(\\?\UNC\server\share\:123:456)") &&
        farm_metadata_detail::same_directory_identity(identity, R"(\\.\uNc\SERVER\SHARE\:123:456)") &&
        farm_metadata_detail::same_directory_identity(identity, R"(\??\unc\server\share\:123:456)") &&
        farm_metadata_detail::same_directory_identity(identity, R"(//server/share/:123:456)") &&
        !farm_metadata_detail::same_directory_identity(identity, R"(\\other\share\:123:456)") &&
        !farm_metadata_detail::same_directory_identity(identity, R"(\\server\share\:123:457)") &&
        !farm_metadata_detail::same_directory_identity(identity, R"(\\server\share\subdir\:123:456)"),
        "a network farm alias lost or weakened its native directory binding");
    if (argc == 4 && std::string_view(argv[1]) == "--smb-destination") {
        auto const root = file_io::native_path(argv[2]), alias = file_io::native_path(argv[3]);
        redirected_farm(root, alias);
        redirected_farm(alias, root);
        redirected_group_index(root, alias);
        std::cout << "mapped and UNC farming locator, private account records and read-only recovery passed\n";
        return 0;
    }
#endif
    Directory fixture;
#ifndef _WIN32
    {
        using namespace farm::inventory_detail;
        auto const parent = fixture.path / "restricted", destination = parent / "plots";
        fs::create_directories(destination);
        RootHandle root(fixture.path);
        auto refused = [&](auto open, fs::path const& path, std::errc code) {
            try { open(); }
            catch (fs::filesystem_error const& e) {
                check(e.path1() == path && e.code() == code, "wrong failure reason or farm path");
                return;
            }
            throw std::runtime_error("unsafe or missing farm path accepted");
        };
        refused([&] { SourceHandle missing(root, "restricted/plots/missing.plot"); },
            destination / "missing.plot", std::errc::no_such_file_or_directory);
        fs::create_directory_symlink(destination, parent / "link");
        refused([&] { RootHandle link(parent / "link" / "child"); }, parent / "link", std::errc::too_many_symbolic_link_levels);
        record(destination / "test.plot");
        fs::create_symlink(destination / "test.plot", destination / "alias.plot");
        refused([&] { SourceHandle link(root, "restricted/plots/alias.plot"); },
            destination / "alias.plot", std::errc::too_many_symbolic_link_levels);
#if defined(O_PATH) || defined(O_SEARCH)
        fs::permissions(parent, fs::perms::owner_exec);
        try {
            RootHandle plots(destination);
            SourceHandle plot(root, "restricted/plots/test.plot");
            check(file_io::is_regular(stat(plot.handle).st_mode), "cannot traverse a search-only ancestor");
            if (::access(parent.c_str(), R_OK) != 0)
                refused([&] { RootHandle unreadable(parent); }, parent, std::errc::permission_denied);
        }
        catch (...) { fs::permissions(parent, fs::perms::owner_all); throw; }
        fs::permissions(parent, fs::perms::owner_all);
#endif
        fs::remove_all(parent);
    }
#endif
#ifdef _WIN32
    for (fs::path const root : {LR"(\\server\share\)", LR"(\\?\UNC\server\share\)", LR"(\\.\unc\server\share\)",
            LR"(C:\)", LR"(\\?\C:\)", LR"(\\.\C:\)", LR"(\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\)"}) {
        auto const member = root / L"farm", nested = member / L"next.gplot";
        check(pos2gpu::storage_parent_path(root) == root && pos2gpu::storage_parent_path(member) == root &&
            pos2gpu::storage_parent_path(nested) == member, "storage ancestor traversal passed the Windows filesystem root");
        auto const [base, relative] = pos2gpu::storage_path_parts(nested);
        check(base == root && relative == fs::path(L"farm") / L"next.gplot", "Windows namespace tokens entered the output walk");
    }
    check(farm_metadata_detail::reserved_share_name(LR"(\\server\.XCHPLOT2\)", true) &&
        farm_metadata_detail::reserved_share_name(LR"(\\?\UNC\server\.xchplot2-work\)", false) &&
        !farm_metadata_detail::reserved_share_name(LR"(\\?\UNC\server.with.dots\plot~share\)", true),
        "UNC share naming lost the reserved namespace boundary");
    for (fs::path const share : {LR"(\\server\share)", LR"(//server/share)", LR"(\/server/share)", LR"(\\?\UNC\server\share)"})
        check(pos2gpu::storage_parent_path(share) == share, "UNC share without a trailing separator lost its root");
    for (fs::path const mixed : {LR"(//server/share/first/ordinary.gplot)", LR"(\/server/share\first/ordinary.gplot)"}) {
        auto const [root, relative] = pos2gpu::storage_path_parts(mixed);
        check(relative == fs::path(L"first") / L"ordinary.gplot" &&
            pos2gpu::storage_parent_path(pos2gpu::storage_parent_path(mixed)) == root &&
            pos2gpu::storage_parent_path(root) == root, "mixed UNC separators exposed the server above its share");
    }
#endif
#ifdef GROUP_METADATA_TEST_PUBLIC_STORAGE
    public_state(fixture.path);
#endif
    auto const fresh = fixture.path / "fresh", legacy = fixture.path / "legacy", missing = fixture.path / "missing";
    fs::create_directory(fresh); fs::create_directory(legacy); fs::create_directory(missing);
#ifdef _WIN32
    group_index_ownership(fixture.path);
#endif
    shared_checkpoints(fixture.path / "shared-checkpoints");
#ifdef XCHPLOT2_GROUP_MOVE_FAULTS
    recoverable_publication(fixture.path / "recoverable-publication");
#endif
#ifdef __linux__
    casefolded_checkpoints(fixture.path / "casefold");
#endif
    std::string const job(64, 'a');
    check(farming_metadata_namespace(fresh / ".xchplot2") &&
        farming_metadata_namespace(fresh / ".xchplot2" / "replot-absent" / "nested") &&
        farming_metadata_namespace(fresh / ".xchplot2-work" / "plot.gplot" / "group.partial") &&
        !farming_metadata_namespace(fresh / ".xchplot2-other"), "reserved destination namespace classification differs");
    check(!fs::exists(fresh / ".xchplot2") && !fs::exists(fresh / ".xchplot2-work"),
        "namespace classification created an absent directory");
    for (auto const& name : {std::string(".xchplot2"), std::string(".xchplot2-work"), ".xchplot2-replot-" + job, ".xchplot2-retire-" + job})
    {
        rejects([&] { require_unmanaged_group_output(fresh / name); }, "standalone writer claimed a reserved directory name");
        check(!fs::exists(fresh / name), "rejected standalone filename created bookkeeping");
    }
    require_unmanaged_group_output(fresh / ".xchplot2-other");
#ifdef _WIN32
    auto check_ancestors = [&](fs::path const& directory) {
        auto const previous = standalone_farm_output_check.exchange(+[](FarmingMetadataDirectory const&, fs::path const&, pos2gpu::BatchEntry const*) {});
        auto const output = directory / "future" / "child" / "ordinary.gplot";
        require_unmanaged_group_output(output);
        record(fresh / "grow-replot.review");
        rejects([&] { require_unmanaged_group_output(output); }, "a migration record above a missing output was ignored");
        fs::remove(fresh / "grow-replot.review");
        standalone_farm_output_check.store(previous);
    };
    if (::GetDriveTypeW(fresh.root_path().c_str()) == DRIVE_FIXED)
    {
        farm::inventory_detail::RootHandle named(fresh);
        std::wstring volume_path(32768, L'\0');
        auto const size = ::GetFinalPathNameByHandleW(file_io::handle(named.handle.fd), volume_path.data(), DWORD(volume_path.size()), VOLUME_NAME_GUID);
        check(size && size < volume_path.size(), "cannot identify the fixture by its native volume path");
        volume_path.resize(size);
        auto const canonical = file_io::resolved_path(fs::path(volume_path));
        farm::inventory_detail::RootHandle pinned(canonical);
        check(pos2gpu::windows_volume_root_length(canonical.native()) &&
            file_io::same_file(farm::inventory_detail::stat(named.handle), farm::inventory_detail::stat(pinned.handle)),
            "native volume path did not pin the same farming directory");
        check_ancestors(canonical);
    }
    auto const drive = fresh.root_name().native();
    if (drive.size() == 2 && drive[1] == L':') {
        auto const root = fs::path(LR"(\\localhost)") / (drive.substr(0, 1) + L"$");
        auto const shared = root / fresh.relative_path();
        std::error_code error;
        if (fs::is_directory(shared, error)) {
            check(fs::equivalent(publication::destination_path(root), root),
                "resolving a bare share duplicated its last component");
            check_ancestors(shared);
        }
    }
    check(farming_metadata_namespace(fresh / ".XCHPLOT2" / "nested"), "reserved namespace ignored Windows case equivalence");
    rejects([&] { require_unmanaged_group_output(fresh / ".XChPlot2. "); }, "standalone filename ignored Windows name equivalence");
    rejects([&] { require_unmanaged_group_output(fresh / ".XChPlot2-WORK. " / "plot"); },
        "standalone output ignored the Win32 spelling of the private group directory");
#else
    auto const uppercase = fresh / ".XCHPLOT2-WORK";
    fs::create_directory(uppercase);
    check(farming_metadata_namespace(uppercase) == fs::exists(fresh / ".xchplot2-work"),
        "private group directory selection disagrees with native case sensitivity");
#endif
    {
        FarmingMetadataDirectory metadata(fresh);
        check(!metadata.legacy && !metadata.recorded && metadata.path == fresh / ".xchplot2",
            "fresh metadata did not select the private namespace");
        metadata.check();
        FarmingReplotDirectory migration(fresh, job, false);
        check(!migration.pin && !fs::exists(fresh / ".xchplot2"), "read-only metadata discovery created a directory");
    }
    {
        FarmingMetadataDirectory metadata(fresh); metadata.create();
        check(fs::is_directory(metadata.path) && !metadata.recorded, "private metadata directory was not created");
        FarmingReplotDirectory migration(fresh, job, true);
        check(migration.path == fresh / ".xchplot2" / ("replot-" + job) && migration.pin,
            "migration bookkeeping escaped its private destination namespace");
        (void)metadata.allocation(); (void)migration.allocation();
        metadata.check(); migration.check();
        rejects([&] { require_farming_export_path(metadata.path / "review.plan"); },
            "portable review claimed the private recovery namespace");
        rejects([&] { require_farming_export_path(migration.path / "successor.plan"); },
            "portable successor claimed the private job namespace");
        for (auto const* name : {"grow-replot.plan", "grow-replot.review", "grow-farm.plan.next", "grow-farm.update.controls"})
        {
            rejects([&] { require_farming_export_path(fresh / name); }, "portable export claimed an absent recovery record");
            rejects([&] { require_unmanaged_group_output(fresh / name); }, "standalone output claimed an absent recovery record");
            check(!fs::exists(fresh / name), "refused output created a recovery record");
        }
        require_farming_export_path(fixture.path / "review.plan");
        require_farming_export_path(fixture.path / "grow-group-cold-storage.plan");
        rejects([&] { require_farming_export_path(fresh / "grow-group-00000000000000000000.gplot"); },
            "portable export claimed a historical group output");
        check(!fs::exists(metadata.path / "review.plan") && !fs::exists(migration.path / "successor.plan"),
            "reserved review path validation wrote a file");
    }
    auto const orphan = fixture.path / "orphan"; fs::create_directory(orphan);
    {
        FarmingMetadataDirectory metadata(orphan); metadata.create();
        record(metadata.path / "unrelated");
        rejects([&] { metadata.require_fresh(); }, "fresh job adopted populated bookkeeping without its saved record");
        check(fs::exists(metadata.path / "unrelated") && !fs::exists(metadata.path / "grow-farm.plan"),
            "fresh namespace rejection changed orphan bookkeeping");
    }
    record(legacy / "grow-farm.plan.next");
    {
        auto const child = legacy / "reader subdirectory";
        fs::create_directory(child);
        rejects([&] { require_unmanaged_group_directory(child, true); },
            "standalone rollover ignored the parent directory's pending farm plan");
        fs::remove(child);
        // An unrelated private directory cannot relocate an established job.
        FarmingMetadataDirectory empty(missing); empty.create();
        record(missing / ".xchplot2" / "unrelated");
        std::vector<fs::path> roots{missing, legacy};
        check(farming_metadata_legacy(roots), "pending legacy record did not bind missing replicas");
        FarmingMetadataDirectory copy(missing, farming_metadata_legacy(roots));
        check(copy.legacy && copy.path == missing, "missing legacy replica moved to a different metadata layout");
        copy.create(); copy.check();
        check(!fs::exists(missing / ".xchplot2" / "grow-farm.plan"), "legacy recovery created a replacement private record");
    }
    {
        FarmingMetadataDirectory saved(legacy);
        check(saved.legacy && saved.recorded && saved.path == legacy && !saved.allocation(), "legacy record changed its path or allocation");
        saved.create(); saved.check();
        check(!fs::exists(legacy / ".xchplot2"), "legacy metadata discovery or execution created a new directory");
        FarmingReplotDirectory migration(legacy, job, true);
        check(migration.path == legacy / (".xchplot2-replot-" + job), "legacy migration bookkeeping changed location");
    }
    record(fresh / ".xchplot2" / "grow-replot.plan");
    rejects([&] { std::vector<fs::path> roots{legacy, fresh}; (void)farming_metadata_legacy(roots); },
        "conflicting replica layouts were accepted");
    record(fresh / "grow-farm.plan");
    rejects([&] { FarmingMetadataDirectory metadata(fresh); }, "simultaneous legacy/private fixed records were accepted");
    fs::remove(fresh / "grow-farm.plan");
    auto const unavailable = fixture.path / "offline";
    {
        FarmingMetadataDirectory metadata(unavailable, true);
        FarmingReplotDirectory migration(unavailable, job, false, true);
        check(!metadata.root_pin && !migration.pin && !fs::exists(unavailable), "read-only missing destination was recreated");
    }
    auto const invalid = fixture.path / "invalid"; fs::create_directory(invalid);
    record(invalid / ".xchplot2");
    rejects([&] { FarmingMetadataDirectory metadata(invalid); }, "regular file was accepted as a metadata directory");
    fs::remove(invalid / ".xchplot2");
#ifndef _WIN32
    auto const shared = fixture.path / "shared", alias = fixture.path / "shared-link";
    fs::create_directory(shared);
    fs::create_directory_symlink(shared, alias);
    auto const target = alias / "short.gplot", private_root = shared / ".xchplot2-work";
    fs::create_directory(private_root);
    fs::permissions(private_root, fs::perms::none);
    if (!farm_metadata_detail::casefold_directory(shared)) {
        record(shared / "short.gplot.partial");
        publication::publish(target);
        publication::sync_private_parent(target);
        check(fs::is_regular_file(shared / "short.gplot") && !publication::pending(target),
            "publication through a directory link required an unrelated private workspace");
        publication::hide(target);
        fs::create_symlink(shared / "unrelated", target);
        rejects([&] { publication::publish(target); }, "publication replaced a final symlink");
        check(fs::is_symlink(target) && fs::is_regular_file(shared / "short.gplot.partial"), "conflicting output changed");
        fs::remove(target);
        publication::publish(target);
        publication::hide(target, nullptr, publication::literal_partial);
        fs::path const held = publication::partial(target);
        auto const own = shared / farm_metadata_detail::group_index_name();
        check(fs::equivalent(held, own / target.filename() / publication::literal_partial),
            "the native filename claim for a short plot was blocked by an unrelated older workspace");
        if (::geteuid() != 0)
        {
            fs::permissions(own, fs::perms::none);
            rejects([&] { (void)publication::path(target); }, "an unreadable current filename claim was ignored");
            fs::permissions(own, fs::perms::owner_all | fs::perms::group_read | fs::perms::group_exec |
                fs::perms::others_read | fs::perms::others_exec);
            auto const long_name = alias / std::string(publication::component_limit(shared), 'L');
            rejects([&] { (void)publication::path(long_name); }, "an unreadable possible legacy checkpoint was ignored");
        }
        publication::publish(target);
    }
    fs::permissions(private_root, fs::perms::owner_all);
    fs::create_directory_symlink(fresh / ".xchplot2", fixture.path / "metadata-alias");
    check(farming_metadata_namespace(fixture.path / "metadata-alias" / "nested"), "canonical alias escaped reserved namespace");
    fs::remove(fixture.path / "metadata-alias");
    fs::create_directory_symlink(fresh / ".xchplot2", invalid / ".xchplot2");
    rejects([&] { FarmingMetadataDirectory metadata(invalid); }, "metadata directory followed a symbolic link");
    fs::remove(invalid / ".xchplot2");
    fs::create_directory(invalid / ".xchplot2");
    fs::permissions(invalid / ".xchplot2", fs::perms::owner_all | fs::perms::group_read);
    rejects([&] { FarmingMetadataDirectory metadata(invalid); }, "non-private metadata directory permissions were accepted");
    fs::permissions(invalid / ".xchplot2", fs::perms::owner_all);
    {
        FarmingMetadataDirectory metadata(invalid);
        fs::rename(metadata.path, invalid / "retained"); fs::create_directory(metadata.path);
        fs::permissions(metadata.path, fs::perms::owner_all);
        rejects([&] { metadata.check(); }, "metadata directory native substitution bypassed its pin");
    }
    fs::remove(invalid / ".xchplot2");
    fs::rename(invalid / "retained", invalid / ".xchplot2");
    {
        FarmingReplotDirectory metadata(invalid, job, true);
        fs::rename(metadata.path, invalid / ".xchplot2" / "retained"); fs::create_directory(metadata.path);
        fs::permissions(metadata.path, fs::perms::owner_all);
        rejects([&] { metadata.check(); }, "migration directory native substitution bypassed its pin");
    }
#endif
    auto long_path = fixture.path;
#ifdef _WIN32
    auto const dos = fs::absolute(long_path).make_preferred().native();
    if (!dos.starts_with(L"\\\\?\\")) long_path = fs::path(L"\\\\?\\" + dos);
#endif
    for (unsigned depth = 0; depth < 8; ++depth) {
        long_path /= std::string(80, 'p');
        check(!file_io::make_directory(long_path), "cannot create long metadata fixture directory");
        fixture.nested.push_back(long_path);
    }
    {
        FarmingReplotDirectory metadata(long_path, job, false);
        check(farming_metadata_memory_bound(long_path, job) > farming_metadata_memory_bound(fixture.path, job) &&
            !farm_metadata_detail::present(long_path / ".xchplot2"), "long-path metadata memory or read-only behavior changed");
    }
    std::cout << "private farm metadata, legacy layouts and native directory pins passed\n";
    return 0;
}
catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
