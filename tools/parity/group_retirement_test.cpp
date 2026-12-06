#include "host/GroupFarmRetirement.hpp"
#include <future>
#include <iostream>
#ifndef _WIN32
#include <sys/wait.h>
#endif

using namespace group_grow;
using namespace group_grow::farm;
namespace fs = std::filesystem;
#ifdef GROW_TEST_WRAP_FSYNC
static std::optional<file_io::Stat> failed_directory;
static std::optional<file_io::Stat> missing_directory_handle;
static int directory_handle_error = EOPNOTSUPP;
static bool deny_receipt_link = false;
static bool no_exclusive_rename = false, interrupt_reserved_claim = false;
static fs::path surviving_link;
extern "C" int __real_renameat2(int, char const*, int, char const*, unsigned);
extern "C" int __wrap_renameat2(int from, char const* old_name, int to, char const* new_name, unsigned flags)
{
    if (no_exclusive_rename && flags == RENAME_NOREPLACE) { errno = EOPNOTSUPP; return -1; }
    return __real_renameat2(from, old_name, to, new_name, flags);
}
extern "C" int __real_linkat(int, char const*, int, char const*, int);
extern "C" int __wrap_linkat(int from, char const* old_name, int to, char const* new_name, int flags)
{
    if (deny_receipt_link && std::string_view(new_name).starts_with("apply-source-"))
    { errno = EOPNOTSUPP; return -1; }
    return __real_linkat(from, old_name, to, new_name, flags);
}
extern "C" int __real_name_to_handle_at(int, char const*, struct file_handle*, int*, int);
extern "C" int __wrap_name_to_handle_at(int fd, char const* path, struct file_handle* handle, int* mount, int flags)
{
    file_io::Stat actual{};
    if (missing_directory_handle && !file_io::inspect_fd(fd, &actual) && file_io::same_file(*missing_directory_handle, actual))
    { errno = directory_handle_error; return -1; }
    return __real_name_to_handle_at(fd, path, handle, mount, flags);
}
extern "C" int __real_renameat(int from, char const* old_name, int to, char const* new_name);
extern "C" int __wrap_renameat(int from, char const* old_name, int to, char const* new_name)
{
    if (interrupt_reserved_claim && std::string_view(old_name) == "source.plot") { errno = EIO; return -1; }
    if (!surviving_link.empty() && std::string_view(old_name).starts_with("apply-source-") &&
        ::linkat(to, new_name, AT_FDCWD, surviving_link.c_str(), 0)) return -1;
    return __real_renameat(from, old_name, to, new_name);
}
extern "C" int __real_fsync(int fd);
extern "C" int __wrap_fsync(int fd)
{
    file_io::Stat actual{};
    if (failed_directory && !file_io::inspect_fd(fd, &actual) && file_io::same_file(*failed_directory, actual))
    { errno = EIO; return -1; }
    return __real_fsync(fd);
}
#endif
namespace
{
std::string const job(64, 'd');
template<class F> void rejects(F operation, char const* message)
{ bool failed = false; try { operation(); } catch (std::exception const&) { failed = true; } require(failed, message); }
void write(fs::path const& path, std::string const& bytes)
{ std::ofstream out(path, std::ios::binary); out << bytes; require(bool(out), "cannot write retirement fixture"); }
std::string read(fs::path const& path)
{ std::ifstream in(path, std::ios::binary); return {std::istreambuf_iterator<char>(in), {}}; }
fs::path source(FarmInventory const& inventory)
{ return file_io::native_path(inventory.roots[0].path) / file_io::native_path(inventory.plots[0].relative_path); }
fs::path claim(FarmInventory const& inventory)
{ return file_io::native_path(inventory.roots[0].path) / replot_claim_path(job, 0); }
std::map<std::string, std::string> saved_bindings;
std::string const& binding(FarmInventory const& inventory)
{
    auto const& root = inventory.roots[0];
    if (!saved_bindings.contains(root.path)) saved_bindings.emplace(root.path, bind_replot_retirement(root, inventory.plots[0], job, 0, {}));
    return saved_bindings.at(root.path);
}
InventoryFileIdentity take(FarmInventory const& inventory, bool recovering = false)
{ return claim_replot_source(inventory.roots[0], inventory.plots[0], job, 0, binding(inventory), {}, recovering); }
void confirm(FarmInventory const& inventory)
{ confirm_replot_retirement(inventory.roots[0], inventory.plots[0], job, 0, binding(inventory)); }
void remove(FarmInventory const& inventory, std::function<void()> const& gate = [] {})
{
    unlink_replot_claim(inventory.roots[0], inventory.plots[0], job, 0, binding(inventory), {}, gate);
    confirm(inventory);
}
bool missing(FarmInventory const& inventory)
{ return replot_claim_missing(inventory.roots[0], inventory.plots[0], job, 0); }
FarmInventory fixture(fs::path const& root, std::string const& name)
{
    auto const path = root / name; fs::create_directories(path / "nested");
    write(path / "nested" / "source.plot", "reviewed source bytes");
    std::array<fs::path, 1> roots{path}; auto result = scan_farm_inventory(roots);
    require(result.plots.size() == 1, "unexpected retirement inventory"); return result;
}
void protect(fs::path const& path)
{
#ifdef _WIN32
    pos2gpu::create_private_directory(path);
#else
    require(!::mkdir(path.c_str(), 0700), "cannot protect retirement fixture");
#endif
}
void protocol(fs::path const& root)
{
#ifdef GROW_TEST_WRAP_FSYNC
    auto reserved = fixture(root, "private-slot");
    no_exclusive_rename = true;
    (void)binding(reserved);
    interrupt_reserved_claim = true;
    rejects([&] { (void)take(reserved); }, "an interrupted claim reported completion");
    interrupt_reserved_claim = false;
    auto private_name = claim(reserved);
    require(read(source(reserved)) == "reviewed source bytes" && fs::hard_link_count(private_name) == 2,
        "reserving the claim changed the original");
    auto parked_slot = private_name; parked_slot += ".parked";
    fs::rename(private_name, parked_slot); write(private_name, "foreign private file");
    rejects([&] { (void)take(reserved, true); }, "a foreign claim occupied the reserved slot");
    require(read(private_name) == "foreign private file" && read(source(reserved)) == "reviewed source bytes",
        "refusing an occupied slot lost a file");
    fs::remove(private_name); fs::rename(parked_slot, private_name);
    (void)take(reserved, true); remove(reserved);
    require(missing(reserved), "the interrupted private claim never completed");
    no_exclusive_rename = false;
#endif
    auto normal = fixture(root, "normal");
    check_replot_retirement_support(normal.roots[0], source(normal).parent_path());
#ifdef GROW_TEST_WRAP_FSYNC
    require(!file_io::inspect_link(source(normal).parent_path(), &missing_directory_handle.emplace()), "cannot select unsupported parent fixture");
    check_replot_retirement_support(normal.roots[0], source(normal).parent_path());
    directory_handle_error = EIO;
    if (file_io::has_durable_identity(normal.roots[0].durable))
        rejects([&] { check_replot_retirement_support(normal.roots[0], source(normal).parent_path()); },
            "real source directory I/O failure was accepted as an optional capability");
    directory_handle_error = EOPNOTSUPP;
    missing_directory_handle.reset();
    require(!fs::exists(claim(normal).parent_path()), "retirement preflight created a private workspace");
    (void)binding(normal);
    require(!file_io::inspect_link(source(normal).parent_path(), &failed_directory.emplace()), "cannot bind source parent fault");
    rejects([&] { (void)take(normal); }, "failed rename barrier confirmed the claim");
    rejects([&] { (void)take(normal, true); }, "claimed revision skipped the failed rename barrier on retry");
    failed_directory.reset();
#endif
    require(same_inventory_contents(take(normal), normal.plots[0].identity) && !fs::exists(source(normal)) &&
        read(claim(normal)) == "reviewed source bytes", "claim lost the reviewed native object");
    {
        auto const& root = normal.roots[0]; auto const& plot = normal.plots[0];
        std::array<fs::path, 1> roots{file_io::native_path(root.path)};
        require(scan_farm_inventory(roots).plots.empty(), "inventory exposed an interrupted retirement claim");
        roots.front() = claim(normal).parent_path();
        rejects([&] { (void)scan_farm_inventory(roots); }, "inventory accepted an explicit private claim root");
        auto foreign = plot; foreign.relative_path = replot_claim_path(job, 0);
        foreign.identity = observe_inventory_file(root, foreign.relative_path).identity;
        rejects([&] { (void)bind_replot_retirement(root, foreign, std::string(64, 'e'), 0, {}); },
            "an older inventory bound another migration's private claim");
        require(!fs::exists(file_io::native_path(root.path) / replot_claim_directory(std::string(64, 'e'))),
            "a refused foreign source created retirement state");
        auto moved = claim(normal).parent_path() / "other-claim";
        fs::rename(claim(normal), moved);
        rejects([&] { check_replot_retirement_directories(root, plot, job, 0, {ReplotRetirement::claimed, false, binding(normal)}); },
            "absent names attested an unlink while the native source survived elsewhere");
        fs::rename(moved, claim(normal));
    }
    // Replaying the rename needs its original parent as well as the claim directory.
    auto const parent = source(normal).parent_path(), parked = parent.parent_path() / "parked";
    fs::rename(parent, parked);
    rejects([&] { (void)take(normal); }, "recovered a rename while its source parent was unavailable");
    require(read(claim(normal)) == "reviewed source bytes", "unavailable source parent changed the claim");
    fs::create_directory(parent);
    rejects([&] { (void)take(normal); }, "a new directory at the original parent path confirmed an earlier rename");
    rejects([&] { remove(normal); }, "a substituted source parent authorized unlink");
    require(read(claim(normal)) == "reviewed source bytes", "a substituted source parent lost the claim");
    fs::remove(parent); fs::rename(parked, parent);
    require(same_inventory_contents(take(normal), normal.plots[0].identity), "claim could not recover after reopen");
    rejects([&] { remove(normal, [] { throw std::runtime_error("not ready"); }); }, "unready target authorized retirement");
    require(read(claim(normal)) == "reviewed source bytes", "unready target lost the source claim");
    bool checked = false; remove(normal, [&] { checked = true; });
    require(checked && missing(normal),
        "retirement missed its live gate or durable deletion");

    auto reused = fixture(root, "reused-public-name"); (void)take(reused);
    write(source(reused), "unrelated new source");
    rejects([&] { remove(reused); }, "a new public file was credited as an absent source");
    require(!missing(reused) && !fs::exists(claim(reused)) &&
        read(source(reused)) == "unrelated new source", "retirement credited a reused public name or changed its contents");

    auto removed = fixture(root, "unconfirmed-unlink"); (void)take(removed);
    unlink_replot_claim(removed.roots[0], removed.plots[0], job, 0, binding(removed), {}, [] {});
    auto const directory = claim(removed).parent_path(), saved = directory.parent_path() / "original-claims";
#ifdef GROW_TEST_WRAP_FSYNC
    require(!file_io::inspect_link(directory, &failed_directory.emplace()), "cannot bind private directory fault");
    rejects([&] { confirm(removed); }, "failed unlink barrier confirmed retirement");
#endif
    fs::rename(directory, saved);
    rejects([&] { confirm(removed); }, "missing private directory confirmed a pending unlink");
    protect(directory);
    rejects([&] { confirm(removed); }, "new empty private directory confirmed an old unlink");
    fs::remove(directory); fs::rename(saved, directory);
#ifdef GROW_TEST_WRAP_FSYNC
    rejects([&] { confirm(removed); }, "restoring the original private directory skipped its pending sync");
    failed_directory.reset();
#endif
    confirm(removed);
    rejects([&] { (void)bind_replot_retirement(removed.roots[0], removed.plots[0], job, 0, {}); },
        "a journal without directory evidence adopted absent names after unlink");
    auto rebound = fixture(root, "claim-directory-replaced"); (void)take(rebound);
    auto const original_directory = claim(rebound).parent_path(), elsewhere = original_directory.parent_path() / "parked-claims";
    rejects([&] { (void)bind_replot_retirement(rebound.roots[0], rebound.plots[0], job, 0, {}); },
        "an existing claim acquired retroactive directory evidence");
    fs::rename(original_directory, elsewhere); protect(original_directory);
    fs::rename(elsewhere / claim(rebound).filename(), claim(rebound));
    rejects([&] { (void)take(rebound, true); }, "the reviewed claim in a substituted directory confirmed the original rename");
    rejects([&] { remove(rebound); }, "the reviewed claim in a substituted directory was deleted");
    require(read(claim(rebound)) == "reviewed source bytes", "changed private directory lost the reviewed claim");
    fs::rename(claim(rebound), elsewhere / claim(rebound).filename()); fs::remove(original_directory);
    fs::rename(elsewhere, original_directory); (void)take(rebound, true); remove(rebound);

    auto shared = fixture(root, "shared-claim-directory"); auto const farm = source(shared).parent_path().parent_path();
    fs::create_directory(farm / "other"); write(farm / "other" / "second.plot", "second reviewed source");
    std::array<fs::path, 1> roots{farm}; shared = scan_farm_inventory(roots);
    auto const& origin = shared.roots[0]; auto const& first = shared.plots.at(0); auto const& second = shared.plots.at(1);
    auto const left = bind_replot_retirement(origin, first, job, 0, {});
    auto const right = bind_replot_retirement(origin, second, job, 1, {});
    require(left != right, "distinct pending source parents shared their retirement binding");
    rejects([&] { (void)claim_replot_source(origin, first, job, 0, right, {}); }, "one source used another pending source's directory binding");
    (void)claim_replot_source(origin, second, job, 1, right, {}); (void)claim_replot_source(origin, first, job, 0, left, {});
    unlink_replot_claim(origin, second, job, 1, right, {}, [] {}); confirm_replot_retirement(origin, second, job, 1, right);
    unlink_replot_claim(origin, first, job, 0, left, {}, [] {}); confirm_replot_retirement(origin, first, job, 0, left);

    auto remounted = fixture(root, "prospective-device-change");
    if (file_io::has_durable_identity(remounted.roots[0].durable) && file_io::has_durable_identity(remounted.plots[0].identity.durable))
    {
        remounted.roots[0].device ^= UINT64_C(0x80000000);
        remounted.plots[0].identity.stamp.device = remounted.roots[0].device;
        auto strict = remounted; strict.roots[0].durable = {}; strict.plots[0].identity.durable = {};
        rejects([&] { (void)take(strict); }, "legacy native source retroactively recovered a changed device for claim");
        require(fs::exists(source(remounted)) && !fs::exists(claim(remounted)), "legacy device refusal moved its source");
        auto const claimed = take(remounted);
        require(matches_inventory_identity(remounted.plots[0].identity, claimed, true) && !fs::exists(source(remounted)) &&
            read(claim(remounted)) == "reviewed source bytes", "prospective root/source bindings did not preserve the exact claim across simulated device change");
        require(matches_inventory_identity(remounted.plots[0].identity, take(remounted), true), "prospective claim could not recover its held native generation");
        rejects([&] { remove(remounted, [] { throw std::runtime_error("not ready"); }); }, "remount authority bypassed the live retirement gate");
        require(fs::exists(claim(remounted)), "remount authority removed an unready source claim");
        bool observed = false; remove(remounted, [&] { observed = true; });
        require(observed && missing(remounted), "prospective device recovery missed the native unlink and live gate");
    }

    auto collision = fixture(root, "collision"); protect(claim(collision).parent_path()); write(claim(collision), "unrelated claim");
    rejects([&] { (void)take(collision); }, "claim collision replaced a file");
    require(read(source(collision)) == "reviewed source bytes" && read(claim(collision)) == "unrelated claim", "collision changed either object");

    auto changed = fixture(root, "changed"); fs::rename(source(changed), source(changed).parent_path() / "saved");
    write(source(changed), "reviewed source bytes");
    rejects([&] { (void)take(changed); }, "same-byte substitute was claimed");
    require(!fs::exists(claim(changed)) && fs::exists(source(changed).parent_path() / "saved"), "substitution damaged the reviewed object");

    auto alias = fixture(root, "alias"); fs::create_hard_link(source(alias), source(alias).parent_path() / "alias");
    rejects([&] { (void)take(alias); }, "new hard link supplied independent retirement credit");
    require(fs::exists(source(alias)), "hard-link refusal removed the source");
#ifdef GROW_TEST_WRAP_FSYNC
    auto linked = fixture(root, "linked-at-unlink"); (void)take(linked);
    auto const retained = source(linked).parent_path() / "retained"; surviving_link = retained;
    rejects([&] { remove(linked); }, "a link created at the final rename received retirement credit");
    surviving_link.clear();
    rejects([&] { confirm(linked); }, "a rejected unlink left a confirmable removal marker");
    rejects([&] { (void)check_replot_retirement_directories(linked.roots[0], linked.plots[0], job, 0,
        {ReplotRetirement::claimed, false, binding(linked)}); }, "retry adopted a rejected unlink");
    require(read(retained) == "reviewed source bytes", "retirement damaged the surviving link");
    fs::rename(retained, claim(linked)); (void)take(linked, true); remove(linked);
    require(missing(linked), "restored surviving source could not complete its own retirement");
#endif

    auto unprotected = fixture(root, "unprotected");
    auto const claim_directory = claim(unprotected).parent_path();
    require(fs::create_directory(claim_directory), "cannot create the unprotected claim fixture");
#ifndef _WIN32
    auto const group_access = fs::perms::group_read | fs::perms::group_exec;
    fs::permissions(claim_directory, fs::perms::owner_all | group_access);
    require((fs::status(claim_directory).permissions() & group_access) == group_access,
        "cannot establish group access to the claim fixture");
#endif
    rejects([&] { (void)take(unprotected); }, "unprotected claim directory was accepted");
    require(fs::exists(source(unprotected)), "unprotected directory refusal removed the source");

    auto recovery = fixture(root, "rollback"); (void)take(recovery); fs::rename(claim(recovery), source(recovery));
    require(same_inventory_contents(take(recovery, true), recovery.plots[0].identity), "claimed revision could not reconcile an exact rolled-back rename");
    remove(recovery); require(missing(recovery), "reconciled retirement left its source behind");

    auto root_change = fixture(root, "root-change"); auto const old = file_io::native_path(root_change.roots[0].path);
    fs::rename(old, root / "saved-root"); fs::create_directories(old / "nested"); write(source(root_change), "unrelated root");
    rejects([&] { (void)take(root_change); }, "replaced root authorized retirement");
    require(read(source(root_change)) == "unrelated root" && read(root / "saved-root" / "nested" / "source.plot") == "reviewed source bytes",
        "replaced root damaged either object");

#ifdef _WIN32
    auto absent = fixture(root, "absence");
    fs::rename(source(absent), source(absent).parent_path() / "saved");
    require(missing(absent), "missing claim directory was not recognized");
    protect(claim(absent).parent_path());
    require(missing(absent), "missing claim in an existing directory was not recognized");
    write(claim(absent), "unreviewed claim");
    HANDLE sparse = ::CreateFileW(claim(absent).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    require(sparse != INVALID_HANDLE_VALUE, "cannot open sparse claim fixture");
    DWORD returned = 0;
    BOOL const marked = ::DeviceIoControl(sparse, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &returned, nullptr);
    ::CloseHandle(sparse);
    require(marked, "cannot mark sparse claim fixture");
    rejects([&] { (void)missing(absent); }, "unsupported existing claim was reported missing");
    require(read(claim(absent)) == "unreviewed claim" && read(source(absent).parent_path() / "saved") == "reviewed source bytes",
        "claim inspection changed an unreviewed or retained source");

    auto locked = fixture(root, "reader-lock");
    {
        auto reader = inventory_detail::windows_open(source(locked), false);
        rejects([&] { (void)take(locked); }, "reader sharing lock was ignored during retirement");
        require(fs::exists(source(locked)) && !fs::exists(claim(locked)), "reader lock refusal changed the source");
    }
    (void)take(locked); remove(locked); require(missing(locked), "unloaded reader lock could not resume retirement");
#endif

    auto guarded = fixture(root, "guarded"); (void)take(guarded);
#ifdef _WIN32
    remove(guarded, [&]
    {
        std::error_code error; fs::rename(claim(guarded), claim(guarded).parent_path() / "moved", error);
        require(bool(error), "native retirement handle allowed claim substitution");
        HANDLE writer = ::CreateFileW(claim(guarded).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        require(writer == INVALID_HANDLE_VALUE && ::GetLastError() == ERROR_SHARING_VIOLATION, "native retirement handle permitted a competing writer");
        fs::rename(claim(guarded).parent_path(), root / "moved-claim-directory", error);
        require(bool(error), "held claim directory allowed namespace substitution");
    });
    require(missing(guarded), "guarded exact-handle deletion left its claim");
#else
    rejects([&] { remove(guarded, [&]
    {
        fs::rename(claim(guarded), claim(guarded).parent_path() / "saved"); write(claim(guarded), "substitute");
    }); }, "substituted claim was unlinked");
    require(read(claim(guarded)) == "substitute" && read(claim(guarded).parent_path() / "saved") == "reviewed source bytes",
        "claim substitution damaged either object");
#endif
}
#ifdef GROW_TEST_WRAP_FSYNC
void directory_markers(fs::path const& root)
{
    auto inventory = fixture(root, "without-export-handles");
    auto const& origin = inventory.roots[0]; auto const& plot = inventory.plots[0];
    auto const parent = source(inventory).parent_path();
    require(!file_io::inspect_link(parent, &missing_directory_handle.emplace()), "cannot inject missing export handle");
    failed_directory = missing_directory_handle;
    rejects([&] { (void)binding(inventory); }, "failed initial marker barrier authorized retirement");
    require(read(source(inventory)) == "reviewed source bytes" && !fs::exists(claim(inventory)), "failed marker install moved the plot");
    failed_directory.reset();
    deny_receipt_link = true;
    rejects([&] { (void)binding(inventory); }, "missing receipt hard-link support authorized retirement");
    require(read(source(inventory)) == "reviewed source bytes" && !fs::exists(claim(inventory)), "missing hard-link support moved the plot");
    deny_receipt_link = false;
    auto const saved = binding(inventory);
    missing_directory_handle.reset();
    std::string marker;
    {
        retirement_detail::Directories held(origin, plot, job, false); held.matches(saved);
        require(held.marked, "changed export capability forgot the recorded private marker binding");
        marker = held.marker_name;
    }
    (void)take(inventory);
    auto const original = parent.parent_path() / "unmounted";
    fs::rename(parent, original); fs::copy(original, parent, fs::copy_options::recursive);
    rejects([&] { (void)take(inventory, true); }, "a copied source directory and marker replayed the original rename");
    fs::remove_all(parent / marker);
    fs::create_directory_symlink(original / marker, parent / marker);
    rejects([&] { (void)take(inventory, true); }, "a symbolic link to the real marker authorized a replacement directory");
    require(read(claim(inventory)) == "reviewed source bytes", "directory substitution damaged the claim");
    fs::remove_all(parent); fs::rename(original, parent); (void)take(inventory, true);
    unlink_replot_claim(origin, plot, job, 0, saved, {}, [] {});
    auto const removal = claim(inventory).parent_path() / farm_metadata_detail::group_work_directory;
    auto const parked = removal.parent_path() / "original-removal";
    fs::rename(removal, parked); fs::create_directory(removal);
    for (auto const& entry : fs::directory_iterator(parked))
    {
        auto target = removal / entry.path().filename();
        if (entry.is_directory()) fs::copy(entry.path(), target, fs::copy_options::recursive);
        else fs::create_hard_link(entry.path(), target);
    }
    fs::permissions(removal, fs::perms::owner_all);
    rejects([&] { confirm(inventory); }, "a substituted removal workspace credited a previous unlink");
    fs::remove_all(removal); fs::rename(parked, removal);
    require(!file_io::inspect_link(removal, &failed_directory.emplace()), "cannot inject a removal barrier failure");
    rejects([&] { confirm(inventory); }, "a failed marker-backed removal barrier credited a previous unlink");
    failed_directory.reset(); confirm(inventory);
    clear_replot_removal_receipt(origin, plot, job, 0, saved);
    require(missing(inventory), "marker-backed retirement lost a durable confirmation");

    auto const flat = root / "marker-in-source-root"; fs::create_directory(flat);
    write(flat / "source.plot", "source at the selected root");
    require(!file_io::inspect_link(flat, &missing_directory_handle.emplace()), "cannot remove the root export handle");
    std::array<fs::path, 1> roots{flat};
    auto flat_inventory = scan_farm_inventory(roots);
    (void)take(flat_inventory); remove(flat_inventory);
    require(scan_farm_inventory(roots).plots.empty(), "an active retirement marker became a public inventory workload");
    missing_directory_handle.reset();

    auto simultaneous = fixture(root, "simultaneous-marker-install");
    auto install = [&]
    {
        retirement_detail::Directories held(simultaneous.roots[0], simultaneous.plots[0], job, true);
        return held.marker_binding(true);
    };
    auto first = std::async(std::launch::async, install);
    auto second = std::async(std::launch::async, install);
    auto const expected = first.get();
    require(expected == second.get(), "simultaneous marker installs recorded different directory objects");
    retirement_detail::Directories held(simultaneous.roots[0], simultaneous.plots[0], job, false);
    held.matches(expected);
    auto const identity = source(simultaneous).parent_path() / held.marker_name / "identity";
    auto const copied = root / "copied-marker";
    fs::copy_file(identity, copied); fs::rename(copied, identity);
    rejects([&] { (void)held.marker_binding(true); }, "reinstall adopted a copied marker after its file identifier changed");
    fs::remove(identity); require(!::mkfifo(identity.c_str(), 0600), "cannot create non-file marker fixture");
    rejects([&] { (void)held.marker_binding(false); }, "a pipe was accepted as a durable marker");
    require(read(source(simultaneous)) == "reviewed source bytes", "invalid markers changed the public plot");
}
#endif
#ifdef _WIN32
std::wstring quote(std::wstring const& value)
{
    std::wstring result = L"\""; size_t slashes = 0;
    for (auto c : value)
    {
        if (c == L'\\') { ++slashes; continue; }
        if (c == L'\"') result.append(slashes * 2 + 1, L'\\'); else result.append(slashes, L'\\');
        slashes = 0; result += c;
    }
    result.append(slashes * 2, L'\\'); return result + L'\"';
}
#endif
void interrupted(fs::path const& root, fs::path const& self)
{
    std::vector<std::string> scenarios{"replot-source-renamed", "replot-before-unlink", "replot-removal-sealed",
        "replot-source-replaced", "replot-last-link-recorded", "replot-source-unlinked"};
#ifdef GROW_TEST_WRAP_FSYNC
    scenarios.push_back("interrupted-with-backup");
#endif
    for (auto const& scenario : scenarios)
    {
        bool const with_link = scenario == "interrupted-with-backup";
        auto const* point = with_link ? "replot-source-replaced" : scenario.c_str();
        auto inventory = fixture(root, scenario); auto const catalog = root / (scenario + ".json");
        write(catalog, farm_inventory_text(inventory));
        auto const saved = binding(inventory);
        auto const retained = root / "backup.plot";
#ifdef _WIN32
        std::wstring command = quote(self.wstring()) + L" --interrupt " + quote(catalog.wstring()) + L" " + quote(file_io::native_path(point).wstring()) + L" " + quote(file_io::native_path(saved).wstring());
        STARTUPINFOW startup{}; startup.cb = sizeof(startup); PROCESS_INFORMATION process{};
        require(::CreateProcessW(self.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process), "cannot start native retirement crash fixture");
        ::CloseHandle(process.hThread); DWORD const waited = ::WaitForSingleObject(process.hProcess, 30000); DWORD status = 0;
        if (waited != WAIT_OBJECT_0) { ::TerminateProcess(process.hProcess, 1); ::WaitForSingleObject(process.hProcess, 30000); }
        bool const observed = ::GetExitCodeProcess(process.hProcess, &status); ::CloseHandle(process.hProcess);
        require(waited == WAIT_OBJECT_0 && observed && status == 86, "native retirement missed its durability boundary");
#else
        auto const child = ::fork(); require(child >= 0, "cannot fork retirement crash fixture");
        if (!child)
        {
#ifdef GROW_TEST_WRAP_FSYNC
            if (with_link) surviving_link = retained;
#endif
            ::setenv("XCHPLOT2_GROW_FAILPOINT", point, 1); (void)take(inventory); remove(inventory); std::_Exit(1);
        }
        int status = 0; require(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 86,
            "retirement missed its durability boundary");
#endif
        bool const removed = scenario == "replot-last-link-recorded" || scenario == "replot-source-unlinked";
        require(!fs::exists(source(inventory)) && missing(inventory) == removed, "crash recovery confused claimed and deleted objects");
        auto const& origin = inventory.roots[0]; auto const& plot = inventory.plots[0];
        ReplotCandidateProgress progress{ReplotRetirement::claimed, false, saved};
        if (std::string_view(point) == "replot-source-replaced")
        {
            auto const inspect = [&] { (void)check_replot_retirement_directories(origin, plot, job, 0, progress); };
            rejects(inspect, "an interrupted replacement credited an unobserved last link");
            rejects([&] { confirm(inventory); }, "unobserved last link confirmed retirement");
            {
                retirement_detail::Directories held(origin, plot, job, false);
                retirement_detail::Removal removal(held, plot, 0, false);
                require(removal.replaced() && removal.anchor.starts_with("pending-"), "missing interrupted marker fixture");
                fs::rename(pos2gpu::private_storage_path(removal.path / removal.anchor),
                    pos2gpu::private_storage_path(removal.path / ("receipt-" + removal.anchor.substr(8))));
            }
            rejects(inspect, "a legacy marker credited an unobserved last link");
            progress.unlink = ReplotUnlink::replacement;
            {
                retirement_detail::Directories held(origin, plot, job, false);
                retirement_detail::Removal removal(held, plot, 0, false);
                removal.erase(removal.slot);
                rejects(inspect, "partial v8 marker cleanup and its old observation credited a last link");
                removal.erase(removal.anchor);
            }
            rejects(inspect, "a v8 observation alone credited a last link after marker cleanup");
            rejects([&] { confirm_replot_retirement(origin, plot, job, 0, saved, progress.unlink); },
                "retirement confirmed a missing source on a historical v8 observation");
            if (with_link)
            {
                file_io::Stat info{};
                require(!file_io::inspect_link(retained, &info) && uint64_t(info.st_ino) == plot.identity.stamp.inode &&
                    read(retained) == "reviewed source bytes", "interruption damaged the surviving original");
                fs::rename(retained, claim(inventory));
                inspect(); (void)take(inventory, true); remove(inventory);
                require(missing(inventory), "restoring the original inode could not complete an interrupted retirement");
            }
            continue;
        }
        auto const location = check_replot_retirement_directories(origin, plot, job, 0, progress);
        require(location.sealed == (std::string_view(point) == "replot-removal-sealed") && location.receipt == removed,
            "interrupted removal did not distinguish its source from its exact marker");
        if (location.sealed) {
            auto const held = file_io::native_path(origin.path) / file_io::native_path(location.relative);
            auto const parked = root / "retained-sealed-source"; fs::rename(held, parked);
            rejects([&] { (void)check_replot_retirement_directories(origin, plot, job, 0, progress); },
                "another surviving source acquired a removal receipt");
            require(read(parked) == "reviewed source bytes", "missing sealed source recovery changed the surviving object");
            fs::rename(parked, held);
            retirement_detail::Directories directories(origin, plot, job, false);
            retirement_detail::Removal removal(directories, plot, 0, false);
            // Model replay of the marker rename with the source replacement
            // rolled back before their common directory barrier.
            removal.rename_marker(removal.anchor, removal.observed);
        }
        if (!removed) { if (!location.sealed) (void)take(inventory); remove(inventory); }
        else confirm(inventory);
        clear_replot_removal_receipt(origin, plot, job, 0, saved);
        require(missing(inventory), "recovered retirement retained its source");
        progress.unlink = ReplotUnlink::last_link;
        (void)check_replot_retirement_directories(origin, plot, job, 0, progress);
        confirm_replot_retirement(origin, plot, job, 0, saved, progress.unlink);
    }
}
}
int main(int argc, char** argv)
{
    if (argc == 5 && std::string_view(argv[1]) == "--interrupt")
    {
        std::ifstream in(file_io::native_path(argv[2]), std::ios::binary); auto inventory = read_farm_inventory(in);
        saved_bindings.emplace(inventory.roots[0].path, argv[4]);
#ifdef _WIN32
        require(!::_putenv_s("XCHPLOT2_GROW_FAILPOINT", argv[3]), "cannot inject native retirement interruption");
#else
        ::setenv("XCHPLOT2_GROW_FAILPOINT", argv[3], 1);
#endif
        (void)take(inventory); remove(inventory); return 1;
    }
    auto const root = fs::temp_directory_path() / ("xchplot2-retirement-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try {
        fs::create_directory(root); protocol(root);
#ifdef GROW_TEST_WRAP_FSYNC
        directory_markers(root);
#endif
        interrupted(root, fs::absolute(file_io::native_path(argv[0])));
        pos2gpu::discard_private_tree(root);
        require(!fs::exists(root), "cannot clean up retirement fixture");
        std::cout << "native retirement tests passed\n"; return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n'; pos2gpu::discard_private_tree(root); return 1;
    }
}
