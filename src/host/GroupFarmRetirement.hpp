// Retirement is authorized by a private journal intent, never by a catalog.
// Claim a pinned source into an owner-only same-filesystem namespace, validate
// the claimed native object, then unlink only that private name.
#pragma once
#include "host/GroupFarmInventory.hpp"
#include "host/GroupFarmMigration.hpp"
#ifdef _WIN32
#include <winternl.h>
#endif

namespace group_grow::farm
{
inline std::string replot_claim_directory(std::string const& job)
{
    inventory_detail::require(replot_digest(job), "invalid retirement job nonce");
    return std::string(farm_metadata_detail::replot_retirement_prefix) + job;
}
inline std::string replot_claim_name(uint64_t source)
{
    std::ostringstream out; out << "source-" << std::setw(20) << std::setfill('0') << source; return out.str();
}
inline std::string replot_claim_path(std::string const& job, uint64_t source)
{ return replot_claim_directory(job) + '/' + replot_claim_name(source); }
#ifdef __linux__
namespace retirement_detail
{
inline inventory_detail::Handle private_directory(int root, std::string const& name, bool create)
{
    if (create && ::mkdirat(root, name.c_str(), 0700))
        inventory_detail::require(errno == EEXIST, "cannot create private retirement directory");
    inventory_detail::Handle result(::openat(root, name.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
    auto const directory = inventory_detail::stat(result); file_io::Stat parent{};
    inventory_detail::require(!file_io::inspect_fd(root, &parent) && directory.st_dev == parent.st_dev &&
        directory.st_uid == ::geteuid() && (directory.st_mode & 0777) == 0700,
        "retirement directory must be owner-only and on the selected source filesystem");
    return result;
}
inline bool exists(int root, std::string const& relative)
{
    file_io::Stat info{};
    if (!::fstatat(root, relative.c_str(), &info, AT_SYMLINK_NOFOLLOW)) return true;
    inventory_detail::require(errno == ENOENT, "cannot inspect retirement source or claim"); return false;
}
} // namespace retirement_detail
#elif defined(_WIN32)
namespace retirement_detail
{
inline std::filesystem::path handle_path(int fd)
{
    std::wstring value(32768, L'\0');
    DWORD const count = ::GetFinalPathNameByHandleW(file_io::handle(fd), value.data(), DWORD(value.size()), VOLUME_NAME_DOS);
    inventory_detail::require(count && count < value.size(), "cannot resolve pinned retirement directory");
    value.resize(count); return std::filesystem::path(value);
}
inline inventory_detail::Handle private_directory(int root, std::string const& name, bool create)
{
    auto const path = handle_path(root) / inventory_detail::relative(name);
    if (create)
    {
        try { pos2gpu::create_private_directory(path); }
        catch (std::system_error const& error)
        { inventory_detail::require(error.code().value() == ERROR_ALREADY_EXISTS, "cannot create private retirement directory"); }
    }
    auto result = inventory_detail::windows_open(path, true);
    pos2gpu::validate_private_file_handle(file_io::handle(result.fd), true);
    file_io::Stat parent{}; auto const directory = inventory_detail::stat(result);
    inventory_detail::require(!file_io::inspect_fd(root, &parent) && directory.st_dev == parent.st_dev,
        "retirement directory must remain on the selected source filesystem");
    return result;
}
inline bool exists(int root, std::string const& relative)
{
    auto const path = handle_path(root) / inventory_detail::relative(relative);
    file_io::Stat value{};
    if (!file_io::inspect_link(path, &value)) return true;
    int const error = errno;
    if (error == ENOENT) return false;
    throw std::system_error(error, std::generic_category(), "cannot inspect retirement source or claim: " + relative);
}
inline void rename_claim(int fd, int directory, std::string const& name, bool replace = false)
{
    auto const filename = file_io::native_path(name).native();
    std::vector<uint8_t> buffer(sizeof(FILE_RENAME_INFO) + filename.size() * sizeof(wchar_t), uint8_t{});
    auto* rename = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
    DWORD const flags = replace ? 3u : 0u; // FILE_RENAME_REPLACE_IF_EXISTS | FILE_RENAME_POSIX_SEMANTICS
    std::memcpy(rename, &flags, sizeof(flags)); rename->RootDirectory = file_io::handle(directory);
    rename->FileNameLength = DWORD(filename.size() * sizeof(wchar_t));
    std::memcpy(rename->FileName, filename.data(), rename->FileNameLength);
    // Native FileRenameInformation accepts a simple name relative to the held
    // directory. The Win32 FileRenameInfo wrapper can reject that directory
    // handle, and resolving the destination by pathname would lose the pin.
    using SetInformation = NTSTATUS (NTAPI*)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, ULONG);
    auto const module = ::GetModuleHandleW(L"ntdll.dll");
    auto const set = module ? reinterpret_cast<SetInformation>(::GetProcAddress(module, "NtSetInformationFile")) : nullptr;
    inventory_detail::require(set, "native handle-relative retirement rename is unavailable");
    ULONG const file_rename_information = replace ? 65 : 10; // FileRenameInformationEx or FileRenameInformation
    HANDLE const file = file_io::handle(fd); IO_STATUS_BLOCK completion{};
    NTSTATUS status = set(file, &completion, rename, ULONG(buffer.size()), file_rename_information);
    if (status == STATUS_PENDING)
    {
        inventory_detail::require(::WaitForSingleObject(file, INFINITE) == WAIT_OBJECT_0, "cannot wait for native retirement claim");
        status = completion.Status;
    }
    inventory_detail::require(status == 0, "cannot rename pinned retirement entry (NTSTATUS " + std::to_string(status) + ')');
}
} // namespace retirement_detail
#endif
#if defined(__linux__) || defined(_WIN32)
namespace retirement_detail
{
inline file_io::DurableIdentity directory_identity(int fd)
{
    file_io::DurableIdentity identity;
    inventory_detail::require(!file_io::capture_durable_identity(fd, &identity),
        "cannot establish a persistent native identity for the retirement directories");
    return identity;
}
// Keep both namespaces pinned through their operations. A retry must match
// the identities captured before the first rename, including after unlink.
struct Directories
{
    InventoryRoot const& reviewed;
    std::string claim_directory, basename;
    inventory_detail::RootHandle root, parent;
    inventory_detail::Handle claims;

    Directories(InventoryRoot const& saved, InventoryPlot const& plot, std::string const& job, bool create)
        : reviewed(saved), claim_directory(replot_claim_directory(job)), basename(file_io::path_text(inventory_detail::relative(plot.relative_path).filename())),
          root(file_io::native_path(saved.path)), parent(root.path / inventory_detail::relative(plot.relative_path).parent_path())
    {
        root.matches(reviewed);
        inventory_detail::require(!inventory_detail::PrivateWorkPaths().source(parent.path / inventory_detail::relative(plot.relative_path).filename()),
            "a private workspace or retirement claim cannot be a migration source");
        claims = private_directory(root.handle.fd, claim_directory, create);
    }
    void recheck() const
    {
        root.matches(reviewed);
        inventory_detail::RootHandle current(parent.path);
        auto directory = private_directory(root.handle.fd, claim_directory, false);
        inventory_detail::require(file_io::same_file(inventory_detail::stat(parent.handle), inventory_detail::stat(current.handle)) &&
            file_io::same_file(inventory_detail::stat(claims), inventory_detail::stat(directory)),
            "retirement source parent or private claim directory changed. Restore the original directories and resume");
    }
    std::string binding() const
    {
        std::ostringstream out;
        for (auto fd : {parent.handle.fd, claims.fd})
            write_replot_native_identity(out, directory_identity(fd));
        return stream_state::digest(out.str());
    }
    void matches(std::string const& saved) const
    {
        inventory_detail::require(replot_digest(saved) && binding() == saved,
            "retirement source parent or private claim directory changed. Restore the original directories and resume");
        recheck();
    }
    void matches_source_parent(int fd, bool claimed) const
    {
        file_io::Stat actual{};
        inventory_detail::require(!file_io::inspect_fd(fd, &actual) &&
            file_io::same_file(actual, inventory_detail::stat(claimed ? claims : parent.handle)),
            "retirement source is outside its bound directory");
    }
};
inline void sync_directory(int fd, std::filesystem::path const& path, char const* description)
{
#ifdef _WIN32
    // A retry after unlink has no source handle to flush. The ancestor and
    // directory pins deny rename while opening this exact NTFS directory
    // with the write access required by FlushFileBuffers.
    auto directory = inventory_detail::windows_open(path, true, true);
    file_io::Stat held{};
    inventory_detail::require(!file_io::inspect_fd(fd, &held) && file_io::same_file(held, inventory_detail::stat(directory)),
        "retirement directory changed before its durability check");
    if (!::FlushFileBuffers(file_io::handle(directory.fd)))
    {
        auto const error = ::GetLastError();
        throw std::filesystem::filesystem_error(std::string("sync ") + description, path, {int(error), std::system_category()});
    }
    if (file_io::close_file(std::exchange(directory.fd, -1))) throw std::filesystem::filesystem_error(std::string("close ") + description,
        path, {errno, std::generic_category()});
#else
    // Keep the namespace pin while checking both fsync and close for errors.
    int const duplicate = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
    if (duplicate < 0) throw std::filesystem::filesystem_error(std::string("open ") + description, path, {errno, std::generic_category()});
    file_io::sync_and_close(duplicate, path, description);
#endif
}
// Move the sole source link out of the old claim name before replacing it.
// Even older inventory tools exclude this established private workspace.
// A saved competing job can only race the first, no-replace rename.
struct Removal
{
    std::filesystem::path path;
    inventory_detail::Handle directory;
    std::string slot, anchor, staged, observed;
    Removal(Directories const& held, InventoryPlot const& plot, uint64_t source, bool create) :
        path(held.root.path / held.claim_directory / farm_metadata_detail::group_work_directory), slot(replot_claim_name(source))
    {
        auto const name = farm_metadata_detail::group_work_directory;
        if (!create && !exists(held.claims.fd, name)) return;
        directory = private_directory(held.claims.fd, name, create);
        file_io::DurableIdentity native;
        inventory_detail::require(!file_io::capture_durable_identity(directory.fd, &native), "cannot bind private removal workspace");
        std::ostringstream evidence; evidence << held.claim_directory << ' ' << slot << ' ' << held.binding() << ' ' << std::quoted(plot.relative_path);
        write_replot_native_identity(evidence, native); inventory_detail::write_identity(evidence, plot.identity);
        auto const digest = stream_state::digest(evidence.str());
        // A legacy receipt at the slot proves replacement only. An older
        // prepared marker may still be used when its source is present.
        auto const legacy = "receipt-" + digest;
        anchor = inspect(legacy) ? legacy : "pending-" + digest;
        observed = "last-link-" + digest; staged = "apply-" + slot;
    }
    std::optional<file_io::Stat> inspect(std::string const& name) const
    {
        if (directory.fd < 0) return {};
        file_io::Stat value{};
#ifdef _WIN32
        if (!file_io::inspect_link(path / name, &value)) return value;
#else
        if (!::fstatat(directory.fd, name.c_str(), &value, AT_SYMLINK_NOFOLLOW)) return value;
#endif
        inventory_detail::require(errno == ENOENT, "cannot inspect private removal entry"); return {};
    }
    bool matches_marker(std::string const& name, std::string const& marker) const
    {
        auto const entry = inspect(name), token = inspect(marker);
        return entry && token && file_io::is_regular(token->st_mode) && !token->st_size &&
            token->st_nlink == 2 && file_io::same_file(*entry, *token);
    }
    bool replaced() const { return matches_marker(slot, anchor) && !inspect(staged) && !inspect(observed); }
    bool receipt() const { return matches_marker(slot, observed) && !inspect(staged) && !inspect(anchor); }
    void rename_marker(std::string const& from, std::string const& to, bool replace = false) const
    {
#ifdef _WIN32
        HANDLE const marker = pos2gpu::create_private_file_handle(path / from, GENERIC_READ | DELETE, OPEN_EXISTING, FILE_FLAG_WRITE_THROUGH);
        int const fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(marker), _O_RDONLY | _O_BINARY);
        if (fd < 0) { ::CloseHandle(marker); throw std::runtime_error("cannot pin removal marker"); }
        inventory_detail::Handle token(fd);
        rename_claim(token.fd, directory.fd, to, replace);
#else
        int const rc = replace ? ::renameat(directory.fd, from.c_str(), directory.fd, to.c_str()) :
            ::renameat2(directory.fd, from.c_str(), directory.fd, to.c_str(), RENAME_NOREPLACE);
        inventory_detail::require(!rc, "cannot rename the private removal marker");
#endif
    }
    void prepare(Directories const& held)
    {
        // A failed directory barrier can leave the marker rename visible
        // with its staged link and the reviewed source still in the slot.
        // The caller has pinned that source and will check its links again.
        if (!inspect(anchor) && matches_marker(staged, observed)) rename_marker(observed, anchor);
        if (!inspect(anchor))
        {
#ifdef _WIN32
            inventory_detail::Handle token(file_io::open_file(path / anchor, file_io::read_write | file_io::create | file_io::exclusive));
#else
            inventory_detail::Handle token(::openat(directory.fd, anchor.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600));
#endif
            inventory_detail::require(!file_io::flush(token.fd), "cannot sync private removal marker");
        }
        auto const token = inspect(anchor);
        inventory_detail::require(token && file_io::is_regular(token->st_mode) && !token->st_size &&
            (token->st_nlink == 1 || token->st_nlink == 2), "unexpected private removal marker");
        if (!inspect(staged))
        {
            inventory_detail::require(token->st_nlink == 1, "private removal marker has an unrelated link");
#ifdef _WIN32
            auto const link = pos2gpu::private_storage_path(path / staged), target = pos2gpu::private_storage_path(path / anchor);
            if (!::CreateHardLinkW(link.c_str(), target.c_str(), nullptr))
                throw std::filesystem::filesystem_error("stage private removal marker", link, target, {int(::GetLastError()), std::system_category()});
#else
            inventory_detail::require(!::linkat(directory.fd, anchor.c_str(), directory.fd, staged.c_str(), 0), "cannot stage private removal marker");
#endif
        }
        inventory_detail::require(!inspect(observed) && matches_marker(staged, anchor), "private removal marker changed");
        sync_directory(directory.fd, path, "prepared removal marker");
        sync_directory(held.claims.fd, path.parent_path(), "private removal workspace");
    }
    void erase(std::string const& name) const
    {
#ifdef _WIN32
        inventory_detail::require(!file_io::unlink_file(path / name), "cannot remove confirmed retirement marker");
#else
        inventory_detail::require(!::unlinkat(directory.fd, name.c_str(), 0), "cannot remove confirmed retirement marker");
#endif
    }
};
inline void confirm_unlinked(Directories const& directories, std::string const& claim)
{
    sync_directory(directories.claims.fd, directories.root.path / directories.claim_directory, "retired source directory");
    directories.recheck();
    inventory_detail::require(!exists(directories.claims.fd, claim), "retirement claim reappeared before confirming deletion");
}
[[noreturn]] inline void unconfirmed_last_link(Directories const& directories, std::string const& claim)
{
    throw std::runtime_error("cannot confirm the source lost its last native link. Preserve the journal and markers. "
        "If a hard link to the original file survives, move it to " +
        file_io::path_text(directories.root.path / directories.claim_directory / claim) +
        " and resume. Without the original inode or confirmed evidence, this retirement remains pending");
}
inline void require_unmoved_source(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job, uint64_t source)
{
    inventory_detail::RootHandle origin(file_io::native_path(root.path)); origin.matches(root);
    inventory_detail::require(!exists(origin.handle.fd, replot_claim_path(job, source)),
        "retirement claim already exists without saved directory identities. Please preserve the claim and journal for inspection");
    inventory_detail::require(exists(origin.handle.fd, plot.relative_path),
        "retirement source and claim are missing without saved directory identities. Please preserve the journal for inspection");
}
} // namespace retirement_detail
#endif
struct ReplotClaimLocation
{
    std::string relative;
    bool sealed = false, receipt = false;
};
inline void check_replot_retirement_support(InventoryRoot const& root, std::filesystem::path const& parent)
{
#if defined(__linux__) || defined(_WIN32)
    inventory_detail::RootHandle origin(file_io::native_path(root.path)); origin.matches(root);
    // The claim and removal workspaces will be children of this source root.
    // Check the real handles without creating private names during planning.
    (void)retirement_detail::directory_identity(origin.handle.fd);
    if (parent != origin.path)
    {
        inventory_detail::RootHandle directory(parent);
        (void)retirement_detail::directory_identity(directory.handle.fd);
        inventory_detail::require(inventory_detail::stat(directory.handle).st_dev == inventory_detail::stat(origin.handle).st_dev,
            "retirement source parent is outside the selected source filesystem");
    }
#else
    (void)root; (void)parent;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
inline std::string bind_replot_retirement(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source, InventoryLimits const& limits)
{
#if defined(__linux__) || defined(_WIN32)
    // Older journals saved no directory identities. Only the still-unmoved,
    // reviewed source can start a prospective binding; absent names or a
    // claim already in a private directory cannot attest a past operation.
    retirement_detail::require_unmoved_source(root, plot, job, source);
    InventorySourcePin pin(root, plot, limits);
    retirement_detail::Directories directories(root, plot, job, true);
    directories.matches_source_parent(pin.source_parent_fd(), false);
    auto const binding = directories.binding();
    retirement_detail::sync_directory(directories.root.handle.fd, directories.root.path, "private retirement directory entry");
    directories.recheck(); pin.recheck_parent(plot.relative_path);
    inventory_detail::require(!retirement_detail::exists(directories.claims.fd, replot_claim_name(source)), "retirement claim already exists");
    return binding;
#else
    (void)root; (void)plot; (void)job; (void)source; (void)limits;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
inline ReplotClaimLocation check_replot_retirement_directories(InventoryRoot const& root, InventoryPlot const& plot,
    std::string const& job, uint64_t source, ReplotCandidateProgress const& progress)
{
#if defined(__linux__) || defined(_WIN32)
    ReplotClaimLocation result{replot_claim_path(job, source)};
    if (!replot_retirement_pending(progress.state)) return result;
    if (progress.directory_binding.empty()) { retirement_detail::require_unmoved_source(root, plot, job, source); return result; }
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(progress.directory_binding);
    if (progress.state != ReplotRetirement::claimed) return result;
    retirement_detail::Removal removal(directories, plot, source, false);
    bool const named = retirement_detail::exists(directories.parent.handle.fd, directories.basename) ||
        retirement_detail::exists(directories.claims.fd, removal.slot);
    if (removal.inspect(removal.slot))
    {
        if (removal.replaced())
        {
            if (!named) retirement_detail::unconfirmed_last_link(directories, removal.slot);
            return result;
        }
        inventory_detail::require(!named, "original source or claim reappeared during removal");
        result.receipt = removal.receipt();
        if (!result.receipt) {
            result.sealed = true;
            result.relative = directories.claim_directory + '/' + farm_metadata_detail::group_work_directory + '/' + removal.slot;
        }
    }
    else if (!named && progress.unlink != ReplotUnlink::last_link)
        retirement_detail::unconfirmed_last_link(directories, removal.slot);
    return result;
#else
    (void)root; (void)plot; (void)job; (void)source; (void)progress;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
inline InventoryFileIdentity claim_replot_source(InventoryRoot const& root, InventoryPlot const& plot,
    std::string const& job, uint64_t source, std::string const& binding, InventoryLimits const& limits, bool recovering = false,
    std::function<void()> const& check_replacement = {})
{
#if defined(__linux__) || defined(_WIN32)
    inventory_detail::require(plot.identity.links == 1 && !plot.alias_of, "linked or aliased sources cannot be retired independently");
    auto const relative = replot_claim_path(job, source);
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(binding);
    auto const name = replot_claim_name(source);
    bool const original = retirement_detail::exists(directories.parent.handle.fd, directories.basename);
    bool const claimed = retirement_detail::exists(directories.claims.fd, name);
    inventory_detail::require(original != claimed, original ? "retirement source and claim both exist; no file was removed" :
        "retirement source and claim are both missing");
    InventorySourcePin pin(root, plot, limits, claimed ? relative : recovering ? plot.relative_path : "", true);
    directories.matches_source_parent(pin.source_parent_fd(), claimed);
    if (!claimed)
    {
        directories.recheck(); pin.recheck_parent(plot.relative_path);
        if (check_replacement) check_replacement();
#ifdef _WIN32
        retirement_detail::rename_claim(pin.source_fd(), directories.claims.fd, name);
#else
        inventory_detail::require(!::renameat2(pin.source_parent_fd(), pin.source_basename().c_str(), directories.claims.fd,
            name.c_str(), RENAME_NOREPLACE), "cannot claim retirement source without replacing another file");
#endif
    }
    // Even a claimed revision can outlive a rolled-back rename and an
    // interrupted attempt to claim the public source again.
#ifdef _WIN32
    inventory_detail::require(!file_io::flush(pin.source_fd()), "cannot flush retirement claim. Retain it for recovery");
#endif
    retirement_detail::sync_directory(directories.parent.handle.fd, directories.parent.path, "retirement claim source parent");
    retirement_detail::sync_directory(directories.claims.fd, directories.root.path / directories.claim_directory, "retirement claim directory");
    retirement_detail::sync_directory(directories.root.handle.fd, directories.root.path, "retirement claim root");
    directories.recheck();
    if (!claimed) grow_failpoint("replot-source-renamed");
    inventory_detail::require(pin.matches_claim(relative, limits), "claimed source identity changed; preserve the claim and inspect it");
#ifdef _WIN32
    return pin.identity(relative, limits);
#else
    return observe_inventory_file(root, relative, limits).identity;
#endif
#else
    (void)root; (void)plot; (void)job; (void)source; (void)limits; (void)binding; (void)recovering; (void)check_replacement;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
inline bool replot_claim_missing(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source)
{
#if defined(__linux__) || defined(_WIN32)
    inventory_detail::RootHandle pin(file_io::native_path(root.path)); pin.matches(root);
    if (retirement_detail::exists(pin.handle.fd, plot.relative_path) ||
        retirement_detail::exists(pin.handle.fd, replot_claim_path(job, source))) return false;
    auto const sealed = replot_claim_directory(job) + '/' + farm_metadata_detail::group_work_directory + '/' + replot_claim_name(source);
    if (!retirement_detail::exists(pin.handle.fd, sealed)) return true;
    retirement_detail::Directories held(root, plot, job, false);
    return retirement_detail::Removal(held, plot, source, false).receipt();
#else
    (void)root; (void)plot; (void)job; (void)source; return false;
#endif
}
inline void confirm_replot_retirement(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source, std::string const& binding, ReplotUnlink evidence = ReplotUnlink::none)
{
#if defined(__linux__) || defined(_WIN32)
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(binding);
    retirement_detail::Removal removal(directories, plot, source, false);
    if (removal.inspect(removal.slot))
    {
        inventory_detail::require(removal.receipt(), "the sealed source still occupies its private removal slot");
        retirement_detail::sync_directory(removal.directory.fd, removal.path, "retired source directory");
    }
    else if (evidence != ReplotUnlink::last_link) retirement_detail::unconfirmed_last_link(directories, removal.slot);
    retirement_detail::confirm_unlinked(directories, replot_claim_name(source));
    inventory_detail::require(!retirement_detail::exists(directories.parent.handle.fd, directories.basename),
        "a retired source reappeared; preserve the new file and inspect the migration");
    grow_failpoint("replot-source-unlinked");
#else
    (void)root; (void)plot; (void)job; (void)source; (void)binding; (void)evidence;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
inline void clear_replot_removal_receipt(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source, std::string const& binding)
{
#if defined(__linux__) || defined(_WIN32)
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(binding);
    retirement_detail::Removal removal(directories, plot, source, false);
    if (removal.inspect(removal.slot))
    {
        inventory_detail::require(removal.receipt(), "unexpected file in confirmed retirement slot");
        removal.erase(removal.slot);
    }
    if (auto token = removal.inspect(removal.observed))
    {
        inventory_detail::require(file_io::is_regular(token->st_mode) && !token->st_size && token->st_nlink == 1 && !removal.inspect(removal.staged),
            "unexpected surviving retirement marker");
        removal.erase(removal.observed);
    }
    if (removal.directory.fd >= 0) retirement_detail::sync_directory(removal.directory.fd, removal.path, "retirement marker cleanup");
#endif
}
inline void unlink_replot_claim(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source, std::string const& binding, InventoryLimits const& limits, std::function<void()> const& before_unlink,
    std::function<void()> const& check_replacement = {})
{
#if defined(__linux__) || defined(_WIN32)
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(binding);
    auto const claim = replot_claim_path(job, source), name = replot_claim_name(source);
    auto const sealed = directories.claim_directory + '/' + farm_metadata_detail::group_work_directory + '/' + name;
    retirement_detail::Removal removal(directories, plot, source, true);
    bool const restored = removal.replaced();
    bool const moved = !restored && removal.inspect(name).has_value();
    inventory_detail::require(!moved || !retirement_detail::exists(directories.claims.fd, name), "source occupies both private removal names");
    {
        auto const& current = moved ? sealed : claim;
        InventorySourcePin pin(root, plot, limits, current, true);
        inventory_detail::require(pin.matches_claim(current, limits), "retirement claim escaped its private directory");
        before_unlink();
        directories.recheck(); pin.recheck_parent(current);
        inventory_detail::require(pin.matches_claim(current, limits), "retirement claim changed during live readiness checks");
        grow_failpoint("replot-before-unlink");
        if (check_replacement) check_replacement();
        if (restored) removal.rename_marker(name, removal.staged);
        removal.prepare(directories);
        if (!moved)
        {
            directories.matches_source_parent(pin.source_parent_fd(), true);
#ifdef _WIN32
            retirement_detail::rename_claim(pin.source_fd(), removal.directory.fd, name);
#else
            inventory_detail::require(!::renameat2(directories.claims.fd, name.c_str(), removal.directory.fd, name.c_str(), RENAME_NOREPLACE),
                "cannot seal retirement source without replacing another file");
#endif
        }
    }
    retirement_detail::sync_directory(removal.directory.fd, removal.path, "sealed removal slot");
    retirement_detail::sync_directory(directories.claims.fd, removal.path.parent_path(), "sealed retirement source");
    grow_failpoint("replot-removal-sealed");
    InventorySourcePin pin(root, plot, limits, sealed, true, true);
    file_io::Stat parent{};
    inventory_detail::require(!file_io::inspect_fd(pin.source_parent_fd(), &parent) &&
        file_io::same_file(parent, inventory_detail::stat(removal.directory)), "sealed removal directory changed");
    if (check_replacement) check_replacement();
    directories.recheck(); pin.recheck_parent(sealed);
    inventory_detail::require(pin.matches_claim(sealed, limits), "sealed source changed before retirement");
    inventory_detail::require(removal.matches_marker(removal.staged, removal.anchor), "private removal marker changed before retirement");
    removal.rename_marker(removal.staged, name, true);
    grow_failpoint("replot-source-replaced");
#ifdef _WIN32
    FILE_STANDARD_INFO unlinked{};
    bool const gone = ::GetFileInformationByHandleEx(file_io::handle(pin.source_fd()), FileStandardInfo, &unlinked, sizeof(unlinked)) &&
        !unlinked.NumberOfLinks;
#else
    file_io::Stat unlinked{};
    bool const gone = !file_io::inspect_fd(pin.source_fd(), &unlinked) && !unlinked.st_nlink;
#endif
    if (!gone) retirement_detail::unconfirmed_last_link(directories, name);
    inventory_detail::require(removal.replaced(), "missing marker for the replaced source");
    removal.rename_marker(removal.anchor, removal.observed);
    // Both renames are in this directory. Recovery can replay its barrier
    // only after the observed marker and its link at the slot agree.
    retirement_detail::sync_directory(removal.directory.fd, removal.path, "retired source directory");
    grow_failpoint("replot-last-link-recorded");
#else
    (void)root; (void)plot; (void)job; (void)source; (void)binding; (void)limits; (void)before_unlink; (void)check_replacement;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
} // namespace group_grow::farm
