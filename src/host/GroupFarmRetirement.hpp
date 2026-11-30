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
    return ".xchplot2-retire-" + job;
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
inline void rename_claim(InventorySourcePin const& pin, int directory, std::string const& name)
{
    auto const filename = file_io::native_path(name).native();
    std::vector<uint8_t> buffer(sizeof(FILE_RENAME_INFO) + filename.size() * sizeof(wchar_t), uint8_t{});
    auto* rename = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
    rename->ReplaceIfExists = FALSE; rename->RootDirectory = file_io::handle(directory);
    rename->FileNameLength = DWORD(filename.size() * sizeof(wchar_t));
    std::memcpy(rename->FileName, filename.data(), rename->FileNameLength);
    // Native FileRenameInformation accepts a simple name relative to the held
    // directory. The Win32 FileRenameInfo wrapper can reject that directory
    // handle, and resolving the destination by pathname would lose the pin.
    using SetInformation = NTSTATUS (NTAPI*)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, ULONG);
    auto const module = ::GetModuleHandleW(L"ntdll.dll");
    auto const set = module ? reinterpret_cast<SetInformation>(::GetProcAddress(module, "NtSetInformationFile")) : nullptr;
    inventory_detail::require(set, "native handle-relative retirement rename is unavailable");
    constexpr ULONG file_rename_information = 10;
    HANDLE const file = file_io::handle(pin.source_fd()); IO_STATUS_BLOCK completion{};
    NTSTATUS status = set(file, &completion, rename, ULONG(buffer.size()), file_rename_information);
    if (status == STATUS_PENDING)
    {
        inventory_detail::require(::WaitForSingleObject(file, INFINITE) == WAIT_OBJECT_0, "cannot wait for native retirement claim");
        status = completion.Status;
    }
    inventory_detail::require(status == 0, "cannot claim retirement source without replacing another file (NTSTATUS " + std::to_string(status) + ')');
}
} // namespace retirement_detail
#endif
#if defined(__linux__) || defined(_WIN32)
namespace retirement_detail
{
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
        {
            file_io::DurableIdentity identity;
            inventory_detail::require(!file_io::capture_durable_identity(fd, &identity),
                "cannot establish a persistent native identity for the retirement directories");
            write_replot_native_identity(out, identity);
        }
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
inline void confirm_unlinked(Directories const& directories, std::string const& claim)
{
    sync_directory(directories.claims.fd, directories.root.path / directories.claim_directory, "retired source directory");
    directories.recheck();
    inventory_detail::require(!exists(directories.claims.fd, claim), "retirement claim reappeared before confirming deletion");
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
inline void check_replot_retirement_directories(InventoryRoot const& root, InventoryPlot const& plot,
    std::string const& job, uint64_t source, ReplotCandidateProgress const& progress)
{
#if defined(__linux__) || defined(_WIN32)
    if (!replot_retirement_pending(progress.state)) return;
    if (progress.directory_binding.empty()) retirement_detail::require_unmoved_source(root, plot, job, source);
    else retirement_detail::Directories(root, plot, job, false).matches(progress.directory_binding);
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
        retirement_detail::rename_claim(pin, directories.claims.fd, name);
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
    return !retirement_detail::exists(pin.handle.fd, plot.relative_path) &&
        !retirement_detail::exists(pin.handle.fd, replot_claim_path(job, source));
#else
    (void)root; (void)plot; (void)job; (void)source; return false;
#endif
}
inline void confirm_replot_retirement(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source, std::string const& binding)
{
#if defined(__linux__) || defined(_WIN32)
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(binding);
    retirement_detail::confirm_unlinked(directories, replot_claim_name(source));
    inventory_detail::require(!retirement_detail::exists(directories.parent.handle.fd, directories.basename),
        "a retired source reappeared; preserve the new file and inspect the migration");
    grow_failpoint("replot-source-unlinked");
#else
    (void)root; (void)plot; (void)job; (void)source; (void)binding;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
inline void unlink_replot_claim(InventoryRoot const& root, InventoryPlot const& plot, std::string const& job,
    uint64_t source, std::string const& binding, InventoryLimits const& limits, std::function<void()> const& before_unlink,
    std::function<void()> const& check_replacement = {})
{
#if defined(__linux__) || defined(_WIN32)
    retirement_detail::Directories directories(root, plot, job, false); directories.matches(binding);
    auto const relative = replot_claim_path(job, source); InventorySourcePin pin(root, plot, limits, relative, true);
    directories.matches_source_parent(pin.source_parent_fd(), true);
    inventory_detail::require(pin.matches_claim(relative, limits), "retirement claim escaped its private directory");
    before_unlink();
    directories.recheck(); pin.recheck_parent(relative);
    inventory_detail::require(pin.matches_claim(relative, limits), "retirement claim changed during live readiness checks");
    grow_failpoint("replot-before-unlink");
    if (check_replacement) check_replacement();
#ifdef _WIN32
    struct Disposition { DWORD flags; } disposition{1u | 2u};
    inventory_detail::require(::SetFileInformationByHandle(file_io::handle(pin.source_fd()), FILE_INFO_BY_HANDLE_CLASS(21),
        &disposition, sizeof(disposition)), "cannot unlink validated retirement claim with native POSIX semantics");
    // POSIX disposition removes the link when this exact handle closes. No
    // pathname delete fallback may act on a substituted claim.
    inventory_detail::require(!pin.close_source(), "cannot close native retirement disposition; retain the journal for recovery");
#else
    inventory_detail::require(!::unlinkat(directories.claims.fd, replot_claim_name(source).c_str(), 0), "cannot unlink validated retirement claim");
#endif
#else
    (void)root; (void)plot; (void)job; (void)source; (void)binding; (void)limits; (void)before_unlink; (void)check_replacement;
    throw std::runtime_error("migration retirement requires a supported native handle-bound claim protocol");
#endif
}
} // namespace group_grow::farm
