// Retirement is authorized by a private journal intent, never by a catalog.
// Claim a pinned source into an owner-only same-filesystem namespace, validate
// the claimed native object, then unlink only that private name.
#pragma once
#include "host/GroupFarmInventory.hpp"
#include "host/GroupFarmMigration.hpp"
#include "host/Random.hpp"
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
[[noreturn]] inline void replot_source_conflict(InventoryRoot const& root, InventoryPlot const& plot,
    std::string const& claim, bool both_present)
{
    auto const directory = file_io::native_path(root.path);
    auto const original = file_io::path_text(directory / file_io::native_path(plot.relative_path));
    auto const private_path = file_io::path_text(directory / file_io::native_path(claim));
    if (both_present) throw std::runtime_error("The reviewed source at " + original + " and its private retirement claim at " +
        private_path + " both exist. Preserve both files and the saved job. If an unrelated file was placed at the original path, "
        "move that unrelated file outside the reviewed directories and resume fill");
    throw std::runtime_error("The reviewed source at " + original + " and its private retirement claim at " + private_path +
        " are both missing. Reconnect the original volume or return the original file if it was moved, then resume fill. "
        "If the file was lost, preserve the job records and start a separate review of the remaining sources for a new destination");
}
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
inline std::string reservation_text(std::string const& leaf)
{ return "xchplot2 private retirement slot 1\n" + leaf + '\n'; }

inline bool reserved_slot(int directory, std::string const& leaf, file_io::Stat const& named)
{
    auto const text = reservation_text(leaf);
    if (!file_io::is_regular(named.st_mode) || named.st_size != int64_t(text.size()) || named.st_nlink != 2) return false;
    file_io::Stat parent{};
    if (file_io::inspect_fd(directory, &parent) || parent.st_uid != ::geteuid() || (parent.st_mode & 0777) != 0700) return false;
    auto const name = "reserve-" + leaf;
    int const opened = ::openat(directory, name.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
    if (opened < 0 && errno == ENOENT) return false;
    inventory_detail::Handle token(opened);
    file_io::Stat pin{};
    if (file_io::inspect_publication_fd(token.fd, &pin) || pin.st_uid != ::geteuid() || (pin.st_mode & 0777) != 0600 ||
        pin.st_size != int64_t(text.size()) || pin.st_nlink != 2 || !file_io::is_regular(pin.st_mode)) return false;
    std::string bytes(text.size(), '\0');
    return file_io::read_at(token.fd, bytes.data(), bytes.size(), 0) == int64_t(bytes.size()) && bytes == text &&
        farm_metadata_detail::PublicationFile(token.fd, pin).matches_name(directory, leaf.c_str(), named);
}
inline bool claim_exists(int root, std::string const& relative)
{
    file_io::Stat value{};
    if (file_io::inspect_publication_at(root, relative.c_str(), &value))
    { inventory_detail::require(errno == ENOENT, "cannot inspect private retirement claim"); return false; }
    auto const path = file_io::native_path(relative);
    if (!file_io::is_regular(value.st_mode) || value.st_nlink != 2 || value.st_size != int64_t(reservation_text(path.filename().native()).size())) return true;
    if (!path.has_parent_path()) return !reserved_slot(root, relative, value);
    inventory_detail::Handle parent(::openat(root, path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
    inventory_detail::require(parent.fd >= 0, "cannot open the private retirement claim directory");
    return !reserved_slot(parent.fd, path.filename().native(), value);
}

// Both directory pins and the farm writer lock are held. On a filesystem
// without exclusive rename, first claim the destination with an exclusive
// hard link. The only replaceable entry is our own reservation inside the
// owner-only retirement directory. The public source is always moved intact.
inline void rename_into_private_slot(int source, std::string const& from, int destination, std::string const& to)
{
    if (!file_io::rename_no_replace_at(source, from.c_str(), destination, to.c_str())) return;
    auto const error = errno;
    if (error != ENOSYS && error != ENOTSUP && error != EINVAL && (error != EEXIST || claim_exists(destination, to)))
        throw std::system_error(error, std::generic_category(), "cannot claim the private retirement slot " + to);
    file_io::Stat directory{};
    inventory_detail::require(!file_io::inspect_fd(destination, &directory) && file_io::is_directory(directory.st_mode) &&
        directory.st_uid == ::geteuid() && (directory.st_mode & 0777) == 0700 && file_io::native_path(to).filename() == to,
        "retirement without exclusive rename requires an owner-only private destination directory");
    auto const anchor = "reserve-" + to, text = reservation_text(to);
    auto const base = std::filesystem::path("/proc/self/fd") / std::to_string(destination) / ".";
    if (!exists(destination, anchor)) (void)farm_metadata_detail::publish_new_record(base / anchor, text, pos2gpu::OutputAccess::private_record);
    inventory_detail::Handle anchor_pin(::openat(destination, anchor.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    file_io::Stat anchor_entry{};
    inventory_detail::require(farm_metadata_detail::read_location_record(base / anchor, text.size(), &anchor_entry) == text &&
        anchor_pin.fd >= 0 && file_io::same_file(anchor_entry, inventory_detail::stat(anchor_pin)) &&
        anchor_entry.st_uid == ::geteuid() && (anchor_entry.st_mode & 0777) == 0600,
        "unexpected private retirement reservation; preserve the job and inspect the slot");
    if (::linkat(destination, anchor.c_str(), destination, to.c_str(), 0) && errno != EEXIST)
        throw std::system_error(errno, std::generic_category(), "cannot reserve the private retirement slot " + to);
    inventory_detail::require(!file_io::flush(destination), "cannot sync the reserved private retirement slot");
    file_io::Stat before{};
    inventory_detail::require(!file_io::inspect_publication_at(destination, to.c_str(), &before) && reserved_slot(destination, to, before),
        "the private retirement slot contains another file; preserve both files and inspect the saved job");
    grow_failpoint("replot-private-slot-reserved");
    if (::renameat(source, from.c_str(), destination, to.c_str()))
        throw std::system_error(errno, std::generic_category(), "cannot move the reviewed file into its private retirement slot");
    // Keep the reservation until the move is durable, including on a restart.
    inventory_detail::require(!file_io::flush(destination) && !file_io::flush(source), "cannot sync the occupied private retirement slot");
    file_io::Stat remaining{};
    inventory_detail::require(!file_io::inspect_publication_at(destination, anchor.c_str(), &remaining) && remaining.st_nlink == 1 &&
        file_io::same_file(remaining, inventory_detail::stat(anchor_pin)) &&
        farm_metadata_detail::read_location_record(base / anchor, text.size()) == text && !::unlinkat(destination, anchor.c_str(), 0),
        "cannot clear the completed private retirement reservation");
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
inline bool claim_exists(int root, std::string const& relative) { return exists(root, relative); }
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
inline std::optional<file_io::DurableIdentity> directory_identity(int fd)
{
    file_io::DurableIdentity identity;
    if (!file_io::capture_durable_identity(fd, &identity)) return identity;
    int const error = errno;
    if (error == ENOTSUP || error == ENOSYS || error == ENOTTY || error == EINVAL ||
        error == EACCES || error == EPERM) return {};
    throw std::system_error(error, std::generic_category(), "inspect native retirement directory identity");
}
inline void sync_directory(int fd, std::filesystem::path const& path, char const* description);
inline std::filesystem::path pinned_directory(int fd)
{
#ifdef _WIN32
    return handle_path(fd);
#else
    // The final component of no-follow directory opens must be a directory.
    return std::filesystem::path("/proc/self/fd") / std::to_string(fd) / ".";
#endif
}
inline std::string marker_object(file_io::Stat const& value)
{
    std::ostringstream out; out << uint64_t(value.st_dev) << ' ' << uint64_t(value.st_ino);
#ifdef _WIN32
    inventory_detail::require(value.st_ino || value.st_ino_high, "filesystem supplied no retirement object identifier");
    out << ' ' << value.st_ino_high;
#else
    inventory_detail::require(value.st_ino, "filesystem supplied no retirement object identifier");
#endif
    return out.str() + '\n';
}
inline std::string marker_file_object(inventory_detail::Handle const& file, file_io::Stat const& observed, bool allow_backing)
{
#ifdef __linux__
    if (allow_backing)
    {
        auto const native = farm_metadata_detail::PublicationFile(file.fd, observed).backing_id();
        if (!native.empty()) return "mergerfs " + stream_state::digest(native) + '\n';
    }
#else
    (void)file; (void)allow_backing;
#endif
    return marker_object(observed);
}
inline void install_directory_marker(int claims, std::filesystem::path const& record, bool allow_backing)
{
    std::array<uint8_t, 32> random{};
    pos2gpu::read_random_bytes(random.data(), random.size());
    auto const nonce = group_tools::hex(random);
    auto const staging = pinned_directory(claims) / ("binding-" + nonce);
    inventory_detail::Handle temporary(file_io::open_file(staging, file_io::create | file_io::exclusive |
        file_io::read_write | file_io::no_follow | file_io::close_on_exec));
    try
    {
        // Record the ID before the move. A provider that changes it on
        // rename cannot recover a reviewed file by its saved native identity.
        auto const text = marker_file_object(temporary, inventory_detail::stat(temporary), allow_backing) + nonce;
        size_t offset = 0;
        while (offset < text.size())
        {
            auto const count = file_io::write_at(temporary.fd, text.data() + offset, text.size() - offset, offset);
            if (count < 0 && errno == EINTR) continue;
            inventory_detail::require(count > 0, "cannot write private retirement directory marker"); offset += size_t(count);
        }
        file_io::sync_and_close(std::exchange(temporary.fd, -1), staging, "private retirement directory marker");
        if (!file_io::publish_temporary_file(staging, record)) return;
        if (errno != EEXIST) throw std::filesystem::filesystem_error("publish private retirement directory marker", record, {errno, std::generic_category()});
        if (file_io::unlink_file(staging)) throw std::filesystem::filesystem_error("remove prepared directory marker", staging, {errno, std::generic_category()});
    }
    catch (...)
    {
        (void)file_io::unlink_file(staging);
        throw;
    }
}

// An immutable nonce belongs to a private child of the actual directory.
// The child's own change time also binds it to its parent: moving the child
// itself changes that stamp. Moving the whole plot directory leaves it intact.
inline void write_directory_marker(std::ostream& out, inventory_detail::Handle const& owner,
    std::filesystem::path const& path, std::string const& name, int claims, bool install, bool allow_backing)
{
    if (!install) inventory_detail::require(exists(owner.fd, name),
        "retirement directory marker is missing from " + file_io::path_text(path) + ". Restore the original directory with its marker and resume");
    auto marker = private_directory(owner.fd, name, install);
    auto const record = pinned_directory(marker.fd) / "identity";
    // Prepare outside the marker. Only the winning rename changes its
    // directory stamp, including during concurrent initial installation.
    if (install && !exists(marker.fd, "identity")) install_directory_marker(claims, record, allow_backing);
#ifdef _WIN32
    inventory_detail::Handle token(file_io::open_file(record, file_io::read_only | file_io::close_on_exec | file_io::no_follow));
#else
    inventory_detail::Handle token(::openat(marker.fd, "identity", O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
#endif
    auto const file = inventory_detail::stat(token);
    auto identity = marker_object(file);
    if (allow_backing && file.st_size != int64_t(identity.size() + 64))
        identity = marker_file_object(token, file, true);
    inventory_detail::require(file_io::is_regular(file.st_mode) && file.st_size == int64_t(identity.size() + 64),
        "retirement directory marker changed. Restore its original private directory and resume");
#ifdef _WIN32
    pos2gpu::validate_private_file_handle(file_io::handle(token.fd), false);
#else
    inventory_detail::require(file.st_uid == ::geteuid() && !(file.st_mode & 0077), "retirement directory marker is not private");
#endif
    std::string contents(identity.size() + 64, '\0');
    size_t offset = 0;
    while (offset < contents.size())
    {
        auto const count = file_io::read_at(token.fd, contents.data() + offset, contents.size() - offset, offset);
        if (count < 0 && errno == EINTR) continue;
        inventory_detail::require(count > 0, "cannot read retirement directory marker"); offset += size_t(count);
    }
    inventory_detail::require(contents.starts_with(identity) && replot_digest(std::string_view(contents).substr(identity.size())),
        "the retirement marker was copied, replaced, or its file identifier changed across rename. Keep the source plots on this filesystem");
    if (install)
    {
        sync_directory(marker.fd, path / name, "private retirement directory marker");
        sync_directory(owner.fd, path, "retirement directory marker entry");
    }
    auto const child = inventory_detail::stat(marker);
    auto const current = private_directory(owner.fd, name, false);
    file_io::Stat named{};
    inventory_detail::require(file_io::same_file(child, inventory_detail::stat(current)) &&
        !file_io::inspect_link(record, &named) && file_io::same_file(file, named), "retirement directory marker changed during inspection");
    out << marker_object(inventory_detail::stat(owner)) << marker_object(child)
        << child.st_ctim.tv_sec << ' ' << child.st_ctim.tv_nsec << ' ' << contents << '\n';
}
// Keep both namespaces pinned through their operations. A retry must match
// the identities captured before the first rename, including after unlink.
struct Directories
{
    InventoryRoot const& reviewed;
    std::string claim_directory, basename;
    std::string marker_name, selected;
    bool marked = false, backing_bound = false;
    inventory_detail::RootHandle root, parent;
    inventory_detail::Handle claims;

    Directories(InventoryRoot const& saved, InventoryPlot const& plot, std::string const& job, bool create)
        : reviewed(saved), claim_directory(replot_claim_directory(job)), basename(file_io::path_text(inventory_detail::relative(plot.relative_path).filename())),
          backing_bound(!plot.identity.backing_object.empty()), root(file_io::native_path(saved.path)), parent(root.path / inventory_detail::relative(plot.relative_path).parent_path())
    {
        root.matches(reviewed);
        inventory_detail::require(!inventory_detail::PrivateWorkPaths().source(parent.path / inventory_detail::relative(plot.relative_path).filename()),
            "a private workspace or retirement claim cannot be a migration source");
        claims = private_directory(root.handle.fd, claim_directory, create);
        marker_name = replot_claim_directory(stream_state::digest("retirement directory marker " + job));
    }
    void recheck() const
    {
        root.matches(reviewed);
        inventory_detail::RootHandle current(parent.path);
        auto directory = private_directory(root.handle.fd, claim_directory, false);
        inventory_detail::require(file_io::same_file(inventory_detail::stat(parent.handle), inventory_detail::stat(current.handle)) &&
            file_io::same_file(inventory_detail::stat(claims), inventory_detail::stat(directory)),
            "retirement source parent or private claim directory changed. Restore the original directories and resume");
        if (marked) inventory_detail::require(marker_binding(false) == selected,
            "retirement directory marker changed. Restore the original directories and resume");
    }
    std::string native_binding() const
    {
        std::ostringstream out;
        for (auto fd : {parent.handle.fd, claims.fd})
        {
            auto identity = directory_identity(fd); if (!identity) return {};
            write_replot_native_identity(out, *identity);
        }
        return stream_state::digest(out.str());
    }
    std::string marker_binding(bool install) const
    {
        auto const name = farm_metadata_detail::group_work_directory;
        auto removal = private_directory(claims.fd, name, install);
        auto const path = root.path / claim_directory;
        std::ostringstream out; out << "retirement directory markers v1\n";
        write_directory_marker(out, parent.handle, parent.path, marker_name, claims.fd, install, backing_bound);
        write_directory_marker(out, claims, path, marker_name, claims.fd, install, backing_bound);
        write_directory_marker(out, removal, path / name, marker_name, claims.fd, install, backing_bound);
        return stream_state::digest(out.str());
    }
    void select(bool install)
    {
        if (!selected.empty()) return;
        if (!exists(claims.fd, marker_name))
        {
            selected = native_binding();
            if (!selected.empty() && (!install ||
                directory_identity(private_directory(claims.fd, farm_metadata_detail::group_work_directory, true).fd))) return;
        }
        try { selected = marker_binding(install); }
        catch (std::exception const& error)
        {
            if (!install) throw;
            throw std::runtime_error("cannot prepare private retirement markers for " + file_io::path_text(parent.path) +
                ". Check write permissions, free space and support for private files, hard links and directory sync, then resume: " + error.what());
        }
        marked = true;
    }
    void matches(std::string const& saved)
    {
        inventory_detail::require(replot_digest(saved), "invalid retirement directory binding");
        selected = native_binding();
        if (selected != saved)
        {
            inventory_detail::require(exists(claims.fd, marker_name),
                "retirement source parent or private claim directory changed. Restore the original directories and resume");
            selected = marker_binding(false); marked = true;
        }
        inventory_detail::require(selected == saved,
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
    Removal(Directories& held, InventoryPlot const& plot, uint64_t source, bool create) :
        path(held.root.path / held.claim_directory / farm_metadata_detail::group_work_directory), slot(replot_claim_name(source))
    {
        auto const name = farm_metadata_detail::group_work_directory;
        if (!create && !exists(held.claims.fd, name)) return;
        directory = private_directory(held.claims.fd, name, create);
        held.select(false);
        std::ostringstream evidence; evidence << held.claim_directory << ' ' << slot << ' ' << held.selected << ' ' << std::quoted(plot.relative_path);
        if (held.marked) evidence << "retirement directory markers v1\n";
        else
        {
            auto identity = directory_identity(directory.fd);
            inventory_detail::require(identity.has_value(), "restore native object-handle access to the original private removal workspace and resume");
            write_replot_native_identity(evidence, *identity);
        }
        inventory_detail::write_identity(evidence, plot.identity);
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
        if (!file_io::inspect_publication_at(directory.fd, name.c_str(), &value)) {
            if (reserved_slot(directory.fd, name, value)) return {};
            return value;
        }
#endif
        inventory_detail::require(errno == ENOENT, "cannot inspect private removal entry"); return {};
    }
    bool matches_marker(std::string const& name, std::string const& marker) const
    {
        auto const entry = inspect(name), token = inspect(marker);
        if (!entry || !token || !file_io::is_regular(token->st_mode) || token->st_size || token->st_nlink != 2 ||
            entry->st_nlink != 2 || !file_io::is_regular(entry->st_mode) || entry->st_size) return false;
        if (file_io::same_file(*entry, *token)) return true;
#ifdef __linux__
        inventory_detail::Handle pin(::openat(directory.fd, marker.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
        return pin.fd >= 0 && file_io::same_file(*token, inventory_detail::stat(pin)) &&
            farm_metadata_detail::PublicationFile(pin.fd, *token).matches_name(directory.fd, name.c_str(), *entry);
#else
        return false;
#endif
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
        if (replace) inventory_detail::require(!::renameat(directory.fd, from.c_str(), directory.fd, to.c_str()), "cannot replace the sealed retirement source");
        else rename_into_private_slot(directory.fd, from, directory.fd, to);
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
    inventory_detail::require(!claim_exists(directories.claims.fd, claim), "retirement claim reappeared before confirming deletion");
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
    auto const claim = replot_claim_path(job, source);
    inventory_detail::require(!claim_exists(origin.handle.fd, claim),
        "A retirement claim exists at " + file_io::path_text(origin.path / file_io::native_path(claim)) +
        " but the saved job has no directory identity for it. Preserve the claim and journal and inspect the saved job with status");
    if (!exists(origin.handle.fd, plot.relative_path)) replot_source_conflict(root, plot, claim, false);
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
    // Probe the actual directories without creating any private names during
    // planning. Missing object handles are provisioned with markers only while
    // the original source is still pinned at its reviewed name.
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
    directories.select(true);
    if (directories.marked)
    {
        // Check the actual receipt hard-link and durability operations while
        // the source is still public, including on unfamiliar filesystems.
        try
        {
            retirement_detail::Removal removal(directories, plot, source, true);
            removal.prepare(directories);
        }
        catch (std::exception const& error)
        {
            throw std::runtime_error("cannot prepare retirement on the source filesystem. Check support for hard links and directory sync, "
                "then resume. To build new plots while retaining the originals, use fill without --replot on a destination with free space: " +
                std::string(error.what()));
        }
    }
    retirement_detail::sync_directory(directories.root.handle.fd, directories.root.path, "private retirement directory entry");
    directories.recheck(); pin.recheck_parent(plot.relative_path);
    inventory_detail::require(!retirement_detail::claim_exists(directories.claims.fd, replot_claim_name(source)), "retirement claim already exists");
    return directories.selected;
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
        retirement_detail::claim_exists(directories.claims.fd, removal.slot);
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
    bool const claimed = retirement_detail::claim_exists(directories.claims.fd, name);
    if (original == claimed) replot_source_conflict(root, plot, relative, original);
    InventorySourcePin pin(root, plot, limits, claimed ? relative : recovering ? plot.relative_path : "", true);
    directories.matches_source_parent(pin.source_parent_fd(), claimed);
    if (!claimed)
    {
        directories.recheck(); pin.recheck_parent(plot.relative_path);
        if (check_replacement) check_replacement();
#ifdef _WIN32
        retirement_detail::rename_claim(pin.source_fd(), directories.claims.fd, name);
#else
        retirement_detail::rename_into_private_slot(pin.source_parent_fd(), pin.source_basename(), directories.claims.fd, name);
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
        retirement_detail::claim_exists(pin.handle.fd, replot_claim_path(job, source))) return false;
    auto const sealed = replot_claim_directory(job) + '/' + farm_metadata_detail::group_work_directory + '/' + replot_claim_name(source);
    if (!retirement_detail::claim_exists(pin.handle.fd, sealed)) return true;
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
    inventory_detail::require(!moved || !retirement_detail::claim_exists(directories.claims.fd, name), "source occupies both private removal names");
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
            retirement_detail::rename_into_private_slot(directories.claims.fd, name, removal.directory.fd, name);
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
    directories.recheck(); pin.recheck_parent(sealed);
    inventory_detail::require(pin.matches_claim(sealed, limits), "sealed source changed before retirement");
    inventory_detail::require(removal.matches_marker(removal.staged, removal.anchor), "private removal marker changed before retirement");
    if (check_replacement) check_replacement();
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
