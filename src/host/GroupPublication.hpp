// The requested name stays stable in checkpoints. Private construction and
// publication share its filesystem and never copy the plot payload.
#pragma once
#include "host/GroupFarmMetadata.hpp"
#include <functional>
#include <map>
#include <stdexcept>
#include <utility>
#ifdef __linux__
#include <sys/xattr.h>
#endif

namespace group_grow::publication
{
namespace fs = std::filesystem;
inline void require(bool value, std::string const& message)
{ if (!value) throw std::runtime_error(message); }

// Manifest preflight also runs before new output directories exist. Their
// nearest existing parent supplies the volume's native component limit.
inline size_t component_limit(fs::path directory)
{
    directory = file_io::absolute_path(directory.empty() ? fs::path(".") : directory);
    for (;;)
    {
#ifdef _WIN32
        HANDLE handle = ::CreateFileW(pos2gpu::private_storage_path(directory, true).c_str(), FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (handle != INVALID_HANDLE_VALUE)
        {
            DWORD limit = 0;
            bool const ok = ::GetVolumeInformationByHandleW(handle, nullptr, 0, nullptr, &limit, nullptr, nullptr, 0);
            ::CloseHandle(handle);
            require(ok && limit, "cannot determine output filename limit");
            return limit;
        }
        file_io::failed();
#else
        errno = 0;
        long const limit = ::pathconf(directory.c_str(), _PC_NAME_MAX);
        if (limit > 0) return size_t(limit);
        if (limit == -1 && !errno) return SIZE_MAX;
#endif
        auto parent = pos2gpu::storage_parent_path(directory);
        require(errno == ENOENT && directory != parent, "cannot determine output filename limit");
        directory = std::move(parent);
    }
}

struct UnreadableLegacyWork : std::runtime_error { using std::runtime_error::runtime_error; };

inline fs::path destination_path(fs::path const& target)
{
    auto const name = file_io::normalized_absolute(target);
    auto const parent = pos2gpu::storage_parent_path(name);
    return parent == name ? file_io::resolved_path(name) : file_io::resolved_path(parent) / name.filename();
}

// Compare an existing directory entry without following a final symlink.
// The parent and the native entry together bind a name to this destination.
inline bool same_entry(fs::path const& left, fs::path const& right)
{
    if (left == right) return true;
    file_io::Stat a{}, b{};
    return !file_io::inspect_link(left, &a) && !file_io::inspect_link(right, &b) &&
        file_io::same_file(a, b) && (file_io::is_directory(a.st_mode) ||
            (file_io::is_regular(a.st_mode) && a.st_nlink == 1));
}
inline constexpr char literal_partial[] = "literal.partial";
inline constexpr std::string_view retired_suffix = ".external.retired-";
inline bool plot_suffix(fs::path const& target)
{
    auto const name = writer_filename(target);
    return name.ends_with(".gplot") || name.ends_with(".plot2");
}

inline bool traditional_sibling(fs::path const& target, std::string_view suffix)
{
    auto const parent = target.parent_path();
    // A fully encoded group can await publication. For arbitrary user names
    // keep new private payloads in the native filename index, where a suffix
    // alone can never turn a user's renamed group into a writer checkpoint.
    if (suffix == ".partial" && !plot_suffix(target)) return false;
    return target.filename().native().size() + suffix.size() <= component_limit(parent) &&
        !farm_metadata_detail::casefold_directory(parent);
}

// Before the per-account index, all working names stayed beside the plot
// when even the longest retired-checkpoint name fit the native directory.
inline bool all_traditional_siblings(fs::path const& target)
{ return traditional_sibling(target, std::string(retired_suffix) + std::string(64, '0')); }

inline fs::path work_directory(fs::path const& target)
{
    auto const legacy = target.parent_path() / farm_metadata_detail::group_work_directory / target.filename();
    file_io::Stat value{};
    if (!file_io::inspect_link(legacy, &value, file_io::FileUse::ordinary)) return legacy;
    int const error = errno;
    if (error == EACCES && !all_traditional_siblings(target)) throw UnreadableLegacyWork("cannot rule out an older private group checkpoint for " +
        file_io::path_text(target) + ". Ask its owner to inspect " + file_io::path_text(legacy.parent_path()));
    require(error == ENOENT || error == EACCES, "cannot rule out an older private group checkpoint for " + file_io::path_text(target) +
        ". Ask its owner to inspect " + file_io::path_text(legacy.parent_path()));
    return target.parent_path() / farm_metadata_detail::group_index_name() / target.filename();
}

// On FAT the mount determines access to plot payloads, including their
// in-progress form. External checkpoints and retired records remain private.
inline bool public_plot_directory(farm::inventory_detail::RootHandle const& parent)
{
#ifdef __linux__
    struct statfs filesystem{};
    if (::fstatfs(parent.handle.fd, &filesystem))
        throw fs::filesystem_error("inspect group workspace filesystem", parent.path, {errno, std::generic_category()});
    auto const type = uint32_t(filesystem.f_type);
    return type == MSDOS_SUPER_MAGIC || type == file_io::exfat_magic;
#elif defined(_WIN32)
    DWORD flags = 0;
    if (!::GetVolumeInformationByHandleW(file_io::handle(parent.handle.fd), nullptr, 0, nullptr, nullptr, &flags, nullptr, 0))
        throw fs::filesystem_error("inspect group workspace permissions", parent.path, {int(::GetLastError()), std::system_category()});
    return !(flags & FILE_PERSISTENT_ACLS);
#else
    (void)parent; return false;
#endif
}
#ifdef _WIN32
// A name index can be readable by every account. On a mapped share its
// server-assigned owner can differ from the local SID in its name.
inline std::vector<unsigned char> bound_index_owner(farm::inventory_detail::RootHandle const& destination,
    HANDLE index, PSID creator = nullptr, farm::inventory_detail::Handle* new_receipt = nullptr)
{
    using namespace farm_metadata_detail;
    file_io::Stat held{};
    FILE_BASIC_INFO basic{};
    require(!file_io::inspect_handle(index, &held, file_io::FileUse::group) && file_io::is_directory(held.st_mode) &&
        ::GetFileInformationByHandleEx(index, FileBasicInfo, &basic, sizeof(basic)) && basic.CreationTime.QuadPart,
        "cannot identify the group filename index");
    auto const account = account_state_directory("group-indexes", creator != nullptr);
    std::ostringstream name;
    name << std::hex << held.st_dev << '-' << held.st_ino << '-' << basic.CreationTime.QuadPart;
    auto const key = name.str();
    auto const path = account / key;
    std::string const prefix = "xchplot2 group filename index 1\n" + key + '\n';
    auto const parent = native_directory_identity(destination.path);
    if (creator) {
        auto const size = ::GetLengthSid(creator);
        std::string const record = prefix + char(size) + std::string(static_cast<char const*>(creator), size) + parent;
        pos2gpu::PlotOutputTemp temporary(path, pos2gpu::OutputAccess::private_record);
        file_io::Stat original{};
        require(!file_io::inspect_fd(::_fileno(temporary.file), &original, file_io::FileUse::ordinary), "cannot identify the new private index record");
        if (publish_new_record(temporary, path, record)) {
            if (new_receipt) {
                auto seen = farm::inventory_detail::windows_open(path, false, true, false, file_io::FileUse::ordinary);
                auto const named = farm::inventory_detail::stat(seen, file_io::FileUse::ordinary);
                require(file_io::same_file(original, named) && named.st_nlink == 1, "new private index record changed during publication");
                pos2gpu::validate_private_file_handle(file_io::handle(seen.fd), false);
                *new_receipt = std::move(seen);
            }
            return {};
        }
    }
    require(!account.empty() && present(path), "this group filename index has no matching private ownership record. "
        "Restore the original plotting account's private state or choose another destination: " + file_io::path_text(destination.path));
    auto const receipt = farm::inventory_detail::windows_open(path, false, false, true, file_io::FileUse::ordinary, true);
    pos2gpu::validate_private_file_handle(file_io::handle(receipt.fd), false);
    file_io::Stat read{};
    auto const record = read_location_record(path, 256 * 1024, &read);
    require(read.st_nlink == 1 && file_io::same_file(read, farm::inventory_detail::stat(receipt, file_io::FileUse::ordinary)),
        "private group filename index record changed during lookup");
    require(record.starts_with(prefix) && record.size() > prefix.size(), "the private ownership record belongs to another group filename index");
    auto const length = static_cast<unsigned char>(record[prefix.size()]);
    auto const identity = prefix.size() + 1 + length;
    require(length >= 8 && length <= SECURITY_MAX_SID_SIZE && identity <= record.size() &&
        same_directory_identity(std::string_view(record).substr(identity), parent), "the private group filename index record does not match this destination");
    std::vector<unsigned char> owner(SECURITY_MAX_SID_SIZE);
    std::memcpy(owner.data(), record.data() + prefix.size() + 1, length);
    require(::IsValidSid(owner.data()) && ::GetLengthSid(owner.data()) == length && (!creator || ::EqualSid(creator, owner.data())),
        "invalid plotting account in the private group filename index record");
    owner.resize(length);
    return owner;
}
inline void validate_name_index(HANDLE index, HANDLE parent, PSID expected)
{
    try {
        pos2gpu::validate_private_file_handle(index, true, true, pos2gpu::OutputAccess::destination, expected);
    } catch (std::system_error const&) { throw; }
    catch (std::runtime_error const&) {
        // Only a private parent can make name lookups by other users unnecessary.
        pos2gpu::validate_private_file_handle(parent, true, false, pos2gpu::OutputAccess::destination, expected);
        pos2gpu::validate_private_file_handle(index, true, false, pos2gpu::OutputAccess::destination, expected);
    }
}
inline void create_bound_index(farm::inventory_detail::RootHandle const& destination, fs::path const& final, PSID creator)
{
    using namespace farm_metadata_detail;
    pos2gpu::PrivateFileSecurity security(true, true);
    fs::path staged;
    for (unsigned attempt = 0;; ++attempt) {
        staged = pos2gpu::private_storage_path(destination.path / (std::string(group_index_staging_prefix) + state_nonce().substr(0, 6)), true);
        if (::CreateDirectoryW(staged.c_str(), &security.attributes)) break;
        auto const error = ::GetLastError();
        if (error != ERROR_ALREADY_EXISTS || attempt == 15)
            throw fs::filesystem_error("create staged group filename index", staged, {int(error), std::system_category()});
    }
    HANDLE const file = ::CreateFileW(staged.c_str(), GENERIC_READ | DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        throw fs::filesystem_error("pin the staged group filename index", staged, {int(::GetLastError()), std::system_category()});
    struct Close {
        HANDLE file; bool discard = false;
        ~Close() {
            if (discard) {
                FILE_DISPOSITION_INFO remove{TRUE};
                (void)::SetFileInformationByHandle(file, FileDispositionInfo, &remove, sizeof(remove));
            }
            ::CloseHandle(file);
        }
    } close{file};
    validate_name_index(file, file_io::handle(destination.handle.fd), creator);
    require(pos2gpu::private_directory_empty(staged), "new group filename index is already occupied");
    close.discard = true;
    farm::inventory_detail::Handle new_receipt;
    (void)bound_index_owner(destination, file, creator, &new_receipt);
    auto const& name = final.native();
    std::vector<unsigned char> buffer(sizeof(FILE_RENAME_INFO) + name.size() * sizeof(wchar_t));
    auto* rename = reinterpret_cast<FILE_RENAME_INFO*>(buffer.data());
    rename->FileNameLength = DWORD(name.size() * sizeof(wchar_t));
    std::memcpy(rename->FileName, name.data(), rename->FileNameLength);
    if (::SetFileInformationByHandle(file, FileRenameInfo, rename, DWORD(buffer.size()))) close.discard = false;
    else {
        auto const error = ::GetLastError();
        if (error != ERROR_ALREADY_EXISTS && error != ERROR_FILE_EXISTS &&
            (error != ERROR_ACCESS_DENIED || !present(final, file_io::FileUse::ordinary)))
            throw fs::filesystem_error("publish group filename index", staged, final, {int(error), std::system_category()});
        if (new_receipt.fd >= 0) {
            FILE_DISPOSITION_INFO remove{TRUE};
            if (!::SetFileInformationByHandle(file_io::handle(new_receipt.fd), FileDispositionInfo, &remove, sizeof(remove)))
                throw std::system_error(int(::GetLastError()), std::system_category(), "discard unused group index ownership record");
        }
    }
}
#endif
inline std::optional<farm::inventory_detail::RootHandle> private_child(farm::inventory_detail::RootHandle const& owner,
    fs::path const& name, bool create, bool* created = nullptr, bool payload = false, [[maybe_unused]] std::span<unsigned char> payload_owner = {})
{
    using namespace farm_metadata_detail;
    auto const path = owner.path / name;
    if (!create && !present(path)) return {};
    bool destination_payload = payload && public_plot_directory(owner);
#ifdef _WIN32
    if (payload && !payload_owner.empty()) destination_payload = true;
#endif
    if (create) {
        bool made;
#ifdef _WIN32
        if (destination_payload) {
            std::optional<pos2gpu::PrivateFileSecurity> security;
            if (!payload_owner.empty()) security.emplace(false, true);
            made = ::CreateDirectoryW(pos2gpu::private_storage_path(path, true).c_str(), security ? &security->attributes : nullptr);
            require(made || ::GetLastError() == ERROR_ALREADY_EXISTS, "cannot create destination plot key");
            require(!file_io::flush(owner.handle.fd), "cannot sync destination plot key");
        } else
#endif
        made = create_directory(owner, file_io::path_text(name));
        if (created) *created = made;
    }
    farm::inventory_detail::RootHandle result(pos2gpu::private_storage_path(path, true));
    if (destination_payload) {
        require(farm::inventory_detail::stat(owner.handle).st_dev == farm::inventory_detail::stat(result.handle).st_dev,
            "group plot key must remain on its destination filesystem");
#ifdef _WIN32
        if (!payload_owner.empty()) pos2gpu::validate_private_file_handle(file_io::handle(result.handle.fd), true, false,
            pos2gpu::OutputAccess::destination, payload_owner.data());
#endif
    } else private_directory(owner, result);
    return result;
}

// Each account publishes an index of its requested names. Private records
// retain owner-only access even when the volume controls plot permissions.
inline farm::inventory_detail::RootHandle open_index(farm::inventory_detail::RootHandle const& destination, bool create,
    [[maybe_unused]] std::vector<unsigned char>& payload_owner)
{
    auto const name = farm_metadata_detail::group_index_name();
    auto const path = pos2gpu::private_storage_path(destination.path / name, true);
    auto const parent = farm::inventory_detail::stat(destination.handle);
    bool const volume_access = public_plot_directory(destination);
#ifdef _WIN32
    std::optional<pos2gpu::DestinationStorageOwner> storage;
    if (!volume_access) storage.emplace(destination.path, create);
    bool const different_owner = storage && storage->sid() && !::EqualSid(storage->sid(), pos2gpu::PrivateFileSecurity().sid());
#else
    // Some mounts enforce one owner and permission mask for every directory.
    // A private index is sufficient when its destination is itself private.
    bool const private_destination = parent.st_uid == ::geteuid() && !(parent.st_mode & 0077);
#endif
    if (create && !farm_metadata_detail::present(path)) {
#ifdef _WIN32
        if (volume_access)
            require(::CreateDirectoryW(path.c_str(), nullptr) || ::GetLastError() == ERROR_ALREADY_EXISTS, "cannot create group filename index");
        else if (different_owner) create_bound_index(destination, path, storage->sid());
        else
        {
            pos2gpu::PrivateFileSecurity security(true);
            require(::CreateDirectoryW(path.c_str(), &security.attributes) || ::GetLastError() == ERROR_ALREADY_EXISTS, "cannot create group filename index");
        }
#else
        // The caller's umask may remove search permission. Publish only a
        // completely initialized index so concurrent readers can look up names.
        auto pattern = file_io::path_text(destination.path / (std::string(farm_metadata_detail::group_index_staging_prefix) + "XXXXXX"));
        require(::mkdtemp(pattern.data()), "cannot create group filename index");
        farm::inventory_detail::RootHandle staged(pattern);
        auto const held = farm::inventory_detail::stat(staged.handle);
        bool synced = false;
        auto discard = [&] {
            file_io::Stat current{};
            return (synced || !file_io::flush(staged.handle.fd)) && !file_io::inspect_link(pattern, &current) && file_io::same_file(held, current) &&
                !file_io::remove_directory(pattern);
        };
        try {
            if (!volume_access) farm_metadata_detail::private_directory(destination, staged);
            if (!volume_access && ::fchmod(staged.handle.fd, 0755))
                require(private_destination && (errno == EPERM || errno == EOPNOTSUPP), "cannot make group filename index searchable");
            if (file_io::flush(staged.handle.fd))
                throw fs::filesystem_error("sync staged group filename index", staged.path, {errno, std::generic_category()});
            synced = true;
            if (file_io::rename_file(fs::path(pattern), path, false)) {
                int const error = errno;
                if (error == ENOTSUP || error == ENOSYS || error == EINVAL)
                {
                    // The staged index is empty. mkdir publishes an exclusive
                    // empty name even on volumes without no-replace rename.
                    // A concurrent lookup denied by umask stops and can retry.
                    if (!::mkdirat(destination.handle.fd, name.c_str(), 0755)) {
                        farm::inventory_detail::Handle fresh(::openat(destination.handle.fd, name.c_str(), O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC | O_RDONLY));
                        if (!volume_access) {
                            auto const native = farm::inventory_detail::stat(fresh);
                            require(native.st_uid == ::geteuid() && native.st_dev == parent.st_dev, "new group filename index changed");
                            require(!::fchmod(fresh.fd, 0755) || (private_destination && (errno == EPERM || errno == ENOTSUP)), "cannot make group filename index searchable");
                        }
                        require(!file_io::flush(fresh.fd), "cannot sync group filename index");
                    } else require(errno == EEXIST, "cannot create group filename index");
                } else require(error == EEXIST, "cannot publish group filename index");
                require(discard(), "cannot remove unused group filename index");
            }
        } catch (...) { (void)discard(); throw; }
#endif
    }
    farm::inventory_detail::RootHandle index(path);
    auto const held = farm::inventory_detail::stat(index.handle);
    require(held.st_dev == parent.st_dev,
        "group filename index must remain on its destination filesystem");
#ifdef _WIN32
    if (!volume_access) {
        bool local_index = false;
        if (!different_owner) try {
            validate_name_index(file_io::handle(index.handle.fd), file_io::handle(destination.handle.fd), nullptr);
            local_index = true;
        } catch (std::system_error const&) { throw; }
        catch (std::runtime_error const&) { if (!storage->remote || storage->sid()) throw; }
        if (!local_index) {
            auto bound = bound_index_owner(destination, file_io::handle(index.handle.fd));
            require(!storage->sid() || ::EqualSid(storage->sid(), bound.data()), "the connected storage account differs from the group filename index owner");
            validate_name_index(file_io::handle(index.handle.fd), file_io::handle(destination.handle.fd), bound.data());
            payload_owner = std::move(bound);
        }
    }
#else
    require(volume_access || (held.st_uid == ::geteuid() && ((held.st_mode & 0777) == 0755 ||
        (private_destination && (held.st_mode & 0777) == 0700))),
        "group filename index must be owned by this user and searchable in a shared destination");
#endif
    if (create) require(!file_io::flush(destination.handle.fd), "cannot sync group filename index");
    return index;
}

// Manifest name comparison can share one discovery pass per destination.
// Creating a claim and opening a writer always recheck the live directory.
using ManifestIndexes = std::map<fs::path, std::vector<fs::path>>;
inline void check_other_indexes(fs::path const& target, fs::path const& selected, ManifestIndexes* manifest = nullptr)
{
    auto const parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
    if (!farm_metadata_detail::present(parent, file_io::FileUse::ordinary)) return;
    auto check = [&](fs::path const& index) {
        if (same_entry(index, selected)) return;
        auto const key = index / target.filename();
        file_io::Stat info{};
        auto const result = file_io::inspect_link(key, &info, file_io::FileUse::ordinary);
        require(result && (errno == ENOENT || (errno == EACCES && index.filename() == farm_metadata_detail::group_work_directory &&
            all_traditional_siblings(target))),
            "another group workspace may own this output: " + file_io::path_text(key));
    };
    auto list = [&](auto&& visit) {
        pos2gpu::for_each_private_entry(parent, [&](fs::path const& name) {
            auto const index = parent / name;
            if (farm_metadata_detail::group_work_kind(index, true) == farm_metadata_detail::GroupWork::index) visit(index);
        });
    };
    if (!manifest) { list(check); return; }
    auto [at, fresh] = manifest->try_emplace(parent);
    if (fresh) list([&](fs::path const& index) { at->second.push_back(index); });
    for (auto const& index : at->second) check(index);
}

// Open each private component without following links. Use the original
// filename as a directory key so aliases follow the destination filesystem's
// own lookup rules even when the final file is absent.
inline std::optional<farm::inventory_detail::RootHandle> pin_work_directory(fs::path const& target, bool create,
    ManifestIndexes* manifest = nullptr, bool payload = false)
{
    using namespace farm_metadata_detail;
    auto const work = work_directory(target);
    check_other_indexes(target, work.parent_path(), create ? nullptr : manifest);
    if (!create && !present(work, file_io::FileUse::ordinary)) return {};
    auto parent = target.parent_path();
    if (parent.empty()) parent = ".";
    farm::inventory_detail::RootHandle destination(pos2gpu::private_storage_path(file_io::resolved_path(parent), true));
    if (work.parent_path().filename() == group_work_directory) {
        // Continue a saved operation in its original private layout.
        auto root = private_child(destination, group_work_directory, false);
        require(root.has_value(), "older group workspace disappeared");
        return private_child(*root, target.filename(), false);
    }
    std::vector<unsigned char> owner;
    auto index = open_index(destination, create, owner);
    bool made = false;
    auto key = private_child(index, target.filename(), create, &made, payload || !create, owner);
    if (create) try {
        // Publish our name before checking again. Two accounts racing on
        // the same native name cannot both pass this second inspection.
        check_other_indexes(target, work.parent_path());
    } catch (...) {
        if (made) {
            auto const held = farm::inventory_detail::stat(key->handle);
            bool const synced = !file_io::flush(key->handle.fd);
            key.reset(); // Release the Windows no-delete pins before removal.
            file_io::Stat current{};
            if (synced && !file_io::inspect_link(work, &current) && file_io::same_file(held, current) &&
                !file_io::remove_directory(work))
                (void)file_io::flush(index.handle.fd);
        }
        throw;
    }
    return key;
}

inline void require_private_checkpoint_directory(farm::inventory_detail::RootHandle const& key)
{
#ifndef _WIN32
    if (!public_plot_directory(key)) return;
#endif
    farm::inventory_detail::RootHandle index(key.path.parent_path());
    farm_metadata_detail::private_directory(index, key);
}
inline bool remove_empty_directory(fs::path const& path, bool synced = false)
{
#ifndef _WIN32
    if (!synced) {
        file_io::Stat held{}, named{};
        try { file_io::sync_directory(path, "released group directory", file_io::no_follow, &held); }
        catch (fs::filesystem_error const& error) {
            if (error.code() == std::errc::no_such_file_or_directory) return false;
            throw;
        }
        if (file_io::inspect_link(path, &named)) {
            if (errno == ENOENT) return false;
            throw fs::filesystem_error("inspect released group directory", path, {errno, std::generic_category()});
        }
        require(file_io::same_file(held, named), "group directory changed before removal");
    }
#endif
    if (!file_io::remove_directory(path)) return true;
    if (errno != ENOTEMPTY && errno != EEXIST && errno != ENOENT)
        throw fs::filesystem_error("release group directory", path, {errno, std::generic_category()});
    return false;
}

// Withdraw only an empty, owner-validated claim. A live external checkpoint,
// a retained receipt or a newly opened partial keeps the native name reserved.
inline void release_empty_key(std::optional<farm::inventory_detail::RootHandle>& pin, file_io::Stat const& held, bool synced)
{
    auto const path = pin->path;
    auto const root = path.parent_path();
    bool const legacy = root.filename() == farm_metadata_detail::group_work_directory;
    if (legacy && remove_empty_directory(path / "retired")) {
        file_io::sync_directory(path, "group retirement directory");
        synced = true;
    }
#ifndef _WIN32
    if (!synced)
        file_io::sync_and_close(std::exchange(pin->handle.fd, -1), path, "group filename claim");
#endif
    pin.reset(); // Release the Windows no-delete pins before removal.
    file_io::Stat current{};
    if (file_io::inspect_link(path, &current) && errno == ENOENT) return;
    require(file_io::same_file(held, current), "group filename claim changed before cleanup");
    if (remove_empty_directory(path, true)) file_io::sync_directory(root, "group filename index");
}

// Return true if the public directory barrier is covered before releasing a private key.
inline bool sync_private_parent(fs::path const& target, ManifestIndexes* manifest = nullptr, bool public_parent_synced = false)
{
    if (traditional_sibling(target, ".partial") &&
        !farm_metadata_detail::present(target.parent_path() / farm_metadata_detail::group_index_name() / target.filename(),
            file_io::FileUse::ordinary)) return false;
    if (auto pin = pin_work_directory(target, false, manifest))
    {
        auto const held = farm::inventory_detail::stat(pin->handle);
        file_io::sync_and_close(std::exchange(pin->handle.fd, -1), pin->path, "private group publication directory");
        file_io::Stat current{};
        require(!file_io::inspect_link(pin->path, &current) && file_io::same_file(held, current),
            "private group publication directory changed: " + file_io::path_text(pin->path));
        if (!file_io::inspect_link(target, &current) && file_io::is_regular(current.st_mode)) {
            if (!public_parent_synced)
                file_io::sync_directory(target.has_parent_path() ? target.parent_path() : fs::path("."), "group publication directory");
            release_empty_key(pin, held, true);
            return true;
        }
    }
    return false;
}
inline void sync_group_parents(fs::path const& target, bool public_parent_synced = false)
{
    if (!sync_private_parent(target, nullptr, public_parent_synced) && !public_parent_synced)
        file_io::sync_directory(target.has_parent_path() ? target.parent_path() : fs::path("."), "group publication directory");
}

// ASCII characters retain their order under Unicode decomposition and case
// folding. A literal ASCII mismatch at either end, or an ASCII subsequence
// that cannot fit an all-ASCII name, rules out an unrelated legacy file.
inline bool possible_case_alias(std::string_view a, std::string_view b)
{
    auto fold = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : int(c); };
    auto ascii = [](unsigned char c) { return c < 128; };
    while (!a.empty() && !b.empty() && ascii(a.front()) && ascii(b.front()))
    {
        if (fold(a.front()) != fold(b.front())) return false;
        a.remove_prefix(1); b.remove_prefix(1);
    }
    while (!a.empty() && !b.empty() && ascii(a.back()) && ascii(b.back()))
    {
        if (fold(a.back()) != fold(b.back())) return false;
        a.remove_suffix(1); b.remove_suffix(1);
    }
    if (!std::all_of(b.begin(), b.end(), ascii)) std::swap(a, b);
    if (!std::all_of(b.begin(), b.end(), ascii)) return true;
    for (unsigned char c : a) if (ascii(c))
    {
        auto at = std::find_if(b.begin(), b.end(), [&](unsigned char d) { return fold(c) == fold(d); });
        if (at == b.end()) return false;
        b.remove_prefix(size_t(at - b.begin()) + 1);
    }
    return !a.empty() || b.empty();
}
// A short operator file can share the traditional .partial spelling. Only
// distinguish it when the other pinned regular file really is a PoS2 group
// and the short file does not even begin with the group signature. Empty
// probes and plausible or damaged group headers remain with their writer.
inline bool unrelated_short_sibling(fs::path const& group, file_io::Stat const& saved_group,
    fs::path const& sibling, file_io::Stat const& saved_sibling, file_io::FileUse use = file_io::FileUse::group,
    bool indexed_payload = false)
{
    constexpr std::string_view magic = "PoS2";
    constexpr size_t header_bytes = 51; // Fixed on-disk PoS2 group header.
    if (!file_io::is_regular(saved_group.st_mode) || (saved_group.st_nlink != 1 && !(indexed_payload && saved_group.st_nlink == 2)) ||
        saved_group.st_size < file_io::Offset(header_bytes) ||
        !file_io::is_regular(saved_sibling.st_mode) || saved_sibling.st_nlink != 1 || saved_sibling.st_size <= 0 ||
        saved_sibling.st_size >= file_io::Offset(header_bytes)) return false;
    auto signature = [&](fs::path const& path, file_io::Stat const& saved, [[maybe_unused]] bool payload) -> std::optional<bool> {
        farm::inventory_detail::RootHandle parent(path.has_parent_path() ? path.parent_path() : fs::path("."), use);
#ifdef _WIN32
        // The construction engine already holds the payload open for writing.
        // Pin its name against renames and repeat the signature read below.
        // The unrelated sibling still denies writers for the whole observation.
        auto const name = farm::inventory_detail::relative(file_io::path_text(path.filename()));
        auto const handle = farm::inventory_detail::windows_open(parent.path / name, false, false, false, use, payload);
#else
        farm::inventory_detail::SourceHandle file(parent, file_io::path_text(path.filename()), false, false, use);
        auto const& handle = file.handle;
#endif
        auto const held = farm::inventory_detail::stat(handle, use);
        if (!file_io::same_file(held, saved) || held.st_size != saved.st_size || held.st_nlink != saved.st_nlink) return {};
        std::array<char, magic.size()> prefix{};
        auto const size = size_t(std::min<file_io::Offset>(held.st_size, prefix.size()));
        size_t done = 0;
        while (done < size)
        {
            auto const n = file_io::read_at(handle.fd, prefix.data() + done, size - done, done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return {};
            done += size_t(n);
        }
        file_io::Stat current{};
        if (file_io::inspect_link(path, &current, use) || !file_io::same_file(held, current) ||
            current.st_size != held.st_size || current.st_nlink != held.st_nlink) return {};
#ifdef _WIN32
        if (payload)
        {
            std::array<char, magic.size()> confirmed{};
            if (file_io::read_at(handle.fd, confirmed.data(), size, 0) != file_io::Count(size) || confirmed != prefix) return {};
        }
#endif
        return magic.starts_with(std::string_view(prefix.data(), size));
    };
    return signature(group, saved_group, true) == true && signature(sibling, saved_sibling, false) == false;
}
inline std::optional<std::string> existing_sibling(fs::path const& target, std::string_view suffix,
    std::string_view private_name, file_io::Stat& info, file_io::FileUse use = file_io::FileUse::group,
    ManifestIndexes* manifest = nullptr)
{
    auto ordinary = file_io::path_text(target) + std::string(suffix);
    int old = file_io::inspect_link(ordinary, &info, use);
    auto const old_error = old ? errno : 0;
    bool too_long = old_error == ENAMETOOLONG;
#ifdef _WIN32
    // NTFS may report file-not-found or invalid-name for this lookup.
    if (old && target.filename().native().size() + suffix.size() > 255) too_long = true;
#endif
    require(!old || old_error == ENOENT || too_long, "cannot inspect group working file: " + ordinary);
    if (suffix == ".partial" && plot_suffix(target))
    {
        // A public name resembling an automatic publication can have been
        // chosen by its owner. Its private payload retains that choice across
        // retries. Probe the exact current-account name before opening any
        // protected directory, including on filesystems with wide file IDs.
        for (auto const& index : {farm_metadata_detail::group_index_name(), std::string(farm_metadata_detail::group_work_directory)})
        {
            auto const root = target.parent_path() / index, key = root / target.filename();
            file_io::Stat saved{};
            if (!file_io::inspect_link(key, &saved, file_io::FileUse::ordinary))
            {
                auto const literal = key / literal_partial, automatic = key / "group.partial";
                bool const keep = farm_metadata_detail::present(literal, file_io::FileUse::ordinary);
                bool const standard = farm_metadata_detail::present(automatic, file_io::FileUse::ordinary);
                if (!keep && !standard) continue;
                auto pin = pin_work_directory(target, false, manifest);
                require(pin && same_entry(pin->path, key), "group publication belongs to another private name");
                require(!(keep && standard), "conflicting group working files; preserve both and resolve the conflict before resuming");
                auto const& payload = keep ? literal : automatic;
                auto const adjacent = info;
                require(!file_io::inspect_link(payload, &info, use) && file_io::is_regular(info.st_mode),
                    "private group publication changed before it could be opened");
                require(old || unrelated_short_sibling(payload, info, file_io::native_path(ordinary), adjacent, use, true),
                    "conflicting group working files; preserve both and resolve the conflict before resuming");
                return file_io::path_text(payload);
            }
            if (errno == ENOENT || errno == ENOTDIR) continue;
            if (errno == EACCES && index == farm_metadata_detail::group_work_directory && all_traditional_siblings(target)) continue;
            throw UnreadableLegacyWork("cannot inspect private group publication at " + file_io::path_text(key));
        }
    }
    // A short sibling on a case-sensitive directory never uses the private
    // namespace, which can belong to another user in a shared destination.
    if (!too_long && traditional_sibling(target, suffix))
        return old ? std::nullopt : std::optional(ordinary);
    auto const key = pin_work_directory(target, false, manifest);
#ifdef __linux__
    // A different spelling on a case-folded volume may exceed NAME_MAX
    // even though a traditional checkpoint of the original spelling fits.
    // Its filename was never recorded in a native key by the old writer.
    if (too_long && farm_metadata_detail::casefold_directory(target.parent_path()))
    {
        auto const parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
        auto const alias = ordinary;
        std::string ambiguous;
        pos2gpu::for_each_private_entry(parent, [&](fs::path const& name) {
            if (!old) return;
            auto const entry = file_io::path_text(name);
            if (!entry.ends_with(suffix)) return;
            auto const stem = entry.substr(0, entry.size() - suffix.size());
            if (!possible_case_alias(file_io::path_text(target.filename()), stem)) return;
            auto const candidate = parent / name;
            if (key)
            {
                // The private target directory gives both spellings a native
                // name to compare, even while the final output is hidden.
                file_io::Stat other{};
                if (file_io::inspect_link(key->path.parent_path() / file_io::native_path(stem), &other)) {
                    require(errno == ENOENT, "cannot inspect private group filename binding");
                    return;
                }
                if (!file_io::same_file(farm::inventory_detail::stat(key->handle), other)) return;
            }
            else
            {
                // Pin the existing spelling before asking the filesystem if
                // it can resolve the alternate spelling to the same entry.
                farm::inventory_detail::Handle saved(::open(candidate.c_str(), O_PATH | O_CLOEXEC | O_NOFOLLOW));
                file_io::Stat held{}, named{};
                require(saved.fd >= 0 && !file_io::inspect_fd(saved.fd, &held), "cannot inspect older group checkpoint");
                if (file_io::inspect_link(alias, &named) || !file_io::same_file(held, named)) {
                    ambiguous = entry;
                    return;
                }
            }
            require(!file_io::inspect_link(candidate, &info, use), "older group checkpoint changed during lookup");
            old = 0;
            ordinary = file_io::path_text(candidate);
        });
        require(!old || ambiguous.empty(),
            "use the original filename to resume a possible older group checkpoint on this case-folded filesystem: " + ambiguous);
    }
#endif
    if (!key) return old ? std::nullopt : std::optional(ordinary);
    auto const work = work_directory(target) / private_name;
    file_io::Stat nested{};
    if (!file_io::inspect_link(work, &nested, use))
    {
        if (private_name != "group.partial") require_private_checkpoint_directory(*key);
        require(old || (private_name == "group.partial" &&
            unrelated_short_sibling(work, nested, file_io::native_path(ordinary), info, use, true)),
            "conflicting group working files; preserve both and resolve the conflict before resuming");
        info = nested;
        return file_io::path_text(work);
    }
    require(errno == ENOENT || errno == ENOTDIR, "cannot inspect private group output: " + file_io::path_text(work));
    if (!old) return ordinary;
    return {};
}

inline std::string sibling(fs::path const& target, std::string_view suffix, std::string_view private_name,
    bool create = false, file_io::FileUse use = file_io::FileUse::group, ManifestIndexes* manifest = nullptr)
{
    file_io::Stat info{};
    if (auto found = existing_sibling(target, suffix, private_name, info, use, create ? nullptr : manifest)) return *found;
    if (traditional_sibling(target, suffix))
        return file_io::path_text(target) + std::string(suffix);
    if (create) (void)pin_work_directory(target, true, nullptr, private_name == "group.partial");
    return file_io::path_text(work_directory(target) / private_name);
}
// An ordinary manifest can reserve the public names of an already visible
// file before determining whether its contents qualify for read-only resume.
// Its private paths are reserved namespaces. Every row that needs a writer
// must still rule out a hidden legacy checkpoint before plotting.
inline std::string reserved_sibling(fs::path const& target, std::string_view suffix, std::string_view private_name,
    file_io::FileUse use, ManifestIndexes& manifest)
{
    try { return sibling(target, suffix, private_name, false, use, &manifest); }
    catch (UnreadableLegacyWork const&) {
        file_io::Stat info{};
        if (use != file_io::FileUse::ordinary || file_io::inspect_link(target, &info, use) ||
            !file_io::is_regular(info.st_mode)) throw;
        check_other_indexes(target, target.parent_path() / farm_metadata_detail::group_work_directory, &manifest);
        return file_io::path_text(target) + std::string(suffix);
    }
}
template<class Path> std::string partial(Path const& value, bool create = false)
{ return sibling(file_io::native_path(value), ".partial", "group.partial", create); }
template<class Path> std::string external(Path const& value, bool create = false)
{ return sibling(file_io::native_path(value), ".external", "external", create); }
inline std::string retired(fs::path const& target, std::string const& token, bool create = false)
{
    require(replot_digest(token), "invalid external retirement token");
    size_t const limit = component_limit(target.parent_path());
    // Keep the entire ownership token even on a volume with short names.
    fs::path relative = "retired";
    for (size_t offset = 0; offset < token.size(); offset += limit)
        relative /= token.substr(offset, limit);
    auto const suffix = std::string(retired_suffix) + token;
    file_io::Stat info{};
    auto found = existing_sibling(target, suffix, file_io::path_text(relative), info);
    if (traditional_sibling(target, suffix)) return found ? *found : file_io::path_text(target) + suffix;
    auto const nested = work_directory(target) / relative;
    if (found && file_io::native_path(*found) != nested) return *found;
    if (!found && !create) return file_io::path_text(nested);
    auto pin = pin_work_directory(target, create);
    for (auto const& name : relative.parent_path()) {
        if (!pin) break;
        pin = private_child(*pin, name, create);
    }
    require(!found || pin.has_value(), "private retirement directory changed during lookup");
    return file_io::path_text(nested);
}
inline bool retired_holder(fs::path const& target, fs::path const& holder)
{
    std::string token;
    if (same_entry(file_io::resolved_path(holder.parent_path()), file_io::resolved_path(target.parent_path())))
    {
        auto const name = file_io::path_text(holder.filename());
        auto const suffix = name.rfind(retired_suffix);
        if (suffix == name.npos) return false;
        token = name.substr(suffix + retired_suffix.size());
    }
    else
    {
        auto parent = holder;
        while (parent.has_filename() && token.size() < 64) {
            token = file_io::path_text(parent.filename()) + token;
            parent = parent.parent_path();
        }
        if (!same_entry(work_directory(target) / "retired", parent)) return false;
    }
    return replot_digest(token) && same_entry(file_io::native_path(retired(target, token)), holder);
}

// Present the same logical group names to rollover, migration, and external
// recovery scans. Only their data/metadata I/O uses the physical pathname.
template<class Select, class Visit> void for_each_entry(fs::path const& directory, Select select, Visit visit,
    fs::path const& single = {}, bool include_others = false)
{
    pos2gpu::for_each_private_entry(directory, [&](fs::path const& name) {
        auto const entry = directory / name;
        auto const kind = farm_metadata_detail::group_work_kind(entry, true);
        if (kind == farm_metadata_detail::GroupWork::staging || kind == farm_metadata_detail::GroupWork::retirement) return;
        if (kind != farm_metadata_detail::GroupWork::index) { visit(entry, entry); return; }
        auto scan = [&](fs::path const& key) {
            auto const target = directory / key;
            if ((single.empty() || !same_entry(entry / key, entry / single.filename())) && !select(target)) return;
            if (auto pin = pin_work_directory(target, false))
            {
                require(same_entry(pin->path.parent_path(), entry), "conflicting private group workspace");
                pos2gpu::for_each_private_entry(pin->path, [&](fs::path const& child) {
                    auto const part = file_io::path_text(child);
                    if (part == "external" || part == "retired") require_private_checkpoint_directory(*pin);
                    auto logical = target;
                    if (part == "group.partial" || part == literal_partial) logical += ".partial";
                    else if (part == "external") logical += ".external";
                    else if (part == "retired")
                    {
                        auto collect = [&](auto&& self, farm::inventory_detail::RootHandle const& owner, fs::path const& physical, std::string const& prefix) -> void {
                            pos2gpu::for_each_private_entry(owner.path, [&](fs::path const& segment) {
                                auto const bytes = file_io::path_text(segment), token = prefix + bytes;
                                require(token.size() <= 64 && bytes.find_first_not_of("0123456789abcdef") == bytes.npos,
                                    "unrecognized external retirement token in private group working directory");
                                auto const next = physical / segment;
                                if (token.size() == 64) visit(file_io::native_path(file_io::path_text(target) + std::string(retired_suffix) + token), next);
                                else if (auto child_pin = private_child(owner, segment, false)) self(self, *child_pin, next, token);
                            });
                        };
                        if (auto retired_pin = private_child(*pin, child, false)) collect(collect, *retired_pin, entry / key / child, {});
                        return;
                    }
                    else throw std::runtime_error("unrecognized file in private group working directory");
                    visit(logical, entry / key / child);
                });
            }
        };
        if (!single.empty() && !include_others) {
            // A short bytewise target cannot have any private working entry.
            // Otherwise ask the filesystem about this exact name, including
            // aliases, without opening another user's workspace.
            if (all_traditional_siblings(single)) return;
            if (farm_metadata_detail::present(entry / single.filename(), file_io::FileUse::ordinary)) scan(single.filename());
            return;
        }
        farm::inventory_detail::RootHandle root(pos2gpu::private_storage_path(file_io::resolved_path(directory), true));
        farm::inventory_detail::RootHandle index(pos2gpu::private_storage_path(root.path / name, true));
        if (same_entry(entry, directory / farm_metadata_detail::group_work_directory))
            farm_metadata_detail::private_directory(root, index);
        pos2gpu::for_each_private_entry(index.path, scan);
    });
}

template<class Path> std::string path(Path const& value)
{
    auto const& target = file_io::native_path(value);
    auto const name = file_io::path_text(target);
    file_io::Stat staged{}, final{};
    auto const private_name = existing_sibling(target, ".partial", "group.partial", staged);
    if (!private_name) return name;
    auto const absent = file_io::inspect_link(name, &final);
    if (!absent && *private_name == name + ".partial" && unrelated_short_sibling(target, final, file_io::native_path(*private_name), staged))
        return name;
    require(absent && errno == ENOENT,
        "both the group output and its .partial file exist; resume the original writer to finish an interrupted move, or preserve both files and resolve the conflict");
    return *private_name;
}
template<class Path> bool pending(Path const& value)
{ return path(value) != file_io::path_text(file_io::native_path(value)); }
template<class Path> bool exists(Path const& value)
{
    file_io::Stat info{};
    int const status = file_io::inspect_link(path(value), &info);
    require(!status || errno == ENOENT, "cannot inspect group output");
    return !status;
}

// Keep the syscall-style error contract for cleanup paths, including destructors.
template<class Path> int inspect(Path const& value, file_io::Stat* out) noexcept
{
    try { return file_io::inspect_link(path(value), out); }
    catch (...) { errno = EINVAL; return -1; }
}
template<class Path> int remove(Path const& value) noexcept
{
    try {
        auto const& target = file_io::native_path(value);
        auto const name = file_io::native_path(path(value));
        if (file_io::unlink_file(name)) return -1;
        if (name.parent_path() != target.parent_path()) {
            if (auto pin = pin_work_directory(target, false)) {
                if (file_io::flush(pin->handle.fd))
                    throw fs::filesystem_error("sync discarded private group output", pin->path, {errno, std::generic_category()});
                release_empty_key(pin, farm::inventory_detail::stat(pin->handle), true);
            }
        }
        return 0;
    }
    catch (fs::filesystem_error const& error) { errno = error.code().value(); return -1; }
    catch (...) { errno = EINVAL; return -1; }
}
#ifdef __linux__
// An interrupted link/unlink move leaves two names for the same file. The
// inode receipt binds its direction to both pinned directory entries. Other
// hard links, including an unmarked pair at these exact paths, are conflicts.
namespace linked_move
{
inline constexpr char attribute[] = "user.xchplot2.group-move";
using farm::inventory_detail::Handle;
using farm_metadata_detail::PublicationFile;
inline file_io::Stat current_file(Handle const& file)
{
    file_io::Stat info{};
    require(!file_io::inspect_publication_fd(file.fd, &info), "cannot inspect the current group publication handle");
    return info;
}
inline Handle lock_mergerfs_name(int directory, char const* name, PublicationFile const& expected, bool writable)
{
    Handle guard(::openat(directory, name, (writable ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    require(guard.fd >= 0 && expected.matches_fd(guard.fd, current_file(guard)) &&
        !file_io::lock_file(guard.fd, file_io::lock_exclusive | file_io::lock_nonblocking),
        "the other mergerfs publication name changed or is already in use; preserve both names and resume");
    return guard;
}
struct Entry
{
    fs::path path;
    Handle directory;
    file_io::Stat owner;
    explicit Entry(fs::path name) : path(std::move(name)),
        directory(::open(path.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)),
        owner(farm::inventory_detail::stat(directory)) {}
    std::optional<file_io::Stat> inspect() const
    {
        file_io::Stat info{};
        if (!file_io::inspect_publication_at(directory.fd, path.filename().c_str(), &info)) return info;
        if (errno == ENOENT) return {};
        throw fs::filesystem_error("inspect group move entry", path, {errno, std::generic_category()});
    }
    void check() const
    {
        file_io::Stat named{};
        require(!file_io::inspect_link(path.parent_path(), &named) && file_io::same_file(owner, named),
            "group publication directory changed: " + file_io::path_text(path.parent_path()));
    }
    std::string identity(fs::path const& branch = {}) const
    {
        check();
        // The default mergerfs inode calculation hashes directory paths. A
        // native pin follows the file's particular parent through a rename.
        auto backing = branch.empty() ? std::nullopt : pin_mergerfs_directory(directory.fd, branch);
        auto const id_path = backing ? fs::path("/proc/self/fd") / std::to_string(backing->fd) : path.parent_path();
        auto identity = farm_metadata_detail::native_directory_identity(id_path);
        // Some file servers return no filesystem ID. Keep the live mount
        // number in that case, so a different volume cannot claim a receipt.
        struct statfs mount{};
        if (::fstatfs(backing ? backing->fd : directory.fd, &mount))
            throw fs::filesystem_error("inspect group publication filesystem", path.parent_path(), {errno, std::generic_category()});
        auto const bytes = std::as_bytes(std::span(&mount.f_fsid, 1));
        if (std::all_of(bytes.begin(), bytes.end(), [](std::byte b) { return b == std::byte{}; }))
            identity += ':' + std::to_string(backing ? farm::inventory_detail::stat(*backing).st_dev : owner.st_dev);
        if (!branch.empty()) identity.insert(0, backing ? "native " : "share ");
        check();
        auto const name = path.filename().native();
        return std::to_string(identity.size()) + ':' + identity + std::to_string(name.size()) + ':' + name;
    }
};
inline std::string receipt(Entry const& from, Entry const& to, file_io::Stat const& file, PublicationFile const* backing = nullptr)
{
    auto const file_id = backing ? "xchplot2.group-move.2 " + backing->backing_id() : "xchplot2.group-move.1 " + std::to_string(file.st_ino);
    auto const branch = backing ? backing->branch : fs::path{};
    return file_id + ' ' +
        std::to_string(file.st_size) + ' ' + std::to_string(file.st_mtim.tv_sec) + ' ' + std::to_string(file.st_mtim.tv_nsec) +
        '\n' + from.identity(branch) + '\n' + to.identity(branch);
}
inline std::string read_receipt(int fd, size_t bound)
{
    std::string value(bound, '\0');
    auto const n = ::fgetxattr(fd, attribute, value.data(), bound);
    if (n < 0 && (errno == ENODATA || errno == ENOTSUP)) return {};
    require(n > 0, "cannot read the group publication receipt; preserve the output and its .partial file");
    value.resize(size_t(n)); return value;
}
inline void finish(Entry const& from, Entry const& to, Handle& file, PublicationFile const& identity, int* writer)
{
    auto const& held = identity.observed;
    from.check(); to.check();
    auto check_file = [&](file_io::Stat const& named, bool matches) {
        require(file_io::is_regular(named.st_mode) && matches && held.st_size == named.st_size &&
            held.st_mtim.tv_sec == named.st_mtim.tv_sec && held.st_mtim.tv_nsec == named.st_mtim.tv_nsec,
            "group publication entry changed; preserve both names and inspect the saved job");
    };
    auto check_entry = [&](Entry const& entry, file_io::Stat const& named) {
        check_file(named, identity.matches_name(entry.directory.fd, entry.path.filename().c_str(), named));
    };
    auto check_handle = [&](int fd, file_io::Stat const& info) { check_file(info, identity.matches_fd(fd, info)); };
    auto source = from.inspect(), destination = to.inspect();
    if (source) check_entry(from, *source);
    if (destination) check_entry(to, *destination);
    require((source || destination) && current_file(file).st_nlink == unsigned(bool(source)) + unsigned(bool(destination)),
        "group publication has an unexpected hard link. Preserve all entries. On NFS, close readers holding its previous name and resume the original command");
    if (!destination)
    {
        // Bind the new name to the opened inode. Reopening the source by its
        // public name here could link a substituted file into the destination.
        auto const pinned = "/proc/self/fd/" + std::to_string(file.fd);
        int result = ::linkat(AT_FDCWD, pinned.c_str(), to.directory.fd, to.path.filename().c_str(), AT_SYMLINK_FOLLOW);
        if (result && (errno == ENOENT || errno == ENOTDIR || errno == EACCES))
            result = ::linkat(file.fd, "", to.directory.fd, to.path.filename().c_str(), AT_EMPTY_PATH);
        if (result) {
            auto const error = errno;
            if (error == EEXIST) throw fs::filesystem_error("group publication destination is occupied", to.path, {error, std::generic_category()});
            throw fs::filesystem_error("this destination needs exclusive rename or same-filesystem hard links to publish groups; use a supported destination", to.path, {error, std::generic_category()});
        }
    }
    require(!file_io::flush(to.directory.fd), "cannot sync the new group publication name; resume the original command");
    from.check(); to.check();
    destination = to.inspect(); require(destination.has_value(), "new group publication name disappeared"); check_entry(to, *destination);
    if (source) {
        source = from.inspect();
        require(source && source->st_nlink == 2 && destination->st_nlink == 2, "group publication links changed; preserve both names");
        check_entry(from, *source);
        struct statfs volume{};
        if (::fstatfs(file.fd, &volume)) throw fs::filesystem_error("inspect group publication filesystem", from.path, {errno, std::generic_category()});
        Handle retained;
        if (writer && identity.backing) {
            file_io::Stat active{};
            require(*writer >= 0 && !file_io::inspect_publication_fd(*writer, &active), "cannot inspect the mergerfs construction lock");
            check_handle(*writer, active);
            retained = lock_mergerfs_name(to.directory.fd, to.path.filename().c_str(), identity, true);
            from.check(); to.check(); source = from.inspect(); destination = to.inspect();
            require(source && destination && source->st_nlink == 2 && destination->st_nlink == 2,
                "mergerfs publication names changed during lock transfer; preserve both names and resume");
            check_entry(from, *source); check_entry(to, *destination);
        }
        if (volume.f_type == NFS_SUPER_MAGIC) {
            // Unlinking an open NFS dentry leaves a server-side .nfs link.
            // Both authorized names and the move receipt are durable here.
            // Reacquire through the survivor and revalidate the entire move
            // before removing anything. A competing writer can win the lease.
            auto const intent = receipt(from, to, held);
            Handle survivor(::openat(to.directory.fd, to.path.filename().c_str(), O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
            check_handle(survivor.fd, current_file(survivor));
            require(read_receipt(file.fd, intent.size()) == intent, "group publication receipt changed before transferring its lock");
            if (writer) {
                file_io::Stat active{};
                require(*writer >= 0 && !file_io::inspect_fd(*writer, &active), "cannot inspect the group construction lock");
                check_handle(*writer, active);
                if (file_io::close_file(std::exchange(*writer, -1)))
                    throw fs::filesystem_error("close previous group construction handle", from.path, {errno, std::generic_category()});
            }
            file = {};
            require(!file_io::lock_file(survivor.fd, file_io::lock_exclusive | file_io::lock_nonblocking),
                "another writer holds the NFS group publication. Resume the original command after it finishes");
            from.check(); to.check();
            source = from.inspect(); destination = to.inspect();
            require(source && destination && source->st_nlink == 2 && destination->st_nlink == 2 &&
                read_receipt(survivor.fd, intent.size()) == intent, "NFS group publication changed during lock transfer. Preserve both names and resume the original command");
            check_entry(from, *source); check_entry(to, *destination);
            file = std::move(survivor);
            if (writer) {
                *writer = ::fcntl(file.fd, F_DUPFD_CLOEXEC, 0);
                if (*writer < 0) throw fs::filesystem_error("retain the new group construction lock", to.path, {errno, std::generic_category()});
            }
        }
        require(!::unlinkat(from.directory.fd, from.path.filename().c_str(), 0), "cannot remove the previous group name; resume the original command");
        if (retained.fd >= 0) {
            auto const previous = *writer; *writer = std::exchange(retained.fd, -1);
            if (file_io::close_file(previous))
                throw fs::filesystem_error("close previous mergerfs group construction handle", from.path, {errno, std::generic_category()});
        }
    }
    require(!file_io::flush(from.directory.fd), "cannot sync the previous group name; resume the original command");
    from.check(); to.check(); destination = to.inspect();
    require(!from.inspect() && destination, "group publication name changed before completion");
    check_entry(to, *destination);
    require(destination->st_nlink == 1,
        "the group still has an additional hard link. Close readers holding its previous name on NFS, preserve the group and resume the original command");
    // Some network clients resolve metadata operations using the dentry of
    // the open handle. Reopen the surviving name after unlinking its sibling.
    Handle completed(::openat(to.directory.fd, to.path.filename().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    check_handle(completed.fd, current_file(completed));
    if (::fremovexattr(completed.fd, attribute) && errno != ENODATA)
        throw fs::filesystem_error("remove completed group publication receipt", to.path, {errno, std::generic_category()});
    if (file_io::flush(completed.fd))
        throw fs::filesystem_error("sync completed group publication receipt", to.path, {errno, std::generic_category()});
}
inline void check_owner(Entry const& from, Entry const& to, file_io::Stat const& file)
{
    auto const trusted = [](file_io::Stat const& dir) {
        return (dir.st_uid == ::geteuid() || dir.st_uid == 0) && (!(dir.st_mode & 0022) || (dir.st_mode & S_ISVTX));
    };
    require(file.st_uid == ::geteuid() && !(file.st_mode & 0022) && trusted(from.owner) && trusted(to.owner),
        "this filesystem lacks exclusive rename; use an owner-controlled or sticky directory with an owner-writable group file");
}
inline void move(fs::path const& source, fs::path const& destination, PublicationFile const& identity, int* writer)
{
    Entry from(source), to(destination);
    Handle file(::openat(from.directory.fd, source.filename().c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC));
    auto const held = current_file(file);
    require(identity.matches_fd(file.fd, held) && file_io::is_regular(held.st_mode) && held.st_nlink == 1,
        "group publication source changed before the move");
    if (to.inspect()) throw fs::filesystem_error("group publication destination is occupied", destination, std::make_error_code(std::errc::file_exists));
    check_owner(from, to, held);
    auto const intent = receipt(from, to, held, identity.backing ? &identity : nullptr);
    if (::fsetxattr(file.fd, attribute, intent.data(), intent.size(), XATTR_CREATE)) {
        int const error = errno;
        if (error != EEXIST) throw fs::filesystem_error("this destination needs exclusive rename or user extended attributes and hard links to publish groups; use a supported destination", source, {error, std::generic_category()});
        require(read_receipt(file.fd, intent.size()) == intent, "group publication receipt changed; resume the original command");
    }
    require(!file_io::flush(file.fd), "cannot sync group publication receipt");
    finish(from, to, file, identity, writer);
}
// A normal directory can contain a large number of completed plots. A
// writer scans their concrete names for receipts before looking up alternate
// checkpoint names or opening exclusive recovery handles.
inline bool marked(fs::path const& path)
{
    auto const size = ::lgetxattr(path.c_str(), attribute, nullptr, 0);
    if (size < 0 && (errno == ENOENT || errno == ENODATA || errno == ENOTSUP)) return false;
    if (size < 0) throw fs::filesystem_error("inspect group publication receipt", path, {errno, std::generic_category()});
    return true;
}
inline bool same_move_files(fs::path const& first, file_io::Stat const& a, fs::path const& second, file_io::Stat const& b)
{
    if (file_io::same_file(a, b)) return true;
    if (a.st_dev != b.st_dev || !file_io::is_regular(a.st_mode) || !file_io::is_regular(b.st_mode)) return false;
    Handle file(::open(first.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
    if (file.fd < 0 || !file_io::same_file(a, current_file(file))) return false;
    PublicationFile const identity(file.fd, a);
    return identity.matches_name(AT_FDCWD, second.c_str(), b);
}
inline void recover(fs::path const& requested, fs::path const& alternate_public = {}, fs::path const& sealed_stage = {},
    std::function<void(int)> const& verify_source = {})
{
    auto const target = destination_path(requested);
    auto const alternate = alternate_public.empty() ? target : destination_path(alternate_public);
    require(same_entry(target.parent_path(), alternate.parent_path()), "group publication destination directory changed");
    file_io::Stat staged{}, final{};
    std::optional<std::string> work;
    if (sealed_stage.empty()) work = existing_sibling(target, ".partial", "group.partial", staged);
    else if (!file_io::inspect_publication_link(sealed_stage, &staged)) work = file_io::path_text(sealed_stage);
    else require(errno == ENOENT, "cannot inspect the reviewed migration stage");
    if (work) require(!file_io::inspect_publication_link(*work, &staged), "cannot inspect the private group publication name");
    bool const published = !file_io::inspect_publication_link(alternate, &final);
    require(published || errno == ENOENT, "cannot inspect the group publication destination");
    if (!work && !published) return;
    if (work && published && !same_move_files(file_io::native_path(*work), staged, alternate, final))
    {
        if (*work != file_io::path_text(target) + ".partial" ||
            !unrelated_short_sibling(alternate, final, file_io::native_path(*work), staged) || !marked(alternate)) return;
        work.reset(); // The public inode may hold an interrupted move to its separate native key.
    }
    auto const& observed = work ? staged : final;
    if (!file_io::is_regular(observed.st_mode)) return;
    auto const opened = work ? file_io::native_path(*work) : alternate;
    Handle file(::open(opened.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
    auto const held = current_file(file);
    require(file_io::same_file(observed, held), "group publication changed before recovery");
    // A volume without xattrs simply has no link-based move to complete.
    auto const receipt_size = ::fgetxattr(file.fd, attribute, nullptr, 0);
    if (receipt_size < 0 && (errno == ENODATA || errno == ENOTSUP)) return;
    require(receipt_size > 0 && receipt_size <= 65536, "cannot inspect group publication receipt");
    PublicationFile const identity(file.fd, held);
    struct statfs volume{};
    if (::fstatfs(file.fd, &volume)) throw fs::filesystem_error("inspect group recovery filesystem", opened, {errno, std::generic_category()});
    if (volume.f_type == NFS_SUPER_MAGIC) {
        int const writable = ::open(opened.c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
        if (writable < 0) throw fs::filesystem_error("open NFS group for writable recovery", opened, {errno, std::generic_category()});
        file = Handle(writable);
        require(file_io::same_file(held, farm::inventory_detail::stat(file)), "group publication changed before acquiring its NFS recovery lock");
    }
    require(!file_io::lock_file(file.fd, file_io::lock_exclusive | file_io::lock_nonblocking), "group publication is already in use");
    Entry visible(alternate);
    // mergerfs maintains local flock locks separately at each hard-link
    // name. Hold both while recovering an interrupted two-name move.
    Handle other_name;
    if (work && published && identity.backing)
        other_name = lock_mergerfs_name(visible.directory.fd, visible.path.filename().c_str(), identity, false);
    auto const hidden_path = work ? file_io::native_path(*work) : sealed_stage.empty() ? file_io::native_path(partial(target)) : sealed_stage;
    std::optional<Entry> hidden;
    file_io::Stat parent{};
    if (!file_io::inspect_link(hidden_path.parent_path(), &parent)) hidden.emplace(hidden_path);
    else require(!work && errno == ENOENT, "cannot inspect the previous private publication directory");
    auto const intent = read_receipt(file.fd, size_t(receipt_size));
    auto const backing = intent.starts_with("xchplot2.group-move.2 ") && identity.backing ? &identity : nullptr;
    auto expected = [&](Entry const& from, Entry const& to) { return receipt(from, to, held, backing); };
    auto const publish = hidden ? expected(*hidden, visible) : std::string{};
    if (!sealed_stage.empty())
    {
        require(hidden && intent == publish && verify_source, "the interrupted publication differs from the reviewed stage and destination; preserve both files and resume with the original job");
        verify_source(file.fd);
        check_owner(*hidden, visible, held); finish(*hidden, visible, file, identity, nullptr); return;
    }
    auto const hide = hidden ? expected(visible, *hidden) : std::string{};
    if (verify_source || (intent != publish && intent != hide))
    {
        // A named grow can hide the old public name before choosing the
        // next published member count. Check the original hide pair first.
        Entry original(target);
        if (!verify_source && hidden && alternate != target && intent == expected(original, *hidden))
        { check_owner(original, *hidden, held); finish(original, *hidden, file, identity, nullptr); return; }
        if (!verify_source && !work && published && held.st_nlink == 1)
            if (auto key = pin_work_directory(target, false))
            {
                for (auto const* name : {literal_partial, "group.partial"})
                {
                    Entry payload(key->path / name);
                    if (intent == expected(visible, payload))
                    { check_owner(visible, payload, held); finish(visible, payload, file, identity, nullptr); return; }
                    if (intent == expected(payload, visible))
                    { check_owner(payload, visible, held); finish(payload, visible, file, identity, nullptr); return; }
                }
            }
        // After the final unlink only the real visible name may survive.
        // The receipt carries length-prefixed native directory and leaf
        // identities. Reconstruct only a private sibling under this root,
        // then require an exact match of the entire pinned move receipt.
        auto const line = intent.find('\n');
        auto text = std::string_view(intent);
        auto field = [&](std::string_view& out)
        {
            auto const sep = text.find(':'); size_t length = 0;
            if (sep == text.npos || !sep) return false;
            auto const value = std::from_chars(text.data(), text.data() + sep, length);
            if (value.ec != std::errc{} || value.ptr != text.data() + sep || length > text.size() - sep - 1) return false;
            text.remove_prefix(sep + 1); out = text.substr(0, length); text.remove_prefix(length); return true;
        };
        if (verify_source)
        {
            // A farm owner can resume the installation of its zero-member
            // marker. Its only possible source is the exact mkstemp sibling
            // recorded before linking, even if the unlink already succeeded.
            require(work && hidden && !published && line != intent.npos, "invalid fresh farm marker publication");
            text.remove_prefix(line + 1);
            std::string_view directory_id, leaf;
            std::string_view const prefix = hidden_path.filename().native().starts_with('.') ? "plot.partial." : ".partial.";
            require(field(directory_id) && field(leaf) && leaf.starts_with(prefix) && leaf.size() == prefix.size() + 6 &&
                leaf.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", prefix.size()) == leaf.npos,
                "invalid temporary name for a fresh farm group; preserve both names");
            Entry temporary(hidden_path.parent_path() / std::string(leaf));
            require(intent == expected(temporary, *hidden), "the fresh farm marker receipt changed; preserve both names");
            if (identity.backing && temporary.inspect())
                other_name = lock_mergerfs_name(temporary.directory.fd, temporary.path.filename().c_str(), identity, false);
            verify_source(file.fd);
            check_owner(temporary, *hidden, held); finish(temporary, *hidden, file, identity, nullptr); return;
        }
        if (!work && published && held.st_nlink == 1 && line != intent.npos)
        {
            text.remove_prefix(line + 1);
            std::string_view directory_id, leaf;
            if (field(directory_id) && field(leaf) && text == "\n" + visible.identity(backing ? backing->branch : fs::path{}) &&
                leaf.ends_with(".partial") &&
                leaf.find('/') == leaf.npos && leaf.find('\0') == leaf.npos)
            {
                bool completed = false;
                auto candidate = [&](fs::path const& name) {
                    if (completed) return;
                    Entry from(name);
                    if (intent != expected(from, visible)) return;
                    check_owner(from, visible, held); finish(from, visible, file, identity, nullptr); completed = true;
                };
                candidate(target.parent_path() / std::string(leaf));
                if (!completed && (leaf == "group.partial" || leaf == literal_partial))
                    pos2gpu::for_each_private_entry(target.parent_path(), [&](fs::path const& entry) {
                        auto const index = target.parent_path() / entry;
                        if (farm_metadata_detail::group_work_kind(index, true) != farm_metadata_detail::GroupWork::index) return;
                        pos2gpu::for_each_private_entry(index, [&](fs::path const& key) {
                            if (auto pin = pin_work_directory(target.parent_path() / key, false))
                                candidate(pin->path / file_io::native_path(leaf));
                        });
                    });
                if (completed) return;
            }
        }
        throw std::runtime_error("the group publication receipt no longer matches these files and directories; preserve both names, mount the original destination and resume the original command");
    }
    auto const& from = intent == publish ? *hidden : visible;
    auto const& to = intent == publish ? visible : *hidden;
    check_owner(from, to, held); finish(from, to, file, identity, nullptr);
}
} // namespace linked_move
#endif
inline void recover(fs::path const& target, fs::path const& alternate_public = {})
{
#ifdef __linux__
    linked_move::recover(target, alternate_public);
#else
    (void)target; (void)alternate_public;
#endif
}

inline void rename(std::string const& from, std::string const& to, int* writer = nullptr)
{
    // The construction owner retains its exclusive file lock across this
    // operation. A no-replace rename rejects a competing destination name.
    file_io::Stat before{}, after{};
    require(!file_io::inspect_publication_link(from, &before) && file_io::is_regular(before.st_mode) && before.st_nlink == 1,
        "group publication requires its exclusively owned regular file");
    auto parent_of = [](std::string const& name) {
        auto path = file_io::native_path(name).parent_path();
        return path.empty() ? fs::path(".") : path;
    };
    auto pin = [](fs::path const& path) {
        int const fd = file_io::open_file(path, file_io::read_only | file_io::directory | file_io::no_follow | file_io::close_on_exec);
        if (fd < 0) throw fs::filesystem_error("open group publication directory", path, {errno, std::generic_category()});
        return farm::inventory_detail::Handle(fd);
    };
    auto check = [](file_io::Stat const& held, fs::path const& path) {
        file_io::Stat current{};
        require(!file_io::inspect_link(path, &current) && file_io::same_file(held, current),
            "group publication directory changed: " + file_io::path_text(path));
    };
    auto const source = parent_of(from), destination = parent_of(to);
    auto source_pin = pin(source);
    farm::inventory_detail::Handle destination_pin;
    if (destination != source) destination_pin = pin(destination);
    auto const source_id = farm::inventory_detail::stat(source_pin);
    auto const destination_id = destination_pin.fd < 0 ? source_id : farm::inventory_detail::stat(destination_pin);
    check(source_id, source);
    if (destination_pin.fd >= 0) check(destination_id, destination);
#ifdef _WIN32
    // FAT can assign a new directory-slot file identifier at rename. Keep the
    // source object open so its post-rename identity still binds the live name.
    farm::inventory_detail::Handle payload(file_io::open_file(from, file_io::read_only | file_io::no_follow | file_io::close_on_exec));
    auto held_payload = farm::inventory_detail::stat(payload);
    require(file_io::same_file(before, held_payload), "group output changed before publication: " + from);
#elif defined(__linux__)
    auto identity = [&] {
        farm::inventory_detail::Handle file(file_io::open_file(from, file_io::read_only | file_io::no_follow | file_io::close_on_exec | O_NONBLOCK));
        require(file.fd >= 0 && file_io::same_file(before, linked_move::current_file(file)), "group output changed before publication: " + from);
        return farm_metadata_detail::PublicationFile(file.fd, before);
    }();
#endif
    if (file_io::rename_file(from, to, false)) {
        int const error = errno;
#ifdef __linux__
        if (error == ENOSYS || error == ENOTSUP || error == EINVAL)
            linked_move::move(file_io::native_path(from), file_io::native_path(to), identity, writer);
        else
#endif
        throw fs::filesystem_error("rename group output without replacing an occupied path",
            file_io::native_path(from), file_io::native_path(to), {error, std::generic_category()});
    }
    if (destination_pin.fd >= 0)
        file_io::sync_and_close(std::exchange(destination_pin.fd, -1), destination, "group publication directory");
    file_io::sync_and_close(std::exchange(source_pin.fd, -1), source, "group publication directory");
    check(source_id, source);
    if (source != destination) check(destination_id, destination);
#ifdef _WIN32
    held_payload = farm::inventory_detail::stat(payload);
    auto const& published_id = held_payload;
#elif !defined(__linux__)
    auto const& published_id = before;
#endif
    require(!file_io::inspect_publication_link(to, &after) && file_io::is_regular(after.st_mode) && after.st_nlink == 1 &&
#ifdef __linux__
        identity.matches_name(AT_FDCWD, file_io::native_path(to).c_str(), after) &&
#else
        file_io::same_file(published_id, after) &&
#endif
        before.st_size == after.st_size &&
        file_io::modified_time(before).tv_sec == file_io::modified_time(after).tv_sec &&
        file_io::modified_time(before).tv_nsec == file_io::modified_time(after).tv_nsec,
        "group output changed during publication: " + to);
}
// A regular file can use the link-based publication protocol on Linux.
// The checkpoint directory must instead move with exclusive rename.
inline bool external_retirement_supported(fs::path const& target, bool automatic)
{
#ifdef __linux__
    auto const parent = destination_path(target).parent_path();
    auto const prefix = std::string(farm_metadata_detail::group_index_staging_prefix);
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        auto source = file_io::path_text(parent / (prefix + "XXXXXX"));
        if (!::mkdtemp(source.data()))
            throw fs::filesystem_error("create external checkpoint directory probe", parent, {errno, std::generic_category()});
        farm::inventory_detail::RootHandle probe(source);
        auto const held = farm::inventory_detail::stat(probe.handle);
        auto const destination = parent / (prefix + farm_metadata_detail::state_nonce().substr(0, 6));
        auto const original = file_io::native_path(source);
        int const result = file_io::rename_file(original, destination, false);
        int const error = result ? errno : 0;
        auto const& current = result ? original : destination;
        file_io::Stat named{};
        require(!file_io::inspect_link(current, &named) && file_io::same_file(held, named) &&
            !file_io::remove_directory(current), "cannot remove external checkpoint directory probe in " + file_io::path_text(parent));
        if (!result) return true;
        if (error == EEXIST) continue;
        if (automatic && (error == ENOSYS || error == ENOTSUP || error == EINVAL)) return false;
        throw fs::filesystem_error("external construction needs exclusive directory rename. Use --construction auto for a fresh group "
            "or restore exclusive rename on the original filesystem and resume the saved checkpoint", parent, {error, std::generic_category()});
    }
    throw std::runtime_error("cannot find an unoccupied name to check external checkpoint retirement in " + file_io::path_text(parent));
#else
    (void)target; (void)automatic; return true;
#endif
}
#ifdef __linux__
// Check the actual mount before constructing a group. Some network mounts
// report the server's filesystem type but reject its exclusive rename flags.
// Both empty probe names are outside the durable checkpoint namespace.
inline void check_publication_support(fs::path const& target, fs::path const& public_directory = {}, bool allow_links = true)
{
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        pos2gpu::PlotOutputTemp probe(target, pos2gpu::OutputAccess::destination);
        auto const source = file_io::native_path(probe.path);
        auto const destination = (public_directory.empty() ? source.parent_path() : public_directory) / (source.filename().native() + "p");
        file_io::Stat held{};
        require(!file_io::inspect_fd(::fileno(probe.file), &held), "cannot inspect the group publication probe");
        farm::inventory_detail::Handle writer(::fcntl(::fileno(probe.file), F_DUPFD_CLOEXEC, 0));
        farm_metadata_detail::PublicationFile const identity(writer.fd, held);
        probe.renamed = true; // Cleanup below accepts only the inode we opened.
        auto discard = [&](fs::path const& name) {
            file_io::Stat existing{};
            if (file_io::inspect_link(name, &existing)) return errno == ENOENT;
            return !identity.matches_name(AT_FDCWD, name.c_str(), existing) || !file_io::unlink_file(name);
        };
        try {
            probe.sync_and_close();
            require(!file_io::lock_file(writer.fd, file_io::lock_exclusive | file_io::lock_nonblocking), "cannot lock the group publication probe");
            if (allow_links) rename(probe.path, file_io::path_text(destination), &writer.fd);
            else if (file_io::rename_file(source, destination, false))
                throw fs::filesystem_error("the saved migration requires exclusive file rename", source, destination, {errno, std::generic_category()});
            writer = {};
        }
        catch (fs::filesystem_error const& error) {
            (void)discard(source); (void)discard(destination);
            if (error.code() == std::errc::file_exists) continue;
            throw;
        }
        catch (...) { (void)discard(source); (void)discard(destination); throw; }
        require(discard(destination), "cannot release the group publication probe");
        return;
    }
    throw std::runtime_error("cannot find an unoccupied name to check group publication in " + file_io::path_text(target.parent_path()));
}
#endif
template<class Path> int open(Path const& value, int flags, bool private_output = false, unsigned mode = 0600)
{
    auto name = path(value);
    if (private_output && (flags & file_io::create))
    {
        file_io::Stat info{};
        if (!file_io::inspect_link(name, &info)) { errno = EEXIST; return -1; }
        if (errno != ENOENT) return -1;
#ifdef __linux__
        check_publication_support(destination_path(file_io::native_path(value)));
#endif
        name = partial(value, true);
    }
    int const fd = file_io::open_file(name, flags, mode, file_io::FileUse::group_plot);
#ifdef _WIN32
    if (fd < 0 && errno == EOVERFLOW) file_io::check_group_destination(file_io::native_path(name));
#endif
    return fd;
}

template<class Path> void hide(Path const& value, int* writer = nullptr, char const* indexed_payload = nullptr)
{
    auto const target = destination_path(file_io::native_path(value));
    if (pending(target)) return;
    auto const name = file_io::path_text(target);
    if (!indexed_payload)
    {
        auto const destination = partial(target, true);
        file_io::Stat visible{}, adjacent{};
        if (destination != name + ".partial" || file_io::inspect_link(destination, &adjacent) ||
            file_io::inspect_link(target, &visible) || !unrelated_short_sibling(target, visible, file_io::native_path(destination), adjacent))
        { rename(name, destination, writer); return; }
        indexed_payload = plot_suffix(target) ? literal_partial : "group.partial";
    }
    auto key = pin_work_directory(target, true, nullptr, true);
    require(key.has_value(), "cannot reserve the original publication name");
    rename(name, file_io::path_text(key->path / indexed_payload), writer);
}
template<class Path> void publish(Path const& value, int* writer = nullptr, fs::path const& public_name = {})
{
    auto const target = destination_path(file_io::native_path(value));
    if (!pending(target)) return;
    auto const from = partial(target);
    auto const visible = public_name.empty() ? target : destination_path(public_name);
    require(same_entry(visible.parent_path(), target.parent_path()), "published group must stay in its owning directory");
    try { rename(from, file_io::path_text(visible), writer); }
    catch (fs::filesystem_error const& error)
    {
        if (error.code() != std::errc::file_exists) throw;
        throw fs::filesystem_error("The publication path is occupied. The completed group is still staged. "
            "Preserve the existing file at another location and resume the same job to publish it", visible, error.code());
    }
    if (file_io::native_path(from).parent_path() != target.parent_path() || !all_traditional_siblings(target))
        if (auto pin = pin_work_directory(target, false))
            release_empty_key(pin, farm::inventory_detail::stat(pin->handle), file_io::native_path(from).parent_path() == pin->path);
}
} // namespace group_grow::publication
