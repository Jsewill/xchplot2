// Native file operations used by ordinary-group construction and recovery.
// Linux wrappers preserve the syscall boundaries exercised by fault tests.
#pragma once
#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <string_view>
#include <unordered_map>
#ifdef _WIN32
#include "host/WindowsFile.hpp"
#include <winioctl.h>
#include <sys/stat.h>
#ifdef interface
#undef interface
#endif
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/falloc.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif
#endif

namespace group_grow::file_io
{
namespace fs = std::filesystem;
inline uint64_t add_offset(uint64_t a, uint64_t b)
{
    if (b > uint64_t(INT64_MAX) || a > uint64_t(INT64_MAX) - b)
        throw std::runtime_error("group file offset overflow");
    return a + b;
}
#ifdef __linux__
// Older Linux headers omit names for some stable statfs type values.
inline constexpr uint32_t exfat_magic = 0x2011bab0;
inline constexpr uint32_t fuse_magic = 0x65735546;

inline bool extent_map_unavailable(int error)
{ return error == EINVAL || error == EOPNOTSUPP || error == ENOTTY || error == ENOSYS; }

template<class Observe>
inline bool inspect_file_extents(int fd, uint64_t bytes, uint32_t flags, Observe observe, char const* unavailable)
{
    alignas(struct fiemap) std::array<uint8_t, sizeof(struct fiemap) + sizeof(struct fiemap_extent) * 64> data{};
    for (uint64_t position = 0; position < bytes;)
    {
        data.fill(0);
        auto* map = reinterpret_cast<struct fiemap*>(data.data());
        map->fm_start = position; map->fm_length = bytes - position;
        map->fm_flags = flags; map->fm_extent_count = 64;
        if (::ioctl(fd, FS_IOC_FIEMAP, map))
        {
            int const error = errno;
            if (!extent_map_unavailable(error)) throw std::system_error(error, std::generic_category(), unavailable);
            return false;
        }
        if (!map->fm_mapped_extents) break;
        auto const* extents = reinterpret_cast<struct fiemap_extent*>(data.data() + sizeof(struct fiemap));
        for (uint32_t i = 0; i < map->fm_mapped_extents; ++i) observe(extents[i]);
        auto const& last = extents[map->fm_mapped_extents - 1];
        uint64_t const next = add_offset(last.fe_logical, last.fe_length);
        if (next <= position) throw std::runtime_error("invalid construction extent map");
        position = next;
        if (last.fe_flags & FIEMAP_EXTENT_LAST) break;
    }
    return true;
}
#endif
// Ordinary plots retain full Windows file IDs. Existing group checkpoints
// also require identities representable by their persisted 64-bit fields.
enum class FileUse { group, ordinary, group_plot };
inline void start_writeback(int fd, uint64_t offset, uint64_t bytes)
{
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
    (void)::sync_file_range(fd, off_t(offset), off_t(bytes), SYNC_FILE_RANGE_WRITE);
#else
    (void)fd; (void)offset; (void)bytes;
#endif
}

inline fs::path native_path(char const* path) { return fs::path(reinterpret_cast<char8_t const*>(path)); }
inline fs::path native_path(std::string const& path) { return native_path(path.c_str()); }
inline fs::path const& native_path(fs::path const& path) { return path; }
inline std::string path_text(fs::path const& path)
{ auto const text = path.u8string(); return {reinterpret_cast<char const*>(text.data()), text.size()}; }
inline bool is_absolute_path(fs::path const& path)
{
#ifdef _WIN32
    // MinGW can parse the leading separators of a UNC or verbatim path as
    // drive-relative. Preserve its native anchor.
    if (pos2gpu::windows_namespace_path(path)) return true;
#endif
    return path.is_absolute();
}
// On Windows absolute() can reduce parent traversals before opening any
// directories. Resolve only the anchor, including for drive-relative names.
inline fs::path absolute_path(fs::path const& path)
{
    if (is_absolute_path(path)) return path;
    if (path.empty()) return fs::absolute(path);
    return fs::absolute(path.root_path() / ".").lexically_normal() / path.relative_path();
}
// Resolve each parent traversal using the native filesystem rules. Keep
// subsequent missing output names and links the caller must open no-follow.
inline fs::path normalized_absolute(fs::path const& path)
{
    auto const absolute = absolute_path(path);
#ifdef _WIN32
    if (pos2gpu::windows_namespace_path(absolute)) return pos2gpu::full_windows_path(absolute);
#endif
    if (std::find(absolute.begin(), absolute.end(), "..") == absolute.end()) return absolute.lexically_normal();
    auto result = absolute.root_path();
    for (auto const& component : absolute.relative_path())
    {
        result /= component;
        if (component == "..") result = fs::canonical(result);
    }
    return result.lexically_normal();
}
inline fs::path resolved_path(fs::path const& path)
{
#ifdef _WIN32
    return pos2gpu::weakly_canonical_storage_path(normalized_absolute(path));
#else
    return fs::weakly_canonical(normalized_absolute(path));
#endif
}
inline fs::path canonical_path(fs::path const& path)
{
    auto canonical = fs::canonical(path);
#ifdef _WIN32
    return pos2gpu::windows_folder_volume_path(canonical);
#else
    return canonical;
#endif
}
#ifdef _WIN32
inline fs::path native_path(wchar_t const* path) { return fs::path(path); }
using Offset = int64_t;
using Count = intptr_t;
inline constexpr size_t max_transfer = MAXDWORD;
inline constexpr int read_only = _O_RDONLY, read_write = _O_RDWR, create = _O_CREAT, exclusive = _O_EXCL;
inline constexpr int directory = 1 << 24, no_follow = 1 << 25, close_on_exec = _O_NOINHERIT;
inline constexpr int lock_shared = 1, lock_exclusive = 2, lock_nonblocking = 4, keep_size = 1, punch_hole = 2;
struct Timestamp { int64_t tv_sec = 0; long tv_nsec = 0; };
struct Stat
{
    uint64_t st_dev = 0, st_ino = 0, st_nlink = 0;
    int64_t st_size = 0, st_blocks = 0, st_blksize = 0;
    unsigned st_mode = 0;
    Timestamp st_mtim, st_ctim;
    uint64_t st_ino_high = 0;
    bool packed_group_inode = false;
};
inline uint64_t native_inode_low(Stat const& value)
{ return value.packed_group_inode ? uint32_t(value.st_ino) : value.st_ino; }

// Group checkpoints store one 64-bit file number. ReFS uses two words, and
// places directory identifiers in the high word even on a new volume. Only
// pack IDs whose full native value round-trips, including high-zero values.
inline bool refs_group_inode(uint64_t low, uint64_t high, uint64_t& inode)
{
    if (low > UINT32_MAX || high > UINT32_MAX) return false;
    inode = (high << 32) | low;
    return true;
}
struct Space { uint64_t f_bsize = 0, f_frsize = 0, f_blocks = 0, f_bavail = 0, committed_free_bytes = 0; };
struct IoVec { void* iov_base; size_t iov_len; };
inline bool is_regular(unsigned mode) { return mode == _S_IFREG; }
inline bool is_directory(unsigned mode) { return mode == _S_IFDIR; }
inline int failed(DWORD error = ::GetLastError())
{
    switch (error)
    {
    case ERROR_FILE_NOT_FOUND: case ERROR_PATH_NOT_FOUND: errno = ENOENT; break;
    case ERROR_FILENAME_EXCED_RANGE: errno = ENAMETOOLONG; break;
    case ERROR_FILE_EXISTS: case ERROR_ALREADY_EXISTS: errno = EEXIST; break;
    case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: errno = ENOSPC; break;
    case ERROR_ACCESS_DENIED: case ERROR_PRIVILEGE_NOT_HELD: errno = EACCES; break;
    case ERROR_SHARING_VIOLATION: case ERROR_LOCK_VIOLATION: errno = EBUSY; break;
    case ERROR_NOT_SUPPORTED: case ERROR_INVALID_FUNCTION: errno = ENOTSUP; break;
    case ERROR_INVALID_PARAMETER: errno = EINVAL; break;
    case ERROR_DIR_NOT_EMPTY: errno = ENOTEMPTY; break;
    case ERROR_NOT_SAME_DEVICE: errno = EXDEV; break;
    default: errno = EIO; break;
    }
    return -1;
}
inline HANDLE handle(int fd) { return reinterpret_cast<HANDLE>(::_get_osfhandle(fd)); }
inline long page_size() { SYSTEM_INFO info{}; ::GetSystemInfo(&info); return long(info.dwPageSize); }
inline bool ntfs(HANDLE file)
{
    wchar_t name[32]{}; DWORD flags = 0;
    if (!::GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, &flags, name, DWORD(std::size(name))))
    { failed(); return false; }
    if (std::wstring_view(name) != L"NTFS" || !(flags & FILE_PERSISTENT_ACLS)) { errno = ENOTSUP; return false; }
    std::wstring final(32768, L'\0');
    DWORD const length = ::GetFinalPathNameByHandleW(file, final.data(), DWORD(final.size()), VOLUME_NAME_DOS);
    if (!length || length >= final.size()) { failed(); return false; }
    // Ordinary read-only resume may rely on local NTFS write-through rename.
    if (final.compare(0, 8, L"\\\\?\\UNC\\") == 0) { errno = ENOTSUP; return false; }
    return true;
}
inline Timestamp timestamp(LARGE_INTEGER value)
{
    constexpr int64_t epoch = 116444736000000000ll, ticks = 10000000;
    int64_t const time = value.QuadPart - epoch;
    auto seconds = time / ticks; auto fraction = time % ticks;
    if (fraction < 0) { --seconds; fraction += ticks; }
    return {seconds, long(fraction * 100)};
}
inline int legacy_file_id(HANDLE file, BY_HANDLE_FILE_INFORMATION const& identity, bool directory, FILE_ID_INFO& result)
{
    wchar_t name[32]{};
    if (!::GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, nullptr, name, DWORD(std::size(name))))
        return failed();
    std::wstring_view const filesystem(name);
    // NTFS has a documented 64-bit file index. ReFS requires the full 128-bit ID.
    if (filesystem != L"NTFS" && filesystem != L"FAT" && filesystem != L"FAT32" && filesystem != L"exFAT")
    { errno = ENOTSUP; return -1; }
    uint64_t const index = (uint64_t(identity.nFileIndexHigh) << 32) | identity.nFileIndexLow;
    if (!index) {
        if (!directory) { errno = ENOTSUP; return -1; }
        if (filesystem == L"NTFS") {
            FILE_NAME_INFO root{};
            if (!::GetFileInformationByHandleEx(file, FileNameInfo, &root, sizeof(root)) ||
                root.FileNameLength != sizeof(wchar_t) || root.FileName[0] != L'\\') { errno = ENOTSUP; return -1; }
        }
    }
    result = {};
    result.VolumeSerialNumber = identity.dwVolumeSerialNumber;
    std::memcpy(result.FileId.Identifier, &index, sizeof(index));
    return 0;
}
inline int inspect_handle(HANDLE file, Stat* out, FileUse use = FileUse::group,
                          bool* wide_refs_id = nullptr, bool* legacy_id = nullptr)
{
    BY_HANDLE_FILE_INFORMATION identity{}; FILE_BASIC_INFO basic{}; FILE_STANDARD_INFO allocation{};
    FILE_ID_INFO native_identity{};
    if (!::GetFileInformationByHandle(file, &identity) ||
        !::GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof(basic)) ||
        !::GetFileInformationByHandleEx(file, FileStandardInfo, &allocation, sizeof(allocation))) return failed();
    if (!::GetFileInformationByHandleEx(file, FileIdInfo, &native_identity, sizeof(native_identity))) {
        DWORD const error = ::GetLastError();
        if (error != ERROR_NOT_SUPPORTED && error != ERROR_INVALID_FUNCTION && error != ERROR_INVALID_PARAMETER)
            return failed(error);
        if (legacy_file_id(file, identity, allocation.Directory, native_identity)) return -1;
        if (legacy_id) *legacy_id = true;
    }
    uint64_t inode = 0; std::memcpy(&inode, native_identity.FileId.Identifier, sizeof(inode));
    if (use == FileUse::ordinary)
    {
        unsigned const mode = identity.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT ? 0u : unsigned(allocation.Directory ? _S_IFDIR : _S_IFREG);
        *out = {native_identity.VolumeSerialNumber, inode, identity.nNumberOfLinks, allocation.EndOfFile.QuadPart,
            allocation.AllocationSize.QuadPart / 512, 0, mode, timestamp(basic.LastWriteTime), timestamp(basic.ChangeTime)};
        std::memcpy(&out->st_ino_high, native_identity.FileId.Identifier + sizeof(inode), sizeof(out->st_ino_high));
        return 0;
    }
    if (identity.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_SPARSE_FILE | FILE_ATTRIBUTE_COMPRESSED | FILE_ATTRIBUTE_ENCRYPTED))
    { errno = ENOTSUP; return -1; }
    uint64_t high = 0;
    std::memcpy(&high, native_identity.FileId.Identifier + sizeof(inode), sizeof(high));
    if (high || inode > UINT32_MAX) {
        wchar_t filesystem[32]{};
        if (!::GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, nullptr, filesystem, DWORD(std::size(filesystem))))
            return failed();
        if (std::wstring_view(filesystem) == L"ReFS") {
            if (!refs_group_inode(inode, high, inode)) {
                if (wide_refs_id) *wide_refs_id = true;
                errno = EOVERFLOW; return -1;
            }
        } else if (high) { errno = EOVERFLOW; return -1; }
    }
    DWORD sectors = 0, bytes = 0, free = 0, total = 0;
    std::wstring name(32768, L'\0');
    DWORD const count = ::GetFinalPathNameByHandleW(file, name.data(), DWORD(name.size()), VOLUME_NAME_DOS | FILE_NAME_OPENED);
    if (!count || count >= name.size()) return failed(); name.resize(count);
    std::wstring volume(32768, L'\0');
    if (!::GetVolumePathNameW(name.c_str(), volume.data(), DWORD(volume.size())) ||
        !::GetDiskFreeSpaceW(volume.c_str(), &sectors, &bytes, &free, &total)) return failed();
    *out = {native_identity.VolumeSerialNumber, inode,
        identity.nNumberOfLinks, allocation.EndOfFile.QuadPart, allocation.AllocationSize.QuadPart / 512,
        int64_t(sectors) * bytes, unsigned(allocation.Directory ? _S_IFDIR : _S_IFREG),
        timestamp(basic.LastWriteTime), timestamp(basic.ChangeTime), high, high != 0};
    return 0;
}
inline int inspect_fd(int fd, Stat* out, FileUse use = FileUse::group) { return inspect_handle(handle(fd), out, use); }
template <typename Path> inline int inspect_link(Path const& path, Stat* out, FileUse use = FileUse::group, bool* wide_refs_id = nullptr)
{
    HANDLE file = ::CreateFileW(pos2gpu::private_storage_path(native_path(path)).c_str(), FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (file == INVALID_HANDLE_VALUE) return failed();
    int const result = inspect_handle(file, out, use, wide_refs_id); int const saved = errno; ::CloseHandle(file); errno = saved; return result;
}
inline void require_group_id_width(bool wide_refs_id, fs::path const& path)
{
    if (wide_refs_id) throw std::runtime_error("ReFS file identifier is too wide for grouped recovery at " + path_text(path) +
        ". Choose another directory or volume for grouped construction. Ordinary single-member plots can use this destination.");
}
// Report only the known ReFS encoding limit. The caller still owns every other
// I/O, missing-file and corruption diagnostic, including the original errno.
inline void check_named_group_id(fs::path const& path)
{
    bool wide_refs_id = false;
    int const previous = errno;
    Stat info{}; (void)inspect_link(path, &info, FileUse::group, &wide_refs_id);
    errno = previous;
    require_group_id_width(wide_refs_id, path);
}
inline void check_group_destination(fs::path const& path)
{
    if (path.empty()) return;
    check_named_group_id(path);
    auto const parent = pos2gpu::storage_parent_path(path);
    if (!parent.empty() && path != parent) check_named_group_id(parent);
}
template <typename Path> inline int inspect_path(Path const& path, Stat* out) { return inspect_link(path, out); }
inline int space_handle(HANDLE file, Space* out)
{
    std::wstring path(32768, L'\0'); DWORD const count = ::GetFinalPathNameByHandleW(file, path.data(), DWORD(path.size()), VOLUME_NAME_DOS | FILE_NAME_OPENED);
    if (!count || count >= path.size()) return failed(); path.resize(count);
    std::wstring volume(32768, L'\0'); DWORD sectors = 0, bytes = 0, available = 0, total = 0;
    ULARGE_INTEGER user_free{}, all{}, free{};
    if (!::GetVolumePathNameW(path.c_str(), volume.data(), DWORD(volume.size())) ||
        !::GetDiskFreeSpaceW(volume.c_str(), &sectors, &bytes, &available, &total) ||
        !::GetDiskFreeSpaceExW(volume.c_str(), &user_free, &all, &free)) return failed();
    uint64_t const unit = uint64_t(sectors) * bytes;
    if (!unit) { errno = EINVAL; return -1; }
    *out = {unit, unit, all.QuadPart / unit, user_free.QuadPart / unit};
    // GetDiskSpaceInformationW also accounts for thin Storage Spaces and
    // the caller's quota. Resolve at runtime for older systems and SDKs.
    struct Allocation
    {
        ULONGLONG actual_total, actual_available, actual_unavailable, caller_total, caller_available, caller_unavailable;
        ULONGLONG used, reserved, volume_reserve, committed, pool_available;
        DWORD sectors, sector_bytes;
    };
    using Query = HRESULT (WINAPI*)(LPCWSTR, Allocation*);
    static auto const query = reinterpret_cast<Query>(::GetProcAddress(::GetModuleHandleW(L"kernel32.dll"), "GetDiskSpaceInformationW"));
    Allocation storage{};
    if (query && query(volume.c_str(), &storage) == S_OK)
    {
        uint64_t const cluster = uint64_t(storage.sectors) * storage.sector_bytes;
        if (cluster && storage.caller_available <= UINT64_MAX / cluster)
            out->f_bavail = std::min(out->f_bavail, storage.caller_available * cluster / unit);
        if (cluster && storage.committed <= UINT64_MAX / cluster)
            out->committed_free_bytes = storage.committed * cluster;
    }
    return 0;
}
inline int space_fd(int fd, Space* out) { return space_handle(handle(fd), out); }
template <typename Path> inline int space_path(Path const& path, Space* out)
{
    HANDLE file = ::CreateFileW(pos2gpu::private_storage_path(native_path(path)).c_str(), FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) return failed();
    int const result = space_handle(file, out); int const saved = errno; ::CloseHandle(file); errno = saved; return result;
}
template <typename Path> inline int open_file(Path const& path, int flags, unsigned = 0600, FileUse use = FileUse::group)
{
    auto const name = native_path(path); HANDLE file = INVALID_HANDLE_VALUE;
    bool const dir = flags & directory;
    DWORD const access = dir ? FILE_READ_ATTRIBUTES : GENERIC_READ | ((flags & read_write) ? GENERIC_WRITE : 0);
    DWORD const attributes = FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_WRITE_THROUGH | (dir ? FILE_FLAG_BACKUP_SEMANTICS : FILE_FLAG_OVERLAPPED);
    try
    {
        if (flags & create)
        {
            // Inspect the existing parent before creating a destination.
            Stat parent{}; if (inspect_link(name.parent_path().empty() ? fs::path(L".") : name.parent_path(), &parent, use)) return -1;
            file = pos2gpu::create_storage_file_handle(name, access, flags & exclusive ? CREATE_NEW : OPEN_ALWAYS, attributes,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                use == FileUse::group_plot ? pos2gpu::OutputAccess::destination : pos2gpu::OutputAccess::private_record);
        }
        else file = ::CreateFileW(pos2gpu::private_storage_path(name).c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, attributes, nullptr);
    }
    catch (std::system_error const& error) { return failed(DWORD(error.code().value())); }
    catch (std::exception const&) { errno = EACCES; return -1; }
    if (file == INVALID_HANDLE_VALUE) return failed();
    Stat value{};
    if (inspect_handle(file, &value, use) || !(dir ? is_directory(value.st_mode) : is_regular(value.st_mode)))
    { int const saved = errno; ::CloseHandle(file); errno = saved ? saved : EINVAL; return -1; }
    int const fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(file), _O_BINARY | _O_NOINHERIT | (flags & read_write ? _O_RDWR : _O_RDONLY));
    if (fd < 0) ::CloseHandle(file); return fd;
}
inline std::mutex locks_mutex;
inline std::unordered_map<int, HANDLE> directory_locks;
inline int close_file(int fd)
{
    { std::lock_guard lock(locks_mutex); auto found = directory_locks.find(fd);
      if (found != directory_locks.end()) { ::CloseHandle(found->second); directory_locks.erase(found); } }
    return ::_close(fd);
}
inline DWORD file_range_lock(HANDLE file, int flags)
{
    // Normal readers never access this byte beyond the largest supported plot.
    OVERLAPPED range{}; range.Offset = UINT32_MAX; range.OffsetHigh = INT32_MAX;
    range.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!range.hEvent) return ::GetLastError();
    BOOL done = flags ? ::LockFileEx(file, LOCKFILE_FAIL_IMMEDIATELY |
        ((flags & lock_exclusive) ? LOCKFILE_EXCLUSIVE_LOCK : 0), 0, 1, 0, &range)
        : ::UnlockFileEx(file, 0, 1, 0, &range);
    if (!done && ::GetLastError() == ERROR_IO_PENDING) {
        DWORD transferred = 0;
        done = ::GetOverlappedResult(file, &range, &transferred, TRUE);
    }
    DWORD const error = done ? ERROR_SUCCESS : ::GetLastError();
    ::CloseHandle(range.hEvent);
    return error;
}
inline int lock_file(int fd, int flags, FileUse use = FileUse::group)
{
    HANDLE const file = handle(fd);
    Stat value{}; bool legacy_id = false;
    if (inspect_handle(file, &value, use, nullptr, &legacy_id)) return -1;
    if (is_directory(value.st_mode)) {
        std::wstring path(32768, L'\0');
        auto const count = ::GetFinalPathNameByHandleW(file, path.data(), DWORD(path.size()), VOLUME_NAME_DOS | FILE_NAME_OPENED);
        if (!count || count >= path.size()) return failed();
        path.resize(count);
        auto const name = fs::path(path) / L".xchplot2.directory.lock";
        // Local paths, SMB aliases and different accounts must all reach the
        // same object. Share modes exclude other holders even on providers
        // without byte-range locks and keep the sentinel from being replaced.
        DWORD const sharing = (flags & lock_exclusive) ? 0 : FILE_SHARE_READ;
        HANDLE const sentinel = ::CreateFileW(name.c_str(), GENERIC_READ, sharing, nullptr, OPEN_ALWAYS,
            FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (sentinel == INVALID_HANDLE_VALUE) {
            DWORD const error = ::GetLastError();
            if (error == ERROR_SHARING_VIOLATION || error == ERROR_LOCK_VIOLATION) return failed(error);
            throw fs::filesystem_error("cannot open the shared plotting lock. Allow each plotting account to open it "
                "and to create it when missing", name, {int(error), std::system_category()});
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!::GetFileInformationByHandle(sentinel, &info)) {
            DWORD const error = ::GetLastError(); ::CloseHandle(sentinel); return failed(error);
        }
        if ((info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
            info.nNumberOfLinks != 1 || info.nFileSizeHigh || info.nFileSizeLow) {
            ::CloseHandle(sentinel);
            throw std::runtime_error("The shared plotting lock must be an empty regular file with a single link: " + path_text(name));
        }
        std::lock_guard lock(locks_mutex);
        if (!directory_locks.emplace(fd, sentinel).second) { ::CloseHandle(sentinel); errno = EBUSY; return -1; }
        return 0;
    }
    DWORD const error = file_range_lock(file, flags);
    if (error) return failed(error);
    if (legacy_id) {
        // Some filters supply a legacy ID and acknowledge every range lock.
        // A second exclusive lock must conflict with our shared or exclusive lock.
        DWORD const overlap = file_range_lock(file, lock_exclusive);
        if (overlap != ERROR_LOCK_VIOLATION && overlap != ERROR_SHARING_VIOLATION) {
            if (!overlap) (void)file_range_lock(file, 0);
            (void)file_range_lock(file, 0);
            if (overlap) return failed(overlap);
            throw std::runtime_error("This filesystem does not enforce file locks. Use a fresh filename for an ordinary plot "
                "or choose a destination that supports file locking for grouped construction and replacement.");
        }
    }
    return 0;
}
inline Count positioned(int fd, void* data, size_t bytes, Offset offset, bool writing)
{
    if (offset < 0) { errno = EINVAL; return -1; }
    OVERLAPPED operation{}; operation.Offset = DWORD(uint64_t(offset)); operation.OffsetHigh = DWORD(uint64_t(offset) >> 32);
    operation.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!operation.hEvent) return failed();
    DWORD transferred = 0; DWORD const count = DWORD(std::min(bytes, max_transfer));
    BOOL success = writing ? ::WriteFile(handle(fd), data, count, &transferred, &operation) : ::ReadFile(handle(fd), data, count, &transferred, &operation);
    DWORD error = success ? ERROR_SUCCESS : ::GetLastError();
    if (!success && error == ERROR_IO_PENDING)
    { success = ::GetOverlappedResult(handle(fd), &operation, &transferred, TRUE); error = success ? ERROR_SUCCESS : ::GetLastError(); }
    ::CloseHandle(operation.hEvent);
    if (!success) { if (!writing && error == ERROR_HANDLE_EOF) return 0; return failed(error); }
    return Count(transferred);
}
inline Count read_at(int fd, void* data, size_t bytes, Offset offset) { return positioned(fd, data, bytes, offset, false); }
inline Count write_at(int fd, void const* data, size_t bytes, Offset offset) { return positioned(fd, const_cast<void*>(data), bytes, offset, true); }
inline Count writev_at(int fd, IoVec const* vectors, int count, Offset offset)
{
    Count total = 0;
    for (int index = 0; index < count; ++index)
    { auto const written = write_at(fd, vectors[index].iov_base, vectors[index].iov_len, offset + total);
      if (written < 0) return total ? total : -1; total += written; if (size_t(written) != vectors[index].iov_len) break; }
    return total;
}
inline Count write_file(int fd, void const* data, size_t bytes)
{
    auto const offset = ::_lseeki64(fd, 0, SEEK_CUR); if (offset < 0) return -1;
    auto const written = write_at(fd, data, bytes, offset);
    if (written > 0 && ::_lseeki64(fd, offset + written, SEEK_SET) < 0) return -1;
    return written;
}
inline int confirm_truncated_allocation(int fd, Offset bytes)
{
    Stat actual{};
    if (inspect_fd(fd, &actual)) return -1;
    if (actual.st_size != bytes || actual.st_blksize <= 0 || actual.st_blocks < 0)
    { errno = EIO; return -1; }
    uint64_t const unit = uint64_t(actual.st_blksize);
    uint64_t const clusters = uint64_t(bytes) / unit + (uint64_t(bytes) % unit != 0);
    if (uint64_t(actual.st_blocks) * 512 > clusters * unit) { errno = ENOTSUP; return -1; }
    return 0;
}
inline int resize_file(int fd, Offset bytes)
{
    if (bytes < 0) { errno = EINVAL; return -1; }
    FILE_STANDARD_INFO current{};
    if (!::GetFileInformationByHandleEx(handle(fd), FileStandardInfo, &current, sizeof(current))) return failed();
    FILE_END_OF_FILE_INFO value{}; value.EndOfFile.QuadPart = bytes;
    if (!::SetFileInformationByHandle(handle(fd), FileEndOfFileInfo, &value, sizeof(value))) return failed();
    // NTFS otherwise retains excess allocation until close, invalidating the
    // controller's saved file guards. Growing still keeps preflight reserves.
    if (bytes <= current.EndOfFile.QuadPart)
    {
        FILE_ALLOCATION_INFO allocation{}; allocation.AllocationSize.QuadPart = bytes;
        if (!::SetFileInformationByHandle(handle(fd), FileAllocationInfo, &allocation, sizeof(allocation)))
        {
            DWORD const error = ::GetLastError();
            if (error != ERROR_INVALID_FUNCTION && error != ERROR_NOT_SUPPORTED && error != ERROR_INVALID_PARAMETER)
                return failed(error);
            // Some volumes release whole clusters when setting EOF alone.
            // Check the handle before accepting the unsupported allocation request.
            return confirm_truncated_allocation(fd, bytes);
        }
    }
    return 0;
}
inline int allocate_file(int fd, int mode, Offset offset, Offset bytes)
{
    if (offset < 0 || bytes < 0 || bytes > INT64_MAX - offset) { errno = EINVAL; return -1; }
    Stat current{}; if (inspect_fd(fd, &current)) return -1;
    int64_t const end = offset + bytes;
    int64_t allocation = end;
    if (mode & punch_hole)
    {
        if (mode != (punch_hole | keep_size) || offset < current.st_size) { errno = ENOTSUP; return -1; }
        allocation = offset; // release only the optional allocation past EOF
    }
    else
    {
        if (mode != 0 && mode != keep_size) { errno = ENOTSUP; return -1; }
        allocation = std::max(allocation, current.st_blocks * 512);
    }
    FILE_ALLOCATION_INFO value{}; value.AllocationSize.QuadPart = std::max(allocation, current.st_size);
    if (!::SetFileInformationByHandle(handle(fd), FileAllocationInfo, &value, sizeof(value))) return failed();
    if (!mode && current.st_size < end) return resize_file(fd, end);
    return 0;
}
inline int flush(int fd, FileUse use = FileUse::group)
{
    Stat value{}; if (inspect_fd(fd, &value, use)) return -1;
    // Windows namespace operations below are write-through requests. There
    // is no POSIX directory-fsync emulation or ignored FlushFileBuffers error.
    if (is_directory(value.st_mode)) return 0;
    return ::FlushFileBuffers(handle(fd)) ? 0 : failed();
}
template <typename Path> inline int rename_file(Path const& from, Path const& to, bool replace = true)
{
    try { pos2gpu::move_private_path(native_path(from), native_path(to), replace); return 0; }
    catch (std::system_error const& error) { return failed(DWORD(error.code().value())); }
    catch (std::exception const&) { errno = EACCES; return -1; }
}
inline int dispose_and_close(HANDLE file)
{
    struct Disposition { DWORD flags; } disposition{1u | 2u};
    // Keep deletion bound to the inspected handle on every provider.
    BOOL deleted = ::SetFileInformationByHandle(file, FILE_INFO_BY_HANDLE_CLASS(21), &disposition, sizeof(disposition));
    DWORD error = deleted ? ERROR_SUCCESS : ::GetLastError();
    if (!deleted && (error == ERROR_NOT_SUPPORTED || error == ERROR_INVALID_FUNCTION || error == ERROR_INVALID_PARAMETER)) {
        // Request deletion on this same checked handle on older providers.
        FILE_DISPOSITION_INFO classic{}; classic.DeleteFile = TRUE;
        deleted = ::SetFileInformationByHandle(file, FileDispositionInfo, &classic, sizeof(classic));
        error = deleted ? ERROR_SUCCESS : ::GetLastError();
    }
    BOOL const closed = ::CloseHandle(file); if (!deleted) return failed(error); return closed ? 0 : failed();
}
template <typename Path> inline int remove_path(Path const& path, bool dir)
{
    HANDLE file = ::CreateFileW(pos2gpu::private_storage_path(native_path(path), dir).c_str(), DELETE | FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_WRITE_THROUGH | (dir ? FILE_FLAG_BACKUP_SEMANTICS : 0), nullptr);
    if (file == INVALID_HANDLE_VALUE) return failed();
    Stat value{}; if (inspect_handle(file, &value) || is_directory(value.st_mode) != dir)
    { int const saved = errno; ::CloseHandle(file); errno = saved ? saved : EINVAL; return -1; }
    return dispose_and_close(file);
}
template <typename Matches> inline int unlink_file_if(fs::path const& path, Matches matches)
{
    auto const name = pos2gpu::private_storage_path(path);
    for (DWORD delay : pos2gpu::reader_retry_delays)
    {
        if (delay) ::Sleep(delay);
        // Wait for a conflicting reader, then exclude writers and renames while
        // checking the revision and disposing of that same native object.
        HANDLE file = ::CreateFileW(name.c_str(), DELETE | FILE_READ_ATTRIBUTES, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_WRITE_THROUGH, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            DWORD const error = ::GetLastError();
            if (error == ERROR_SHARING_VIOLATION) continue;
            return failed(error);
        }
        Stat held{};
        if (inspect_handle(file, &held)) {
            int const error = errno; ::CloseHandle(file); errno = error; return -1;
        }
        static_assert(noexcept(matches(held)));
        if (!is_regular(held.st_mode) || !matches(held)) {
            ::CloseHandle(file); errno = EAGAIN; return -1;
        }
        return dispose_and_close(file);
    }
    return failed(ERROR_SHARING_VIOLATION);
}
template <typename Path> inline int unlink_file(Path const& path) { return remove_path(path, false); }
template <typename Path> inline int remove_directory(Path const& path) { return remove_path(path, true); }
template <typename Path> inline int make_directory(Path const& path, unsigned = 0700)
{
    auto const name = native_path(path); Stat parent{};
    if (inspect_link(name.parent_path().empty() ? fs::path(L".") : name.parent_path(), &parent)) return -1;
    try { pos2gpu::create_private_directory(name); return 0; }
    catch (std::system_error const& error) { return failed(DWORD(error.code().value())); }
    catch (...) { errno = EACCES; return -1; }
}
inline int temp_file(char* pattern)
{
    std::string path(pattern); if (path.size() < 6 || path.substr(path.size() - 6) != "XXXXXX") { errno = EINVAL; return -1; }
    std::random_device random;
    for (unsigned attempt = 0; attempt < 32; ++attempt)
    {
        for (size_t index = path.size() - 6; index < path.size(); ++index) path[index] = "0123456789abcdef"[random() % 16];
        int const fd = open_file(path, create | exclusive | read_write | close_on_exec | no_follow);
        if (fd >= 0) { std::memcpy(pattern, path.c_str(), path.size() + 1); return fd; }
        if (errno != EEXIST) return -1;
    }
    errno = EEXIST; return -1;
}
#else
using Stat = struct stat;
using Space = struct statvfs;
using IoVec = struct iovec;
using Offset = off_t;
using Count = ssize_t;
inline constexpr size_t max_transfer = SSIZE_MAX;
inline constexpr int read_only = O_RDONLY, read_write = O_RDWR, create = O_CREAT, exclusive = O_EXCL;
inline constexpr int directory = O_DIRECTORY, no_follow = O_NOFOLLOW, close_on_exec = O_CLOEXEC;
inline constexpr int lock_shared = LOCK_SH, lock_exclusive = LOCK_EX, lock_nonblocking = LOCK_NB;
#ifdef __linux__
inline constexpr int keep_size = FALLOC_FL_KEEP_SIZE, punch_hole = FALLOC_FL_PUNCH_HOLE;
#endif
inline bool is_regular(unsigned mode) { return S_ISREG(mode); }
inline bool is_directory(unsigned mode) { return S_ISDIR(mode); }
inline long page_size() { return ::sysconf(_SC_PAGESIZE); }
template <typename Path> inline int open_file(Path const& path, int flags, unsigned mode = 0600, FileUse = FileUse::group) { return ::open(native_path(path).c_str(), flags, mode); }
inline int close_file(int fd) { return ::close(fd); }
inline int lock_file(int fd, int flags, FileUse = FileUse::group) { return ::flock(fd, flags); }
template <typename Path> inline int inspect_path(Path const& path, Stat* out) { return ::stat(native_path(path).c_str(), out); }
template <typename Path> inline int inspect_link(Path const& path, Stat* out, FileUse = FileUse::group) { return ::lstat(native_path(path).c_str(), out); }
inline int inspect_fd(int fd, Stat* out, FileUse = FileUse::group) { return ::fstat(fd, out); }
template <typename Path> inline int space_path(Path const& path, Space* out) { return ::statvfs(native_path(path).c_str(), out); }
inline int space_fd(int fd, Space* out) { return ::fstatvfs(fd, out); }
inline Count read_at(int fd, void* data, size_t bytes, Offset offset) { return ::pread(fd, data, bytes, offset); }
inline Count write_at(int fd, void const* data, size_t bytes, Offset offset) { return ::pwrite(fd, data, bytes, offset); }
inline Count writev_at(int fd, IoVec const* vectors, int count, Offset offset) { return ::pwritev(fd, vectors, count, offset); }
inline Count write_file(int fd, void const* data, size_t bytes) { return ::write(fd, data, bytes); }
inline int resize_file(int fd, Offset bytes) { return ::ftruncate(fd, bytes); }
inline int flush(int fd, FileUse = FileUse::group)
{
    int result;
#ifdef __APPLE__
    // Darwin fsync alone can leave a completed publication in the drive cache.
    do { result = ::fcntl(fd, F_FULLFSYNC, 0); } while (result && errno == EINTR);
    if (!result || (errno != ENOTSUP && errno != ENOTTY && errno != EINVAL)) return result;
#endif
    do { result = ::fsync(fd); } while (result && errno == EINTR);
#ifdef __linux__
    if (result && (errno == EINVAL || errno == EOPNOTSUPP || errno == ENOSYS)) {
        // Some drivers only implement a filesystem-wide writeback barrier.
        // Keep I/O and capacity errors from either barrier visible to callers.
        int const error = errno;
        Stat info{};
        if (::fstat(fd, &info)) return -1;
        if (S_ISREG(info.st_mode) || S_ISDIR(info.st_mode)) {
            do { result = ::syncfs(fd); } while (result && errno == EINTR);
            return result;
        }
        errno = error;
    }
#endif
    return result;
}
#ifdef __linux__
inline int allocate_file(int fd, int mode, Offset offset, Offset bytes) { return ::fallocate(fd, mode, offset, bytes); }
#endif
inline int rename_no_replace_at(int from_directory, char const* from, int to_directory, char const* to)
{
#if defined(__linux__) && defined(__GLIBC__)
    return ::renameat2(from_directory, from, to_directory, to, RENAME_NOREPLACE);
#elif defined(__linux__) && defined(SYS_renameat2) && defined(RENAME_NOREPLACE)
    // musl exposes the kernel operation without a libc wrapper.
    return int(::syscall(SYS_renameat2, from_directory, from, to_directory, to, RENAME_NOREPLACE));
#elif defined(__APPLE__)
    return ::renameatx_np(from_directory, from, to_directory, to, RENAME_EXCL);
#else
    errno = ENOTSUP; return -1;
#endif
}
template <typename Path> inline int rename_file(Path const& from, Path const& to, bool replace = true)
{
    if (replace) return ::rename(native_path(from).c_str(), native_path(to).c_str());
    return rename_no_replace_at(AT_FDCWD, native_path(from).c_str(), AT_FDCWD, native_path(to).c_str());
}
template <typename Path> inline int unlink_file(Path const& path) { return ::unlink(native_path(path).c_str()); }
template <typename Path> inline int remove_directory(Path const& path) { return ::rmdir(native_path(path).c_str()); }
template <typename Path> inline int make_directory(Path const& path, unsigned mode = 0700) { return ::mkdir(native_path(path).c_str(), mode); }
inline int temp_file(char* pattern)
{
    // A child must not retain a writer lock or an unlinked scratch file.
#ifdef __linux__
    return ::mkostemp(pattern, close_on_exec);
#else
    int const fd = ::mkstemp(pattern);
    if (fd < 0 || !::fcntl(fd, F_SETFD, FD_CLOEXEC)) return fd;
    int const error = errno;
    ::close(fd); ::unlink(pattern);
    errno = error;
    return -1;
#endif
}
#endif

// Only for completed regular files under a disposable private temporary name.
// A link publishes all bytes atomically even if this filesystem lacks exclusive
// rename. After interruption the extra temporary name is safe to discard.
inline int publish_temporary_file(fs::path const& from, fs::path const& to, bool replace = false,
                                  bool* published = nullptr)
{
    int const result = rename_file(from, to, replace);
    if (!result && published) *published = true;
#ifndef _WIN32
    if (result && !replace && (errno == ENOSYS || errno == ENOTSUP || errno == EOPNOTSUPP || errno == EINVAL)) {
        if (::link(from.c_str(), to.c_str())) return -1;
        if (published) *published = true;
        return ::unlink(from.c_str());
    }
#endif
    return result;
}

inline auto modified_time(Stat const& value)
{
#ifdef __APPLE__
    return value.st_mtimespec;
#else
    return value.st_mtim;
#endif
}
inline auto changed_time(Stat const& value)
{
#ifdef __APPLE__
    return value.st_ctimespec;
#else
    return value.st_ctim;
#endif
}
template<class Time> inline bool same_time(Time a, Time b)
{ return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec; }
inline bool same_file(Stat const& a, Stat const& b)
{
#ifdef _WIN32
    return a.st_dev == b.st_dev && a.st_ino_high == b.st_ino_high && native_inode_low(a) == native_inode_low(b);
#else
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
#endif
}

// A FUSE or network client can retain the former link count separately at
// each name. Publication checks need a current observation of that entry.
#ifndef _WIN32
inline int inspect_publication_at(int directory, char const* name, Stat* out)
{
#ifdef __linux__
    int const flags = *name ? AT_SYMLINK_NOFOLLOW : AT_EMPTY_PATH;
    struct statx current{};
    int const status = ::statx(directory, name, flags | AT_STATX_FORCE_SYNC, STATX_BASIC_STATS, &current);
    if (status && errno != ENOSYS && errno != EOPNOTSUPP && errno != EINVAL) return -1;
#endif
    int const result = *name ? ::fstatat(directory, name, out, AT_SYMLINK_NOFOLLOW) : ::fstat(directory, out);
#ifdef __linux__
    if (!result && !status && (current.stx_mask & (STATX_INO | STATX_NLINK)) == (STATX_INO | STATX_NLINK) &&
        (out->st_ino != current.stx_ino || out->st_nlink != current.stx_nlink)) { errno = ESTALE; return -1; }
#endif
    return result;
}
#endif
template<typename Path> inline int inspect_publication_link(Path const& path, Stat* out, FileUse use = FileUse::group)
{
#ifdef __linux__
    (void)use; return inspect_publication_at(AT_FDCWD, native_path(path).c_str(), out);
#else
    return inspect_link(path, out, use);
#endif
}
inline int inspect_publication_fd(int fd, Stat* out, FileUse use = FileUse::group)
{
#ifdef __linux__
    (void)use; return inspect_publication_at(fd, "", out);
#else
    return inspect_fd(fd, out, use);
#endif
}

// Only advise away complete pages after the checkpoint is durable. A page
// spanning a boundary can still contain input or the next append.
inline void release_clean(int fd, uint64_t begin, uint64_t end, uint64_t alignment)
{
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (!alignment || begin >= end) return;
    uint64_t const remainder = begin % alignment;
    if (remainder) begin += std::min(end - begin, alignment - remainder);
    end -= end % alignment;
    if (begin < end) (void)::posix_fadvise(fd, Offset(begin), Offset(end - begin), POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)begin; (void)end; (void)alignment;
#endif
}

// Own the descriptor through both operations. A failed close can also report
// delayed I/O errors, and must never be retried on a possibly reused fd.
inline void sync_and_close(int fd, fs::path const& path, char const* description, FileUse use = FileUse::group)
{
    int const sync_error = flush(fd, use) ? errno : 0;
    int const close_error = close_file(fd) ? errno : 0;
    if (sync_error) throw fs::filesystem_error(std::string("sync ") + description, path, {sync_error, std::generic_category()});
    if (close_error) throw fs::filesystem_error(std::string("close ") + description, path, {close_error, std::generic_category()});
}
inline void sync_directory(fs::path const& path, char const* description, int traversal = no_follow, Stat* observed = nullptr,
                           FileUse use = FileUse::group)
{
    auto const name = path.empty() ? fs::path(".") : path;
    int const fd = open_file(name, read_only | directory | close_on_exec | traversal, 0600, use);
    if (fd < 0) throw fs::filesystem_error(std::string("open ") + description, name, {errno, std::generic_category()});
    if (observed && inspect_fd(fd, observed, use)) {
        int const error = errno;
        close_file(fd);
        throw fs::filesystem_error(std::string("inspect ") + description, name, {error, std::generic_category()});
    }
    sync_and_close(fd, name, description, use);
}
} // namespace group_grow::file_io
