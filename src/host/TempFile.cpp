#include "host/PlotRuntimeOptions.hpp"
// TempFile.cpp — see header for design.

#include "host/TempFile.hpp"
#include "host/FileReservation.hpp"
#include "host/GroupFile.hpp"
#include "host/WindowsFile.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#ifndef _WIN32
#include <sys/mman.h>
#ifdef __APPLE__
#include <sys/mount.h>
#else
#include <sys/vfs.h>    // statfs / struct statfs — dir_is_ram_backed
#endif
#include <unistd.h>
#ifdef __linux__
#include <linux/magic.h>
#endif
#endif

namespace pos2gpu {

#ifdef _WIN32
namespace {

// Each operation owns an event and offset. Sharing a seek position would race
// when SpillEngine writes disjoint ranges from several worker threads.
DWORD transfer_at(int fd, std::uint64_t offset, void* data, std::size_t bytes, bool write)
{
    OVERLAPPED operation{};
    operation.Offset = static_cast<DWORD>(offset);
    operation.OffsetHigh = static_cast<DWORD>(offset >> 32);
    operation.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!operation.hEvent)
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "TempFile event");
    struct Cleanup {
        HANDLE event;
        ~Cleanup() { ::CloseHandle(event); }
    } cleanup{operation.hEvent};
    HANDLE const file = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    DWORD transferred = 0;
    DWORD const count = static_cast<DWORD>(std::min<std::size_t>(bytes, MAXDWORD));
    BOOL ok = write ? ::WriteFile(file, data, count, &transferred, &operation)
                    : ::ReadFile(file, data, count, &transferred, &operation);
    if (!ok && ::GetLastError() == ERROR_IO_PENDING)
        ok = ::GetOverlappedResult(file, &operation, &transferred, TRUE);
    if (!ok) {
        DWORD const error = ::GetLastError();
        if (!write && error == ERROR_HANDLE_EOF) return 0;
        throw std::system_error(static_cast<int>(error), std::system_category(),
            write ? "TempFile::pwrite_at" : "TempFile::pread_at");
    }
    return transferred;
}

} // namespace
#endif

namespace {

// A block count covers the entire file, including allocations beyond EOF.
// After writing the private tail, check the actual range that will be mapped.
bool mapping_range_backed(int fd, std::uint64_t bytes)
{
#ifdef __linux__
    struct statfs fs{};
    if (::fstatfs(fd, &fs))
        throw std::system_error(errno, std::generic_category(), "inspect spill filesystem");
    auto const type = static_cast<unsigned>(fs.f_type);
    if (type == TMPFS_MAGIC) {
        // shmem implements SEEK_HOLE from its page map. Other filesystems may
        // legally return EOF even for a completely sparse file.
        off_t const position = ::lseek(fd, 0, SEEK_CUR);
        if (position == -1) throw std::system_error(errno, std::generic_category(), "inspect spill file position");
        off_t const hole = ::lseek(fd, 0, SEEK_HOLE);
        if (hole == -1) {
            if (errno == ENXIO) return false;
            throw std::system_error(errno, std::generic_category(), "inspect spill file holes");
        }
        if (::lseek(fd, position, SEEK_SET) == -1)
            throw std::system_error(errno, std::generic_category(), "restore spill file position");
        return static_cast<std::uint64_t>(hole) >= bytes;
    }

    if (type == BTRFS_SUPER_MAGIC) {
        // Even an exclusive Btrfs data extent normally needs new blocks on
        // overwrite. An unshared NOCOW file can reuse its existing blocks.
        int flags = 0;
        if (::ioctl(fd, FS_IOC_GETFLAGS, &flags)) {
            if (group_grow::file_io::extent_map_unavailable(errno)) return false;
            throw std::system_error(errno, std::generic_category(), "inspect spill file flags");
        }
        if (!(flags & FS_NOCOW_FL)) return false;
    } else if (type != EXT4_SUPER_MAGIC && type != XFS_SUPER_MAGIC &&
               type != MSDOS_SUPER_MAGIC && type != group_grow::file_io::exfat_magic) {
        // FIEMAP describes the current blocks. Stacked, remote and unfamiliar
        // filesystems can still need new space to overwrite a private extent.
        return false;
    }
    std::uint64_t covered = 0;
    bool const mapped = group_grow::file_io::inspect_file_extents(fd, bytes, FIEMAP_FLAG_SYNC, [&](auto const& extent) {
        // Unwritten extents have reserved blocks and read as zero. Count only
        // contiguous private extents with a known, unencoded allocation.
        constexpr unsigned allowed = FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_UNWRITTEN | FIEMAP_EXTENT_MERGED;
        if (!(extent.fe_flags & ~allowed) && extent.fe_logical == covered)
            covered += std::min<std::uint64_t>(bytes - covered, extent.fe_length);
    }, "inspect spill file extents");
    return mapped && covered == bytes;
#elif defined(_WIN32)
    HANDLE const file = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
    BY_HANDLE_FILE_INFORMATION info{};
    FILE_STANDARD_INFO size{};
    if (!::GetFileInformationByHandle(file, &info) ||
        !::GetFileInformationByHandleEx(file, FileStandardInfo, &size, sizeof(size)))
        throw std::system_error(int(::GetLastError()), std::system_category(), "inspect spill file allocation");
    // These local formats allocate the full range of a regular, non-sparse
    // file. Remote, copy-on-write and unfamiliar volumes need native reservation.
    wchar_t volume[64]{}, format[32]{};
    DWORD features = 0;
    if (!::GetFinalPathNameByHandleW(file, volume, 64, VOLUME_NAME_GUID) ||
        !::GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, &features, format, 32) ||
        (features & FILE_SUPPORTS_BLOCK_REFCOUNTING) || (info.dwFileAttributes &
            (FILE_ATTRIBUTE_SPARSE_FILE | FILE_ATTRIBUTE_COMPRESSED | FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_INTEGRITY_STREAM)))
        return false;
    return (!_wcsicmp(format, L"NTFS") || !_wcsicmp(format, L"FAT") || !_wcsicmp(format, L"FAT32") || !_wcsicmp(format, L"exFAT")) &&
           size.EndOfFile.QuadPart >= static_cast<LONGLONG>(bytes) && size.AllocationSize.QuadPart >= static_cast<LONGLONG>(bytes);
#else
    // The Linux and Windows GPU backends provide the allocation checks above.
    (void)fd; (void)bytes;
    return false;
#endif
}

} // namespace

std::string TempFile::resolve_dir(std::string_view explicit_dir)
{
    if (!explicit_dir.empty()) return std::string(explicit_dir);
    if (!plot_runtime_options().temp_directory.empty()) return plot_runtime_options().temp_directory;
#ifdef _WIN32
    if (auto const* p = ::_wgetenv(L"TMPDIR"); p && *p) return group_grow::file_io::path_text(p);
    return group_grow::file_io::path_text(std::filesystem::temp_directory_path());
#else
    if (char const* p = std::getenv("TMPDIR"); p && *p) return p;
    return "/tmp";
#endif
}

bool TempFile::dir_is_ram_backed(std::string const& dir)
{
#ifdef _WIN32
    std::error_code error;
    auto const path = std::filesystem::absolute(group_grow::file_io::native_path(resolve_dir(dir)), error);
    if (error) return false;
    wchar_t volume[MAX_PATH]{};
    if (!::GetVolumePathNameW(path.c_str(), volume, MAX_PATH)) return false;
    return ::GetDriveTypeW(volume) == DRIVE_RAMDISK;
#else
    std::string const resolved = resolve_dir(dir);
    struct statfs st {};
    if (::statfs(resolved.c_str(), &st) != 0) {
        return false;  // can't probe — do not block spilling on an unknown fs
    }
#ifdef __APPLE__
    return std::strcmp(st.f_fstypename, "tmpfs") == 0 || std::strcmp(st.f_fstypename, "ramfs") == 0;
#else
    // RAM-backed filesystem magics (linux/magic.h), hardcoded so the check
    // has no dependency on that header across toolchains. Compare the low 32
    // bits: f_type's width and signedness vary by platform, but every magic
    // is a 32-bit constant, so a truncating cast matches without sign-
    // extension surprises.
    unsigned const     fsmagic         = static_cast<unsigned>(st.f_type);
    constexpr unsigned kTmpfsMagic     = 0x01021994u;
    constexpr unsigned kRamfsMagic     = 0x858458f6u;
    constexpr unsigned kHugetlbfsMagic = 0x958458f6u;
    return fsmagic == kTmpfsMagic
        || fsmagic == kRamfsMagic
        || fsmagic == kHugetlbfsMagic;
#endif
#endif
}

std::string TempFile::dir_problem(std::string const& dir, bool needs_mapping)
{
    std::string const resolved = resolve_dir(dir);
    try {
        // Exercise the operation the spill will use. An empty file can still be
        // created on a full volume, and some writable shares cannot map files.
        TempFile probe(resolved);
        char const byte = 0;
        probe.pwrite_at(0, &byte, 1);
        // A one-byte file can live inline in metadata even when the volume
        // provides private data extents for the spill's page-sized mappings.
        if (needs_mapping) probe.map(static_cast<std::size_t>(std::max(4096L, group_grow::file_io::page_size())));
        return {};
    } catch (std::exception const& e) {
        return e.what();
    }
}

void TempFile::bump_high_water(std::uint64_t end) noexcept
{
    // Relaxed is enough: nothing is published through this value — it is a
    // diagnostic ceiling, not a handshake. The loop is what matters, because
    // several workers can be raising it at once.
    std::uint64_t cur = high_water_.load(std::memory_order_relaxed);
    while (end > cur &&
           !high_water_.compare_exchange_weak(cur, end,
                                              std::memory_order_relaxed,
                                              std::memory_order_relaxed)) {
        // cur was reloaded by compare_exchange_weak; retry unless someone
        // else already pushed the mark past `end`.
    }
}

TempFile::TempFile(std::string_view dir)
{
    std::string base = resolve_dir(dir);
#ifdef _WIN32
    std::string templ = group_grow::file_io::path_text(group_grow::file_io::native_path(base) / "xchplot2-spill-XXXXXX");
#else
    if (base.back() == '/') base.pop_back();
    std::string templ = base + "/xchplot2-spill-XXXXXX";
#endif
    std::string buf(templ);
#ifdef _WIN32
    fd_ = create_private_temp(buf, FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE);
    path_ = std::move(buf);
#else
    fd_ = group_grow::file_io::temp_file(buf.data());
    if (fd_ < 0) {
        int const e = errno;
        throw std::runtime_error(
            "TempFile: mkstemp(" + templ + ") failed: " + std::strerror(e));
    }
    path_ = buf;
    // Unlink immediately so the file disappears on crash.
    if (::unlink(path_.c_str()) != 0) {
        int const e = errno;
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error(
            "TempFile: unlink(" + path_ + ") failed: " + std::strerror(e));
    }
#endif
}

TempFile::~TempFile()
{
    unmap();
    if (fd_ >= 0) {
#ifdef _WIN32
        ::_close(fd_);
#else
        ::close(fd_);
#endif
        fd_ = -1;
    }
}

TempFile::TempFile(TempFile&& other) noexcept
    : fd_(other.fd_)
    , path_(std::move(other.path_))
    , high_water_(other.high_water_.load(std::memory_order_relaxed))
    , map_(other.map_)
    , map_bytes_(other.map_bytes_)
{
    other.fd_ = -1;
    other.high_water_.store(0, std::memory_order_relaxed);
    other.map_ = nullptr;
    other.map_bytes_ = 0;
}

TempFile& TempFile::operator=(TempFile&& other) noexcept
{
    if (this != &other) {
        unmap();
        if (fd_ >= 0) {
#ifdef _WIN32
            ::_close(fd_);
#else
            ::close(fd_);
#endif
        }
        fd_         = other.fd_;
        path_       = std::move(other.path_);
        high_water_.store(other.high_water_.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
        map_        = other.map_;
        map_bytes_  = other.map_bytes_;
        other.fd_ = -1;
        other.high_water_.store(0, std::memory_order_relaxed);
        other.map_ = nullptr;
        other.map_bytes_ = 0;
    }
    return *this;
}

std::uint64_t TempFile::free_space(std::string const& dir)
{
    std::error_code error;
    return free_space(dir, error);
}

std::uint64_t TempFile::free_space(std::string const& dir, std::error_code& error)
{
    try {
        auto const directory = private_storage_path(group_grow::file_io::native_path(resolve_dir(dir)), true);
        auto const space = std::filesystem::space(directory, error);
        if (!error && space.available == std::uintmax_t(-1)) error = std::make_error_code(std::errc::operation_not_supported);
        return error ? 0 : space.available;
    } catch (std::filesystem::filesystem_error const& e) {
        error = e.code();
        return 0;
    }
}

void TempFile::preallocate(std::uint64_t bytes)
{
    (void)try_preallocate(bytes);
}

bool TempFile::try_preallocate(std::uint64_t bytes)
{
    if (bytes == 0 || fd_ < 0) return true;
#if defined(_WIN32)
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<LONGLONG>::max()))
        throw std::runtime_error("TempFile::preallocate: size exceeds the file offset range");
    HANDLE const file = reinterpret_cast<HANDLE>(::_get_osfhandle(fd_));
    FILE_STANDARD_INFO current{};
    auto unavailable = [&] {
        auto const error = ::GetLastError();
        if (error == ERROR_NOT_SUPPORTED || error == ERROR_INVALID_FUNCTION || error == ERROR_INVALID_PARAMETER) return false;
        throw std::system_error(static_cast<int>(error), std::system_category(), "reserve spill file " + path_);
    };
    if (!::GetFileInformationByHandleEx(file, FileStandardInfo, &current, sizeof(current))) return unavailable();
    // FileAllocationInfo can truncate EOF. Reservation must preserve existing data.
    FILE_ALLOCATION_INFO allocation{};
    allocation.AllocationSize.QuadPart = std::max({static_cast<LONGLONG>(bytes),
        current.AllocationSize.QuadPart, current.EndOfFile.QuadPart});
    FILE_END_OF_FILE_INFO end{};
    end.EndOfFile.QuadPart = std::max(static_cast<LONGLONG>(bytes), current.EndOfFile.QuadPart);
    if (!::SetFileInformationByHandle(file, FileAllocationInfo, &allocation, sizeof(allocation))
        || !::SetFileInformationByHandle(file, FileEndOfFileInfo, &end, sizeof(end)))
        return unavailable();
    return true;
#elif defined(__linux__)
    if (bytes > std::uint64_t(std::numeric_limits<off_t>::max()))
        throw std::system_error(EFBIG, std::generic_category(), "reserve spill file " + path_);
    int status;
    do { status = ::fallocate(fd_, 0, 0, static_cast<off_t>(bytes)); } while (status && errno == EINTR);
    if (!status) return true;
    int const e = errno;
    // Not every filesystem implements it (network mounts, some FUSE, older
    // kernels). That is not an error — the file just grows on demand as it
    // always did, so degrade quietly rather than refusing to spill.
    if (unsupported_reservation(e)) return false;
    throw std::runtime_error(
        "TempFile::preallocate(" + std::to_string(bytes) + ") failed on " +
        path_ + ": " + std::strerror(e) +
        (e == ENOSPC
            ? ". The temp directory cannot hold this spill table. Set --temp-dir "
              "to a directory on a filesystem with more free space."
            : ""));
#else
    return false;
#endif
}

void* TempFile::map(std::size_t bytes)
{
    if (map_) {
        throw std::runtime_error(
            "TempFile::map: already mapped (one mapping per TempFile)");
    }
    if (bytes == 0) return nullptr;
    // A sparse extension can SIGBUS on the first store after the disk fills.
    // Reserve the mapping before use, preserving data beyond a shorter view.
    std::string const context = "map " + std::to_string(bytes) + " spill bytes on " + path_;
    if (!try_preallocate(bytes)) {
        try {
            (void)reserve_private_file(fd_, bytes, [this](auto offset, auto data, auto size) { pwrite_at(offset, data, size); });
            if (!mapping_range_backed(fd_, bytes))
                throw std::runtime_error("filesystem cannot confirm private backing for the requested writable mapping");
        } catch (std::exception const& error) {
            throw std::runtime_error(context + ": " + error.what() + ". Select a --temp-dir that can reserve storage for writable file mapping");
        }
    }
    auto mapping_error = [&](std::error_code error, bool unsupported) {
        return std::system_error(error, context + (unsupported ? ". Select a --temp-dir that supports writable file mapping" : ""));
    };
#ifdef _WIN32
    HANDLE const file = reinterpret_cast<HANDLE>(::_get_osfhandle(fd_));
    HANDLE const mapping = ::CreateFileMappingW(file, nullptr, PAGE_READWRITE,
        static_cast<DWORD>(std::uint64_t(bytes) >> 32), static_cast<DWORD>(bytes), nullptr);
    auto win_error = [&](DWORD error) {
        return mapping_error({int(error), std::system_category()}, error == ERROR_NOT_SUPPORTED || error == ERROR_INVALID_FUNCTION);
    };
    if (!mapping) throw win_error(::GetLastError());
    void* p = ::MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, bytes);
    DWORD const error = ::GetLastError();
    ::CloseHandle(mapping); // the view retains the mapping until unmap()
    if (!p) throw win_error(error);
#else
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                     MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
        int const e = errno;
        throw mapping_error({e, std::generic_category()}, e == ENODEV || e == EOPNOTSUPP || e == ENOSYS);
    }
#endif
    map_       = p;
    map_bytes_ = bytes;
    bump_high_water(bytes);
    return p;
}

void TempFile::unmap() noexcept
{
    if (map_) {
#ifdef _WIN32
        ::UnmapViewOfFile(map_);
#else
        ::munmap(map_, map_bytes_);
#endif
        map_       = nullptr;
        map_bytes_ = 0;
    }
}

void TempFile::pwrite_at(std::uint64_t offset, void const* data, std::size_t bytes)
{
    auto const* p = static_cast<unsigned char const*>(data);
    std::size_t remaining = bytes;
    std::uint64_t cur = offset;
    while (remaining > 0) {
#ifdef _WIN32
        auto const n = transfer_at(fd_, cur, const_cast<unsigned char*>(p), remaining, true);
#else
        ssize_t const n = ::pwrite(fd_, p, remaining, static_cast<off_t>(cur));
        if (n < 0) {
            if (errno == EINTR) continue;
            int const e = errno;
            throw std::runtime_error(
                "TempFile::pwrite_at(" + std::to_string(offset) + ", " +
                std::to_string(bytes) + ") failed: " + std::strerror(e));
        }
#endif
        if (n == 0) {
            throw std::runtime_error(
                "TempFile::pwrite_at: zero-byte write (disk full?)");
        }
        p         += n;
        cur       += static_cast<std::uint64_t>(n);
        remaining -= static_cast<std::size_t>(n);
    }
    bump_high_water(offset + bytes);
}

void TempFile::pread_at(std::uint64_t offset, void* data, std::size_t bytes)
{
    auto* p = static_cast<unsigned char*>(data);
    std::size_t remaining = bytes;
    std::uint64_t cur = offset;
    while (remaining > 0) {
#ifdef _WIN32
        auto const n = transfer_at(fd_, cur, p, remaining, false);
#else
        ssize_t const n = ::pread(fd_, p, remaining, static_cast<off_t>(cur));
        if (n < 0) {
            if (errno == EINTR) continue;
            int const e = errno;
            throw std::runtime_error(
                "TempFile::pread_at(" + std::to_string(offset) + ", " +
                std::to_string(bytes) + ") failed: " + std::strerror(e));
        }
#endif
        if (n == 0) {
            throw std::runtime_error(
                "TempFile::pread_at: short read at offset " +
                std::to_string(cur) + " (file size " +
                std::to_string(high_water_.load(std::memory_order_relaxed)) + ")");
        }
        p         += n;
        cur       += static_cast<std::uint64_t>(n);
        remaining -= static_cast<std::size_t>(n);
    }
}

} // namespace pos2gpu
