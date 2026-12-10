#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <system_error>
#include <utility>
#ifdef _WIN32
#include "host/WindowsFile.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include "host/GroupFile.hpp"
#endif

namespace pos2gpu {

inline bool unsupported_reservation(int error)
{
    return error == ENOTSUP || error == ENOSYS || error == EINVAL;
}

// The caller owns this file exclusively and permits extending its logical end.
// Never use this for a recovery transaction that must preserve the old EOF.
template<class Write>
bool reserve_private_file(int fd, std::uint64_t bytes, Write write)
{
    auto allocation = [&]() -> std::pair<std::uint64_t, std::uint64_t> {
#ifdef _WIN32
        FILE_STANDARD_INFO info{};
        if (!::GetFileInformationByHandleEx(reinterpret_cast<HANDLE>(::_get_osfhandle(fd)), FileStandardInfo, &info, sizeof(info)))
            throw std::system_error(int(::GetLastError()), std::system_category(), "inspect private file allocation");
        return {std::uint64_t(info.EndOfFile.QuadPart), std::uint64_t(info.AllocationSize.QuadPart)};
#else
        struct stat info{};
        if (::fstat(fd, &info)) throw std::system_error(errno, std::generic_category(), "inspect private file allocation");
        return {std::uint64_t(info.st_size), std::uint64_t(info.st_blocks) * 512};
#endif
    };
    auto const [size, occupied] = allocation();
    if (size >= bytes) return occupied >= size;
    auto confirmed = [&] {
        auto const [length, allocated] = allocation();
        return length == bytes && allocated >= bytes;
    };
#if defined(__linux__)
    if (bytes > std::uint64_t(std::numeric_limits<off_t>::max()))
        throw std::system_error(EFBIG, std::generic_category(), "reserve private file");
    // A filesystem can support ordinary allocation without KEEP_SIZE. Try the
    // kernel directly so libc cannot issue a separate write for each block,
    // bypassing the caller's cancellation and farm I/O limits.
    int result;
    do { result = group_grow::file_io::allocate_file(fd, 0, static_cast<off_t>(size), static_cast<off_t>(bytes - size)); }
    while (result && errno == EINTR);
    if (!result) return occupied >= size || confirmed();
    int const error = errno;
    if (!unsupported_reservation(error)) throw std::system_error(error, std::generic_category(), "reserve private file");
#endif
    static constexpr std::array<std::uint8_t, 256 << 10> zeros{};
    for (auto offset = size; offset < bytes;) {
        auto const count = std::min<std::uint64_t>(bytes - offset, zeros.size());
        write(offset, zeros.data(), std::size_t(count));
        offset += count;
    }
#ifdef _WIN32
    if (::_commit(fd)) throw std::system_error(errno, std::generic_category(), "flush private file allocation");
#else
    int status;
    do { status = group_grow::file_io::flush(fd, group_grow::file_io::FileUse::ordinary); } while (status && errno == EINTR);
    if (status) throw std::system_error(errno, std::generic_category(), "flush private file allocation");
#endif
    return confirmed();
}

} // namespace pos2gpu
