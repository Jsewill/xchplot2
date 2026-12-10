// Linux mount records used by destination discovery, exclusions and recovery.
#pragma once
#include "host/GroupFarmFile.hpp"
#include <array>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#ifdef __linux__
#include <sys/syscall.h>
#if __has_include(<linux/openat2.h>)
#include <linux/openat2.h>
#endif
#endif

namespace group_grow
{
inline constexpr size_t farming_mount_record_bytes = 65536;
inline std::string farming_mount_field(std::string_view field)
{
    std::string decoded;
    for (size_t i = 0; i < field.size(); ++i)
    {
        if (field[i] == '\\' && i + 3 < field.size() && field[i + 1] >= '0' && field[i + 1] <= '7' &&
            field[i + 2] >= '0' && field[i + 2] <= '7' && field[i + 3] >= '0' && field[i + 3] <= '7')
        {
            decoded.push_back(char((field[i + 1] - '0') * 64 + (field[i + 2] - '0') * 8 + field[i + 3] - '0'));
            i += 3;
        }
        else decoded.push_back(field[i]);
    }
    return decoded;
}
template<typename Visit>
inline void visit_farming_mounts(std::istream& mounts, Visit visit, std::function<void()> const& check = {})
{
    // The identifying fields include two octal-escaped Linux paths. The
    // trailing filesystem-specific options can be much larger (e.g. overlay).
    std::array<char, farming_mount_record_bytes> line;
    while (mounts.good())
    {
        if (check) check();
        mounts.getline(line.data(), line.size());
        if (!mounts.gcount()) break;
        bool continued = mounts.fail() && !mounts.eof() && !mounts.bad();
        std::istringstream row(line.data());
        uint64_t id, parent; std::string device, root, mount, options;
        farm::inventory_detail::require(bool(row >> id >> parent >> device >> root >> mount >> options) && !(continued && row.eof()),
            "cannot parse mounted filesystem list");
        visit(id, parent, device, file_io::native_path(farming_mount_field(root)), file_io::native_path(farming_mount_field(mount)), options);
        while (continued)
        {
            if (check) check();
            mounts.clear(); mounts.getline(line.data(), line.size());
            continued = mounts.fail() && !mounts.eof() && !mounts.bad();
        }
    }
    farm::inventory_detail::require(mounts.eof() && !mounts.bad(), "cannot read mounted filesystem list");
}

#ifdef __linux__
inline std::filesystem::path farming_path_on_mount(std::filesystem::path const& path, std::filesystem::path const& mount,
                                                   std::filesystem::path const& origin)
{
    auto const suffix = path.lexically_relative(mount);
    farm::inventory_detail::require(!suffix.empty() && *suffix.begin() != "..", "farm mount changed while resolving a destination");
    auto result = suffix == "." ? origin : origin / suffix;
    if (result != result.root_path() && result.filename().empty()) result = result.parent_path();
    return result;
}

inline std::optional<uint64_t> farming_proc_mount_id(int fd)
{
    std::ifstream info("/proc/self/fdinfo/" + std::to_string(fd));
    for (std::string field; info >> field;) {
        if (field == "mnt_id:") {
            uint64_t id;
            if (info >> id) return id;
            break;
        }
        info.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return {};
}

inline std::optional<uint64_t> farming_mount_id(int fd)
{
#ifdef STATX_MNT_ID
    struct statx native{};
    if (!::statx(fd, "", AT_EMPTY_PATH, STATX_MNT_ID, &native) && (native.stx_mask & STATX_MNT_ID))
        return native.stx_mnt_id;
#endif
    return farming_proc_mount_id(fd);
}

// An optional observer may identify a resident directory through the VFS
// and procfs. Opening the filesystem or requesting its attributes can wait
// on a cold drive, automounter or disconnected file server.
inline std::optional<uint64_t> farming_cached_mount(std::filesystem::path const& path, int flags)
{
#if defined(SYS_openat2) && defined(RESOLVE_CACHED)
    struct open_how how{}; how.flags = O_PATH | O_CLOEXEC | flags;
    how.resolve = RESOLVE_CACHED | RESOLVE_NO_SYMLINKS;
    auto const fd = int(::syscall(SYS_openat2, AT_FDCWD, path.c_str(), &how, sizeof(how)));
    if (fd >= 0) { farm::inventory_detail::Handle pin(fd); return farming_proc_mount_id(fd); }
#else
    (void)path; (void)flags;
#endif
    return {};
}
inline std::optional<uint64_t> farming_cached_directory_mount(std::filesystem::path const& path)
{ return farming_cached_mount(path, O_DIRECTORY); }

struct FarmingMountTable
{
    using Path = std::filesystem::path;
    // mountinfo gives each bind mount its root *inside* the filesystem.
    // A subtree can be bound without any of its original ancestors appearing
    // in the visible name. Compare those filesystem-relative directories.
    struct Mount { uint64_t parent; std::string device; Path root, point; };
    std::map<uint64_t, Mount> records;
    using Location = std::pair<std::string, Path>;
    static Location location(Mount const& mount, Path const& path)
    {
        return {mount.device, farming_path_on_mount(path, mount.point, mount.root)};
    }
    Location location(Path const& path) const
    {
        auto parent = path;
        for (;; parent = parent.parent_path())
        {
            int fd = ::open(parent.c_str(), O_PATH | O_CLOEXEC);
            if (fd >= 0)
            {
                struct Close { int fd; ~Close() { ::close(fd); } } close{fd};
                auto const id = farming_mount_id(fd);
                farm::inventory_detail::require(id && records.contains(*id), "mount changed while resolving farm storage");
                return location(records.at(*id), path);
            }
            farm::inventory_detail::require((errno == ENOENT || errno == ENOTDIR) && parent != parent.root_path(),
                "cannot inspect farm storage path: " + file_io::path_text(path));
        }
    }
    FarmingMountTable()
    {
        std::ifstream mounts("/proc/self/mountinfo");
        farm::inventory_detail::require(mounts.is_open(), "cannot open mounted filesystem list");
        visit_farming_mounts(mounts, [&](auto id, auto parent, auto const& device, auto root, auto point, auto const&)
            { records.emplace(id, Mount{parent, device, std::move(root), std::move(point)}); });
    }
};

struct FarmingMountInfo
{
    std::filesystem::path root, point;
    std::string type, source, options;
};
inline std::optional<FarmingMountInfo> farming_mount_info(std::istream& mounts, uint64_t wanted)
{
    std::array<char, farming_mount_record_bytes> line;
    while (mounts.getline(line.data(), line.size()) || mounts.gcount())
    {
        if (mounts.fail() && !mounts.eof())
        {
            if (mounts.bad()) break;
            mounts.clear(); mounts.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            continue;
        }
        std::istringstream in(line.data());
        uint64_t id;
        if (!(in >> id) || id != wanted) continue;
        std::string parent, dev, root, point, field, type, source, options;
        if (!(in >> parent >> dev >> root >> point >> field)) return {};
        while (in >> field && field != "-") {}
        if (!(in >> type >> source >> options)) return {};
        return FarmingMountInfo{file_io::native_path(farming_mount_field(root)), file_io::native_path(farming_mount_field(point)),
            std::move(type), farming_mount_field(source), std::move(options)};
    }
    return {};
}
inline std::optional<FarmingMountInfo> farming_mount_info(int fd)
{
    auto const id = farming_mount_id(fd);
    if (!id) return {};
    std::ifstream mounts("/proc/self/mountinfo");
    return farming_mount_info(mounts, *id);
}
#endif
} // namespace group_grow
