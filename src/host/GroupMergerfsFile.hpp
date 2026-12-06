// Read-only backing-file identity for a local mergerfs mount.
#pragma once
#include "host/GroupMounts.hpp"
#ifdef __linux__
#include <linux/magic.h>
#include <sys/vfs.h>
#include <sys/xattr.h>

namespace group_grow
{
inline bool is_mergerfs_mount(FarmingMountInfo const& mount)
{ return mount.type == "fuse.mergerfs" || (mount.type == "fuse" && mount.source == "mergerfs"); }

namespace placement_detail
{
template<class Read> inline std::optional<std::string> attribute_value(Read read, bool allow_list = false)
{
    auto const size = read(nullptr, 0);
    if (size <= 0 || size > 65536) return {}; // Linux XATTR_SIZE_MAX.
    std::string text(size_t(size), '\0');
    if (read(text.data(), size_t(size)) != size) return {};
    if (!text.empty() && text.back() == '\0') text.pop_back();
    if (!allow_list && text.find('\0') != text.npos) return {};
    return text;
}
inline std::optional<std::string> attribute(int fd, char const* name, bool allow_list = false)
{
    return attribute_value([&](void* data, size_t size) { return ::fgetxattr(fd, name, data, size); }, allow_list);
}
inline bool contains_native_name(std::string_view list, std::string_view name)
{
    while (!list.empty())
    {
        auto const end = list.find('\0');
        if (list.substr(0, end) == name) return true;
        if (end == list.npos) break;
        list.remove_prefix(end + 1);
    }
    return false;
}
// Only a single native object can establish identity across a rename. Keep
// the public descriptor and recheck the server's mapping after the native open.
inline std::optional<farm::inventory_detail::Handle> pin_mergerfs_object(int fd, bool directory,
    std::filesystem::path const* required_branch, std::filesystem::path* observed_branch)
{
    namespace fs = std::filesystem;
    namespace native = farm::inventory_detail;
    struct statfs format{};
    struct stat visible{};
    auto matches_type = [directory](mode_t mode) { return directory ? S_ISDIR(mode) : S_ISREG(mode); };
    if (::fstatfs(fd, &format) || uint32_t(format.f_type) != file_io::fuse_magic ||
        ::fstat(fd, &visible) || !matches_type(visible.st_mode)) return {};
    auto const mount = farming_mount_info(fd);
    if (!mount || !is_mergerfs_mount(*mount)) return {};
    auto const base = required_branch ? std::optional(required_branch->native()) : attribute(fd, "user.mergerfs.basepath");
    auto const relative = attribute(fd, "user.mergerfs.relpath");
    auto const all = attribute(fd, "user.mergerfs.allpaths", required_branch != nullptr);
    if (!base || !relative || !all || (!required_branch && all != attribute(fd, "user.mergerfs.fullpath"))) return {};
    fs::path const root(*base), path(*relative);
    if (!root.is_absolute() || root != root.lexically_normal()) return {};
    auto const name = path.relative_path();
    if (name.empty() || name != name.lexically_normal() || *name.begin() == ".." ||
        !contains_native_name(*all, (root / name).native())) return {};
    try
    {
        native::RootHandle parent((root / name).parent_path());
        native::Handle handle(::openat(parent.handle.fd, name.filename().c_str(), O_RDONLY | O_CLOEXEC |
            O_NOFOLLOW | O_NONBLOCK | (directory ? O_DIRECTORY : 0)));
        auto const backed = native::stat(handle);
        struct stat named{}, after{};
        if (!matches_type(backed.st_mode) || ::fstatat(parent.handle.fd, name.filename().c_str(), &named, AT_SYMLINK_NOFOLLOW) ||
            !file_io::same_file(named, backed) || ::fstat(fd, &after) || !file_io::same_file(visible, after) ||
            !matches_type(after.st_mode) || after.st_uid != backed.st_uid || after.st_gid != backed.st_gid ||
            (!directory && (after.st_size != backed.st_size || after.st_mtim.tv_sec != backed.st_mtim.tv_sec ||
                            after.st_mtim.tv_nsec != backed.st_mtim.tv_nsec)) ||
            all != attribute(fd, "user.mergerfs.allpaths", required_branch != nullptr) ||
            relative != attribute(fd, "user.mergerfs.relpath") ||
            (!required_branch && (all != attribute(fd, "user.mergerfs.fullpath") ||
                                  base != attribute(fd, "user.mergerfs.basepath")))) return {};
        if (observed_branch) *observed_branch = root;
        return handle;
    }
    catch (native::OpenFileLimit const&) { throw; }
    catch (std::runtime_error const&) { return {}; }
}
} // namespace placement_detail

inline std::optional<farm::inventory_detail::Handle> pin_mergerfs_file(int fd, std::filesystem::path* branch = nullptr)
{ return placement_detail::pin_mergerfs_object(fd, false, nullptr, branch); }
inline std::optional<farm::inventory_detail::Handle> pin_mergerfs_directory(int fd)
{ return placement_detail::pin_mergerfs_object(fd, true, nullptr, nullptr); }
inline std::optional<farm::inventory_detail::Handle> pin_mergerfs_directory(int fd, std::filesystem::path const& branch)
{ return placement_detail::pin_mergerfs_object(fd, true, &branch, nullptr); }
} // namespace group_grow
#endif
