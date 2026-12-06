// Per-file allocation on filesystems which place a new file on one branch.
#pragma once
#include "host/GroupMergerfsFile.hpp"
#include "host/GroupVolumeCapacity.hpp"
#include <algorithm>
#include <charconv>
#include <map>
#ifdef __linux__
#include <linux/magic.h>
#include <sys/vfs.h>
#include <sys/xattr.h>
#endif

namespace group_grow
{
inline uint64_t filesystem_file_bound(uint64_t type, uint64_t block_bytes);

struct FilePlacement
{
    enum class Pool { ordinary, mergerfs, unraid } pool = Pool::ordinary;
    enum class Policy { least, most, first } policy = Policy::least;
    struct Branch
    {
        std::string name;
        uint64_t device, available, minimum, file_limit;
        uint64_t physical_room = UINT64_MAX;
    };
    std::vector<Branch> branches;
    std::vector<std::filesystem::path> backing_directories;
    uint64_t device = 0;
    bool identified = false;
    using Credit = std::map<uint64_t, uint64_t>;
    void credit_source(Credit& credit, int fd, uint64_t bytes) const
    {
        if (auto disk = backing_device(fd))
        {
            auto& value = credit[*disk];
            value += std::min(bytes, UINT64_MAX - value);
        }
    }

    // Unknown and selection-dependent policies use the smallest eligible
    // branch. A file that already exists stays on its backing filesystem.
    std::optional<uint64_t> file_room(Credit const& credit = {}, std::optional<uint64_t> placed = {},
        Credit const& written = {}, std::optional<uint64_t>* selected_disk = nullptr, uint64_t reserve = 0,
        Credit const& pending = {}) const
    {
        if (!identified) return {};
        std::optional<uint64_t> selected;
        uint64_t selected_free = 0;
        std::optional<uint64_t> disk;
        for (auto const& b : branches)
        {
            if (placed && b.device != *placed) continue;
            auto const at = credit.find(b.device);
            auto const extra = at == credit.end() ? 0 : at->second;
            auto free = b.available + std::min(extra, UINT64_MAX - b.available);
            if (auto used = written.find(b.device); used != written.end()) free -= std::min(free, used->second);
            if (!placed && free < b.minimum) continue;
            auto usable = std::min(free, extra ? b.physical_room : UINT64_MAX);
            if (auto at = pending.find(b.device); at != pending.end()) usable -= std::min(usable, at->second);
            auto const bound = std::min(usable - std::min(usable, reserve), b.file_limit);
            if (!selected || (policy == Policy::most && free > selected_free))
            { selected = bound; selected_free = free; disk = b.device; }
            else if (policy == Policy::least || (policy == Policy::most && free == selected_free))
            {
                selected = std::min(*selected, bound);
                if (disk != b.device) disk.reset();
            }
            if (policy == Policy::first) break;
        }
        if (selected_disk) *selected_disk = disk;
        return selected.value_or(0);
    }
    // An opaque choice between known branches may still allow the filesystem
    // to place one new member normally, without risking any source plot.
    bool could_place(uint64_t bytes, uint64_t reserve = 0, Credit const& pending = {}) const
    {
        if (policy != Policy::least || !identified) return false;
        return std::any_of(branches.begin(), branches.end(), [&](Branch const& b) {
            auto const at = pending.find(b.device);
            auto const free = b.available - std::min(b.available, at == pending.end() ? uint64_t(0) : at->second);
            return b.available >= b.minimum && bytes <= b.file_limit && reserve <= free && bytes <= free - reserve;
        });
    }
    std::optional<uint64_t> backing_device(int fd) const;
    static int open_existing(std::filesystem::path const& path)
    {
#ifdef __linux__
        return ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
#else
        return file_io::open_file(path, file_io::read_only | file_io::close_on_exec | file_io::no_follow);
#endif
    }
    void reserve_pending(std::filesystem::path const& path, uint64_t required, bool promised, Credit& pending) const
    {
        auto const fd = open_existing(path);
        if (fd < 0 && errno == ENOENT && !promised) return;
        std::optional<uint64_t> placed;
        if (fd >= 0)
        {
            file_io::Stat st{}; placed = backing_device(fd);
            if (!file_io::inspect_fd(fd, &st) && file_io::is_regular(st.st_mode) && st.st_blocks >= 0 &&
                uint64_t(st.st_blocks) <= UINT64_MAX / 512)
                required -= std::min(required, uint64_t(st.st_blocks) * 512);
            file_io::close_file(fd);
        }
        std::set<uint64_t> charged;
        for (auto const& branch : branches)
            if ((!placed || branch.device == *placed) && charged.insert(branch.device).second)
            {
                auto& used = pending[branch.device];
                used += std::min(required, UINT64_MAX - used);
            }
    }
    bool accepts_file(std::filesystem::path const& file, uint64_t bytes, Credit const& credit, bool retiring,
        uint64_t reserve = 0, Credit const& pending = {}) const
    {
        if (pool == Pool::ordinary) return true;
        // When the server hides its placement, the writer can attempt a new
        // file with its normal recovery protocol. Never approve an early
        // deletion on the strength of the share's aggregate free space.
        if (!identified) return !retiring;
        int const fd = open_existing(file);
        if (fd < 0) return errno == ENOENT && (file_room(credit, {}, {}, nullptr, reserve, pending).value_or(0) >= bytes ||
            (!retiring && could_place(bytes, reserve, pending)));
        auto const placed = backing_device(fd);
        file_io::Stat st{};
        bool const valid = !file_io::inspect_fd(fd, &st) && file_io::is_regular(st.st_mode) && st.st_blocks >= 0;
        file_io::close_file(fd);
        if (!valid) return false;
        if (!placed) return !retiring;
        auto const allocated = uint64_t(st.st_blocks) <= UINT64_MAX / 512 ? uint64_t(st.st_blocks) * 512 : UINT64_MAX;
        for (auto const& b : branches) if (b.device == *placed && bytes > b.file_limit) return false;
        return file_room(credit, placed, {}, nullptr, reserve, pending).value_or(0) >= bytes - std::min(bytes, allocated);
    }
};

#ifdef __linux__
namespace placement_detail
{
namespace fs = std::filesystem;
inline std::optional<uint64_t> byte_value(std::string_view text)
{
    uint64_t value = 0, factor = 1;
    if (text.empty()) return {};
    char last = text.back();
    if (last == 'K' || last == 'M' || last == 'G' || last == 'T')
    {
        factor = uint64_t(1) << (last == 'K' ? 10 : last == 'M' ? 20 : last == 'G' ? 30 : 40);
        text.remove_suffix(1);
    }
    auto const [at, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || at != text.data() + text.size() || value > UINT64_MAX / factor) return {};
    return value * factor;
}
inline std::optional<FilePlacement::Branch> branch(fs::path const& root, std::string name, uint64_t floor)
{
    struct stat info{};
    struct statfs format{};
    file_io::Space space{};
    if (::stat(root.c_str(), &info) || !S_ISDIR(info.st_mode) || ::statfs(root.c_str(), &format) ||
        file_io::space_path(root, &space) || !space.f_frsize || space.f_bavail > UINT64_MAX / space.f_frsize)
        return {};
    if (space.f_flag & ST_RDONLY) return {};
    // A branch can itself be a userspace pool or a remote share hiding its
    // backing drives. Its aggregate free space cannot justify early deletion.
    auto const kind = uint32_t(format.f_type);
    if (kind == file_io::fuse_magic || kind == NFS_SUPER_MAGIC || kind == 0xff534d42u || kind == 0xfe534d42u) return {};
    auto const backing = capacity_detail::backing(root);
    auto available = uint64_t(space.f_bavail) * space.f_frsize;
    for (auto const& limit : backing) if (limit.available) available = std::min(available, *limit.available);
    return FilePlacement::Branch{std::move(name), uint64_t(info.st_dev), available,
        floor, filesystem_file_bound(format.f_type, format.f_bsize), thin_allocation_room(backing)};
}
inline void mergerfs(FilePlacement& result, FarmingMountInfo const& mount, fs::path const& directory)
{
    // The mergerfs control entry implements path-based xattrs but rejects
    // open(2). Pin the mount and address its entry relative to that descriptor.
    int const fd = ::open(mount.point.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return;
    struct stat st{};
    if (::fstat(fd, &st) || uint64_t(st.st_dev) != result.device) { ::close(fd); return; }
    auto const control = "/proc/self/fd/" + std::to_string(fd) + "/.mergerfs";
    auto config = [&](char const* key) {
        return attribute_value([&](void* data, size_t size) { return ::lgetxattr(control.c_str(), key, data, size); });
    };
    auto const branches = config("user.mergerfs.branches");
    auto const create = config("user.mergerfs.func.create");
    auto const floor = config("user.mergerfs.minfreespace");
    ::close(fd);
    if (!branches || mount.root != "/") return;
    auto const minimum = floor ? byte_value(*floor) : std::nullopt;
    if (create == "mfs" || create == "epmfs") result.policy = FilePlacement::Policy::most;
    else if (create == "ff" || create == "epff") result.policy = FilePlacement::Policy::first;
    auto const relative = directory.lexically_relative(mount.point);
    if (relative.empty() || *relative.begin() == "..") return;
    std::istringstream list(*branches);
    bool complete = minimum.has_value() && create.has_value();
    for (std::string item; std::getline(list, item, ':');)
    {
        auto const equal = item.rfind('=');
        if (equal == item.npos) return;
        fs::path const path = item.substr(0, equal);
        if (!path.is_absolute() || path != path.lexically_normal()) return;
        result.backing_directories.push_back((path / relative).lexically_normal());
        auto mode = std::string_view(item).substr(equal + 1);
        auto const comma = mode.find(',');
        auto const reserve = comma == mode.npos ? minimum : byte_value(mode.substr(comma + 1));
        mode = mode.substr(0, comma);
        if (mode == "RO" || mode == "NC") continue;
        if (mode != "RW" || !reserve) { complete = false; continue; }
        std::error_code ec;
        bool const has_path = fs::is_directory(path / relative, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) { complete = false; continue; }
        if (create && create->starts_with("ep") && !has_path) continue;
        auto disk = branch(has_path ? path / relative : path, path.string(), *reserve);
        if (!disk) { complete = false; continue; }
        result.branches.push_back(std::move(*disk));
    }
    result.identified = complete && !branches->empty();
}
// emhttp publishes the active share configuration in state/shares.ini.
// Unknown settings leave all candidate branches in the conservative bound.
struct UnraidShare
{
    std::string mode, primary, secondary, include, exclude;
    bool accepts(std::string const& name, bool disk, bool pools_only = false) const
    {
        if (pools_only && disk) return false;
        if (pools_only && (mode == "no" || mode.empty()))
            return primary.empty() || name == primary || name == secondary;
        if (mode != "no" && mode != "only" && mode != "yes" && mode != "prefer") return true;
        if (!disk) return (mode != "no" && (primary.empty() || name == primary || name == secondary));
        if (mode == "only" || (mode != "no" && !primary.empty() && !secondary.empty())) return false;
        auto listed = [&](std::string const& list) {
            return ("," + list + ",").find("," + name + ",") != std::string::npos;
        };
        return (include.empty() || listed(include)) && !listed(exclude);
    }
};
inline UnraidShare unraid_share(std::istream& config, std::string const& share)
{
    UnraidShare result;
    bool reading = false;
    std::array<char, farming_mount_record_bytes> line;
    while (config.getline(line.data(), line.size()))
    {
        std::string_view field(line.data());
        if (field.ends_with('\r')) field.remove_suffix(1);
        if (field.starts_with('['))
        {
            if (reading) break;
            if (!field.ends_with(']')) continue;
            field.remove_prefix(1); field.remove_suffix(1);
            if (field.size() >= 2 && field.front() == '"' && field.back() == '"')
            { field.remove_prefix(1); field.remove_suffix(1); }
            reading = field == share;
            continue;
        }
        if (!reading) continue;
        auto const equals = field.find('=');
        if (equals == field.npos) continue;
        auto const key = field.substr(0, equals);
        auto value = field.substr(equals + 1);
        if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
        { value.remove_prefix(1); value.remove_suffix(1); }
        if (key == "useCache") result.mode = value;
        else if (key == "cachePool") result.primary = value;
        else if (key == "cachePool2") result.secondary = value;
        else if (key == "include") result.include = value;
        else if (key == "exclude") result.exclude = value;
    }
    if (config.fail() && !config.eof()) return {};
    // Some releases record the only pool under cachePool2.
    if (result.primary.empty()) result.primary.swap(result.secondary);
    return result;
}
inline void unraid(FilePlacement& result, FarmingMountInfo const& mount, fs::path const& directory)
{
    // shfs keeps placement policy in the server. Include every mounted data
    // disk/pool it could select; the smallest available branch also covers
    // split-level, include/exclude and mover decisions. All writes continue
    // through the user share. Never combine disk-share and user-share writes.
    if (mount.point != "/mnt/user" && mount.point != "/mnt/user0") return;
    fs::path const parent = mount.point.parent_path();
    auto const relative = directory.lexically_relative(mount.point);
    std::ifstream config("/var/local/emhttp/shares.ini");
    auto const share = unraid_share(config, relative.empty() ? "" : relative.begin()->string());
    bool pools_only = false;
    std::ifstream state("/var/local/emhttp/var.ini");
    std::array<char, farming_mount_record_bytes> line;
    while (state.getline(line.data(), line.size()))
    {
        std::string_view entry(line.data());
        constexpr std::string_view key = "SYS_ARRAY_SLOTS=";
        if (!entry.starts_with(key)) continue;
        entry.remove_prefix(key.size());
        if (entry.ends_with('\r')) entry.remove_suffix(1);
        if (entry.size() >= 2 && entry.front() == '"' && entry.back() == '"')
        { entry.remove_prefix(1); entry.remove_suffix(1); }
        if (auto slots = capacity_detail::number(entry)) pools_only = *slots <= 2;
        break;
    }
    struct stat on_mnt{};
    if (::stat(parent.c_str(), &on_mnt)) return;
    std::error_code ec;
    for (fs::directory_iterator i(parent, ec), end; i != end && !ec; i.increment(ec))
    {
        auto const path = i->path();
        auto const name = path.filename().string();
        if (name.empty() || name.front() == '.' || name == "user" || name == "user0" ||
            name == "disks" || name == "remotes" || name == "addons" || name == "rootshare") continue;
        bool const array_disk = name.starts_with("disk") && name.size() > 4 && name.find_first_not_of("0123456789", 4) == name.npos;
        if (mount.point == "/mnt/user0" && !array_disk) continue;
        struct stat st{};
        if (::lstat(path.c_str(), &st)) return;
        if (!S_ISDIR(st.st_mode) || st.st_dev == on_mnt.st_dev || uint64_t(st.st_dev) == result.device) continue;
        result.backing_directories.push_back((path / relative).lexically_normal());
        if (!share.accepts(name, array_disk, pools_only)) continue;
        auto disk = branch(path, name, 0);
        if (!disk) return;
        result.branches.push_back(std::move(*disk));
    }
    result.identified = !ec && !result.branches.empty();
}
} // namespace placement_detail
#endif

inline FilePlacement file_placement(std::filesystem::path const& directory)
{
    FilePlacement result;
#ifdef __linux__
    struct statfs format{};
    if (::statfs(directory.c_str(), &format) || uint32_t(format.f_type) != file_io::fuse_magic) return result;
    int const fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return result;
    struct stat st{}; auto mount = farming_mount_info(fd);
    if (!::fstat(fd, &st)) result.device = uint64_t(st.st_dev);
    ::close(fd);
    if (!mount || !result.device) return result;
    if (is_mergerfs_mount(*mount))
        result.pool = FilePlacement::Pool::mergerfs;
    else if (mount->type == "fuse.shfs" || (mount->type == "fuse" && mount->source == "shfs"))
        result.pool = FilePlacement::Pool::unraid;
    else return result;
    std::error_code ec;
    auto path = std::filesystem::canonical(directory, ec);
    if (ec) return result;
    auto const system_share = [](std::filesystem::path const& p) { return p == "/mnt/user" || p == "/mnt/user0"; };
    if (mount->root != "/" || (result.pool == FilePlacement::Pool::unraid && !system_share(mount->point)))
    {
        // A bind mount may expose only a subdirectory. Locate the native root
        // of this exact filesystem to read the share's placement settings.
        auto const inside = farming_path_on_mount(path, mount->point, mount->root);
        FarmingMountTable table;
        auto const dev = std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
        for (auto const& [id, entry] : table.records)
        {
            if (entry.device != dev || entry.root != "/" ||
                (result.pool == FilePlacement::Pool::unraid && !system_share(entry.point))) continue;
            struct stat visible{};
            if (::stat(entry.point.c_str(), &visible) || visible.st_dev != st.st_dev) continue;
            mount->point = entry.point;
            mount->root = "/";
            path = entry.point / inside.relative_path();
            break;
        }
    }
    if (result.pool == FilePlacement::Pool::mergerfs) placement_detail::mergerfs(result, *mount, path);
    else if (mount->root == "/") placement_detail::unraid(result, *mount, path);
#else
    (void)directory;
#endif
    return result;
}
inline std::optional<uint64_t> FilePlacement::backing_device(int fd) const
{
#ifdef __linux__
    struct stat held{};
    if (pool == Pool::ordinary || ::fstat(fd, &held) || uint64_t(held.st_dev) != device) return {};
    auto const name = placement_detail::attribute(fd, pool == Pool::mergerfs ? "user.mergerfs.basepath" : "system.LOCATION");
    if (!name) return {};
    if (pool == Pool::mergerfs)
    {
        auto const pin = pin_mergerfs_file(fd);
        if (!pin || ::fstat(pin->fd, &held)) return {};
    }
    for (auto const& b : branches) if (b.name == *name &&
        (pool != Pool::mergerfs || b.device == uint64_t(held.st_dev))) return b.device;
#else
    (void)fd;
#endif
    return {};
}
#ifdef __linux__
// shfs reports the disk name on the open file. Resolve it under the mounted
// share and retain credit only for a unique, matching native entry.
inline std::optional<farm::inventory_detail::Handle> pin_unraid_source(int fd)
{
    namespace native = farm::inventory_detail;
    namespace fs = std::filesystem;
    auto const name = placement_detail::attribute(fd, "system.LOCATION");
    if (!name) return {};
    std::error_code ec;
    auto const path = fs::read_symlink("/proc/self/fd/" + std::to_string(fd), ec);
    if (ec || !path.is_absolute()) return {};
    auto const placement = file_placement(path.parent_path());
    if (placement.pool != FilePlacement::Pool::unraid || !placement.identified) return {};
    auto const device = placement.backing_device(fd);
    if (!device) return {};
    std::optional<native::Handle> held;
    for (auto const& dir : placement.backing_directories)
    {
        auto const candidate = dir / path.filename();
        struct stat named{};
        if (::lstat(candidate.c_str(), &named)) { if (errno == ENOENT) continue; return {}; }
        if (held || !S_ISREG(named.st_mode) || uint64_t(named.st_dev) != *device) return {};
        try
        {
            native::RootHandle parent(dir);
            native::SourceHandle file(parent, path.filename().native());
            auto const backing = native::stat(file.handle);
            struct stat visible{};
            if (::fstat(fd, &visible) || !file_io::same_file(named, backing) ||
                visible.st_uid != backing.st_uid || visible.st_gid != backing.st_gid || visible.st_size != backing.st_size ||
                visible.st_mtim.tv_sec != backing.st_mtim.tv_sec || visible.st_mtim.tv_nsec != backing.st_mtim.tv_nsec)
                return {};
            held = std::move(file.handle);
        }
        catch (native::OpenFileLimit const&) { throw; }
        catch (std::runtime_error const&) { return {}; }
    }
    if (name != placement_detail::attribute(fd, "system.LOCATION")) return {};
    return held;
}
#endif
} // namespace group_grow
