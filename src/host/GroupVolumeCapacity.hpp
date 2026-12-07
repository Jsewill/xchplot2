// A filesystem quota and its backing allocation pool can both limit a fill.
#pragma once
#include "host/GroupMounts.hpp"
#include <algorithm>
#include <charconv>
#include <map>
#include <set>
#include <span>
#ifdef __linux__
#include <linux/btrfs.h>
#include <linux/btrfs_tree.h>
#include <linux/dm-ioctl.h>
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#endif

namespace group_grow
{
struct BackingCapacity
{
    std::string pool;
    std::optional<uint64_t> available;
    bool thin = false;
    uint64_t committed = 0;
    unsigned data_columns = 1, physical_columns = 1;
    // A dataset reservation can already be charged to its parent while
    // several selected descendants can still draw on that same reservation.
    struct Reservation { std::string dataset; uint64_t bytes; };
    std::vector<Reservation> reservations;
    uint64_t unreserved(uint64_t visible) const
    {
        if (reservations.empty()) return visible - std::min(visible, committed);
        for (auto const& reservation : reservations) visible -= std::min(visible, reservation.bytes);
        return visible;
    }
    uint64_t physical(uint64_t logical) const
    {
        auto const whole = logical / data_columns;
        if (whole > UINT64_MAX / physical_columns) return UINT64_MAX;
        auto const count = whole * physical_columns;
        auto const tail = ((logical % data_columns) * physical_columns + data_columns - 1) / data_columns;
        return count + std::min(tail, UINT64_MAX - count);
    }
    uint64_t logical(uint64_t physical_bytes) const
    {
        return (physical_bytes / physical_columns) * data_columns +
            (physical_bytes % physical_columns) * data_columns / physical_columns;
    }
};

namespace capacity_detail
{
struct BackingMember { BackingCapacity const* limit; uint64_t budget, credit = 0; };
inline void divide_reservations(std::vector<BackingMember>& members, BackingCapacity const* applicant = nullptr)
{
    struct Credit { uint64_t bytes = UINT64_MAX; std::vector<BackingMember*> members; };
    // The callers pass the datasets participating in a single backing pool.
    std::map<std::string_view, Credit> credits;
    for (auto& member : members)
    {
        for (auto const& reservation : member.limit->reservations)
        {
            auto& credit = credits[reservation.dataset];
            credit.bytes = std::min(credit.bytes, reservation.bytes);
            credit.members.push_back(&member);
        }
    }
    // Spend guarantees belonging to a single dataset before shared ones.
    std::vector<Credit*> order;
    for (auto& [id, credit] : credits) order.push_back(&credit);
    std::stable_sort(order.begin(), order.end(), [](auto a, auto b) { return a->members.size() < b->members.size(); });
    auto remaining = [](BackingMember const* m) { return m->budget - m->credit; };
    for (auto* credit : order)
    {
        auto& group = credit->members;
        std::stable_sort(group.begin(), group.end(), [&](auto a, auto b)
        {
            if ((a->limit == applicant) != (b->limit == applicant)) return b->limit == applicant;
            return remaining(a) < remaining(b);
        });
        for (size_t i = 0; i < group.size(); ++i)
        {
            // Planning divides a guarantee fairly. Live admission covers the
            // other outstanding grants first, then lends the applicant the rest.
            auto const share = std::min(remaining(group[i]), applicant ? credit->bytes : credit->bytes / (group.size() - i));
            group[i]->credit += share; credit->bytes -= share;
        }
    }
}
inline uint64_t bytes(uint64_t count, uint64_t unit)
{ return unit && count > UINT64_MAX / unit ? UINT64_MAX : count * unit; }
inline std::optional<uint64_t> number(std::string_view text)
{
    uint64_t value{};
    auto const [at, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || at != text.data() + text.size()) return {};
    return value;
}
// Earlier plans named the Btrfs filesystem and recorded the subvolume in the
// directory's native identity (filesystem magic, UUID, tree ID and inode).
inline std::optional<std::string> saved_btrfs_subvolume(std::string_view volume, std::string_view directory)
{
    if (volume.size() != 42 || !volume.starts_with("btrfs:") || !directory.starts_with("9123683e:")) return {};
    directory.remove_prefix(9);
    for (char c : volume.substr(6))
    {
        if (c == '-') continue;
        if (directory.empty() || c != directory.front()) return {};
        directory.remove_prefix(1);
    }
    if (!directory.starts_with(':')) return {};
    directory.remove_prefix(1);
    auto const end = directory.find(':');
    if (end == directory.npos) return {};
    uint64_t tree{};
    auto const [last, error] = std::from_chars(directory.data(), directory.data() + end, tree, 16);
    if (error != std::errc{} || last != directory.data() + end || !tree) return {};
    return std::string(volume) + ":subvol:" + std::to_string(tree);
}
inline bool same_saved_volume(std::string const& saved, std::string const& directory, std::string const& current)
{
    return saved == current || saved_btrfs_subvolume(saved, directory) == current ||
        saved_btrfs_subvolume(current, directory) == saved;
}
inline std::optional<uint64_t> remaining(std::string_view use)
{
    auto const slash = use.find('/');
    if (slash == use.npos) return {};
    auto const used = number(use.substr(0, slash)), total = number(use.substr(slash + 1));
    if (!used || !total || *used > *total) return {};
    return *total - *used;
}
inline std::optional<uint64_t> thin_available(std::string const& status, std::string const& table)
{
    std::istringstream info(status), layout(table);
    std::string transaction, meta, data, held, mode, metadata_dev, data_dev;
    uint64_t sectors{};
    if (!(info >> transaction)) return {};
    if (transaction == "Fail" || transaction == "Error") return 0;
    if (!(info >> meta >> data >> held >> mode)) return {};
    auto const metadata_free = remaining(meta), data_free = remaining(data);
    if (!metadata_free || !data_free) return {};
    if (!*metadata_free || !*data_free || mode == "ro" || mode == "out_of_data_space") return 0;
    for (std::string field; info >> field;) if (field == "needs_check") return 0;
    if (mode != "rw" || !(layout >> metadata_dev >> data_dev >> sectors) || !sectors || sectors > UINT64_MAX / 512) return {};
    return bytes(*data_free, sectors * 512);
}

#ifdef __linux__
inline std::optional<uint64_t> kernel_number(std::filesystem::path const& path)
{
    std::ifstream input(path);
    std::string value;
    return (input >> value) ? number(value) : std::nullopt;
}
inline std::optional<uint64_t> qgroup_room(std::filesystem::path const& group)
{
    auto const flags = kernel_number(group / "limit_flags");
    if (!flags || !(*flags & (BTRFS_QGROUP_LIMIT_MAX_RFER | BTRFS_QGROUP_LIMIT_MAX_EXCL))) return {};
    uint64_t reserved = 0;
    for (auto const* name : {"rsv_data", "rsv_meta_pertrans", "rsv_meta_prealloc"})
    {
        auto value = kernel_number(group / name);
        if (!value) return {};
        reserved += std::min(*value, UINT64_MAX - reserved);
    }
    std::optional<uint64_t> room;
    for (bool exclusive : {false, true})
    {
        if (!(*flags & (exclusive ? BTRFS_QGROUP_LIMIT_MAX_EXCL : BTRFS_QGROUP_LIMIT_MAX_RFER))) continue;
        auto const limit = kernel_number(group / (exclusive ? "max_exclusive" : "max_referenced"));
        auto const used = kernel_number(group / (exclusive ? "exclusive" : "referenced"));
        if (!limit || !used) return {};
        auto const free = *limit - std::min(*used, *limit);
        room = std::min(room.value_or(UINT64_MAX), free - std::min(free, reserved));
    }
    return room;
}
// The quota tree can have several parents. Access to its relationships is
// privileged on some kernels; the leaf's sysfs limits are still readable.
inline bool qgroup_parents(int fd, uint64_t group, std::vector<uint64_t>& pending)
{
    btrfs_ioctl_search_args search{};
    auto& key = search.key;
    key.tree_id = BTRFS_QUOTA_TREE_OBJECTID;
    key.min_objectid = key.max_objectid = group;
    key.min_type = key.max_type = BTRFS_QGROUP_RELATION_KEY;
    key.min_offset = group; key.max_offset = key.max_transid = UINT64_MAX;
    for (;;)
    {
        key.nr_items = sizeof(search.buf) / sizeof(btrfs_ioctl_search_header);
        if (::ioctl(fd, BTRFS_IOC_TREE_SEARCH, &search)) return false;
        if (!key.nr_items) return true;
        size_t offset = 0;
        for (unsigned i = 0; i < key.nr_items; ++i)
        {
            btrfs_ioctl_search_header item{};
            if (sizeof(search.buf) - offset < sizeof(item)) return false;
            std::memcpy(&item, search.buf + offset, sizeof(item)); offset += sizeof(item);
            if (item.objectid != group || item.type != key.min_type || item.offset < key.min_offset ||
                item.len > sizeof(search.buf) - offset) return false;
            offset += item.len;
            if ((item.offset >> 48) > (group >> 48)) pending.push_back(item.offset);
            if (item.offset == UINT64_MAX) return true;
            key.min_offset = item.offset + 1;
        }
    }
}
inline void btrfs_quotas(int fd, std::string const& id, std::filesystem::path const& sysfs, std::vector<BackingCapacity>& result)
{
    std::error_code ec;
    if (!std::filesystem::is_directory(sysfs, ec)) return;
    btrfs_ioctl_get_subvol_info_args info{};
    if (::ioctl(fd, BTRFS_IOC_GET_SUBVOL_INFO, &info)) return;
    std::vector<uint64_t> pending{info.treeid};
    std::set<uint64_t> seen;
    bool complete = true;
    while (!pending.empty())
    {
        auto const group = pending.back(); pending.pop_back();
        if (!seen.insert(group).second) continue;
        auto const name = std::to_string(group >> 48) + "_" + std::to_string(group & ((uint64_t(1) << 48) - 1));
        if (auto free = qgroup_room(sysfs / name)) result.push_back({"btrfs:" + id + ":qgroup:" + name, free, false});
        if (!qgroup_parents(fd, group, pending)) complete = false;
    }
    if (complete) return;
    // Without access to the quota tree, any visible parent limit could cover
    // this subvolume. Share the tightest such allowance across the filesystem.
    std::optional<uint64_t> room;
    for (std::filesystem::directory_iterator it(sysfs, ec), end; it != end && !ec; it.increment(ec))
    {
        auto const name = it->path().filename().string();
        auto const split = name.find('_');
        if (split == name.npos || !number(std::string_view(name).substr(0, split)).value_or(0)) continue;
        if (auto free = qgroup_room(it->path())) room = std::min(room.value_or(UINT64_MAX), *free);
    }
    if (room) result.push_back({"btrfs:" + id + ":parent-quotas", room, false});
}
struct DmTarget { std::string type, parameters; };
inline std::optional<DmTarget> dm_target(int control, dev_t dev, bool table)
{
    if (control < 0) return {};
    alignas(dm_ioctl) std::array<char, 16384> record{};
    auto& request = *reinterpret_cast<dm_ioctl*>(record.data());
    request.version[0] = DM_VERSION_MAJOR;
    request.data_size = record.size(); request.data_start = sizeof(request); request.dev = dev;
    request.flags = DM_NOFLUSH_FLAG | (table ? DM_STATUS_TABLE_FLAG : 0);
    if (::ioctl(control, DM_TABLE_STATUS, &request) || (request.flags & DM_BUFFER_FULL_FLAG) ||
        request.target_count != 1 || request.data_size > record.size() || request.data_start < sizeof(request) ||
        request.data_start > request.data_size || request.data_size - request.data_start <= sizeof(dm_target_spec)) return {};
    dm_target_spec spec{};
    std::memcpy(&spec, record.data() + request.data_start, sizeof(spec));
    auto const type_size = strnlen(spec.target_type, sizeof(spec.target_type));
    if (type_size == sizeof(spec.target_type)) return {};
    auto const* start = record.data() + request.data_start + sizeof(spec);
    auto const room = request.data_size - request.data_start - sizeof(spec);
    auto const length = strnlen(start, room);
    if (length == room) return {};
    return DmTarget{std::string(spec.target_type, type_size), std::string(start, length)};
}
inline std::vector<BackingCapacity> backing(std::filesystem::path const& path)
{
    namespace fs = std::filesystem;
    struct stat st{}; struct statfs format{};
    if (::stat(path.c_str(), &st) || ::statfs(path.c_str(), &format)) return {};
    auto const kind = uint32_t(format.f_type);
    if (kind == 0x2fc12fc1u) // ZFS datasets share a pool, including across mounts.
    {
        int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return {};
        auto const entry = farming_mount_info(fd); ::close(fd);
        if (!entry || entry->type != "zfs" || entry->source.empty()) return {};
        return {{"zfs:" + entry->source.substr(0, entry->source.find('/')), {}, false}};
    }
    std::error_code ec;
    auto sys = [](dev_t d) { return fs::path("/sys/dev/block") / (std::to_string(major(d)) + ":" + std::to_string(minor(d))); };
    std::vector<fs::path> todo;
    std::vector<BackingCapacity> result;
    if (kind == BTRFS_SUPER_MAGIC)
    {
        int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return {};
        btrfs_ioctl_fs_info_args info{};
        farm::inventory_detail::Handle held(fd);
        if (::ioctl(fd, BTRFS_IOC_FS_INFO, &info)) return {};
        std::string id;
        for (size_t i = 0; i < sizeof(info.fsid); ++i)
        {
            if (i == 4 || i == 6 || i == 8 || i == 10) id.push_back('-');
            constexpr char hex[] = "0123456789abcdef";
            id.push_back(hex[info.fsid[i] >> 4]); id.push_back(hex[info.fsid[i] & 15]);
        }
        result.push_back({"btrfs:" + id, {}, false});
        auto const system = fs::path("/sys/fs/btrfs") / id;
        btrfs_quotas(fd, id, system / "qgroups", result);
        for (fs::directory_iterator it(system / "devices", ec), end; it != end && !ec; it.increment(ec))
            todo.push_back(it->path());
    }
    else if (major(st.st_dev)) todo.push_back(sys(st.st_dev));
    std::set<fs::path> seen;
    int control = -1; bool attempted = false;
    while (!todo.empty())
    {
        auto current = fs::canonical(todo.back(), ec); todo.pop_back();
        if (ec || !seen.insert(current).second) continue;
        if (fs::exists(current / "dm", ec))
        {
            if (!attempted) { control = ::open("/dev/mapper/control", O_RDONLY | O_CLOEXEC); attempted = true; }
            unsigned maj{}, min{}; char colon{}; std::string name;
            std::ifstream(current / "dm/name") >> name;
            std::ifstream dev(current / "dev");
            if (dev >> maj >> colon >> min && colon == ':')
            {
                auto const id = makedev(maj, min);
                auto const status = dm_target(control, id, false);
                if ((status && status->type == "thin-pool") || (!status && name.ends_with("-tpool")))
                {
                    BackingCapacity pool{"dm:" + std::to_string(maj) + ":" + std::to_string(min), {}, true};
                    if (status)
                    {
                        auto const table = dm_target(control, id, true);
                        pool.available = thin_available(status->parameters, table && table->type == "thin-pool" ? table->parameters : "");
                    }
                    result.push_back(std::move(pool)); continue;
                }
            }
        }
        for (fs::directory_iterator it(current / "slaves", ec), end; it != end && !ec; it.increment(ec)) todo.push_back(it->path());
    }
    if (control >= 0) ::close(control);
    return result;
}
#else
inline std::vector<BackingCapacity> backing(std::filesystem::path const&) { return {}; }
#endif
} // namespace capacity_detail

// Unlinking from a thin volume may discard no physical blocks. Snapshots,
// discard policy and other volumes can all retain its backing allocation.
inline uint64_t thin_allocation_room(std::span<BackingCapacity const> backing)
{
    uint64_t room = UINT64_MAX;
    for (auto const& limit : backing) if (limit.thin)
    {
        auto const spare = limit.logical(limit.available.value_or(0));
        room = std::min(room, limit.committed + std::min(spare, UINT64_MAX - limit.committed));
    }
    return room;
}

// A dataset's available bytes already respect its quota. When several
// filesystems draw from one pool, give small quotas their full share first.
// The maximum visible dataset allowance is a conservative budget if the
// provider does not expose a pool-wide figure.
inline void share_backing_capacity(std::map<std::string, uint64_t>& free,
    std::map<std::string, std::vector<BackingCapacity>> const& backing)
{
    struct Pool { std::optional<uint64_t> bytes; uint64_t visible = 0; std::map<std::string, BackingCapacity> volumes; };
    std::map<std::string, Pool> pools;
    for (auto const& [fs, limits] : backing) if (free.contains(fs))
        for (auto const& limit : limits)
        {
            auto& pool = pools[limit.pool];
            pool.volumes[fs] = limit;
            if (limit.available) pool.bytes = std::min(pool.bytes.value_or(UINT64_MAX), *limit.available);
        }
    if (pools.empty()) return;
    // Apply a volume's own quota before dividing its shared pool. A small
    // subvolume must not strand the other subvolumes' share of the pool.
    for (auto& [id, pool] : pools)
    {
        std::vector<capacity_detail::BackingMember> reserved;
        for (auto const& [fs, limit] : pool.volumes)
        {
            auto const quota = free.at(fs);
            pool.visible = std::max(pool.visible, limit.physical(limit.unreserved(quota)));
            if (!limit.reservations.empty()) reserved.push_back({&limit, quota});
        }
        if (reserved.empty()) continue;
        capacity_detail::divide_reservations(reserved);
        size_t index = 0;
        for (auto& [fs, limit] : pool.volumes) if (!limit.reservations.empty()) limit.committed = reserved[index++].credit;
    }
    for (auto const& [id, pool] : pools)
        for (auto const& [fs, limit] : pool.volumes) if (limit.available)
        {
            auto& quota = free.at(fs);
            auto const spare = limit.logical(*limit.available);
            quota = std::min(quota, limit.committed + std::min(spare, UINT64_MAX - limit.committed));
        }
    // Resolve nested quota groups before sharing the outer allocation pool.
    std::vector<Pool const*> order;
    for (auto const& [id, pool] : pools) order.push_back(&pool);
    std::stable_sort(order.begin(), order.end(), [](auto a, auto b) { return a->volumes.size() < b->volumes.size(); });
    for (auto const* pool : order)
    {
        std::vector<std::pair<uint64_t, std::string>> quotas;
        for (auto const& [fs, limit] : pool->volumes)
        {
            uint64_t const extra = free.at(fs) - std::min(free.at(fs), limit.committed);
            // Round physical allocation up, including partial stripes.
            quotas.emplace_back(limit.physical(extra), fs);
        }
        std::sort(quotas.begin(), quotas.end());
        uint64_t left = pool->bytes.value_or(pool->visible);
        for (size_t i = 0; i < quotas.size(); ++i)
        {
            auto const& [requested, fs] = quotas[i];
            auto const share = std::min(requested, left / (quotas.size() - i));
            auto& value = free.at(fs);
            auto const& limit = pool->volumes.at(fs);
            auto const logical = limit.logical(share);
            auto const committed = std::min(value, limit.committed);
            value = committed + std::min(logical, value - committed);
            left -= share;
        }
    }
}
template<class Path> inline int storage_space_path(Path const& path, file_io::Space* out)
{
    if (file_io::space_path(path, out)) return -1;
    if (out->f_frsize)
        for (auto const& limit : capacity_detail::backing(file_io::native_path(path)))
            if (limit.available) out->f_bavail = std::min<uint64_t>(out->f_bavail, *limit.available / out->f_frsize);
    return 0;
}
} // namespace group_grow
