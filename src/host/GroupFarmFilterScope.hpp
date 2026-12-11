// Filesystems an automatic fill has positively tied to its local reader.
#pragma once
#include "host/GroupMounts.hpp"
#include <set>
#ifdef __linux__
#include <chrono>
#include <mutex>
#include <poll.h>
#if __has_include(<linux/mount.h>)
#include <linux/mount.h>
#endif
#endif

namespace group_grow::farm
{
class FarmingFilterScope
{
public:
#ifdef __linux__
    using Location = uint64_t;
    struct Mount { uint64_t unique = 0; bool verified = true; };
    using Locations = std::map<Location, Mount>;
#else
    using Location = std::filesystem::path::string_type;
    using Locations = std::set<Location>;
#endif
private:
#ifdef __linux__
    using Clock = std::chrono::steady_clock;
    mutable Locations locations_;
    mutable inventory_detail::Handle generation_;
    mutable std::mutex mutex_;
    mutable bool changed_ = false;
    mutable Locations::iterator pending_;
#else
    Locations locations_;
#endif
public:
    static uint64_t initial_bytes() { return sizeof(FarmingFilterScope) + 128; }
    static uint64_t location_bytes(Location const& value)
    {
        uint64_t const node = sizeof(Location) + 8 * sizeof(void*);
#ifdef __linux__
        (void)value; return node + sizeof(Mount);
#else
        return node + (value.capacity() + 1) * sizeof(Location::value_type);
#endif
    }
    uint64_t memory_bytes() const
    {
#ifdef __linux__
        return initial_bytes() + locations_.size() * location_bytes(0);
#else
        auto bytes = initial_bytes();
        for (auto const& value : locations_) bytes += location_bytes(value);
        return bytes;
#endif
    }
#ifdef __linux__
    static inventory_detail::Handle watch_mounts()
    {
        inventory_detail::Handle result;
        result.fd = ::open("/proc/self/mountinfo", O_RDONLY | O_CLOEXEC);
        return result;
    }
    static bool current(int fd)
    {
        struct pollfd change{fd, POLLPRI | POLLERR, 0};
        return fd >= 0 && ::poll(&change, 1, 0) == 0;
    }
    // Mountinfo and fdinfo use recyclable IDs. Linux 6.8+ also exposes a
    // lifetime-unique ID, using only VFS mount metadata for MNT_BASIC.
    // The kernel UAPI can expose these calls before libc names them.
    static std::optional<uint64_t> legacy_mount(uint64_t unique)
    {
#if defined(__NR_statmount) && defined(STATMOUNT_MNT_BASIC)
        struct mnt_id_req request{}; request.size = MNT_ID_REQ_SIZE_VER0;
        request.mnt_id = unique; request.param = STATMOUNT_MNT_BASIC;
        struct statmount info{};
        if (!::syscall(__NR_statmount, &request, &info, sizeof(info), 0) &&
            (info.mask & STATMOUNT_MNT_BASIC) && info.mnt_id == unique) return info.mnt_id_old;
#else
        (void)unique;
#endif
        return {};
    }
    static void identify_mounts(Locations& values, Clock::time_point until)
    {
#if defined(__NR_listmount) && defined(__NR_statmount) && defined(STATMOUNT_MNT_BASIC)
        struct mnt_id_req request{}; request.size = MNT_ID_REQ_SIZE_VER0; request.mnt_id = LSMT_ROOT;
        std::array<uint64_t, 64> page; size_t wanted = values.size();
        while (wanted && Clock::now() < until)
        {
            auto const count = ::syscall(__NR_listmount, &request, page.data(), page.size(), 0);
            if (count <= 0) break;
            for (long i = 0; i < count; ++i)
            {
                if (Clock::now() >= until) return;
                if (auto id = legacy_mount(page[i]))
                    if (auto m = values.find(*id); m != values.end() && !m->second.unique)
                    { m->second.unique = page[i]; if (!--wanted) return; }
            }
            if (size_t(count) < page.size()) break;
            request.param = page.back();
        }
#else
        (void)values; (void)until;
#endif
    }
    explicit FarmingFilterScope(Locations values, inventory_detail::Handle generation = watch_mounts())
        : locations_(std::move(values)), generation_(std::move(generation)), pending_(locations_.end()) {}

    // Only authenticated catalog captures may renew the scope. A changed
    // namespace suspends every original mount until its own identity matches.
    template<typename Lookup = decltype(&legacy_mount)>
    void refresh(Clock::time_point until, Lookup lookup = legacy_mount) const
    {
        std::lock_guard lock(mutex_);
        if (changed_ || !current(generation_.fd))
        {
            generation_ = watch_mounts(); changed_ = generation_.fd < 0;
            for (auto& [id, mount] : locations_) mount.verified = false;
            pending_ = locations_.begin();
        }
        if (changed_ || pending_ == locations_.end()) return;
        while (pending_ != locations_.end() && Clock::now() < until)
        {
            auto& [id, mount] = *pending_++;
            mount.verified = mount.unique && lookup(mount.unique) == id;
        }
        if (!current(generation_.fd)) changed_ = true;
    }
#else
    explicit FarmingFilterScope(Locations values) : locations_(std::move(values)) {}
#endif
    bool allows(std::filesystem::path const& parent, std::filesystem::path const& file) const
    {
        if (locations_.empty() || file.parent_path() != parent) return false;
#ifdef __linux__
        std::lock_guard lock(mutex_);
        if (changed_) return false;
        auto verified = [&](std::optional<uint64_t> id) {
            auto m = id ? locations_.find(*id) : locations_.end();
            return m != locations_.end() && m->second.verified;
        };
        auto const directory = farming_cached_directory_mount(parent);
        if (!verified(directory)) return false;
        // A single file can itself be a bind mount, independently of its parent.
        auto const leaf = farming_cached_mount(file, 0);
        if (!verified(leaf)) return false;
        if (current(generation_.fd)) return true;
        changed_ = true; return false;
#else
        return locations_.contains(parent.native());
#endif
    }
};
} // namespace group_grow::farm
