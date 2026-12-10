// Filesystems an automatic fill has positively tied to its local reader.
#pragma once
#include "host/GroupMounts.hpp"
#include <set>
#ifdef __linux__
#include <atomic>
#include <poll.h>
#endif

namespace group_grow::farm
{
class FarmingFilterScope
{
public:
#ifdef __linux__
    using Location = uint64_t;
#else
    using Location = std::filesystem::path::string_type;
#endif
    using Locations = std::set<Location>;
private:
    Locations locations_;
#ifdef __linux__
    inventory_detail::Handle generation_;
    mutable std::atomic<bool> changed_{false};
#endif
public:
    static uint64_t initial_bytes() { return sizeof(FarmingFilterScope) + 128; }
    static uint64_t location_bytes(Location const& value)
    {
        uint64_t const node = sizeof(Location) + 8 * sizeof(void*);
#ifdef __linux__
        (void)value; return node;
#else
        return node + (value.capacity() + 1) * sizeof(Location::value_type);
#endif
    }
    uint64_t memory_bytes() const
    {
        auto bytes = initial_bytes();
        for (auto const& value : locations_) bytes += location_bytes(value);
        return bytes;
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
    explicit FarmingFilterScope(Locations values, inventory_detail::Handle generation = watch_mounts())
        : locations_(std::move(values)), generation_(std::move(generation)) {}
#else
    explicit FarmingFilterScope(Locations values) : locations_(std::move(values)) {}
#endif
    bool allows(std::filesystem::path const& parent, std::filesystem::path const& file) const
    {
        if (locations_.empty() || file.parent_path() != parent) return false;
#ifdef __linux__
        if (changed_.load(std::memory_order_relaxed)) return false;
        auto const directory = farming_cached_directory_mount(parent);
        if (!directory || !locations_.contains(*directory)) return false;
        // A single file can itself be a bind mount, independently of its parent.
        auto const leaf = farming_cached_mount(file, 0);
        if (!leaf || !locations_.contains(*leaf)) return false;
        if (current(generation_.fd)) return true;
        changed_.store(true, std::memory_order_relaxed); return false;
#else
        return locations_.contains(parent.native());
#endif
    }
};
} // namespace group_grow::farm
