// Storage limits shared by single-file growth and destination scheduling.
#pragma once
#include "host/GroupEngine.hpp"
#include "host/GroupFarmService.hpp"
#include "host/GroupFilePlacement.hpp"
#include "host/GroupVolumeCapacity.hpp"
#include "host/GroupStorageTopology.hpp"
#include "host/Utf8.hpp"
#include <atomic>
#include <bitset>
#include <charconv>
#include <cstring>
#include <condition_variable>
#include <cwctype>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <set>
#include <span>
#include <utility>
#ifdef _WIN32
#include <winioctl.h>
#include <nvme.h>
#include <ntddscsi.h>
#else
#include <sys/resource.h>
#endif
#ifdef __linux__
#include <linux/btrfs.h>
#include <linux/magic.h>
#include <sys/sysmacros.h>
#endif

namespace group_grow
{
inline bool ram_backed_filesystem(uint64_t type)
{
    // Match TempFile's low-word Linux filesystem-magic check without adding a
    // host-library dependency to the standalone ordinary-group tools.
    auto const magic = uint32_t(type);
    return magic == 0x01021994u || magic == 0x858458f6u || magic == 0x958458f6u;
}
inline void require_disk_scratch(std::filesystem::path const& directory)
{
#ifdef __linux__
    struct statfs filesystem{};
    require(!::statfs(directory.c_str(), &filesystem), "cannot inspect external scratch filesystem");
    require(!ram_backed_filesystem(uint64_t(filesystem.f_type)),
        "external scratch must use a disk-backed filesystem; RAM-backed scratch bypasses the memory budget and durable recovery");
#elif defined(_WIN32)
    file_io::Stat value{};
    require(!file_io::inspect_link(directory, &value) && file_io::is_directory(value.st_mode),
        "external scratch requires a writable disk directory with verifiable file identity and allocation");
#else
    (void)directory;
#endif
}
inline uint64_t filesystem_file_bound(uint64_t type, uint64_t block_bytes)
{
    // FAT12/16/32 store a file's byte length in a 32-bit directory field.
    if (type == 0x4d44) return UINT32_MAX;
    // Linux ext4_max_size() leaves one block below the 32-bit extent limit.
    // This is an upper bound, not a promise about inode features, quotas or
    // free space; physical allocation admission still runs for every change.
    if (type == 0xef53)
    {
        require(block_bytes >= 1024 && block_bytes <= 65536 && std::has_single_bit(block_bytes),
                "invalid ext4 filesystem block size");
        return uint64_t(UINT32_MAX) * block_bytes;
    }
    return uint64_t(INT64_MAX);
}

inline uint64_t maximum_file_bytes(std::string const& path)
{
    uint64_t limit = uint64_t(INT64_MAX);
#ifdef __linux__
    struct statfs filesystem{};
    require(!::statfs(path.c_str(), &filesystem), "cannot inspect destination file-size limit");
    limit = filesystem_file_bound(uint64_t(filesystem.f_type), uint64_t(filesystem.f_bsize));
#elif defined(_WIN32)
    auto const native = pos2gpu::private_storage_path(file_io::native_path(path));
    std::wstring volume(32768, L'\0');
    wchar_t filesystem[32]{};
    require(::GetVolumePathNameW(native.c_str(), volume.data(), DWORD(volume.size())) &&
        ::GetVolumeInformationW(volume.c_str(), nullptr, 0, nullptr, nullptr, nullptr, filesystem, DWORD(std::size(filesystem))),
        "cannot inspect destination file-size limit");
    if (std::wstring_view(filesystem) == L"FAT" || std::wstring_view(filesystem) == L"FAT32") limit = UINT32_MAX;
#endif
#ifndef _WIN32
    struct rlimit resource{};
    require(!::getrlimit(RLIMIT_FSIZE, &resource), "cannot inspect process file-size limit");
    if (resource.rlim_cur != RLIM_INFINITY) limit = std::min(limit, uint64_t(resource.rlim_cur));
#endif
    return limit;
}

inline uint64_t new_file_bytes(std::filesystem::path const& directory, uint64_t opaque_pool_limit = UINT64_MAX)
{
    auto const placement = file_placement(directory);
    auto room = placement.pool == FilePlacement::Pool::ordinary ? UINT64_MAX : placement.file_room().value_or(opaque_pool_limit);
    if (room < opaque_pool_limit && placement.could_place(opaque_pool_limit)) room = opaque_pool_limit;
    return std::min(maximum_file_bytes(file_io::path_text(directory)), room);
}

#ifdef __linux__
inline std::vector<BackingCapacity> zfs_dataset_backing(StorageDevice const& device, storage_detail::ZfsDatasetSpaces& cache)
{
    auto const& name = device.zfs_dataset;
    std::vector<std::string> ancestors;
    std::vector<std::filesystem::path> query{"list", "-Hp", "-t", "filesystem", "-o",
        "name,quota,used,available,refquota,reservation,usedbyrefreservation"};
    auto const options = query.size();
    for (size_t end = 0; end != name.npos; )
    {
        end = name.find('/', end);
        ancestors.push_back(name.substr(0, end));
        if (cache.try_emplace(ancestors.back()).second) query.emplace_back(ancestors.back());
        if (end != name.npos) ++end;
    }
    if (query.size() != options)
    {
        std::istringstream reply(storage_detail::zfs_query("zfs", query));
        for (std::string line; std::getline(reply, line); )
        {
            size_t const tab = line.find('\t');
            if (tab == line.npos) continue;
            auto const dataset = line.substr(0, tab);
            if (std::find(ancestors.begin(), ancestors.end(), dataset) == ancestors.end()) continue;
            std::string_view values(line);
            values.remove_prefix(tab + 1);
            storage_detail::ZfsDatasetSpace space{};
            bool valid = true;
            for (auto* field : {&space.quota, &space.used, &space.available, &space.refquota, &space.reservation, &space.usedbyrefreservation})
            {
                auto const next = values.find('\t');
                auto const value = capacity_detail::number(values.substr(0, next));
                if (!value || (next == values.npos) != (field == &space.usedbyrefreservation)) { valid = false; break; }
                *field = *value;
                if (next != values.npos) values.remove_prefix(next + 1);
            }
            if (valid) cache.at(dataset) = space;
        }
    }

    auto const& root = cache.at(ancestors.front());
    std::optional<uint64_t> available;
    if (root && !root->refquota) available = root->available - std::min(root->available, root->usedbyrefreservation);
    else if (!root && device.pool_free_bytes != UINT64_MAX) available = device.pool_free_bytes;
    std::vector<BackingCapacity> limits{{device.pool_id.empty() ? "zfs:" + ancestors.front() : device.pool_id, available}};
    auto const& leaf = cache.at(name);
    for (size_t i = 0; i < ancestors.size(); ++i)
    {
        auto const& dataset = ancestors[i];
        auto const& space = cache.at(dataset);
        // An ordinary reservation's unused portion was charged to its
        // ancestors. Every selected descendant draws on that one guarantee.
        if (i && space && space->reservation > space->used)
            for (auto& limit : limits) limit.reservations.push_back({dataset, space->reservation - space->used});
        if (space && space->quota)
            limits.push_back({"zfs-dataset:" + dataset, space->quota - std::min(space->quota, space->used)});
        else if (!space && i)
            limits.push_back({"zfs-dataset:" + dataset, {}});
    }
    // A refreservation belongs exclusively to files in the leaf dataset,
    // including when the same dataset also has a subtree quota.
    if (leaf && leaf->usedbyrefreservation)
        for (auto& limit : limits) limit.reservations.push_back({"ref:" + name, leaf->usedbyrefreservation});
    return limits;
}
#endif

inline std::vector<BackingCapacity> storage_backing(std::filesystem::path const& directory, StorageDevice const& device,
    file_io::Space const& space, StorageProbeCache* probes = nullptr)
{
#ifdef _WIN32
    (void)probes;
    if (device.thin && !device.pool_id.empty())
    {
        unsigned const data = device.array.layout.empty() ? 1 : device.array.columns;
        unsigned const physical = device.array.layout.empty() ? unsigned(std::max<size_t>(1, device.drives.size())) : device.array.physical_columns;
        return {{device.pool_id, device.pool_free_bytes, true, space.committed_free_bytes, data, physical}};
    }
    return {};
#else
    (void)space;
#ifdef __linux__
    if (!device.zfs_dataset.empty())
    {
        storage_detail::ZfsDatasetSpaces local;
        return zfs_dataset_backing(device, probes ? probes->datasets : local);
    }
#else
    (void)device; (void)probes;
#endif
    return capacity_detail::backing(directory);
#endif
}

inline void add_destination_temporary(std::vector<std::filesystem::path>& roots, std::string_view policy,
    std::filesystem::path const& directory, StorageDevice const& device)
{
    bool const enabled = policy == "on" || (!device.drives.empty() &&
        ((policy == "ssd" && device.nonrotating) || (policy == "hdd" && device.rotating)));
    if (enabled && !device.ram_backed && std::find(roots.begin(), roots.end(), directory) == roots.end())
        roots.push_back(directory);
}
inline uint64_t storage_snapshot_bytes(StorageDevice const& device)
{
    uint64_t bytes = sizeof(device) + device.filesystem.capacity() + device.remote_endpoint.capacity() +
        device.pool_id.capacity() + device.array.layout.capacity() + device.zfs_dataset.capacity() + 5;
    bytes = grow_add(bytes, (device.drives.capacity() + device.aliases.capacity()) * sizeof(std::string) + device.links.capacity() * sizeof(StorageLink));
    for (auto const& drive : device.drives) bytes = grow_add(bytes, drive.capacity() + 1);
    for (auto const& alias : device.aliases) bytes = grow_add(bytes, alias.capacity() + 1);
    for (auto const& link : device.links) bytes = grow_add(bytes, link.id.capacity() + 1);
    return bytes;
}

// Runtime feedback, never allocation authority or a saved scratch setting.
// A permit covers one native I/O operation, so a recovered owner spanning many
// drives can always drain without changing any of its retained capacity grants.
class DiskIoGovernor
{
public:
    using Clock = std::chrono::steady_clock;
    using LookupSchedule = std::map<uint64_t, std::vector<uint32_t>>;
    enum class Transfer { read, write, flush };
    struct Counters
    {
        uint64_t reads = 0, writes = 0, read_ms = 0, write_ms = 0;
        uint64_t inflight = 0, busy_ms = 0, queue_ms = 0;
        uint64_t read_sectors = 0, write_sectors = 0;
    };
    using Sampler = std::function<std::optional<Counters>(std::string const&)>;
    struct Status
    {
        size_t drives = 0, active = 0, limit = 1;
        bool farming_known = false, pressured = false;
        uint64_t completed_bytes = 0, waits = 0;
        bool lookup_priority = false;
    };
    enum class Mode { protected_farm, observed_farm };
    struct FarmingScope { std::filesystem::path log; std::vector<StorageDevice> devices; };
    explicit DiskIoGovernor(Sampler sampler = sample_device, size_t pending_capacity = 4096, Mode mode = Mode::protected_farm,
                            std::vector<FarmingScope> scopes = {})
        : sampler_(std::move(sampler)), mode_(mode)
    {
        pending_.reserve(pending_capacity); sources_.reserve(scopes.size());
        for (auto& scope : scopes) sources_.emplace_back(std::move(scope));
    }
    bool scoped() const { return !sources_.empty(); }
    static bool shares_storage(StorageDevice const& a, StorageDevice const& b)
    {
        if (!a.filesystem.empty() && a.filesystem == b.filesystem) return true;
        if (!a.remote_endpoint.empty() && a.remote_endpoint == b.remote_endpoint) return true;
        for (auto const& link : a.links)
            if (std::any_of(b.links.begin(), b.links.end(), [&](auto const& other) { return other.id == link.id; })) return true;
        return !a.drives.empty() && !b.drives.empty() && storage_may_overlap(a, b);
    }
    bool covers(StorageDevice const& device) const
    {
        return !scoped() || std::any_of(sources_.begin(), sources_.end(),
            [&](auto const& source) { return source.covers(device); });
    }
    size_t farming_sources() const { return sources_.size(); }
    FarmingScope const& farming_scope(size_t i) const { return sources_.at(i).scope; }
    void refresh_farming_sources(Clock::time_point now)
    {
        std::lock_guard lock(mutex_);
        Clock::time_point latest{};
        for (auto& source : sources_)
        {
            auto const window = source.history.window(now);
            source.known_until = std::max(window.feedback_expires, window.filter_expires);
            source.pressure_until = source.scope.devices.empty() ? Clock::time_point{} :
                std::max(window.filter_expires, window.lookup_pressure.value_or(false) ? window.feedback_expires : Clock::time_point{});
            latest = std::max(latest, source.pressure_until);
        }
        observed_limit_until_.store(latest.time_since_epoch().count(), std::memory_order_relaxed);
        changed_.notify_all();
    }
    Clock::time_point pressure_deadline() const
    { std::lock_guard lock(mutex_); return pressure_until_; }
    static uint64_t initial_memory_bytes(size_t pending_capacity = 4096)
    { return sizeof(DiskIoGovernor) + 2 * pending_capacity * sizeof(Pending); }
    bool limits_io(Clock::time_point now = Clock::now()) const
    {
        if (mode_ == Mode::protected_farm) return true;
        auto const ticks = now.time_since_epoch().count();
        return ticks < observed_limit_until_.load(std::memory_order_relaxed) ||
            ticks < filter_until_.load(std::memory_order_relaxed) || forecast_may_apply(now);
    }

    void register_device(StorageDevice const& device, std::optional<uint64_t> filesystem = {})
    {
        std::lock_guard lock(mutex_);
        register_writer_locked(device);
        if (!(device.nonrotating && !device.drives.empty()))
        {
            if (device.drives.empty()) register_drive(unresolved(device));
            else for (auto const& name : device.drives) register_drive(name);
        }
        if (filesystem) filesystems_.try_emplace(*filesystem, device);
    }
    void register_directory(std::filesystem::path const& directory);
    void register_writer(StorageDevice const& device)
    { std::lock_guard lock(mutex_); register_writer_locked(device); }
    // Only completed construction extents and durable publications enter
    // this history. Kernel read traffic and buffered pwrite calls alone
    // cannot establish a drive's sustainable write service.
    void observe_durable_write(StorageDevice const& device, uint64_t bytes, uint64_t write_ns, uint64_t sync_ns,
                              Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_);
        if (auto at = writes_.find(write_key(device)); at != writes_.end()) at->second.add(bytes, write_ns, sync_ns, now);
    }
    void observe_durable_write(uint64_t filesystem, uint64_t bytes, uint64_t write_ns, uint64_t sync_ns)
    {
        std::lock_guard lock(mutex_);
        if (auto at = filesystems_.find(filesystem); at != filesystems_.end())
            writes_.at(write_key(at->second)).add(bytes, write_ns, sync_ns, Clock::now());
    }
    long double write_ns_per_byte(StorageDevice const& device) const
    {
        std::lock_guard lock(mutex_);
        auto const at = writes_.find(write_key(device));
        return at == writes_.end() ? 0 : at->second.service;
    }
    // Fresh installed-reader challenge completion times, not RPC/process wall
    // times. The declared deadline remains the resource gate's responsibility.
    void observe_farming(uint64_t response_ns, uint64_t deadline_ns = 0, bool missed = false,
                         Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_);
        farming_at_ = now; farming_response_ = response_ns; farming_deadline_ = deadline_ns;
        bool const late = missed || (deadline_ns && response_ns >= deadline_ns / 2);
        if (late) pressure(now);
        changed_.notify_all();
    }
    void observe_pressure(bool pressured, Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_);
        if (pressured) pressure(now);
        changed_.notify_all();
    }
    // Sampling and selection are bounded by the registered physical leaves.
    // Inactive-drive pressure is distinguishable from our own traffic; busy
    // counters during construction alone never prove a foreign farming load.
    void poll(Clock::time_point now = Clock::now())
    { std::lock_guard lock(mutex_); poll_locked(now); }

    long double routing_cost(StorageDevice const& device, Clock::time_point now = Clock::now())
    {
        if (device.nonrotating || device.drives.empty()) return 0;
        std::lock_guard lock(mutex_); poll_locked(now);
        auto const writer = writes_.find(write_key(device));
        auto const write_cost = writer == writes_.end() ? 0 : writer->second.service;
        long double result = -1;
        for (auto const& name : device.drives) if (auto at = drives_.find(name); at != drives_.end())
        {
            auto const& drive = at->second;
            // An unused/long-deferred physical drive receives a bounded probe,
            // including a slow drive; observations are not permanent bans.
            bool const busy = now < drive.foreign_until;
            bool const probe = drive.selected ? selection_ - drive.selected >= 2 * drives_.size() : !busy;
            result = std::max(result, probe ? -1.L : (busy ? 1000000.L : 0.L) +
                std::max({drive.ns_per_byte, drive.device_ns_per_byte, write_cost}));
        }
        return result;
    }
    void selected(StorageDevice const& device)
    {
        std::lock_guard lock(mutex_); ++selection_;
        for (auto const& name : device.drives) if (auto at = drives_.find(name); at != drives_.end()) at->second.selected = selection_;
    }
    // Bytes per nanosecond available to a scratch stream. Multiple paths to
    // one volume do not multiply its rate. Prefer block-device service to a
    // buffered syscall and let foreign traffic keep its observed share.
    long double bandwidth(StorageDevice const& device, Clock::time_point now = Clock::now())
    {
        std::lock_guard lock(mutex_); poll_locked(now);
        long double service = 0, occupied = 0;
        for (auto const& name : device.drives) if (auto at = drives_.find(name); at != drives_.end())
        {
            auto const& drive = at->second;
            service = std::max(service, drive.counters ? (drive.bulk_bytes ? drive.bulk_ns / drive.bulk_bytes : 0) : drive.ns_per_byte);
            occupied = std::max(occupied, drive.occupied_fraction(now));
        }
        return service > 0 ? (1 - occupied) / service : 0;
    }
    long double write_bandwidth(StorageDevice const& device, Clock::time_point now = Clock::now())
    {
        auto const bulk = bandwidth(device, now), service = write_ns_per_byte(device);
        return service ? (bulk ? std::min(bulk, 1 / service) : 1 / service) : bulk;
    }
    // Only combine rates observed during the same busy interval. In
    // particular, isolated drive peaks cannot establish a shared HBA rate.
    // Reserve each volume's current outside traffic before adding its rate.
    long double concurrent_bandwidth(std::span<StorageDevice const> devices, Clock::time_point now = Clock::now())
    {
        if (devices.size() < 2) return 0;
        std::lock_guard lock(mutex_); poll_locked(now);
        Clock::time_point sampled{}; long double total = 0;
        size_t covered = 0, width = 0;
        for (auto const& device : devices)
        {
            Clock::time_point latest{}; long double rate = 0, occupied = 0;
            size_t paths = 0;
            for (auto const& name : device.drives) if (auto it = drives_.find(name); it != drives_.end())
            {
                auto const& drive = it->second;
                occupied = std::max(occupied, drive.occupied_fraction(now));
                if (drive.busy_sample > latest) { latest = drive.busy_sample; rate = 0; paths = 0; }
                if (drive.busy_sample == latest && drive.busy_rate > 0)
                { rate = std::max(rate, drive.busy_rate); width = drive.busy_width; ++paths; }
            }
            if (!rate || (total && latest != sampled)) return 0;
            sampled = latest; total += rate * (1 - occupied); covered += paths;
        }
        return covered == width ? total : 0;
    }
    // Ordinary construction samples transfers without installing a farming
    // throttle. The protected path already observes its own native permits.
    void observe_transfer(StorageDevice const& device, uint64_t bytes, uint64_t ns,
                          Transfer transfer = Transfer::read, Clock::time_point now = Clock::now())
    {
        if (!bytes || !device.rotating || device.drives.empty()) return;
        std::lock_guard lock(mutex_);
        for_drives(device, [&](Drive& drive)
        {
            drive.own_at = now;
            drive.submit(transfer, bytes);
            if (ns)
            {
                long double const cost = static_cast<long double>(ns) / bytes;
                drive.ns_per_byte = drive.ns_per_byte ? (3 * drive.ns_per_byte + cost) / 4 : cost;
            }
        });
        poll_locked(now);
    }
    class Permit
    {
    public:
        Permit() = default;
        Permit(Permit&& other) noexcept
            : governor_(std::exchange(other.governor_, nullptr)), device_(other.device_), bytes_(other.bytes_), limited_(other.limited_) {}
        Permit& operator=(Permit&& other) noexcept
        {
            if (this != &other)
            {
                complete(0, 0);
                governor_ = std::exchange(other.governor_, nullptr); device_ = other.device_; bytes_ = other.bytes_; limited_ = other.limited_;
            }
            return *this;
        }
        ~Permit() { complete(0, 0); }
        Permit(Permit const&) = delete;
        Permit& operator=(Permit const&) = delete;
        size_t bytes() const { return bytes_; }
        void complete(uint64_t bytes, uint64_t elapsed_ns, Clock::time_point now = Clock::now(), Transfer transfer = Transfer::read)
        {
            if (auto* governor = std::exchange(governor_, nullptr))
            {
                if (limited_) governor->complete(*device_, bytes, elapsed_ns, now, transfer);
                else governor->observe_transfer(*device_, bytes, elapsed_ns, transfer, now);
            }
        }
    private:
        friend class DiskIoGovernor;
        Permit(DiskIoGovernor* governor, StorageDevice const* device, size_t bytes, bool limited = true)
            : governor_(governor), device_(device), bytes_(bytes), limited_(limited) {}
        DiskIoGovernor* governor_ = nullptr;
        StorageDevice const* device_ = nullptr;
        size_t bytes_ = 0;
        bool limited_ = true;
    };
    Permit acquire(StorageDevice const& device, size_t requested, std::function<void()> const& check_running = {})
    {
        if (device.nonrotating && !device.drives.empty() && !forecast_may_apply(Clock::now())) return Permit(nullptr, &device, requested);
        register_device(device);
        std::unique_lock lock(mutex_);
        if (auto const now = Clock::now(); !forecast_covers(device, now) && !regular_limit(device, now))
            return Permit(this, &device, requested, false);
        require(pending_.size() < 4096, "too many queued disk operations");
        uint64_t const ticket = ++ticket_; pending_.push_back({ticket, &device});
        try
        {
            for (;;)
            {
                if (check_running) { lock.unlock(); check_running(); lock.lock(); }
                auto const now = Clock::now(); poll_locked(now);
                if (queued_turn(ticket, device, now)) if (auto permit = try_acquire_locked(device, requested, now))
                {
                    erase_ticket(ticket); changed_.notify_all(); return std::move(*permit);
                }
                auto wake = now + std::chrono::milliseconds(10);
                for_drives(device, [&](Drive& drive) { if (drive.next > now) wake = std::min(wake, drive.next); });
                changed_.wait_until(lock, wake);
            }
        }
        catch (...)
        {
            if (!lock.owns_lock()) lock.lock();
            erase_ticket(ticket); changed_.notify_all(); throw;
        }
    }
    std::optional<Permit> try_acquire(StorageDevice const& device, size_t requested, Clock::time_point now = Clock::now())
    {
        if (device.nonrotating && !device.drives.empty() && !forecast_may_apply(now)) return Permit(nullptr, &device, requested);
        register_device(device); std::lock_guard lock(mutex_); poll_locked(now);
        if (!forecast_covers(device, now) && !regular_limit(device, now)) return Permit(this, &device, requested, false);
        if (!pending_.empty() && (!scoped() || !queued_turn(0, device, now))) return {};
        return try_acquire_locked(device, requested, now);
    }
    Permit acquire(int descriptor, size_t requested, std::function<void()> const& check_running = {})
    {
        file_io::Stat value{};
        StorageDevice const* device = &unknown_device_;
        {
            std::lock_guard lock(mutex_);
            if (!file_io::inspect_fd(descriptor, &value))
                if (auto at = filesystems_.find(uint64_t(value.st_dev)); at != filesystems_.end()) device = &at->second;
        }
        return acquire(*device, requested, check_running);
    }
    Status status(Clock::time_point now = Clock::now()) const
    {
        std::lock_guard lock(mutex_);
        if (scoped())
        {
            size_t pressured = 0; bool known = false;
            for (auto const& source : sources_) { pressured += now < source.pressure_until; known |= now < source.known_until; }
            return {drives_.size(), active_, pressured, known, pressured != 0, completed_bytes_, waits_, forecast_may_apply(now)};
        }
        bool const filter = now.time_since_epoch().count() < filter_until_.load(std::memory_order_relaxed);
        return {drives_.size(), active_, filter ? 1 : limit_, farming_known(now) || filter,
            (now < pressure_until_ && observed_limiting(now)) || filter, completed_bytes_, waits_, forecast_may_apply(now)};
    }
    // A job-wide planning decision can only use an unscoped local observer.
    bool pressured(StorageDevice const* device = nullptr) const
    {
        auto const now = Clock::now();
        if (device && forecast_may_apply(now))
        {
            std::lock_guard lock(mutex_);
            if (forecast_covers(*device, now)) return true;
        }
        if (!scoped()) return status(now).pressured;
        std::lock_guard lock(mutex_); return device && !(device->nonrotating && !device->drives.empty()) && scoped_pressure(*device, now);
    }
    bool farming_pressured(StorageDevice const& device, Clock::time_point now = Clock::now()) const
    {
        std::lock_guard lock(mutex_);
        if (forecast_covers(device, now)) return true;
        if (scoped()) return !(device.nonrotating && !device.drives.empty()) && scoped_pressure(device, now);
        return now.time_since_epoch().count() < filter_until_.load(std::memory_order_relaxed) ||
            (farming_known(now) && now < pressure_until_ && observed_limiting(now));
    }
    bool lookup_due(StorageDevice const& device, Clock::time_point now) const
    {
        if (!forecast_may_apply(now)) return false;
        std::lock_guard lock(mutex_); return forecast_covers(device, now);
    }
    bool lookup_due(Clock::time_point now) const { return forecast_may_apply(now); }
    // Show the controller's existing bulk-service estimate without polling or
    // changing the feedback that governs construction.
    std::optional<std::pair<long double, long double>> observed_bulk_bandwidth(std::string const& leaf,
        Clock::time_point now = Clock::now()) const
    {
        std::lock_guard lock(mutex_);
        auto const it = drives_.find(leaf);
        if (it == drives_.end() || !it->second.bulk_ns) return {};
        auto const& drive = it->second;
        auto const rate = drive.bulk_bytes / drive.bulk_ns;
        return std::pair{rate, rate * (1 - drive.occupied_fraction(now))};
    }
    void record_farming_service(FarmingServiceRecord const& record, uint64_t deadline_ns, size_t source = 0)
    {
        std::lock_guard lock(mutex_);
        auto& history = scoped() ? sources_.at(source).history : farming_service_;
        history.add(record, deadline_ns);
        if (!scoped() && record.filter_pass && record.eligible)
        {
            auto const until = history.window(record.at).filter_expires.time_since_epoch().count();
            if (until > filter_until_.load(std::memory_order_relaxed)) filter_until_.store(until, std::memory_order_relaxed);
        }
    }
    // This hint belongs only to the locally bound reader and known filesystems.
    // The regular governor continues to protect other observed farming activity.
    void begin_farming_point(size_t source, unsigned index, Clock::time_point at, uint64_t deadline_ns)
    {
        std::lock_guard lock(mutex_);
        if (source != forecast_source_ || !forecast_immediate_ || index != forecast_point_ || forecast_volumes_.empty() || at <= forecast_at_ ||
            at - forecast_at_ > 2 * forecast_period_) return;
        auto const& history = scoped() ? sources_.at(source).history : farming_service_;
        auto const spacing = forecast_due_ ? *forecast_due_ - forecast_at_ : forecast_period_;
        auto const hold = std::min<Clock::duration>(spacing / 2, history.lookup_reservation(at, deadline_ns));
        active_volumes_.swap(forecast_volumes_);
        active_begin_.store(at.time_since_epoch().count(), std::memory_order_relaxed);
        active_until_.store((at + hold).time_since_epoch().count(), std::memory_order_relaxed);
        changed_.notify_all();
    }
    void forecast_farming(size_t source, Clock::time_point at, unsigned index, Clock::duration period,
                          uint64_t deadline_ns, uint64_t plots, std::span<uint64_t const> filesystems,
                          std::optional<Clock::duration> spacing, Clock::duration jitter = {}, unsigned steps = 1,
                          unsigned current = 0, std::weak_ptr<LookupSchedule const> schedule = {})
    {
        std::lock_guard lock(mutex_);
        forecast_source_ = source;
        forecast_volumes_.assign(filesystems.begin(), filesystems.end());
        forecast_at_ = at; forecast_point_ = index; forecast_plots_ = plots;
        forecast_period_ = period; forecast_due_.reset(); forecast_end_ = {};
        forecast_immediate_ = steps == 1; forecast_schedule_.reset();
        Clock::time_point begin{}, end{};
        if (plots && !filesystems.empty() && period > Clock::duration{})
        {
            // Eligibility lasts through the reader's freshness bound even when
            // there is no reliable arrival estimate to schedule a hold against.
            forecast_end_ = at + 2 * period;
            if (spacing && *spacing > Clock::duration{})
            {
                forecast_due_ = at + *spacing * steps;
                auto const& history = scoped() ? sources_.at(source).history : farming_service_;
                auto const reserve = std::min<Clock::duration>(*spacing / 4, history.lookup_reservation(at, deadline_ns) + jitter);
                forecast_schedule_ = std::move(schedule); forecast_index_ = current;
                forecast_spacing_ = *spacing; forecast_reserve_ = reserve;
                // A later hit is guidance for a scratch grant, never a reason
                // to stop I/O before the preceding point is actually seen.
                if (!forecast_immediate_) forecast_end_ = std::min(forecast_end_, *forecast_due_);
                else
                {
                    auto const lead = std::min(reserve, std::max<Clock::duration>(jitter, farming_log_poll_interval));
                    begin = *forecast_due_ - lead; end = *forecast_due_ + reserve; forecast_end_ = end;
                }
            }
        }
        forecast_begin_.store(begin.time_since_epoch().count(), std::memory_order_relaxed);
        forecast_until_.store(end.time_since_epoch().count(), std::memory_order_relaxed);
        changed_.notify_all();
    }
    void clear_farming_forecast(size_t source)
    {
        std::lock_guard lock(mutex_);
        if (source != forecast_source_) return;
        forecast_at_ = forecast_end_ = {}; forecast_plots_ = 0;
        forecast_schedule_.reset();
        forecast_volumes_ = {}; active_volumes_ = {};
        forecast_until_.store(0, std::memory_order_relaxed); active_until_.store(0, std::memory_order_relaxed);
        changed_.notify_all();
    }
    // Price only the confirmed points a proposed write would span. Shared
    // partitions can have eligible groups at the same point, so count the
    // reservation once per spindle and point. Leave measured rates untouched.
    long double scratch_time_ns(StorageDevice const& device, long double work_ns, Clock::time_point now) const
    {
        if (device.nonrotating || work_ns <= 0) return work_ns;
        std::lock_guard lock(mutex_);
        if (now < forecast_at_ || now >= forecast_end_ || !forecast_due_) return work_ns;
        auto schedule = forecast_schedule_.lock();
        if (!schedule) return work_ns;
        using Ns = std::chrono::duration<long double, std::nano>;
        auto const spacing = Ns(forecast_spacing_).count(), reserve = Ns(forecast_reserve_).count();
        auto const age = Ns(now - forecast_at_).count();
        if (Ns(*forecast_due_ - now).count() >= work_ns) return work_ns;
        std::bitset<3 * UINT8_MAX> occupied;
        size_t end = 0;
        for (auto const& [id, counts] : *schedule)
        {
            if (!forecast_matches(device, id)) continue;
            auto const limit = std::min(counts.size(), occupied.size());
            for (size_t i = forecast_index_ + 1; i < limit; ++i)
                if (counts[i]) occupied.set(i);
            end = std::max(end, limit);
        }
        for (size_t i = forecast_index_ + 1; i < end; ++i)
        {
            auto const due = spacing * (i - forecast_index_) - age;
            if (due >= work_ns) break;
            if (occupied[i]) work_ns += std::clamp(due + reserve, 0.L, reserve);
        }
        return work_ns;
    }
    void include_farming_forecast(FarmingServiceWindow& result, size_t source, Clock::time_point now) const
    {
        std::lock_guard lock(mutex_);
        if (source == forecast_source_ && now >= forecast_at_ && now < forecast_end_)
        {
            result.forecast_plots = forecast_plots_; result.forecast_point = forecast_point_;
            if (forecast_due_) result.forecast_in_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::max(Clock::duration{}, *forecast_due_ - now)).count();
            result.forecast_expires = forecast_end_;
        }
    }
    FarmingServiceWindow farming_service(Clock::time_point now = Clock::now(), size_t source = 0) const
    {
        FarmingServiceWindow result;
        { std::lock_guard lock(mutex_); result = (scoped() ? sources_.at(source).history : farming_service_).window(now); }
        include_farming_forecast(result, source, now);
        return result;
    }
    uint64_t memory_bytes() const
    {
        std::lock_guard lock(mutex_); uint64_t bytes = initial_memory_bytes(pending_.capacity()) +
            (forecast_volumes_.capacity() + active_volumes_.capacity()) * sizeof(uint64_t);
        for (auto const& [key, value] : writes_)
            bytes += sizeof(key) + key.capacity() + 1 + sizeof(value) + 4 * sizeof(void*);
        bytes += sources_.capacity() * sizeof(Source);
        for (auto const& source : sources_)
        {
            bytes += (source.scope.log.native().capacity() + 1) * sizeof(std::filesystem::path::value_type) +
                source.scope.devices.capacity() * sizeof(StorageDevice);
            for (auto const& device : source.scope.devices)
            {
                bytes += storage_snapshot_bytes(device) - sizeof(device);
            }
        }
        for (auto const& [name, drive] : drives_) { (void)drive; bytes += sizeof(Drive) + sizeof(std::string) + 4 * sizeof(void*) + name.capacity() + 1; }
        for (auto const& [id, device] : filesystems_)
        {
            (void)id; bytes += storage_snapshot_bytes(device) + 5 * sizeof(void*);
        }
        return bytes;
    }
    static std::optional<Counters> sample_device(std::string const& name)
    {
#ifdef __linux__
        // Only kernel-discovered major:minor leaves form sysfs paths. NVMe
        // subsystem names and unresolved/foreign identities remain unknown.
        if (name.empty() || name.find(':') == name.npos || name.find_first_not_of("0123456789:") != name.npos) return {};
        std::ifstream input(file_io::native_path("/sys/dev/block") / name / "stat");
        Counters value; uint64_t merged_reads, merged_writes;
        if (!(input >> value.reads >> merged_reads >> value.read_sectors >> value.read_ms >> value.writes >> merged_writes >>
              value.write_sectors >> value.write_ms >> value.inflight >> value.busy_ms >> value.queue_ms)) return {};
        return value;
#else
        (void)name; return {};
#endif
    }
private:
    static constexpr char const* unknown_drive = "unresolved";
    struct Drive
    {
        struct Stream
        {
            long double physical = 0, submitted = 0, carry = 0;
            long double outside()
            {
                long double const excess = physical - submitted - carry;
                // Cached submissions may reach disk in the following interval.
                // Credit them once, separately for reads and writes.
                carry = std::min(submitted, std::max(0.L, -excess));
                physical = submitted = 0;
                return std::max(0.L, excess);
            }
        } reads, writes;
        std::optional<Counters> counters;
        Clock::time_point sampled{}, own_at{}, next{}, foreign_until{};
        long double ns_per_byte = 0, device_ns_per_byte = 0, foreign_fraction = 0;
        Clock::time_point busy_sample{}, share_until{}, traffic_since{};
        long double occupied_fraction(Clock::time_point now) const
        { return now < share_until ? foreign_fraction : 0; }
        long double traffic_busy_ns = 0;
        long double busy_rate = 0, interval_rate = 0, bulk_bytes = 0, bulk_ns = 0;
        size_t busy_width = 0;
        uint64_t selected = 0;
        size_t active = 0;
        void submit(Transfer transfer, uint64_t bytes)
        {
            if (transfer == Transfer::read) reads.submitted += bytes;
            if (transfer == Transfer::write) writes.submitted += bytes;
        }
    };
    std::map<std::string, Drive> drives_;
    // Single-disk partitions share a writer. A multi-disk volume supplies
    // only its aggregate time, which cannot be assigned to individual leaves.
    static std::string const& write_key(StorageDevice const& device)
    { return device.drives.size() == 1 ? device.drives.front() : device.filesystem; }
    std::map<std::string, DurableWriteHistory> writes_;
    void register_writer_locked(StorageDevice const& device)
    { writes_.try_emplace(write_key(device)); }
    std::map<uint64_t, StorageDevice> filesystems_;
    StorageDevice unknown_device_;
    Sampler sampler_;
    Mode mode_;
    struct Source
    {
        FarmingScope scope;
        FarmingServiceHistory history;
        Clock::time_point pressure_until{}, known_until{};
        size_t active = 0;
        explicit Source(FarmingScope value) : scope(std::move(value)) {}
        bool covers(StorageDevice const& device) const
        { return std::any_of(scope.devices.begin(), scope.devices.end(), [&](auto const& target) { return shares_storage(target, device); }); }
    };
    std::vector<Source> sources_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    struct Pending { uint64_t ticket; StorageDevice const* device; };
    std::vector<Pending> pending_;
    Clock::time_point sampled_{}, window_{}, pressure_until_{}, trial_after_{}, farming_at_{};
    std::atomic<Clock::duration::rep> observed_limit_until_{0};
    std::atomic<Clock::duration::rep> filter_until_{0}, forecast_begin_{0}, forecast_until_{0}, active_begin_{0}, active_until_{0};
    Clock::time_point forecast_at_{}, forecast_end_{};
    std::optional<Clock::time_point> forecast_due_;
    Clock::duration forecast_period_{};
    std::weak_ptr<LookupSchedule const> forecast_schedule_;
    Clock::duration forecast_spacing_{}, forecast_reserve_{};
    unsigned forecast_index_ = 0;
    bool forecast_immediate_ = false;
    size_t forecast_source_ = 0;
    unsigned forecast_point_ = 0;
    uint64_t forecast_plots_ = 0;
    std::vector<uint64_t> forecast_volumes_, active_volumes_;
    size_t active_ = 0, limit_ = 1;
    uint64_t completed_bytes_ = 0, window_bytes_ = 0, waits_ = 0, selection_ = 0, ticket_ = 0;
    uint64_t farming_response_ = 0, farming_deadline_ = 0;
    FarmingServiceHistory farming_service_;
    long double baseline_rate_ = 0;
    bool waiting_ = false, trial_ = false;
    void register_drive(std::string const& name)
    { drives_.try_emplace(name); }
    std::string unresolved(StorageDevice const& device) const
    { return scoped() && !device.filesystem.empty() ? "filesystem " + device.filesystem : unknown_drive; }
    template<class Operation> void for_drives(StorageDevice const& device, Operation operation)
    {
        if (device.nonrotating && !device.drives.empty()) return; // SSD forecast waits need no rotational pacing state.
        if (device.drives.empty()) operation(drives_.at(unresolved(device)));
        else for (auto const& name : device.drives) operation(drives_.at(name));
    }
    void erase_ticket(uint64_t ticket)
    { pending_.erase(std::find_if(pending_.begin(), pending_.end(), [&](Pending const& p) { return p.ticket == ticket; })); }
    bool scoped_pressure(StorageDevice const& device, Clock::time_point now) const
    { return std::any_of(sources_.begin(), sources_.end(), [&](auto const& s) { return now < s.pressure_until && s.covers(device); }); }
    bool forecast_may_apply(Clock::time_point now) const
    {
        auto const ticks = now.time_since_epoch().count();
        return (ticks < forecast_until_.load(std::memory_order_relaxed) && ticks >= forecast_begin_.load(std::memory_order_relaxed)) ||
            (ticks < active_until_.load(std::memory_order_relaxed) && ticks >= active_begin_.load(std::memory_order_relaxed));
    }
    bool forecast_matches(StorageDevice const& device, uint64_t id) const
    {
        uint64_t device_id = 0;
        auto const end = device.filesystem.data() + device.filesystem.size();
        auto const parsed = std::from_chars(device.filesystem.data(), end, device_id);
        if (parsed.ec == std::errc{} && parsed.ptr == end && device_id == id) return true;
        if (auto at = filesystems_.find(id); at != filesystems_.end())
        {
            auto const& target = at->second;
            return (!device.filesystem.empty() && device.filesystem == target.filesystem) || (!device.drives.empty() && !target.drives.empty() &&
                storage_may_overlap(device, target));
        }
        return false;
    }
    bool forecast_covers(StorageDevice const& device, Clock::time_point now) const
    {
        if (!forecast_may_apply(now)) return false;
        auto matches = [&](uint64_t id) { return forecast_matches(device, id); };
        auto const ticks = now.time_since_epoch().count();
        return (ticks < forecast_until_.load(std::memory_order_relaxed) && ticks >= forecast_begin_.load(std::memory_order_relaxed) &&
                std::any_of(forecast_volumes_.begin(), forecast_volumes_.end(), matches)) ||
            (ticks < active_until_.load(std::memory_order_relaxed) && ticks >= active_begin_.load(std::memory_order_relaxed) &&
                std::any_of(active_volumes_.begin(), active_volumes_.end(), matches));
    }
    bool regular_limit(StorageDevice const& device, Clock::time_point now) const
    {
        if (device.nonrotating && !device.drives.empty()) return false;
        if (scoped()) return scoped_pressure(device, now);
        auto const ticks = now.time_since_epoch().count();
        return observed_limiting(now) || ticks < filter_until_.load(std::memory_order_relaxed);
    }
    bool observed_limiting(Clock::time_point now) const
    { return mode_ == Mode::protected_farm || now.time_since_epoch().count() < observed_limit_until_.load(std::memory_order_relaxed); }
    bool at_limit(StorageDevice const& device, Clock::time_point now) const
    {
        if (!scoped()) return active_ >= (now.time_since_epoch().count() < filter_until_.load(std::memory_order_relaxed) ? 1 : limit_);
        return std::any_of(sources_.begin(), sources_.end(), [&](auto const& s)
            { return s.active && now < s.pressure_until && s.covers(device); });
    }
    bool ready(StorageDevice const& device, Clock::time_point now)
    {
        if (forecast_covers(device, now)) return false;
        if (!regular_limit(device, now)) return true;
        bool blocked = at_limit(device, now);
        for_drives(device, [&](Drive& drive) { blocked = blocked || drive.active || now < drive.next; });
        return !blocked;
    }
    bool queued_turn(uint64_t ticket, StorageDevice const& device, Clock::time_point now)
    {
        // An older eligible request wins. A waiter for one busy physical disk
        // must not leave other independent disks idle behind it.
        for (auto const& pending : pending_)
        {
            if (pending.ticket == ticket) return true;
            if (scoped() && !shares_storage(device, *pending.device) &&
                std::none_of(sources_.begin(), sources_.end(), [&](auto const& s)
                    { return now < s.pressure_until && s.covers(device) && s.covers(*pending.device); })) continue;
            if (ready(*pending.device, now)) return false;
        }
        return true;
    }
    std::optional<Permit> try_acquire_locked(StorageDevice const& device, size_t requested, Clock::time_point now)
    {
        if (forecast_covers(device, now)) { ++waits_; return {}; }
        if (!regular_limit(device, now)) return Permit(this, &device, requested, false);
        bool local = false, foreign = false;
        for_drives(device, [&](Drive& drive)
        { local = local || drive.active || now < drive.next; foreign = foreign || now < drive.foreign_until; });
        if (at_limit(device, now) || local)
        {
            ++waits_;
            if (!local) waiting_ = true;
            return {};
        }
        if (!scoped() && foreign && now >= pressure_until_) pressure(now);
        ++active_; size_t bytes = requested;
        for (auto& source : sources_) if (source.covers(device)) ++source.active;
        for_drives(device, [&](Drive& drive)
        {
            ++drive.active; drive.own_at = now;
            // Aim for a short syscall, bounded even before a measured rate
            // exists. Cached timings are tuning evidence only.
            uint64_t const quantum = scoped() || now < pressure_until_ ? 5000000 : 20000000;
            long double const service = std::max(drive.ns_per_byte, drive.device_ns_per_byte);
            uint64_t const ceiling = drive.device_ns_per_byte ? 4 * 1024 * 1024 : 1024 * 1024;
            uint64_t const measured = service > 0 ? uint64_t(std::clamp<long double>(
                quantum / service, 65536, ceiling)) : ceiling;
            bytes = std::min(bytes, size_t(measured));
        });
        return Permit(this, &device, bytes);
    }
    bool farming_known(Clock::time_point now) const
    { return farming_at_ != Clock::time_point{} && now >= farming_at_ && now - farming_at_ <= std::chrono::seconds(30); }
    bool farming_timely(Clock::time_point now) const
    { return farming_known(now) && farming_deadline_ && farming_response_ < farming_deadline_ / 2; }
    void pressure(Clock::time_point now)
    {
        // Multiplicative decrease and a hold avoid repeated grow/shrink cycles.
        limit_ = std::max<size_t>(1, limit_ / 2); pressure_until_ = now + std::chrono::seconds(2);
        if (mode_ == Mode::observed_farm && farming_known(now))
            observed_limit_until_.store(std::min(pressure_until_, farming_at_ + std::chrono::seconds(30)).time_since_epoch().count(),
                std::memory_order_relaxed);
        trial_after_ = now + std::chrono::seconds(5); trial_ = false; baseline_rate_ = 0;
    }
    void poll_locked(Clock::time_point now)
    {
        if (sampled_ != Clock::time_point{} && now >= sampled_ && now - sampled_ < std::chrono::milliseconds(250)) return;
        sampled_ = now;
        if (!farming_timely(now)) limit_ = std::min<size_t>(limit_, 2);
        size_t busy = 0;
        for (auto& [name, drive] : drives_)
        {
            drive.interval_rate = 0;
            auto current = sampler_ ? sampler_(name) : std::optional<Counters>{};
            if (current && drive.counters && current->busy_ms >= drive.counters->busy_ms &&
                current->read_sectors >= drive.counters->read_sectors && current->write_sectors >= drive.counters->write_sectors)
            {
                drive.reads.physical += (current->read_sectors - drive.counters->read_sectors) * 512.L;
                drive.writes.physical += (current->write_sectors - drive.counters->write_sectors) * 512.L;
                auto const interval = std::chrono::duration_cast<std::chrono::nanoseconds>(now - drive.sampled).count();
                drive.traffic_busy_ns += std::clamp<long double>((current->busy_ms - drive.counters->busy_ms) * 1000000.L,
                    0, std::max<int64_t>(0, interval));
                if (now - drive.traffic_since >= std::chrono::seconds(1))
                {
                    long double const physical = drive.reads.physical + drive.writes.physical;
                    long double const outside = drive.reads.outside() + drive.writes.outside();
                    auto const elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - drive.traffic_since).count();
                    // Attribute bulk traffic even while this plot is active.
                    // Metadata-only contention is observable on a quiet disk.
                    long double const fraction = physical >= 1024 * 1024 ? outside / physical :
                        !drive.active && drive.own_at < drive.traffic_since ? 1.L : 0.L;
                    drive.foreign_fraction = std::min(.99L, fraction * drive.traffic_busy_ns / elapsed);
                    drive.share_until = now + std::chrono::seconds(2);
                    drive.traffic_since = now; drive.traffic_busy_ns = 0;
                }
                // Sector and busy counters see completed block work below the
                // page cache. Do not let fast cached writes erase that service
                // cost or create an unbounded deferred writeback queue.
                long double const sectors = static_cast<long double>(current->read_sectors - drive.counters->read_sectors) +
                    (current->write_sectors - drive.counters->write_sectors);
                if (sectors && current->busy_ms > drive.counters->busy_ms)
                {
                    long double const service = (current->busy_ms - drive.counters->busy_ms) * 1000000.L / (sectors * 512.L);
                    drive.device_ns_per_byte = drive.device_ns_per_byte ? (drive.device_ns_per_byte * 3 + service) / 4 : service;
                    // Small metadata transactions and seeks do not measure a
                    // spindle's sequential transfer rate. Weight bulk samples
                    // by bytes so a short flush cannot sideline a whole disk.
                    if (sectors >= 2048)
                    {
                        long double const ns_busy = (current->busy_ms - drive.counters->busy_ms) * 1000000.L;
                        drive.bulk_bytes = .75L * drive.bulk_bytes + sectors * 512.L;
                        drive.bulk_ns = .75L * drive.bulk_ns + ns_busy;
                        auto const ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - drive.sampled).count();
                        if (ns > 0 && ns_busy >= .8L * ns)
                        { drive.interval_rate = sectors * 512.L / ns; ++busy; }
                    }
                }
            }
            else
            {
                drive.device_ns_per_byte = drive.bulk_bytes = drive.bulk_ns = drive.busy_rate = 0; drive.busy_sample = {};
                drive.reads = {}; drive.writes = {}; drive.traffic_busy_ns = drive.foreign_fraction = 0; drive.traffic_since = now;
            }
            if (current && drive.counters && now > drive.sampled && drive.own_at < drive.sampled &&
                !drive.active && now - drive.own_at > std::chrono::seconds(1) &&
                current->busy_ms >= drive.counters->busy_ms && current->queue_ms >= drive.counters->queue_ms)
            {
                auto const ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - drive.sampled).count();
                if (ms > 0 && (static_cast<long double>(current->busy_ms - drive.counters->busy_ms) / ms >= .75L ||
                    static_cast<long double>(current->queue_ms - drive.counters->queue_ms) / ms >= 1.L))
                    drive.foreign_until = now + std::chrono::seconds(1);
            }
            drive.counters = current; drive.sampled = now;
        }
        // A serial tail cannot replace a joint measurement. Only reuse the
        // sample for a plan covering the physical paths that produced it.
        if (busy > 1) for (auto& [name, drive] : drives_) if (drive.interval_rate > 0)
        { drive.busy_sample = now; drive.busy_rate = drive.interval_rate; drive.busy_width = busy; }
        if (scoped()) return; // Each pressured reader has its own native permit.
        if (window_ == Clock::time_point{} || now < window_) { window_ = now; window_bytes_ = completed_bytes_; return; }
        if (now - window_ < std::chrono::seconds(2)) return;
        long double const ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - window_).count();
        long double const rate = (completed_bytes_ - window_bytes_) / ns;
        if (now >= pressure_until_ && now >= trial_after_ && rate > 0)
        {
            if (trial_)
            {
                // Whole-window throughput also sees a shared HBA/controller
                // ceiling without assuming one independent lane per disk.
                if (rate < baseline_rate_ * 1.05L)
                { limit_ = std::max<size_t>(1, limit_ - 1); trial_after_ = now + std::chrono::seconds(5); }
                trial_ = false;
            }
            else if (waiting_ && limit_ < std::min(drives_.size(), farming_timely(now) ? drives_.size() : size_t(2)))
            { baseline_rate_ = rate; ++limit_; trial_ = true; }
        }
        window_ = now; window_bytes_ = completed_bytes_; waiting_ = false;
    }
    void complete(StorageDevice const& device, uint64_t bytes, uint64_t elapsed_ns, Clock::time_point now = Clock::now(),
                  Transfer transfer = Transfer::read)
    {
        std::lock_guard lock(mutex_);
        --active_; completed_bytes_ = grow_add(completed_bytes_, bytes);
        for (auto& source : sources_) if (source.covers(device)) --source.active;
        for_drives(device, [&](Drive& drive)
        {
            --drive.active; drive.own_at = now; drive.submit(transfer, bytes);
            if (bytes && elapsed_ns)
            {
                long double const rate = static_cast<long double>(elapsed_ns) / bytes;
                drive.ns_per_byte = drive.ns_per_byte ? (drive.ns_per_byte * 3 + rate) / 4 : rate;
            }
            // Leave regular gaps for foreign random reads. Unknown farming
            // feedback retains the larger reserve; pressure remains finite.
            auto const divisor = scoped() || now < pressure_until_ || now < drive.foreign_until ? 1 : farming_timely(now) ? 8 : 4;
            long double const physical = bytes * drive.device_ns_per_byte;
            long double const service = std::max(static_cast<long double>(elapsed_ns), physical);
            long double const deferred = std::max(0.L, physical - elapsed_ns);
            uint64_t const delay = bytes && !drive.device_ns_per_byte ?
                uint64_t(std::min(50000000.L, bytes * 20000000.L / (1024 * 1024))) :
                uint64_t(std::clamp<long double>(deferred + service / divisor, 0, 50000000));
            drive.next = now + std::chrono::nanoseconds(delay);
        });
        changed_.notify_all();
    }
};

// FAT directory inode numbers are assigned as entries are read. An existing
// protected binding in the farm or in its owner's account recovers the native
// identity saved when the job started. Retirement verifies its sources separately.
inline std::string farming_directory_identity(std::filesystem::path const& path)
{
    file_io::Stat locator{};
    auto const metadata = path / ".xchplot2";
    if (!file_io::inspect_link(metadata, &locator, file_io::FileUse::ordinary)) {
        if (file_io::is_regular(locator.st_mode)) return farm_metadata_detail::farm_account_binding(path).second;
#ifdef __linux__
        auto const binding = metadata / farm_metadata_detail::directory_binding_name;
        if (file_io::is_directory(locator.st_mode) && locator.st_uid == ::geteuid() && !(locator.st_mode & 0077) &&
            farm_metadata_detail::present(binding)) {
            farm::inventory_detail::RootHandle root(path), records(metadata);
            farm_metadata_detail::private_directory(root, records);
            return farm_metadata_detail::read_bound_identity(root, binding, binding);
        }
#endif
    }
    return farm_metadata_detail::native_directory_identity(path);
}

inline bool farming_mount_within(std::filesystem::path const& mount, std::filesystem::path const& root)
{
    auto m = mount.begin(), r = root.begin();
    for (; r != root.end(); ++r, ++m)
    {
        if (m == mount.end()) return false;
#ifdef _WIN32
        auto const a = m->native(), b = r->native();
        if (::CompareStringOrdinal(a.c_str(), int(a.size()), b.c_str(), int(b.size()), TRUE) != CSTR_EQUAL) return false;
#else
        if (*m != *r) return false;
#endif
    }
    return true;
}

struct FarmingDestinationDiscovery
{
    std::vector<std::filesystem::path> selected;
    std::vector<std::pair<std::filesystem::path, std::string>> skipped;
    std::map<std::filesystem::path, std::string> identities;
    std::map<std::filesystem::path, std::string> read_only; // Readable, verified mounts for an existing job.
    std::map<std::filesystem::path, uint64_t> mount_ids;
    std::pair<std::string, uint64_t> selection(std::filesystem::path const& path) const
    {
        auto const& source = read_only.contains(path) ? read_only : identities;
        return {source.at(path), mount_ids.contains(path) ? mount_ids.at(path) : 0};
    }
};

inline void require_discovered_mount(std::filesystem::path const& path,
    std::pair<std::string, uint64_t> const& selected)
{
    bool matches = farming_directory_identity(file_io::resolved_path(path)) == selected.first;
#ifdef __linux__
    farm::inventory_detail::RootHandle pin(path);
    matches = matches && selected.second && farming_mount_id(pin.handle.fd) == selected.second;
#endif
    require(matches, "mounted destination changed after discovery: " + file_io::path_text(path) +
        ". Reconnect the selected drive and retry, or preview the current drives with plan");
}

// Probe the rights needed to create plots and their private recovery directory
// without writing a test file during a preview.
inline std::string farming_write_issue(std::filesystem::path const& directory)
{
#ifdef _WIN32
    auto const path = pos2gpu::private_storage_path(directory, true);
    auto const file = ::CreateFileW(path.c_str(), FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY | FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (file == INVALID_HANDLE_VALUE)
    {
        auto const error = ::GetLastError();
        if (error == ERROR_WRITE_PROTECT) return "read-only volume";
        return "cannot write to the directory (" + std::system_category().message(int(error)) + ")";
    }
    DWORD flags = 0;
    bool const read_only = ::GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, &flags, nullptr, 0) &&
        (flags & FILE_READ_ONLY_VOLUME);
    ::CloseHandle(file);
    if (read_only) return "read-only volume";
#else
    if (::access(directory.c_str(), W_OK | X_OK))
    {
        if (errno == EROFS) return "read-only mount";
        return "cannot write to the directory (" + std::generic_category().message(errno) + ")";
    }
#endif
    return {};
}

inline void require_farming_write_access(std::filesystem::path const& directory)
{
    auto const issue = farming_write_issue(directory);
    if (!issue.empty()) throw std::runtime_error(file_io::path_text(directory) + ": " + issue +
        ". Restore write access on the original drive and retry");
}

inline std::vector<std::filesystem::path> farming_mount_paths(std::istream& mounts,
    std::vector<std::pair<std::filesystem::path, std::string>>* skipped = nullptr,
    std::map<std::filesystem::path, std::set<uint64_t>>* visible_mounts = nullptr, bool include_read_only = false)
{
    std::vector<std::filesystem::path> paths;
    visit_farming_mounts(mounts, [&](auto id, auto, auto const&, auto const&, auto path, auto const& options)
    {
        bool const writable = options == "rw" || options.starts_with("rw,");
        if (!writable && skipped) skipped->emplace_back(path, "read-only mount");
        if (writable || include_read_only)
        {
            if (visible_mounts) (*visible_mounts)[path].insert(id);
            paths.push_back(std::move(path));
        }
    });
    return paths;
}

class FarmingPathExclusions
{
    using Path = std::filesystem::path;
    std::vector<Path> paths_;
#ifdef __linux__
    std::optional<FarmingMountTable> mounts_;
    using Location = FarmingMountTable::Location;
    std::set<Location> protected_;
    bool protects(Location where) const
    {
        for (;; where.second = where.second.parent_path())
        {
            if (protected_.contains(where)) return true;
            if (where.second == where.second.root_path()) return false;
        }
    }
#endif
public:
    explicit FarmingPathExclusions(std::span<Path const> exclusions = {})
    {
        if (exclusions.empty()) return;
#ifdef __linux__
        mounts_.emplace();
#endif
        for (auto const& excluded : exclusions)
        {
            auto const absolute = file_io::normalized_absolute(excluded);
            auto const canonical = std::filesystem::weakly_canonical(absolute);
            paths_.push_back(absolute);
            if (canonical != absolute) paths_.push_back(canonical);
#ifdef __linux__
            protected_.insert(mounts_->location(canonical));
#endif
        }
#ifdef __linux__
        // Include child filesystems mounted inside a protected tree, even
        // when reached by a bind mount elsewhere in the namespace.
        size_t before;
        do
        {
            before = protected_.size();
            for (auto const& [id, mount] : mounts_->records)
            {
                auto parent = mounts_->records.find(mount.parent);
                if (parent != mounts_->records.end() && farming_mount_within(mount.point, parent->second.point) &&
                    protects(FarmingMountTable::location(parent->second, mount.point))) protected_.emplace(mount.device, mount.root);
            }
        } while (before != protected_.size());
#endif
    }
    bool empty() const { return paths_.empty(); }
    bool excludes_backing(FilePlacement const& placement, Path const& relative = {}) const
    {
        if (empty() || placement.pool == FilePlacement::Pool::ordinary) return false;
        // A share with incomplete branch information cannot prove that it
        // respects a protection requested for its underlying storage.
        if (!placement.identified || placement.backing_directories.empty()) return true;
        for (auto const& branch : placement.backing_directories)
            if (contains(relative.empty() ? branch : branch / relative)) return true;
        return false;
    }
    bool excludes_directory(Path const& directory) const
    { return !empty() && (contains(directory) || excludes_backing(file_placement(directory))); }
    bool contains(Path const& path) const
    {
        if (empty()) return false;
        auto const absolute = file_io::normalized_absolute(path);
        auto const canonical = std::filesystem::weakly_canonical(absolute);
        for (auto const& excluded : paths_)
            if (farming_mount_within(absolute, excluded) || farming_mount_within(canonical, excluded)) return true;
#ifdef __linux__
        return protects(mounts_->location(canonical));
#else
        for (auto parent = canonical;;)
        {
            for (auto const& excluded : paths_)
            {
                std::error_code error;
                if (std::filesystem::equivalent(parent, excluded, error)) return true;
                require(!error || error == std::errc::no_such_file_or_directory || error == std::errc::not_a_directory,
                    "cannot inspect path for farm exclusions");
            }
            auto next = pos2gpu::storage_parent_path(parent);
            if (next == parent) return false;
            parent = std::move(next);
        }
#endif
    }
};

// Mount tables name visible paths. Trim the trailing separator used by Windows
// volume enumeration so the root of a mounted folder compares as itself.
inline std::filesystem::path farming_mount_path(std::filesystem::path path)
{
#ifdef _WIN32
    // Mount Manager lists visible drive letters and mounted folders. The
    // no-follow I/O path for a folder-only volume can instead use its GUID.
    if (pos2gpu::windows_volume_root_length(path.native()))
    {
        std::error_code error;
        auto visible = std::filesystem::canonical(path, error);
        if (!error) path = std::move(visible);
    }
#endif
    path = path.lexically_normal();
    if (path.has_relative_path() && path.filename().empty()) path = path.parent_path();
    return path;
}

inline bool farming_mount_below(std::filesystem::path const& mount, std::filesystem::path const& root)
{
    return farming_mount_within(mount, root) && !farming_mount_within(root, mount);
}

// Two names for the same tree can have unrelated inode/device IDs through
// FUSE. A plan must not count them twice or retire one source through both.
inline std::map<std::filesystem::path, std::filesystem::path> pooled_directory_aliases(
    std::span<std::filesystem::path const> directories)
{
    namespace fs = std::filesystem;
    std::map<fs::path, fs::path> aliases;
#ifdef __linux__
    if (directories.size() < 2) return aliases;
    std::vector<std::pair<fs::path, fs::path>> direct;
    std::vector<std::pair<fs::path, FilePlacement>> shares;
    for (auto const& directory : directories)
    {
        auto path = farming_mount_path(file_io::resolved_path(directory));
        auto placement = file_placement(path);
        if (placement.pool == FilePlacement::Pool::ordinary) direct.emplace_back(std::move(path), directory);
        else shares.emplace_back(directory, std::move(placement));
    }
    if (shares.empty()) return aliases;
    FarmingMountTable mounts;
    std::map<FarmingMountTable::Location, fs::path> native;
    for (auto const& [path, directory] : direct) native.emplace(mounts.location(path), directory);
    for (auto const& [directory, placement] : shares)
    {
        for (auto const& backing : placement.backing_directories)
        {
            auto const path = mounts.location(fs::weakly_canonical(backing));
            auto const child = native.lower_bound(path);
            if (child != native.end() && child->first.first == path.first && farming_mount_within(child->first.second, path.second))
            { aliases.emplace(directory, child->second); break; }
            auto parent = path;
            for (;;)
            {
                auto const at = native.find(parent);
                if (at != native.end()) { aliases.emplace(directory, at->second); break; }
                if (!parent.second.has_relative_path()) break;
                parent.second = parent.second.parent_path();
            }
            if (aliases.contains(directory)) break;
        }
        if (!aliases.contains(directory)) for (auto const& backing : placement.backing_directories)
            native.emplace(mounts.location(fs::weakly_canonical(backing)), directory);
    }
#else
    (void)directories;
#endif
    return aliases;
}

inline FarmingDestinationDiscovery farming_destination_discovery(std::span<std::filesystem::path const> scopes,
    bool descendants_only, bool include_read_only = false, [[maybe_unused]] uint64_t memory_limit = UINT64_MAX)
{
    namespace fs = std::filesystem;
    FarmingDestinationDiscovery result;
    auto& candidates = result.selected;
    std::set<fs::path> read_only;
    bool const scoped = !scopes.empty();
    auto selected = [&](fs::path const& path) -> std::optional<fs::path>
    {
        auto const visible = farming_mount_path(path);
        if (scoped && std::none_of(scopes.begin(), scopes.end(), [&](auto const& root) {
            return descendants_only ? farming_mount_below(visible, root) : farming_mount_within(visible, root);
        })) return {};
        std::error_code error;
        (void)fs::canonical(visible, error);
        if (error)
        {
            result.skipped.emplace_back(visible, "cannot resolve mount path: " + error.message());
            return {};
        }
        // A Windows folder mount can resolve to a different drive letter. Keep
        // its name under the requested parent; the native identity deduplicates it.
        return visible;
    };
#ifdef __linux__
    std::ifstream mounts("/proc/self/mountinfo");
    require(mounts.is_open(), "cannot open mounted filesystem list");
    std::vector<std::pair<fs::path, std::string>> skipped;
    std::map<fs::path, std::set<uint64_t>> visible_mounts;
    auto const paths = farming_mount_paths(mounts, &skipped, scoped ? &visible_mounts : nullptr, include_read_only);
    for (auto const& [path, reason] : skipped)
    {
        if (auto const canonical = selected(path)) result.skipped.emplace_back(*canonical, reason);
    }
    for (auto const& path : paths)
    {
        auto const canonical = selected(path); if (!canonical) continue;
        auto skip = [&](std::string reason) { result.skipped.emplace_back(*canonical, std::move(reason)); };
        auto const decoded = file_io::path_text(*canonical);
        if (!scoped && (decoded == "/" || decoded == "/home" || decoded == "/usr" || decoded == "/var" ||
            decoded == "/boot" || decoded.starts_with("/boot/") || decoded == "/efi"))
        { skip("system storage omitted from automatic suggestions"); continue; }
        struct statfs filesystem{};
        if (::statfs(path.c_str(), &filesystem)) { skip("cannot inspect mounted filesystem"); continue; }
        if (ram_backed_filesystem(uint64_t(filesystem.f_type))) { skip("RAM-backed filesystem"); continue; }
        // A block-backed mount can store plots independently of its format.
        // Btrfs can report an anonymous device, and mounted shares need no
        // local block device. Include shares when their scope was requested.
        auto const type = uint32_t(filesystem.f_type);
        auto const pool = type == file_io::fuse_magic ? file_placement(*canonical).pool : FilePlacement::Pool::ordinary;
        if (pool == FilePlacement::Pool::unraid && (*canonical == "/mnt/user" || *canonical == "/mnt/user0"))
        { skip("Unraid share root. Select a share directory such as /mnt/user/plots to plot through it"); continue; }
        file_io::Stat info{};
        if (file_io::inspect_path(*canonical, &info)) { skip("cannot inspect mount device"); continue; }
        auto const device = std::to_string(major(info.st_dev)) + ":" + std::to_string(minor(info.st_dev));
        std::error_code error;
        bool const block = fs::exists(fs::path("/sys/dev/block") / device, error);
        constexpr uint32_t ntfs_magic = 0x5346544e, zfs_magic = 0x2fc12fc1;
        bool const local = type == EXT4_SUPER_MAGIC || type == XFS_SUPER_MAGIC || type == BTRFS_SUPER_MAGIC ||
            type == ntfs_magic || type == zfs_magic || type == F2FS_SUPER_MAGIC ||
            type == MSDOS_SUPER_MAGIC || type == file_io::exfat_magic || pool == FilePlacement::Pool::mergerfs;
        if (!block && !local && !(scoped && filesystem.f_blocks > 0))
        { skip("storage backing could not be selected automatically. Specify its directory to use it"); continue; }
        if (::access(path.c_str(), W_OK | X_OK))
        {
            skip("mount directory is not writable and searchable");
            if (!include_read_only || ::access(path.c_str(), R_OK | X_OK)) continue;
            read_only.insert(*canonical);
        }
        candidates.push_back(*canonical);
    }
#elif defined(_WIN32)
    std::array<wchar_t, 32768> windows{};
    auto const length = ::GetWindowsDirectoryW(windows.data(), DWORD(windows.size()));
    wchar_t const system = length && length < windows.size() ? wchar_t(std::towupper(windows[0])) : L'C';
    std::map<fs::path, std::wstring> mounted_volumes;
    std::array<wchar_t, 64> volume{};
    HANDLE const volumes = ::FindFirstVolumeW(volume.data(), DWORD(volume.size()));
    require(volumes != INVALID_HANDLE_VALUE, "cannot list mounted volumes");
    struct Close { HANDLE handle; ~Close() { ::FindVolumeClose(handle); } } close{volumes};
    do
    {
        auto const kind = ::GetDriveTypeW(volume.data());
        DWORD flags = 0;
        bool const inspected = ::GetVolumeInformationW(volume.data(), nullptr, 0, nullptr, nullptr, &flags, nullptr, 0);
        DWORD length = 0;
        std::vector<wchar_t> paths(MAX_PATH + 1);
        while (!::GetVolumePathNamesForVolumeNameW(volume.data(), paths.data(), DWORD(paths.size()), &length))
        {
            require(::GetLastError() == ERROR_MORE_DATA && length > paths.size(), "cannot read mounted volume paths");
            MEMORYSTATUSEX status{}; status.dwLength = sizeof(status);
            require(::GlobalMemoryStatusEx(&status) && length <= std::min<uint64_t>(paths.max_size(),
                std::min<uint64_t>(memory_limit, status.ullAvailPhys) / (4 * sizeof(wchar_t))),
                "mounted volume aliases exceed the discovery memory grant");
            paths.resize(length);
        }
        if (!length) continue;
        require(length <= paths.size() && !paths[length - 1] && (length == 1 || !paths[length - 2]),
            "invalid mounted volume path list");
        for (auto path = paths.data(); *path; path += std::wcslen(path) + 1)
        {
            fs::path const mounted(path);
            auto const canonical = selected(mounted); if (!canonical) continue;
            std::string reason;
            if (!scoped && std::towupper(path[0]) == system) reason = "system storage omitted from automatic suggestions";
            else if (kind != DRIVE_FIXED && kind != DRIVE_REMOVABLE) reason = "unsupported drive type for automatic discovery";
            else if (!inspected) reason = "cannot inspect mounted filesystem";
            else if (flags & FILE_READ_ONLY_VOLUME) reason = "read-only volume";
            if (!reason.empty())
            {
                result.skipped.emplace_back(*canonical, reason);
                if (!include_read_only || !inspected || !(flags & FILE_READ_ONLY_VOLUME) ||
                    (kind != DRIVE_FIXED && kind != DRIVE_REMOVABLE)) continue;
                read_only.insert(*canonical);
            }
            if (scoped) mounted_volumes.emplace(*canonical, volume.data());
            candidates.push_back(*canonical);
        }
    } while (::FindNextVolumeW(volumes, volume.data(), DWORD(volume.size())));
    require(::GetLastError() == ERROR_NO_MORE_FILES, "cannot finish listing mounted volumes");
#else
    require(!scoped || descendants_only, "--discover-drives requires Linux or Windows mount discovery");
#endif
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    // Bind mounts of the same directory must not become duplicate destinations.
    std::map<std::string, fs::path> identities;
    std::erase_if(candidates, [&](auto const& path)
    {
        try
        {
            auto const identity = farming_directory_identity(file_io::resolved_path(path));
            // The mount may disappear between reading the OS table and
            // opening it. Never admit the directory exposed underneath.
#ifdef __linux__
            if (scoped)
            {
                farm::inventory_detail::RootHandle current(path);
                auto const id = farming_mount_id(current.handle.fd);
                auto const at = visible_mounts.find(path);
                require(id && at != visible_mounts.end() && at->second.contains(*id),
                    "mount changed during discovery. Check its original drive and retry");
                result.mount_ids.emplace(path, *id);
            }
#elif defined(_WIN32)
            if (scoped)
            {
                std::array<wchar_t, 64> current{};
                auto const point = path / L"";
                require(::GetVolumeNameForVolumeMountPointW(point.c_str(), current.data(), DWORD(current.size())) &&
                    mounted_volumes.at(path) == current.data(), "volume changed during discovery. Check its original drive and retry");
            }
#endif
            if (read_only.contains(path)) { result.read_only.emplace(path, identity); return true; }
            auto const [previous, inserted] = identities.emplace(identity, path);
            if (inserted)
            {
                if (scoped) result.identities.emplace(path, identity);
                return false;
            }
            result.skipped.emplace_back(path, "same destination as " + file_io::path_text(previous->second));
        }
        catch (std::runtime_error const& error) { result.skipped.emplace_back(path, error.what()); }
        return true;
    });
    auto const aliases = pooled_directory_aliases(candidates);
    std::erase_if(candidates, [&](auto const& path) {
        auto const alias = aliases.find(path);
        if (alias == aliases.end()) return false;
        result.identities.erase(path);
        result.skipped.emplace_back(path, "pooled view overlaps selected storage at " + file_io::path_text(alias->second));
        return true;
    });
    std::sort(result.skipped.begin(), result.skipped.end());
    result.skipped.erase(std::unique(result.skipped.begin(), result.skipped.end()), result.skipped.end());
    return result;
}

inline FarmingDestinationDiscovery farming_destination_discovery(std::filesystem::path const& under = {}, uint64_t memory_limit = UINT64_MAX)
{
    if (under.empty()) return farming_destination_discovery(std::span<std::filesystem::path const>{}, false, false, memory_limit);
    require(std::filesystem::is_directory(under), "--discover-drives requires an existing directory: " + file_io::path_text(under));
    std::array const scope{farming_mount_path(file_io::resolved_path(under))};
    return farming_destination_discovery(scope, false, false, memory_limit);
}

inline std::vector<std::filesystem::path> farming_destination_candidates(std::filesystem::path const& under = {})
{
    auto result = farming_destination_discovery(under);
    require(under.empty() || !result.selected.empty(), "no eligible writable data volume is mounted at or below " +
        file_io::path_text(under) + ". Use --directory-only DIR to target a directory itself or -v for discovery details");
    return std::move(result.selected);
}

namespace storage_detail
{
inline std::string nvme_subsystem_name(std::span<uint8_t const> field)
{
    if (field.size() != 256) return {};
    auto end = std::find(field.begin(), field.end(), uint8_t(0));
    auto const length = size_t(end - field.begin());
    if (end == field.end() || !length || length > 223) return {};
    std::string_view name(reinterpret_cast<char const*>(field.data()), length);
    if (!name.starts_with("nqn.") || !pos2gpu::valid_utf8(name) ||
        std::any_of(name.begin(), name.end(), [](unsigned char c) { return c <= 0x20 || c == 0x7f; })) return {};
    // Conservative subset of NVMe Base Specification, "NVMe Qualified Names":
    // date/domain names with ASCII DNS labels (including IDNA), no ASCII
    // whitespace/control bytes, and the UUID form. Other shapes stay unknown.
    // https://nvmexpress.org/specifications/
    // Compare accepted NQNs byte-for-byte; case/Unicode normalization changes identity.
    constexpr std::string_view uuid_prefix = "nqn.2014-08.org.nvmexpress:uuid:";
    if (name.starts_with(uuid_prefix))
    {
        auto const uuid = name.substr(uuid_prefix.size());
        if (uuid.size() != 36) return {};
        for (size_t i = 0; i < uuid.size(); ++i)
            if (i == 8 || i == 13 || i == 18 || i == 23)
            { if (uuid[i] != '-') return {}; }
            else if (!((uuid[i] >= '0' && uuid[i] <= '9') || (uuid[i] >= 'a' && uuid[i] <= 'f') ||
                       (uuid[i] >= 'A' && uuid[i] <= 'F'))) return {};
        return std::string(name);
    }
    if (name.size() <= 12 || name[8] != '-' || name[11] != '.') return {};
    for (auto i : {4, 5, 6, 7, 9, 10}) if (name[i] < '0' || name[i] > '9') return {};
    unsigned const month = unsigned(name[9] - '0') * 10 + unsigned(name[10] - '0');
    if (name.substr(4, 4) == "0000" || month < 1 || month > 12) return {};
    auto const colon = name.find(':', 12);
    if (colon == name.npos || colon + 1 == name.size()) return {};
    auto const domain = name.substr(12, colon - 12);
    auto alphanumeric = [](unsigned char c)
    { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); };
    size_t labels = 0;
    for (size_t first = 0; first < domain.size();)
    {
        auto last = domain.find('.', first); if (last == domain.npos) last = domain.size();
        if (last == first || last - first > 63 || !alphanumeric(domain[first]) || !alphanumeric(domain[last - 1])) return {};
        for (size_t i = first; i < last; ++i) if (!alphanumeric(domain[i]) && domain[i] != '-') return {};
        ++labels; first = last + 1;
    }
    if (labels < 2 || domain.back() == '.') return {};
    constexpr std::string_view reserved = "org.nvmexpress";
    if (domain.size() == reserved.size() && std::equal(domain.begin(), domain.end(), reserved.begin(), [](char a, char b)
        { return a == b || (a >= 'A' && a <= 'Z' && a - 'A' + 'a' == b); })) return {};
    return std::string(name);
}
#ifdef _WIN32
inline std::string disk_guid(DWORD number, STORAGE_DEVICE_NUMBER_EX const& id, DWORD bytes)
{
    if (bytes != sizeof(id) || id.Version != sizeof(id) || id.Size != sizeof(id) ||
        id.DeviceType != FILE_DEVICE_DISK || id.DeviceNumber != number || number == MAXDWORD) return {};
    std::array<uint8_t, sizeof(GUID)> guid;
    std::memcpy(guid.data(), &id.DeviceGuid, guid.size());
    if (std::all_of(guid.begin(), guid.end(), [](uint8_t byte) { return byte == 0; })) return {};
    return group_tools::hex(guid);
}
inline std::string nvme_subsystem_reply(std::span<uint8_t const> encoded)
{
    if (encoded.size() < sizeof(STORAGE_PROTOCOL_DATA_DESCRIPTOR)) return {};
    STORAGE_PROTOCOL_DATA_DESCRIPTOR descriptor{}; std::memcpy(&descriptor, encoded.data(), sizeof(descriptor));
    auto const& protocol = descriptor.ProtocolSpecificData;
    constexpr size_t base = offsetof(STORAGE_PROTOCOL_DATA_DESCRIPTOR, ProtocolSpecificData);
    if (descriptor.Version != sizeof(descriptor) || descriptor.Size < sizeof(descriptor) || descriptor.Size > encoded.size() ||
        protocol.ProtocolType != ProtocolTypeNvme || protocol.DataType != NVMeDataTypeIdentify ||
        protocol.ProtocolDataRequestValue != NVME_IDENTIFY_CNS_CONTROLLER || protocol.ProtocolDataOffset < sizeof(protocol) ||
        protocol.ProtocolDataOffset > encoded.size() - base) return {};
    size_t const offset = base + protocol.ProtocolDataOffset;
    if (protocol.ProtocolDataLength < sizeof(NVME_IDENTIFY_CONTROLLER_DATA) || protocol.ProtocolDataLength > encoded.size() - offset) return {};
    NVME_IDENTIFY_CONTROLLER_DATA controller{}; std::memcpy(&controller, encoded.data() + offset, sizeof(controller));
    if (!controller.VID || !controller.NN) return {};
    return nvme_subsystem_name(controller.SUBNQN);
}
inline std::string nvme_subsystem(HANDLE disk)
{
    // Microsoft's protocol-specific Identify query returns one fixed controller
    // payload. Unsupported drivers or malformed replies leave topology unknown.
    constexpr size_t size = offsetof(STORAGE_PROPERTY_QUERY, AdditionalParameters) +
        sizeof(STORAGE_PROTOCOL_SPECIFIC_DATA) + sizeof(NVME_IDENTIFY_CONTROLLER_DATA);
    static_assert(alignof(STORAGE_PROPERTY_QUERY) <= alignof(STORAGE_PROTOCOL_DATA_DESCRIPTOR));
    static_assert(alignof(STORAGE_PROTOCOL_SPECIFIC_DATA) <= alignof(STORAGE_PROTOCOL_DATA_DESCRIPTOR));
    static_assert(offsetof(STORAGE_PROPERTY_QUERY, AdditionalParameters) % alignof(STORAGE_PROTOCOL_SPECIFIC_DATA) == 0);
    alignas(STORAGE_PROTOCOL_DATA_DESCRIPTOR) std::array<uint8_t, size> encoded{};
    auto query = reinterpret_cast<STORAGE_PROPERTY_QUERY*>(encoded.data());
    query->PropertyId = StorageAdapterProtocolSpecificProperty; query->QueryType = PropertyStandardQuery;
    auto protocol = reinterpret_cast<STORAGE_PROTOCOL_SPECIFIC_DATA*>(query->AdditionalParameters);
    protocol->ProtocolType = ProtocolTypeNvme; protocol->DataType = NVMeDataTypeIdentify;
    protocol->ProtocolDataRequestValue = NVME_IDENTIFY_CNS_CONTROLLER;
    protocol->ProtocolDataOffset = sizeof(*protocol); protocol->ProtocolDataLength = sizeof(NVME_IDENTIFY_CONTROLLER_DATA);
    DWORD returned = 0;
    if (!::DeviceIoControl(disk, IOCTL_STORAGE_QUERY_PROPERTY, encoded.data(), DWORD(encoded.size()),
        encoded.data(), DWORD(encoded.size()), &returned, nullptr) || returned > encoded.size()) return {};
    return nvme_subsystem_reply(std::span<uint8_t const>(encoded).first(returned));
}
#endif
} // namespace storage_detail

// Follow partitions, device-mapper and RAID slaves to the underlying devices.
// Btrfs uses an anonymous st_dev, so obtain its filesystem UUID and device
// links through the kernel's filesystem-info ioctl and sysfs interface.
// Windows maps a volume's extents to physical disk numbers. Volume GUIDs
// identify filesystems, never evidence that their backing disks are separate.
// Dated measurements can also request the device GUID for each Windows disk.
inline StorageDevice storage_device(std::filesystem::path const& directory, std::vector<std::string>* windows_disk_guids = nullptr,
    StorageProbeCache* probes = nullptr)
{
    namespace fs = std::filesystem;
    if (windows_disk_guids) windows_disk_guids->clear();
    file_io::Stat info{}; require(!file_io::inspect_path(directory.c_str(), &info), "cannot inspect destination device");
    StorageDevice result{std::to_string(uint64_t(info.st_dev)), {}};
#ifdef __linux__
    std::vector<fs::path> roots;
    int fd = file_io::open_file(directory.c_str(), file_io::read_only | file_io::directory | file_io::close_on_exec);
    require(fd >= 0, "cannot open destination device directory");
    struct Close { int fd; ~Close() { file_io::close_file(fd); } } close{fd};
    require(!file_io::inspect_fd(fd, &info), "cannot inspect opened destination device");
    result.filesystem = std::to_string(uint64_t(info.st_dev));
    struct statfs filesystem{}; require(!::fstatfs(fd, &filesystem), "cannot inspect destination filesystem device");
    result.ram_backed = ram_backed_filesystem(uint64_t(filesystem.f_type));
    bool const zfs = unsigned(filesystem.f_type) == 0x2fc12fc1u;
    bool const nas = unsigned(filesystem.f_type) == 0x6969u || unsigned(filesystem.f_type) == 0xff534d42u ||
        unsigned(filesystem.f_type) == 0xfe534d42u;
    if (nas || zfs)
    {
        auto mount = farming_mount_info(fd);
        if (!mount) return result;
        if (nas)
        {
            if (mount->type == "nfs" || mount->type == "nfs4" || mount->type == "cifs" || mount->type == "smb3")
                storage_detail::network_mount(result, mount->options, mount->type.starts_with("nfs") ? 2049 : 445);
            return result;
        }
        if (mount->type != "zfs") return result;
        result.zfs_dataset = mount->source;
        auto const name = mount->source.substr(0, mount->source.find('/'));
        storage_detail::ZpoolLayout local;
        auto* pool = &local;
        if (probes)
        {
            auto [at, fresh] = probes->zpools.try_emplace(name); pool = &at->second;
            if (fresh) *pool = storage_detail::inspect_zpool(name);
        }
        else local = storage_detail::inspect_zpool(name);
        result.array = pool->array; result.pool_id = pool->pool_id; result.pool_free_bytes = pool->available;
        for (auto const& disk : pool->disks)
        {
            struct stat value{};
            if (::stat(disk.c_str(), &value) || !S_ISBLK(value.st_mode)) { result.array = {}; return result; }
            roots.push_back(fs::path("/sys/dev/block") / (std::to_string(major(value.st_rdev)) + ":" + std::to_string(minor(value.st_rdev))));
        }
    }
    else if (unsigned(filesystem.f_type) == 0x9123683eu)
    {
        struct btrfs_ioctl_fs_info_args btrfs{};
        if (!::ioctl(fd, BTRFS_IOC_FS_INFO, &btrfs))
        {
            std::ostringstream name; name << std::hex << std::setfill('0');
            for (size_t i = 0; i < sizeof(btrfs.fsid); ++i)
            {
                if (i == 4 || i == 6 || i == 8 || i == 10) name << '-';
                name << std::setw(2) << unsigned(btrfs.fsid[i]);
            }
            result.filesystem = "btrfs:" + name.str();
            auto const system = file_io::native_path("/sys/fs/btrfs") / name.str();
            // Unrestricted siblings can reclaim space for one another. Once
            // quota accounting is active, each subvolume has its own budget.
            btrfs_ioctl_get_subvol_info_args subvolume{};
            std::error_code error;
            if (!::ioctl(fd, BTRFS_IOC_GET_SUBVOL_INFO, &subvolume) &&
                fs::is_directory(system / "qgroups" / ("0_" + std::to_string(subvolume.treeid)), error))
                result.filesystem += ":subvol:" + std::to_string(subvolume.treeid);
            auto devices = fs::directory_iterator(system / "devices", error);
            while (!error && devices != fs::directory_iterator{} && roots.size() < btrfs.num_devices)
            { roots.push_back(devices->path()); devices.increment(error); }
            if (error || devices != fs::directory_iterator{} || roots.size() != btrfs.num_devices) roots.clear();
        }
    }
    else roots.push_back(file_io::native_path("/sys/dev/block") /
        (std::to_string(major(info.st_dev)) + ":" + std::to_string(minor(info.st_dev))));
    std::set<std::string> visited, leaves, physical_ids, aliases;
    bool unknown = roots.empty(), nonrotating = true, all_rotating = true, all_nvme = true;
    std::function<void(fs::path, unsigned)> walk = [&](fs::path path, unsigned depth)
    {
        std::error_code error; path = fs::canonical(file_io::native_path(path), error);
        if (error || depth > 32) { unknown = true; return; }
        if (fs::exists(file_io::native_path(path / "partition"), error)) path = path.parent_path();
        if (error) { unknown = true; return; }
        if (!visited.insert(file_io::path_text(path)).second) return;
        auto slaves = fs::directory_iterator(file_io::native_path(path / "slaves"), error);
        if (error) { unknown = true; return; }
        size_t children = 0;
        while (!error && slaves != fs::directory_iterator{})
        { ++children; walk(slaves->path(), depth + 1); slaves.increment(error); }
        if (error || slaves != fs::directory_iterator{}) { unknown = true; return; }
        if (children)
        {
            if (!depth && roots.size() == 1 && !zfs)
            {
                auto const level = storage_detail::attribute(path / "md/level");
                auto const members = storage_detail::unsigned_attribute(storage_detail::attribute(path / "md/raid_disks"));
                auto const degraded = storage_detail::attribute(path / "md/degraded");
                auto const action = storage_detail::attribute(path / "md/sync_action");
                if (members == children && members == physical_ids.size() &&
                    (level == "raid0" || (degraded == "0" && action == "idle")))
                {
                    unsigned copies = 0;
                    if (level == "raid10")
                    {
                        auto layout = storage_detail::unsigned_attribute(storage_detail::attribute(path / "md/layout"));
                        copies = unsigned(layout & 255) * unsigned((layout >> 8) & 255);
                    }
                    result.array = storage_detail::array_layout(level, unsigned(members), copies);
                }
            }
            return;
        }
        // A loop/file, zvol, network block device or virtual controller can hide
        // the same backing media as another volume even when dev_t differs.
        bool const nvme_subsystem = fs::exists(path.parent_path() / "subsysnqn", error) &&
            path.string().find("/virtual/nvme-subsystem/") != std::string::npos;
        if ((!nvme_subsystem && path.string().find("/virtual/") != std::string::npos) ||
            path.string().find("/virtio") != std::string::npos || path.string().find("/session") != std::string::npos ||
            path.string().find("/rport-") != std::string::npos ||
            path.string().find("/vmbus") != std::string::npos)
        { unknown = true; return; }
        for (auto parent = path; parent.has_relative_path(); parent = parent.parent_path())
        {
            auto const host = parent.filename().string();
            if (!host.starts_with("host") || host.size() == 4 || host.find_first_not_of("0123456789", 4) != host.npos) continue;
            auto driver = storage_detail::attribute(parent / "scsi_host" / host / "proc_name");
            if (driver == "megaraid_sas" || driver == "hpsa" || driver == "smartpqi" || driver == "aacraid" ||
                driver == "arcmsr" || driver == "vmw_pvscsi" || driver == "storvsc_host")
            { unknown = true; return; }
            break;
        }
        auto links = storage_detail::block_links(path);
        if (leaves.empty()) result.links = std::move(links);
        else std::erase_if(result.links, [&](auto const& link)
            { return std::find(links.begin(), links.end(), link) == links.end(); });
        auto const zoned = storage_detail::attribute(path / "queue/zoned");
        result.zoned |= zoned == "host-managed" || zoned == "host-aware";
        std::ifstream dev(path / "dev"); std::string device;
        if (!(dev >> device)) { unknown = true; return; }
        std::ifstream rotational(path / "queue/rotational"); unsigned rotating = 1;
        if (!(rotational >> rotating)) { nonrotating = false; all_rotating = false; }
        else
        {
            if (rotating) nonrotating = false;
            else all_rotating = false;
        }
        // All namespaces/paths belonging to one NVMe subsystem share a writer.
        std::ifstream nqn(path.parent_path() / "subsysnqn"); std::string subsystem;
        if (nqn >> subsystem) device = "nvme:" + subsystem;
        else if (path.filename().string().starts_with("nvme")) { unknown = true; return; }
        else all_nvme = false;
        leaves.insert(device);
        auto const wwid = storage_detail::attribute(path / "device/wwid");
        if (wwid.starts_with("naa.") || wwid.starts_with("eui."))
        { aliases.insert("scsi:" + wwid); physical_ids.insert("scsi:" + wwid); }
        else physical_ids.insert(device);
    };
    for (auto const& root : roots) walk(root, 0);
    if (!unknown && !leaves.empty())
    {
        result.drives.assign(leaves.begin(), leaves.end()); result.aliases.assign(aliases.begin(), aliases.end());
        result.nonrotating = nonrotating;
        result.rotating = all_rotating;
        result.nvme = nonrotating && all_nvme;
        if (zfs && physical_ids.size() != roots.size()) result.array = {};
    }
    else { result.array = {}; result.links.clear(); }
#elif defined(_WIN32)
    std::error_code error; auto path = fs::absolute(directory, error);
    if (error) return result;
    std::wstring mount(32768, L'\0');
    if (!::GetVolumePathNameW(pos2gpu::private_storage_path(path).c_str(), mount.data(), DWORD(mount.size()))) return result;
    result.ram_backed = ::GetDriveTypeW(mount.c_str()) == DRIVE_RAMDISK;
    if (::GetDriveTypeW(mount.c_str()) == DRIVE_REMOTE)
    {
        HANDLE handle = ::CreateFileW(pos2gpu::private_storage_path(path).c_str(), FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (handle != INVALID_HANDLE_VALUE)
        {
            struct Close { HANDLE handle; ~Close() { ::CloseHandle(handle); } } close{handle};
            try { storage_detail::smb_mount(handle, result, probes ? &probes->smb : nullptr); } catch (std::system_error const&) {}
        }
        return result;
    }
    std::array<wchar_t, 64> name{};
    if (!::GetVolumeNameForVolumeMountPointW(mount.c_str(), name.data(), DWORD(name.size()))) return result;
    std::wstring volume(name.data());
    if (volume.empty() || volume.back() != L'\\') return result;
    auto identity = fs::path(volume).u8string();
    result.filesystem = "windows:" + std::string(reinterpret_cast<char const*>(identity.data()), identity.size());
    volume.pop_back(); // Opening the volume itself requires no trailing slash.
    struct NativeFile
    {
        HANDLE value;
        ~NativeFile() { if (value != INVALID_HANDLE_VALUE) ::CloseHandle(value); }
    } source{::CreateFileW(volume.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr)};
    if (source.value == INVALID_HANDLE_VALUE) return result;
    std::vector<uint8_t> encoded(sizeof(VOLUME_DISK_EXTENTS));
    std::set<DWORD> disks;
    for (unsigned attempt = 0; attempt < 3; ++attempt)
    {
        DWORD returned = 0;
        auto extents = reinterpret_cast<VOLUME_DISK_EXTENTS*>(encoded.data());
        bool const complete = ::DeviceIoControl(source.value, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
            nullptr, 0, encoded.data(), DWORD(encoded.size()), &returned, nullptr);
        if (!complete && ::GetLastError() != ERROR_MORE_DATA) return result;
        constexpr size_t header = offsetof(VOLUME_DISK_EXTENTS, Extents);
        if (returned < sizeof(DWORD) || !extents->NumberOfDiskExtents ||
            extents->NumberOfDiskExtents > (std::numeric_limits<DWORD>::max() - header) / sizeof(DISK_EXTENT)) return result;
        size_t const required = offsetof(VOLUME_DISK_EXTENTS, Extents) + size_t(extents->NumberOfDiskExtents) * sizeof(DISK_EXTENT);
        if (!complete)
        {
            MEMORYSTATUSEX status{}; status.dwLength = sizeof(status);
            if (required <= encoded.size() || !::GlobalMemoryStatusEx(&status) ||
                required > status.ullAvailPhys / 8 || required > encoded.max_size()) return result;
            encoded.resize(required); continue;
        }
        if (returned < required || returned > encoded.size()) return result;
        for (DWORD index = 0; index < extents->NumberOfDiskExtents; ++index)
        {
            auto const& extent = extents->Extents[index];
            if (extent.StartingOffset.QuadPart < 0 || extent.ExtentLength.QuadPart <= 0) return result;
            disks.insert(extent.DiskNumber);
        }
        break;
    }
    if (disks.empty()) return result;
    bool nonrotating = true, all_rotating = true, all_nvme = true;
    std::vector<std::string> drives, guids;
    for (auto number : disks)
    {
        auto device_name = L"\\\\.\\PhysicalDrive" + std::to_wstring(number);
        NativeFile disk{::CreateFileW(device_name.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr)};
        if (disk.value == INVALID_HANDLE_VALUE) return result;
        STORAGE_PROPERTY_QUERY query{}; query.PropertyId = StorageDeviceProperty; query.QueryType = PropertyStandardQuery;
        STORAGE_DESCRIPTOR_HEADER header{}; DWORD returned = 0;
        if (!::DeviceIoControl(disk.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), &header, sizeof(header), &returned, nullptr) ||
            returned < sizeof(header) || header.Size < sizeof(STORAGE_DEVICE_DESCRIPTOR) || header.Size > 65536) return result;
        std::vector<uint8_t> description(header.Size);
        if (!::DeviceIoControl(disk.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), description.data(), DWORD(description.size()), &returned, nullptr) ||
            returned < sizeof(STORAGE_DEVICE_DESCRIPTOR) || returned > description.size()) return result;
        auto device = reinterpret_cast<STORAGE_DEVICE_DESCRIPTOR const*>(description.data());
        if (device->Size < sizeof(STORAGE_DEVICE_DESCRIPTOR) || device->Size > returned || device->Version < sizeof(STORAGE_DEVICE_DESCRIPTOR)) return result;
        // Virtual disks and storage arrays can share backing media despite
        // having distinct disk numbers. Their unresolved topology serializes.
        if (device->BusType == BusTypeSpaces)
        {
            if (disks.size() != 1) return result;
            if (!probes) storage_detail::inspect_spaces(number, result);
            else
            {
                auto [at, fresh] = probes->spaces.try_emplace(number);
                if (fresh) storage_detail::inspect_spaces(number, at->second);
                auto filesystem_name = std::move(result.filesystem); result = at->second; result.filesystem = std::move(filesystem_name);
            }
            return result;
        }
        if (device->BusType == BusTypeUnknown || device->BusType == BusTypeScsi || device->BusType == BusTypeVirtual || device->BusType == BusTypeFileBackedVirtual ||
            device->BusType == BusTypeiScsi || device->BusType == BusTypeFibre || device->BusType == BusTypeRAID || device->BusType >= BusTypeMax) return result;
        if (disks.size() == 1 && (device->BusType == BusTypeSas || device->BusType == BusTypeUsb))
        {
            SCSI_ADDRESS address{};
            if (::DeviceIoControl(disk.value, IOCTL_SCSI_GET_ADDRESS, nullptr, 0, &address, sizeof(address), &returned, nullptr) &&
                returned >= sizeof(address) && address.Length == sizeof(address))
                result.links.push_back({"scsi-port:" + std::to_string(address.PortNumber), 0});
        }
        if (windows_disk_guids)
        {
            STORAGE_DEVICE_NUMBER_EX id{};
            if (!::DeviceIoControl(disk.value, IOCTL_STORAGE_GET_DEVICE_NUMBER_EX, nullptr, 0, &id, sizeof(id), &returned, nullptr))
                return result;
            auto guid = storage_detail::disk_guid(number, id, returned);
            if (guid.empty()) return result;
            guids.push_back(std::move(guid));
        }
        if (device->BusType == BusTypeNvme)
        {
            auto subsystem = storage_detail::nvme_subsystem(disk.value);
            if (subsystem.empty()) return result;
            drives.push_back("windows:nvme:" + subsystem);
        }
        else all_nvme = false;
        query.PropertyId = StorageDeviceSeekPenaltyProperty;
        DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
        if (!::DeviceIoControl(disk.value, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof(query), &seek, sizeof(seek), &returned, nullptr) ||
            returned < sizeof(seek) || seek.Version < sizeof(seek) || seek.Size < sizeof(seek) || seek.IncursSeekPenalty > 1)
        { nonrotating = false; all_rotating = false; }
        else if (seek.IncursSeekPenalty) nonrotating = false;
        else all_rotating = false;
        drives.push_back("windows:disk:" + std::to_string(number));
    }
    result.drives = std::move(drives); result.nonrotating = nonrotating; result.rotating = all_rotating;
    result.nvme = nonrotating && all_nvme;
    if (windows_disk_guids) *windows_disk_guids = std::move(guids);
#endif
    return result;
}

inline StorageDevice farming_system_storage()
{
#ifdef _WIN32
    std::array<wchar_t, 32768> windows{};
    auto const length = ::GetWindowsDirectoryW(windows.data(), DWORD(windows.size()));
    require(length && length < windows.size(), "Cannot identify the Windows system volume. Check the destination and use --directory-only to select it explicitly.");
    return storage_device(std::filesystem::path(windows.data()));
#else
    return storage_device("/");
#endif
}

inline bool shares_system_space(StorageDevice const& device, StorageDevice const& system)
{
    // Partitions can have independent space on a single disk. Conversely,
    // subvolume quotas do not reserve free space for the operating system.
    auto volume = [](std::string_view id) {
        return id.starts_with("btrfs:") ? id.substr(0, id.find(":subvol:")) : id;
    };
    if (volume(device.filesystem) == volume(system.filesystem)) return true;
    auto pool = [](std::string_view dataset) { return dataset.substr(0, dataset.find('/')); };
    return !device.zfs_dataset.empty() && pool(device.zfs_dataset) == pool(system.zfs_dataset);
}

inline void DiskIoGovernor::register_directory(std::filesystem::path const& directory)
{
    file_io::Stat value{};
    require(!file_io::inspect_path(directory.c_str(), &value), "cannot bind disk feedback directory");
    register_device(storage_device(directory), uint64_t(value.st_dev));
}

inline std::vector<size_t> writer_groups(std::span<StorageDevice const> devices)
{
    std::vector<size_t> groups(devices.size(), 0);
    // Unresolved volumes share a writer and conflict with every other writer
    // at admission. This conflict is not transitive between two known disks.
    // Distinct IPs/shares can still be aliases of one multi-homed NAS.
    for (size_t i = 0; i < groups.size(); ++i) groups[i] = i;
    // Join aliases by their leaves once, including volumes spanning more
    // than one disk. Keep group numbers in first-destination order.
    auto root = [&](size_t i)
    {
        while (groups[i] != i)
        {
            groups[i] = groups[groups[i]]; i = groups[i];
        }
        return i;
    };
    std::map<std::string_view, size_t> leaves;
    size_t remote = SIZE_MAX, memory = SIZE_MAX, opaque = SIZE_MAX;
    for (size_t i = 0; i < devices.size(); ++i)
    {
        auto join = [&](auto& index, std::string_view key)
        {
            auto [at, added] = index.try_emplace(key, i);
            if (!added) groups[root(i)] = root(at->second);
        };
        for (auto const& drive : devices[i].drives) join(leaves, drive);
        for (auto const& alias : devices[i].aliases) join(leaves, alias);
        if (devices[i].drives.empty())
        {
            auto& shared = devices[i].ram_backed ? memory : !devices[i].remote_endpoint.empty() ? remote : opaque;
            if (shared == SIZE_MAX) shared = i;
            else groups[root(i)] = root(shared);
        }
    }
    for (size_t i = 0; i < groups.size(); ++i) groups[i] = root(i);
    std::vector<size_t> names(groups.size(), SIZE_MAX);
    size_t next = 0;
    for (auto& group : groups)
    {
        auto& name = names[group];
        if (name == SIZE_MAX) name = next++;
        group = name;
    }
    return groups;
}
// An unavailable directory retains its saved filesystem name. Link its forecast
// to a matching observed writer when that name identifies exactly one group.
// Its backing remains opaque for admission, since native device numbers can be
// reused after a reboot. An unmatched directory cannot join two observed disks.
inline std::vector<size_t> farming_forecast_groups(std::span<StorageDevice const> devices)
{
    auto groups = writer_groups(devices);
    if (std::none_of(devices.begin(), devices.end(), storage_backing_unknown)) return groups;
    std::map<std::string_view, size_t> known;
    for (size_t i = 0; i < devices.size(); ++i) if (!storage_backing_unknown(devices[i]) && !devices[i].filesystem.empty())
    {
        auto [at, fresh] = known.try_emplace(devices[i].filesystem, groups[i]);
        if (!fresh && at->second != groups[i]) at->second = SIZE_MAX;
    }
    for (size_t i = 0; i < devices.size(); ++i) if (storage_backing_unknown(devices[i]))
    {
        auto at = known.find(devices[i].filesystem);
        if (at != known.end() && at->second != SIZE_MAX) groups[i] = at->second;
    }
    return groups;
}
// Older plans serialized the entire job around any unresolved destination. Preserve that more conservative assignment
// when the same directory now exposes additional topology.
inline bool refined_storage(StorageDevice const& device)
{ return device.drives.empty() || !device.pool_id.empty() || device.array.layout.starts_with("zfs-"); }
template<class Directories>
inline std::vector<size_t> farming_writer_groups(std::span<StorageDevice const> devices,
    Directories const& saved, std::span<size_t const> present = {})
{
    auto groups = writer_groups(devices);
    if (saved.empty() || std::any_of(saved.begin(), saved.end(), [&](auto const& d) { return d.resource != saved.front().resource; }))
        return groups;
    auto const count = present.empty() ? std::min(saved.size(), devices.size()) : present.size();
    bool refined = false;
    std::set<size_t> previous;
    for (size_t i = 0; i < count; ++i)
    {
        auto const& old = saved[present.empty() ? i : present[i]];
        refined |= !old.storage.known_device && refined_storage(devices[i]);
        previous.insert(groups[i]);
    }
    if (!refined || previous.size() < 2) return groups;
    std::map<size_t, size_t> names;
    for (auto& group : groups)
    {
        if (previous.contains(group)) group = *previous.begin();
        group = names.try_emplace(group, names.size()).first->second;
    }
    return groups;
}
// Split a transport ceiling among distinct active physical resources, once per
// writer even when several paths or subvolumes alias it. Opaque links provide
// no independent read gain over one conservative unsampled volume.
inline std::vector<uint64_t> storage_read_ceilings(std::span<StorageDevice const> devices, std::span<size_t const> writers,
    std::span<size_t const> forecast_jobs = {})
{
    require(devices.size() == writers.size() && (forecast_jobs.empty() || forecast_jobs.size() == devices.size()),
        "storage resource count differs from destination count");
    struct Path { std::set<size_t> writers; uint64_t ceiling = UINT64_MAX; size_t first_job = SIZE_MAX; bool shared_jobs = false; };
    std::map<std::string_view, Path> paths;
    for (size_t i = 0; i < devices.size(); ++i) for (auto const& link : devices[i].links)
    {
        auto& path = paths[link.id]; path.writers.insert(writers[i]);
        if (link.bytes_per_second) path.ceiling = std::min(path.ceiling, link.bytes_per_second);
        if (!forecast_jobs.empty())
        {
            if (path.first_job == SIZE_MAX) path.first_job = forecast_jobs[i];
            else path.shared_jobs |= path.first_job != forecast_jobs[i];
        }
    }
    std::vector<uint64_t> rates(devices.size(), UINT64_MAX);
    for (size_t i = 0; i < devices.size(); ++i) for (auto const& link : devices[i].links)
    {
        auto const& path = paths.at(link.id);
        // A saved forecast already includes its own service envelope. Only
        // introduce transport sharing for newly competing jobs and writers.
        if (!forecast_jobs.empty() && (!path.shared_jobs || path.writers.size() == 1)) continue;
        auto ceiling = path.ceiling;
        if (ceiling == UINT64_MAX)
        {
            if (path.writers.size() == 1) continue;
            ceiling = uint64_t(farming_storage_profile({}).read_bytes_per_second);
        }
        rates[i] = std::min(rates[i], std::max<uint64_t>(1, ceiling / path.writers.size()));
    }
    return rates;
}
inline FarmingDestination farming_device_profile(StorageDevice const& device, FarmingDestination value, uint64_t ceiling = UINT64_MAX)
{
    bool const estimate_rate = !value.read_bytes_per_second;
    bool const estimate_queues = !value.read_concurrency;
    value.known_device = !device.drives.empty() && (device.rotating || device.nonrotating);
    value.opaque_backing = storage_backing_unknown(device);
    value.nonrotating = value.known_device && device.nonrotating;
    value = farming_storage_profile(value, device.nvme);
    if (value.known_device && estimate_rate) value.read_bytes_per_second *= device.array.columns;
    if (value.known_device && estimate_queues) value.read_concurrency = value.read_concurrency * std::min(1024u / value.read_concurrency, device.array.read_queues);
    value.read_bytes_per_second = std::min(value.read_bytes_per_second, static_cast<long double>(ceiling));
    return value;
}
// An uncalibrated destination gets the media estimate without any harvester
// lookup samples. A measured rate cannot outrun a known link on this path.
inline long double destination_write_rate(StorageDevice const& device, long double ns_per_byte)
{
    auto rate = ns_per_byte > 0 ? 1'000'000'000.0L / ns_per_byte :
        farming_device_profile(device, {}).read_bytes_per_second;
    for (auto const& link : device.links)
        if (link.bytes_per_second) rate = std::min<long double>(rate, link.bytes_per_second);
    return rate;
}
} // namespace group_grow
