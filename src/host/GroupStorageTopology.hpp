// Read-only transport and array observations for construction and farming forecasts.
#pragma once
#include "host/GroupHarvesterProfile.hpp"
#include <map>
#include <cstring>
#include <set>
#ifdef __linux__
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <sys/socket.h>
#include <sys/sysmacros.h>
#endif

namespace group_grow
{
struct StorageLink
{
    std::string id;
    uint64_t bytes_per_second = 0; // Negotiated ceiling; zero when unavailable.
    bool full_duplex = false;
    bool operator==(StorageLink const&) const = default;
};
struct StorageArray
{
    std::string layout;
    unsigned columns = 1, physical_columns = 1, read_queues = 1;
    bool operator==(StorageArray const&) const = default;
};
struct StorageDevice
{
    std::string filesystem;
    std::vector<std::string> drives;
    // Each flag requires every underlying drive to have that known type.
    // Both remain false for mixed media or an unknown rotation classification.
    bool nonrotating = false, rotating = false;
    bool ram_backed = false;
    bool nvme = false; // Every resolved leaf uses an NVMe controller.
    bool zoned = false;
    std::string remote_endpoint; // Only a confirmed off-host mount is disjoint from local media.
    std::vector<StorageLink> links; // Paths traversed by the entire volume, distinct from physical aliases.
    StorageArray array;
    std::string pool_id;
    uint64_t pool_free_bytes = UINT64_MAX, pool_footprint_bytes = 0;
    bool thin = false;
    std::vector<std::string> aliases; // Persistent SCSI LUN identifiers across distinct kernel paths.
    std::string zfs_dataset;
};
inline bool storage_backing_unknown(StorageDevice const& device)
{ return device.drives.empty() && device.remote_endpoint.empty() && !device.ram_backed; }
inline bool storage_may_overlap(StorageDevice const& a, StorageDevice const& b)
{
    if (!a.filesystem.empty() && a.filesystem == b.filesystem) return true;
    if (storage_backing_unknown(a) || storage_backing_unknown(b)) return true;
    if (a.drives.empty() || b.drives.empty())
        return (a.ram_backed && b.ram_backed) || (!a.remote_endpoint.empty() && !b.remote_endpoint.empty());
    for (auto const& drive : a.drives)
        if (std::find(b.drives.begin(), b.drives.end(), drive) != b.drives.end()) return true;
    for (auto const& alias : a.aliases)
        if (std::find(b.aliases.begin(), b.aliases.end(), alias) != b.aliases.end()) return true;
    return false;
}
// Process-local measurements can follow a confirmed export on this live mount.
// Persistent publication and reader samples still require backing-disk identity.
inline std::vector<std::string> construction_storage_scope(StorageDevice const& device)
{
    if (!device.drives.empty()) return device.drives;
    if (!device.filesystem.empty() && !device.remote_endpoint.empty())
        return {"nas:" + device.remote_endpoint + "/" + device.filesystem};
    return {};
}
namespace storage_detail
{
inline StorageArray array_layout(std::string_view level, unsigned members, unsigned copies = 0)
{
    if (members < 2) return {};
    if (level == "raid0") return {"stripe", members, members, members};
    if (level == "raid1") return {"mirror", 1, members, members};
    if (level == "raid10" && copies >= 2 && members % copies == 0)
        return {"striped-mirrors", members / copies, members, members};
    unsigned parity = level == "raid4" || level == "raid5" ? 1 : level == "raid6" ? 2 : level == "raidz3" ? 3 : 0;
    if (parity && members > parity + 1) return {"parity", members - parity, members, 1};
    return {};
}
inline std::string network_link(uint32_t index) { return "net:" + std::to_string(index); }

#ifdef __linux__
inline std::string attribute(std::filesystem::path const& path)
{
    std::ifstream in(path);
    std::array<char, 512> text{};
    return in.getline(text.data(), text.size()) ? std::string(text.data()) : std::string{};
}
inline uint64_t unsigned_attribute(std::string const& text)
{
    uint64_t value = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    return error == std::errc{} && end == text.data() + text.size() ? value : 0;
}
inline uint64_t link_rate(std::string const& field, std::string_view unit, long double bits, uint64_t width = 1)
{
    if (field.empty() || !width || width > 1024) return 0;
    std::istringstream text(field); text.imbue(std::locale::classic());
    long double speed = 0; std::string suffix;
    if (!(text >> speed) || !(speed > 0) || speed > 1000000) return 0;
    text >> suffix;
    return suffix == unit ? uint64_t(speed * bits * width / 8) : 0;
}
inline std::vector<StorageLink> block_links(std::filesystem::path path)
{
    namespace fs = std::filesystem;
    std::vector<StorageLink> links;
    for (unsigned depth = 0; depth < 64 && path.has_relative_path(); ++depth, path = path.parent_path())
    {
        auto const name = path.filename().string();
        std::error_code error;
        auto const subsystem = fs::read_symlink(path / "subsystem", error).filename().string();
        if (subsystem == "pci")
        {
            auto width = unsigned_attribute(attribute(path / "current_link_width"));
            links.push_back({"pci:" + name, link_rate(attribute(path / "current_link_speed"), "GT/s", 1000000000, width)});
        }
        else if (subsystem == "usb" && name.find('-') != name.npos && fs::exists(path / "busnum", error))
            links.push_back({"usb:" + name, link_rate(attribute(path / "speed"), "", 1000000)});
        else if (name.starts_with("port-") && fs::exists(path / "sas_port", error))
        {
            // A wide port combines its active PHYs. Missing/unstable membership
            // retains the shared path, without inferring a speed from one PHY.
            uint64_t speed = 0, count = 0;
            for (fs::directory_iterator it(path, error), end; !error && it != end; it.increment(error))
            {
                auto const phy = it->path().filename().string();
                if (!phy.starts_with("phy-")) continue;
                auto const rate = link_rate(attribute(it->path() / "sas_phy" / phy / "negotiated_linkrate"), "Gbit", 1000000000);
                if (!rate || rate > UINT64_MAX - speed) { speed = 0; break; }
                ++count; speed += rate;
            }
            if (error || count != unsigned_attribute(attribute(path / "sas_port" / name / "num_phys"))) speed = 0;
            links.push_back({"sas:" + name, speed});
        }
    }
    std::sort(links.begin(), links.end(), [](auto const& a, auto const& b) { return a.id < b.id; });
    return links;
}
inline std::string option(std::string_view options, std::string_view key)
{
    for (size_t end = 0; !options.empty(); options.remove_prefix(end + 1))
    {
        end = options.find(',');
        auto item = options.substr(0, end);
        if (item.starts_with(key)) return std::string(item.substr(key.size()));
        if (end == options.npos) break;
    }
    return {};
}
// /proc/net/tcp{,6} formats addresses as native-endian 32-bit words.
// Select established sockets to the kernel mount's peer and port. An optional
// interface ceiling needs agreement among every matching connection.
inline void mount_socket_sources(std::istream& input, std::string const& peer, unsigned port, int family,
    std::set<std::string>& sources)
{
    auto address = [&](std::string_view field) -> std::pair<std::string, unsigned>
    {
        auto const width = family == AF_INET ? size_t(8) : size_t(32);
        if (field.size() != width + 5 || field[width] != ':') return {};
        auto parse = [&](size_t begin, size_t length, uint32_t& value)
        {
            auto end = field.data() + begin + length;
            auto result = std::from_chars(field.data() + begin, end, value, 16);
            return result.ec == std::errc{} && result.ptr == end;
        };
        uint32_t service = 0; std::array<uint32_t, 4> words{};
        if (!parse(width + 1, 4, service)) return {};
        for (size_t i = 0; i < width / 8; ++i) if (!parse(i * 8, 8, words[i])) return {};
        char text[INET6_ADDRSTRLEN];
        in6_addr v6{}; std::memcpy(&v6, words.data(), sizeof(v6));
        if (family == AF_INET6 && IN6_IS_ADDR_V4MAPPED(&v6))
        { if (!::inet_ntop(AF_INET, &words[3], text, sizeof(text))) return {}; }
        else if (!::inet_ntop(family, words.data(), text, sizeof(text))) return {};
        return {text, service};
    };
    for (std::string line; std::getline(input, line);)
    {
        std::istringstream row(line); std::string slot, local, remote, state;
        if (!(row >> slot >> local >> remote >> state) || state != "01") continue;
        auto endpoint = address(remote);
        if (endpoint.first == peer && endpoint.second == port) sources.insert(address(local).first);
        if (sources.size() > 1) return;
    }
}
inline void network_mount(StorageDevice& device, std::string_view options, unsigned default_port)
{
    auto peer = option(options, "addr="); if (peer.empty()) return;
    const void* raw = nullptr; int family = 0; in_addr v4{}; in6_addr v6{};
    if (::inet_pton(AF_INET, peer.c_str(), &v4) == 1)
    {
        auto const host = ntohl(v4.s_addr);
        if (!host || (host >> 24) == 127 || IN_MULTICAST(host)) return;
        family = AF_INET; raw = &v4;
    }
    else if (::inet_pton(AF_INET6, peer.c_str(), &v6) == 1)
    {
        if (IN6_IS_ADDR_LOOPBACK(&v6) || IN6_IS_ADDR_UNSPECIFIED(&v6) || IN6_IS_ADDR_MULTICAST(&v6) || IN6_IS_ADDR_V4MAPPED(&v6)) return;
        family = AF_INET6; raw = &v6;
    }
    else return;
    char address[INET6_ADDRSTRLEN];
    if (!::inet_ntop(family, raw, address, sizeof(address))) return;
    peer = address;
    auto const port_option = option(options, "port=");
    auto const port = port_option.empty() ? default_port : unsigned_attribute(port_option);
    if (!port || port > UINT16_MAX) return;
    std::set<std::string> sources;
    std::ifstream tcp("/proc/net/tcp"), tcp6("/proc/net/tcp6");
    mount_socket_sources(tcp, peer, unsigned(port), AF_INET, sources);
    mount_socket_sources(tcp6, peer, unsigned(port), AF_INET6, sources);
    struct Interfaces { ifaddrs* list = nullptr; ~Interfaces() { if (list) ::freeifaddrs(list); } } interfaces;
    if (::getifaddrs(&interfaces.list)) return;
    std::set<std::string> links;
    for (auto it = interfaces.list; it; it = it->ifa_next) if (it->ifa_addr)
    {
        auto f = it->ifa_addr->sa_family;
        auto data = f == AF_INET ? static_cast<const void*>(&reinterpret_cast<sockaddr_in*>(it->ifa_addr)->sin_addr) :
            f == AF_INET6 ? static_cast<const void*>(&reinterpret_cast<sockaddr_in6*>(it->ifa_addr)->sin6_addr) : nullptr;
        if (!data || !::inet_ntop(f, data, address, sizeof(address))) continue;
        if (peer == address) return;
        if (sources.contains(address))
        {
            if (it->ifa_flags & IFF_LOOPBACK) return;
            links.insert(it->ifa_name);
        }
    }
    device.remote_endpoint = peer;
    auto const protocol = option(options, "proto=");
    if ((default_port == 2049 && protocol != "tcp" && protocol != "tcp6") || options.find("rdma") != options.npos) return;
    if (links.size() != 1 || sources.size() != 1 || sources.contains("") || options.find("multichannel") != options.npos ||
        options.find("trunkdiscovery") != options.npos || unsigned_attribute(option(options, "max_channels=")) > 1) return;
    auto const& interface = *links.begin();
    auto path = std::filesystem::path("/sys/class/net") / interface;
    std::error_code error;
    auto hardware = std::filesystem::canonical(path / "device", error);
    if (error || std::filesystem::exists(hardware / "physfn", error) || error) return;
    auto index = ::if_nametoindex(interface.c_str());
    if (!index) return;
    device.links = block_links(hardware);
    device.links.push_back({network_link(index), link_rate(attribute(path / "speed"), "", 1000000), attribute(path / "duplex") == "full"});
}
struct ZpoolLayout
{
    std::vector<std::filesystem::path> disks;
    StorageArray array;
    std::string pool_id;
    uint64_t available = UINT64_MAX;
};
inline ZpoolLayout zpool_layout(std::istream& input, std::string_view pool)
{
    // zpool status -LP resolves by-id names. Only a clean tree of ONLINE
    // disk vdevs with ordinary allocation classes can establish independence.
    std::vector<StorageArray> vdevs;
    std::string level; unsigned width = 0;
    auto finish = [&]
    {
        if (!width) return false;
        auto vdev = level.empty() ? StorageArray{"disk", 1, 1, 1} : array_layout(level, width);
        if (vdev.layout.empty() || (level.empty() && width != 1)) return false;
        vdevs.push_back(std::move(vdev)); width = 0; return true;
    };
    ZpoolLayout result; std::string line;
    bool header = false, root = false, busy = false;
    size_t root_indent = 0, group_indent = 0;
    while (std::getline(input, line))
    {
        auto const first = line.find_first_not_of(" \t\r");
        if (first == line.npos) { if (root) break; continue; }
        std::istringstream row(line.substr(first)); std::string name, state;
        row >> name >> state;
        if (!header)
        {
            busy |= name == "scan:" && line.find("in progress") != line.npos;
            header = name == "NAME" && state == "STATE"; continue;
        }
        if (state != "ONLINE") return {};
        if (!root)
        { if (name != pool) return {}; root = true; root_indent = first; continue; }
        if (first <= root_indent) return {};
        if (!group_indent) group_indent = first;
        if (first == group_indent)
        {
            if ((!level.empty() || width) && !finish()) return {};
            level.clear();
            auto const kind = name.substr(0, name.find('-'));
            if (kind == "mirror") level = "raid1";
            else if (kind == "raidz1" || kind == "raidz") level = "raid5";
            else if (kind == "raidz2") level = "raid6";
            else if (kind == "raidz3") level = kind;
            if (!level.empty()) continue;
        }
        else if (first < group_indent || level.empty()) return {};
        if (!name.starts_with("/dev/")) return {};
        ++width; result.disks.emplace_back(name);
    }
    if (!root || !finish()) return {};
    if (busy) return result;
    result.array = vdevs.front();
    for (auto const& vdev : vdevs) if (vdev != vdevs.front())
    { result.array = {}; return result; } // Mixed vdev widths/allocation policies need measurement.
    if (vdevs.size() > 1)
    {
        result.array.columns *= unsigned(vdevs.size());
        result.array.physical_columns *= unsigned(vdevs.size());
        result.array.read_queues *= unsigned(vdevs.size());
        result.array.layout = result.array.layout == "disk" ? "stripe" : "striped-" + result.array.layout;
    }
    result.array.layout = "zfs-" + result.array.layout;
    return result;
}
inline void zfs_available(std::istream& input, ZpoolLayout& pool)
{
    std::string key, value;
    uint64_t guid = 0, available = UINT64_MAX;
    while (input >> key)
    {
        if (!(input >> value)) return;
        uint64_t number = 0;
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
        if (error != std::errc{} || end != value.data() + value.size()) return;
        if (key == "guid" && !guid && number) guid = number;
        else if (key == "available" && available == UINT64_MAX) available = number;
        else return;
    }
    if (!guid || available == UINT64_MAX) return;
    pool.pool_id = "zfs:" + std::to_string(guid); pool.available = available;
}
inline std::string zfs_query(char const* command, std::vector<std::filesystem::path> const& arguments)
{
    for (std::filesystem::path const prefix : {"/usr/sbin", "/sbin"})
    {
        auto executable = prefix / command;
        if (::access(executable.c_str(), X_OK)) continue;
        auto value = profile_detail::run_query(executable, arguments, std::chrono::seconds(2), 65536);
        if (value.started && !value.timed_out && !value.limit_exceeded && !value.exit_code) return value.output;
        break;
    }
    return {};
}
struct ZfsDatasetSpace { uint64_t quota, used, available, refquota, reservation, usedbyrefreservation; };
using ZfsDatasetSpaces = std::map<std::string, std::optional<ZfsDatasetSpace>>;
inline ZpoolLayout inspect_zpool(std::string const& pool)
{
    ZpoolLayout result;
    if (pool.empty() || pool.size() > 255 || !std::isalpha(static_cast<unsigned char>(pool.front())) ||
        pool.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.:-") != pool.npos) return result;
    std::istringstream status(zfs_query("zpool", {"status", "-LP", pool}));
    result = zpool_layout(status, pool); result.pool_id = "zfs:" + pool;
    // The pool root dataset reports usable bytes after redundancy and ZFS
    // reserves. A child's available count can additionally be limited by quota.
    std::istringstream available(zfs_query("zfs", {"get", "-Hp", "-o", "property,value", "guid,available", pool}));
    zfs_available(available, result);
    return result;
}

#endif

// Storage Spaces' data columns and mirror copies describe one stripe. A pool
// can have additional disks, spares or tiers; its member count is not its width.
inline bool spaces_layout(std::istream& input, StorageDevice& device)
{
    std::string resiliency, pool; unsigned columns = 0, copies = 0, parity = 0, members = 0, thin = 0;
    uint64_t size = 0, allocated = 0, footprint = 0;
    if (!(input >> pool >> size >> allocated >> footprint >> thin >> resiliency >> columns >> copies >> parity >> members) ||
        pool.size() > 256 || !size || allocated > size || thin > 1 || !members) return false;
    StorageArray array;
    if (columns && columns <= members)
    {
        if (resiliency == "Simple" && copies == 1 && !parity) array = {"spaces-stripe", columns, columns, columns};
        if (resiliency == "Mirror" && copies > 1 && copies <= members / columns)
            array = {"spaces-mirror", columns, columns * copies, columns * copies};
        // Windows counts parity columns in NumberOfColumns.
        if (resiliency == "Parity" && (parity == 1 || parity == 2) && columns > parity)
            array = {"spaces-parity", columns - parity, columns, 1};
    }
    std::set<std::string> ids; bool rotating = true, flash = true;
    for (unsigned i = 0; i < members; ++i)
    {
        std::string id, media;
        if (!(input >> id >> media) || id.empty() || id.size() > 512 || !ids.insert("windows:spaces:" + id).second) return false;
        rotating &= media == "HDD"; flash &= media == "SSD" || media == "SCM";
    }
    std::string extra;
    if (input >> extra) return false;
    device.drives.assign(ids.begin(), ids.end());
    device.array = std::move(array); device.rotating = rotating; device.nonrotating = flash;
    device.pool_id = "spaces:" + pool; device.pool_free_bytes = size - allocated;
    device.pool_footprint_bytes = footprint; device.thin = thin != 0;
    return true;
}
#ifdef _WIN32
inline profile_detail::ProcessResult windows_storage_query(std::string const& script)
{
    std::array<wchar_t, MAX_PATH> directory{};
    auto length = ::GetSystemDirectoryW(directory.data(), DWORD(directory.size()));
    if (!length || length >= directory.size()) return {};
    auto executable = std::filesystem::path(directory.data()) / L"WindowsPowerShell/v1.0/powershell.exe";
    return profile_detail::run_query(executable, {"-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
        "$ErrorActionPreference='Stop'; " + script}, std::chrono::seconds(3), 65536);
}
inline bool inspect_spaces(DWORD number, StorageDevice& device)
{
    // Hex-encode provider identifiers for an unambiguous, bounded ASCII record.
    // A tiered/unhealthy array keeps its backing identities but gets no striping gain.
    auto query = windows_storage_query(
        "function id($s){if(!$s){throw 'Missing identifier'};"
        "[BitConverter]::ToString([Text.Encoding]::UTF8.GetBytes([string]$s)).Replace('-','')};"
        "$v=@(Get-VirtualDisk -Disk (Get-Disk -Number " + std::to_string(number) + "));"
        "if($v.Count -ne 1){exit 1};$v=$v[0];$p=@(Get-StoragePool -VirtualDisk $v);"
        "if($p.Count -ne 1){exit 1};$p=$p[0];$d=@(Get-PhysicalDisk -VirtualDisk $v);"
        "$r='unknown';try{$t=@(Get-CimAssociatedInstance -InputObject $v -ResultClassName MSFT_StorageTier);"
        "if(!$t.Count -and $p.HealthStatus -eq 'Healthy' -and $v.HealthStatus -eq 'Healthy' -and "
        "@($v.OperationalStatus).Count -eq 1 -and $v.OperationalStatus -eq 'OK'){$r=$v.ResiliencySettingName}}catch{};"
        "@((id $p.UniqueId),$p.Size,$p.AllocatedSize,$v.FootprintOnPool,[int]($v.ProvisioningType -eq 'Thin'),"
        "$r,[int]$v.NumberOfColumns,[int]$v.NumberOfDataCopies,[int]$v.PhysicalDiskRedundancy,$d.Count) -join ' ';"
        "foreach($disk in $d){@((id $disk.UniqueId),$disk.MediaType) -join ' '}");
    if (!query.started || query.timed_out || query.limit_exceeded || query.exit_code) return false;
    std::istringstream input(query.output); return spaces_layout(input, device);
}
inline void smb_mount(HANDLE handle, StorageDevice& device, std::map<std::string, std::vector<StorageLink>>* routes = nullptr)
{
    FILE_REMOTE_PROTOCOL_INFO protocol{};
    if (!::GetFileInformationByHandleEx(handle, FileRemoteProtocolInfo, &protocol, sizeof(protocol)) ||
        protocol.Protocol != WNNC_NET_LANMAN || (protocol.Flags & (REMOTE_PROTOCOL_INFO_FLAG_LOOPBACK | REMOTE_PROTOCOL_INFO_FLAG_OFFLINE))) return;
    auto name = pos2gpu::remote_storage_root(handle).native();
    auto end = name.find(L'\\', 2);
    if (!name.starts_with(L"\\\\") || end == name.npos || end <= 2) return;
    auto host = file_io::path_text(std::filesystem::path(name.substr(2, end - 2)));
    if (host.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-") != host.npos) return;
    device.remote_endpoint = host;
    std::vector<StorageLink>* cached = nullptr;
    if (routes)
    {
        auto [at, fresh] = routes->try_emplace(host); cached = &at->second;
        if (!fresh) { device.links = *cached; return; }
    }
    auto query = windows_storage_query(
        "$c=@(Get-SmbMultichannelConnection -ServerName '" + host + "' | Where-Object Selected);"
        "$i=@($c.ClientInterfaceIndex | Sort-Object -Unique); if($i.Count -ne 1 -or !$i[0]){exit 1};"
        "$a=Get-NetAdapter -InterfaceIndex $i[0];if(!$a.HardwareInterface -or !$a.ConnectorPresent){exit 1};"
        "@($a.ifIndex,$a.ReceiveLinkSpeed,$a.TransmitLinkSpeed,[int]$a.FullDuplex) -join ' '");
    unsigned index = 0, duplex = 0; uint64_t rx = 0, tx = 0; std::istringstream input(query.output);
    if (!query.exit_code && !query.timed_out && !query.limit_exceeded && input >> index >> rx >> tx >> duplex && index && rx && tx)
        device.links.push_back({network_link(index), std::min(rx, tx) / 8, duplex == 1});
    if (cached) *cached = device.links;
}

#endif
} // namespace storage_detail

// Native tool replies are reusable only for the duration of one enumeration.
// Space observations must be refreshed on the next planning/admission pass.
struct StorageProbeCache
{
#ifdef __linux__
    std::map<std::string, storage_detail::ZpoolLayout> zpools;
    storage_detail::ZfsDatasetSpaces datasets;
#elif defined(_WIN32)
    std::map<DWORD, StorageDevice> spaces;
    std::map<std::string, std::vector<StorageLink>> smb;
#endif
};
} // namespace group_grow
