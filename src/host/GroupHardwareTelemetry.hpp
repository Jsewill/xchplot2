#pragma once
#include "host/GroupDashboard.hpp"
#include "host/GroupHarvesterProfile.hpp"
#include "host/GroupStorage.hpp"
#include "gpu/GpuPci.hpp"
#include <cmath>
#include <ctime>
#include <fstream>
#include <map>
#include <set>
#ifdef __linux__
#include <dlfcn.h>
#endif
#ifdef _WIN32
#include <psapi.h>
#include <pdh.h>
#include <pdhmsg.h>
#endif

namespace group_grow
{
namespace hardware_telemetry_detail
{
#ifdef __linux__
// The clock rate and current core in /proc/cpuinfo change with load.
// Keep the model and revision, excluding serial numbers and transient fields.
inline std::string processor_scope(std::istream& info)
{
    std::ostringstream out;
    bool identified = false;
    std::string line;
    for (unsigned n = 0; n < 64 && std::getline(info, line) && !line.empty(); ++n)
    {
        auto const split = line.find(':');
        if (split == line.npos) continue;
        auto key = std::string_view(line).substr(0, split);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.remove_suffix(1);
        auto const value = profile_detail::trim(std::string_view(line).substr(split + 1));
        if (value.empty()) continue;
        if (key == "model name" || key == "CPU part") identified = true;
        else if (key != "vendor_id" && key != "cpu family" && key != "model" && key != "stepping" &&
            key != "microcode" && key != "CPU implementer" && key != "CPU revision") continue;
        out << ' ' << std::quoted(key) << ' ' << std::quoted(value);
    }
    return identified && !info.bad() ? out.str() : std::string{};
}

// No GPU context is needed to fingerprint a plan. A device can retain its
// PCI address through a replacement or a driver reload. Key timings on the
// adapter and driver, excluding variable clocks, free memory and power state.
inline void accelerator_scope(std::ostream& out, std::filesystem::path const& devices)
{
    using storage_detail::attribute;
    std::error_code error;
    std::map<std::string, std::string> adapters;
    for (std::filesystem::directory_iterator it(devices, error), end; !error && it != end; it.increment(error))
    {
        auto const path = it->path();
        auto const type = attribute(path / "class");
        if (!type.starts_with("0x03") && !type.starts_with("0x12")) continue;
        std::error_code missing;
        auto const driver = std::filesystem::read_symlink(path / "driver", missing).filename().string();
        auto version = attribute(path / "driver/module/version");
        if (auto build = attribute(path / "driver/module/srcversion"); !build.empty()) version += " build " + build;
        adapters.emplace(path.filename().string(), attribute(path / "modalias") + ' ' + driver + ' ' + version);
    }
    if (error) { out << " gpu inventory unavailable"; return; }
    for (auto const& [slot, device] : adapters)
        out << " gpu " << std::quoted(slot) << ' ' << std::quoted(device);
}

// A GPU can expose separate edge, hotspot and memory sensors. Only an
// explicit high-temperature alarm establishes a need to cool down.
inline std::string temperature_alarm(std::filesystem::path const& chip)
{
    std::error_code error;
    for (std::filesystem::directory_iterator it(chip, error), end; !error && it != end; it.increment(error))
    {
        auto const name = it->path().filename().string();
        if (!name.starts_with("temp") || name.size() <= 4 || name[4] < '1' || name[4] > '9') continue;
        auto const number_end = name.find_first_not_of("0123456789", 4);
        if (number_end == name.npos) continue;
        auto const field = std::string_view(name).substr(number_end);
        if (field != "_crit_alarm" && field != "_emergency_alarm") continue;
        if (storage_detail::attribute(it->path()) == "1") return name.substr(0, number_end);
    }
    return {};
}
#endif

// NVML's event bits are part of the driver ABI. The thermal and power
// flags can coexist. Neither idle clocks nor a generic slowdown tell us
// that the device is overheating.
inline bool thermal_limit(uint64_t reasons)
{
    constexpr uint64_t software_heat = 0x20, hardware_heat = 0x40;
    return reasons & (software_heat | hardware_heat);
}
inline std::string clock_limits(uint64_t reasons)
{
    constexpr uint64_t power_cap = 0x04, power_brake = 0x80;
    std::string result;
    if (thermal_limit(reasons)) result += "   Thermal throttling. Check cooling or reduce load.";
    if (reasons & power_brake) result += "   Hardware power brake active.";
    if (reasons & power_cap) result += "   Power limit active.";
    return result;
}
// Withdraw only the affected accelerator between leases. Require a short
// cooldown after an alarm and keep sampling so it can rejoin automatically.
struct ThermalHold
{
    using Clock = std::chrono::steady_clock;
    Clock::time_point next{}, until{};
    template<class Probe>
    bool active(Clock::time_point now, Probe alarm)
    {
        if (now >= next)
        {
            next = now + std::chrono::seconds(1);
            if (alarm()) until = now + std::chrono::seconds(5);
        }
        return now < until;
    }
};

// Integrate device-wide power only over contiguous samples. Normalize at
// publication boundaries so an unfinished group cannot inflate Wh/member.
struct Energy
{
    double watts = 0, seconds = 0, wh = 0, published_wh = 0;
    uint64_t start = 0, observed = 0;
    std::optional<uint64_t> start_bytes, published_bytes;
    std::optional<double> per_member() const
    {
        if (!observed || !published_wh) return {};
        return published_wh / double(observed);
    }
    std::optional<double> per_tib() const
    {
        if (!published_bytes || !*published_bytes || !published_wh) return {};
        return published_wh * double(1ull << 40) / (1000 * double(*published_bytes));
    }
    void sample(double power, double elapsed, DashboardJob::Progress const& p)
    {
        if (!std::isfinite(power) || power <= 0) { *this = {}; return; }
        account((watts + power) * elapsed / 7200, elapsed, p, !watts);
        watts = power;
    }
    void account(double watt_hours, double elapsed, DashboardJob::Progress const& p, bool first)
    {
        if (first || !(elapsed > 0 && elapsed <= 5) || p.fresh < start + observed)
        {
            *this = {};
            start = p.fresh;
            start_bytes = p.fresh_bytes;
            // Attaching mid-group should not credit the work done while
            // detached. Wait for the first publication to start a window.
            seconds = p.elapsed_seconds > 5 ? -1 : 0;
        }
        else if (seconds < 0)
        {
            if (p.fresh > start) { start = p.fresh; start_bytes = p.fresh_bytes; seconds = 0; }
        }
        else
        {
            wh += watt_hours;
            seconds += elapsed;
            if (p.fresh > start + observed)
            {
                observed = p.fresh - start;
                published_wh = wh;
                if (start_bytes && p.fresh_bytes && *p.fresh_bytes >= *start_bytes)
                    published_bytes = *p.fresh_bytes - *start_bytes;
                else published_bytes.reset();
            }
        }
    }
};

#ifdef __linux__
struct PackageEnergy
{
    std::filesystem::path counter;
    std::optional<uint64_t> previous;
    Energy energy;
    std::optional<double> sample(std::optional<uint64_t> microjoules, double elapsed, DashboardJob::Progress const& p)
    {
        // Powercap reports accumulated energy. Integrating successive mean
        // powers again would move energy across publication boundaries.
        auto const last = previous;
        previous = microjoules;
        if (!last || !microjoules || *microjoules < *last || !(elapsed > 0 && elapsed <= 5))
        {
            // A reset and a counter wrap can look the same. Start a new window.
            energy.account(0, elapsed, p, true);
            return {};
        }
        auto const joules = double(*microjoules - *last) / 1e6;
        energy.account(joules / 3600, elapsed, p, false);
        return joules / elapsed;
    }
};

inline std::map<std::string, PackageEnergy> package_counters(std::filesystem::path const& root)
{
    std::map<std::string, PackageEnergy> packages;
    std::error_code error;
    for (std::filesystem::directory_iterator it(root, error), end; !error && it != end; it.increment(error))
    {
        auto const name = storage_detail::attribute(it->path() / "name");
        if (!name.starts_with("package-") || name.size() == 8 || name.find_first_not_of("0123456789", 8) != std::string::npos) continue;
        // The kernel can expose the same package through MSR and MMIO.
        // Ignore subzones (cores, DRAM) and never require elevated access.
        auto const counter = it->path() / "energy_uj";
        uint64_t value;
        if (!(std::ifstream(counter) >> value)) continue;
        auto& package = packages[name.substr(8)];
        if (package.counter.empty() || counter < package.counter) package.counter = counter;
    }
    return packages;
}
#endif

class History
{
    using Frame = DashboardFrame;
    uint64_t now_ = 0;
    std::vector<Frame::ResourceSeries> series_;
  public:
    void begin(uint64_t at_ms)
    {
        now_ = at_ms;
        for (auto& item : series_)
        {
            auto& samples = item.samples;
            if (samples.back().at_ms == now_) continue;
            if (samples.size() == Frame::resource_samples) samples.erase(samples.begin());
            samples.push_back({now_, {}});
        }
        // A departed adapter leaves real gaps before its slot becomes available again.
        std::erase_if(series_, [](auto const& item) {
            return item.samples.size() == Frame::resource_samples &&
                std::none_of(item.samples.begin(), item.samples.end(), [](auto const& s) { return s.value.has_value(); });
        });
    }
    void record(Frame::ResourceKind kind, std::string const& target, std::optional<double> value,
                std::optional<double> scale = {})
    {
        auto at = std::find_if(series_.begin(), series_.end(), [&](auto const& s) { return s.kind == kind && s.target == target; });
        if (at == series_.end())
        {
            size_t const limit = kind == Frame::ResourceKind::process_cpu || kind == Frame::ResourceKind::host_ram ? 1 : Frame::resource_devices;
            if (size_t(std::count_if(series_.begin(), series_.end(), [&](auto const& s) { return s.kind == kind; })) >= limit) return;
            series_.push_back({kind, target, scale, {{now_, value}}});
        }
        else
        {
            at->scale = scale;
            at->samples.back().value = value;
        }
    }
    auto const& series() const { return series_; }
};
} // namespace hardware_telemetry_detail

// Host counters are sampled exclusively by the observer. Physical counters
// include other processes, and phase byte counters include cached I/O.
class HardwareTelemetry
{
    using Clock = std::chrono::steady_clock;
    struct Io
    {
        uint64_t read = 0, write = 0, ops = 0, milliseconds = 0;
    };
    Clock::time_point previous_{};
    std::optional<Clock::time_point> first_;
    hardware_telemetry_detail::History history_;
    std::map<std::string, hardware_telemetry_detail::Energy> energy_;
    double cpu_ = 0;
    bool cpu_known_ = false;
    std::map<std::string, Io> last_;
    std::set<std::string> leaves_;
    static std::optional<uint64_t> number(std::filesystem::path const& p)
    {
        uint64_t v;
        std::ifstream in(p);
        if (in >> v) return v;
        return {};
    }
#ifdef __linux__
    std::map<std::string, hardware_telemetry_detail::PackageEnergy> packages_;
    // A PCI mass-storage function is the parent of its local block paths.
    // Attribute the selected paths once, including alternate SAS paths.
    // Device-mapper and filesystem counters are already excluded by leaves_.
    std::map<std::string, std::string> controller_by_disk_;
    std::map<std::string, std::filesystem::path> controllers_;
    std::set<std::string> nvme_subsystems_;
    void identify_controller(std::string const& leaf)
    {
        std::error_code ec;
        auto path = std::filesystem::canonical(std::filesystem::path("/sys/dev/block") / leaf, ec);
        while (!ec && path.has_parent_path() && path != path.root_path())
        {
            std::ifstream type(path / "class");
            unsigned value = 0;
            if (type >> std::hex >> value && (value >> 16) == 1 &&
                std::filesystem::read_symlink(path / "subsystem", ec).filename() == "pci")
            {
                auto const id = path.filename().string();
                controller_by_disk_.emplace("disk/" + leaf, id);
                controllers_.emplace(id, path);
                return;
            }
            path = path.parent_path();
        }
    }
    struct Nvml
    {
        struct Util
        {
            unsigned gpu, memory;
        };
        struct Memory
        {
            unsigned long long total, free, used;
        };
        void* library = ::dlopen("libnvidia-ml.so.1", RTLD_LOCAL | RTLD_LAZY);
        using Device = void*;
        using QueryCount = int (*)(unsigned*);
        using GetDevice = int (*)(unsigned, Device*);
        using PciDevice = int (*)(char const*, Device*);
        using GetUtil = int (*)(Device, Util*);
        using GetMemory = int (*)(Device, Memory*);
        using GetSensor = int (*)(Device, unsigned, unsigned*);
        using GetPower = int (*)(Device, unsigned*);
        using GetEvents = int (*)(Device, unsigned long long*);
        using GetName = int (*)(Device, char*, unsigned);
        using Control = int (*)();
        template <class T> T symbol(char const* name)
        {
            return library ? reinterpret_cast<T>(::dlsym(library, name)) : nullptr;
        }
        QueryCount count = symbol<QueryCount>("nvmlDeviceGetCount_v2");
        GetDevice device = symbol<GetDevice>("nvmlDeviceGetHandleByIndex_v2");
        PciDevice pci_device = symbol<PciDevice>("nvmlDeviceGetHandleByPciBusId_v2");
        GetUtil utilization = symbol<GetUtil>("nvmlDeviceGetUtilizationRates");
        GetMemory memory = symbol<GetMemory>("nvmlDeviceGetMemoryInfo");
        GetSensor clock = symbol<GetSensor>("nvmlDeviceGetClockInfo");
        GetSensor temperature = symbol<GetSensor>("nvmlDeviceGetTemperature");
        GetPower power = symbol<GetPower>("nvmlDeviceGetPowerUsage");
        GetName name = symbol<GetName>("nvmlDeviceGetName");
        GetEvents events = symbol<GetEvents>("nvmlDeviceGetCurrentClocksEventReasons");
        Control shutdown = symbol<Control>("nvmlShutdown");
        bool ready = false;
        Nvml()
        {
            if (!events) events = symbol<GetEvents>("nvmlDeviceGetCurrentClocksThrottleReasons");
            auto init = symbol<Control>("nvmlInit_v2");
            ready = init && shutdown && count && device && !init();
        }
        ~Nvml()
        {
            if (ready) shutdown();
            if (library) ::dlclose(library);
        }
    };
    Nvml nvml_;
#elif defined(_WIN32)
    struct GpuCounters
    {
        HMODULE library = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        template<class T> T symbol(char const* name)
        { return library ? reinterpret_cast<T>(GetProcAddress(library, name)) : nullptr; }
        decltype(&PdhOpenQueryW) open = symbol<decltype(open)>("PdhOpenQueryW");
        decltype(&PdhAddEnglishCounterW) add = symbol<decltype(add)>("PdhAddEnglishCounterW");
        decltype(&PdhCollectQueryData) collect = symbol<decltype(collect)>("PdhCollectQueryData");
        decltype(&PdhGetFormattedCounterArrayW) values = symbol<decltype(values)>("PdhGetFormattedCounterArrayW");
        decltype(&PdhCloseQuery) close = symbol<decltype(close)>("PdhCloseQuery");
        PDH_HQUERY query{};
        PDH_HCOUNTER counter{};
        GpuCounters()
        {
            if (open && add && collect && values && close && open(nullptr, 0, &query) == ERROR_SUCCESS)
                add(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter);
        }
        ~GpuCounters() { if (query) close(query); if (library) FreeLibrary(library); }
    };
    std::optional<GpuCounters> gpu_counters_;
#endif
#ifdef __linux__
    static std::string pci_address(std::string const& adapter)
    {
        if (!adapter.starts_with("pci:")) return {};
        auto const id = pos2gpu::pci_identity(std::string_view(adapter).substr(4));
        return id.empty() ? id : id.substr(4);
    }
#endif
  public:
    bool thermal_alarm(std::string const& adapter) const
    {
#ifdef __linux__
        auto const address = pci_address(adapter);
        if (address.empty()) return false;
        Nvml::Device device{};
        unsigned long long reasons = 0;
        if (nvml_.ready && nvml_.pci_device && nvml_.events && !nvml_.pci_device(address.c_str(), &device) &&
            !nvml_.events(device, &reasons)) return hardware_telemetry_detail::thermal_limit(reasons);
        std::error_code error;
        auto const hwmon = std::filesystem::path("/sys/bus/pci/devices") / address / "hwmon";
        for (std::filesystem::directory_iterator it(hwmon, error), end; !error && it != end; it.increment(error))
            if (!hardware_telemetry_detail::temperature_alarm(it->path()).empty()) return true;
#endif
        return false;
    }
    // An unavailable sensor cannot establish an idle interval.
    std::optional<unsigned> gpu_busy_percent(std::string const& adapter)
    {
        if (adapter.empty()) return {};
#ifdef __linux__
        auto const address = pci_address(adapter);
        if (address.empty()) return {};
        Nvml::Device device{};
        Nvml::Util usage{};
        if (nvml_.ready && nvml_.pci_device && nvml_.utilization &&
            !nvml_.pci_device(address.c_str(), &device) && !nvml_.utilization(device, &usage) && usage.gpu <= 100)
            return usage.gpu;
        auto busy = number(std::filesystem::path("/sys/bus/pci/devices") / address / "gpu_busy_percent");
        if (busy && *busy <= 100) return unsigned(*busy);
#elif defined(_WIN32)
        std::wstring const prefix(adapter.begin(), adapter.end());
        if (!gpu_counters_) gpu_counters_.emplace();
        auto& pdh = *gpu_counters_;
        if (!pdh.counter || pdh.collect(pdh.query) != ERROR_SUCCESS) return {};
        DWORD size = 0, count = 0;
        if (pdh.values(pdh.counter, PDH_FMT_DOUBLE, &size, &count, nullptr) != PDH_MORE_DATA || size > (16U << 20)) return {};
        std::vector<PDH_FMT_COUNTERVALUE_ITEM_W> buffer((size + sizeof(PDH_FMT_COUNTERVALUE_ITEM_W) - 1) / sizeof(PDH_FMT_COUNTERVALUE_ITEM_W));
        if (pdh.values(pdh.counter, PDH_FMT_DOUBLE, &size, &count, buffer.data()) != ERROR_SUCCESS) return {};
        // Windows supplies one counter per process and engine. Work from two
        // processes on the same engine contributes to the same utilization.
        std::optional<unsigned> peak;
        std::map<std::wstring_view, double> engines;
        for (DWORD i = 0; i < count; ++i)
        {
            auto const& value = buffer[i].FmtValue;
            if (!buffer[i].szName) continue;
            std::wstring_view name(buffer[i].szName);
            auto luid = name.find(L"luid_");
            if (luid == name.npos || name.size() - luid < prefix.size() ||
                ::CompareStringOrdinal(name.data() + luid, int(prefix.size()), prefix.data(),
                                       int(prefix.size()), TRUE) != CSTR_EQUAL) continue;
            if ((value.CStatus != PDH_CSTATUS_VALID_DATA && value.CStatus != PDH_CSTATUS_NEW_DATA) ||
                !(value.doubleValue >= 0 && value.doubleValue <= 100)) return {};
            auto& engine = engines[name.substr(luid)];
            engine = std::min(100., engine + value.doubleValue);
            peak = std::max(peak.value_or(0), unsigned(std::ceil(engine)));
        }
        return peak;
#endif
        return {};
    }
#ifdef __linux__
    // Storage admission groups NVMe namespaces by subsystem NQN. The
    // kernel publishes statistics for visible whole namespaces.
    template<class Visit>
    static void nvme_namespaces(std::string const& leaf, Visit visit)
    {
        std::error_code ec;
        for (auto const& block : std::filesystem::directory_iterator("/sys/class/block", ec))
        {
            auto const name = block.path().filename().string();
            if (!name.starts_with("nvme")) continue;
            auto path = std::filesystem::canonical(block.path(), ec);
            if (ec || std::filesystem::exists(path / "partition", ec) || number(path / "hidden").value_or(0)) continue;
            std::ifstream subsystem(path.parent_path() / "subsysnqn"), dev(path / "dev");
            std::string nqn, id;
            if (subsystem >> nqn && "nvme:" + nqn == leaf && dev >> id) visit(name, id);
        }
    }
#endif
    void add(StorageDevice const& device)
    {
#ifdef __linux__
        auto admit = [&](std::string const& id) { if (leaves_.insert(id).second) identify_controller(id); };
        for (auto const& leaf : device.drives)
        {
            if (!leaf.starts_with("nvme:")) { admit(leaf); continue; }
            if (!nvme_subsystems_.insert(leaf).second) continue;
            nvme_namespaces(leaf, [&](auto const&, auto const& id) { admit(id); });
        }
#else
        leaves_.insert(device.drives.begin(), device.drives.end());
#endif
    }
    void sample(DashboardFrame& frame, uint64_t ram, unsigned cpus, DiskIoGovernor const* bandwidth = nullptr,
                DashboardJob const* job = nullptr)
    {
        using Kind = DashboardFrame::ResourceKind;
        auto const now = Clock::now();
        auto const dt = std::chrono::duration<double>(now - previous_).count();
        if (!first_) first_ = now;
        history_.begin(uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(now - *first_).count()));
        double cpu = 0;
        bool cpu_known = false;
        std::optional<uint64_t> rss;
#ifdef _WIN32
        FILETIME start{}, exit{}, kernel{}, user{};
        if (::GetProcessTimes(::GetCurrentProcess(), &start, &exit, &kernel, &user))
        {
            auto ns = [](FILETIME f) { return (uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
            cpu = double(ns(kernel) + ns(user)) / 1e7;
            cpu_known = true;
        }
        PROCESS_MEMORY_COUNTERS memory{};
        memory.cb = sizeof(memory);
        if (::K32GetProcessMemoryInfo(::GetCurrentProcess(), &memory, sizeof(memory))) rss = memory.WorkingSetSize;
#else
        timespec process_time{};
        if (!::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &process_time))
        {
            cpu = double(process_time.tv_sec) + double(process_time.tv_nsec) / 1e9;
            cpu_known = true;
        }
#ifdef __linux__
        std::ifstream statm("/proc/self/statm");
        uint64_t size, resident;
        long page = ::sysconf(_SC_PAGESIZE);
        if (page > 0 && statm >> size >> resident) rss = resident * uint64_t(page);
#endif
#endif
        using Section = DashboardFrame::Section;
        auto add = [&](Section section, std::string s, std::string detail) {
            frame.add(DashboardFrame::resources, std::move(s), std::move(detail), section);
        };
        auto const cpu_budget = "Thread budget " + std::to_string(cpus);
        std::optional<double> active_cores;
        if (cpu_known && cpu_known_ && dt > 0 && cpu >= cpu_)
        {
            active_cores = (cpu - cpu_) / dt;
            add(Section::processor, "Plotter CPU", dashboard_reading(Kind::process_cpu, *active_cores) + " active over " +
                dashboard_number(dt, 1) + " s. " + cpu_budget + ". Includes controller and receiver threads.");
        }
        else
            add(Section::processor, "Plotter CPU", (cpu_known ? "Collecting the first interval. " : "Usage unavailable. ") + cpu_budget);
        history_.record(Kind::process_cpu, "Plotter CPU", active_cores, cpus ? std::optional<double>(cpus) : std::nullopt);
        auto mib = [](uint64_t bytes) { return std::to_string(bytes / (1024 * 1024)) + " MiB"; };
        add(Section::processor, "Plotter RAM", (rss ? mib(*rss) + " resident" : "Resident memory unknown") + "   plotting cap " + mib(ram));
        auto const host_memory = profile_detail::memory_bound();
        if (host_memory.observed)
        {
            add(Section::processor, "Host RAM", mib(host_memory.available) + " available");
            history_.record(Kind::host_ram, "Host RAM", double(host_memory.available), double(host_memory.capacity));
        }
#ifdef __linux__
        std::map<std::string, Io> next;
        struct ControllerTraffic
        {
            double read = 0, write = 0;
            unsigned paths = 0;
        };
        std::map<std::string, ControllerTraffic> controller_traffic;
        size_t disks_seen = 0;
        auto rate = [&](std::string const& key, std::string name, Io io, bool disk, std::string extra,
                        double link_mbps = 0) {
            auto old = last_.find(key);
            next.emplace(key, io);
            auto const kind = disk ? Kind::disk_write : Kind::network_receive;
            std::optional<double> scale;
            if (!disk && link_mbps > 0) scale = link_mbps * 1e6 / 8;
            if (old == last_.end() || dt <= 0 || io.read < old->second.read || io.write < old->second.write)
            {
                history_.record(kind, name, {}, scale);
                return;
            }
            double r = double(io.read - old->second.read) / dt, w = double(io.write - old->second.write) / dt;
            history_.record(kind, name, disk ? w : r, scale);
            extra += "   " + dashboard_number(dt, 1) + " s interval";
            if (disk)
            {
                if (auto owner = controller_by_disk_.find(key); owner != controller_by_disk_.end())
                {
                    auto& traffic = controller_traffic[owner->second];
                    traffic.read += r;
                    traffic.write += w;
                    ++traffic.paths;
                }
                if (io.ops > old->second.ops && io.milliseconds >= old->second.milliseconds)
                    extra += "   mean " +
                             dashboard_number(
                                 double(io.milliseconds - old->second.milliseconds) / (io.ops - old->second.ops), 1) +
                             " ms";
                add(Section::storage, name, dashboard_number(r / 1048576, 1) + " MiB/s read   " +
                    dashboard_number(w / 1048576, 1) + " MiB/s write. " + extra);
            }
            else
            {
                if (link_mbps > 0)
                    extra += "   RX " + dashboard_number(r * 8 / (link_mbps * 10000), 0) + "% / TX " +
                             dashboard_number(w * 8 / (link_mbps * 10000), 0) + "% of negotiated line rate";
                add(Section::network, name, dashboard_number(r * 8 / 1e9) + " Gb/s RX   " +
                    dashboard_number(w * 8 / 1e9) + " Gb/s TX. " + extra);
            }
        };
        std::string line;
        std::ifstream disks("/proc/diskstats");
        while (std::getline(disks, line))
        {
            unsigned major, minor;
            std::string name;
            std::istringstream fields(line);
            if (!(fields >> major >> minor >> name)) continue;
            auto key = std::to_string(major) + ":" + std::to_string(minor);
            if (!leaves_.contains(key)) continue;
            ++disks_seen;
            uint64_t reads, writes, merged, rsec, wsec, rms, wms, inflight;
            if (fields >> reads >> merged >> rsec >> rms >> writes >> merged >> wsec >> wms >> inflight)
            {
                std::string detail = "Physical device  " + key + "   outstanding I/O " + std::to_string(inflight);
                if (bandwidth)
                {
                    auto const estimate = bandwidth->observed_bulk_bandwidth(key);
                    if (estimate)
                        detail += "   measured bulk service " +
                                  dashboard_number(double(estimate->first) * 1e9 / 1048576, 1) +
                                  " MiB/s, estimated available " +
                                  dashboard_number(double(estimate->second) * 1e9 / 1048576, 1) + " MiB/s";
                }
                rate("disk/" + key, name, {rsec * 512, wsec * 512, reads + writes, rms + wms}, true, std::move(detail));
            }
        }
        if (!disks_seen)
            add(Section::storage, "Physical disk I/O", "Unavailable. No requested local device could be matched to kernel disk counters.");
        else if (previous_ == Clock::time_point{})
            add(Section::storage, "Physical disk I/O", "Collecting the first interval");
        for (auto const& [id, traffic] : controller_traffic)
        {
            auto const& path = controllers_.at(id);
            std::error_code ec;
            auto const driver = std::filesystem::read_symlink(path / "driver", ec).filename().string();
            std::string detail = std::to_string(traffic.paths) + " observed block paths over " +
                                 dashboard_number(dt, 1) + " s. Includes other users of those disks.";
            std::string speed;
            auto const lanes = number(path / "current_link_width");
            std::ifstream negotiated(path / "current_link_speed");
            if (lanes && std::getline(negotiated, speed))
                detail += "   Negotiated " + speed + " x" + std::to_string(*lanes);
            add(Section::storage, "Controller " + id, dashboard_number(traffic.read / 1048576, 1) + " MiB/s read   " +
                dashboard_number(traffic.write / 1048576, 1) + " MiB/s write. " +
                (driver.empty() ? "" : driver + "   ") + detail);
        }
        std::ifstream net("/proc/net/dev");
        while (std::getline(net, line))
        {
            auto split = line.find(':');
            if (split == line.npos) continue;
            auto begin = line.find_first_not_of(' ');
            auto name = line.substr(begin, split - begin);
            if (name == "lo" || name.empty() || name.size() > 64 || name.find('/') != name.npos) continue;
            std::istringstream fields(line.substr(split + 1));
            uint64_t rx, tx, unused;
            if (!(fields >> rx >> unused >> unused >> unused >> unused >> unused >> unused >> unused >> tx)) continue;
            std::ifstream speed(std::filesystem::path("/sys/class/net") / name / "speed");
            long long mbps = 0;
            std::string detail = "All traffic on this host interface";
            if (speed >> mbps && mbps > 0) detail += "   negotiated " + std::to_string(mbps) + " Mb/s";
            rate("net/" + name, name, {rx, tx}, false, detail, double(mbps));
        }
        last_.swap(next);
        unsigned count = 0;
        bool measured_gpu = false;
        std::map<std::string, double> power;
        if (nvml_.ready && !nvml_.count(&count))
            for (unsigned i = 0; i < std::min(32u, count); ++i)
            {
                Nvml::Device d{};
                Nvml::Util u{};
                Nvml::Memory m{};
                if (nvml_.device(i, &d)) continue;
                std::string reading;
                auto name = "NVML " + std::to_string(i);
                char model[128]{};
                if (nvml_.name && !nvml_.name(d, model, sizeof(model) - 1) && *model) name += " " + std::string(model);
                if (nvml_.utilization && !nvml_.utilization(d, &u) && u.gpu <= 100)
                {
                    history_.record(Kind::gpu_activity, name, u.gpu, 100);
                    reading = std::to_string(u.gpu) + "% kernel-active   ";
                    measured_gpu = true;
                }
                if (nvml_.memory && !nvml_.memory(d, &m))
                    reading += mib(m.used) + " / " + mib(m.total) + " VRAM   ";
                reading += "Device-wide NVML sample, including farming and other processes";
                unsigned value = 0;
                if (nvml_.clock && !nvml_.clock(d, 1, &value))
                    reading += "   SM clock " + std::to_string(value) + " MHz";
                if (nvml_.temperature && !nvml_.temperature(d, 0, &value))
                    reading += "   " + std::to_string(value) + " C";
                if (nvml_.power && !nvml_.power(d, &value) && value) power[name] = double(value) / 1000;
                unsigned long long reasons = 0;
                if (nvml_.events && !nvml_.events(d, &reasons))
                    reading += hardware_telemetry_detail::clock_limits(reasons);
                add(Section::graphics, name, std::move(reading));
            }
        std::error_code ec;
        for (auto const& card : std::filesystem::directory_iterator("/sys/class/drm", ec))
        {
            auto name = card.path().filename().string();
            if (!name.starts_with("card") || name.size() <= 4 || name.find_first_not_of("0123456789", 4) != name.npos)
                continue;
            auto const device = card.path() / "device";
            auto busy = number(device / "gpu_busy_percent");
            std::string s;
            if (busy && *busy <= 100)
            {
                history_.record(Kind::gpu_activity, name, double(*busy), 100);
                s = std::to_string(*busy) + "% GPU busy";
                measured_gpu = true;
            }
            std::error_code error;
            std::optional<uint64_t> temperature;
            std::string alarm;
            for (std::filesystem::directory_iterator chip(device / "hwmon", error), end;
                 !error && chip != end; chip.increment(error))
            {
                std::string driver;
                auto const& path = chip->path();
                std::ifstream(path / "name") >> driver;
                if (driver != "amdgpu" && driver != "xe" && driver != "i915") continue;
                if (!power.contains(name))
                {
                    auto microwatts = number(path / "power1_average");
                    if (!microwatts) microwatts = number(path / "power1_input");
                    if (microwatts && *microwatts) power[name] = double(*microwatts) / 1e6;
                }
                if (!alarm.empty()) continue;
                alarm = hardware_telemetry_detail::temperature_alarm(path);
                // Never pair a warning from one sensor with another sensor's temperature.
                if (!alarm.empty()) temperature = number(path / (alarm + "_input"));
                else if (!temperature) temperature = number(path / "temp1_input");
            }
            if (temperature && *temperature < 200000) s += "   " + dashboard_number(double(*temperature) / 1000, 1) + " C";
            if (!alarm.empty()) s += "   High temperature alarm on " + alarm + ". Check cooling or reduce load.";
            if (s.empty()) continue;
            if (auto used = number(card.path() / "device" / "mem_info_vram_used"))
                s += "   VRAM " + mib(*used) + " used";
            add(Section::graphics, name, s + "   Device-wide DRM driver sample");
        }
        if (!measured_gpu) add(Section::graphics, "GPU activity", "Unavailable from local drivers");
        if (previous_ == Clock::time_point{}) packages_ = hardware_telemetry_detail::package_counters("/sys/class/powercap");
        auto const progress = job ? job->progress() : DashboardJob::Progress{};
        auto show_power = [&](std::string const& device, double watts, hardware_telemetry_detail::Energy const& meter) {
            std::string reading = dashboard_number(watts, 1) + " W";
            if (auto average = meter.per_member(); job && average)
            {
                reading += "   " + dashboard_number(*average, 3) + " Wh/new member";
                if (auto cost = meter.per_tib()) reading += "   " + dashboard_number(*cost, 3) + " kWh/TiB";
                if (auto eta = job->fill_prediction(); eta && !eta->conditional_pool && !eta->members.waiting && eta->members.expected)
                    reading += "   ~" + dashboard_number(*average * double(eta->members.expected) / 1000, 2) + " kWh left at this rate";
            }
            add(Section::power, device + " power", reading + "   Device-wide, including other applications");
        };
        std::erase_if(energy_, [&](auto const& entry) { return !power.contains(entry.first); });
        for (auto const& [gpu, watts] : power)
        {
            auto& meter = energy_[gpu];
            meter.sample(watts, dt, progress);
            show_power(gpu, watts, meter);
        }
        for (auto& [id, package] : packages_)
            if (auto watts = package.sample(number(package.counter), dt, progress))
                show_power("CPU package " + id, *watts, package.energy);
#else
        add(Section::general, "Disk, network and GPU rates", "Unavailable on this platform");
#endif
        add(Section::storage, "HBA utilization", "Unknown. Physical disk throughput and controller link capacity have different scopes.");
        cpu_ = cpu;
        cpu_known_ = cpu_known;
        previous_ = now;
        frame.resource_history = history_.series();
    }
};
} // namespace group_grow
