// SyclDeviceList.cpp — implementation of list_gpu_devices().
// Compiled by acpp via add_sycl_to_target so the SYCL headers are in
// scope here; the public-facing header (SyclDeviceList.hpp) carries
// only plain types for non-acpp consumers like cli.cpp.

#include "gpu/SyclDeviceList.hpp"
#include "gpu/SyclBackend.hpp"
#include "gpu/OpenClMemory.hpp"
#include "host/GpuBufferPool.hpp"
#if __has_include(<level_zero/ze_api.h>)
#include <hipSYCL/runtime/ze/ze_hardware_manager.hpp>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string_view>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace pos2gpu {

#ifdef XCHPLOT2_WINDOWS_HIP_BUDGET
bool windows_hip_luid(HMODULE runtime, int ordinal, std::array<uint8_t, 8>& raw, unsigned& mask);
#endif

namespace {
#if __has_include(<CL/cl.h>)
OpenClMemory opencl_device(sycl::device const& d)
{
    static std::mutex mutex;
    static std::map<int, OpenClMemory> cache;
    std::lock_guard lock(mutex);
    auto const id = d.AdaptiveCpp_device_id().get_id();
    if (auto it = cache.find(id); it != cache.end()) return it->second;
    return cache.emplace(id, native_opencl_device(d.get_info<sycl::info::device::name>(),
        d.get_info<sycl::info::device::vendor_id>(), d.get_info<sycl::info::device::max_compute_units>(),
        d.get_info<sycl::info::device::global_mem_size>())).first->second;
}
#endif

#if __has_include(<level_zero/ze_api.h>)
ze_device_handle_t native_ze_device(sycl::device const& device)
{
    auto const id = device.AdaptiveCpp_device_id();
    auto* manager = device.AdaptiveCpp_runtime()->backends().get(device.get_backend())->get_hardware_manager();
    auto* context = static_cast<hipsycl::rt::ze_hardware_context*>(manager->get_device(id.get_id()));
    return context ? context->get_ze_device() : nullptr;
}
#endif

#ifdef _WIN32
std::string activity_luid(sycl::device const& device)
{
    std::array<uint8_t, 8> raw{};
    unsigned mask{};
    auto const backend = device.get_backend();
    int const id = device.AdaptiveCpp_device_id().get_id();
    if (backend == sycl::backend::cuda) {
        auto loader = ::GetModuleHandleW(L"nvcuda.dll");
        using Query = int (WINAPI *)(char*, unsigned*, int);
        auto query = loader ? reinterpret_cast<Query>(::GetProcAddress(loader, "cuDeviceGetLuid")) : nullptr;
        if (!query || query(reinterpret_cast<char*>(raw.data()), &mask, id)) return {};
    }
#ifdef XCHPLOT2_WINDOWS_HIP_BUDGET
    else if (backend == sycl::backend::hip) {
        bool found = false;
        for (auto name : {L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll"}) {
            auto runtime = ::GetModuleHandleW(name);
            if (runtime && windows_hip_luid(runtime, id, raw, mask)) { found = true; break; }
        }
        if (!found) return {};
    }
#endif
#if __has_include(<CL/cl.h>)
    else if (backend == sycl::backend::ocl) {
        auto const cl = opencl_device(device);
        if (!cl.has_luid) return {};
        raw = cl.luid;
        mask = cl.node_mask;
    }
#endif
#if __has_include(<level_zero/ze_api.h>) && defined(ZE_DEVICE_LUID_EXT_NAME)
    else if (backend == sycl::backend::level_zero) {
        auto loader = ::GetModuleHandleW(L"ze_loader.dll");
        auto query = loader ? reinterpret_cast<decltype(&zeDeviceGetProperties)>(
            ::GetProcAddress(loader, "zeDeviceGetProperties")) : nullptr;
        ze_device_luid_ext_properties_t luid{};
        luid.stype = ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES;
        ze_device_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        props.pNext = &luid;
        auto native = native_ze_device(device);
        if (!query || !native || query(native, &props) != ZE_RESULT_SUCCESS) return {};
        static_assert(sizeof(luid.luid.id) == sizeof(raw));
        std::memcpy(raw.data(), luid.luid.id, raw.size());
        mask = luid.nodeMask;
    }
#endif
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(raw));
    std::memcpy(&luid, raw.data(), raw.size());
    if (!luid.HighPart && !luid.LowPart) return {};
    std::ostringstream text;
    text << "luid_0x" << std::hex << std::setfill('0') << std::setw(8) << uint32_t(luid.HighPart)
         << "_0x" << std::setw(8) << luid.LowPart << '_';
    // PDH names the physical node on linked adapters. An unspecified or
    // multi-node mask keeps the conservative, whole-adapter activity scope.
    if (std::has_single_bit(mask)) text << "phys_" << std::dec << std::countr_zero(mask) << '_';
    return text.str();
}
#endif

std::string physical_identity(sycl::device const& device)
{
    auto const backend = device.get_backend();
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
    if (backend == sycl::backend::metal) {
        auto const id = sycl_backend::metal_registry_id(device);
        return id ? "metal:" + std::to_string(id) : std::string{};
    }
#endif
#if __has_include(<CL/cl.h>)
    if (backend == sycl::backend::ocl) {
        auto const cl = opencl_device(device);
        return cl.has_pci ? gpu_pci_identity(cl.pci) : std::string{};
    }
#endif
#if __has_include(<level_zero/ze_api.h>)
    if (backend == sycl::backend::level_zero) {
        auto const native = native_ze_device(device);
#ifdef _WIN32
        // The SYCL device keeps this loader alive for the duration of the query.
        auto const loader = ::GetModuleHandleW(L"ze_loader.dll");
        auto const query = loader ? reinterpret_cast<decltype(&zeDevicePciGetPropertiesExt)>(
            ::GetProcAddress(loader, "zeDevicePciGetPropertiesExt")) : nullptr;
#else
        static auto const loader = ::dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        static auto const query = loader ? reinterpret_cast<decltype(&zeDevicePciGetPropertiesExt)>(
            ::dlsym(loader, "zeDevicePciGetPropertiesExt")) : nullptr;
#endif
        ze_pci_ext_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        if (!query || !native || query(native, &props) != ZE_RESULT_SUCCESS) return {};
        return gpu_pci_identity({props.address.domain, props.address.bus, props.address.device, props.address.function});
    }
#endif
    if (backend != sycl::backend::cuda && backend != sycl::backend::hip) return {};
    // AdaptiveCpp's native CUDA/HIP interop uses this device's runtime ID.
    // Counting devices of the same vendor would lose visibility-mask mapping.
    int const native = device.AdaptiveCpp_device_id().get_id();
    if (native < 0) return {};
    char const* symbol = backend == sycl::backend::cuda ? "cudaDeviceGetPCIBusId" : "hipDeviceGetPCIBusId";
#ifdef _WIN32
    using Query = int (__stdcall *)(char*, int, int);
    std::array<wchar_t const*, 3> const names = backend == sycl::backend::cuda
        ? std::array{L"cudart64_13.dll", L"cudart64_12.dll", L"cudart64_110.dll"}
        : std::array{L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll"};
    for (auto name : names) {
        auto const module = ::GetModuleHandleW(name);
        if (!module) continue;
        auto const query = reinterpret_cast<Query>(::GetProcAddress(module, symbol));
#else
    using Query = int (*)(char*, int, int);
    std::array<char const*, 4> const names = backend == sycl::backend::cuda
        ? std::array{"libcudart.so", "libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0"}
        : std::array{"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5"};
    for (auto name : names) {
        // The enumerated backend already owns its runtime. Query that loaded
        // library, without loading another installation for an identity guess.
        void* const module = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD);
        if (!module) continue;
        struct Close { void* value; ~Close() { ::dlclose(value); } } close{module};
        auto const query = reinterpret_cast<Query>(::dlsym(module, symbol));
#endif
        if (!query) continue;
        std::array<char, 64> address{};
        if (query(address.data(), int(address.size()), native)) return {};
        auto const end = std::find(address.begin(), address.end(), '\0');
        if (end == address.end()) return {};
        return pci_identity(std::string_view(address.data(), size_t(end - address.begin())));
    }
    return {};
}
} // namespace

#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
uint64_t sycl_backend::metal_registry_id(sycl::device const& device)
{
    // The SSCP Metal backend exposes MTLDevice.registryID as its architecture.
    auto* backend = device.AdaptiveCpp_runtime()->backends().get(sycl::backend::metal);
    if (!backend) return 0;
    auto* ctx = backend->get_hardware_manager()->get_device(device.AdaptiveCpp_device_id().get_id());
    return ctx ? ctx->get_property(hipsycl::rt::device_uint_property::architecture) : 0;
}
#endif

char const* sycl_backend::plotting_error(sycl::device const& device)
{
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
    if (device.get_backend() == sycl::backend::metal) {
        if (!device.get_info<sycl::info::device::host_unified_memory>())
            return "Metal plotting requires an Apple unified-memory GPU";
        if (!device.has(sycl::aspect::atomic64) || !device.has(sycl::aspect::usm_shared_allocations) ||
            !device.has(sycl::aspect::usm_host_allocations))
            return "Metal plotting requires 64-bit atomics and shared and host USM";
        if (device.get_info<sycl::info::device::max_work_group_size>() < 256 ||
            device.get_info<sycl::info::device::local_mem_size>() < 10304)
            return "Metal plotting requires 256 threads and 10304 bytes of local memory per radix work-group";
        return nullptr;
    }
#endif
    if (device.get_backend() != sycl::backend::ocl) return nullptr;
#if __has_include(<CL/cl.h>)
    return opencl_device(device).plotting_error;
#else
    return "OpenCL device queries are unavailable in this build";
#endif
}

bool sycl_backend::opencl_memory_probe([[maybe_unused]] sycl::device const& device,
    [[maybe_unused]] size_t& free, [[maybe_unused]] size_t& total, [[maybe_unused]] bool physical, [[maybe_unused]] size_t resident)
{
#if __has_include(<CL/cl.h>)
    auto const cl = opencl_device(device);
    if (!cl.device) return false;
#ifdef XCHPLOT2_DXCORE_MEMORY
    if (cl.domain_known && cl.has_luid && windows_opencl_memory(cl.luid, cl.node_mask, cl.total, cl.unified, physical, resident, free, total))
        return true;
#endif
    if (!cl.memory(free, total, physical) && !(cl.domain_known && cl.has_pci &&
        intel_pci_memory(gpu_pci_identity(cl.pci), cl.total, cl.unified, physical, free, total))) return false;
    free += std::min(resident, total - free);
    return true;
#else
    return false;
#endif
}

std::string gpu_display_label(int device_id)
{
    auto label = "gpu" + std::to_string(device_id);
    try {
        auto const devices = sycl_backend::usable_gpu_devices();
        if (device_id >= 0 && size_t(device_id) < devices.size())
            label += " " + devices[size_t(device_id)].get_info<sycl::info::device::name>();
    } catch (sycl::exception const&) {} // A display query cannot revoke an admitted GPU.
    return label;
}

std::string gpu_physical_identity(int device_id)
{
    auto const devices = sycl_backend::usable_gpu_devices();
    if (device_id < 0 || size_t(device_id) >= devices.size()) return {};
    return physical_identity(devices[size_t(device_id)]);
}

static bool requires_explicit_index(sycl::device const& device)
{
    return gpu_requires_explicit_index(device.get_backend() == sycl::backend::level_zero,
        device.get_info<sycl::info::device::vendor_id>(), device.get_info<sycl::info::device::host_unified_memory>());
}

// Inventory and automatic selection must agree even when another process
// is allocating GPU memory. Take one reading per visible adapter.
static std::vector<int> dispatchable_indices(std::vector<sycl::device> const& devices,
                                             std::vector<GpuDeviceInfo>* inventory = nullptr)
{
    std::vector<int> eligible, preferred;
    std::map<std::string, size_t> physical;
    for (size_t i = 0; i < devices.size(); ++i) {
        auto const& device = devices[i];
        bool const explicit_only = requires_explicit_index(device);
        if (!inventory && explicit_only) continue;
        auto const reason = sycl_backend::plotting_error(device);
        if (!inventory && reason) continue;
        size_t free = 0, total = 0;
        bool const measured = device_memory_probe(int(i), free, total);
        if (!inventory && !measured) continue;
        auto const identity = physical_identity(device);
        if (inventory) {
            auto& info = (*inventory)[i];
            info.requires_explicit_index = explicit_only;
            if (reason) info.plotting_error = reason;
            if (measured) info.free_memory_bytes = free;
            info.physical_identity = identity;
            if (explicit_only || reason || !measured) continue;
        }
        if (!identity.empty()) {
            auto [it, inserted] = physical.emplace(identity, eligible.size());
            if (!inserted) {
                auto& selected = eligible[it->second];
                if (devices[size_t(selected)].get_backend() == sycl::backend::ocl &&
                    devices[i].get_backend() != sycl::backend::ocl) selected = int(i);
                continue;
            }
        }
        eligible.push_back(int(i));
    }
    for (int id : eligible)
        if (sycl_backend::is_auto_dispatchable(devices[size_t(id)])) preferred.push_back(id);
    return preferred.empty() ? eligible : preferred;
}

std::vector<int> sycl_backend::auto_dispatchable_indices()
{
    return dispatchable_indices(usable_gpu_devices());
}

int default_gpu_device()
{
    return sycl_backend::default_dispatch_index();
}

std::vector<GpuDeviceInfo> list_gpu_devices()
{
    auto const devs = sycl_backend::usable_gpu_devices();
    std::vector<GpuDeviceInfo> out(devs.size());
    for (auto id : dispatchable_indices(devs, &out)) out[size_t(id)].auto_dispatchable = true;
    for (std::size_t i = 0; i < devs.size(); ++i) {
        auto const& d = devs[i];
        auto& info = out[i];
        info.id              = i;
        info.name            = d.get_info<sycl::info::device::name>();
        info.vram_bytes      = d.get_info<sycl::info::device::global_mem_size>();
        info.cu_count        = static_cast<unsigned>(
                                   d.get_info<sycl::info::device::max_compute_units>());
#ifdef _WIN32
        info.activity_luid = activity_luid(d);
#endif
        info.backend = sycl_backend::backend_name(d.get_backend());
        info.is_cuda_backend = d.get_backend() == sycl::backend::cuda;
        if (d.get_backend() == sycl::backend::cuda || d.get_backend() == sycl::backend::hip) {
            info.host_unified_memory = native_gpu_unified_memory(info.backend, info.physical_identity);
        } else if (d.get_backend() == sycl::backend::level_zero
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
                   || d.get_backend() == sycl::backend::metal
#endif
        ) {
            info.host_unified_memory = d.get_info<sycl::info::device::host_unified_memory>();
        } else if (d.get_backend() == sycl::backend::ocl) {
#if __has_include(<CL/cl.h>)
            auto const cl = opencl_device(d);
            if (cl.domain_known) info.host_unified_memory = cl.unified;
#endif
        }
    }
    return out;
}

} // namespace pos2gpu
