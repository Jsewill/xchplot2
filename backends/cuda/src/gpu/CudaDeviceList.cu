// CudaDeviceList.cu — implementation of list_cuda_devices().
// Compiled by nvcc so cuda_runtime.h is in scope; the host-facing
// header (CudaDeviceList.hpp) carries only plain types so cli.cpp
// (g++) doesn't need the CUDA include path.

#include "gpu/CudaDeviceList.hpp"
#include "gpu/CudaError.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/GpuPipeline.hpp"
#include "host/PlotRuntimeOptions.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace pos2gpu {

namespace {
#ifdef _WIN32
std::string activity_luid(cudaDeviceProp const& properties)
{
    std::array<uint32_t, 2> parts{};
    static_assert(sizeof(parts) == sizeof(properties.luid));
    std::memcpy(parts.data(), properties.luid, sizeof(parts));
    if (!parts[0] && !parts[1]) return {};
    std::ostringstream text;
    text << "luid_0x" << std::hex << std::setfill('0') << std::setw(8) << parts[1]
         << "_0x" << std::setw(8) << parts[0] << '_';
    if (std::has_single_bit(properties.luidDeviceNodeMask))
        text << "phys_" << std::dec << std::countr_zero(properties.luidDeviceNodeMask) << '_';
    return text.str();
}
#endif
} // namespace

std::string gpu_display_label(int device)
{
    auto label = "gpu" + std::to_string(device);
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) label += std::string(" ") + properties.name;
    return label;
}

std::string gpu_physical_identity(int device)
{
    std::array<char, 64> address{};
    if (device < 0 || cudaDeviceGetPCIBusId(address.data(), int(address.size()), device) != cudaSuccess) return {};
    auto const end = std::find(address.begin(), address.end(), '\0');
    return end == address.end() ? std::string{} : pci_identity({address.data(), size_t(end - address.begin())});
}

DeviceMemInfo query_device_memory()
{
    DeviceMemInfo info;
    check_cuda(cudaMemGetInfo(&info.free_bytes, &info.total_bytes), "query CUDA device memory");
    if (!info.total_bytes || info.free_bytes > info.total_bytes)
        throw InsufficientVramError("CUDA returned an invalid free-device-memory counter");
    if (auto cap = plot_runtime_options().max_vram) {
        info.free_bytes = std::min<uint64_t>(info.free_bytes, cap);
        info.total_bytes = std::min<uint64_t>(info.total_bytes, cap);
    }
    return info;
}

bool dedicated_device_memory(int device, size_t& free, size_t& total)
{
    // A standby can replace a lost GPU. Do not initialize another adapter
    // or sample a failed device while starting this worker's watchdog.
    int integrated = 0;
    return device >= 0 && cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) == cudaSuccess &&
           !integrated && streaming_device_memory_probe(device, free, total);
}

bool watchdog_device_memory(int device, size_t& free, size_t& total)
{
    // This thread belongs to one worker. Bind it before probing so the
    // general-purpose probe never restores GPU 0 after a failover.
    return device >= 0 && cudaSetDevice(device) == cudaSuccess &&
           streaming_device_memory_probe(device, free, total);
}

std::optional<size_t> worker_gpu_headroom(int device, size_t resident, bool)
{
    size_t free = 0, total = 0;
    if (device < 0 || !streaming_device_memory_probe(device, free, total)) return {};
    free += std::min(resident, total - free);
    if (auto cap = plot_runtime_options().max_vram) free = std::min<uint64_t>(free, cap);
    return free;
}

CudaDeviceQueryResult list_cuda_devices()
{
    CudaDeviceQueryResult out;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        out.error = cuda_error_text(err);
        return out;
    }

    out.devices.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        cudaError_t perr = cudaGetDeviceProperties(&prop, i);
        if (perr != cudaSuccess) {
            CudaDeviceInfo info{};
            info.id = i;
            info.name = std::string("(cudaGetDeviceProperties failed: ")
                      + cuda_error_text(perr) + ")";
            out.devices.push_back(std::move(info));
            continue;
        }
        CudaDeviceInfo info{};
        info.id         = i;
        info.name       = prop.name;
        info.vram_bytes = static_cast<std::uint64_t>(prop.totalGlobalMem);
        info.sm_count   = prop.multiProcessorCount;
        info.cc_major   = prop.major;
        info.cc_minor   = prop.minor;
        info.host_unified_memory = prop.integrated != 0;
#ifdef _WIN32
        info.activity_luid = activity_luid(prop);
#endif
        out.devices.push_back(std::move(info));
    }
    return out;
}

std::vector<GpuDeviceInfo> list_gpu_devices()
{
    std::vector<GpuDeviceInfo> devices;
    for (auto& device : list_cuda_devices().devices) {
        GpuDeviceInfo info{};
        info.id = size_t(device.id);
        info.name = std::move(device.name);
        info.backend = "cuda";
        info.is_cuda_backend = true;
        info.host_unified_memory = device.host_unified_memory;
        info.vram_bytes = device.vram_bytes;
        info.cu_count = unsigned(device.sm_count);
        info.activity_luid = std::move(device.activity_luid);
        info.physical_identity = gpu_physical_identity(device.id);
        size_t free = 0, total = 0;
        if (device.vram_bytes && streaming_device_memory_probe(device.id, free, total))
            info.free_memory_bytes = free;
        info.auto_dispatchable = info.free_memory_bytes.has_value();
        if (!info.free_memory_bytes) info.plotting_error = "Cannot query free device memory";
        devices.push_back(std::move(info));
    }
    return devices;
}

int default_gpu_device()
{
    for (auto const& device : list_gpu_devices()) if (device.auto_dispatchable) return int(device.id);
    return -1;
}

} // namespace pos2gpu
