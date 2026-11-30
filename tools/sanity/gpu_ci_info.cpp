// Machine-readable CI inventory and k=28 budgets from the production backend.
#include "host/GpuBufferPool.hpp"
#ifdef XCHPLOT2_GPU_CI_SYCL
#include "gpu/SyclDeviceList.hpp"
#include "host/GroupHarvesterProfile.hpp"
#ifdef XCHPLOT2_GPU_CI_CUDA
#include <cuda.h>
#endif
#ifdef XCHPLOT2_GPU_CI_HIP
#include <hip/hip_runtime_api.h>
#endif
#if defined(XCHPLOT2_GPU_CI_HIP) || defined(XCHPLOT2_GPU_CI_CUDA)
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif
#else
#include "gpu/CudaDeviceList.hpp"
#include "host/VramBudget.hpp"
#include <cuda_runtime_api.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#ifdef XCHPLOT2_GPU_CI_SYCL
namespace {
#if defined(XCHPLOT2_GPU_CI_HIP) || defined(XCHPLOT2_GPU_CI_CUDA)
template<class Modules, class Query> char const* loaded_memory_kind(Modules const& modules, Query query)
{
    for (auto name : modules) {
#ifdef _WIN32
        if (auto module = ::GetModuleHandleA(name))
            return query([&](char const* symbol) { return ::GetProcAddress(module, symbol); });
#else
        if (auto module = ::dlopen(name, RTLD_LAZY | RTLD_LOCAL | RTLD_NOLOAD)) {
            auto const kind = query([&](char const* symbol) { return ::dlsym(module, symbol); });
            ::dlclose(module);
            return kind;
        }
#endif
    }
    return "unknown";
}

template<class Lookup, class Attribute, class Integrated> char const* pci_memory_kind(
    std::string const& identity, Lookup by_pci, Attribute attribute, Integrated property)
{
    int ordinal = -1, integrated = -1;
    if (!by_pci || !attribute || by_pci(&ordinal, identity.c_str() + 4) ||
        ordinal < 0 || attribute(&integrated, property, ordinal)) return "unknown";
    if (integrated == 0) return "dedicated";
    return integrated == 1 ? "shared" : "unknown";
}
#endif

char const* memory_kind(pos2gpu::GpuDeviceInfo const& device)
{
    if (device.backend != "hip" && device.backend != "cuda") return device.host_unified_memory ? "shared" : "dedicated";
    // AdaptiveCpp reports host_unified_memory=false for every HIP and CUDA
    // adapter. Resolve the SYCL device's physical PCI function through its
    // loaded native runtime. Visibility masks can change its SYCL ordinal.
    if (!device.physical_identity.starts_with("pci:")) return "unknown";
#ifdef XCHPLOT2_GPU_CI_HIP
    if (device.backend == "hip") {
#ifdef _WIN32
        constexpr char const* modules[] = {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"};
#else
        constexpr char const* modules[] = {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5"};
#endif
        return loaded_memory_kind(modules, [&](auto symbol) {
            return pci_memory_kind(device.physical_identity,
                reinterpret_cast<decltype(&hipDeviceGetByPCIBusId)>(symbol("hipDeviceGetByPCIBusId")),
                reinterpret_cast<decltype(&hipDeviceGetAttribute)>(symbol("hipDeviceGetAttribute")), hipDeviceAttributeIntegrated);
        });
    }
#endif
#ifdef XCHPLOT2_GPU_CI_CUDA
    if (device.backend == "cuda") {
#ifdef _WIN32
        constexpr char const* modules[] = {"nvcuda.dll"};
#else
        constexpr char const* modules[] = {"libcuda.so.1"};
#endif
        return loaded_memory_kind(modules, [&](auto symbol) {
            return pci_memory_kind(device.physical_identity,
                reinterpret_cast<decltype(&cuDeviceGetByPCIBusId)>(symbol("cuDeviceGetByPCIBusId")),
                reinterpret_cast<decltype(&cuDeviceGetAttribute)>(symbol("cuDeviceGetAttribute")), CU_DEVICE_ATTRIBUTE_INTEGRATED);
        });
    }
#endif
    return "unknown";
}
}
#endif

int main(int argc, char** argv)
{
    try {
        bool const group_pool = argc == 3 && std::string(argv[2]) == "--group-pool-k18";
        if (argc != 2 && !group_pool)
            throw std::runtime_error("usage: gpu_ci_info cuda|hip|level_zero|opencl [--group-pool-k18]");
#ifdef XCHPLOT2_GPU_CI_SYCL
        auto const devices = pos2gpu::list_gpu_devices();
#else
        auto const query = pos2gpu::list_cuda_devices();
        if (!query.error.empty()) throw std::runtime_error(query.error);
        auto const& devices = query.devices;
#endif
        if (devices.size() != 1)
            throw std::runtime_error("GPU CI requires exactly one visible GPU; isolate the runner device");
#ifdef XCHPLOT2_GPU_CI_SYCL
        std::string const backend = devices.front().backend;
#else
        std::string const backend = "cuda";
        int device = 0;
        auto status = cudaGetDevice(&device);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, device);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        char const* kind = properties.integrated ? "shared" : "dedicated";
#endif
        if (backend != argv[1])
            throw std::runtime_error("Expected " + std::string(argv[1]) + ", found " + backend);
#ifdef XCHPLOT2_GPU_CI_SYCL
        if (devices.front().requires_explicit_index)
            throw std::runtime_error("GPU qualification requires automatic dispatch. Integrated Intel Level Zero is "
                                     "available for explicit device diagnostics only. Select another supported GPU backend.");
        if (backend == "hip") {
            // A standalone worker must read free VRAM before it owns a plotting queue.
            size_t available = 0, total = 0;
            if (!pos2gpu::device_memory_probe(devices.front().id, available, total) ||
                !available || available > total)
                throw std::runtime_error("HIP worker cannot read live GPU memory before queue creation");
        }
        size_t const free_bytes = pos2gpu::query_device_memory().free_bytes;
        char const* kind = memory_kind(devices.front());
#else
        size_t free_bytes = 0, total_bytes = 0;
        status = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        if (!free_bytes || !devices.front().vram_bytes)
            throw std::runtime_error("GPU memory inventory is empty");
        if (group_pool) {
#ifdef XCHPLOT2_GPU_CI_SYCL
            auto const pool = pos2gpu::GpuBufferPool::sizing(18);
            std::printf("pool_bytes=%llu free_bytes=%zu host_available_bytes=%llu\n",
                        static_cast<unsigned long long>(pool.device_bytes()), free_bytes,
                        static_cast<unsigned long long>(group_grow::profile_detail::available_memory()));
            return 0;
#else
            throw std::runtime_error("grouped GPU construction requires the SYCL backend");
#endif
        }
        std::fprintf(stderr, "GPU: %s (%s)\n", devices.front().name.c_str(), backend.c_str());
        std::printf("backend=%s\nmemory_kind=%s\ntotal_bytes=%llu\nfree_bytes=%zu\nmargin_bytes=%zu\n",
                    backend.c_str(), kind,
                    static_cast<unsigned long long>(devices.front().vram_bytes),
                    free_bytes, pos2gpu::vram_safety_margin());
#ifdef XCHPLOT2_GPU_CI_SYCL
        std::printf("tiny=%zu\nminimal=%zu\ncompact=%zu\nplain=%zu\n",
                    pos2gpu::streaming_tiny_peak_bytes(28),
                    pos2gpu::streaming_minimal_peak_bytes(28),
                    pos2gpu::streaming_peak_bytes(28),
                    pos2gpu::streaming_plain_peak_bytes(28));
        std::printf("pinned=%zu\n", pos2gpu::streaming_pinned_peak_bytes(28));
        std::printf("spill_tiers=tiny,pinned,minimal,compact\n");
#else
        using pos2gpu::StreamingTier;
        std::printf("tiny=%zu\nminimal=%zu\ncompact=%zu\nplain=%zu\n",
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Tiny)),
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Minimal)),
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Compact)),
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Plain)));
        // HostRamPolicy: Compact uses SpillBuffer; Minimal uses file mappings.
        // Tiny can reduce drain slots, but cannot spill its GPU-visible host data.
        std::printf("spill_tiers=minimal,compact\n");
#endif
        return 0;
    } catch (std::exception const& e) {
        std::fprintf(stderr, "GPU CI inventory failed: %s\n", e.what());
        return 1;
    }
}
