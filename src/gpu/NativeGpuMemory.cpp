// Resolve native memory topology using the runtime that owns the selected adapter.
#include "gpu/SyclDeviceList.hpp"

#ifdef XCHPLOT2_MEMORY_CUDA
#include <cuda.h>
#endif
#ifdef XCHPLOT2_MEMORY_HIP
#include <hip/hip_runtime_api.h>
#endif
#if defined(XCHPLOT2_MEMORY_HIP) || defined(XCHPLOT2_MEMORY_CUDA)
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace pos2gpu {
namespace {
#if defined(XCHPLOT2_MEMORY_HIP) || defined(XCHPLOT2_MEMORY_CUDA)
template<class Modules, class Query> std::optional<bool> loaded_unified_memory(Modules const& modules, Query query)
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
    return {};
}

template<class Lookup, class Attribute, class Integrated> std::optional<bool> pci_unified_memory(
    std::string const& identity, Lookup by_pci, Attribute attribute, Integrated property)
{
    int ordinal = -1, integrated = -1;
    if (!by_pci || !attribute || by_pci(&ordinal, identity.c_str() + 4) ||
        ordinal < 0 || attribute(&integrated, property, ordinal)) return {};
    if (integrated == 0) return false;
    if (integrated == 1) return true;
    return {};
}
#endif
} // namespace

std::optional<bool> native_gpu_unified_memory([[maybe_unused]] std::string_view backend, std::string const& pci)
{
    // AdaptiveCpp reports host_unified_memory=false for every HIP and CUDA
    // adapter. Resolve the SYCL device's physical PCI function through its
    // loaded native runtime. Visibility masks can change its SYCL ordinal.
    if (!pci.starts_with("pci:")) return {};
#ifdef XCHPLOT2_MEMORY_HIP
    if (backend == "hip") {
#ifdef _WIN32
        constexpr char const* modules[] = {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"};
#else
        constexpr char const* modules[] = {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5"};
#endif
        return loaded_unified_memory(modules, [&](auto symbol) {
            return pci_unified_memory(pci,
                reinterpret_cast<decltype(&hipDeviceGetByPCIBusId)>(symbol("hipDeviceGetByPCIBusId")),
                reinterpret_cast<decltype(&hipDeviceGetAttribute)>(symbol("hipDeviceGetAttribute")), hipDeviceAttributeIntegrated);
        });
    }
#endif
#ifdef XCHPLOT2_MEMORY_CUDA
    if (backend == "cuda") {
#ifdef _WIN32
        constexpr char const* modules[] = {"nvcuda.dll"};
#else
        constexpr char const* modules[] = {"libcuda.so.1"};
#endif
        return loaded_unified_memory(modules, [&](auto symbol) {
            return pci_unified_memory(pci,
                reinterpret_cast<decltype(&cuDeviceGetByPCIBusId)>(symbol("cuDeviceGetByPCIBusId")),
                reinterpret_cast<decltype(&cuDeviceGetAttribute)>(symbol("cuDeviceGetAttribute")), CU_DEVICE_ATTRIBUTE_INTEGRATED);
        });
    }
#endif
    return {};
}
} // namespace pos2gpu
