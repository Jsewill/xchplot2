// AdaptiveCpp 25.10 does not expose native OpenCL device handles. Match the
// selected SYCL device against every GPU in its loaded ICD. Visibility masks
// change ordinals, and indistinguishable adapters must remain unmeasured.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#if __has_include(<CL/cl.h>)
#include <CL/cl.h>
#include <CL/cl_ext.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace pos2gpu {
struct OpenClMemory {
    decltype(&clGetDeviceInfo) info{};
    cl_device_id device{};
    cl_ulong total{};
    bool domain_known = false, unified = false;
    bool amd_free = false;
    char const* plotting_error = "OpenCL device could not be matched uniquely to its driver";
    std::array<unsigned, 4> pci{};
    bool has_pci = false;
    std::array<uint8_t, 8> luid{};
    unsigned node_mask = 0;
    bool has_luid = false;

    template<class T> bool read(cl_device_info key, T& value) const
    {
        size_t bytes = 0;
        return info(device, key, sizeof(value), &value, &bytes) == CL_SUCCESS && bytes == sizeof(value);
    }

    std::string string_info(cl_device_info key) const
    {
        size_t bytes = 0;
        if (info(device, key, 0, nullptr, &bytes) || !bytes) return {};
        std::string value(bytes, '\0');
        if (info(device, key, bytes, value.data(), nullptr) || value.back() != '\0') return {};
        value.pop_back();
        return value;
    }

    bool memory(size_t& free_bytes, size_t& total_bytes, bool physical) const
    {
        if (!device || !amd_free || (physical && (!domain_known || unified))) return false;
#ifdef CL_DEVICE_GLOBAL_FREE_MEMORY_AMD
        // The first size_t is total free KiB. Some drivers also return the
        // largest contiguous free block as a second size_t.
        std::array<size_t, 2> kib{};
        size_t bytes = 0;
        if (info(device, CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, sizeof(kib), kib.data(), &bytes) ||
            (bytes != sizeof(size_t) && bytes != sizeof(kib)) || kib[0] > total / 1024) return false;
        free_bytes = kib[0] * 1024;
        total_bytes = size_t(total);
        return true;
#else
        (void)free_bytes;
        (void)total_bytes;
        return false;
#endif
    }
};

inline OpenClMemory match_opencl_device(std::string const& name, cl_uint vendor, cl_uint units,
    cl_ulong total, decltype(&clGetPlatformIDs) platforms, decltype(&clGetDeviceIDs) devices,
    decltype(&clGetDeviceInfo) info)
{
    OpenClMemory match;
    if (!platforms || !devices || !info || name.empty() || !total || !units) return {};
    cl_uint count = 0;
    if (platforms(0, nullptr, &count) || !count) return {};
    std::vector<cl_platform_id> platform(count);
    if (platforms(count, platform.data(), nullptr)) return {};
    for (auto p : platform) {
        auto const rc = devices(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &count);
        if (rc == CL_DEVICE_NOT_FOUND) continue;
        if (rc || !count) return {};
        std::vector<cl_device_id> gpu(count);
        if (devices(p, CL_DEVICE_TYPE_GPU, count, gpu.data(), nullptr)) return {};
        for (auto d : gpu) {
            OpenClMemory candidate;
            candidate.info = info;
            candidate.device = d;
            cl_uint id = 0, cu = 0;
            auto const model = candidate.string_info(CL_DEVICE_NAME);
            if (model.empty() || !candidate.read(CL_DEVICE_VENDOR_ID, id) ||
                !candidate.read(CL_DEVICE_MAX_COMPUTE_UNITS, cu) ||
                !candidate.read(CL_DEVICE_GLOBAL_MEM_SIZE, candidate.total)) return {};
            if (model != name || id != vendor || cu != units || candidate.total != total) continue;
            if (match.device) return {};
            match = candidate;
        }
    }
    if (!match.device) return {};
    auto const extensions = " " + match.string_info(CL_DEVICE_EXTENSIONS) + " ";
    // The pinned SYCL runtime reports aspect::atomic64 for every backend.
    // The matching kernels actually require SPIR-V Int64Atomics. Check the
    // same IL/USM prerequisites as its OpenCL backend even if a user forces
    // that backend to enumerate normally hidden devices.
#if defined(CL_DEVICE_IL_VERSION) && defined(CL_DEVICE_SVM_CAPABILITIES)
    cl_device_svm_capabilities svm{};
    if (match.string_info(CL_DEVICE_IL_VERSION).find("SPIR-V_") == std::string::npos)
        match.plotting_error = "OpenCL plotting requires SPIR-V";
    else if (extensions.find(" cl_intel_unified_shared_memory ") == std::string::npos &&
             (!match.read(CL_DEVICE_SVM_CAPABILITIES, svm) || !(svm & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM)))
        match.plotting_error = "OpenCL plotting requires Intel USM or fine-grained system SVM";
    else if (extensions.find(" cl_khr_int64_base_atomics ") == std::string::npos)
        match.plotting_error = "OpenCL plotting requires 64-bit atomics";
    else
        match.plotting_error = nullptr;
#else
    match.plotting_error = "OpenCL IL and SVM queries are unavailable in this build";
#endif
    match.amd_free = extensions.find(" cl_amd_device_attribute_query ") != std::string::npos;
    cl_bool unified{};
    // Unknown memory domain cannot support a dedicated-memory delta.
    match.domain_known = match.read(CL_DEVICE_HOST_UNIFIED_MEMORY, unified) &&
                         (unified == CL_TRUE || unified == CL_FALSE);
    match.unified = match.domain_known && unified == CL_TRUE;
#ifdef CL_DEVICE_PCI_BUS_INFO_KHR
    if (extensions.find(" cl_khr_pci_bus_info ") != std::string::npos)
        match.has_pci = match.read(CL_DEVICE_PCI_BUS_INFO_KHR, match.pci);
#endif
#if defined(_WIN32) && defined(CL_DEVICE_LUID_VALID_KHR)
    if (extensions.find(" cl_khr_device_uuid ") != std::string::npos) {
        cl_bool valid = CL_FALSE;
        match.has_luid = match.read(CL_DEVICE_LUID_VALID_KHR, valid) && valid &&
            match.read(CL_DEVICE_LUID_KHR, match.luid) && match.read(CL_DEVICE_NODE_MASK_KHR, match.node_mask);
    }
#endif
    return match;
}

inline OpenClMemory native_opencl_device(std::string const& name, unsigned vendor, unsigned units,
                                         std::uint64_t total)
{
#ifdef _WIN32
    // Root device IDs and their entry points are cached for the process.
    // Keep the already loaded ICD when AdaptiveCpp releases its last device.
    static HMODULE const loader = [] {
        HMODULE module{};
        ::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, L"OpenCL.dll", &module);
        return module;
    }();
    auto symbol = [](char const* n) { return loader ? ::GetProcAddress(loader, n) : nullptr; };
#else
    static auto const loader = ::dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    auto symbol = [](char const* n) { return loader ? ::dlsym(loader, n) : nullptr; };
#endif
    return match_opencl_device(name, vendor, units, total,
        reinterpret_cast<decltype(&clGetPlatformIDs)>(symbol("clGetPlatformIDs")),
        reinterpret_cast<decltype(&clGetDeviceIDs)>(symbol("clGetDeviceIDs")),
        reinterpret_cast<decltype(&clGetDeviceInfo)>(symbol("clGetDeviceInfo")));
}
} // namespace pos2gpu
#endif
