#include "host/VramProbe.hpp"
#include <array>
#include <cstring>
#include <windows.h>
#include <wrl/client.h>
#include <initguid.h>
#include <dxcore_interface.h>
#ifdef XCHPLOT2_WINDOWS_HIP_BUDGET
#include <hip/hip_runtime_api.h>
#endif

namespace pos2gpu {
namespace {
struct AdapterMemory {
    uint64_t capacity, used;
    DXCoreAdapterMemoryBudget budget;
};

std::optional<AdapterMemory> adapter_memory(LUID luid, unsigned mask, bool shared)
{
    if (!luid.LowPart && !luid.HighPart) return {};
    struct Library {
        HMODULE handle = ::LoadLibraryExW(L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        ~Library() { if (handle) ::FreeLibrary(handle); }
    } library;
    if (!library.handle) return {};
    using CreateFactory = HRESULT (WINAPI *)(REFIID, void**);
    auto const create = reinterpret_cast<CreateFactory>(::GetProcAddress(library.handle, "DXCoreCreateAdapterFactory"));
    Microsoft::WRL::ComPtr<IDXCoreAdapterFactory> factory;
    Microsoft::WRL::ComPtr<IDXCoreAdapter> adapter;
    if (!create || FAILED(create(IID_IDXCoreAdapterFactory, reinterpret_cast<void**>(factory.GetAddressOf()))) ||
        FAILED(factory->GetAdapterByLuid(luid, IID_IDXCoreAdapter, reinterpret_cast<void**>(adapter.GetAddressOf())))) return {};

    // Some HIP 6 drivers return a LUID with no node mask. A single physical
    // node on the matching logical adapter identifies node 0 unambiguously.
    uint32_t node_count = 0;
    if (FAILED(adapter->GetProperty(DXCoreAdapterProperty::PhysicalAdapterCount, &node_count))) return {};
    auto const node = windows_hip_worker_node(mask, node_count);
    if (!node) return {};

    uint64_t capacity = 0;
    DXCoreAdapterMemoryBudget budget{};
    DXCoreMemoryUsage usage{};
    DXCoreAdapterMemoryBudgetNodeSegmentGroup const local{*node, DXCoreSegmentGroup::Local};
    DXCoreMemoryQueryInput const physical{*node, shared ? DXCoreMemoryType::Shared : DXCoreMemoryType::Dedicated};
    if (shared) {
        bool integrated = false;
        if (FAILED(adapter->GetProperty(DXCoreAdapterProperty::IsIntegrated, &integrated)) || !integrated) return {};
    }
    if (FAILED(adapter->GetProperty(shared ? DXCoreAdapterProperty::SharedSystemMemory :
            DXCoreAdapterProperty::DedicatedAdapterMemory, &capacity)) ||
        FAILED(adapter->QueryState(DXCoreAdapterState::AdapterMemoryBudget, &local, &budget)) ||
        FAILED(adapter->QueryState(DXCoreAdapterState::AdapterMemoryUsageBytes, &physical, &usage))) return {};
    return AdapterMemory{capacity, (std::max)(usage.committed, usage.resident), budget};
}
}

bool windows_opencl_memory(std::array<uint8_t, 8> const& raw, unsigned mask, size_t cap,
                           bool unified, bool physical, size_t resident, size_t& free, size_t& total)
{
    if (physical && unified) return false;
    LUID luid{};
    static_assert(sizeof(luid) == sizeof(raw));
    std::memcpy(&luid, raw.data(), raw.size());
    auto const mem = adapter_memory(luid, mask, unified);
    if (!mem || !mem->capacity || !cap) return false;
    total = physical ? mem->capacity : (std::min)(uint64_t(cap), mem->capacity);
    auto headroom = mem->capacity - (std::min)(mem->used, mem->capacity);
    if (!physical) {
        // Only charges demonstrably held by this process can be reclaimed.
        resident = (std::min)({uint64_t(resident), mem->budget.currentUsage, mem->used});
        headroom = windows_hip_worker_headroom(cap, mem->budget.budget, mem->budget.currentUsage,
                                               mem->capacity, mem->used, resident);
        if (unified) {
            MEMORYSTATUSEX host{};
            host.dwLength = sizeof(host);
            if (!::GlobalMemoryStatusEx(&host)) return false;
            uint64_t host_free = (std::min)(host.ullAvailPhys, host.ullTotalPhys);
            host_free += (std::min)(uint64_t(resident), uint64_t(host.ullTotalPhys) - host_free);
            headroom = (std::min)(headroom, host_free);
        }
    }
    free = (std::min)(headroom, uint64_t(total));
    return true;
}

#ifdef XCHPLOT2_WINDOWS_HIP_BUDGET
bool windows_hip_luid(HMODULE runtime, int ordinal, std::array<uint8_t, 8>& raw, unsigned& mask)
{
#if HIP_VERSION_MAJOR >= 6
    using Properties = hipError_t (*)(hipDeviceProp_tR0600*, int);
    auto const properties = reinterpret_cast<Properties>(::GetProcAddress(runtime, "hipGetDevicePropertiesR0600"));
    hipDeviceProp_tR0600 device{};
    if (!properties || properties(&device, ordinal) != hipSuccess) return false;
    static_assert(sizeof(device.luid) == sizeof(raw));
    std::memcpy(raw.data(), device.luid, raw.size());
    mask = device.luidDeviceNodeMask;
    return true;
#else
    return false;
#endif
}

std::optional<size_t> windows_hip_worker_budget(HMODULE runtime, int ordinal, size_t hip_free, size_t hip_total, size_t resident)
{
    std::array<uint8_t, 8> raw{};
    unsigned mask{};
    if (!windows_hip_luid(runtime, ordinal, raw, mask)) return {};
    LUID luid{};
    std::memcpy(&luid, raw.data(), sizeof(luid));
    auto const reading = adapter_memory(luid, mask, false);
    if (!reading) return {};
    return windows_hip_worker_headroom(hip_free, reading->budget.budget, reading->budget.currentUsage,
        (std::min<uint64_t>)(reading->capacity, hip_total), reading->used, resident);
}
#endif
} // namespace pos2gpu
