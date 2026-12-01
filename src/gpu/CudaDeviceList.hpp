// CudaDeviceList.hpp — plain-types declaration for `xchplot2 devices`
// (and any other consumer that needs to enumerate CUDA devices without
// pulling cuda_runtime.h into its TU).
//
// cli.cpp is compiled by g++ and doesn't have CUDA's headers on its
// include path. The implementation in CudaDeviceList.cu is compiled by
// nvcc, which does, so the host code only sees this plain-types view.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pos2gpu {

struct CudaDeviceInfo {
    int           id;
    std::string   name;
    std::uint64_t vram_bytes;
    int           sm_count;       // multiProcessorCount
    int           cc_major;       // major compute capability
    int           cc_minor;       // minor compute capability
    bool          host_unified_memory = false;
    std::string   activity_luid;
};

struct CudaDeviceQueryResult {
    std::vector<CudaDeviceInfo> devices;
    // Non-empty when the query failed (no driver, no GPU, libcuda
    // mismatch, etc.) — caller surfaces it as a single user-facing
    // error line. Empty `devices` with empty `error` means a healthy
    // driver reporting zero installed GPUs.
    std::string error;
};

CudaDeviceQueryResult list_cuda_devices();

struct GpuDeviceInfo {
    std::size_t   id;
    std::string   name;
    std::string   backend;          // Backend recorded in the shared worker protocol.
    bool          is_cuda_backend;  // Uses the native CUDA backend.
    bool          host_unified_memory; // device shares the host memory system
    std::uint64_t vram_bytes;
    unsigned      cu_count;         // max_compute_units
    bool          auto_dispatchable; // chosen by --devices gpu/all with a working memory probe
    // Physical PCI function from the selected backend's native device, when
    // supported. Empty means unknown; ordinals and names are not identities.
    std::string   physical_identity;
    std::string   activity_luid; // Windows PDH adapter and optional physical node prefix.
    bool          memory_probe_available = true; // Plot admission requires a matching driver counter.
    std::string   plotting_error; // Driver prerequisites missing for this device.
    bool          requires_explicit_index = false; // Unqualified for automatic production plotting.
};

std::vector<GpuDeviceInfo> list_gpu_devices();
int default_gpu_device();
std::string gpu_physical_identity(int device_id);
std::string gpu_pci_identity(std::array<unsigned, 4> const& address);

} // namespace pos2gpu
