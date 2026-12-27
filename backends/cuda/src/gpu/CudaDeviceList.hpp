#pragma once

#include "gpu/GpuDeviceList.hpp"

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
bool dedicated_device_memory(int device, std::size_t& free, std::size_t& total);
bool watchdog_device_memory(int device, std::size_t& free, std::size_t& total);

} // namespace pos2gpu
