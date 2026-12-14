// The plotting backends supply the visible devices and the same ordinals
// used by --devices. Host tools need no GPU runtime headers.
#pragma once

#include "gpu/GpuPci.hpp"
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace pos2gpu {

struct GpuDeviceInfo {
    std::size_t   id;
    std::string   name;
    std::string   backend;          // "cuda" / "hip" / "level_zero" / "opencl" / "metal" / "?"
    bool          is_cuda_backend;
    std::optional<bool> host_unified_memory; // unknown when the driver cannot identify its memory domain
    std::uint64_t vram_bytes;
    unsigned      cu_count;         // max_compute_units
    bool          auto_dispatchable; // chosen by --devices gpu/all with a working memory probe
    // Physical PCI function or Metal registry ID from the selected native
    // device. Empty means unknown; ordinals and names are not identities.
    std::string   physical_identity;
    std::string   activity_luid; // Windows PDH adapter and optional physical node prefix.
    // Snapshot for diagnostics. Admission checks the counter again before work.
    std::optional<std::uint64_t> free_memory_bytes;
    std::string   plotting_error; // Driver prerequisites missing for this device.
    bool          requires_explicit_index = false; // Unqualified for automatic production plotting.
};

std::vector<GpuDeviceInfo> list_gpu_devices();

// The unrestricted selector is shared by direct plotting and compute offers.
int default_gpu_device();

// Uses the same visible device mapping as --devices, without creating a
// plotting queue. PCI functions also keep partitioned devices in one shared
// physical resource; they are not evidence of isolated GPU capacity.
std::string gpu_physical_identity(int device_id);
std::string gpu_display_label(int device_id);

} // namespace pos2gpu
