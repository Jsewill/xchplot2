// SyclDeviceList.hpp — plain-types declaration for `xchplot2 devices`
// (and any other consumer that needs to enumerate GPU devices without
// pulling <sycl/sycl.hpp> into its TU).
//
// cli.cpp is compiled by g++ with -Werror, and including SyclBackend.hpp
// drags in AdaptiveCpp's libkernel/host/builtins.hpp which has a
// narrowing-conversion warning that gets escalated to an error. Keeping
// this header SYCL-free lets non-acpp TUs query the device list via the
// implementation in SyclDeviceList.cpp (compiled by acpp).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace pos2gpu {

struct GpuDeviceInfo {
    std::size_t   id;
    std::string   name;
    std::string   backend;          // "cuda" / "hip" / "level_zero" / "opencl" / "?"
    bool          is_cuda_backend;  // true iff backend == sycl::backend::cuda
    std::optional<bool> host_unified_memory; // unknown when the driver cannot identify its memory domain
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

constexpr bool gpu_requires_explicit_index(bool level_zero, uint32_t vendor, bool shared_memory)
{
    return level_zero && vendor == 0x8086 && shared_memory;
}

// Enumerate every visible SYCL GPU device. Order matches what
// `--devices N` uses for index lookup, so the printed `[N]` is a
// drop-in for that flag.
std::vector<GpuDeviceInfo> list_gpu_devices();

// The unrestricted selector is shared by direct plotting and compute offers.
int default_gpu_device();

// Uses the same visible SYCL device mapping as --devices, without creating a
// plotting queue. PCI functions also keep partitioned devices in one shared
// physical resource; they are not evidence of isolated GPU capacity.
std::string gpu_physical_identity(int device_id);
std::string gpu_pci_identity(std::array<unsigned, 4> const& address);
std::optional<bool> native_gpu_unified_memory(std::string_view backend, std::string const& pci);

} // namespace pos2gpu
