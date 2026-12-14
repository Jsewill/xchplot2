#pragma once

#include "gpu/GpuDeviceList.hpp"
#include <string_view>

namespace pos2gpu {

constexpr bool gpu_requires_explicit_index(bool level_zero, uint32_t vendor, bool shared_memory)
{
    return level_zero && vendor == 0x8086 && shared_memory;
}

std::optional<bool> native_gpu_unified_memory(std::string_view backend, std::string const& pci);

} // namespace pos2gpu
