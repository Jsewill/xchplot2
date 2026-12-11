// Native Metal counters for one SYCL device, matched by its I/O Registry ID.
#pragma once
#include <cstdint>
#include <optional>

namespace pos2gpu {
struct MetalMemory {
    uint64_t recommended, allocated;
};
std::optional<MetalMemory> unified_metal_memory(uint64_t registry_id);
}
