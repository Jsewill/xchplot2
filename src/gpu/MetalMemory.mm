#include "gpu/MetalMemory.hpp"
#import <Metal/Metal.h>

namespace pos2gpu {
std::optional<MetalMemory> unified_metal_memory(uint64_t registry_id)
{
    if (!registry_id) return {};
    @autoreleasepool {
        for (id<MTLDevice> device in MTLCopyAllDevices()) {
            if (device.registryID == registry_id && device.hasUnifiedMemory)
                return MetalMemory{device.recommendedMaxWorkingSetSize, device.currentAllocatedSize};
        }
    }
    return {};
}
}
