#pragma once

#include "host/GpuPipeline.hpp"

namespace pos2gpu {

GpuPipelineResult run_cuda_sharded(GpuPipelineConfig const& config,
                                   std::vector<int> const& device_ids, bool host_bounce);

} // namespace pos2gpu
