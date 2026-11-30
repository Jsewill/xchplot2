// DeviceMemCuda.cu — real free/total VRAM query for the NVIDIA path.
//
// SYCL has no portable free-memory query and AdaptiveCpp exposes none, so
// query_device_memory() in GpuBufferPool.cpp reported the device *total* as
// "free". Every tier and pool sizing decision was therefore made against a
// number that ignored the CUDA context, the display server, and every other
// process on the card.
//
// cudaMemGetInfo is a context-level query that sees all of it, and SYCL +
// CUDA host code share the same primary CUDA context (see the note at the
// top of GpuBufferPool.cpp — the pool used to call this directly, and lost
// it when the file was migrated from .cu to .cpp and the CUDA runtime call
// became unavailable in a SYCL-only TU). What cudaMemGetInfo reports is
// what sycl::malloc_device will actually be able to hand out.
//
// A failed query or device restore leaves the caller's reading untouched.

#include <cuda_runtime.h>
#include "host/VramProbe.hpp"

#include <cstddef>

namespace pos2gpu {

bool cuda_host_allocations_are_locked(int device_ordinal)
{
    int host_tables = 1;
    auto const result = cudaDeviceGetAttribute(&host_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device_ordinal);
    if (result != cudaSuccess) cudaGetLastError();
    return result == cudaSuccess && !host_tables;
}

bool cuda_query_device_memory(int device_ordinal,
                              std::size_t& free_bytes,
                              std::size_t& total_bytes)
{
    RuntimeMemoryProbe<cudaError_t> const probe{cudaGetDevice, cudaSetDevice, cudaMemGetInfo};
    bool const ok = probe.read(device_ordinal, free_bytes, total_bytes);
    // Clear any sticky error so a failure here cannot resurface later as a
    // spurious fault inside an unrelated kernel launch.
    cudaGetLastError();

    return ok;
}

} // namespace pos2gpu
