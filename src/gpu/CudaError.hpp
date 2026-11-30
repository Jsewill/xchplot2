// Preserve native status across the host producer and worker recovery boundary.
#pragma once
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>

namespace pos2gpu {
class CudaError : public std::runtime_error {
public:
    CudaError(cudaError_t code, std::string const& operation)
        : std::runtime_error(operation + ": " + cudaGetErrorName(code) + " (" + cudaGetErrorString(code) + ")"), code(code) {}
    cudaError_t code;
};

inline void check_cuda(cudaError_t status, char const* operation)
{
    if (status != cudaSuccess) throw CudaError(status, operation);
}
} // namespace pos2gpu
