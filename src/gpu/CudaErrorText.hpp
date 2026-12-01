#pragma once
#include <cuda_runtime_api.h>
#include <string>

namespace pos2gpu {
// The driverless CUDA runtime can return a status without either text lookup.
inline char const* cuda_error_description(cudaError_t code) noexcept
{
    if (auto text = cudaGetErrorString(code); text && *text) return text;
    if (code == cudaErrorInsufficientDriver) return "no compatible NVIDIA driver is available";
    return "CUDA did not provide an error description";
}

inline std::string cuda_error_text(cudaError_t code)
{
    auto const* name = cudaGetErrorName(code);
    auto label = name && *name ? std::string(name) : "CUDA error " + std::to_string(static_cast<int>(code));
    return label + " (" + cuda_error_description(code) + ")";
}
} // namespace pos2gpu
