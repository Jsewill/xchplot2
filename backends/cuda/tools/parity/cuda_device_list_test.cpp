// Exercise native discovery against the CUDA host ABI without loading a driver.
#include "gpu/CudaDeviceList.cu"

namespace {
cudaError_t count_status = cudaErrorInsufficientDriver;
int devices = 0;
char const* status_name = nullptr;
char const* status_text = nullptr;

void require(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}
} // namespace

extern "C" {
cudaError_t CUDARTAPI cudaGetDeviceCount(int* count) { *count = devices; return count_status; }
cudaError_t CUDARTAPI cudaGetDeviceProperties(cudaDeviceProp*, int) { return cudaErrorInvalidDevice; }
cudaError_t CUDARTAPI cudaDeviceGetPCIBusId(char*, int, int) { return cudaErrorInvalidDevice; }
cudaError_t CUDARTAPI cudaMemGetInfo(size_t*, size_t*) { return cudaErrorInvalidDevice; }
char const* CUDARTAPI cudaGetErrorName(cudaError_t) { return status_name; }
char const* CUDARTAPI cudaGetErrorString(cudaError_t) { return status_text; }
}

namespace pos2gpu {
bool streaming_device_memory_probe(int, size_t&, size_t&) { return false; }
}

int main()
{
    auto missing = pos2gpu::list_cuda_devices();
    require(missing.devices.empty() && missing.error == "CUDA error 35 (no compatible NVIDIA driver is available)",
            "driverless enumeration lost the numeric CUDA status");
    require(pos2gpu::default_gpu_device() == -1, "driverless discovery selected a GPU");

    status_name = status_text = "";
    require(pos2gpu::list_cuda_devices().error == missing.error, "empty CUDA strings lost the fallback");
    status_name = nullptr;
    status_text = "test CUDA description";
    require(pos2gpu::list_cuda_devices().error == "CUDA error 35 (test CUDA description)",
            "missing CUDA name hid the status or driver description");
    status_name = "test CUDA name";
    require(pos2gpu::list_cuda_devices().error == "test CUDA name (test CUDA description)",
            "CUDA name and description were not retained");

    count_status = cudaSuccess;
    auto empty = pos2gpu::list_cuda_devices();
    require(empty.error.empty() && empty.devices.empty(), "zero installed GPUs became an enumeration error");
    devices = 1;
    status_text = nullptr;
    auto partial = pos2gpu::list_cuda_devices();
    require(partial.error.empty() && partial.devices.size() == 1 &&
            partial.devices.front().name == "(cudaGetDeviceProperties failed: test CUDA name (CUDA did not provide an error description))",
            "missing description hid the per-device property failure");
    require(pos2gpu::default_gpu_device() == -1, "a GPU with unreadable properties was selected");

    status_name = nullptr;
    try {
        pos2gpu::check_cuda(cudaErrorInvalidDevice, "select GPU");
    } catch (pos2gpu::CudaError const& error) {
        require(error.code == cudaErrorInvalidDevice && std::string(error.what()).find(
            "select GPU: CUDA error " + std::to_string(static_cast<int>(cudaErrorInvalidDevice))) == 0,
            "missing CUDA strings changed the typed failure");
        return 0;
    }
    throw std::runtime_error("failed CUDA call returned success");
}
