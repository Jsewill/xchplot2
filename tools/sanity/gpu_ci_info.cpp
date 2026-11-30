// Machine-readable qualification data from the native CUDA plotting backend.
#include "gpu/CudaDeviceList.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/HostMemory.hpp"
#include "host/VramBudget.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

int main(int argc, char** argv)
{
    try {
        bool const group_pool = argc == 3 && std::string(argv[2]) == "--group-pool-k18";
        if ((argc != 2 && !group_pool) || std::string(argv[1]) != "cuda")
            throw std::runtime_error("usage: gpu_ci_info cuda [--group-pool-k18]");
        auto const query = pos2gpu::list_cuda_devices();
        if (!query.error.empty()) throw std::runtime_error(query.error);
        if (query.devices.size() != 1)
            throw std::runtime_error("GPU CI requires exactly one visible CUDA device");
        auto const& gpu = query.devices.front();
        auto const memory = pos2gpu::query_device_memory();
        if (!memory.free_bytes || !memory.total_bytes)
            throw std::runtime_error("GPU memory inventory is empty");
        if (group_pool) {
            auto const pool = pos2gpu::GpuBufferPool::sizing(18);
            std::printf("pool_bytes=%llu free_bytes=%zu host_available_bytes=%llu\n",
                static_cast<unsigned long long>(pool.device_bytes()), memory.free_bytes,
                static_cast<unsigned long long>(group_grow::profile_detail::available_memory()));
            return 0;
        }
        std::fprintf(stderr, "GPU: %s (cuda)\n", gpu.name.c_str());
        std::printf("backend=cuda\nmemory_kind=%s\ntotal_bytes=%zu\nfree_bytes=%zu\nmargin_bytes=%zu\n",
                    gpu.host_unified_memory ? "shared" : "dedicated", memory.total_bytes,
                    memory.free_bytes, pos2gpu::vram_safety_margin());
        using pos2gpu::StreamingTier;
        std::printf("tiny=%zu\nminimal=%zu\ncompact=%zu\nplain=%zu\n",
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Tiny)),
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Minimal)),
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Compact)),
                    size_t(pos2gpu::streaming_base_peak_bytes(28, StreamingTier::Plain)));
        // HostRamPolicy: Compact uses SpillBuffer; Minimal uses file mappings.
        // Tiny can reduce drain slots, but cannot spill its GPU-visible host data.
        std::printf("spill_tiers=minimal,compact\n");
        return 0;
    } catch (std::exception const& e) {
        std::fprintf(stderr, "GPU CI inventory failed: %s\n", e.what());
        return 1;
    }
}
