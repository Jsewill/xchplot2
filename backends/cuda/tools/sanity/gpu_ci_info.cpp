// Machine-readable qualification data from the native CUDA plotting backend.
#include "gpu/CudaDeviceList.hpp"
#include "host/GpuBufferPool.hpp"
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"
#include "host/HostMemory.hpp"
#include "host/VramBudget.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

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
            // These are sizing queries. Exercise both the compact table budget
            // and the coarse-index floor without allocating a commercial plot.
            for (auto const [k, strength] : {std::pair{18, 15}, std::pair{28, 6}, std::pair{28, 17}}) {
                auto const shape = pos2gpu::GpuBufferPool::sizing(k, false, strength);
                auto const column = shape.cap * sizeof(uint32_t);
                auto const buckets = uint64_t{1} << (2 + strength);
                if (shape.cap < shape.total_xs || shape.cap % 2 != 0 ||
                    shape.storage_bytes != 3 * column || shape.pair_a_bytes != 2 * column ||
                    shape.pair_b_bytes != 2 * column ||
                    shape.sort_scratch_bytes < pos2gpu::match_index_bytes(buckets, 0))
                    throw std::runtime_error("Invalid pooled workspace for k=" + std::to_string(k) +
                                             " strength=" + std::to_string(strength));
                std::fprintf(stderr, "pool_k%ds%d_bytes=%zu scratch_bytes=%zu\n", k, strength,
                            size_t(shape.device_bytes()), shape.sort_scratch_bytes);
            }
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
        auto report = [](char const* name, pos2gpu::StreamingTier tier) {
            auto const layout = pos2gpu::streaming_plan(28, tier, 2, 0);
            std::printf("%s=%zu\n", name, size_t(layout.peak));
            if (layout.workspace) std::printf("packed_%s=1\n", name);
        };
        report("tiny", pos2gpu::StreamingTier::Tiny);
        report("minimal", pos2gpu::StreamingTier::Minimal);
        report("compact", pos2gpu::StreamingTier::Compact);
        report("plain", pos2gpu::StreamingTier::Plain);
        // HostRamPolicy: Compact uses SpillBuffer; Minimal uses file mappings.
        // Tiny can reduce drain slots, but cannot spill its GPU-visible host data.
        std::printf("spill_tiers=minimal,compact\n");
        return 0;
    } catch (std::exception const& e) {
        std::fprintf(stderr, "GPU CI inventory failed: %s\n", e.what());
        return 1;
    }
}
