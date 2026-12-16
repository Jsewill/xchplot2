// Machine-readable CI inventory and k=28 budgets from the production backend.
#include "host/GpuBufferPool.hpp"
#include "host/PoolSizing.hpp"
#include "host/ResidentSizing.hpp"
#include "gpu/GpuDeviceList.hpp"
#include "host/GroupHarvesterProfile.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

int main(int argc, char** argv)
{
    try {
        bool const group_pool = argc == 3 && std::string(argv[2]) == "--group-pool-k18";
        bool const group_compact = argc == 3 && std::string(argv[2]) == "--group-compact-k28";
        if (argc != 2 && !group_pool && !group_compact)
            throw std::runtime_error("usage: gpu_ci_info cuda|hip|level_zero|opencl [--group-pool-k18|--group-compact-k28]");
        auto const devices = pos2gpu::list_gpu_devices();
        if (devices.size() != 1)
            throw std::runtime_error("GPU CI requires exactly one visible GPU; isolate the runner device");
        std::string const backend = devices.front().backend;
        if (backend != argv[1])
            throw std::runtime_error("Expected " + std::string(argv[1]) + ", found " + backend);
        if (devices.front().requires_explicit_index)
            throw std::runtime_error("GPU qualification requires automatic dispatch. Integrated Intel Level Zero is "
                                     "available for explicit device diagnostics only. Select another supported GPU backend.");
        if (backend == "hip") {
            // A standalone worker must read free VRAM before it owns a plotting queue.
            size_t available = 0, total = 0;
            if (!pos2gpu::device_memory_probe(devices.front().id, available, total) ||
                !available || available > total)
                throw std::runtime_error("HIP worker cannot read live GPU memory before queue creation");
        }
        size_t const free_bytes = pos2gpu::query_device_memory().free_bytes;
        auto const unified = devices.front().host_unified_memory;
        char const* kind = !unified ? "unknown" : (*unified ? "shared" : "dedicated");
        if (!free_bytes || !devices.front().vram_bytes)
            throw std::runtime_error("GPU memory inventory is empty");
        if (group_compact) {
            // The two rows use one producer. The ordinary Compact host estimate
            // keeps two extra full output slots, covering the packed member
            // and incremental writers in this two-row qualification fixture.
            std::printf("compact_s2=%zu compact_s3=%zu host_bytes=%zu free_bytes=%zu host_available_bytes=%llu\n",
                        size_t(pos2gpu::streaming_plan(28, pos2gpu::StreamingTier::Compact, 2, free_bytes).peak),
                        size_t(pos2gpu::streaming_plan(28, pos2gpu::StreamingTier::Compact, 3, free_bytes).peak),
                        pos2gpu::streaming_compact_host_bytes(28), free_bytes,
                        static_cast<unsigned long long>(group_grow::profile_detail::available_memory()));
            return 0;
        }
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
                        static_cast<unsigned long long>(pool.device_bytes()), free_bytes,
                        static_cast<unsigned long long>(group_grow::profile_detail::available_memory()));
            return 0;
        }
        std::fprintf(stderr, "GPU: %s (%s)\n", devices.front().name.c_str(), backend.c_str());
        std::printf("backend=%s\nmemory_kind=%s\ntotal_bytes=%llu\nfree_bytes=%zu\nmargin_bytes=%zu\n",
                    backend.c_str(), kind,
                    static_cast<unsigned long long>(devices.front().vram_bytes),
                    free_bytes, pos2gpu::vram_safety_margin());
        auto report = [](char const* name, pos2gpu::StreamingTier tier) {
            auto const layout = pos2gpu::streaming_plan(28, tier, 2, 0);
            std::printf("%s=%zu\n", name, size_t(layout.peak));
            if (layout.workspace) std::printf("packed_%s=1\n", name);
        };
        report("tiny", pos2gpu::StreamingTier::Tiny);
        report("minimal", pos2gpu::StreamingTier::Minimal);
        report("compact", pos2gpu::StreamingTier::Compact);
        report("plain", pos2gpu::StreamingTier::Plain);
        report("pinned", pos2gpu::StreamingTier::Pinned);
        std::printf("spill_tiers=tiny,pinned,minimal,compact\n");
        return 0;
    } catch (std::exception const& e) {
        std::fprintf(stderr, "GPU CI inventory failed: %s\n", e.what());
        return 1;
    }
}
