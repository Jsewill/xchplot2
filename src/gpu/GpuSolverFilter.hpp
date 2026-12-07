#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace pos2gpu {

// A file's verifier reuses one filter per selected device. Each call replaces
// both outputs with the matching x and g(x) in ascending x order in [begin,end).
class GpuSolverFilter {
public:
    explicit GpuSolverFilter(int device_id);
    ~GpuSolverFilter();
    void filter(std::span<uint8_t const, 32> plot_id, unsigned k, unsigned bitmask_shift,
                std::span<uint32_t const> bitmask, uint64_t begin, uint64_t end,
                std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace pos2gpu
