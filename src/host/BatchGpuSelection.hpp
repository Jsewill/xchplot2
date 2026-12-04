#pragma once

#include "host/BatchPlotter.hpp"
#include "gpu/GpuPci.hpp"
#include <algorithm>

namespace pos2gpu {
template<class Devices>
void bind_batch_pci_devices(BatchOptions& opts, Devices const& devices)
{
    for (auto const& [pci, tier] : opts.pci_device_tiers) {
        int const id = gpu_at_pci(pci, devices);
        if (!tier.empty()) {
            auto [it, inserted] = opts.per_device_tier.emplace(id, tier);
            if (!inserted && it->second != tier)
                throw std::invalid_argument("conflicting tiers for " + pci + " (gpu" + std::to_string(id) + ")");
        }
        opts.device_ids.push_back(id);
    }
    std::sort(opts.device_ids.begin(), opts.device_ids.end());
    opts.device_ids.erase(std::unique(opts.device_ids.begin(), opts.device_ids.end()), opts.device_ids.end());
    opts.pci_device_tiers.clear();
}

// After a terminal driver error, another shape may use the surviving workers.
// Enumerating again would probe the lost card and could select its backend alias.
template<typename Enumerate>
std::vector<int> batch_gpu_candidates(BatchOptions const& opts, BatchResult const& prior, Enumerate enumerate)
{
    auto ids = opts.device_ids;
    if (opts.use_all_devices) {
        auto add = [&](int id) {
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
        };
        if (prior.lost_gpu_devices.empty()) {
            for (int id : enumerate()) add(id);
        } else {
            for (auto const& worker : prior.workers) if (worker.device_id >= 0) add(worker.device_id);
        }
        std::sort(ids.begin(), ids.end());
    }
    std::erase_if(ids, [&](int id) { return prior.lost_gpu_devices.contains(id); });
    return ids;
}
} // namespace pos2gpu
