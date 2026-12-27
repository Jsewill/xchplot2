#pragma once

#include "host/BatchPlotter.hpp"
#include "gpu/DeviceIds.hpp"
#include "gpu/GpuPci.hpp"
#include <algorithm>
#include <exception>
#include <optional>
#include <span>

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

// Per-device and all-GPU choices override the command-wide tier. "auto" at
// any level restores automatic admission for that device.
inline std::optional<StreamingTier> requested_streaming_tier(BatchOptions const& opts, int id)
{
    auto const it = opts.per_device_tier.find(id);
    auto const& name = it != opts.per_device_tier.end() ? it->second :
                       !opts.all_gpus_tier.empty() ? opts.all_gpus_tier : opts.streaming_tier;
    if (name == "plain")   return StreamingTier::Plain;
    if (name == "compact") return StreamingTier::Compact;
    if (name == "minimal") return StreamingTier::Minimal;
    if (name == "tiny")    return StreamingTier::Tiny;
#ifndef XCHPLOT2_NATIVE_CUDA
    if (name == "pinned")  return StreamingTier::Pinned;
#endif
    return {};
}

struct BatchRetry {
    size_t count = 0;
    bool cpu_only = false;
    bool single_worker = false;
};

// The claim cursor includes rows still in flight when a device failed.
// Keep the surviving GPUs eligible even when a requested CPU cannot run.
inline BatchRetry batch_retry(BatchOptions const& opts, BatchResult const& part, size_t next, size_t total,
                              bool cancelled, std::span<std::exception_ptr const> refusals = {}, size_t cpu_workers = 0)
{
    if (cancelled || next >= total) return {};
    if (part.plots_failed && !opts.continue_on_error) return {};
    if (!part.lost_gpu_devices.empty()) return {total - next, false};
    if (cpu_workers >= refusals.size()) return {};
    // A GPU can stand down for a faster CPU and still be draining its
    // writer when the CPU gives up waiting for memory. Once both have
    // joined, retry only the unclaimed suffix without the GPU reservation.
    // A CPU-only wave cannot take this branch again.
    if (opts.cpu_selected() && cpu_workers && !part.workers.empty()) return {total - next, true};
    // CPUs omitted at setup can still run if every GPU refused admission.
    auto const refused = std::count_if(refusals.begin(), refusals.end(), [](auto const& ep) { return bool(ep); });
    if (opts.cpu_selected() && size_t(refused) == refusals.size() - cpu_workers)
        return {total - next, true};
    // A worker could not restart after draining a successful prefix and
    // its peers have retired. Re-admit the suffix after releasing the
    // team's reservations. Only successful writes can trigger a layout
    // change. An initial setup refusal cannot restart a GPU-only wave.
    if (refused && next && part.plots_written) return {total - next, false};
    return {};
}

// Keep the queue's last inventory, including adapters that passed discovery
// but had no room to start a worker. A timeline only records active workers.
struct BatchGpuSelection {
    std::set<int>& lost;
    std::vector<int> discovered{};
};

// Enumerating again after a terminal driver error would probe the lost card
// and could select its backend alias. Reapply admission to the survivors.
template<typename Enumerate>
std::vector<int> batch_gpu_candidates(BatchOptions const& opts, BatchGpuSelection& selection, Enumerate enumerate)
{
    auto ids = opts.device_ids;
    if (std::any_of(ids.begin(), ids.end(), is_cpu_device))
        throw std::invalid_argument("Use cpu_node_ids for CPU workers. device_ids accepts only GPU IDs.");
    if (opts.use_all_devices) {
        auto add = [&](int id) {
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
        };
        if (selection.lost.empty()) selection.discovered = enumerate();
        for (int id : selection.discovered) add(id);
        std::sort(ids.begin(), ids.end());
    }
    std::erase_if(ids, [&](int id) { return selection.lost.contains(id); });
    return ids;
}
} // namespace pos2gpu
