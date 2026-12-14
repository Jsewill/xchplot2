// Directed peer mappings belong to CUDA primary contexts. Cooperating calls
// share each registration until the last caller releases it.
#pragma once

#include "gpu/CudaError.hpp"

#include <map>
#include <mutex>
#include <utility>

namespace pos2gpu {

class CudaPeerAccess {
    using Edge = std::pair<int, int>; // accessing device, peer allocation device
    struct Registration { unsigned users = 0; bool owned = false; };
    inline static std::mutex mutex_;
    inline static std::map<Edge, Registration> active_;
    std::map<Edge, cudaError_t> routes_;
    bool direct_;
public:
    explicit CudaPeerAccess(bool direct) : direct_(direct) {}
    CudaPeerAccess(CudaPeerAccess const&) = delete;
    CudaPeerAccess& operator=(CudaPeerAccess const&) = delete;

    // Setup binds the accessing device. A caller may choose host staging when
    // the topology or the driver's peer limit prevents a direct transfer.
    cudaError_t enable(int accessing, int peer)
    {
        if (!direct_) return cudaErrorPeerAccessUnsupported;
        if (accessing == peer) return cudaSuccess;
        Edge const edge{accessing, peer};
        auto [route, inserted] = routes_.try_emplace(edge, cudaErrorPeerAccessUnsupported);
        if (!inserted) return route->second;
        try {
            std::lock_guard lock(mutex_);
            if (auto existing = active_.find(edge); existing != active_.end()) {
                ++existing->second.users;
                return route->second = cudaSuccess;
            }
            int can = 0;
            check_cuda(cudaDeviceCanAccessPeer(&can, accessing, peer), "query CUDA peer access");
            if (!can) return route->second;
            check_cuda(cudaSetDevice(accessing), "bind CUDA peer initiator");
            // Complete bookkeeping allocations before changing the device context.
            auto const registration = active_.try_emplace(edge).first;
            auto const status = cudaDeviceEnablePeerAccess(peer, 0);
            if (status == cudaSuccess || status == cudaErrorPeerAccessAlreadyEnabled) {
                if (status != cudaSuccess) (void)cudaGetLastError();
                registration->second = {1, status == cudaSuccess};
                return route->second = cudaSuccess;
            }
            active_.erase(registration);
            if (status == cudaErrorTooManyPeers || status == cudaErrorPeerAccessUnsupported) {
                (void)cudaGetLastError();
                return route->second = status;
            }
            check_cuda(status, "enable CUDA peer access");
            return status;
        } catch (...) {
            routes_.erase(route);
            throw;
        }
    }

    bool direct(int accessing, int peer) const
    {
        if (!direct_ || accessing == peer) return direct_;
        return routes_.at({accessing, peer}) == cudaSuccess;
    }

    ~CudaPeerAccess()
    {
        if (routes_.empty()) return;
        int original = -1;
        (void)cudaGetDevice(&original);
        std::lock_guard lock(mutex_);
        for (auto const& [edge, status] : routes_) {
            if (status != cudaSuccess) continue;
            auto const it = active_.find(edge);
            if (--it->second.users) continue;
            if (it->second.owned && cudaSetDevice(edge.first) == cudaSuccess)
                (void)cudaDeviceDisablePeerAccess(edge.second);
            active_.erase(it);
        }
        if (original >= 0) (void)cudaSetDevice(original);
    }
};

} // namespace pos2gpu
