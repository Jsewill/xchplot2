// Exercise directed CUDA peer mappings without requiring a second adapter.
#include "gpu/CudaPeerAccess.hpp"

#include <set>
#include <stdexcept>

namespace {
using Edge = std::pair<int, int>;
int current = 0;
unsigned queries = 0;
std::set<Edge> supported, enabled, disabled;
cudaError_t next_enable = cudaSuccess, last = cudaSuccess;

void require(bool condition)
{
    if (!condition) throw std::runtime_error("unexpected CUDA peer registration state");
}
} // namespace

extern "C" {
cudaError_t CUDARTAPI cudaGetDevice(int* device) { *device = current; return cudaSuccess; }
cudaError_t CUDARTAPI cudaSetDevice(int device) { current = device; return cudaSuccess; }
cudaError_t CUDARTAPI cudaGetLastError() { return std::exchange(last, cudaSuccess); }
const char* CUDARTAPI cudaGetErrorName(cudaError_t) { return "test CUDA status"; }
const char* CUDARTAPI cudaGetErrorString(cudaError_t) { return "test CUDA error"; }
cudaError_t CUDARTAPI cudaDeviceCanAccessPeer(int* can, int device, int peer)
{
    ++queries;
    *can = supported.contains({device, peer});
    return cudaSuccess;
}
cudaError_t CUDARTAPI cudaDeviceEnablePeerAccess(int peer, unsigned)
{
    if (next_enable != cudaSuccess) return last = std::exchange(next_enable, cudaSuccess);
    return last = enabled.emplace(current, peer).second ? cudaSuccess : cudaErrorPeerAccessAlreadyEnabled;
}
cudaError_t CUDARTAPI cudaDeviceDisablePeerAccess(int peer)
{
    if (!enabled.erase({current, peer})) return last = cudaErrorPeerAccessNotEnabled;
    disabled.emplace(current, peer);
    return cudaSuccess;
}
}

int main()
{
    using pos2gpu::CudaPeerAccess;
    supported = {{0, 1}, {1, 0}, {2, 0}, {2, 1}};
    enabled.emplace(0, 1); // another component already owns this direction
    {
        CudaPeerAccess host(false);
        require(host.enable(0, 1) == cudaErrorPeerAccessUnsupported && !host.direct(0, 0));
        require(queries == 0);
        CudaPeerAccess first(true);
        require(first.enable(0, 0) == cudaSuccess && first.direct(0, 0));
        require(first.enable(0, 1) == cudaSuccess && first.direct(0, 1));
        require(last == cudaSuccess);
        {
            CudaPeerAccess other(true);
            require(other.enable(1, 0) == cudaSuccess && other.direct(1, 0));
            require(first.enable(1, 0) == cudaSuccess && first.direct(1, 0));
            require(first.enable(0, 2) == cudaErrorPeerAccessUnsupported && !first.direct(0, 2));
            next_enable = cudaErrorTooManyPeers;
            require(other.enable(2, 0) == cudaErrorTooManyPeers && !other.direct(2, 0));
            require(last == cudaSuccess);
            next_enable = cudaErrorIllegalAddress;
            try {
                other.enable(2, 1);
                throw std::runtime_error("CUDA execution error was swallowed");
            } catch (pos2gpu::CudaError const& error) {
                require(error.code == cudaErrorIllegalAddress);
            }
            (void)cudaGetLastError();
            require(other.enable(2, 1) == cudaSuccess);
        }
        require(enabled.contains({1, 0}) && !enabled.contains({2, 1}));
        require(first.enable(1, 0) == cudaSuccess);
        current = 2;
    }
    require(current == 2);
    require(enabled == std::set<Edge>{{0, 1}});
    require(disabled == std::set<Edge>{{1, 0}, {2, 1}});
}
