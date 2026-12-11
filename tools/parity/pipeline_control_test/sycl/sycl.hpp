#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
namespace sycl {
namespace usm { enum class alloc { unknown, device, host }; }
namespace info::device { struct global_mem_size {}; }
struct device {
    std::uint64_t memory = 8ULL << 30;
    template<class T> std::uint64_t get_info() const { return memory; }
};
struct event {
    unsigned* waits;
    void wait() const { if (waits) ++*waits; }
};
struct queue {
    unsigned* waits = nullptr;
    std::function<void()> deliver = {};
    void wait() { if (waits) ++*waits; }
    void throw_asynchronous() { if (deliver) deliver(); }
    event memcpy(void* dest, void const* src, std::size_t bytes) {
        std::memcpy(dest, src, bytes);
        return {waits};
    }
};
enum class errc { runtime, memory_allocation };
inline errc make_error_code(errc code) { return code; }
struct exception : std::runtime_error {
    using std::runtime_error::runtime_error;
    errc type = errc::runtime;
    errc code() const { return type; }
};
enum class allocation_failure { none, null, exception, device_loss, invalid };
inline allocation_failure fail_allocation = allocation_failure::none;
inline unsigned successful_before_failure = 0;
inline thread_local int bound_device = 0;
inline bool simulate_buffers = false;
inline std::mutex allocation_mutex;
struct allocation { int device; std::size_t bytes; };
inline std::map<void*, allocation> allocations;
inline void* fail_free = nullptr;
inline void* allocate(std::size_t n, bool device)
{
    if (fail_allocation != allocation_failure::none && !successful_before_failure) {
        if (fail_allocation == allocation_failure::null) return nullptr;
        auto message = fail_allocation == allocation_failure::device_loss ? "CUDA_ERROR_ILLEGAL_ADDRESS" :
                       fail_allocation == allocation_failure::invalid ? "cudaMalloc failed (error code = CUDA:1)" :
                       "injected allocation failure";
        exception failure(message); failure.type = errc::memory_allocation; throw failure;
    }
    if (successful_before_failure) --successful_before_failure;
    // The simulated k28 pipeline writes a single fragment per plot. Charge
    // the full request to its device while materializing just that fragment.
    auto* p = std::malloc(simulate_buffers && n > sizeof(std::uint64_t) ? sizeof(std::uint64_t) : n);
    if (p) {
        std::lock_guard lock(allocation_mutex);
        allocations.emplace(p, allocation{device ? bound_device : -1, n});
    }
    return p;
}
inline bool is_device_allocation(void* p)
{
    std::lock_guard lock(allocation_mutex);
    return allocations.at(p).device >= 0;
}
inline std::size_t resident_bytes(int device)
{
    std::lock_guard lock(allocation_mutex);
    std::size_t bytes = 0;
    for (auto const& [ptr, alloc] : allocations) if (alloc.device == device) bytes += alloc.bytes;
    return bytes;
}
inline void* malloc_host(std::size_t n,queue&){return allocate(n, false);}
inline void* malloc_device(std::size_t n,queue&){return allocate(n, true);}
template<class T> T* malloc_device(std::size_t n,queue& q){return static_cast<T*>(malloc_device(n*sizeof(T),q));}
inline void free(void* p,queue&)
{
    if (!p) return;
    bool fail = false;
    {
        std::lock_guard lock(allocation_mutex);
        if (allocations.erase(p) != 1) std::abort();
        if (p == fail_free) { fail = true; fail_free = nullptr; }
    }
    std::free(p);
    if (fail) throw exception("injected deallocation failure");
}
}
