#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
namespace sycl {
namespace info::device { struct global_mem_size {}; }
struct device { template<class T> std::uint64_t get_info() const {return 8ULL<<30;} };
struct queue { void wait() {} };
enum class errc { runtime, memory_allocation };
inline errc make_error_code(errc code) { return code; }
struct exception : std::runtime_error {
    using std::runtime_error::runtime_error;
    errc type = errc::runtime;
    errc code() const { return type; }
};
enum class allocation_failure { none, null, exception, device_loss };
inline allocation_failure fail_allocation = allocation_failure::none;
inline std::mutex allocation_mutex;
inline std::map<void*, bool> allocations;
inline void* fail_free = nullptr;
inline void* allocate(std::size_t n, bool device)
{
    if (fail_allocation == allocation_failure::exception) {
        exception failure("injected allocation failure"); failure.type = errc::memory_allocation; throw failure;
    }
    if (fail_allocation == allocation_failure::device_loss) throw exception("CUDA_ERROR_ILLEGAL_ADDRESS");
    if (fail_allocation == allocation_failure::null) return nullptr;
    auto* p = std::malloc(n);
    if (p) {
        std::lock_guard lock(allocation_mutex);
        allocations.emplace(p, device);
    }
    return p;
}
inline bool is_device_allocation(void* p)
{
    std::lock_guard lock(allocation_mutex);
    return allocations.at(p);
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
