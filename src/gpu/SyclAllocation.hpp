#pragma once

#include "gpu/AsyncErrorLog.hpp"
#include "gpu/CudaHalfShim.hpp"
#include <sycl/sycl.hpp>
#include <cstddef>
#include <limits>
#include <mutex>
#include <shared_mutex>

namespace pos2gpu::sycl_backend {

// AdaptiveCpp reports native malloc failures through a process-wide list.
// Regular allocations can run together. An optional allocation must be able
// to identify its own refusal before another queue delivers it to workers.
inline std::shared_mutex& allocation_mutex()
{
    static std::shared_mutex mutex;
    return mutex;
}

// Called inside the ordinary or optional allocation lock. On Apple Silicon
// the Metal backend's shared-buffer allocator checks newBuffer for failure.
// Its private-buffer allocator derives a GPU address even from a nil buffer.
inline void* allocate_device(std::size_t bytes, sycl::queue& q)
{
#if defined(__APPLE__) && defined(SYCL_EXT_ACPP_BACKEND_METAL)
    auto const device = q.get_device();
    if (device.get_backend() == sycl::backend::metal) {
        if (bytes > device.get_info<sycl::info::device::max_mem_alloc_size>()) return nullptr;
        return sycl::malloc_shared(bytes, q);
    }
#endif
    return sycl::malloc_device(bytes, q);
}

template<class T>
T* allocate_device(std::size_t count, sycl::queue& q)
{
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) return nullptr;
    return static_cast<T*>(allocate_device(count * sizeof(T), q));
}

inline void* malloc_device(std::size_t bytes, sycl::queue& q)
{
    std::shared_lock lock(allocation_mutex());
    return allocate_device(bytes, q);
}

inline void* malloc_host(std::size_t bytes, sycl::queue& q)
{
    std::shared_lock lock(allocation_mutex());
    return sycl::malloc_host(bytes, q);
}

template<class T>
T* malloc_device(std::size_t count, sycl::queue& q)
{
    std::shared_lock lock(allocation_mutex());
    return allocate_device<T>(count, q);
}

// AdaptiveCpp removes errors from its process-wide list before invoking the
// queue handler. Another worker must not see an empty list before its log is
// updated. Waiting for a transfer or a queue never needs this lock.
inline std::mutex& async_dispatch_mutex()
{
    static std::mutex mutex;
    return mutex;
}

inline void deliver_async_errors(sycl::queue& q)
{
    std::lock_guard lock(async_dispatch_mutex());
    q.throw_asynchronous();
}

inline void finish_copy(sycl::queue& q, sycl::event& event)
{
    event.wait();
    // AdaptiveCpp's event does not retain the submitting queue's handler.
    deliver_async_errors(q);
}

inline thread_local sycl::usm::alloc delivering_allocation_refusal = sycl::usm::alloc::unknown;

inline bool allocation_resource_error(std::string_view message)
{
    // CL_MEM_OBJECT_ALLOCATION_FAILURE, CL_OUT_OF_RESOURCES and
    // CL_OUT_OF_HOST_MEMORY can all refuse a device memory allocation.
    return is_gpu_allocation_error(message) || message.find("CL:-4)") != message.npos ||
        message.find("CL:-5)") != message.npos || message.find("CL:-6)") != message.npos;
}

inline bool is_allocation_refusal(sycl::exception const& error, std::string_view backend, sycl::usm::alloc kind)
{
    std::string_view const message(error.what());
    auto const source = queue_error_backend(message);
    // The runtime also classifies failed frees and other native allocator
    // errors as memory_allocation. Only the requested malloc is optional.
    // The registered result identifies the originating runtime function.
    auto const origin = message.substr(0, message.find("(): "));
    return error.code() == sycl::make_error_code(sycl::errc::memory_allocation) &&
        (source.empty() || source == backend) && !is_gpu_device_loss(message) &&
        allocation_resource_error(message) &&
        (kind == sycl::usm::alloc::host
            ? origin.ends_with(" @ raw_allocate_optimized_host") || origin.ends_with(" @ allocate_host")
            : origin.ends_with(" @ raw_allocate") || origin.ends_with(" @ allocate_device"));
}

template<class Allocate>
auto try_allocation(sycl::queue& q, sycl::usm::alloc kind, Allocate allocate) -> decltype(allocate())
{
    std::unique_lock allocations(allocation_mutex());
    std::lock_guard dispatch(async_dispatch_mutex());
    q.throw_asynchronous();
    check_gpu_output();
    try {
        if (auto result = allocate()) return result;
    } catch (sycl::exception const& e) {
        // A native allocator can give a device loss or an invalid argument
        // the SYCL memory_allocation code as well. Keep the native cause.
        // Host USM also uses memory_allocation when the context has no
        // backend capable of allocating. Preserve that synchronous error.
        auto const plain_device_oom = kind == sycl::usm::alloc::device &&
            e.code() == sycl::make_error_code(sycl::errc::memory_allocation) && queue_error_backend(e.what()).empty();
        if (is_gpu_device_loss(e.what()) || (!allocation_resource_error(e.what()) && !plain_device_oom)) throw;
    }
    struct Delivery {
        explicit Delivery(sycl::usm::alloc kind) { delivering_allocation_refusal = kind; }
        ~Delivery() { delivering_allocation_refusal = sycl::usm::alloc::unknown; }
    } delivery(kind);
    q.throw_asynchronous();
    check_gpu_output();
    return {};
}

} // namespace pos2gpu::sycl_backend
