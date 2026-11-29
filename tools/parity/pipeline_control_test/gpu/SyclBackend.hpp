#pragma once
#include <sycl/sycl.hpp>
#include <vector>
namespace pos2gpu::sycl_backend {
inline std::vector<sycl::device> gpu_devices(3);
inline std::vector<sycl::device> const& usable_gpu_devices(){return gpu_devices;}
inline sycl::queue& queue(){thread_local sycl::queue q;return q;}
inline void finish_queue(sycl::queue& q){q.wait();}
}
