#undef NDEBUG
#include "gpu/SyclBackend.hpp"
#include "host/GpuPipeline.hpp"
#include <hipSYCL/runtime/error.hpp>
#include <cassert>
#include <limits>
#include <thread>

namespace {
using namespace pos2gpu;
namespace rt = hipsycl::rt;

void device_oom(char const* origin)
{
    rt::register_error({origin, __FILE__, __LINE__},
        rt::error_info("OUT_OF_DEVICE_MEMORY", rt::error_type::memory_allocation_error));
}

void readback_and_scratch_errors(sycl::device const& device)
{
    using namespace sycl_backend;
    auto const backend = std::string_view(backend_name(device.get_backend()));
    ScopedAsyncErrors reader(std::make_shared<AsyncErrorLog>());
    ActiveGpuOutput reading(backend);
    auto q = make_queue(device, queue_error_handler(device));
    auto other = std::make_shared<AsyncErrorLog>();
    bool const use_cuda = backend == "level_zero";
    WorkerErrorRegistration other_worker(*other, use_cuda ? "cuda" : "level_zero", {});
    other->generating.store(true);
    auto lose_other_device = [&] {
        auto const code = use_cuda ? rt::error_code("CUDA", 700) : rt::error_code("ze", 1879048193);
        rt::register_error(__acpp_here(), rt::error_info("injected device loss", code));
    };

    uint64_t const input = 19;
    uint64_t output = 0;
    auto* word = sycl::malloc_device<uint64_t>(1, *q);
    assert(word);
    q->memcpy(word, &input, sizeof(input)).wait();
    auto copy = q->memcpy(&output, word, sizeof(output));
    lose_other_device();
    finish_match_readback("T2 match count", [&] { finish_copy(*q, copy); });
    assert(output == input && !async_error_count());
    {
        ScopedAsyncErrors source(other);
        try { check_gpu_output("final fragment transfer to the writer"); assert(false); }
        catch (std::runtime_error const& e) {
            assert(std::string_view(e.what()).find("final fragment transfer to the writer") != std::string_view::npos);
            assert(std::string_view(e.what()).find("injected device loss") != std::string_view::npos);
        }
    }
    assert(other->count == 1 && !other->device_loss.empty());
    sycl::free(word, *q);

    // A sibling that uses the same backend must not inherit a recoverable
    // scratch refusal. Pending real losses still reach their own producer.
    AsyncErrorLog sibling;
    WorkerErrorRegistration same_backend(sibling, std::string(backend), {});
    sibling.generating = true;
    assert(!try_allocation(*q, sycl::usm::alloc::device, [&] {
        device_oom("raw_allocate");
        std::thread competing_allocator([&] {
            assert(!sycl_backend::allocation_mutex().try_lock_shared());
            auto const oom = use_cuda ? rt::error_code("CUDA", 2) : rt::error_code("ze", 1879048195);
            rt::register_error({"raw_allocate", __FILE__, __LINE__},
                rt::error_info("independent allocator failed", oom, rt::error_type::memory_allocation_error));
            lose_other_device();
        });
        competing_allocator.join();
        return false;
    }));
    assert(!async_error_count() && !sibling.count && other->count == 3);

    // A resource error from a different operation may share the exact
    // type, native code and delivery list with the refused malloc.
    try {
        try_allocation(*q, sycl::usm::alloc::device, [&] {
            device_oom("raw_allocate");
            device_oom("raw_free");
            return false;
        });
        assert(false);
    } catch (std::runtime_error const& error) {
        assert(std::string_view(error.what()).find("raw_free") != std::string_view::npos);
    }
    assert(async_error_count() == 1 && sibling.count == 1);
}

void preexisting_allocation_error(sycl::device const& device)
{
    using namespace sycl_backend;
    ScopedAsyncErrors reader(std::make_shared<AsyncErrorLog>());
    auto q = make_queue(device, queue_error_handler(device));
    bool attempted = false;
    device_oom("raw_allocate");
    try {
        try_allocation(*q, sycl::usm::alloc::device, [&] { attempted = true; return false; });
        assert(false);
    } catch (std::runtime_error const&) {}
    assert(!attempted && async_error_count() == 1);
}

void pinned_output_errors(sycl::device const& device)
{
    using namespace sycl_backend;
    ScopedAsyncErrors reader(std::make_shared<AsyncErrorLog>());
    auto q = make_queue(device, queue_error_handler(device));
    auto host_oom = [] {
        rt::register_error({"raw_allocate_optimized_host", __FILE__, __LINE__},
            rt::error_info("OUT_OF_HOST_MEMORY", rt::error_type::memory_allocation_error));
    };
    assert(!try_allocation(*q, sycl::usm::alloc::host, [&] { host_oom(); return false; }));
    assert(!async_error_count());

    for (auto cause : {"CUDA_ERROR_ILLEGAL_ADDRESS", "USM: Context has no devices"}) {
        try {
            try_allocation(*q, sycl::usm::alloc::host, [&]() -> bool {
                throw sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation), cause);
            });
            assert(false);
        } catch (sycl::exception const& error) {
            assert(std::string_view(error.what()).find(cause) != std::string_view::npos);
        }
    }

    // Only the host refusal is recoverable. A concurrent device operation
    // with the same error code must still reach its worker.
    try {
        try_allocation(*q, sycl::usm::alloc::host, [&] {
            host_oom();
            device_oom("raw_allocate");
            return false;
        });
        assert(false);
    } catch (std::runtime_error const& error) {
        assert(std::string_view(error.what()).find("OUT_OF_DEVICE_MEMORY") != std::string_view::npos);
    }
    assert(async_error_count() == 1);
}

void ambiguous_allocation_errors(sycl::device const& device)
{
    using namespace sycl_backend;
    ScopedAsyncErrors reader(std::make_shared<AsyncErrorLog>());
    auto q = make_queue(device, queue_error_handler(device));
    try {
        try_allocation(*q, sycl::usm::alloc::device, [&] {
            device_oom("raw_allocate");
            device_oom("raw_allocate");
            return false;
        });
        assert(false);
    } catch (std::runtime_error const&) {}
    assert(async_error_count() == 2);
}
}

int main()
{
    using namespace pos2gpu::sycl_backend;
    sycl::queue q;
    set_twophase_budget(q, 812);
    auto* scratch = acquire_twophase_scratch(q, 100);
    assert(scratch && twophase_bytes_held(q) == 812);
    for (uint32_t overflowed : {0U, 1U}) {
        uint64_t const appended = 29, original = 7;
        q.memcpy(scratch->d_cand_count, &appended, sizeof(appended)).wait();
        q.memcpy(scratch->d_overflow, &overflowed, sizeof(overflowed)).wait();
        assert(finish_twophase_match(q, scratch->d_overflow, scratch->d_cand_count, original) == !overflowed);
        uint64_t count = 0;
        q.memcpy(&count, scratch->d_cand_count, sizeof(count)).wait();
        assert(count == (overflowed ? original : appended));
    }
    assert(acquire_twophase_scratch(q, 100) == scratch);
    assert(!acquire_twophase_scratch(q, 101));
    set_twophase_budget(q, 811);
    assert(twophase_bytes_held(q) == 0);
    assert(!acquire_twophase_scratch(q, 100));
    set_twophase_budget(q, 0);
    assert(!acquire_twophase_scratch(q, 1));
    set_twophase_budget(q, std::numeric_limits<uint64_t>::max());
    assert(!acquire_twophase_scratch(q, std::numeric_limits<uint64_t>::max()));
    assert(acquire_twophase_scratch(q, 100));
    release_twophase_scratch(q);
    assert(twophase_bytes_held(q) == 0);
    assert(twophase_map().find(&q) == twophase_map().end());
    readback_and_scratch_errors(q.get_device());
    preexisting_allocation_error(q.get_device());
    ambiguous_allocation_errors(q.get_device());
    pinned_output_errors(q.get_device());
}
