#undef NDEBUG
#include "gpu/MatchCandidatesSycl.hpp"
#include "gpu/SyclBackend.hpp"
#include "host/GpuPipeline.hpp"
#include <hipSYCL/runtime/error.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <thread>
#include <utility>

namespace {
using namespace pos2gpu;
namespace rt = hipsycl::rt;

void sliced_match_targets(sycl::queue& q)
{
    using namespace sycl_backend;
    // Left section zero maps to right section two. Its first bucket
    // contains duplicate keys and gaps. The following bucket is empty.
    constexpr uint64_t origin = 37;
    auto* offsets = sycl::malloc_shared<uint64_t>(17, q);
    auto* keys = sycl::malloc_shared<uint32_t>(4, q);
    auto* result = sycl::malloc_shared<uint32_t>(18, q);
    offsets[8] = origin;
    offsets[9] = offsets[10] = origin + 4;
    keys[0] = keys[1] = 65;
    keys[2] = 68;
    keys[3] = 70;
    set_twophase_budget(q, 9 * sizeof(uint32_t));
    assert(!acquire_match_targets(q, 10));
    auto* targets = acquire_match_targets(q, 9);
    assert(targets && twophase_bytes_held(q) == 9 * sizeof(uint32_t));
    assert(acquire_match_targets(q, 9) == targets);
    submit_match_buckets(q, 0, 2, 1, keys, origin, offsets, nullptr, targets, 4, 2, 3,
        [&]<MatchKernel Kernel>(sycl::handler& h, uint32_t first, uint32_t count, auto const* index) {
            bool const level_zero = q.get_device().get_backend() == sycl::backend::level_zero;
            assert(Kernel == (level_zero ? MatchKernel::Paired : MatchKernel::Replicated));
            assert(count == 1);
            h.memcpy(result + first * 9, index, 9 * sizeof(uint32_t));
        });
    constexpr std::array<uint32_t, 18> expected{0, 0, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
    assert(std::equal(expected.begin(), expected.end(), result));
    // Dropping the optional target index keeps paired hashing on discrete
    // Level Zero GPUs. Other backends return to the normal table kernel.
    submit_match_buckets(q, 0, 1, 1, keys, origin, offsets, offsets, nullptr, 4, 2, 3,
        [&]<MatchKernel Kernel>(sycl::handler& h, uint32_t, uint32_t, auto const* index) {
            assert(Kernel == (supports_paired_matches(q.get_device()) ? MatchKernel::Paired : MatchKernel::Tables));
            h.memcpy(result, index + 8, sizeof(uint64_t));
        });
    uint64_t copied = 0;
    q.memcpy(&copied, result, sizeof(copied)).wait_and_throw();
    assert(copied == origin);
    sycl::free(result, q);
    sycl::free(keys, q);
    sycl::free(offsets, q);
    // A switch back to two-phase must allocate both columns and counters,
    // even if the cached index alone has more than enough entries.
    auto* pairs = acquire_twophase_scratch(q, 3);
    assert(pairs && pairs->d_cand_r && pairs->d_overflow && pairs->d_cand_count);
    assert(acquire_match_targets(q, 3) && twophase_bytes_held(q) == 12);
    set_twophase_budget(q, 11);
    assert(twophase_bytes_held(q) == 0);
}

void group_reservations(sycl::queue& q)
{
    if (!q.get_device().is_cpu() && q.get_device().get_backend() != sycl::backend::cuda) return;
    // The unusually long run reserves directly. The shorter runs go through
    // their workgroup, including peers with no matches, across a 32-bit carry.
    constexpr std::array<uint64_t, 3> lengths{3, UINT32_MAX / match_threads + 1, 1};
    uint64_t const begin = UINT32_MAX - 1;
    auto* count = sycl::malloc_shared<uint64_t>(1, q);
    auto* starts = sycl::malloc_shared<uint64_t>(2 * lengths.size(), q);
    assert(count && starts);
    *count = begin;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<MatchGroupReservation, 1> group{sycl::range<1>{1}, h};
        h.parallel_for(sycl::nd_range<1>{2 * match_threads, match_threads}, [=](sycl::nd_item<1> it) {
            size_t const lane = it.get_local_id(0);
            if (lane == 0) group[0].used = 0;
            it.barrier(sycl::access::fence_space::local_space);
            auto const base = reserve_group_match_slots(it, group[0], count, lane < lengths.size() ? lengths[lane] : 0);
            if (lane < lengths.size()) starts[it.get_group(0) * lengths.size() + lane] = base;
        });
    }).wait_and_throw();
    std::array<std::pair<uint64_t, uint64_t>, 2 * lengths.size()> ranges;
    for (size_t i = 0; i < ranges.size(); ++i) ranges[i] = {starts[i], lengths[i % lengths.size()]};
    std::sort(ranges.begin(), ranges.end());
    auto next = begin;
    for (auto const& [base, length] : ranges) {
        assert(base == next);
        next += length;
    }
    assert(*count == next);
    sycl::free(starts, q);
    sycl::free(count, q);
}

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
    group_reservations(q);
    sliced_match_targets(q);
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
