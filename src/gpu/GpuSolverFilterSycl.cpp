#include "gpu/GpuSolverFilter.hpp"
#include "gpu/SolverFilterWorkspace.hpp"
#include "gpu/SyclBackend.hpp"
#include "gpu/XsKernels.cuh"
#include "host/GpuBufferPool.hpp"

namespace pos2gpu {

struct GpuSolverFilter::Impl {
    int device_id;
    std::shared_ptr<AsyncErrorLog> errors = std::make_shared<AsyncErrorLog>();
    sycl_backend::QueuePtr queue;
    SolverFilterWorkspace workspace;

    explicit Impl(int id) : device_id(id)
    {
        ScopedAsyncErrors bind(errors);
        queue = sycl_backend::make_device_queue(id);
        sycl_backend::finish_queue(*queue);
        check_gpu_output("GPU solver initialization");
    }
    ~Impl()
    {
        ScopedAsyncErrors bind(errors);
        release(workspace.cache, workspace.cache_request);
        release(workspace.scratch, workspace.scratch_words);
    }

    void release(uint32_t* ptr, size_t words)
    {
        if (ptr) release_gpu_memory("GPU solver buffer", words * sizeof(*ptr), &GpuCleanupCharges::device,
                                    [&] { sycl::free(ptr, *queue); });
    }
    uint32_t* allocate(size_t words)
    {
        auto* ptr = sycl_backend::malloc_device<uint32_t>(words, *queue);
        if (!ptr) throw std::bad_alloc();
        return ptr;
    }
    uint32_t* try_cache(size_t words)
    {
        size_t free = 0, total = 0;
        if (!device_memory_probe(device_id, free, total) || words * sizeof(uint32_t) > free / 2) return nullptr;
        return sycl_backend::try_allocation(*queue, sycl::usm::alloc::device,
            [&] { return sycl_backend::allocate_device<uint32_t>(words, *queue); });
    }
    void upload(uint32_t* dst, uint32_t const* src, size_t words)
    {
        queue->memcpy(dst, src, words * sizeof(*src)).wait();
    }
    void download(uint32_t* dst, uint32_t const* src, size_t words)
    {
        auto event = queue->memcpy(dst, src, words * sizeof(*src));
        sycl_backend::finish_copy(*queue, event);
        check_gpu_output("GPU solver filter");
    }
    void generate(std::span<uint8_t const, 32> id, unsigned k, uint64_t begin, uint64_t end,
                  uint32_t* hashes, uint32_t* xs)
    {
        launch_xs_gen_range(make_keys(id.data()), hashes, xs, begin, end, int(k), 0, *queue);
    }
    void mark(uint32_t const* hashes, size_t n, uint32_t const* mask, unsigned shift,
              uint32_t* flags, uint32_t* counts, size_t groups)
    {
        constexpr unsigned threads = solver_filter_threads;
        queue->submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> matched{sycl::range<1>{threads}, h};
            sycl::local_accessor<uint32_t, 1> word_counts{sycl::range<1>{threads / 32}, h};
            h.parallel_for(sycl::nd_range<1>{groups * threads, threads}, [=](sycl::nd_item<1> it) {
                auto const index = it.get_global_id(0);
                auto const lane = it.get_local_id(0);
                uint32_t hit = 0;
                if (index < n) {
                    auto const bit = hashes[index] >> shift;
                    hit = (mask[bit >> 5] >> (bit & 31)) & 1u;
                }
                matched[lane] = uint8_t(hit);
                it.barrier(sycl::access::fence_space::local_space);
                if ((lane & 31) == 0) {
                    uint32_t word = 0;
                    for (unsigned i = 0; i < 32; ++i) word |= uint32_t(matched[lane + i]) << i;
                    flags[index / 32] = word;
                    word_counts[lane / 32] = sycl::popcount(word);
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (lane == 0) {
                    uint32_t count = 0;
                    for (unsigned i = 0; i < threads / 32; ++i) count += word_counts[i];
                    counts[it.get_group(0)] = count;
                }
            });
        }).wait();
    }
    void gather(uint32_t const* hashes, uint32_t begin, uint32_t const* flags, uint32_t const* offsets,
                size_t groups, uint32_t* out_xs, uint32_t* out_hashes)
    {
        constexpr unsigned words_per_group = solver_filter_threads / 32;
        queue->parallel_for(sycl::range<1>{groups * words_per_group}, [=](sycl::id<1> it) {
            size_t const word = it[0];
            uint32_t bits = flags[word];
            if (!bits) return;
            auto const group = word / words_per_group;
            uint32_t out = offsets[group];
            for (size_t i = group * words_per_group; i < word; ++i) out += sycl::popcount(flags[i]);
            while (bits) {
                auto const x = uint32_t(word * 32) + sycl::ctz(bits);
                out_xs[out] = begin + x;
                out_hashes[out++] = hashes[x];
                bits &= bits - 1;
            }
        }).wait();
    }
};

GpuSolverFilter::GpuSolverFilter(int device_id) : impl_(std::make_unique<Impl>(device_id)) {}
GpuSolverFilter::~GpuSolverFilter() = default;

void GpuSolverFilter::filter(std::span<uint8_t const, 32> plot_id, unsigned k, unsigned bitmask_shift,
                             std::span<uint32_t const> bitmask, uint64_t begin, uint64_t end,
                             std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes)
{
    ScopedAsyncErrors bind(impl_->errors);
    ActiveGpuOutput active(sycl_backend::backend_name(impl_->queue->get_device().get_backend()));
    impl_->workspace.filter(*impl_, plot_id, k, bitmask_shift, bitmask, begin, end, xs, hashes);
}

} // namespace pos2gpu
