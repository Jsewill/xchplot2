#include "gpu/GpuSolverFilter.hpp"
#include "gpu/CudaError.hpp"
#include "gpu/SolverFilterWorkspace.hpp"
#include "gpu/XsKernel.cuh"
#include "host/GpuCleanup.hpp"

namespace pos2gpu {
namespace {

// A multi-GPU verifier can invoke the same session from successive workers.
struct ScopedDevice {
    int previous;
    bool changed;
    explicit ScopedDevice(int device)
    {
        check_cuda(cudaGetDevice(&previous), "query CUDA solver device");
        changed = previous != device;
        if (changed) check_cuda(cudaSetDevice(device), "select CUDA solver device");
    }
    ~ScopedDevice() { if (changed) (void)cudaSetDevice(previous); }
};

__global__ void mark_solver_candidates(uint32_t const* hashes, size_t n, uint32_t const* mask,
                                       unsigned shift, uint32_t* flags, uint32_t* counts)
{
    constexpr unsigned words_per_group = solver_filter_threads / 32;
    __shared__ uint32_t word_counts[words_per_group];
    auto const index = blockIdx.x * solver_filter_threads + threadIdx.x;
    bool matched = false;
    if (index < n) {
        auto const bit = hashes[index] >> shift;
        matched = ((mask[bit >> 5] >> (bit & 31)) & 1u) != 0;
    }
    uint32_t const word = __ballot_sync(0xffffffffu, matched);
    if ((threadIdx.x & 31) == 0) {
        flags[index / 32] = word;
        word_counts[threadIdx.x / 32] = __popc(word);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t count = 0;
        for (unsigned i = 0; i < words_per_group; ++i) count += word_counts[i];
        counts[blockIdx.x] = count;
    }
}

__global__ void gather_solver_candidates(uint32_t const* hashes, uint32_t begin, uint32_t const* flags,
                                         uint32_t const* offsets, size_t words,
                                         uint32_t* out_xs, uint32_t* out_hashes)
{
    constexpr unsigned words_per_group = solver_filter_threads / 32;
    auto const word = blockIdx.x * solver_filter_threads + threadIdx.x;
    if (word >= words) return;
    uint32_t bits = flags[word];
    if (!bits) return;
    auto const group = word / words_per_group;
    uint32_t out = offsets[group];
    for (unsigned i = group * words_per_group; i < word; ++i) out += __popc(flags[i]);
    while (bits) {
        auto const x = word * 32 + unsigned(__ffs(int(bits)) - 1);
        out_xs[out] = begin + x;
        out_hashes[out++] = hashes[x];
        bits &= bits - 1;
    }
}

} // namespace

struct GpuSolverFilter::Impl {
    int device_id;
    cudaStream_t stream{};
    SolverFilterWorkspace workspace;

    explicit Impl(int id) : device_id(id)
    {
        ScopedDevice bind(id);
        initialize_aes_tables();
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA solver stream");
    }
    ~Impl()
    {
        try {
            ScopedDevice bind(device_id);
            release(workspace.cache, workspace.cache_request);
            release(workspace.scratch, workspace.scratch_words);
            check_cuda(cudaStreamDestroy(stream), "release CUDA solver stream");
        } catch (std::exception const& e) {
            std::fprintf(stderr, "CUDA solver cleanup failed: %s\n", e.what());
        }
    }

    void release(uint32_t* ptr, size_t words)
    {
        if (ptr) release_gpu_memory("GPU solver buffer", words * sizeof(*ptr), &GpuCleanupCharges::device,
                                    [&] { check_cuda(cudaFree(ptr), "release CUDA solver buffer"); });
    }
    uint32_t* allocate(size_t words)
    {
        uint32_t* ptr = nullptr;
        check_cuda(cudaMalloc(&ptr, words * sizeof(*ptr)), "allocate CUDA solver scratch");
        return ptr;
    }
    uint32_t* try_cache(size_t words)
    {
        size_t free = 0, total = 0;
        check_cuda(cudaMemGetInfo(&free, &total), "query CUDA solver memory");
        if (words * sizeof(uint32_t) > free / 2) return nullptr;
        uint32_t* ptr = nullptr;
        auto const result = cudaMalloc(&ptr, words * sizeof(*ptr));
        if (result == cudaErrorMemoryAllocation) { (void)cudaGetLastError(); return nullptr; }
        check_cuda(result, "allocate CUDA solver hash cache");
        return ptr;
    }
    void upload(uint32_t* dst, uint32_t const* src, size_t words)
    {
        check_cuda(cudaMemcpyAsync(dst, src, words * sizeof(*src), cudaMemcpyHostToDevice, stream),
                   "upload CUDA solver input");
        check_cuda(cudaStreamSynchronize(stream), "finish CUDA solver upload");
    }
    void download(uint32_t* dst, uint32_t const* src, size_t words)
    {
        check_cuda(cudaMemcpyAsync(dst, src, words * sizeof(*src), cudaMemcpyDeviceToHost, stream),
                   "download CUDA solver output");
        check_cuda(cudaStreamSynchronize(stream), "finish CUDA solver filter");
    }
    void generate(std::span<uint8_t const, 32> id, unsigned k, uint64_t begin, uint64_t end,
                  uint32_t* hashes, uint32_t* xs)
    {
        check_cuda(launch_xs_gen_range(id.data(), int(k), false, begin, end, hashes, xs, stream),
                   "generate CUDA solver hashes");
    }
    void mark(uint32_t const* hashes, size_t n, uint32_t const* mask, unsigned shift,
              uint32_t* flags, uint32_t* counts, size_t groups)
    {
        mark_solver_candidates<<<unsigned(groups), solver_filter_threads, 0, stream>>>(hashes, n, mask, shift, flags, counts);
        check_cuda(cudaGetLastError(), "mark CUDA solver candidates");
    }
    void gather(uint32_t const* hashes, uint32_t begin, uint32_t const* flags, uint32_t const* offsets,
                size_t groups, uint32_t* out_xs, uint32_t* out_hashes)
    {
        auto const words = groups * (solver_filter_threads / 32);
        unsigned const blocks = unsigned((words + solver_filter_threads - 1) / solver_filter_threads);
        gather_solver_candidates<<<blocks, solver_filter_threads, 0, stream>>>(hashes, begin, flags, offsets,
                                                                               words, out_xs, out_hashes);
        check_cuda(cudaGetLastError(), "gather CUDA solver candidates");
    }
};

GpuSolverFilter::GpuSolverFilter(int device_id) : impl_(std::make_unique<Impl>(device_id)) {}
GpuSolverFilter::~GpuSolverFilter() = default;

void GpuSolverFilter::filter(std::span<uint8_t const, 32> plot_id, unsigned k, unsigned bitmask_shift,
                             std::span<uint32_t const> bitmask, uint64_t begin, uint64_t end,
                             std::vector<uint32_t>& xs, std::vector<uint32_t>& hashes)
{
    ScopedDevice bind(impl_->device_id);
    try {
        impl_->workspace.filter(*impl_, plot_id, k, bitmask_shift, bitmask, begin, end, xs, hashes);
    } catch (...) {
        (void)cudaStreamSynchronize(impl_->stream);
        throw;
    }
}

} // namespace pos2gpu
