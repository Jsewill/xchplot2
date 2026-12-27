#include "host/GroupGpuPacked.hpp"
#include "gpu/CudaError.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace group_grow::detail {
namespace {
__global__ void validate_fragments(uint64_t const* source, uint64_t count, unsigned width, uint64_t end,
    uint64_t maximum_delta, uint64_t chunks, uint32_t* boundaries, PackedMemberValidation* summaries)
{
    __shared__ uint64_t counts[packed_threads];
    __shared__ uint32_t flags[packed_threads];
    unsigned const lane = threadIdx.x;
    uint64_t const first = uint64_t(blockIdx.x) * packed_values_per_group;
    uint64_t const group_end = count < first + packed_values_per_group ? count : first + packed_values_per_group;
    PackedMemberValidation validation{};
    auto set_boundary = [=](uint64_t chunk, uint32_t offset) {
        atomicExch(boundaries + chunk, offset);
    };
    for (uint64_t index = first + lane; index < group_end; index += packed_threads)
    {
        uint64_t const value = source[index];
        ++validation.checked_count;
        if (value >= end) validation.flags |= PackedMemberValidation::out_of_range;
        uint64_t const previous = index ? source[index - 1] : 0;
        if (index && value < previous) validation.flags |= PackedMemberValidation::unsorted;
        uint64_t const chunk = value >> width, previous_chunk = previous >> width;
        if (index && value >= previous && chunk == previous_chunk && value - previous >= maximum_delta)
            validation.flags |= PackedMemberValidation::wide_delta;
        // Each ordered chunk transition has one writer, even across
        // workgroups. Invalid inputs are reported without indexing
        // their out-of-range chunks into the admitted boundary array.
        if (value < end)
        {
            if (!index)
                for (uint64_t next = 0; next <= chunk; ++next) set_boundary(next, 0);
            else if (previous < end && value >= previous && chunk > previous_chunk)
                for (uint64_t next = previous_chunk + 1; next <= chunk; ++next)
                    set_boundary(next, uint32_t(index));
            if (index + 1 == count)
                for (uint64_t next = chunk + 1; next <= chunks; ++next) set_boundary(next, uint32_t(count));
        }
    }
    counts[lane] = validation.checked_count;
    flags[lane] = validation.flags;
    __syncthreads();
    for (unsigned stride = packed_threads / 2; stride; stride /= 2) {
        if (lane < stride) {
            counts[lane] += counts[lane + stride];
            flags[lane] |= flags[lane + stride];
        }
        __syncthreads();
    }
    if (!lane) summaries[blockIdx.x] = {counts[0], flags[0]};
}

__global__ void pack_words(uint64_t const* source, uint64_t count, unsigned width,
    uint64_t mask, uint64_t word_offset, uint64_t words, uint64_t* destination)
{
    uint64_t const output = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (output >= words) return;
    uint64_t const bit = (word_offset + output) * 64;
    uint64_t index = bit / width;
    unsigned const shift = unsigned(bit % width);
    uint64_t word = (source[index] & mask) >> shift;
    unsigned used = width - shift;
    while (used < 64 && ++index < count)
    {
        word |= (source[index] & mask) << used;
        used += width;
    }
    destination[output] = word;
}
} // namespace

void launch_validate_packed_fragments(int k, uint64_t const* source, uint64_t count, uint64_t* scratch, void* stream)
{
    PackedTransferLayout const layout(k, count);
    auto cuda_stream = static_cast<cudaStream_t>(stream);
    pos2gpu::check_cuda(cudaMemsetAsync(scratch, 0, layout.metadata_words * sizeof(uint64_t), cuda_stream),
        "clear compact fragment validation");
    if (!count) return;
    validate_fragments<<<unsigned(layout.validation_groups), packed_threads, 0, cuda_stream>>>(source, count,
        unsigned(k) + packed_chunk_bits, 1ull << (2 * k), uint64_t(72 - k) * (178ull << (k - 8)), layout.boundary_count - 1,
        reinterpret_cast<uint32_t*>(scratch), reinterpret_cast<PackedMemberValidation*>(scratch + layout.boundary_words));
    pos2gpu::check_cuda(cudaGetLastError(), "validate compact fragments");
}

void launch_pack_fragment_words(int k, uint64_t const* source, uint64_t count, uint64_t word_offset,
                                uint64_t words, uint64_t* destination, void* stream)
{
    PackedTransferLayout const layout(k, count);
    if (!words || word_offset > layout.payload_words || words > layout.payload_words - word_offset)
        throw std::invalid_argument("GPU compact payload tile exceeds the fragment count");
    unsigned const width = unsigned(k) + packed_chunk_bits;
    pack_words<<<unsigned((words + packed_threads - 1) / packed_threads), packed_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        source, count, width, (1ull << width) - 1, word_offset, words, destination);
    pos2gpu::check_cuda(cudaGetLastError(), "pack compact fragment words");
}
} // namespace group_grow::detail
