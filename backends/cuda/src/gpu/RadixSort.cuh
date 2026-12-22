#pragma once

#include <cuda_runtime.h>
#include <cub/util_type.cuh>
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// All producers query and execute the same CUB specializations. A null
// scratch pointer queries the required bytes. Double buffers retain CUB's
// choice of output buffer. No call waits for the stream.
template<class Key, class Value>
cudaError_t radix_sort_pairs(void* scratch, size_t& bytes, cub::DoubleBuffer<Key>& keys,
                             cub::DoubleBuffer<Value>& values, uint64_t count,
                             int begin, int end, cudaStream_t stream = nullptr);

template<class Key>
cudaError_t radix_sort_pairs(void* scratch, size_t& bytes, Key* keys, Key* sorted_keys,
                             uint64_t* values, uint64_t* sorted_values, uint64_t count,
                             int begin, int end, cudaStream_t stream);

cudaError_t radix_sort_keys(void* scratch, size_t& bytes, cub::DoubleBuffer<uint64_t>& keys,
                            uint64_t count, int begin, int end, cudaStream_t stream);

} // namespace pos2gpu
