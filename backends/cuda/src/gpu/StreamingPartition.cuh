#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>

namespace pos2gpu {

// Sort k28 keys with their original row number using just three u32
// columns. With host_keys, copy the sorted keys there and return the
// permutation in keys. Otherwise rows contains (key, index) Xs records.
// A null scratch pointer queries the size. An oversized bin leaves
// sorted false and the original keys intact for the tiled fallback.
// With mapped keys, supply device storage for the low-bit radix passes.
cudaError_t launch_indexed_k28_sort(void* scratch, size_t& bytes, uint32_t* keys, uint64_t* rows,
                                    uint32_t* host_keys, uint32_t count, bool& sorted,
                                    cudaStream_t stream = nullptr, std::span<uint64_t> alternate = {});

} // namespace pos2gpu
