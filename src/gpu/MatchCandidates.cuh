#pragma once

#include <cuda_runtime.h>

namespace pos2gpu {

// One block shares the expensive pairing work from its independently searched rows.
template<class Word>
struct MatchCandidates {
    static constexpr unsigned capacity = 512;
    struct Pair { Word left, right; };
    Pair pairs[capacity];
    unsigned count;

    template<class Emit>
    __device__ void add(Word left, Word right, bool& full, Emit emit)
    {
        if (!full) {
            unsigned const slot = atomicAdd(&count, 1u);
            if (slot < capacity) {
                pairs[slot] = {left, right};
                return;
            }
            full = true; // Each lane makes at most one unsuccessful reservation.
        }
        emit(left, right);
    }

    template<class Emit>
    __device__ void drain(Emit emit) const
    {
        __syncthreads();
        unsigned const n = min(count, capacity);
        for (unsigned i = threadIdx.x; i < n; i += blockDim.x)
            emit(pairs[i].left, pairs[i].right);
    }
};

} // namespace pos2gpu
