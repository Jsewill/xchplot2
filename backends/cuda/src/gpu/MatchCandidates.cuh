#pragma once

#include <cuda_runtime.h>

namespace pos2gpu {

// One block shares the expensive pairing work from its independently searched rows.
template<class Word, unsigned Slots = 512>
struct MatchCandidates {
#ifdef XCHPLOT2_CUDA_AJ
    static constexpr unsigned capacity = Slots;
#else
    static constexpr unsigned capacity = 512;
#endif
    struct Pair { Word left, right; };
    Pair pairs[capacity];
    unsigned count;
#ifdef XCHPLOT2_CUDA_AJ
    unsigned holes;
    struct Lane { Pair first, second; unsigned size; };
#else
    struct Lane {};
#endif

    __device__ void reset()
    {
        if (threadIdx.x == 0) {
            count = 0;
#ifdef XCHPLOT2_CUDA_AJ
            holes = 0;
#endif
        }
    }

    template<class Emit>
    __device__ void add(Word left, Word right, bool& full, Emit emit, Lane& local)
    {
#ifdef XCHPLOT2_CUDA_AJ
        // Partial-warp blocks retain the ordinary queue for every item.
        if (!(blockDim.x & 31u) && local.size < 2u) {
            if (!local.size) local.first = {left, right};
            else local.second = {left, right};
            ++local.size;
            return;
        }
#else
        (void)local;
#endif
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
    __device__ void drain(Emit emit, Lane local)
    {
#ifdef XCHPLOT2_CUDA_AJ
        unsigned hole_slot = capacity;
        if (!(blockDim.x & 31u)) {
            constexpr unsigned warp = 0xffffffffu;
            unsigned const lane = threadIdx.x & 31u;
            unsigned const lower = (1u << lane) - 1u;
            unsigned const empty = __ballot_sync(warp, local.size == 0);
            unsigned const donors = __ballot_sync(warp, local.size == 2);
            unsigned const h = __popc(empty), d = __popc(donors);
            unsigned const moved = min(h, d);
            unsigned const rank_h = __popc(empty & lower);
            unsigned const rank_d = __popc(donors & lower);
            // A warp has either unmatched holes or surplus items, never both.
            unsigned base = 0;
            if (!lane) {
                if (h > d) base = atomicAdd(&holes, h - d);
                if (d > h) base = atomicAdd(&count, d - h);
            }
            base = __shfl_sync(warp, base, 0);
            if (moved) {
                // fns counts from one inclusive of bit zero. Every full-warp
                // lane participates, even those that discard the result.
                bool const receive = !local.size && rank_h < moved;
                int const from = receive ? int(__fns(donors, 0u, int(rank_h + 1u))) : int(lane);
                Pair const transfer{__shfl_sync(warp, local.second.left, from),
                                    __shfl_sync(warp, local.second.right, from)};
                if (receive) {
                    local.first = transfer;
                    local.size = 1;
                }
            }
            if (!local.size) hole_slot = base + (rank_h - moved);
            if (local.size == 2 && rank_d >= moved) {
                unsigned const slot = base + (rank_d - moved);
                if (slot < capacity) pairs[slot] = local.second;
                else emit(local.second.left, local.second.right);
            }
        }
#else
        (void)local;
#endif
        __syncthreads();
        unsigned const n = min(count, capacity);
#ifdef XCHPLOT2_CUDA_AJ
        if (hole_slot < n) {
            local.first = pairs[hole_slot];
            local.size = 1;
        }
        if (local.size) emit(local.first.left, local.first.right);
        unsigned const start = holes;
#else
        unsigned const start = 0;
#endif
        for (unsigned i = start + threadIdx.x; i < n; i += blockDim.x)
            emit(pairs[i].left, pairs[i].right);
    }
};

} // namespace pos2gpu
