#pragma once

#include "gpu/CompactMatchIndex.hpp"
#include "gpu/XsKernel.cuh"
#include "host/PlotParameters.hpp"
#include "host/PoolSizing.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace pos2gpu {

struct T1MatchParams;

// Share the candidate queue across twelve warps on the compact k28
// path. Use the same width for launch bounds and the left-row grid.
template<class Offset>
inline constexpr unsigned match_threads = std::is_same_v<Offset, uint16_t> ? 384 : 256;

template<class Offset>
inline constexpr bool exact_match_offsets =
    std::is_same_v<Offset, uint32_t> || std::is_same_v<Offset, uint16_t>;

__host__ __device__ inline uint32_t matching_section(uint32_t section, int bits)
{
    uint32_t const mask = (1u << bits) - 1;
    uint32_t const rotated = ((section << 1) | (section >> (bits - 1))) & mask;
    uint32_t const next = (rotated + 1) & mask;
    return ((next >> 1) | (next << (bits - 1))) & mask;
}

template<class Params>
bool valid_match_params(Params const& p)
{
    return supported_plot_parameters(p.k, p.strength) &&
           p.num_section_bits == 2 &&
           p.num_match_key_bits == (std::is_same_v<Params, T1MatchParams> ? 2 : p.strength) &&
           p.num_match_target_bits == p.k - p.num_section_bits - p.num_match_key_bits &&
           p.fine_bits >= 0 && p.fine_bits <= p.num_match_target_bits;
}

template<class Params>
uint32_t match_buckets(Params const& p)
{
    return 1u << (p.num_section_bits + p.num_match_key_bits);
}

__device__ inline uint32_t match_info(XsCandidateGpu const& row) { return row.match_info; }
__device__ inline uint32_t match_info(uint32_t key) { return key; }

// Both coarse and fine offsets are lower bounds in the same sorted
// stream. A search for the next prefix also terminates the previous one.
template<class Row>
__global__ void compute_match_offsets(Row const* sorted, uint64_t total, int shift,
                                      uint32_t count, uint64_t* offsets)
{
    uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > count) return;
    uint64_t lo = 0, hi = total;
    while (lo < hi) {
        uint64_t const mid = lo + ((hi - lo) >> 1);
        if ((match_info(sorted[mid]) >> shift) < i) lo = mid + 1;
        else hi = mid;
    }
    offsets[i] = lo;
}

template<class Params, class Row>
cudaError_t prepare_match_index(Params const& p, Row const* sorted, uint64_t total,
                                uint64_t* out_count, void* storage, size_t* bytes, cudaStream_t stream)
{
    if (!bytes || !valid_match_params(p) || (p.exact_index && total > UINT32_MAX))
        return cudaErrorInvalidValue;
    uint32_t const buckets = match_buckets(p);
    size_t const needed = p.exact_index ? exact_match_index_bytes(p.k, buckets)
                                        : match_index_bytes(buckets, p.fine_bits);
    if (!storage) {
        *bytes = needed;
        return cudaSuccess;
    }
    if (*bytes < needed || !sorted || !out_count) return cudaErrorInvalidValue;

    auto* offsets = static_cast<uint64_t*>(storage);
    compute_match_offsets<<<buckets / 256 + 1, 256, 0, stream>>>(
        sorted, total, p.num_match_target_bits, buckets, offsets);
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    if (!p.exact_index) {
        uint32_t const count = buckets << p.fine_bits;
        compute_match_offsets<<<count / 256 + 1, 256, 0, stream>>>(
            sorted, total, p.num_match_target_bits - p.fine_bits, count, offsets + buckets + 1);
        if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    }
    return cudaMemsetAsync(out_count, 0, sizeof(uint64_t), stream);
}

// Each row owns the targets strictly after its predecessor and through
// its own key. Duplicates own an empty interval. The extra row writes the
// trailing gap and end offset, including when the entire range is empty.
template<class Row, class Word>
__global__ void index_targets(Row const* sorted, uint64_t row_start, uint64_t const* offsets,
                              uint32_t bucket, uint32_t count, int target_bits, Word* index)
{
    uint64_t const lo = offsets[bucket], hi = offsets[bucket + count];
    uint32_t const base = bucket << target_bits;
    uint32_t const targets = count << target_bits;
    for (uint64_t j = lo + blockIdx.x * blockDim.x + threadIdx.x; j <= hi; j += gridDim.x * blockDim.x) {
        uint32_t const first = j == lo ? 0 : match_info(sorted[j - row_start - 1]) - base + 1;
        uint32_t const last = j == hi ? targets : match_info(sorted[j - row_start]) - base;
        for (uint32_t i = first; i <= last; ++i) {
            if constexpr (std::is_same_v<Word, uint16_t>) {
                compact_match_index::store(index, targets + 1, i, uint32_t(j), uint32_t(lo),
                                           compact_match_index::needs_full_width(hi));
            } else {
                index[i] = static_cast<uint32_t>(j);
            }
        }
    }
}

// T2 and T3 share the index kernels for 32-bit rows, instantiated in T2Kernel.cu.
extern template __global__ void compute_match_offsets(uint32_t const*, uint64_t, int, uint32_t, uint64_t*);
extern template __global__ void index_targets(uint32_t const*, uint64_t, uint64_t const*, uint32_t, uint32_t, int, uint32_t*);
extern template __global__ void index_targets(uint32_t const*, uint64_t, uint64_t const*, uint32_t, uint32_t, int, uint16_t*);

// The coarse table stays live for the entire plot phase. The remaining
// storage holds either a global prefix index or a batch of exact offsets.
// Batches must stay within one section so their right buckets are adjacent.
template<class Params, class Row, class Launch>
cudaError_t launch_match_batches(Params const& p, Row const* sorted, uint64_t row_start,
                                 void* storage, uint32_t begin, uint32_t end,
                                 cudaStream_t stream, Launch launch, bool reuse_targets = false)
{
    if (!storage || !valid_match_params(p) || end > match_buckets(p)) return cudaErrorInvalidValue;
    if (begin >= end) return cudaSuccess;
    auto* offsets = static_cast<uint64_t*>(storage);
    auto* index = offsets + match_buckets(p) + 1;
    auto dispatch = [&]<class Offset>(Offset* rows, uint32_t first, uint32_t last) {
        constexpr unsigned threads = match_threads<Offset>;
        unsigned const blocks = (match_left_rows(p) + threads - 1) / threads;
        unsigned const y = std::min(last - first, 65535u);
        launch(dim3(blocks, y, (last - first + y - 1) / y), threads, offsets, rows, first, last);
    };
    if (!p.exact_index) {
        dispatch(index, begin, end);
        return cudaGetLastError();
    }

    uint32_t const keys = 1u << p.num_match_key_bits;
    auto* exact = reinterpret_cast<uint32_t*>(index);
    while (begin < end) {
        uint32_t const section = begin / keys;
        uint32_t const right = matching_section(section, p.num_section_bits) * keys + begin % keys;
        uint32_t const count = std::min({end - begin, keys / 4, keys - begin % keys});
        auto run = [&](auto* targets) -> cudaError_t {
            if (!reuse_targets || count != end - begin) {
                unsigned const groups = (count << p.num_match_target_bits) / 256 + 1;
                index_targets<<<groups, 256, 0, stream>>>(
                    sorted, row_start, offsets, right, count, p.num_match_target_bits, targets);
                if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
            }
            dispatch(targets, begin, begin + count);
            return cudaGetLastError();
        };

        // For k28 strength 2, one bucket fills the exact directory. Keep
        // the representation stable when later launches reuse that bucket.
        bool const compact = p.k == 28 && p.strength == 2 && count == 1;
        auto const err = compact ? run(reinterpret_cast<uint16_t*>(index)) : run(exact);
        if (err != cudaSuccess) return err;
        reuse_targets = false;
        begin += count;
    }
    return cudaSuccess;
}

// Return slice-local rows. Lower-memory tiers can search just the prefix
// range, without allocating the exact table or losing repeated keys.
template<class Offset, class Row, class Visit>
__device__ __forceinline__ void visit_matches(
    Offset const* index, uint64_t const* offsets, Row const* sorted, uint64_t row_start, uint32_t right_bucket,
    int target_bits, int fine_bits, uint32_t target, Visit visit)
{
    if constexpr (std::is_same_v<Offset, uint16_t>) {
        uint32_t const stride = (1u << target_bits) + 1;
        uint32_t const base = uint32_t(offsets[right_bucket]);
        bool const wide = compact_match_index::needs_full_width(offsets[right_bucket + 1]);
        uint32_t const first = compact_match_index::load(index, stride, target, base, wide);
        uint32_t const last = compact_match_index::load(index, stride, target + 1, base, wide);
        for (uint32_t r = first; r < last; ++r) visit(r - row_start);
    } else if constexpr (std::is_same_v<Offset, uint32_t>) {
        uint32_t const i = (blockIdx.y << target_bits) | target;
        uint32_t const end = index[i + 1];
        for (uint32_t r = index[i]; r < end; ++r) visit(r - row_start);
    } else {
        uint32_t const i = (right_bucket << fine_bits) | (target >> (target_bits - fine_bits));
        uint64_t lo = index[i] - row_start;
        uint64_t const end = index[i + 1] - row_start;
        uint64_t hi = end;
        uint32_t const key = (right_bucket << target_bits) | target;
        while (lo < hi) {
            uint64_t const mid = lo + ((hi - lo) >> 1);
            if (match_info(sorted[mid]) < key) lo = mid + 1;
            else hi = mid;
        }
        for (uint64_t r = lo; r < end && match_info(sorted[r]) == key; ++r) visit(r);
    }
}

} // namespace pos2gpu
