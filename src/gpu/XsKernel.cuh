// XsKernel.cuh — generate and sort the Xs_Candidate array, the input to
// Table1Constructor. Bit-exact with pos2-chip's XsConstructor::construct.
//
// Layout: Xs_Candidate is { uint32_t match_info; uint32_t x; } — see
// pos2-chip/src/plot/TableConstructorGeneric.hpp:496. We mirror that
// layout here so a host-side reinterpret_cast to the pos2-chip type is
// safe without an explicit conversion.

#pragma once

#include "gpu/AesHashGpu.cuh"
#include "gpu/XsCandidateGpu.hpp"

#include "gpu/CudaHalfShim.hpp"
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace pos2gpu {

// Generate Xs_Candidate[2^k], sorted by match_info (low k bits, stable).
//
//   plot_id_bytes  : 32 bytes
//   k              : even, 18..28
//   testnet        : must be false; PoS2 1.0 rejects the obsolete hash mode
//   d_out          : device buffer of at least (1ULL << k) XsCandidateGpu
//   d_temp_storage : device scratch; pass nullptr first to query size
//   temp_bytes     : in/out — when d_temp_storage is null, set to required size
//   split_keys_a   : optional device pointer of at least total*sizeof(uint32_t)
//                    bytes. When non-null, the sort's keys_a slot is placed
//                    there instead of inside d_temp_storage, and *temp_bytes
//                    correspondingly shrinks by total*u32 (plus alignment).
//                    Only its presence matters when querying the required size.
//
// Returns cudaSuccess on launch success. The sort is asynchronous on the
// stream — synchronize before reading d_out on the host.
void launch_construct_xs(
    uint8_t const* plot_id_bytes,
    int k,
    bool testnet,
    XsCandidateGpu* d_out,
    void* d_temp_storage,
    size_t* temp_bytes,
    sycl::queue& q,
    void* split_keys_a = nullptr);

// Optional callback fired between the gen kernel and the sort, useful for
// per-stage cudaEvent timing. Pass nullptr to skip.
void launch_construct_xs_profiled(
    uint8_t const* plot_id_bytes,
    int k,
    bool testnet,
    XsCandidateGpu* d_out,
    void* d_temp_storage,
    size_t* temp_bytes,
    cudaEvent_t after_gen,    // nullable; recorded after gen kernel queued
    cudaEvent_t after_sort,   // nullable; recorded after sort queued
    sycl::queue& q,
    void* split_keys_a = nullptr);

// The pool already owns the four radix columns and scratch. Packing may
// overwrite the input columns after the sort has materialized both outputs.
void launch_construct_xs_columns(
    uint8_t const* plot_id, int k, XsCandidateGpu* out,
    uint32_t* keys_in, uint32_t* keys_out, uint32_t* vals_in, uint32_t* vals_out,
    void* scratch, size_t scratch_bytes, sycl::queue& q);

} // namespace pos2gpu
