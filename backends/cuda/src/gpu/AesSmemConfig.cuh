// AesSmemConfig.cuh — compile-time selection between the 4-table shared-
// memory AES round (ttable4, 4 KB/block) and Tezcan's bank-replicated
// single-T0 + __byte_perm variant (tezcan16, 16 KB/block).
//
// CMake option XCHPLOT2_AES_ROUND={auto,ttable4,tezcan16}:
//   ttable4   → XCHPLOT2_AES_FORCE_TTABLE4
//   tezcan16  → XCHPLOT2_AES_FORCE_TEZCAN16
//   auto      → tezcan16 on sm_86 and for Xs and exact matching on sm_89,
//               and for exact matching on sm_120. Use ttable4 otherwise.
//
// Xs opts in for the entire translation unit. Matching selects the
// shared-memory layout separately for its two kernel instantiations.
//
// Macros for kernel smem sites:
//   XCHPLOT2_AES_SMEM_DECL(name)  — __shared__ table storage
//   XCHPLOT2_AES_SMEM_LOAD(name)  — populate from constant memory

#pragma once

#if defined(XCHPLOT2_AES_FORCE_TEZCAN16)
#  define XCHPLOT2_AES_SMEM_TEZCAN 1
#elif defined(XCHPLOT2_AES_FORCE_TTABLE4)
#  undef XCHPLOT2_AES_SMEM_TEZCAN
#elif defined(XCHPLOT2_AES_TEZCAN_KERNEL)
#  if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
#    define XCHPLOT2_AES_SMEM_TEZCAN 1
#  endif
#endif

#ifndef XCHPLOT2_AES_TEZCAN_BANK
#  define XCHPLOT2_AES_TEZCAN_BANK 16
#endif

#if defined(XCHPLOT2_AES_SMEM_TEZCAN)
#  define XCHPLOT2_AES_SMEM_DECL(name) \
      __shared__ uint32_t name[256 * XCHPLOT2_AES_TEZCAN_BANK]
#  define XCHPLOT2_AES_SMEM_LOAD(name) \
      ::pos2gpu::load_aes_t0_smem_rep<XCHPLOT2_AES_TEZCAN_BANK>(name)
#else
#  define XCHPLOT2_AES_SMEM_DECL(name) \
      __shared__ uint32_t name[4 * 256]
#  define XCHPLOT2_AES_SMEM_LOAD(name) \
      ::pos2gpu::load_aes_tables_smem(name)
#endif

// A full target directory removes the random binary-search loads. With
// that traffic gone, the replicated layout improves exact matching on
// sm_89 and sm_120. Keep the smaller tables for prefix searches.
namespace pos2gpu {
template<bool Exact>
constexpr int match_aes_banks =
#if defined(XCHPLOT2_AES_SMEM_TEZCAN)
    XCHPLOT2_AES_TEZCAN_BANK;
#elif !defined(XCHPLOT2_AES_FORCE_TTABLE4) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
    XCHPLOT2_AES_TEZCAN_BANK;
#elif !defined(XCHPLOT2_AES_FORCE_TTABLE4) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    Exact ? XCHPLOT2_AES_TEZCAN_BANK : 0;
#else
    0;
#endif
} // namespace pos2gpu
