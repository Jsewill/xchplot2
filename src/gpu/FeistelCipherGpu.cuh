// FeistelCipherGpu.cuh — device-side mirror of pos2-chip's FeistelCipher.
// Pure arithmetic, no external state. Used by T3 to encode proof fragments.
//
// Cross-reference: pos2-chip/src/pos/FeistelCipher.hpp

#pragma once

#include "gpu/PortableAttrs.hpp"
#include "pos/FeistelCipher.hpp"

#include <cstdint>

namespace pos2gpu {

struct FeistelKey {
    uint32_t k;
    FeistelCipher::FullRoundKey round_key;
};

// The SHA-256 schedule runs once per plot on the host. Kernels receive the
// twelve mixing words, exactly as extracted by the pinned CPU reference.
inline FeistelKey make_feistel_key(uint8_t const* plot_id, int k)
{
    FeistelCipher const cipher(plot_id, static_cast<uint32_t>(k));
    return {cipher.k_, cipher.round_key_};
}

// FeistelCipher validates 18 <= k <= 28 and masks each round key to k
// bits. All four rotations are shorter than k. Only the combined fragment
// needs a 64-bit word, even when the left shift discards high bits.
static_assert(FeistelCipher::K_BASE < 32);

POS2_HOST_DEVICE_INLINE uint32_t feistel_rotate_left(uint32_t value, uint32_t shift, uint32_t k)
{
    return ((value << shift) & ((1u << k) - 1)) | (value >> (k - shift));
}

struct FeistelResultGpu { uint32_t left, right; };

POS2_HOST_DEVICE_INLINE FeistelResultGpu feistel_round(
    FeistelKey const& fk, uint32_t left, uint32_t right, FeistelCipher::RoundKey round_key)
{
    uint32_t const k = fk.k;
    uint32_t const bitmask = (1u << k) - 1;
    uint32_t a = right;
    uint32_t b = round_key.b;
    uint32_t c = round_key.c;
    uint32_t d = round_key.d;

    a = (a + b) & bitmask;
    d = feistel_rotate_left(d ^ a, 16, k);
    c = (c + d) & bitmask;
    b = feistel_rotate_left(b ^ c, 12, k);

    a = (a + b) & bitmask;
    d = feistel_rotate_left(d ^ a, 8, k);
    c = (c + d) & bitmask;
    b = feistel_rotate_left(b ^ c, 7, k);

    return {right, (left ^ b) & bitmask};
}

POS2_HOST_DEVICE_INLINE uint64_t feistel_encrypt(FeistelKey const& fk, uint64_t input_value)
{
    uint32_t const k = fk.k;
    uint32_t const bitmask = (1u << k) - 1;
    uint32_t left  = static_cast<uint32_t>(input_value >> k) & bitmask;
    uint32_t right = static_cast<uint32_t>(input_value) & bitmask;
    for (uint32_t r = 0; r < FeistelCipher::ROUNDS; ++r) {
        auto const round_key = fk.round_key.round[r];
        FeistelResultGpu res = feistel_round(fk, left, right, round_key);
        left  = res.left;
        right = res.right;
    }
    return (uint64_t{left} << k) | right;
}

} // namespace pos2gpu
