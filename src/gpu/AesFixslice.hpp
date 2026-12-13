#pragma once

#include "gpu/AesHashGpu.cuh"
#include "gpu/AesSBoxBP.cuh"

namespace pos2gpu::fixslice {

// Two independent AES states fill all 32 bits of each S-box plane. Within
// a plane, byte r holds row r, with two adjacent bits per column. After
// round R store column c of row r at (c + R*r) mod 4. This absorbs ShiftRows
// into the addressing of MixColumns. The layout repeats every four rounds.
struct Planes { uint32_t w[8]; };
struct Keys { Planes round[4]; };
struct Hashes { Result128 first, second; };

POS2_HOST_DEVICE_INLINE void exchange(uint32_t& a, uint32_t& b, uint32_t mask, int shift)
{
    auto const diff = ((a >> shift) ^ b) & mask;
    a ^= diff << shift;
    b ^= diff;
}

// Four parallel 8x8 bit transposes. The same operation unpacks the result.
POS2_HOST_DEVICE_INLINE void transpose(Planes& p)
{
    #pragma unroll
    for (int i = 0; i < 8; i += 2) exchange(p.w[i], p.w[i + 1], 0x55555555u, 1);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        if (!(i & 2)) exchange(p.w[i], p.w[i + 2], 0x33333333u, 2);
    #pragma unroll
    for (int i = 0; i < 4; ++i) exchange(p.w[i], p.w[i + 4], 0x0f0f0f0fu, 4);
}

// Expand once on the host, outside the work-item loop.
inline Keys prepare(AesHashKeys const& keys)
{
    Keys result{};
    for (int round = 1; round <= 4; ++round) {
        auto const& key = round & 1 ? keys.round_key_1 : keys.round_key_2;
        auto& p = result.round[round - 1];
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                int const index = 2 * ((col + round * row) & 3);
                // ShiftRows and MixColumns preserve a column of identical
                // bytes. Fold the S-box affine constant into each key once.
                auto const byte = (key.w[col] ^ 0x63636363u) & (0xffu << (8 * row));
                p.w[index] |= byte;
                p.w[index + 1] |= byte;
            }
        }
        transpose(p);
    }
    return result;
}

POS2_HOST_DEVICE_INLINE uint32_t rotate_right(uint32_t x, int n)
{
    return (x >> n) | (x << (32 - n));
}

// Read the same column one or two rows down. Column wrap stays within
// each byte even when the rows are skewed by different amounts.
template<int Round, int Rows>
POS2_HOST_DEVICE_INLINE uint32_t other_row(uint32_t x)
{
    constexpr int shift = 2 * ((Rows * Round) & 3);
    constexpr int distance = 8 * Rows + shift;
    if constexpr (!shift) {
        return rotate_right(x, distance);
    } else {
        constexpr uint32_t mask = (0xffu >> shift) * 0x01010101u;
        return (rotate_right(x, distance) & mask) | (rotate_right(x, distance - 8) & ~mask);
    }
}

template<int Round>
POS2_HOST_DEVICE_INLINE void aes_round(Planes& p, Planes const& key)
{
    auto& v = p.w;
    uint32_t b[8], diff[8], sum[8];
    bp_sbox_circuit(v[7], v[6], v[5], v[4], v[3], v[2], v[1], v[0],
                    b[7], b[6], b[5], b[4], b[3], b[2], b[1], b[0], 0u);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        auto const next = other_row<Round, 1>(b[j]);
        diff[j] = b[j] ^ next;
        sum[j] = key.w[j] ^ next ^ other_row<Round, 2>(diff[j]);
    }
    // MixColumns adds xtime(diff). Reduction by 0x1b feeds bit 7
    // back into planes 0, 1, 3 and 4.
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = sum[j] ^ diff[(j + 7) & 7] ^ ((j == 1 || j == 3 || j == 4) ? diff[7] : 0u);
}

// Run the same round on independent pairs before consuming its results.
// Xs has enough independent inputs to keep several pairs in registers.
template<int Round, int Count>
POS2_HOST_DEVICE_INLINE void round_batch(Planes (&states)[Count], Keys const& keys)
{
    #pragma unroll
    for (int i = 0; i < Count; ++i) aes_round<Round>(states[i], keys.round[Round - 1]);
}

template<int RoundPairs, int Count>
POS2_HOST_DEVICE_INLINE void permute(Planes (&states)[Count], Keys const& keys, int extra_rounds_bits = 0)
{
    static_assert(RoundPairs % 2 == 0);
    #pragma unroll
    for (int i = 0; i < Count; ++i) transpose(states[i]);
    #pragma unroll 1
    for (int i = 0; i < ((RoundPairs / 2) << extra_rounds_bits); ++i) {
        round_batch<1>(states, keys);
        round_batch<2>(states, keys);
        round_batch<3>(states, keys);
        round_batch<4>(states, keys);
    }
    #pragma unroll
    for (int i = 0; i < Count; ++i) transpose(states[i]);
}

template<int RoundPairs>
POS2_HOST_DEVICE_INLINE Hashes hash(Keys const& keys, uint64_t lo0, uint64_t hi0,
                                   uint64_t lo1, uint64_t hi1, int extra_rounds_bits = 0)
{
    Planes states[] = {Planes{{uint32_t(lo0), uint32_t(lo1), uint32_t(lo0 >> 32), uint32_t(lo1 >> 32),
                               uint32_t(hi0), uint32_t(hi1), uint32_t(hi0 >> 32), uint32_t(hi1 >> 32)}}};
    permute<RoundPairs>(states, keys, extra_rounds_bits);
    auto const& p = states[0];
    return {{{p.w[0], p.w[2], p.w[4], p.w[6]}}, {{p.w[1], p.w[3], p.w[5], p.w[7]}}};
}

} // namespace pos2gpu::fixslice
