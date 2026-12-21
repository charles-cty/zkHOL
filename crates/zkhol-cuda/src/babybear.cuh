#pragma once
#include <stdint.h>

namespace zkhol {

static constexpr uint32_t BB_P = 0x78000001u;
static constexpr uint64_t BB_P64 = 0x78000001ull;
static constexpr uint32_t BB_MONTY_NEG_INV = 0x77ffffffu;
static constexpr uint32_t BB_MONTY_R2 = 0x45dddde3u; // (2^32 mod P)^2 mod P

__device__ __forceinline__ uint32_t bb_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= BB_P) ? (s - BB_P) : s;
}

__device__ __forceinline__ uint32_t bb_sub(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (a + BB_P - b);
}

__device__ __forceinline__ uint32_t bb_monty_mul(uint32_t a, uint32_t b) {
    uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    uint32_t t = static_cast<uint32_t>(prod) * BB_MONTY_NEG_INV;
    uint32_t u = static_cast<uint32_t>((prod + static_cast<uint64_t>(t) * BB_P64) >> 32);
    return (u >= BB_P) ? (u - BB_P) : u;
}

__device__ __forceinline__ uint32_t bb_mul(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % BB_P64);
}

__device__ __forceinline__ uint32_t bb_sbox7(uint32_t x) {
    uint32_t x2 = bb_mul(x, x);
    uint32_t x3 = bb_mul(x2, x);
    uint32_t x4 = bb_mul(x2, x2);
    return bb_mul(x3, x4);
}

} // namespace zkhol
