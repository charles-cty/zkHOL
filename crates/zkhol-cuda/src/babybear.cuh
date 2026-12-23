#pragma once
#include <stdint.h>

namespace zkhol {

static constexpr uint32_t BB_P = 0x78000001u;
static constexpr uint64_t BB_P64 = 0x78000001ull;
static constexpr uint32_t BB_MONTY_NEG_INV = 0x77ffffffu;
static constexpr uint32_t BB_MONTY_R2 = 0x45dddde3u; // (2^32 mod P)^2 mod P

__host__ __device__ __forceinline__ uint32_t bb_add(uint32_t a, uint32_t b) {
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

__host__ __device__ __forceinline__ uint32_t bb_mul(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
    // Barrett reduction for canonical inputs. With h=floor(ab/2^30)
    // and m=floor(2^62/P), ab/P - h*m/2^32 is nonnegative and below
    // 2^30/P + (P^2/2^62)*frac(2^62/P) < 0.881. Thus the residual
    // fits in one word and needs at most one subtraction.
    constexpr uint32_t m = (1ull << 62) / BB_P64;
    const uint64_t prod = static_cast<uint64_t>(a) * b;
    const uint32_t q = __umulhi(static_cast<uint32_t>(prod >> 30), m);
    const uint32_t r = static_cast<uint32_t>(prod) - q * BB_P;
    return r >= BB_P ? r - BB_P : r;
#else
    return static_cast<uint64_t>(a) * b % BB_P64;
#endif
}

// The sponge stays in Montgomery form between absorption and squeezing.
__device__ __forceinline__ uint32_t bb_to_monty(uint32_t x) {
    return bb_monty_mul(x, BB_MONTY_R2);
}

__device__ __forceinline__ uint32_t bb_monty_sbox7(uint32_t x) {
    uint32_t x2 = bb_monty_mul(x, x);
    uint32_t x3 = bb_monty_mul(x2, x);
    uint32_t x4 = bb_monty_mul(x2, x2);
    return bb_monty_mul(x3, x4);
}

} // namespace zkhol
