#pragma once
#include <stdint.h>

namespace zkhol {

static constexpr uint32_t BB_P = 0x78000001u;
static constexpr uint64_t BB_P64 = 0x78000001ull;
static constexpr uint32_t BB_MONTY_INV = 0x88000001u;
static constexpr uint32_t BB_MONTY_R2 = 0x45dddde3u; // (2^32 mod P)^2 mod P

__host__ __device__ __forceinline__ uint32_t bb_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
#ifdef __CUDA_ARCH__
    return min(s, s - BB_P);
#else
    return (s >= BB_P) ? (s - BB_P) : s;
#endif
}

__device__ __forceinline__ uint32_t bb_sub(uint32_t a, uint32_t b) {
    return min(a - b, a - b + BB_P);
}

__device__ __forceinline__ uint32_t bb_monty_mul(uint32_t a, uint32_t b) {
    // m*P and a*b have equal low words. The exact quotient by 2^32
    // is the difference of the high words, with no borrow. It lies in
    // (-P, P) for canonical inputs, so a single correction suffices.
    uint32_t m = (a * b) * BB_MONTY_INV;
    return bb_sub(__umulhi(a, b), __umulhi(m, BB_P));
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
