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
#if __CUDA_ARCH__ >= 700
    // Volta and later can produce both words with one IMAD.WIDE.
    uint64_t product = static_cast<uint64_t>(a) * b;
    uint32_t m = static_cast<uint32_t>(product) * BB_MONTY_INV;
    return bb_sub(static_cast<uint32_t>(product >> 32), __umulhi(m, BB_P));
#else
    uint32_t m = (a * b) * BB_MONTY_INV;
    return bb_sub(__umulhi(a, b), __umulhi(m, BB_P));
#endif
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

// Signed Montgomery products can feed the next S-box multiply directly.
// For |a|, |b| <= P and signed m, |(ab - mP) / 2^32| is at most
// P^2 / 2^32 + P/2 < P. Equal low words make the high-word difference exact.
__device__ __forceinline__ int32_t bb_signed_monty(int32_t a, int32_t b) {
#if __CUDA_ARCH__ >= 700
    // Request a signed 32-by-32 product directly. Widening both inputs
    // in C++ can generate separate sign extensions and cross products.
    int64_t product;
    asm("mul.wide.s32 %0, %1, %2;" : "=l"(product) : "r"(a), "r"(b));
    uint32_t lo = static_cast<uint32_t>(product);
    int32_t hi = static_cast<int32_t>(product >> 32);
#else
    uint32_t lo = static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
    int32_t hi = __mulhi(a, b);
#endif
    int32_t m = static_cast<int32_t>(lo * BB_MONTY_INV);
    return hi - __mulhi(m, static_cast<int32_t>(BB_P));
}

// Center the sum of two canonical residues once. Only the final product
// needs a canonical representative for the following linear layer.
__device__ __forceinline__ uint32_t bb_monty_sbox7(uint32_t value, uint32_t rc) {
    int32_t x = static_cast<int32_t>(value + rc - BB_P);
    int32_t x2 = bb_signed_monty(x, x);
    int32_t x3 = bb_signed_monty(x2, x);
    int32_t x4 = bb_signed_monty(x2, x2);
    uint32_t x7 = static_cast<uint32_t>(bb_signed_monty(x3, x4));
    return min(x7, x7 + BB_P);
}

} // namespace zkhol
