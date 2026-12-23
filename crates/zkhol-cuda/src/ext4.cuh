#pragma once
#include "babybear.cuh"

namespace zkhol {
using U = uint32_t;

__device__ inline U power(U x, U n) {
    U result = 1;
    for (; n; n >>= 1) {
        if (n & 1)
            result = bb_mul(result, x);
        x = bb_mul(x, x);
    }
    return result;
}

// P - 2 has the bit pattern 1110 followed by nine groups of 111.
// Start at x^14. Each iteration appends three ones. Zero maps to zero.
__device__ inline U inverse(U x) {
    static_assert(BB_P - 2 == (15u << 27) - 1, "BabyBear inverse exponent");
    U x3 = bb_mul(bb_mul(x, x), x);
    U x7 = bb_mul(bb_mul(x3, x3), x);
    U acc = bb_mul(x7, x7);
#pragma unroll 1
    for (int i = 0; i < 9; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            acc = bb_mul(acc, acc);
        acc = bb_mul(acc, x7);
    }
    return acc;
}

// Canonical coordinates in F_p[X]/(X^4 - 11), in Rust Ext4 order.
struct Ext {
    U a, b, c, d;

    __device__ bool zero() const { return (a | b | c | d) == 0; }
    __device__ void store(U *dst, size_t stride) const {
        dst[0] = a;
        dst[stride] = b;
        dst[2 * stride] = c;
        dst[3 * stride] = d;
    }
};
static_assert(sizeof(Ext) == 4 * sizeof(U), "Ext4 ABI");

__device__ inline Ext ext(U x) { return {x, 0, 0, 0}; }
__device__ inline Ext ext(Ext x) { return x; }
__host__ __device__ inline U add(U x, U y) { return bb_add(x, y); }
__device__ inline U sub(U x, U y) { return bb_sub(x, y); }
__host__ __device__ inline U mul(U x, U y) { return bb_mul(x, y); }
__device__ inline Ext add(Ext x, Ext y) {
    return {add(x.a, y.a), add(x.b, y.b), add(x.c, y.c), add(x.d, y.d)};
}
__device__ inline Ext sub(Ext x, Ext y) {
    return {sub(x.a, y.a), sub(x.b, y.b), sub(x.c, y.c), sub(x.d, y.d)};
}
__device__ inline Ext add(U x, Ext y) { return add(ext(x), y); }
__device__ inline Ext add(Ext x, U y) { return add(x, ext(y)); }
__device__ inline Ext sub(U x, Ext y) { return sub(ext(x), y); }
__device__ inline Ext sub(Ext x, U y) { return sub(x, ext(y)); }
__device__ inline Ext mul(Ext x, U y) { return {mul(x.a, y), mul(x.b, y), mul(x.c, y), mul(x.d, y)}; }
__device__ inline Ext mul(U x, Ext y) { return mul(y, x); }

// Four products of canonical words fit in 64 bits because P < 2^31.
// The reciprocal rounds down, so the quotient is exact or one too small.
// The remainder is below 2P and fits in one word even when the quotient
// itself needs 33 bits. Compute the subtraction modulo 2^32.
__host__ __device__ inline U dot4(Ext x, U a, U b, U c, U d) {
    uint64_t sum = uint64_t(x.a) * a + uint64_t(x.b) * b +
                   uint64_t(x.c) * c + uint64_t(x.d) * d;
#ifdef __CUDA_ARCH__
    constexpr uint64_t reciprocal = UINT64_MAX / BB_P;
    U q = static_cast<U>(__umul64hi(sum, reciprocal));
    U r = static_cast<U>(sum) - q * BB_P;
    return min(r, r - BB_P);
#else
    return sum % BB_P;
#endif
}

// Reduce X^4 to 11 before the dot products. The three scaled words
// are shared across the wrapped terms of the convolution.
__host__ __device__ static __noinline__ Ext mul(Ext x, Ext y) {
    U b = mul(11, y.b), c = mul(11, y.c), d = mul(11, y.d);
    return {dot4(x, y.a, d, c, b), dot4(x, y.b, y.a, d, c),
            dot4(x, y.c, y.b, y.a, d), dot4(x, y.d, y.c, y.b, y.a)};
}

// The norm is zero only for zero. Map zero to zero as in Ext4::batch_inverse.
__device__ static __noinline__ Ext inverse(Ext x) {
    U n0 = sub(add(mul(x.a, x.a), mul(11, mul(x.c, x.c))), mul(22, mul(x.b, x.d)));
    U n1 = sub(sub(mul(2, mul(x.a, x.c)), mul(x.b, x.b)), mul(11, mul(x.d, x.d)));
    U den = inverse(sub(mul(n0, n0), mul(11, mul(n1, n1))));
    U m0 = mul(n0, den), m1 = sub(0, mul(n1, den));
    return {add(mul(m0, x.a), mul(11, mul(m1, x.c))), sub(0, add(mul(m0, x.b), mul(11, mul(m1, x.d)))),
            add(mul(m0, x.c), mul(m1, x.a)), sub(0, add(mul(m0, x.d), mul(m1, x.b)))};
}
} // namespace zkhol
