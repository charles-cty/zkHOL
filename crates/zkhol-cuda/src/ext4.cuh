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

__device__ inline U inverse(U x) { return power(x, BB_P - 2); }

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

// Limit instruction growth in the generated per-chip kernels.
__host__ __device__ static __noinline__ Ext mul(Ext x, Ext y) {
    return {add(mul(x.a, y.a), mul(11, add(add(mul(x.b, y.d), mul(x.c, y.c)), mul(x.d, y.b)))),
            add(add(mul(x.a, y.b), mul(x.b, y.a)), mul(11, add(mul(x.c, y.d), mul(x.d, y.c)))),
            add(add(mul(x.a, y.c), mul(x.b, y.b)), add(mul(x.c, y.a), mul(11, mul(x.d, y.d)))),
            add(add(mul(x.a, y.d), mul(x.b, y.c)), add(mul(x.c, y.b), mul(x.d, y.a)))};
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
