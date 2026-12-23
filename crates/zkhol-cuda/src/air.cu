#include "rows.cuh"

// Uniform, compile-time indexed arguments use the kernel parameter cache.
// Generate only the powers referenced by this chip and this phase.
template <int B, int L> struct Powers {
    Ext beta[B], lambda[L];
};

template <int B, int L> static Powers<B, L> make_powers(const Rows& r) {
    static_assert(sizeof(Rows) + sizeof(Powers<B, L>) <= 4096, "portable kernel parameter limit");
    Powers<B, L> p;
    p.beta[0] = r.beta;
    p.lambda[0] = r.lambda;
    for (int i = 1; i < B; ++i)
        p.beta[i] = mul(p.beta[i - 1], r.beta);
    for (int i = 1; i < L; ++i)
        p.lambda[i] = mul(p.lambda[i - 1], r.lambda);
    return p;
}

// The three denominators share a single inverse on the coset.
// Preserve the field's inverse-of-zero behavior for arbitrary input points.
struct Denominators {
    U zh, first, last;
};

__device__ static __noinline__ Denominators denominators(U x, U domain, U last) {
    U a = sub(power(x, domain), 1);
    U b = sub(x, 1);
    U c = sub(x, last);
    U ab = mul(a, b);
    U product = mul(ab, c);
    if (!product)
        return {inverse(a), inverse(b), inverse(c)};
    U inv = inverse(product);
    U inv_ab = mul(inv, c);
    return {mul(inv_ab, b), mul(inv_ab, a), mul(inv, ab)};
}

#include "air.cuh"
