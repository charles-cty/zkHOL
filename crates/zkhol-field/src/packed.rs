//! Arithmetic shared by scalar OOD checks and packed coset evaluation.
//! Each packed lane is independent. Only the register representation is in
//! Montgomery form; all loads/stores and proof objects use canonical residues.
use crate::{BabyBear, Ext4};
use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};

pub trait AirField:
    Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<Output = Self>
    + MulAssign
    + Sum
{
    fn from_base(x: BabyBear) -> Self;
    fn from_ext(x: Ext4) -> Self;
    #[inline]
    fn from_u32(x: u32) -> Self {
        Self::from_base(BabyBear::new(x))
    }
}

impl AirField for Ext4 {
    #[inline]
    fn from_base(x: BabyBear) -> Self {
        Self::from_base(x)
    }
    #[inline]
    fn from_ext(x: Ext4) -> Self {
        x
    }
}

/// Lookup expressions need only base constants. The planner evaluates
/// them directly on a trace row. AIR can use extension or packed values.
pub trait LookupValue: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    fn constant(x: u32) -> Self;
}

impl<E: AirField> LookupValue for E {
    fn constant(x: u32) -> Self {
        E::from_u32(x)
    }
}

impl LookupValue for BabyBear {
    fn constant(x: u32) -> Self {
        Self::new(x)
    }
}

/// One canonical scalar lane or one Montgomery SIMD register. Implementations
/// process the first `WIDTH` elements of slices, with `WIDTH` in 1..=16.
pub trait PackedBabyBear:
    Copy + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    const WIDTH: usize;
    fn splat(x: BabyBear) -> Self;
    /// Reuse an already checked ISA witness for constants in hot loops.
    fn broadcast(self, x: BabyBear) -> Self;
    /// Broadcast a precomputed Montgomery-form constant (`x * R mod P`),
    /// avoiding runtime `to_monty()` conversions inside hot loops.
    fn broadcast_monty(self, monty: u32) -> Self;
    fn load(xs: &[BabyBear]) -> Self;
    fn store(self, xs: &mut [BabyBear]);
    fn ext_add(a: [Self; 4], b: [Self; 4]) -> [Self; 4];
    fn ext_sub(a: [Self; 4], b: [Self; 4]) -> [Self; 4];
    fn ext_mul(a: [Self; 4], b: [Self; 4]) -> [Self; 4];
}

// One-lane fallback keeps the exact same coset traversal on portable CPUs.
impl PackedBabyBear for BabyBear {
    const WIDTH: usize = 1;
    fn splat(x: BabyBear) -> Self {
        x
    }
    fn broadcast(self, x: BabyBear) -> Self {
        x
    }
    fn broadcast_monty(self, monty: u32) -> Self {
        BabyBear::from_monty(monty)
    }
    fn load(xs: &[BabyBear]) -> Self {
        xs[0]
    }
    fn store(self, xs: &mut [BabyBear]) {
        xs[0] = self;
    }
    fn ext_add(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
        (Ext4(a) + Ext4(b)).0
    }
    fn ext_sub(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
        (Ext4(a) - Ext4(b)).0
    }
    fn ext_mul(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
        (Ext4(a) * Ext4(b)).0
    }
}

/// Four registers, one per coefficient in F_p[X]/(X^4 - 11).
#[derive(Clone, Copy)]
pub struct PackedExt4<V>(pub [V; 4]);

impl<V: PackedBabyBear> PackedExt4<V> {
    #[inline]
    pub fn base(x: V) -> Self {
        let zero = x.broadcast(BabyBear::ZERO);
        Self([x, zero, zero, zero])
    }

    #[inline]
    pub fn mul_base(self, x: V) -> Self {
        Self(self.0.map(|v| v * x))
    }

    #[inline]
    pub fn load(xs: &[Ext4]) -> Self {
        assert!(xs.len() >= V::WIDTH);
        Self(std::array::from_fn(|k| {
            let mut lane = [BabyBear::ZERO; 16];
            for j in 0..V::WIDTH {
                lane[j] = xs[j].0[k];
            }
            V::load(&lane[..V::WIDTH])
        }))
    }

    pub fn store(self, out: &mut [Ext4]) {
        assert_eq!(out.len(), V::WIDTH);
        let mut lane = [BabyBear::ZERO; 16];
        for (k, c) in self.0.into_iter().enumerate() {
            c.store(&mut lane[..V::WIDTH]);
            for (x, &v) in out.iter_mut().zip(&lane) {
                x.0[k] = v;
            }
        }
    }
}

impl<V: PackedBabyBear> AirField for PackedExt4<V> {
    #[inline]
    fn from_base(x: BabyBear) -> Self {
        Self::base(V::splat(x))
    }
    #[inline]
    fn from_ext(x: Ext4) -> Self {
        Self(x.0.map(V::splat))
    }
}
impl<V: PackedBabyBear> Add for PackedExt4<V> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(V::ext_add(self.0, rhs.0))
    }
}
impl<V: PackedBabyBear> Sub for PackedExt4<V> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(V::ext_sub(self.0, rhs.0))
    }
}
impl<V: PackedBabyBear> Mul for PackedExt4<V> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self(V::ext_mul(self.0, rhs.0))
    }
}
impl<V: PackedBabyBear> Neg for PackedExt4<V> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::from_u32(0) - self
    }
}
impl<V: PackedBabyBear> AddAssign for PackedExt4<V> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<V: PackedBabyBear> MulAssign for PackedExt4<V> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl<V: PackedBabyBear> Sum for PackedExt4<V> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::from_u32(0), |a, b| a + b)
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{Packed8, Packed16};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use crate::W;
    use crate::babybear::{MONTY_NEG_INV, MONTY_R2, P};
    use crate::simd::{self, wide};
    use std::arch::x86_64::*;

    // SAFETY invariant: the vector fields are private and the only external
    // constructors (splat/load) check the CPU. Arithmetic preserves this
    // invariant, so there is no feature test per add/sub/mul. Use whole
    // extension kernels to keep the 16 products inside one ISA boundary.
    macro_rules! packed {
        ($name:ident,$reg:ty,$n:literal,$isa:literal,$check:path,$set:ident,$load:ident,$store:ident,$add:path,$sub:path,$mul:path) => {
            #[derive(Clone, Copy)]
            #[repr(transparent)]
            pub struct $name($reg);
            impl PackedBabyBear for $name {
                const WIDTH: usize = $n;
                #[inline(always)]
                fn splat(x: BabyBear) -> Self {
                    assert!($check());
                    unsafe { Self($set(x.to_monty() as i32)) }
                }
                #[inline(always)]
                fn broadcast(self, x: BabyBear) -> Self {
                    unsafe { Self($set(x.to_monty() as i32)) }
                }
                #[inline(always)]
                fn broadcast_monty(self, monty: u32) -> Self {
                    unsafe { Self($set(monty as i32)) }
                }
                #[inline(always)]
                fn load(xs: &[BabyBear]) -> Self {
                    assert!($check() && xs.len() >= $n);
                    unsafe { Self($mul($load(xs.as_ptr().cast()), $set(MONTY_R2 as i32))) }
                }
                #[inline(always)]
                fn store(self, xs: &mut [BabyBear]) {
                    assert!(xs.len() >= $n);
                    unsafe { $store(xs.as_mut_ptr().cast(), $mul(self.0, $set(1))) }
                }
                #[inline(always)]
                fn ext_add(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
                    #[target_feature(enable=$isa)]
                    #[inline]
                    unsafe fn run(a: [$name; 4], b: [$name; 4]) -> [$name; 4] {
                        [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
                    }
                    unsafe { run(a, b) }
                }
                #[inline(always)]
                fn ext_sub(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
                    #[target_feature(enable=$isa)]
                    #[inline]
                    unsafe fn run(a: [$name; 4], b: [$name; 4]) -> [$name; 4] {
                        [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
                    }
                    unsafe { run(a, b) }
                }
                #[inline(always)]
                fn ext_mul(a: [Self; 4], b: [Self; 4]) -> [Self; 4] {
                    #[target_feature(enable=$isa)]
                    #[inline]
                    unsafe fn run(
                        [a, b, c, d]: [$name; 4],
                        [e, f, g, h]: [$name; 4],
                    ) -> [$name; 4] {
                        const W_MONTY: i32 = W.to_monty() as i32;
                        let w = $name($set(W_MONTY));
                        [
                            a * e + w * (b * h + c * g + d * f),
                            a * f + b * e + w * (c * h + d * g),
                            a * g + b * f + c * e + w * (d * h),
                            a * h + b * g + c * f + d * e,
                        ]
                    }
                    unsafe { run(a, b) }
                }
            }
            impl Add for $name {
                type Output = Self;
                #[inline(always)]
                fn add(self, b: Self) -> Self {
                    unsafe { Self($add(self.0, b.0)) }
                }
            }
            impl Sub for $name {
                type Output = Self;
                #[inline(always)]
                fn sub(self, b: Self) -> Self {
                    unsafe { Self($sub(self.0, b.0)) }
                }
            }
            impl Mul for $name {
                type Output = Self;
                #[inline(always)]
                fn mul(self, b: Self) -> Self {
                    unsafe { Self($mul(self.0, b.0)) }
                }
            }
        };
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn add8(a: __m256i, b: __m256i) -> __m256i {
        unsafe { simd::add_avx2(a, b, _mm256_set1_epi32(P as i32)) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sub8(a: __m256i, b: __m256i) -> __m256i {
        unsafe { simd::sub_avx2(a, b, _mm256_set1_epi32(P as i32)) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mul8(a: __m256i, b: __m256i) -> __m256i {
        unsafe {
            simd::monty_mul_avx2(
                a,
                b,
                _mm256_set1_epi32(P as i32),
                _mm256_set1_epi32(MONTY_NEG_INV as i32),
            )
        }
    }
    // Process even and odd words separately until the last multiply.
    // If |a|, |b| <= P and t is the signed low word of -ab/P mod 2^32,
    // |(ab + tP)/2^32| <= P^2/2^32 + P/2 < P. The next signed multiply
    // can use that word directly, including when its sign bit is set.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn sbox8(x: __m256i, rc: __m256i) -> __m256i {
        let p = _mm256_set1_epi32(P as i32);
        let mu = _mm256_set1_epi32(MONTY_NEG_INV as i32);
        let mul = |a, b| {
            let prod = _mm256_mul_epi32(a, b);
            let t = _mm256_mul_epi32(prod, mu);
            _mm256_add_epi64(prod, _mm256_mul_epi32(t, p))
        };
        let power = |v| {
            let v2 = _mm256_srli_epi64::<32>(mul(v, v));
            let v3 = _mm256_srli_epi64::<32>(mul(v2, v));
            let v4 = _mm256_srli_epi64::<32>(mul(v2, v2));
            mul(v3, v4)
        };
        let centered = _mm256_sub_epi32(_mm256_add_epi32(x, rc), p);
        let even = power(centered);
        let odd = power(_mm256_srli_epi64::<32>(centered));
        let result = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(even), odd);
        _mm256_min_epu32(result, _mm256_add_epi32(result, p))
    }

    impl crate::poseidon2::PackedSbox for Packed8 {
        #[inline(always)]
        fn add_sbox(self, rc: Self) -> Self {
            // SAFETY: constructing Packed8 requires AVX2.
            unsafe { Self(sbox8(self.0, rc.0)) }
        }
    }

    impl crate::poseidon2::PackedSbox for Packed16 {}

    packed!(
        Packed8,
        __m256i,
        8,
        "avx2",
        simd::has_avx2,
        _mm256_set1_epi32,
        _mm256_loadu_si256,
        _mm256_storeu_si256,
        add8,
        sub8,
        mul8
    );
    packed!(
        Packed16,
        __m512i,
        16,
        "avx512f",
        simd::has_avx512,
        _mm512_set1_epi32,
        _mm512_loadu_si512,
        _mm512_storeu_si512,
        wide::add,
        wide::sub,
        wide::monty
    );
}
