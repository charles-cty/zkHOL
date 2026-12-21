use serde::{Deserialize, Serialize};
use std::fmt;
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// BabyBear prime: P = 2^31 - 2^27 + 1 = 15 * 2^27 + 1 = 2013265921.
pub const P: u32 = 0x7800_0001;
pub const P_U64: u64 = P as u64;

/// Two-adicity of BabyBear multiplicative group: P - 1 = 15 * 2^27.
pub const TWO_ADICITY: usize = 27;

/// Multiplicative generator of F_p^*.
pub const GENERATOR: u32 = 31;

/// Montgomery constant: R = 2^32 mod P = 2^28 - 2 = 268435454.
pub const MONTY_R: u32 = 0x0fff_fffe;

/// Montgomery constant: R^2 mod P.
pub const MONTY_R2: u32 = ((MONTY_R as u64 * MONTY_R as u64) % P_U64) as u32;

/// Montgomery constant: -P^{-1} mod 2^32 = 0x77ff_ffff.
pub const MONTY_NEG_INV: u32 = 0x77ff_ffff;

/// Montgomery constant: P^{-1} mod 2^32 = 0x8800_0001.
pub const MONTY_INV: u32 = 0x8800_0001;

/// Canonical BabyBear field element in [0, P).
#[derive(Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[repr(transparent)]
pub struct BabyBear(pub u32);

impl<'de> Deserialize<'de> for BabyBear {
    fn deserialize<D: serde::Deserializer<'de>>(decoder: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(decoder)?;
        if raw >= P {
            return Err(serde::de::Error::custom("noncanonical BabyBear element"));
        }
        Ok(Self(raw))
    }
}

impl BabyBear {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);
    pub const TWO: Self = Self(2);
    pub const NEG_ONE: Self = Self(P - 1);

    /// Construct from a canonical value known to be < P.
    #[inline(always)]
    pub const fn new_checked(v: u32) -> Self {
        debug_assert!(v < P);
        Self(v)
    }

    /// Construct from any u32, reducing modulo P.
    #[inline(always)]
    pub const fn new(v: u32) -> Self {
        Self(if v >= P { v % P } else { v })
    }

    /// Construct from u64, reducing modulo P.
    #[inline(always)]
    pub const fn from_u64(v: u64) -> Self {
        Self((v % P_U64) as u32)
    }

    /// Construct from i64, reducing modulo P.
    #[inline(always)]
    pub const fn from_i64(v: i64) -> Self {
        let r = v % (P as i64);
        if r < 0 {
            Self((r + P as i64) as u32)
        } else {
            Self(r as u32)
        }
    }

    #[inline(always)]
    pub const fn from_bool(b: bool) -> Self {
        Self(b as u32)
    }

    #[inline(always)]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline(always)]
    pub const fn as_u64(self) -> u64 {
        self.0 as u64
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Convert canonical element to Montgomery representation: a * R mod P.
    #[inline(always)]
    pub const fn to_monty(self) -> u32 {
        monty_mul(self.0, MONTY_R2)
    }

    /// Convert Montgomery representation back to canonical [0, P).
    #[inline(always)]
    pub const fn from_monty(m: u32) -> Self {
        Self(monty_mul(m, 1))
    }

    #[inline(always)]
    pub const fn add_const(self, rhs: Self) -> Self {
        let s = self.0 + rhs.0;
        Self(if s >= P { s - P } else { s })
    }

    #[inline(always)]
    pub const fn sub_const(self, rhs: Self) -> Self {
        let (d, borrow) = self.0.overflowing_sub(rhs.0);
        Self(if borrow { d.wrapping_add(P) } else { d })
    }

    #[inline(always)]
    pub const fn mul_const(self, rhs: Self) -> Self {
        Self(((self.0 as u64 * rhs.0 as u64) % P_U64) as u32)
    }

    #[inline(always)]
    pub const fn square(self) -> Self {
        self.mul_const(self)
    }

    #[inline(always)]
    pub const fn double(self) -> Self {
        self.add_const(self)
    }

    #[inline(always)]
    pub const fn neg_const(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(P - self.0)
        }
    }

    /// Exponentiation by squaring.
    #[inline]
    pub const fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_const(base);
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// Multiplicative inverse using Fermat's little theorem (a^{P-2} mod P).
    /// Returns None if self is zero.
    #[inline]
    pub fn try_inv(self) -> Option<Self> {
        if self.0 == 0 {
            return None;
        }
        // Addition chain for P - 2 = 0x77ff_ffff = 2^31 - 2^27 - 1
        // Using simple pow(P - 2) which is ~45 muls and fast/const-safe.
        Some(self.pow((P - 2) as u64))
    }

    /// Multiplicative inverse, panics on zero.
    #[inline]
    pub fn inv(self) -> Self {
        self.try_inv().expect("BabyBear::inv called on zero")
    }

    /// Primitive 2^log_n-th root of unity in F_p.
    pub fn two_adic_generator(log_n: usize) -> Self {
        assert!(
            log_n <= TWO_ADICITY,
            "BabyBear only supports two-adicity up to {TWO_ADICITY}, got {log_n}"
        );
        let exp = ((P - 1) as u64) >> log_n;
        Self(GENERATOR).pow(exp)
    }

    /// Montgomery batch inversion (one inversion + 3n multiplications).
    /// Zeros are preserved as zero.
    pub fn batch_inverse(vals: &[Self]) -> Vec<Self> {
        let n = vals.len();
        if n == 0 {
            return Vec::new();
        }
        let mut prefix = Vec::with_capacity(n);
        let mut acc = Self::ONE;
        for &v in vals {
            prefix.push(acc);
            if !v.is_zero() {
                acc *= v;
            }
        }
        let mut inv_acc = acc.inv();
        let mut out = vec![Self::ZERO; n];
        for i in (0..n).rev() {
            let v = vals[i];
            if !v.is_zero() {
                out[i] = prefix[i] * inv_acc;
                inv_acc *= v;
            }
        }
        out
    }
}

/// Scalar Montgomery multiplication: returns (a * b * R^{-1}) mod P for a, b < P.
#[inline(always)]
pub const fn monty_mul(a: u32, b: u32) -> u32 {
    let prod = (a as u64) * (b as u64);
    let t = (prod as u32).wrapping_mul(MONTY_NEG_INV);
    let u = ((prod + (t as u64) * P_U64) >> 32) as u32;
    if u >= P { u - P } else { u }
}

impl From<u32> for BabyBear {
    #[inline(always)]
    fn from(v: u32) -> Self {
        Self::new(v)
    }
}

impl From<u64> for BabyBear {
    #[inline(always)]
    fn from(v: u64) -> Self {
        Self::from_u64(v)
    }
}

impl From<usize> for BabyBear {
    #[inline(always)]
    fn from(v: usize) -> Self {
        Self::from_u64(v as u64)
    }
}

impl From<bool> for BabyBear {
    #[inline(always)]
    fn from(v: bool) -> Self {
        Self::from_bool(v)
    }
}

impl Add for BabyBear {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for BabyBear {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for BabyBear {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for BabyBear {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Mul for BabyBear {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for BabyBear {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

impl Div for BabyBear {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self * rhs.inv()
    }
}

impl Neg for BabyBear {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Sum for BabyBear {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, x| acc + x)
    }
}

impl<'a> Sum<&'a BabyBear> for BabyBear {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, &x| acc + x)
    }
}

impl Product for BabyBear {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, |acc, x| acc * x)
    }
}

impl fmt::Debug for BabyBear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BB({})", self.0)
    }
}

impl fmt::Display for BabyBear {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
