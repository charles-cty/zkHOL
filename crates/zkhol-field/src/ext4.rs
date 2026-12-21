use crate::babybear::BabyBear;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Non-residue W = 11 such that X^4 - 11 is irreducible over BabyBear F_p.
pub const W: BabyBear = BabyBear::new_checked(11);

/// Quartic extension field F_{p^4} = F_p[X] / (X^4 - 11), providing ~124-bit security.
#[derive(Copy, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct Ext4(pub [BabyBear; 4]);

impl Ext4 {
    pub const ZERO: Self = Self([BabyBear::ZERO; 4]);
    pub const ONE: Self = Self([BabyBear::ONE, BabyBear::ZERO, BabyBear::ZERO, BabyBear::ZERO]);

    #[inline(always)]
    pub const fn new(c0: BabyBear, c1: BabyBear, c2: BabyBear, c3: BabyBear) -> Self {
        Self([c0, c1, c2, c3])
    }

    #[inline(always)]
    pub const fn from_base(x: BabyBear) -> Self {
        Self([x, BabyBear::ZERO, BabyBear::ZERO, BabyBear::ZERO])
    }

    #[inline(always)]
    pub const fn from_u32(v: u32) -> Self {
        Self::from_base(BabyBear::new(v))
    }

    #[inline(always)]
    pub fn is_zero(self) -> bool {
        self.0[0].is_zero() && self.0[1].is_zero() && self.0[2].is_zero() && self.0[3].is_zero()
    }

    #[inline(always)]
    pub fn mul_base(self, s: BabyBear) -> Self {
        Self([
            self.0[0] * s,
            self.0[1] * s,
            self.0[2] * s,
            self.0[3] * s,
        ])
    }

    #[inline(always)]
    pub fn square(self) -> Self {
        self * self
    }

    #[inline]
    pub fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                acc *= base;
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// Exact multiplicative inverse in F_p[X]/(X^4 - 11) via quadratic tower F_{p^2} -> F_{p^4}.
    #[inline]
    pub fn try_inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let [a0, a1, a2, a3] = self.0;
        let n0 = a0 * a0 + W * (a2 * a2) - W.double() * (a1 * a3);
        let n1 = (a0 * a2).double() - a1 * a1 - W * (a3 * a3);

        let d = n0 * n0 - W * (n1 * n1);
        let d_inv = d.try_inv()?;
        let m0 = n0 * d_inv;
        let m1 = -n1 * d_inv;

        let r0 = m0 * a0 + W * (m1 * a2);
        let r2 = m0 * a2 + m1 * a0;
        let r1 = -(m0 * a1 + W * (m1 * a3));
        let r3 = -(m0 * a3 + m1 * a1);

        Some(Self([r0, r1, r2, r3]))
    }

    #[inline]
    pub fn inv(self) -> Self {
        self.try_inv().expect("Ext4::inv called on zero")
    }

    /// Montgomery batch inversion over F_{p^4} (crucial for LogUp).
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

impl From<BabyBear> for Ext4 {
    #[inline(always)]
    fn from(x: BabyBear) -> Self {
        Self::from_base(x)
    }
}

impl Add for Ext4 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }
}

impl AddAssign for Ext4 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Ext4 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
            self.0[3] - rhs.0[3],
        ])
    }
}

impl SubAssign for Ext4 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for Ext4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = rhs.0;

        let c0 = a0 * b0 + W * (a1 * b3 + a2 * b2 + a3 * b1);
        let c1 = a0 * b1 + a1 * b0 + W * (a2 * b3 + a3 * b2);
        let c2 = a0 * b2 + a1 * b1 + a2 * b0 + W * (a3 * b3);
        let c3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0;

        Self([c0, c1, c2, c3])
    }
}

impl MulAssign for Ext4 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Mul<BabyBear> for Ext4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: BabyBear) -> Self {
        self.mul_base(rhs)
    }
}

impl Div for Ext4 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self * rhs.inv()
    }
}

impl Neg for Ext4 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
}

impl Sum for Ext4 {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, x| acc + x)
    }
}

impl<'a> Sum<&'a Ext4> for Ext4 {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, &x| acc + x)
    }
}

impl Product for Ext4 {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, |acc, x| acc * x)
    }
}

impl fmt::Debug for Ext4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Ext4({}, {}, {}, {})",
            self.0[0].0, self.0[1].0, self.0[2].0, self.0[3].0
        )
    }
}

impl fmt::Display for Ext4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "({} + {}X + {}X^2 + {}X^3)",
            self.0[0].0, self.0[1].0, self.0[2].0, self.0[3].0
        )
    }
}
