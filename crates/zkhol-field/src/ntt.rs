mod early;
mod ood;
pub use ood::evaluate_columns;

use crate::babybear::{BabyBear, MONTY_R};
use crate::ext4::Ext4;
use crate::simd::{butterfly_slice, scale_slice_in_place};
use rayon::prelude::*;

/// In-place bit-reversal permutation for power-of-two slice length.
#[inline]
pub fn bit_reverse_in_place<T>(buf: &mut [T]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros();
    if log_n <= 1 {
        return;
    }
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log_n);
        if i < j {
            buf.swap(i, j);
        }
    }
}

/// Copy `src` into `dst` in bit-reversed order (fuses clone + bit-reversal).
#[inline]
pub fn bit_reverse_copy<T: Copy>(src: &[T], dst: &mut [T]) {
    let n = src.len();
    assert_eq!(n, dst.len());
    debug_assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros();
    if log_n <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let shift = usize::BITS - log_n;
    for (i, &val) in src.iter().enumerate() {
        dst[i.reverse_bits() >> shift] = val;
    }
}

/// Precomputed twiddle factors in Montgomery form for radix-2 DIT NTT.
#[derive(Clone, Debug)]
pub struct NttPlan {
    pub log_n: usize,
    pub n: usize,
    /// Per-stage twiddles (Montgomery-encoded: w * R mod P).
    /// Stage `s` has `half = 1 << s` twiddles.
    pub fwd_twiddles: Vec<Vec<u32>>,
    pub inv_twiddles: Vec<Vec<u32>>,
    pub inv_n: BabyBear,
}

/// Generate first * ratio^i in index order. Independent lanes break the
/// multiply dependency chain. Each large block has its own starting power.
pub fn geometric(first: BabyBear, ratio: BabyBear, len: usize) -> Vec<BabyBear> {
    geometric_map(first, ratio, len, |x| x)
}

fn geometric_map<T: Copy + Send>(
    first: BabyBear,
    ratio: BabyBear,
    len: usize,
    map: impl Fn(BabyBear) -> T + Sync,
) -> Vec<T> {
    const BLOCK: usize = 8192;
    const LANES: usize = 8;
    if len < 64 {
        return std::iter::successors(Some(first), |x| Some(*x * ratio))
            .take(len)
            .map(map)
            .collect();
    }
    let mut out = vec![map(first); len];
    let step = ratio.pow(LANES as u64);
    let fill = |start: usize, buf: &mut [T]| {
        let mut x = first * ratio.pow(start as u64);
        let mut lanes: [BabyBear; LANES] = std::array::from_fn(|_| {
            let v = x;
            x *= ratio;
            v
        });
        let (chunks, tail) = buf.as_chunks_mut::<LANES>();
        for chunk in chunks {
            *chunk = lanes.map(&map);
            for v in &mut lanes {
                *v *= step;
            }
        }
        for (dst, v) in tail.iter_mut().zip(lanes) {
            *dst = map(v);
        }
    };
    if len >= 4 * BLOCK {
        out.par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(i, b)| fill(i * BLOCK, b));
    } else {
        fill(0, &mut out);
    }
    out
}

impl NttPlan {
    pub fn new(log_n: usize) -> Self {
        let n = 1usize << log_n;
        let omega = BabyBear::two_adic_generator(log_n);
        let omega_inv = omega.inv();
        let monty_r = BabyBear::new_checked(MONTY_R);

        let mut fwd_twiddles = Vec::with_capacity(log_n);
        let mut inv_twiddles = Vec::with_capacity(log_n);

        for s in 0..log_n {
            let half = 1usize << s;
            let step_exp = 1u64 << (log_n - 1 - s);
            let w_step = omega.pow(step_exp);
            let wi_step = omega_inv.pow(step_exp);

            // Seed with R so that each stored power is already in Montgomery form.
            fwd_twiddles.push(geometric_map(monty_r, w_step, half, |x| x.0));
            inv_twiddles.push(geometric_map(monty_r, wi_step, half, |x| x.0));
        }

        let inv_n = BabyBear::from_u64(n as u64).inv();
        Self {
            log_n,
            n,
            fwd_twiddles,
            inv_twiddles,
            inv_n,
        }
    }

    /// Forward NTT: evaluates coefficient polynomial at powers of omega (1, w, w^2, ..., w^{n-1}).
    pub fn forward(&self, buf: &mut [BabyBear]) {
        assert_eq!(buf.len(), self.n);
        if self.n <= 1 {
            return;
        }
        self.transform(buf, &self.fwd_twiddles, true);
    }

    /// Column batches already distribute work across the thread pool.
    pub fn forward_column(&self, buf: &mut [BabyBear]) {
        assert_eq!(self.n, buf.len());
        self.transform(buf, &self.fwd_twiddles, false);
    }
    pub fn inverse_column(&self, buf: &mut [BabyBear]) {
        assert_eq!(self.n, buf.len());
        self.transform(buf, &self.inv_twiddles, false);
        scale_slice_in_place(buf, self.inv_n);
    }

    /// Interpolate a borrowed evaluation slice directly into a fresh coefficient vector,
    /// fusing the copy and initial bit-reversal permutation into a single pass.
    pub fn inverse_column_from_slice(&self, src: &[BabyBear]) -> Vec<BabyBear> {
        assert_eq!(self.n, src.len());
        let mut buf = vec![BabyBear::ZERO; self.n];
        if self.n <= 1 {
            buf.copy_from_slice(src);
            return buf;
        }
        bit_reverse_copy(src, &mut buf);
        self.transform_bit_reversed(&mut buf, &self.inv_twiddles, false);
        scale_slice_in_place(&mut buf, self.inv_n);
        buf
    }

    fn transform(&self, buf: &mut [BabyBear], twiddles: &[Vec<u32>], parallel: bool) {
        bit_reverse_in_place(buf);
        self.transform_bit_reversed(buf, twiddles, parallel);
    }

    fn transform_bit_reversed(&self, buf: &mut [BabyBear], twiddles: &[Vec<u32>], parallel: bool) {
        let skip = early::fused_stages(buf, twiddles);
        for (s, tw) in twiddles.iter().enumerate().skip(skip) {
            let half = 1usize << s;
            let block = half << 1;
            if parallel && self.n >= 4096 && (self.n / block) >= 4 {
                buf.par_chunks_exact_mut(block).for_each(|chunk| {
                    let (u, v) = chunk.split_at_mut(half);
                    butterfly_slice(u, v, tw);
                });
            } else {
                for chunk in buf.chunks_exact_mut(block) {
                    let (u, v) = chunk.split_at_mut(half);
                    butterfly_slice(u, v, tw);
                }
            }
        }
    }

    /// Inverse NTT: interpolates evaluations over H = <omega> back to monomial coefficients.
    pub fn inverse(&self, buf: &mut [BabyBear]) {
        assert_eq!(buf.len(), self.n);
        if self.n <= 1 {
            return;
        }
        self.transform(buf, &self.inv_twiddles, true);
        scale_slice_in_place(buf, self.inv_n);
    }
}

/// Convenience one-shot forward NTT.
pub fn ntt_forward(buf: &mut [BabyBear]) {
    assert!(buf.len().is_power_of_two());
    let plan = NttPlan::new(buf.len().trailing_zeros() as usize);
    plan.forward(buf);
}

/// Convenience one-shot inverse NTT.
pub fn ntt_inverse(buf: &mut [BabyBear]) {
    assert!(buf.len().is_power_of_two());
    let plan = NttPlan::new(buf.len().trailing_zeros() as usize);
    plan.inverse(buf);
}

/// Low-Degree Extension (LDE) on a coset `shift * <omega_lde>`:
/// Takes evaluations of degree < n polynomial on H = <omega_n>,
/// returns evaluations on `shift * H_lde` of size `n * blowup`.
pub fn coset_lde(evals: &[BabyBear], blowup: usize, shift: BabyBear) -> Vec<BabyBear> {
    let n = evals.len();
    assert!(n.is_power_of_two());
    assert!(blowup.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    let log_lde = (n * blowup).trailing_zeros() as usize;

    let mut coeffs = evals.to_vec();
    let plan_n = NttPlan::new(log_n);
    plan_n.inverse(&mut coeffs);

    // Scale coefficients by shift^i so evaluating on H_lde evaluates on shift * H_lde.
    let mut pow_s = BabyBear::ONE;
    for c in coeffs.iter_mut() {
        *c *= pow_s;
        pow_s *= shift;
    }

    coeffs.resize(n * blowup, BabyBear::ZERO);
    let plan_lde = NttPlan::new(log_lde);
    plan_lde.forward(&mut coeffs);
    coeffs
}

/// Clean coset LDE using precomputed plans and shift powers (no redundant work).
pub fn coset_lde_fast(
    evals: &[BabyBear],
    plan_n: &NttPlan,
    plan_lde: &NttPlan,
    shift_powers: &[BabyBear],
) -> Vec<BabyBear> {
    let mut coeffs = evals.to_vec();
    plan_n.inverse(&mut coeffs);
    let mut shifted = vec![BabyBear::ZERO; plan_lde.n];
    crate::simd::mul_slice(&mut shifted[..plan_n.n], &coeffs, shift_powers);
    plan_lde.forward(&mut shifted);
    shifted
}

/// Evaluate polynomial given in monomial coefficients at `x` in F_{p^4} (Horner's method).
pub fn eval_poly_ext4(coeffs: &[BabyBear], x: Ext4) -> Ext4 {
    let mut acc = Ext4::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + Ext4::from_base(c);
    }
    acc
}

/// Evaluate polynomial given by evaluations over H = <omega_n> at out-of-domain point `z` in F_{p^4}
/// using O(n) barycentric interpolation formula:
///   P(z) = ((z^n - 1) / n) * sum_{i=0}^{n-1} (evals[i] * omega^i) / (z - omega^i)
pub fn eval_on_domain_at_ext4(evals: &[BabyBear], z: Ext4) -> Ext4 {
    let n = evals.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    let omega = BabyBear::two_adic_generator(log_n);

    let mut powers = Vec::with_capacity(n);
    let mut denoms = Vec::with_capacity(n);
    let mut w = BabyBear::ONE;
    for _ in 0..n {
        let d = z - Ext4::from_base(w);
        if d.is_zero() {
            // z lies on H; return direct evaluation.
            return Ext4::from_base(evals[powers.len()]);
        }
        powers.push(w);
        denoms.push(d);
        w *= omega;
    }
    let inv_denoms = Ext4::batch_inverse(&denoms);
    let mut sum = Ext4::ZERO;
    for i in 0..n {
        sum += inv_denoms[i].mul_base(evals[i] * powers[i]);
    }
    let z_n_minus_1 = z.pow(n as u64) - Ext4::ONE;
    let inv_n = BabyBear::from_u64(n as u64).inv();
    sum * z_n_minus_1.mul_base(inv_n)
}

#[test]
fn block_powers_match_serial_recurrence() {
    for len in [0, 1, 63, 64, 65, 8192, 32768, 131077] {
        for ratio in [BabyBear::ZERO, BabyBear::ONE, BabyBear::new(31).inv()] {
            let first = BabyBear::new(17);
            let values = geometric(first, ratio, len);
            assert_eq!(values.len(), len);
            let mut expected = first;
            for v in values {
                assert_eq!(v, expected);
                expected *= ratio;
            }
        }
    }
}
