//! Reuse powers of one evaluation point across columns. Each SIMD lane
//! accumulates a disjoint subset of the polynomial coefficients.
use crate::{BabyBear as F, Ext4, PackedBabyBear, PackedExt4};
use rayon::prelude::*;

pub fn evaluate_columns(cols: &[Vec<F>], x: Ext4, parallel: bool) -> Vec<Ext4> {
    if cols.is_empty() {
        return Vec::new();
    }
    let n = cols[0].len();
    assert!(cols.iter().all(|col| col.len() == n));
    #[cfg(target_arch = "x86_64")]
    {
        use crate::{
            packed::{Packed8, Packed16},
            simd,
        };
        if simd::has_avx512() && n.is_multiple_of(16) {
            return evaluate::<Packed16>(cols, x, parallel, |w, c| unsafe { dot_avx512(w, c) });
        }
        if simd::has_avx2() && n.is_multiple_of(8) {
            return evaluate::<Packed8>(cols, x, parallel, |w, c| unsafe { dot_avx2(w, c) });
        }
    }
    evaluate::<F>(cols, x, parallel, dot_generic::<F>)
}

fn build_weights<V: PackedBabyBear>(n: usize, x: Ext4) -> Vec<PackedExt4<V>> {
    let mut power = Ext4::ONE;
    let mut lanes = [Ext4::ZERO; 16];
    (0..n / V::WIDTH)
        .map(|_| {
            for v in &mut lanes[..V::WIDTH] {
                *v = power;
                power *= x;
            }
            PackedExt4::<V>::load(&lanes)
        })
        .collect()
}

fn evaluate<V: PackedBabyBear>(
    cols: &[Vec<F>],
    x: Ext4,
    parallel: bool,
    dot: impl Fn(&[PackedExt4<V>], &[F]) -> Ext4 + Sync,
) -> Vec<Ext4> {
    let weights = build_weights::<V>(cols[0].len(), x);
    if parallel {
        cols.par_iter().map(|col| dot(&weights, col)).collect()
    } else {
        cols.iter().map(|col| dot(&weights, col)).collect()
    }
}

#[inline(always)]
fn dot_generic<V: PackedBabyBear>(weights: &[PackedExt4<V>], col: &[F]) -> Ext4 {
    let mut sum = PackedExt4::<V>::base(V::splat(F::ZERO));
    for (w, c) in weights.iter().zip(col.chunks_exact(V::WIDTH)) {
        sum += w.mul_base(V::load(c));
    }
    let mut lanes = [Ext4::ZERO; 16];
    sum.store(&mut lanes[..V::WIDTH]);
    lanes[..V::WIDTH].iter().copied().sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(weights: &[PackedExt4<crate::packed::Packed8>], col: &[F]) -> Ext4 {
    dot_generic(weights, col)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(weights: &[PackedExt4<crate::packed::Packed16>], col: &[F]) -> Ext4 {
    dot_generic(weights, col)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dispatched_matches_horner() {
        for n in [1, 8, 15, 16, 256, 1024] {
            let cols: Vec<Vec<_>> = (0..12)
                .map(|j| {
                    (0..n)
                        .map(|i| F::from_u64(((j + 1) * i) as u64 * 333333333))
                        .collect()
                })
                .collect();
            let x = Ext4([F::ONE, F::TWO, F::new(3), F::new(177)]);
            let want: Vec<_> = cols.iter().map(|c| crate::eval_poly_ext4(c, x)).collect();
            assert_eq!(evaluate_columns(&cols, x, true), want);
            assert_eq!(evaluate::<F>(&cols, x, false, dot_generic::<F>), want);
        }
    }
}
