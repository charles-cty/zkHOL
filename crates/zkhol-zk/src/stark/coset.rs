//! Prover-only coset traversal. Consecutive lanes follow consecutive LDE rows;
//! g*x is `blowup` rows ahead, including when a pack straddles the end.
#[cfg(test)]
mod tests;

use crate::air::{ConstraintFolder, eval_air};
use rayon::prelude::*;
use zkhol_field::{AirField, BabyBear as F, Ext4, PackedBabyBear, PackedExt4 as Pack};
#[cfg(target_arch = "x86_64")]
use zkhol_field::{
    packed::{Packed8, Packed16},
    simd,
};
use zkhol_ir::ChipKind;

pub(super) struct Coset<'a> {
    pub chip: ChipKind,
    pub main: &'a [Vec<F>],
    pub aux: &'a [Vec<F>],
    pub points: Vec<F>,
    pub domain_size: usize,
    pub blowup: usize,
    pub g_last: F,
}

pub(super) struct Challenges {
    pub claimed_sum: Ext4,
    pub zeta: Ext4,
    pub alpha: Ext4,
    pub beta: Ext4,
    pub lambda: Ext4,
}

/// Linearize the eta-weighted openings once, rather than per coset point.
/// The main/aux part of f(x) is common to both numerators.
pub(super) struct Deep<'a> {
    pub quotient: &'a [Vec<F>],
    pub z: Ext4,
    pub gz: Ext4,
    pub eta: Ext4,
    pub at_z: &'a [Ext4],
    pub at_gz: &'a [Ext4],
}

fn load_wrap<V: PackedBabyBear>(col: &[F], start: usize) -> V {
    if start + V::WIDTH <= col.len() {
        return V::load(&col[start..]);
    }
    let mut tmp = [F::ZERO; 16];
    let split = col.len() - start;
    tmp[..split].copy_from_slice(&col[start..]);
    tmp[split..V::WIDTH].copy_from_slice(&col[..V::WIDTH - split]);
    V::load(&tmp)
}

impl Coset<'_> {
    pub fn quotient(&self, c: &Challenges) -> Vec<Ext4> {
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx512() && self.points.len().is_multiple_of(16) {
            return self.quotient_for::<Packed16>(c);
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2() && self.points.len().is_multiple_of(8) {
            return self.quotient_for::<Packed8>(c);
        }
        self.quotient_for::<F>(c)
    }

    fn quotient_for<V: PackedBabyBear>(&self, c: &Challenges) -> Vec<Ext4> {
        let size = self.points.len();
        let n = self.domain_size;
        // x^n cycles through only `blowup` values. The other vanishing
        // denominators are base-field elements on the entire coset.
        let zh: Vec<_> = self.points[..self.blowup]
            .iter()
            .map(|x| x.pow(n as u64) - F::ONE)
            .collect();
        let zh_inv = F::batch_inverse(&zh);
        let inv_zh: Vec<_> = zh_inv.iter().copied().cycle().take(size).collect();
        let inv_at = |y| F::batch_inverse(&self.points.iter().map(|&x| x - y).collect::<Vec<_>>());
        let inv_first = inv_at(F::ONE);
        let inv_last = inv_at(self.g_last);
        let mut out = vec![Ext4::ZERO; size];
        let lambda = Pack::<V>::from_ext(c.lambda);
        let claimed = Pack::<V>::from_ext(c.claimed_sum);
        let zeta = Pack::<V>::from_ext(c.zeta);
        let alpha = Pack::<V>::from_ext(c.alpha);
        let beta = Pack::<V>::from_ext(c.beta);
        let g_last = Pack::<V>::from_base(self.g_last);
        out.par_chunks_mut(V::WIDTH).enumerate().for_each_init(
            || {
                (
                    Vec::with_capacity(self.main.len()),
                    Vec::with_capacity(self.main.len()),
                    Vec::with_capacity(self.aux.len() / 4),
                )
            },
            |(main, next, aux), (block, dst)| {
                let i = block * V::WIDTH;
                let j = (i + self.blowup) % self.main[0].len();
                main.clear();
                next.clear();
                aux.clear();
                for col in self.main {
                    main.push(Pack::base(V::load(&col[i..])));
                    next.push(Pack::base(load_wrap::<V>(col, j)));
                }
                for cols in self.aux.chunks_exact(4) {
                    aux.push(Pack(std::array::from_fn(|k| V::load(&cols[k][i..]))));
                }
                let phi = self.aux.len() - 4;
                let next_phi = Pack(std::array::from_fn(|k| {
                    load_wrap::<V>(&self.aux[phi + k], j)
                }));
                let mut folder = ConstraintFolder {
                    x: Pack::base(V::load(&self.points[i..])),
                    g_last,
                    inv_zh: Pack::base(V::load(&inv_zh[i..])),
                    inv_first: Pack::base(V::load(&inv_first[i..])),
                    inv_last: Pack::base(V::load(&inv_last[i..])),
                    lambda,
                    lambda_pow: Pack::from_u32(1),
                    acc: Pack::from_u32(0),
                };
                eval_air(
                    self.chip,
                    main,
                    next,
                    aux,
                    next_phi,
                    claimed,
                    zeta,
                    alpha,
                    beta,
                    &mut folder,
                );
                folder.acc.store(dst);
            },
        );
        out
    }

    pub fn deep(&self, d: &Deep<'_>) -> Vec<Ext4> {
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx512() && self.points.len().is_multiple_of(16) {
            return self.deep_for::<Packed16>(d);
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2() && self.points.len().is_multiple_of(8) {
            return self.deep_for::<Packed8>(d);
        }
        self.deep_for::<F>(d)
    }

    fn deep_for<V: PackedBabyBear>(&self, d: &Deep<'_>) -> Vec<Ext4> {
        let common = self.main.len() + self.aux.len();
        assert_eq!(d.at_gz.len(), common);
        assert_eq!(d.at_z.len(), common + d.quotient.len());
        let mut power = Ext4::ONE;
        let mut z_sum = Ext4::ZERO;
        let mut gz_sum = Ext4::ZERO;
        let mut weights = Vec::with_capacity(d.at_z.len());
        for (k, &v) in d.at_z.iter().enumerate() {
            z_sum += v * power;
            if k < common {
                gz_sum += d.at_gz[k] * power;
            }
            weights.push(Pack::<V>::from_ext(power));
            power *= d.eta;
        }
        let z_sum = Pack::from_ext(z_sum);
        let gz_sum = Pack::from_ext(gz_sum);
        let mut out = vec![Ext4::ZERO; self.points.len()];
        // Bound scratch space and amortize inversions over a tile of points.
        const TILE: usize = 64;
        out.par_chunks_mut(TILE)
            .enumerate()
            .for_each(|(tile, dst)| {
                let start = tile * TILE;
                let xs = &self.points[start..start + dst.len()];
                let mut denominators = Vec::with_capacity(2 * xs.len());
                for z in [d.z, d.gz] {
                    denominators.extend(xs.iter().map(|&x| Ext4::from_base(x) - z));
                }
                assert!(
                    denominators.iter().all(|v| !v.is_zero()),
                    "DEEP point on coset"
                );
                let inv = Ext4::batch_inverse(&denominators);
                for (b, chunk) in dst.chunks_exact_mut(V::WIDTH).enumerate() {
                    let off = b * V::WIDTH;
                    let i = start + off;
                    let mut trace = Pack::<V>::from_u32(0);
                    for (col, w) in self.main.iter().chain(self.aux).zip(&weights) {
                        trace += w.mul_base(V::load(&col[i..]));
                    }
                    let mut numerator = trace - z_sum;
                    for (col, w) in d.quotient.iter().zip(&weights[common..]) {
                        numerator += w.mul_base(V::load(&col[i..]));
                    }
                    let deep = numerator * Pack::load(&inv[off..])
                        + (trace - gz_sum) * Pack::load(&inv[xs.len() + off..]);
                    deep.store(chunk);
                }
            });
        out
    }
}
