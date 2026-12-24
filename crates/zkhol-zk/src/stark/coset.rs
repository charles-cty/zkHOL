//! Prover-only coset traversal. Consecutive lanes follow consecutive LDE rows;
//! g*x is `blowup` rows ahead, including when a pack straddles the end.
#[cfg(test)]
mod tests;

use crate::air::{ConstraintFolder, eval_air_with_buf};
use rayon::prelude::*;
use zkhol_field::{AirField, BabyBear as F, Ext4, PackedBabyBear, PackedExt4 as Pack};
#[cfg(target_arch = "x86_64")]
use zkhol_field::{
    packed::{Packed8, Packed16},
    simd,
};
use zkhol_ir::{ChipKind, SlotEval};

pub(super) struct Coset<'a> {
    pub lease: Option<&'a zkhol_backend::TraceLease<'a>>,
    pub chip: ChipKind,
    pub main: &'a [&'a [F]],
    pub aux: &'a [&'a [F]],
    pub points: Vec<F>,
    pub domain_size: usize,
    pub blowup: usize,
    pub g_last: F,
}

pub(super) use zkhol_backend::Challenges;
use zkhol_backend::{AirBatch, ComputeBackend, DeepBatch};

/// Linearize the eta-weighted openings once, rather than per coset point.
/// The main/aux part of f(x) is common to both numerators.
pub(super) struct Deep<'a> {
    pub quotient: &'a [&'a [F]],
    pub z: Ext4,
    pub gz: Ext4,
    pub eta: Ext4,
    pub at_z: &'a [Ext4],
    pub at_gz: &'a [Ext4],
}

impl Deep<'_> {
    pub(super) fn linearize(&self) -> (Vec<Ext4>, Ext4, Ext4) {
        Self::weights(self.eta, self.at_z, self.at_gz, self.quotient.len())
    }

    pub(super) fn weights(
        eta: Ext4,
        at_z: &[Ext4],
        at_gz: &[Ext4],
        width: usize,
    ) -> (Vec<Ext4>, Ext4, Ext4) {
        let common = at_gz.len();
        assert_eq!(at_z.len(), common + width);
        let mut power = Ext4::ONE;
        let mut z_sum = Ext4::ZERO;
        let mut gz_sum = Ext4::ZERO;
        let mut weights = Vec::with_capacity(at_z.len());
        for (k, &v) in at_z.iter().enumerate() {
            z_sum += v * power;
            if k < common {
                gz_sum += at_gz[k] * power;
            }
            weights.push(power);
            power *= eta;
        }
        (weights, z_sum, gz_sum)
    }
}

#[inline(always)]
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

struct QuotientCtx<'a, V: PackedBabyBear> {
    coset: &'a Coset<'a>,
    inv_zh: &'a [F],
    inv_first: &'a [F],
    inv_last: &'a [F],
    lambda: Pack<V>,
    claimed: Pack<V>,
    zeta: Pack<V>,
    alpha: Pack<V>,
    beta: Pack<V>,
    g_last: Pack<V>,
}

struct QuotientScratch<V: PackedBabyBear> {
    main: Vec<Pack<V>>,
    next: Vec<Pack<V>>,
    aux: Vec<Pack<V>>,
    slots: Vec<SlotEval<Pack<V>>>,
}

#[inline(always)]
fn quotient_block_generic<V: PackedBabyBear>(
    ctx: &QuotientCtx<'_, V>,
    scratch: &mut QuotientScratch<V>,
    block: usize,
    dst: &mut [Ext4],
) {
    let i = block * V::WIDTH;
    let j = (i + ctx.coset.blowup) % ctx.coset.main[0].len();
    scratch.main.clear();
    scratch.next.clear();
    scratch.aux.clear();
    for &col in ctx.coset.main {
        scratch.main.push(Pack::base(V::load(&col[i..])));
        scratch.next.push(Pack::base(load_wrap::<V>(col, j)));
    }
    for cols in ctx.coset.aux.chunks_exact(4) {
        scratch
            .aux
            .push(Pack(std::array::from_fn(|k| V::load(&cols[k][i..]))));
    }
    let phi = ctx.coset.aux.len() - 4;
    let next_phi = Pack(std::array::from_fn(|k| {
        load_wrap::<V>(ctx.coset.aux[phi + k], j)
    }));
    let mut folder = ConstraintFolder {
        x: Pack::base(V::load(&ctx.coset.points[i..])),
        g_last: ctx.g_last,
        inv_zh: Pack::base(V::load(&ctx.inv_zh[i..])),
        inv_first: Pack::base(V::load(&ctx.inv_first[i..])),
        inv_last: Pack::base(V::load(&ctx.inv_last[i..])),
        lambda: ctx.lambda,
        lambda_pow: Pack::from_u32(1),
        acc: Pack::from_u32(0),
    };
    eval_air_with_buf(
        ctx.coset.chip,
        &scratch.main,
        &scratch.next,
        &scratch.aux,
        next_phi,
        ctx.claimed,
        ctx.zeta,
        ctx.alpha,
        ctx.beta,
        &mut folder,
        &mut scratch.slots,
    );
    folder.acc.store(dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quotient_block_avx2(
    ctx: &QuotientCtx<'_, Packed8>,
    scratch: &mut QuotientScratch<Packed8>,
    block: usize,
    dst: &mut [Ext4],
) {
    quotient_block_generic(ctx, scratch, block, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn quotient_block_avx512(
    ctx: &QuotientCtx<'_, Packed16>,
    scratch: &mut QuotientScratch<Packed16>,
    block: usize,
    dst: &mut [Ext4],
) {
    quotient_block_generic(ctx, scratch, block, dst);
}

struct DeepCtx<'a, V: PackedBabyBear> {
    coset: &'a Coset<'a>,
    quotient: &'a [&'a [F]],
    z: Ext4,
    gz: Ext4,
    weights: &'a [Pack<V>],
    common: usize,
    z_sum: Pack<V>,
    gz_sum: Pack<V>,
}

#[inline(always)]
fn deep_tile_generic<V: PackedBabyBear>(
    ctx: &DeepCtx<'_, V>,
    denominators: &mut Vec<Ext4>,
    start: usize,
    dst: &mut [Ext4],
) {
    let xs = &ctx.coset.points[start..start + dst.len()];
    denominators.clear();
    for z in [ctx.z, ctx.gz] {
        denominators.extend(xs.iter().map(|&x| Ext4::from_base(x) - z));
    }
    assert!(
        denominators.iter().all(|v| !v.is_zero()),
        "DEEP point on coset"
    );
    let inv = Ext4::batch_inverse(denominators);
    for (b, chunk) in dst.chunks_exact_mut(V::WIDTH).enumerate() {
        let off = b * V::WIDTH;
        let i = start + off;
        let mut trace = Pack::<V>::from_u32(0);
        for (&col, w) in ctx.coset.main.iter().chain(ctx.coset.aux).zip(ctx.weights) {
            trace += w.mul_base(V::load(&col[i..]));
        }
        let mut numerator = trace - ctx.z_sum;
        for (&col, w) in ctx.quotient.iter().zip(&ctx.weights[ctx.common..]) {
            numerator += w.mul_base(V::load(&col[i..]));
        }
        let deep = numerator * Pack::load(&inv[off..])
            + (trace - ctx.gz_sum) * Pack::load(&inv[xs.len() + off..]);
        deep.store(chunk);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deep_tile_avx2(
    ctx: &DeepCtx<'_, Packed8>,
    denominators: &mut Vec<Ext4>,
    start: usize,
    dst: &mut [Ext4],
) {
    deep_tile_generic(ctx, denominators, start, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn deep_tile_avx512(
    ctx: &DeepCtx<'_, Packed16>,
    denominators: &mut Vec<Ext4>,
    start: usize,
    dst: &mut [Ext4],
) {
    deep_tile_generic(ctx, denominators, start, dst);
}

impl Coset<'_> {
    pub fn quotient(&self, c: &Challenges, backend: &dyn ComputeBackend) -> Vec<Ext4> {
        if let Some(values) = backend.try_quotient(&AirBatch {
            lease: self.lease,
            chip: self.chip,
            main: self.main,
            aux: self.aux,
            points: &self.points,
            domain_size: self.domain_size,
            blowup: self.blowup,
            g_last: self.g_last,
            challenges: c,
        }) {
            return values;
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx512() && self.points.len().is_multiple_of(16) {
            return self.quotient_for::<Packed16>(c, |ctx, sc, b, dst| unsafe {
                quotient_block_avx512(ctx, sc, b, dst)
            });
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2() && self.points.len().is_multiple_of(8) {
            return self.quotient_for::<Packed8>(c, |ctx, sc, b, dst| unsafe {
                quotient_block_avx2(ctx, sc, b, dst)
            });
        }
        self.quotient_for::<F>(c, quotient_block_generic::<F>)
    }

    fn quotient_for<V: PackedBabyBear>(
        &self,
        c: &Challenges,
        run_block: impl Fn(&QuotientCtx<'_, V>, &mut QuotientScratch<V>, usize, &mut [Ext4]) + Sync,
    ) -> Vec<Ext4> {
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
        let ctx = QuotientCtx {
            coset: self,
            inv_zh: &inv_zh,
            inv_first: &inv_first,
            inv_last: &inv_last,
            lambda: Pack::<V>::from_ext(c.lambda),
            claimed: Pack::<V>::from_ext(c.claimed_sum),
            zeta: Pack::<V>::from_ext(c.zeta),
            alpha: Pack::<V>::from_ext(c.alpha),
            beta: Pack::<V>::from_ext(c.beta),
            g_last: Pack::<V>::from_base(self.g_last),
        };
        out.par_chunks_mut(V::WIDTH).enumerate().for_each_init(
            || QuotientScratch {
                main: Vec::with_capacity(self.main.len()),
                next: Vec::with_capacity(self.main.len()),
                aux: Vec::with_capacity(self.aux.len() / 4),
                slots: Vec::with_capacity(self.chip.num_logup_slots()),
            },
            |scratch, (block, dst)| run_block(&ctx, scratch, block, dst),
        );
        out
    }

    pub fn deep(&self, d: &Deep<'_>, backend: &dyn ComputeBackend) -> Vec<Ext4> {
        if backend.gpu_available(self.domain_size) {
            let columns: Vec<_> = self
                .main
                .iter()
                .chain(self.aux)
                .chain(d.quotient)
                .copied()
                .collect();
            let (weights, z_sum, gz_sum) = d.linearize();
            if let Some(values) = backend.try_deep(&DeepBatch {
                additive: None,
                lease: self.lease,
                columns: &columns,
                common: self.main.len() + self.aux.len(),
                points: &self.points,
                weights: &weights,
                z: d.z,
                gz: d.gz,
                z_sum,
                gz_sum,
            }) {
                return values;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx512() && self.points.len().is_multiple_of(16) {
            return self.deep_for::<Packed16>(d, |ctx, den, start, dst| unsafe {
                deep_tile_avx512(ctx, den, start, dst)
            });
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2() && self.points.len().is_multiple_of(8) {
            return self.deep_for::<Packed8>(d, |ctx, den, start, dst| unsafe {
                deep_tile_avx2(ctx, den, start, dst)
            });
        }
        self.deep_for::<F>(d, deep_tile_generic::<F>)
    }

    fn deep_for<V: PackedBabyBear>(
        &self,
        d: &Deep<'_>,
        run_tile: impl Fn(&DeepCtx<'_, V>, &mut Vec<Ext4>, usize, &mut [Ext4]) + Sync,
    ) -> Vec<Ext4> {
        let common = self.main.len() + self.aux.len();
        assert_eq!(common, d.at_gz.len());
        let (powers, z_sum, gz_sum) = d.linearize();
        let weights: Vec<_> = powers.into_iter().map(Pack::<V>::from_ext).collect();
        let ctx = DeepCtx {
            coset: self,
            quotient: d.quotient,
            z: d.z,
            gz: d.gz,
            weights: &weights,
            common,
            z_sum: Pack::from_ext(z_sum),
            gz_sum: Pack::from_ext(gz_sum),
        };
        let mut out = vec![Ext4::ZERO; self.points.len()];
        // Bound scratch space and amortize inversions over a tile of points.
        const TILE: usize = 64;
        out.par_chunks_mut(TILE).enumerate().for_each_init(
            || Vec::with_capacity(2 * TILE),
            |denominators, (tile, dst)| run_tile(&ctx, denominators, tile * TILE, dst),
        );
        out
    }
}
