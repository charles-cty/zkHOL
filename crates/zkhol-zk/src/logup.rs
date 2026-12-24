use crate::recursion::layout::{RuleRows, RuleWindow};
use rayon::prelude::*;
use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear as F, Ext4};
use zkhol_ir::{AstDigestLookup, ChipKind, eval_chip_logup_slots_into};
use zkhol_store::SsdError;

pub(crate) const BLOCK: usize = 256;

#[derive(Clone, Debug)]
pub struct ChipAuxTrace {
    pub cols: Vec<Vec<F>>,
    pub claimed_sum: Ext4,
}

impl ChipAuxTrace {
    pub fn build(
        chip: ChipKind,
        main: &[Vec<F>],
        digests: &AstDigestLookup,
        alpha: Ext4,
        beta: Ext4,
        backend: &dyn ComputeBackend,
    ) -> Self {
        let cols: Vec<_> = main.iter().map(Vec::as_slice).collect();
        Self::from_slices(chip, &cols, digests, alpha, beta, backend, true, None)
    }

    pub(crate) fn gather(chip: ChipKind, main: &[&[F]], digests: &AstDigestLookup) -> Vec<Vec<F>> {
        let d = chip.num_aux_digests();
        if d == 0 {
            return Vec::new();
        }
        let n = main[0].len();
        let mut cols = vec![vec![F::ZERO; n]; 4 * d];
        let mut row = vec![Ext4::ZERO; d];
        for i in 0..n {
            digests.fill_digests(chip, |j| main[j][i], &mut row);
            for (j, digest) in row.iter().enumerate() {
                for k in 0..4 {
                    cols[4 * j + k][i] = digest.0[k];
                }
            }
        }
        cols
    }

    /// Each task owns a disjoint tile and computes a local exclusive sum.
    /// The only data shared between tiles are the ordered totals.
    pub(crate) fn from_segments(
        rows: &RuleRows<'_>,
        n: usize,
        digests: &AstDigestLookup,
        alpha: Ext4,
        beta: Ext4,
        backend: &dyn ComputeBackend,
        parallel: bool,
    ) -> Result<Self, SsdError> {
        let chip = ChipKind::ProofRuleTable;
        let width = chip.num_aux_cols();
        let mut cols = vec![vec![F::ZERO; n]; width];
        let mut windows = rows.windows();
        let (lanes, _permit) = if parallel { rows.workers() } else { (1, None) };
        let mut total = Ext4::ZERO;
        let mut cursor = 0;
        let scan = |window: &RuleWindow<'_>| {
            window.with_columns(|main| {
                Self::from_slices(chip, main, digests, alpha, beta, backend, false, None)
            })
        };
        // A bounded wave keeps at most one output tile per worker. Rayon
        // preserves the index order when the jobs finish out of order.
        loop {
            let wave: Vec<_> = windows.by_ref().take(lanes).collect();
            if wave.is_empty() {
                break;
            }
            let results = if wave.len() > 1 {
                wave.par_iter().map(scan).collect::<Result<Vec<_>, _>>()?
            } else {
                vec![scan(&wave[0])?]
            };
            for (window, mut local) in wave.into_iter().zip(results) {
                debug_assert_eq!(window.start, cursor);
                let end = cursor + window.count;
                for (column, carry) in local.cols[width - 4..].iter_mut().zip(total.0) {
                    for v in column {
                        *v += carry;
                    }
                }
                for (dst, column) in cols.iter_mut().zip(local.cols) {
                    dst[cursor..end].copy_from_slice(&column);
                }
                total += local.claimed_sum;
                cursor = end;
            }
        }
        // Padded rows have zero slot contributions and keep the last prefix.
        for (column, carry) in cols[width - 4..].iter_mut().zip(total.0) {
            column[cursor..].fill(carry);
        }
        Ok(Self {
            cols,
            claimed_sum: total,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_slices(
        chip: ChipKind,
        main: &[&[F]],
        digests: &AstDigestLookup,
        alpha: Ext4,
        beta: Ext4,
        backend: &dyn ComputeBackend,
        parallel: bool,
        prefetched: Option<Vec<Vec<F>>>,
    ) -> Self {
        let n = main[0].len();
        let width = chip.num_aux_cols();
        let d = chip.num_aux_digests();
        let gpu = backend.gpu_available(n);
        let mut cols = if gpu {
            prefetched.unwrap_or_else(|| Self::gather(chip, main, digests))
        } else {
            drop(prefetched);
            Vec::new()
        };
        cols.resize_with(width, || vec![F::ZERO; n]);
        if gpu {
            if let Some(claimed_sum) = backend.try_logup(chip, main, &mut cols, alpha, beta) {
                return Self { cols, claimed_sum };
            }
            // A failed download may have populated inactive slots.
            for col in &mut cols[4 * d..] {
                col.fill(F::ZERO);
            }
        }
        // Each task writes a disjoint range of every output column.
        let mut blocks: Vec<Vec<&mut [F]>> = (0..n.div_ceil(BLOCK))
            .map(|_| Vec::with_capacity(width))
            .collect();
        for col in &mut cols {
            for (block, dst) in blocks.iter_mut().zip(col.chunks_mut(BLOCK)) {
                block.push(dst);
            }
        }

        let build = |(block, mut dst): (usize, Vec<&mut [F]>)| {
            let len = dst[0].len();
            let mut row = vec![F::ZERO; main.len()];
            let mut ext = vec![Ext4::ZERO; main.len()];
            let mut digs = vec![Ext4::ZERO; d];
            let mut denominators = Vec::new();
            let mut entries = Vec::new();
            let mut slots = Vec::with_capacity(chip.num_logup_slots());
            for i in 0..len {
                for (c, col) in main.iter().enumerate() {
                    row[c] = col[block * BLOCK + i];
                    ext[c] = row[c].into();
                }
                digests.fill_digests(chip, |j| row[j], &mut digs);
                for (j, digest) in digs.iter().enumerate() {
                    for k in 0..4 {
                        dst[4 * j + k][i] = digest.0[k];
                    }
                }
                eval_chip_logup_slots_into(chip, &ext, &digs, alpha, beta, &mut slots);
                for (j, slot) in slots.iter().enumerate() {
                    if !slot.gate.is_zero() && !slot.mult.is_zero() {
                        denominators.push(slot.denom);
                        entries.push((i, 4 * (d + j), slot.mult));
                    }
                }
            }
            let inverses = if parallel && n >= 2 * BLOCK {
                // Other blocks already occupy workers.
                Ext4::batch_inverse(&denominators)
            } else {
                backend.batch_inverse_ext4(&denominators)
            };
            let mut sums = [Ext4::ZERO; BLOCK];
            for ((i, c, m), inv) in entries.into_iter().zip(inverses) {
                let q = m * inv;
                sums[i] += q;
                for k in 0..4 {
                    dst[c + k][i] = q.0[k];
                }
            }
            let mut phi = Ext4::ZERO;
            for (i, sum) in sums[..len].iter().enumerate() {
                for k in 0..4 {
                    dst[width - 4 + k][i] = phi.0[k];
                }
                phi += *sum;
            }
            phi
        };
        let sums: Vec<_> = if parallel && n >= 2 * BLOCK {
            blocks.into_par_iter().enumerate().map(build).collect()
        } else {
            blocks.into_iter().enumerate().map(build).collect()
        };
        // The trace stores the exclusive prefix. Add each preceding block once.
        let mut claimed_sum = Ext4::ZERO;
        for (block, sum) in sums.into_iter().enumerate() {
            if block != 0 {
                for k in 0..4 {
                    for value in &mut cols[width - 4 + k][block * BLOCK..n.min((block + 1) * BLOCK)]
                    {
                        *value += claimed_sum.0[k];
                    }
                }
            }
            claimed_sum += sum;
        }
        Self { cols, claimed_sum }
    }
}
