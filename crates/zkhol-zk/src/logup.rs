use rayon::prelude::*;
use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear as F, Ext4};
use zkhol_ir::{AstDigestLookup, ChipKind, eval_chip_logup_slots_into};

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
        Self::from_slices(chip, &cols, digests, alpha, beta, backend, true)
    }

    pub(crate) fn from_slices(
        chip: ChipKind,
        main: &[&[F]],
        digests: &AstDigestLookup,
        alpha: Ext4,
        beta: Ext4,
        backend: &dyn ComputeBackend,
        parallel: bool,
    ) -> Self {
        let n = main[0].len();
        let width = chip.num_aux_cols();
        let d = chip.num_aux_digests();
        let mut cols = vec![vec![F::ZERO; n]; width];
        if backend.gpu_available(n) {
            // Gather the irregular AST lookups on the host. The device needs
            // only the selected digests, independent of the size of the DAG.
            if d != 0 {
                let mut row = vec![F::ZERO; main.len()];
                for i in 0..n {
                    for (dst, col) in row.iter_mut().zip(main) {
                        *dst = col[i];
                    }
                    for (j, digest) in digests.row_digests(chip, &row).iter().enumerate() {
                        for k in 0..4 {
                            cols[4 * j + k][i] = digest.0[k];
                        }
                    }
                }
            }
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
            let mut denominators = Vec::new();
            let mut entries = Vec::new();
            let mut slots = Vec::with_capacity(chip.num_logup_slots());
            for i in 0..len {
                for (c, col) in main.iter().enumerate() {
                    row[c] = col[block * BLOCK + i];
                    ext[c] = row[c].into();
                }
                let digs = digests.row_digests(chip, &row);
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
