//! Public inputs for the pre-FRI transcript and the DEEP linear form.
//! The two consumers generate the same schedule from the table metadata.
use super::*;
use crate::stark::{CHIP_DOMAIN, ChipDraws};
use zkhol_field::{Digest, poseidon2_hash_bytes};
use zkhol_ir::semantics::fri::input::Input;

struct Block {
    words: Digest,
    draws: [Option<Ext4>; 2],
}

struct Query {
    index: usize,
    count: usize,
    offset: Ext4,
    row_factor: Ext4,
    quotient_factor: Ext4,
    hiding: [Ext4; RATE],
}

/// Select one rate block of a private opening.
#[cfg_attr(not(feature = "prover"), allow(dead_code))]
pub(super) struct Source {
    pub slot: usize,
    pub tree: usize,
    pub start: usize,
}

pub(super) struct Plan {
    prefix: Vec<Block>,
    pub roots: Vec<Digest>,
    pub indices: Vec<usize>,
    queries: Vec<Query>,
    widths: [usize; 4],
    powers: Vec<Ext4>,
    pub depth: usize,
    #[cfg(feature = "prover")]
    pub draws: ChipDraws,
}

// Full absorb blocks permute immediately. A subsequent squeeze always
// permutes once more, including when the input has no partial block.
fn phase(blocks: &mut Vec<Block>, words: impl IntoIterator<Item = F>, draws: [Option<Ext4>; 2]) {
    let mut block = [F::ZERO; RATE];
    let mut fill = 0;
    for word in words {
        block[fill] = word;
        fill += 1;
        if fill == RATE {
            blocks.push(Block {
                words: block,
                draws: [None; 2],
            });
            fill = 0;
            block = [F::ZERO; RATE];
        }
    }
    blocks.push(Block {
        words: block,
        draws,
    });
}

impl Plan {
    pub fn new<T, P>(
        chip: &ChipStarkProof<T, P>,
        global: [Ext4; 3],
        cfg: &FriConfig,
        draws: ChipDraws,
        claim: &Claim,
    ) -> Result<Self, StarkError> {
        let width = chip.num_main_cols + chip.num_aux_cols + chip.ood.quot_at_z.len();
        let mut prefix = Vec::with_capacity(width + 20);
        phase(
            &mut prefix,
            poseidon2_hash_bytes(CHIP_DOMAIN)
                .into_iter()
                .chain(chip.header(cfg, global)),
            [Some(draws.lambda), None],
        );
        phase(&mut prefix, chip.quotient_root, [Some(draws.z), None]);
        phase(
            &mut prefix,
            chip.evaluations().flat_map(|x| x.0),
            [Some(draws.eta), draws.hiding.map(|pair| pair[0])],
        );
        if let Some([_, randomizer]) = draws.hiding {
            phase(&mut prefix, [], [Some(randomizer), None]);
        }

        let mut roots = vec![chip.main_root, chip.aux_root, chip.quotient_root];
        let mut local = Ext4::ZERO;
        let mut shared = Ext4::ZERO;
        let mut masks = [Ext4::ZERO; 8];
        if let (Some(h), Some([r, _])) = (&chip.hiding, draws.hiding) {
            roots.push(h.root);
            let mut power = Ext4::ONE;
            for w in &mut masks {
                power *= r;
                *w = power;
            }
            for i in 0..4 {
                local += masks[i] * h.local[i];
                shared += masks[i + 4] * h.shared[i];
            }
        }
        let ood = &chip.ood;
        let widths = [
            chip.num_main_cols,
            chip.num_aux_cols,
            ood.quot_at_z.len(),
            16,
        ];
        let powers: Vec<_> = std::iter::successors(Some(Ext4::ONE), |&p| Some(p * draws.eta))
            .take(widths[..3].iter().sum())
            .collect();
        let at_z: Ext4 = ood
            .main_at_z
            .iter()
            .chain(&ood.aux_at_z)
            .chain(&ood.quot_at_z)
            .zip(&powers)
            .map(|(&a, &b)| a * b)
            .sum();
        let at_gz: Ext4 = ood
            .main_at_gz
            .iter()
            .chain(&ood.aux_at_gz)
            .zip(&powers)
            .map(|(&a, &b)| a * b)
            .sum();
        let size = claim.domain_size;
        let depth = size.ilog2() as usize;
        let omega = F::two_adic_generator(depth);
        let g = F::two_adic_generator(chip.domain_size.ilog2() as usize);
        let mut ordered: Vec<_> = claim.queries.iter().map(|&(i, _)| i).collect();
        ordered.sort_unstable();
        let mut indices = Vec::with_capacity(ordered.len());
        let mut queries = Vec::with_capacity(ordered.len());
        for group in ordered.chunk_by(|a, b| a == b) {
            let index = group[0];
            let x = Ext4::from_base(F::new(GENERATOR) * omega.pow(index as u64));
            let inv_z = (x - draws.z).try_inv().ok_or_else(invalid)?;
            let inv_gz = (x - draws.z.mul_base(g)).try_inv().ok_or_else(invalid)?;
            let mut offset = -(at_z * inv_z + at_gz * inv_gz);
            let mut hiding = [Ext4::ZERO; RATE];
            if let Some([_, noise]) = draws.hiding {
                let inv_shared = (x - global[0].mul_base(g.inv()))
                    .try_inv()
                    .ok_or_else(invalid)?;
                offset -= local * inv_z + shared * inv_shared;
                for i in 0..4 {
                    hiding[i] = masks[i] * inv_z + masks[i + 4] * inv_shared;
                    let mut basis = Ext4::ZERO;
                    basis.0[i] = F::ONE;
                    hiding[4 + i] = noise * basis;
                }
            }
            indices.push(index);
            queries.push(Query {
                index,
                count: group.len(),
                offset,
                row_factor: inv_z + inv_gz,
                quotient_factor: inv_z,
                hiding,
            });
        }
        Ok(Self {
            prefix,
            roots,
            indices,
            queries,
            widths,
            powers,
            depth,
            #[cfg(feature = "prover")]
            draws,
        })
    }

    fn blocks_per_query(&self) -> usize {
        self.widths[..self.roots.len()]
            .iter()
            .map(|w| w.div_ceil(RATE))
            .sum()
    }

    pub fn blocks(&self) -> usize {
        self.prefix.len() + self.queries.len() * self.blocks_per_query()
    }

    /// Last block of each leaf for one commitment, in sorted query order.
    #[cfg(feature = "prover")]
    pub fn leaf_rows(&self, k: usize) -> impl Iterator<Item = usize> {
        let offset = self.prefix.len()
            + self.widths[..=k]
                .iter()
                .map(|w| w.div_ceil(RATE))
                .sum::<usize>()
            - 1;
        (offset..self.blocks()).step_by(self.blocks_per_query())
    }

    pub fn absorb(&self, t: &mut Transcript) {
        t.absorb_u64(self.prefix.len() as u64);
        for block in &self.prefix {
            t.absorb_digest(&block.words);
            for &value in block.draws.iter().flatten() {
                t.absorb_ext4(value);
            }
        }
    }

    /// Iterate in public schedule order. Only the witness builder reads
    /// the source rows. A layer of salts has zero DEEP weights.
    pub fn visit(&self, child: usize, tree: usize, mut emit: impl FnMut(Input, Option<Source>)) {
        for (i, block) in self.prefix.iter().enumerate() {
            emit(
                Input {
                    reset: i == 0,
                    child,
                    seed: i + 1 == self.prefix.len(),
                    prefix: true,
                    block: block.words,
                    draws: block.draws,
                    width: RATE,
                    ..Default::default()
                },
                None,
            );
        }
        for (slot, q) in self.queries.iter().enumerate() {
            let mut base = 0;
            for (k, &len) in self.widths[..self.roots.len()].iter().enumerate() {
                for start in (0..len).step_by(RATE) {
                    let width = RATE.min(len - start);
                    let begin = k == 0 && start == 0;
                    let leaf = start + width == len;
                    let last = leaf && k + 1 == self.roots.len();
                    let mut weights = [Ext4::ZERO; RATE];
                    if k < 3 {
                        let scale = if k == 2 {
                            q.quotient_factor
                        } else {
                            q.row_factor
                        };
                        for (i, w) in weights[..width].iter_mut().enumerate() {
                            *w = self.powers[base + start + i] * scale;
                        }
                    } else if start == 0 {
                        weights = q.hiding;
                    }
                    emit(
                        Input {
                            reset: start == 0,
                            tag: len,
                            child,
                            tree: tree + k,
                            depth: self.depth,
                            index: q.index,
                            leaf,
                            begin,
                            count: if last { q.count } else { 0 },
                            offset: if begin { q.offset } else { Ext4::ZERO },
                            width,
                            weights,
                            ..Default::default()
                        },
                        Some(Source {
                            slot,
                            tree: k,
                            start,
                        }),
                    );
                }
                base += len;
            }
        }
    }
}
