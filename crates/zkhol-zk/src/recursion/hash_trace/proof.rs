//! One STARK can cover direct permutation requests and Merkle multiproofs.
//! Only the prover reads the sibling paths. Direct requests remain explicit.
use super::{Call, F, HashTrace, Observer, TILE, Tree, WIDTH};
use crate::{
    ChipStarkProof, FriConfig, MerkleProof, StarkError,
    recursion::{component, cpu},
};
use std::{ops::Range, sync::Arc};
use zkhol_backend::HeterogeneousRuntime;
use zkhol_field::{Ext4, Transcript};
use zkhol_ir::{BusId, ChipKind, PublicStatement, rlc_tuple, semantics::hash};
use zkhol_store::MemoryBudget;

const CHIP: ChipKind = ChipKind::Permutation;

pub struct Batch<'a> {
    requests: Option<(&'a HashTrace, Range<usize>)>,
    trees: &'a [Tree<'a>],
    cfg: &'a FriConfig,
    rows: usize,
    height: usize,
}

impl<'a> Batch<'a> {
    /// Select a contiguous range of direct requests and an ordered list of trees.
    pub fn new(
        cfg: &'a FriConfig,
        requests: Option<(&'a HashTrace, Range<usize>)>,
        trees: &'a [Tree<'a>],
    ) -> Result<Self, StarkError> {
        let invalid = || StarkError::VerificationFailed("invalid permutation batch".into());
        let mut rows = 0;
        if let Some((trace, range)) = &requests {
            let len = trace
                .blocks
                .last()
                .map_or(0, |b| (trace.blocks.len() - 1) * TILE + b.calls.len());
            if range.is_empty() || range.end > len {
                return Err(invalid());
            }
            rows = range.len();
        }
        for tree in trees {
            rows = rows.checked_add(tree.parents()?).ok_or_else(invalid)?;
        }
        if !cfg.supported() || !(1..=PublicStatement::MAX_TABLE_ROWS).contains(&rows) {
            return Err(invalid());
        }
        Ok(Self {
            height: cfg.trace_rows(rows.next_power_of_two()),
            rows,
            requests,
            trees,
            cfg,
        })
    }

    fn calls(&self) -> impl Iterator<Item = &Call> {
        self.requests.iter().flat_map(|(trace, range)| {
            range
                .clone()
                .map(|i| &trace.blocks[i / TILE].calls[i % TILE])
        })
    }

    fn transcript(&self) -> Transcript {
        let mut t = Transcript::new(b"zkHOL::Verifier::Permutation");
        self.cfg.absorb(&mut t);
        let range = self.requests.as_ref().map_or(0..0, |(_, r)| r.clone());
        t.absorb_u64(range.start as u64);
        t.absorb_u64(range.end as u64);
        for call in self.calls() {
            t.absorb_base(F::new(call.role as u32));
            t.absorb_slice(&call.input);
            t.absorb_slice(&call.output);
        }
        t.absorb_u64(self.trees.len() as u64);
        for tree in self.trees {
            tree.absorb(&mut t);
        }
        t
    }

    /// Provide one private multiproof for each tree, in the same order.
    pub fn prove(
        &self,
        paths: &[&MerkleProof],
        rt: &HeterogeneousRuntime,
    ) -> Result<ChipStarkProof, StarkError> {
        if self
            .requests
            .as_ref()
            .is_some_and(|(trace, _)| !Arc::ptr_eq(&trace.budget, &rt.budget))
            || paths.len() != self.trees.len()
        {
            return Err(StarkError::VerificationFailed(
                "inconsistent permutation inputs or runtime budget".into(),
            ));
        }
        let mut table = component::table((CHIP, self.height), rt)?;
        for (i, call) in self.calls().enumerate() {
            table.push_row(&hash::direct(i + 1, call.input).0);
        }
        for (i, (tree, path)) in self.trees.iter().zip(paths).enumerate() {
            tree.append(i + 1, path, &mut table)?;
        }
        if table.num_rows() != self.rows {
            return Err(StarkError::VerificationFailed(
                "incorrect permutation row count".into(),
            ));
        }
        table.pad_to_power_of_two(self.height);
        let ([proof], [_, alpha, beta]) =
            cpu::prove_component(&mut [(CHIP, table)], self.cfg, rt, self.transcript())?;
        self.check_balance(&proof, alpha, beta)?;
        Ok(proof)
    }

    pub fn verify(&self, proof: &ChipStarkProof) -> Result<(), StarkError> {
        self.check(proof, &mut ())
    }

    /// Collect the chip-local calls for sizing and proving the next level.
    pub fn verify_and_collect(
        &self,
        proof: &ChipStarkProof,
        budget: Arc<MemoryBudget>,
    ) -> Result<HashTrace, StarkError> {
        HashTrace::record(budget, |sink| self.check(proof, sink))
    }

    fn check(
        &self,
        proof: &ChipStarkProof,
        observer: &mut impl Observer,
    ) -> Result<(), StarkError> {
        let [_, alpha, beta] = component::check(
            self.transcript(),
            self.cfg,
            &[(CHIP, self.height)],
            std::slice::from_ref(proof),
            observer,
        )?;
        self.check_balance(proof, alpha, beta)
    }

    fn check_balance(
        &self,
        proof: &ChipStarkProof,
        alpha: Ext4,
        beta: Ext4,
    ) -> Result<(), StarkError> {
        // Build the request side independently from the native input and
        // output. Local IDs distinguish repeated calls and fix their order.
        let mut sum = Ext4::ZERO;
        for (i, call) in self.calls().enumerate() {
            let mut tuple = [Ext4::ZERO; 1 + 2 * WIDTH];
            tuple[0] = Ext4::from_base(F::from(i + 1));
            tuple[1..=WIDTH].copy_from_slice(&call.input.map(Ext4::from_base));
            tuple[1 + WIDTH..].copy_from_slice(&call.output.map(Ext4::from_base));
            let denom = rlc_tuple(BusId::Permutation, &tuple, alpha, beta);
            sum += denom.try_inv().ok_or_else(|| {
                StarkError::VerificationFailed("zero permutation denominator".into())
            })?;
        }
        for (i, tree) in self.trees.iter().enumerate() {
            sum += tree.sum(i + 1, alpha, beta)?;
        }
        if sum != proof.claimed_logup_sum {
            return Err(StarkError::VerificationFailed(
                "incorrect permutation lookup sum".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fri::{fri_prove, fri_verify, layer_indices};
    use crate::schedule::Cost;
    use zkhol_field::poseidon2_hash;

    #[test]
    fn streamed_batch_combines_transcript_and_all_fri_openings() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap()
            .install(|| {
                let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
                let cfg = FriConfig {
                    zero_knowledge: true,
                    num_queries: 4,
                    ..Default::default()
                };
                let n: usize = 512;
                let shift = F::new(31);
                let omega = F::two_adic_generator(n.ilog2() as usize);
                let evals = std::iter::successors(Some(shift), |&x| Some(x * omega))
                    .take(n)
                    .map(|x| Ext4::from_base(x.pow(23)))
                    .collect();
                let (fri, queries) = fri_prove(
                    evals,
                    shift,
                    &cfg,
                    &mut Transcript::new(b"batch"),
                    rt.backend.as_ref(),
                );
                let calls = HashTrace::record(rt.budget.clone(), |sink| {
                    let mut t = Transcript::with_observer(b"batch", sink);
                    fri_verify(&fri, n, shift, &cfg, &mut t).unwrap();
                    Ok(())
                })
                .unwrap();
                // Reuse the distinct first-half positions and the ordered second half.
                let positions = (0..fri.layers.len())
                    .map(|r| layer_indices(&queries, n >> (r + 1)))
                    .collect::<Vec<_>>();
                let leaves = fri
                    .layers
                    .iter()
                    .map(|layer| {
                        (0..2)
                            .flat_map(|i| {
                                layer
                                    .pairs
                                    .iter()
                                    .map(move |pair| poseidon2_hash(&pair[i].0))
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let trees = (0..fri.layers.len())
                    .map(|r| Tree {
                        root: fri.layer_roots[r],
                        size: n >> r,
                        indices: &positions[r],
                        leaves: &leaves[r],
                    })
                    .collect::<Vec<_>>();
                let paths = fri
                    .layers
                    .iter()
                    .map(|layer| &layer.proof)
                    .collect::<Vec<_>>();
                let batch = Batch::new(&cfg, Some((&calls, 0..4)), &trees).unwrap();
                assert_eq!(batch.rows, 4 + calls.counts().parents);
                let cost = Cost::new(CHIP, batch.height, &cfg).unwrap();
                let input = (batch.height * hash::COLUMNS * size_of::<F>()) as u64;
                let need = input + cost.plan + cost.proof + cost.minimum_workspace();
                let retained = rt.budget.stats().reserved_bytes;
                let guard = rt
                    .budget
                    .try_reserve(rt.budget.available() - need, "other worker")
                    .unwrap();
                let proof = batch.prove(&paths, &rt).unwrap();
                drop(guard);
                assert!(rt.budget.stats().total_ssd_writes > 0);
                assert_eq!(rt.budget.stats().reserved_bytes, retained);
                batch.verify(&proof).unwrap();
                drop(calls);
                assert_eq!(rt.budget.stats().reserved_bytes, 0);
            });
    }
}
