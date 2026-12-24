//! One pair of verifier STARKs authenticates all child transcripts,
//! private table openings, DEEP compositions and FRI proofs.
use super::{Batch, Claim, F, Plan, WIDTH, invalid};
use crate::{
    ChipStarkProof, FriConfig, StarkError, ZkHolProof, recursion::verify_tables, stark::ChipDraws,
};
use serde::{Deserialize, Serialize};
use zkhol_field::Ext4;
use zkhol_ir::PublicStatement;

/// The caller checks these challenge words against the transcript AIR.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableQueries {
    pub positions: Vec<usize>,
    pub draws: ChipDraws,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregatedProof {
    pub program: ZkHolProof<TableQueries, ()>,
    pub fri: [ChipStarkProof; 2],
}

fn check_policy<T, P>(
    program: &ZkHolProof<T, P>,
    expected: &PublicStatement,
    cfg: &FriConfig,
) -> Result<(), StarkError> {
    if &program.statement != expected || &program.fri_cfg != cfg {
        return Err(StarkError::VerificationFailed(
            "unexpected public statement or FRI settings".into(),
        ));
    }
    Ok(())
}

impl AggregatedProof {
    /// Check the program and both verifier tables against an application
    /// statement and query policy. Both inputs must come from the caller.
    pub fn verify(&self, expected: &PublicStatement, cfg: &FriConfig) -> Result<(), StarkError> {
        check_policy(&self.program, expected, cfg)?;
        let mut claims = Vec::new();
        let mut plans = Vec::new();
        verify_tables(&self.program, &mut |chip, challenges, cfg| {
            chip.check_shape(cfg)?;
            let size = chip.domain_size * cfg.blowup;
            let positions = &chip.fri.positions;
            if positions.len() != cfg.num_queries
                || positions.iter().any(|&i| i >= size)
                || !chip.openings.is_empty()
                || chip.hiding.as_ref().is_some_and(|h| !h.rows.is_empty())
            {
                return Err(invalid());
            }
            let draws = chip.fri.draws;
            chip.check_ood(challenges, cfg, draws)?;
            // The private seed and DEEP values come from the input AIR.
            // Only the positions enter the public part of each sample.
            let claim = Claim {
                state: [F::ZERO; WIDTH],
                domain_size: size,
                queries: positions.iter().map(|&i| (i, Ext4::ZERO)).collect(),
            };
            plans.push(Plan::new(chip, challenges, cfg, draws, &claim)?);
            claims.push(claim);
            Ok(())
        })?;
        Batch::with_plans(cfg, &claims, &plans)?.verify(&self.fri)
    }
}

#[cfg(feature = "prover")]
mod prover {
    use super::super::prover::PrivateRows;
    use super::*;
    use crate::stark::verify_chip_observed;
    use crate::{AggregationTree, FriProof, SegmentProof, schedule::Cost, stark::HidingProof};
    use zkhol_backend::HeterogeneousRuntime;

    impl AggregatedProof {
        /// Verify and consume the program proof. The resulting artifact
        /// contains no layer roots, paths, pairs or coefficients of a child.
        pub fn aggregate(
            program: ZkHolProof,
            expected: &PublicStatement,
            cfg: &FriConfig,
            rt: &HeterogeneousRuntime,
        ) -> Result<Self, StarkError> {
            check_policy(&program, expected, cfg)?;
            let mut claims = Vec::new();
            let mut retained = Vec::new();
            let mut temporary = Vec::new();
            let mut plans = Vec::new();
            verify_tables(&program, &mut |chip, challenges, cfg| {
                chip.check_shape(cfg)?;
                let cost = Cost::new(chip.chip, chip.domain_size, cfg)?;
                let width = chip.num_main_cols + chip.num_aux_cols + 12;
                let queries = cfg.num_queries as u64;
                let private_bytes = cost.authentication
                    + queries * 4 * (width as u64 + 16 * cfg.zero_knowledge as u64);
                // The plan stores the message blocks, column powers and
                // one record per distinct query. Weights stream by block.
                let plan_bytes = 8192 + 112 * width as u64 + 384 * queries;
                let mut body = rt.budget.try_reserve(
                    cost.proof - private_bytes + plan_bytes,
                    "program commitments and verifier schedule",
                )?;
                let mut temporary_rows = rt
                    .budget
                    .try_reserve(private_bytes, "private rows, paths and FRI layers")?;
                let (claim, draws) = verify_chip_observed(chip, challenges, cfg, &mut ())?;
                plans.push(Plan::new(chip, challenges, cfg, draws, &claim)?);
                claims.push(claim);
                body.mark_resident();
                temporary_rows.mark_resident();
                retained.push(body);
                temporary.push(temporary_rows);
                Ok(())
            })?;
            let mut witnesses = Vec::with_capacity(claims.len());
            let mut rows = Vec::with_capacity(claims.len());
            let tree = extract(
                program.tree,
                &mut claims.iter().zip(&plans),
                &mut witnesses,
                &mut rows,
            )?;
            let batch = Batch::with_plans(cfg, &claims, &plans)?;
            let tables = batch.witness(&witnesses.iter().collect::<Vec<_>>(), &rows, rt)?;
            drop((witnesses, rows, temporary));
            let fri = batch.prove_tables(tables, rt)?;
            Ok(Self {
                program: ZkHolProof {
                    statement: program.statement,
                    fri_cfg: program.fri_cfg,
                    tree,
                    root_digest: program.root_digest,
                },
                fri,
            })
        }
    }

    // Move the openings and OOD vectors without copying their contents.
    fn extract<'a>(
        tree: AggregationTree,
        claims: &mut impl Iterator<Item = (&'a Claim, &'a Plan)>,
        witnesses: &mut Vec<FriProof>,
        rows: &mut Vec<PrivateRows>,
    ) -> Result<AggregationTree<TableQueries, ()>, StarkError> {
        match tree {
            AggregationTree::Leaf(seg) => {
                let mut chip_proofs = Vec::with_capacity(seg.chip_proofs.len());
                for cp in seg.chip_proofs {
                    let (claim, plan) = claims.next().ok_or_else(invalid)?;
                    witnesses.push(cp.fri);
                    let mut private = PrivateRows {
                        openings: cp.openings,
                        masks: Vec::new(),
                        paths: vec![cp.main_proof, cp.aux_proof, cp.quot_proof],
                    };
                    let hiding = cp.hiding.map(|h| {
                        private.paths.push(h.path);
                        private.masks = h.rows;
                        HidingProof {
                            root: h.root,
                            local: h.local,
                            shared: h.shared,
                            rows: Vec::new(),
                            path: (),
                        }
                    });
                    rows.push(private);
                    chip_proofs.push(ChipStarkProof {
                        chip: cp.chip,
                        domain_size: cp.domain_size,
                        num_main_cols: cp.num_main_cols,
                        num_aux_cols: cp.num_aux_cols,
                        main_root: cp.main_root,
                        aux_root: cp.aux_root,
                        quotient_root: cp.quotient_root,
                        claimed_logup_sum: cp.claimed_logup_sum,
                        hiding,
                        ood: cp.ood,
                        openings: Vec::new(),
                        main_proof: (),
                        aux_proof: (),
                        quot_proof: (),
                        fri: TableQueries {
                            positions: claim.queries.iter().map(|&(i, _)| i).collect(),
                            draws: plan.draws,
                        },
                    });
                }
                Ok(AggregationTree::Leaf(Box::new(SegmentProof {
                    segment_id: seg.segment_id,
                    proof_step_range: seg.proof_step_range,
                    chip_proofs,
                    segment_logup_sum: seg.segment_logup_sum,
                    segment_digest: seg.segment_digest,
                })))
            }
            AggregationTree::Branch {
                left,
                right,
                combined_logup_sum,
                combined_steps,
                combined_digest,
            } => Ok(AggregationTree::Branch {
                left: Box::new(extract(*left, claims, witnesses, rows)?),
                right: Box::new(extract(*right, claims, witnesses, rows)?),
                combined_logup_sum,
                combined_steps,
                combined_digest,
            }),
        }
    }
}
