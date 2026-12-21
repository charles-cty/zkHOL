use crate::fri::FriConfig;
use crate::merkle::MerkleTree;
use crate::stark::{ChipStarkProof, StarkError, prove_chip_stark, verify_chip_stark};
use serde::{Deserialize, Serialize};
use zkhol_backend::HeterogeneousRuntime;
use zkhol_field::{
    BabyBear, Digest, Ext4, GENERATOR, Transcript, poseidon2_compress, poseidon2_hash,
    poseidon2_hash_bytes,
};
use zkhol_ir::{ChipKind, PublicStatement, RelationalIrProgram};

const PROGRAM_DOMAIN: &[u8] = b"zkHOL::GlobalProgram::v3";

/// Cryptographic proof of a single memory-bounded topological DAG segment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentProof {
    pub segment_id: usize,
    pub proof_step_range: (usize, usize),
    pub chip_proofs: Vec<ChipStarkProof>,
    /// Sum of `claimed_logup_sum` across all chips in this segment.
    pub segment_logup_sum: Ext4,
    /// Poseidon2 digest binding all chip roots & LogUp sums in this segment.
    pub segment_digest: Digest,
}

/// Binary recursive aggregation tree node folding segment proofs into a single succinct root.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum AggregationTree {
    Leaf(Box<SegmentProof>),
    Branch {
        left: Box<AggregationTree>,
        right: Box<AggregationTree>,
        combined_logup_sum: Ext4,
        combined_steps: usize,
        combined_digest: Digest,
    },
}

impl AggregationTree {
    pub fn logup_sum(&self) -> Ext4 {
        match self {
            AggregationTree::Leaf(s) => s.segment_logup_sum,
            AggregationTree::Branch {
                combined_logup_sum, ..
            } => *combined_logup_sum,
        }
    }

    pub fn digest(&self) -> Digest {
        match self {
            AggregationTree::Leaf(s) => s.segment_digest,
            AggregationTree::Branch {
                combined_digest, ..
            } => *combined_digest,
        }
    }

    pub fn steps(&self) -> usize {
        match self {
            AggregationTree::Leaf(s) => s.proof_step_range.1 - s.proof_step_range.0,
            AggregationTree::Branch { combined_steps, .. } => *combined_steps,
        }
    }

    pub fn num_leaves(&self) -> usize {
        match self {
            AggregationTree::Leaf(_) => 1,
            AggregationTree::Branch { left, right, .. } => left.num_leaves() + right.num_leaves(),
        }
    }

    /// Collect all leaf main roots in deterministic segment order for Fiat-Shamir replay.
    pub fn collect_main_roots(&self, out: &mut Vec<(usize, ChipKind, Digest)>) {
        match self {
            AggregationTree::Leaf(seg) => {
                for cp in &seg.chip_proofs {
                    out.push((seg.segment_id, cp.chip, cp.main_root));
                }
            }
            AggregationTree::Branch { left, right, .. } => {
                left.collect_main_roots(out);
                right.collect_main_roots(out);
            }
        }
    }
}

/// Complete end-to-end cryptographically hardened zkHOL Zero-Knowledge Proof artifact.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkHolProof {
    pub statement: PublicStatement,
    pub fri_cfg: FriConfig,
    pub tree: AggregationTree,
    pub root_digest: Digest,
}

fn absorb_statement(transcript: &mut Transcript, stmt: &PublicStatement) {
    transcript.absorb_u64(stmt.total_proof_steps as u64);
    transcript.absorb_u64(stmt.total_compute_steps as u64);
    transcript.absorb_u64(stmt.exported_theorems.len() as u64);
    for thm in &stmt.exported_theorems {
        let nd = poseidon2_hash_bytes(thm.name.as_bytes());
        transcript.absorb_digest(&nd);
        // Bind full canonical ASTs into the global transcript before sampling `zeta`!
        let ast_json = serde_json::to_vec(&(&thm.hyps_ast, &thm.concl_ast))
            .expect("AST serialization cannot fail");
        let ad = poseidon2_hash_bytes(&ast_json);
        transcript.absorb_digest(&ad);
    }
    transcript.absorb_u64(stmt.axioms_used.len() as u64);
    for ax in &stmt.axioms_used {
        let ld = poseidon2_hash_bytes(ax.label.as_bytes());
        transcript.absorb_digest(&ld);
        let ast_json = serde_json::to_vec(&ax.prop_ast).expect("AST serialization cannot fail");
        let ad = poseidon2_hash_bytes(&ast_json);
        transcript.absorb_digest(&ad);
    }
}

fn compute_segment_digest(seg_id: usize, chips: &[ChipStarkProof], logup_sum: Ext4) -> Digest {
    let mut elems = Vec::with_capacity(chips.len() * 26 + 8);
    elems.push(BabyBear::from_u64(seg_id as u64));
    elems.extend_from_slice(&logup_sum.0);
    for cp in chips {
        elems.push(BabyBear::new(cp.chip as u32));
        elems.push(BabyBear::from_u64(cp.domain_size as u64));
        elems.extend_from_slice(&cp.main_root);
        elems.extend_from_slice(&cp.aux_root);
        elems.extend_from_slice(&cp.quotient_root);
    }
    poseidon2_hash(&elems)
}

/// Prove an entire `RelationalIrProgram` across all segments with adaptive RAM<->SSD spilling,
/// AST-hash Schwartz-Zippel commitment `H_zeta`, in-row algebraically bound LogUp, and binary aggregation!
pub fn prove_zkhol_program(
    ir: &mut RelationalIrProgram,
    fri_cfg: FriConfig,
    rt: &HeterogeneousRuntime,
) -> Result<ZkHolProof, StarkError> {
    let shift = BabyBear::new(GENERATOR);

    // Phase 1: Commit to ALL main trace Merkle roots across ALL non-empty chips BEFORE sampling
    // global Fiat-Shamir challenges `(zeta, alpha, beta)`.
    let mut global_transcript = Transcript::new(PROGRAM_DOMAIN);
    absorb_statement(&mut global_transcript, &ir.statement);

    for seg in ir.segments.iter_mut() {
        for (chip, tbl) in seg.tables.iter() {
            let raw_slices = tbl
                .all_col_slices()
                .expect("freshly lowered table must reside in RAM");
            let has_active = raw_slices[0].iter().any(|&v| !v.is_zero());
            if !has_active {
                continue;
            }
            let lde = rt
                .backend
                .coset_lde_columns(&raw_slices, fri_cfg.blowup, shift);
            let leaves = rt.backend.hash_matrix_rows(&lde);
            let tree = MerkleTree::build(&leaves, rt.backend.as_ref());
            let main_root = tree.root();

            global_transcript.absorb_u64(seg.segment_id as u64);
            global_transcript.absorb_u64(*chip as u64);
            global_transcript.absorb_digest(&main_root);
        }

        // Adaptive memory governor: spill cold segments to Tier-2 SSD when under pressure
        for (_, tbl) in seg.tables.iter_mut() {
            let _ = tbl.spill_if_under_pressure(&rt.ssd);
        }
    }

    // Derive global challenges AFTER all main traces & public AST statements are committed!
    let zeta = global_transcript.challenge_ext4();
    let alpha = global_transcript.challenge_ext4();
    let beta = global_transcript.challenge_ext4();

    // Precompute canonical bottom-up AST hashes H_zeta for all interned types/terms/hyps
    let ast_digests = ir.compute_ast_digests(zeta);

    // Phase 2: Prove each segment (reloading from SSD if spilled, spilling after done)
    let mut leaves: Vec<AggregationTree> = Vec::with_capacity(ir.segments.len());

    for seg in ir.segments.iter_mut() {
        let mut chip_proofs = Vec::with_capacity(seg.tables.len());
        let mut seg_logup_sum = Ext4::ZERO;

        for (chip, tbl) in seg.tables.iter_mut() {
            if tbl.is_spilled() {
                tbl.reload_from_ssd(&rt.ssd).map_err(|e| {
                    StarkError::VerificationFailed(format!("SSD reload error: {e}"))
                })?;
            }
            let raw_cols: Vec<Vec<BabyBear>> = tbl
                .all_col_slices()
                .expect("reloaded table must be in RAM")
                .into_iter()
                .map(|s| s.to_vec())
                .collect();
            let has_active = raw_cols[0].iter().any(|&v| !v.is_zero());
            if !has_active {
                continue;
            }

            let cp = prove_chip_stark(
                *chip,
                &raw_cols,
                &ast_digests,
                zeta,
                alpha,
                beta,
                &fri_cfg,
                rt.backend.as_ref(),
            )?;
            seg_logup_sum += cp.claimed_logup_sum;
            chip_proofs.push(cp);

            let _ = tbl.spill_if_under_pressure(&rt.ssd);
        }

        let segment_digest = compute_segment_digest(seg.segment_id, &chip_proofs, seg_logup_sum);
        leaves.push(AggregationTree::Leaf(Box::new(SegmentProof {
            segment_id: seg.segment_id,
            proof_step_range: seg.proof_step_range,
            chip_proofs,
            segment_logup_sum: seg_logup_sum,
            segment_digest,
        })));
    }

    // Phase 3: Binary-tree recursive aggregation folding pairs into a single root
    let tree = fold_aggregation_tree(leaves);
    let root_digest = tree.digest();

    Ok(ZkHolProof {
        statement: ir.statement.clone(),
        fri_cfg,
        tree,
        root_digest,
    })
}

fn fold_aggregation_tree(mut nodes: Vec<AggregationTree>) -> AggregationTree {
    assert!(!nodes.is_empty());
    while nodes.len() > 1 {
        let mut next = Vec::with_capacity(nodes.len().div_ceil(2));
        let mut it = nodes.into_iter();
        while let Some(left) = it.next() {
            if let Some(right) = it.next() {
                let combined_logup_sum = left.logup_sum() + right.logup_sum();
                let combined_steps = left.steps() + right.steps();
                let combined_digest = poseidon2_compress(&left.digest(), &right.digest());
                next.push(AggregationTree::Branch {
                    left: Box::new(left),
                    right: Box::new(right),
                    combined_logup_sum,
                    combined_steps,
                    combined_digest,
                });
            } else {
                next.push(left);
            }
        }
        nodes = next;
    }
    nodes.pop().unwrap()
}

/// Cryptographically verify a complete hardened `ZkHolProof`:
/// 1. Replays global Fiat-Shamir transcript from canonical public ASTs + committed main roots -> `(zeta, alpha, beta)`.
/// 2. Verifies EVERY chip STARK (Main AIR + AST H_zeta recurrences + In-Row LogUp + Merkle + FRI).
/// 3. Verifies recursive digest & LogUp accumulator folding at every aggregation branch.
/// 4. Computes `public_logup_sum(zeta, alpha, beta)` independently from visible ASTs and asserts
///    Global LogUp Conservation: `tree.logup_sum() + public_logup_sum == 0 ∈ F_{p^4}`.
pub fn verify_zkhol_proof(proof: &ZkHolProof) -> Result<(), StarkError> {
    let mut main_roots = Vec::new();
    proof.tree.collect_main_roots(&mut main_roots);

    let mut global_transcript = Transcript::new(PROGRAM_DOMAIN);
    absorb_statement(&mut global_transcript, &proof.statement);
    for (seg_id, chip, root) in &main_roots {
        global_transcript.absorb_u64(*seg_id as u64);
        global_transcript.absorb_u64(*chip as u64);
        global_transcript.absorb_digest(root);
    }
    let zeta = global_transcript.challenge_ext4();
    let alpha = global_transcript.challenge_ext4();
    let beta = global_transcript.challenge_ext4();

    // Recursively verify the entire aggregation tree
    verify_tree_node(&proof.tree, zeta, alpha, beta, &proof.fri_cfg)?;

    if proof.tree.digest() != proof.root_digest {
        return Err(StarkError::VerificationFailed(
            "root digest mismatch".into(),
        ));
    }
    if proof.tree.steps() != proof.statement.total_proof_steps {
        return Err(StarkError::VerificationFailed(
            "aggregated proof step count does not match public statement".into(),
        ));
    }

    // Independent verifier-side canonical AST LogUp conservation check!
    let public_logup = proof.statement.public_logup_sum(zeta, alpha, beta);
    let global_balance = proof.tree.logup_sum() + public_logup;
    if !global_balance.is_zero() {
        return Err(StarkError::VerificationFailed(format!(
            "global LogUp bus conservation failed: residual = {global_balance}"
        )));
    }

    Ok(())
}

fn verify_tree_node(
    node: &AggregationTree,
    zeta: Ext4,
    alpha: Ext4,
    beta: Ext4,
    fri_cfg: &FriConfig,
) -> Result<(), StarkError> {
    match node {
        AggregationTree::Leaf(seg) => {
            let mut sum = Ext4::ZERO;
            for cp in &seg.chip_proofs {
                verify_chip_stark(cp, zeta, alpha, beta, fri_cfg)?;
                sum += cp.claimed_logup_sum;
            }
            if sum != seg.segment_logup_sum {
                return Err(StarkError::VerificationFailed(format!(
                    "segment {} logup sum mismatch",
                    seg.segment_id
                )));
            }
            let expected_digest =
                compute_segment_digest(seg.segment_id, &seg.chip_proofs, seg.segment_logup_sum);
            if expected_digest != seg.segment_digest {
                return Err(StarkError::VerificationFailed(format!(
                    "segment {} digest mismatch",
                    seg.segment_id
                )));
            }
            Ok(())
        }
        AggregationTree::Branch {
            left,
            right,
            combined_logup_sum,
            combined_steps,
            combined_digest,
        } => {
            verify_tree_node(left, zeta, alpha, beta, fri_cfg)?;
            verify_tree_node(right, zeta, alpha, beta, fri_cfg)?;
            if left.logup_sum() + right.logup_sum() != *combined_logup_sum {
                return Err(StarkError::VerificationFailed(
                    "aggregation branch LogUp sum mismatch".into(),
                ));
            }
            if left.steps() + right.steps() != *combined_steps {
                return Err(StarkError::VerificationFailed(
                    "aggregation branch step count mismatch".into(),
                ));
            }
            if poseidon2_compress(&left.digest(), &right.digest()) != *combined_digest {
                return Err(StarkError::VerificationFailed(
                    "aggregation branch digest mismatch".into(),
                ));
            }
            Ok(())
        }
    }
}
