use crate::fri::FriConfig;
#[cfg(feature = "prover")]
use crate::merkle::MerkleTree;
#[cfg(feature = "prover")]
use crate::stark::prove_chip_stark;
use crate::stark::{ChipStarkProof, StarkError, verify_chip_stark};
use serde::{Deserialize, Serialize};
#[cfg(feature = "prover")]
use zkhol_backend::HeterogeneousRuntime;
#[cfg(feature = "prover")]
use zkhol_field::GENERATOR;
use zkhol_field::{
    BabyBear, Digest, Ext4, Transcript, poseidon2_compress, poseidon2_hash, poseidon2_hash_bytes,
};
#[cfg(feature = "prover")]
use zkhol_ir::RelationalIrProgram;
use zkhol_ir::{ChipKind, PublicStatement};

const PROGRAM_DOMAIN: &[u8] = b"zkHOL::TransparentProgram::v5";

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

/// Binary commitment tree. Verification visits every segment proof.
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

/// Transparent STARK artifact. No witness privacy is claimed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkHolProof {
    pub statement: PublicStatement,
    pub fri_cfg: FriConfig,
    pub tree: AggregationTree,
    pub root_digest: Digest,
}

fn absorb_statement(transcript: &mut Transcript, stmt: &PublicStatement, cfg: &FriConfig) {
    transcript.absorb_u64(cfg.blowup as u64);
    transcript.absorb_u64(cfg.num_queries as u64);
    let theory = serde_json::to_vec(&stmt.theory).expect("serializable public theory");
    transcript.absorb_digest(&poseidon2_hash_bytes(&theory));
    let semantics = serde_json::to_vec(&stmt.semantics).expect("serializable public theory");
    transcript.absorb_digest(&poseidon2_hash_bytes(&semantics));
    transcript.absorb_u64(stmt.total_proof_steps as u64);
    transcript.absorb_u64(stmt.total_compute_steps as u64);
    transcript.absorb_u64(stmt.exported_theorems.len() as u64);
    for thm in &stmt.exported_theorems {
        transcript.absorb_digest(&poseidon2_hash_bytes(thm.pretty.as_bytes()));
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
        transcript.absorb_digest(&poseidon2_hash_bytes(ax.pretty.as_bytes()));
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
#[cfg(feature = "prover")]
pub fn prove_zkhol_program(
    ir: &mut RelationalIrProgram,
    fri_cfg: FriConfig,
    rt: &HeterogeneousRuntime,
) -> Result<ZkHolProof, StarkError> {
    if !fri_cfg.supported() || !ir.statement.validate() {
        return Err(StarkError::VerificationFailed(
            "invalid public theory or CV program".into(),
        ));
    }
    let shift = BabyBear::new(GENERATOR);

    // Phase 1: Commit to ALL main trace Merkle roots across ALL non-empty chips BEFORE sampling
    // global Fiat-Shamir challenges `(zeta, alpha, beta)`.
    let mut global_transcript = Transcript::new(PROGRAM_DOMAIN);
    absorb_statement(&mut global_transcript, &ir.statement, &fri_cfg);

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
    let tree = fold_aggregation_tree(leaves)?;
    if !(tree.logup_sum() + ir.statement.public_logup_sum(zeta, alpha, beta)).is_zero() {
        return Err(StarkError::VerificationFailed(
            "unbalanced program lookups".into(),
        ));
    }
    let root_digest = tree.digest();

    Ok(ZkHolProof {
        statement: ir.statement.clone(),
        fri_cfg,
        tree,
        root_digest,
    })
}

/// Rebuild the canonical commitment tree from a flat sequence of leaf proofs.
/// Files never have to deserialize a recursively nested, prover-chosen tree.
pub fn fold_aggregation_tree(
    mut nodes: Vec<AggregationTree>,
) -> Result<AggregationTree, StarkError> {
    if nodes.is_empty()
        || nodes
            .iter()
            .any(|node| !matches!(node, AggregationTree::Leaf(_)))
    {
        return Err(StarkError::VerificationFailed(
            "expected a nonempty list of leaves".into(),
        ));
    }
    let mut layout = (0, 0);
    let total = match nodes.last() {
        Some(AggregationTree::Leaf(s)) => s.proof_step_range.1,
        _ => unreachable!(),
    };
    if total >= 1 << 26 {
        return Err(StarkError::VerificationFailed(
            "too many proof steps".into(),
        ));
    }
    for node in &nodes {
        check_layout(node, &mut layout, total)?;
    }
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
    Ok(nodes.pop().expect("at least one leaf"))
}

/// Check the application-approved statement (including theory and CV definitions)
/// before verifying the proof. Never derive `expected` from an untrusted artifact.
pub fn verify_zkhol_proof_against(
    proof: &ZkHolProof,
    expected: &PublicStatement,
) -> Result<(), StarkError> {
    if &proof.statement != expected {
        return Err(StarkError::VerificationFailed(
            "unexpected public statement".into(),
        ));
    }
    verify_zkhol_proof(proof)
}

/// Verify relative to the theory and programs inside this artifact:
/// 1. Replays global Fiat-Shamir transcript from canonical public ASTs + committed main roots -> `(zeta, alpha, beta)`.
/// 2. Verifies EVERY chip STARK (Main AIR + AST H_zeta recurrences + In-Row LogUp + Merkle + FRI).
/// 3. Verifies recursive digest & LogUp accumulator folding at every aggregation branch.
/// 4. Computes `public_logup_sum(zeta, alpha, beta)` independently from visible ASTs and asserts
///    Global LogUp Conservation: `tree.logup_sum() + public_logup_sum == 0 ∈ F_{p^4}`.
pub fn verify_zkhol_proof(proof: &ZkHolProof) -> Result<(), StarkError> {
    if !proof.fri_cfg.supported() || !proof.statement.validate() {
        return Err(StarkError::VerificationFailed(
            "invalid public theory or CV program".into(),
        ));
    }
    let mut main_roots = Vec::new();
    proof.tree.collect_main_roots(&mut main_roots);
    let mut seen = std::collections::HashSet::new();
    for &(seg, k, _) in &main_roots {
        if (seg != 0 && k != ChipKind::ProofRuleTable) || !seen.insert((seg, k)) {
            return Err(StarkError::VerificationFailed(
                "duplicate or misplaced chip".into(),
            ));
        }
    }

    let mut global_transcript = Transcript::new(PROGRAM_DOMAIN);
    check_layout(&proof.tree, &mut (0, 0), proof.statement.total_proof_steps)?;
    absorb_statement(&mut global_transcript, &proof.statement, &proof.fri_cfg);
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

fn check_layout(
    tree: &AggregationTree,
    next: &mut (usize, usize),
    total: usize,
) -> Result<(), StarkError> {
    match tree {
        AggregationTree::Leaf(seg) => {
            let (start, end) = seg.proof_step_range;
            if (seg.segment_id, start) != *next
                || end > total
                || end < start
                || (end == start && (total != 0 || seg.segment_id != 0))
            {
                return Err(StarkError::VerificationFailed(
                    "invalid segment ordering or step range".into(),
                ));
            }
            *next = (seg.segment_id + 1, end);
        }
        AggregationTree::Branch {
            left,
            right,
            combined_steps,
            ..
        } => {
            if *combined_steps > total {
                return Err(StarkError::VerificationFailed(
                    "invalid subtree length".into(),
                ));
            }
            check_layout(left, next, total)?;
            check_layout(right, next, total)?;
        }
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
