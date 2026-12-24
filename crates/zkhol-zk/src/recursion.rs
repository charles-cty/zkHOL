mod component;
#[cfg(feature = "prover")]
mod cpu;
pub mod fri_verifier;
#[cfg(feature = "prover")]
pub mod hash_trace;
#[cfg(feature = "prover")]
pub(crate) mod layout;
mod paths;
pub mod recursive;

use crate::stark::{ChipStarkProof, StarkError, verify_chip_observed};
use crate::{FriConfig, FriProof, MerkleProof};
use serde::{Deserialize, Serialize};
#[cfg(feature = "prover")]
use zkhol_backend::HeterogeneousRuntime;
use zkhol_field::poseidon2::Observer;
use zkhol_field::{
    BabyBear, Digest, Ext4, Transcript, poseidon2_compress, poseidon2_hash, poseidon2_hash_bytes,
};
#[cfg(feature = "prover")]
use zkhol_ir::RelationalIrProgram;
use zkhol_ir::{ChipKind, PublicStatement};

pub(crate) const MAX_RULE_ROWS: usize = PublicStatement::MAX_TABLE_ROWS;

fn invalid_layout() -> StarkError {
    StarkError::VerificationFailed("invalid logical table layout".into())
}

const PROGRAM_DOMAIN: &[u8] = b"zkHOL::Program::FRI";

/// One logical proof domain and its range of HOL steps.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentProof<T = FriProof, P = MerkleProof> {
    pub segment_id: usize,
    pub proof_step_range: (usize, usize),
    pub chip_proofs: Vec<ChipStarkProof<T, P>>,
    /// Sum of `claimed_logup_sum` across all chips in this segment.
    pub segment_logup_sum: Ext4,
    /// Poseidon2 digest of the table commitments and the segment sum.
    pub segment_digest: Digest,
}

/// Binary commitment tree. Verification visits every segment proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum AggregationTree<T = FriProof, P = MerkleProof> {
    Leaf(Box<SegmentProof<T, P>>),
    Branch {
        left: Box<AggregationTree<T, P>>,
        right: Box<AggregationTree<T, P>>,
        combined_logup_sum: Ext4,
        combined_steps: usize,
        combined_digest: Digest,
    },
}

impl<T, P> AggregationTree<T, P> {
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
    pub fn collect_main_roots(&self, out: &mut Vec<(usize, ChipKind, Digest, Option<Digest>)>) {
        match self {
            AggregationTree::Leaf(seg) => {
                for cp in &seg.chip_proofs {
                    out.push((
                        seg.segment_id,
                        cp.chip,
                        cp.main_root,
                        cp.hiding.as_ref().map(|h| h.root),
                    ));
                }
            }
            AggregationTree::Branch { left, right, .. } => {
                left.collect_main_roots(out);
                right.collect_main_roots(out);
            }
        }
    }
}

/// Transparent STARK artifact bound to the statement and the selected profile.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkHolProof<T = FriProof, P = MerkleProof> {
    pub statement: PublicStatement,
    pub fri_cfg: FriConfig,
    pub tree: AggregationTree<T, P>,
    pub root_digest: Digest,
}

fn absorb_statement(transcript: &mut Transcript, stmt: &PublicStatement, cfg: &FriConfig) {
    cfg.absorb(transcript);
    for n in stmt.table_domains {
        transcript.absorb_u64(n as u64);
    }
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

fn compute_segment_digest<T, P>(
    seg_id: usize,
    chips: &[ChipStarkProof<T, P>],
    logup_sum: Ext4,
) -> Digest {
    let mut elems = Vec::with_capacity(chips.len() * 26 + 8);
    elems.push(BabyBear::from_u64(seg_id as u64));
    elems.extend_from_slice(&logup_sum.0);
    for cp in chips {
        elems.push(BabyBear::new(cp.chip as u32));
        elems.push(BabyBear::from_u64(cp.domain_size as u64));
        elems.extend_from_slice(&cp.main_root);
        if let Some(h) = &cp.hiding {
            elems.extend_from_slice(&h.root);
        }
        elems.extend_from_slice(&cp.aux_root);
        elems.extend_from_slice(&cp.quotient_root);
    }
    poseidon2_hash(&elems)
}

/// Prove the logical tables independently of the lowering segment size.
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
    let leaves = cpu::prove(ir, &fri_cfg, rt)?;
    let tree = fold_aggregation_tree(leaves)?;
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
    if nodes.len() > 2
        || nodes.is_empty()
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
    let right = nodes.pop().unwrap();
    let Some(left) = nodes.pop() else {
        return Ok(right);
    };
    Ok(AggregationTree::Branch {
        combined_logup_sum: left.logup_sum() + right.logup_sum(),
        combined_steps: left.steps() + right.steps(),
        combined_digest: poseidon2_compress(&left.digest(), &right.digest()),
        left: Box::new(left),
        right: Box::new(right),
    })
}

/// Check the application-approved statement (including theory and CV definitions)
/// before verifying the proof. Never derive `expected` from an untrusted artifact.
pub fn verify_zkhol_proof_against(
    proof: &ZkHolProof,
    expected: &PublicStatement,
) -> Result<(), StarkError> {
    verify_pinned(proof, expected, &mut ())
}

fn verify_pinned(
    proof: &ZkHolProof,
    expected: &PublicStatement,
    observer: &mut impl Observer,
) -> Result<(), StarkError> {
    if &proof.statement != expected {
        return Err(StarkError::VerificationFailed(
            "unexpected public statement".into(),
        ));
    }
    verify_program(proof, observer)
}

/// Verify relative to the theory and programs inside this artifact:
/// 1. Replays global Fiat-Shamir transcript from canonical public ASTs + committed main roots -> `(zeta, alpha, beta)`.
/// 2. Verifies EVERY chip STARK (Main AIR + AST H_zeta recurrences + In-Row LogUp + Merkle + FRI).
/// 3. Verifies recursive digest & LogUp accumulator folding at every aggregation branch.
/// 4. Computes `public_logup_sum(zeta, alpha, beta)` independently from visible ASTs and asserts
///    Global LogUp Conservation: `tree.logup_sum() + public_logup_sum == 0 ∈ F_{p^4}`.
pub fn verify_zkhol_proof(proof: &ZkHolProof) -> Result<(), StarkError> {
    verify_program(proof, &mut ())
}

fn verify_program(proof: &ZkHolProof, observer: &mut impl Observer) -> Result<(), StarkError> {
    verify_tables(proof, &mut |cp, challenges, cfg| {
        verify_chip_observed(cp, challenges, cfg, observer).map(drop)
    })
}

fn verify_tables<T, P>(
    proof: &ZkHolProof<T, P>,
    check: &mut impl FnMut(&ChipStarkProof<T, P>, [Ext4; 3], &FriConfig) -> Result<(), StarkError>,
) -> Result<(), StarkError> {
    if !proof.fri_cfg.supported() || !proof.statement.validate() {
        return Err(StarkError::VerificationFailed(
            "invalid public theory or CV program".into(),
        ));
    }
    let total = proof.statement.total_proof_steps;
    match (&proof.tree, total > MAX_RULE_ROWS) {
        (AggregationTree::Leaf(_), false) => {}
        (AggregationTree::Branch { left, right, .. }, true)
            if matches!(**left, AggregationTree::Leaf(_))
                && matches!(**right, AggregationTree::Leaf(_)) => {}
        _ => return Err(invalid_layout()),
    }
    check_layout(&proof.tree, &mut (0, 0), total)?;
    let mut main_roots = Vec::new();
    proof.tree.collect_main_roots(&mut main_roots);
    let expected = ChipKind::PROGRAM
        .iter()
        .copied()
        .filter(|&k| proof.statement.table_domains[k as usize] != 0)
        .map(|k| (0, k))
        .chain((total > MAX_RULE_ROWS).then_some((1, ChipKind::ProofRuleTable)));
    if !main_roots
        .iter()
        .map(|&(seg, k, _, _)| (seg, k))
        .eq(expected)
    {
        return Err(invalid_layout());
    }
    let mut global_transcript = Transcript::new(PROGRAM_DOMAIN);
    absorb_statement(&mut global_transcript, &proof.statement, &proof.fri_cfg);
    for (seg_id, chip, root, mask_root) in &main_roots {
        global_transcript.absorb_u64(*seg_id as u64);
        global_transcript.absorb_u64(*chip as u64);
        global_transcript.absorb_digest(root);
        if let Some(root) = mask_root {
            global_transcript.absorb_digest(root);
        }
    }
    let zeta = global_transcript.challenge_ext4();
    let alpha = global_transcript.challenge_ext4();
    let beta = global_transcript.challenge_ext4();

    // Recursively verify the entire aggregation tree
    verify_tree_node(
        &proof.tree,
        [zeta, alpha, beta],
        &proof.fri_cfg,
        &proof.statement,
        check,
    )?;

    if proof.fri_cfg.zero_knowledge {
        let mut balance = [Ext4::ZERO; 4];
        sum_edges(&proof.tree, &mut balance);
        if balance != [Ext4::ZERO; 4] {
            return Err(StarkError::VerificationFailed(
                "unbalanced lookup masks".into(),
            ));
        }
    }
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

fn check_layout<T, P>(
    tree: &AggregationTree<T, P>,
    next: &mut (usize, usize),
    total: usize,
) -> Result<(), StarkError> {
    match tree {
        AggregationTree::Leaf(seg) => {
            let (start, end) = seg.proof_step_range;
            let max_chips = if seg.segment_id == 0 {
                ChipKind::PROGRAM.len()
            } else {
                1
            };
            if (seg.segment_id, start) != *next
                || seg.chip_proofs.len() > max_chips
                || seg
                    .chip_proofs
                    .iter()
                    .any(|cp| !ChipKind::PROGRAM.contains(&cp.chip))
                || start != seg.segment_id * MAX_RULE_ROWS
                || end != (start + MAX_RULE_ROWS).min(total)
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

fn verify_tree_node<T, P>(
    node: &AggregationTree<T, P>,
    challenges: [Ext4; 3],
    fri_cfg: &FriConfig,
    statement: &PublicStatement,
    check: &mut impl FnMut(&ChipStarkProof<T, P>, [Ext4; 3], &FriConfig) -> Result<(), StarkError>,
) -> Result<(), StarkError> {
    match node {
        AggregationTree::Leaf(seg) => {
            let (start, end) = seg.proof_step_range;
            let mut sum = Ext4::ZERO;
            for cp in &seg.chip_proofs {
                let bound = if cp.chip == ChipKind::ProofRuleTable {
                    (end - start).max(8).next_power_of_two()
                } else {
                    statement.table_domains[cp.chip as usize]
                };
                if cp.domain_size != fri_cfg.trace_rows(bound) {
                    return Err(invalid_layout());
                }
                check(cp, challenges, fri_cfg)?;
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
            verify_tree_node(left, challenges, fri_cfg, statement, check)?;
            verify_tree_node(right, challenges, fri_cfg, statement, check)?;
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

fn sum_edges<T, P>(tree: &AggregationTree<T, P>, sum: &mut [Ext4; 4]) {
    match tree {
        AggregationTree::Leaf(seg) => {
            for cp in &seg.chip_proofs {
                if let Some(h) = &cp.hiding {
                    for (total, value) in sum.iter_mut().zip(h.shared) {
                        *total += value;
                    }
                }
            }
        }
        AggregationTree::Branch { left, right, .. } => {
            sum_edges(left, sum);
            sum_edges(right, sum);
        }
    }
}

#[cfg(test)]
#[test]
fn rule_domain_boundaries_use_at_most_two_leaves() {
    let leaf = |segment_id, start, end| {
        AggregationTree::Leaf(Box::new(SegmentProof {
            segment_id,
            proof_step_range: (start, end),
            chip_proofs: Vec::new(),
            segment_logup_sum: Ext4::ZERO,
            segment_digest: zkhol_field::ZERO_DIGEST,
        }))
    };
    let n = MAX_RULE_ROWS;
    for end in [0, 1, n - 1, n] {
        let tree = fold_aggregation_tree(vec![leaf(0, 0, end)]).unwrap();
        assert_eq!(tree.steps(), end);
        assert_eq!(tree.num_leaves(), 1);
    }
    for end in [n + 1, 2 * n - 1] {
        let tree = fold_aggregation_tree(vec![leaf(0, 0, n), leaf(1, n, end)]).unwrap();
        assert_eq!(tree.steps(), end);
        assert_eq!(tree.num_leaves(), 2);
    }
    for invalid in [
        vec![leaf(0, 0, n + 1)],
        vec![leaf(0, 0, n - 1), leaf(1, n - 1, n + 1)],
        vec![leaf(0, 0, n), leaf(1, n, n)],
        vec![leaf(0, 0, n), leaf(1, n, 2 * n)],
        vec![leaf(0, 0, 1), leaf(1, 1, 2), leaf(2, 2, 3)],
    ] {
        assert!(fold_aggregation_tree(invalid).is_err());
    }
}
