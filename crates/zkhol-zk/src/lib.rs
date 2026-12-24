pub use zkhol_ir::air;
pub mod fri;
#[cfg(feature = "prover")]
pub mod logup;
pub mod merkle;
pub mod recursion;
#[cfg(feature = "prover")]
pub mod schedule;
pub mod stark;

pub use fri::{FriConfig, FriProof};
pub use merkle::{MerkleProof, MerkleTree};
pub use recursion::recursive::{RecursiveKey, RecursiveProof};
pub use recursion::{
    AggregationTree, SegmentProof, ZkHolProof, verify_zkhol_proof, verify_zkhol_proof_against,
};
pub use stark::{ChipStarkProof, StarkError, verify_chip_stark};
#[cfg(feature = "prover")]
pub use {recursion::prove_zkhol_program, stark::prove_chip_stark};

#[cfg(all(test, feature = "prover"))]
mod tests {
    use super::*;
    use zkhol_backend::HeterogeneousRuntime;
    use zkhol_compute::{CvProgram, eval_and_bridge_to_hol};
    use zkhol_field::BabyBear;
    use zkhol_hol::{HolKernel, execute_holp_script};
    use zkhol_ir::{ChipKind, PublicTermAst, PublicTypeAst, RelationalIrProgram, proof_cols};

    #[test]
    fn test_hardened_end_to_end_multi_segment_and_all_adversarial_attacks() {
        let script = r#"
            (class semigroup)
            (class monoid semigroup)
            (arity num monoid ())
            (refl r0 (var x 'A::monoid))
            (inst_type r1 ((A monoid num)) r0)
            (trans r2 r1 r1)
            (abs r3 x num r2)
            (beta r4 (app (lam z num (var z num)) (const 0 num)))
            (assume a0 (var p bool))
            (deduct_antisym d0 a0 a0)
            (axiom ax0 "TEST_AX" (const T bool))
            (export r3)
            (export r4)
            (export d0)
            (export ax0)
        "#;
        let mut kernel = HolKernel::new();
        let res = execute_holp_script(&mut kernel, script).unwrap();

        let (fib_prog, fib_id) = CvProgram::with_fib();
        let (fib_thm, fib_trace) =
            eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[10], 1).unwrap();
        assert_eq!(fib_trace.output, 55);

        let mut exports = res.exported_theorems;
        exports.push(("fib_10".to_string(), fib_thm));

        let rt = HeterogeneousRuntime::cpu_with_budget(32 * 1024 * 1024).unwrap();
        let mut ir =
            RelationalIrProgram::lower(&kernel, &[fib_trace], &exports, 3, rt.budget.clone());
        assert!(ir.segments.len() >= 3);
        assert!(ir.verify_bus_conservation());

        let fri_cfg = FriConfig {
            blowup: 4,
            num_queries: 16,
            ..FriConfig::default()
        };
        let proof = prove_zkhol_program(&mut ir, fri_cfg, &rt).unwrap();
        assert_eq!(proof.tree.num_leaves(), 1);

        // 0. Honest proof MUST verify!
        verify_zkhol_proof(&proof).expect("honest hardened zkHOL proof must verify");

        // Attack 1: Public AST spoofing — change a single variable/constant inside exported theorem AST!
        let mut spoofed_ast = proof.clone();
        spoofed_ast.statement.exported_theorems[0].concl_ast = PublicTermAst::Const {
            name: "F".to_string(),
            ty: PublicTypeAst::TCon {
                name: "bool".to_string(),
                args: vec![],
            },
        };
        assert!(
            verify_zkhol_proof(&spoofed_ast).is_err(),
            "Attack 1: spoofed public theorem AST must be rejected"
        );

        // Attack 2: Hidden Axiom attack — hide the AXIOM from public `axioms_used`!
        let mut hidden_axiom = proof.clone();
        hidden_axiom.statement.axioms_used.clear();
        assert!(
            verify_zkhol_proof(&hidden_axiom).is_err(),
            "Attack 2: hiding a used AXIOM must be rejected via PublicAxiom bus conservation"
        );

        // Attack 3: Corrupt root digest
        let mut forged_digest = proof.clone();
        forged_digest.root_digest[0] += BabyBear::ONE;
        assert!(
            verify_zkhol_proof(&forged_digest).is_err(),
            "Attack 3: tampered root digest must be rejected"
        );

        // Attack 4: Corrupt a single field element inside a FRI main opening
        let mut forged_opening = proof.clone();
        fn corrupt_first_leaf_main(node: &mut AggregationTree) {
            match node {
                AggregationTree::Leaf(seg) => {
                    seg.chip_proofs[0].openings[0].main_row[0] += BabyBear::ONE;
                }
                AggregationTree::Branch { left, .. } => corrupt_first_leaf_main(left),
            }
        }
        corrupt_first_leaf_main(&mut forged_opening.tree);
        assert!(
            verify_zkhol_proof(&forged_opening).is_err(),
            "Attack 4: tampered main Merkle/FRI opening must be rejected"
        );

        // Attack 5: Corrupt a single field element inside an aux (AST digest / LogUp) opening
        let mut forged_aux = proof.clone();
        fn corrupt_first_leaf_aux(node: &mut AggregationTree) {
            match node {
                AggregationTree::Leaf(seg) => {
                    seg.chip_proofs[0].openings[0].aux_row[0] += BabyBear::ONE;
                }
                AggregationTree::Branch { left, .. } => corrupt_first_leaf_aux(left),
            }
        }
        corrupt_first_leaf_aux(&mut forged_aux.tree);
        assert!(
            verify_zkhol_proof(&forged_aux).is_err(),
            "Attack 5: tampered aux AST/LogUp opening must be rejected"
        );
    }

    #[test]
    fn test_attack_forged_trans_rule_rejected_by_proof_rule_air() {
        let script = r#"
            (refl r0 (var x num))
            (trans r1 r0 r0)
            (export r1)
        "#;
        let mut kernel = HolKernel::new();
        let res = execute_holp_script(&mut kernel, script).unwrap();
        let rt = HeterogeneousRuntime::cpu_with_budget(32 * 1024 * 1024).unwrap();
        let mut ir =
            RelationalIrProgram::lower(&kernel, &[], &res.exported_theorems, 16, rt.budget.clone());

        // Directly tamper ProofRuleTable row 1 (TRANS): break `p1_rhs == p2_lhs`!
        let (_, proof_tbl) = ir.segments[0]
            .tables
            .iter_mut()
            .find(|(c, _)| *c == ChipKind::ProofRuleTable)
            .unwrap();
        let mut cols: Vec<Vec<BabyBear>> = proof_tbl
            .all_col_slices()
            .unwrap()
            .into_iter()
            .map(|s| s.to_vec())
            .collect();
        cols[proof_cols::P1_RHS][1] += BabyBear::ONE;

        // Re-prove with the corrupted ProofRuleTable — AIR must reject immediately!
        let aligned: Vec<zkhol_store::AlignedColumn> = cols
            .iter()
            .map(|c| zkhol_store::AlignedColumn::from_slice(c))
            .collect();
        *proof_tbl = zkhol_store::SoaTable::from_columns(
            "tampered_ProofRuleTable",
            ChipKind::ProofRuleTable.col_names(),
            aligned,
            rt.budget.clone(),
        );

        let err = prove_zkhol_program(&mut ir, FriConfig::default(), &rt);
        assert!(
            matches!(
                err,
                Err(StarkError::ConstraintViolation {
                    chip: ChipKind::ProofRuleTable,
                    ..
                })
            ),
            "Attack 6: forged TRANS middle-term mismatch must fail ProofRuleTable AIR"
        );
    }

    #[test]
    fn test_attack_corrupted_compute_trace_rejected_by_air() {
        let (fib_prog, fib_id) = CvProgram::with_fib();
        let mut kernel = HolKernel::new();
        let (fib_thm, mut fib_trace) =
            eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[6], 1).unwrap();
        let add_row = fib_trace
            .rows
            .iter_mut()
            .find(|r| r.op == zkhol_compute::CvOp::Add)
            .unwrap();
        add_row.out += 7;

        let rt = HeterogeneousRuntime::cpu_with_budget(32 * 1024 * 1024).unwrap();
        let mut ir = RelationalIrProgram::lower(
            &kernel,
            &[fib_trace],
            &[("fib_6_forged".into(), fib_thm)],
            64,
            rt.budget.clone(),
        );
        let res = prove_zkhol_program(&mut ir, FriConfig::default(), &rt);
        assert!(
            matches!(
                res,
                Err(StarkError::ConstraintViolation {
                    chip: ChipKind::ComputeTable,
                    ..
                })
            ),
            "Attack 7: corrupted coprocessor arithmetic must fail ComputeTable AIR"
        );
    }
}
