pub mod air;
pub mod fri;
pub mod logup;
pub mod merkle;
pub mod recursion;
pub mod stark;

pub use fri::{FriConfig, FriProof};
pub use merkle::{MerkleProof, MerkleTree};
pub use recursion::{
    AggregationTree, SegmentProof, ZkHolProof, prove_zkhol_program, verify_zkhol_proof,
};
pub use stark::{ChipStarkProof, StarkError, prove_chip_stark, verify_chip_stark};

#[cfg(test)]
mod tests {
    use super::*;
    use zkhol_backend::HeterogeneousRuntime;
    use zkhol_compute::{CvProgram, eval_and_bridge_to_hol};
    use zkhol_field::BabyBear;
    use zkhol_hol::{HolKernel, execute_holp_script};
    use zkhol_ir::RelationalIrProgram;

    #[test]
    fn test_end_to_end_multi_segment_stark_and_tamper_resistance() {
        let script = r#"
            (class semigroup)
            (class monoid semigroup)
            (arity num monoid ())
            (refl r0 (var x 'A::monoid))
            (inst_type r1 ((A monoid num)) r0)
            (trans r2 r1 r1)
            (trans r3 r2 r1)
            (abs r4 x num r3)
            (export r4)
        "#;
        let mut kernel = HolKernel::new();
        let res = execute_holp_script(&mut kernel, script).unwrap();

        let (fib_prog, fib_id) = CvProgram::with_fib();
        let (fib_thm, fib_trace) =
            eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[12], 1).unwrap();
        assert_eq!(fib_trace.output, 144);

        let mut exports = res.exported_theorems;
        exports.push(("fib_12".to_string(), fib_thm));

        let rt = HeterogeneousRuntime::cpu_with_budget(32 * 1024 * 1024).unwrap();
        // Force 3 segments to exercise the binary aggregation tree!
        let mut ir = RelationalIrProgram::lower(
            &kernel,
            &[fib_trace],
            &exports,
            2,
            rt.budget.clone(),
        );
        assert!(ir.segments.len() >= 3);
        assert!(ir.verify_bus_conservation());

        let fri_cfg = FriConfig {
            blowup: 4,
            num_queries: 16,
        };
        let proof = prove_zkhol_program(&mut ir, fri_cfg, &rt).unwrap();
        assert!(proof.tree.num_leaves() >= 3);

        // Honest proof MUST verify!
        verify_zkhol_proof(&proof).expect("honest zkHOL proof must verify");

        // Tamper test 1: forge an exported theorem conclusion in public statement -> MUST FAIL!
        let mut forged_stmt = proof.clone();
        forged_stmt.statement.exported_theorems[0].concl_id += 1;
        assert!(
            verify_zkhol_proof(&forged_stmt).is_err(),
            "forged public theorem must be rejected"
        );

        // Tamper test 2: corrupt root digest -> MUST FAIL!
        let mut forged_digest = proof.clone();
        forged_digest.root_digest[0] += BabyBear::ONE;
        assert!(
            verify_zkhol_proof(&forged_digest).is_err(),
            "tampered root digest must be rejected"
        );

        // Tamper test 3: corrupt a single field element inside a FRI opening -> MUST FAIL!
        let mut forged_opening = proof.clone();
        fn corrupt_first_leaf(node: &mut AggregationTree) {
            match node {
                AggregationTree::Leaf(seg) => {
                    seg.chip_proofs[0].openings[0].main_row[0] += BabyBear::ONE;
                }
                AggregationTree::Branch { left, .. } => corrupt_first_leaf(left),
            }
        }
        corrupt_first_leaf(&mut forged_opening.tree);
        assert!(
            verify_zkhol_proof(&forged_opening).is_err(),
            "tampered Merkle/FRI opening must be rejected"
        );
    }

    #[test]
    fn test_corrupted_compute_trace_rejected_by_air() {
        let (fib_prog, fib_id) = CvProgram::with_fib();
        let mut kernel = HolKernel::new();
        let (fib_thm, mut fib_trace) =
            eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[6], 1).unwrap();
        // Corrupt an Add step's output in the compute trace!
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
            matches!(res, Err(StarkError::ConstraintViolation { .. })),
            "corrupted coprocessor arithmetic must fail AIR constraint check"
        );
    }
}
