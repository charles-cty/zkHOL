pub mod bus;
pub mod lower;
pub mod tables;

pub use bus::{BusId, BusInteraction, ExportedTheorem, PublicStatement};
pub use lower::{IrSegment, RelationalIrProgram};
pub use tables::{
    ChipKind, compute_cols, hyp_cols, proof_cols, sort_cols, subst_cols, term_cols, type_cols,
};

#[cfg(test)]
mod tests {
    use super::*;
    use zkhol_compute::{CvProgram, eval_and_bridge_to_hol};
    use zkhol_field::{BabyBear, Ext4};
    use zkhol_hol::{HolKernel, execute_holp_script};
    use zkhol_store::MemoryBudget;

    #[test]
    fn test_relational_ir_lowering_and_logup_conservation() {
        let script = r#"
            (class semigroup)
            (class monoid semigroup)
            (arity num monoid ())
            (refl r0 (var x 'A::monoid))
            (inst_type r1 ((A monoid num)) r0)
            (trans r2 r1 r1)
            (export r2)
        "#;
        let mut kernel = HolKernel::new();
        let res = execute_holp_script(&mut kernel, script).unwrap();

        // Also bridge a CV coprocessor computation into the SAME proof DAG!
        let (fib_prog, fib_id) = CvProgram::with_fib();
        let (fib_thm, fib_trace) =
            eval_and_bridge_to_hol(&mut kernel, &fib_prog, fib_id, &[10], 1).unwrap();

        let mut exports = res.exported_theorems;
        exports.push(("fib_10".to_string(), fib_thm));

        let budget = MemoryBudget::default_cpu();
        // Test multi-segment partitioning (max_segment_rows = 2 -> 2 segments)
        let ir = RelationalIrProgram::lower(&kernel, &[fib_trace], &exports, 2, budget);
        assert!(ir.verify_bus_conservation());

        // Verify algebraic LogUp cancellation over F_{p^4} at random Fiat-Shamir point
        let alpha = Ext4::new(
            BabyBear::new(111),
            BabyBear::new(222),
            BabyBear::new(333),
            BabyBear::new(444),
        );
        let beta = Ext4::new(
            BabyBear::new(555),
            BabyBear::new(666),
            BabyBear::new(777),
            BabyBear::new(888),
        );

        let mut total = Ext4::ZERO;
        for seg in &ir.segments {
            for (_, inters) in &seg.chip_interactions {
                for inter in inters {
                    total += inter.logup_term(alpha, beta);
                }
            }
        }
        for pub_inter in ir.statement.public_bus_interactions() {
            total += pub_inter.logup_term(alpha, beta);
        }
        assert_eq!(total, Ext4::ZERO, "Global LogUp sum must vanish identically");
    }
}
