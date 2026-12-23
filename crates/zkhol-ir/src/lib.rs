pub mod air;
pub mod ast_hash;
pub mod bus;
#[cfg(feature = "lowering")]
pub mod lower;
pub mod semantics;
pub mod slot_specs;
pub mod tables;
pub mod theory;
#[cfg(feature = "lowering")]
mod witness;

pub use ast_hash::{
    PublicHypSetAst, PublicTermAst, PublicTypeAst, TAG_ABS, TAG_BVAR, TAG_COMB, TAG_CONST,
    TAG_FVAR, TAG_HYP_CONS, TAG_HYP_EMPTY, TAG_TCON, TAG_TVAR, hash_abs_fields, hash_bvar_fields,
    hash_comb_fields, hash_const_fields, hash_fvar_fields, hash_hyp_cons_fields, hash_hyp_empty,
    hash_tcon_fields, hash_tvar_fields, symbol_fingerprint,
};
pub use bus::{BusId, ExportedTheorem, PublicAxiom, PublicStatement, rlc_tuple};
#[cfg(feature = "lowering")]
pub use lower::{AstDigestLookup, IrSegment, RelationalIrProgram};
pub use slot_specs::{
    CONST_EQ_ID, EMPTY_HYPS_ID, SlotEval, TY_BOOL_ID, eval_chip_logup_slots,
    eval_chip_logup_slots_into,
};
pub use tables::{
    ChipKind, byte_cols, compute_cols, eq_cols, hyp_cols, proof_cols, sort_cols, subst_cols,
    term_cols, type_cols,
};

#[cfg(all(test, feature = "lowering"))]
mod tests {
    use super::*;
    use zkhol_compute::{CvProgram, eval_and_bridge_to_hol};
    use zkhol_hol::{HolKernel, execute_holp_script};
    use zkhol_store::MemoryBudget;

    #[test]
    fn test_hardened_relational_ir_and_bus_conservation() {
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

        let mut exports = res.exported_theorems;
        exports.push(("fib_10".to_string(), fib_thm));

        let budget = MemoryBudget::default_cpu();
        let ir = RelationalIrProgram::lower(&kernel, &[fib_trace], &exports, 3, budget);
        assert!(ir.segments.len() >= 3);
        assert_eq!(ir.statement.axioms_used.len(), 1);
        assert!(
            ir.verify_bus_conservation(),
            "All lookup buses, public ASTs, theory facts and CV wiring must balance to 0"
        );
    }

    #[test]
    fn proof_tail_saves_a_domain_only_when_large_enough() {
        use lower::proof_segment_count as count;
        assert_eq!(count(0, 1), 1);
        assert_eq!(count(29932, 16384), 2);
        assert_eq!(count(100000, 65536), 3);
        assert_eq!(count(65536 + 16384, 65536), 2);
        assert_eq!(count(65536 + 16385, 65536), 3);
        assert_eq!(count(65536 + 24576, 65536), 3);
        assert_eq!(count(65536 + 24577, 65536), 2);
        assert_eq!(count(65536 + 32768, 65536), 2);
        assert_eq!(count(2 * 65536, 65536), 2);
        assert_eq!(count(40000 + 18000, 40000), 2);
    }

    #[test]
    fn extra_binding_must_not_change_a_hypothesis() {
        let mut k = HolKernel::new();
        let res = execute_holp_script(
            &mut k,
            r#"
            (assume p (var p bool))
            (assume q (var q bool))
            (deduct_antisym pq p q)
            (eq_mp q_with_p pq p)
            (inst single ((q bool (var s bool))) q_with_p)
            (inst pair ((p bool (var r bool)) (q bool (var s bool))) q_with_p)
            (export single) (export pair)
        "#,
        )
        .unwrap();
        let [a, b] = &k.steps()[4..] else { panic!() };
        assert_eq!(a.concl, b.concl);
        assert_ne!(a.hyps, b.hyps);
        let plan = k.terms.inst_sharing();
        assert_ne!(plan.binding_id(a.aux1), plan.binding_id(b.aux1));
        let ir = RelationalIrProgram::lower(
            &k,
            &[],
            &res.exported_theorems,
            2,
            MemoryBudget::default_cpu(),
        );
        assert!(ir.verify_bus_conservation());
    }
}
