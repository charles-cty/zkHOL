#![cfg(feature = "prover")]
use zkhol_backend::HeterogeneousRuntime;
use zkhol_hol::{HolKernel, execute_holp_script, import_holtrace};
use zkhol_ir::{ChipKind, PublicStatement, RelationalIrProgram, proof_cols};
use zkhol_zk::{FriConfig, prove_zkhol_program, verify_zkhol_proof_against};

#[test]
fn typedef_is_bound_to_an_earlier_closed_judgement() {
    let mut k = HolKernel::new();
    let zero = k
        .terms
        .mk_const(k.terms.lookup_const("0").unwrap(), k.types.ty_num);
    let exists = k.rule_refl(zero).unwrap();
    let (_, def) = k
        .rule_define_type("zero_set", "abs_zero", "rep_zero", exists)
        .unwrap();
    assert!(
        k.rule_define_type("zero_set", "other_abs", "other_rep", exists)
            .is_err()
    );
    let exports = [("abs_rep".into(), def)];
    let expected = PublicStatement::from_kernel(&k, &[], &exports);
    assert!(expected.validate());
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(&k, &[], &exports, 1, rt.budget.clone());
    assert!(ir.verify_bus_conservation());
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt).unwrap();
    verify_zkhol_proof_against(&proof, &expected).unwrap();
    ir.statement.theory.definitions[0].nonempty = None;
    assert!(!ir.statement.validate());
    ir.statement = expected;
    let table = &mut ir.segments[1]
        .tables
        .iter_mut()
        .find(|(k, _)| *k == ChipKind::ProofRuleTable)
        .unwrap()
        .1;
    table.col_slice_mut(proof_cols::GAP1).unwrap()[0] = zkhol_field::BabyBear::ONE;
    assert!(prove_zkhol_program(&mut ir, FriConfig::default(), &rt).is_err());
}

#[test]
fn both_typedef_equations_share_one_definition() {
    let mut k = HolKernel::new();
    let script = include_str!("../../../examples/typedef.holp");
    let res = execute_holp_script(&mut k, script).unwrap();
    let expected = PublicStatement::from_kernel(&k, &[], &res.exported_theorems);
    assert!(expected.validate());
    assert_eq!(expected.exported_theorems.len(), 2);
    assert_eq!(expected.theory.definitions.len(), 2);
    assert!(expected.axioms_used.is_empty());
    assert_eq!(k.overloading.type_defs().len(), 1);

    let mut bad = expected.clone();
    bad.theory.definitions[1].equation = bad.theory.definitions[0].equation.clone();
    assert!(!bad.validate());
    let mut bad = expected;
    bad.theory.definitions[1].nonempty = Some(bad.theory.definitions[0].equation.clone());
    assert!(!bad.validate());
}

#[test]
fn rep_abs_can_be_instantiated_and_used_as_a_premise() {
    let mut k = HolKernel::new();
    let script = concat!(
        include_str!("../../../examples/typedef.holp"),
        "
        (inst at_zero ((r num (const 0 num))) rep_abs)
        (eq_mp fixed at_zero nonempty)
        (refl check (app (const rep_zero (-> zero_set num))
                         (app (const abs_zero (-> num zero_set)) (const 0 num))))
        (trans result check fixed)
        (export result)
    "
    );
    let res = execute_holp_script(&mut k, script).unwrap();
    let expected = PublicStatement::from_kernel(&k, &[], &res.exported_theorems);
    assert!(expected.validate());
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(&k, &[], &res.exported_theorems, 1, rt.budget.clone());
    assert!(ir.verify_bus_conservation());
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt).unwrap();
    verify_zkhol_proof_against(&proof, &expected).unwrap();
}

#[test]
fn overloaded_definitions_are_replayed_in_order() {
    let mut k = HolKernel::new();
    let res = execute_holp_script(
        &mut k,
        include_str!("../../../examples/typeclass_monoid.holp"),
    )
    .unwrap();
    let mut stmt = PublicStatement::from_kernel(&k, &[], &res.exported_theorems);
    assert!(stmt.validate());
    let symbol = stmt.theory.definitions[0].symbol as usize;
    stmt.theory.constants[symbol].overloaded = false;
    assert!(!stmt.validate());
    stmt.theory.constants[symbol].overloaded = true;
    stmt.theory.definitions[1].equation = stmt.theory.definitions[0].equation.clone();
    assert!(!stmt.validate());
}

#[test]
fn public_equations_must_be_closed_and_well_typed() {
    let mut k = HolKernel::new();
    let res = execute_holp_script(&mut k, "(def d z num (const 0 num)) (export d)").unwrap();
    let stmt = PublicStatement::from_kernel(&k, &[], &res.exported_theorems);
    assert!(stmt.validate());
    let mut bad = stmt.clone();
    let zkhol_ir::PublicTermAst::Comb { arg, .. } = &mut bad.theory.definitions[0].equation else {
        unreachable!()
    };
    let num = zkhol_ir::PublicTypeAst::TCon {
        name: "num".into(),
        args: vec![],
    };
    **arg = zkhol_ir::PublicTermAst::FVar {
        name: "x".into(),
        ty: num,
    };
    assert!(!bad.validate());
    let mut bad = stmt;
    bad.theory.constants[0].name = "different".into();
    assert!(!bad.validate());
}

#[test]
fn holtrace_type_equations_and_aliases_bind_to_the_proof() {
    let mut k = HolKernel::new();
    let src = concat!(
        include_str!("../../../examples/hol_light_typedef.50"),
        "/@alias\n"
    );
    let res = import_holtrace(&mut k, src, &[]).unwrap();
    let expected = PublicStatement::from_kernel(&k, &[], &res.exported_theorems);
    assert!(expected.validate());
    assert_eq!(expected.exported_theorems.len(), 3);
    assert_eq!(expected.theory.definitions.len(), 2);
    assert!(expected.axioms_used.is_empty());
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(&k, &[], &res.exported_theorems, 1, rt.budget.clone());
    assert!(ir.verify_bus_conservation());
    let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt).unwrap();
    verify_zkhol_proof_against(&proof, &expected).unwrap();
}
