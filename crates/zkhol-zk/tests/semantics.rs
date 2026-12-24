#![cfg(feature = "prover")]
use zkhol_backend::HeterogeneousRuntime;
use zkhol_compute::{CvExpr::*, CvProgram, eval_and_bridge_to_hol};
use zkhol_field::BabyBear as F;
use zkhol_hol::{HolKernel, execute_holp_script};
use zkhol_ir::{
    ChipKind as K, RelationalIrProgram,
    semantics::{bind, exec, image, nat, part, scan, ty},
    sort_cols,
};
use zkhol_zk::{FriConfig, prove_zkhol_program, verify_zkhol_proof};

fn config() -> FriConfig {
    FriConfig {
        blowup: 4,
        num_queries: 8,
        ..FriConfig::default()
    }
}
fn change(ir: &mut RelationalIrProgram, k: K, col: usize, delta: F) {
    let table = &mut ir.segments[0]
        .tables
        .iter_mut()
        .find(|(kind, _)| *kind == k)
        .unwrap()
        .1;
    assert_eq!(table.get_row(0)[0], F::ONE, "empty {k:?}");
    table.col_slice_mut(col).unwrap()[0] += delta;
}

#[test]
fn shared_maps_and_recursive_sorts() {
    let mut kernel = HolKernel::new();
    let res = execute_holp_script(
        &mut kernel,
        r#"
        (class left)
        (class right)
        (class child left)
        (arity num child ())
        (arity num right ())
        (arity list left (left))
        (arity list right (right))
        (assume a (eq (var x (tvar A (left right))) (var x (tvar A (left right)))))
        (inst_type b ((A (left right) (list num))) a)
        (inst c ((x (list num) (var y (list num)))) b)
        (refl d (lam z 'B::left (eq (var z 'B::left) (var x 'B::left))))
        (inst_type e ((B left 'C::child)) d)
        (assume p (var p bool))
        (assume q (var q bool))
        (deduct_antisym pq p q)
        (inst collapse ((p bool (var q bool)) (r bool (var p bool))) pq)
        (inst empty () collapse)
        (type_con quad 4)
        (arity quad left (left right left right))
        (refl z (var v 'D::left))
        (inst_type z1 ((D left (quad num (list num) num num))) z)
        (refl z2 (var v (quad num 'D::left num 'D::left)))
        (inst_type z3 ((D left num)) z2)
        (export z1)
        (export z3)
        (export empty)
        (export c)
        (export e)
    "#,
    )
    .unwrap();
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir =
        RelationalIrProgram::lower(&kernel, &[], &res.exported_theorems, 3, rt.budget.clone());
    assert!(ir.verify_bus_conservation());
    let mut proof = prove_zkhol_program(&mut ir, config(), &rt).unwrap();
    verify_zkhol_proof(&proof).unwrap();
    proof.statement.semantics.arities.clear();
    assert!(verify_zkhol_proof(&proof).is_err());
    for (k, col) in [
        (K::Binding, bind::VALUE),
        (K::Resolve, scan::DST),
        (K::TypeImage, ty::DST),
        (K::HypImage, image::DST),
        (K::SortPart, part::SUB_WID),
        (K::SortClassTable, sort_cols::CLASS),
    ] {
        change(&mut ir, k, col, F::ONE);
        assert!(
            prove_zkhol_program(&mut ir, config(), &rt).is_err(),
            "{k:?} column {col}"
        );
        change(&mut ir, k, col, -F::ONE);
    }
}

#[test]
fn cv_pair_let_branch_and_third_parameter() {
    let mut program = CvProgram::new();
    let helper = program.add_fn("third", 3, Pair(Box::new(Var(2)), Box::new(Var(1))));
    let body = Let(
        Box::new(Call(helper, vec![Num(0), Num(5), Var(0)])),
        Box::new(If(
            Box::new(IsPair(Box::new(Var(1)))),
            Box::new(Add(
                Box::new(Fst(Box::new(Var(1)))),
                Box::new(Snd(Box::new(Var(1)))),
            )),
            Box::new(Num(0)),
        )),
    );
    let id = program.add_fn("combine", 1, body);
    let mut kernel = HolKernel::new();
    let (thm, trace) = eval_and_bridge_to_hol(&mut kernel, &program, id, &[37], 5).unwrap();
    assert_eq!(trace.output, 42);
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(
        &kernel,
        &[trace],
        &[("answer".into(), thm)],
        10,
        rt.budget.clone(),
    );
    assert!(ir.verify_bus_conservation());
    let mut proof = prove_zkhol_program(&mut ir, config(), &rt).unwrap();
    zkhol_zk::verify_zkhol_proof_against(&proof, &ir.statement).unwrap();
    let mut other = ir.statement.clone();
    other.semantics.calls[0].inputs[0] = 38;
    assert!(zkhol_zk::verify_zkhol_proof_against(&proof, &other).is_err());
    proof.statement.semantics.calls[0].branches[0] = false;
    assert!(verify_zkhol_proof(&proof).is_err());
    for (k, col) in [(K::Execution, exec::RA), (K::NatEquation, nat::CARRY)] {
        change(&mut ir, k, col, F::ONE);
        assert!(prove_zkhol_program(&mut ir, config(), &rt).is_err());
        change(&mut ir, k, col, -F::ONE);
    }
}
