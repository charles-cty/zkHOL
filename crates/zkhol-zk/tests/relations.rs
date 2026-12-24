#![cfg(feature = "prover")]
use zkhol_backend::HeterogeneousRuntime;
use zkhol_compute::{CvExpr, CvOp, CvProgram, eval_and_bridge_to_hol};
use zkhol_field::BabyBear;
use zkhol_hol::{HolKernel, execute_holp_script};
use zkhol_ir::{ChipKind, RelationalIrProgram, byte_cols, hyp_cols, subst_cols};
use zkhol_zk::{FriConfig, prove_zkhol_program, verify_zkhol_proof};

fn round_trip(ir: &mut RelationalIrProgram, runtime: &HeterogeneousRuntime) {
    assert!(ir.verify_bus_conservation());
    let proof = prove_zkhol_program(
        ir,
        FriConfig {
            blowup: 4,
            num_queries: 8,
            ..FriConfig::default()
        },
        runtime,
    )
    .unwrap();
    verify_zkhol_proof(&proof).unwrap();
}

#[test]
fn recursive_sets_and_typed_binders() {
    let mut kernel = HolKernel::new();
    let result = execute_holp_script(
        &mut kernel,
        r#"
        (assume p (var x bool))
        (assume q (var q bool))
        (assume r (var r bool))
        (deduct_antisym pq p q)
        (deduct_antisym qp q p)
        (deduct_antisym pr p r)
        (trans pp pq qp)
        (deduct_antisym both pq pr)
        (abs bound x num pq)
        (beta nested (app (lam x num (lam y num (eq (var x num) (var y num)))) (const 0 num)))
        (inst sub ((q bool (var r bool))) pq)
        (export pp)
        (export both)
        (export bound)
        (export nested)
        (export sub)
    "#,
    )
    .unwrap();
    let rt = HeterogeneousRuntime::cpu_with_budget(32 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(
        &kernel,
        &[],
        &result.exported_theorems,
        3,
        rt.budget.clone(),
    );
    let has = |chip, column: usize| {
        let table = &ir.segments[0]
            .tables
            .iter()
            .find(|(kind, _)| *kind == chip)
            .unwrap()
            .1;
        (0..table.num_rows()).any(|i| table.get_row(i)[column] == BabyBear::ONE)
    };
    for col in [
        hyp_cols::C_U_LT,
        hyp_cols::C_U_GT,
        hyp_cols::C_U_EQ,
        hyp_cols::C_R_PAST,
        hyp_cols::C_R_REC,
        hyp_cols::C_NFV_CONS,
    ] {
        assert!(
            has(ChipKind::HypSetTable, col),
            "missing hypothesis case {col}"
        );
    }
    assert!(has(ChipKind::SubstTable, subst_cols::HAS_DIFF));
    assert!(has(ChipKind::SubstTable, subst_cols::S_ABS));
    round_trip(&mut ir, &rt);
}

#[test]
fn byte_histogram_and_division_boundaries() {
    use CvExpr::*;
    let mut program = CvProgram::new();
    let x = Box::new(Var(0));
    let y = Box::new(Var(1));
    let mut body = Mod(x.clone(), y.clone());
    for expression in [
        Div(x.clone(), y.clone()),
        Lt(x.clone(), y.clone()),
        Sub(x, y),
        Mul(Box::new(Num(1)), Box::new(Num((1 << 30) - 1))),
    ] {
        body = Let(Box::new(expression), Box::new(body));
    }
    let id = program.add_fn("arith", 2, body);
    let mut kernel = HolKernel::new();
    let mut traces = vec![];
    let mut exports = vec![];
    for (i, (x, y, expected)) in [(17, 5, 2), (17, 0, 17), (2, 255, 2), (9, 9, 0)]
        .into_iter()
        .enumerate()
    {
        let (thm, trace) =
            eval_and_bridge_to_hol(&mut kernel, &program, id, &[x, y], i as u32 + 1).unwrap();
        assert_eq!(trace.output, expected);
        traces.push(trace);
        exports.push((format!("arith_{i}"), thm));
    }
    let rt = HeterogeneousRuntime::cpu_with_budget(32 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(&kernel, &traces, &exports, 2, rt.budget.clone());
    let table = &ir.segments[0]
        .tables
        .iter()
        .find(|(chip, _)| *chip == ChipKind::ByteTable)
        .unwrap()
        .1;
    assert_eq!(table.num_rows(), 256);
    for i in 0..256 {
        assert_eq!(table.get_row(i)[byte_cols::VAL], BabyBear::from(i));
    }
    for i in [63, 252, 255] {
        assert!(!table.get_row(i)[byte_cols::MULT].is_zero());
    }
    round_trip(&mut ir, &rt);
}

#[test]
fn nested_calls_require_matching_return_ids() {
    let (program, id) = CvProgram::with_gcd();
    let mut kernel = HolKernel::new();
    let (thm, mut trace) =
        eval_and_bridge_to_hol(&mut kernel, &program, id, &[1071, 462], 1).unwrap();
    let rt = HeterogeneousRuntime::cpu_with_budget(32 << 20).unwrap();
    let lower = |trace| {
        RelationalIrProgram::lower(
            &kernel,
            &[trace],
            &[("gcd".into(), thm)],
            8,
            rt.budget.clone(),
        )
    };
    round_trip(&mut lower(trace.clone()), &rt);
    trace
        .rows
        .iter_mut()
        .find(|r| r.op == CvOp::CallSite)
        .unwrap()
        .call_id += 1;
    assert!(!lower(trace).verify_bus_conservation());
}

#[test]
fn shared_substitutions_charge_edges_once_and_all_root_reads() {
    let mut k = HolKernel::new();
    let result = execute_holp_script(
        &mut k,
        r#"
        (assume a (var p bool))
        (inst b ((p bool (var q bool))) a)
        (inst c ((p bool (var q bool))) a)
        (inst other ((p bool (var r bool))) a)
        (refl d (var p bool))
        (inst e ((p bool (var q bool))) d)
        (inst f ((p bool (var q bool))) d)
        (export b)
        (export c)
        (export other)
        (export e)
        (export f)
    "#,
    )
    .unwrap();
    assert_eq!(k.terms.inst_maps().len(), 2);
    let p = k.steps()[0].concl;
    let q = k.steps()[1].concl;
    let runtime = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = RelationalIrProgram::lower(
        &k,
        &[],
        &result.exported_theorems,
        2,
        runtime.budget.clone(),
    );
    assert!(ir.verify_bus_conservation());
    let table = &mut ir.segments[0]
        .tables
        .iter_mut()
        .find(|(c, _)| *c == ChipKind::SubstTable)
        .unwrap()
        .1;
    let matches: Vec<_> = (0..table.num_rows())
        .filter(|&i| {
            let row = table.get_row(i);
            row[subst_cols::SRC_TERM].as_u32() == p.raw()
                && row[subst_cols::DST_TERM].as_u32() == q.raw()
        })
        .collect();
    assert_eq!(matches.len(), 1);
    // Two conclusion reads, two hypothesis reads and two edges in p = p.
    let mult = &mut table.col_slice_mut(subst_cols::BUS_MULT).unwrap()[matches[0]];
    assert_eq!(mult.as_u32(), 6);
    *mult -= BabyBear::ONE;
    assert!(!ir.verify_bus_conservation());
    assert!(prove_zkhol_program(&mut ir, FriConfig::default(), &runtime).is_err());
}

#[test]
fn proof_maps_can_extend_only_outside_the_premise() {
    let runtime = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    for reverse in [false, true] {
        let mut k = HolKernel::new();
        // q in the image of p must remain q. Both hypotheses and conclusions
        // read p. The two typed maps must stay distinct in the source DAG.
        let a = "(inst a ((p bool (var q bool))) base)";
        let b = "(inst b ((q bool (var r bool)) (p bool (var q bool))) base)";
        let (first, second) = if reverse { (b, a) } else { (a, b) };
        let script = format!(
            "(assume base (var p bool)) {first} {second}
             (refl eq (var p bool))
             (inst c ((p bool (var q bool))) eq)
             (export a) (export b) (export c)"
        );
        let result = execute_holp_script(&mut k, &script).unwrap();
        assert_ne!(k.steps()[1].aux1, k.steps()[2].aux1);
        assert_eq!(k.steps()[1].concl, k.steps()[2].concl);
        let lower = || {
            RelationalIrProgram::lower(
                &k,
                &[],
                &result.exported_theorems,
                2,
                runtime.budget.clone(),
            )
        };
        let mut ir = lower();
        let table = ir.segments[0]
            .tables
            .iter_mut()
            .find(|(c, _)| *c == ChipKind::SubstTable)
            .unwrap();
        let i = table
            .1
            .col_slice(subst_cols::SRC_TERM)
            .unwrap()
            .iter()
            .position(|v| v.as_u32() == k.steps()[0].concl.raw())
            .unwrap();
        let row = table.1.get_row(i);
        assert_eq!(row[subst_cols::BUS_MULT].as_u32(), 6);
        assert_eq!(row[subst_cols::AUX_PARAM].as_u32(), 2);
        table.1.col_slice_mut(subst_cols::AUX_PARAM).unwrap()[i] = BabyBear::ONE;
        assert!(!ir.verify_bus_conservation());
        assert!(prove_zkhol_program(&mut ir, FriConfig::default(), &runtime).is_err());
        round_trip(&mut lower(), &runtime);
    }
}
