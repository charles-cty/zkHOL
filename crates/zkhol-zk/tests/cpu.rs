#![cfg(feature = "prover")]

use zkhol_backend::HeterogeneousRuntime;
use zkhol_hol::HolKernel;
use zkhol_ir::{ChipKind, RelationalIrProgram};
use zkhol_zk::{FriConfig, StarkError, prove_zkhol_program, verify_zkhol_proof};

fn chain(rt: &HeterogeneousRuntime, n: usize) -> RelationalIrProgram {
    let mut kernel = HolKernel::new();
    let x = kernel.terms.mk_fvar("x", kernel.types.ty_num);
    let mut t = kernel.rule_refl(x).unwrap();
    for _ in 1..n {
        t = kernel.rule_trans(t, t).unwrap();
    }
    RelationalIrProgram::try_lower(
        &kernel,
        &[],
        &[("chain".to_owned(), t)],
        n,
        rt.budget.clone(),
        Some(&rt.ssd),
    )
    .unwrap()
}

#[test]
fn prover_rejects_unbalanced_exports_without_a_preflight_scan() {
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = chain(&rt, 32);
    let mut extra = ir.statement.exported_theorems[0].clone();
    extra.name = "another_name".to_string();
    ir.statement.exported_theorems.push(extra);
    assert!(ir.statement.validate());
    let result = prove_zkhol_program(&mut ir, FriConfig::default(), &rt);
    assert!(
        matches!(result, Err(StarkError::VerificationFailed(msg)) if msg == "unbalanced program lookups")
    );
}

#[test]
fn admission_fails_before_a_large_allocation() {
    let rt = HeterogeneousRuntime::cpu_with_budget(2 << 20).unwrap();
    let mut ir = chain(&rt, 512);
    let _guard = rt
        .budget
        .try_reserve(rt.budget.available() - 1024, "competing work")
        .unwrap();
    let result = prove_zkhol_program(&mut ir, FriConfig::default(), &rt);
    assert!(matches!(result, Err(StarkError::Budget(_))));
    drop(_guard);
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn streamed_and_resident_proofs_match() {
    // Avoid dependence on the CI machine's thread count. A 2048-row table
    // needs two SSD tiles, including a transition across the wrap point.
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
            let mut ir = chain(&rt, 2048);
            let cfg = FriConfig {
                blowup: 4,
                num_queries: 4,
            };
            let expected = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
            assert_eq!(rt.budget.stats().total_ssd_writes, 0);
            let table = &mut ir.segments[0]
                .tables
                .iter_mut()
                .find(|(k, _)| *k == ChipKind::ProofRuleTable)
                .unwrap()
                .1;
            table.spill_to_ssd(&rt.ssd).unwrap();
            assert!(ir.check_bus_conservation(Some(&rt.ssd)).unwrap());
            let _guard = rt
                .budget
                .try_reserve(rt.budget.available() - (11 << 20), "competing work")
                .unwrap();
            let proof = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
            assert!(rt.budget.stats().total_ssd_writes > 4 << 20);
            verify_zkhol_proof(&proof).unwrap();
            assert_eq!(
                serde_json::to_vec(&proof).unwrap(),
                serde_json::to_vec(&expected).unwrap()
            );
            drop(_guard);
            assert_eq!(rt.budget.stats().reserved_bytes, 0);
            let again = prove_zkhol_program(&mut ir, cfg, &rt).unwrap();
            assert_eq!(again.root_digest, expected.root_digest);
        });
}
