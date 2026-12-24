#![cfg(feature = "prover")]

use zkhol_backend::HeterogeneousRuntime;
use zkhol_hol::HolKernel;
use zkhol_ir::{ChipKind, RelationalIrProgram};
use zkhol_zk::{FriConfig, StarkError, prove_zkhol_program, verify_zkhol_proof};

fn chain(rt: &HeterogeneousRuntime, n: usize) -> RelationalIrProgram {
    segmented_chain(rt, n, n)
}

fn segmented_chain(rt: &HeterogeneousRuntime, n: usize, cap: usize) -> RelationalIrProgram {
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
        cap,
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
                ..FriConfig::default()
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

#[test]
fn fresh_masks_bind_the_same_statement_after_spill() {
    use zkhol_zk::{AggregationTree, verify_zkhol_proof_against};

    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = chain(&rt, 32);
    let expected = ir.statement.clone();
    let cfg = FriConfig {
        zero_knowledge: true,
        ..FriConfig::default()
    };
    let first = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
    verify_zkhol_proof_against(&first, &expected).unwrap();
    // Force root-only commitment, then reconstruct the same masked columns.
    for (_, table) in &mut ir.segments[0].tables {
        table.spill_to_ssd(&rt.ssd).unwrap();
    }
    let mut second = prove_zkhol_program(&mut ir, cfg, &rt).unwrap();
    verify_zkhol_proof_against(&second, &expected).unwrap();
    assert_ne!(first.root_digest, second.root_digest);
    assert!(rt.budget.stats().total_ssd_reads > 0);
    let AggregationTree::Leaf(a) = &first.tree else {
        panic!()
    };
    let AggregationTree::Leaf(b) = &second.tree else {
        panic!()
    };
    for (old, new) in a.chip_proofs.iter().zip(&b.chip_proofs) {
        assert_ne!(old.main_root, new.main_root);
        assert_ne!(old.aux_root, new.aux_root);
        assert!(new.domain_size >= 256);
        assert_eq!(new.fri.final_coeffs.len(), 5);
    }
    use zkhol_field::{BabyBear, Ext4};
    let check = |edit: fn(&mut zkhol_zk::ChipStarkProof)| {
        let mut proof = first.clone();
        let AggregationTree::Leaf(seg) = &mut proof.tree else {
            unreachable!()
        };
        edit(&mut seg.chip_proofs[0]);
        assert!(verify_zkhol_proof_against(&proof, &expected).is_err());
    };
    check(|cp| cp.hiding = None);
    check(|cp| cp.hiding.as_mut().unwrap().rows[0][4] += BabyBear::ONE);
    check(|cp| cp.hiding.as_mut().unwrap().shared[1] += Ext4::ONE);
    check(|cp| cp.hiding.as_mut().unwrap().local[0] += Ext4::ONE);
    check(|cp| cp.claimed_logup_sum += Ext4::ONE);
    check(|cp| cp.openings[0].quot_row[0] += BabyBear::ONE);
    check(|cp| cp.domain_size *= 2);
    let mut different = first.clone();
    different.statement.table_domains[ChipKind::TermTable as usize] *= 2;
    assert!(verify_zkhol_proof(&different).is_err());
    second.fri_cfg.zero_knowledge = false;
    assert!(verify_zkhol_proof_against(&second, &expected).is_err());
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn logical_proof_is_independent_of_lowering_tiles() {
    let build = |cap| {
        let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
        let mut ir = segmented_chain(&rt, 33, cap);
        let count = ir.segments.len();
        if count > 1 {
            ir.segments[1].tables[0].1.spill_to_ssd(&rt.ssd).unwrap();
        }
        let peak = rt.budget.peak_ram_bytes();
        let proof = prove_zkhol_program(&mut ir, FriConfig::default(), &rt).unwrap();
        assert_eq!(rt.budget.peak_ram_bytes(), peak);
        assert_eq!(rt.budget.stats().reserved_bytes, 0);
        if count > 1 {
            assert!(ir.segments[1].tables[0].1.is_spilled());
        }
        assert_eq!(ir.segments.len(), count);
        assert!(ir.check_bus_conservation(Some(&rt.ssd)).unwrap());
        assert_eq!(proof.tree.num_leaves(), 1);
        verify_zkhol_proof(&proof).unwrap();
        serde_json::to_vec(&proof).unwrap()
    };
    let expected = build(33);
    assert_eq!(build(1), expected);
    assert_eq!(build(11), expected);
}

#[test]
fn discarded_padding_is_checked_in_memory_and_on_disk() {
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = segmented_chain(&rt, 33, 11);
    ir.segments[1].tables[0].1.col_slice_mut(4).unwrap()[11] = zkhol_field::BabyBear::ONE;
    for spilled in [false, true] {
        if spilled {
            ir.segments[1].tables[0].1.spill_to_ssd(&rt.ssd).unwrap();
        }
        let result = prove_zkhol_program(&mut ir, FriConfig::default(), &rt);
        assert!(matches!(
            result,
            Err(StarkError::VerificationFailed(msg)) if msg == "invalid logical table layout"
        ));
        assert_eq!(ir.segments[1].proof_step_range, (11, 22));
        assert_eq!(ir.segments[1].tables[0].1.is_spilled(), spilled);
        assert_eq!(rt.budget.stats().reserved_bytes, 0);
    }
}
