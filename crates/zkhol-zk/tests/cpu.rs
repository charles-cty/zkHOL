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

#[test]
fn verifier_hash_trace_matches_the_approved_proof() {
    use zkhol_store::MemoryBudget;
    use zkhol_zk::{
        AggregationTree,
        recursion::hash_trace::{HashRow, HashTrace, cost::Counts},
    };
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = segmented_chain(&rt, 33, 11);
    let expected = ir.statement.clone();
    for zero_knowledge in [false, true] {
        let cfg = FriConfig {
            zero_knowledge,
            num_queries: 9,
            ..FriConfig::default()
        };
        let mut proof = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
        let AggregationTree::Leaf(leaf) = &proof.tree else {
            panic!()
        };
        let mut bound = Counts::default();
        for chip in &leaf.chip_proofs {
            let counts = Counts::for_chip(chip.chip, chip.domain_size, &cfg).unwrap();
            bound.leaves += counts.leaves;
            bound.parents += counts.parents;
            bound.transcript += counts.transcript;
        }
        let trace = HashTrace::collect(&proof, &expected, rt.budget.clone()).unwrap();
        let counts = trace.counts();
        assert_eq!(counts.transcript, bound.transcript);
        assert!(counts.parents > 0 && counts.parents <= bound.parents);
        assert!(counts.leaves > 0 && counts.leaves <= bound.leaves);
        let mut checked = 0;
        let guard = rt
            .budget
            .try_reserve(
                rt.budget.available() - 37 * size_of::<HashRow>() as u64,
                "other task",
            )
            .unwrap();
        trace
            .visit(|rows| {
                assert!(rows.len() <= 37);
                for row in rows {
                    assert!(row.check(), "permutation {checked} differs");
                    checked += 1;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(checked, counts.total());
        drop((guard, trace));
        assert_eq!(rt.budget.stats().reserved_bytes, 0);

        let tiny = MemoryBudget::new(1, 0);
        assert!(matches!(
            HashTrace::collect(&proof, &expected, tiny.clone()),
            Err(StarkError::Budget(_))
        ));
        assert_eq!(tiny.stats().reserved_bytes, 0);
        let mut other = expected.clone();
        other.total_proof_steps += 1;
        assert!(HashTrace::collect(&proof, &other, rt.budget.clone()).is_err());
        let AggregationTree::Leaf(leaf) = &mut proof.tree else {
            panic!()
        };
        leaf.chip_proofs.last_mut().unwrap().fri.layers[0].pairs[0][0] += zkhol_field::Ext4::ONE;
        assert!(HashTrace::collect(&proof, &expected, rt.budget.clone()).is_err());
        assert_eq!(rt.budget.stats().reserved_bytes, 0);
    }
}

#[test]
fn permutation_batches_bind_the_selected_verifier_calls() {
    use zkhol_field::{BabyBear, Ext4};
    use zkhol_zk::{
        AggregationTree,
        recursion::hash_trace::{Batch, HashTrace, cost::Counts},
    };
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = segmented_chain(&rt, 33, 11);
    let mut program = prove_zkhol_program(&mut ir, FriConfig::default(), &rt).unwrap();
    let trace = HashTrace::collect(&program, &ir.statement, rt.budget.clone()).unwrap();
    let available = rt.budget.available();
    for zero_knowledge in [false, true] {
        let cfg = FriConfig {
            zero_knowledge,
            num_queries: 4,
            ..FriConfig::default()
        };
        assert!(Batch::new(&cfg, Some((&trace, 0..0)), &[]).is_err());
        assert!(Batch::new(&cfg, Some((&trace, 0..usize::MAX)), &[]).is_err());
        // Cross a block boundary and pad the last rows.
        let batch = Batch::new(&cfg, Some((&trace, 247..268)), &[]).unwrap();
        let guard = rt
            .budget
            .try_reserve(available - 1024, "competing task")
            .unwrap();
        assert!(matches!(batch.prove(&[], &rt), Err(StarkError::Budget(_))));
        drop(guard);
        let proof = batch.prove(&[], &rt).unwrap();
        assert_eq!(proof.chip, ChipKind::Permutation);
        assert_eq!(proof.domain_size, cfg.trace_rows(32));
        assert_eq!(proof.hiding.is_some(), zero_knowledge);
        let next = batch.verify_and_collect(&proof, rt.budget.clone()).unwrap();
        let bound = Counts::for_chip(proof.chip, proof.domain_size, &cfg).unwrap();
        let counts = next.counts();
        assert_eq!(counts.transcript, bound.transcript);
        assert!(counts.leaves > 0 && counts.leaves <= bound.leaves);
        assert!(counts.parents > 0 && counts.parents <= bound.parents);
        if !zero_knowledge {
            let second = Batch::new(&cfg, Some((&next, 0..8)), &[]).unwrap();
            let second_proof = second.prove(&[], &rt).unwrap();
            second.verify(&second_proof).unwrap();
        }
        drop(next);
        assert_eq!(rt.budget.available(), available);
        assert!(
            Batch::new(&cfg, Some((&trace, 248..269)), &[])
                .unwrap()
                .verify(&proof)
                .is_err()
        );
        assert!(
            Batch::new(&cfg, Some((&trace, 247..267)), &[])
                .unwrap()
                .verify(&proof)
                .is_err()
        );
        let reject = |edit: fn(&mut zkhol_zk::ChipStarkProof)| {
            let mut changed = proof.clone();
            edit(&mut changed);
            assert!(batch.verify(&changed).is_err());
        };
        reject(|p| p.chip = ChipKind::ByteTable);
        reject(|p| p.openings[0].main_row[2] += BabyBear::ONE);
        reject(|p| p.ood.main_at_z[1] += Ext4::ONE);
        reject(|p| p.claimed_logup_sum += Ext4::ONE);
        if zero_knowledge {
            reject(|p| p.hiding.as_mut().unwrap().shared[0] += Ext4::ONE);
        }
        let AggregationTree::Leaf(leaf) = &mut program.tree else {
            panic!()
        };
        leaf.chip_proofs[0] = proof;
        assert!(verify_zkhol_proof(&program).is_err());
    }
    ir.segments[0].tables.last_mut().unwrap().0 = ChipKind::Permutation;
    assert!(matches!(
        prove_zkhol_program(&mut ir, FriConfig::default(), &rt),
        Err(StarkError::VerificationFailed(msg)) if msg == "invalid logical table layout"
    ));
    drop(trace);
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn program_fri_aggregation_binds_every_table_to_the_approved_statement() {
    use zkhol_field::{BabyBear, Ext4};
    use zkhol_zk::{
        AggregationTree,
        recursion::fri_verifier::{AggregatedProof, TableQueries},
    };

    let rt = HeterogeneousRuntime::cpu_with_budget(128 << 20).unwrap();
    let mut ir = segmented_chain(&rt, 7, 3);
    assert_eq!(ir.segments.len(), 3);
    let expected = ir.statement.clone();
    let cfg = FriConfig {
        num_queries: 2,
        zero_knowledge: true,
        ..FriConfig::default()
    };
    let source = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
    drop(ir);
    let root = source.root_digest;
    let guard = rt
        .budget
        .try_reserve(rt.budget.available() - 1024, "other job")
        .unwrap();
    assert!(matches!(
        AggregatedProof::aggregate(source.clone(), &expected, &cfg, &rt),
        Err(StarkError::Budget(_))
    ));
    drop(guard);
    let mut changed = source.clone();
    let AggregationTree::Leaf(seg) = &mut changed.tree else {
        panic!()
    };
    seg.chip_proofs[0].main_proof.siblings[0][0] += BabyBear::ONE;
    assert!(AggregatedProof::aggregate(changed, &expected, &cfg, &rt).is_err());
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
    let mut changed = source.clone();
    let AggregationTree::Leaf(seg) = &mut changed.tree else {
        panic!()
    };
    seg.chip_proofs[0].hiding.as_mut().unwrap().rows[0][15] += BabyBear::ONE;
    assert!(AggregatedProof::aggregate(changed, &expected, &cfg, &rt).is_err());
    let aggregate = AggregatedProof::aggregate(source, &expected, &cfg, &rt).unwrap();
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
    assert_eq!(rt.budget.live_ram_bytes(), 0);
    let bytes = serde_json::to_vec(&aggregate).unwrap();
    drop(aggregate);
    let proof: AggregatedProof = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(proof.program.root_digest, root);
    let AggregationTree::Leaf(seg) = &proof.program.tree else {
        panic!()
    };
    assert!(seg.chip_proofs.len() > 1);
    assert!(
        seg.chip_proofs
            .iter()
            .all(|cp| cp.fri.positions.len() == cfg.num_queries
                && cp.openings.is_empty()
                && cp.hiding.as_ref().unwrap().rows.is_empty())
    );
    assert_eq!(proof.fri[0].chip, ChipKind::Permutation);
    assert_eq!(proof.fri[1].chip, ChipKind::FriVerifier);
    assert!(proof.fri.iter().all(|cp| cp.hiding.is_some()));
    proof.verify(&expected, &cfg).unwrap();

    let mut other = expected.clone();
    other.exported_theorems[0].name.push('x');
    assert!(proof.verify(&other, &cfg).is_err());
    let mut settings = cfg.clone();
    settings.zero_knowledge = false;
    assert!(proof.verify(&expected, &settings).is_err());
    settings = cfg.clone();
    settings.num_queries += 1;
    assert!(proof.verify(&expected, &settings).is_err());
    let check = |edit: fn(&mut AggregatedProof)| {
        let mut changed = proof.clone();
        edit(&mut changed);
        assert!(changed.verify(&expected, &cfg).is_err());
    };
    check(|p| p.fri.swap(0, 1));
    check(|p| p.fri[1].main_root[0] += BabyBear::ONE);
    check(|p| p.fri[0].hiding = None);
    check(|p| p.program.root_digest[0] += BabyBear::ONE);
    let check_chip = |edit: fn(&mut zkhol_zk::ChipStarkProof<TableQueries, ()>)| {
        let mut changed = proof.clone();
        let AggregationTree::Leaf(seg) = &mut changed.program.tree else {
            panic!()
        };
        edit(&mut seg.chip_proofs[0]);
        assert!(changed.verify(&expected, &cfg).is_err());
    };
    check_chip(|cp| cp.fri.positions.clear());
    check_chip(|cp| cp.fri.positions[0] = usize::MAX);
    check_chip(|cp| cp.fri.draws.eta += Ext4::ONE);
    check_chip(|cp| cp.fri.draws.lambda += Ext4::ONE);
    check_chip(|cp| cp.fri.draws.z += Ext4::ONE);
    check_chip(|cp| cp.fri.draws.hiding = None);
    check_chip(|cp| cp.fri.draws.hiding.as_mut().unwrap()[0] += Ext4::ONE);
    check_chip(|cp| cp.fri.draws.hiding.as_mut().unwrap()[1] += Ext4::ONE);
    check_chip(|cp| cp.hiding.as_mut().unwrap().rows.push([BabyBear::ZERO; 16]));
    check_chip(|cp| cp.ood.aux_at_gz[0] += Ext4::ONE);
    check_chip(|cp| cp.ood.main_at_z.clear());
    check_chip(|cp| cp.chip = ChipKind::FriVerifier);
    // Swapping distinct draws preserves the set of authenticated rows.
    // Only the FRI relation checks their order.
    let mut changed = proof;
    let AggregationTree::Leaf(seg) = &mut changed.program.tree else {
        panic!()
    };
    if let Some(cp) = seg
        .chip_proofs
        .iter_mut()
        .find(|cp| cp.fri.positions[0] != cp.fri.positions[1])
    {
        cp.fri.positions.swap(0, 1);
        assert!(changed.verify(&expected, &cfg).is_err());
    }
}
