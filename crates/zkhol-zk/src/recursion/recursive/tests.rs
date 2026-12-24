use super::*;
use zkhol_hol::{HolKernel, execute_holp_script};

fn program(rt: &HeterogeneousRuntime, cap: usize) -> RelationalIrProgram {
    let mut kernel = HolKernel::new();
    let result = execute_holp_script(
        &mut kernel,
        "(refl a (var x bool)) (trans b a a) (trans c b b) (trans d c c) (trans e d d) (export e)",
    )
    .unwrap();
    RelationalIrProgram::lower(
        &kernel,
        &[],
        &result.exported_theorems,
        cap,
        rt.budget.clone(),
    )
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "run the complete recursive STARK tree with --release"
)]
fn recursive_segment_tree() {
    let rt = HeterogeneousRuntime::cpu_with_budget(3 << 30).unwrap();
    let mut ir = program(&rt, 1);
    ir.segments[1].tables[0].1.spill_to_ssd(&rt.ssd).unwrap();
    assert_eq!(ir.segments.len(), 5);
    let expected = ir.statement.clone();
    let cfg = FriConfig {
        num_queries: 2,
        zero_knowledge: true,
        ..FriConfig::default()
    };
    let key = RecursiveKey::for_prover(&expected, &cfg, 1, &rt).unwrap();
    let proof = key.prove(ir, &rt).unwrap();
    assert!(rt.budget.stats().total_ssd_reads > 0);
    assert!(rt.budget.stats().peak_committed_bytes <= rt.budget.max_ram_bytes());
    let mut other = expected.clone();
    other.exported_theorems[0].name.push('x');
    assert!(key.verify(&proof, &other).is_err());
    let key = RecursiveKey::new(&expected, &cfg, 1).unwrap();
    key.verify(&proof, &expected).unwrap();
    let mut changed = proof.clone();
    changed.root[0] += F::ONE;
    assert!(key.verify(&changed, &expected).is_err());
    let mut changed = proof.clone();
    changed.tables[0].main_root[0] += F::ONE;
    assert!(key.verify(&changed, &expected).is_err());
    let mut changed = proof.clone();
    changed.tables[1].ood.aux_at_z[0] += Ext4::ONE;
    assert!(key.verify(&changed, &expected).is_err());
    let mut changed = proof;
    changed.tables[2].hiding.as_mut().unwrap().shared[0] += Ext4::ONE;
    assert!(key.verify(&changed, &expected).is_err());
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn private_inputs_match_native_chips_and_fixed_code() {
    let rt = HeterogeneousRuntime::cpu_with_budget(128 << 20).unwrap();
    let mut ir = program(&rt, 2);
    for (zero_knowledge, num_queries) in [(false, 33), (true, 9)] {
        let cfg = FriConfig {
            num_queries,
            zero_knowledge,
            ..Default::default()
        };
        let proof = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
        let mut seen = false;
        verify_tables(&proof, &mut |cp, challenges, cfg| {
            let shape = (cp.chip, cp.domain_size);
            let compile = |p: Option<&ChipStarkProof>, size, witness| {
                circuit::build(size, witness, || {
                    let global = challenges.map(V::private);
                    child::verify(
                        shape,
                        &child::Header::read(p, cfg.zero_knowledge),
                        global,
                        None,
                        cfg,
                        p,
                    )?;
                    Ok(())
                })
            };
            let count = compile(None, None, false)?;
            let size = Some((count.gates, count.calls));
            let a = compile(None, size, false)?;
            let b = compile(Some(cp), size, true)?;
            assert_eq!(a.code, b.code);
            if cp.chip == ChipKind::ProofRuleTable {
                seen = true;
                let reject = |change: fn(&mut ChipStarkProof)| {
                    let mut other = cp.clone();
                    change(&mut other);
                    assert!(compile(Some(&other), size, true).is_err());
                };
                reject(|p| p.ood.main_at_gz[0] += Ext4::ONE);
                reject(|p| p.ood.quot_at_z[11] += Ext4::ONE);
                reject(|p| p.fri.final_coeffs[0] += Ext4::ONE);
                reject(|p| p.openings[0].main_row[0] += F::ONE);
                reject(|p| p.fri.layers[0].pairs[0][0] += Ext4::ONE);
                if zero_knowledge {
                    reject(|p| p.hiding.as_mut().unwrap().local[1] += Ext4::ONE);
                    reject(|p| p.hiding.as_mut().unwrap().rows[0][15] += F::ONE);
                }
            }
            Ok(())
        })
        .unwrap();
        assert!(seen);
    }
}

#[test]
fn recursive_key_rejects_unavailable_memory_and_invalid_shapes() {
    let rt = HeterogeneousRuntime::cpu_with_budget(16 << 20).unwrap();
    let ir = program(&rt, 2);
    let cfg = FriConfig {
        num_queries: 1,
        ..Default::default()
    };
    let busy = rt
        .budget
        .try_reserve(rt.budget.available() - (512 << 10), "other job")
        .unwrap();
    assert!(matches!(
        RecursiveKey::for_prover(&ir.statement, &cfg, 2, &rt),
        Err(StarkError::Budget(_))
    ));
    drop(busy);
    assert!(RecursiveKey::with_memory_limit(&ir.statement, &cfg, 2, 1024).is_err());
    assert!(RecursiveKey::new(&ir.statement, &cfg, 0).is_err());
    assert!(RecursiveKey::new(&ir.statement, &cfg, usize::MAX).is_err());
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn rule_leaves_bind_start_and_active_length() {
    let rt = HeterogeneousRuntime::cpu_with_budget(128 << 20).unwrap();
    let cfg = FriConfig {
        num_queries: 1,
        ..Default::default()
    };
    let mut ir = program(&rt, 5);
    let key = RecursiveKey::for_prover(&ir.statement, &cfg, 5, &rt).unwrap();
    let (_, t) = ir.segments[0]
        .tables
        .iter_mut()
        .find(|(k, _)| *k == ChipKind::ProofRuleTable)
        .unwrap();
    for x in &mut t.col_slice_mut(zkhol_ir::proof_cols::THM_ID).unwrap()[..5] {
        *x += F::ONE;
    }
    assert!(key.prove(ir, &rt).is_err());
    let mut ir = program(&rt, 5);
    ir.segments[0].proof_step_range = (0, 4);
    assert!(key.prove(ir, &rt).is_err());
    let ir = program(&rt, 5);
    let small = HeterogeneousRuntime::cpu_with_budget(1 << 20).unwrap();
    assert!(matches!(key.prove(ir, &small), Err(StarkError::Budget(_))));
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn extremal_query_words_have_the_native_coset_points() {
    child::check_query_points();
}
