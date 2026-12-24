use super::*;
use crate::logup::ChipAuxTrace;
use zkhol_hol::HolKernel;

fn lower_chain(rt: &HeterogeneousRuntime, count: usize, cap: usize) -> RelationalIrProgram {
    let mut kernel = HolKernel::new();
    let x = kernel.terms.mk_fvar("x", kernel.types.ty_num);
    let mut t = kernel.rule_refl(x).unwrap();
    for _ in 1..count {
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
fn tight_budget_spills_only_the_required_rule_input() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
            let mut ir = lower_chain(&rt, 1024, 256);
            let expected = ir.statement.clone();
            let cfg = FriConfig {
                zero_knowledge: true,
                num_queries: 4,
                ..FriConfig::default()
            };
            let need = crate::schedule::split_proof_bytes(&expected, 256, &cfg).unwrap()
                + ir.digest_bytes();
            let busy = rt
                .budget
                .try_reserve(rt.budget.available() - need + 1, "other job")
                .unwrap();
            let proof = prove_zkhol_program(&mut ir, cfg, &rt).unwrap();
            drop(busy);
            verify_zkhol_proof_against(&proof, &expected).unwrap();
            let spilled: Vec<_> = ir
                .segments
                .iter()
                .flat_map(|s| &s.tables)
                .filter(|(chip, _)| *chip == ChipKind::ProofRuleTable)
                .map(|(_, t)| t.is_spilled())
                .collect();
            assert_eq!(spilled, [false, false, false, true]);
            assert!(ir.check_bus_conservation(Some(&rt.ssd)).unwrap());
            let stats = rt.budget.stats();
            assert!(stats.total_ssd_reads > 0);
            assert!(stats.peak_committed_bytes <= stats.max_ram_bytes);
            assert_eq!(stats.reserved_bytes, 0);
        });
}

#[test]
fn physical_segment_crosses_a_domain_boundary() {
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut ir = lower_chain(&rt, 29, 11);
    ir.segments[1].tables[0].1.spill_to_ssd(&rt.ssd).unwrap();
    // Exercise the same split as a 2^25-row domain with small tables.
    let groups = domains::<16>(&mut ir.segments, 29, &rt, |_| Ok(())).unwrap();
    assert_eq!(groups.len(), 2);
    for (id, group) in groups.iter().enumerate() {
        let (_, Table::Split(rows)) = group
            .tables
            .iter()
            .find(|(kind, _)| *kind == ChipKind::ProofRuleTable)
            .unwrap()
        else {
            panic!()
        };
        let mut col = vec![BabyBear::ONE; 16];
        rows.read_column(zkhol_ir::proof_cols::THM_ID, &mut col)
            .unwrap();
        for (local, value) in col.into_iter().enumerate() {
            let i = id * 16 + local;
            assert_eq!(value, BabyBear::new(if i < 29 { i as u32 + 1 } else { 0 }));
        }
    }
}

#[test]
fn segment_prefixes_match_contiguous_logup_across_ssd_blocks() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            let rt = HeterogeneousRuntime::cpu_with_budget(128 << 20).unwrap();
            let count = 2 * TILE + 9;
            let mut ir = lower_chain(&rt, count, TILE + 5);
            ir.segments[1].tables[0].1.spill_to_ssd(&rt.ssd).unwrap();
            let challenge = |i| {
                Ext4::new(
                    BabyBear::new(i),
                    BabyBear::ONE,
                    BabyBear::TWO,
                    BabyBear::new(7),
                )
            };
            let digests = ir.compute_ast_digests(challenge(101));
            let alpha = challenge(211);
            let beta = challenge(307);
            let groups =
                domains::<MAX_RULE_ROWS>(&mut ir.segments, count, &rt, |_| Ok(())).unwrap();
            let chip = ChipKind::ProofRuleTable;
            let (_, Table::Split(rows)) = groups[0]
                .tables
                .iter()
                .find(|(kind, _)| *kind == chip)
                .unwrap()
            else {
                panic!()
            };
            assert_eq!(
                rows.windows().map(|w| w.count).collect::<Vec<_>>(),
                [TILE, 5, TILE, 4]
            );
            let mut main = vec![vec![BabyBear::ZERO; rows.height]; chip.num_cols()];
            for (j, col) in main.iter_mut().enumerate() {
                rows.read_column(j, col).unwrap();
            }
            let backend = rt.backend.as_ref();
            let expected = ChipAuxTrace::build(chip, &main, &digests, alpha, beta, backend);
            for parallel in [false, true] {
                let aux = ChipAuxTrace::from_segments(
                    rows,
                    rows.height,
                    &digests,
                    alpha,
                    beta,
                    backend,
                    parallel,
                )
                .unwrap();
                assert_eq!(aux.claimed_sum, expected.claimed_sum);
                for (j, (got, want)) in aux.cols.iter().zip(&expected.cols).enumerate() {
                    assert!(got == want, "auxiliary column {j} differs");
                }
            }
            assert!(ir.segments[1].tables[0].1.is_spilled());
        });
}
