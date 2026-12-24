use super::*;
use crate::{
    FriProof,
    fri::{fri_prove, fri_verify},
};
use zkhol_backend::HeterogeneousRuntime;

fn child(rt: &HeterogeneousRuntime, cfg: &FriConfig, n: usize, domain: &[u8]) -> (Claim, FriProof) {
    let mut transcript = Transcript::new(domain);
    let state = transcript.aligned_state().unwrap();
    let shift = F::new(GENERATOR);
    let omega = F::two_adic_generator(n.ilog2() as usize);
    let (tail, width) = cfg.tail();
    let degree = n / tail * width - 1;
    let evals = std::iter::successors(Some(shift), |&x| Some(x * omega))
        .take(n)
        .map(|x| Ext4([x, x.square(), x.pow(3), x.pow(degree as u64)]))
        .collect();
    let (proof, _) = fri_prove(evals, shift, cfg, &mut transcript, rt.backend.as_ref());
    let queries = fri_verify(&proof, n, shift, cfg, &mut Transcript::new(domain)).unwrap();
    (
        Claim {
            state,
            domain_size: n,
            queries,
        },
        proof,
    )
}

#[test]
fn proves_two_fri_instances_with_shared_paths() {
    let rt = HeterogeneousRuntime::cpu_with_budget(128 << 20).unwrap();
    let cfg = FriConfig {
        num_queries: 9,
        ..Default::default()
    };
    let (a, left) = child(&rt, &cfg, 32, b"first");
    let (b, right) = child(&rt, &cfg, 64, b"second");
    let claims = [a, b];
    let batch = Batch::new(&cfg, &claims).unwrap();
    assert!(batch.witness(&[&right, &left], &[], &rt).is_err());
    let proof = batch.prove(&[&left, &right], &rt).unwrap();
    drop((left, right));
    batch.verify(&proof).unwrap();
    let changed = |edit: fn(&mut [Claim; 2])| {
        let mut other = claims.clone();
        edit(&mut other);
        assert!(Batch::new(&cfg, &other).unwrap().verify(&proof).is_err());
    };
    changed(|v| v.swap(0, 1));
    changed(|v| v[0].queries[0].1 += Ext4::ONE);
    changed(|v| v[1].state[0] += F::ONE);
    changed(|v| {
        let q = &mut v[1].queries;
        let i = q.iter().position(|&(index, _)| index != q[0].0).unwrap();
        q.swap(0, i);
    });
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
    assert_eq!(rt.budget.live_ram_bytes(), 0);
}

#[test]
fn masked_batch_checks_the_fifth_coefficient_and_every_path() {
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let cfg = FriConfig {
        num_queries: 2,
        zero_knowledge: true,
        ..Default::default()
    };
    let (claim, child) = child(&rt, &cfg, 512, b"masked");
    assert_ne!(child.final_coeffs[4], Ext4::ZERO);
    let claims = [claim];
    let batch = Batch::new(&cfg, &claims).unwrap();
    let reject = |edit: fn(&mut FriProof)| {
        let mut changed = child.clone();
        edit(&mut changed);
        assert!(batch.witness(&[&changed], &[], &rt).is_err());
        assert_eq!(rt.budget.live_ram_bytes(), 0);
    };
    reject(|p| p.layers.clear());
    reject(|p| p.layer_roots.truncate(1));
    reject(|p| p.final_coeffs.truncate(4));
    reject(|p| p.final_coeffs.push(Ext4::ONE));
    reject(|p| p.layers[0].pairs.clear());
    reject(|p| p.layers[0].pairs[0][1] += Ext4::ONE);
    reject(|p| p.layers[0].proof.siblings[0][1] += F::ONE);
    reject(|p| {
        p.layers
            .last_mut()
            .unwrap()
            .proof
            .siblings
            .push([F::ZERO; RATE])
    });
    let guard = rt
        .budget
        .try_reserve(rt.budget.available() - (80 << 10), "other job")
        .unwrap();
    assert!(matches!(
        batch.prove(&[&child], &rt),
        Err(StarkError::Budget(_))
    ));
    drop(guard);
    let proof = batch.prove(&[&child], &rt).unwrap();
    drop(child);
    batch.verify(&proof).unwrap();
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
    assert_eq!(rt.budget.live_ram_bytes(), 0);
}

#[test]
fn public_shape_bounds_repeated_draws_and_domains() {
    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let cfg = FriConfig {
        num_queries: 256,
        ..Default::default()
    };
    let (claim, proof) = child(&rt, &cfg, 32, b"repetitions");
    let claims = [claim];
    let batch = Batch::new(&cfg, &claims).unwrap();
    let tables = batch.witness(&[&proof], &[], &rt).unwrap();
    assert_eq!(tables[0].1.num_rows(), batch.layout[0].1);
    assert_eq!(tables[1].1.num_rows(), batch.layout[1].1);
    drop(tables);
    assert!(Batch::new(&cfg, &[]).is_err());
    let mut other = claims.clone();
    for n in [0, 16, 33, 1 << 28, usize::MAX] {
        other[0].domain_size = n;
        assert!(Batch::new(&cfg, &other).is_err());
    }
    other[0].domain_size = 1 << 27;
    assert!(Batch::new(&cfg, &other).is_ok());
    other[0].domain_size = 32;
    other[0].queries[0].0 = 32;
    assert!(Batch::new(&cfg, &other).is_err());
    other[0].queries.remove(0);
    assert!(Batch::new(&cfg, &other).is_err());
    assert_eq!(rt.budget.stats().reserved_bytes, 0);
}

#[test]
fn private_blocks_match_the_native_transcript_and_deep_values() {
    use crate::{prove_zkhol_program, recursion::verify_tables, stark::verify_chip_observed};
    use zkhol_field::{poseidon2_hash, poseidon2_permute};
    use zkhol_hol::{HolKernel, execute_holp_script};
    use zkhol_ir::RelationalIrProgram;

    let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    let mut kernel = HolKernel::new();
    let result = execute_holp_script(
        &mut kernel,
        "(refl r0 (var x num)) (trans r1 r0 r0) (export r1)",
    )
    .unwrap();
    let mut ir = RelationalIrProgram::lower(
        &kernel,
        &[],
        &result.exported_theorems,
        1,
        rt.budget.clone(),
    );
    for zero_knowledge in [false, true] {
        let cfg = FriConfig {
            zero_knowledge,
            num_queries: if zero_knowledge { 3 } else { 33 },
            ..Default::default()
        };
        let program = prove_zkhol_program(&mut ir, cfg.clone(), &rt).unwrap();
        let mut repeated = false;
        let mut partial = false;
        verify_tables(&program, &mut |chip, challenges, cfg| {
            let (claim, draws) = verify_chip_observed(chip, challenges, cfg, &mut ())?;
            let plan = Plan::new(chip, challenges, cfg, draws, &claim)?;
            let mut state = [F::ZERO; WIDTH];
            let mut acc = Ext4::ZERO;
            let mut step = 0;
            let mut leaves = vec![Vec::new(); plan.roots.len()];
            let mut samples = 0;
            plan.visit(1, 100, |op, src| {
                let mut block = op.block;
                let mut expected = None;
                if let Some(src) = src {
                    let row = &chip.openings[src.slot];
                    let words: &[F] = match src.tree {
                        0 => &row.main_row,
                        1 => &row.aux_row,
                        2 => &row.quot_row,
                        3 => &chip.hiding.as_ref().unwrap().rows[src.slot],
                        _ => unreachable!(),
                    };
                    block[..op.width].copy_from_slice(&words[src.start..src.start + op.width]);
                    partial |= op.width < RATE;
                    if op.leaf {
                        expected = Some(poseidon2_hash(words));
                        leaves[src.tree].push(step);
                    }
                }
                step += 1;
                if op.reset {
                    state = [F::ZERO; WIDTH];
                    state[WIDTH - 1] = F::from(op.tag);
                }
                let pre = state;
                for (x, w) in state.iter_mut().zip(block) {
                    *x += w;
                }
                poseidon2_permute(&mut state);
                for (i, v) in op.draws.into_iter().enumerate() {
                    if let Some(v) = v {
                        assert_eq!(&state[4 * i..4 * i + 4], &v.0);
                    }
                }
                if op.seed {
                    assert_eq!(state, claim.state);
                }
                if let Some(digest) = expected {
                    assert_eq!(&state[..RATE], &digest);
                }
                let mut row = op.row(step);
                fri::sponge(&mut row, step, pre, block, state);
                op.accumulate(&mut row, &mut acc);
                if op.count > 0 {
                    let values: Vec<_> = claim
                        .queries
                        .iter()
                        .filter(|&&(i, _)| i == op.index)
                        .collect();
                    assert_eq!(values.len(), op.count);
                    assert!(values.iter().all(|v| v.1 == acc));
                    repeated |= op.count > 1;
                    samples += op.count;
                }
            });
            assert_eq!(step, plan.blocks());
            assert_eq!(samples, cfg.num_queries);
            for (k, rows) in leaves.into_iter().enumerate() {
                assert!(plan.leaf_rows(k).eq(rows));
            }
            Ok(())
        })
        .unwrap();
        assert!(partial);
        if !zero_knowledge {
            assert!(repeated);
        }
    }
}

#[test]
fn opening_constraints_enforce_padding_state_and_cross_matrix_sum() {
    use zkhol_ir::semantics::{Check, constrain, fri::input::Input};
    struct Local(bool);
    impl Check<Ext4> for Local {
        fn zero(&mut self, x: Ext4) {
            self.0 &= x.is_zero();
        }
        fn transition(&mut self, x: Ext4) {
            self.zero(x);
        }
        fn first(&mut self, _: Ext4) {}
        fn last(&mut self, _: Ext4) {}
    }
    fn valid(row: &fri::Row, next: &fri::Row) -> bool {
        let mut result = Local(true);
        constrain(
            ChipKind::FriVerifier,
            &row.map(Ext4::from_base),
            &next.map(Ext4::from_base),
            &mut result,
        );
        result.0
    }
    let blank = [F::ZERO; fri::COLUMNS];
    let initial = |tag| {
        let mut state = [F::ZERO; WIDTH];
        state[WIDTH - 1] = F::from(tag);
        state
    };
    let output = [F::TWO; WIDTH];
    let start = Input {
        reset: true,
        tag: 10,
        begin: true,
        width: RATE,
        weights: [Ext4::ONE; RATE],
        ..Default::default()
    };
    let mut first = start.row(1);
    fri::sponge(&mut first, 1, initial(10usize), [F::ONE; RATE], output);
    let mut sum = Ext4::ZERO;
    start.accumulate(&mut first, &mut sum);
    let end = Input {
        reset: false,
        begin: false,
        leaf: true,
        width: 2,
        ..start
    };
    let mut last = end.row(2);
    let mut words = [F::ZERO; RATE];
    words[..2].fill(F::TWO);
    fri::sponge(&mut last, 2, output, words, output);
    end.accumulate(&mut last, &mut sum);
    assert!(valid(&first, &last) && valid(&last, &blank));
    let mut next = Input {
        begin: false,
        ..start
    }
    .row(3);
    fri::sponge(&mut next, 3, initial(10usize), [F::ONE; RATE], output);
    start.accumulate(&mut next, &mut Ext4::default());
    assert!(!valid(&last, &next));
    Input {
        begin: false,
        ..start
    }
    .accumulate(&mut next, &mut sum);
    assert!(valid(&last, &next) && valid(&next, &blank));
    let mut changed = last;
    fri::sponge(&mut changed, 2, initial(10usize), words, output);
    assert!(!valid(&first, &changed));
    words[2] = F::ONE;
    fri::sponge(&mut changed, 2, output, words, output);
    end.accumulate(&mut changed, &mut Ext4::from_u32(8));
    assert!(!valid(&changed, &blank));
    let mut changed = first;
    fri::sponge(&mut changed, 1, initial(9usize), [F::ONE; RATE], output);
    assert!(!valid(&changed, &last));
    let mut changed = first;
    fri::sponge(&mut changed, 1, initial(10usize), [F::TWO; RATE], output);
    assert!(!valid(&changed, &last));
}
