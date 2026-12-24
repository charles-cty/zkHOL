use super::*;
use zkhol_field::{GENERATOR, P};

fn matrix(width: usize, rows: usize) -> Vec<Vec<F>> {
    (0..width)
        .map(|j| {
            (0..rows)
                .map(|i| match (i + j) % 17 {
                    0 => F::ZERO,
                    1 => F::NEG_ONE,
                    _ => F::new(((i + 3 * j) as u32).wrapping_mul(P - 123_457)),
                })
                .collect()
        })
        .collect()
}

#[test]
#[ignore = "direct CUDA diagnostic on device 0, independent of automatic selection"]
fn device_equivalence() {
    let gpu = CudaBackend::open(0, 1 << 30).expect("CUDA device 0");
    let budget = gpu.budget.clone();
    let staging = if gpu._staging.is_some() { 4 << 20 } else { 0 };
    assert_eq!(budget.stats().reserved_bytes, staging);
    let cpu = CpuSimdBackend;
    let input = matrix(2, MIN_VECTOR + 5);
    let (a, b) = (&input[0], &input[1]);
    let mut out = vec![F::ZERO; a.len()];
    let mut reference = out.clone();
    for op in 0..3 {
        assert!(gpu.vector(&mut out, a, b, op));
        match op {
            0 => cpu.vec_add(&mut reference, a, b),
            1 => cpu.vec_sub(&mut reference, a, b),
            _ => cpu.vec_mul(&mut reference, a, b),
        }
        assert_eq!(out, reference);
    }

    let edges = [0, 1, 2, (1 << 30) - 1, 1 << 30, P - 3, P - 2, P - 1].map(F::new);
    let x: Vec<_> = (0..a.len()).map(|i| edges[i % edges.len()]).collect();
    let y: Vec<_> = (0..a.len())
        .map(|i| edges[(i / edges.len()) % edges.len()])
        .collect();
    assert!(gpu.vector(&mut out, &x, &y, 2));
    assert!(
        out.iter()
            .zip(x.iter().zip(&y))
            .all(|(&v, (&x, &y))| v == x * y)
    );

    for width in [1, 4, 8, 9, 17, 32] {
        let cols = matrix(width, MIN_ROWS);
        let leaves = cpu.hash_matrix_rows(&cols);
        let expected = cpu.build_merkle_tree(&leaves);
        assert_eq!(gpu.hash_matrix_rows(&cols), leaves);
        assert_eq!(gpu.build_merkle_tree(&leaves), expected);
        assert_eq!(gpu.commit_matrix(&cols), expected);
    }
    let ext: Vec<_> = (0..MIN_ROWS)
        .map(|i| Ext4([a[i], b[i], F::ONE, F::NEG_ONE]))
        .collect();
    assert_eq!(gpu.commit_ext4(&ext), cpu.commit_ext4(&ext));
    assert_eq!(gpu.gpu_stats().batches, 23);

    for (log_n, log_blowup) in [(0, 10), (8, 2), (10, 0), (12, 2)] {
        let n = 1 << log_n;
        let mut cols = matrix(9, n);
        let mut coefficients = cols.clone();
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        let shift = F::new(GENERATOR);
        let expected = cpu.coset_lde_columns(&input, 1 << log_blowup, shift);
        assert_eq!(
            gpu.coset_lde_columns(&input, 1 << log_blowup, shift),
            expected
        );
        let tree = cpu.commit_matrix(&expected);
        let inverse = NttPlan::new(log_n);
        let forward = NttPlan::new(log_n + log_blowup);
        let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
            .take(n)
            .collect();
        for col in &mut coefficients {
            inverse.inverse(col);
        }
        for plan in [Some(&inverse), None] {
            let actual = gpu.try_encode(&mut cols, plan, &forward, &powers).unwrap();
            assert_eq!(cols, coefficients);
            assert_eq!(actual.columns, expected);
            assert_eq!(actual.nodes, tree);
        }
    }
    assert_eq!(gpu.gpu_stats().batches, 35);
    assert_eq!(gpu.gpu_stats().encodings, 8);
    assert_eq!(gpu.gpu_stats().failures, 0);
    assert_eq!(budget.stats().reserved_bytes, staging);
    assert!(budget.stats().live_vram_bytes > 0);
    drop(gpu);
    assert_eq!(budget.stats().reserved_bytes, 0);
    assert_eq!(budget.stats().live_vram_bytes, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn retry_on_cpu_after_device_error() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let cols = matrix(2, MIN_ROWS);
    let before = gpu.gpu_stats().batches;
    // Send a rejected operation to exercise the same error path as a failed launch.
    let mut out = vec![F::ZERO; MIN_VECTOR];
    let v = vec![F::ONE; MIN_VECTOR];
    assert!(!gpu.vector(&mut out, &v, &v, -1));
    assert_eq!(
        gpu.commit_matrix(&cols),
        CpuSimdBackend.commit_matrix(&cols)
    );
    gpu.vec_add(&mut out, &v, &v);
    assert!(out.iter().all(|x| *x == F::TWO));
    assert_eq!(gpu.tier(), ComputeTier::Tier1CpuSimd);
    assert_eq!(gpu.gpu_stats().failures, 1);
    assert_eq!(gpu.gpu_stats().batches, before);
}

#[test]
#[ignore = "requires a CUDA device"]
fn declines_jobs_without_mutating_inputs() {
    let gpu = CudaBackend::open(0, 0).unwrap();
    let mut cols = matrix(3, 256);
    let original = cols.clone();
    let inverse = NttPlan::new(8);
    let forward = NttPlan::new(10);
    assert!(
        gpu.try_encode(&mut cols, Some(&inverse), &forward, &[F::ONE; 256])
            .is_none()
    );
    assert_eq!(cols, original);
    assert!(!gpu.fits(1 << 27, usize::MAX));
    let input = matrix(3, MIN_ROWS);
    {
        let _busy = gpu.device.lock().unwrap();
        assert_eq!(
            gpu.commit_matrix(&input),
            CpuSimdBackend.commit_matrix(&input)
        );
    }
    assert_eq!(gpu.gpu_stats().batches, 0);
    assert_eq!(gpu.gpu_stats().failures, 0);
    assert_eq!(gpu.budget.stats().live_vram_bytes, 0);
}

fn challenge(i: u32) -> Ext4 {
    Ext4(std::array::from_fn(|k| {
        F::new((i + k as u32).wrapping_mul(0x9e3779b9))
    }))
}

#[test]
#[ignore = "requires a CUDA device"]
fn all_chip_kernels_match_scalar_constraints_and_slots() {
    use zkhol_ir::{
        air::{ConstraintFolder, eval_chip_full_air},
        eval_chip_logup_slots,
    };
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let c = crate::Challenges {
        claimed_sum: challenge(3),
        zeta: challenge(11),
        alpha: challenge(19),
        beta: challenge(27),
        lambda: challenge(35),
    };
    let n = MIN_ROWS;
    let g_last = F::two_adic_generator(8).inv();
    let omega = F::two_adic_generator(10);
    let mut points: Vec<_> = (0..n)
        .map(|i| F::new(GENERATOR) * omega.pow(i as u64))
        .collect();
    // Exercise the standalone kernel's zero-denominator path as well
    // as the coset points used by the prover.
    points[2] = F::ONE;
    points[3] = g_last;
    points[4] = F::NEG_ONE;
    let row = |cols: &[Vec<F>], i: usize| {
        cols.iter()
            .map(|v| Ext4::from_base(v[i]))
            .collect::<Vec<_>>()
    };
    for chip in ChipKind::ALL {
        let main = matrix(chip.num_cols(), n + 4);
        let mut aux = matrix(chip.num_aux_cols(), n + 4);
        // Zero isolates the unweighted boundary and its row sum. One
        // gives equal weights to both constraints of every LogUp slot.
        for (stride, lambda) in [
            (n, c.lambda),
            (n + 4, c.lambda),
            (n, Ext4::ZERO),
            (n, Ext4::ONE),
        ] {
            let c = crate::Challenges { lambda, ..c };
            let m: Vec<_> = main.iter().map(|col| &col[..stride]).collect();
            let a: Vec<_> = aux.iter().map(|col| &col[..stride]).collect();
            let values = gpu
                .try_quotient(&AirBatch {
                    lease: None,
                    chip,
                    main: &m,
                    aux: &a,
                    points: &points,
                    domain_size: n / 4,
                    blowup: 4,
                    g_last,
                    challenges: &c,
                })
                .unwrap();
            for i in [0, 1, 2, 3, 4, 17, 127, 512, n - 4, n - 1] {
                let j = (i + 4) % stride;
                let mut f = if (2..=4).contains(&i) {
                    let x = points[i];
                    let inv = |value: F| Ext4::from_base(value.try_inv().unwrap_or(F::ZERO));
                    ConstraintFolder {
                        x: x.into(),
                        g_last: g_last.into(),
                        inv_zh: inv(x.pow((n / 4) as u64) - F::ONE),
                        inv_first: inv(x - F::ONE),
                        inv_last: inv(x - g_last),
                        lambda: c.lambda,
                        lambda_pow: Ext4::ONE,
                        acc: Ext4::ZERO,
                    }
                } else {
                    ConstraintFolder::new(points[i].into(), n / 4, g_last, c.lambda)
                };
                eval_chip_full_air(
                    chip,
                    &row(&main, i),
                    &row(&main, j),
                    &row(&aux, i),
                    &row(&aux, j),
                    c.claimed_sum,
                    c.zeta,
                    c.alpha,
                    c.beta,
                    &mut f,
                );
                assert_eq!(
                    values[i], f.acc,
                    "AIR {chip:?} row {i}, stride {stride}, lambda {lambda:?}"
                );
            }
        }
        let m: Vec<_> = main.iter().map(Vec::as_slice).collect();
        let total = gpu.try_logup(chip, &m, &mut aux, c.alpha, c.beta).unwrap();
        let get = |k: usize, i: usize| Ext4(std::array::from_fn(|j| aux[4 * k + j][i]));
        let mut phi = Ext4::ZERO;
        for i in 0..n + 4 {
            let digs: Vec<_> = (0..chip.num_aux_digests()).map(|k| get(k, i)).collect();
            let slots = eval_chip_logup_slots(chip, &row(&main, i), &digs, c.alpha, c.beta);
            assert_eq!(
                get(digs.len() + slots.len(), i),
                phi,
                "prefix {chip:?} row {i}"
            );
            for (k, s) in slots.iter().enumerate() {
                let q = if s.gate.is_zero() || s.denom.is_zero() {
                    Ext4::ZERO
                } else {
                    s.mult / s.denom
                };
                assert_eq!(get(digs.len() + k, i), q, "slot {chip:?} {k} row {i}");
                phi += q;
            }
        }
        assert_eq!(total, phi);
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn extension_field_kernels_match_cpu() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let z = challenge(1);
    let values: Vec<_> = (0..MIN_ROWS)
        .map(|i| {
            if i % 13 == 0 {
                Ext4::ZERO
            } else {
                challenge(i as u32)
            }
        })
        .collect();
    assert_eq!(
        gpu.batch_inverse_ext4(&values),
        Ext4::batch_inverse(&values)
    );
    assert_eq!(gpu.gpu_stats().batches, 1);
    let plan = NttPlan::new(10);
    let powers: Vec<_> = (0..MIN_ROWS).map(|i| F::new(31).pow(i as u64)).collect();
    let coeffs = gpu.try_interpolate(&values, &plan, &powers).unwrap();
    for (k, col) in coeffs.iter().enumerate() {
        let mut expected: Vec<_> = values.iter().map(|x| x.0[k]).collect();
        plan.inverse(&mut expected);
        for (x, &p) in expected.iter_mut().zip(&powers) {
            *x *= p;
        }
        assert_eq!(col, &expected);
    }
    for n in [256, 1024, 16385] {
        let cols = matrix(5, n);
        let gz = challenge(7);
        let (at_z, at_gz) = gpu.try_evaluate_pair(&cols, [z, gz]).unwrap();
        assert_eq!(at_z, zkhol_field::ntt::evaluate_columns(&cols, z, false));
        assert_eq!(at_gz, zkhol_field::ntt::evaluate_columns(&cols, gz, false));
        assert_eq!(
            gpu.try_evaluate(&cols, z).unwrap(),
            zkhol_field::ntt::evaluate_columns(&cols, z, false)
        );
    }
    // Cross the power table threshold with a partial final group. Zero
    // and one also check the constant coefficient and the sum of a column.
    for groups in [127, 128, 129] {
        let cols = matrix(1, groups * 128 - 17);
        let (constant, sum) = gpu
            .try_evaluate_pair(&cols, [Ext4::ZERO, Ext4::ONE])
            .unwrap();
        assert_eq!(constant, [Ext4::from_base(cols[0][0])]);
        assert_eq!(sum, [Ext4::from_base(cols[0].iter().copied().sum())]);
    }
    let first = F::new(11);
    let step = F::new(31);
    let folded = gpu.try_fold(&values, z, first, step).unwrap();
    for (i, &v) in folded.iter().enumerate() {
        let (a, b) = (values[i], values[i + folded.len()]);
        assert_eq!(
            v,
            (a + b) * F::TWO.inv() + z * (a - b) * (first * step.pow(i as u64))
        );
    }
    let cols: Vec<_> = coeffs.iter().map(Vec::as_slice).collect();
    let weights = [challenge(2), challenge(3), challenge(4), challenge(5)];
    let b = DeepBatch {
        additive: None,
        lease: None,
        columns: &cols,
        common: 3,
        points: &powers,
        weights: &weights,
        z,
        gz: challenge(6),
        z_sum: challenge(7),
        gz_sum: challenge(8),
    };
    let deep = gpu.try_deep(&b).unwrap();
    for (i, &p) in powers.iter().enumerate() {
        let x = Ext4::from_base(p);
        let trace: Ext4 = (0..3).map(|k| weights[k] * cols[k][i]).sum();
        assert_eq!(
            deep[i],
            (trace + weights[3] * cols[3][i] - b.z_sum) / (x - b.z)
                + (trace - b.gz_sum) / (x - b.gz)
        );
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn root_and_streaming_batches_match_resident_encoding() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let inverse = NttPlan::new(8);
    let forward = NttPlan::new(10);
    let powers: Vec<_> = (0..256).map(|i| F::new(GENERATOR).pow(i)).collect();
    let mut cols = matrix(11, 256);
    let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
    let expected = CpuSimdBackend.coset_lde_columns(&input, 4, F::new(GENERATOR));
    let root = gpu.try_root(&input, &inverse, &forward, &powers).unwrap();
    assert_eq!(root, CpuSimdBackend.commit_matrix(&expected)[1]);
    let mut coefficients = cols.clone();
    for col in &mut coefficients {
        inverse.inverse(col);
    }
    for plan in [Some(&inverse), None] {
        for (batch, want) in cols.chunks_mut(4).zip(expected.chunks(4)) {
            assert_eq!(
                gpu.try_extend(batch, plan, &forward, &powers).unwrap(),
                want
            );
        }
        assert_eq!(cols, coefficients);
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn trace_reuse_requires_the_original_columns_and_intact_storage() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let chip = ChipKind::ByteTable;
    let n = MIN_ROWS;
    let main = matrix(chip.num_cols(), n);
    let aux = matrix(chip.num_aux_cols(), n);
    let quotient = matrix(12, n);
    let lease = crate::TraceLease::new(&main, &aux);
    let common = main.len() + aux.len();
    let mut columns: Vec<_> = main
        .iter()
        .chain(&aux)
        .chain(&quotient)
        .map(Vec::as_slice)
        .collect();
    let points: Vec<_> = (0..n).map(|i| F::new(i as u32 + 31)).collect();
    let weights: Vec<_> = (0..columns.len()).map(|k| challenge(k as u32)).collect();
    let air = || {
        gpu.try_quotient(&AirBatch {
            lease: Some(&lease),
            chip,
            main: &main.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            aux: &aux.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            points: &points,
            domain_size: n / 4,
            blowup: 4,
            g_last: F::two_adic_generator(8).inv(),
            challenges: &crate::Challenges {
                claimed_sum: challenge(1),
                zeta: challenge(2),
                alpha: challenge(3),
                beta: challenge(4),
                lambda: challenge(5),
            },
        })
        .unwrap();
    };
    let deep = |columns: &[&[F]], cache: bool| {
        gpu.try_deep(&DeepBatch {
            additive: None,
            lease: cache.then_some(&lease),
            columns,
            common,
            points: &points,
            weights: &weights,
            z: challenge(6),
            gz: challenge(7),
            z_sum: challenge(8),
            gz_sum: challenge(9),
        })
        .unwrap()
    };
    let reference = deep(&columns, false);
    air();
    gpu.try_evaluate_pair(&main, [challenge(1), challenge(2)])
        .unwrap();
    assert_eq!(deep(&columns, true), reference);
    let bytes = (common * n * 4) as u64;
    assert_eq!(gpu.gpu_stats().trace_reused_bytes, bytes);
    // This job overwrites the cached region.
    gpu.commit_matrix(&matrix(40, n));
    assert_eq!(deep(&columns, true), reference);
    assert_eq!(gpu.gpu_stats().trace_reused_bytes, bytes);
    air();
    columns.swap(0, 1);
    let different = deep(&columns, true);
    assert_ne!(different, reference);
    assert_eq!(different, deep(&columns, false));
    assert_eq!(gpu.gpu_stats().trace_reused_bytes, bytes);
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn fri_duplicate_queries_and_busy_retry() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let evals: Vec<_> = (0..8192).map(challenge).collect();
    let mut transcript = Transcript::new(b"fri-retry");
    let mut expected = transcript.clone();
    {
        let _busy = gpu.device.lock().unwrap();
        assert!(
            gpu.try_fri_prefix(
                &evals,
                F::ONE,
                &mut transcript,
                2,
                &mut |_, _, _| unreachable!()
            )
            .is_none()
        );
    }
    assert_eq!(transcript.challenge_ext4(), expected.challenge_ext4());
    let result = gpu
        .try_fri_prefix(&evals, F::ONE, &mut transcript, 2, &mut |_, _, _| {
            vec![8191, 8191]
        })
        .unwrap();
    let (first, second) = result.openings.split_at(result.openings.len() / 2);
    assert_eq!(first, second);
    assert_eq!(first[0][..4], evals[4095].0);
    assert_eq!(first[0][4..], evals[8191].0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_aux_openings_follow_generation_and_query_order() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let chip = ChipKind::SubstTable;
    let n = 4096;
    let rows = 4 * n;
    let aux = matrix(chip.num_aux_cols(), n);
    let inverse = NttPlan::new(12);
    let forward = NttPlan::new(14);
    let shift = F::new(GENERATOR);
    let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
        .take(n)
        .collect();
    let expected = CpuSimdBackend.coset_lde_columns(
        &aux.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        4,
        shift,
    );
    let nodes = CpuSimdBackend.commit_matrix(&expected);
    let first = gpu
        .try_commit_aux(chip, &aux, &inverse, &forward, &powers)
        .unwrap();
    assert_eq!(first.root, nodes[1]);
    let mut coeffs = aux.clone();
    for col in &mut coeffs {
        inverse.inverse(col);
    }
    let points = [challenge(1), challenge(2)];
    let (a, b) = gpu.try_evaluate_aux(&first, points).unwrap();
    assert_eq!(
        a,
        zkhol_field::ntt::evaluate_columns(&coeffs, points[0], false)
    );
    assert_eq!(
        b,
        zkhol_field::ntt::evaluate_columns(&coeffs, points[1], false)
    );
    let indices = [rows - 1, 0, rows / 2 + 1, 0];
    let openings = gpu.try_open_aux(&first, &indices).unwrap();
    assert_eq!(openings.len(), indices.len());
    for ((row, path), i) in openings.into_iter().zip(indices) {
        assert_eq!(row, expected.iter().map(|c| c[i]).collect::<Vec<_>>());
        assert_eq!(path.len(), 14);
        for (level, sibling) in path.iter().enumerate() {
            assert_eq!(*sibling, nodes[((rows + i) >> level) ^ 1]);
        }
    }
    assert!(gpu.try_open_aux(&first, &[rows]).is_none());
    let second = gpu
        .try_commit_aux(chip, &aux, &inverse, &forward, &powers)
        .unwrap();
    assert!(gpu.try_open_aux(&first, &indices).is_none());
    assert!(gpu.try_evaluate_aux(&first, points).is_none());
    assert!(gpu.try_open_aux(&second, &indices).is_some());
    // Overwrite the retained matrix with a different device job.
    gpu.commit_matrix(&matrix(128, rows));
    assert!(gpu.try_open_aux(&second, &indices).is_none());
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn large_job_waits_for_the_stream() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let input = matrix(2, WAIT_ROWS);
    let busy = gpu.device.lock().unwrap();
    assert!(gpu.fits(WAIT_ROWS, 2));
    std::thread::scope(|scope| {
        let job = scope.spawn(|| gpu.commit_matrix(&input));
        drop(busy);
        assert_eq!(job.join().unwrap(), CpuSimdBackend.commit_matrix(&input));
    });
    assert_eq!(gpu.gpu_stats().batches, 1);
}

#[test]
#[ignore = "requires a CUDA device"]
fn fused_logup_and_quotient_match_separate_jobs() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let n = 4096;
    let rows = n * 4;
    let inverse = NttPlan::new(12);
    let forward = NttPlan::new(14);
    let shift = F::new(GENERATOR);
    let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
        .take(n)
        .collect();
    let points: Vec<_> =
        std::iter::successors(Some(shift), |&x| Some(x * F::two_adic_generator(14)))
            .take(rows)
            .collect();
    let chip = ChipKind::SubstTable;
    let main = matrix(chip.num_cols(), n);
    let input: Vec<_> = main.iter().map(Vec::as_slice).collect();
    let main_lde = CpuSimdBackend.coset_lde_columns(&input, 4, shift);
    let main_cols: Vec<_> = main_lde.iter().map(Vec::as_slice).collect();
    let mut aux = matrix(chip.num_aux_cols(), n);
    let (alpha, beta) = (challenge(3), challenge(4));
    let total = gpu.try_logup(chip, &input, &mut aux, alpha, beta).unwrap();
    let expected = gpu
        .try_commit_aux(chip, &aux, &inverse, &forward, &powers)
        .unwrap();
    let batch = LogupBatch {
        chip,
        main: &input,
        digests: &aux[..4 * chip.num_aux_digests()],
        alpha,
        beta,
    };
    let (resident, sum) = gpu
        .try_logup_commit(None, &batch, &inverse, &forward, &powers, None)
        .unwrap();
    assert_eq!(sum, total);
    assert_eq!(resident.root, expected.root);
    let challenges = crate::Challenges {
        claimed_sum: sum,
        zeta: challenge(2),
        alpha,
        beta,
        lambda: challenge(5),
    };
    gpu.try_resident_air(
        &resident,
        &AirBatch {
            lease: None,
            chip,
            main: &main_cols,
            aux: &[],
            points: &points,
            domain_size: n,
            blowup: 4,
            g_last: F::two_adic_generator(12).inv(),
            challenges: &challenges,
        },
    )
    .unwrap();
    let coefficients = matrix(12, n);
    let mut lde = vec![vec![F::ZERO; rows]; 12];
    for (dst, src) in lde.iter_mut().zip(&coefficients) {
        for ((d, a), p) in dst.iter_mut().zip(src).zip(&powers) {
            *d = *a * *p;
        }
        forward.forward(dst);
    }
    let tree = CpuSimdBackend.commit_matrix(&lde);
    let q = gpu
        .try_commit_quotient(&resident, &coefficients, &forward, &powers)
        .unwrap();
    assert_eq!(q.root, tree[1]);
    let common = chip.num_cols() + chip.num_aux_cols();
    let weights: Vec<_> = (0..common + 12).map(|i| challenge(i as u32)).collect();
    let mut deep = DeepBatch {
        additive: None,
        lease: None,
        columns: &[],
        common,
        points: &points,
        weights: &weights,
        z: challenge(6),
        gz: challenge(7),
        z_sum: challenge(8),
        gz_sum: challenge(9),
    };
    let device = gpu.try_device_deep(&resident, &q, &deep).unwrap();
    let mut before = Transcript::new(b"deep-fri");
    let mut after = before.clone();
    let mut tail = Vec::new();
    let expected = gpu
        .try_fri_prefix(&device, shift, &mut before, 3, &mut |small, _, _| {
            tail = small;
            vec![rows - 1, 0, 0]
        })
        .unwrap();
    let actual = gpu
        .try_fri_from(
            FriInput::Resident(&resident, &q, &deep),
            shift,
            &mut after,
            3,
            &mut |small, _, _| {
                assert_eq!(small, tail);
                vec![rows - 1, 0, 0]
            },
        )
        .unwrap();
    assert_eq!(expected.roots, actual.roots);
    assert_eq!(expected.openings, actual.openings);
    assert_eq!(before.challenge_ext4(), after.challenge_ext4());
    assert_eq!(gpu.gpu_stats().resident_deep, 1);
    let host: Vec<_> = lde.iter().map(Vec::as_slice).collect();
    deep.columns = &host;
    assert_eq!(device, gpu.try_resident_deep(&resident, &deep).unwrap());
    let indices = [0, rows - 1, 0, 128];
    let openings = gpu.try_open_quotient(&q, &indices).unwrap();
    for (i, (row, path)) in indices.into_iter().zip(openings) {
        assert_eq!(row, lde.iter().map(|c| c[i]).collect::<Vec<_>>());
        assert_eq!(path.len(), 14);
        for (level, sibling) in path.iter().enumerate() {
            assert_eq!(*sibling, tree[((rows + i) >> level) ^ 1]);
        }
    }
    let newer = gpu
        .try_commit_quotient(&resident, &coefficients, &forward, &powers)
        .unwrap();
    assert!(gpu.try_open_quotient(&q, &indices).is_none());
    // A stale quotient cannot start a new FRI transcript.
    deep.columns = &[];
    assert!(
        gpu.try_fri_from(
            FriInput::Resident(&resident, &q, &deep),
            shift,
            &mut after,
            3,
            &mut |_, _, _| unreachable!(),
        )
        .is_none()
    );
    assert_eq!(before.challenge_ext4(), after.challenge_ext4());
    assert_eq!(gpu.gpu_stats().resident_deep, 1);
    assert!(gpu.try_open_quotient(&newer, &indices).is_some());
    assert!(gpu.try_open_aux(&resident, &indices).is_some());
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn compact_lde_and_radix_tails_match_cpu() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let shift = F::new(GENERATOR);
    for log_n in 10..=16 {
        let n = 1 << log_n;
        let mut cols = matrix(3, n);
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        let expected = CpuSimdBackend.coset_lde_columns(&input, 4, shift);
        let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
            .take(n)
            .collect();
        let got = gpu
            .try_encode(
                &mut cols,
                Some(&NttPlan::new(log_n)),
                &NttPlan::new(log_n + 2),
                &powers,
            )
            .unwrap();
        assert_eq!(got.columns, expected, "log_n = {log_n}");
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn masked_main_commitment_and_openings_match_cpu() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let chip = ChipKind::EqTable;
    let shift = F::new(GENERATOR);
    // Cover the padded path, a single mask tile and multiple mask tiles.
    for log_n in [11, 12, 13] {
        let n = 1 << log_n;
        let inverse = NttPlan::new(log_n);
        let forward = NttPlan::new(log_n + 2);
        let cols = matrix(chip.num_cols(), n);
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        let mask = matrix(chip.num_cols(), n / 4).concat();
        let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
            .take(n + n / 4)
            .collect();
        let slot = gpu.plan_main(&[(chip, n)], true).pop().unwrap().unwrap();
        let main = gpu
            .try_commit_main(slot, &input, &inverse, &forward, &powers, Some(&mask))
            .unwrap();
        let mut coeffs = cols;
        for (col, tail) in coeffs.iter_mut().zip(mask.chunks_exact(n / 4)) {
            inverse.inverse(col);
            for (c, &r) in col.iter_mut().zip(tail) {
                *c -= r;
            }
            col.extend_from_slice(tail);
        }
        let points = [challenge(4), challenge(5)];
        let (a, b) = gpu.try_evaluate_main(&main, points).unwrap();
        for (point, values) in points.into_iter().zip([a, b]) {
            assert_eq!(
                values,
                zkhol_field::ntt::evaluate_columns(&coeffs, point, false)
            );
        }
        for col in &mut coeffs {
            for (c, &p) in col.iter_mut().zip(&powers) {
                *c *= p;
            }
            col.resize(4 * n, F::ZERO);
            forward.forward(col);
        }
        assert_eq!(main.root, CpuSimdBackend.commit_matrix(&coeffs)[1]);
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn main_slots_survive_the_barrier_and_reject_stale_generations() {
    let mut gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let chip = ChipKind::EqTable;
    let n = 4096;
    let rows = n * 4;
    let inverse = NttPlan::new(12);
    let forward = NttPlan::new(14);
    let shift = F::new(GENERATOR);
    let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
        .take(n)
        .collect();
    let cols = matrix(chip.num_cols(), n);
    let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
    let expected = CpuSimdBackend.coset_lde_columns(&input, 4, shift);
    let nodes = CpuSimdBackend.commit_matrix(&expected);
    let tables = [(chip, n), (chip, n)];
    let mut slots = gpu.plan_main(&tables, false).into_iter().flatten();
    let first_slot = slots.next().unwrap();
    let second_slot = slots.next().unwrap();
    let required = second_slot.pool_words;
    assert!(first_slot.offset < second_slot.offset);
    let commit = |slot| {
        gpu.try_commit_main(slot, &input, &inverse, &forward, &powers, None)
            .unwrap()
    };
    let first = commit(first_slot);
    let second = commit(second_slot);
    assert_eq!(first.root, nodes[1]);
    let points = [challenge(5), challenge(6)];
    let mut coeffs = cols.clone();
    for col in &mut coeffs {
        inverse.inverse(col);
    }
    let (a, b) = gpu.try_evaluate_main(&first, points).unwrap();
    assert_eq!(
        a,
        zkhol_field::ntt::evaluate_columns(&coeffs, points[0], false)
    );
    assert_eq!(
        b,
        zkhol_field::ntt::evaluate_columns(&coeffs, points[1], false)
    );
    let indices = [rows - 1, 0, rows / 2 + 1, 0];
    let openings = gpu.try_open_main(&first, &indices).unwrap();
    assert_eq!(openings.len(), indices.len());
    for ((row, path), i) in openings.into_iter().zip(indices) {
        assert_eq!(row, expected.iter().map(|c| c[i]).collect::<Vec<_>>());
        assert_eq!(path.len(), 14);
        for (level, sibling) in path.iter().enumerate() {
            assert_eq!(*sibling, nodes[((rows + i) >> level) ^ 1]);
        }
    }
    assert!(gpu.try_open_main(&first, &[rows]).is_none());

    // Replace just the first slot, preserving the second generation.
    let replacement = commit(gpu.plan_main(&tables, false).remove(0).unwrap());
    assert!(gpu.try_open_main(&first, &indices).is_none());
    assert!(gpu.try_evaluate_main(&first, points).is_none());
    assert!(gpu.try_open_main(&second, &indices).is_some());
    assert!(gpu.try_open_main(&replacement, &indices).is_some());
    gpu.commit_matrix(&matrix(required.div_ceil(rows), rows));
    assert!(gpu.try_open_main(&replacement, &indices).is_none());
    assert!(gpu.try_open_main(&second, &indices).is_none());
    assert_eq!(gpu.gpu_stats().failures, 0);

    // The plan must fall back per table when the last slot does not fit.
    gpu.budget = MemoryBudget::new(1 << 30, (required * 4 - 4) as u64);
    let plan = gpu.plan_main(&tables, false);
    assert!(plan[0].is_some() && plan[1].is_none());
    assert!(plan[0].as_ref().unwrap().pool_words < required);
}

#[test]
#[ignore = "requires a CUDA device"]
fn signed_sbox_and_wide_products_match_cpu_at_boundaries() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let values = [0, 1, 1 << 27, 1 << 30, P - 2, P - 1].map(F::new);
    for width in [7, 8, 9, 38, 59, 128] {
        let cols: Vec<Vec<F>> = (0..width)
            .map(|j| {
                (0..MIN_ROWS)
                    .map(|i| values[(i + i / values.len() * j) % values.len()])
                    .collect()
            })
            .collect();
        assert_eq!(
            gpu.commit_matrix(&cols),
            CpuSimdBackend.commit_matrix(&cols)
        );
    }
    // The fourth coordinate of the first product sums four (P-1)^2
    // terms. Its unreduced quotient exceeds a 32-bit word.
    let gamma = Ext4([F::NEG_ONE; 4]);
    let mut input = vec![Ext4::ZERO; MIN_ROWS];
    input[0] = gamma;
    for (i, slot) in input.iter_mut().enumerate().take(MIN_ROWS / 2).skip(1) {
        *slot = Ext4(std::array::from_fn(|j| values[(i + j) % values.len()]));
    }
    let got = gpu.try_fold(&input, gamma, F::ONE, F::ONE).unwrap();
    for (i, &v) in got.iter().enumerate() {
        assert_eq!(v, input[i] * F::TWO.inv() + gamma * input[i]);
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn ntt_bands_cover_all_columns_and_tail_lengths() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    for log_n in 17..=19 {
        let n = 1 << log_n;
        let mut cols = matrix(3, n);
        let inverse = NttPlan::new(log_n);
        let forward = NttPlan::new(log_n + 2);
        let shift = F::new(GENERATOR);
        let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
            .take(n)
            .collect();
        let expected = CpuSimdBackend.coset_lde_columns(
            &cols.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            4,
            shift,
        );
        let got = gpu
            .try_extend(&mut cols, Some(&inverse), &forward, &powers)
            .unwrap();
        assert_eq!(got, expected, "log_n = {log_n}");
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}

#[test]
#[ignore = "requires a CUDA device"]
fn resident_quotient_checks_the_degree_and_expires_before_openings() {
    let gpu = CudaBackend::open(0, 1 << 30).unwrap();
    let n = 4096;
    let rows = 4 * n;
    let chip = ChipKind::EqTable;
    let inverse = NttPlan::new(12);
    let forward = NttPlan::new(14);
    let shift = F::new(GENERATOR);
    let inv = shift.inv();
    let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
        .take(n)
        .collect();
    let inv_powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * inv))
        .take(rows)
        .collect();
    let omega = F::two_adic_generator(14);
    let points: Vec<_> = std::iter::successors(Some(shift), |&x| Some(x * omega))
        .take(rows)
        .collect();
    let mut main = vec![vec![F::ONE; n]; chip.num_cols()];
    main[zkhol_ir::eq_cols::LHS_ID] = (0..n as u32).map(F::new).collect();
    for invalid in [false, true] {
        if invalid {
            main[zkhol_ir::eq_cols::ACTIVE][n - 1] = F::TWO;
        }
        let input: Vec<_> = main.iter().map(Vec::as_slice).collect();
        let lde = CpuSimdBackend.coset_lde_columns(&input, 4, shift);
        let columns: Vec<_> = lde.iter().map(Vec::as_slice).collect();
        let logup = LogupBatch {
            chip,
            main: &input,
            digests: &[],
            alpha: challenge(2),
            beta: challenge(3),
        };
        let (aux, sum) = gpu
            .try_logup_commit(None, &logup, &inverse, &forward, &powers, None)
            .unwrap();
        let challenges = crate::Challenges {
            claimed_sum: sum,
            zeta: challenge(1),
            alpha: logup.alpha,
            beta: logup.beta,
            lambda: challenge(4),
        };
        let batch = AirBatch {
            lease: None,
            chip,
            main: &columns,
            aux: &[],
            points: &points,
            domain_size: n,
            blowup: 4,
            g_last: F::two_adic_generator(12).inv(),
            challenges: &challenges,
        };
        let coords = gpu
            .try_air_coefficients(&aux, &batch, &forward, &inv_powers)
            .unwrap();
        let found = coords
            .iter()
            .find_map(|col| (3 * n..rows).find(|&i| col[i] != F::ZERO));
        assert_eq!(found.is_some(), invalid);
        let result = gpu
            .try_air_commit(&aux, &batch, &forward, &inv_powers, &powers)
            .unwrap();
        if invalid {
            assert_eq!(result.err(), found);
            continue;
        }
        // Reserve only enough space for the auxiliary commitment and FRI.
        // A failed request must leave the AIR and interpolation path usable.
        let mut tight = CudaBackend::open(0, 1 << 30).unwrap();
        let tail = chip.num_aux_cols() * n + (chip.num_aux_cols() + 16) * rows;
        let capacity = (CudaBackend::fri_words(rows) + tail).div_ceil(rows) * rows;
        tight.budget = MemoryBudget::new(1 << 30, (capacity * 4) as u64);
        let (small, _) = tight
            .try_logup_commit(None, &logup, &inverse, &forward, &powers, None)
            .unwrap();
        assert!(
            tight
                .try_air_commit(&small, &batch, &forward, &inv_powers, &powers)
                .is_none()
        );
        assert_eq!(
            tight
                .try_air_coefficients(&small, &batch, &forward, &inv_powers)
                .unwrap(),
            coords
        );
        assert_eq!(tight.gpu_stats().failures, 0);

        let q = result.unwrap();
        let chunks: Vec<_> = (0..12)
            .map(|j| {
                let start = (j / 4) * n;
                coords[j % 4][start..start + n].to_vec()
            })
            .collect();
        let point = challenge(7);
        assert_eq!(
            gpu.try_evaluate_quotient(&q, point).unwrap(),
            zkhol_field::ntt::evaluate_columns(&chunks, point, false)
        );
        // Overwrite exactly the low scratch up to the tree allocation.
        // The coefficient lease expires. Openings still use the live LDE.
        let words = CudaBackend::fri_words(rows);
        let a = vec![F::ONE; words / 2];
        let mut out = vec![F::ZERO; words / 2];
        assert!(gpu.vector(&mut out, &a, &a, 0));
        assert!(gpu.try_evaluate_quotient(&q, point).is_none());
        assert!(gpu.try_open_quotient(&q, &[0, rows - 1]).is_some());
        let separate = gpu
            .try_commit_quotient(&aux, &chunks, &forward, &powers)
            .unwrap();
        assert_eq!(q.root, separate.root);
        assert!(gpu.try_evaluate_quotient(&separate, point).is_none());
    }
    assert_eq!(gpu.gpu_stats().failures, 0);
}
