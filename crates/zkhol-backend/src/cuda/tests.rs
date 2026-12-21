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
    assert_eq!(gpu.gpu_stats().batches, 22);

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
    assert_eq!(gpu.gpu_stats().batches, 34);
    assert_eq!(gpu.gpu_stats().encodings, 8);
    assert_eq!(gpu.gpu_stats().failures, 0);
    assert_eq!(budget.stats().reserved_bytes, 0);
    assert!(budget.stats().live_vram_bytes > 0);
    drop(gpu);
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
