#[cfg(feature = "cuda")]
mod cuda;
pub mod engine;
pub mod probe;

pub use engine::{
    AirBatch, Challenges, ComputeBackend, CpuSimdBackend, DeepBatch, EncodedMatrix, FriPrefix,
    FriTail, GpuStats, HeterogeneousRuntime, TraceLease,
};
pub use probe::{
    ComputeTier, GpuDeviceInfo, GpuEligibilityPolicy, HardwarePlan, evaluate_gpu_eligibility,
};

#[cfg(test)]
mod tests {
    use super::*;
    use zkhol_field::{BabyBear, GENERATOR};

    #[test]
    fn test_gt1030_rejected_and_high_end_gpu_eligible() {
        let policy = GpuEligibilityPolicy::default();

        // GT 1030 (Pascal sm_61, 2 GiB VRAM) MUST be rejected!
        let gt1030 = evaluate_gpu_eligibility("NVIDIA GeForce GT 1030", 6, 1, 2048, &policy);
        assert!(!gt1030.eligible);
        assert!(gt1030.rejection_reason.is_some());

        // RTX 4090 (Ada sm_89, 24 GiB VRAM) should be eligible!
        let rtx4090 = evaluate_gpu_eligibility("NVIDIA GeForce RTX 4090", 8, 9, 24576, &policy);
        assert!(rtx4090.eligible);
        assert!(rtx4090.rejection_reason.is_none());
    }

    #[test]
    fn input_admission_precedes_the_loader_and_releases_its_permit() {
        let mut calls = 0;
        let denied = HeterogeneousRuntime::with_input(Some(64), 65 << 20, || calls += 1);
        assert!(denied.is_err());
        assert_eq!(calls, 0);
        // A previous test may have initialized CUDA in this process.
        // The runtime can retain its staging buffer after loading.
        let input_bytes = 8 << 20;
        let (rt, ()) =
            HeterogeneousRuntime::with_input(Some(1024), input_bytes, || calls += 1).unwrap();
        assert_eq!(calls, 1);
        assert!(rt.budget.stats().reserved_bytes < input_bytes);
    }

    #[test]
    fn runtime_reports_the_active_backend() {
        let rt = HeterogeneousRuntime::auto(None).unwrap();
        assert_eq!(rt.plan.selected_compute_tier, rt.backend.tier());
        #[cfg(not(feature = "cuda"))]
        assert_eq!(rt.backend.tier(), ComputeTier::Tier1CpuSimd);
        if rt.backend.tier() == ComputeTier::Tier0GpuCuda {
            assert!(rt.plan.active_cuda_device.is_some());
            if std::env::var_os("ZKHOL_CUDA_DEVICE").is_none() {
                assert!(rt.plan.detected_gpus.iter().any(|device| device.eligible));
            }
            assert!(rt.budget.max_vram_bytes() > 0);
        } else {
            assert!(rt.plan.active_cuda_device.is_none());
            assert_eq!(rt.budget.max_vram_bytes(), 0);
        }
        let small = HeterogeneousRuntime::auto(Some(64)).unwrap();
        assert_eq!(small.backend.tier(), ComputeTier::Tier1CpuSimd);
    }

    #[test]
    fn test_cpu_simd_backend_lde_and_merkle() {
        let rt = HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
        assert_eq!(rt.plan.selected_compute_tier, ComputeTier::Tier1CpuSimd);

        let col: Vec<BabyBear> = (0..64u32).map(BabyBear::new).collect();
        let lde = rt
            .backend
            .coset_lde_columns(&[&col], 4, BabyBear::new(GENERATOR));
        assert_eq!(lde.len(), 1);
        assert_eq!(lde[0].len(), 256);

        let leaves = rt.backend.hash_matrix_rows(&lde);
        let tree = rt.backend.build_merkle_tree(&leaves);
        assert_eq!(tree.len(), 512);
        assert_ne!(tree[1], zkhol_field::ZERO_DIGEST);
    }
}
