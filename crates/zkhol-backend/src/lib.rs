pub mod engine;
pub mod probe;

pub use engine::{ComputeBackend, CpuSimdBackend, HeterogeneousRuntime};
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
    fn test_cpu_simd_backend_lde_and_merkle() {
        let rt = HeterogeneousRuntime::auto(Some(64)).unwrap();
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
