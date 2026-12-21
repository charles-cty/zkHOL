use crate::probe::{ComputeTier, GpuEligibilityPolicy, HardwarePlan};
use rayon::prelude::*;
use std::sync::Arc;
use zkhol_field::{
    BabyBear, Digest, Ext4, NttPlan, coset_lde_fast, poseidon2_compress, poseidon2_hash, simd,
};
use zkhol_store::{MemoryBudget, SsdError, SsdStreamStore};

/// Unified compute backend interface supporting Tier-0 (CUDA GPU) and Tier-1 (CPU + AVX2 SIMD).
pub trait ComputeBackend: Send + Sync {
    fn tier(&self) -> ComputeTier;
    fn name(&self) -> &'static str;

    fn vec_add(&self, dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]);
    fn vec_sub(&self, dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]);
    fn vec_mul(&self, dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]);

    /// Parallel batch Coset LDE across multiple SoA columns.
    fn coset_lde_columns(
        &self,
        cols: &[&[BabyBear]],
        blowup: usize,
        shift: BabyBear,
    ) -> Vec<Vec<BabyBear>>;

    /// Hash each row of an LDE matrix (transposed row-wise across `lde_cols`) into leaf Digests.
    fn hash_matrix_rows(&self, lde_cols: &[Vec<BabyBear>]) -> Vec<Digest>;

    /// Build a complete binary Poseidon2 Merkle tree from leaf digests.
    /// Returns flat array of length `2 * num_leaves` where index 1 is the root.
    fn build_merkle_tree(&self, leaves: &[Digest]) -> Vec<Digest>;

    /// Batch inverse over F_{p^4} (parallelized across chunks using Montgomery's trick).
    fn batch_inverse_ext4(&self, vals: &[Ext4]) -> Vec<Ext4>;
}

/// Tier-1 CPU + RAM Backend powered by AVX2 8-wide BabyBear SIMD and Rayon parallelism.
#[derive(Clone, Debug, Default)]
pub struct CpuSimdBackend;

impl CpuSimdBackend {
    pub fn new() -> Self {
        Self
    }
}

impl ComputeBackend for CpuSimdBackend {
    fn tier(&self) -> ComputeTier {
        ComputeTier::Tier1CpuSimd
    }

    fn name(&self) -> &'static str {
        if simd::has_avx2() {
            "CPU+AVX2-SIMD+Rayon"
        } else {
            "CPU+Scalar+Rayon"
        }
    }

    fn vec_add(&self, dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
        simd::add_slice(dst, a, b);
    }

    fn vec_sub(&self, dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
        simd::sub_slice(dst, a, b);
    }

    fn vec_mul(&self, dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
        simd::mul_slice(dst, a, b);
    }

    fn coset_lde_columns(
        &self,
        cols: &[&[BabyBear]],
        blowup: usize,
        shift: BabyBear,
    ) -> Vec<Vec<BabyBear>> {
        if cols.is_empty() {
            return Vec::new();
        }
        let n = cols[0].len();
        assert!(n.is_power_of_two());
        let log_n = n.trailing_zeros() as usize;
        let log_lde = (n * blowup).trailing_zeros() as usize;

        let plan_n = NttPlan::new(log_n);
        let plan_lde = NttPlan::new(log_lde);
        let mut shift_powers = Vec::with_capacity(n);
        let mut p = BabyBear::ONE;
        for _ in 0..n {
            shift_powers.push(p);
            p *= shift;
        }

        cols.par_iter()
            .map(|col| coset_lde_fast(col, &plan_n, &plan_lde, &shift_powers))
            .collect()
    }

    fn hash_matrix_rows(&self, lde_cols: &[Vec<BabyBear>]) -> Vec<Digest> {
        if lde_cols.is_empty() {
            return Vec::new();
        }
        let n_rows = lde_cols[0].len();
        let n_cols = lde_cols.len();
        (0..n_rows)
            .into_par_iter()
            .map(|r| {
                let mut row = Vec::with_capacity(n_cols);
                for col in lde_cols {
                    row.push(col[r]);
                }
                poseidon2_hash(&row)
            })
            .collect()
    }

    fn build_merkle_tree(&self, leaves: &[Digest]) -> Vec<Digest> {
        let n = leaves.len();
        assert!(n.is_power_of_two() && n >= 1);
        let mut nodes = vec![zkhol_field::ZERO_DIGEST; 2 * n];
        nodes[n..2 * n].copy_from_slice(leaves);

        let mut layer_size = n >> 1;
        while layer_size > 0 {
            let child_start = layer_size << 1;
            let parent_start = layer_size;
            let parents: Vec<Digest> = (0..layer_size)
                .into_par_iter()
                .map(|i| {
                    let l = &nodes[child_start + 2 * i];
                    let r = &nodes[child_start + 2 * i + 1];
                    poseidon2_compress(l, r)
                })
                .collect();
            nodes[parent_start..parent_start + layer_size].copy_from_slice(&parents);
            layer_size >>= 1;
        }
        nodes
    }

    fn batch_inverse_ext4(&self, vals: &[Ext4]) -> Vec<Ext4> {
        if vals.len() < 1024 {
            return Ext4::batch_inverse(vals);
        }
        let chunk_size = 512;
        vals.par_chunks(chunk_size)
            .flat_map(Ext4::batch_inverse)
            .collect()
    }
}

/// Integrated 3-tier runtime combining hardware policy, CPU SIMD compute, adaptive RAM budget,
/// and Tier-2 SSD Streaming store.
pub struct HeterogeneousRuntime {
    pub plan: HardwarePlan,
    pub backend: Arc<dyn ComputeBackend>,
    pub budget: Arc<MemoryBudget>,
    pub ssd: Arc<SsdStreamStore>,
}

impl HeterogeneousRuntime {
    /// Auto-detect hardware and initialize the optimal 3-tier runtime.
    pub fn auto(ram_budget_mib: Option<u64>) -> Result<Self, SsdError> {
        let policy = GpuEligibilityPolicy::default();
        let plan = HardwarePlan::detect(&policy);
        let budget_mib = ram_budget_mib.unwrap_or(plan.recommended_ram_budget_mib);
        let budget = MemoryBudget::new(budget_mib * 1024 * 1024, 0);
        let ssd = Arc::new(SsdStreamStore::new_temp(budget.clone())?);
        let backend: Arc<dyn ComputeBackend> = Arc::new(CpuSimdBackend::new());
        Ok(Self {
            plan,
            backend,
            budget,
            ssd,
        })
    }

    /// Force CPU-only backend with explicit RAM budget (used for deterministic tests/benchmarks).
    pub fn cpu_with_budget(ram_budget_bytes: u64) -> Result<Self, SsdError> {
        let policy = GpuEligibilityPolicy {
            allow_gpu: false,
            ..Default::default()
        };
        let plan = HardwarePlan::detect(&policy);
        let budget = MemoryBudget::new(ram_budget_bytes, 0);
        let ssd = Arc::new(SsdStreamStore::new_temp(budget.clone())?);
        let backend: Arc<dyn ComputeBackend> = Arc::new(CpuSimdBackend::new());
        Ok(Self {
            plan,
            backend,
            budget,
            ssd,
        })
    }
}
