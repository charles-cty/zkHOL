use crate::probe::{ComputeTier, GpuEligibilityPolicy, HardwarePlan};
use rayon::prelude::*;
use std::sync::Arc;
use zkhol_field::{BabyBear, Digest, Ext4, NttPlan, coset_lde_fast, poseidon2, simd};
use zkhol_store::{MemoryBudget, SsdError, SsdStreamStore};

pub struct EncodedMatrix {
    pub columns: Vec<Vec<BabyBear>>,
    pub nodes: Vec<Digest>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct GpuStats {
    pub batches: u64,
    pub encodings: u64,
    pub failures: u64,
}

/// Unified compute backend interface supporting Tier-0 (CUDA GPU) and Tier-1 (CPU + AVX2 SIMD).
pub trait ComputeBackend: Send + Sync {
    fn tier(&self) -> ComputeTier;
    fn name(&self) -> &'static str;

    fn gpu_stats(&self) -> GpuStats {
        GpuStats::default()
    }

    /// Try to fuse interpolation, coset extension and commitment. On success
    /// columns contain coefficients. On fallback the input stays unchanged.
    fn try_encode(
        &self,
        _columns: &mut [Vec<BabyBear>],
        _inverse: Option<&NttPlan>,
        _forward: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<EncodedMatrix> {
        None
    }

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

    fn commit_matrix(&self, cols: &[Vec<BabyBear>]) -> Vec<Digest> {
        self.build_merkle_tree(&self.hash_matrix_rows(cols))
    }

    fn commit_ext4(&self, rows: &[Ext4]) -> Vec<Digest> {
        self.build_merkle_tree(&poseidon2::hash_ext4_rows(rows))
    }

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
        if simd::has_avx512() {
            "CPU+AVX512F-SIMD+Rayon"
        } else if simd::has_avx2() {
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
        poseidon2::hash_matrix_rows(lde_cols)
    }

    fn build_merkle_tree(&self, leaves: &[Digest]) -> Vec<Digest> {
        let n = leaves.len();
        assert!(n.is_power_of_two() && n >= 1);
        build_tree(n, |dst| dst.copy_from_slice(leaves))
    }

    fn commit_matrix(&self, cols: &[Vec<BabyBear>]) -> Vec<Digest> {
        build_tree(cols[0].len(), |dst| poseidon2::hash_matrix_into(cols, dst))
    }

    fn commit_ext4(&self, rows: &[Ext4]) -> Vec<Digest> {
        build_tree(rows.len(), |dst| poseidon2::hash_ext4_into(rows, dst))
    }

    fn batch_inverse_ext4(&self, vals: &[Ext4]) -> Vec<Ext4> {
        if vals.len() < 1024 {
            return Ext4::batch_inverse(vals);
        }
        let chunk_size = 512;
        vals.par_chunks(chunk_size)
            .flat_map_iter(Ext4::batch_inverse)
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
        let policy = GpuEligibilityPolicy {
            allow_gpu: cfg!(feature = "cuda") && std::env::var_os("ZKHOL_CPU_ONLY").is_none(),
            ..Default::default()
        };
        let plan = HardwarePlan::detect(&policy);
        let requested = ram_budget_mib.unwrap_or(plan.recommended_ram_budget_mib);
        let bytes = requested.checked_mul(1 << 20).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "RAM budget overflows byte count",
            )
        })?;
        let bytes = bytes.min(plan.recommended_ram_budget_mib << 20);
        let cpu = || -> (Arc<dyn ComputeBackend>, Arc<MemoryBudget>) {
            (
                Arc::new(CpuSimdBackend::new()),
                MemoryBudget::process_target(bytes),
            )
        };
        #[cfg(feature = "cuda")]
        let (backend, budget) = crate::cuda::select(&plan, &policy, bytes).unwrap_or_else(cpu);
        #[cfg(not(feature = "cuda"))]
        let (backend, budget) = cpu();
        let plan = HardwarePlan {
            selected_compute_tier: backend.tier(),
            ..plan
        };
        let ssd = Arc::new(SsdStreamStore::new_temp(budget.clone())?);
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

fn build_tree(n: usize, fill: impl FnOnce(&mut [Digest])) -> Vec<Digest> {
    assert!(n.is_power_of_two());
    let mut nodes = vec![zkhol_field::ZERO_DIGEST; 2 * n];
    fill(&mut nodes[n..]);

    let mut layer_size = n >> 1;
    // Subtree-first reduction keeps 128-leaf subtrees hot in L1d cache and
    // fuses 7 tree levels into a single Rayon parallel pass.
    if n >= 1024 {
        let (top, l0) = nodes.split_at_mut(n);
        let (top, l1) = top.split_at_mut(n >> 1);
        let (top, l2) = top.split_at_mut(n >> 2);
        let (top, l3) = top.split_at_mut(n >> 3);
        let (top, l4) = top.split_at_mut(n >> 4);
        let (top, l5) = top.split_at_mut(n >> 5);
        let (top, l6) = top.split_at_mut(n >> 6);
        let (_, l7) = top.split_at_mut(n >> 7);
        l0.par_chunks_exact(128)
            .zip(l1.par_chunks_exact_mut(64))
            .zip(l2.par_chunks_exact_mut(32))
            .zip(l3.par_chunks_exact_mut(16))
            .zip(l4.par_chunks_exact_mut(8))
            .zip(l5.par_chunks_exact_mut(4))
            .zip(l6.par_chunks_exact_mut(2))
            .zip(l7.par_chunks_exact_mut(1))
            .for_each(|(((((((c0, c1), c2), c3), c4), c5), c6), c7)| {
                poseidon2::compress_pairs(c0, c1);
                poseidon2::compress_pairs(c1, c2);
                poseidon2::compress_pairs(c2, c3);
                poseidon2::compress_pairs(c3, c4);
                poseidon2::compress_pairs(c4, c5);
                poseidon2::compress_pairs(c5, c6);
                poseidon2::compress_pairs(c6, c7);
            });
        layer_size = n >> 8;
    }

    while layer_size > 0 {
        let child_start = layer_size << 1;
        let (prefix, children) = nodes.split_at_mut(child_start);
        poseidon2::compress_pairs(&children[..child_start], &mut prefix[layer_size..]);
        layer_size >>= 1;
    }
    nodes
}
