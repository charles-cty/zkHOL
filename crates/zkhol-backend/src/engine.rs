use crate::probe::{ComputeTier, GpuEligibilityPolicy, HardwarePlan};
use rayon::prelude::*;
use std::sync::Arc;
use zkhol_field::{BabyBear, Digest, Ext4, NttPlan, Transcript, coset_lde_fast, poseidon2, simd};
use zkhol_ir::ChipKind;
use zkhol_store::{MemoryBudget, SsdError, SsdStreamStore};

pub struct EncodedMatrix {
    pub columns: Vec<Vec<BabyBear>>,
    pub nodes: Vec<Digest>,
}

/// One packed pair of Ext4 values followed by both paths, in query-major,
/// then round-major order. Each path starts at the leaf level.
pub struct FriPrefix {
    pub roots: Vec<Digest>,
    pub openings: Vec<Digest>,
}

/// Finish the small layers on the CPU and sample indices in the original domain.
/// This runs with the device reserved. Use the CPU backend inside the callback.
pub type FriTail<'a> = dyn FnMut(Vec<Ext4>, BabyBear, &mut Transcript) -> Vec<usize> + 'a;

#[derive(Debug, Default, Clone, Copy)]
pub struct GpuStats {
    pub batches: u64,
    pub encodings: u64,
    pub failures: u64,
    pub logup: u64,
    pub air: u64,
    pub interpolations: u64,
    pub resident_quotients: u64,
    pub evaluations: u64,
    pub deep: u64,
    pub resident_deep: u64,
    pub folds: u64,
    pub resident_folds: u64,
    pub trace_reused_bytes: u64,
}

/// A proposed position in the shared allocation. This grants no read access.
pub struct MainSlot {
    #[cfg(feature = "cuda")]
    pub(crate) chip: ChipKind,
    #[cfg(feature = "cuda")]
    pub(crate) rows: usize,
    #[cfg(feature = "cuda")]
    pub(crate) offset: usize,
    #[cfg(feature = "cuda")]
    pub(crate) pool_words: usize,
}

/// Immutable main trace, LDE, Merkle tree and coefficients across the transcript barrier.
pub struct ResidentMain {
    pub root: Digest,
    #[cfg(feature = "cuda")]
    pub(crate) id: u64,
    #[cfg(feature = "cuda")]
    pub(crate) chip: ChipKind,
    #[cfg(feature = "cuda")]
    pub(crate) rows: usize,
}

/// A generation, never a device pointer. Only the original backend can
/// serve this commitment, and only until its storage is reused.
pub struct ResidentAux {
    #[cfg(feature = "cuda")]
    pub(crate) main_id: u64,
    pub root: Digest,
    #[cfg(feature = "cuda")]
    pub(crate) id: u64,
    #[cfg(feature = "cuda")]
    pub(crate) chip: ChipKind,
    #[cfg(feature = "cuda")]
    pub(crate) rows: usize,
}

/// The quotient belongs to one AIR trace and one generation of its own.
pub struct ResidentQuotient {
    pub root: Digest,
    #[cfg(feature = "cuda")]
    pub(crate) id: u64,
    #[cfg(feature = "cuda")]
    pub(crate) aux_id: u64,
    #[cfg(feature = "cuda")]
    pub(crate) rows: usize,
}

pub type AuxOpening = (Vec<BabyBear>, Vec<Digest>);

#[cfg(feature = "cuda")]
pub(crate) fn generation() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |i| i.checked_add(1))
        .expect("trace identifier exhausted")
}

/// Identifies a single immutable pair of complete LDE matrices. Holding
/// these borrows prevents mutation or address reuse between AIR and DEEP.
pub struct TraceLease<'a> {
    #[cfg(feature = "cuda")]
    id: u64,
    columns: [&'a [Vec<BabyBear>]; 2],
}

impl<'a> TraceLease<'a> {
    pub fn new(main: &'a [Vec<BabyBear>], aux: &'a [Vec<BabyBear>]) -> Self {
        #[cfg(feature = "cuda")]
        let id = generation();
        Self {
            #[cfg(feature = "cuda")]
            id,
            columns: [main, aux],
        }
    }

    pub fn matches(&self, input: &[&[BabyBear]]) -> bool {
        input.len() == self.columns[0].len() + self.columns[1].len()
            && self
                .columns
                .into_iter()
                .flatten()
                .zip(input)
                .all(|(expected, &actual)| std::ptr::eq(expected.as_slice(), actual))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn key(&self, columns: &[&[BabyBear]]) -> u64 {
        if self.matches(columns) { self.id } else { 0 }
    }
}

/// Immutable trace and AST columns for the fused auxiliary commitment.
pub struct LogupBatch<'a> {
    pub chip: ChipKind,
    pub main: &'a [&'a [BabyBear]],
    pub digests: &'a [Vec<BabyBear>],
    pub alpha: Ext4,
    pub beta: Ext4,
}

/// One coset window. A tiled matrix includes the next blowup rows as a halo.
pub struct AirBatch<'a> {
    pub lease: Option<&'a TraceLease<'a>>,
    pub chip: ChipKind,
    pub main: &'a [&'a [BabyBear]],
    pub aux: &'a [&'a [BabyBear]],
    pub points: &'a [BabyBear],
    pub domain_size: usize,
    pub blowup: usize,
    pub g_last: BabyBear,
    pub challenges: &'a Challenges,
}

pub struct Challenges {
    pub claimed_sum: Ext4,
    pub zeta: Ext4,
    pub alpha: Ext4,
    pub beta: Ext4,
    pub lambda: Ext4,
}

/// Columns before common occur in both DEEP numerators.
pub struct DeepBatch<'a> {
    /// Optional additive polynomial on the same domain as the DEEP values.
    pub additive: Option<&'a [Ext4]>,
    pub lease: Option<&'a TraceLease<'a>>,
    pub columns: &'a [&'a [BabyBear]],
    pub common: usize,
    pub points: &'a [BabyBear],
    pub weights: &'a [Ext4],
    pub z: Ext4,
    pub gz: Ext4,
    pub z_sum: Ext4,
    pub gz_sum: Ext4,
}

/// Input to the first FRI commitment. A resident job evaluates DEEP under
/// the same device lock as the folds and the opening gather.
#[derive(Clone, Copy)]
pub enum FriInput<'a> {
    Host(&'a [Ext4]),
    Resident(&'a ResidentAux, &'a ResidentQuotient, &'a DeepBatch<'a>),
}

/// Unified compute backend interface supporting Tier-0 (CUDA GPU) and Tier-1 (CPU + AVX2 SIMD).
pub trait ComputeBackend: Send + Sync {
    fn tier(&self) -> ComputeTier;
    fn name(&self) -> &'static str;

    /// Nonblocking hint before preparing device-specific input buffers.
    fn gpu_available(&self, _rows: usize) -> bool {
        false
    }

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

    /// Compute a commitment with only the root transferred back to the host.
    fn try_root(
        &self,
        _cols: &[&[BabyBear]],
        _inverse: &NttPlan,
        _forward: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<Digest> {
        None
    }

    /// Bounded column batch for the streaming commitment path. Follows
    /// the same input preservation contract as try_encode.
    fn try_extend(
        &self,
        _cols: &mut [Vec<BabyBear>],
        _inverse: Option<&NttPlan>,
        _forward: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<Vec<Vec<BabyBear>>> {
        None
    }

    /// Fill slot and prefix columns after the caller has gathered the digests.
    /// The caller discards the output if a transfer fails.
    fn try_logup(
        &self,
        _chip: ChipKind,
        _main: &[&[BabyBear]],
        _aux: &mut [Vec<BabyBear>],
        _alpha: Ext4,
        _beta: Ext4,
    ) -> Option<Ext4> {
        None
    }

    /// Plan optional main storage in canonical order. An empty plan disables caching.
    fn plan_main(&self, _tables: &[(ChipKind, usize)], _masked: bool) -> Vec<Option<MainSlot>> {
        Vec::new()
    }

    fn try_commit_main(
        &self,
        _slot: MainSlot,
        _columns: &[&[BabyBear]],
        _inverse: &NttPlan,
        _forward: &NttPlan,
        _powers: &[BabyBear],
        _mask: Option<&[BabyBear]>,
    ) -> Option<ResidentMain> {
        None
    }

    fn try_evaluate_main(
        &self,
        _main: &ResidentMain,
        _points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        None
    }

    fn try_open_main(&self, _main: &ResidentMain, _indices: &[usize]) -> Option<Vec<AuxOpening>> {
        None
    }

    /// Generate the slots and prefix directly in the commitment workspace.
    fn try_logup_commit(
        &self,
        _main: Option<&ResidentMain>,
        _batch: &LogupBatch<'_>,
        _inverse: &NttPlan,
        _forward: &NttPlan,
        _powers: &[BabyBear],
        _mask: Option<&[BabyBear]>,
    ) -> Option<(ResidentAux, Ext4)> {
        None
    }

    /// Keep auxiliary coefficients, the committed LDE and its tree on device.
    fn try_commit_aux(
        &self,
        _chip: ChipKind,
        _cols: &[Vec<BabyBear>],
        _inverse: &NttPlan,
        _forward: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<ResidentAux> {
        None
    }

    fn try_evaluate_aux(
        &self,
        _aux: &ResidentAux,
        _points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        None
    }

    /// Supply main columns only when LogUp did not use a resident main trace.
    fn try_resident_air(&self, _aux: &ResidentAux, _batch: &AirBatch<'_>) -> Option<Vec<Ext4>> {
        None
    }

    /// Interpolate, check all high coefficients and commit the three chunks.
    /// Return the first nonzero high coefficient index on a degree violation.
    fn try_air_commit(
        &self,
        _aux: &ResidentAux,
        _batch: &AirBatch<'_>,
        _plan: &NttPlan,
        _inverse_powers: &[BabyBear],
        _powers: &[BabyBear],
    ) -> Option<Result<ResidentQuotient, usize>> {
        None
    }

    fn try_evaluate_quotient(&self, _q: &ResidentQuotient, _z: Ext4) -> Option<Vec<Ext4>> {
        None
    }

    /// Return all four coefficient vectors for the host degree check.
    fn try_air_coefficients(
        &self,
        _aux: &ResidentAux,
        _batch: &AirBatch<'_>,
        _plan: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<Vec<Vec<BabyBear>>> {
        None
    }

    /// Commit the degree-checked chunks in spare space below the AIR trace.
    fn try_commit_quotient(
        &self,
        _aux: &ResidentAux,
        _columns: &[Vec<BabyBear>],
        _forward: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<ResidentQuotient> {
        None
    }

    fn try_open_quotient(
        &self,
        _q: &ResidentQuotient,
        _indices: &[usize],
    ) -> Option<Vec<AuxOpening>> {
        None
    }

    fn try_device_deep(
        &self,
        _aux: &ResidentAux,
        _q: &ResidentQuotient,
        _batch: &DeepBatch<'_>,
    ) -> Option<Vec<Ext4>> {
        None
    }

    /// Supply only the quotient columns. AIR has retained both trace matrices.
    fn try_resident_deep(&self, _aux: &ResidentAux, _batch: &DeepBatch<'_>) -> Option<Vec<Ext4>> {
        None
    }

    fn try_open_aux(&self, _aux: &ResidentAux, _indices: &[usize]) -> Option<Vec<AuxOpening>> {
        None
    }

    fn try_quotient(&self, _batch: &AirBatch<'_>) -> Option<Vec<Ext4>> {
        None
    }

    /// Interpolate all four coordinates and undo the coset shift.
    fn try_interpolate(
        &self,
        _values: &[Ext4],
        _plan: &NttPlan,
        _powers: &[BabyBear],
    ) -> Option<Vec<Vec<BabyBear>>> {
        None
    }

    fn try_evaluate(&self, _cols: &[Vec<BabyBear>], _point: Ext4) -> Option<Vec<Ext4>> {
        None
    }

    fn try_evaluate_pair(
        &self,
        _cols: &[Vec<BabyBear>],
        _points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        None
    }

    fn try_deep(&self, _batch: &DeepBatch<'_>) -> Option<Vec<Ext4>> {
        None
    }

    /// Keep large layers and their Merkle trees on device until queries are
    /// known. A failed submission leaves the transcript unchanged.
    fn try_fri_prefix(
        &self,
        evals: &[Ext4],
        shift: BabyBear,
        transcript: &mut Transcript,
        queries: usize,
        finish: &mut FriTail<'_>,
    ) -> Option<FriPrefix> {
        self.try_fri_from(FriInput::Host(evals), shift, transcript, queries, finish)
    }

    fn try_fri_from(
        &self,
        _input: FriInput<'_>,
        _shift: BabyBear,
        _transcript: &mut Transcript,
        _queries: usize,
        _finish: &mut FriTail<'_>,
    ) -> Option<FriPrefix> {
        None
    }

    /// first = 1/(2*shift), step = 1/omega.
    fn try_fold(
        &self,
        _values: &[Ext4],
        _gamma: Ext4,
        _first: BabyBear,
        _step: BabyBear,
    ) -> Option<Vec<Ext4>> {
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
        Ok(Self::with_input(ram_budget_mib, 0, || ())?.0)
    }

    /// Admit the input before reading it. Overlap device initialization with
    /// replay only when there is room for both the input and the CUDA context.
    pub fn with_input<T>(
        ram_budget_mib: Option<u64>,
        input_bytes: u64,
        load: impl FnOnce() -> T,
    ) -> Result<(Self, T), SsdError> {
        let policy = GpuEligibilityPolicy {
            allow_gpu: cfg!(feature = "cuda") && std::env::var_os("ZKHOL_CPU_ONLY").is_none(),
            ..Default::default()
        };
        let mut plan = HardwarePlan::detect(&policy);
        let requested = ram_budget_mib.unwrap_or(plan.recommended_ram_budget_mib);
        let bytes = requested.checked_mul(1 << 20).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "RAM budget overflows byte count",
            )
        })?;
        let bytes = bytes.min(plan.recommended_ram_budget_mib << 20);
        let budget = MemoryBudget::process_target(bytes);
        let init = || {
            let cpu = || -> Arc<dyn ComputeBackend> { Arc::new(CpuSimdBackend::new()) };
            #[cfg(feature = "cuda")]
            let backend = crate::cuda::select(&mut plan, &policy, &budget).unwrap_or_else(cpu);
            #[cfg(not(feature = "cuda"))]
            let backend = cpu();
            plan.selected_compute_tier = backend.tier();
            let ssd = Arc::new(SsdStreamStore::new_temp(budget.clone())?);
            Ok::<_, SsdError>(Self {
                plan,
                backend,
                budget: budget.clone(),
                ssd,
            })
        };
        if policy.allow_gpu
            && input_bytes != 0
            && budget.available().saturating_sub(input_bytes) >= 256 << 20
        {
            let _source = budget.try_reserve(input_bytes, "source parsing")?;
            return std::thread::scope(|scope| {
                let device = scope.spawn(init);
                let input = load();
                let rt = device
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e))?;
                Ok((rt, input))
            });
        }
        let rt = init()?;
        let _source = budget.try_reserve(input_bytes, "source parsing")?;
        Ok((rt, load()))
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
