//! Plan the padded domains before sampling global challenges. After that
//! barrier only cache residency and independent work batches may change.
use crate::{FriConfig, StarkError, logup::BLOCK, recursion::MAX_RULE_ROWS};
use std::sync::Arc;
use zkhol_ir::{ChipKind, PublicStatement};
use zkhol_store::{BudgetError, MemoryBudget, Reservation};

fn rule_tile_bytes(rows: usize) -> u64 {
    let rule = ChipKind::ProofRuleTable;
    // Input read from disk and the local output. Vector headers and row
    // scratch fit in the per-worker allowance in the table workspace.
    (4 * (rule.num_cols() + rule.num_aux_cols()) * rows) as u64
}

fn extra_worker_bytes(rows: usize) -> u64 {
    let slots = ChipKind::ProofRuleTable.num_logup_slots();
    rule_tile_bytes(rows) + (slots * rows.min(BLOCK) * 112) as u64
}

/// One worker already fits in the admitted table workspace. Do not wait
/// for optional memory held by other tasks in the same Rayon pool.
pub(crate) fn rule_workers(
    budget: &Arc<MemoryBudget>,
    rows: usize,
    windows: usize,
) -> (usize, Option<Reservation>) {
    let per_worker = extra_worker_bytes(rows);
    let limit = rayon::current_num_threads().min(windows);
    let mut extra = (limit - 1) as u64;
    if extra > 0 {
        extra = extra.min(budget.available() / per_worker);
    }
    while extra > 0 {
        if let Ok(permit) = budget.try_reserve(extra * per_worker, "parallel rule tiles") {
            return (1 + extra as usize, Some(permit));
        }
        extra /= 2;
    }
    (1, None)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cost {
    pub plan: u64,
    pub main: u64,
    pub hiding: u64,
    pub root_only: u64,
    pub workspace: u64,
    pub aux_streamed: u64,
    pub proof: u64,
    /// Portion of the proof released after the parent witness is ready.
    pub authentication: u64,
    pub streamed: u64,
}

impl Cost {
    pub fn minimum_workspace(&self) -> u64 {
        self.workspace.min(self.aux_streamed).min(self.streamed)
    }

    pub fn split_rules(n: usize, segment: usize, cfg: &FriConfig) -> Result<Self, StarkError> {
        let rule = ChipKind::ProofRuleTable;
        let mut cost = Self::new(rule, n, cfg)?;
        // The mandatory reservation covers one window. Additional windows
        // hold optional permits only during the lookup scan.
        let bytes = rule_tile_bytes(zkhol_store::ssd::BLOCK.min(segment).min(n));
        cost.workspace += bytes;
        cost.aux_streamed += bytes;
        cost.streamed += bytes;
        Ok(cost)
    }

    pub fn new(chip: ChipKind, n: usize, cfg: &FriConfig) -> Result<Self, StarkError> {
        if !cfg.supported() || !n.is_power_of_two() || !(8..=1 << 25).contains(&n) {
            return Err(StarkError::VerificationFailed(
                "unsupported prover domain".into(),
            ));
        }
        let m = chip.num_cols() as u64;
        let a = chip.num_aux_cols() as u64;
        let slots = chip.num_logup_slots() as u64;
        let depth = n.ilog2() as u64;
        let n = n as u64;
        let q = cfg.num_queries as u64;
        // One row per commitment plus sibling paths, FRI openings and
        // vector headers. Each FRI round shortens both paths by one level.
        let commitments = 3 + cfg.zero_knowledge as u64;
        let authentication =
            q * (32 * commitments * (depth + 2) + 32 * depth * (depth + 5) + 128 * depth);
        let proof = authentication
            + 4096
            + 32 * (m + a + 12)
            + q * (4 * (m + a + 12) + 256)
            + (cfg.zero_knowledge as u64) * (1024 + q * 64);
        // A masked trace adds n/4 field elements per column and shift
        // vector. Small tables also need a padded input for LogUp.
        let mask_bytes = if cfg.zero_knowledge { n } else { 0 };
        let padding = if cfg.zero_knowledge && n == cfg.trace_rows(0) as u64 {
            4 * m * n
        } else {
            0
        };
        let plan = 4096 + 44 * n + mask_bytes;
        let main = n * (20 * m + 256) + 64 * m + mask_bytes * m;
        let workers = rayon::current_num_threads() as u64;
        // The table itself is charged by the store. Include the three
        // coefficient/LDE sets, trees, FRI, coset data and per-task scratch.
        let late = n * (20 * (m + a + 12) + 1664);
        let active = n.min(workers * BLOCK as u64);
        let auxiliary = main + 4 * a * n + active * slots * 112;
        let workspace = late.max(auxiliary) + 65536 + workers.min(n) * 32768;
        let tile = (n * 4).min(zkhol_store::ssd::BLOCK as u64);
        // Root-only column streaming: SoA sponge state (256*n)
        // plus bounded working column batch (up to 4 columns = 80*n).
        let root_only = n * 336 + 4 * mask_bytes + 65536;
        // Hybrid mode: keep main and quotient LDE in RAM, stream only the wide aux LDE.
        // Coefficients are dropped before DEEP/FRI, so compute the true phase-wise peak:
        //   - step 3 (quotient eval): main_lde + main/aux coeffs + 2 trees + quot_evals + aux tile
        //   - step 4-5 (OOD): main_lde + quot_lde + 3 coeffs + 3 trees
        //   - step 7 (FRI): main_lde + quot_lde + 3 trees + FRI layers/trees (coeffs already dropped)
        let aux_streamed = (n * (20 * (m + 12) + 4 * a + 896))
            .max(n * (20 * m + 4 * a + 704) + tile * (4 * a + 128))
            .max(n * (16 * (m + 12) + 1408))
            .max(main + 4 * a * n + active * slots * 112)
            + 65536
            + workers.min(n) * 32768;
        // Coefficients, three resident trees, RowHashState during commit, quotient and FRI buffers.
        let streamed = (n * (4 * (m + a + 12) + 1216) + tile * (4 * (m + a + 12) + 128))
            .max(n * 1408)
            .max(n * (4 * (m + a) + 256) + slots * BLOCK as u64 * 112)
            + 65536
            + workers.min(n) * 32768;
        // The hiding oracle has 16 columns on 4n rows and one tree.
        // Include the extra quotient coefficients and temporary mixing buffers.
        let hiding = mask_bytes * 576;
        // The verifier tables are wide. Each SIMD worker can hold both
        // main rows, the packed auxiliary row and all lookup expressions.
        let wide_scratch = if matches!(
            chip,
            ChipKind::Permutation | ChipKind::FriVerifier | ChipKind::VerifierHash
        ) {
            let packed = 16 * size_of::<zkhol_field::Ext4>() as u64;
            workers.min(n) * packed * (2 * m + a / 4 + 4 * slots)
        } else {
            0
        };
        let extra = hiding + mask_bytes * (m + a + 96) + padding + wide_scratch;
        Ok(Self {
            streamed: streamed + extra,
            aux_streamed: aux_streamed + extra,
            root_only,
            plan,
            main,
            hiding,
            workspace: workspace + extra,
            proof,
            authentication,
        })
    }
}

/// Each table retains a proof. Only one table must fit at a time.
#[derive(Default)]
struct ProofMemory {
    retained: u64,
    workspace: u64,
}

impl ProofMemory {
    fn rules(steps: usize, split_cap: Option<usize>, cfg: &FriConfig) -> Result<Self, StarkError> {
        let mut proof = Self::default();
        for start in (0..steps.max(1)).step_by(MAX_RULE_ROWS) {
            let n = cfg.trace_rows((steps - start).clamp(8, MAX_RULE_ROWS).next_power_of_two());
            proof.include(match split_cap {
                Some(rows) => Cost::split_rules(n, rows, cfg)?,
                None => Cost::new(ChipKind::ProofRuleTable, n, cfg)?,
            });
        }
        Ok(proof)
    }

    fn include(&mut self, cost: Cost) {
        self.retained += cost.proof + cost.plan;
        self.workspace = self.workspace.max(cost.minimum_workspace());
    }

    fn bytes(&self) -> u64 {
        self.retained + self.workspace
    }
}

/// Recheck the bound with the actual global table heights after lowering.
pub(crate) fn split_proof_bytes(
    public: &PublicStatement,
    cap: usize,
    cfg: &FriConfig,
) -> Result<u64, StarkError> {
    let mut proof = ProofMemory::rules(public.total_proof_steps, Some(cap), cfg)?;
    for &chip in ChipKind::PROGRAM {
        let rows = public.table_domains[chip as usize];
        if rows > 0 && chip != ChipKind::ProofRuleTable {
            proof.include(Cost::new(chip, cfg.trace_rows(rows), cfg)?);
        }
    }
    Ok(proof.bytes())
}

fn segment_bytes(steps: usize, rows: usize, cfg: &FriConfig) -> Result<u64, StarkError> {
    let count = zkhol_ir::lower::proof_segment_count(steps, rows);
    let split = count > 1 && (rows != MAX_RULE_ROWS || count > 2);
    let proof = ProofMemory::rules(steps, split.then_some(rows), cfg)?;

    // Lowering can finish before proof allocation. During proving a split
    // trace can keep just the first input resident and read the rest from SSD.
    let row_bytes = 4 * ChipKind::ProofRuleTable.num_cols() as u64;
    let table_bytes = |len: usize| row_bytes * len.max(16).next_power_of_two() as u64;
    let tail = steps % rows;
    let source = (steps / rows) as u64 * table_bytes(rows)
        + if tail != 0 || steps == 0 {
            table_bytes(tail)
        } else {
            0
        };
    let lowering = source + steps as u64 * 96;
    let resident = if split { table_bytes(rows) } else { source };
    let metadata = count as u64 * 8192 + (2 << 20);
    Ok(metadata + lowering.max(resident + proof.bytes()))
}

/// Each recursive rule leaf has its own NTT domain. Lowering can spill
/// completed rule tables. Check reduction costs once global shapes are known.
pub fn recursive_segment_rows(
    steps: usize,
    cap: usize,
    cfg: &FriConfig,
    budget: &MemoryBudget,
) -> Result<usize, StarkError> {
    if cap == 0 || steps >= 1 << 26 || !cfg.supported() {
        return Err(StarkError::VerificationFailed(
            "invalid recursive segment parameters".into(),
        ));
    }
    let mut rows = steps.max(1).min(cap).min(MAX_RULE_ROWS);
    let available = budget.available();
    let mut minimum = u64::MAX;
    loop {
        let n = cfg.trace_rows(rows.max(8).next_power_of_two());
        let kind = ChipKind::ProofRuleTable;
        let cost = Cost::new(kind, n, cfg)?;
        let count = zkhol_ir::lower::proof_segment_count(steps, rows);
        let input = 4 * kind.num_cols() as u64 * n.max(16) as u64;
        let pending = cost.proof * (count.ilog2() as u64 + 2);
        let leaf = cost.minimum_workspace() + cost.plan + pending;
        let required = input + leaf.max(steps as u64 * 96) + 8192 * count as u64 + (2 << 20);
        minimum = minimum.min(required);
        if required.saturating_mul(5).div_ceil(4) <= available {
            return Ok(rows);
        }
        if rows <= 16 {
            break;
        }
        rows = 1 << (rows - 1).ilog2();
    }
    Err(BudgetError {
        phase: "recursive leaf planning".into(),
        required: minimum.saturating_mul(5).div_ceil(4),
        available,
    }
    .into())
}

/// Try the requested cap, then smaller power-of-two caps. The logical
/// domain stays fixed. The prover checks the actual global tables later.
pub fn segment_rows(
    steps: usize,
    cap: usize,
    cfg: &FriConfig,
    budget: &MemoryBudget,
) -> Result<usize, StarkError> {
    if cap == 0 || steps >= 1 << 26 || !cfg.supported() {
        return Err(StarkError::VerificationFailed(
            "invalid segment limit, step count or FRI configuration".into(),
        ));
    }
    let available = budget.available();
    let mut rows = steps.max(1).min(cap).min(MAX_RULE_ROWS);
    let mut minimum = u64::MAX;
    loop {
        let required = segment_bytes(steps, rows, cfg)?;
        minimum = minimum.min(required);
        if required.saturating_mul(5).div_ceil(4) <= available {
            return Ok(rows);
        }
        if rows <= 16 {
            break;
        }
        rows = 1 << (rows - 1).ilog2();
    }
    Err(BudgetError {
        phase: "segment planning (including safety margin)".into(),
        required: minimum.saturating_mul(5).div_ceil(4),
        available,
    }
    .into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn logup_parallelism_follows_available_memory() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                let slot = extra_worker_bytes(1024);
                let budget = MemoryBudget::new(3 * slot, 0);
                assert_eq!(rule_workers(&budget, 1024, 2).0, 2);
                let busy = budget.try_reserve(slot, "other job").unwrap();
                let (workers, permit) = rule_workers(&budget, 1024, 10);
                assert_eq!(workers, 3);
                assert_eq!(rule_workers(&budget, 1024, 10).0, 1);
                drop((busy, permit));
                assert_eq!(rule_workers(&budget, 1024, 10).0, 4);
                assert_eq!(budget.stats().reserved_bytes, 0);
            });
    }

    #[test]
    fn planner_reduces_the_cap_before_rejecting_a_job() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                let steps = 16384;
                for zero_knowledge in [false, true] {
                    let cfg = FriConfig {
                        zero_knowledge,
                        ..FriConfig::default()
                    };
                    let bytes = segment_bytes(steps, 2048, &cfg).unwrap();
                    let budget = MemoryBudget::new((5 * bytes).div_ceil(4), 0);
                    assert_eq!(segment_rows(steps, steps, &cfg, &budget).unwrap(), 2048);
                    assert_eq!(segment_rows(steps, 4096, &cfg, &budget).unwrap(), 2048);
                    let _busy = budget.try_reserve(1, "other task").unwrap();
                    assert!(segment_rows(steps, steps, &cfg, &budget).unwrap() < 2048);
                }
            });
    }

    #[test]
    fn padding_and_budget() {
        let cfg = FriConfig::default();
        let roomy = MemoryBudget::new(1 << 30, 0);
        assert_eq!(segment_rows(4097, 8192, &cfg, &roomy).unwrap(), 4097);
        let tight = MemoryBudget::new(24 << 20, 0);
        assert!(segment_rows(16384, 16384, &cfg, &tight).is_err());
        assert!(segment_rows(16384, 64, &cfg, &tight).is_err());
        assert_eq!(segment_rows(4097, 64, &cfg, &roomy).unwrap(), 64);
        assert!(segment_rows(4096, 64, &cfg, &MemoryBudget::new(1024, 0)).is_err());
        assert!(segment_rows(usize::MAX, usize::MAX, &cfg, &roomy).is_err());
        assert!(Cost::new(ChipKind::ProofRuleTable, 1 << 26, &cfg).is_err());
    }
}
