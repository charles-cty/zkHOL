//! Plan the padded domains before sampling global challenges. After that
//! barrier only cache residency and independent work batches may change.
use crate::{FriConfig, StarkError, logup::BLOCK, recursion::MAX_RULE_ROWS};
use zkhol_ir::ChipKind;
use zkhol_store::{BudgetError, MemoryBudget};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cost {
    pub plan: u64,
    pub main: u64,
    pub hiding: u64,
    pub root_only: u64,
    pub workspace: u64,
    pub aux_streamed: u64,
    pub proof: u64,
    pub streamed: u64,
}

impl Cost {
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
        let proof = 4096
            + 32 * (m + a + 12)
            + q * (4 * (m + a + 12)
                + 96 * (depth + 2)
                + 32 * depth * (depth + 5)
                + 128 * depth
                + 256);
        // A masked trace adds n/4 field elements per column and shift
        // vector. Small tables also need a padded input for LogUp.
        let mask_bytes = if cfg.zero_knowledge { n } else { 0 };
        let padding = if cfg.zero_knowledge && n == cfg.trace_rows(0) as u64 {
            4 * m * n
        } else {
            0
        };
        let proof = proof
            + if cfg.zero_knowledge {
                1024 + q * (64 + 32 * (depth + 2))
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
        let tile = (n * 4).min(4096);
        // Phase-1 zero-SSD column-streaming root: SoA sponge state (256*n)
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
        let extra = hiding + mask_bytes * (m + a + 96) + padding;
        Ok(Self {
            streamed: streamed + extra,
            aux_streamed: aux_streamed + extra,
            root_only,
            plan,
            main,
            hiding,
            workspace: workspace + extra,
            proof,
        })
    }
}

/// Budget proof storage per logical domain and IR metadata per lowering segment.
/// Smaller lowering tiles cannot reduce the logical proof workspace.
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
    let rows = steps.max(1).min(cap).min(MAX_RULE_ROWS);
    let count = zkhol_ir::lower::proof_segment_count(steps, rows) as u64;
    let mut workspace = 0;
    let mut retained = count * 8192 + (2 << 20);
    let width = ChipKind::ProofRuleTable.num_cols() as u64;
    for start in (0..steps.max(1)).step_by(MAX_RULE_ROWS) {
        let domain = (steps - start).clamp(8, MAX_RULE_ROWS).next_power_of_two();
        let cost = Cost::new(ChipKind::ProofRuleTable, cfg.trace_rows(domain), cfg)?;
        workspace = workspace.max(cost.workspace.min(cost.aux_streamed).min(cost.streamed));
        retained += cost.plan + cost.proof + 4 * width * domain.max(16) as u64;
    }
    // Retain the source IR during the merge. A single table is used in place.
    if count > 1 {
        retained += 4 * width * count * rows.max(16).next_power_of_two() as u64;
    }
    let minimum = retained + workspace.max(steps as u64 * 96);
    if minimum <= available / 5 * 4 {
        return Ok(rows);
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
