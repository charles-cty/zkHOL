//! Plan the padded domains before sampling global challenges. After that
//! barrier only cache residency and independent work batches may change.
use crate::{FriConfig, StarkError, logup::BLOCK};
use zkhol_ir::ChipKind;
use zkhol_store::{BudgetError, MemoryBudget};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cost {
    pub plan: u64,
    pub main: u64,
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
        let plan = 4096 + 44 * n;
        let main = n * (20 * m + 256) + 64 * m;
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
        let root_only = n * 336 + 65536;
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
        Ok(Self {
            streamed,
            aux_streamed,
            root_only,
            plan,
            main,
            workspace,
            proof,
        })
    }
}

/// Select the largest feasible power of two. Avoid rounding a small tail
/// up to a complete extra domain. A caller's explicit cap is an upper bound.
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
    let max = steps.max(1).min(cap).min(1 << 25);
    let mut rows = if max <= 8 { max } else { 1usize << max.ilog2() };
    let available = budget.available();
    let mut minimum = u64::MAX;
    loop {
        let cost = Cost::new(ChipKind::ProofRuleTable, rows.max(8), cfg)?;
        let count = zkhol_ir::lower::proof_segment_count(steps, rows) as u64;
        let output = count.saturating_mul(cost.proof + 8192);
        // Allow for fixed chips, retained proofs, allocator fragmentation
        // and the IR still to be constructed.
        let need = cost.workspace + cost.plan + output + steps as u64 * 320 + (2 << 20);

        // Multiple segments reuse worker arenas. Keep room for resident
        // output and a second allocation while old pages are reclaimed.
        let extra = if count > 1 { cost.workspace / 3 } else { 0 };
        minimum = minimum.min(need + extra);
        if need + extra <= available / 5 * 4 && output <= 256 << 20 {
            return Ok(rows);
        }
        if rows <= 8 {
            break;
        }
        rows /= 2;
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
        assert_eq!(segment_rows(4097, 8192, &cfg, &roomy).unwrap(), 4096);
        let tight = MemoryBudget::new(48 << 20, 0);
        assert!(segment_rows(16384, 16384, &cfg, &tight).unwrap() < 16384);
        assert!(segment_rows(4096, 64, &cfg, &MemoryBudget::new(1024, 0)).is_err());
        assert!(segment_rows(usize::MAX, usize::MAX, &cfg, &roomy).is_err());
        assert!(Cost::new(ChipKind::ProofRuleTable, 1 << 26, &cfg).is_err());
    }
}
