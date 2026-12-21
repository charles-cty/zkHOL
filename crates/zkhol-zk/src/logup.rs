use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear, Ext4};
use zkhol_ir::{AstDigestLookup, ChipKind, eval_chip_logup_slots};

/// Built in-row auxiliary trace for a single chip:
///   - `num_digests` Ext4 columns: canonical bottom-up AST hashes `H_zeta(...)`
///   - `num_slots`   Ext4 columns: per-slot LogUp quotients `q_j = mult_j / denom_j`
///   - `1`           Ext4 column:  running LogUp partial sum `phi`
///
/// Stored as `4 * (num_digests + num_slots + 1)` BabyBear columns!
#[derive(Clone, Debug)]
pub struct ChipAuxTrace {
    pub cols: Vec<Vec<BabyBear>>,
    pub claimed_sum: Ext4,
}

impl ChipAuxTrace {
    /// Build the cryptographically bound auxiliary trace directly from `main_cols`, `digests`,
    /// and global Fiat-Shamir challenges `(alpha, beta)`.
    pub fn build(
        chip: ChipKind,
        main_cols: &[Vec<BabyBear>],
        digests: &AstDigestLookup,
        alpha: Ext4,
        beta: Ext4,
        backend: &dyn ComputeBackend,
    ) -> Self {
        let n = main_cols[0].len();
        assert!(n.is_power_of_two());
        let num_digs = chip.num_aux_digests();
        let num_slots = chip.num_logup_slots();
        let num_main_cols = main_cols.len();

        // Collect all per-row AST digests and per-slot denominators/multiplicities
        let mut all_digs: Vec<Vec<Ext4>> = Vec::with_capacity(n);
        let mut flat_denoms: Vec<Ext4> = Vec::with_capacity(n * num_slots);
        let mut flat_mults: Vec<Ext4> = Vec::with_capacity(n * num_slots);
        let mut flat_gates: Vec<bool> = Vec::with_capacity(n * num_slots);

        let mut row_bb = vec![BabyBear::ZERO; num_main_cols];
        let mut row_ext = vec![Ext4::ZERO; num_main_cols];

        for r in 0..n {
            for c in 0..num_main_cols {
                let v = main_cols[c][r];
                row_bb[c] = v;
                row_ext[c] = Ext4::from_base(v);
            }
            let r_digs = digests.row_digests(chip, &row_bb);
            debug_assert_eq!(r_digs.len(), num_digs);

            let slots = eval_chip_logup_slots(chip, &row_ext, &r_digs, alpha, beta);
            debug_assert_eq!(slots.len(), num_slots);

            for s in slots {
                let active_gate = !s.gate.is_zero();
                flat_gates.push(active_gate);
                flat_mults.push(s.mult);
                flat_denoms.push(if active_gate { s.denom } else { Ext4::ONE });
            }
            all_digs.push(r_digs);
        }

        // Batch invert all active denominators across the entire table in one Montgomery pass!
        let flat_invs = backend.batch_inverse_ext4(&flat_denoms);

        // Allocate `4 * (num_digs + num_slots + 1)` BabyBear columns
        let total_aux_cols = chip.num_aux_cols();
        let mut cols = vec![vec![BabyBear::ZERO; n]; total_aux_cols];

        let mut phi = Ext4::ZERO;
        for r in 0..n {
            // Write AST digest Ext4 columns
            for d_idx in 0..num_digs {
                let v = all_digs[r][d_idx];
                let base = d_idx * 4;
                for k in 0..4 {
                    cols[base + k][r] = v.0[k];
                }
            }

            // Write per-slot quotient Ext4 columns and accumulate row sum into `phi`
            let mut row_sum = Ext4::ZERO;
            for s_idx in 0..num_slots {
                let flat_i = r * num_slots + s_idx;
                let q = if flat_gates[flat_i] {
                    flat_mults[flat_i] * flat_invs[flat_i]
                } else {
                    Ext4::ZERO
                };
                row_sum += q;
                let base = (num_digs + s_idx) * 4;
                for k in 0..4 {
                    cols[base + k][r] = q.0[k];
                }
            }

            // Write `phi` BEFORE adding `row_sum` (matches `phi(1) = 0`, `phi(g*x) - phi(x) = sum q_j(x)`)
            let phi_base = (num_digs + num_slots) * 4;
            for k in 0..4 {
                cols[phi_base + k][r] = phi.0[k];
            }
            phi += row_sum;
        }

        Self {
            cols,
            claimed_sum: phi,
        }
    }
}
