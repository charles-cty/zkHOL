use crate::air::LOGUP_AUX_COLS;
use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear, Ext4};
use zkhol_ir::BusInteraction;

/// Built LogUp auxiliary trace (`12` BabyBear columns = `3` Ext4 columns: `num`, `den`, `phi`)
/// plus the exact claimed sum `sum_i (num_i / den_i) ∈ F_{p^4}`.
#[derive(Clone, Debug)]
pub struct LogUpAuxTrace {
    pub cols: Vec<Vec<BabyBear>>,
    pub claimed_sum: Ext4,
}

impl LogUpAuxTrace {
    /// Build the LogUp running-sum trace of power-of-two height `domain_size`
    /// using Montgomery batch inversion via `backend`.
    pub fn build(
        interactions: &[BusInteraction],
        domain_size: usize,
        alpha: Ext4,
        beta: Ext4,
        backend: &dyn ComputeBackend,
    ) -> Self {
        assert!(domain_size.is_power_of_two());
        assert!(
            interactions.len() <= domain_size,
            "domain_size {domain_size} < interactions {}",
            interactions.len()
        );

        let mut nums = vec![Ext4::ZERO; domain_size];
        let mut dens = vec![Ext4::ONE; domain_size];

        for (i, inter) in interactions.iter().enumerate() {
            if inter.multiplicity != 0 {
                nums[i] = Ext4::from_base(BabyBear::from_i64(inter.multiplicity as i64));
                dens[i] = inter.fingerprint(alpha, beta);
            }
        }

        let inv_dens = backend.batch_inverse_ext4(&dens);
        let mut phis = vec![Ext4::ZERO; domain_size];
        let mut acc = Ext4::ZERO;
        for i in 0..domain_size {
            phis[i] = acc;
            acc += nums[i] * inv_dens[i];
        }
        let claimed_sum = acc;

        let mut cols = vec![vec![BabyBear::ZERO; domain_size]; LOGUP_AUX_COLS];
        for i in 0..domain_size {
            for k in 0..4 {
                cols[k][i] = nums[i].0[k];
                cols[4 + k][i] = dens[i].0[k];
                cols[8 + k][i] = phis[i].0[k];
            }
        }

        Self { cols, claimed_sum }
    }
}
