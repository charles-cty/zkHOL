use crate::{ChipStarkProof, FriConfig, StarkError};
use zkhol_field::{BabyBear as F, Ext4, poseidon2::WIDTH};

/// The boundary between the DEEP and FRI checks of one child. Repeated
/// query positions occur in the order in which the transcript drew them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub state: [F; WIDTH],
    pub domain_size: usize,
    pub queries: Vec<(usize, Ext4)>,
}

impl Claim {
    /// Extract this boundary while verifying an existing table proof.
    /// The caller must supply the three global challenges for that table.
    pub fn from_chip(
        proof: &ChipStarkProof,
        challenges: [Ext4; 3],
        cfg: &FriConfig,
    ) -> Result<Self, StarkError> {
        crate::stark::verify_chip_observed(proof, challenges, cfg, &mut ()).map(|v| v.0)
    }
}
