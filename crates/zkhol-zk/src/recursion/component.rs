//! Common transcript and lookup balance for verifier tables.
use super::*;
use crate::stark::verify_chip_observed;

#[cfg(feature = "prover")]
pub(super) fn table(
    (kind, height): (ChipKind, usize),
    rt: &HeterogeneousRuntime,
) -> Result<zkhol_store::SoaTable, StarkError> {
    zkhol_store::SoaTable::try_new(kind.name(), kind.col_names(), height, rt.budget.clone())
        .map_err(|e| match e {
            zkhol_store::SsdError::Budget(err) => StarkError::Budget(err),
            other => StarkError::Storage(other),
        })
}

pub(super) fn check(
    mut transcript: Transcript,
    cfg: &FriConfig,
    layout: &[(ChipKind, usize)],
    proofs: &[ChipStarkProof],
    observer: &mut impl Observer,
) -> Result<[Ext4; 3], StarkError> {
    if proofs.len() != layout.len() || proofs.is_empty() || !cfg.supported() {
        return Err(invalid_layout());
    }
    for (&(kind, height), proof) in layout.iter().zip(proofs) {
        if kind != proof.chip
            || height != proof.domain_size
            || proof.hiding.is_some() != cfg.zero_knowledge
            || ChipKind::PROGRAM.contains(&kind)
        {
            return Err(invalid_layout());
        }
        transcript.absorb_u64(0);
        transcript.absorb_u64(kind as u64);
        transcript.absorb_digest(&proof.main_root);
        if let Some(h) = &proof.hiding {
            transcript.absorb_digest(&h.root);
        }
    }
    let challenges = std::array::from_fn(|_| transcript.challenge_ext4());
    let mut balance = [Ext4::ZERO; 4];
    for proof in proofs {
        verify_chip_observed(proof, challenges, cfg, observer)?;
        if let Some(h) = &proof.hiding {
            for (b, x) in balance.iter_mut().zip(h.shared) {
                *b += x;
            }
        }
    }
    if balance != [Ext4::ZERO; 4] {
        return Err(StarkError::VerificationFailed(
            "unbalanced verifier lookup masks".into(),
        ));
    }
    Ok(challenges)
}
