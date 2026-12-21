use crate::air::{ConstraintFolder, NUM_QUOTIENT_CHUNKS, eval_chip_full_air};
use crate::fri::{FriConfig, FriProof, fri_prove, fri_verify};
use crate::logup::ChipAuxTrace;
use crate::merkle::{MerkleProof, MerkleTree};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use zkhol_backend::ComputeBackend;
use zkhol_field::{
    BabyBear, Digest, Ext4, GENERATOR, NttPlan, Transcript, eval_poly_ext4, poseidon2_hash,
};
use zkhol_ir::{AstDigestLookup, ChipKind};

const CHIP_DOMAIN: &[u8] = b"zkHOL::ChipStark::v3";

#[derive(Error, Debug)]
pub enum StarkError {
    #[error("AIR constraint violation in chip {chip:?}: quotient polynomial has non-zero high-degree terms (max coeff idx {bad_idx})")]
    ConstraintViolation { chip: ChipKind, bad_idx: usize },
    #[error("STARK verification failed: {0}")]
    VerificationFailed(String),
}

/// Out-of-domain polynomial evaluations at `z` and `g * z`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OodEvaluations {
    pub main_at_z: Vec<Ext4>,
    pub main_at_gz: Vec<Ext4>,
    pub aux_at_z: Vec<Ext4>,
    pub aux_at_gz: Vec<Ext4>,
    pub quot_at_z: Vec<Ext4>,
}

/// Merkle openings of main, aux, and quotient LDE matrices at a single FRI query index.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StarkQueryOpening {
    pub query_idx: usize,
    pub main_row: Vec<BabyBear>,
    pub main_proof: MerkleProof,
    pub aux_row: Vec<BabyBear>,
    pub aux_proof: MerkleProof,
    pub quot_row: Vec<BabyBear>,
    pub quot_proof: MerkleProof,
}

/// Complete cryptographic STARK proof for one relational SSA chip (table).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChipStarkProof {
    pub chip: ChipKind,
    pub domain_size: usize,
    pub num_main_cols: usize,
    pub num_aux_cols: usize,
    pub main_root: Digest,
    pub aux_root: Digest,
    pub quotient_root: Digest,
    pub claimed_logup_sum: Ext4,
    pub ood: OodEvaluations,
    pub openings: Vec<StarkQueryOpening>,
    pub fri: FriProof,
}

fn evals_to_coeffs(evals: &[BabyBear], plan_n: &NttPlan) -> Vec<BabyBear> {
    let mut coeffs = evals.to_vec();
    plan_n.inverse(&mut coeffs);
    coeffs
}

fn coeffs_to_coset_lde(
    coeffs: &[BabyBear],
    shift: BabyBear,
    plan_lde: &NttPlan,
) -> Vec<BabyBear> {
    let mut buf = vec![BabyBear::ZERO; plan_lde.n];
    let mut pow_s = BabyBear::ONE;
    for (i, &c) in coeffs.iter().enumerate() {
        buf[i] = c * pow_s;
        pow_s *= shift;
    }
    plan_lde.forward(&mut buf);
    buf
}

/// Prove one chip's main SoA columns + in-row algebraically bound AST digests & LogUp slots
/// under global Fiat-Shamir challenges `(zeta, alpha, beta)`.
#[allow(clippy::too_many_arguments)]
pub fn prove_chip_stark(
    chip: ChipKind,
    raw_main_cols: &[Vec<BabyBear>],
    digests: &AstDigestLookup,
    zeta: Ext4,
    alpha: Ext4,
    beta: Ext4,
    fri_cfg: &FriConfig,
    backend: &dyn ComputeBackend,
) -> Result<ChipStarkProof, StarkError> {
    let num_main_cols = raw_main_cols.len();
    assert_eq!(num_main_cols, chip.num_cols());
    let num_aux_cols = chip.num_aux_cols();
    let domain_size = raw_main_cols[0].len().max(8).next_power_of_two();
    let blowup = fri_cfg.blowup;
    let lde_size = domain_size * blowup;
    let log_n = domain_size.trailing_zeros() as usize;
    let log_lde = lde_size.trailing_zeros() as usize;
    let shift = BabyBear::new(GENERATOR);

    let plan_n = NttPlan::new(log_n);
    let plan_lde = NttPlan::new(log_lde);

    let main_cols: Vec<Vec<BabyBear>> = raw_main_cols
        .iter()
        .map(|col| {
            let mut v = col.clone();
            v.resize(domain_size, BabyBear::ZERO);
            v
        })
        .collect();

    // 1. Main trace monomials, LDE, and Merkle commitment
    let main_coeffs: Vec<Vec<BabyBear>> = main_cols
        .par_iter()
        .map(|c| evals_to_coeffs(c, &plan_n))
        .collect();
    let main_lde: Vec<Vec<BabyBear>> = main_coeffs
        .par_iter()
        .map(|c| coeffs_to_coset_lde(c, shift, &plan_lde))
        .collect();
    let main_leaves = backend.hash_matrix_rows(&main_lde);
    let main_tree = MerkleTree::build(&main_leaves, backend);
    let main_root = main_tree.root();

    // Chip Fiat-Shamir transcript bound to chip id, domain size, (zeta, alpha, beta), and main_root
    let mut transcript = Transcript::new(CHIP_DOMAIN);
    transcript.absorb_u64(chip as u64);
    transcript.absorb_u64(domain_size as u64);
    transcript.absorb_ext4(zeta);
    transcript.absorb_ext4(alpha);
    transcript.absorb_ext4(beta);
    transcript.absorb_digest(&main_root);

    // 2. Build in-row algebraically bound Aux trace (AST digests + LogUp slot quotients + phi)
    let aux = ChipAuxTrace::build(chip, &main_cols, digests, alpha, beta, backend);
    assert_eq!(aux.cols.len(), num_aux_cols);

    let aux_coeffs: Vec<Vec<BabyBear>> = aux
        .cols
        .par_iter()
        .map(|c| evals_to_coeffs(c, &plan_n))
        .collect();
    let aux_lde: Vec<Vec<BabyBear>> = aux_coeffs
        .par_iter()
        .map(|c| coeffs_to_coset_lde(c, shift, &plan_lde))
        .collect();
    let aux_leaves = backend.hash_matrix_rows(&aux_lde);
    let aux_tree = MerkleTree::build(&aux_leaves, backend);
    let aux_root = aux_tree.root();

    transcript.absorb_digest(&aux_root);
    transcript.absorb_ext4(aux.claimed_sum);

    // 3. Constraint batching challenge `lambda` and quotient evaluation over coset D
    let lambda = transcript.challenge_ext4();
    let g = BabyBear::two_adic_generator(log_n);
    let g_last = g.pow((domain_size - 1) as u64);
    let omega_lde = BabyBear::two_adic_generator(log_lde);

    let quot_evals_ext4: Vec<Ext4> = (0..lde_size)
        .into_par_iter()
        .map(|i| {
            let next_i = (i + blowup) % lde_size;
            let x = Ext4::from_base(shift * omega_lde.pow(i as u64));

            let mut cur_main = Vec::with_capacity(num_main_cols);
            let mut next_main = Vec::with_capacity(num_main_cols);
            for c in 0..num_main_cols {
                cur_main.push(Ext4::from_base(main_lde[c][i]));
                next_main.push(Ext4::from_base(main_lde[c][next_i]));
            }
            let mut cur_aux = Vec::with_capacity(num_aux_cols);
            let mut next_aux = Vec::with_capacity(num_aux_cols);
            for c in 0..num_aux_cols {
                cur_aux.push(Ext4::from_base(aux_lde[c][i]));
                next_aux.push(Ext4::from_base(aux_lde[c][next_i]));
            }

            let mut folder = ConstraintFolder::new(x, domain_size, g_last, lambda);
            eval_chip_full_air(
                chip,
                &cur_main,
                &next_main,
                &cur_aux,
                &next_aux,
                aux.claimed_sum,
                zeta,
                alpha,
                beta,
                &mut folder,
            );
            folder.acc
        })
        .collect();

    // 4. Interpolate quotient Q(X) on coset D -> verify degree < 3*N -> split into 3 degree-<N chunks
    let inv_shift = shift.inv();
    let mut quot_chunk_coeffs: Vec<Vec<BabyBear>> =
        Vec::with_capacity(NUM_QUOTIENT_CHUNKS * 4);
    let mut per_coord_coeffs = vec![Vec::new(); 4];
    for coord in 0..4 {
        let mut buf: Vec<BabyBear> = quot_evals_ext4.iter().map(|e| e.0[coord]).collect();
        plan_lde.inverse(&mut buf);
        let mut inv_s_pow = BabyBear::ONE;
        for c in buf.iter_mut() {
            *c *= inv_s_pow;
            inv_s_pow *= inv_shift;
        }
        for j in (NUM_QUOTIENT_CHUNKS * domain_size)..lde_size {
            if !buf[j].is_zero() {
                return Err(StarkError::ConstraintViolation { chip, bad_idx: j });
            }
        }
        per_coord_coeffs[coord] = buf;
    }

    for chunk in 0..NUM_QUOTIENT_CHUNKS {
        let start = chunk * domain_size;
        let end = start + domain_size;
        for coord in 0..4 {
            quot_chunk_coeffs.push(per_coord_coeffs[coord][start..end].to_vec());
        }
    }

    let quot_lde: Vec<Vec<BabyBear>> = quot_chunk_coeffs
        .par_iter()
        .map(|c| coeffs_to_coset_lde(c, shift, &plan_lde))
        .collect();
    let quot_leaves = backend.hash_matrix_rows(&quot_lde);
    let quot_tree = MerkleTree::build(&quot_leaves, backend);
    let quotient_root = quot_tree.root();

    transcript.absorb_digest(&quotient_root);

    // 5. Out-of-domain point `z ∈ F_{p^4}` and exact polynomial openings at `z` and `g * z`
    let z = transcript.challenge_ext4();
    let gz = z.mul_base(g);

    let main_at_z: Vec<Ext4> = main_coeffs.iter().map(|c| eval_poly_ext4(c, z)).collect();
    let main_at_gz: Vec<Ext4> = main_coeffs.iter().map(|c| eval_poly_ext4(c, gz)).collect();
    let aux_at_z: Vec<Ext4> = aux_coeffs.iter().map(|c| eval_poly_ext4(c, z)).collect();
    let aux_at_gz: Vec<Ext4> = aux_coeffs.iter().map(|c| eval_poly_ext4(c, gz)).collect();
    let quot_at_z: Vec<Ext4> = quot_chunk_coeffs
        .iter()
        .map(|c| eval_poly_ext4(c, z))
        .collect();

    for &v in main_at_z
        .iter()
        .chain(&main_at_gz)
        .chain(&aux_at_z)
        .chain(&aux_at_gz)
        .chain(&quot_at_z)
    {
        transcript.absorb_ext4(v);
    }

    // 6. DEEP composition polynomial D(X) over coset D
    let eta = transcript.challenge_ext4();
    let deep_evals: Vec<Ext4> = (0..lde_size)
        .into_par_iter()
        .map(|i| {
            let x = Ext4::from_base(shift * omega_lde.pow(i as u64));
            let inv_xz = (x - z).inv();
            let inv_xgz = (x - gz).inv();

            let mut acc_z = Ext4::ZERO;
            let mut acc_gz = Ext4::ZERO;
            let mut eta_pow = Ext4::ONE;

            for c in 0..num_main_cols {
                let fx = Ext4::from_base(main_lde[c][i]);
                acc_z += eta_pow * (fx - main_at_z[c]);
                acc_gz += eta_pow * (fx - main_at_gz[c]);
                eta_pow *= eta;
            }
            for c in 0..num_aux_cols {
                let fx = Ext4::from_base(aux_lde[c][i]);
                acc_z += eta_pow * (fx - aux_at_z[c]);
                acc_gz += eta_pow * (fx - aux_at_gz[c]);
                eta_pow *= eta;
            }
            for c in 0..(NUM_QUOTIENT_CHUNKS * 4) {
                let fx = Ext4::from_base(quot_lde[c][i]);
                acc_z += eta_pow * (fx - quot_at_z[c]);
                eta_pow *= eta;
            }

            acc_z * inv_xz + acc_gz * inv_xgz
        })
        .collect();

    // 7. Run FRI on DEEP composition polynomial D(X)
    let (fri, query_indices) = fri_prove(deep_evals, shift, fri_cfg, &mut transcript, backend);

    // 8. Open main, aux, and quotient Merkle trees at every FRI query index
    let openings: Vec<StarkQueryOpening> = query_indices
        .into_iter()
        .map(|idx| {
            let main_row: Vec<BabyBear> = (0..num_main_cols).map(|c| main_lde[c][idx]).collect();
            let aux_row: Vec<BabyBear> = (0..num_aux_cols).map(|c| aux_lde[c][idx]).collect();
            let quot_row: Vec<BabyBear> = (0..(NUM_QUOTIENT_CHUNKS * 4))
                .map(|c| quot_lde[c][idx])
                .collect();
            StarkQueryOpening {
                query_idx: idx,
                main_row,
                main_proof: main_tree.open(idx),
                aux_row,
                aux_proof: aux_tree.open(idx),
                quot_row,
                quot_proof: quot_tree.open(idx),
            }
        })
        .collect();

    Ok(ChipStarkProof {
        chip,
        domain_size,
        num_main_cols,
        num_aux_cols,
        main_root,
        aux_root,
        quotient_root,
        claimed_logup_sum: aux.claimed_sum,
        ood: OodEvaluations {
            main_at_z,
            main_at_gz,
            aux_at_z,
            aux_at_gz,
            quot_at_z,
        },
        openings,
        fri,
    })
}

/// Cryptographically verify a single chip STARK proof (Main AIR + AST H_zeta + In-Row LogUp + FRI).
pub fn verify_chip_stark(
    proof: &ChipStarkProof,
    zeta: Ext4,
    alpha: Ext4,
    beta: Ext4,
    fri_cfg: &FriConfig,
) -> Result<(), StarkError> {
    let n = proof.domain_size;
    if !n.is_power_of_two() || n < 8 || (proof.chip == ChipKind::ByteTable && n != 256) {
        return Err(StarkError::VerificationFailed("invalid domain size".into()));
    }
    if proof.num_main_cols != proof.chip.num_cols() {
        return Err(StarkError::VerificationFailed(
            "unexpected main column count".into(),
        ));
    }
    if proof.num_aux_cols != proof.chip.num_aux_cols() {
        return Err(StarkError::VerificationFailed(
            "unexpected aux column count".into(),
        ));
    }
    if proof.ood.main_at_z.len() != proof.num_main_cols
        || proof.ood.main_at_gz.len() != proof.num_main_cols
        || proof.ood.aux_at_z.len() != proof.num_aux_cols
        || proof.ood.aux_at_gz.len() != proof.num_aux_cols
        || proof.ood.quot_at_z.len() != NUM_QUOTIENT_CHUNKS * 4
    {
        return Err(StarkError::VerificationFailed(
            "OOD evaluation vector length mismatch".into(),
        ));
    }

    let log_n = n.trailing_zeros() as usize;
    let lde_size = n * fri_cfg.blowup;
    let log_lde = lde_size.trailing_zeros() as usize;
    let shift = BabyBear::new(GENERATOR);
    let g = BabyBear::two_adic_generator(log_n);
    let g_last = g.pow((n - 1) as u64);
    let omega_lde = BabyBear::two_adic_generator(log_lde);

    // 1. Replay Fiat-Shamir transcript identically
    let mut transcript = Transcript::new(CHIP_DOMAIN);
    transcript.absorb_u64(proof.chip as u64);
    transcript.absorb_u64(n as u64);
    transcript.absorb_ext4(zeta);
    transcript.absorb_ext4(alpha);
    transcript.absorb_ext4(beta);
    transcript.absorb_digest(&proof.main_root);
    transcript.absorb_digest(&proof.aux_root);
    transcript.absorb_ext4(proof.claimed_logup_sum);

    let lambda = transcript.challenge_ext4();
    transcript.absorb_digest(&proof.quotient_root);

    let z = transcript.challenge_ext4();
    let gz = z.mul_base(g);

    for &v in proof
        .ood
        .main_at_z
        .iter()
        .chain(&proof.ood.main_at_gz)
        .chain(&proof.ood.aux_at_z)
        .chain(&proof.ood.aux_at_gz)
        .chain(&proof.ood.quot_at_z)
    {
        transcript.absorb_ext4(v);
    }

    // 2. Verify DEEP-ALI constraint identity at OOD point `z`!
    let mut folder = ConstraintFolder::new(z, n, g_last, lambda);
    eval_chip_full_air(
        proof.chip,
        &proof.ood.main_at_z,
        &proof.ood.main_at_gz,
        &proof.ood.aux_at_z,
        &proof.ood.aux_at_gz,
        proof.claimed_logup_sum,
        zeta,
        alpha,
        beta,
        &mut folder,
    );

    // Reconstruct Q(z) = Q_0(z) + z^n Q_1(z) + z^{2n} Q_2(z)
    let x1 = Ext4::new(BabyBear::ZERO, BabyBear::ONE, BabyBear::ZERO, BabyBear::ZERO);
    let x2 = Ext4::new(BabyBear::ZERO, BabyBear::ZERO, BabyBear::ONE, BabyBear::ZERO);
    let x3 = Ext4::new(BabyBear::ZERO, BabyBear::ZERO, BabyBear::ZERO, BabyBear::ONE);
    let z_n = z.pow(n as u64);
    let mut q_reconstructed = Ext4::ZERO;
    let mut z_pow = Ext4::ONE;
    for chunk in 0..NUM_QUOTIENT_CHUNKS {
        let base = chunk * 4;
        let q_chunk = proof.ood.quot_at_z[base]
            + proof.ood.quot_at_z[base + 1] * x1
            + proof.ood.quot_at_z[base + 2] * x2
            + proof.ood.quot_at_z[base + 3] * x3;
        q_reconstructed += q_chunk * z_pow;
        z_pow *= z_n;
    }

    if folder.acc != q_reconstructed {
        return Err(StarkError::VerificationFailed(format!(
            "DEEP-ALI OOD constraint check failed for chip {:?}",
            proof.chip
        )));
    }

    // 3. Verify FRI low-degree proof on DEEP composition polynomial
    let eta = transcript.challenge_ext4();
    let verified_fri_l0 = fri_verify(&proof.fri, lde_size, shift, fri_cfg, &mut transcript)
        .ok_or_else(|| {
            StarkError::VerificationFailed(format!("FRI verification failed for {:?}", proof.chip))
        })?;

    if proof.openings.len() != verified_fri_l0.len() {
        return Err(StarkError::VerificationFailed(
            "opening count mismatch with FRI queries".into(),
        ));
    }

    // 4. Verify every query's Merkle openings & DEEP composition binding to FRI layer-0!
    for (opening, &(expected_idx, fri_l0_val)) in proof.openings.iter().zip(verified_fri_l0.iter())
    {
        if opening.query_idx != expected_idx {
            return Err(StarkError::VerificationFailed(
                "query index mismatch".into(),
            ));
        }
        if opening.main_row.len() != proof.num_main_cols
            || opening.aux_row.len() != proof.num_aux_cols
            || opening.quot_row.len() != NUM_QUOTIENT_CHUNKS * 4
        {
            return Err(StarkError::VerificationFailed(
                "opened row width mismatch".into(),
            ));
        }

        if !MerkleTree::verify(
            &proof.main_root,
            expected_idx,
            &poseidon2_hash(&opening.main_row),
            &opening.main_proof,
        ) {
            return Err(StarkError::VerificationFailed(
                "main trace Merkle proof invalid".into(),
            ));
        }
        if !MerkleTree::verify(
            &proof.aux_root,
            expected_idx,
            &poseidon2_hash(&opening.aux_row),
            &opening.aux_proof,
        ) {
            return Err(StarkError::VerificationFailed(
                "aux LogUp trace Merkle proof invalid".into(),
            ));
        }
        if !MerkleTree::verify(
            &proof.quotient_root,
            expected_idx,
            &poseidon2_hash(&opening.quot_row),
            &opening.quot_proof,
        ) {
            return Err(StarkError::VerificationFailed(
                "quotient trace Merkle proof invalid".into(),
            ));
        }

        let x = Ext4::from_base(shift * omega_lde.pow(expected_idx as u64));
        let inv_xz = (x - z).inv();
        let inv_xgz = (x - gz).inv();

        let mut acc_z = Ext4::ZERO;
        let mut acc_gz = Ext4::ZERO;
        let mut eta_pow = Ext4::ONE;

        for c in 0..proof.num_main_cols {
            let fx = Ext4::from_base(opening.main_row[c]);
            acc_z += eta_pow * (fx - proof.ood.main_at_z[c]);
            acc_gz += eta_pow * (fx - proof.ood.main_at_gz[c]);
            eta_pow *= eta;
        }
        for c in 0..proof.num_aux_cols {
            let fx = Ext4::from_base(opening.aux_row[c]);
            acc_z += eta_pow * (fx - proof.ood.aux_at_z[c]);
            acc_gz += eta_pow * (fx - proof.ood.aux_at_gz[c]);
            eta_pow *= eta;
        }
        for c in 0..(NUM_QUOTIENT_CHUNKS * 4) {
            let fx = Ext4::from_base(opening.quot_row[c]);
            acc_z += eta_pow * (fx - proof.ood.quot_at_z[c]);
            eta_pow *= eta;
        }

        let recomputed_deep = acc_z * inv_xz + acc_gz * inv_xgz;
        if recomputed_deep != fri_l0_val {
            return Err(StarkError::VerificationFailed(format!(
                "DEEP composition mismatch at query idx {expected_idx} for {:?}",
                proof.chip
            )));
        }
    }

    Ok(())
}
