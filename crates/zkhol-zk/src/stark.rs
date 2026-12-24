mod hiding;
pub use hiding::HidingProof;
use hiding::Mixing;
#[cfg(feature = "prover")]
pub(crate) use hiding::prover::{Oracle, Secrets};
#[cfg(feature = "prover")]
mod coset;
#[cfg(feature = "prover")]
mod mask;
#[cfg(feature = "prover")]
pub(crate) use mask::{Mask, random_mask_seed};
#[cfg(feature = "prover")]
mod prepare;
#[cfg(feature = "prover")]
pub(crate) use prepare::{Commitment, Plans};

#[cfg(feature = "prover")]
pub(crate) enum Prepared {
    Host(Commitment),
    Device(zkhol_backend::engine::ResidentMain),
}

use crate::air::{ConstraintFolder, NUM_QUOTIENT_CHUNKS, eval_chip_full_air};
#[cfg(feature = "prover")]
use crate::fri::fri_prove;
use crate::fri::{FriConfig, FriProof, fri_verify};
use crate::merkle::MerkleProof;
#[cfg(feature = "prover")]
use crate::merkle::MerkleTree;
use crate::recursion::fri_verifier::Claim;
#[cfg(feature = "prover")]
use crate::{logup::ChipAuxTrace, recursion::layout::MainTrace};
#[cfg(feature = "prover")]
use coset::{Challenges, Coset, Deep};
#[cfg(feature = "prover")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;
#[cfg(feature = "prover")]
use zkhol_backend::ComputeBackend;
#[cfg(feature = "prover")]
use zkhol_field::ntt::evaluate_columns;
use zkhol_field::{BabyBear, Digest, Ext4, GENERATOR, Transcript, poseidon2::Observer};
#[cfg(feature = "prover")]
use zkhol_ir::AstDigestLookup;
use zkhol_ir::ChipKind;

/// Keep the interval terms separate from the shared chip AIR.
pub(crate) const RULE_WEIGHT_LOG: usize = 9;

/// The active prefix and consecutive IDs determine all intermediate rows.
pub(crate) fn rule_boundaries<T>(
    n: usize,
    len: usize,
    first: T,
    one: T,
    zero: T,
) -> impl Iterator<Item = (usize, usize, T)> {
    use zkhol_ir::proof_cols::{ACTIVE, THM_ID};
    [(THM_ID, 0, first), (ACTIVE, len - 1, one)]
        .into_iter()
        .chain((len < n).then_some((ACTIVE, len, zero)))
}

pub(crate) const CHIP_DOMAIN: &[u8] = b"zkHOL::Chip::FRI";

fn nonzero(transcript: &mut Transcript<impl Observer>) -> Result<Ext4, StarkError> {
    let v = transcript.challenge_ext4();
    if v.is_zero() {
        return Err(StarkError::VerificationFailed(
            "zero batching challenge".into(),
        ));
    }
    Ok(v)
}

fn check_points(z: Ext4, zeta: Ext4, cfg: &FriConfig) -> Result<(), StarkError> {
    // The quadratic subfield is spanned by 1 and X^2 in this basis.
    let quartic = |x: Ext4| !x.0[1].is_zero() || !x.0[3].is_zero();
    if !quartic(z) || (cfg.zero_knowledge && !quartic(zeta)) {
        return Err(StarkError::VerificationFailed(
            "invalid extension point".into(),
        ));
    }
    Ok(())
}

#[derive(Error, Debug)]
pub enum StarkError {
    #[cfg(feature = "prover")]
    #[error("resident commitment unavailable")]
    AuxUnavailable,
    #[cfg(feature = "prover")]
    #[error(transparent)]
    Budget(#[from] zkhol_store::BudgetError),
    #[cfg(feature = "prover")]
    #[error(transparent)]
    Storage(#[from] zkhol_store::SsdError),
    #[error(
        "AIR constraint violation in chip {chip:?}: quotient polynomial has non-zero high-degree terms (max coeff idx {bad_idx})"
    )]
    ConstraintViolation { chip: ChipKind, bad_idx: usize },
    #[error("STARK verification failed: {0}")]
    VerificationFailed(String),
    #[cfg(feature = "prover")]
    #[error("secure randomness failed: {0}")]
    Randomness(String),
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
    pub main_row: Vec<BabyBear>,
    pub aux_row: Vec<BabyBear>,
    pub quot_row: Vec<BabyBear>,
}

/// Complete cryptographic STARK proof for one relational SSA chip (table).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChipStarkProof<T = FriProof, P = MerkleProof> {
    pub chip: ChipKind,
    pub domain_size: usize,
    pub num_main_cols: usize,
    pub num_aux_cols: usize,
    pub main_root: Digest,
    pub aux_root: Digest,
    pub quotient_root: Digest,
    pub claimed_logup_sum: Ext4,
    pub hiding: Option<HidingProof<P>>,
    pub ood: OodEvaluations,
    /// Rows in ascending order of distinct transcript query indices.
    pub openings: Vec<StarkQueryOpening>,
    pub main_proof: P,
    pub aux_proof: P,
    pub quot_proof: P,
    pub fri: T,
}

#[cfg(feature = "prover")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamMode {
    None,
    AuxOnly,
    All,
}

/// Prove one chip's main SoA columns + in-row algebraically bound AST digests & LogUp slots
/// under global Fiat-Shamir challenges `(zeta, alpha, beta)`.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "prover")]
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
    if !fri_cfg.supported()
        || raw_main_cols.len() != chip.num_cols()
        || raw_main_cols
            .iter()
            .any(|col| col.len() != raw_main_cols[0].len())
        || raw_main_cols[0].len() > 1 << 25
    {
        return Err(StarkError::VerificationFailed(
            "invalid trace shape or configuration".into(),
        ));
    }
    let n = fri_cfg
        .trace_rows(raw_main_cols[0].len())
        .next_power_of_two();
    if chip == ChipKind::ByteTable && raw_main_cols[0].len() != 256 {
        return Err(StarkError::VerificationFailed(
            "invalid byte table height".into(),
        ));
    }
    let plans = Plans::new(n, fri_cfg);
    let slices: Vec<_> = raw_main_cols.iter().map(Vec::as_slice).collect();
    let mask_seed = fri_cfg.zero_knowledge.then(random_mask_seed).transpose()?;
    prove_prepared(
        chip,
        &MainTrace::Columns(slices),
        digests,
        zeta,
        alpha,
        beta,
        fri_cfg,
        backend,
        &plans,
        mask_seed.map(|seed| Oracle::new(&plans, Secrets::single(seed), backend)),
        None,
        None,
        true,
        StreamMode::None,
        None,
        1,
    )
}

#[cfg(feature = "prover")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_prepared(
    chip: ChipKind,
    input: &MainTrace<'_>,
    digests: &AstDigestLookup,
    zeta: Ext4,
    alpha: Ext4,
    beta: Ext4,
    fri_cfg: &FriConfig,
    backend: &dyn ComputeBackend,
    plans: &Plans,
    oracle: Option<Oracle>,
    prepared: Option<Prepared>,
    prefetched: Option<Vec<Vec<BabyBear>>>,
    parallel: bool,
    stream_mode: StreamMode,
    ssd: Option<&std::sync::Arc<zkhol_store::SsdStreamStore>>,
    stream_batch_cols: usize,
) -> Result<ChipStarkProof, StarkError> {
    let result = prove_attempt(
        chip,
        input,
        digests,
        zeta,
        alpha,
        beta,
        fri_cfg,
        backend,
        plans,
        oracle.as_ref(),
        prepared,
        prefetched,
        parallel,
        stream_mode,
        ssd,
        stream_batch_cols,
    );
    if !matches!(result, Err(StarkError::AuxUnavailable)) {
        return result;
    }
    // No chip transcript is published before the openings succeed. Release
    // the failed attempt and reconstruct from the original immutable inputs.
    if std::env::var_os("ZKHOL_PROFILE").is_some() {
        eprintln!(
            "[stage] {} resident commitment lost, retry on CPU",
            chip.name()
        );
    }
    prove_attempt(
        chip,
        input,
        digests,
        zeta,
        alpha,
        beta,
        fri_cfg,
        &zkhol_backend::CpuSimdBackend,
        plans,
        oracle.as_ref(),
        None,
        None,
        parallel,
        stream_mode,
        ssd,
        stream_batch_cols,
    )
}

#[cfg(feature = "prover")]
#[allow(clippy::too_many_arguments)]
fn prove_attempt(
    chip: ChipKind,
    input: &MainTrace<'_>,
    digests: &AstDigestLookup,
    zeta: Ext4,
    alpha: Ext4,
    beta: Ext4,
    fri_cfg: &FriConfig,
    backend: &dyn ComputeBackend,
    plans: &Plans,
    oracle: Option<&Oracle>,
    prepared: Option<Prepared>,
    prefetched: Option<Vec<Vec<BabyBear>>>,
    parallel: bool,
    stream_mode: StreamMode,
    ssd: Option<&std::sync::Arc<zkhol_store::SsdStreamStore>>,
    stream_batch_cols: usize,
) -> Result<ChipStarkProof, StarkError> {
    let mut last = std::env::var_os("ZKHOL_PROFILE").map(|_| std::time::Instant::now());
    let mut phase = |name: &str| {
        if let Some(t) = &mut last {
            let now = std::time::Instant::now();
            eprintln!(
                "[stage] {} {} {:.3} ms",
                chip.name(),
                name,
                (now - *t).as_secs_f64() * 1000.
            );
            *t = now;
        }
    };
    let num_main_cols = input.width();
    assert_eq!(num_main_cols, chip.num_cols());
    let num_aux_cols = chip.num_aux_cols();
    let domain_size = plans.n.n;
    let padded;
    let slices;
    let input = if let MainTrace::Columns(cols) = input
        && cols[0].len() < domain_size
    {
        padded = cols
            .iter()
            .map(|column| {
                let mut col = column.to_vec();
                col.resize(domain_size, BabyBear::ZERO);
                col
            })
            .collect::<Vec<_>>();
        slices = MainTrace::Columns(padded.iter().map(Vec::as_slice).collect());
        &slices
    } else {
        input
    };
    let mask_seed = oracle.map(|v| v.secret.seed);
    if mask_seed.is_some() != fri_cfg.zero_knowledge {
        return Err(StarkError::VerificationFailed(
            "inconsistent mask configuration".into(),
        ));
    }
    let blowup = fri_cfg.blowup;
    let plan_lde = &plans.lde;
    let lde_size = plan_lde.n;
    let log_n = plans.n.log_n;
    let log_lde = plan_lde.log_n;
    let shift = BabyBear::new(GENERATOR);
    let ssd_main = match stream_mode {
        StreamMode::All => ssd,
        StreamMode::None | StreamMode::AuxOnly => None,
    };
    let ssd_aux = match stream_mode {
        StreamMode::None => None,
        StreamMode::AuxOnly | StreamMode::All => ssd,
    };
    let ssd_quot = match stream_mode {
        StreamMode::All => ssd,
        StreamMode::None | StreamMode::AuxOnly => None,
    };
    let mut main = match prepared {
        Some(data) => data,
        None => Prepared::Host(plans.commit_main(
            input,
            mask_seed.filter(|_| chip != ChipKind::VerifierCode),
            backend,
            ssd_main,
            stream_batch_cols,
        )?),
    };
    let (main_root, device_main, main_coeffs) = match &mut main {
        Prepared::Host(data) => (data.tree.root(), None, std::mem::take(&mut data.coeffs)),
        Prepared::Device(data) => (data.root, Some(&*data), Vec::new()),
    };

    // Chip Fiat-Shamir transcript bound to chip id, domain size, (zeta, alpha, beta), and main_root
    let mut transcript = Transcript::new(CHIP_DOMAIN);
    fri_cfg.absorb(&mut transcript);
    transcript.absorb_u64(chip as u64);
    transcript.absorb_u64(domain_size as u64);
    transcript.absorb_ext4(zeta);
    transcript.absorb_ext4(alpha);
    transcript.absorb_ext4(beta);
    transcript.absorb_digest(&main_root);
    if let Some(mask) = oracle {
        transcript.absorb_digest(&mask.tree.root());
    }

    phase("main");
    // 2. Build in-row algebraically bound Aux trace (AST digests + LogUp slot quotients + phi)
    enum Aux {
        Host(prepare::Matrix, MerkleTree),
        Device(zkhol_backend::engine::ResidentAux),
    }
    let mut prefetched = prefetched;
    let fused = if let MainTrace::Columns(main_cols) = input
        && stream_mode == StreamMode::None
        && domain_size >= 2048
        && backend.gpu_available(domain_size)
    {
        let columns =
            prefetched.get_or_insert_with(|| ChipAuxTrace::gather(chip, main_cols, digests));
        let masks = mask_seed.map(|seed| {
            Mask {
                seed,
                auxiliary: true,
            }
            .matrix(domain_size, num_aux_cols)
        });
        backend.try_logup_commit(
            device_main,
            &zkhol_backend::engine::LogupBatch {
                chip,
                main: main_cols,
                digests: columns,
                alpha,
                beta,
            },
            &plans.n,
            plan_lde,
            &plans.powers,
            masks.as_deref(),
        )
    } else {
        None
    };
    let (aux_coeffs, aux_data, aux_root, claimed_sum) = if let Some((resident, sum)) = fused {
        drop(prefetched);
        let root = resident.root;
        phase("logup_commit");
        (Vec::new(), Aux::Device(resident), root, sum)
    } else {
        if device_main.is_some() {
            return Err(StarkError::AuxUnavailable);
        }
        let aux = match input {
            MainTrace::Columns(main_cols) => ChipAuxTrace::from_slices(
                chip, main_cols, digests, alpha, beta, backend, parallel, prefetched,
            ),
            MainTrace::Split(rows) => ChipAuxTrace::from_segments(
                rows,
                domain_size,
                digests,
                alpha,
                beta,
                backend,
                parallel,
            )?,
        };
        phase("logup");
        assert_eq!(aux.cols.len(), num_aux_cols);
        let Commitment { coeffs, lde, tree } =
            plans.commit(aux.cols, mask_seed, backend, ssd_aux, stream_batch_cols)?;
        let root = tree.root();
        phase("aux_commit");
        (coeffs, Aux::Host(lde, tree), root, aux.claimed_sum)
    };

    transcript.absorb_digest(&aux_root);
    let public_sum = claimed_sum + oracle.map_or(Ext4::ZERO, |mask| mask.offset);
    transcript.absorb_ext4(public_sum);

    // 3. Constraint batching challenge `lambda` and quotient evaluation over coset D
    let lambda = nonzero(&mut transcript)?;
    let g = BabyBear::two_adic_generator(log_n);
    let g_last = g.pow((domain_size - 1) as u64);
    let omega_lde = BabyBear::two_adic_generator(log_lde);

    let challenges = Challenges {
        claimed_sum,
        zeta,
        alpha,
        beta,
        lambda,
    };
    // Keep one arithmetic implementation for resident and tiled matrices.
    enum Quotient {
        Host(prepare::Matrix, MerkleTree),
        Device(zkhol_backend::engine::ResidentQuotient),
    }
    struct Composition<'a> {
        quotient: &'a Quotient,
        z: Ext4,
        gz: Ext4,
        eta: Ext4,
        at_z: &'a [Ext4],
        at_gz: &'a [Ext4],
    }
    let lease = match (&main, &aux_data) {
        (
            Prepared::Host(Commitment {
                lde: prepare::Matrix::Memory(main),
                ..
            }),
            Aux::Host(prepare::Matrix::Memory(aux), _),
        ) if backend.gpu_available(domain_size) => Some(zkhol_backend::TraceLease::new(main, aux)),
        _ => None,
    };
    // Reuse the same coset points for AIR and DEEP on the resident path.
    let device_points: Vec<_> = if matches!(aux_data, Aux::Device(_)) {
        zkhol_field::ntt::geometric(shift, omega_lde, lde_size)
    } else {
        Vec::new()
    };
    let traverse = |deep: Option<Composition<'_>>| -> Result<Vec<Ext4>, StarkError> {
        let aux_lde = match &aux_data {
            Aux::Host(lde, _) => lde,
            Aux::Device(_) => return Err(StarkError::AuxUnavailable),
        };
        let Prepared::Host(Commitment { lde: main_lde, .. }) = &main else {
            return Err(StarkError::AuxUnavailable);
        };
        let mut stride = main_lde.stride(lde_size).min(aux_lde.stride(lde_size));
        let host_quotient = match deep.as_ref().map(|d| d.quotient) {
            Some(Quotient::Host(lde, _)) => {
                stride = stride.min(lde.stride(lde_size));
                Some(lde)
            }
            Some(Quotient::Device(_)) => return Err(StarkError::AuxUnavailable),
            None => None,
        };
        let mut out = Vec::new();
        for start in (0..lde_size).step_by(stride) {
            // Full-domain windows wrap in place. Only partial windows need
            // extra rows, including when main is resident and aux is on SSD.
            let halo = if deep.is_none() && stride < lde_size {
                blowup
            } else {
                0
            };
            let main = main_lde.window(start, stride, halo)?;
            let aux = aux_lde.window(start, stride, halo)?;
            let main_slices = main.as_slices();
            let aux_slices = aux.as_slices();
            let first = shift * omega_lde.pow(start as u64);
            let coset = Coset {
                lease: lease.as_ref(),
                chip,
                main: &main_slices,
                aux: &aux_slices,
                domain_size,
                blowup,
                g_last,
                points: zkhol_field::ntt::geometric(first, omega_lde, stride),
            };
            let tile = if let (Some(d), Some(lde)) = (&deep, host_quotient) {
                let quotient = lde.window(start, stride, 0)?;
                let quot_slices = quotient.as_slices();
                coset.deep(
                    &Deep {
                        quotient: &quot_slices,
                        z: d.z,
                        gz: d.gz,
                        eta: d.eta,
                        at_z: d.at_z,
                        at_gz: d.at_gz,
                    },
                    backend,
                )
            } else {
                coset.quotient(&challenges, backend)
            };
            if stride == lde_size {
                return Ok(tile);
            }
            if start == 0 {
                out.reserve_exact(lde_size);
            }
            out.extend(tile);
        }
        Ok(out)
    };
    let quot_evals_ext4 = if matches!(aux_data, Aux::Host(..)) {
        let evals = traverse(None)?;
        phase("air");
        evals
    } else {
        Vec::new()
    };
    // 4. Interpolate quotient Q(X) on coset D -> verify degree < 3*N -> split into 3 degree-<N chunks
    let inv_shift = shift.inv();
    let inv_shift_powers: Vec<BabyBear> =
        zkhol_field::ntt::geometric(BabyBear::ONE, inv_shift, lde_size);
    let mut quot_chunk_coeffs: Vec<Vec<BabyBear>> =
        (0..NUM_QUOTIENT_CHUNKS * 4).map(|_| Vec::new()).collect();
    let interp_coord = |coord: usize| {
        let mut buf: Vec<BabyBear> = quot_evals_ext4.iter().map(|e| e.0[coord]).collect();
        if parallel && lde_size >= 1024 {
            plan_lde.inverse_column(&mut buf);
        } else {
            plan_lde.inverse(&mut buf);
        }
        let mut scaled = vec![BabyBear::ZERO; lde_size];
        zkhol_field::simd::mul_slice(&mut scaled, &buf, &inv_shift_powers);
        scaled
    };
    // Check the same degree bound before splitting either backend's result.
    let mut split = |coord: usize, coeffs: Vec<BabyBear>| -> Result<(), StarkError> {
        for (j, value) in coeffs
            .iter()
            .enumerate()
            .skip(NUM_QUOTIENT_CHUNKS * domain_size)
        {
            if !value.is_zero() {
                return Err(StarkError::ConstraintViolation { chip, bad_idx: j });
            }
        }
        for chunk in 0..NUM_QUOTIENT_CHUNKS {
            let start = chunk * domain_size;
            quot_chunk_coeffs[chunk * 4 + coord] = coeffs[start..start + domain_size].to_vec();
        }
        Ok(())
    };
    let mut resident_quotient = None;
    let interpolated = if let Aux::Device(resident) = &aux_data {
        let window;
        let columns = match &main {
            Prepared::Host(data) => {
                window = data.lde.window(0, lde_size, 0)?;
                window.as_slices()
            }
            Prepared::Device(_) => Vec::new(),
        };
        let batch = zkhol_backend::AirBatch {
            lease: None,
            chip,
            main: &columns,
            aux: &[],
            points: &device_points,
            domain_size,
            blowup,
            g_last,
            challenges: &challenges,
        };
        if oracle.is_none()
            && plans.rule_range.is_none()
            && let Some(result) = backend.try_air_commit(
                resident,
                &batch,
                plan_lde,
                &inv_shift_powers,
                &plans.powers[..domain_size],
            )
        {
            resident_quotient =
                Some(result.map_err(|bad_idx| StarkError::ConstraintViolation { chip, bad_idx })?);
            phase("air_interpolate_commit");
            None
        } else {
            let coefficients = backend
                .try_air_coefficients(resident, &batch, plan_lde, &inv_shift_powers)
                .ok_or(StarkError::AuxUnavailable)?;
            phase("air_interpolate");
            Some(coefficients)
        }
    } else {
        backend
            .try_interpolate(&quot_evals_ext4, plan_lde, &inv_shift_powers)
            .or_else(|| {
                (parallel && lde_size >= 1024 && stream_mode == StreamMode::None)
                    .then(|| (0..4).into_par_iter().map(interp_coord).collect())
            })
    };
    if let Some(per_coord) = interpolated {
        for (coord, coeffs) in per_coord.into_iter().enumerate() {
            split(coord, coeffs)?;
        }
    } else if resident_quotient.is_none() {
        for coord in 0..4 {
            split(coord, interp_coord(coord))?;
        }
    }
    drop(inv_shift_powers);
    drop(quot_evals_ext4);

    if let Some((start, len)) = plans.rule_range {
        // Bind the ordered rule interval with three boundary quotients.
        // The first 512 powers are reserved for the shared chip AIR.
        if chip != ChipKind::ProofRuleTable
            || main_coeffs.is_empty()
            || len == 0
            || len > domain_size
        {
            return Err(StarkError::VerificationFailed(
                "invalid rule interval".into(),
            ));
        }
        let mut weight = lambda.pow(1 << RULE_WEIGHT_LOG);
        let first = BabyBear::from(start + 1);
        for (column, row, expected) in
            rule_boundaries(domain_size, len, first, BabyBear::ONE, BabyBear::ZERO)
        {
            let x = g.pow(row as u64);
            let coeffs = &main_coeffs[column];
            let mut carry = BabyBear::ZERO;
            for i in (1..coeffs.len()).rev() {
                carry = carry * x + coeffs[i];
                for (j, v) in weight.mul_base(carry).0.into_iter().enumerate() {
                    quot_chunk_coeffs[4 * ((i - 1) / domain_size) + j][(i - 1) % domain_size] += v;
                }
            }
            if carry * x + coeffs[0] != expected {
                return Err(StarkError::VerificationFailed(
                    "incorrect rule boundary".into(),
                ));
            }
            weight *= lambda;
        }
    }
    if let Some(mask) = oracle {
        mask.blind_quotient(&mut quot_chunk_coeffs, g_last);
    }
    let (quot_chunk_coeffs, quotient, quotient_root) = if let Some(q) = resident_quotient {
        let root = q.root;
        (None, Quotient::Device(q), root)
    } else if let Aux::Device(aux) = &aux_data
        && let Some(q) =
            backend.try_commit_quotient(aux, &quot_chunk_coeffs, plan_lde, &plans.powers)
    {
        let root = q.root;
        (Some(quot_chunk_coeffs), Quotient::Device(q), root)
    } else {
        let Commitment { coeffs, lde, tree } =
            plans.encode(quot_chunk_coeffs, backend, ssd_quot, stream_batch_cols)?;
        let root = tree.root();
        (Some(coeffs), Quotient::Host(lde, tree), root)
    };

    transcript.absorb_digest(&quotient_root);

    phase("quotient");
    // 5. Out-of-domain point `z ∈ F_{p^4}` and exact polynomial openings at `z` and `g * z`
    let z = transcript.challenge_ext4();
    check_points(z, zeta, fri_cfg)?;
    let gz = z.mul_base(g);

    let parallel = parallel && domain_size >= 256;
    let evaluate_pair = |cols: &[Vec<BabyBear>]| {
        backend.try_evaluate_pair(cols, [z, gz]).unwrap_or_else(|| {
            (
                evaluate_columns(cols, z, parallel),
                evaluate_columns(cols, gz, parallel),
            )
        })
    };
    let (main_at_z, main_at_gz) = match &main {
        Prepared::Host(_) => evaluate_pair(&main_coeffs),
        Prepared::Device(data) => backend
            .try_evaluate_main(data, [z, gz])
            .ok_or(StarkError::AuxUnavailable)?,
    };
    drop(main_coeffs);
    let (aux_at_z, aux_at_gz) = match &aux_data {
        Aux::Host(..) => evaluate_pair(&aux_coeffs),
        Aux::Device(resident) => backend
            .try_evaluate_aux(resident, [z, gz])
            .ok_or(StarkError::AuxUnavailable)?,
    };
    drop(aux_coeffs);
    let quot_at_z = match (&quotient, &quot_chunk_coeffs) {
        (_, Some(coeffs)) => backend
            .try_evaluate(coeffs, z)
            .unwrap_or_else(|| evaluate_columns(coeffs, z, parallel)),
        (Quotient::Device(q), None) => backend
            .try_evaluate_quotient(q, z)
            .ok_or(StarkError::AuxUnavailable)?,
        (Quotient::Host(..), None) => unreachable!(),
    };
    drop(quot_chunk_coeffs);

    for &v in main_at_z
        .iter()
        .chain(&main_at_gz)
        .chain(&aux_at_z)
        .chain(&aux_at_gz)
        .chain(&quot_at_z)
    {
        transcript.absorb_ext4(v);
    }

    let shared = zeta.mul_base(g_last);
    let mut hiding = oracle.map(|mask| mask.claims(z, shared));
    if let Some(claims) = &hiding {
        claims.absorb(&mut transcript);
    }
    phase("ood");
    // 6. DEEP composition polynomial D(X) over coset D
    let eta = nonzero(&mut transcript)?;
    let d = Composition {
        quotient: &quotient,
        z,
        gz,
        eta,
        at_z: &[main_at_z.as_slice(), &aux_at_z, &quot_at_z].concat(),
        at_gz: &[main_at_gz.as_slice(), &aux_at_gz].concat(),
    };

    // 7. With all three commitments resident, DEEP writes FRI layer zero.
    // A failed trial leaves the transcript untouched for the host path.
    enum DeepOutput {
        Host(Vec<Ext4>),
        Committed(FriProof, Vec<usize>),
    }
    let mut mixing = hiding
        .as_ref()
        .map(|_| Mixing::draw(&mut transcript))
        .transpose()?;
    let output = match &aux_data {
        Aux::Host(..) => DeepOutput::Host(traverse(Some(d))?),
        Aux::Device(resident) => {
            let (weights, z_sum, gz_sum) =
                Deep::weights(d.eta, d.at_z, d.at_gz, NUM_QUOTIENT_CHUNKS * 4);
            let mut batch = zkhol_backend::DeepBatch {
                additive: None,
                lease: None,
                columns: &[],
                common: num_main_cols + num_aux_cols,
                points: &device_points,
                weights: &weights,
                z: d.z,
                gz: d.gz,
                z_sum,
                gz_sum,
            };
            match d.quotient {
                Quotient::Device(q) => {
                    // Add the hiding contribution before the GPU commits layer zero.
                    let mut additive = Vec::new();
                    if let (Some(mask), Some(claims), Some(weights)) =
                        (oracle, &hiding, mixing.take())
                    {
                        additive.resize(lde_size, Ext4::ZERO);
                        mask.mix(&mut additive, claims, &weights, z, shared);
                        batch.additive = Some(&additive);
                    }
                    if let Some((proof, indices)) = crate::fri::try_prefix(
                        zkhol_backend::engine::FriInput::Resident(resident, q, &batch),
                        shift,
                        fri_cfg,
                        &mut transcript,
                        backend,
                    ) {
                        DeepOutput::Committed(proof, indices)
                    } else {
                        DeepOutput::Host(
                            backend
                                .try_device_deep(resident, q, &batch)
                                .ok_or(StarkError::AuxUnavailable)?,
                        )
                    }
                }
                Quotient::Host(lde, _) => {
                    let window = lde.window(0, lde_size, 0)?;
                    let slices = window.as_slices();
                    batch.columns = &slices;
                    DeepOutput::Host(
                        backend
                            .try_resident_deep(resident, &batch)
                            .ok_or(StarkError::AuxUnavailable)?,
                    )
                }
            }
        }
    };
    drop(device_points);
    let (fri, mut query_indices) = match output {
        DeepOutput::Committed(proof, indices) => {
            phase("deep_fri");
            (proof, indices)
        }
        DeepOutput::Host(mut evals) => {
            if let (Some(mask), Some(claims), Some(weights)) = (oracle, &hiding, mixing) {
                mask.mix(&mut evals, claims, &weights, z, shared);
            }
            phase("deep");
            let result = fri_prove(evals, shift, fri_cfg, &mut transcript, backend);
            phase("fri");
            result
        }
    };
    // 8. Read each sampled row once, including on SSD.
    query_indices.sort_unstable();
    query_indices.dedup();
    if let (Some(mask), Some(claims)) = (oracle, &mut hiding) {
        mask.open(claims, &query_indices);
    }
    let device_rows = |rows: Vec<zkhol_backend::engine::AuxOpening>| {
        let path = MerkleProof::collect(lde_size, &query_indices, |i, level| rows[i].1[level]);
        (
            rows.into_iter().map(|(row, _)| row).collect::<Vec<_>>(),
            path,
        )
    };
    let (main_rows, main_proof) = match &main {
        Prepared::Host(data) => (
            data.lde.rows(&query_indices)?,
            data.tree.open_many(&query_indices),
        ),
        Prepared::Device(data) => device_rows(
            backend
                .try_open_main(data, &query_indices)
                .ok_or(StarkError::AuxUnavailable)?,
        ),
    };
    let (aux_rows, aux_proof) = match &aux_data {
        Aux::Host(lde, tree) => (lde.rows(&query_indices)?, tree.open_many(&query_indices)),
        Aux::Device(resident) => device_rows(
            backend
                .try_open_aux(resident, &query_indices)
                .ok_or(StarkError::AuxUnavailable)?,
        ),
    };
    let (quot_rows, quot_proof) = match &quotient {
        Quotient::Host(lde, tree) => (lde.rows(&query_indices)?, tree.open_many(&query_indices)),
        Quotient::Device(q) => device_rows(
            backend
                .try_open_quotient(q, &query_indices)
                .ok_or(StarkError::AuxUnavailable)?,
        ),
    };
    let openings = main_rows
        .into_iter()
        .zip(aux_rows)
        .zip(quot_rows)
        .map(|((main_row, aux_row), quot_row)| StarkQueryOpening {
            main_row,
            aux_row,
            quot_row,
        })
        .collect();

    phase("opening");
    Ok(ChipStarkProof {
        chip,
        domain_size,
        num_main_cols,
        num_aux_cols,
        main_root,
        aux_root,
        quotient_root,
        claimed_logup_sum: public_sum,
        hiding,
        ood: OodEvaluations {
            main_at_z,
            main_at_gz,
            aux_at_z,
            aux_at_gz,
            quot_at_z,
        },
        openings,
        main_proof,
        aux_proof,
        quot_proof,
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
    verify_chip_observed(proof, [zeta, alpha, beta], fri_cfg, &mut ()).map(drop)
}

/// Public challenges that the recursive transcript must reproduce.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ChipDraws {
    pub lambda: Ext4,
    pub z: Ext4,
    pub eta: Ext4,
    pub hiding: Option<[Ext4; 2]>,
}

impl<T, P> ChipStarkProof<T, P> {
    pub(crate) fn check_shape(&self, fri_cfg: &FriConfig) -> Result<(), StarkError> {
        let n = self.domain_size;
        if !fri_cfg.supported()
            || self.hiding.is_some() != fri_cfg.zero_knowledge
            || !n.is_power_of_two()
            || !(fri_cfg.trace_rows(0)..=(1 << 25)).contains(&n)
            || (self.chip == ChipKind::ByteTable && n != fri_cfg.trace_rows(256))
        {
            return Err(StarkError::VerificationFailed("invalid domain size".into()));
        }
        if self.num_main_cols != self.chip.num_cols() {
            return Err(StarkError::VerificationFailed(
                "unexpected main column count".into(),
            ));
        }
        if self.num_aux_cols != self.chip.num_aux_cols() {
            return Err(StarkError::VerificationFailed(
                "unexpected aux column count".into(),
            ));
        }
        if self.ood.main_at_z.len() != self.num_main_cols
            || self.ood.main_at_gz.len() != self.num_main_cols
            || self.ood.aux_at_z.len() != self.num_aux_cols
            || self.ood.aux_at_gz.len() != self.num_aux_cols
            || self.ood.quot_at_z.len() != NUM_QUOTIENT_CHUNKS * 4
        {
            return Err(StarkError::VerificationFailed(
                "OOD evaluation vector length mismatch".into(),
            ));
        }

        Ok(())
    }

    // Each integer here is below 2^30 after shape validation. The two
    // upper words of the transcript's three-word encoding are zero.
    pub(crate) fn header(
        &self,
        cfg: &FriConfig,
        global: [Ext4; 3],
    ) -> impl Iterator<Item = BabyBear> {
        [
            cfg.blowup,
            cfg.num_queries,
            cfg.zero_knowledge as usize,
            self.chip as usize,
            self.domain_size,
        ]
        .into_iter()
        .flat_map(|n| [BabyBear::from(n), BabyBear::ZERO, BabyBear::ZERO])
        .chain(global.into_iter().flat_map(|x| x.0))
        .chain(self.main_root)
        .chain(self.hiding.iter().flat_map(|h| h.root))
        .chain(self.aux_root)
        .chain(self.claimed_logup_sum.0)
    }

    pub(crate) fn evaluations(&self) -> impl Iterator<Item = Ext4> {
        self.ood
            .main_at_z
            .iter()
            .chain(&self.ood.main_at_gz)
            .chain(&self.ood.aux_at_z)
            .chain(&self.ood.aux_at_gz)
            .chain(&self.ood.quot_at_z)
            .chain(
                self.hiding
                    .iter()
                    .flat_map(|h| h.local.iter().chain(&h.shared)),
            )
            .copied()
    }

    pub(crate) fn check_ood(
        &self,
        [zeta, alpha, beta]: [Ext4; 3],
        cfg: &FriConfig,
        draws: ChipDraws,
    ) -> Result<(), StarkError> {
        let ChipDraws {
            lambda,
            z,
            eta,
            hiding,
        } = draws;
        if lambda.is_zero()
            || eta.is_zero()
            || hiding.is_some() != cfg.zero_knowledge
            || hiding.is_some_and(|pair| pair.into_iter().any(Ext4::is_zero))
        {
            return Err(StarkError::VerificationFailed(
                "invalid chip challenges".into(),
            ));
        }
        check_points(z, zeta, cfg)?;
        let n = self.domain_size;
        let g_last = BabyBear::two_adic_generator(n.ilog2() as usize).inv();
        // 2. Verify DEEP-ALI constraint identity at OOD point `z`!
        let mut folder = ConstraintFolder::new(z, n, g_last, lambda);
        eval_chip_full_air(
            self.chip,
            &self.ood.main_at_z,
            &self.ood.main_at_gz,
            &self.ood.aux_at_z,
            &self.ood.aux_at_gz,
            self.claimed_logup_sum
                - self
                    .hiding
                    .as_ref()
                    .map_or(Ext4::ZERO, HidingProof::boundary),
            zeta,
            alpha,
            beta,
            &mut folder,
        );

        // Reconstruct Q(z) = Q_0(z) + z^n Q_1(z) + z^{2n} Q_2(z)
        let x1 = Ext4::new(
            BabyBear::ZERO,
            BabyBear::ONE,
            BabyBear::ZERO,
            BabyBear::ZERO,
        );
        let x2 = Ext4::new(
            BabyBear::ZERO,
            BabyBear::ZERO,
            BabyBear::ONE,
            BabyBear::ZERO,
        );
        let x3 = Ext4::new(
            BabyBear::ZERO,
            BabyBear::ZERO,
            BabyBear::ZERO,
            BabyBear::ONE,
        );
        let z_n = z.pow(n as u64);
        let mut q_reconstructed = Ext4::ZERO;
        let mut z_pow = Ext4::ONE;
        for chunk in 0..NUM_QUOTIENT_CHUNKS {
            let base = chunk * 4;
            let q_chunk = self.ood.quot_at_z[base]
                + self.ood.quot_at_z[base + 1] * x1
                + self.ood.quot_at_z[base + 2] * x2
                + self.ood.quot_at_z[base + 3] * x3;
            q_reconstructed += q_chunk * z_pow;
            z_pow *= z_n;
        }

        if folder.acc != q_reconstructed {
            return Err(StarkError::VerificationFailed(format!(
                "DEEP-ALI OOD constraint check failed for chip {:?}",
                self.chip
            )));
        }

        Ok(())
    }
}

pub(crate) fn verify_chip_observed(
    proof: &ChipStarkProof,
    challenges: [Ext4; 3],
    fri_cfg: &FriConfig,
    observer: &mut impl Observer,
) -> Result<(Claim, ChipDraws), StarkError> {
    proof.check_shape(fri_cfg)?;
    let n = proof.domain_size;
    let lde_size = n * fri_cfg.blowup;
    let shift = BabyBear::new(GENERATOR);
    let g = BabyBear::two_adic_generator(n.ilog2() as usize);
    let omega_lde = BabyBear::two_adic_generator(lde_size.ilog2() as usize);
    let mut transcript = Transcript::with_observer(CHIP_DOMAIN, &mut *observer);
    for word in proof.header(fri_cfg, challenges) {
        transcript.absorb_base(word);
    }
    let lambda = nonzero(&mut transcript)?;
    transcript.absorb_digest(&proof.quotient_root);
    let z = transcript.challenge_ext4();
    let gz = z.mul_base(g);
    for v in proof.evaluations() {
        transcript.absorb_ext4(v);
    }
    let shared = challenges[0].mul_base(g.inv());
    let eta = nonzero(&mut transcript)?;
    let mixing = proof
        .hiding
        .as_ref()
        .map(|_| Mixing::draw(&mut transcript))
        .transpose()?;
    let draws = ChipDraws {
        lambda,
        z,
        eta,
        hiding: mixing.as_ref().map(Mixing::challenges),
    };
    proof.check_ood(challenges, fri_cfg, draws)?;
    let fri_state = transcript.aligned_state().ok_or_else(|| {
        StarkError::VerificationFailed("incomplete transcript block before FRI".into())
    })?;
    let expected =
        fri_verify(&proof.fri, lde_size, shift, fri_cfg, &mut transcript).ok_or_else(|| {
            StarkError::VerificationFailed(format!("FRI verification failed for {:?}", proof.chip))
        })?;
    let ordered: Vec<_> = expected.iter().map(|&(i, _)| i).collect();
    let mut indices = ordered.clone();
    indices.sort_unstable();
    indices.dedup();
    if proof.openings.len() != indices.len() {
        return Err(StarkError::VerificationFailed(
            "opening count mismatch with FRI queries".into(),
        ));
    }

    // 4. Authenticate the distinct rows and bind them to the DEEP values.
    if proof.openings.iter().any(|row| {
        row.main_row.len() != proof.num_main_cols
            || row.aux_row.len() != proof.num_aux_cols
            || row.quot_row.len() != NUM_QUOTIENT_CHUNKS * 4
    }) {
        return Err(StarkError::VerificationFailed(
            "opened row width mismatch".into(),
        ));
    }
    if proof
        .hiding
        .as_ref()
        .is_some_and(|h| h.rows.len() != indices.len())
    {
        return Err(StarkError::VerificationFailed(
            "hiding opening count mismatch".into(),
        ));
    }
    if !proof
        .main_proof
        .verify(&proof.main_root, lde_size, &indices, observer, |i| {
            &proof.openings[i].main_row
        })
        || !proof
            .aux_proof
            .verify(&proof.aux_root, lde_size, &indices, observer, |i| {
                &proof.openings[i].aux_row
            })
        || !proof
            .quot_proof
            .verify(&proof.quotient_root, lde_size, &indices, observer, |i| {
                &proof.openings[i].quot_row
            })
    {
        return Err(StarkError::VerificationFailed(
            "invalid table Merkle multiproof".into(),
        ));
    }
    if proof
        .hiding
        .as_ref()
        .is_some_and(|h| !h.authenticate(lde_size, &indices, observer))
    {
        return Err(StarkError::VerificationFailed(
            "invalid hiding oracle multiproof".into(),
        ));
    }

    let mut values = Vec::with_capacity(indices.len());
    for (slot, (opening, &expected_idx)) in proof.openings.iter().zip(&indices).enumerate() {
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

        let mut recomputed_deep = acc_z * inv_xz + acc_gz * inv_xgz;
        if let (Some(h), Some(mix)) = (&proof.hiding, &mixing) {
            let inv_shared = (x - shared).try_inv().ok_or_else(|| {
                StarkError::VerificationFailed("lookup challenge on coset".into())
            })?;
            recomputed_deep += mix.apply(h, &h.rows[slot], inv_xz, inv_shared);
        }
        values.push(recomputed_deep);
    }
    // Authentication uses a sorted set. The FRI transcript binds all
    // draws, including repetitions, in the original order.
    let queries = ordered
        .into_iter()
        .map(|i| {
            let slot = indices.binary_search(&i).expect("index from the same set");
            (i, values[slot])
        })
        .collect();
    if queries != expected {
        return Err(StarkError::VerificationFailed(format!(
            "DEEP composition mismatch for {:?}",
            proof.chip
        )));
    }
    Ok((
        Claim {
            state: fri_state,
            domain_size: lde_size,
            queries,
        },
        draws,
    ))
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires an active CUDA device"]
fn cuda_spilled_proof_matches_cpu_and_rejects_bad_degree() {
    for zero_knowledge in [false, true] {
        let rt = zkhol_backend::HeterogeneousRuntime::auto(None).unwrap();
        assert_eq!(rt.backend.tier(), zkhol_backend::ComputeTier::Tier0GpuCuda);
        check_spilled_proofs(&rt, zero_knowledge);
        let stats = rt.backend.gpu_stats();
        assert_eq!(stats.air, 7);
        assert_eq!(stats.interpolations, 5);
        assert_eq!(stats.failures, 0);
    }
}

#[cfg(all(test, feature = "prover"))]
#[test]
fn masked_streaming_matches_memory_across_tile_boundaries() {
    let rt = zkhol_backend::HeterogeneousRuntime::cpu_with_budget(64 << 20).unwrap();
    check_spilled_proofs(&rt, true);
}

#[cfg(all(test, feature = "prover"))]
fn check_spilled_proofs(rt: &zkhol_backend::HeterogeneousRuntime, zero_knowledge: bool) {
    use zkhol_backend::CpuSimdBackend;
    use zkhol_field::BabyBear as F;
    let cfg = FriConfig {
        zero_knowledge,
        ..FriConfig::default()
    };
    let digests = AstDigestLookup {
        type_digests: Vec::new(),
        term_digests: Vec::new(),
        hyp_digests: Vec::new(),
    };
    let zeta = Ext4([F::new(3), F::ONE, F::ZERO, F::ZERO]);
    let alpha = Ext4::from_u32(5);
    let beta = Ext4([F::TWO, F::ONE, F::ZERO, F::ZERO]);
    let mut bytes = vec![
        vec![F::ONE; 256],
        (0..256).map(F::new).collect(),
        vec![F::TWO; 256],
    ];
    let prove = |chip, cols: &[Vec<F>], backend: &dyn ComputeBackend, mode| {
        let plans = Plans::new(cols[0].len(), &cfg);
        let slices: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        prove_prepared(
            chip,
            &MainTrace::Columns(slices),
            &digests,
            zeta,
            alpha,
            beta,
            &cfg,
            backend,
            &plans,
            zero_knowledge.then(|| Oracle::new(&plans, Secrets::single([13; 32]), backend)),
            None,
            None,
            true,
            mode,
            Some(&rt.ssd),
            2,
        )
    };
    // A 256-row byte table fits in one window. The larger equality
    // table crosses a tile boundary and wraps back to the first tile.
    let mut eq = vec![vec![F::ONE; 2048]; ChipKind::EqTable.num_cols()];
    eq[zkhol_ir::eq_cols::LHS_ID] = (0..2048).map(F::new).collect();
    for (chip, cols) in [(ChipKind::ByteTable, &bytes), (ChipKind::EqTable, &eq)] {
        let cpu = prove(chip, cols, &CpuSimdBackend, StreamMode::None).unwrap();
        for mode in [StreamMode::AuxOnly, StreamMode::All] {
            let proof = prove(chip, cols, rt.backend.as_ref(), mode).unwrap();
            verify_chip_stark(&proof, zeta, alpha, beta, &cfg).unwrap();
            assert!(serde_json::to_vec(&proof).unwrap() == serde_json::to_vec(&cpu).unwrap());
        }
    }
    assert!(rt.budget.stats().total_ssd_reads > 0);
    bytes[1][127] = F::ZERO;
    assert!(matches!(
        prove(
            ChipKind::ByteTable,
            &bytes,
            rt.backend.as_ref(),
            StreamMode::All
        ),
        Err(StarkError::ConstraintViolation { .. })
    ));
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires an active CUDA device"]
fn cuda_main_retry_matches_cpu_and_checks_high_coefficients() {
    for zero_knowledge in [false, true] {
        check_cuda_main(zero_knowledge);
    }
}

#[cfg(all(test, feature = "cuda"))]
fn check_cuda_main(zero_knowledge: bool) {
    use zkhol_backend::{ComputeTier, CpuSimdBackend, HeterogeneousRuntime};
    use zkhol_field::BabyBear as F;
    let rt = HeterogeneousRuntime::auto(None).unwrap();
    let gpu = rt.backend.as_ref();
    assert_eq!(gpu.tier(), ComputeTier::Tier0GpuCuda);
    let n = 4096;
    let chip = ChipKind::EqTable;
    let cfg = FriConfig {
        zero_knowledge,
        ..FriConfig::default()
    };
    let seed = zero_knowledge.then_some([42u8; 32]);
    let plans = Plans::new(n, &cfg);
    let digests = AstDigestLookup {
        type_digests: Vec::new(),
        term_digests: Vec::new(),
        hyp_digests: Vec::new(),
    };
    let zeta = Ext4([F::new(3), F::ONE, F::ZERO, F::ZERO]);
    let alpha = Ext4::from_u32(5);
    let beta = Ext4([F::TWO, F::ONE, F::ZERO, F::ZERO]);
    let mut cols = vec![vec![F::ONE; n]; chip.num_cols()];
    cols[zkhol_ir::eq_cols::LHS_ID] = (0..n as u32).map(F::new).collect();
    let commit = |cols: &[Vec<F>]| {
        let slot = gpu
            .plan_main(&[(chip, n)], cfg.zero_knowledge)
            .remove(0)
            .unwrap();
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        let mask = seed.map(|seed| {
            Mask {
                seed,
                auxiliary: false,
            }
            .matrix(n, chip.num_cols())
        });
        gpu.try_commit_main(
            slot,
            &input,
            &plans.n,
            &plans.lde,
            &plans.powers,
            mask.as_deref(),
        )
        .unwrap()
    };
    let prove = |cols: &[Vec<F>], backend: &dyn ComputeBackend, prepared| {
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        prove_prepared(
            chip,
            &MainTrace::Columns(input),
            &digests,
            zeta,
            alpha,
            beta,
            &cfg,
            backend,
            &plans,
            seed.map(|seed| Oracle::new(&plans, Secrets::single(seed), backend)),
            prepared,
            None,
            true,
            StreamMode::None,
            None,
            1,
        )
    };
    let cpu = prove(&cols, &CpuSimdBackend, None).unwrap();
    let stale = commit(&cols);
    let live = commit(&cols);
    for main in [stale, live] {
        let proof = prove(&cols, gpu, Some(Prepared::Device(main))).unwrap();
        verify_chip_stark(&proof, zeta, alpha, beta, &cfg).unwrap();
        assert_eq!(
            serde_json::to_vec(&proof).unwrap(),
            serde_json::to_vec(&cpu).unwrap()
        );
    }
    assert_eq!(gpu.gpu_stats().air, 1);
    assert_eq!(
        gpu.gpu_stats().resident_quotients,
        u64::from(!zero_knowledge)
    );
    assert_eq!(gpu.gpu_stats().resident_deep, 1);
    cols[zkhol_ir::eq_cols::ACTIVE][n / 2] = F::TWO;
    assert!(matches!(
        prove(&cols, gpu, Some(Prepared::Device(commit(&cols)))),
        Err(StarkError::ConstraintViolation { .. })
    ));
    assert_eq!(gpu.gpu_stats().interpolations, 2);
    assert_eq!(gpu.gpu_stats().failures, 0);
}
