use crate::merkle::MerkleProof;
#[cfg(feature = "prover")]
use crate::merkle::MerkleTree;
#[cfg(feature = "prover")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
#[cfg(feature = "prover")]
use zkhol_backend::{ComputeBackend, engine::FriInput};
use zkhol_field::{BabyBear, Digest, Ext4, Transcript, poseidon2::Observer};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FriConfig {
    pub blowup: usize,
    pub num_queries: usize,
    /// Bind all trace, lookup, quotient and FRI masks to the transcript.
    pub zero_knowledge: bool,
}

impl FriConfig {
    /// Apply the minimum height to a row count. The caller rounds up to a power of two.
    ///
    /// # Panics
    /// Panics for an unsupported configuration.
    pub fn trace_rows(&self, rows: usize) -> usize {
        assert!(self.supported());
        // Main and next-row values at q coset points, two quartic OOD
        // evaluations, and eight extra coefficients for hidden leaves.
        rows.max(if self.zero_knowledge {
            (4 * self.mask_width()).next_power_of_two()
        } else {
            8
        })
    }

    pub(crate) fn mask_width(&self) -> usize {
        2 * self.num_queries + 16
    }

    pub(crate) fn absorb(&self, transcript: &mut Transcript<impl Observer>) {
        transcript.absorb_u64(self.blowup as u64);
        transcript.absorb_u64(self.num_queries as u64);
        transcript.absorb_u64(self.zero_knowledge as u64);
    }

    /// With masking, fold a bound of 5n/4 to five coefficients on 16 points.
    pub fn tail(&self) -> (usize, usize) {
        if self.zero_knowledge { (16, 5) } else { (4, 1) }
    }

    /// Wire format limits, not an application security policy.
    pub fn supported(&self) -> bool {
        self.blowup == 4 && (1..=256).contains(&self.num_queries)
    }
}

impl Default for FriConfig {
    fn default() -> Self {
        Self {
            blowup: 4,
            num_queries: 24,
            zero_knowledge: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriLayer {
    /// One pair per distinct position in the first half, in increasing order.
    pub pairs: Vec<[Ext4; 2]>,
    pub proof: MerkleProof,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriProof {
    pub layer_roots: Vec<Digest>,
    /// Coefficients of the final folded polynomial in ascending order.
    pub final_coeffs: Vec<Ext4>,
    pub layers: Vec<FriLayer>,
}

pub(crate) fn layer_indices(queries: &[usize], half: usize) -> Vec<usize> {
    let mut positions = Vec::with_capacity(2 * queries.len());
    positions.extend(queries.iter().map(|i| i % half));
    positions.sort_unstable();
    positions.dedup();
    positions.extend_from_within(..);
    let count = positions.len() / 2;
    for i in &mut positions[count..] {
        *i += half;
    }
    positions
}

/// Prove the configured degree bound over the shifted evaluation domain.
#[cfg(feature = "prover")]
pub fn fri_prove(
    evals: Vec<Ext4>,
    shift: BabyBear,
    cfg: &FriConfig,
    transcript: &mut Transcript,
    backend: &dyn ComputeBackend,
) -> (FriProof, Vec<usize>) {
    let m0 = evals.len();
    assert!(m0.is_power_of_two());
    assert!(cfg.supported() && m0 > cfg.tail().0);
    try_prefix(FriInput::Host(&evals), shift, cfg, transcript, backend)
        .unwrap_or_else(|| prove_layers(evals, shift, cfg, transcript, backend, m0))
}

#[cfg(feature = "prover")]
pub(crate) fn try_prefix(
    input: FriInput<'_>,
    shift: BabyBear,
    cfg: &FriConfig,
    transcript: &mut Transcript,
    backend: &dyn ComputeBackend,
) -> Option<(FriProof, Vec<usize>)> {
    let m0 = match input {
        FriInput::Host(evals) => evals.len(),
        FriInput::Resident(_, _, b) => b.points.len(),
    };
    if !cfg.supported() {
        return None;
    }
    let mut tail = None;
    let prefix = backend.try_fri_from(
        input,
        shift,
        transcript,
        cfg.num_queries,
        &mut |small, shift, trial| {
            let (proof, indices) =
                prove_layers(small, shift, cfg, trial, &zkhol_backend::CpuSimdBackend, m0);
            tail = Some((proof, indices.clone()));
            indices
        },
    )?;
    let (mut proof, indices) = tail.expect("resident FRI requires a completed CPU tail");
    let layers = unpack_prefix(m0, &indices, &prefix);
    proof.layers.splice(0..0, layers);
    proof.layer_roots.splice(0..0, prefix.roots);
    Some((proof, indices))
}

#[cfg(feature = "prover")]
fn unpack_prefix(
    m0: usize,
    indices: &[usize],
    prefix: &zkhol_backend::engine::FriPrefix,
) -> Vec<FriLayer> {
    // CUDA returns one full path per sample. Extract only the missing
    // subtrees, in the same order as a direct host opening.
    let pitch = prefix.openings.len() / indices.len();
    let mut offset = 0;
    let mut layers = Vec::with_capacity(prefix.roots.len());
    for r in 0..prefix.roots.len() {
        let n = m0 >> r;
        let depth = n.ilog2() as usize;
        let positions = layer_indices(indices, n / 2);
        let count = positions.len() / 2;
        let mut slots = vec![0; count];
        for (q, idx) in indices.iter().enumerate() {
            let i = positions[..count].binary_search(&(idx % (n / 2))).unwrap();
            slots[i] = q * pitch + offset;
        }
        let pairs = slots
            .iter()
            .map(|&slot| {
                let pair = prefix.openings[slot];
                [
                    Ext4(pair[..4].try_into().unwrap()),
                    Ext4(pair[4..].try_into().unwrap()),
                ]
            })
            .collect();
        let path = MerkleProof::collect(n, &positions, |i, level| {
            prefix.openings[slots[i % count] + 1 + (i / count) * depth + level]
        });
        layers.push(FriLayer { pairs, proof: path });
        offset += 1 + 2 * depth;
    }
    debug_assert_eq!(pitch, offset);
    layers
}

// A tail proof samples in the original domain. Reduction modulo each half
// maps those indices to the same positions as folding the preceding layers.
#[cfg(feature = "prover")]
fn prove_layers(
    evals: Vec<Ext4>,
    shift: BabyBear,
    cfg: &FriConfig,
    transcript: &mut Transcript,
    backend: &dyn ComputeBackend,
    m0: usize,
) -> (FriProof, Vec<usize>) {
    let (tail, width) = cfg.tail();
    let num_rounds = (evals.len() / tail).ilog2() as usize;

    let inv_two = BabyBear::TWO.inv();

    let mut layers: Vec<Vec<Ext4>> = Vec::with_capacity(num_rounds + 1);
    let mut trees: Vec<MerkleTree> = Vec::with_capacity(num_rounds);
    let mut layer_roots: Vec<Digest> = Vec::with_capacity(num_rounds);

    let mut cur = evals;
    let mut cur_shift = shift;

    for _ in 0..num_rounds {
        let tree = MerkleTree {
            num_leaves: cur.len(),
            nodes: backend.commit_ext4(&cur),
        };
        let root = tree.root();
        transcript.absorb_digest(&root);
        let gamma = transcript.challenge_ext4();

        layer_roots.push(root);
        trees.push(tree);

        let m = cur.len();
        let half = m >> 1;
        let log_m = m.trailing_zeros() as usize;
        let omega = BabyBear::two_adic_generator(log_m);

        // Consecutive inverse points form a geometric progression.
        let base_inv_x = cur_shift.inv() * inv_two;
        let step = omega.inv();
        if let Some(next) = backend.try_fold(&cur, gamma, base_inv_x, step) {
            layers.push(cur);
            cur = next;
            cur_shift = cur_shift.square();
            continue;
        }
        let mut next = vec![Ext4::ZERO; half];
        if half >= 2048 {
            const CHUNK: usize = 512;
            let (left, right) = cur.split_at(half);
            next.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(chunk_idx, dst)| {
                    let start = chunk_idx * CHUNK;
                    let len = dst.len();
                    let mut inv_x = base_inv_x * step.pow(start as u64);
                    for (out, (&pos, &neg)) in dst.iter_mut().zip(
                        left[start..start + len]
                            .iter()
                            .zip(&right[start..start + len]),
                    ) {
                        let even = (pos + neg).mul_base(inv_two);
                        let odd = (pos - neg).mul_base(inv_x);
                        *out = even + gamma * odd;
                        inv_x *= step;
                    }
                });
        } else {
            let mut inv_x = base_inv_x;
            for (out, (&pos, &neg)) in next.iter_mut().zip(cur[..half].iter().zip(&cur[half..])) {
                let even = (pos + neg).mul_base(inv_two);
                let odd = (pos - neg).mul_base(inv_x);
                *out = even + gamma * odd;
                inv_x *= step;
            }
        }

        layers.push(cur);
        cur = next;
        cur_shift = cur_shift.square();
    }

    // Invert the final coset DFT. Only the coefficients below the bound
    // belong in the proof. The verifier checks the polynomial at each query.
    let mut final_coeffs = Vec::with_capacity(width);
    if width == 1 {
        final_coeffs.push(cur[0]);
    } else {
        let omega_inv = BabyBear::two_adic_generator(tail.ilog2() as usize).inv();
        let scale = BabyBear::new(tail as u32).inv();
        for k in 0..width {
            let step = omega_inv.pow(k as u64);
            let sum = cur
                .iter()
                .rev()
                .fold(Ext4::ZERO, |acc, &v| acc.mul_base(step) + v);
            final_coeffs.push(sum.mul_base(scale * cur_shift.inv().pow(k as u64)));
        }
    }
    for &v in &final_coeffs {
        transcript.absorb_ext4(v);
    }

    let query_indices: Vec<_> = (0..cfg.num_queries)
        .map(|_| transcript.challenge_index(m0))
        .collect();
    let layers = layers
        .into_iter()
        .zip(trees)
        .map(|(values, tree)| {
            let half = values.len() / 2;
            let indices = layer_indices(&query_indices, half);
            let pairs = indices[..indices.len() / 2]
                .iter()
                .map(|&i| [values[i], values[i + half]])
                .collect();
            FriLayer {
                pairs,
                proof: tree.open_many(&indices),
            }
        })
        .collect();

    (
        FriProof {
            layer_roots,
            final_coeffs,
            layers,
        },
        query_indices,
    )
}

/// FRI verifier: verifies all Merkle openings, folding relations, and final polynomial.
/// Also returns the verified `(query_idx, layer0_val_at_query_idx)` pairs so the STARK verifier
/// can bind them directly to the DEEP composition openings!
pub fn fri_verify(
    proof: &FriProof,
    domain_size: usize,
    shift: BabyBear,
    cfg: &FriConfig,
    transcript: &mut Transcript<impl Observer>,
) -> Option<Vec<(usize, Ext4)>> {
    let (tail, width) = cfg.tail();
    if !cfg.supported()
        || !domain_size.is_power_of_two()
        || domain_size <= tail
        || domain_size > 1 << 27
        || proof.final_coeffs.len() != width
    {
        return None;
    }
    let num_rounds = (domain_size / tail).ilog2() as usize;
    if proof.layer_roots.len() != num_rounds || proof.layers.len() != num_rounds {
        return None;
    }

    let inv_two = BabyBear::TWO.inv();
    let mut gammas = Vec::with_capacity(num_rounds);
    for root in &proof.layer_roots {
        transcript.absorb_digest(root);
        gammas.push(transcript.challenge_ext4());
    }
    for &v in &proof.final_coeffs {
        transcript.absorb_ext4(v);
    }

    let queries: Vec<_> = (0..cfg.num_queries)
        .map(|_| transcript.challenge_index(domain_size))
        .collect();
    let mut verified_layer0 = Vec::with_capacity(queries.len());
    let mut expected = Vec::new();
    let mut m = domain_size;
    let mut cur_shift = shift;
    for (r, layer) in proof.layers.iter().enumerate() {
        let half = m / 2;
        let positions = layer_indices(&queries, half);
        let count = positions.len() / 2;
        let value = |i: usize| layer.pairs[i % count][i / count];
        if layer.pairs.len() != count
            || !layer.proof.verify(
                &proof.layer_roots[r],
                m,
                &positions,
                transcript.observer(),
                |i| &layer.pairs[i % count][i / count].0,
            )
        {
            return None;
        }
        if r == 0 {
            for &idx in &queries {
                verified_layer0.push((idx, value(positions.binary_search(&idx).ok()?)));
            }
        }
        for (idx, folded) in expected.drain(..) {
            if value(positions.binary_search(&idx).ok()?) != folded {
                return None;
            }
        }
        let omega = BabyBear::two_adic_generator(m.ilog2() as usize);
        for (&pos, &[left, right]) in positions.iter().zip(&layer.pairs) {
            let x = cur_shift * omega.pow(pos as u64);
            let even = (left + right).mul_base(inv_two);
            let odd = (left - right).mul_base(inv_two * x.inv());
            expected.push((pos, even + gammas[r] * odd));
        }
        cur_shift = cur_shift.square();
        m = half;
    }
    let omega = BabyBear::two_adic_generator(m.ilog2() as usize);
    for (idx, folded) in expected {
        let x = cur_shift * omega.pow(idx as u64);
        let final_val = proof
            .final_coeffs
            .iter()
            .rev()
            .fold(Ext4::ZERO, |acc, &v| acc.mul_base(x) + v);
        if folded != final_val {
            return None;
        }
    }
    Some(verified_layer0)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires an active CUDA device"]
fn cuda_resident_fri_matches_all_cpu_rounds() {
    use zkhol_backend::{CpuSimdBackend, HeterogeneousRuntime};
    let rt = HeterogeneousRuntime::auto(None).unwrap();
    let shift = BabyBear::new(31);
    let omega = BabyBear::two_adic_generator(13);
    let evals: Vec<_> = std::iter::successors(Some(shift), |&x| Some(x * omega))
        .take(8192)
        .map(|x| Ext4([x, x.square(), x.pow(137), x.pow(2047)]))
        .collect();
    for num_queries in [1, 24, 256] {
        let config = FriConfig {
            blowup: 4,
            num_queries,
            ..FriConfig::default()
        };
        let mut cpu = Transcript::new(b"resident-fri");
        let mut gpu = cpu.clone();
        let mut verifier = cpu.clone();
        let before = rt.backend.gpu_stats().resident_folds;
        let expected = fri_prove(evals.clone(), shift, &config, &mut cpu, &CpuSimdBackend);
        let actual = fri_prove(evals.clone(), shift, &config, &mut gpu, rt.backend.as_ref());
        assert!(rt.backend.gpu_stats().resident_folds > before);
        assert_eq!(cpu.challenge_ext4(), gpu.challenge_ext4());
        assert_eq!(expected.1, actual.1);
        assert!(serde_json::to_vec(&expected.0).unwrap() == serde_json::to_vec(&actual.0).unwrap());
        let opened = fri_verify(&actual.0, evals.len(), shift, &config, &mut verifier).unwrap();
        for (idx, value) in opened {
            assert_eq!(value, evals[idx]);
        }
    }
    assert_eq!(rt.backend.gpu_stats().failures, 0);
}

#[test]
#[cfg(feature = "prover")]
fn masked_degree_bound_and_shared_openings() {
    let cfg = FriConfig {
        zero_knowledge: true,
        num_queries: 256,
        ..FriConfig::default()
    };
    let shift = BabyBear::new(31);
    let size = 1024;
    let omega = BabyBear::two_adic_generator(10);
    let prove = |degree| {
        let values = std::iter::successors(Some(shift), |&x| Some(x * omega))
            .take(size)
            .map(|x| Ext4::from_base(x.pow(degree)))
            .collect();
        fri_prove(
            values,
            shift,
            &cfg,
            &mut Transcript::new(b"degree"),
            &zkhol_backend::CpuSimdBackend,
        )
        .0
    };
    let verify = |p: &FriProof| fri_verify(p, size, shift, &cfg, &mut Transcript::new(b"degree"));
    let mut proof = prove(319);
    assert_eq!(verify(&proof).unwrap().len(), cfg.num_queries);
    assert!(proof.layers.last().unwrap().pairs.len() <= 16);
    proof.layers[0]
        .proof
        .siblings
        .push(zkhol_field::ZERO_DIGEST);
    assert!(verify(&proof).is_none());
    proof.layers[0].proof.siblings.pop();
    proof.final_coeffs.pop();
    assert!(verify(&proof).is_none());
    assert!(verify(&prove(320)).is_none());
}

#[cfg(all(test, feature = "prover"))]
#[test]
fn packed_device_paths_match_host_multiproofs() {
    use zkhol_backend::{CpuSimdBackend, engine::FriPrefix};
    let queries = [17, 31, 5, 5, 33, 63, 16, 32];
    let mut prefix = FriPrefix {
        roots: Vec::new(),
        openings: Vec::new(),
    };
    let mut host = Vec::new();
    let mut packed = vec![Vec::new(); queries.len()];
    for n in [64, 32, 16] {
        let values: Vec<_> = (0..n).map(|i| Ext4::from_u32((n + i) as u32)).collect();
        let leaves: Vec<_> = values
            .iter()
            .map(|v| zkhol_field::poseidon2_hash(&v.0))
            .collect();
        let tree = MerkleTree::build(&leaves, &CpuSimdBackend);
        prefix.roots.push(tree.root());
        let indices = layer_indices(&queries, n / 2);
        let pairs = indices[..indices.len() / 2]
            .iter()
            .map(|&i| [values[i], values[i + n / 2]])
            .collect();
        host.push(FriLayer {
            pairs,
            proof: tree.open_many(&indices),
        });
        for (&q, dst) in queries.iter().zip(&mut packed) {
            let pos = q % (n / 2);
            let mut pair = zkhol_field::ZERO_DIGEST;
            pair[..4].copy_from_slice(&values[pos].0);
            pair[4..].copy_from_slice(&values[pos + n / 2].0);
            dst.push(pair);
            for i in [pos, pos + n / 2] {
                let mut j = n + i;
                while j > 1 {
                    dst.push(tree.nodes[j ^ 1]);
                    j >>= 1;
                }
            }
        }
    }
    prefix.openings = packed.into_iter().flatten().collect();
    let layers = unpack_prefix(64, &queries, &prefix);
    assert_eq!(
        serde_json::to_vec(&layers).unwrap(),
        serde_json::to_vec(&host).unwrap()
    );
}
