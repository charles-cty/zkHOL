use crate::merkle::{MerkleProof, MerkleTree};
#[cfg(feature = "prover")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
#[cfg(feature = "prover")]
use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear, Digest, Ext4, Transcript, poseidon2_hash};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriConfig {
    pub blowup: usize,
    pub num_queries: usize,
}

impl FriConfig {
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
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriQueryRound {
    pub val: Ext4,
    pub sib_val: Ext4,
    pub val_proof: MerkleProof,
    pub sib_proof: MerkleProof,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriQueryProof {
    pub initial_idx: usize,
    pub rounds: Vec<FriQueryRound>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FriProof {
    /// Merkle roots of layers 0 .. num_rounds - 1.
    pub layer_roots: Vec<Digest>,
    /// Final degree-0 constant polynomial value after `log_n` foldings.
    pub final_constant: Ext4,
    /// Query openings verified across every folding layer.
    pub queries: Vec<FriQueryProof>,
}

#[inline]
fn hash_ext4(v: Ext4) -> Digest {
    poseidon2_hash(&v.0)
}

/// FRI prover: proves `evals` (on coset `shift * <omega_{n*blowup}>`) is the evaluation of a
/// polynomial over `F_{p^4}` of degree `< n` (where `n = evals.len() / blowup`).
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
    assert!(cfg.blowup.is_power_of_two());
    assert!(m0 >= cfg.blowup);
    let n = m0 / cfg.blowup;
    let num_rounds = n.trailing_zeros() as usize;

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
                    for (out, (&pos, &neg)) in dst
                        .iter_mut()
                        .zip(left[start..start + len].iter().zip(&right[start..start + len]))
                    {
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

    // Final layer must be constant (all entries equal to `final_constant`)
    let final_constant = cur[0];
    transcript.absorb_ext4(final_constant);

    // Sample query indices in `[0, m0)`
    let mut query_indices = Vec::with_capacity(cfg.num_queries);
    let mut queries = Vec::with_capacity(cfg.num_queries);

    for _ in 0..cfg.num_queries {
        let idx0 = transcript.challenge_index(m0);
        query_indices.push(idx0);

        let mut rounds = Vec::with_capacity(num_rounds);
        let mut idx = idx0;
        for r in 0..num_rounds {
            let m = layers[r].len();
            let half = m >> 1;
            let pos = idx % half;
            let sib = pos + half;

            rounds.push(FriQueryRound {
                val: layers[r][pos],
                sib_val: layers[r][sib],
                val_proof: trees[r].open(pos),
                sib_proof: trees[r].open(sib),
            });
            idx = pos;
        }
        queries.push(FriQueryProof {
            initial_idx: idx0,
            rounds,
        });
    }

    (
        FriProof {
            layer_roots,
            final_constant,
            queries,
        },
        query_indices,
    )
}

/// FRI verifier: verifies all Merkle openings, folding relations, and final degree-0 constant.
/// Also returns the verified `(query_idx, layer0_val_at_query_idx)` pairs so the STARK verifier
/// can bind them directly to the DEEP composition openings!
pub fn fri_verify(
    proof: &FriProof,
    domain_size: usize,
    shift: BabyBear,
    cfg: &FriConfig,
    transcript: &mut Transcript,
) -> Option<Vec<(usize, Ext4)>> {
    if !domain_size.is_power_of_two() || domain_size < cfg.blowup {
        return None;
    }
    let n = domain_size / cfg.blowup;
    let num_rounds = n.trailing_zeros() as usize;
    if proof.layer_roots.len() != num_rounds || proof.queries.len() != cfg.num_queries {
        return None;
    }

    let inv_two = BabyBear::TWO.inv();
    let mut gammas = Vec::with_capacity(num_rounds);
    for root in &proof.layer_roots {
        transcript.absorb_digest(root);
        gammas.push(transcript.challenge_ext4());
    }
    transcript.absorb_ext4(proof.final_constant);

    let mut verified_layer0 = Vec::with_capacity(cfg.num_queries);

    for q in &proof.queries {
        let expected_idx0 = transcript.challenge_index(domain_size);
        if q.initial_idx != expected_idx0 || q.rounds.len() != num_rounds {
            return None;
        }

        let mut cur_m = domain_size;
        let mut cur_shift = shift;
        let mut idx = expected_idx0;
        let mut expected_from_prev: Option<Ext4> = None;
        let mut layer0_val: Option<Ext4> = None;

        for (r, round) in q.rounds.iter().enumerate() {
            let half = cur_m >> 1;
            let pos = idx % half;
            let sib = pos + half;

            // Verify both Merkle authentication paths
            if !MerkleTree::verify(
                &proof.layer_roots[r],
                pos,
                &hash_ext4(round.val),
                &round.val_proof,
            ) {
                return None;
            }
            if !MerkleTree::verify(
                &proof.layer_roots[r],
                sib,
                &hash_ext4(round.sib_val),
                &round.sib_proof,
            ) {
                return None;
            }

            // Pick the value corresponding to `idx` (pos if idx < half else sib)
            let actual_at_idx = if idx < half { round.val } else { round.sib_val };
            if r == 0 {
                layer0_val = Some(actual_at_idx);
            }
            if let Some(exp) = expected_from_prev {
                if actual_at_idx != exp {
                    return None;
                }
            }

            // Compute folded value for next layer at index `pos`
            let log_m = cur_m.trailing_zeros() as usize;
            let omega = BabyBear::two_adic_generator(log_m);
            let x = cur_shift * omega.pow(pos as u64);
            let even = (round.val + round.sib_val).mul_base(inv_two);
            let odd = (round.val - round.sib_val).mul_base(inv_two * x.inv());
            let folded = even + gammas[r] * odd;

            expected_from_prev = Some(folded);
            idx = pos;
            cur_m = half;
            cur_shift = cur_shift.square();
        }

        // Check final folded value equals the committed degree-0 constant
        let final_val = expected_from_prev.unwrap_or(proof.final_constant);
        if final_val != proof.final_constant {
            return None;
        }
        verified_layer0.push((expected_idx0, layer0_val.unwrap_or(proof.final_constant)));
    }

    Some(verified_layer0)
}
