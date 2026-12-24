//! Hiding oracles for the global lookup balance and the DEEP composition.
//! The public openings use the same coset indices as the table commitments.
use crate::merkle::MerkleProof;
use serde::{Deserialize, Serialize};
use zkhol_field::{BabyBear as F, Digest, Ext4, Transcript, poseidon2::Observer};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HidingProof<P = MerkleProof> {
    pub root: Digest,
    pub local: [Ext4; 4],
    pub shared: [Ext4; 4],
    pub rows: Vec<[F; 16]>,
    pub path: P,
}

impl HidingProof {
    pub(super) fn authenticate(
        &self,
        n: usize,
        indices: &[usize],
        observer: &mut impl Observer,
    ) -> bool {
        self.rows.len() == indices.len()
            && self
                .path
                .verify(&self.root, n, indices, observer, |i| &self.rows[i])
    }
}
impl<P> HidingProof<P> {
    #[cfg(feature = "prover")]
    pub(super) fn absorb(&self, transcript: &mut Transcript<impl Observer>) {
        for &value in self.local.iter().chain(&self.shared) {
            transcript.absorb_ext4(value);
        }
    }

    pub(super) fn boundary(&self) -> Ext4 {
        let mut value = Ext4::ZERO;
        for (j, &coordinate) in self.local.iter().enumerate() {
            let mut basis = Ext4::ZERO;
            basis.0[j] = F::ONE;
            value += coordinate * basis;
        }
        value
    }
}

pub(super) struct Mixing {
    weights: [Ext4; 8],
    randomizer: Ext4,
}
impl Mixing {
    pub(super) fn challenges(&self) -> [Ext4; 2] {
        [self.weights[0], self.randomizer]
    }

    pub(super) fn draw(t: &mut Transcript<impl Observer>) -> Result<Self, super::StarkError> {
        let r = super::nonzero(t)?;
        let mut power = Ext4::ONE;
        let weights = std::array::from_fn(|_| {
            power *= r;
            power
        });
        Ok(Self {
            weights,
            randomizer: super::nonzero(t)?,
        })
    }

    pub(super) fn apply<P>(
        &self,
        proof: &HidingProof<P>,
        row: &[F; 16],
        inv_z: Ext4,
        inv_shared: Ext4,
    ) -> Ext4 {
        let mut local = Ext4::ZERO;
        let mut shared = Ext4::ZERO;
        for (i, &v) in row[..4].iter().enumerate() {
            let value = Ext4::from_base(v);
            local += self.weights[i] * (value - proof.local[i]);
            shared += self.weights[4 + i] * (value - proof.shared[i]);
        }
        local * inv_z + shared * inv_shared + self.randomizer * Ext4(row[4..8].try_into().unwrap())
    }
}

#[cfg(feature = "prover")]
pub(crate) mod prover {
    use super::*;
    use crate::{
        merkle::MerkleTree,
        stark::{Mask, Plans},
    };
    use rayon::prelude::*;
    use zkhol_backend::ComputeBackend;
    use zkhol_field::{
        GENERATOR,
        ntt::{evaluate_columns, geometric},
    };

    // Each edge covers two query sets, three extension points and X = 1.
    #[derive(Clone, Copy)]
    pub(crate) struct Secrets {
        pub seed: [u8; 32],
        pub previous: [u8; 32],
    }

    impl Secrets {
        pub(crate) fn single(seed: [u8; 32]) -> Self {
            Self {
                seed,
                previous: seed,
            }
        }
    }

    fn sample(seed: &[u8; 32], label: &[u8], column: usize, len: usize) -> Vec<F> {
        let key = *blake3::keyed_hash(seed, label).as_bytes();
        let mut result = vec![F::ZERO; len];
        Mask {
            seed: key,
            auxiliary: false,
        }
        .fill(column, &mut result);
        result
    }

    pub(crate) struct Oracle {
        pub tree: MerkleTree,
        pub offset: Ext4,
        columns: Vec<Vec<F>>,
        boundary: Vec<Vec<F>>,
        pub(in crate::stark) secret: Secrets,
    }

    impl Oracle {
        pub(crate) fn new(plans: &Plans, secret: Secrets, backend: &dyn ComputeBackend) -> Self {
            let n = plans.n.n;
            let g = F::two_adic_generator(plans.n.log_n);
            let powers = geometric(F::ONE, g, plans.edge_width);
            let mut offset = Ext4::ZERO;
            // B_i(X) = (R_i - R_{i-1})(g_i X). At the last trace row
            // g_i X = 1. All edge contributions cancel in the global sum.
            let boundary: Vec<Vec<F>> = (0..4)
                .map(|j| {
                    let edge = |seed| sample(seed, b"zkHOL::lookup-edge", j, plans.edge_width);
                    let mut col = edge(&secret.seed);
                    for ((v, prev), &scale) in
                        col.iter_mut().zip(edge(&secret.previous)).zip(&powers)
                    {
                        *v -= prev;
                        offset.0[j] += *v;
                        *v *= scale;
                    }
                    col
                })
                .collect();
            let mut columns = plans.extend(&boundary);
            let noise: Vec<_> = (0..4)
                .into_par_iter()
                .map(|j| sample(&secret.seed, b"zkHOL::fri-noise", j, n + n / 4))
                .collect();
            columns.extend(plans.extend(&noise));
            drop(noise);
            // Independent salts keep the unopened noise leaves hidden even
            // when conditioning on the entire randomized FRI polynomial.
            columns.extend(
                (0..8)
                    .into_par_iter()
                    .map(|j| sample(&secret.seed, b"zkHOL::oracle-salt", j, plans.lde.n))
                    .collect::<Vec<_>>(),
            );
            let tree = MerkleTree {
                num_leaves: plans.lde.n,
                nodes: backend.commit_matrix(&columns),
            };
            Self {
                tree,
                offset,
                columns,
                boundary,
                secret,
            }
        }

        pub(super) fn row(&self, index: usize) -> [F; 16] {
            std::array::from_fn(|j| self.columns[j][index])
        }

        pub(crate) fn claims(&self, z: Ext4, shared: Ext4) -> HidingProof {
            let eval = |point| {
                evaluate_columns(&self.boundary, point, false)
                    .try_into()
                    .unwrap()
            };
            HidingProof {
                root: self.tree.root(),
                local: eval(z),
                shared: eval(shared),
                rows: Vec::new(),
                path: MerkleProof {
                    siblings: Vec::new(),
                },
            }
        }

        pub(crate) fn open(&self, claims: &mut HidingProof, indices: &[usize]) {
            claims.rows = indices.iter().map(|&i| self.row(i)).collect();
            claims.path = self.tree.open_many(indices);
        }

        pub(crate) fn blind_quotient(&self, chunks: &mut [Vec<F>], last: F) {
            let n = chunks[0].len();
            // The final lookup constraint has weight one. Add the exact
            // difference (B(last)-B(X))/(X-last) by synthetic division.
            for (chunk, b) in chunks.iter_mut().zip(&self.boundary) {
                let mut carry = F::ZERO;
                for i in (1..b.len()).rev() {
                    carry = carry * last + b[i];
                    chunk[i - 1] -= carry;
                }
            }
            // Preserve Q0 + X^n Q1 + X^(2n) Q2, including at the OOD point.
            for chunk in chunks.iter_mut() {
                chunk.resize(n + n / 4, F::ZERO);
            }
            for j in 0..8 {
                let random = sample(&self.secret.seed, b"zkHOL::quotient", j, n / 4);
                for (i, r) in random.into_iter().enumerate() {
                    chunks[j][n + i] -= r;
                    chunks[j + 4][i] += r;
                }
            }
        }

        pub(in crate::stark) fn mix(
            &self,
            values: &mut [Ext4],
            claims: &HidingProof,
            mixing: &Mixing,
            z: Ext4,
            shared: Ext4,
        ) {
            let omega = F::two_adic_generator(values.len().ilog2() as usize);
            const TILE: usize = 512;
            values
                .par_chunks_mut(TILE)
                .enumerate()
                .for_each(|(block, out)| {
                    let start = block * TILE;
                    let first = F::new(GENERATOR) * omega.pow(start as u64);
                    let xs = geometric(first, omega, out.len());
                    let denoms: Vec<_> = [z, shared]
                        .into_iter()
                        .flat_map(|point| xs.iter().map(move |&x| Ext4::from_base(x) - point))
                        .collect();
                    let inv = Ext4::batch_inverse(&denoms);
                    let (local, global) = inv.split_at(out.len());
                    for (i, v) in out.iter_mut().enumerate() {
                        *v += mixing.apply(claims, &self.row(start + i), local[i], global[i]);
                    }
                });
        }
    }
}

#[cfg(all(test, feature = "prover"))]
#[test]
fn lookup_edges_cancel_and_quotient_chunks_recombine() {
    use self::prover::{Oracle, Secrets};
    use super::Plans;
    use zkhol_field::ntt::evaluate_columns;
    let cfg = crate::FriConfig {
        zero_knowledge: true,
        ..Default::default()
    };
    let mut sum = Ext4::ZERO;
    let mut shared = [Ext4::ZERO; 4];
    let zeta = Ext4([F::ONE, F::TWO, F::ONE, F::ONE]);
    let z = zeta + Ext4::ONE;
    for (i, n) in [256, 512, 1024].into_iter().enumerate() {
        let plans = Plans::new(n, &cfg);
        let last = F::two_adic_generator(plans.n.log_n).inv();
        let key = Secrets {
            seed: [i as u8; 32],
            previous: [((i + 2) % 3) as u8; 32],
        };
        let oracle = Oracle::new(&plans, key, &zkhol_backend::CpuSimdBackend);
        let claims = oracle.claims(z, zeta.mul_base(last));
        sum += oracle.offset;
        for (total, v) in shared.iter_mut().zip(claims.shared) {
            *total += v;
        }
        let mut chunks = vec![vec![F::ZERO; n]; 12];
        oracle.blind_quotient(&mut chunks, last);
        let coords = evaluate_columns(&chunks, z, false);
        let zn = z.pow(n as u64);
        for j in 0..4 {
            let value = coords[j] + zn * (coords[j + 4] + zn * coords[j + 8]);
            assert_eq!(
                value * (z - Ext4::from_base(last)),
                Ext4::from_base(oracle.offset.0[j]) - claims.local[j]
            );
        }
    }
    assert_eq!(sum, Ext4::ZERO);
    assert_eq!(shared, [Ext4::ZERO; 4]);
}
