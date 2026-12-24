//! Use AggregatedProof to bind all FRI instances of an approved HOL program.
//! A standalone batch accepts explicit claims at the DEEP boundary.
mod plan;
use plan::Plan;
mod program;
pub use program::{AggregatedProof, TableQueries};
#[cfg(feature = "prover")]
mod prover;
#[cfg(all(test, feature = "prover"))]
mod tests;

use super::{component, paths::parent_count};
use crate::{ChipStarkProof, FriConfig, StarkError, fri::layer_indices};
use zkhol_field::{
    BabyBear as F, Ext4, GENERATOR, Transcript,
    poseidon2::{RATE, WIDTH},
};
use zkhol_ir::{
    BusId, ChipKind, PublicStatement,
    semantics::fri::{self, Operation},
};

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

fn invalid() -> StarkError {
    StarkError::VerificationFailed("invalid FRI verifier inputs".into())
}

#[derive(Clone, Copy)]
struct Instance<'a> {
    claim: &'a Claim,
    first: usize,
    rounds: usize,
    wide: bool,
}

impl Instance<'_> {
    fn coefficient_step(self) -> usize {
        self.first + 2 * self.rounds
    }

    fn steps(self) -> usize {
        2 * self.rounds + 2 * self.wide as usize + self.claim.queries.len().div_ceil(RATE)
    }

    // A complete absorb permutes immediately. A squeeze after that
    // absorb permutes again. The last coefficient block is half full.
    fn schedule(self) -> impl Iterator<Item = (usize, Operation)> {
        let queries = self.claim.queries.len();
        let layers = (0..self.rounds).flat_map(move |r| {
            let tree = self.first + r;
            let depth = self.claim.domain_size.ilog2() as usize - r;
            [
                Operation::Root { tree },
                Operation::Gamma {
                    tree,
                    depth,
                    queries,
                },
            ]
        });
        let coeffs = 1 + 2 * self.wide as usize;
        let tail = (0..coeffs).map(move |i| Operation::Coefficients {
            queries,
            last: i + 1 == coeffs,
        });
        let draws = (RATE..queries).step_by(RATE).map(move |i| Operation::Draw {
            count: (queries - i).min(RATE),
        });
        (self.first..).zip(layers.chain(tail).chain(draws))
    }

    fn indices(self) -> Vec<usize> {
        self.claim.queries.iter().map(|&(i, _)| i).collect()
    }

    fn samples(self) -> impl Iterator<Item = fri::Sample> {
        let size = self.claim.domain_size;
        let omega = F::two_adic_generator(size.ilog2() as usize);
        self.claim
            .queries
            .iter()
            .enumerate()
            .map(move |(ordinal, &(index, value))| fri::Sample {
                ordinal,
                index,
                value,
                size,
                tree: self.first,
                rounds: self.rounds,
                point: F::new(GENERATOR) * omega.pow(index as u64),
                coefficient_step: self.coefficient_step(),
                wide: self.wide,
            })
    }
}

pub struct Batch<'a> {
    cfg: &'a FriConfig,
    claims: &'a [Claim],
    plans: &'a [Plan],
    layout: [(ChipKind, usize); 2],
    active: [usize; 2],
}

impl<'a> Batch<'a> {
    pub fn new(cfg: &'a FriConfig, claims: &'a [Claim]) -> Result<Self, StarkError> {
        Self::with_plans(cfg, claims, &[])
    }

    fn with_plans(
        cfg: &'a FriConfig,
        claims: &'a [Claim],
        plans: &'a [Plan],
    ) -> Result<Self, StarkError> {
        if !cfg.supported()
            || claims.is_empty()
            || (!plans.is_empty() && plans.len() != claims.len())
        {
            return Err(invalid());
        }
        let mut batch = Self {
            cfg,
            claims,
            plans,
            layout: [(ChipKind::Permutation, 0), (ChipKind::FriVerifier, 0)],
            active: [0; 2],
        };
        let mut hashes = 0;
        let mut checks = 0;
        let q = cfg.num_queries;
        for claim in claims {
            let n = claim.domain_size;
            if !(cfg.blowup * cfg.trace_rows(0)..=1 << 27).contains(&n)
                || !n.is_power_of_two()
                || claim.queries.len() != q
                || claim.queries.iter().any(|&(i, _)| i >= n)
            {
                return Err(invalid());
            }
        }
        // Both sides know the ordered draws. Count the exact path union
        // before allocating either table, including shared FRI parents.
        for instance in batch.instances() {
            hashes += instance.steps();
            checks += instance.steps() + q * (instance.rounds + 1);
            let queries = instance.indices();
            for r in 0..instance.rounds {
                let size = instance.claim.domain_size >> r;
                let leaves = layer_indices(&queries, size / 2);
                hashes += leaves.len() + parent_count(size, &leaves)?;
                checks += leaves.len();
            }
            if hashes.max(checks) > PublicStatement::MAX_TABLE_ROWS {
                return Err(invalid());
            }
        }
        for (plan, claim) in plans.iter().zip(claims) {
            let blocks = plan.blocks();
            hashes += blocks + plan.roots.len() * parent_count(claim.domain_size, &plan.indices)?;
            checks += blocks;
            if hashes.max(checks) > PublicStatement::MAX_TABLE_ROWS {
                return Err(invalid());
            }
        }
        batch.active = [hashes, checks];
        batch.layout[0].1 = cfg.trace_rows(hashes.next_power_of_two());
        batch.layout[1].1 = cfg.trace_rows(checks.next_power_of_two());
        Ok(batch)
    }

    /// Exact active rows for the permutation and FRI verifier tables.
    pub fn active_rows(&self) -> [usize; 2] {
        self.active
    }

    fn instances(&self) -> impl Iterator<Item = Instance<'_>> {
        let (tail, _) = self.cfg.tail();
        let mut first = 1;
        self.claims.iter().map(move |claim| {
            let instance = Instance {
                first,
                claim,
                rounds: (claim.domain_size / tail).ilog2() as usize,
                wide: self.cfg.zero_knowledge,
            };
            // Step IDs also give each child a disjoint range of tree IDs.
            first += instance.steps();
            instance
        })
    }

    // Each FRI tree ID lies in the corresponding step range. Reserve
    // the next IDs for program rows, in table and commitment order.
    fn inputs(&self) -> impl Iterator<Item = (usize, usize, &Plan)> {
        let mut tree = 1 + self.instances().map(Instance::steps).sum::<usize>();
        self.instances()
            .zip(self.plans)
            .map(move |(instance, plan)| {
                let first = tree;
                tree += plan.roots.len();
                (instance.first, first, plan)
            })
    }

    fn transcript(&self) -> Transcript {
        let mut t = Transcript::new(b"zkHOL::Verifier::FRI");
        self.cfg.absorb(&mut t);
        t.absorb_u64(self.claims.len() as u64);
        t.absorb_u64(self.plans.len() as u64);
        for (i, claim) in self.claims.iter().enumerate() {
            t.absorb_u64(claim.domain_size as u64);
            if let Some(plan) = self.plans.get(i) {
                plan.absorb(&mut t);
                for &(position, _) in &claim.queries {
                    t.absorb_u64(position as u64);
                }
            } else {
                t.absorb_slice(&claim.state);
                for &(position, value) in &claim.queries {
                    t.absorb_u64(position as u64);
                    t.absorb_ext4(value);
                }
            }
        }
        t
    }

    fn balance(
        &self,
        proofs: &[ChipStarkProof; 2],
        [_, alpha, beta]: [Ext4; 3],
    ) -> Result<(), StarkError> {
        // Public metadata contains only base-field words. Share beta
        // powers across tuples and invert in bounded batches.
        let mut power = beta * beta;
        let powers: [Ext4; 33] = std::array::from_fn(|_| {
            let w = power;
            power *= beta;
            w
        });
        let mut sum = Ext4::ZERO;
        let mut pending = Vec::with_capacity(256);
        let mut valid = true;
        let mut include = |bus: BusId, fields: &[F]| {
            let mut d = alpha + beta.mul_base(bus.as_fe());
            for (&p, &v) in powers[..fields.len()].iter().zip(fields) {
                d += p.mul_base(v);
            }
            valid &= !d.is_zero();
            pending.push(d);
            if pending.len() == 256 {
                sum += Ext4::batch_inverse(&pending).into_iter().sum::<Ext4>();
                pending.clear();
            }
        };
        for instance in self.instances() {
            if self.plans.is_empty() {
                include(
                    BusId::FriSeed,
                    &fri::seed_fields(instance.first, instance.claim.state),
                );
            }
            for (id, op) in instance.schedule() {
                include(
                    BusId::FriStep,
                    fri::step_fields(&fri::step(id, id == instance.first, op)),
                );
            }
            for sample in instance.samples() {
                let mut row = sample.row();
                if !self.plans.is_empty() {
                    fri::bind_opening(&mut row);
                }
                include(BusId::FriSample, &fri::sample_fields(&row));
            }
        }
        let mut id = 0;
        for (child, tree, plan) in self.inputs() {
            plan.visit(child, tree, |input, _| {
                id += 1;
                fri::input::fields(&input.row(id), &mut include);
            });
            for (k, root) in plan.roots.iter().enumerate() {
                let mut node = [F::ZERO; 3 + RATE];
                node[0] = F::from(tree + k);
                node[3..].copy_from_slice(root);
                include(BusId::MerkleNode, &node);
            }
        }
        if !valid {
            return Err(invalid());
        }
        sum += Ext4::batch_inverse(&pending).into_iter().sum::<Ext4>();
        if sum != proofs[0].claimed_logup_sum + proofs[1].claimed_logup_sum {
            return Err(StarkError::VerificationFailed(
                "unbalanced FRI verifier lookups".into(),
            ));
        }
        Ok(())
    }

    /// Verify all folds and openings without reading any child FRI proof.
    pub fn verify(&self, proofs: &[ChipStarkProof; 2]) -> Result<(), StarkError> {
        let challenges =
            component::check(self.transcript(), self.cfg, &self.layout, proofs, &mut ())?;
        self.balance(proofs, challenges)
    }
}
