use crate::merkle::MerkleTree;
use rayon::prelude::*;
use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear as F, GENERATOR, NttPlan};

pub(crate) struct Plans {
    pub n: NttPlan,
    pub lde: NttPlan,
    powers: Vec<F>,
}

impl Plans {
    pub fn new(n: usize, blowup: usize) -> Self {
        let shift = F::new(GENERATOR);
        Self {
            n: NttPlan::new(n.trailing_zeros() as usize),
            lde: NttPlan::new((n * blowup).trailing_zeros() as usize),
            powers: std::iter::successors(Some(F::ONE), |&p| Some(p * shift))
                .take(n)
                .collect(),
        }
    }

    pub fn extend(&self, cols: &[Vec<F>]) -> Vec<Vec<F>> {
        let extend = |c: &Vec<F>| {
            let mut out = vec![F::ZERO; self.lde.n];
            zkhol_field::simd::mul_slice(&mut out[..self.n.n], c, &self.powers);
            self.lde.forward_column(&mut out);
            out
        };
        if self.n.n >= 256 {
            cols.par_iter().map(extend).collect()
        } else {
            cols.iter().map(extend).collect()
        }
    }

    pub fn commit(&self, mut coeffs: Vec<Vec<F>>, backend: &dyn ComputeBackend) -> Commitment {
        let invert = |c: &mut Vec<F>| self.n.inverse_column(c);
        if self.n.n >= 256 {
            coeffs.par_iter_mut().for_each(invert)
        } else {
            coeffs.iter_mut().for_each(invert)
        }
        let lde = self.extend(&coeffs);
        let tree = MerkleTree {
            num_leaves: self.lde.n,
            nodes: backend.commit_matrix(&lde),
        };
        Commitment { coeffs, lde, tree }
    }
}

pub(crate) struct Commitment {
    pub coeffs: Vec<Vec<F>>,
    pub lde: Vec<Vec<F>>,
    pub tree: MerkleTree,
}
