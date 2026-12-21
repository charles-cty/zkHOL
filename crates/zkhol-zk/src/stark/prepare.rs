use std::{borrow::Cow, sync::Arc};
use zkhol_store::{DiskHandle, SsdError, SsdStreamStore};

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

    pub fn encode(
        &self,
        coeffs: Vec<Vec<F>>,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
    ) -> Result<Commitment, SsdError> {
        self.prepare(coeffs, false, backend, ssd)
    }

    fn prepare(
        &self,
        mut coeffs: Vec<Vec<F>>,
        interpolate: bool,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
    ) -> Result<Commitment, SsdError> {
        let n = self.lde.n;
        if ssd.is_none()
            && let Some(result) = backend.try_encode(
                &mut coeffs,
                interpolate.then_some(&self.n),
                &self.lde,
                &self.powers,
            )
        {
            return Ok(Commitment {
                coeffs,
                lde: Matrix::Memory(result.columns),
                tree: MerkleTree {
                    num_leaves: n,
                    nodes: result.nodes,
                },
            });
        }
        if interpolate {
            let invert = |c: &mut Vec<F>| self.n.inverse_column(c);
            if self.n.n >= 256 {
                coeffs.par_iter_mut().for_each(invert)
            } else {
                coeffs.iter_mut().for_each(invert)
            }
        }
        let (lde, nodes) = if let Some(store) = ssd {
            // One full column is sufficient for a transform. Hash across
            // columns in bounded row tiles after all transforms complete.
            let mut file = Spilled {
                store: store.clone(),
                handles: Vec::with_capacity(coeffs.len()),
            };
            let mut col = vec![F::ZERO; n];
            for c in &coeffs {
                col[self.n.n..].fill(F::ZERO);
                zkhol_field::simd::mul_slice(&mut col[..self.n.n], c, &self.powers);
                self.lde.forward(&mut col);
                file.handles.push(store.write_column("lde", &col)?);
            }
            let matrix = Matrix::File(file);
            let mut leaves = Vec::with_capacity(n);
            for i in (0..n).step_by(TILE) {
                let tile = matrix.window(i, (n - i).min(TILE), 0)?;
                leaves.extend(backend.hash_matrix_rows(&tile));
            }
            (matrix, backend.build_merkle_tree(&leaves))
        } else {
            let data = self.extend(&coeffs);
            let tree = backend.commit_matrix(&data);
            (Matrix::Memory(data), tree)
        };
        Ok(Commitment {
            coeffs,
            lde,
            tree: MerkleTree {
                num_leaves: n,
                nodes,
            },
        })
    }

    pub fn commit(
        &self,
        coeffs: Vec<Vec<F>>,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
    ) -> Result<Commitment, SsdError> {
        self.prepare(coeffs, true, backend, ssd)
    }
}

pub(crate) struct Commitment {
    pub coeffs: Vec<Vec<F>>,
    pub lde: Matrix,
    pub tree: MerkleTree,
}

pub(crate) const TILE: usize = 4096;

pub(crate) enum Matrix {
    Memory(Vec<Vec<F>>),
    File(Spilled),
}

pub(crate) struct Spilled {
    store: Arc<SsdStreamStore>,
    handles: Vec<DiskHandle>,
}

impl Drop for Spilled {
    fn drop(&mut self) {
        for h in &self.handles {
            // The temporary store also removes any files left on error.
            let _ = self.store.delete_column(h);
        }
    }
}

impl Matrix {
    pub fn stride(&self, n: usize) -> usize {
        match self {
            Self::Memory(_) => n,
            Self::File(_) => TILE.min(n),
        }
    }
    /// An AIR tile needs the first blowup rows of the following tile.
    /// At the end of the domain these rows come from the first tile.
    pub fn window(
        &self,
        start: usize,
        len: usize,
        halo: usize,
    ) -> Result<Cow<'_, [Vec<F>]>, SsdError> {
        match self {
            Self::Memory(cols) => {
                debug_assert_eq!((start, len), (0, cols[0].len()));
                Ok(Cow::Borrowed(cols))
            }
            Self::File(file) => {
                let mut out = Vec::with_capacity(file.handles.len());
                for h in &file.handles {
                    let mut col = vec![F::ZERO; len + halo];
                    let first = (h.num_elems - start).min(col.len());
                    file.store.read_into(h, start, &mut col[..first])?;
                    if first < col.len() {
                        file.store.read_into(h, 0, &mut col[first..])?;
                    }
                    out.push(col);
                }
                Ok(Cow::Owned(out))
            }
        }
    }
    pub fn row(&self, i: usize) -> Result<Vec<F>, SsdError> {
        match self {
            Self::Memory(cols) => Ok(cols.iter().map(|col| col[i]).collect()),
            Self::File(file) => file
                .handles
                .iter()
                .map(|h| {
                    let mut one = [F::ZERO];
                    file.store.read_into(h, i, &mut one)?;
                    Ok(one[0])
                })
                .collect(),
        }
    }
}
