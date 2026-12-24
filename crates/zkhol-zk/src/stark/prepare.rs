use super::Mask;
use crate::recursion::layout::MainTrace;
use std::sync::Arc;
use zkhol_store::{SpilledMatrix, SsdError, SsdStreamStore};

use crate::merkle::MerkleTree;
use rayon::prelude::*;
use zkhol_backend::ComputeBackend;
use zkhol_field::{BabyBear as F, Digest, GENERATOR, NttPlan, poseidon2::RowHashState};

pub(crate) struct Plans {
    pub n: NttPlan,
    pub edge_width: usize,
    pub rule_range: Option<(usize, usize)>,
    pub lde: NttPlan,
    pub(crate) powers: Vec<F>,
}

impl Plans {
    pub fn new(n: usize, cfg: &crate::FriConfig) -> Self {
        let shift = F::new(GENERATOR);
        Self {
            edge_width: cfg.mask_width(),
            rule_range: None,
            n: NttPlan::new(n.trailing_zeros() as usize),
            lde: NttPlan::new((n * cfg.blowup).trailing_zeros() as usize),
            powers: zkhol_field::ntt::geometric(
                F::ONE,
                shift,
                n + if cfg.zero_knowledge { n / 4 } else { 0 },
            ),
        }
    }

    fn main_column(
        &self,
        input: &MainTrace<'_>,
        index: usize,
        seed: Option<[u8; 32]>,
        device_inverse: bool,
    ) -> Result<Vec<F>, SsdError> {
        let mut coeffs = match input {
            MainTrace::Columns(cols) if cols[index].len() == self.n.n => {
                if device_inverse {
                    return Ok(cols[index].to_vec());
                }
                self.n.inverse_column_from_slice(cols[index])
            }
            _ => {
                let mut values = vec![F::ZERO; self.n.n];
                match input {
                    MainTrace::Columns(cols) => {
                        values[..cols[index].len()].copy_from_slice(cols[index])
                    }
                    MainTrace::Split(rows) => rows.read_column(index, &mut values)?,
                }
                if device_inverse {
                    return Ok(values);
                }
                self.n.inverse_column(&mut values);
                values
            }
        };
        if let Some(seed) = seed {
            Mask {
                seed,
                auxiliary: false,
            }
            .apply(index, &mut coeffs);
        }
        Ok(coeffs)
    }

    pub fn extend(&self, cols: &[Vec<F>]) -> Vec<Vec<F>> {
        let extend = |c: &Vec<F>| {
            assert!(c.len() <= self.lde.n);
            let mut out = vec![F::ZERO; self.lde.n];
            zkhol_field::simd::mul_slice(&mut out[..c.len()], c, &self.powers[..c.len()]);
            self.lde.forward_column(&mut out);
            out
        };
        if self.n.n >= 256 {
            cols.par_iter().map(extend).collect()
        } else {
            cols.iter().map(extend).collect()
        }
    }

    /// Keep one bounded batch of output columns for hashing or disk storage.
    fn extend_batch(
        &self,
        cols: &mut [Vec<F>],
        interpolate: bool,
        backend: &dyn ComputeBackend,
    ) -> Vec<Vec<F>> {
        let powers = &self.powers[..cols[0].len()];
        if let Some(extended) =
            backend.try_extend(cols, interpolate.then_some(&self.n), &self.lde, powers)
        {
            return extended;
        }
        let parallel_inner = cols.len() == 1 || self.n.n < 64;
        let transform = |c: &mut Vec<F>| {
            if interpolate {
                self.n.inverse_column(c);
            }
            let mut out = vec![F::ZERO; self.lde.n];
            zkhol_field::simd::mul_slice(&mut out[..c.len()], c, powers);
            if parallel_inner {
                self.lde.forward(&mut out);
            } else {
                self.lde.forward_column(&mut out);
            }
            out
        };
        if parallel_inner {
            cols.iter_mut().map(transform).collect()
        } else {
            cols.par_iter_mut().map(transform).collect()
        }
    }

    /// Compute only the Merkle root of the main LDE matrix using bounded in-memory
    /// column streaming (`RowHashState`) with no LDE writes, retained coefficients
    /// or full Merkle tree.
    pub fn commit_root_only(
        &self,
        input: &MainTrace<'_>,
        seed: Option<[u8; 32]>,
        max_batch_cols: usize,
        backend: &dyn ComputeBackend,
    ) -> Result<Digest, SsdError> {
        if seed.is_none()
            && let MainTrace::Columns(cols) = input
            && let Some(root) = backend.try_root(cols, &self.n, &self.lde, &self.powers)
        {
            return Ok(root);
        }
        let width = input.width();
        let batch_cols = max_batch_cols.clamp(1, 4);
        let mut hasher = RowHashState::new(self.lde.n, width);
        let device_inverse = seed.is_none() && backend.gpu_available(self.n.n);
        let column = |i| self.main_column(input, i, seed, device_inverse);
        for start in (0..width).step_by(batch_cols) {
            let indices = start..(start + batch_cols).min(width);
            let mut batch: Vec<_> = if indices.len() > 1 && self.n.n >= 64 {
                indices
                    .into_par_iter()
                    .map(column)
                    .collect::<Result<_, _>>()?
            } else {
                indices.map(column).collect::<Result<_, _>>()?
            };
            hasher.absorb_columns(&self.extend_batch(&mut batch, device_inverse, backend));
        }
        Ok(hasher.finish_root())
    }

    pub fn encode(
        &self,
        coeffs: Vec<Vec<F>>,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
        stream_batch_cols: usize,
    ) -> Result<Commitment, SsdError> {
        self.prepare(coeffs, false, backend, ssd, stream_batch_cols)
    }

    /// Interpolate each input directly into its coefficient buffer.
    pub fn commit_main(
        &self,
        input: &MainTrace<'_>,
        seed: Option<[u8; 32]>,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
        stream_batch_cols: usize,
    ) -> Result<Commitment, SsdError> {
        let device_inverse = seed.is_none() && backend.gpu_available(self.n.n);
        let column = |i| self.main_column(input, i, seed, device_inverse);
        let indices = 0..input.width();
        let coeffs = if self.n.n >= 256 {
            indices
                .into_par_iter()
                .map(column)
                .collect::<Result<_, _>>()?
        } else {
            indices.map(column).collect::<Result<_, _>>()?
        };
        self.prepare(coeffs, device_inverse, backend, ssd, stream_batch_cols)
    }

    fn prepare(
        &self,
        mut coeffs: Vec<Vec<F>>,
        interpolate: bool,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
        stream_batch_cols: usize,
    ) -> Result<Commitment, SsdError> {
        let n = self.lde.n;
        let powers = &self.powers[..coeffs[0].len()];
        if ssd.is_none()
            && let Some(result) = backend.try_encode(
                &mut coeffs,
                interpolate.then_some(&self.n),
                &self.lde,
                powers,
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
        let invert = |c: &mut Vec<F>| self.n.inverse_column(c);
        if interpolate && ssd.is_none() {
            if self.n.n >= 256 {
                coeffs.par_iter_mut().for_each(invert)
            } else {
                coeffs.iter_mut().for_each(invert)
            }
        }
        let (lde, nodes) = if let Some(store) = ssd {
            // Transform bounded column batches in parallel, spill to a single
            // backing file, and update Poseidon2 row states on the fly so no
            // post-write SSD read pass is needed for leaf hashing.
            let mut writer = store.create_matrix("lde", coeffs.len(), n)?;
            let mut hasher = RowHashState::new(n, coeffs.len());
            let batch_cols = stream_batch_cols.clamp(1, 8);
            for chunk in coeffs.chunks_mut(batch_cols) {
                let cols = self.extend_batch(chunk, interpolate, backend);
                for col in &cols {
                    writer.push_column(col)?;
                }
                hasher.absorb_columns(&cols);
            }
            let matrix = Matrix::File(writer.finish()?);
            let mut leaves = vec![zkhol_field::ZERO_DIGEST; n];
            hasher.finish_into(&mut leaves);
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
        mut cols: Vec<Vec<F>>,
        seed: Option<[u8; 32]>,
        backend: &dyn ComputeBackend,
        ssd: Option<&Arc<SsdStreamStore>>,
        stream_batch_cols: usize,
    ) -> Result<Commitment, SsdError> {
        if let Some(seed) = seed {
            let mask = Mask {
                seed,
                auxiliary: true,
            };
            cols.par_iter_mut().enumerate().for_each(|(i, col)| {
                self.n.inverse_column(col);
                mask.apply(i, col);
            });
        }
        self.prepare(cols, seed.is_none(), backend, ssd, stream_batch_cols)
    }
}

pub(crate) struct Commitment {
    pub coeffs: Vec<Vec<F>>,
    pub lde: Matrix,
    pub tree: MerkleTree,
}

pub(crate) use zkhol_store::ssd::BLOCK as TILE;

pub(crate) enum Matrix {
    Memory(Vec<Vec<F>>),
    File(SpilledMatrix),
}

pub(crate) enum MatrixWindow<'a> {
    Borrowed(Vec<&'a [F]>),
    Owned(Vec<Vec<F>>),
}

impl MatrixWindow<'_> {
    pub fn as_slices(&self) -> Vec<&[F]> {
        match self {
            Self::Borrowed(s) => s.clone(),
            Self::Owned(v) => v.iter().map(Vec::as_slice).collect(),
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

    /// An AIR tile needs the first `blowup` rows of the following tile.
    /// At the end of the domain these rows come from the first tile.
    /// Supports zero-copy slicing on resident matrices when paired with a
    /// streamed sibling matrix.
    pub fn window(
        &self,
        start: usize,
        len: usize,
        halo: usize,
    ) -> Result<MatrixWindow<'_>, SsdError> {
        match self {
            Self::Memory(cols) => {
                let n = cols[0].len();
                if start == 0 && len == n {
                    return Ok(MatrixWindow::Borrowed(
                        cols.iter().map(Vec::as_slice).collect(),
                    ));
                }
                let end = start + len + halo;
                if end <= n {
                    return Ok(MatrixWindow::Borrowed(
                        cols.iter().map(|c| &c[start..end]).collect(),
                    ));
                }
                let total = len + halo;
                let first = (n - start).min(total);
                let out = cols
                    .iter()
                    .map(|c| {
                        let mut buf = Vec::with_capacity(total);
                        buf.extend_from_slice(&c[start..start + first]);
                        buf.extend_from_slice(&c[..total - first]);
                        buf
                    })
                    .collect();
                Ok(MatrixWindow::Owned(out))
            }
            Self::File(file) => {
                let out: Vec<Vec<F>> = if file.num_cols() >= 8 {
                    (0..file.num_cols())
                        .into_par_iter()
                        .map(|c| file.read_col_window(c, start, len, halo))
                        .collect::<Result<_, _>>()?
                } else {
                    file.read_window(start, len, halo)?
                };
                Ok(MatrixWindow::Owned(out))
            }
        }
    }

    /// Batch-read multiple rows (used for FRI query openings). For spilled
    /// matrices each touched 16 KiB block is read and CRC-verified at most once.
    pub fn rows(&self, indices: &[usize]) -> Result<Vec<Vec<F>>, SsdError> {
        match self {
            Self::Memory(cols) => Ok(indices
                .iter()
                .map(|&idx| cols.iter().map(|col| col[idx]).collect())
                .collect()),
            Self::File(file) => {
                if indices.is_empty() {
                    return Ok(Vec::new());
                }
                let by_block = file.plan_row_batch(indices)?;
                let per_col: Vec<Vec<F>> = if file.num_cols() >= 8 {
                    (0..file.num_cols())
                        .into_par_iter()
                        .map(|c| file.read_col_batched(c, &by_block, indices.len()))
                        .collect::<Result<_, _>>()?
                } else {
                    (0..file.num_cols())
                        .map(|c| file.read_col_batched(c, &by_block, indices.len()))
                        .collect::<Result<_, _>>()?
                };
                let mut rows = vec![vec![F::ZERO; file.num_cols()]; indices.len()];
                for (c, col_vals) in per_col.into_iter().enumerate() {
                    for (q, val) in col_vals.into_iter().enumerate() {
                        rows[q][c] = val;
                    }
                }
                Ok(rows)
            }
        }
    }
}
