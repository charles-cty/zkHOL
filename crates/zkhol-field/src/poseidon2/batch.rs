//! Batch independent permutations across lanes, not words within a permutation.
use super::*;
#[cfg(target_arch = "x86_64")]
use crate::{
    packed::{Packed8, Packed16, PackedBabyBear},
    simd,
};
use rayon::prelude::*;

#[derive(Copy, Clone)]
enum Input<'a> {
    Columns(&'a [Vec<BabyBear>]),
    Extension(&'a [Ext4]),
    Pairs(&'a [Digest]),
}

pub fn hash_matrix_rows(cols: &[Vec<BabyBear>]) -> Vec<Digest> {
    let n = cols.first().map_or(0, Vec::len);
    assert!(cols.iter().all(|c| c.len() == n));
    let mut out = vec![ZERO_DIGEST; n];
    hash_matrix_into(cols, &mut out);
    out
}

pub fn hash_ext4_rows(values: &[Ext4]) -> Vec<Digest> {
    let mut out = vec![ZERO_DIGEST; values.len()];
    hash_ext4_into(values, &mut out);
    out
}

pub fn hash_matrix_into(cols: &[Vec<BabyBear>], out: &mut [Digest]) {
    assert!(cols.iter().all(|c| c.len() == out.len()));
    batch(Input::Columns(cols), out);
}

pub fn hash_ext4_into(values: &[Ext4], out: &mut [Digest]) {
    assert_eq!(values.len(), out.len());
    batch(Input::Extension(values), out);
}

pub fn compress_pairs(children: &[Digest], parents: &mut [Digest]) {
    assert_eq!(children.len(), parents.len() * 2);
    batch(Input::Pairs(children), parents);
}

fn batch(input: Input<'_>, out: &mut [Digest]) {
    const TILE: usize = 128;
    let process = |(tile, dst): (usize, &mut [Digest])| {
        let mut i = 0;
        let base = tile * TILE;
        // SAFETY: runtime dispatch, and each call processes a full group.
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx512() {
            while i + 16 <= dst.len() {
                unsafe { run16(input, base + i, &mut dst[i..i + 16]) };
                i += 16;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2() {
            while i + 8 <= dst.len() {
                unsafe { run8(input, base + i, &mut dst[i..i + 8]) };
                i += 8;
            }
        }
        let mut row = Vec::new();
        for (j, digest) in dst.iter_mut().enumerate().skip(i) {
            let r = base + j;
            *digest = match input {
                Input::Columns(cols) => {
                    row.clear();
                    row.extend(cols.iter().map(|col| col[r]));
                    poseidon2_hash(&row)
                }
                Input::Extension(vals) => poseidon2_hash(&vals[r].0),
                Input::Pairs(nodes) => poseidon2_compress(&nodes[2 * r], &nodes[2 * r + 1]),
            };
        }
    };
    if out.len() <= 256 {
        out.chunks_mut(TILE).enumerate().for_each(process);
    } else {
        out.par_chunks_mut(TILE).enumerate().for_each(process);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run8(input: Input<'_>, start: usize, out: &mut [Digest]) {
    run::<Packed8>(input, start, out)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run16(input: Input<'_>, start: usize, out: &mut [Digest]) {
    run::<Packed16>(input, start, out)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn run<V: PackedBabyBear>(input: Input<'_>, start: usize, out: &mut [Digest]) {
    let zero = V::splat(BabyBear::ZERO);
    let mut state = [zero; WIDTH];
    let mut lanes = [BabyBear::ZERO; 16];
    match input {
        Input::Columns(cols) => {
            state[15] = zero.broadcast(BabyBear::from(cols.len()));
            for block in cols.chunks(RATE) {
                for (x, col) in state.iter_mut().zip(block) {
                    *x = *x + V::load(&col[start..]);
                }
                permute_packed(&mut state, zero);
            }
            if cols.is_empty() {
                permute_packed(&mut state, zero);
            }
        }
        Input::Extension(vals) => {
            state[15] = zero.broadcast(BabyBear::new(4));
            for (k, word) in state[..4].iter_mut().enumerate() {
                for j in 0..V::WIDTH {
                    lanes[j] = vals[start + j].0[k];
                }
                *word = V::load(&lanes);
            }
            permute_packed(&mut state, zero);
        }
        Input::Pairs(nodes) => {
            for (k, word) in state.iter_mut().enumerate() {
                for j in 0..V::WIDTH {
                    lanes[j] = nodes[2 * (start + j) + k / RATE][k % RATE];
                }
                *word = V::load(&lanes);
            }
            let left = state;
            permute_packed(&mut state, zero);
            for k in 0..RATE {
                state[k] = state[k] + left[k];
            }
        }
    }
    for (k, x) in state[..RATE].iter().enumerate() {
        x.store(&mut lanes);
        for (digest, &v) in out.iter_mut().zip(&lanes) {
            digest[k] = v;
        }
    }
}

/// Column-streaming Poseidon2 row hasher in AoSoA layout (blocks of `SOA_TILE` rows).
///
/// Absorbs one LDE column at a time without keeping the full LDE matrix in RAM
/// or reading it back from SSD. Each 128-row tile occupies 8 KiB and fits in L1d.
pub struct RowHashState {
    num_rows: usize,
    total_cols: usize,
    absorbed: usize,
    /// Flat AoSoA storage: `num_tiles` tiles, each `WIDTH * tile_len` elements
    /// where `tile_len = SOA_TILE.min(num_rows)` and word `k` is at `k * tile_len..(k + 1) * tile_len`.
    tile_len: usize,
    states: Vec<BabyBear>,
}

const SOA_TILE: usize = 128;

impl RowHashState {
    pub fn new(num_rows: usize, total_cols: usize) -> Self {
        let tile_len = num_rows.clamp(1, SOA_TILE);
        assert!(num_rows == 0 || num_rows.is_multiple_of(tile_len));
        let num_tiles = if num_rows == 0 {
            0
        } else {
            num_rows / tile_len
        };
        let mut states = vec![BabyBear::ZERO; num_tiles * WIDTH * tile_len];
        let domain = BabyBear::from(total_cols);
        for tile in states.chunks_exact_mut(WIDTH * tile_len) {
            tile[15 * tile_len..16 * tile_len].fill(domain);
        }
        Self {
            num_rows,
            total_cols,
            absorbed: 0,
            tile_len,
            states,
        }
    }

    /// Absorb a single full-length column into the running sponge state.
    /// Runs SIMD permutations across all rows automatically whenever a rate-8 block completes.
    pub fn absorb_column(&mut self, col: &[BabyBear]) {
        assert_eq!(col.len(), self.num_rows);
        assert!(self.absorbed < self.total_cols);
        let lane = self.absorbed % RATE;
        let tlen = self.tile_len;
        let off = lane * tlen;
        for (tile, src) in self
            .states
            .chunks_exact_mut(WIDTH * tlen)
            .zip(col.chunks_exact(tlen))
        {
            crate::simd::add_assign_slice(&mut tile[off..off + tlen], src);
        }
        self.absorbed += 1;
        if self.absorbed.is_multiple_of(RATE) || self.absorbed == self.total_cols {
            self.permute_all();
        }
    }

    /// Absorb a slice of columns (up to `total_cols - absorbed`).
    pub fn absorb_columns(&mut self, cols: &[Vec<BabyBear>]) {
        for col in cols {
            self.absorb_column(col);
        }
    }

    fn permute_all(&mut self) {
        let tlen = self.tile_len;
        let stride = WIDTH * tlen;
        let run_tile = |tile: &mut [BabyBear]| {
            let mut i = 0;
            #[cfg(target_arch = "x86_64")]
            if simd::has_avx512() {
                while i + 16 <= tlen {
                    unsafe { permute_soa16(tile, tlen, i) };
                    i += 16;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if simd::has_avx2() {
                while i + 8 <= tlen {
                    unsafe { permute_soa8(tile, tlen, i) };
                    i += 8;
                }
            }
            for r in i..tlen {
                let mut st = [BabyBear::ZERO; WIDTH];
                for k in 0..WIDTH {
                    st[k] = tile[k * tlen + r];
                }
                poseidon2_permute(&mut st);
                for k in 0..WIDTH {
                    tile[k * tlen + r] = st[k];
                }
            }
        };

        if self.num_rows <= 256 {
            self.states.chunks_exact_mut(stride).for_each(run_tile);
        } else {
            self.states.par_chunks_exact_mut(stride).for_each(run_tile);
        }
    }

    fn finalize_if_empty(&mut self) {
        assert_eq!(self.absorbed, self.total_cols);
        if self.total_cols == 0 {
            self.permute_all();
        }
    }

    /// Extract leaf digests into `dst` (length `num_rows`).
    pub fn finish_into(mut self, dst: &mut [Digest]) {
        assert_eq!(dst.len(), self.num_rows);
        self.finalize_if_empty();
        let tlen = self.tile_len;
        let stride = WIDTH * tlen;
        let extract = |(tile, out): (&[BabyBear], &mut [Digest])| {
            for (r, d) in out.iter_mut().enumerate() {
                for k in 0..RATE {
                    d[k] = tile[k * tlen + r];
                }
            }
        };
        if self.num_rows <= 512 {
            self.states
                .chunks_exact(stride)
                .zip(dst.chunks_exact_mut(tlen))
                .for_each(extract);
        } else {
            self.states
                .par_chunks_exact(stride)
                .zip(dst.par_chunks_exact_mut(tlen))
                .for_each(extract);
        }
    }

    /// Compute only the Merkle root without allocating a `2 * num_rows` tree.
    pub fn finish_root(mut self) -> Digest {
        let n = self.num_rows;
        assert!(n.is_power_of_two() && n >= 1);
        self.finalize_if_empty();
        let tlen = self.tile_len;
        let stride = WIDTH * tlen;
        if n <= tlen {
            let mut layer = vec![ZERO_DIGEST; n];
            self.finish_into(&mut layer);
            return reduce_layer_to_root(layer);
        }
        // Reduce each L1-resident tile independently into one subtree digest.
        let roots: Vec<Digest> = self
            .states
            .par_chunks_exact(stride)
            .map(|tile| {
                let mut layer = vec![ZERO_DIGEST; tlen];
                for (r, d) in layer.iter_mut().enumerate() {
                    for k in 0..RATE {
                        d[k] = tile[k * tlen + r];
                    }
                }
                reduce_layer_to_root(layer)
            })
            .collect();
        reduce_layer_to_root(roots)
    }
}

fn reduce_layer_to_root(mut cur: Vec<Digest>) -> Digest {
    let mut next = vec![ZERO_DIGEST; cur.len() / 2];
    while cur.len() > 1 {
        let half = cur.len() / 2;
        compress_pairs(&cur, &mut next[..half]);
        std::mem::swap(&mut cur, &mut next);
        cur.truncate(half);
    }
    cur[0]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn permute_soa8(tile: &mut [BabyBear], tlen: usize, off: usize) {
    permute_soa::<Packed8>(tile, tlen, off);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn permute_soa16(tile: &mut [BabyBear], tlen: usize, off: usize) {
    permute_soa::<Packed16>(tile, tlen, off);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn permute_soa<V: PackedBabyBear>(tile: &mut [BabyBear], tlen: usize, off: usize) {
    let zero = V::splat(BabyBear::ZERO);
    let mut state: [V; WIDTH] = std::array::from_fn(|k| V::load(&tile[k * tlen + off..]));
    permute_packed(&mut state, zero);
    for k in 0..WIDTH {
        state[k].store(&mut tile[k * tlen + off..]);
    }
}
