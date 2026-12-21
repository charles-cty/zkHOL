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
    const TILE: usize = 32;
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
    if out.len() <= 128 {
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
    let broadcast = |x| zero.broadcast(x);
    let mut state = [zero; WIDTH];
    let mut lanes = [BabyBear::ZERO; 16];
    match input {
        Input::Columns(cols) => {
            state[15] = broadcast(BabyBear::from(cols.len()));
            for block in cols.chunks(RATE) {
                for (x, col) in state.iter_mut().zip(block) {
                    *x = *x + V::load(&col[start..]);
                }
                permute(&mut state, broadcast);
            }
        }
        Input::Extension(vals) => {
            state[15] = broadcast(BabyBear::new(4));
            for (k, word) in state[..4].iter_mut().enumerate() {
                for j in 0..V::WIDTH {
                    lanes[j] = vals[start + j].0[k];
                }
                *word = V::load(&lanes);
            }
            permute(&mut state, broadcast);
        }
        Input::Pairs(nodes) => {
            for (k, word) in state.iter_mut().enumerate() {
                for j in 0..V::WIDTH {
                    lanes[j] = nodes[2 * (start + j) + k / RATE][k % RATE];
                }
                *word = V::load(&lanes);
            }
            let left = state;
            permute(&mut state, broadcast);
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
