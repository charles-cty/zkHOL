use crate::babybear::{BabyBear, P};
use crate::ext4::Ext4;
use serde::{Deserialize, Serialize};
use std::ops::{Add, Mul};
use std::sync::OnceLock;

pub mod air;
mod batch;
pub use batch::{
    RowHashState, compress_pairs, hash_ext4_into, hash_ext4_rows, hash_matrix_into,
    hash_matrix_rows,
};

/// Poseidon2 width t = 16 (rate = 8, capacity = 8).
pub const WIDTH: usize = 16;
pub const RATE: usize = 8;
pub const ROUNDS_F: usize = 8;
pub const ROUNDS_P: usize = 13;

/// 248-bit field-native cryptographic digest (8 BabyBear elements).
pub type Digest = [BabyBear; 8];

pub const ZERO_DIGEST: Digest = [BabyBear::ZERO; 8];

pub struct Poseidon2Constants {
    pub ext_rc: [[BabyBear; WIDTH]; ROUNDS_F],
    pub int_rc: [BabyBear; ROUNDS_P],
    pub int_diag_m1: [BabyBear; WIDTH],
    pub ext_rc_monty: [[u32; WIDTH]; ROUNDS_F],
    pub int_rc_monty: [u32; ROUNDS_P],
    pub int_diag_m1_monty: [u32; WIDTH],
}

pub fn constants() -> &'static Poseidon2Constants {
    static CONSTS: OnceLock<Poseidon2Constants> = OnceLock::new();
    CONSTS.get_or_init(|| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"zkHOL::Poseidon2::BabyBear::t16::d7::v1");
        let mut xof = hasher.finalize_xof();

        let mut next_fe = || -> BabyBear {
            let mut buf = [0u8; 4];
            loop {
                xof.fill(&mut buf);
                let v = u32::from_le_bytes(buf) & 0x7fff_ffff;
                if v < P {
                    return BabyBear::new_checked(v);
                }
            }
        };

        let mut ext_rc = [[BabyBear::ZERO; WIDTH]; ROUNDS_F];
        for r in ext_rc.iter_mut() {
            for c in r.iter_mut() {
                *c = next_fe();
            }
        }
        let mut int_rc = [BabyBear::ZERO; ROUNDS_P];
        for c in int_rc.iter_mut() {
            *c = next_fe();
        }
        // Standard Poseidon2 internal diagonal entries (M_I = J + diag(d_i))
        // Ensure distinct non-zero entries for full-rank diffusion.
        let mut int_diag_m1 = [BabyBear::ZERO; WIDTH];
        for (i, d) in int_diag_m1.iter_mut().enumerate() {
            *d = BabyBear::new_checked(if i == 0 { P - 2 } else { 1u32 << (i.min(26)) });
        }

        let mut ext_rc_monty = [[0u32; WIDTH]; ROUNDS_F];
        for (dst, src) in ext_rc_monty.iter_mut().zip(&ext_rc) {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = s.to_monty();
            }
        }
        let mut int_rc_monty = [0u32; ROUNDS_P];
        for (d, s) in int_rc_monty.iter_mut().zip(&int_rc) {
            *d = s.to_monty();
        }
        let mut int_diag_m1_monty = [0u32; WIDTH];
        for (d, s) in int_diag_m1_monty.iter_mut().zip(&int_diag_m1) {
            *d = s.to_monty();
        }

        Poseidon2Constants {
            ext_rc,
            int_rc,
            int_diag_m1,
            ext_rc_monty,
            int_rc_monty,
            int_diag_m1_monty,
        }
    })
}

/// S-box x -> x^7 over BabyBear (4 multiplications).
#[inline(always)]
fn sbox<F: Copy + Mul<Output = F>>(x: F) -> F {
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    x3 * x4
}

/// Apply the Poseidon2 4x4 block with row sums 16, 12, 16 and 12.
#[inline(always)]
fn apply_m4<F: Copy + Add<Output = F>>(x: &mut [F; 4]) {
    let double = |x: F| x + x;
    let t0 = x[0] + x[1];
    let t1 = x[2] + x[3];
    let t2 = double(x[1]) + t1;
    let t3 = double(x[3]) + t0;
    let t4 = double(double(t1)) + t3;
    let t5 = double(double(t0)) + t2;
    let t6 = t3 + t5;
    let t7 = t2 + t4;
    x[0] = t6;
    x[1] = t5;
    x[2] = t7;
    x[3] = t4;
}

/// Poseidon2 external linear layer for width t = 16.
#[inline(always)]
fn external_linear_layer<F: Copy + Add<Output = F>>(state: &mut [F; WIDTH]) {
    for chunk in state.chunks_exact_mut(4) {
        let mut block = [chunk[0], chunk[1], chunk[2], chunk[3]];
        apply_m4(&mut block);
        chunk.copy_from_slice(&block);
    }
    // Outer sum diffusion across the four 4-element blocks
    let mut sums = [state[0]; 4];
    for j in 0..4 {
        sums[j] = state[j] + state[4 + j] + state[8 + j] + state[12 + j];
    }
    for i in 0..WIDTH {
        state[i] = state[i] + sums[i & 3];
    }
}

// The block sums are below 16P. Outer diffusion adds four such
// sums to one block word, so all intermediate values are below 80P.
#[inline(always)]
fn external_scalar(state: &mut [BabyBear; WIDTH]) {
    let mut wide = state.map(BabyBear::as_u64);
    external_linear_layer(&mut wide);
    *state = wide.map(BabyBear::from_u64);
}

/// Full Poseidon2 permutation over [BabyBear; 16].
pub fn poseidon2_permute(state: &mut [BabyBear; WIDTH]) {
    let c = constants();
    external_scalar(state);
    for (r, round) in c.ext_rc.iter().enumerate() {
        if r == ROUNDS_F / 2 {
            for &rc in &c.int_rc {
                let tail = state[1..].iter().map(|x| x.as_u64()).sum::<u64>();
                let first = sbox(state[0] + rc).as_u64();
                let sum = tail + first;
                // J + diag(-2, 2, 4, ..., 2^15). The largest intermediate
                // is below (16 + 2^15)P. Reduce once per output word.
                state[0] = BabyBear::from_u64(tail + P as u64 - first);
                for (i, x) in state.iter_mut().enumerate().skip(1) {
                    *x = BabyBear::from_u64(sum + (x.as_u64() << i));
                }
            }
        }
        for (word, &rc) in state.iter_mut().zip(round) {
            *word = sbox(*word + rc);
        }
        external_scalar(state);
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) trait PackedSbox: crate::packed::PackedBabyBear {
    #[inline(always)]
    fn add_sbox(self, rc: Self) -> Self {
        sbox(self + rc)
    }
}

/// Packed SIMD permutation using precomputed Montgomery constants and
/// multiplication-free handling of small power-of-two internal diagonals.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn permute_packed<V: PackedSbox>(state: &mut [V; WIDTH], witness: V) {
    let c = constants();
    let half_f = ROUNDS_F / 2;
    external_linear_layer(state);
    for (r, round) in c.ext_rc_monty.iter().enumerate() {
        if r == half_f {
            for &rc in &c.int_rc_monty {
                // Sum the other state words while the S-box runs.
                let first = state[0].add_sbox(witness.broadcast_monty(rc));
                let group = |i: usize| (state[i] + state[i + 1]) + (state[i + 2] + state[i + 3]);
                let tail = ((state[1] + state[2]) + state[3] + group(4)) + (group(8) + group(12));
                let sum = tail + first;
                state[0] = tail - first;
                let d1 = state[1] + state[1];
                state[1] = sum + d1;
                let d2 = state[2] + state[2];
                state[2] = sum + (d2 + d2);
                let d3 = state[3] + state[3];
                let d3 = d3 + d3;
                state[3] = sum + (d3 + d3);
                for (word, &diag) in state[4..].iter_mut().zip(&c.int_diag_m1_monty[4..]) {
                    *word = sum + *word * witness.broadcast_monty(diag);
                }
            }
        }
        for (word, &rc) in state.iter_mut().zip(round) {
            *word = word.add_sbox(witness.broadcast_monty(rc));
        }
        external_linear_layer(state);
    }
}

/// The role of a permutation in a table proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashUse {
    Transcript,
    Leaf,
    Compress,
}

/// Receives immutable copies of the state on each side of the permutation.
/// The native implementation always computes the output.
pub trait Observer {
    fn observe(&mut self, role: HashUse, input: &[BabyBear; WIDTH], output: &[BabyBear; WIDTH]);
}

impl Observer for () {
    #[inline]
    fn observe(&mut self, _: HashUse, _: &[BabyBear; WIDTH], _: &[BabyBear; WIDTH]) {}
}

impl<O: Observer> Observer for &mut O {
    #[inline]
    fn observe(&mut self, role: HashUse, input: &[BabyBear; WIDTH], output: &[BabyBear; WIDTH]) {
        (**self).observe(role, input, output);
    }
}

#[inline]
fn permute_observed(state: &mut [BabyBear; WIDTH], role: HashUse, observer: &mut impl Observer) {
    let input = *state;
    poseidon2_permute(state);
    observer.observe(role, &input, state);
}

/// 2-to-1 Poseidon2 compression for Merkle trees: compresses 16 elements into 8.
#[inline]
pub fn poseidon2_compress(left: &Digest, right: &Digest) -> Digest {
    compress_observed(left, right, &mut ())
}

pub fn compress_observed(left: &Digest, right: &Digest, observer: &mut impl Observer) -> Digest {
    let mut state = [BabyBear::ZERO; WIDTH];
    state[..8].copy_from_slice(left);
    state[8..16].copy_from_slice(right);
    permute_observed(&mut state, HashUse::Compress, observer);
    // Feed-forward prevents invertibility of compression
    let mut out = [BabyBear::ZERO; 8];
    for i in 0..8 {
        out[i] = state[i] + left[i];
    }
    out
}

/// Sponge hash of arbitrary-length BabyBear slice into a 248-bit Digest.
pub fn poseidon2_hash(input: &[BabyBear]) -> Digest {
    hash_observed(input, &mut ())
}

pub fn hash_observed(input: &[BabyBear], observer: &mut impl Observer) -> Digest {
    let mut state = [BabyBear::ZERO; WIDTH];
    // Domain separation with input length in capacity lane 15
    state[15] = BabyBear::from_u64(input.len() as u64);

    for chunk in input.chunks(RATE) {
        for (i, &x) in chunk.iter().enumerate() {
            state[i] += x;
        }
        permute_observed(&mut state, HashUse::Leaf, observer);
    }
    if input.is_empty() {
        permute_observed(&mut state, HashUse::Leaf, observer);
    }
    let mut out = [BabyBear::ZERO; 8];
    out.copy_from_slice(&state[..8]);
    out
}

/// Hash arbitrary bytes by packing 3 bytes per BabyBear element (lossless).
pub fn poseidon2_hash_bytes(bytes: &[u8]) -> Digest {
    // The first rate word holds the byte count. The capacity tag counts
    // packed words, including that first word, even for an empty input.
    let mut state = [BabyBear::ZERO; WIDTH];
    state[WIDTH - 1] = BabyBear::from_u64(bytes.len().div_ceil(3) as u64 + 1);
    state[0] = BabyBear::from_u64(bytes.len() as u64);
    let mut pos = 1;
    for chunk in bytes.chunks(3) {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        state[pos] += BabyBear::new_checked(u32::from_le_bytes(word));
        pos += 1;
        if pos == RATE {
            poseidon2_permute(&mut state);
            pos = 0;
        }
    }
    if pos != 0 {
        poseidon2_permute(&mut state);
    }
    state[..RATE].try_into().unwrap()
}

/// Fiat-Shamir Duplex Sponge Transcript powered by Poseidon2 over BabyBear.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Transcript<O = ()> {
    #[serde(skip)]
    observer: O,
    state: [BabyBear; WIDTH],
    absorb_pos: usize,
    squeeze_pos: usize,
}

impl Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        Self::with_observer(domain_sep, ())
    }
}

impl<O: Observer> Transcript<O> {
    pub fn with_observer(domain_sep: &[u8], observer: O) -> Self {
        let mut t = Self {
            observer,
            state: [BabyBear::ZERO; WIDTH],
            absorb_pos: 0,
            squeeze_pos: RATE,
        };
        let d = poseidon2_hash_bytes(domain_sep);
        t.absorb_digest(&d);
        t
    }

    /// State before a fresh full-rate absorb. The next absorb resets
    /// the squeeze cursor. Partial absorb blocks must be completed first.
    pub fn aligned_state(&self) -> Option<[BabyBear; WIDTH]> {
        (self.absorb_pos == 0).then_some(self.state)
    }

    pub fn observer(&mut self) -> &mut O {
        &mut self.observer
    }

    #[inline]
    pub fn absorb_base(&mut self, x: BabyBear) {
        self.squeeze_pos = RATE; // invalidate squeeze buffer
        self.state[self.absorb_pos] += x;
        self.absorb_pos += 1;
        if self.absorb_pos == RATE {
            permute_observed(&mut self.state, HashUse::Transcript, &mut self.observer);
            self.absorb_pos = 0;
        }
    }

    pub fn absorb_slice(&mut self, xs: &[BabyBear]) {
        for &x in xs {
            self.absorb_base(x);
        }
    }

    pub fn absorb_digest(&mut self, d: &Digest) {
        self.absorb_slice(d);
    }

    pub fn absorb_ext4(&mut self, x: Ext4) {
        self.absorb_slice(&x.0);
    }

    pub fn absorb_u64(&mut self, v: u64) {
        self.absorb_base(BabyBear::from_u64(v & 0x3fff_ffff));
        self.absorb_base(BabyBear::from_u64((v >> 30) & 0x3fff_ffff));
        self.absorb_base(BabyBear::from_u64(v >> 60));
    }

    pub fn challenge_base(&mut self) -> BabyBear {
        if self.absorb_pos > 0 || self.squeeze_pos >= RATE {
            permute_observed(&mut self.state, HashUse::Transcript, &mut self.observer);
            self.absorb_pos = 0;
            self.squeeze_pos = 0;
        }
        let out = self.state[self.squeeze_pos];
        self.squeeze_pos += 1;
        out
    }

    pub fn challenge_ext4(&mut self) -> Ext4 {
        Ext4::new(
            self.challenge_base(),
            self.challenge_base(),
            self.challenge_base(),
            self.challenge_base(),
        )
    }

    /// Sample a uniform-ish index in `[0, bound)` where `bound` is a power of two.
    pub fn challenge_index(&mut self, bound: usize) -> usize {
        debug_assert!(bound.is_power_of_two());
        let mask = bound - 1;
        (self.challenge_base().as_u32() as usize) & mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(state: &mut [BabyBear; WIDTH]) {
        let c = constants();
        external_linear_layer(state);
        for (r, round) in c.ext_rc.iter().enumerate() {
            if r == ROUNDS_F / 2 {
                for &rc in &c.int_rc {
                    state[0] = sbox(state[0] + rc);
                    let sum: BabyBear = state.iter().copied().sum();
                    for (x, &d) in state.iter_mut().zip(&c.int_diag_m1) {
                        *x = sum + *x * d;
                    }
                }
            }
            for (x, &rc) in state.iter_mut().zip(round) {
                *x = sbox(*x + rc);
            }
            external_linear_layer(state);
        }
    }

    #[test]
    fn scalar_matches_field_arithmetic_in_all_lanes() {
        let mut seed = 19u32;
        for i in 0..256 {
            let mut state = std::array::from_fn(|j| match i {
                0 => BabyBear::ZERO,
                1 => BabyBear::NEG_ONE,
                2 => BabyBear::from(j % 2 == 0) * BabyBear::NEG_ONE,
                _ => {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    BabyBear::new(seed)
                }
            });
            let mut expected = state;
            reference(&mut expected);
            poseidon2_permute(&mut state);
            assert_eq!(state, expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn packed_rounds_match_field_arithmetic() {
        fn check<V: PackedSbox>() {
            let mut seed = 11u32;
            let mut rows = [[BabyBear::ZERO; WIDTH]; 16];
            for _ in 0..32 {
                for row in &mut rows[1..V::WIDTH - 1] {
                    for word in row {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        *word = BabyBear::new(seed);
                    }
                }
                rows[0].fill(BabyBear::ZERO);
                rows[V::WIDTH - 1].fill(BabyBear::NEG_ONE);
                let mut state = std::array::from_fn(|i| V::load(&rows.map(|row| row[i])));
                permute_packed(&mut state, V::splat(BabyBear::ZERO));
                for row in &mut rows[..V::WIDTH] {
                    reference(row);
                }
                for (i, word) in state.into_iter().enumerate() {
                    let mut actual = [BabyBear::ZERO; 16];
                    word.store(&mut actual);
                    assert_eq!(&actual[..V::WIDTH], &rows.map(|row| row[i])[..V::WIDTH]);
                }
            }
        }
        if crate::simd::has_avx2() {
            check::<crate::packed::Packed8>();
        }
        if crate::simd::has_avx512() {
            check::<crate::packed::Packed16>();
        }
    }

    #[test]
    fn byte_sponge_matches_length_tagged_words() {
        let data: Vec<_> = (0..=255u8).rev().collect();
        for n in 0..=data.len() {
            let mut words = vec![BabyBear::from(n)];
            for chunk in data[..n].chunks(3) {
                let value = chunk.iter().rev().fold(0u32, |v, &b| v * 256 + b as u32);
                words.push(BabyBear::new_checked(value));
            }
            assert_eq!(poseidon2_hash_bytes(&data[..n]), poseidon2_hash(&words));
        }
    }
}
