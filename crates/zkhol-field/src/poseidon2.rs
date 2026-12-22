use crate::babybear::{BabyBear, P};
use crate::ext4::Ext4;
use serde::{Deserialize, Serialize};
use std::ops::{Add, Mul};
use std::sync::OnceLock;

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

/// Apply 4x4 MDS block matrix M_4 = [[2,3,1,1],[1,2,3,1],[1,1,2,3],[3,1,1,2]]
/// using the Poseidon2 minimal-addition linear layer.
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

/// Poseidon2 internal linear layer: state[i] = sum(state) + diag[i] * state[i].
#[inline(always)]
fn internal_linear_layer<F: Copy + Add<Output = F> + Mul<Output = F>>(
    state: &mut [F; WIDTH],
    diag_m1: &[BabyBear; WIDTH],
    broadcast: impl Fn(BabyBear) -> F,
) {
    let mut sum = state[0];
    for &x in &state[1..] {
        sum = sum + x;
    }
    for i in 0..WIDTH {
        state[i] = sum + state[i] * broadcast(diag_m1[i]);
    }
}

/// Full Poseidon2 permutation over [BabyBear; 16].
pub fn poseidon2_permute(state: &mut [BabyBear; WIDTH]) {
    permute(state, |x| x);
}

#[inline(always)]
fn permute<F: Copy + Add<Output = F> + Mul<Output = F>>(
    state: &mut [F; WIDTH],
    broadcast: impl Copy + Fn(BabyBear) -> F,
) {
    let c = constants();
    let half_f = ROUNDS_F / 2;
    external_linear_layer(state);
    for (r, round) in c.ext_rc.iter().enumerate() {
        if r == half_f {
            for &rc in &c.int_rc {
                state[0] = sbox(state[0] + broadcast(rc));
                internal_linear_layer(state, &c.int_diag_m1, broadcast);
            }
        }
        for (word, &rc) in state.iter_mut().zip(round) {
            *word = sbox(*word + broadcast(rc));
        }
        external_linear_layer(state);
    }
}

/// Packed SIMD permutation using precomputed Montgomery constants and
/// multiplication-free handling of small power-of-two internal diagonals.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn permute_packed<V: crate::packed::PackedBabyBear>(state: &mut [V; WIDTH], witness: V) {
    let c = constants();
    let half_f = ROUNDS_F / 2;
    external_linear_layer(state);
    for (r, round) in c.ext_rc_monty.iter().enumerate() {
        if r == half_f {
            for &rc in &c.int_rc_monty {
                state[0] = sbox(state[0] + witness.broadcast_monty(rc));
                let mut sum = state[0];
                for &x in &state[1..] {
                    sum = sum + x;
                }
                // diag_m1[0] = P - 2 = -2; diag_m1[1..4] = 2, 4, 8
                let d0 = state[0] + state[0];
                state[0] = sum - d0;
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
            *word = sbox(*word + witness.broadcast_monty(rc));
        }
        external_linear_layer(state);
    }
}

/// 2-to-1 Poseidon2 compression for Merkle trees: compresses 16 elements into 8.
#[inline]
pub fn poseidon2_compress(left: &Digest, right: &Digest) -> Digest {
    let mut state = [BabyBear::ZERO; WIDTH];
    state[..8].copy_from_slice(left);
    state[8..16].copy_from_slice(right);
    poseidon2_permute(&mut state);
    // Feed-forward prevents invertibility of compression
    let mut out = [BabyBear::ZERO; 8];
    for i in 0..8 {
        out[i] = state[i] + left[i];
    }
    out
}

/// Sponge hash of arbitrary-length BabyBear slice into a 248-bit Digest.
pub fn poseidon2_hash(input: &[BabyBear]) -> Digest {
    let mut state = [BabyBear::ZERO; WIDTH];
    // Domain separation with input length in capacity lane 15
    state[15] = BabyBear::from_u64(input.len() as u64);

    for chunk in input.chunks(RATE) {
        for (i, &x) in chunk.iter().enumerate() {
            state[i] += x;
        }
        poseidon2_permute(&mut state);
    }
    if input.is_empty() {
        poseidon2_permute(&mut state);
    }
    let mut out = [BabyBear::ZERO; 8];
    out.copy_from_slice(&state[..8]);
    out
}

/// Hash arbitrary bytes by packing 3 bytes per BabyBear element (lossless).
pub fn poseidon2_hash_bytes(bytes: &[u8]) -> Digest {
    let mut elems = Vec::with_capacity(bytes.len().div_ceil(3) + 1);
    elems.push(BabyBear::from_u64(bytes.len() as u64));
    for chunk in bytes.chunks(3) {
        let mut v = 0u32;
        for (i, &b) in chunk.iter().enumerate() {
            v |= (b as u32) << (8 * i);
        }
        elems.push(BabyBear::new_checked(v));
    }
    poseidon2_hash(&elems)
}

/// Fiat-Shamir Duplex Sponge Transcript powered by Poseidon2 over BabyBear.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Transcript {
    state: [BabyBear; WIDTH],
    absorb_pos: usize,
    squeeze_pos: usize,
}

impl Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let mut t = Self {
            state: [BabyBear::ZERO; WIDTH],
            absorb_pos: 0,
            squeeze_pos: RATE,
        };
        let d = poseidon2_hash_bytes(domain_sep);
        t.absorb_digest(&d);
        t
    }

    #[inline]
    pub fn absorb_base(&mut self, x: BabyBear) {
        self.squeeze_pos = RATE; // invalidate squeeze buffer
        self.state[self.absorb_pos] += x;
        self.absorb_pos += 1;
        if self.absorb_pos == RATE {
            poseidon2_permute(&mut self.state);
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
            poseidon2_permute(&mut self.state);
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
