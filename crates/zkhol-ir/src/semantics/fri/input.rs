//! One Poseidon2 block of the child transcript or an opened row.
//! The opening blocks also evaluate the DEEP linear form on private words.
use super::*;

const ID: usize = POS;
const RESET: usize = ID + 1;
const TAG: usize = ID + 2;
const PREFIX: usize = ID + 3;
const LOW: usize = ID + 4;
const HIGH_DRAW: usize = ID + 5;
const SEED: usize = ID + 6;
const CHILD: usize = ID + 7;
const COMMITMENT: usize = ID + 8;
const LEVEL: usize = ID + 9;
const INDEX_IN_TREE: usize = ID + 10;
const EMIT_LEAF: usize = ID + 11;
const BEGIN: usize = ID + 12;
const END_QUERY: usize = ID + 13;
const COUNT: usize = ID + 14;
const OFFSET: usize = ID + 15;
const PAD: usize = OFFSET + 4;
const WEIGHTS: usize = PAD + RATE;
const BEFORE: usize = WEIGHTS + 4 * RATE;
const AFTER: usize = BEFORE + 4;
const _: () = assert!(AFTER + 4 <= COLUMNS);

#[derive(Clone, Copy, Default)]
pub struct Input {
    pub reset: bool,
    pub tag: usize,
    pub child: usize,
    pub seed: bool,
    pub prefix: bool,
    pub block: [F; RATE],
    pub draws: [Option<Ext4>; 2],
    pub tree: usize,
    pub depth: usize,
    pub index: usize,
    pub leaf: bool,
    pub begin: bool,
    pub count: usize,
    pub offset: Ext4,
    pub width: usize,
    pub weights: [Ext4; RATE],
}

impl Input {
    pub fn row(&self, id: usize) -> Row {
        let mut r = [F::ZERO; COLUMNS];
        r[ACTIVE] = F::ONE;
        r[INPUT] = F::ONE;
        r[OPEN] = F::from_bool(!self.prefix);
        r[ID] = F::from(id);
        r[RESET] = F::from_bool(self.reset);
        r[TAG] = F::from(self.tag);
        r[PREFIX] = F::from_bool(self.prefix);
        r[SEED] = F::from_bool(self.seed);
        r[CHILD] = F::from(self.child);
        r[COMMITMENT] = F::from(self.tree);
        r[LEVEL] = F::from(self.depth);
        r[INDEX_IN_TREE] = F::from(self.index);
        r[EMIT_LEAF] = F::from_bool(self.leaf);
        r[BEGIN] = F::from_bool(self.begin);
        r[END_QUERY] = F::from_bool(self.count > 0);
        r[COUNT] = F::from(self.count);
        r[MULT] = r[COUNT];
        r[OFFSET..PAD].copy_from_slice(&self.offset.0);
        r[PAD + self.width..WEIGHTS].fill(F::ONE);
        for (i, w) in self.weights.iter().enumerate() {
            r[WEIGHTS + 4 * i..WEIGHTS + 4 * i + 4].copy_from_slice(&w.0);
        }
        r[BLOCK..POST].copy_from_slice(&self.block);
        for (i, v) in self.draws.iter().enumerate() {
            if let Some(v) = v {
                r[[LOW, HIGH_DRAW][i]] = F::ONE;
                r[POST + 4 * i..POST + 4 * i + 4].copy_from_slice(&v.0);
            }
        }
        r
    }

    pub fn accumulate(&self, r: &mut Row, acc: &mut Ext4) {
        if self.begin {
            *acc = Ext4::ZERO;
        }
        r[BEFORE..AFTER].copy_from_slice(&acc.0);
        *acc += self.offset;
        for (&w, &x) in self.weights.iter().zip(&r[BLOCK..POST]) {
            *acc += w.mul_base(x);
        }
        r[AFTER..AFTER + 4].copy_from_slice(&acc.0);
    }
}

pub fn fields(r: &Row, mut emit: impl FnMut(B, &[F])) {
    emit(B::VerifierInput, &r[ID..WEIGHTS]);
    if r[PREFIX] == F::ONE {
        emit(B::TranscriptBlock, &transcript_fields(r));
    } else {
        emit(B::DeepWeights, &weights(r));
    }
}

fn transcript_fields<E: LookupValue>(r: &[E]) -> [E; 1 + 2 * RATE] {
    let mut tuple = [r[ID]; 1 + 2 * RATE];
    tuple[1..1 + RATE].copy_from_slice(&r[BLOCK..POST]);
    for i in 0..RATE {
        tuple[1 + RATE + i] = r[LOW + i / 4] * r[POST + i];
    }
    tuple
}

fn weights<E: LookupValue>(r: &[E]) -> [E; 1 + 4 * RATE] {
    let mut tuple = [r[ID]; 1 + 4 * RATE];
    tuple[1..].copy_from_slice(&r[WEIGHTS..BEFORE]);
    tuple
}

pub(super) fn constrain<E: AirField>(r: &[E], n: &[E], f: &mut impl Check<E>) {
    let one = E::from_u32(1);
    // Every continuation must follow the preceding public step. A new
    // hash resets the sponge, but only a new query resets the DEEP sum.
    f.transition(n[INPUT] * (one - n[RESET]) * (one - r[INPUT]));
    f.transition(n[INPUT] * (one - n[RESET]) * (n[ID] - r[ID] - one));
    for i in 0..WIDTH {
        let tag = if i == WIDTH - 1 {
            r[TAG]
        } else {
            E::from_u32(0)
        };
        f.zero(r[INPUT] * r[RESET] * (r[PRE + i] - tag));
        f.transition(n[INPUT] * (one - n[RESET]) * (n[PRE + i] - r[POST + i]));
    }
    let open = r[OPEN];
    let next = n[OPEN];
    f.zero(open - r[INPUT] * (one - r[PREFIX]));
    f.zero(r[MULT] - r[INPUT] * r[COUNT]);
    f.transition(next * (one - n[BEGIN]) * (one - open));
    f.transition(next * (one - n[BEGIN]) * (n[ID] - r[ID] - one));
    for i in 0..RATE {
        f.zero(r[INPUT] * r[PAD + i] * r[BLOCK + i]);
    }
    for k in 0..4 {
        f.zero(open * r[BEGIN] * r[BEFORE + k]);
        f.transition(next * (one - n[BEGIN]) * (n[BEFORE + k] - r[AFTER + k]));
        let dot = (0..RATE)
            .map(|i| r[WEIGHTS + 4 * i + k] * r[BLOCK + i])
            .sum::<E>();
        f.zero(open * (r[AFTER + k] - r[BEFORE + k] - r[OFFSET + k] - dot));
    }
}

pub(super) fn links<E: LookupValue>(r: &[E], emit: &mut Emit<E>) {
    use Flow::{Once, Read, Write};
    emit(B::VerifierInput, r[INPUT], &r[ID..WEIGHTS], Once);
    emit(
        B::TranscriptBlock,
        r[INPUT] - r[OPEN],
        &transcript_fields(r),
        Once,
    );
    emit(B::DeepWeights, r[OPEN], &weights(r), Once);
    let mut seed = [r[CHILD]; 1 + WIDTH];
    seed[1..].copy_from_slice(&r[POST..POS]);
    emit(B::FriSeed, r[INPUT] * r[SEED], &seed, Read);
    let mut node = [r[COMMITMENT]; 3 + RATE];
    node[1] = r[LEVEL];
    node[2] = r[INDEX_IN_TREE];
    node[3..].copy_from_slice(&r[POST..POST + RATE]);
    emit(B::MerkleNode, r[INPUT] * r[EMIT_LEAF], &node, Once);
    let mut value = [r[CHILD]; 6];
    value[1] = r[INDEX_IN_TREE];
    value[2..].copy_from_slice(&r[AFTER..AFTER + 4]);
    emit(B::DeepValue, r[INPUT] * r[END_QUERY], &value, Write(MULT));
    value[0] = r[START];
    value[1] = r[INDEX];
    value[2..].copy_from_slice(&r[VALUE..WORDS]);
    emit(B::DeepValue, r[PRIVATE], &value, Read);
}
