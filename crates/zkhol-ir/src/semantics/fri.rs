//! FRI verifier rows. A public schedule fixes each sponge operation and
//! each sample. Internal lookups join openings, folds and transcript states.
pub mod input;
use super::{B, Check, Emit, Flow};
use zkhol_field::{
    AirField, BabyBear as F, Ext4, W,
    packed::LookupValue,
    poseidon2::{RATE, WIDTH},
};

const ACTIVE: usize = 0;
const SPONGE: usize = 1;
const SAMPLE: usize = 2;
const LEAF: usize = 3;
const FOLD: usize = 4;
const CALL: usize = 5;
const READS: usize = 6;

// The schedule fixes all fields from STEP up to DATA.
const INPUT: usize = 7;
const MULT: usize = 8;
const PRIVATE: usize = 9;
const OPEN: usize = 10;
const STEP: usize = 11;
const FIRST: usize = STEP + 1;
const ROOT: usize = STEP + 2;
const GAMMA: usize = STEP + 3;
const COEFF: usize = STEP + 4;
const SHORT: usize = STEP + 5;
const DRAW: usize = STEP + 6;
const TREE: usize = STEP + 7;
const DEPTH: usize = STEP + 8;
const HALF: usize = STEP + 9;
const GAMMA_USES: usize = STEP + 10;
const COEFF_USES: usize = STEP + 11;
const WORD_USES: usize = STEP + 12;
const DATA: usize = STEP + 13;

// The disjoint row roles reuse the data columns.
const PRE: usize = DATA;
const BLOCK: usize = PRE + WIDTH;
const POST: usize = BLOCK + RATE;
const POS: usize = POST + WIDTH;

const BASE: usize = DATA;
const SIDE: usize = BASE + 1;
const X: usize = BASE + 2;
const CHALLENGE: usize = BASE + 3;
const LEFT: usize = CHALLENGE + 4;
const RIGHT: usize = LEFT + 4;
const RESULT: usize = RIGHT + 4;

const DRAW_STEP: usize = DATA;
const LANE: usize = DRAW_STEP + 1;
const INDEX: usize = LANE + RATE;
const SIZE: usize = INDEX + 1;
const LIMIT: usize = INDEX + 2;
const START: usize = INDEX + 3;
const END: usize = INDEX + 4;
const POINT: usize = INDEX + 5;
const LAST_INDEX: usize = INDEX + 6;
const LAST_POINT: usize = INDEX + 7;
const COEFF_STEP: usize = INDEX + 8;
const WIDE: usize = INDEX + 9;
const VALUE: usize = INDEX + 10;
const WORDS: usize = VALUE + 4;
const POLY: usize = WORDS + RATE;
const ACC: usize = POLY + 3 * RATE;
const HIGH: usize = ACC + 16;
// The smallest supported coset has 32 points.
const BITS: usize = 26;
const SLACK: usize = HIGH + BITS;
pub const COLUMNS: usize = SLACK + BITS;
pub type Row = [F; COLUMNS];

pub(crate) fn names() -> Vec<String> {
    let mut names = [
        "active",
        "sponge",
        "sample",
        "leaf",
        "fold",
        "call",
        "reads",
        "input",
        "multiplicity",
        "private",
        "open",
        "step",
        "first",
        "root",
        "gamma",
        "coeff",
        "short",
        "draw",
        "tree",
        "depth",
        "half",
        "gamma_uses",
        "coeff_uses",
        "word_uses",
    ]
    .map(str::to_owned)
    .to_vec();
    names.extend((0..COLUMNS - DATA).map(|i| format!("data_{i}")));
    names
}

#[derive(Clone, Copy)]
pub enum Operation {
    Root {
        tree: usize,
    },
    Gamma {
        tree: usize,
        depth: usize,
        queries: usize,
    },
    Coefficients {
        queries: usize,
        last: bool,
    },
    Draw {
        count: usize,
    },
}

pub fn step(number: usize, first: bool, op: Operation) -> Row {
    let mut row = [F::ZERO; COLUMNS];
    row[ACTIVE] = F::ONE;
    row[SPONGE] = F::ONE;
    row[STEP] = F::from(number);
    row[FIRST] = F::from_bool(first);
    let mut draw = |count: usize| {
        row[DRAW] = F::ONE;
        row[WORD_USES] = F::from(count);
    };
    match op {
        Operation::Root { tree } => {
            row[ROOT] = F::ONE;
            row[TREE] = F::from(tree);
        }
        Operation::Gamma {
            tree,
            depth,
            queries,
        } => {
            row[GAMMA] = F::ONE;
            row[TREE] = F::from(tree);
            row[DEPTH] = F::from(depth);
            row[HALF] = F::from(1usize << (depth - 1));
            row[GAMMA_USES] = F::from(queries);
        }
        Operation::Coefficients { queries, last } => {
            if last {
                draw(queries.min(RATE));
            }
            row[COEFF] = F::ONE;
            row[SHORT] = F::from_bool(last);
            row[COEFF_USES] = F::from(queries);
        }
        Operation::Draw { count } => draw(count),
    }
    row
}

pub fn step_fields(row: &Row) -> &[F] {
    &row[STEP..DATA]
}

pub fn seed_fields(step: usize, state: [F; WIDTH]) -> [F; WIDTH + 1] {
    let mut fields = [F::from(step); WIDTH + 1];
    fields[1..].copy_from_slice(&state);
    fields
}

pub fn sponge(row: &mut Row, call: usize, state: [F; WIDTH], block: [F; RATE], output: [F; WIDTH]) {
    row[CALL] = F::from(call);
    row[PRE..BLOCK].copy_from_slice(&state);
    row[BLOCK..POST].copy_from_slice(&block);
    row[POST..POS].copy_from_slice(&output);
}

/// Read the rate words from a prior sponge or leaf row in column storage.
pub fn rate(mut word: impl FnMut(usize) -> F) -> [F; RATE] {
    std::array::from_fn(|i| word(POST + i))
}

pub fn leaf(
    call: usize,
    tree: usize,
    depth: usize,
    position: usize,
    reads: usize,
    value: Ext4,
    output: [F; WIDTH],
) -> Row {
    let mut row = [F::ZERO; COLUMNS];
    row[ACTIVE] = F::ONE;
    row[LEAF] = F::ONE;
    row[TREE] = F::from(tree);
    row[DEPTH] = F::from(depth);
    row[POS] = F::from(position);
    row[READS] = F::from(reads);
    let mut state = [F::ZERO; WIDTH];
    state[WIDTH - 1] = F::new(4);
    let mut block = [F::ZERO; RATE];
    block[..4].copy_from_slice(&value.0);
    sponge(&mut row, call, state, block, output);
    row
}

pub fn fold(tree: usize, depth: usize, index: usize, x: F, gamma: Ext4, pair: [Ext4; 2]) -> Row {
    let half = 1usize << (depth - 1);
    let mut row = [F::ZERO; COLUMNS];
    row[ACTIVE] = F::ONE;
    row[FOLD] = F::ONE;
    row[TREE] = F::from(tree);
    row[DEPTH] = F::from(depth);
    row[HALF] = F::from(half);
    row[BASE] = F::from(index % half);
    row[SIDE] = F::from_bool(index >= half);
    row[X] = x;
    row[CHALLENGE..LEFT].copy_from_slice(&gamma.0);
    row[LEFT..RIGHT].copy_from_slice(&pair[0].0);
    row[RIGHT..RESULT].copy_from_slice(&pair[1].0);
    let [l, r] = pair;
    let result = (l + r + (gamma * (l - r)).mul_base(x.inv())).mul_base(F::TWO.inv());
    row[RESULT..RESULT + 4].copy_from_slice(&result.0);
    row
}

pub struct Sample {
    pub ordinal: usize,
    pub index: usize,
    pub value: Ext4,
    pub size: usize,
    pub tree: usize,
    pub rounds: usize,
    pub point: F,
    pub coefficient_step: usize,
    pub wide: bool,
}

impl Sample {
    pub fn row(&self) -> Row {
        let mut row = [F::ZERO; COLUMNS];
        row[ACTIVE] = F::ONE;
        row[SAMPLE] = F::ONE;
        row[DRAW_STEP] =
            F::from(self.coefficient_step + 2 * self.wide as usize + self.ordinal / RATE);
        row[LANE + self.ordinal % RATE] = F::ONE;
        row[INDEX] = F::from(self.index);
        row[SIZE] = F::from(self.size);
        row[LIMIT] = F::from((zkhol_field::P as usize - 1 - self.index) / self.size);
        row[START] = F::from(self.tree);
        row[END] = F::from(self.tree + self.rounds);
        row[POINT] = self.point;
        row[LAST_INDEX] = F::from(self.index % (self.size >> self.rounds));
        row[LAST_POINT] = self.point.pow(1 << self.rounds);
        row[COEFF_STEP] = F::from(self.coefficient_step);
        row[WIDE] = F::from_bool(self.wide);
        row[VALUE..WORDS].copy_from_slice(&self.value.0);
        row
    }
}

pub fn bind_opening(row: &mut Row) {
    row[PRIVATE] = F::ONE;
}

pub fn sample_fields<E: LookupValue>(row: &[E]) -> [E; WORDS - DRAW_STEP + 1] {
    let mut fields = [row[PRIVATE]; WORDS - DRAW_STEP + 1];
    fields[1..].copy_from_slice(&row[DRAW_STEP..WORDS]);
    for v in &mut fields[1 + VALUE - DRAW_STEP..] {
        *v = *v * (E::constant(1) - row[PRIVATE]);
    }
    fields
}

pub fn populate_sample(row: &mut Row, words: [F; RATE], coefficients: &[Ext4]) -> bool {
    row[WORDS..POLY].copy_from_slice(&words);
    let word: F = (0..RATE).map(|i| row[LANE + i] * words[i]).sum();
    let size = row[SIZE].as_u32();
    let high = word.as_u32() / size;
    if word.as_u32() % size != row[INDEX].as_u32() || high > row[LIMIT].as_u32() {
        return false;
    }
    let slack = row[LIMIT].as_u32() - high;
    for j in 0..BITS {
        row[HIGH + j] = F::new((high >> j) & 1);
        row[SLACK + j] = F::new((slack >> j) & 1);
    }
    for (i, c) in coefficients.iter().enumerate() {
        row[POLY + 4 * i..POLY + 4 * i + 4].copy_from_slice(&c.0);
    }
    let mut acc = Ext4(row[POLY + 16..POLY + 20].try_into().unwrap());
    for i in (0..4).rev() {
        acc = acc.mul_base(row[LAST_POINT])
            + Ext4(row[POLY + 4 * i..POLY + 4 * i + 4].try_into().unwrap());
        row[ACC + 4 * i..ACC + 4 * i + 4].copy_from_slice(&acc.0);
    }
    true
}

pub(super) fn constrain<E: AirField>(r: &[E], n: &[E], f: &mut impl Check<E>) {
    let one = E::from_u32(1);
    for &flag in &r[ACTIVE..=FOLD] {
        f.bit(flag);
    }
    f.bit(r[INPUT]);
    f.bit(r[PRIVATE]);
    f.zero(r[PRIVATE] * (one - r[SAMPLE]));
    f.zero(r[ACTIVE] - r[SPONGE] - r[SAMPLE] - r[LEAF] - r[FOLD] - r[INPUT]);
    input::constrain(r, n, f);
    f.transition((one - r[ACTIVE]) * n[ACTIVE]);
    for &flag in &r[FIRST..=DRAW] {
        f.zero((one - r[SPONGE]) * flag);
    }
    // The schedule lookup fixes resets and payload lengths. Carry all
    // sixteen words across successive operations within a transcript.
    f.first(r[SPONGE] - one);
    f.first(r[STEP] - one);
    f.transition(n[SPONGE] * (one - r[SPONGE]));
    f.transition(n[SPONGE] * (n[STEP] - r[STEP] - one));
    for i in 0..WIDTH {
        f.transition((n[SPONGE] - n[FIRST]) * (n[PRE + i] - r[POST + i]));
        let tag = E::from_u32(if i == WIDTH - 1 { 4 } else { 0 });
        f.zero(r[LEAF] * (r[PRE + i] - tag));
    }
    for i in 0..RATE {
        let filled = r[ROOT] + r[COEFF] - if i < 4 { E::from_u32(0) } else { r[SHORT] };
        f.zero((r[SPONGE] - filled) * r[BLOCK + i]);
        if i >= 4 {
            f.zero(r[LEAF] * r[BLOCK + i]);
        }
    }
    // A field equality alone does not select the canonical integer word.
    // Both quotients are below 2^26, so their sum cannot wrap modulo p.
    let bits = |start: usize| {
        (0..BITS)
            .map(|i| r[start + i] * E::from_u32(1 << i))
            .sum::<E>()
    };
    for &v in &r[HIGH..] {
        f.zero(r[SAMPLE] * v * (v - one));
    }
    let sampled: E = (0..RATE).map(|i| r[LANE + i] * r[WORDS + i]).sum();
    f.zero(r[SAMPLE] * (sampled - r[INDEX] - r[SIZE] * bits(HIGH)));
    f.zero(r[SAMPLE] * (r[LIMIT] - bits(HIGH) - bits(SLACK)));
    for i in 0..4 {
        f.zero(r[SAMPLE] * (one - r[WIDE]) * r[POLY + 16 + i]);
        for j in 0..4 {
            let k = 4 * j + i;
            let next = if j == 3 {
                r[POLY + k + 4]
            } else {
                r[ACC + k + 4]
            };
            f.zero(r[SAMPLE] * (r[ACC + k] - r[POLY + k] - r[LAST_POINT] * next));
        }
        for j in 1..4 {
            f.zero(r[SAMPLE] * (one - r[WIDE]) * r[POLY + 4 * j + i]);
        }
    }
    // 2*x*folded = x*(left+right) + gamma*(left-right) over F[X]/(X^4-11).
    f.zero(r[FOLD] * r[SIDE] * (r[SIDE] - one));
    for k in 0..4 {
        let product = (0..4)
            .map(|i| {
                let j = (k + 4 - i) % 4;
                let scale = if i > k { E::from_base(W) } else { one };
                r[CHALLENGE + i] * (r[LEFT + j] - r[RIGHT + j]) * scale
            })
            .sum::<E>();
        f.zero(
            r[FOLD]
                * (r[X] * (r[RESULT + k] + r[RESULT + k] - r[LEFT + k] - r[RIGHT + k]) - product),
        );
    }
}

pub(super) fn links<E: LookupValue>(r: &[E], emit: &mut Emit<E>) {
    use Flow::{Once, Read, Write};
    let one = E::constant(1);
    let zero = E::constant(0);
    let mut perm = [r[CALL]; 1 + 2 * WIDTH];
    for i in 0..WIDTH {
        perm[i + 1] = r[PRE + i] + if i < RATE { r[BLOCK + i] } else { zero };
    }
    perm[1 + WIDTH..].copy_from_slice(&r[POST..POS]);
    input::links(r, emit);
    emit(B::Permutation, r[SPONGE] + r[LEAF] + r[INPUT], &perm, Read);
    emit(B::FriStep, r[SPONGE], &r[STEP..DATA], Once);
    let mut seed = [r[STEP]; 1 + WIDTH];
    seed[1..].copy_from_slice(&r[PRE..BLOCK]);
    emit(B::FriSeed, r[FIRST], &seed, Once);
    emit(B::FriSample, r[SAMPLE], &sample_fields(r), Once);

    let mut node = [zero; 3 + RATE];
    node[0] = r[TREE];
    node[3..].copy_from_slice(&r[BLOCK..POST]);
    emit(B::MerkleNode, r[ROOT], &node, Read);
    node[1] = r[DEPTH];
    node[2] = r[POS];
    node[3..].copy_from_slice(&r[POST..POST + RATE]);
    emit(B::MerkleNode, r[LEAF], &node, Once);

    let mut block = [r[STEP]; RATE + 1];
    block[1..].copy_from_slice(&r[POST..POST + RATE]);
    emit(B::FriWords, r[DRAW], &block, Write(WORD_USES));
    block[0] = r[DRAW_STEP];
    block[1..].copy_from_slice(&r[WORDS..POLY]);
    emit(B::FriWords, r[SAMPLE], &block, Read);
    block[0] = r[STEP];
    block[1..].copy_from_slice(&r[BLOCK..POST]);
    emit(B::FriCoefficients, r[COEFF], &block, Write(COEFF_USES));
    for i in 0..3 {
        block[0] = r[COEFF_STEP] + E::constant(i as u32);
        block[1..].copy_from_slice(&r[POLY + i * RATE..POLY + (i + 1) * RATE]);
        let gate = if i == 0 {
            r[SAMPLE]
        } else {
            r[SAMPLE] * r[WIDE]
        };
        emit(B::FriCoefficients, gate, &block, Read);
    }
    let mut gamma = [r[TREE], r[DEPTH], r[HALF], zero, zero, zero, zero];
    gamma[3..].copy_from_slice(&r[POST..POST + 4]);
    emit(B::FriGamma, r[GAMMA], &gamma, Write(GAMMA_USES));
    gamma[3..].copy_from_slice(&r[CHALLENGE..LEFT]);
    emit(B::FriGamma, r[FOLD], &gamma, Read);

    let mut leaf = [r[TREE], r[DEPTH], r[POS], zero, zero, zero, zero];
    leaf[3..].copy_from_slice(&r[BLOCK..BLOCK + 4]);
    emit(B::FriValue, r[LEAF], &leaf, Write(READS));
    for (position, start) in [(r[BASE], LEFT), (r[BASE] + r[HALF], RIGHT)] {
        leaf[2] = position;
        leaf[3..].copy_from_slice(&r[start..start + 4]);
        emit(B::FriValue, r[FOLD], &leaf, Read);
    }
    let mut point = [r[START], r[INDEX], r[POINT], zero, zero, zero, zero];
    point[3..].copy_from_slice(&r[VALUE..WORDS]);
    emit(B::FriFold, r[SAMPLE], &point, Once);
    point[..3].copy_from_slice(&[r[END], r[LAST_INDEX], r[LAST_POINT]]);
    point[3..].copy_from_slice(&r[ACC..ACC + 4]);
    emit(B::FriFold, r[SAMPLE], &point, Read);
    let bit = r[SIDE];
    point[..3].copy_from_slice(&[r[TREE], r[BASE] + bit * r[HALF], (one - bit - bit) * r[X]]);
    for i in 0..4 {
        point[3 + i] = r[LEFT + i] + bit * (r[RIGHT + i] - r[LEFT + i]);
    }
    emit(B::FriFold, r[FOLD], &point, Read);
    point[..3].copy_from_slice(&[r[TREE] + one, r[BASE], r[X] * r[X]]);
    point[3..].copy_from_slice(&r[RESULT..RESULT + 4]);
    emit(B::FriFold, r[FOLD], &point, Once);
}

#[cfg(test)]
mod tests {
    use super::*;

    // Evaluate the row constraints inside the trace, before zero padding.
    fn valid(row: Row) -> bool {
        struct Local(bool);
        impl Check<Ext4> for Local {
            fn zero(&mut self, x: Ext4) {
                self.0 &= x.is_zero();
            }
            fn transition(&mut self, x: Ext4) {
                self.zero(x);
            }
            fn first(&mut self, _: Ext4) {}
            fn last(&mut self, _: Ext4) {}
        }
        let mut check = Local(true);
        constrain(
            &row.map(Ext4::from_base),
            &[Ext4::ZERO; COLUMNS],
            &mut check,
        );
        check.0
    }

    #[test]
    fn canonical_words_and_final_polynomial() {
        for log in 5..=27 {
            let size = 1usize << log;
            let words = [F::NEG_ONE; RATE];
            let sample = Sample {
                ordinal: 7,
                index: 0,
                value: Ext4::ONE,
                size,
                tree: 1,
                rounds: log - 4,
                point: F::new(31),
                coefficient_step: 1 + 2 * (log - 4),
                wide: true,
            };
            let mut row = sample.row();
            assert!(populate_sample(&mut row, words, &[Ext4::ONE; 5]));
            assert!(valid(row));
            let mut changed = row;
            changed[HIGH] += F::ONE;
            assert!(!valid(changed));
            let mut changed = row;
            changed[SLACK] = F::ONE;
            assert!(!valid(changed));
            let mut changed = row;
            changed[POLY + 16] += F::ONE;
            assert!(!valid(changed));
            let mut changed = row;
            changed[ACC + 3] += F::ONE;
            assert!(!valid(changed));
            // Word zero has a second field decomposition at p. Its
            // quotient exceeds the public limit for index one.
            row[WORDS + 7] = F::ZERO;
            row[INDEX] = F::ONE;
            row[LIMIT] -= F::ONE;
            assert!(!valid(row));
        }
    }

    #[test]
    fn folds_check_every_extension_coordinate() {
        let value = |n: u32| Ext4(std::array::from_fn(|i| F::new(n + i as u32)));
        for index in [3, 19] {
            let row = fold(1, 5, index, F::new(31), value(1), [value(7), value(17)]);
            assert!(valid(row));
            for i in CHALLENGE..RESULT + 4 {
                let mut changed = row;
                changed[i] += F::ONE;
                assert!(!valid(changed));
            }
            let mut changed = row;
            changed[SIDE] = F::TWO;
            assert!(!valid(changed));
        }
    }
}
