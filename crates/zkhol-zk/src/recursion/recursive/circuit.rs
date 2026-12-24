//! Compile the shared AIR into a fixed sequence of quartic operations.
//! Only literal constants can affect the instruction sequence.
use super::*;
use std::{
    cell::RefCell,
    iter::Sum,
    ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub},
};
use zkhol_field::{AirField, poseidon2_permute};
use zkhol_ir::semantics::circuit as op;

#[derive(Clone, Copy)]
pub(super) struct Wire {
    id: usize,
    pub value: Ext4,
}

pub(super) type Pair = [Wire; 2];
pub(super) type Code = [F; op::CODE];

#[derive(Default)]
pub(super) struct Circuit {
    pub gates: usize,
    pub calls: usize,
    pub code: Vec<Code>,
    pub values: Vec<Ext4>,
    pub hashes: Vec<[F; 16]>,
    pub valid: bool,
}

thread_local! {
    static BUILD: RefCell<Option<Circuit>> = const { RefCell::new(None) };
}

fn edit<T>(f: impl FnOnce(&mut Circuit) -> T) -> T {
    BUILD.with_borrow_mut(|slot| f(slot.as_mut().expect("scoped verifier compiler")))
}

pub(super) fn build(
    size: Option<(usize, usize)>,
    witness: bool,
    run: impl FnOnce() -> Result<(), StarkError>,
) -> Result<Circuit, StarkError> {
    let (gates, calls) = size.unwrap_or_default();
    let state = Circuit {
        code: Vec::with_capacity(gates),
        values: Vec::with_capacity(if witness { gates } else { 0 }),
        hashes: Vec::with_capacity(if witness { calls } else { 0 }),
        valid: true,
        ..Circuit::default()
    };
    BUILD.with_borrow_mut(|slot| assert!(slot.replace(state).is_none()));
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            BUILD.with_borrow_mut(|slot| {
                slot.take();
            });
        }
    }
    let _guard = Guard;
    let result = run();
    let c = BUILD.with_borrow_mut(|slot| slot.take().unwrap());
    result?;
    if c.gates > MAX_RULE_ROWS
        || c.calls > MAX_RULE_ROWS
        || size.is_some_and(|s| s != (c.gates, c.calls))
        || (witness && !c.valid)
    {
        return Err(invalid());
    }
    Ok(c)
}

impl Circuit {
    fn push(&mut self, op: usize, arg: [F; 4], value: Ext4) -> Wire {
        self.gates += 1;
        if self.code.capacity() != 0 {
            let mut row = [F::ZERO; op::CODE];
            row[0] = F::ONE;
            row[op::ID] = F::from(self.gates);
            row[op::OP] = F::from(op);
            row[op::ARG..].copy_from_slice(&arg);
            self.code.push(row);
        }
        if self.values.capacity() != 0 {
            self.values.push(value);
        }
        Wire {
            id: self.gates,
            value,
        }
    }

    fn read(&mut self, w: Wire) -> F {
        let id = if w.id == 0 {
            self.push(op::CONSTANT, w.value.0, w.value).id
        } else {
            w.id
        };
        if !self.code.is_empty() {
            self.code[id - 1][op::READS] += F::ONE;
        }
        F::from(id)
    }

    #[cfg(feature = "prover")]
    pub fn gate(&self, i: usize) -> [F; op::WIDTH] {
        let row = self.code[i];
        let read = |j: usize| self.values[row[op::ARG + j].as_u32() as usize - 1];
        let kind = row[op::OP].as_u32() as usize;
        let a = if matches!(kind, op::CONSTANT | op::PRIVATE | op::PUBLIC | op::RECEIVE) {
            Ext4::ZERO
        } else {
            read(0)
        };
        let b = if matches!(kind, op::ADD | op::SUB | op::MUL | op::EQUAL) {
            read(1)
        } else {
            Ext4::ZERO
        };
        op::gate(row, a, b, self.values[i])
    }
}

impl Wire {
    pub const ZERO: Self = Self {
        id: 0,
        value: Ext4::ZERO,
    };
    pub const ONE: Self = Self {
        id: 0,
        value: Ext4::ONE,
    };
    pub fn num(x: usize) -> Self {
        Self::from_base(F::from(x))
    }

    pub fn private(v: Ext4) -> Self {
        edit(|c| c.push(op::PRIVATE, [F::ZERO; 4], v))
    }
    pub fn public(i: usize, v: Ext4) -> Self {
        edit(|c| c.push(op::PUBLIC, [F::from(i), F::ZERO, F::ZERO, F::ZERO], v))
    }
    pub fn limb(self, i: usize) -> Self {
        let v = Ext4::from_base(self.value.0[i]);
        if self.id == 0 {
            return Self::from_ext(v);
        }
        edit(|c| {
            let a = c.read(self);
            c.push(op::LIMB + i, [a, F::ZERO, F::ZERO, F::ZERO], v)
        })
    }
    fn binary(self, op: usize, b: Self, v: Ext4) -> Self {
        if self.id == 0 && b.id == 0 {
            return Self::from_ext(v);
        }
        edit(|c| {
            let args = [c.read(self), c.read(b), F::ZERO, F::ZERO];
            c.push(op, args, v)
        })
    }
    pub fn equal(self, b: Self) {
        edit(|c| c.valid &= self.value == b.value);
        self.binary(op::EQUAL, b, Ext4::ZERO);
    }
    pub fn inv(self) -> Self {
        let value = self.value.try_inv();
        edit(|c| {
            c.valid &= value.is_some();
            let a = c.read(self);
            c.push(
                op::INV,
                [a, F::ZERO, F::ZERO, F::ZERO],
                value.unwrap_or_default(),
            )
        })
    }
    pub fn square(self) -> Self {
        self * self
    }
    pub fn pow2(self, log: usize) -> Self {
        (0..log).fold(self, |x, _| x.square())
    }
    pub fn quartic(self) {
        // W is a quadratic non-residue in the base field.
        (self.limb(1).square() - Self::from_base(zkhol_field::W) * self.limb(3).square()).inv();
    }
    pub fn select(self, a: Self, b: Self) -> Self {
        a + self * (b - a)
    }
    fn constant(self, x: Ext4) -> bool {
        self.id == 0 && self.value == x
    }
}

impl AirField for Wire {
    fn from_ext(value: Ext4) -> Self {
        Self { id: 0, value }
    }
    fn from_base(x: F) -> Self {
        Self::from_ext(Ext4::from_base(x))
    }
}
impl Add for Wire {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        if self.constant(Ext4::ZERO) {
            return b;
        }
        if b.constant(Ext4::ZERO) {
            return self;
        }
        self.binary(op::ADD, b, self.value + b.value)
    }
}
impl Sub for Wire {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        if b.constant(Ext4::ZERO) {
            return self;
        }
        self.binary(op::SUB, b, self.value - b.value)
    }
}
impl Mul for Wire {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        if self.constant(Ext4::ONE) {
            return b;
        }
        if b.constant(Ext4::ONE) {
            return self;
        }
        if self.constant(Ext4::ZERO) || b.constant(Ext4::ZERO) {
            return Self::ZERO;
        }
        self.binary(op::MUL, b, self.value * b.value)
    }
}
impl Neg for Wire {
    type Output = Self;
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}
impl AddAssign for Wire {
    fn add_assign(&mut self, b: Self) {
        *self = *self + b;
    }
}
impl MulAssign for Wire {
    fn mul_assign(&mut self, b: Self) {
        *self = *self * b;
    }
}
impl Sum for Wire {
    fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
        it.fold(Self::ZERO, Add::add)
    }
}

pub(super) fn pack(words: &[Wire]) -> Wire {
    words
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let mut unit = Ext4::ZERO;
            unit.0[i] = F::ONE;
            x * Wire::from_ext(unit)
        })
        .sum()
}

pub(super) fn digest(d: Digest) -> [Ext4; 2] {
    std::array::from_fn(|i| Ext4(d[i * 4..i * 4 + 4].try_into().unwrap()))
}

fn permute(state: [Wire; 4]) -> [Wire; 4] {
    edit(|c| {
        let offset = c.calls * 8;
        c.calls += 1;
        let mut words = std::array::from_fn(|i| state[i / 4].value.0[i % 4]);
        if c.hashes.capacity() != 0 {
            c.hashes.push(words);
        }
        for (i, x) in state.into_iter().enumerate() {
            let arg = [c.read(x), F::from(offset + i), F::ZERO, F::ZERO];
            c.push(op::SEND, arg, x.value);
        }
        if c.values.capacity() != 0 {
            poseidon2_permute(&mut words);
        }
        std::array::from_fn(|i| {
            let arg = [F::ZERO, F::from(offset + 4 + i), F::ZERO, F::ZERO];
            c.push(
                op::RECEIVE,
                arg,
                Ext4(words[4 * i..4 * i + 4].try_into().unwrap()),
            )
        })
    })
}

pub(super) fn compress(a: Pair, b: Pair) -> Pair {
    let out = permute([a[0], a[1], b[0], b[1]]);
    [out[0] + a[0], out[1] + a[1]]
}

#[derive(Clone, Copy)]
pub(super) struct Sponge([Wire; 4]);

impl Sponge {
    pub fn new(domain: &[u8]) -> Self {
        let mut s = Self([Wire::ZERO; 4]);
        s.block(&digest(poseidon2_hash_bytes(domain)).map(Wire::from_ext));
        s
    }
    fn block(&mut self, input: &[Wire]) {
        for (v, &x) in self.0.iter_mut().zip(input) {
            *v += x;
        }
        self.0 = permute(self.0);
    }
    /// Keep the original word count when the final quartet needs padding.
    pub fn base_phase(&mut self, words: &[Wire]) -> Pair {
        for block in words.chunks(8) {
            let fields = block.chunks(4).map(pack).collect::<Vec<_>>();
            self.block(&fields);
        }
        if words.len().is_multiple_of(8) {
            self.block(&[]);
        }
        [self.0[0], self.0[1]]
    }

    /// A full absorb block permutes immediately. Squeezing after it
    /// requires another permutation, including for an empty phase.
    pub fn phase(&mut self, words: &[Wire]) -> Pair {
        let mut blocks = words.chunks_exact(2);
        for b in blocks.by_ref() {
            self.block(b);
        }
        self.block(blocks.remainder());
        [self.0[0], self.0[1]]
    }
    pub fn hash(words: &[Wire], len: usize) -> Pair {
        let mut s = Self([Wire::ZERO; 4]);
        s.0[3] = Wire::from_ext(Ext4([F::ZERO, F::ZERO, F::ZERO, F::from(len)]));
        for b in words.chunks(2) {
            s.block(b);
        }
        [s.0[0], s.0[1]]
    }
}
