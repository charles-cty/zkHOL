//! Fixed verifier instructions, extension arithmetic and Poseidon2 ports.
//! The verification key pins the instruction table's main commitment.
use super::{B, Check, Emit, Flow};
use zkhol_field::{AirField, BabyBear as F, Ext4, W, packed::LookupValue, poseidon2::air};

pub const CODE: usize = 8;
pub const ID: usize = 1;
pub const READS: usize = 2;
pub const OP: usize = 3;
pub const ARG: usize = 4;
pub const ADD: usize = CODE;
pub const SUB: usize = ADD + 1;
pub const MUL: usize = SUB + 1;
pub const INV: usize = MUL + 1;
pub const EQUAL: usize = INV + 1;
pub const CONSTANT: usize = EQUAL + 1;
pub const PRIVATE: usize = CONSTANT + 1;
pub const PUBLIC: usize = PRIVATE + 1;
pub const SEND: usize = PUBLIC + 1;
pub const RECEIVE: usize = SEND + 1;
pub const LIMB: usize = RECEIVE + 1;
const LEFT: usize = LIMB + 4;
const RIGHT: usize = LEFT + 4;
const OUT: usize = RIGHT + 4;
pub const WIDTH: usize = OUT + 4;
pub const HASH: usize = 2 + air::COLUMNS;

pub fn gate(code: [F; CODE], left: Ext4, right: Ext4, output: Ext4) -> [F; WIDTH] {
    let mut row = [F::ZERO; WIDTH];
    row[..CODE].copy_from_slice(&code);
    row[code[OP].as_u32() as usize] = F::ONE;
    row[LEFT..RIGHT].copy_from_slice(&left.0);
    row[RIGHT..OUT].copy_from_slice(&right.0);
    row[OUT..].copy_from_slice(&output.0);
    row
}

pub fn permutation(index: usize, input: [F; 16]) -> [F; HASH] {
    let mut row = [F::ZERO; HASH];
    row[0] = F::ONE;
    row[1] = F::from(index);
    air::populate(input, (&mut row[2..]).try_into().unwrap());
    row
}

pub(super) fn arithmetic<E: AirField>(r: &[E], f: &mut impl Check<E>) {
    let one = E::from_u32(1);
    f.bit(r[0]);
    for &s in &r[CODE..LEFT] {
        f.bit(s);
    }
    f.zero(r[0] - r[CODE..LEFT].iter().copied().sum());
    f.zero(r[OP] - (CODE..LEFT).map(|i| r[i] * E::from_u32(i as u32)).sum());
    f.zero((one - r[0]) * r[READS]);
    for k in 0..4 {
        let a = r[LEFT + k];
        let b = r[RIGHT + k];
        let c = r[OUT + k];
        f.zero(r[ADD] * (a + b - c));
        f.zero(r[SUB] * (a - b - c));
        f.zero(r[EQUAL] * (a - b));
        f.zero(r[CONSTANT] * (r[ARG + k] - c));
        f.zero(r[SEND] * (a - c));
        let product = |offset| {
            (0..4)
                .map(|i| {
                    let scale = if i > k { E::from_base(W) } else { one };
                    r[LEFT + i] * r[offset + (k + 4 - i) % 4] * scale
                })
                .sum::<E>()
        };
        f.zero(r[MUL] * (product(RIGHT) - c));
        f.zero(r[INV] * (product(OUT) - E::from_u32((k == 0) as u32)));
        for j in 0..4 {
            let limb = if k == 0 { r[LEFT + j] } else { E::from_u32(0) };
            f.zero(r[LIMB + j] * (limb - c));
        }
    }
}

pub(super) fn arithmetic_links<E: LookupValue>(r: &[E], emit: &mut Emit<E>) {
    let binary = r[ADD] + r[SUB] + r[MUL] + r[EQUAL];
    let unary = r[INV] + r[SEND] + r[LIMB] + r[LIMB + 1] + r[LIMB + 2] + r[LIMB + 3];
    emit(B::VerifierCode, r[0], &r[..CODE], Flow::Read);
    let tuple = |id, start| [id, r[start], r[start + 1], r[start + 2], r[start + 3]];
    emit(
        B::VerifierWire,
        binary + unary,
        &tuple(r[ARG], LEFT),
        Flow::Read,
    );
    emit(
        B::VerifierWire,
        binary,
        &tuple(r[ARG + 1], RIGHT),
        Flow::Read,
    );
    emit(
        B::VerifierWire,
        r[0],
        &tuple(r[ID], OUT),
        Flow::Write(READS),
    );
    emit(
        B::VerifierPort,
        r[SEND] + r[RECEIVE],
        &tuple(r[ARG + 1], OUT),
        Flow::Read,
    );
    emit(
        B::VerifierPublic,
        r[PUBLIC],
        &tuple(r[ARG], OUT),
        Flow::Read,
    );
}

pub(super) fn hash<E: AirField>(r: &[E], n: &[E], f: &mut impl Check<E>) {
    let one = E::from_u32(1);
    f.bit(r[0]);
    f.first(r[1]);
    f.transition((one - r[0]) * n[0]);
    f.transition(n[0] * (n[1] - r[1] - one));
    air::evaluate_padded(r[2..].try_into().unwrap(), r[0], |x| f.zero(x));
}

pub(super) fn hash_links<E: LookupValue>(r: &[E], emit: &mut Emit<E>) {
    let output = air::output(r[2..].try_into().unwrap());
    for (i, chunk) in r[2..18]
        .chunks_exact(4)
        .chain(output.chunks_exact(4))
        .enumerate()
    {
        let port = r[1] * E::constant(8) + E::constant(i as u32);
        emit(
            B::VerifierPort,
            r[0],
            &[port, chunk[0], chunk[1], chunk[2], chunk[3]],
            Flow::Once,
        );
    }
}
