//! One permutation per row. Direct requests use consecutive call IDs.
//! Merkle compressions link to other rows by tree, depth and position.
use super::{B, Check, Emit, Flow};
use zkhol_field::{
    AirField, BabyBear as F, Digest,
    packed::LookupValue,
    poseidon2::{RATE, WIDTH, air},
};

const ACTIVE: usize = 0;
const DIRECT: usize = 1;
const ID: usize = 2;
const DEPTH: usize = 3;
const POSITION: usize = 4;
const LEFT: usize = 5;
const RIGHT: usize = 6;
const STATE: usize = 7;
pub const COLUMNS: usize = STATE + air::COLUMNS;
pub type Row = [F; COLUMNS];

pub(crate) fn names() -> Vec<String> {
    let mut names = [
        "active", "direct", "id", "depth", "position", "left", "right",
    ]
    .map(str::to_owned)
    .to_vec();
    names.extend((0..WIDTH).map(|i| format!("input_{i}")));
    for i in 0..air::SBOXES {
        names.extend([format!("cube_{i}"), format!("seventh_{i}")]);
    }
    names
}

pub fn direct(id: usize, input: [F; WIDTH]) -> (Row, [F; WIDTH]) {
    let mut row = [F::ZERO; COLUMNS];
    row[ACTIVE] = F::ONE;
    row[DIRECT] = F::ONE;
    row[ID] = F::from(id);
    let output = air::populate(input, (&mut row[STATE..]).try_into().unwrap());
    (row, output)
}

/// A selected child is either another compression or a public leaf.
/// The other child is a private sibling from the multiproof.
pub fn parent(
    tree: usize,
    depth: usize,
    position: usize,
    selected: [bool; 2],
    children: [Digest; 2],
) -> (Row, Digest) {
    let mut row = [F::ZERO; COLUMNS];
    row[ACTIVE] = F::ONE;
    row[ID] = F::from(tree);
    row[DEPTH] = F::from(depth);
    row[POSITION] = F::from(position);
    row[LEFT] = F::new(selected[0] as u32);
    row[RIGHT] = F::new(selected[1] as u32);
    let input = std::array::from_fn(|i| children[i / RATE][i % RATE]);
    let output = air::populate(input, (&mut row[STATE..]).try_into().unwrap());
    (row, std::array::from_fn(|i| output[i] + children[0][i]))
}

pub(super) fn constrain<E: AirField>(r: &[E], n: &[E], f: &mut impl Check<E>) {
    let one = E::from_u32(1);
    for i in [ACTIVE, DIRECT, LEFT, RIGHT] {
        f.bit(r[i]);
    }
    // A parent must have at least one selected child. A direct call
    // cannot also be a parent. All other rows are padding.
    let parent = r[ACTIVE] - r[DIRECT];
    f.zero(parent - r[LEFT] - r[RIGHT] + r[LEFT] * r[RIGHT]);
    f.zero((one - parent) * r[DEPTH]);
    f.zero((one - parent) * r[POSITION]);
    f.first(r[DIRECT] * (r[ID] - one));
    f.transition(n[DIRECT] * (one - r[DIRECT]));
    f.transition(n[DIRECT] * (n[ID] - r[ID] - one));
    let inactive = one - r[ACTIVE];
    f.transition(inactive * n[ACTIVE]);
    f.zero(inactive * r[ID]);
    for &word in &r[STATE..STATE + WIDTH] {
        f.zero(inactive * word);
    }
    air::evaluate_padded(r[STATE..].try_into().unwrap(), r[ACTIVE], |v| f.zero(v));
}

pub(super) fn links<E: LookupValue>(r: &[E], emit: &mut Emit<E>) {
    let input = &r[STATE..STATE + WIDTH];
    let output = air::output(r[STATE..].try_into().unwrap());
    let mut call = [r[ID]; 1 + 2 * WIDTH];
    call[1..=WIDTH].copy_from_slice(input);
    call[1 + WIDTH..].copy_from_slice(&output);
    emit(B::Permutation, r[DIRECT], &call, Flow::Once);

    let mut node = [r[ID]; 3 + RATE];
    node[1] = r[DEPTH];
    node[2] = r[POSITION];
    for i in 0..RATE {
        node[3 + i] = output[i] + input[i];
    }
    emit(B::MerkleNode, r[ACTIVE] - r[DIRECT], &node, Flow::Once);
    node[1] = node[1] + E::constant(1);
    node[2] = node[2] + node[2];
    node[3..].copy_from_slice(&input[..RATE]);
    emit(B::MerkleNode, r[LEFT], &node, Flow::Read);
    node[2] = node[2] + E::constant(1);
    node[3..].copy_from_slice(&input[RATE..]);
    emit(B::MerkleNode, r[RIGHT], &node, Flow::Read);
}
