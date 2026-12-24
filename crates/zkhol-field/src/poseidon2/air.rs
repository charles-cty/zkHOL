//! Degree-three constraints for one whole Poseidon2 permutation per row.
//! Inputs and S-box witnesses are trace columns. Outputs remain linear
//! expressions for the consumer that connects permutations to each other.
use super::{ROUNDS_F, ROUNDS_P, WIDTH, constants, external_linear_layer};
use crate::{BabyBear as F, packed::LookupValue};

pub const SBOXES: usize = WIDTH * ROUNDS_F + ROUNDS_P;
pub const COLUMNS: usize = WIDTH + 2 * SBOXES;
pub type Row<E> = [E; COLUMNS];

fn rounds<E: LookupValue>(
    mut state: [E; WIDTH],
    active: E,
    mut sbox: impl FnMut(E) -> E,
) -> [E; WIDTH] {
    let c = constants();
    external_linear_layer(&mut state);
    for (r, round) in c.ext_rc.iter().enumerate() {
        if r == ROUNDS_F / 2 {
            for rc in c.int_rc {
                state[0] = sbox(state[0] + active * E::constant(rc.as_u32()));
                let sum = state.iter().copied().fold(E::constant(0), |a, b| a + b);
                for (word, d) in state.iter_mut().zip(c.int_diag_m1) {
                    *word = sum + *word * E::constant(d.as_u32());
                }
            }
        }
        for (word, rc) in state.iter_mut().zip(round) {
            *word = sbox(*word + active * E::constant(rc.as_u32()));
        }
        external_linear_layer(&mut state);
    }
    state
}

/// Write both intermediate powers for each S-box in execution order.
pub fn populate(input: [F; WIDTH], row: &mut Row<F>) -> [F; WIDTH] {
    row[..WIDTH].copy_from_slice(&input);
    let mut powers = row[WIDTH..].chunks_exact_mut(2);
    let output = rounds(input, F::ONE, |x| {
        let cube = x.square() * x;
        let seventh = cube.square() * x;
        powers.next().unwrap().copy_from_slice(&[cube, seventh]);
        seventh
    });
    debug_assert_eq!(powers.len(), 0);
    output
}

/// Supply an all-row constraint sink. Each S-box uses two fresh variables
/// so that the degree stays at three through all full and partial rounds.
pub fn evaluate<E: LookupValue>(row: &Row<E>, zero: impl FnMut(E)) -> [E; WIDTH] {
    evaluate_padded(row, E::constant(1), zero)
}

/// Multiply only the round constants by the active bit. With zero input,
/// inactive rows then have zero witnesses and keep the same degree bound.
pub fn evaluate_padded<E: LookupValue>(
    row: &Row<E>,
    active: E,
    mut zero: impl FnMut(E),
) -> [E; WIDTH] {
    let mut powers = row[WIDTH..].chunks_exact(2);
    let state = std::array::from_fn(|i| row[i]);
    rounds(state, active, |x| {
        let pair = powers.next().unwrap();
        zero(pair[0] - x * x * x);
        zero(pair[1] - pair[0] * pair[0] * x);
        pair[1]
    })
}

/// The final external layer is linear in the last full round's seventh powers.
pub fn output<E: LookupValue>(row: &Row<E>) -> [E; WIDTH] {
    let mut state = std::array::from_fn(|i| row[COLUMNS - 2 * WIDTH + 2 * i + 1]);
    external_linear_layer(&mut state);
    state
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ext4, poseidon2_permute};

    #[test]
    fn rows_match_native_permutations_and_extension_evaluation() {
        let mut row = [F::ZERO; COLUMNS];
        for i in 0..32 {
            let mut state = std::array::from_fn(|j| match i {
                0 => F::ZERO,
                1 => F::NEG_ONE,
                _ => F::from_u64(((i * WIDTH + j) as u64).wrapping_mul(0x9e3779b97f4a7c15)),
            });
            let output = populate(state, &mut row);
            poseidon2_permute(&mut state);
            assert_eq!(state, output);
            assert_eq!(state, super::output(&row));
            let mut checked = 0;
            let computed = evaluate(&row.map(Ext4::from_base), |v| {
                assert_eq!(v, Ext4::ZERO);
                checked += 1;
            });
            assert_eq!(checked, 2 * SBOXES);
            assert_eq!(computed, state.map(Ext4::from_base));
        }
    }

    #[test]
    fn every_intermediate_is_constrained() {
        let mut row = [F::ZERO; COLUMNS];
        populate([F::ONE; WIDTH], &mut row);
        for i in WIDTH..COLUMNS {
            row[i] += F::ONE;
            let mut valid = true;
            evaluate(&row, |v| valid &= v.is_zero());
            assert!(!valid, "unconstrained column {i}");
            row[i] -= F::ONE;
        }
    }
}
