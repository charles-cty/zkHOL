use zkhol_field::{
    BabyBear as F, Ext4, NttPlan, P,
    poseidon2::{self, ZERO_DIGEST, poseidon2_compress, poseidon2_hash},
};

fn sample(i: usize) -> F {
    match i % 13 {
        0 => F::ZERO,
        1 => F::ONE,
        2 => F::new(P - 1),
        _ => F::from_u64((i as u64).wrapping_mul(0x9e3779b97f4a7c15)),
    }
}

#[test]
fn packed_poseidon_matches_scalar_including_tails() {
    for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 47, 65] {
        for cols in [1, 7, 8, 9, 16, 19, 51] {
            let matrix: Vec<Vec<_>> = (0..cols)
                .map(|c| (0..n).map(|r| sample(c * n + r)).collect())
                .collect();
            let hashes = poseidon2::hash_matrix_rows(&matrix);
            assert_eq!(hashes.len(), n);
            for (r, digest) in hashes.iter().enumerate() {
                let row: Vec<_> = matrix.iter().map(|col| col[r]).collect();
                assert_eq!(*digest, poseidon2_hash(&row), "n={n}, cols={cols}, row={r}");
            }
        }
        let values: Vec<_> = (0..2 * n)
            .map(|i| Ext4(std::array::from_fn(|j| sample(4 * i + j))))
            .collect();
        let leaves = poseidon2::hash_ext4_rows(&values);
        for (v, digest) in values.iter().zip(&leaves) {
            assert_eq!(*digest, poseidon2_hash(&v.0));
        }
        let mut parents = vec![ZERO_DIGEST; n];
        poseidon2::compress_pairs(&leaves, &mut parents);
        for (pair, digest) in leaves.chunks_exact(2).zip(parents) {
            assert_eq!(digest, poseidon2_compress(&pair[0], &pair[1]));
        }
    }
}

#[test]
fn fused_ntt_matches_scalar_stages_in_both_directions() {
    for log_n in [0, 1, 2, 3, 4, 5, 8, 12] {
        let plan = NttPlan::new(log_n);
        for inverse in [false, true] {
            let mut actual: Vec<_> = (0..plan.n).map(sample).collect();
            let mut expected = actual.clone();
            zkhol_field::ntt::bit_reverse_in_place(&mut expected);
            let stages = if inverse {
                &plan.inv_twiddles
            } else {
                &plan.fwd_twiddles
            };
            for tw in stages {
                for chunk in expected.chunks_exact_mut(2 * tw.len()) {
                    let (lo, hi) = chunk.split_at_mut(tw.len());
                    for k in 0..tw.len() {
                        let v = hi[k] * F::from_monty(tw[k]);
                        (lo[k], hi[k]) = (lo[k] + v, lo[k] - v);
                    }
                }
            }
            if inverse {
                for x in &mut expected {
                    *x *= plan.inv_n;
                }
                plan.inverse(&mut actual);
            } else {
                plan.forward(&mut actual);
            }
            assert_eq!(actual, expected, "log_n={log_n}, inverse={inverse}");
        }
        let src: Vec<_> = (0..plan.n).map(sample).collect();
        let mut expected = src.clone();
        plan.inverse_column(&mut expected);
        assert_eq!(plan.inverse_column_from_slice(&src), expected);
    }
}

#[test]
fn streaming_row_hash_state_matches_batch_and_merkle_root() {
    for n in [1, 8, 16, 64, 512, 2048] {
        for cols in [1, 7, 8, 9, 17, 59] {
            let matrix: Vec<Vec<_>> = (0..cols)
                .map(|c| (0..n).map(|r| sample(c * n + r)).collect())
                .collect();
            let want_leaves = poseidon2::hash_matrix_rows(&matrix);
            let mut state = poseidon2::RowHashState::new(n, cols);
            state.absorb_columns(&matrix);
            let mut got_leaves = vec![ZERO_DIGEST; n];
            state.finish_into(&mut got_leaves);
            assert_eq!(got_leaves, want_leaves, "leaves n={n}, cols={cols}");

            let mut state2 = poseidon2::RowHashState::new(n, cols);
            for col in &matrix {
                state2.absorb_column(col);
            }
            let got_root = state2.finish_root();
            let mut layer = want_leaves;
            while layer.len() > 1 {
                layer = layer
                    .chunks_exact(2)
                    .map(|p| poseidon2_compress(&p[0], &p[1]))
                    .collect();
            }
            assert_eq!(got_root, layer[0], "root n={n}, cols={cols}");
        }
    }
}
