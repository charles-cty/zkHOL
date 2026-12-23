use super::*;
use crate::air::eval_chip_full_air;

fn sample(i: usize) -> F {
    F::from_u64((i as u64 + 1337).wrapping_mul(0x9e3779b97f4a7c15))
}

fn ext(i: usize) -> Ext4 {
    Ext4(std::array::from_fn(|j| sample(4 * i + j)))
}

#[test]
fn all_chips_match_scalar_ood_and_deep_formulas() {
    let n = 8;
    let blowup = 4;
    let size = n * blowup;
    let omega = F::two_adic_generator(5);
    let g_last = F::two_adic_generator(3).inv();
    let challenges = Challenges {
        claimed_sum: ext(1),
        zeta: ext(2),
        alpha: ext(3),
        beta: ext(4),
        lambda: ext(5),
    };
    let matrix = |width: usize, offset: usize| -> Vec<Vec<_>> {
        (0..width)
            .map(|k| (0..size).map(|i| sample(offset + k * size + i)).collect())
            .collect()
    };
    for chip in ChipKind::ALL {
        let main = matrix(chip.num_cols(), 0);
        let aux = matrix(chip.num_aux_cols(), 3000);
        let quotient = matrix(12, 6000);
        let main_slices: Vec<&[F]> = main.iter().map(Vec::as_slice).collect();
        let aux_slices: Vec<&[F]> = aux.iter().map(Vec::as_slice).collect();
        let quot_slices: Vec<&[F]> = quotient.iter().map(Vec::as_slice).collect();
        let coset = Coset {
            lease: None,
            domain_size: n,
            chip,
            main: &main_slices,
            aux: &aux_slices,
            blowup,
            g_last,
            points: (0..size)
                .map(|i| F::new(31) * omega.pow(i as u64))
                .collect(),
        };
        let common = main.len() + aux.len();
        let d = Deep {
            quotient: &quot_slices,
            z: ext(7),
            gz: ext(7).mul_base(g_last.inv()),
            eta: ext(8),
            at_z: &(0..common + 12).map(ext).collect::<Vec<_>>(),
            at_gz: &(100..100 + common).map(ext).collect::<Vec<_>>(),
        };
        let row = |cols: &[Vec<F>], i: usize| {
            cols.iter()
                .map(|c| Ext4::from_base(c[i]))
                .collect::<Vec<_>>()
        };
        let mut reference = Vec::new();
        let mut deep = Vec::new();
        for (i, &x) in coset.points.iter().enumerate() {
            let x = Ext4::from_base(x);
            let mut folder = ConstraintFolder::new(x, n, g_last, challenges.lambda);
            let j = (i + blowup) % size;
            eval_chip_full_air(
                chip,
                &row(&main, i),
                &row(&main, j),
                &row(&aux, i),
                &row(&aux, j),
                challenges.claimed_sum,
                challenges.zeta,
                challenges.alpha,
                challenges.beta,
                &mut folder,
            );
            reference.push(folder.acc);
            let mut power = Ext4::ONE;
            let mut a = Ext4::ZERO;
            let mut b = Ext4::ZERO;
            for (k, col) in main.iter().chain(&aux).chain(&quotient).enumerate() {
                let v = Ext4::from_base(col[i]);
                a += power * (v - d.at_z[k]);
                if k < common {
                    b += power * (v - d.at_gz[k]);
                }
                power *= d.eta;
            }
            deep.push(a / (x - d.z) + b / (x - d.gz));
        }
        assert_eq!(
            coset.quotient_for::<F>(&challenges, quotient_block_generic::<F>),
            reference,
            "{chip:?}"
        );
        assert_eq!(
            coset.deep_for::<F>(&d, deep_tile_generic::<F>),
            deep,
            "{chip:?}"
        );
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2() {
            assert_eq!(
                coset.quotient_for::<Packed8>(&challenges, |ctx, sc, b, dst| unsafe {
                    quotient_block_avx2(ctx, sc, b, dst)
                }),
                reference,
                "{chip:?}"
            );
            assert_eq!(
                coset.deep_for::<Packed8>(&d, |ctx, den, start, dst| unsafe {
                    deep_tile_avx2(ctx, den, start, dst)
                }),
                deep,
                "{chip:?}"
            );
        }
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx512() {
            assert_eq!(
                coset.quotient_for::<Packed16>(&challenges, |ctx, sc, b, dst| unsafe {
                    quotient_block_avx512(ctx, sc, b, dst)
                }),
                reference,
                "{chip:?}"
            );
            assert_eq!(
                coset.deep_for::<Packed16>(&d, |ctx, den, start, dst| unsafe {
                    deep_tile_avx512(ctx, den, start, dst)
                }),
                deep,
                "{chip:?}"
            );
        }
    }
}
