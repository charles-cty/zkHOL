pub mod babybear;
pub mod ext4;
pub mod ntt;
pub mod packed;
pub mod poseidon2;
pub mod simd;

pub use babybear::{BabyBear, GENERATOR, P, TWO_ADICITY};
pub use packed::{AirField, PackedBabyBear, PackedExt4};
pub use ext4::{Ext4, W};
pub use ntt::{NttPlan, coset_lde, coset_lde_fast, eval_on_domain_at_ext4, eval_poly_ext4, ntt_forward, ntt_inverse};
pub use poseidon2::{Digest, Transcript, ZERO_DIGEST, poseidon2_compress, poseidon2_hash, poseidon2_hash_bytes, poseidon2_permute};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::babybear::{MONTY_R, monty_mul};

    #[test]
    fn test_babybear_prime_and_generator() {
        // P - 1 = 15 * 2^27
        let pm1 = (P - 1) as u64;
        assert_eq!(pm1, 15u64 << 27);

        let g = BabyBear::new(GENERATOR);
        assert_eq!(g.pow(pm1), BabyBear::ONE);
        assert_eq!(g.pow(pm1 / 2), BabyBear::NEG_ONE);
        assert_ne!(g.pow(pm1 / 3), BabyBear::ONE);
        assert_ne!(g.pow(pm1 / 5), BabyBear::ONE);

        // Two-adic generator order check
        for k in 1..=16 {
            let w = BabyBear::two_adic_generator(k);
            assert_eq!(w.pow(1u64 << k), BabyBear::ONE);
            assert_eq!(w.pow(1u64 << (k - 1)), BabyBear::NEG_ONE);
        }
    }

    #[test]
    fn test_babybear_arith_and_monty() {
        let samples = [
            0u32,
            1,
            2,
            31,
            123456789,
            P - 1,
            P - 2,
            P / 2,
            0x3fff_ffff,
        ];
        for &a in &samples {
            let fa = BabyBear::new(a);
            if a != 0 {
                assert_eq!(fa * fa.inv(), BabyBear::ONE);
            }
            for &b in &samples {
                let fb = BabyBear::new(b);
                assert_eq!((fa + fb) - fb, fa);
                assert_eq!((fa - fb) + fb, fa);
                let am = fa.to_monty();
                let bm = fb.to_monty();
                let cm = monty_mul(am, bm);
                assert_eq!(BabyBear::from_monty(cm), fa * fb);
            }
        }
    }

    #[test]
    fn test_ext4_irreducibility_and_inv() {
        // W = 11 must be a quadratic non-residue mod P (hence X^4 - 11 is irreducible over F_p)
        assert_eq!(W.pow(((P - 1) / 2) as u64), BabyBear::NEG_ONE);

        let a = Ext4::new(
            BabyBear::new(12345),
            BabyBear::new(67890),
            BabyBear::new(P - 7),
            BabyBear::new(42),
        );
        let b = Ext4::new(
            BabyBear::new(9999991),
            BabyBear::new(1),
            BabyBear::new(0),
            BabyBear::new(P - 1),
        );
        assert_eq!(a * a.inv(), Ext4::ONE);
        assert_eq!(b * b.inv(), Ext4::ONE);
        assert_eq!((a * b) * b.inv(), a);

        let vals = vec![a, Ext4::ZERO, b, a + b, a - b];
        let invs = Ext4::batch_inverse(&vals);
        assert_eq!(invs[1], Ext4::ZERO);
        for (i, &v) in vals.iter().enumerate() {
            if !v.is_zero() {
                assert_eq!(v * invs[i], Ext4::ONE);
            }
        }
    }

    #[test]
    fn test_simd_matches_scalar() {
        for len in [0, 1, 7, 8, 9, 15, 16, 31, 32, 65, 257] {
            let mut a = Vec::with_capacity(len);
            let mut b = Vec::with_capacity(len);
            let mut tw_monty = Vec::with_capacity(len);
            let monty_r = BabyBear::new_checked(MONTY_R);
            for i in 0..len {
                let x = BabyBear::from_u64((i as u64).wrapping_mul(2654435761) + 7);
                let y = BabyBear::from_u64((i as u64).wrapping_mul(11400714819323198485) + P as u64 - 3);
                a.push(x);
                b.push(y);
                tw_monty.push((y * monty_r).0);
            }

            let mut dst_add = vec![BabyBear::ZERO; len];
            let mut dst_sub = vec![BabyBear::ZERO; len];
            let mut dst_mul = vec![BabyBear::ZERO; len];
            simd::add_slice(&mut dst_add, &a, &b);
            simd::sub_slice(&mut dst_sub, &a, &b);
            simd::mul_slice(&mut dst_mul, &a, &b);

            let mut scaled = a.clone();
            let s = BabyBear::new(987654321);
            simd::scale_slice_in_place(&mut scaled, s);

            let mut u = a.clone();
            let mut v = b.clone();
            simd::butterfly_slice(&mut u, &mut v, &tw_monty);

            for i in 0..len {
                assert_eq!(dst_add[i], a[i] + b[i], "add mismatch at len={len} i={i}");
                assert_eq!(dst_sub[i], a[i] - b[i], "sub mismatch at len={len} i={i}");
                assert_eq!(dst_mul[i], a[i] * b[i], "mul mismatch at len={len} i={i}");
                assert_eq!(scaled[i], a[i] * s, "scale mismatch at len={len} i={i}");
                let t = b[i] * b[i];
                assert_eq!(u[i], a[i] + t, "butterfly u mismatch at len={len} i={i}");
                assert_eq!(v[i], a[i] - t, "butterfly v mismatch at len={len} i={i}");
            }
        }
    }

    #[test]
    fn test_ntt_lde_and_ood_eval() {
        for log_n in [1, 2, 4, 8, 10] {
            let n = 1usize << log_n;
            let coeffs: Vec<BabyBear> = (0..n)
                .map(|i| BabyBear::from_u64((i as u64 * 1337 + 42) % P as u64))
                .collect();

            let mut evals = coeffs.clone();
            ntt_forward(&mut evals);

            // Spot-check NTT evaluation matches Horner at omega^k
            let omega = BabyBear::two_adic_generator(log_n);
            for k in [0, 1, n / 2, n - 1] {
                let x = Ext4::from_base(omega.pow(k as u64));
                assert_eq!(Ext4::from_base(evals[k]), eval_poly_ext4(&coeffs, x));
            }

            // Roundtrip inverse NTT
            let mut recovered = evals.clone();
            ntt_inverse(&mut recovered);
            assert_eq!(recovered, coeffs);

            // Coset LDE check against Horner evaluation
            let blowup = 4;
            let shift = BabyBear::new(GENERATOR);
            let lde = coset_lde(&evals, blowup, shift);
            let omega_lde = BabyBear::two_adic_generator(log_n + 2);
            for k in [0, 1, 7, lde.len() - 1] {
                let x = Ext4::from_base(shift * omega_lde.pow(k as u64));
                assert_eq!(Ext4::from_base(lde[k]), eval_poly_ext4(&coeffs, x));
            }

            // OOD barycentric evaluation over Ext4
            let z = Ext4::new(
                BabyBear::new(7),
                BabyBear::new(13),
                BabyBear::new(19),
                BabyBear::new(23),
            );
            assert_eq!(
                eval_on_domain_at_ext4(&evals, z),
                eval_poly_ext4(&coeffs, z)
            );
        }
    }

    #[test]
    fn test_poseidon2_and_transcript() {
        let d1 = poseidon2_hash(&[BabyBear::ONE, BabyBear::TWO]);
        let d2 = poseidon2_hash(&[BabyBear::ONE, BabyBear::new(3)]);
        assert_ne!(d1, d2);
        let c1 = poseidon2_compress(&d1, &d2);
        let c2 = poseidon2_compress(&d2, &d1);
        assert_ne!(c1, c2);

        let mut t1 = Transcript::new(b"test");
        let mut t2 = Transcript::new(b"test");
        t1.absorb_digest(&c1);
        t2.absorb_digest(&c1);
        assert_eq!(t1.challenge_ext4(), t2.challenge_ext4());
    }
}
