use super::StarkError;
use rayon::prelude::*;
use zkhol_field::BabyBear;

pub(crate) fn random_mask_seed() -> Result<[u8; 32], StarkError> {
    let mut seed = [0u8; 32];
    getrandom::fill(&mut seed).map_err(|err| StarkError::Randomness(err.to_string()))?;
    Ok(seed)
}

#[derive(Clone, Copy)]
pub(crate) struct Mask {
    pub seed: [u8; 32],
    pub auxiliary: bool,
}

impl Mask {
    /// Add (X^n - 1) R(X). The n trace evaluations stay unchanged.
    pub(super) fn apply(self, column: usize, coeffs: &mut Vec<BabyBear>) {
        let n = coeffs.len();
        coeffs.reserve_exact(n / 4);
        coeffs.resize(n + n / 4, BabyBear::ZERO);
        let (base, high) = coeffs.split_at_mut(n);
        self.fill(column, high);
        for (low, &r) in base.iter_mut().zip(high.iter()) {
            *low -= r;
        }
    }

    pub(crate) fn matrix(self, n: usize, width: usize) -> Vec<BabyBear> {
        let mut masks = vec![BabyBear::ZERO; (n / 4) * width];
        masks
            .par_chunks_mut(n / 4)
            .enumerate()
            .for_each(|(column, dst)| self.fill(column, dst));
        masks
    }

    pub(super) fn fill(self, column: usize, dst: &mut [BabyBear]) {
        let mut stream = blake3::Hasher::new_keyed(&self.seed)
            .update(b"zkHOL::trace")
            .update(&[self.auxiliary as u8])
            .update(&(column as u64).to_le_bytes())
            .finalize_xof();
        let mut block = [0u8; 256];
        let mut i = 0;
        while i < dst.len() {
            stream.fill(&mut block);
            for bytes in block.chunks_exact(4) {
                let v = u32::from_le_bytes(bytes.try_into().unwrap()) & 0x7fff_ffff;
                if v < zkhol_field::P {
                    dst[i] = BabyBear::new_checked(v);
                    i += 1;
                    if i == dst.len() {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn column_masks_match_device_layout_and_preserve_trace_values() {
    let main = Mask {
        seed: [9; 32],
        auxiliary: false,
    };
    let aux = Mask {
        auxiliary: true,
        ..main
    };
    let n = 256;
    let matrix = main.matrix(n, 3);
    assert_ne!(matrix, aux.matrix(n, 3));
    let original: Vec<_> = (0..n).map(|i| BabyBear::new(i as u32)).collect();
    for (index, mask) in matrix.chunks_exact(n / 4).enumerate() {
        let mut coeffs = original.clone();
        main.apply(index, &mut coeffs);
        assert_eq!(&coeffs[n..], mask);
        for i in 0..n {
            assert_eq!(
                coeffs[i] + coeffs.get(n + i).copied().unwrap_or(BabyBear::ZERO),
                original[i]
            );
        }
    }
}
