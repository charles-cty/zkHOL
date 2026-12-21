//! Fuse the first three DIT stages after bit reversal. Every group of eight
//! coefficients stays in one register until all three stages are complete.
use crate::babybear::BabyBear;
#[cfg(target_arch = "x86_64")]
use {
    crate::{
        babybear::{MONTY_NEG_INV, P},
        simd::{self, add_avx2, monty_mul_avx2, sub_avx2, wide},
    },
    std::arch::x86_64::*,
};

pub(super) fn fused_stages(buf: &mut [BabyBear], tw: &[Vec<u32>]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if buf.len() >= 8 && tw.len() >= 3 {
        let w2 = std::array::from_fn(|i| tw[1][i % 2]);
        let w4 = std::array::from_fn(|i| tw[2][i % 4]);
        // Only whole power-of-two transforms enter this function.
        if buf.len() >= 16 && simd::has_avx512() {
            unsafe { stages16(buf, &w2, &w4) };
            return 3;
        }
        if simd::has_avx2() {
            unsafe { stages8(buf, &w2, &w4) };
            return 3;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (buf, tw);
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stages8(buf: &mut [BabyBear], w2: &[u32; 16], w4: &[u32; 16]) {
    let p = _mm256_set1_epi32(P as i32);
    let mu = _mm256_set1_epi32(MONTY_NEG_INV as i32);
    unsafe {
        let w2 = _mm256_loadu_si256(w2.as_ptr().cast());
        let w4 = _mm256_loadu_si256(w4.as_ptr().cast());
        for group in buf.chunks_exact_mut(8) {
            let ptr = group.as_mut_ptr().cast();
            let x = _mm256_loadu_si256(ptr);
            // Duplicate the lower and upper halves of each butterfly, then
            // select sums in the lower lanes and differences in the upper.
            let a = _mm256_shuffle_epi32::<0xa0>(x);
            let b = _mm256_shuffle_epi32::<0xf5>(x);
            let x = _mm256_blend_epi32::<0xaa>(add_avx2(a, b, p), sub_avx2(a, b, p));
            let a = _mm256_shuffle_epi32::<0x44>(x);
            let b = monty_mul_avx2(_mm256_shuffle_epi32::<0xee>(x), w2, p, mu);
            let x = _mm256_blend_epi32::<0xcc>(add_avx2(a, b, p), sub_avx2(a, b, p));
            let a = _mm256_permute2x128_si256::<0>(x, x);
            let b = monty_mul_avx2(_mm256_permute2x128_si256::<0x11>(x, x), w4, p, mu);
            let x = _mm256_blend_epi32::<0xf0>(add_avx2(a, b, p), sub_avx2(a, b, p));
            _mm256_storeu_si256(ptr, x);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn stages16(buf: &mut [BabyBear], w2: &[u32; 16], w4: &[u32; 16]) {
    unsafe {
        let w2 = _mm512_loadu_si512(w2.as_ptr().cast());
        let w4 = _mm512_loadu_si512(w4.as_ptr().cast());
        for group in buf.chunks_exact_mut(16) {
            let ptr = group.as_mut_ptr().cast();
            let x = _mm512_loadu_si512(ptr);
            let a = _mm512_shuffle_epi32::<0xa0>(x);
            let b = _mm512_shuffle_epi32::<0xf5>(x);
            let x = _mm512_mask_blend_epi32(0xaaaa, wide::add(a, b), wide::sub(a, b));
            let a = _mm512_shuffle_epi32::<0x44>(x);
            let b = wide::monty(_mm512_shuffle_epi32::<0xee>(x), w2);
            let x = _mm512_mask_blend_epi32(0xcccc, wide::add(a, b), wide::sub(a, b));
            let a = _mm512_shuffle_i32x4::<0xa0>(x, x);
            let b = wide::monty(_mm512_shuffle_i32x4::<0xf5>(x, x), w4);
            let x = _mm512_mask_blend_epi32(0xf0f0, wide::add(a, b), wide::sub(a, b));
            _mm512_storeu_si512(ptr, x);
        }
    }
}
