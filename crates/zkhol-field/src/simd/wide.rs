//! AVX-512F only. Like the AVX2 kernels, inputs are canonical unless marked Montgomery.
use super::*;
use crate::babybear::monty_mul;

type V = __m512i;

#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn add(a: V, b: V) -> V {
    let s = _mm512_add_epi32(a, b);
    _mm512_min_epu32(s, _mm512_sub_epi32(s, _mm512_set1_epi32(P as i32)))
}

#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn sub(a: V, b: V) -> V {
    let d = _mm512_sub_epi32(a, b);
    _mm512_min_epu32(d, _mm512_add_epi32(d, _mm512_set1_epi32(P as i32)))
}

#[target_feature(enable = "avx512f")]
#[inline]
pub(crate) unsafe fn monty(a: V, b: V) -> V {
    let p = _mm512_set1_epi32(P as i32);
    let mu = _mm512_set1_epi32(MONTY_NEG_INV as i32);
    let even = _mm512_mul_epu32(a, b);
    let odd = _mm512_mul_epu32(_mm512_srli_epi64::<32>(a), _mm512_srli_epi64::<32>(b));
    let lo = _mm512_add_epi64(even, _mm512_mul_epu32(_mm512_mul_epu32(even, mu), p));
    let hi = _mm512_add_epi64(odd, _mm512_mul_epu32(_mm512_mul_epu32(odd, mu), p));
    let both = _mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64::<32>(lo), hi);
    _mm512_min_epu32(both, _mm512_sub_epi32(both, p))
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn add_assign(dst: &mut [BabyBear], rhs: &[BabyBear]) {
    let end = dst.len() / 16 * 16;
    unsafe {
        for i in (0..end).step_by(16) {
            let p = dst.as_mut_ptr().add(i).cast();
            let x = _mm512_loadu_si512(p);
            let y = _mm512_loadu_si512(rhs.as_ptr().add(i).cast());
            _mm512_storeu_si512(p, add(x, y));
        }
    }
    for i in end..dst.len() {
        dst[i] += rhs[i];
    }
}

// Callers check AVX-512F and equal slice lengths. Each vector accesses exactly
// 16 words, and the scalar tail never reads past the last full vector.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn binary<const OP: u8>(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    let end = dst.len() / 16 * 16;
    unsafe {
        for i in (0..end).step_by(16) {
            let x = _mm512_loadu_si512(a.as_ptr().add(i).cast());
            let y = _mm512_loadu_si512(b.as_ptr().add(i).cast());
            let z = match OP {
                0 => add(x, y),
                1 => sub(x, y),
                _ => monty(monty(x, y), _mm512_set1_epi32(MONTY_R2 as i32)),
            };
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), z);
        }
    }
    for i in end..dst.len() {
        dst[i] = match OP {
            0 => a[i] + b[i],
            1 => a[i] - b[i],
            _ => a[i] * b[i],
        };
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn scale(buf: &mut [BabyBear], scalar: BabyBear) {
    let factor = _mm512_set1_epi32(scalar.to_monty() as i32);
    let mut chunks = buf.chunks_exact_mut(16);
    for chunk in &mut chunks {
        unsafe {
            let ptr = chunk.as_mut_ptr().cast();
            _mm512_storeu_si512(ptr, monty(_mm512_loadu_si512(ptr), factor));
        }
    }
    for v in chunks.into_remainder() {
        *v *= scalar;
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn butterfly(u: &mut [BabyBear], v: &mut [BabyBear], tw: &[u32]) {
    let end = u.len() / 16 * 16;
    unsafe {
        for i in (0..end).step_by(16) {
            let a = u.as_mut_ptr().add(i).cast();
            let b = v.as_mut_ptr().add(i).cast();
            let x = _mm512_loadu_si512(a);
            let y = monty(
                _mm512_loadu_si512(b),
                _mm512_loadu_si512(tw.as_ptr().add(i).cast()),
            );
            _mm512_storeu_si512(a, add(x, y));
            _mm512_storeu_si512(b, sub(x, y));
        }
    }
    for i in end..u.len() {
        let t = BabyBear(monty_mul(v[i].0, tw[i]));
        (u[i], v[i]) = (u[i] + t, u[i] - t);
    }
}
