use crate::babybear::{BabyBear, MONTY_NEG_INV, MONTY_R, MONTY_R2, P};

#[cfg(target_arch = "x86_64")]
pub(crate) mod wide;

#[inline]
pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns true if the current CPU supports AVX2 SIMD acceleration.
#[inline]
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// In-place elementwise addition: dst[i] += rhs[i] (mod P).
pub fn add_assign_slice(dst: &mut [BabyBear], rhs: &[BabyBear]) {
    assert_eq!(dst.len(), rhs.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && dst.len() >= 16 {
        unsafe { wide::add_assign(dst, rhs) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= 8 {
        unsafe { add_assign_slice_avx2(dst, rhs) };
        return;
    }
    for (d, &r) in dst.iter_mut().zip(rhs) {
        *d += r;
    }
}

/// Elementwise addition: dst[i] = a[i] + b[i] (mod P).
pub fn add_slice(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && dst.len() >= 16 {
        unsafe { wide::binary::<0>(dst, a, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= 8 {
        // SAFETY: AVX2 support verified at runtime above.
        unsafe { add_slice_avx2(dst, a, b) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] = a[i] + b[i];
    }
}

/// Elementwise subtraction: dst[i] = a[i] - b[i] (mod P).
pub fn sub_slice(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && dst.len() >= 16 {
        unsafe { wide::binary::<1>(dst, a, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= 8 {
        // SAFETY: AVX2 support verified at runtime above.
        unsafe { sub_slice_avx2(dst, a, b) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] = a[i] - b[i];
    }
}

/// Elementwise multiplication: dst[i] = a[i] * b[i] (mod P).
pub fn mul_slice(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    assert_eq!(dst.len(), a.len());
    assert_eq!(dst.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && dst.len() >= 16 {
        unsafe { wide::binary::<2>(dst, a, b) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() >= 8 {
        // SAFETY: AVX2 support verified at runtime above.
        unsafe { mul_slice_avx2(dst, a, b) };
        return;
    }
    for i in 0..dst.len() {
        dst[i] = a[i] * b[i];
    }
}

/// In-place scalar multiply: buf[i] *= scalar (mod P).
pub fn scale_slice_in_place(buf: &mut [BabyBear], scalar: BabyBear) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && buf.len() >= 16 {
        unsafe { wide::scale(buf, scalar) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && buf.len() >= 8 {
        // SAFETY: AVX2 support verified at runtime above.
        unsafe { scale_slice_in_place_avx2(buf, scalar) };
        return;
    }
    for x in buf.iter_mut() {
        *x *= scalar;
    }
}

/// Vectorized Cooley-Tukey DIT butterfly over slices of equal length `half`:
///   u' = u + w * v
///   v' = u - w * v
/// where `twiddles_monty[i] = (twiddles[i] * R) mod P`.
pub fn butterfly_slice(u: &mut [BabyBear], v: &mut [BabyBear], twiddles_monty: &[u32]) {
    assert_eq!(u.len(), v.len());
    assert_eq!(u.len(), twiddles_monty.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && u.len() >= 16 {
        unsafe { wide::butterfly(u, v, twiddles_monty) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && u.len() >= 8 {
        // SAFETY: AVX2 support verified at runtime above.
        unsafe { butterfly_slice_avx2(u, v, twiddles_monty) };
        return;
    }
    for i in 0..u.len() {
        let t = BabyBear(crate::babybear::monty_mul(v[i].0, twiddles_monty[i]));
        let ui = u[i];
        u[i] = ui + t;
        v[i] = ui - t;
    }
}

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn add_avx2(a: __m256i, b: __m256i, v_p: __m256i) -> __m256i {
    let s = _mm256_add_epi32(a, b);
    let d = _mm256_sub_epi32(s, v_p);
    _mm256_min_epu32(s, d)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn sub_avx2(a: __m256i, b: __m256i, v_p: __m256i) -> __m256i {
    let d = _mm256_sub_epi32(a, b);
    let dp = _mm256_add_epi32(d, v_p);
    _mm256_min_epu32(d, dp)
}

/// 8-wide Montgomery multiply: computes (a * b * R^{-1}) mod P for canonical a, b in [0, P).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn monty_mul_avx2(
    a: __m256i,
    b: __m256i,
    v_p: __m256i,
    v_mu: __m256i,
) -> __m256i {
    // Even lanes: 0, 2, 4, 6
    let prod_even = _mm256_mul_epu32(a, b);
    let t_even = _mm256_mul_epu32(prod_even, v_mu);
    let tp_even = _mm256_mul_epu32(t_even, v_p);
    let sum_even = _mm256_add_epi64(prod_even, tp_even);
    let res_even = _mm256_srli_epi64(sum_even, 32);

    // Odd lanes: 1, 3, 5, 7
    let a_odd = _mm256_srli_epi64(a, 32);
    let b_odd = _mm256_srli_epi64(b, 32);
    let prod_odd = _mm256_mul_epu32(a_odd, b_odd);
    let t_odd = _mm256_mul_epu32(prod_odd, v_mu);
    let tp_odd = _mm256_mul_epu32(t_odd, v_p);
    let sum_odd = _mm256_add_epi64(prod_odd, tp_odd);
    // Odd results are already in the upper 32 bits of each 64-bit lane!
    let merged = _mm256_blend_epi32(res_even, sum_odd, 0b1010_1010);

    let reduced = _mm256_sub_epi32(merged, v_p);
    _mm256_min_epu32(merged, reduced)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_assign_slice_avx2(dst: &mut [BabyBear], rhs: &[BabyBear]) {
    let v_p = _mm256_set1_epi32(P as i32);
    let n = dst.len();
    let chunks = n / 8;
    let dst_ptr = dst.as_mut_ptr() as *mut __m256i;
    let rhs_ptr = rhs.as_ptr() as *const __m256i;

    unsafe {
        for i in 0..chunks {
            let va = _mm256_loadu_si256(dst_ptr.add(i));
            let vb = _mm256_loadu_si256(rhs_ptr.add(i));
            let vr = add_avx2(va, vb, v_p);
            _mm256_storeu_si256(dst_ptr.add(i), vr);
        }
    }
    for i in (chunks * 8)..n {
        dst[i] += rhs[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_slice_avx2(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    let v_p = _mm256_set1_epi32(P as i32);
    let n = dst.len();
    let chunks = n / 8;
    let dst_ptr = dst.as_mut_ptr() as *mut __m256i;
    let a_ptr = a.as_ptr() as *const __m256i;
    let b_ptr = b.as_ptr() as *const __m256i;

    unsafe {
        for i in 0..chunks {
            let va = _mm256_loadu_si256(a_ptr.add(i));
            let vb = _mm256_loadu_si256(b_ptr.add(i));
            let vr = add_avx2(va, vb, v_p);
            _mm256_storeu_si256(dst_ptr.add(i), vr);
        }
    }
    for i in (chunks * 8)..n {
        dst[i] = a[i] + b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sub_slice_avx2(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    let v_p = _mm256_set1_epi32(P as i32);
    let n = dst.len();
    let chunks = n / 8;
    let dst_ptr = dst.as_mut_ptr() as *mut __m256i;
    let a_ptr = a.as_ptr() as *const __m256i;
    let b_ptr = b.as_ptr() as *const __m256i;

    unsafe {
        for i in 0..chunks {
            let va = _mm256_loadu_si256(a_ptr.add(i));
            let vb = _mm256_loadu_si256(b_ptr.add(i));
            let vr = sub_avx2(va, vb, v_p);
            _mm256_storeu_si256(dst_ptr.add(i), vr);
        }
    }
    for i in (chunks * 8)..n {
        dst[i] = a[i] - b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn mul_slice_avx2(dst: &mut [BabyBear], a: &[BabyBear], b: &[BabyBear]) {
    let v_p = _mm256_set1_epi32(P as i32);
    let v_mu = _mm256_set1_epi32(MONTY_NEG_INV as i32);
    let v_r2 = _mm256_set1_epi32(MONTY_R2 as i32);
    let n = dst.len();
    let chunks = n / 8;
    let dst_ptr = dst.as_mut_ptr() as *mut __m256i;
    let a_ptr = a.as_ptr() as *const __m256i;
    let b_ptr = b.as_ptr() as *const __m256i;

    unsafe {
        for i in 0..chunks {
            let va = _mm256_loadu_si256(a_ptr.add(i));
            let vb = _mm256_loadu_si256(b_ptr.add(i));
            // (a * b * R^{-1}) * R^2 * R^{-1} = a * b mod P
            let ab_rinv = monty_mul_avx2(va, vb, v_p, v_mu);
            let ab = monty_mul_avx2(ab_rinv, v_r2, v_p, v_mu);
            _mm256_storeu_si256(dst_ptr.add(i), ab);
        }
    }
    for i in (chunks * 8)..n {
        dst[i] = a[i] * b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_slice_in_place_avx2(buf: &mut [BabyBear], scalar: BabyBear) {
    let v_p = _mm256_set1_epi32(P as i32);
    let v_mu = _mm256_set1_epi32(MONTY_NEG_INV as i32);
    // scalar_r = (scalar * R) mod P
    let scalar_r = (scalar * BabyBear::new_checked(MONTY_R)).0;
    let v_sr = _mm256_set1_epi32(scalar_r as i32);
    let n = buf.len();
    let chunks = n / 8;
    let ptr = buf.as_mut_ptr() as *mut __m256i;

    unsafe {
        for i in 0..chunks {
            let va = _mm256_loadu_si256(ptr.add(i));
            let vr = monty_mul_avx2(va, v_sr, v_p, v_mu);
            _mm256_storeu_si256(ptr.add(i), vr);
        }
    }
    for x in buf[(chunks * 8)..].iter_mut() {
        *x *= scalar;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn butterfly_slice_avx2(u: &mut [BabyBear], v: &mut [BabyBear], twiddles_monty: &[u32]) {
    let v_p = _mm256_set1_epi32(P as i32);
    let v_mu = _mm256_set1_epi32(MONTY_NEG_INV as i32);
    let n = u.len();
    let chunks = n / 8;
    let u_ptr = u.as_mut_ptr() as *mut __m256i;
    let v_ptr = v.as_mut_ptr() as *mut __m256i;
    let w_ptr = twiddles_monty.as_ptr() as *const __m256i;

    unsafe {
        for i in 0..chunks {
            let vu = _mm256_loadu_si256(u_ptr.add(i));
            let vv = _mm256_loadu_si256(v_ptr.add(i));
            let vw = _mm256_loadu_si256(w_ptr.add(i));
            let t = monty_mul_avx2(vv, vw, v_p, v_mu);
            let new_u = add_avx2(vu, t, v_p);
            let new_v = sub_avx2(vu, t, v_p);
            _mm256_storeu_si256(u_ptr.add(i), new_u);
            _mm256_storeu_si256(v_ptr.add(i), new_v);
        }
    }
    for i in (chunks * 8)..n {
        let t = BabyBear(crate::babybear::monty_mul(v[i].0, twiddles_monty[i]));
        let ui = u[i];
        u[i] = ui + t;
        v[i] = ui - t;
    }
}
