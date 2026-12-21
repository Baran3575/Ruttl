/// High-throughput, bounds-check-free numeric and buffer kernels.
///
/// Each kernel validates its precondition (`a.len() == b.len()`, etc.) once at
/// the boundary (modeling a Ruttl `#[requires(...)]` contract) and dispatches
/// at runtime to AVX2/FMA SIMD implementations on supported `x86_64` CPUs,
/// falling back to unrolled scalar loops on other targets.
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_add_pd, _mm256_castpd256_pd128, _mm256_castsi256_si128, _mm256_extractf128_pd,
    _mm256_extracti128_si256, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_loadu_si256, _mm256_mul_pd,
    _mm256_set1_pd, _mm256_setzero_pd, _mm256_setzero_si256, _mm256_storeu_pd, _mm256_xor_si256,
    _mm_add_pd, _mm_add_sd, _mm_cvtsd_f64, _mm_cvtsi128_si64, _mm_extract_epi64, _mm_unpackhi_pd,
    _mm_xor_si128,
};

/// Computes the dot product of two equal-length `f64` slices.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot_product_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "contract violation: a.len() == b.len()");
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            return unsafe { dot_product_f64_avx2_fma(a, b) };
        }
    }
    dot_product_f64_scalar(a, b)
}

#[inline]
pub(crate) fn dot_product_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;

    let chunks = n / 4;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i < chunks * 4 {
        // SAFETY: `i + 3 < chunks * 4 <= n <= a.len()` and `n <= b.len()`.
        unsafe {
            s0 += *ap.add(i) * *bp.add(i);
            s1 += *ap.add(i + 1) * *bp.add(i + 1);
            s2 += *ap.add(i + 2) * *bp.add(i + 2);
            s3 += *ap.add(i + 3) * *bp.add(i + 3);
        }
        i += 4;
    }

    let mut total = (s0 + s1) + (s2 + s3);
    while i < n {
        // SAFETY: `i < n <= a.len()` and `n <= b.len()`.
        unsafe {
            total += *ap.add(i) * *bp.add(i);
        }
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_product_f64_avx2_fma(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 15 < n <= a.len()` and `n <= b.len()`; `_mm256_loadu_pd` allows unaligned loads.
        unsafe {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_pd(
                _mm256_loadu_pd(ap.add(i + 4)),
                _mm256_loadu_pd(bp.add(i + 4)),
                acc1,
            );
            acc2 = _mm256_fmadd_pd(
                _mm256_loadu_pd(ap.add(i + 8)),
                _mm256_loadu_pd(bp.add(i + 8)),
                acc2,
            );
            acc3 = _mm256_fmadd_pd(
                _mm256_loadu_pd(ap.add(i + 12)),
                _mm256_loadu_pd(bp.add(i + 12)),
                acc3,
            );
        }
        i += 16;
    }

    while i + 4 <= n {
        // SAFETY: `i + 3 < n <= a.len()` and `n <= b.len()`; `_mm256_loadu_pd` allows unaligned loads.
        unsafe {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
        }
        i += 4;
    }

    let sum01 = _mm256_add_pd(acc0, acc1);
    let sum23 = _mm256_add_pd(acc2, acc3);
    let sum = _mm256_add_pd(sum01, sum23);
    let hi128 = _mm256_extractf128_pd::<1>(sum);
    let lo128 = _mm256_castpd256_pd128(sum);
    let sum128 = _mm_add_pd(lo128, hi128);
    let hi64 = _mm_unpackhi_pd(sum128, sum128);
    let mut total = _mm_cvtsd_f64(_mm_add_sd(sum128, hi64));

    while i < n {
        // SAFETY: `i < n <= a.len()` and `n <= b.len()`.
        unsafe {
            total = (*ap.add(i)).mul_add(*bp.add(i), total);
        }
        i += 1;
    }
    total
}

/// Computes `y[i] += alpha * x[i]` for equal-length slices without per-element bounds checks.
///
/// # Panics
/// Panics if `x.len() != y.len()`.
#[inline]
pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "contract violation: x.len() == y.len()");
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                axpy_f64_avx2_fma(alpha, x, y);
            }
            return;
        }
    }
    axpy_f64_scalar(alpha, x, y);
}

#[inline]
pub(crate) fn axpy_f64_scalar(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 3 < n <= x.len()` and `n <= y.len()`.
        unsafe {
            *yp.add(i) += alpha * *xp.add(i);
            *yp.add(i + 1) += alpha * *xp.add(i + 1);
            *yp.add(i + 2) += alpha * *xp.add(i + 2);
            *yp.add(i + 3) += alpha * *xp.add(i + 3);
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n <= x.len()` and `n <= y.len()`.
        unsafe {
            *yp.add(i) += alpha * *xp.add(i);
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f64_avx2_fma(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let valpha = _mm256_set1_pd(alpha);

    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 15 < n <= x.len()` and `n <= y.len()`; unaligned loads/stores are valid.
        unsafe {
            let y0 = _mm256_fmadd_pd(
                valpha,
                _mm256_loadu_pd(xp.add(i)),
                _mm256_loadu_pd(yp.add(i)),
            );
            let y1 = _mm256_fmadd_pd(
                valpha,
                _mm256_loadu_pd(xp.add(i + 4)),
                _mm256_loadu_pd(yp.add(i + 4)),
            );
            let y2 = _mm256_fmadd_pd(
                valpha,
                _mm256_loadu_pd(xp.add(i + 8)),
                _mm256_loadu_pd(yp.add(i + 8)),
            );
            let y3 = _mm256_fmadd_pd(
                valpha,
                _mm256_loadu_pd(xp.add(i + 12)),
                _mm256_loadu_pd(yp.add(i + 12)),
            );
            _mm256_storeu_pd(yp.add(i), y0);
            _mm256_storeu_pd(yp.add(i + 4), y1);
            _mm256_storeu_pd(yp.add(i + 8), y2);
            _mm256_storeu_pd(yp.add(i + 12), y3);
        }
        i += 16;
    }

    while i + 4 <= n {
        // SAFETY: `i + 3 < n <= x.len()` and `n <= y.len()`; unaligned loads/stores are valid.
        unsafe {
            let yv = _mm256_fmadd_pd(
                valpha,
                _mm256_loadu_pd(xp.add(i)),
                _mm256_loadu_pd(yp.add(i)),
            );
            _mm256_storeu_pd(yp.add(i), yv);
        }
        i += 4;
    }

    while i < n {
        // SAFETY: `i < n <= x.len()` and `n <= y.len()`.
        unsafe {
            *yp.add(i) = alpha.mul_add(*xp.add(i), *yp.add(i));
        }
        i += 1;
    }
}

/// Sums an `i64` slice using 4-way unrolled wrapping accumulators.
#[inline]
pub fn sum_i64(a: &[i64]) -> i64 {
    let n = a.len();
    let ap = a.as_ptr();
    let mut s0 = 0i64;
    let mut s1 = 0i64;
    let mut s2 = 0i64;
    let mut s3 = 0i64;

    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 3 < n == a.len()`.
        unsafe {
            s0 = s0.wrapping_add(*ap.add(i));
            s1 = s1.wrapping_add(*ap.add(i + 1));
            s2 = s2.wrapping_add(*ap.add(i + 2));
            s3 = s3.wrapping_add(*ap.add(i + 3));
        }
        i += 4;
    }
    let mut total = s0.wrapping_add(s1).wrapping_add(s2.wrapping_add(s3));
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            total = total.wrapping_add(*ap.add(i));
        }
        i += 1;
    }
    total
}

/// Folds a byte buffer into a 64-bit XOR checksum processing 8-byte words at a time.
#[inline]
pub fn xor_fold_bytes(buf: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 support.
            return unsafe { xor_fold_bytes_avx2(buf) };
        }
    }
    xor_fold_bytes_scalar(buf)
}

#[inline]
pub(crate) fn xor_fold_bytes_scalar(buf: &[u8]) -> u64 {
    let mut acc0 = 0u64;
    let mut acc1 = 0u64;
    let (chunks, rem) = buf.as_chunks::<16>();
    for c in chunks {
        let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        acc0 ^= w0;
        acc1 ^= w1;
    }
    let mut acc = acc0 ^ acc1;
    for (idx, &b) in rem.iter().enumerate() {
        acc ^= (b as u64) << ((idx & 7) * 8);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_fold_bytes_avx2(buf: &[u8]) -> u64 {
    let n = buf.len();
    let ptr = buf.as_ptr();

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    let mut i = 0usize;
    while i + 128 <= n {
        // SAFETY: `i + 127 < n == buf.len()`; `_mm256_loadu_si256` supports unaligned byte pointers.
        unsafe {
            acc0 = _mm256_xor_si256(acc0, _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()));
            acc1 = _mm256_xor_si256(acc1, _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()));
            acc2 = _mm256_xor_si256(acc2, _mm256_loadu_si256(ptr.add(i + 64).cast::<__m256i>()));
            acc3 = _mm256_xor_si256(acc3, _mm256_loadu_si256(ptr.add(i + 96).cast::<__m256i>()));
        }
        i += 128;
    }

    while i + 32 <= n {
        // SAFETY: `i + 31 < n == buf.len()`; `_mm256_loadu_si256` supports unaligned byte pointers.
        unsafe {
            acc0 = _mm256_xor_si256(acc0, _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()));
        }
        i += 32;
    }

    let combined = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
    let lo128 = _mm256_castsi256_si128(combined);
    let hi128 = _mm256_extracti128_si256::<1>(combined);
    let fold128 = _mm_xor_si128(lo128, hi128);
    let lo64 = _mm_cvtsi128_si64(fold128) as u64;
    let hi64 = _mm_extract_epi64::<1>(fold128) as u64;

    // `i` is a multiple of 32 (and thus a multiple of 8), so `&buf[i..]` preserves
    // exact little-endian 8-byte lane alignment for the scalar remainder.
    (lo64 ^ hi64) ^ xor_fold_bytes_scalar(&buf[i..])
}

/// 3-point 1D stencil: `output[i] = 0.25 * input[i-1] + 0.5 * input[i] + 0.25 * input[i+1]`
/// for `1 <= i < n - 1`, eliminating all 4 bounds checks per iteration.
///
/// # Panics
/// Panics if `input.len() != output.len()`.
#[inline]
pub fn stencil_3pt_f64(input: &[f64], output: &mut [f64]) {
    assert_eq!(
        input.len(),
        output.len(),
        "contract violation: input.len() == output.len()"
    );
    if input.len() < 3 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime CPU feature detection confirmed AVX2 and FMA support.
            unsafe {
                stencil_3pt_f64_avx2_fma(input, output);
            }
            return;
        }
    }
    stencil_3pt_f64_scalar(input, output);
}

#[inline]
pub(crate) fn stencil_3pt_f64_scalar(input: &[f64], output: &mut [f64]) {
    let n = input.len().min(output.len());
    if n < 3 {
        return;
    }
    let inp = input.as_ptr();
    let outp = output.as_mut_ptr();
    let mut i = 1usize;
    let limit = n - 1;
    while i < limit {
        // SAFETY: `1 <= i < n - 1`, so `i - 1`, `i`, and `i + 1` are all in `0..n`.
        unsafe {
            let left = *inp.add(i - 1);
            let mid = *inp.add(i);
            let right = *inp.add(i + 1);
            *outp.add(i) = 0.25 * left + 0.5 * mid + 0.25 * right;
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn stencil_3pt_f64_avx2_fma(input: &[f64], output: &mut [f64]) {
    let n = input.len().min(output.len());
    if n < 3 {
        return;
    }
    let inp = input.as_ptr();
    let outp = output.as_mut_ptr();
    let v025 = _mm256_set1_pd(0.25);
    let v050 = _mm256_set1_pd(0.5);

    let mut i = 1usize;
    let limit = n - 1;
    while i + 16 <= limit {
        // SAFETY: `1 <= i` and `i + 16 <= n - 1`, so `i - 1..i + 17` is within `0..n`
        // and `output[i..i + 16]` stays strictly within `1..n - 1`.
        unsafe {
            let lr0 = _mm256_add_pd(
                _mm256_loadu_pd(inp.add(i - 1)),
                _mm256_loadu_pd(inp.add(i + 1)),
            );
            let r0 = _mm256_fmadd_pd(v025, lr0, _mm256_mul_pd(v050, _mm256_loadu_pd(inp.add(i))));

            let lr1 = _mm256_add_pd(
                _mm256_loadu_pd(inp.add(i + 3)),
                _mm256_loadu_pd(inp.add(i + 5)),
            );
            let r1 = _mm256_fmadd_pd(
                v025,
                lr1,
                _mm256_mul_pd(v050, _mm256_loadu_pd(inp.add(i + 4))),
            );

            let lr2 = _mm256_add_pd(
                _mm256_loadu_pd(inp.add(i + 7)),
                _mm256_loadu_pd(inp.add(i + 9)),
            );
            let r2 = _mm256_fmadd_pd(
                v025,
                lr2,
                _mm256_mul_pd(v050, _mm256_loadu_pd(inp.add(i + 8))),
            );

            let lr3 = _mm256_add_pd(
                _mm256_loadu_pd(inp.add(i + 11)),
                _mm256_loadu_pd(inp.add(i + 13)),
            );
            let r3 = _mm256_fmadd_pd(
                v025,
                lr3,
                _mm256_mul_pd(v050, _mm256_loadu_pd(inp.add(i + 12))),
            );

            _mm256_storeu_pd(outp.add(i), r0);
            _mm256_storeu_pd(outp.add(i + 4), r1);
            _mm256_storeu_pd(outp.add(i + 8), r2);
            _mm256_storeu_pd(outp.add(i + 12), r3);
        }
        i += 16;
    }

    while i + 4 <= limit {
        // SAFETY: `1 <= i` and `i + 4 <= n - 1`, so `i - 1..i + 5` is within `0..n`
        // and `output[i..i + 4]` stays strictly within `1..n - 1`.
        unsafe {
            let lr = _mm256_add_pd(
                _mm256_loadu_pd(inp.add(i - 1)),
                _mm256_loadu_pd(inp.add(i + 1)),
            );
            let r = _mm256_fmadd_pd(v025, lr, _mm256_mul_pd(v050, _mm256_loadu_pd(inp.add(i))));
            _mm256_storeu_pd(outp.add(i), r);
        }
        i += 4;
    }

    while i < limit {
        // SAFETY: `1 <= i < n - 1`, so `i - 1`, `i`, and `i + 1` are all in `0..n`.
        unsafe {
            let left = *inp.add(i - 1);
            let mid = *inp.add(i);
            let right = *inp.add(i + 1);
            *outp.add(i) = 0.25 * left + 0.5 * mid + 0.25 * right;
        }
        i += 1;
    }
}
