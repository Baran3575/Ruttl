/// High-throughput, bounds-check-free numeric and buffer kernels.
///
/// Each kernel validates its precondition (`a.len() == b.len()`, etc.) once at
/// the boundary (modeling a Ruttl `#[requires(...)]` contract) and executes the
/// inner loop using 4-way/8-way unrolled accumulators and unchecked pointer loads
/// so LLVM/Cranelift emits packed SIMD instructions without per-iteration panics.
/// Computes the dot product of two equal-length `f64` slices.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[inline]
pub fn dot_product_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "contract violation: a.len() == b.len()");
    let n = a.len();
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;

    let chunks = n / 4;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i < chunks * 4 {
        // SAFETY: `i + 3 < chunks * 4 <= n == a.len() == b.len()`.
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
        // SAFETY: `i < n == a.len() == b.len()`.
        unsafe {
            total += *ap.add(i) * *bp.add(i);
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
    let n = x.len();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 3 < n == x.len() == y.len()`.
        unsafe {
            *yp.add(i) += alpha * *xp.add(i);
            *yp.add(i + 1) += alpha * *xp.add(i + 1);
            *yp.add(i + 2) += alpha * *xp.add(i + 2);
            *yp.add(i + 3) += alpha * *xp.add(i + 3);
        }
        i += 4;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            *yp.add(i) += alpha * *xp.add(i);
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
    let n = input.len();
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
