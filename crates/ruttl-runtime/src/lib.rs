pub mod allocator;
pub mod simd;
pub mod vec;

pub use allocator::{ArenaStats, BumpArena, SlabPool};
pub use simd::{axpy_f64, dot_product_f64, stencil_3pt_f64, sum_i64, xor_fold_bytes};
pub use vec::{RuttlVec, VerifiedIndex};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bump_arena_allocates_and_resets() {
        let mut arena = BumpArena::with_page_size(256);
        {
            let a = arena.alloc_slice_fill(16, 42u64);
            assert_eq!(a.len(), 16);
            assert!(a.iter().all(|&v| v == 42));
        }
        let stats_before = arena.stats();
        assert_eq!(stats_before.alloc_count, 1);
        assert!(stats_before.bytes_allocated >= 128);

        arena.reset();
        assert_eq!(arena.stats().bytes_allocated, 0);
        let b = arena.alloc_slice_copy(&[1i32, 2, 3, 4]);
        assert_eq!(b, &[1, 2, 3, 4]);
    }

    #[test]
    fn slab_pool_reuses_freed_slots() {
        let mut pool = SlabPool::with_capacity(4);
        let h0 = pool.insert(10u64);
        let h1 = pool.insert(20u64);
        assert_eq!(pool.remove(h0), Some(10));
        let h2 = pool.insert(30u64);
        assert_eq!(h2, h0);
        assert_eq!(pool.get(h1), Some(&20));
        assert_eq!(pool.get(h2), Some(&30));
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn simd_kernels_match_scalar_reference() {
        let a: Vec<f64> = (0..103).map(|i| i as f64 * 0.5).collect();
        let b: Vec<f64> = (0..103).map(|i| (103 - i) as f64 * 0.25).collect();
        let expected_dot: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot_product_f64(&a, &b) - expected_dot).abs() < 1e-9);

        let mut y = b.clone();
        axpy_f64(2.0, &a, &mut y);
        for i in 0..a.len() {
            assert!((y[i] - (b[i] + 2.0 * a[i])).abs() < 1e-9);
        }

        let ints: Vec<i64> = (1..=101).collect();
        assert_eq!(sum_i64(&ints), 5151);

        let mut out = vec![0.0; a.len()];
        stencil_3pt_f64(&a, &mut out);
        for i in 1..a.len() - 1 {
            let exp = 0.25 * a[i - 1] + 0.5 * a[i] + 0.25 * a[i + 1];
            assert!((out[i] - exp).abs() < 1e-12);
        }
    }

    #[test]
    fn simd_dispatched_matches_scalar_across_edge_lengths_and_unaligned_slices() {
        const EDGE_LENGTHS: &[usize] = &[
            0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 257,
        ];

        for &len in EDGE_LENGTHS {
            // Allocate with +1 element so we can test both aligned (`&[..len]`)
            // and unaligned (`&[1..len + 1]`) sub-slices of exact length `len`.
            let a_full: Vec<f64> = (0..=len)
                .map(|i| ((i as f64) * 0.37 - 12.5).sin())
                .collect();
            let b_full: Vec<f64> = (0..=len)
                .map(|i| ((i as f64) * 0.53 + 3.25).cos())
                .collect();
            let bytes_full: Vec<u8> = (0..=len).map(|i| ((i * 73 + 29) & 0xff) as u8).collect();

            for offset in [0usize, 1] {
                let a = &a_full[offset..offset + len];
                let b = &b_full[offset..offset + len];
                let bytes = &bytes_full[offset..offset + len];

                // dot_product_f64
                let dot_scalar = simd::dot_product_f64_scalar(a, b);
                let dot_fast = dot_product_f64(a, b);
                assert!(
                    (dot_fast - dot_scalar).abs() <= 1e-12 * dot_scalar.abs().max(1.0),
                    "dot_product_f64 mismatch at len={len}, offset={offset}: fast={dot_fast}, scalar={dot_scalar}"
                );

                // axpy_f64
                let alpha = -1.625;
                let mut y_scalar = b_full.clone();
                let mut y_fast = b_full.clone();
                simd::axpy_f64_scalar(alpha, a, &mut y_scalar[offset..offset + len]);
                axpy_f64(alpha, a, &mut y_fast[offset..offset + len]);
                for i in 0..len {
                    let s = y_scalar[offset + i];
                    let f = y_fast[offset + i];
                    assert!(
                        (f - s).abs() <= 1e-12 * s.abs().max(1.0),
                        "axpy_f64 mismatch at len={len}, offset={offset}, idx={i}: fast={f}, scalar={s}"
                    );
                }

                // stencil_3pt_f64 (fill sentinels to verify boundaries remain untouched)
                let sentinel = 1234.5;
                let mut st_scalar = vec![sentinel; len + 1];
                let mut st_fast = vec![sentinel; len + 1];
                simd::stencil_3pt_f64_scalar(a, &mut st_scalar[offset..offset + len]);
                stencil_3pt_f64(a, &mut st_fast[offset..offset + len]);
                for i in 0..len {
                    let s = st_scalar[offset + i];
                    let f = st_fast[offset + i];
                    assert!(
                        (f - s).abs() <= 1e-12,
                        "stencil_3pt_f64 mismatch at len={len}, offset={offset}, idx={i}: fast={f}, scalar={s}"
                    );
                }
                if len >= 1 {
                    assert_eq!(st_fast[offset], sentinel);
                    assert_eq!(st_fast[offset + len - 1], sentinel);
                }

                // xor_fold_bytes (exact bit-for-bit equality)
                let xor_scalar = simd::xor_fold_bytes_scalar(bytes);
                let xor_fast = xor_fold_bytes(bytes);
                assert_eq!(
                    xor_fast, xor_scalar,
                    "xor_fold_bytes mismatch at len={len}, offset={offset}"
                );
            }
        }
    }

    #[test]
    fn ruttl_vec_verified_access() {
        let mut v = RuttlVec::from_vec(vec![10, 20, 30]);
        let idx = v.prove_index(1).expect("index 1 in bounds");
        // SAFETY: `idx` was produced by `v.prove_index(1)`.
        assert_eq!(unsafe { *v.get_verified(idx) }, 20);
        // SAFETY: `idx` was produced by `v.prove_index(1)`.
        unsafe { *v.get_mut_verified(idx) = 99 };
        assert_eq!(v.as_slice(), &[10, 99, 30]);
        assert!(v.prove_index(3).is_none());
    }
}
