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
