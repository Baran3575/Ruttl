use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, OptConfig};
use ruttl_runtime::{
    axpy_f64, dot_product_f64, stencil_3pt_f64, sum_i64, xor_fold_bytes, BumpArena, SlabPool,
};
use ruttl_tests::DeterministicRng;
use ruttl_verifier::verify_program;

#[test]
fn fuzz_parser_never_panics_on_malformed_inputs() {
    let mut rng = DeterministicRng::new(0x5eed_cafe_1234_5678);
    let alphabet: &[u8] =
        b"fn let mut for in while if else return pub 0123456789 abcxyz_ #[](){};:.,+-*/=<>!&|^\" \n\t";

    for _ in 0..300 {
        let len = rng.next_usize(128);
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let b = alphabet[rng.next_usize(alphabet.len())];
            s.push(b as char);
        }
        // Must either parse cleanly or return an Err(Diagnostic) — never panic.
        if let Ok(ast) = parse_source(&s) {
            let mut mir = Lowerer::lower_program(&ast);
            let _ = optimize_program(&mut mir, OptConfig::for_level(3));
            let _ = verify_program(&mir);
        }
    }
}

#[test]
fn parser_rejects_adversarial_deep_nesting_without_stack_overflow() {
    use ruttl_frontend::diagnostics::Span;
    use ruttl_frontend::lexer::{Token, TokenKind};
    use ruttl_frontend::parser::Parser;

    const DEPTH: usize = 20_000;

    let nested_parens = format!(
        "fn f() -> i64 {{ {}1{} }}",
        "(".repeat(DEPTH),
        ")".repeat(DEPTH)
    );
    assert!(parse_source(&nested_parens).is_err());

    let nested_unary = format!("fn f() -> i64 {{ {}1 }}", "-".repeat(DEPTH));
    assert!(parse_source(&nested_unary).is_err());

    let mut nested_else_if = String::from("fn f(x: i64) { if x == 0 {}");
    for _ in 0..DEPTH {
        nested_else_if.push_str(" else if x == 1 {}");
    }
    nested_else_if.push('}');
    assert!(parse_source(&nested_else_if).is_err());

    let nested_blocks = format!(
        "fn f() {{ {} {} }}",
        "while true { ".repeat(DEPTH),
        "} ".repeat(DEPTH)
    );
    assert!(parse_source(&nested_blocks).is_err());

    let nested_slices = format!(
        "fn f(x: {}i64{}) {{}}",
        "&[".repeat(DEPTH),
        "]".repeat(DEPTH)
    );
    assert!(parse_source(&nested_slices).is_err());

    // Direct Parser::new calls with empty or unterminated token vectors.
    assert!(Parser::new(vec![]).parse_program().is_ok());
    assert!(Parser::new(vec![]).parse_single_expr().is_err());
    let unterminated = vec![Token {
        kind: TokenKind::Fn,
        span: Span::new(0, 2),
    }];
    assert!(Parser::new(unterminated).parse_program().is_err());
}

#[test]
fn property_simd_kernels_exact_across_edge_lengths() {
    let mut rng = DeterministicRng::new(0x1337_beef);
    for len in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 63, 129, 257,
    ] {
        let a: Vec<f64> = (0..len)
            .map(|_| ((rng.next_u64() % 1000) as f64 - 500.0) * 0.25)
            .collect();
        let b: Vec<f64> = (0..len)
            .map(|_| ((rng.next_u64() % 1000) as f64 - 500.0) * 0.25)
            .collect();

        // dot_product_f64
        let ref_dot: f64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let got_dot = dot_product_f64(&a, &b);
        assert!(
            (ref_dot - got_dot).abs() <= 1e-6 * ref_dot.abs().max(1.0),
            "dot_product mismatch at len={len}: ref={ref_dot} got={got_dot}"
        );

        // axpy_f64
        let alpha = 1.75;
        let mut y_ref = b.clone();
        for i in 0..len {
            y_ref[i] += alpha * a[i];
        }
        let mut y_got = b.clone();
        axpy_f64(alpha, &a, &mut y_got);
        for i in 0..len {
            assert!((y_ref[i] - y_got[i]).abs() <= 1e-9);
        }

        // sum_i64
        let ints: Vec<i64> = (0..len).map(|_| rng.next_u64() as i64 % 10_000).collect();
        let ref_sum: i64 = ints.iter().copied().fold(0i64, i64::wrapping_add);
        assert_eq!(sum_i64(&ints), ref_sum);

        // xor_fold_bytes
        let bytes: Vec<u8> = (0..len).map(|_| (rng.next_u64() & 0xff) as u8).collect();
        let mut ref_xor = 0u64;
        for (i, &byte) in bytes.iter().enumerate() {
            ref_xor ^= (byte as u64) << ((i & 7) * 8);
        }
        assert_eq!(xor_fold_bytes(&bytes), ref_xor);

        // stencil_3pt_f64
        let mut st_ref = vec![0.0f64; len];
        for i in 1..len.saturating_sub(1) {
            st_ref[i] = 0.25 * a[i - 1] + 0.5 * a[i] + 0.25 * a[i + 1];
        }
        let mut st_got = vec![0.0f64; len];
        stencil_3pt_f64(&a, &mut st_got);
        for i in 0..len {
            assert!((st_ref[i] - st_got[i]).abs() <= 1e-12);
        }
    }
}

#[test]
fn property_arena_and_slab_pool_stress() {
    use std::num::NonZeroU8;

    #[repr(align(256))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Align256(u64);

    #[repr(align(256))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Align256Zst;

    let mut rng = DeterministicRng::new(0xdead_beef_cafe);
    let mut arena = BumpArena::with_page_size(512);

    for round in 0..20u64 {
        arena.reset();
        for k in 0..32u64 {
            let len = rng.next_usize(64);
            let val = round * 100 + k;
            let slice = arena.alloc_slice_fill(len, val);
            assert_eq!(slice.len(), len);
            assert!(slice.iter().all(|&x| x == val));

            let src_u64: Vec<u64> = (0..len).map(|i| val.wrapping_add(i as u64)).collect();
            let copied = arena.alloc_slice_copy(&src_u64);
            assert_eq!(copied, src_u64.as_slice());

            let aligned_len = rng.next_usize(5);
            let aligned_fill = arena.alloc_slice_fill(aligned_len, Align256(val));
            assert_eq!(aligned_fill.as_ptr() as usize % 256, 0);
            assert_eq!(aligned_fill.len(), aligned_len);
            assert!(aligned_fill.iter().all(|&x| x == Align256(val)));

            let aligned_src: Vec<Align256> = (0..aligned_len)
                .map(|i| Align256(val.wrapping_add(i as u64)))
                .collect();
            let aligned_copy = arena.alloc_slice_copy(&aligned_src);
            assert_eq!(aligned_copy.as_ptr() as usize % 256, 0);
            assert_eq!(aligned_copy, aligned_src.as_slice());

            let zst_fill = arena.alloc_slice_fill(len, Align256Zst);
            assert_eq!(zst_fill.as_ptr() as usize % 256, 0);
            assert_eq!(zst_fill.len(), len);

            let zst_src = vec![Align256Zst; len];
            let zst_copy = arena.alloc_slice_copy(&zst_src);
            assert_eq!(zst_copy.as_ptr() as usize % 256, 0);
            assert_eq!(zst_copy.len(), len);

            let flag = (round + k) % 2 == 0;
            let bools = arena.alloc_slice_fill(len, flag);
            assert_eq!(bools.len(), len);
            assert!(bools.iter().all(|&b| b == flag));

            let nz_val = NonZeroU8::new(((round + k) % 255 + 1) as u8).expect("non-zero");
            let nonzeros = arena.alloc_slice_fill(len, nz_val);
            assert_eq!(nonzeros.len(), len);
            assert!(nonzeros.iter().all(|&v| v == nz_val));

            let nz_copy_src: Vec<NonZeroU8> = (0..len)
                .map(|i| NonZeroU8::new(((i % 255) + 1) as u8).expect("non-zero"))
                .collect();
            let nz_copied = arena.alloc_slice_copy(&nz_copy_src);
            assert_eq!(nz_copied, nz_copy_src.as_slice());
        }
    }

    let mut pool = SlabPool::with_capacity(16);
    let mut live: Vec<(usize, u64)> = Vec::new();
    for step in 0..500u64 {
        if live.is_empty() || rng.next_usize(3) != 0 {
            let h = pool.insert(step);
            live.push((h, step));
        } else {
            let idx = rng.next_usize(live.len());
            let (h, expected) = live.swap_remove(idx);
            assert_eq!(pool.remove(h), Some(expected));
        }
        assert_eq!(pool.len(), live.len());
    }
    for (h, expected) in live {
        assert_eq!(pool.get(h), Some(&expected));
    }
}
