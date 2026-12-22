use std::num::NonZeroU8;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, OptConfig};
use ruttl_runtime::{
    axpy_f64, dot_product_f64, stencil_3pt_f64, sum_i64, xor_fold_bytes, BumpArena, RuttlVec,
    SlabPool,
};
use ruttl_tests::DeterministicRng;
use ruttl_verifier::verify_program;

fn parse_fuzz_seed(default_seed: u64) -> u64 {
    match std::env::var("RUTTL_FUZZ_SEED") {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return default_seed;
            }
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16).unwrap_or_else(|e| {
                    panic!("invalid hex RUTTL_FUZZ_SEED={trimmed:?}: {e}");
                })
            } else {
                trimmed.parse::<u64>().unwrap_or_else(|e| {
                    panic!("invalid decimal RUTTL_FUZZ_SEED={trimmed:?}: {e}");
                })
            }
        }
        Err(_) => default_seed,
    }
}

fn parse_fuzz_budget(default_secs: u64) -> Duration {
    let secs = match std::env::var("RUTTL_FUZZ_SECONDS") {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                default_secs
            } else {
                trimmed.parse::<u64>().unwrap_or_else(|e| {
                    panic!("invalid RUTTL_FUZZ_SECONDS={trimmed:?}: {e}");
                })
            }
        }
        Err(_) => default_secs,
    };
    Duration::from_secs(secs)
}

#[test]
fn fuzz_parser_never_panics_on_malformed_inputs() {
    let mut rng = DeterministicRng::new(0x5eed_cafe_1234_5678);
    let alphabet: Vec<char> =
        "fn let mut for in while if else return pub 0123456789 abcxyz_ #[](){};:.,+-*/=<>!&|^\"\\ \n\téñ€中🦀🚀"
            .chars()
            .collect();

    for _ in 0..300 {
        let len = rng.next_usize(128);
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let ch = alphabet[rng.next_usize(alphabet.len())];
            s.push(ch);
        }
        // Must either parse cleanly or return an Err(Diagnostic) — never panic.
        match parse_source(&s) {
            Ok(ast) => {
                let mut mir = Lowerer::lower_program(&ast);
                let _ = optimize_program(&mut mir, OptConfig::for_level(3));
                let _ = verify_program(&mir);
            }
            Err(diag) => {
                let formatted = diag.format_with_source(&s);
                assert!(!formatted.is_empty());
            }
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
fn fuzz_malformed_rust_items_and_generics_never_panic() {
    let malformed_cases = [
        "pub struct S {",
        "pub struct S { x: i64",
        "pub struct S { x: i64 ) }",
        "pub struct S(i64, i64",
        "pub struct S<T",
        "enum E { A, B",
        "trait T { fn f(&self);",
        "impl Foo { fn bar(&self) { let x = \"unterminated;",
        "impl<T> Foo<T> where T: Copy { fn a() { /* unterminated",
        "impl Foo { fn raw() { let s = r###\"unterminated\"##; } }",
        "use std::collections::{HashMap, HashSet",
        "use std::fmt",
        "mod inner { pub struct X { a: i64",
        "type Alias<T> = Vec<T",
        "static X: i64 = { 1 + 2",
        "const Y: i64 = 42",
        "extern \"C\" { fn c_fn(x: i32) -> i32;",
        "extern \"C\" fn broken<T>(x: T -> T { x }",
        "pub fn generic<T: Copy,>(x: T) -> T where T: Copy",
        "pub fn bad_generics<T",
        "pub(crate fn bad_vis() {}",
        "#[requires(x > 0)] pub struct S { x: i64 }",
        "#[total] impl Foo { fn a(&self) {} }",
        "impl Foo { #[ensures(result >= 0)] fn a(&self) -> i64 { 0 } }",
    ];

    for src in malformed_cases {
        let err = parse_source(src).expect_err(&format!(
            "expected parse error for malformed input: {src:?}"
        ));
        let formatted = err.format_with_source(src);
        assert!(!formatted.is_empty());
    }

    // Deeply nested passthrough braces and generic angle brackets must not stack overflow.
    const DEPTH: usize = 20_000;
    let deep_struct = format!("pub struct S {{ {} }}", "{ ".repeat(DEPTH));
    assert!(parse_source(&deep_struct).is_err());

    let deep_generics = format!(
        "pub fn f{}T{}(x: i64) -> i64 {{ x }}",
        "<".repeat(DEPTH),
        ">".repeat(DEPTH)
    );
    assert!(parse_source(&deep_generics).is_err());

    let deep_refs = format!("pub fn f(x: {}i64) {{}}", "&".repeat(DEPTH));
    assert!(parse_source(&deep_refs).is_err());

    // Deterministic mutation fuzzing specifically over new Rust item keywords and delimiters.
    let mut rng = DeterministicRng::new(0x1234_abcd_5678_ef01);
    const FRAGS: &[&str] = &[
        "pub ",
        "pub(crate) ",
        "struct ",
        "enum ",
        "trait ",
        "impl ",
        "use ",
        "mod ",
        "type ",
        "static ",
        "const ",
        "extern \"C\" ",
        "unsafe ",
        "fn ",
        "where ",
        "Foo",
        "Bar",
        "T",
        "'a",
        "<",
        ">",
        "{",
        "}",
        "(",
        ")",
        "[",
        "]",
        ";",
        ":",
        "::",
        ",",
        "&",
        "&mut ",
        "->",
        "#[requires(x > 0)]",
        "#[total]",
        "#[derive(Debug)]",
        "#![allow(dead_code)]",
        "\"str\"",
        "r#\"raw\"#",
        "'x'",
        "/*",
        "*/",
        "// comment\n",
        "\n",
    ];
    for _ in 0..400 {
        let count = 1 + rng.next_usize(20);
        let mut s = String::new();
        for _ in 0..count {
            s.push_str(FRAGS[rng.next_usize(FRAGS.len())]);
        }
        match parse_source(&s) {
            Ok(ast) => {
                let mut mir = Lowerer::lower_program(&ast);
                let _ = optimize_program(&mut mir, OptConfig::for_level(3));
                let _ = verify_program(&mir);
            }
            Err(diag) => {
                assert!(!diag.format_with_source(&s).is_empty());
            }
        }
    }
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

fn generate_mutated_ruttl_source(rng: &mut DeterministicRng) -> String {
    const TOKENS: &[&str] = &[
        "#[requires(a.len() == b.len())]",
        "#[requires(a.len() >= 1)]",
        "#[ensures(result >= 0)]",
        "#[total]",
        "pub fn ",
        "fn ",
        "kernel",
        "helper",
        "(a: &[f64], b: &[f64]) -> f64",
        "(a: &[i64], out: &mut [i64])",
        "(x: i64, y: i64) -> i64",
        "{",
        "}",
        "let mut acc: i64 = 0;",
        "let mut sum: f64 = 0.0;",
        "for i in 0..a.len() {",
        "while x > 0 {",
        "if x > y {",
        "} else {",
        "acc += a[i] * b[i];",
        "out[i] = a[i] + 1;",
        "return acc;",
        "return sum;",
        "// comment\n",
        "/* block */",
        "/*",
        "\"",
        "(",
        ")",
        "[",
        "]",
        ";",
        "+",
        "-",
        "*",
        "/",
        "==",
        "!=",
        "<=",
        ">=",
        "&&",
        "||",
        "0",
        "1",
        "42",
        "9999999999999999999999",
        "\n",
        " ",
    ];
    const RAW_ALPHABET: &[u8] =
        b"fn let mut for in while if else return pub 0123456789 abcxyz_ #[](){};:.,+-*/=<>!&|^\"'\\ \n\t";

    if rng.next_usize(2) == 0 {
        let count = 1 + rng.next_usize(24);
        let mut s = String::with_capacity(count * 12);
        for _ in 0..count {
            s.push_str(TOKENS[rng.next_usize(TOKENS.len())]);
            if rng.next_usize(4) == 0 {
                s.push(' ');
            }
        }
        s
    } else {
        let len = rng.next_usize(256);
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            let b = RAW_ALPHABET[rng.next_usize(RAW_ALPHABET.len())];
            s.push(b as char);
        }
        s
    }
}

#[test]
#[ignore = "nightly time-bounded fuzz target; run with --ignored"]
fn nightly_fuzz_parser_and_pipeline() {
    let seed = parse_fuzz_seed(0x5eed_cafe_1234_5678);
    let budget = parse_fuzz_budget(15);
    let mut rng = DeterministicRng::new(seed);
    let start = Instant::now();
    let mut iterations = 0u64;
    let mut parsed_ok = 0u64;

    println!(
        "[fuzz:parser] starting with RUTTL_FUZZ_SEED=0x{seed:016x} budget={}s",
        budget.as_secs()
    );

    loop {
        let src = generate_mutated_ruttl_source(&mut rng);
        let opt_level = (rng.next_usize(4)) as u8;
        let result = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(ast) = parse_source(&src) {
                let mut mir = Lowerer::lower_program(&ast);
                let _ = optimize_program(&mut mir, OptConfig::for_level(opt_level));
                let _ = verify_program(&mir);
                true
            } else {
                false
            }
        }));

        match result {
            Ok(did_parse) => {
                if did_parse {
                    parsed_ok += 1;
                }
            }
            Err(_) => {
                panic!(
                    "parser/pipeline panic! Reproduce with: \
                     RUTTL_FUZZ_SEED=0x{seed:016x} cargo test --release --test reliability_fuzz \
                     nightly_fuzz_parser_and_pipeline -- --ignored --nocapture \
                     (iteration={iterations}, opt_level={opt_level}, input={src:?})"
                );
            }
        }

        iterations += 1;
        if start.elapsed() >= budget {
            break;
        }
    }

    println!(
        "[fuzz:parser] passed {iterations} iterations ({parsed_ok} parsed) in {:.2}s (seed=0x{seed:016x})",
        start.elapsed().as_secs_f64()
    );
}

#[test]
#[ignore = "nightly time-bounded fuzz target; run with --ignored"]
fn nightly_fuzz_runtime_simd_and_allocators() {
    #[repr(align(128))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Align128(u64);

    #[repr(align(128))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Align128Zst;

    let seed = parse_fuzz_seed(0xdead_beef_cafe_0001);
    let budget = parse_fuzz_budget(15);
    let mut rng = DeterministicRng::new(seed ^ 0x9e37_79b9_7f4a_7c15);
    let start = Instant::now();
    let mut iterations = 0u64;

    println!(
        "[fuzz:runtime] starting with RUTTL_FUZZ_SEED=0x{seed:016x} budget={}s",
        budget.as_secs()
    );

    loop {
        // 1. Randomized SIMD kernel verification with unaligned offsets.
        let len = rng.next_usize(385);
        let offset = rng.next_usize(4);
        let a_full: Vec<f64> = (0..len + offset)
            .map(|_| ((rng.next_u64() % 1000) as f64 - 500.0) * 0.25)
            .collect();
        let b_full: Vec<f64> = (0..len + offset)
            .map(|_| ((rng.next_u64() % 1000) as f64 - 500.0) * 0.25)
            .collect();
        let a = &a_full[offset..offset + len];
        let b = &b_full[offset..offset + len];

        let ref_dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let got_dot = dot_product_f64(a, b);
        assert!(
            (ref_dot - got_dot).abs() <= 1e-6 * ref_dot.abs().max(1.0),
            "dot_product_f64 mismatch (RUTTL_FUZZ_SEED=0x{seed:016x}, iter={iterations}, len={len}, offset={offset}): ref={ref_dot}, got={got_dot}"
        );

        let alpha = ((rng.next_u64() % 40) as f64 - 20.0) * 0.125;
        let mut y_ref = b.to_vec();
        for i in 0..len {
            y_ref[i] += alpha * a[i];
        }
        let mut y_buf = b_full.clone();
        axpy_f64(alpha, a, &mut y_buf[offset..offset + len]);
        for i in 0..len {
            assert!(
                (y_ref[i] - y_buf[offset + i]).abs() <= 1e-9,
                "axpy_f64 mismatch (RUTTL_FUZZ_SEED=0x{seed:016x}, iter={iterations}, len={len}, offset={offset}, idx={i})"
            );
        }

        let ints: Vec<i64> = (0..len).map(|_| rng.next_u64() as i64 % 100_000).collect();
        let ref_sum: i64 = ints.iter().copied().fold(0i64, i64::wrapping_add);
        assert_eq!(
            sum_i64(&ints),
            ref_sum,
            "sum_i64 mismatch (RUTTL_FUZZ_SEED=0x{seed:016x}, iter={iterations}, len={len})"
        );

        let bytes_full: Vec<u8> = (0..len + offset)
            .map(|_| (rng.next_u64() & 0xff) as u8)
            .collect();
        let bytes = &bytes_full[offset..offset + len];
        let mut ref_xor = 0u64;
        for (i, &byte) in bytes.iter().enumerate() {
            ref_xor ^= (byte as u64) << ((i & 7) * 8);
        }
        assert_eq!(
            xor_fold_bytes(bytes),
            ref_xor,
            "xor_fold_bytes mismatch (RUTTL_FUZZ_SEED=0x{seed:016x}, iter={iterations}, len={len}, offset={offset})"
        );

        let mut st_ref = vec![0.0f64; len];
        for i in 1..len.saturating_sub(1) {
            st_ref[i] = 0.25 * a[i - 1] + 0.5 * a[i] + 0.25 * a[i + 1];
        }
        let mut st_buf = vec![0.0f64; len + offset];
        stencil_3pt_f64(a, &mut st_buf[offset..offset + len]);
        for i in 0..len {
            assert!(
                (st_ref[i] - st_buf[offset + i]).abs() <= 1e-12,
                "stencil_3pt_f64 mismatch (RUTTL_FUZZ_SEED=0x{seed:016x}, iter={iterations}, len={len}, offset={offset}, idx={i})"
            );
        }

        // 2. Randomized BumpArena stress with varying page sizes and alignments.
        let page_size = 64 + rng.next_usize(960);
        let mut arena = BumpArena::with_page_size(page_size);
        for round in 0..4u64 {
            arena.reset();
            for op in 0..8u64 {
                let n = rng.next_usize(32);
                let val = iterations.wrapping_mul(31).wrapping_add(round * 16 + op);
                let u8s = arena.alloc_slice_fill(n, (val & 0xff) as u8);
                assert_eq!(u8s.len(), n);

                let aligned = arena.alloc_slice_fill(rng.next_usize(6), Align128(val));
                assert_eq!(aligned.as_ptr() as usize % 128, 0);
                assert!(aligned.iter().all(|&x| x == Align128(val)));

                let zst = arena.alloc_slice_fill(n, Align128Zst);
                assert_eq!(zst.as_ptr() as usize % 128, 0);
                assert_eq!(zst.len(), n);

                let nz = NonZeroU8::new(((val % 255) + 1) as u8).expect("non-zero");
                let nzs = arena.alloc_slice_fill(n, nz);
                assert!(nzs.iter().all(|&x| x == nz));
            }
        }

        // 3. Randomized SlabPool and RuttlVec verification.
        let mut pool = SlabPool::with_capacity(8);
        let mut live: Vec<(usize, u64)> = Vec::new();
        for step in 0..64u64 {
            if live.is_empty() || rng.next_usize(3) != 0 {
                let v = step ^ iterations;
                let h = pool.insert(v);
                live.push((h, v));
            } else {
                let idx = rng.next_usize(live.len());
                let (h, expected) = live.swap_remove(idx);
                assert_eq!(
                    pool.remove(h),
                    Some(expected),
                    "SlabPool mismatch (RUTTL_FUZZ_SEED=0x{seed:016x}, iter={iterations})"
                );
            }
            assert_eq!(pool.len(), live.len());
        }

        let vec_len = rng.next_usize(64);
        let mut rvec = RuttlVec::with_capacity(vec_len);
        for i in 0..vec_len {
            rvec.push(i as u64 ^ iterations);
        }
        for i in 0..vec_len {
            let idx = rvec.prove_index(i).expect("index in bounds");
            // SAFETY: `idx` was produced by `rvec.prove_index(i)`.
            assert_eq!(unsafe { *rvec.get_verified(idx) }, i as u64 ^ iterations);
            // SAFETY: `idx` was produced by `rvec.prove_index(i)`.
            unsafe { *rvec.get_mut_verified(idx) = (i as u64).wrapping_mul(3) };
            // SAFETY: `idx` remains valid because `rvec` length did not change.
            assert_eq!(
                unsafe { *rvec.get_verified(idx) },
                (i as u64).wrapping_mul(3)
            );
        }
        assert!(rvec.prove_index(vec_len).is_none());

        iterations += 1;
        if start.elapsed() >= budget {
            break;
        }
    }

    println!(
        "[fuzz:runtime] passed {iterations} iterations in {:.2}s (seed=0x{seed:016x})",
        start.elapsed().as_secs_f64()
    );
}
