pub mod cache;
pub mod differential;
pub mod driver;
pub mod rust_emit;
pub mod sha256;

pub use cache::{
    compute_cache_key, default_cache_dir, rustc_version_string, ArtifactCache, CacheKeyInput,
};
pub use differential::{
    run_differential_case, run_differential_corpus, shared_compat_corpus, strip_ruttl_contracts,
    CaseStatus, DifferentialCase, DifferentialCaseResult, DifferentialReport, FailureStage,
};
pub use driver::{
    compile_rust_with_rustc, compile_rust_with_rustc_cached, compile_source, sanitize_crate_name,
    CompileArtifact, CompileOptions, CompileTimings, CrateType,
};
pub use rust_emit::{emit_rust, try_emit_rust};

#[cfg(test)]
mod tests {
    use std::process::Command;

    use ruttl_frontend::parse_source;
    use ruttl_mir::{optimize_program, Lowerer, MirStmt, OptConfig};

    use super::*;

    fn run_compiled_binary(
        name: &str,
        kernel_rust: &str,
        harness_main: &str,
        target_cpu: Option<&str>,
    ) -> String {
        let tmp_dir = std::env::temp_dir().join("ruttl_codegen_unit_tests");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let bin_path = tmp_dir.join(format!("{name}_{}", std::process::id()));
        let full_src = format!("{kernel_rust}\n{harness_main}");

        compile_rust_with_rustc(&full_src, &bin_path, CrateType::Bin, 3, target_cpu)
            .expect("emitted Rust should compile cleanly with rustc");

        let out = Command::new(&bin_path)
            .output()
            .expect("compiled binary should execute");
        let _ = std::fs::remove_file(&bin_path);

        assert!(
            out.status.success(),
            "binary {name} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    #[test]
    fn compiles_verified_kernel_to_native_lib() {
        let src = r#"
            #[requires(a.len() == b.len())]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let out_path = std::env::temp_dir().join("ruttl_test_dot.rlib");
        let opts = CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: Some(out_path.clone()),
            use_unchecked: true,
            target_cpu: None,
            ..CompileOptions::default()
        };
        let artifact = compile_source(src, &opts).expect("compilation should succeed");
        assert!(artifact.emitted_rust.contains("get_unchecked"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_3"));
        assert!(artifact.emitted_rust.contains("_ruttl_i += 4;"));
        assert!(out_path.exists());
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn simd_dot_product_emits_unrolled_and_matches_across_lengths() {
        let src = r#"
            #[requires(a.len() == b.len())]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 17;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let artifact = compile_source(src, &CompileOptions::default()).expect("compile succeeds");
        assert!(artifact
            .emitted_rust
            .contains("// [ruttl-simd: DotProduct, width=4]"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_3"));
        assert!(artifact
            .emitted_rust
            .contains("for i in _ruttl_i.._ruttl_n"));

        let harness = r#"
            fn main() {
                for len in [0usize, 1, 3, 4, 5, 7, 8, 15, 16] {
                    let a: Vec<i64> = (0..len as i64).map(|x| x * 3 - 7).collect();
                    let b: Vec<i64> = (0..len as i64).map(|x| 5 - x * 2).collect();
                    let expected: i64 = 17 + a.iter().zip(&b).map(|(x, y)| x * y).sum::<i64>();
                    let got = dot_i64(&a, &b);
                    assert_eq!(got, expected, "mismatch for len={len}");
                }
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary("simd_dot_product", &artifact.emitted_rust, harness, None),
            "ok"
        );
    }

    #[test]
    fn simd_sum_reduction_emits_unrolled_and_matches_across_lengths() {
        let src = r#"
            pub fn sum_i64(a: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i];
                }
                return acc;
            }
        "#;
        let artifact = compile_source(src, &CompileOptions::default()).expect("compile succeeds");
        assert!(artifact
            .emitted_rust
            .contains("// [ruttl-simd: SumReduction, width=4]"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_3"));
        assert!(artifact
            .emitted_rust
            .contains("for i in _ruttl_i.._ruttl_n"));

        let harness = r#"
            fn main() {
                for len in [0usize, 1, 3, 4, 5, 7, 8, 15, 16] {
                    let a: Vec<i64> = (0..len as i64).map(|x| x * 11 - 23).collect();
                    let expected: i64 = a.iter().sum();
                    let got = sum_i64(&a);
                    assert_eq!(got, expected, "mismatch for len={len}");
                }
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary("simd_sum_reduction", &artifact.emitted_rust, harness, None),
            "ok"
        );
    }

    #[test]
    fn simd_xor_fold_emits_unrolled_and_matches_across_lengths() {
        let src = r#"
            #[total]
            pub fn xor_u64(a: &[u64]) -> u64 {
                let mut acc: u64 = 42;
                for i in 0..a.len() {
                    acc = acc ^ a[i];
                }
                return acc;
            }
        "#;
        let artifact = compile_source(src, &CompileOptions::default()).expect("compile succeeds");
        assert!(artifact
            .emitted_rust
            .contains("// [ruttl-simd: XorFold, width=4]"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("_ruttl_acc_3"));
        assert!(artifact
            .emitted_rust
            .contains("for i in _ruttl_i.._ruttl_n"));

        let harness = r#"
            fn main() {
                for len in [0usize, 1, 3, 4, 5, 7, 8, 15, 16] {
                    let a: Vec<u64> = (0..len as u64).map(|x| x.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
                    let expected: u64 = a.iter().fold(42u64, |acc, &x| acc ^ x);
                    let got = xor_u64(&a);
                    assert_eq!(got, expected, "mismatch for len={len}");
                }
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary("simd_xor_fold", &artifact.emitted_rust, harness, None),
            "ok"
        );
    }

    #[test]
    fn simd_elementwise_map_emits_unrolled_and_matches_across_lengths() {
        let src = r#"
            #[requires(input.len() == output.len())]
            pub fn scale_copy(input: &[i64], output: &mut [i64], factor: i64) {
                for i in 0..input.len() {
                    output[i] = input[i] * factor;
                }
            }
        "#;
        let artifact = compile_source(src, &CompileOptions::default()).expect("compile succeeds");
        assert!(artifact
            .emitted_rust
            .contains("// [ruttl-simd: ElementwiseMap, width=4]"));
        assert!(artifact.emitted_rust.contains("_ruttl_i += 4;"));
        assert!(artifact
            .emitted_rust
            .contains("get_unchecked_mut((_ruttl_i + 3))"));
        assert!(artifact
            .emitted_rust
            .contains("for i in _ruttl_i.._ruttl_n"));

        let harness = r#"
            fn main() {
                for len in [0usize, 1, 3, 4, 5, 7, 8, 15, 16] {
                    let input: Vec<i64> = (0..len as i64).map(|x| x * 5 - 13).collect();
                    let mut output = vec![0i64; len];
                    scale_copy(&input, &mut output, -9);
                    let expected: Vec<i64> = input.iter().map(|x| x * -9).collect();
                    assert_eq!(output, expected, "mismatch for len={len}");
                }
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary(
                "simd_elementwise_map",
                &artifact.emitted_rust,
                harness,
                None
            ),
            "ok"
        );
    }

    #[test]
    fn simd_width_8_unrolls_eight_lanes_and_matches_scalar() {
        let src = r#"
            #[requires(a.len() == b.len())]
            pub fn dot8(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let ast = parse_source(src).expect("parse succeeds");
        let mut mir = Lowerer::lower_program(&ast);
        optimize_program(&mut mir, OptConfig::for_level(3));
        for stmt in &mut mir.functions[0].body {
            if let MirStmt::ForLoop {
                simd_plan: Some(plan),
                ..
            } = stmt
            {
                plan.vector_width = 8;
            }
        }
        let emitted = emit_rust(&mir, true);
        assert!(emitted.contains("_ruttl_acc_7"));
        assert!(emitted.contains("_ruttl_i += 8;"));

        let harness = r#"
            fn main() {
                for len in [0usize, 1, 7, 8, 9, 16, 19] {
                    let a: Vec<i64> = (0..len as i64).map(|x| x + 1).collect();
                    let b: Vec<i64> = (0..len as i64).map(|x| x * 2 - 3).collect();
                    let expected: i64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
                    assert_eq!(dot8(&a, &b), expected, "mismatch for len={len}");
                }
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary("simd_width_8", &emitted, harness, None),
            "ok"
        );
    }

    #[test]
    fn float_reduction_falls_back_to_scalar_without_reassociation() {
        let src = r#"
            #[requires(a.len() == b.len())]
            #[total]
            pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
                let mut acc: f64 = 0.0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let artifact = compile_source(src, &CompileOptions::default()).expect("compile succeeds");
        assert!(!artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("for i in 0..a.len()"));
    }

    #[test]
    fn unchecked_disabled_keeps_checked_scalar_loop() {
        let src = r#"
            #[requires(a.len() == b.len())]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let opts = CompileOptions {
            use_unchecked: false,
            ..CompileOptions::default()
        };
        let artifact = compile_source(src, &opts).expect("compile succeeds");
        assert!(!artifact.emitted_rust.contains("get_unchecked"));
        assert!(!artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("for i in 0..a.len()"));
    }

    #[test]
    fn compiles_with_target_cpu_native() {
        let src = r#"
            #[requires(a.len() == b.len())]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let out_path = std::env::temp_dir().join("ruttl_test_dot_native.rlib");
        let opts = CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: Some(out_path.clone()),
            use_unchecked: true,
            target_cpu: Some("native".to_string()),
            ..CompileOptions::default()
        };
        let artifact = compile_source(src, &opts).expect("native target-cpu build should succeed");
        assert!(out_path.exists());
        let _ = std::fs::remove_file(&out_path);

        let harness = r#"
            fn main() {
                let a: Vec<i64> = (1..=35).collect();
                let b: Vec<i64> = (1..=35).map(|x| x * 2).collect();
                let expected: i64 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
                assert_eq!(dot_i64(&a, &b), expected);
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary(
                "simd_target_cpu_native",
                &artifact.emitted_rust,
                harness,
                Some("native")
            ),
            "ok"
        );
    }

    #[test]
    fn unsupported_loop_pattern_falls_back_to_scalar() {
        let src = r#"
            pub fn conditional_sum(a: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    if a[i] > 0 {
                        acc += a[i];
                    }
                }
                return acc;
            }
        "#;
        let artifact = compile_source(src, &CompileOptions::default()).expect("compile succeeds");
        assert!(!artifact.emitted_rust.contains("_ruttl_acc_0"));
        assert!(artifact.emitted_rust.contains("for i in 0..a.len()"));

        let harness = r#"
            fn main() {
                let a = [-5i64, 3, -2, 7, 10, -1, 4];
                assert_eq!(conditional_sum(&a), 24);
                println!("ok");
            }
        "#;
        assert_eq!(
            run_compiled_binary(
                "unsupported_fallback",
                &artifact.emitted_rust,
                harness,
                None
            ),
            "ok"
        );
    }

    #[test]
    fn try_emit_rust_rejects_if_expr_in_pub_requires() {
        use ruttl_frontend::ast::{Block, Contract, ContractKind, Expr, ExprKind};
        use ruttl_frontend::diagnostics::Span;

        let src = r#"
            pub fn f(x: i64) -> i64 {
                return x;
            }
        "#;
        let ast = parse_source(src).expect("parse succeeds");
        let mut mir = Lowerer::lower_program(&ast);
        let span = Span::default();
        mir.functions[0].contracts.push(Contract {
            kind: ContractKind::Requires(Expr {
                kind: ExprKind::If {
                    cond: Box::new(Expr {
                        kind: ExprKind::BoolLit(true),
                        span,
                    }),
                    then_block: Block {
                        stmts: Vec::new(),
                        tail: Some(Box::new(Expr {
                            kind: ExprKind::BoolLit(true),
                            span,
                        })),
                        span,
                    },
                    else_block: Block {
                        stmts: Vec::new(),
                        tail: Some(Box::new(Expr {
                            kind: ExprKind::BoolLit(false),
                            span,
                        })),
                        span,
                    },
                },
                span,
            }),
            span,
        });
        let err = try_emit_rust(&mir, true)
            .expect_err("ExprKind::If in pub #[requires] must be rejected");
        assert!(err.contains("conditional `if` expression"));
    }

    #[test]
    fn strip_ruttl_contracts_removes_only_ruttl_attributes() {
        let src = r###"
            #[no_mangle]
            #[requires(a.len() == b.len() && (a[0] + b[1]) >= 0)]
            #[ensures(result >= (a[0] * (1 + 2)))]
            #[total]
            #[inline(never)]
            pub fn demo<'a>(a: &'a [i64], b: &'a [i64]) -> i64 {
                // #[requires(not_stripped_in_line_comment)]
                /* #[ensures(not_stripped_in_block_comment /* nested #[total] */)] */
                let s1 = "#[requires(in_string)] #[total]";
                let s2 = r#"#[ensures(in_raw_string)] #[total]"#;
                let s3 = r##"#[requires("nested")]"##;
                let c1 = '#';
                let c2 = '\'';
                let hex = 0xFF;
                let bin = 0b1010;
                let oct = 0o77;
                hex + bin + oct + a[0] + b[0]
            }
        "###;

        let stripped = strip_ruttl_contracts(src);
        assert!(stripped.contains("#[no_mangle]"));
        assert!(stripped.contains("#[inline(never)]"));
        assert!(stripped.contains("fn demo<'a>(a: &'a [i64], b: &'a [i64]) -> i64"));
        assert!(stripped.contains("// #[requires(not_stripped_in_line_comment)]"));
        assert!(stripped
            .contains("/* #[ensures(not_stripped_in_block_comment /* nested #[total] */)] */"));
        assert!(stripped.contains(r##"let s1 = "#[requires(in_string)] #[total]";"##));
        assert!(stripped.contains(r###"let s2 = r#"#[ensures(in_raw_string)] #[total]"#;"###));
        assert!(stripped.contains(r####"let s3 = r##"#[requires("nested")]"##;"####));
        assert!(stripped.contains("let c1 = '#';"));
        assert!(stripped.contains(r"let c2 = '\'';"));
        assert!(stripped.contains("0xFF"));
        assert!(stripped.contains("0b1010"));
        assert!(stripped.contains("0o77"));
        assert!(!stripped.contains("#[requires(a.len()"));
        assert!(!stripped.contains("#[ensures(result"));
        // Only the comment/string occurrences of #[total] should remain
        assert_eq!(stripped.matches("#[total]").count(), 3);
    }

    #[test]
    fn strip_ruttl_contracts_preserves_similar_names_and_inner_attrs() {
        let src = r#"
            #![allow(dead_code)]
            #[total_count]
            #[requires_something(x)]
            #[my_mod::requires(x)]
            #[total]
            pub fn f(x: i64) -> i64 { x }
        "#;
        let stripped = strip_ruttl_contracts(src);
        assert!(stripped.contains("#![allow(dead_code)]"));
        assert!(stripped.contains("#[total_count]"));
        assert!(stripped.contains("#[requires_something(x)]"));
        assert!(stripped.contains("#[my_mod::requires(x)]"));
        assert!(!stripped.contains("#[total]"));
    }

    #[test]
    fn strip_ruttl_contracts_does_not_panic_on_malformed_attrs() {
        let malformed = "#[requires(a.len() == b.len() pub fn f() {}";
        let stripped = strip_ruttl_contracts(malformed);
        assert_eq!(stripped, malformed);
    }

    fn make_temp_test_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static DIR_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ruttl_cache_test_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn artifact_cache_hits_on_unchanged_and_comment_only_edits() {
        let root = make_temp_test_dir("hit_and_comment");
        let cache_dir = root.join("cache");
        let out_path = root.join("dot_cached.rlib");

        let src_v1 = r#"
            #[requires(a.len() == b.len())]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let opts = CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: Some(out_path.clone()),
            use_unchecked: true,
            target_cpu: None,
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
        };

        let first = compile_source(src_v1, &opts).expect("cold build should succeed");
        assert!(!first.cache_hit, "first build must be a cache miss");
        assert!(out_path.exists());
        let first_bytes = std::fs::read(&out_path).expect("read first artifact");
        assert!(!first_bytes.is_empty());

        // Remove output to prove the second build restores it from cache.
        std::fs::remove_file(&out_path).expect("remove output file");
        let second = compile_source(src_v1, &opts).expect("warm build should succeed");
        assert!(second.cache_hit, "second build must hit the cache");
        let second_bytes = std::fs::read(&out_path).expect("read cached artifact");
        assert_eq!(first_bytes, second_bytes);

        // Comment-only / formatting-only edit produces identical emitted Rust -> cache hit.
        let src_comment_only = r#"
            // This comment does not alter emitted Rust code.
            #[requires(a.len() == b.len())]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let third = compile_source(src_comment_only, &opts).expect("comment-only build succeeds");
        assert!(
            third.cache_hit,
            "comment-only change with identical emitted Rust must hit cache"
        );
        assert_eq!(
            std::fs::read(&out_path).expect("read third artifact"),
            first_bytes
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn artifact_cache_misses_on_flag_crate_name_or_source_changes() {
        let root = make_temp_test_dir("miss_on_changes");
        let cache_dir = root.join("cache");
        let lib_out = root.join("kernel_a.rlib");

        let src_a = r#"
            pub fn main() {
                let x: i64 = 1 + 2;
                let _ = x;
            }
        "#;
        let base_opts = CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: Some(lib_out.clone()),
            use_unchecked: true,
            target_cpu: None,
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
        };

        let cold = compile_source(src_a, &base_opts).expect("base build succeeds");
        assert!(!cold.cache_hit);

        // Different opt_level -> miss
        let mut opt1_opts = base_opts.clone();
        opt1_opts.opt_level = 1;
        let opt1 = compile_source(src_a, &opt1_opts).expect("opt1 build succeeds");
        assert!(!opt1.cache_hit, "opt_level change must miss cache");

        // Different crate_type (Bin vs Lib) -> miss, and cached binary executes cleanly
        let bin_out = root.join("kernel_a");
        let mut bin_opts = base_opts.clone();
        bin_opts.crate_type = CrateType::Bin;
        bin_opts.output_path = Some(bin_out.clone());
        let bin_cold = compile_source(src_a, &bin_opts).expect("bin cold build succeeds");
        assert!(!bin_cold.cache_hit, "crate_type change must miss cache");
        std::fs::remove_file(&bin_out).expect("remove bin");
        let bin_warm = compile_source(src_a, &bin_opts).expect("bin warm build succeeds");
        assert!(bin_warm.cache_hit, "second bin build must hit cache");
        let status = Command::new(&bin_out)
            .status()
            .expect("cached binary must be executable");
        assert!(status.success());

        // Different output crate stem -> miss
        let mut renamed_opts = base_opts.clone();
        renamed_opts.output_path = Some(root.join("kernel_b.rlib"));
        let renamed = compile_source(src_a, &renamed_opts).expect("renamed build succeeds");
        assert!(!renamed.cache_hit, "crate name change must miss cache");

        // Different target_cpu -> miss
        let mut cpu_opts = base_opts.clone();
        cpu_opts.target_cpu = Some("native".to_string());
        let cpu = compile_source(src_a, &cpu_opts).expect("target_cpu build succeeds");
        assert!(!cpu.cache_hit, "target_cpu change must miss cache");

        // Different source semantics -> miss
        let src_b = r#"
            pub fn main() {
                let x: i64 = 1 + 3;
                let _ = x;
            }
        "#;
        let changed = compile_source(src_b, &base_opts).expect("changed source build succeeds");
        assert!(!changed.cache_hit, "semantic source change must miss cache");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn artifact_cache_no_cache_bypasses_existing_entry() {
        let root = make_temp_test_dir("no_cache");
        let cache_dir = root.join("cache");
        let out_path = root.join("bypass.rlib");

        let src = r#"
            pub fn add(x: i64, y: i64) -> i64 {
                return x + y;
            }
        "#;
        let cached_opts = CompileOptions {
            output_path: Some(out_path.clone()),
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
            ..CompileOptions::default()
        };

        let first = compile_source(src, &cached_opts).expect("populate cache");
        assert!(!first.cache_hit);
        let second = compile_source(src, &cached_opts).expect("confirm cache hit");
        assert!(second.cache_hit);

        let no_cache_opts = CompileOptions {
            use_cache: false,
            ..cached_opts
        };
        let bypassed = compile_source(src, &no_cache_opts).expect("--no-cache build succeeds");
        assert!(
            !bypassed.cache_hit,
            "use_cache=false must bypass existing cache entry"
        );
        assert!(out_path.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn artifact_cache_recovers_from_corrupted_artifact_and_metadata() {
        let root = make_temp_test_dir("corrupt_recovery");
        let cache_dir = root.join("cache");
        let out_path = root.join("recover.rlib");

        let src = r#"
            pub fn mul(x: i64, y: i64) -> i64 {
                return x * y;
            }
        "#;
        let opts = CompileOptions {
            output_path: Some(out_path.clone()),
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
            ..CompileOptions::default()
        };

        let first = compile_source(src, &opts).expect("initial build succeeds");
        assert!(!first.cache_hit);
        let good_bytes = std::fs::read(&out_path).expect("read good artifact");

        // Locate the cached artifact and meta files.
        let key = compute_cache_key(&CacheKeyInput {
            emitted_rust: &first.emitted_rust,
            crate_name: &sanitize_crate_name(&out_path),
            crate_type: opts.crate_type,
            opt_level: opts.opt_level,
            target_cpu: opts.target_cpu.as_deref(),
            ruttl_version: env!("CARGO_PKG_VERSION"),
            rustc_version: &rustc_version_string(Some(&cache_dir)).expect("rustc version"),
        });
        let cache = ArtifactCache::new(cache_dir.clone());
        let (artifact_path, meta_path) = cache.entry_paths(&key);
        assert!(artifact_path.exists());
        assert!(meta_path.exists());

        // 1. Corrupt the cached artifact bytes -> must recover cleanly via rebuild.
        std::fs::write(&artifact_path, b"corrupted_bytes").expect("corrupt artifact");
        let recovered = compile_source(src, &opts).expect("rebuild after corrupted artifact");
        assert!(
            !recovered.cache_hit,
            "corrupted artifact must trigger cache miss and rebuild"
        );
        assert_eq!(
            std::fs::read(&out_path)
                .expect("read recovered artifact")
                .len(),
            good_bytes.len()
        );
        // Subsequent build should now hit the repaired cache entry.
        let after_repair = compile_source(src, &opts).expect("hit repaired cache");
        assert!(after_repair.cache_hit);

        // 2. Corrupt the metadata file -> must also recover cleanly.
        std::fs::write(&meta_path, "not valid metadata\n").expect("corrupt meta");
        let recovered_meta = compile_source(src, &opts).expect("rebuild after corrupted meta");
        assert!(
            !recovered_meta.cache_hit,
            "corrupted meta must trigger cache miss and rebuild"
        );
        let after_meta_repair = compile_source(src, &opts).expect("hit meta-repaired cache");
        assert!(after_meta_repair.cache_hit);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn artifact_cache_not_touched_when_output_path_is_none() {
        let root = make_temp_test_dir("no_output");
        let cache_dir = root.join("should_not_exist");
        let src = r#"
            pub fn id(x: i64) -> i64 {
                return x;
            }
        "#;
        let opts = CompileOptions {
            output_path: None,
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
            ..CompileOptions::default()
        };

        let art = compile_source(src, &opts).expect("compile without output succeeds");
        assert!(!art.cache_hit);
        assert!(
            !cache_dir.exists(),
            "cache dir must not be created when output_path is None"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn artifact_cache_handles_concurrent_builds_safely() {
        let root = make_temp_test_dir("concurrent");
        let cache_dir = root.join("cache");
        let out_path = root.join("concurrent.rlib");
        let src = r#"
            pub fn square(x: i64) -> i64 {
                return x * x;
            }
        "#;

        let mut handles = Vec::new();
        for _ in 0..4 {
            let cache_dir = cache_dir.clone();
            let out_path = out_path.clone();
            let src = src.to_string();
            handles.push(std::thread::spawn(move || {
                let opts = CompileOptions {
                    output_path: Some(out_path),
                    use_cache: true,
                    cache_dir: Some(cache_dir),
                    ..CompileOptions::default()
                };
                compile_source(&src, &opts).expect("concurrent build must succeed")
            }));
        }

        for h in handles {
            let art = h.join().expect("thread must not panic");
            assert!(art.output_path.is_some());
        }

        // After concurrent builds finish, the cache entry must be valid and hit cleanly.
        let verify_opts = CompileOptions {
            output_path: Some(out_path.clone()),
            use_cache: true,
            cache_dir: Some(cache_dir.clone()),
            ..CompileOptions::default()
        };
        let final_art = compile_source(src, &verify_opts).expect("post-concurrent build succeeds");
        assert!(final_art.cache_hit);
        assert!(out_path.exists());

        let _ = std::fs::remove_dir_all(&root);
    }
}
