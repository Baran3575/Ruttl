pub mod differential;
pub mod driver;
pub mod rust_emit;

pub use differential::{
    run_differential_case, run_differential_corpus, shared_compat_corpus, strip_ruttl_contracts,
    CaseStatus, DifferentialCase, DifferentialCaseResult, DifferentialReport, FailureStage,
};
pub use driver::{
    compile_rust_with_rustc, compile_source, CompileArtifact, CompileOptions, CompileTimings,
    CrateType,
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
            #[total]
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
            #[total]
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
            #[total]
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
            #[total]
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
            #[total]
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
            #[total]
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
            #[total]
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
            #[total]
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
}
