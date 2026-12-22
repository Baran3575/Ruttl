use std::process::Command;

use ruttl_codegen::{
    compile_rust_with_rustc, compile_source, emit_rust, CompileOptions, CrateType,
};
use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, MirStmt, OptConfig, Rvalue};
use ruttl_verifier::{verify_program, VerificationKind};

#[test]
fn transitive_equal_lengths_prove_all_bounds_checks() {
    let src = r#"
        #[requires(a.len() == b.len() && b.len() == c.len())]
        pub fn tri_sum(a: &[i64], b: &[i64], c: &[i64]) -> i64 {
            let mut acc: i64 = 0;
            for i in 0..a.len() {
                acc += a[i] + b[i] + c[i];
            }
            return acc;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert_eq!(stats.bounds_checks_total, 3);
    assert_eq!(stats.bounds_checks_eliminated, 3);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert_eq!(report.total_verified_unchecked(), 3);
}

#[test]
fn constant_index_with_min_length_contract_is_verified() {
    let src = r#"
        #[requires(buf.len() >= 4)]
        pub fn first_plus_fourth(buf: &[i64]) -> i64 {
            return buf[0] + buf[3];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert_eq!(stats.bounds_checks_eliminated, 2);
    assert!(report.is_ok());
}

#[test]
fn verifier_catches_tampered_unchecked_read_without_proof() {
    let src = r#"
        pub fn unchecked_bug(buf: &[i64], idx: usize) -> i64 {
            return buf[idx];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);

    // Manually tamper with MIR to force an unchecked read without any contract.
    for stmt in &mut mir.functions[0].body {
        if let MirStmt::Let {
            rvalue: Rvalue::IndexRead { checked, .. },
            ..
        } = stmt
        {
            *checked = false;
        }
    }

    let report = verify_program(&mir);
    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn verifier_rejects_unknown_contract_identifier() {
    let src = r#"
        #[requires(ghost_var < a.len())]
        pub fn bad_contract(a: &[i64]) -> i64 {
            return 0;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::PreconditionWellFormed));
}

#[test]
fn verifier_proves_arithmetic_postcondition() {
    let src = r#"
        #[requires(x >= 10 && x <= 1000)]
        #[ensures(result >= 15)]
        #[total]
        pub fn add_five(x: i64) -> i64 {
            let y: i64 = x + 5;
            return y;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
}

#[test]
fn boundary_assert_emitted_and_panics_safely_on_contract_violation() {
    let src = r#"
        #[requires(a.len() == b.len())]
        pub fn dot_unchecked_boundary(a: &[i64], b: &[i64]) -> i64 {
            let mut acc: i64 = 0;
            for i in 0..a.len() {
                acc += a[i] * b[i];
            }
            return acc;
        }
    "#;

    let unchecked_art = compile_source(
        src,
        &CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: None,
            use_unchecked: true,
            target_cpu: None,
            ..CompileOptions::default()
        },
    )
    .expect("unchecked compilation should succeed");

    let checked_art = compile_source(
        src,
        &CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: None,
            use_unchecked: false,
            target_cpu: None,
            ..CompileOptions::default()
        },
    )
    .expect("checked compilation should succeed");

    // Both unchecked and checked modes must emit the entry boundary assertion.
    assert!(
        unchecked_art.emitted_rust.contains("assert!("),
        "expected boundary assert! in unchecked mode:\n{}",
        unchecked_art.emitted_rust
    );
    assert!(
        unchecked_art.emitted_rust.contains("contract violation:"),
        "expected contract violation message in unchecked mode:\n{}",
        unchecked_art.emitted_rust
    );
    assert!(
        unchecked_art.emitted_rust.contains("get_unchecked"),
        "expected unchecked inner-loop indexing:\n{}",
        unchecked_art.emitted_rust
    );
    assert!(
        checked_art.emitted_rust.contains("assert!("),
        "expected boundary assert! in checked mode:\n{}",
        checked_art.emitted_rust
    );
    assert_eq!(unchecked_art.opt_stats.bounds_checks_total, 2);
    assert_eq!(unchecked_art.opt_stats.bounds_checks_eliminated, 2);

    let tmp_dir = std::env::temp_dir().join("ruttl_soundness_tests");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Verify valid equal-length call succeeds.
    let ok_bin = tmp_dir.join("boundary_ok_bin");
    let ok_src = format!(
        "{}\nfn main() {{ println!(\"{{}}\", dot_unchecked_boundary(&[1, 2, 3], &[4, 5, 6])); }}\n",
        unchecked_art.emitted_rust
    );
    compile_rust_with_rustc(&ok_src, &ok_bin, CrateType::Bin, 3, None)
        .expect("ok harness should compile");
    let ok_out = Command::new(&ok_bin)
        .output()
        .expect("ok harness should run");
    let _ = std::fs::remove_file(&ok_bin);
    assert!(ok_out.status.success());
    assert_eq!(String::from_utf8_lossy(&ok_out.stdout).trim(), "32");

    // Verify mismatched-length call panics safely at the boundary contract check.
    let panic_bin = tmp_dir.join("boundary_panic_bin");
    let panic_src = format!(
        "{}\nfn main() {{ let _ = dot_unchecked_boundary(&[1, 2, 3], &[4, 5]); }}\n",
        unchecked_art.emitted_rust
    );
    compile_rust_with_rustc(&panic_src, &panic_bin, CrateType::Bin, 3, None)
        .expect("panic harness should compile");
    let panic_out = Command::new(&panic_bin)
        .output()
        .expect("panic harness should run");
    let _ = std::fs::remove_file(&panic_bin);
    assert!(
        !panic_out.status.success(),
        "expected contract violation panic on mismatched slices"
    );
    let stderr = String::from_utf8_lossy(&panic_out.stderr);
    assert!(
        stderr.contains("contract violation:"),
        "expected contract violation message in stderr, got: {stderr}"
    );
}

#[test]
fn signed_index_without_non_negative_contract_stays_checked() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn signed_neg_index(a: &[i64], idx: i64) -> i64 {
            return a[idx];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert_eq!(stats.bounds_checks_total, 1);
    assert_eq!(stats.bounds_checks_eliminated, 0);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert_eq!(report.total_verified_unchecked(), 0);
    assert_eq!(report.functions[0].checked_accesses, 1);

    let has_checked_read = mir.functions[0].body.iter().any(|stmt| {
        matches!(
            stmt,
            MirStmt::Let {
                rvalue: Rvalue::IndexRead { checked: true, .. },
                ..
            }
        )
    });
    assert!(has_checked_read, "expected IndexRead to stay checked=true");

    let emitted = emit_rust(&mir, true);
    assert!(
        !emitted.contains("get_unchecked"),
        "must not emit get_unchecked for unproven signed index:\n{emitted}"
    );
    assert!(
        emitted.contains("a[idx]"),
        "expected safe indexing:\n{emitted}"
    );
}

#[test]
fn verifier_rejects_tampered_signed_index_without_non_negative_proof() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn signed_neg_index(a: &[i64], idx: i64) -> i64 {
            return a[idx];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let _ = optimize_program(&mut mir, OptConfig::for_level(3));

    // Tamper MIR to mark the signed index read unchecked without an idx >= 0 proof.
    for stmt in &mut mir.functions[0].body {
        if let MirStmt::Let {
            rvalue: Rvalue::IndexRead { checked, .. },
            ..
        } = stmt
        {
            *checked = false;
        }
    }

    let report = verify_program(&mir);
    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn signed_index_with_non_negative_contract_is_verified_and_unchecked() {
    for contract in [
        "#[requires(idx >= 0 && idx < a.len())]",
        "#[requires(idx > -1 && idx < a.len())]",
    ] {
        let src = format!(
            r#"
            {contract}
            pub fn signed_checked_index(a: &[i64], idx: i64) -> i64 {{
                return a[idx];
            }}
        "#
        );
        let ast = parse_source(&src).unwrap();
        let mut mir = Lowerer::lower_program(&ast);
        let stats = optimize_program(&mut mir, OptConfig::for_level(3));
        let report = verify_program(&mir);

        assert_eq!(stats.bounds_checks_total, 1, "contract: {contract}");
        assert_eq!(stats.bounds_checks_eliminated, 1, "contract: {contract}");
        assert!(
            report.is_ok(),
            "contract: {contract}, errors: {:?}",
            report.functions
        );
        assert_eq!(report.total_verified_unchecked(), 1, "contract: {contract}");

        let emitted = emit_rust(&mir, true);
        assert!(
            emitted.contains("assert!("),
            "expected entry assert! for {contract}:\n{emitted}"
        );
        assert!(
            emitted.contains("get_unchecked"),
            "expected get_unchecked for {contract}:\n{emitted}"
        );
    }
}

#[test]
fn contract_assertion_lowering_handles_all_expression_kinds() {
    let src = r#"
        #[requires(!flag && a.len() >= 1 && (n as usize) <= a.len() && x >= -1 && scale > 0.0 && true)]
        pub fn complex_contract(a: &[i64], n: i64, x: i64, scale: f64, flag: bool) -> i64 {
            return a[0];
        }
    "#;
    let art = compile_source(
        src,
        &CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: None,
            use_unchecked: true,
            target_cpu: None,
            ..CompileOptions::default()
        },
    )
    .expect("complex contract should compile");

    assert!(art.emitted_rust.contains("assert!("));
    assert!(art.emitted_rust.contains("(!flag)"));
    assert!(art.emitted_rust.contains("(n as usize)"));
    assert!(art.emitted_rust.contains("(-1)"));
    assert!(art.emitted_rust.contains("0.0"));
    assert!(art.emitted_rust.contains("true"));

    let tmp_lib = std::env::temp_dir()
        .join("ruttl_soundness_tests")
        .join("complex_contract.rlib");
    compile_rust_with_rustc(&art.emitted_rust, &tmp_lib, CrateType::Lib, 2, None)
        .expect("emitted complex contract should compile with rustc");
    let _ = std::fs::remove_file(&tmp_lib);
}

fn force_all_unchecked(stmts: &mut [MirStmt]) {
    for stmt in stmts {
        match stmt {
            MirStmt::BoundsCheck { eliminated, .. } => *eliminated = true,
            MirStmt::Let {
                rvalue: Rvalue::IndexRead { checked, .. },
                ..
            }
            | MirStmt::Assign {
                rvalue: Rvalue::IndexRead { checked, .. },
                ..
            } => *checked = false,
            MirStmt::IndexWrite { checked, .. } => *checked = false,
            MirStmt::ForLoop { body, .. } | MirStmt::WhileLoop { body, .. } => {
                force_all_unchecked(body);
            }
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                force_all_unchecked(then_body);
                force_all_unchecked(else_body);
            }
            _ => {}
        }
    }
}

#[test]
fn oob_after_assign_preserves_bounds_check_and_rejects_tampered_mir() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn oob_after_assign(a: &[i64], mut idx: usize) -> i64 {
            idx = idx + 1;
            return a[idx];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);
    let emitted = emit_rust(&mir, true);

    assert_eq!(stats.bounds_checks_total, 1);
    assert_eq!(stats.bounds_checks_eliminated, 0);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert_eq!(report.total_verified_unchecked(), 0);
    assert!(
        !emitted.contains("get_unchecked"),
        "must not emit get_unchecked:\n{emitted}"
    );

    // Independently verify that tampered MIR with unchecked access after mutation is rejected.
    force_all_unchecked(&mut mir.functions[0].body);
    let tampered_report = verify_program(&mir);
    assert!(!tampered_report.is_ok());
    assert!(tampered_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn oob_after_if_branch_preserves_bounds_check_and_rejects_tampered_mir() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn oob_after_if_branch(a: &[i64], mut idx: usize, flag: bool) -> i64 {
            if flag {
                idx = idx + 1;
            }
            return a[idx];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);
    let emitted = emit_rust(&mir, true);

    assert_eq!(stats.bounds_checks_total, 1);
    assert_eq!(stats.bounds_checks_eliminated, 0);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert_eq!(report.total_verified_unchecked(), 0);
    assert!(
        !emitted.contains("get_unchecked"),
        "must not emit get_unchecked:\n{emitted}"
    );

    force_all_unchecked(&mut mir.functions[0].body);
    let tampered_report = verify_program(&mir);
    assert!(!tampered_report.is_ok());
    assert!(tampered_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn oob_after_while_preserves_bounds_check_and_rejects_tampered_mir() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn oob_after_while(a: &[i64], mut idx: usize, n: i64) -> i64 {
            let mut k: i64 = 0;
            while k < n {
                idx = idx + 1;
                k = k + 1;
            }
            return a[idx];
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);
    let emitted = emit_rust(&mir, true);

    assert_eq!(stats.bounds_checks_total, 1);
    assert_eq!(stats.bounds_checks_eliminated, 0);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert_eq!(report.total_verified_unchecked(), 0);
    assert!(
        !emitted.contains("get_unchecked"),
        "must not emit get_unchecked:\n{emitted}"
    );

    force_all_unchecked(&mut mir.functions[0].body);
    let tampered_report = verify_program(&mir);
    assert!(!tampered_report.is_ok());
    assert!(tampered_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn oob_inside_while_before_mutation_preserves_bounds_check() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn oob_inside_while(a: &[i64], mut idx: usize, n: i64) -> i64 {
            let mut acc: i64 = 0;
            let mut k: i64 = 0;
            while k < n {
                acc = acc + a[idx];
                idx = idx + 1;
                k = k + 1;
            }
            return acc;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);
    let emitted = emit_rust(&mir, true);

    assert_eq!(stats.bounds_checks_total, 1);
    assert_eq!(stats.bounds_checks_eliminated, 0);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert!(!emitted.contains("get_unchecked"));

    force_all_unchecked(&mut mir.functions[0].body);
    let tampered_report = verify_program(&mir);
    assert!(!tampered_report.is_ok());
    assert!(tampered_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn oob_after_for_loop_mutation_preserves_bounds_check_and_rejects_tampered_write() {
    let src = r#"
        #[requires(idx < a.len())]
        pub fn oob_write_after_for(a: &mut [i64], mut idx: usize) {
            for i in 0..a.len() {
                idx = idx + 1;
            }
            a[idx] = 42;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);
    let emitted = emit_rust(&mir, true);

    assert_eq!(stats.bounds_checks_total, 1);
    assert_eq!(stats.bounds_checks_eliminated, 0);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert!(!emitted.contains("get_unchecked"));

    force_all_unchecked(&mut mir.functions[0].body);
    let tampered_report = verify_program(&mir);
    assert!(!tampered_report.is_ok());
    assert!(tampered_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn postcond_ignores_if_branch_is_rejected() {
    let src = r#"
        #[ensures(result >= 0)]
        pub fn postcond_ignores_if_branch(flag: bool) -> i64 {
            let mut res: i64 = 1;
            if flag {
                res = -1;
            }
            return res;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Postcondition));
}

#[test]
fn postcond_ignores_while_mutation_is_rejected() {
    let src = r#"
        #[ensures(result >= 0)]
        pub fn postcond_ignores_while_mutation(n: i64) -> i64 {
            let mut res: i64 = 0;
            let mut k: i64 = 0;
            while k < n {
                res = res - 1;
                k = k + 1;
            }
            return res;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Postcondition));
}

#[test]
fn pub_fn_requires_buf_len_ge_100_emits_entry_assert_and_panics_on_empty_slice() {
    let src = r#"
        #[requires(buf.len() >= 100)]
        #[total]
        pub fn read_99(buf: &[i64]) -> i64 {
            return buf[99];
        }
    "#;
    let artifact = compile_source(src, &CompileOptions::default()).expect("compile should succeed");
    let assert_pos = artifact
        .emitted_rust
        .find("assert!(")
        .expect("pub fn must emit entry assert!");
    let unsafe_pos = artifact
        .emitted_rust
        .find("unsafe")
        .expect("verified access should emit unchecked unsafe read");
    assert!(
        assert_pos < unsafe_pos,
        "entry assert! must run before any unsafe access:\n{}",
        artifact.emitted_rust
    );
    assert!(
        artifact.emitted_rust.contains("(buf.len() >= 100)"),
        "expected buf.len() >= 100 guard:\n{}",
        artifact.emitted_rust
    );

    let tmp_dir = std::env::temp_dir().join("ruttl_soundness_tests");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Valid slice succeeds.
    let ok_bin = tmp_dir.join(format!("pub_buf100_ok_{}", std::process::id()));
    let ok_src = format!(
        "{}\nfn main() {{ let data = [7i64; 100]; println!(\"{{}}\", read_99(&data)); }}\n",
        artifact.emitted_rust
    );
    compile_rust_with_rustc(&ok_src, &ok_bin, CrateType::Bin, 3, None)
        .expect("ok harness should compile");
    let ok_out = Command::new(&ok_bin).output().expect("ok binary runs");
    let _ = std::fs::remove_file(&ok_bin);
    assert!(ok_out.status.success());
    assert_eq!(String::from_utf8_lossy(&ok_out.stdout).trim(), "7");

    // Empty slice panics cleanly at the precondition assertion.
    let panic_bin = tmp_dir.join(format!("pub_buf100_panic_{}", std::process::id()));
    let panic_src = format!(
        "{}\nfn main() {{ let _ = read_99(&[]); }}\n",
        artifact.emitted_rust
    );
    compile_rust_with_rustc(&panic_src, &panic_bin, CrateType::Bin, 3, None)
        .expect("panic harness should compile");
    let panic_out = Command::new(&panic_bin)
        .output()
        .expect("panic binary runs");
    let _ = std::fs::remove_file(&panic_bin);
    assert!(
        !panic_out.status.success(),
        "empty slice call must panic at precondition check"
    );
    let stderr = String::from_utf8_lossy(&panic_out.stderr);
    assert!(
        stderr.contains("contract violation:"),
        "expected contract violation panic, got: {stderr}"
    );
}

#[test]
fn private_helper_omits_redundant_runtime_assert_and_keeps_unchecked() {
    let src = r#"
        #[requires(buf.len() >= 100)]
        #[total]
        fn read_99_inner(buf: &[i64]) -> i64 {
            return buf[99];
        }

        #[requires(data.len() >= 100)]
        #[total]
        pub fn read_99_pub(data: &[i64]) -> i64 {
            return read_99_inner(data);
        }
    "#;
    let artifact = compile_source(src, &CompileOptions::default()).expect("compile should succeed");
    assert!(artifact.verification.is_ok());

    let inner_start = artifact
        .emitted_rust
        .find("fn read_99_inner")
        .expect("private helper should be emitted");
    let pub_start = artifact
        .emitted_rust
        .find("pub fn read_99_pub")
        .expect("pub wrapper should be emitted");
    let inner_code = &artifact.emitted_rust[inner_start..pub_start];
    let pub_code = &artifact.emitted_rust[pub_start..];

    assert!(
        !inner_code.contains("assert!("),
        "private helper should not emit redundant runtime assert!:\n{inner_code}"
    );
    assert!(
        inner_code.contains("get_unchecked"),
        "private helper should retain unchecked indexing:\n{inner_code}"
    );
    assert!(
        pub_code.contains("assert!("),
        "pub entrypoint must emit runtime assert!:\n{pub_code}"
    );
}

#[test]
fn unsupported_requires_expr_fails_compilation() {
    let src_call = r#"
        #[requires(check_ext(buf))]
        pub fn bad_call_req(buf: &[i64]) -> i64 {
            return 0;
        }
    "#;
    let err = compile_source(src_call, &CompileOptions::default())
        .expect_err("function call in pub #[requires] must fail compilation");
    assert!(
        err.contains("cannot lower #[requires] contract"),
        "unexpected error: {err}"
    );

    let src_method = r#"
        #[requires(buf.non_pure_method())]
        pub fn bad_method_req(buf: &[i64]) -> i64 {
            return 0;
        }
    "#;
    let err = compile_source(src_method, &CompileOptions::default())
        .expect_err("unsupported method call in pub #[requires] must fail compilation");
    assert!(
        err.contains("cannot lower #[requires] contract"),
        "unexpected error: {err}"
    );
}

#[test]
fn verify_program_rejects_unproven_internal_call_precondition() {
    let src = r#"
        #[requires(buf.len() >= 100)]
        fn helper(buf: &[i64]) -> i64 {
            return buf[99];
        }

        pub fn bad_caller(data: &[i64]) -> i64 {
            return helper(data);
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert!(!report.is_ok());
    let caller_errors = &report.functions[1].errors;
    assert!(
        caller_errors
            .iter()
            .any(|e| e.kind == VerificationKind::Precondition && e.message.contains("helper")),
        "expected Precondition error naming `helper`, got: {caller_errors:?}"
    );
}

#[test]
fn verify_program_rejects_unproven_internal_call_to_pub_callee_and_arity_mismatch() {
    let src = r#"
        #[requires(buf.len() >= 100)]
        pub fn pub_callee(buf: &[i64]) -> i64 {
            return buf[99];
        }

        pub fn bad_pub_caller(data: &[i64]) -> i64 {
            return pub_callee(data);
        }

        pub fn bad_arity_caller(data: &[i64]) -> i64 {
            return pub_callee(data, data);
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert!(!report.is_ok());
    assert!(report.functions[1]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Precondition && e.message.contains("pub_callee")));
    assert!(report.functions[2]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Precondition && e.message.contains("expected 1")));
}

#[test]
fn verify_program_accepts_proven_internal_calls_via_contract_and_control_flow() {
    let src = r#"
        #[requires(buf.len() >= 100)]
        fn read_99(buf: &[i64]) -> i64 {
            return buf[99];
        }

        #[requires(idx < buf.len())]
        fn read_at(buf: &[i64], idx: usize) -> i64 {
            return buf[idx];
        }

        #[requires(data.len() >= 100)]
        pub fn via_contract(data: &[i64]) -> i64 {
            return read_99(data);
        }

        pub fn via_if_branch(data: &[i64]) -> i64 {
            if data.len() >= 100 {
                return read_99(data);
            }
            return 0;
        }

        pub fn via_early_return(data: &[i64]) -> i64 {
            if data.len() < 100 {
                return 0;
            }
            return read_99(data);
        }

        pub fn via_for_loop(data: &[i64]) -> i64 {
            let mut acc: i64 = 0;
            for i in 0..data.len() {
                acc += read_at(data, i);
            }
            return acc;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mut mir = Lowerer::lower_program(&ast);
    optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);

    assert!(
        report.is_ok(),
        "all proven internal calls should verify cleanly, got: {:?}",
        report.functions
    );
}

#[test]
fn compile_source_with_verify_false_never_emits_unchecked_or_unsafe() {
    let src = r#"
        #[requires(buf.len() >= 100)]
        pub fn read_99(buf: &[i64]) -> i64 {
            return buf[99];
        }

        #[requires(a.len() == b.len())]
        pub fn dot(a: &[i64], b: &[i64]) -> i64 {
            let mut acc: i64 = 0;
            for i in 0..a.len() {
                acc += a[i] * b[i];
            }
            return acc;
        }
    "#;
    let opts = CompileOptions {
        verify: false,
        use_unchecked: true,
        ..CompileOptions::default()
    };
    let artifact = compile_source(src, &opts).expect("unverified compile should succeed");
    assert!(
        !artifact.emitted_rust.contains("unsafe"),
        "verify=false must emit zero unsafe blocks:\n{}",
        artifact.emitted_rust
    );
    assert!(
        !artifact.emitted_rust.contains("get_unchecked"),
        "verify=false must not emit get_unchecked:\n{}",
        artifact.emitted_rust
    );
    assert!(
        artifact.emitted_rust.contains("buf[99]"),
        "verify=false must emit checked indexing:\n{}",
        artifact.emitted_rust
    );
    assert!(
        artifact.emitted_rust.contains("a[i]") && artifact.emitted_rust.contains("b[i]"),
        "verify=false must emit checked loop indexing:\n{}",
        artifact.emitted_rust
    );
}

#[test]
fn postcondition_fails_closed_on_unsupported_shapes_and_operators() {
    let unsupported_cases = [
        r#"
            #[ensures(result >= x)]
            pub fn rel_post(x: i64) -> i64 {
                return x;
            }
        "#,
        r#"
            #[ensures(result + 1)]
            pub fn non_cmp_op(x: i64) -> i64 {
                return x;
            }
        "#,
        r#"
            #[ensures(true)]
            pub fn literal_post(x: i64) -> i64 {
                return x;
            }
        "#,
    ];

    for src in unsupported_cases {
        let ast = parse_source(src).unwrap();
        let mir = Lowerer::lower_program(&ast);
        let report = verify_program(&mir);
        assert!(
            !report.is_ok(),
            "unsupported postcondition must fail closed:\n{src}"
        );
        assert!(
            report.functions[0]
                .errors
                .iter()
                .any(|e| e.kind == VerificationKind::Postcondition),
            "expected Postcondition error for:\n{src}\ngot: {:?}",
            report.functions[0].errors
        );
    }
}

#[test]
fn postcondition_supports_ne_only_when_interval_excludes_constant() {
    let proven_src = r#"
        #[requires(x >= 1 && x <= 100)]
        #[ensures(result != 0)]
        #[total]
        pub fn nonzero(x: i64) -> i64 {
            return x;
        }
    "#;
    let ast = parse_source(proven_src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(report.is_ok(), "errors: {:?}", report.functions);

    let unproven_src = r#"
        #[requires(x >= -1 && x <= 1)]
        #[ensures(result != 0)]
        pub fn maybe_zero(x: i64) -> i64 {
            return x;
        }
    "#;
    let ast = parse_source(unproven_src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Postcondition));
}

#[test]
fn unchecked_index_read_in_if_and_while_conditions_is_rejected() {
    use ruttl_frontend::ast::{TypeRef, Visibility};
    use ruttl_mir::{MirFunction, MirParam, MirProgram, Operand};

    let make_prog = |stmt: MirStmt| MirProgram {
        functions: vec![MirFunction {
            is_pub: true,
            visibility: Visibility::Public,
            is_const: false,
            is_async: false,
            is_unsafe: false,
            abi: None,
            name: "cond_oob".to_string(),
            generics: Vec::new(),
            where_clause: Vec::new(),
            params: vec![
                MirParam {
                    name: "a".to_string(),
                    mutable: false,
                    ty: TypeRef::Slice {
                        mutable: false,
                        elem: Box::new(TypeRef::Named("bool".to_string())),
                    },
                },
                MirParam {
                    name: "idx".to_string(),
                    mutable: false,
                    ty: TypeRef::Named("usize".to_string()),
                },
            ],
            ret_ty: TypeRef::Named("i64".to_string()),
            contracts: Vec::new(),
            locals: Vec::new(),
            body: vec![stmt, MirStmt::Return(Some(Operand::ConstInt(0, None)))],
        }],
        passthrough_items: Vec::new(),
        item_order: Vec::new(),
    };

    let if_prog = make_prog(MirStmt::If {
        cond: Rvalue::IndexRead {
            slice: "a".to_string(),
            index: Operand::Var("idx".to_string()),
            checked: false,
        },
        then_body: Vec::new(),
        else_body: Vec::new(),
    });
    let if_report = verify_program(&if_prog);
    assert!(!if_report.is_ok());
    assert!(if_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));

    let while_prog = make_prog(MirStmt::WhileLoop {
        cond: Rvalue::IndexRead {
            slice: "a".to_string(),
            index: Operand::Var("idx".to_string()),
            checked: false,
        },
        body: Vec::new(),
    });
    let while_report = verify_program(&while_prog);
    assert!(!while_report.is_ok());
    assert!(while_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn signed_var_lt_len_does_not_imply_non_negative_postcondition() {
    let bad_src = r#"
        #[requires(x < a.len())]
        #[ensures(result >= 0)]
        pub fn signed_lt_len(a: &[i64], x: i64) -> i64 {
            return x;
        }
    "#;
    let ast = parse_source(bad_src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(!report.is_ok());
    assert!(report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Postcondition));

    let good_src = r#"
        #[requires(x >= 0 && x < a.len())]
        #[ensures(result >= 0)]
        pub fn signed_nonneg_lt_len(a: &[i64], x: i64) -> i64 {
            return x;
        }
    "#;
    let ast = parse_source(good_src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
}

#[test]
fn add_five_without_upper_bound_fails_postcondition_and_totality() {
    let src = r#"
        #[requires(x >= 10)]
        #[ensures(result >= 15)]
        #[total]
        pub fn add_five_unbounded(x: i64) -> i64 {
            let y: i64 = x + 5;
            return y;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(!report.is_ok());
    let kinds: Vec<_> = report.functions[0].errors.iter().map(|e| e.kind).collect();
    assert!(
        kinds.contains(&VerificationKind::Postcondition),
        "expected Postcondition error, got: {:?}",
        report.functions[0].errors
    );
    assert!(
        kinds.contains(&VerificationKind::Totality),
        "expected Totality error, got: {:?}",
        report.functions[0].errors
    );
}

#[test]
fn narrow_u8_overflow_widens_interval_and_fails_totality() {
    let src = r#"
        #[requires(x >= 10)]
        #[ensures(result >= 11)]
        #[total]
        pub fn inc_u8(x: u8) -> u8 {
            let y: u8 = x + 1;
            return y;
        }
    "#;
    let ast = parse_source(src).unwrap();
    let mir = Lowerer::lower_program(&ast);
    let report = verify_program(&mir);
    assert!(!report.is_ok());
    let kinds: Vec<_> = report.functions[0].errors.iter().map(|e| e.kind).collect();
    assert!(kinds.contains(&VerificationKind::Postcondition));
    assert!(kinds.contains(&VerificationKind::Totality));
}

#[test]
fn total_rejects_direct_and_mutual_recursion_and_non_total_calls() {
    let direct_src = r#"
        #[total]
        pub fn spin(x: i64) -> i64 {
            return spin(x);
        }
    "#;
    let direct_report = verify_program(&Lowerer::lower_program(&parse_source(direct_src).unwrap()));
    assert!(!direct_report.is_ok());
    assert!(direct_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));

    let mutual_src = r#"
        #[total]
        pub fn ping(x: i64) -> i64 {
            return pong(x);
        }

        #[total]
        pub fn pong(x: i64) -> i64 {
            return ping(x);
        }
    "#;
    let mutual_report = verify_program(&Lowerer::lower_program(&parse_source(mutual_src).unwrap()));
    assert!(!mutual_report.is_ok());
    assert!(mutual_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));
    assert!(mutual_report.functions[1]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));

    let non_total_callee_src = r#"
        fn may_diverge(x: i64) -> i64 {
            while x > 0 {
                return x;
            }
            return 0;
        }

        #[total]
        pub fn caller(x: i64) -> i64 {
            return may_diverge(x);
        }
    "#;
    let non_total_report = verify_program(&Lowerer::lower_program(
        &parse_source(non_total_callee_src).unwrap(),
    ));
    assert!(!non_total_report.is_ok());
    assert!(non_total_report.functions[1]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));
}

#[test]
fn total_rejects_division_by_zero_min_div_neg_one_and_checked_indexing() {
    let div_zero_src = r#"
        #[total]
        pub fn bad_div(x: i64, d: i64) -> i64 {
            return x / d;
        }
    "#;
    let div_report = verify_program(&Lowerer::lower_program(
        &parse_source(div_zero_src).unwrap(),
    ));
    assert!(!div_report.is_ok());
    assert!(div_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));

    let safe_div_src = r#"
        #[requires(d >= 1)]
        #[total]
        pub fn safe_div(x: i64, d: i64) -> i64 {
            return x / d;
        }
    "#;
    let safe_div_report = verify_program(&Lowerer::lower_program(
        &parse_source(safe_div_src).unwrap(),
    ));
    assert!(
        safe_div_report.is_ok(),
        "errors: {:?}",
        safe_div_report.functions
    );

    let min_div_src = r#"
        #[requires(d != 0)]
        #[total]
        pub fn min_div_neg_one(x: i64, d: i64) -> i64 {
            return x / d;
        }
    "#;
    let min_div_report =
        verify_program(&Lowerer::lower_program(&parse_source(min_div_src).unwrap()));
    assert!(!min_div_report.is_ok());
    assert!(min_div_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));

    let checked_idx_src = r#"
        #[total]
        pub fn unchecked_total(a: &[i64], idx: usize) -> i64 {
            return a[idx];
        }
    "#;
    let mut mir = Lowerer::lower_program(&parse_source(checked_idx_src).unwrap());
    optimize_program(&mut mir, OptConfig::for_level(3));
    let idx_report = verify_program(&mir);
    assert!(!idx_report.is_ok());
    assert!(idx_report.functions[0]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::Totality));
}

#[test]
fn verifier_and_bce_work_alongside_passthrough_items_in_source_order() {
    let src = r#"
        use std::cmp::max;

        #[derive(Debug, Clone, Copy)]
        pub struct Config {
            pub bias: i64,
        }

        impl Config {
            pub fn effective_bias(&self) -> i64 {
                max(self.bias, 0)
            }
        }

        #[requires(a.len() == b.len())]
        pub fn verified_dot(a: &[i64], b: &[i64]) -> i64 {
            let mut acc: i64 = 0;
            for i in 0..a.len() {
                acc += a[i] * b[i];
            }
            return acc;
        }

        pub fn unverified_read(a: &[i64], idx: usize) -> i64 {
            return a[idx];
        }
    "#;

    let ast = parse_source(src).expect("mixed module should parse");
    let mut mir = Lowerer::lower_program(&ast);
    assert_eq!(mir.passthrough_items.len(), 3);
    assert_eq!(mir.functions.len(), 2);

    let stats = optimize_program(&mut mir, OptConfig::for_level(3));
    let report = verify_program(&mir);
    assert!(report.is_ok(), "errors: {:?}", report.functions);
    assert_eq!(stats.bounds_checks_total, 3);
    assert_eq!(stats.bounds_checks_eliminated, 2);
    assert_eq!(report.total_verified_unchecked(), 2);

    let emitted = emit_rust(&mir, true);
    let use_pos = emitted.find("use std::cmp::max;").unwrap();
    let struct_pos = emitted.find("pub struct Config").unwrap();
    let impl_pos = emitted.find("impl Config").unwrap();
    let fn_pos = emitted.find("pub fn verified_dot").unwrap();
    assert!(use_pos < struct_pos && struct_pos < impl_pos && impl_pos < fn_pos);

    // Tampering with the unverified function must still be caught by the verifier.
    force_all_unchecked(&mut mir.functions[1].body);
    let tampered = verify_program(&mir);
    assert!(!tampered.is_ok());
    assert!(tampered.functions[1]
        .errors
        .iter()
        .any(|e| e.kind == VerificationKind::BoundsSoundness));
}

#[test]
fn stencil_3pt_eliminates_all_bounds_checks_verifies_and_runs_unchecked() {
    let src = r#"
        #[requires(input.len() == output.len())]
        pub fn stencil_3pt(input: &[f64], output: &mut [f64]) {
            let n = input.len();
            for i in 1..n - 1 {
                output[i] = 0.25 * input[i - 1] + 0.5 * input[i] + 0.25 * input[i + 1];
            }
        }
    "#;
    let art = compile_source(
        src,
        &CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: None,
            use_unchecked: true,
            target_cpu: None,
            ..CompileOptions::default()
        },
    )
    .expect("stencil_3pt should compile and verify cleanly");

    assert!(art.verification.is_ok(), "errors: {:?}", art.verification);
    assert_eq!(art.opt_stats.bounds_checks_total, 4);
    assert_eq!(art.opt_stats.bounds_checks_eliminated, 4);
    assert_eq!(art.verification.total_verified_unchecked(), 4);
    assert!(
        art.timings.verify_us < 1_000,
        "verify_us={} exceeded 1ms",
        art.timings.verify_us
    );
    assert_eq!(
        art.emitted_rust.matches("input.get_unchecked(").count(),
        3,
        "expected 3 unchecked reads on input:\n{}",
        art.emitted_rust
    );
    assert_eq!(
        art.emitted_rust
            .matches("output.get_unchecked_mut(")
            .count(),
        1,
        "expected 1 unchecked write on output:\n{}",
        art.emitted_rust
    );
    assert!(
        !art.emitted_rust.contains("input["),
        "no checked input reads should remain:\n{}",
        art.emitted_rust
    );
    assert!(
        !art.emitted_rust.contains("output["),
        "no checked output writes should remain:\n{}",
        art.emitted_rust
    );

    let tmp_dir = std::env::temp_dir().join("ruttl_soundness_tests");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let bin_path = tmp_dir.join(format!("stencil_3pt_ok_{}", std::process::id()));
    let harness = format!(
        "{}\nfn main() {{\n    let input = [0.0f64, 4.0, 8.0, 12.0, 16.0];\n    let mut output = [0.0f64; 5];\n    stencil_3pt(&input, &mut output);\n    println!(\"{{:?}}\", output);\n}}\n",
        art.emitted_rust
    );
    compile_rust_with_rustc(&harness, &bin_path, CrateType::Bin, 3, None)
        .expect("emitted stencil_3pt should compile with rustc");
    let out = Command::new(&bin_path)
        .output()
        .expect("stencil_3pt binary should run");
    let _ = std::fs::remove_file(&bin_path);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "[0.0, 4.0, 8.0, 12.0, 0.0]"
    );
}

#[test]
fn negative_stencil_loops_keep_bounds_checks_and_reject_tampered_mir() {
    let cases = [
        (
            "start_0_read_i_minus_1",
            r#"
                #[requires(input.len() == output.len())]
                pub fn bad_stencil_lo(input: &[f64], output: &mut [f64]) {
                    let n = input.len();
                    for i in 0..n - 1 {
                        output[i] = input[i - 1];
                    }
                }
            "#,
            2usize,
            1usize,
        ),
        (
            "end_n_read_i_plus_1",
            r#"
                #[requires(input.len() == output.len())]
                pub fn bad_stencil_hi(input: &[f64], output: &mut [f64]) {
                    let n = input.len();
                    for i in 1..n {
                        output[i] = input[i + 1];
                    }
                }
            "#,
            2usize,
            1usize,
        ),
    ];

    for (label, src, expected_total, expected_eliminated) in cases {
        let ast = parse_source(src).unwrap();
        let mut mir = Lowerer::lower_program(&ast);
        let stats = optimize_program(&mut mir, OptConfig::for_level(3));
        assert_eq!(stats.bounds_checks_total, expected_total, "{label}");
        assert_eq!(
            stats.bounds_checks_eliminated, expected_eliminated,
            "{label}"
        );

        let clean_report = verify_program(&mir);
        assert!(
            clean_report.is_ok(),
            "{label}: expected clean MIR to verify, got {:?}",
            clean_report.functions
        );
        assert_eq!(
            clean_report.total_verified_unchecked(),
            expected_eliminated,
            "{label}"
        );

        force_all_unchecked(&mut mir.functions[0].body);
        let tampered_report = verify_program(&mir);
        assert!(
            !tampered_report.is_ok(),
            "{label}: expected tampered MIR to fail verification"
        );
        assert!(
            tampered_report.functions[0]
                .errors
                .iter()
                .any(|e| e.kind == VerificationKind::BoundsSoundness),
            "{label}: expected BoundsSoundness, got {:?}",
            tampered_report.functions[0].errors
        );
    }
}
