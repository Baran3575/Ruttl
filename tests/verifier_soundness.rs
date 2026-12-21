use ruttl_codegen::emit_rust;
use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, MirStmt, OptConfig, Rvalue};
use ruttl_verifier::{verify_program, VerificationKind};

#[test]
fn transitive_equal_lengths_prove_all_bounds_checks() {
    let src = r#"
        #[requires(a.len() == b.len() && b.len() == c.len())]
        #[total]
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
        #[total]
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
        #[requires(x >= 10)]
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
