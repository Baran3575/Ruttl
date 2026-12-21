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
