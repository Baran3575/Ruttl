use ruttl_codegen::{
    run_differential_case, run_differential_corpus, shared_compat_corpus, CaseStatus,
    DifferentialCase, FailureStage,
};

fn find_corpus_case(name: &str) -> &'static DifferentialCase {
    shared_compat_corpus()
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("expected shared corpus case '{name}' to exist"))
}

#[test]
fn shared_compat_corpus_passes_all_non_xfail_cases_against_raw_rustc() {
    let report = run_differential_corpus(shared_compat_corpus());

    assert!(
        report.total_count() > 3,
        "shared corpus must expand beyond the original 3 i64 kernels"
    );

    for res in &report.cases {
        if !res.xfail {
            assert_eq!(
                res.status,
                CaseStatus::Pass,
                "non-xfail case '{}' diverged from raw rustc at stage {:?}: {}",
                res.name,
                res.failure_stage,
                res.diagnostic.as_deref().unwrap_or("<no diagnostic>")
            );
        }
    }

    assert!(
        report.all_non_xfail_passed(),
        "expected all non-xfail cases to pass:\n{}",
        report.to_text()
    );
}

#[test]
fn existing_i64_cases_pass_three_way_equivalence() {
    for name in [
        "dot_product_i64",
        "scale_copy_i64",
        "three_slice_linear_combination_i64",
        "branching_and_algebraic_simplification_i64",
        "algebraic_identities_i64",
    ] {
        let res = run_differential_case(find_corpus_case(name));
        assert_eq!(
            res.status,
            CaseStatus::Pass,
            "case '{name}' failed at {:?}: {}",
            res.failure_stage,
            res.diagnostic.as_deref().unwrap_or("<no diagnostic>")
        );
    }
}

#[test]
fn radix_integer_literals_pass_three_way_equivalence() {
    let case = find_corpus_case("radix_integer_literals");
    let res = run_differential_case(case);

    assert_eq!(
        res.status,
        CaseStatus::Pass,
        "expected radix_integer_literals to pass three-way equivalence, got: {:?}",
        res
    );
}

#[test]
fn rust_numeric_literals_match_raw_rustc_three_way() {
    let cases = [
        DifferentialCase {
            name: "hex_bin_octal_and_0x1f64",
            ruttl_kernel: r#"
                #[total]
                pub fn numeric_radices() -> i64 {
                    let a: i64 = 0xFF;
                    let b: i64 = 0b1010_0101;
                    let c: i64 = 0o755;
                    let d: i64 = 0x1f64;
                    return a + b + c + d;
                }
            "#,
            harness_main: r#"
                fn main() {
                    println!("{}", numeric_radices());
                }
            "#,
            expected_failure: None,
        },
        DifferentialCase {
            name: "scientific_and_suffixed_floats",
            ruttl_kernel: r#"
                pub fn float_literals() -> f64 {
                    let a: f64 = 1e6;
                    let b: f64 = 1.5e-3;
                    let c = 1f64;
                    let d = 2.5f32 as f64;
                    return a + b + c + d;
                }
            "#,
            harness_main: r#"
                fn main() {
                    println!("{:.6}", float_literals());
                }
            "#,
            expected_failure: None,
        },
        DifferentialCase {
            name: "suffixed_wide_and_negative_bound_integers",
            ruttl_kernel: r#"
                #[total]
                pub fn wide_ints() -> u64 {
                    let max_u64 = 18446744073709551615u64;
                    let small = 42u8 as u64;
                    return max_u64 - small;
                }

                #[total]
                pub fn min_i64() -> i64 {
                    let lo: i64 = -9223372036854775808;
                    return lo;
                }
            "#,
            harness_main: r#"
                fn main() {
                    println!("{} {}", wide_ints(), min_i64());
                }
            "#,
            expected_failure: None,
        },
    ];

    for case in &cases {
        let res = run_differential_case(case);
        assert_eq!(
            res.status,
            CaseStatus::Pass,
            "numeric literal differential case '{}' failed at {:?}: {}",
            case.name,
            res.failure_stage,
            res.diagnostic.as_deref().unwrap_or("<no diagnostic>")
        );
    }
}

#[test]
fn known_frontend_bugs_fail_differential_oracle_instead_of_passing_silently() {
    for name in [
        "immutable_ref_param",
        "mutable_ref_param",
        "no_mangle_attribute",
    ] {
        let case = find_corpus_case(name);
        let res = run_differential_case(case);
        assert_eq!(
            res.status,
            CaseStatus::XFail,
            "expected known frontend bug '{name}' to be detected as XFail, got: {res:?}"
        );
        assert!(
            res.failure_stage.is_some(),
            "expected '{name}' to record the failing stage"
        );
        // Raw rustc baseline must succeed so we are truly testing a Ruttl divergence
        assert_ne!(
            res.failure_stage,
            Some(FailureStage::RustcBaselineCompile),
            "raw rustc baseline should compile '{name}': {:?}",
            res.diagnostic
        );
        assert_ne!(
            res.failure_stage,
            Some(FailureStage::RustcBaselineRun),
            "raw rustc baseline should run '{name}': {:?}",
            res.diagnostic
        );
    }
}

#[test]
fn report_marks_non_xfail_divergence_as_failed_and_emits_valid_json() {
    let mut strict_ref = *find_corpus_case("immutable_ref_param");
    strict_ref.expected_failure = None;

    let report = run_differential_corpus(&[*find_corpus_case("dot_product_i64"), strict_ref]);
    assert_eq!(report.total_count(), 2);
    assert_eq!(report.passed_count(), 1);
    assert_eq!(report.xfail_count(), 0);
    assert_eq!(report.unexpected_failure_count(), 1);
    assert!(!report.all_non_xfail_passed());

    let json = report.to_json();
    assert!(json.contains("\"passed\": 1"));
    assert!(json.contains("\"total\": 2"));
    assert!(json.contains("\"failure_stage\":"));
    assert!(json.contains("\"diagnostic\":"));
}

#[test]
fn hybrid_passthrough_generics_and_extern_c_cases_match_raw_rustc() {
    for name in [
        "struct_and_use_with_contract_kernel",
        "trait_and_impl_passthrough",
        "generic_fn_and_where_clause",
        "extern_c_fn_abi",
    ] {
        let res = run_differential_case(find_corpus_case(name));
        assert_eq!(
            res.status,
            CaseStatus::Pass,
            "hybrid compat case '{name}' failed at {:?}: {}",
            res.failure_stage,
            res.diagnostic.as_deref().unwrap_or("<no diagnostic>")
        );
    }
}
