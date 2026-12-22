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
fn radix_integer_literals_expose_mismatch_against_raw_rustc() {
    let case = find_corpus_case("radix_integer_literals");
    let res = run_differential_case(case);

    // Without xfail, a radix literal kernel must report a concrete mismatch rather than passing silently
    let strict_case = DifferentialCase {
        expected_failure: None,
        ..*case
    };
    let strict_res = run_differential_case(&strict_case);

    assert_eq!(res.status, CaseStatus::XFail);
    assert_eq!(strict_res.status, CaseStatus::Fail);
    assert_eq!(
        strict_res.failure_stage,
        Some(FailureStage::RuttlOpt0Mismatch),
        "expected radix literals (0xFF, 0b1010, 0o77) to diverge at ruttl_opt0_mismatch, got: {:?}",
        strict_res
    );
    let diag = strict_res
        .diagnostic
        .as_deref()
        .expect("mismatch must include diagnostic");
    assert!(
        diag.contains("328") && diag.contains("0"),
        "expected diagnostic to show raw rustc output (328) vs Ruttl output (0), got: {diag}"
    );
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
    let mut strict_radix = *find_corpus_case("radix_integer_literals");
    strict_radix.expected_failure = None;

    let report = run_differential_corpus(&[*find_corpus_case("dot_product_i64"), strict_radix]);
    assert_eq!(report.total_count(), 2);
    assert_eq!(report.passed_count(), 1);
    assert_eq!(report.xfail_count(), 0);
    assert_eq!(report.unexpected_failure_count(), 1);
    assert!(!report.all_non_xfail_passed());

    let json = report.to_json();
    assert!(json.contains("\"passed\": 1"));
    assert!(json.contains("\"total\": 2"));
    assert!(json.contains("\"failure_stage\": \"ruttl_opt0_mismatch\""));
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
