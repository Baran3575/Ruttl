pub mod checker;
pub mod domain;

pub use checker::{
    verify_program, FunctionVerification, VerificationError, VerificationKind, VerificationReport,
};
pub use domain::{ConstraintEnv, IntType, Interval};

#[cfg(test)]
mod tests {
    use super::*;
    use ruttl_frontend::parse_source;
    use ruttl_mir::{optimize_program, Lowerer, MirStmt, OptConfig};

    #[test]
    fn verifies_valid_contract_and_bce() {
        let src = r#"
            #[requires(a.len() == b.len())]
            pub fn dot(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let ast = parse_source(src).unwrap();
        let mut mir = Lowerer::lower_program(&ast);
        optimize_program(&mut mir, OptConfig::for_level(3));
        let report = verify_program(&mir);

        assert!(report.is_ok(), "unexpected errors: {:?}", report.functions);
        assert_eq!(report.total_verified_unchecked(), 2);
    }

    #[test]
    fn rejects_unsound_manual_bounds_check_elimination() {
        let src = r#"
            pub fn bad_read(a: &[i64], idx: usize) -> i64 {
                return a[idx];
            }
        "#;
        let ast = parse_source(src).unwrap();
        let mut mir = Lowerer::lower_program(&ast);
        // Simulate an unsound optimizer forcibly marking the bounds check eliminated.
        for stmt in &mut mir.functions[0].body {
            if let MirStmt::BoundsCheck { eliminated, .. } = stmt {
                *eliminated = true;
            }
        }
        let report = verify_program(&mir);
        assert!(!report.is_ok());
        assert_eq!(
            report.functions[0].errors[0].kind,
            VerificationKind::BoundsSoundness
        );
    }

    #[test]
    fn rejects_violated_postcondition_and_non_total_while() {
        let src = r#"
            #[ensures(result > 0)]
            #[total]
            fn broken(x: i64) -> i64 {
                while x > 0 {
                    return -1;
                }
                return -1;
            }
        "#;
        let ast = parse_source(src).unwrap();
        let mir = Lowerer::lower_program(&ast);
        let report = verify_program(&mir);
        assert!(!report.is_ok());
        let kinds: Vec<_> = report.functions[0].errors.iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&VerificationKind::Totality));
        assert!(kinds.contains(&VerificationKind::Postcondition));
    }

    #[test]
    fn constraint_env_invalidate_and_join_are_sound() {
        let mut left = ConstraintEnv::default();
        left.add_equal_len("a", "b");
        left.add_equal_len("b", "c");
        left.set_interval("i", Interval::at_least(0));
        left.assert_var_lt_slice_len("i", "a");
        left.set_interval("res", Interval::exact(1));
        left.min_slice_len.insert("a".to_string(), 8);
        left.min_slice_len.insert("d".to_string(), 4);

        let mut right = left.clone();
        right.invalidate_var("i");
        assert!(!right.is_var_in_bounds("i", "a"));
        assert_eq!(right.get_interval("i"), Interval::TOP);
        right.set_interval("res", Interval::exact(-1));
        right.min_slice_len.insert("a".to_string(), 2);
        right.min_slice_len.remove("d");

        let joined = left.join(&right);
        assert!(!joined.is_var_in_bounds("i", "a"));
        assert_eq!(joined.get_interval("i"), Interval::TOP);
        assert_eq!(
            joined.get_interval("res"),
            Interval {
                lo: Some(-1),
                hi: Some(1)
            }
        );
        assert_eq!(joined.min_slice_len.get("a"), Some(&2));
        assert_eq!(joined.min_slice_len.get("d"), None);
        assert!(joined.equal_lens.get("a").is_some_and(|s| s.contains("c")));
    }

    fn force_all_unchecked(stmts: &mut [MirStmt]) {
        use ruttl_mir::Rvalue;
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
    fn verifies_3pt_and_5pt_stencils_direct_aliased_and_inclusive() {
        let cases = [
            (
                "stencil_3pt_aliased",
                r#"
                    #[requires(input.len() == output.len())]
                    pub fn stencil_3pt(input: &[f64], output: &mut [f64]) {
                        let n = input.len();
                        for i in 1..n - 1 {
                            output[i] = 0.25 * input[i - 1] + 0.5 * input[i] + 0.25 * input[i + 1];
                        }
                    }
                "#,
                4usize,
            ),
            (
                "stencil_5pt",
                r#"
                    #[requires(input.len() == output.len())]
                    pub fn stencil_5pt(input: &[i64], output: &mut [i64]) {
                        let n = input.len();
                        for i in 2..n - 2 {
                            output[i] = input[i - 2] + input[i - 1] + input[i] + input[i + 1] + input[i + 2];
                        }
                    }
                "#,
                6usize,
            ),
            (
                "direct_len_sub_k",
                r#"
                    #[requires(input.len() == output.len())]
                    pub fn direct(input: &[i64], output: &mut [i64]) {
                        for i in 1..input.len() - 1 {
                            output[i] = input[i - 1] + input[i] + input[i + 1];
                        }
                    }
                "#,
                4usize,
            ),
            (
                "inclusive_stencil",
                r#"
                    #[requires(input.len() == output.len())]
                    pub fn inclusive(input: &[i64], output: &mut [i64]) {
                        let n = input.len();
                        let bound = n - 2;
                        for i in 1..=bound {
                            output[i] = input[i - 1] + input[i] + input[i + 1];
                        }
                    }
                "#,
                4usize,
            ),
        ];

        for (label, src, expected_unchecked) in cases {
            let ast = parse_source(src).unwrap();
            let mut mir = Lowerer::lower_program(&ast);
            let stats = optimize_program(&mut mir, OptConfig::for_level(3));
            let report = verify_program(&mir);

            assert_eq!(stats.bounds_checks_total, expected_unchecked, "{label}");
            assert_eq!(
                stats.bounds_checks_eliminated, expected_unchecked,
                "{label}"
            );
            assert!(
                report.is_ok(),
                "{label}: unexpected errors: {:?}",
                report.functions
            );
            assert_eq!(
                report.total_verified_unchecked(),
                expected_unchecked,
                "{label}"
            );
            assert!(
                report.duration_us < 1_000,
                "{label}: verify_us={} exceeded 1ms",
                report.duration_us
            );
        }
    }

    #[test]
    fn rejects_tampered_negative_stencil_offsets_and_mutated_vars() {
        let negative_cases = [
            (
                "underflow_i_minus_1",
                r#"
                    pub fn bad_lo(input: &[i64]) -> i64 {
                        let n = input.len();
                        let mut acc: i64 = 0;
                        for i in 0..n - 1 {
                            acc += input[i - 1];
                        }
                        return acc;
                    }
                "#,
            ),
            (
                "overflow_i_plus_1",
                r#"
                    pub fn bad_hi(input: &[i64]) -> i64 {
                        let n = input.len();
                        let mut acc: i64 = 0;
                        for i in 1..n {
                            acc += input[i + 1];
                        }
                        return acc;
                    }
                "#,
            ),
            (
                "inclusive_exact_len",
                r#"
                    pub fn bad_inc(input: &[i64]) -> i64 {
                        let mut acc: i64 = 0;
                        for i in 0..=input.len() {
                            acc += input[i];
                        }
                        return acc;
                    }
                "#,
            ),
            (
                "mutated_len_alias",
                r#"
                    pub fn bad_alias(input: &[i64], k: usize) -> i64 {
                        let mut n = input.len();
                        n = k;
                        let mut acc: i64 = 0;
                        for i in 1..n - 1 {
                            acc += input[i];
                        }
                        return acc;
                    }
                "#,
            ),
            (
                "mutated_loop_body_var",
                r#"
                    pub fn bad_mutated(input: &[i64]) -> i64 {
                        let n = input.len();
                        let mut acc: i64 = 0;
                        for i in 1..n - 1 {
                            let mut idx = i + 1;
                            idx = idx + 1;
                            acc += input[idx];
                        }
                        return acc;
                    }
                "#,
            ),
        ];

        for (label, src) in negative_cases {
            let ast = parse_source(src).unwrap();
            let mut mir = Lowerer::lower_program(&ast);
            let stats = optimize_program(&mut mir, OptConfig::for_level(3));
            assert_eq!(stats.bounds_checks_eliminated, 0, "{label}");

            let clean_report = verify_program(&mir);
            assert!(
                clean_report.is_ok(),
                "{label}: clean MIR should verify: {:?}",
                clean_report.functions
            );

            force_all_unchecked(&mut mir.functions[0].body);
            let tampered = verify_program(&mir);
            assert!(!tampered.is_ok(), "{label}: tampered MIR must be rejected");
            assert!(
                tampered.functions[0]
                    .errors
                    .iter()
                    .any(|e| e.kind == VerificationKind::BoundsSoundness),
                "{label}: expected BoundsSoundness, got {:?}",
                tampered.functions[0].errors
            );
        }
    }

    #[test]
    fn constraint_env_affine_offsets_join_and_invalidate_soundly() {
        let mut left = ConstraintEnv::default();
        left.add_equal_len("input", "output");
        left.set_slice_len_offset("bound", "input", -1);
        left.set_interval("i", Interval::at_least(1));
        left.assert_var_lt_slice_len_offset("i", "input", 2);

        let mut right = left.clone();
        right.assert_var_lt_slice_len_offset("i", "input", 1);
        // Tighter offset in left (2), weaker in right (1) -> join must take min (1).
        let mut right_only = ConstraintEnv::default();
        right_only.add_equal_len("input", "output");
        right_only.set_slice_len_offset("bound", "input", -1);
        right_only.set_interval("i", Interval::at_least(1));
        right_only.assert_var_lt_slice_len_offset("i", "input", 1);

        let joined = left.join(&right_only);
        assert_eq!(joined.var_lt_slice_len_offset("i", "input"), Some(1));
        assert_eq!(joined.var_lt_slice_len_offset("i", "output"), Some(1));
        assert_eq!(joined.get_slice_len_offset("bound"), Some(("input", -1)));

        right.invalidate_var("i");
        right.invalidate_var("bound");
        assert_eq!(right.var_lt_slice_len_offset("i", "input"), None);
        assert_eq!(right.get_slice_len_offset("bound"), None);
    }
}
