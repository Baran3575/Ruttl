pub mod checker;
pub mod domain;

pub use checker::{
    verify_program, FunctionVerification, VerificationError, VerificationKind, VerificationReport,
};
pub use domain::{ConstraintEnv, Interval};

#[cfg(test)]
mod tests {
    use super::*;
    use ruttl_frontend::parse_source;
    use ruttl_mir::{optimize_program, Lowerer, MirStmt, OptConfig};

    #[test]
    fn verifies_valid_contract_and_bce() {
        let src = r#"
            #[requires(a.len() == b.len())]
            #[total]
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
}
