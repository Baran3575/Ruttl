pub mod ir;
pub mod lower;
pub mod optimize;

pub use ir::{
    LoopBound, MirFunction, MirItemOrder, MirLocal, MirParam, MirPassthroughItem, MirProgram,
    MirStmt, Operand, Rvalue, SimdKind, SimdPlan,
};
pub use lower::Lowerer;
pub use optimize::{optimize_program, OptConfig, OptStats};

#[cfg(test)]
mod tests {
    use super::*;
    use ruttl_frontend::parse_source;

    #[test]
    fn eliminates_bounds_checks_and_plans_simd_dot_product() {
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
        let ast = parse_source(src).expect("parse should succeed");
        let mut mir = Lowerer::lower_program(&ast);
        let stats = optimize_program(&mut mir, OptConfig::for_level(3));

        assert_eq!(stats.bounds_checks_total, 2);
        assert_eq!(stats.bounds_checks_eliminated, 2);
        assert_eq!(stats.loops_vectorized, 1);

        let dumped = mir.dump();
        assert!(dumped.contains("BCE #0 ELIMINATED"));
        assert!(dumped.contains("SIMD DotProduct"));
    }

    #[test]
    fn folds_constants_and_algebraic_identities() {
        let src = r#"
            fn calc(x: i64) -> i64 {
                let a: i64 = 3 + 4;
                let b: i64 = x + 0;
                let c: i64 = b * 1;
                return a + c;
            }
        "#;
        let ast = parse_source(src).expect("parse should succeed");
        let mut mir = Lowerer::lower_program(&ast);
        let stats = optimize_program(&mut mir, OptConfig::for_level(2));

        assert_eq!(stats.constants_folded, 1);
        assert_eq!(stats.algebraic_simplifications, 2);
    }

    #[test]
    fn preserves_unproven_bounds_check() {
        let src = r#"
            fn get_elem(a: &[i64], idx: usize) -> i64 {
                return a[idx];
            }
        "#;
        let ast = parse_source(src).expect("parse should succeed");
        let mut mir = Lowerer::lower_program(&ast);
        let stats = optimize_program(&mut mir, OptConfig::for_level(3));

        assert_eq!(stats.bounds_checks_total, 1);
        assert_eq!(stats.bounds_checks_eliminated, 0);
    }

    #[test]
    fn does_not_fold_overflowing_constants_or_suffixed_literals() {
        use ruttl_frontend::ast::{BinOp, IntSuffix, TypeRef, Visibility};

        let mut mir = MirProgram {
            functions: vec![MirFunction {
                is_pub: true,
                visibility: Visibility::Public,
                is_const: false,
                is_async: false,
                is_unsafe: false,
                abi: None,
                name: "overflow_consts".to_string(),
                generics: Vec::new(),
                where_clause: Vec::new(),
                params: Vec::new(),
                ret_ty: TypeRef::Named("i64".to_string()),
                contracts: Vec::new(),
                locals: Vec::new(),
                body: vec![
                    MirStmt::Let {
                        name: "a".to_string(),
                        mutable: false,
                        ty: Some(TypeRef::Named("i64".to_string())),
                        rvalue: Rvalue::Binary {
                            op: BinOp::Add,
                            lhs: Operand::ConstInt(i64::MAX as u128, None),
                            rhs: Operand::ConstInt(1, None),
                        },
                    },
                    MirStmt::Let {
                        name: "b".to_string(),
                        mutable: false,
                        ty: Some(TypeRef::Named("i64".to_string())),
                        rvalue: Rvalue::Binary {
                            op: BinOp::Sub,
                            lhs: Operand::ConstInt(0, None),
                            rhs: Operand::ConstInt(1, None),
                        },
                    },
                    MirStmt::Let {
                        name: "c".to_string(),
                        mutable: false,
                        ty: Some(TypeRef::Named("i64".to_string())),
                        rvalue: Rvalue::Binary {
                            op: BinOp::Mul,
                            lhs: Operand::ConstInt(i64::MAX as u128, None),
                            rhs: Operand::ConstInt(2, None),
                        },
                    },
                    MirStmt::Let {
                        name: "d".to_string(),
                        mutable: false,
                        ty: Some(TypeRef::Named("i64".to_string())),
                        rvalue: Rvalue::Binary {
                            op: BinOp::Div,
                            lhs: Operand::ConstInt(10, None),
                            rhs: Operand::ConstInt(0, None),
                        },
                    },
                    MirStmt::Let {
                        name: "e".to_string(),
                        mutable: false,
                        ty: Some(TypeRef::Named("u8".to_string())),
                        rvalue: Rvalue::Binary {
                            op: BinOp::Add,
                            lhs: Operand::ConstInt(200, Some(IntSuffix::U8)),
                            rhs: Operand::ConstInt(100, Some(IntSuffix::U8)),
                        },
                    },
                    MirStmt::Return(Some(Operand::Var("d".to_string()))),
                ],
            }],
            passthrough_items: Vec::new(),
            item_order: Vec::new(),
        };

        let stats = optimize_program(
            &mut mir,
            OptConfig {
                opt_level: 1,
                enable_bce: false,
                enable_algebraic: true,
                enable_simd: false,
                enable_dce: false,
            },
        );

        assert_eq!(stats.constants_folded, 0);
        for stmt in &mir.functions[0].body[..5] {
            assert!(
                matches!(
                    stmt,
                    MirStmt::Let {
                        rvalue: Rvalue::Binary { .. },
                        ..
                    }
                ),
                "overflowing or suffixed constant expression must remain unfolded: {stmt:?}"
            );
        }
    }

    #[test]
    fn eliminates_bounds_checks_on_3pt_and_5pt_stencils() {
        let stencil_3pt = r#"
            #[requires(input.len() == output.len())]
            pub fn stencil_3pt(input: &[f64], output: &mut [f64]) {
                let n = input.len();
                for i in 1..n - 1 {
                    output[i] = 0.25 * input[i - 1] + 0.5 * input[i] + 0.25 * input[i + 1];
                }
            }
        "#;
        let ast = parse_source(stencil_3pt).expect("parse should succeed");
        let mut mir = Lowerer::lower_program(&ast);
        let stats = optimize_program(&mut mir, OptConfig::for_level(3));
        assert_eq!(stats.bounds_checks_total, 4);
        assert_eq!(stats.bounds_checks_eliminated, 4);

        let stencil_5pt = r#"
            #[requires(input.len() == output.len())]
            pub fn stencil_5pt(input: &[i64], output: &mut [i64]) {
                let n = input.len();
                for i in 2..n - 2 {
                    output[i] = input[i - 2] + input[i - 1] + input[i] + input[i + 1] + input[i + 2];
                }
            }
        "#;
        let ast5 = parse_source(stencil_5pt).expect("parse should succeed");
        let mut mir5 = Lowerer::lower_program(&ast5);
        let stats5 = optimize_program(&mut mir5, OptConfig::for_level(3));
        assert_eq!(stats5.bounds_checks_total, 6);
        assert_eq!(stats5.bounds_checks_eliminated, 6);
    }

    #[test]
    fn eliminates_bounds_checks_on_direct_len_sub_k_and_inclusive_ranges() {
        let direct_src = r#"
            #[requires(input.len() == output.len())]
            pub fn direct_stencil(input: &[i64], output: &mut [i64]) {
                for i in 1..input.len() - 1 {
                    output[i] = input[i - 1] + input[i] + input[i + 1];
                }
            }
        "#;
        let mut mir = Lowerer::lower_program(&parse_source(direct_src).unwrap());
        let stats = optimize_program(&mut mir, OptConfig::for_level(3));
        assert_eq!(stats.bounds_checks_total, 4);
        assert_eq!(stats.bounds_checks_eliminated, 4);

        let inclusive_src = r#"
            #[requires(input.len() == output.len())]
            pub fn inclusive_stencil(input: &[i64], output: &mut [i64]) {
                let n = input.len();
                for i in 1..=n - 2 {
                    output[i] = input[i - 1] + input[i] + input[i + 1];
                }
            }
        "#;
        let mut mir_inc = Lowerer::lower_program(&parse_source(inclusive_src).unwrap());
        let stats_inc = optimize_program(&mut mir_inc, OptConfig::for_level(3));
        assert_eq!(stats_inc.bounds_checks_total, 4);
        assert_eq!(stats_inc.bounds_checks_eliminated, 4);

        let inclusive_shift_src = r#"
            pub fn inclusive_prev(input: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 1..=input.len() {
                    acc += input[i - 1];
                }
                return acc;
            }
        "#;
        let mut mir_shift = Lowerer::lower_program(&parse_source(inclusive_shift_src).unwrap());
        let stats_shift = optimize_program(&mut mir_shift, OptConfig::for_level(3));
        assert_eq!(stats_shift.bounds_checks_total, 1);
        assert_eq!(stats_shift.bounds_checks_eliminated, 1);

        let inclusive_oob_src = r#"
            pub fn inclusive_oob(input: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..=input.len() {
                    acc += input[i];
                }
                return acc;
            }
        "#;
        let mut mir_oob = Lowerer::lower_program(&parse_source(inclusive_oob_src).unwrap());
        let stats_oob = optimize_program(&mut mir_oob, OptConfig::for_level(3));
        assert_eq!(stats_oob.bounds_checks_total, 1);
        assert_eq!(stats_oob.bounds_checks_eliminated, 0);
    }

    #[test]
    fn preserves_bounds_checks_on_invalid_offsets_and_mutated_vars() {
        let underflow_src = r#"
            pub fn bad_underflow(input: &[i64]) -> i64 {
                let n = input.len();
                let mut acc: i64 = 0;
                for i in 0..n - 1 {
                    acc += input[i - 1];
                }
                return acc;
            }
        "#;
        let mut mir1 = Lowerer::lower_program(&parse_source(underflow_src).unwrap());
        let stats1 = optimize_program(&mut mir1, OptConfig::for_level(3));
        assert_eq!(stats1.bounds_checks_total, 1);
        assert_eq!(stats1.bounds_checks_eliminated, 0);

        let overflow_src = r#"
            pub fn bad_overflow(input: &[i64]) -> i64 {
                let n = input.len();
                let mut acc: i64 = 0;
                for i in 1..n {
                    acc += input[i + 1];
                }
                return acc;
            }
        "#;
        let mut mir2 = Lowerer::lower_program(&parse_source(overflow_src).unwrap());
        let stats2 = optimize_program(&mut mir2, OptConfig::for_level(3));
        assert_eq!(stats2.bounds_checks_total, 1);
        assert_eq!(stats2.bounds_checks_eliminated, 0);

        let mutated_alias_src = r#"
            pub fn mutated_len_alias(input: &[i64], k: usize) -> i64 {
                let mut n = input.len();
                n = k;
                let mut acc: i64 = 0;
                for i in 1..n - 1 {
                    acc += input[i];
                }
                return acc;
            }
        "#;
        let mut mir3 = Lowerer::lower_program(&parse_source(mutated_alias_src).unwrap());
        let stats3 = optimize_program(&mut mir3, OptConfig::for_level(3));
        assert_eq!(stats3.bounds_checks_total, 1);
        assert_eq!(stats3.bounds_checks_eliminated, 0);

        let mutated_loop_idx_src = r#"
            pub fn mutated_idx_in_loop(input: &[i64]) -> i64 {
                let n = input.len();
                let mut acc: i64 = 0;
                for i in 1..n - 1 {
                    let mut idx = i + 1;
                    idx = idx + 1;
                    acc += input[idx];
                }
                return acc;
            }
        "#;
        let mut mir4 = Lowerer::lower_program(&parse_source(mutated_loop_idx_src).unwrap());
        let stats4 = optimize_program(&mut mir4, OptConfig::for_level(3));
        assert_eq!(stats4.bounds_checks_total, 1);
        assert_eq!(stats4.bounds_checks_eliminated, 0);
    }
}
