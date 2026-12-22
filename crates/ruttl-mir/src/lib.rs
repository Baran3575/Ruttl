pub mod ir;
pub mod lower;
pub mod optimize;

pub use ir::{
    LoopBound, MirFunction, MirLocal, MirParam, MirProgram, MirStmt, Operand, Rvalue, SimdKind,
    SimdPlan,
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
        use ruttl_frontend::ast::{BinOp, IntSuffix, TypeRef};

        let mut mir = MirProgram {
            functions: vec![MirFunction {
                is_pub: true,
                name: "overflow_consts".to_string(),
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
}
