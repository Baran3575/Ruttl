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
}
