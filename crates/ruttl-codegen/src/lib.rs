pub mod driver;
pub mod rust_emit;

pub use driver::{
    compile_rust_with_rustc, compile_source, CompileArtifact, CompileOptions, CompileTimings,
    CrateType,
};
pub use rust_emit::emit_rust;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_verified_kernel_to_native_lib() {
        let src = r#"
            #[requires(a.len() == b.len())]
            #[total]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#;
        let out_path = std::env::temp_dir().join("ruttl_test_dot.rlib");
        let opts = CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: Some(out_path.clone()),
            use_unchecked: true,
        };
        let artifact = compile_source(src, &opts).expect("compilation should succeed");
        assert!(artifact.emitted_rust.contains("get_unchecked"));
        assert!(out_path.exists());
        let _ = std::fs::remove_file(&out_path);
    }
}
