use std::process::Command;

use ruttl_codegen::{compile_rust_with_rustc, compile_source, CompileOptions, CrateType};

fn assert_differential_match(name: &str, ruttl_kernel: &str, harness_main: &str) {
    let base_art = compile_source(
        ruttl_kernel,
        &CompileOptions {
            opt_level: 0,
            verify: false,
            crate_type: CrateType::Bin,
            output_path: None,
            use_unchecked: false,
            target_cpu: None,
        },
    )
    .expect("baseline emit should succeed");

    let opt_art = compile_source(
        ruttl_kernel,
        &CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Bin,
            output_path: None,
            use_unchecked: true,
            target_cpu: None,
        },
    )
    .expect("Ruttl verified optimization should succeed");

    assert!(opt_art.verification.is_ok());

    let tmp_dir = std::env::temp_dir().join("ruttl_diff_tests");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let base_bin = tmp_dir.join(format!("{name}_base"));
    let opt_bin = tmp_dir.join(format!("{name}_ruttl"));

    let base_src = format!("{}\n{}", base_art.emitted_rust, harness_main);
    let opt_src = format!("{}\n{}", opt_art.emitted_rust, harness_main);

    compile_rust_with_rustc(&base_src, &base_bin, CrateType::Bin, 2, None)
        .expect("baseline rustc compile should succeed");
    compile_rust_with_rustc(&opt_src, &opt_bin, CrateType::Bin, 3, None)
        .expect("Ruttl rustc compile should succeed");

    let out_base = Command::new(&base_bin)
        .output()
        .expect("baseline binary should run");
    let out_opt = Command::new(&opt_bin)
        .output()
        .expect("Ruttl binary should run");

    let _ = std::fs::remove_file(&base_bin);
    let _ = std::fs::remove_file(&opt_bin);

    assert!(out_base.status.success(), "baseline exited non-zero");
    assert!(out_opt.status.success(), "Ruttl exited non-zero");
    assert_eq!(
        String::from_utf8_lossy(&out_base.stdout),
        String::from_utf8_lossy(&out_opt.stdout),
        "differential mismatch on {name}"
    );
}

#[test]
fn differential_dot_product_matches_standard_rust() {
    assert_differential_match(
        "diff_dot_product",
        r#"
            #[requires(a.len() == b.len())]
            #[total]
            pub fn dot_i64(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#,
        r#"
            fn main() {
                let a: Vec<i64> = (0..128).map(|i| i * 2 - 50).collect();
                let b: Vec<i64> = (0..128).map(|i| 128 - i).collect();
                println!("{}", dot_i64(&a, &b));
            }
        "#,
    );
}

#[test]
fn differential_three_slice_linear_combination_matches_standard_rust() {
    assert_differential_match(
        "diff_three_slice",
        r#"
            #[requires(a.len() == b.len() && b.len() == out.len())]
            #[total]
            pub fn fused_add_mul(a: &[i64], b: &[i64], out: &mut [i64], scale: i64) {
                for i in 0..a.len() {
                    out[i] = a[i] * scale + b[i];
                }
            }
        "#,
        r#"
            fn main() {
                let a: Vec<i64> = (1..=64).collect();
                let b: Vec<i64> = (1..=64).map(|x| x * x).collect();
                let mut out = vec![0i64; 64];
                fused_add_mul(&a, &b, &mut out, 3);
                println!("{:?}", &out[..8]);
                println!("{}", out.iter().sum::<i64>());
            }
        "#,
    );
}

#[test]
fn differential_branching_and_algebraic_simplification_matches_standard_rust() {
    assert_differential_match(
        "diff_branch_algebra",
        r#"
            #[total]
            pub fn poly(x: i64) -> i64 {
                let zero_term: i64 = x * 0;
                let id_term: i64 = x * 1 + 0;
                let c: i64 = 6 * 7;
                if id_term > 10 {
                    return id_term + c + zero_term;
                } else {
                    return id_term - c;
                }
            }
        "#,
        r#"
            fn main() {
                for v in [-5, 0, 10, 11, 50] {
                    println!("{} => {}", v, poly(v));
                }
            }
        "#,
    );
}
