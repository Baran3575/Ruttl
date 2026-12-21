use std::path::PathBuf;
use std::process::{Command, ExitCode};

use ruttl_benchmarks::run_suite;
use ruttl_codegen::{compile_rust_with_rustc, compile_source, CompileOptions, CrateType};
use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, OptConfig};
use ruttl_verifier::verify_program;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return ExitCode::from(2);
    }

    match args[1].as_str() {
        "check" => cmd_check(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "build" => cmd_build(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "compat" => cmd_compat(&args[2..]),
        "--help" | "-h" | "help" => {
            print_usage();
            ExitCode::SUCCESS
        }
        "--version" | "-V" => {
            println!("ruttl {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("error: unknown subcommand '{other}'\n");
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!(
        "ruttl {} — Rust-compatible formally verified optimizing compiler\n\
         \n\
         USAGE:\n\
           ruttl <SUBCOMMAND> [OPTIONS]\n\
         \n\
         SUBCOMMANDS:\n\
           check <file>                                    Parse and lower a Ruttl/Rust file to MIR\n\
           verify <file> [--opt-level N] [--json]          Verify contracts and optimization soundness\n\
           build <file> [-o <out>] [--bin|--lib]           Compile with verified optimizations\n\
                        [--opt-level N] [--target-cpu <cpu>] [--emit-mir] [--emit-rust]\n\
           bench [--iterations N] [--json]                 Run baseline Rust vs Ruttl benchmarks\n\
           compat [--json]                                 Run differential Rust compatibility checks",
        env!("CARGO_PKG_VERSION")
    );
}

fn read_file(path: &str) -> Result<String, ExitCode> {
    std::fs::read_to_string(path).map_err(|e| {
        eprintln!("error: failed to read '{path}': {e}");
        ExitCode::from(1)
    })
}

fn cmd_check(args: &[String]) -> ExitCode {
    let Some(file) = args.first() else {
        eprintln!("error: missing input file for `ruttl check`");
        return ExitCode::from(2);
    };
    let Ok(src) = read_file(file) else {
        return ExitCode::from(1);
    };
    match parse_source(&src) {
        Ok(ast) => {
            let mir = Lowerer::lower_program(&ast);
            println!(
                "ok: checked '{file}' ({} function(s) lowered to MIR)",
                mir.functions.len()
            );
            ExitCode::SUCCESS
        }
        Err(diag) => {
            eprintln!("{}", diag.format_with_source(&src));
            ExitCode::from(1)
        }
    }
}

fn cmd_verify(args: &[String]) -> ExitCode {
    let mut file: Option<String> = None;
    let mut opt_level = 3u8;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--opt-level" => {
                if let Some(v) = args.get(i + 1) {
                    opt_level = v.parse().unwrap_or(3);
                    i += 1;
                }
            }
            arg if !arg.starts_with('-') && file.is_none() => file = Some(arg.to_string()),
            _ => {}
        }
        i += 1;
    }

    let Some(file) = file else {
        eprintln!("error: missing input file for `ruttl verify`");
        return ExitCode::from(2);
    };
    let Ok(src) = read_file(&file) else {
        return ExitCode::from(1);
    };

    let ast = match parse_source(&src) {
        Ok(a) => a,
        Err(d) => {
            eprintln!("{}", d.format_with_source(&src));
            return ExitCode::from(1);
        }
    };
    let mut mir = Lowerer::lower_program(&ast);
    let stats = optimize_program(&mut mir, OptConfig::for_level(opt_level));
    let report = verify_program(&mir);

    if json {
        println!(
            "{{\"file\": \"{}\", \"ok\": {}, \"errors\": {}, \"bounds_checks_total\": {}, \"bounds_checks_eliminated\": {}, \"verified_unchecked_accesses\": {}, \"loops_vectorized\": {}, \"verify_us\": {}}}",
            file,
            report.is_ok(),
            report.total_errors(),
            stats.bounds_checks_total,
            stats.bounds_checks_eliminated,
            report.total_verified_unchecked(),
            stats.loops_vectorized,
            report.duration_us
        );
    } else if report.is_ok() {
        println!(
            "verified: '{file}' ({} fn(s), {}/{} bounds checks eliminated, {} SIMD loop(s), {} us)",
            report.functions.len(),
            stats.bounds_checks_eliminated,
            stats.bounds_checks_total,
            stats.loops_vectorized,
            report.duration_us
        );
    } else {
        eprintln!("verification failed for '{file}':");
        for f in &report.functions {
            for e in &f.errors {
                eprintln!("  [{}] {:?}: {}", e.function, e.kind, e.message);
            }
        }
    }

    if report.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_build(args: &[String]) -> ExitCode {
    let mut file: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut opt_level = 3u8;
    let mut crate_type = CrateType::Lib;
    let mut target_cpu: Option<String> = None;
    let mut emit_mir = false;
    let mut emit_rust = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                if let Some(v) = args.get(i + 1) {
                    out_path = Some(PathBuf::from(v));
                    i += 1;
                }
            }
            "--opt-level" => {
                if let Some(v) = args.get(i + 1) {
                    opt_level = v.parse().unwrap_or(3);
                    i += 1;
                }
            }
            "--target-cpu" => {
                if let Some(v) = args.get(i + 1) {
                    target_cpu = Some(v.clone());
                    i += 1;
                }
            }
            arg if arg.starts_with("--target-cpu=") => {
                let cpu = &arg["--target-cpu=".len()..];
                if !cpu.is_empty() {
                    target_cpu = Some(cpu.to_string());
                }
            }
            "--bin" => crate_type = CrateType::Bin,
            "--lib" => crate_type = CrateType::Lib,
            "--emit-mir" => emit_mir = true,
            "--emit-rust" => emit_rust = true,
            arg if !arg.starts_with('-') && file.is_none() => file = Some(arg.to_string()),
            _ => {}
        }
        i += 1;
    }

    let Some(file) = file else {
        eprintln!("error: missing input file for `ruttl build`");
        return ExitCode::from(2);
    };
    let Ok(src) = read_file(&file) else {
        return ExitCode::from(1);
    };

    let opts = CompileOptions {
        opt_level,
        verify: true,
        crate_type,
        output_path: out_path.clone(),
        use_unchecked: true,
        target_cpu,
    };

    match compile_source(&src, &opts) {
        Ok(artifact) => {
            if emit_mir {
                println!("{}", artifact.mir.dump());
            }
            if emit_rust {
                println!("{}", artifact.emitted_rust);
            }
            if !emit_mir && !emit_rust {
                println!(
                    "built '{file}' (opt={}, bce={}/{}, simd_loops={}, total={} us{})",
                    opt_level,
                    artifact.opt_stats.bounds_checks_eliminated,
                    artifact.opt_stats.bounds_checks_total,
                    artifact.opt_stats.loops_vectorized,
                    artifact.timings.total_us,
                    artifact
                        .output_path
                        .as_ref()
                        .map(|p| format!(", out={}", p.display()))
                        .unwrap_or_default()
                );
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let mut iterations = 200usize;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--iterations" => {
                if let Some(v) = args.get(i + 1) {
                    iterations = v.parse().unwrap_or(200);
                    i += 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let report = run_suite(iterations);
    if json {
        print!("{}", report.to_json());
    } else {
        print!("{}", report.to_table());
    }
    if report.runtime_benchmarks.iter().all(|b| b.verified_equal) {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

struct CompatCase {
    name: &'static str,
    ruttl_kernel: &'static str,
    harness_main: &'static str,
}

fn cmd_compat(args: &[String]) -> ExitCode {
    let json = args.iter().any(|a| a == "--json");
    let cases = [
        CompatCase {
            name: "dot_product_i64",
            ruttl_kernel: r#"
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
            harness_main: r#"
                fn main() {
                    let a: Vec<i64> = (1..=64).collect();
                    let b: Vec<i64> = (1..=64).map(|x| x * 3 - 5).collect();
                    println!("{}", dot_i64(&a, &b));
                }
            "#,
        },
        CompatCase {
            name: "scale_copy_i64",
            ruttl_kernel: r#"
                #[requires(input.len() == output.len())]
                #[total]
                pub fn scale_copy(input: &[i64], output: &mut [i64], factor: i64) {
                    for i in 0..input.len() {
                        output[i] = input[i] * factor;
                    }
                }
            "#,
            harness_main: r#"
                fn main() {
                    let input: Vec<i64> = (0..32).map(|x| x - 10).collect();
                    let mut out = vec![0i64; 32];
                    scale_copy(&input, &mut out, 7);
                    let sum: i64 = out.iter().sum();
                    println!("{}", sum);
                }
            "#,
        },
        CompatCase {
            name: "algebraic_identities",
            ruttl_kernel: r#"
                #[total]
                pub fn compute(x: i64, y: i64) -> i64 {
                    let a: i64 = x + 0;
                    let b: i64 = y * 1;
                    let c: i64 = x * 0;
                    let d: i64 = 10 + 32;
                    return a + b + c + d;
                }
            "#,
            harness_main: r#"
                fn main() {
                    println!("{} {}", compute(15, 27), compute(-100, 58));
                }
            "#,
        },
    ];

    let mut passed = 0usize;
    let mut results = Vec::new();
    let tmp_dir = std::env::temp_dir().join("ruttl_compat_cli");
    let _ = std::fs::create_dir_all(&tmp_dir);

    for case in &cases {
        let base_art = compile_source(
            case.ruttl_kernel,
            &CompileOptions {
                opt_level: 0,
                verify: false,
                crate_type: CrateType::Bin,
                output_path: None,
                use_unchecked: false,
                target_cpu: None,
            },
        );
        let opt_art = compile_source(
            case.ruttl_kernel,
            &CompileOptions {
                opt_level: 3,
                verify: true,
                crate_type: CrateType::Bin,
                output_path: None,
                use_unchecked: true,
                target_cpu: None,
            },
        );

        let ok = match (base_art, opt_art) {
            (Ok(b), Ok(o)) => {
                let base_bin = tmp_dir.join(format!("{}_base", case.name));
                let opt_bin = tmp_dir.join(format!("{}_ruttl", case.name));
                let base_src = format!("{}\n{}", b.emitted_rust, case.harness_main);
                let opt_src = format!("{}\n{}", o.emitted_rust, case.harness_main);

                let c1 = compile_rust_with_rustc(&base_src, &base_bin, CrateType::Bin, 2, None);
                let c2 = compile_rust_with_rustc(&opt_src, &opt_bin, CrateType::Bin, 3, None);
                let res = match (c1, c2) {
                    (Ok(()), Ok(())) => {
                        let out1 = Command::new(&base_bin).output();
                        let out2 = Command::new(&opt_bin).output();
                        match (out1, out2) {
                            (Ok(o1), Ok(o2)) => {
                                o1.status.success() && o2.status.success() && o1.stdout == o2.stdout
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                };
                let _ = std::fs::remove_file(&base_bin);
                let _ = std::fs::remove_file(&opt_bin);
                res
            }
            _ => false,
        };

        if ok {
            passed += 1;
        }
        results.push((case.name, ok));
    }

    if json {
        print!(
            "{{\"passed\": {passed}, \"total\": {}, \"cases\": [",
            cases.len()
        );
        for (idx, (name, ok)) in results.iter().enumerate() {
            let comma = if idx + 1 < results.len() { ", " } else { "" };
            print!("{{\"name\": \"{name}\", \"passed\": {ok}}}{comma}");
        }
        println!("]}}");
    } else {
        for (name, ok) in &results {
            println!("compat [{name}]: {}", if *ok { "PASS" } else { "FAIL" });
        }
        println!(
            "summary: {passed}/{} differential compatibility cases passed",
            cases.len()
        );
    }

    if passed == cases.len() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
