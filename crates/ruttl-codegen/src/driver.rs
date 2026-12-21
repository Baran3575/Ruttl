use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, MirProgram, OptConfig, OptStats};
use ruttl_verifier::{verify_program, VerificationReport};

use crate::rust_emit::try_emit_rust;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrateType {
    Bin,
    Lib,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub opt_level: u8,
    pub verify: bool,
    pub crate_type: CrateType,
    pub output_path: Option<PathBuf>,
    pub use_unchecked: bool,
    pub target_cpu: Option<String>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Lib,
            output_path: None,
            use_unchecked: true,
            target_cpu: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompileTimings {
    pub parse_us: u128,
    pub lower_us: u128,
    pub optimize_us: u128,
    pub verify_us: u128,
    pub emit_us: u128,
    pub rustc_us: u128,
    pub total_us: u128,
}

#[derive(Debug, Clone)]
pub struct CompileArtifact {
    pub mir: MirProgram,
    pub emitted_rust: String,
    pub opt_stats: OptStats,
    pub verification: VerificationReport,
    pub timings: CompileTimings,
    pub output_path: Option<PathBuf>,
}

/// Runs the full Ruttl compilation pipeline on `source`.
pub fn compile_source(source: &str, opts: &CompileOptions) -> Result<CompileArtifact, String> {
    let total_start = Instant::now();
    let mut timings = CompileTimings::default();

    let t0 = Instant::now();
    let ast = parse_source(source).map_err(|d| d.format_with_source(source))?;
    timings.parse_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let mut mir = Lowerer::lower_program(&ast);
    timings.lower_us = t1.elapsed().as_micros();

    let t2 = Instant::now();
    let opt_stats = optimize_program(&mut mir, OptConfig::for_level(opts.opt_level));
    timings.optimize_us = t2.elapsed().as_micros();

    let t3 = Instant::now();
    let verification = verify_program(&mir);
    timings.verify_us = t3.elapsed().as_micros();

    if opts.verify && !verification.is_ok() {
        let mut msg = String::from("verification failed:\n");
        for func in &verification.functions {
            for err in &func.errors {
                msg.push_str(&format!(
                    "  - [{}] {:?}: {}\n",
                    err.function, err.kind, err.message
                ));
            }
        }
        return Err(msg);
    }

    let t4 = Instant::now();
    let allow_unchecked = opts.use_unchecked && opts.verify && verification.is_ok();
    let emitted_rust = try_emit_rust(&mir, allow_unchecked)?;
    timings.emit_us = t4.elapsed().as_micros();

    let mut compiled_output = None;
    if let Some(out_path) = &opts.output_path {
        let t5 = Instant::now();
        compile_rust_with_rustc(
            &emitted_rust,
            out_path,
            opts.crate_type,
            opts.opt_level,
            opts.target_cpu.as_deref(),
        )?;
        timings.rustc_us = t5.elapsed().as_micros();
        compiled_output = Some(out_path.clone());
    }

    timings.total_us = total_start.elapsed().as_micros();

    Ok(CompileArtifact {
        mir,
        emitted_rust,
        opt_stats,
        verification,
        timings,
        output_path: compiled_output,
    })
}

/// Invokes local `rustc` to compile emitted Rust source into a binary or library.
pub fn compile_rust_with_rustc(
    rust_source: &str,
    output_path: &Path,
    crate_type: CrateType,
    opt_level: u8,
    target_cpu: Option<&str>,
) -> Result<(), String> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir: {e}"))?;
        }
    }
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ruttl_out");
    let sanitized_crate_name: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let crate_name = if sanitized_crate_name.is_empty()
        || sanitized_crate_name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    {
        format!("ruttl_{sanitized_crate_name}")
    } else {
        sanitized_crate_name
    };

    let tmp_rs = output_path.with_file_name(format!("{crate_name}_ruttl_gen.rs"));
    std::fs::write(&tmp_rs, rust_source)
        .map_err(|e| format!("failed to write generated rust source: {e}"))?;

    let ct = match crate_type {
        CrateType::Bin => "bin",
        CrateType::Lib => "lib",
    };

    let mut cmd = Command::new("rustc");
    cmd.arg("--edition=2021")
        .arg("--crate-name")
        .arg(&crate_name)
        .arg("--crate-type")
        .arg(ct)
        .arg("-C")
        .arg(format!("opt-level={}", opt_level.min(3)));
    if let Some(cpu) = target_cpu.filter(|s| !s.is_empty()) {
        cmd.arg("-C").arg(format!("target-cpu={cpu}"));
    }
    let output = cmd
        .arg(&tmp_rs)
        .arg("-o")
        .arg(output_path)
        .output()
        .map_err(|e| format!("failed to spawn rustc: {e}"))?;

    let _ = std::fs::remove_file(&tmp_rs);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("rustc backend failed:\n{stderr}"));
    }

    Ok(())
}
