use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use ruttl_frontend::parse_source;
use ruttl_mir::{optimize_program, Lowerer, MirProgram, OptConfig, OptStats};
use ruttl_verifier::{verify_program, VerificationReport};

use crate::cache::{
    compute_cache_key, default_cache_dir, rustc_version_string, unique_sibling_path, ArtifactCache,
    CacheKeyInput,
};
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
    pub use_cache: bool,
    pub cache_dir: Option<PathBuf>,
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
            use_cache: true,
            cache_dir: None,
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
    pub cache_hit: bool,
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
    let mut cache_hit = false;
    if let Some(out_path) = &opts.output_path {
        let t5 = Instant::now();
        cache_hit = compile_rust_with_rustc_cached(
            &emitted_rust,
            out_path,
            opts.crate_type,
            opts.opt_level,
            opts.target_cpu.as_deref(),
            opts.use_cache,
            opts.cache_dir.as_deref(),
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
        cache_hit,
    })
}

/// Derives a valid Rust crate name from `output_path`'s file stem.
pub fn sanitize_crate_name(output_path: &Path) -> String {
    let stem = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ruttl_out");
    let sanitized_crate_name: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if sanitized_crate_name.is_empty()
        || sanitized_crate_name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    {
        format!("ruttl_{sanitized_crate_name}")
    } else {
        sanitized_crate_name
    }
}

/// Invokes local `rustc` to compile emitted Rust source into a binary or library,
/// consulting and populating the content-addressed artifact cache when `use_cache` is true.
///
/// Returns `Ok(true)` if the artifact was restored from the cache without spawning `rustc`,
/// or `Ok(false)` if `rustc` was invoked.
pub fn compile_rust_with_rustc_cached(
    rust_source: &str,
    output_path: &Path,
    crate_type: CrateType,
    opt_level: u8,
    target_cpu: Option<&str>,
    use_cache: bool,
    cache_dir: Option<&Path>,
) -> Result<bool, String> {
    if !use_cache {
        compile_rust_with_rustc(rust_source, output_path, crate_type, opt_level, target_cpu)?;
        return Ok(false);
    }

    let resolved_cache_dir = cache_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_cache_dir);
    let cache = ArtifactCache::new(resolved_cache_dir);
    let crate_name = sanitize_crate_name(output_path);
    let rustc_version = rustc_version_string(Some(cache.root()))?;

    let key = compute_cache_key(&CacheKeyInput {
        emitted_rust: rust_source,
        crate_name: &crate_name,
        crate_type,
        opt_level,
        target_cpu,
        ruttl_version: env!("CARGO_PKG_VERSION"),
        rustc_version: &rustc_version,
    });

    if cache.lookup_and_restore(&key, output_path, crate_type)? {
        return Ok(true);
    }

    compile_rust_with_rustc_inner(
        rust_source,
        output_path,
        &crate_name,
        crate_type,
        opt_level,
        target_cpu,
        Some((&cache, &key)),
    )?;

    Ok(false)
}

/// Invokes local `rustc` to compile emitted Rust source into a binary or library.
pub fn compile_rust_with_rustc(
    rust_source: &str,
    output_path: &Path,
    crate_type: CrateType,
    opt_level: u8,
    target_cpu: Option<&str>,
) -> Result<(), String> {
    let crate_name = sanitize_crate_name(output_path);
    compile_rust_with_rustc_inner(
        rust_source,
        output_path,
        &crate_name,
        crate_type,
        opt_level,
        target_cpu,
        None,
    )
}

struct WorkDirGuard(PathBuf);

impl Drop for WorkDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn compile_rust_with_rustc_inner(
    rust_source: &str,
    output_path: &Path,
    crate_name: &str,
    crate_type: CrateType,
    opt_level: u8,
    target_cpu: Option<&str>,
    cache_store: Option<(&ArtifactCache, &str)>,
) -> Result<(), String> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create output dir: {e}"))?;
        }
    }

    // Isolate each rustc invocation in its own sibling work directory so
    // concurrent builds never collide on intermediate `.rcgu.o` object files
    // while keeping `fs::rename` to `output_path` same-filesystem atomic.
    let work_dir = unique_sibling_path(output_path, "ruttl_work");
    std::fs::create_dir_all(&work_dir)
        .map_err(|e| format!("failed to create temporary rustc work dir: {e}"))?;
    let _work_guard = WorkDirGuard(work_dir.clone());

    let tmp_rs = work_dir.join(format!("{crate_name}_ruttl_gen.rs"));
    let out_file_name = output_path
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("ruttl_out"));
    let tmp_out = work_dir.join(out_file_name);

    std::fs::write(&tmp_rs, rust_source)
        .map_err(|e| format!("failed to write generated rust source: {e}"))?;

    let ct = match crate_type {
        CrateType::Bin => "bin",
        CrateType::Lib => "lib",
    };

    let mut cmd = Command::new("rustc");
    cmd.arg("--edition=2021")
        .arg("--crate-name")
        .arg(crate_name)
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
        .arg(&tmp_out)
        .output()
        .map_err(|e| format!("failed to spawn rustc: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("rustc backend failed:\n{stderr}"));
    }

    if let Some((cache, key)) = cache_store {
        cache.store(key, &tmp_out)?;
    }

    std::fs::rename(&tmp_out, output_path)
        .map_err(|e| format!("failed to move compiled artifact to output path: {e}"))?;

    Ok(())
}
