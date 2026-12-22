use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::driver::{compile_rust_with_rustc, compile_source, CompileOptions, CrateType};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A single differential compatibility test case comparing raw `rustc`,
/// Ruttl at `opt_level=0` (unverified, bounds-checked), and Ruttl at
/// `opt_level=3` (verified, unchecked).
#[derive(Debug, Clone, Copy)]
pub struct DifferentialCase {
    pub name: &'static str,
    pub ruttl_kernel: &'static str,
    pub harness_main: &'static str,
    /// When `Some(reason)`, the case is classified as an expected failure (`xfail`)
    /// for a known unimplemented or miscompiled Rust feature.
    pub expected_failure: Option<&'static str>,
}

/// First stage at which a three-way differential check failed or diverged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureStage {
    RustcBaselineCompile,
    RustcBaselineRun,
    RuttlOpt0Compile,
    RuttlOpt0Rustc,
    RuttlOpt0Run,
    RuttlOpt0Mismatch,
    RuttlOpt3Compile,
    RuttlOpt3Rustc,
    RuttlOpt3Run,
    RuttlOpt3Mismatch,
}

impl FailureStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RustcBaselineCompile => "rustc_baseline_compile",
            Self::RustcBaselineRun => "rustc_baseline_run",
            Self::RuttlOpt0Compile => "ruttl_opt0_compile",
            Self::RuttlOpt0Rustc => "ruttl_opt0_rustc",
            Self::RuttlOpt0Run => "ruttl_opt0_run",
            Self::RuttlOpt0Mismatch => "ruttl_opt0_mismatch",
            Self::RuttlOpt3Compile => "ruttl_opt3_compile",
            Self::RuttlOpt3Rustc => "ruttl_opt3_rustc",
            Self::RuttlOpt3Run => "ruttl_opt3_run",
            Self::RuttlOpt3Mismatch => "ruttl_opt3_mismatch",
        }
    }
}

/// Classification of a differential test case outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseStatus {
    /// Expected to pass and matched raw `rustc` across all stages.
    Pass,
    /// Expected to pass, but failed to compile, run, or diverged from raw `rustc`.
    Fail,
    /// Marked `xfail` and failed/diverged as expected.
    XFail,
    /// Marked `xfail`, but unexpectedly matched raw `rustc` across all stages.
    XPass,
}

impl CaseStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::XFail => "xfail",
            Self::XPass => "xpass",
        }
    }
}

/// Outcome of running a single differential compatibility case.
#[derive(Debug, Clone)]
pub struct DifferentialCaseResult {
    pub name: String,
    pub status: CaseStatus,
    pub passed: bool,
    pub xfail: bool,
    pub expected_failure: Option<String>,
    pub failure_stage: Option<FailureStage>,
    pub diagnostic: Option<String>,
}

/// Aggregated report for a differential compatibility corpus run.
#[derive(Debug, Clone)]
pub struct DifferentialReport {
    pub cases: Vec<DifferentialCaseResult>,
}

impl DifferentialReport {
    pub fn passed_count(&self) -> usize {
        self.cases.iter().filter(|c| c.passed).count()
    }

    pub fn total_count(&self) -> usize {
        self.cases.len()
    }

    pub fn xfail_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|c| c.status == CaseStatus::XFail)
            .count()
    }

    pub fn unexpected_failure_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|c| c.status == CaseStatus::Fail)
            .count()
    }

    /// Returns `true` if no non-xfail case diverged from raw `rustc`.
    pub fn all_non_xfail_passed(&self) -> bool {
        self.unexpected_failure_count() == 0
    }

    /// Formats the report as JSON compatible with `docs/LOOPS.md` (`passed`, `total`, `cases`),
    /// enriched with `xfail`, `failed`, and per-case status, failure stage, and diagnostic fields.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "{{\"passed\": {}, \"total\": {}, \"xfail\": {}, \"failed\": {}, \"cases\": [",
            self.passed_count(),
            self.total_count(),
            self.xfail_count(),
            self.unexpected_failure_count()
        ));
        for (idx, case) in self.cases.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!(
                "{{\"name\": \"{}\", \"passed\": {}, \"status\": \"{}\", \"xfail\": {}",
                json_escape(&case.name),
                case.passed,
                case.status.as_str(),
                case.xfail
            ));
            if let Some(reason) = &case.expected_failure {
                out.push_str(&format!(
                    ", \"expected_failure\": \"{}\"",
                    json_escape(reason)
                ));
            }
            if let Some(stage) = case.failure_stage {
                out.push_str(&format!(", \"failure_stage\": \"{}\"", stage.as_str()));
            }
            if let Some(diag) = &case.diagnostic {
                out.push_str(&format!(", \"diagnostic\": \"{}\"", json_escape(diag)));
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    /// Formats the report as human-readable text.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for case in &self.cases {
            let label = match case.status {
                CaseStatus::Pass => "PASS",
                CaseStatus::Fail => "FAIL",
                CaseStatus::XFail => "XFAIL",
                CaseStatus::XPass => "XPASS",
            };
            out.push_str(&format!("compat [{}]: {}", case.name, label));
            if let Some(stage) = case.failure_stage {
                out.push_str(&format!(" ({})", stage.as_str()));
            }
            if let Some(reason) = &case.expected_failure {
                out.push_str(&format!(" — expected: {reason}"));
            }
            out.push('\n');
            if case.status == CaseStatus::Fail {
                if let Some(diag) = &case.diagnostic {
                    out.push_str(&format!("  diagnostic: {diag}\n"));
                }
            }
        }
        out.push_str(&format!(
            "summary: {}/{} passed, {} xfail, {} failed\n",
            self.passed_count(),
            self.total_count(),
            self.xfail_count(),
            self.unexpected_failure_count()
        ));
        out
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(case_name: &str) -> Result<Self, String> {
        let sanitized: String = case_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("ruttl_diff_{sanitized}_{pid}_{id}"));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("failed to create temp dir '{}': {e}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Strips only Ruttl custom contract attributes (`#[requires(...)]`, `#[ensures(...)]`,
/// and `#[total]`) directly from raw Rust source code without parsing or re-emitting
/// the Rust body through Ruttl's frontend, lowerer, or emitter.
///
/// Preserves all standard Rust syntax, literals, types, comments, string/raw-string/char
/// literals, and standard attributes such as `#[no_mangle]` and `#[inline]` verbatim.
pub fn strip_ruttl_contracts(source: &str) -> String {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];

        // 1. Line comment: `//...\n`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }

        // 2. Block comment (supports nesting): `/* ... */`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i = scan_block_comment(bytes, i);
            out.push_str(&source[start..i]);
            continue;
        }

        // 3. Raw string literals: `r"..."`, `r#"..."#`, `br"..."`, `br#"..."#`, `cr"..."`, `cr#"..."#`
        if let Some(end) = try_scan_raw_string(bytes, i) {
            out.push_str(&source[i..end]);
            i = end;
            continue;
        }

        // 4. Regular or byte/c string literal: `"..."`
        if b == b'"' {
            let start = i;
            i = scan_quoted_string(bytes, i);
            out.push_str(&source[start..i]);
            continue;
        }

        // 5. Char literal (avoiding lifetimes like `'a` or `'static`)
        if b == b'\'' {
            if let Some(end) = try_scan_char_literal(source, i) {
                out.push_str(&source[i..end]);
                i = end;
                continue;
            }
            out.push('\'');
            i += 1;
            continue;
        }

        // 6. Potential Ruttl outer contract attribute: `#[requires(...)]`, `#[ensures(...)]`, `#[total]`
        if b == b'#' {
            if let Some(attr_end) = try_match_ruttl_contract_attr(source, i) {
                i = attr_end;
                continue;
            }
            out.push('#');
            i += 1;
            continue;
        }

        // Advance one UTF-8 character verbatim
        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn scan_block_comment(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut i = start + 2;
    let mut depth = 1usize;
    while i < len && depth > 0 {
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
        } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    i
}

fn scan_quoted_string(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut i = start + 1;
    while i < len {
        match bytes[i] {
            b'\\' => {
                i = (i + 2).min(len);
            }
            b'"' => {
                return i + 1;
            }
            _ => i += 1,
        }
    }
    len
}

fn try_scan_raw_string(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    // Ensure we are not in the middle of an identifier (e.g. `foo_r#`)
    if start > 0 && is_ident_continue(bytes[start - 1]) {
        return None;
    }

    let mut i = start;
    if bytes[i] == b'b' || bytes[i] == b'c' {
        if i + 1 < len && bytes[i + 1] == b'r' {
            i += 2;
        } else {
            return None;
        }
    } else if bytes[i] == b'r' {
        i += 1;
    } else {
        return None;
    }

    let mut hashes = 0usize;
    while i < len && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }

    if i >= len || bytes[i] != b'"' {
        return None;
    }
    i += 1; // opening quote

    while i < len {
        if bytes[i] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && i + 1 + matched < len && bytes[i + 1 + matched] == b'#' {
                matched += 1;
            }
            if matched == hashes {
                return Some(i + 1 + hashes);
            }
        }
        i += 1;
    }

    Some(len)
}

fn try_scan_char_literal(source: &str, start: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = start + 1;
    if i >= len {
        return None;
    }
    if bytes[i] == b'\\' {
        // Escaped char literal: `'\''`, `'\\'`, `'\n'`, `'\x7f'`, `'\u{1234}'`
        i += 1;
        if i >= len {
            return None;
        }
        match bytes[i] {
            b'u' => {
                i += 1;
                if i < len && bytes[i] == b'{' {
                    while i < len && bytes[i] != b'}' {
                        i += 1;
                    }
                    if i < len && bytes[i] == b'}' {
                        i += 1;
                    }
                }
            }
            b'x' => {
                i = (i + 3).min(len);
            }
            _ => {
                let ch = source[i..].chars().next()?;
                i += ch.len_utf8();
            }
        }
        if i < len && bytes[i] == b'\'' {
            return Some(i + 1);
        }
        return None;
    }

    // Single unescaped char followed immediately by closing `'`
    let ch = source[i..].chars().next()?;
    if ch == '\'' || ch == '\n' || ch == '\r' {
        return None;
    }
    let after_ch = i + ch.len_utf8();
    if after_ch < len && bytes[after_ch] == b'\'' {
        return Some(after_ch + 1);
    }
    None
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    let len = bytes.len();
    loop {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i = scan_block_comment(bytes, i);
            continue;
        }
        break;
    }
    i
}

/// Attempts to match a Ruttl outer contract attribute (`#[requires(...)]`,
/// `#[ensures(...)]`, or `#[total]`) starting at `start` (where `bytes[start] == b'#'`).
/// Returns the byte offset immediately after the closing `]` on match.
fn try_match_ruttl_contract_attr(source: &str, start: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = skip_ws_and_comments(bytes, start + 1);
    // Must be outer attribute `#[`, not inner attribute `#![`
    if i >= len || bytes[i] != b'[' {
        return None;
    }
    i = skip_ws_and_comments(bytes, i + 1);

    let ident_start = i;
    if i >= len || !is_ident_start(bytes[i]) {
        return None;
    }
    while i < len && is_ident_continue(bytes[i]) {
        i += 1;
    }
    let ident = &source[ident_start..i];
    i = skip_ws_and_comments(bytes, i);

    match ident {
        "total" => {
            if i < len && bytes[i] == b']' {
                Some(i + 1)
            } else {
                None
            }
        }
        "requires" | "ensures" => {
            if i >= len || bytes[i] != b'(' {
                return None;
            }
            i += 1; // consume opening `(`
            let mut paren_depth = 1usize;
            let mut bracket_depth = 0usize;
            let mut brace_depth = 0usize;

            while i < len && paren_depth > 0 {
                let b = bytes[i];
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                    i += 2;
                    while i < len && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    i = scan_block_comment(bytes, i);
                    continue;
                }
                if let Some(end) = try_scan_raw_string(bytes, i) {
                    i = end;
                    continue;
                }
                if b == b'"' {
                    i = scan_quoted_string(bytes, i);
                    continue;
                }
                if b == b'\'' {
                    if let Some(end) = try_scan_char_literal(source, i) {
                        i = end;
                        continue;
                    }
                    i += 1;
                    continue;
                }
                match b {
                    b'(' => paren_depth += 1,
                    b')' => paren_depth -= 1,
                    b'[' => bracket_depth += 1,
                    b']' => {
                        if bracket_depth == 0 {
                            return None;
                        }
                        bracket_depth -= 1;
                    }
                    b'{' => brace_depth += 1,
                    b'}' => {
                        if brace_depth == 0 {
                            return None;
                        }
                        brace_depth -= 1;
                    }
                    _ => {}
                }
                i += 1;
            }

            if paren_depth != 0 || bracket_depth != 0 || brace_depth != 0 {
                return None;
            }
            i = skip_ws_and_comments(bytes, i);
            if i < len && bytes[i] == b']' {
                Some(i + 1)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn finalize_case(
    case: &DifferentialCase,
    failure: Option<(FailureStage, String)>,
) -> DifferentialCaseResult {
    let xfail = case.expected_failure.is_some();
    let expected_failure = case.expected_failure.map(str::to_string);
    match (failure, xfail) {
        (None, false) => DifferentialCaseResult {
            name: case.name.to_string(),
            status: CaseStatus::Pass,
            passed: true,
            xfail: false,
            expected_failure: None,
            failure_stage: None,
            diagnostic: None,
        },
        (None, true) => DifferentialCaseResult {
            name: case.name.to_string(),
            status: CaseStatus::XPass,
            passed: true,
            xfail: true,
            expected_failure,
            failure_stage: None,
            diagnostic: None,
        },
        (Some((stage, diag)), false) => DifferentialCaseResult {
            name: case.name.to_string(),
            status: CaseStatus::Fail,
            passed: false,
            xfail: false,
            expected_failure: None,
            failure_stage: Some(stage),
            diagnostic: Some(diag),
        },
        (Some((stage, diag)), true) => DifferentialCaseResult {
            name: case.name.to_string(),
            status: CaseStatus::XFail,
            passed: false,
            xfail: true,
            expected_failure,
            failure_stage: Some(stage),
            diagnostic: Some(diag),
        },
    }
}

/// Runs a three-way differential check for a single case:
/// 1. Raw `rustc` baseline (contract-stripped source compiled directly with `rustc`)
/// 2. Ruttl `opt_level=0` (unverified, bounds-checked)
/// 3. Ruttl `opt_level=3` (verified, unchecked)
///
/// Reports the first stage that fails to compile, fails to run, or diverges in exit
/// status or stdout.
pub fn run_differential_case(case: &DifferentialCase) -> DifferentialCaseResult {
    let tmp = match TempDirGuard::new(case.name) {
        Ok(guard) => guard,
        Err(err) => {
            return finalize_case(case, Some((FailureStage::RustcBaselineCompile, err)));
        }
    };

    // Stage 1: Raw rustc baseline on contract-stripped source
    let stripped_kernel = strip_ruttl_contracts(case.ruttl_kernel);
    let baseline_src = format!(
        "#![allow(unused_variables, unused_mut, unused_parens, dead_code)]\n{stripped_kernel}\n{}",
        case.harness_main
    );
    let baseline_bin = tmp.path.join("baseline");
    if let Err(err) = compile_rust_with_rustc(&baseline_src, &baseline_bin, CrateType::Bin, 2, None)
    {
        return finalize_case(case, Some((FailureStage::RustcBaselineCompile, err)));
    }
    let baseline_out = match Command::new(&baseline_bin).output() {
        Ok(out) => out,
        Err(err) => {
            return finalize_case(
                case,
                Some((
                    FailureStage::RustcBaselineRun,
                    format!("failed to execute raw rustc baseline binary: {err}"),
                )),
            );
        }
    };
    if !baseline_out.status.success() {
        return finalize_case(
            case,
            Some((
                FailureStage::RustcBaselineRun,
                format!(
                    "raw rustc baseline exited with {:?}; stderr: {}",
                    baseline_out.status.code(),
                    String::from_utf8_lossy(&baseline_out.stderr).trim()
                ),
            )),
        );
    }

    // Stage 2: Ruttl opt_level=0 (unverified, bounds-checked)
    let opt0_art = match compile_source(
        case.ruttl_kernel,
        &CompileOptions {
            opt_level: 0,
            verify: false,
            crate_type: CrateType::Bin,
            output_path: None,
            use_unchecked: false,
            target_cpu: None,
            ..CompileOptions::default()
        },
    ) {
        Ok(art) => art,
        Err(err) => {
            return finalize_case(case, Some((FailureStage::RuttlOpt0Compile, err)));
        }
    };
    let opt0_src = format!("{}\n{}", opt0_art.emitted_rust, case.harness_main);
    let opt0_bin = tmp.path.join("ruttl_opt0");
    if let Err(err) = compile_rust_with_rustc(&opt0_src, &opt0_bin, CrateType::Bin, 0, None) {
        return finalize_case(case, Some((FailureStage::RuttlOpt0Rustc, err)));
    }
    let opt0_out = match Command::new(&opt0_bin).output() {
        Ok(out) => out,
        Err(err) => {
            return finalize_case(
                case,
                Some((
                    FailureStage::RuttlOpt0Run,
                    format!("failed to execute Ruttl opt_level=0 binary: {err}"),
                )),
            );
        }
    };
    if opt0_out.status.code() != baseline_out.status.code()
        || opt0_out.stdout != baseline_out.stdout
    {
        return finalize_case(
            case,
            Some((
                FailureStage::RuttlOpt0Mismatch,
                format!(
                    "divergence vs raw rustc: baseline(exit={:?}, stdout={:?}) != ruttl_opt0(exit={:?}, stdout={:?})",
                    baseline_out.status.code(),
                    String::from_utf8_lossy(&baseline_out.stdout),
                    opt0_out.status.code(),
                    String::from_utf8_lossy(&opt0_out.stdout),
                ),
            )),
        );
    }

    // Stage 3: Ruttl opt_level=3 (verified, unchecked)
    let opt3_art = match compile_source(
        case.ruttl_kernel,
        &CompileOptions {
            opt_level: 3,
            verify: true,
            crate_type: CrateType::Bin,
            output_path: None,
            use_unchecked: true,
            target_cpu: None,
            ..CompileOptions::default()
        },
    ) {
        Ok(art) => art,
        Err(err) => {
            return finalize_case(case, Some((FailureStage::RuttlOpt3Compile, err)));
        }
    };
    if !opt3_art.verification.is_ok() {
        return finalize_case(
            case,
            Some((
                FailureStage::RuttlOpt3Compile,
                "Ruttl opt_level=3 verification did not succeed".to_string(),
            )),
        );
    }
    let opt3_src = format!("{}\n{}", opt3_art.emitted_rust, case.harness_main);
    let opt3_bin = tmp.path.join("ruttl_opt3");
    if let Err(err) = compile_rust_with_rustc(&opt3_src, &opt3_bin, CrateType::Bin, 3, None) {
        return finalize_case(case, Some((FailureStage::RuttlOpt3Rustc, err)));
    }
    let opt3_out = match Command::new(&opt3_bin).output() {
        Ok(out) => out,
        Err(err) => {
            return finalize_case(
                case,
                Some((
                    FailureStage::RuttlOpt3Run,
                    format!("failed to execute Ruttl opt_level=3 binary: {err}"),
                )),
            );
        }
    };
    if opt3_out.status.code() != baseline_out.status.code()
        || opt3_out.stdout != baseline_out.stdout
    {
        return finalize_case(
            case,
            Some((
                FailureStage::RuttlOpt3Mismatch,
                format!(
                    "divergence vs raw rustc: baseline(exit={:?}, stdout={:?}) != ruttl_opt3(exit={:?}, stdout={:?})",
                    baseline_out.status.code(),
                    String::from_utf8_lossy(&baseline_out.stdout),
                    opt3_out.status.code(),
                    String::from_utf8_lossy(&opt3_out.stdout),
                ),
            )),
        );
    }

    finalize_case(case, None)
}

/// Runs the three-way differential check across every case in `cases`.
pub fn run_differential_corpus(cases: &[DifferentialCase]) -> DifferentialReport {
    let results = cases.iter().map(run_differential_case).collect();
    DifferentialReport { cases: results }
}

/// Shared differential compatibility corpus used by both `tests/differential_compat.rs`
/// and `ruttl compat`.
pub fn shared_compat_corpus() -> &'static [DifferentialCase] {
    &SHARED_COMPAT_CORPUS
}

static SHARED_COMPAT_CORPUS: [DifferentialCase; 19] = [
    // --- Existing consolidated i64 kernels ---
    DifferentialCase {
        name: "dot_product_i64",
        ruttl_kernel: r#"
            #[requires(a.len() == b.len())]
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
                let a: Vec<i64> = (0..128).map(|i| i * 2 - 50).collect();
                let b: Vec<i64> = (0..128).map(|i| 128 - i).collect();
                println!("{}", dot_i64(&a, &b));
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "scale_copy_i64",
        ruttl_kernel: r#"
            #[requires(input.len() == output.len())]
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
        expected_failure: None,
    },
    DifferentialCase {
        name: "three_slice_linear_combination_i64",
        ruttl_kernel: r#"
            #[requires(a.len() == b.len() && b.len() == out.len())]
            pub fn fused_add_mul(a: &[i64], b: &[i64], out: &mut [i64], scale: i64) {
                for i in 0..a.len() {
                    out[i] = a[i] * scale + b[i];
                }
            }
        "#,
        harness_main: r#"
            fn main() {
                let a: Vec<i64> = (1..=64).collect();
                let b: Vec<i64> = (1..=64).map(|x| x * x).collect();
                let mut out = vec![0i64; 64];
                fused_add_mul(&a, &b, &mut out, 3);
                println!("{:?}", &out[..8]);
                println!("{}", out.iter().sum::<i64>());
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "branching_and_algebraic_simplification_i64",
        ruttl_kernel: r#"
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
        harness_main: r#"
            fn main() {
                for v in [-5, 0, 10, 11, 50] {
                    println!("{} => {}", v, poly(v));
                }
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "algebraic_identities_i64",
        ruttl_kernel: r#"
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
        expected_failure: None,
    },
    // --- Expanded language feature coverage ---
    DifferentialCase {
        name: "dot_product_f64",
        ruttl_kernel: r#"
            #[requires(a.len() == b.len())]
            #[total]
            pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
                let mut acc: f64 = 0.0;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#,
        harness_main: r#"
            fn main() {
                let a = [1.5f64, -2.25, 3.0, 4.5, -0.5, 6.25];
                let b = [2.0f64, 4.0, -1.5, 0.5, 8.0, 1.0];
                println!("{:.6}", dot_f64(&a, &b));
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "axpy_f64_mut_slice",
        ruttl_kernel: r#"
            #[requires(x.len() == y.len())]
            #[total]
            pub fn axpy_f64(a: f64, x: &[f64], y: &mut [f64]) {
                for i in 0..x.len() {
                    y[i] = a * x[i] + y[i];
                }
            }
        "#,
        harness_main: r#"
            fn main() {
                let x = [0.5f64, 1.25, -3.5, 2.0, 4.75];
                let mut y = [1.0f64, -0.5, 2.5, 0.0, -1.25];
                axpy_f64(2.5, &x, &mut y);
                for v in &y {
                    println!("{:.6}", v);
                }
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "xor_fold_u64",
        ruttl_kernel: r#"
            #[total]
            pub fn xor_u64(a: &[u64]) -> u64 {
                let mut acc: u64 = 42;
                for i in 0..a.len() {
                    acc = acc ^ a[i];
                }
                return acc;
            }
        "#,
        harness_main: r#"
            fn main() {
                let a: Vec<u64> = (0..33u64).map(|x| x.wrapping_mul(2654435761)).collect();
                println!("{}", xor_u64(&a));
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "boolean_logic_and_comparisons",
        ruttl_kernel: r#"
            #[total]
            pub fn in_range_or_flagged(x: i64, lo: i64, hi: i64, flag: bool) -> bool {
                let bounded: bool = (x >= lo) && (x <= hi);
                let special: bool = !flag && (x == 0);
                return bounded || special;
            }
        "#,
        harness_main: r#"
            fn main() {
                for (x, lo, hi, flag) in [
                    (5, 1, 10, false),
                    (0, 1, 10, false),
                    (0, 1, 10, true),
                    (-3, 1, 10, false),
                    (10, 1, 10, true),
                ] {
                    println!("{}", in_range_or_flagged(x, lo, hi, flag));
                }
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "while_loop_gcd",
        ruttl_kernel: r#"
            pub fn gcd_i64(a: i64, b: i64) -> i64 {
                let mut x: i64 = a;
                let mut y: i64 = b;
                while y != 0 {
                    let r: i64 = x % y;
                    x = y;
                    y = r;
                }
                return x;
            }
        "#,
        harness_main: r#"
            fn main() {
                for (a, b) in [(48, 18), (1071, 462), (17, 13), (100, 25)] {
                    println!("{}", gcd_i64(a, b));
                }
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "standard_inline_attribute",
        ruttl_kernel: r#"
            #[inline]
            #[requires(a.len() == b.len())]
            pub fn weighted_sum(a: &[i64], b: &[i64]) -> i64 {
                let mut acc: i64 = 0;
                for i in 0..a.len() {
                    acc += a[i] + b[i] * 2;
                }
                return acc;
            }
        "#,
        harness_main: r#"
            fn main() {
                let a = [1i64, 2, 3, 4, 5];
                let b = [10i64, 20, 30, 40, 50];
                println!("{}", weighted_sum(&a, &b));
            }
        "#,
        expected_failure: None,
    },
    // --- Hybrid passthrough & generic/ABI function coverage ---
    DifferentialCase {
        name: "struct_and_use_with_contract_kernel",
        ruttl_kernel: r#"
            use std::cmp::max;

            #[derive(Debug, Clone, Copy, PartialEq, Eq)]
            pub struct Pair {
                pub left: i64,
                pub right: i64,
            }

            impl Pair {
                pub fn new(left: i64, right: i64) -> Self {
                    Self { left, right }
                }

                pub fn larger(&self) -> i64 {
                    max(self.left, self.right)
                }
            }

            #[requires(a.len() == b.len())]
            pub fn dot_with_bias(a: &[i64], b: &[i64], bias: i64) -> i64 {
                let mut acc: i64 = bias;
                for i in 0..a.len() {
                    acc += a[i] * b[i];
                }
                return acc;
            }
        "#,
        harness_main: r#"
            fn main() {
                let p = Pair::new(7, 19);
                let a = [1i64, 2, 3, 4, 5];
                let b = [5i64, 4, 3, 2, 1];
                println!("{} {}", p.larger(), dot_with_bias(&a, &b, p.larger()));
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "trait_and_impl_passthrough",
        ruttl_kernel: r#"
            pub trait Accumulate {
                fn combine(&self, extra: i64) -> i64;
            }

            pub struct Counter {
                pub base: i64,
            }

            impl Accumulate for Counter {
                fn combine(&self, extra: i64) -> i64 {
                    self.base + extra
                }
            }

            pub fn double_val(x: i64) -> i64 {
                return x * 2;
            }
        "#,
        harness_main: r#"
            fn main() {
                let c = Counter { base: 10 };
                println!("{}", c.combine(double_val(16)));
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "generic_fn_and_where_clause",
        ruttl_kernel: r#"
            pub fn id<T>(x: T) -> T {
                x
            }

            pub fn first_ref<'a, T>(a: &'a T, b: &'a T) -> &'a T
            where
                T: Copy,
            {
                a
            }
        "#,
        harness_main: r#"
            fn main() {
                let v = id(42i64);
                let s = id("ruttl");
                let a = 10i64;
                let b = 20i64;
                println!("{} {} {}", v, s, first_ref(&a, &b));
            }
        "#,
        expected_failure: None,
    },
    DifferentialCase {
        name: "extern_c_fn_abi",
        ruttl_kernel: r#"
            pub extern "C" fn c_add(a: i64, b: i64) -> i64 {
                return a + b;
            }
        "#,
        harness_main: r#"
            fn main() {
                let f: extern "C" fn(i64, i64) -> i64 = c_add;
                println!("{}", f(19, 23));
            }
        "#,
        expected_failure: None,
    },
    // --- Known frontend/emitter xfail probes ---
    DifferentialCase {
        name: "radix_integer_literals",
        ruttl_kernel: r#"
            #[total]
            pub fn radix_sum() -> i64 {
                let hex_val: i64 = 0xFF;
                let bin_val: i64 = 0b1010;
                let oct_val: i64 = 0o77;
                return hex_val + bin_val + oct_val;
            }
        "#,
        harness_main: r#"
            fn main() {
                println!("{}", radix_sum());
            }
        "#,
        expected_failure: Some(
            "ruttl-frontend lexer does not parse 0x/0b/0o radix literals and compiles them to 0",
        ),
    },
    DifferentialCase {
        name: "immutable_ref_param",
        ruttl_kernel: r#"
            #[total]
            pub fn add_one_ref(x: &i64) -> i64 {
                return x + 1;
            }
        "#,
        harness_main: r#"
            fn main() {
                let v: i64 = 41;
                println!("{}", add_one_ref(&v));
            }
        "#,
        expected_failure: Some(
            "ruttl-frontend drops &i64 scalar reference parameter type to i64",
        ),
    },
    DifferentialCase {
        name: "mutable_ref_param",
        ruttl_kernel: r#"
            #[total]
            pub fn bump_mut_ref(x: &mut i64, delta: i64) {
                *x += delta;
            }
        "#,
        harness_main: r#"
            fn main() {
                let mut v: i64 = 32;
                bump_mut_ref(&mut v, 10);
                println!("{}", v);
            }
        "#,
        expected_failure: Some(
            "ruttl-frontend drops &mut i64 scalar references to i64 and does not support deref assignment",
        ),
    },
    DifferentialCase {
        name: "no_mangle_attribute",
        ruttl_kernel: r#"
            #[no_mangle]
            #[total]
            pub fn ruttl_probe_no_mangle(x: i64) -> i64 {
                return x + 1;
            }
        "#,
        harness_main: r#"
            extern "Rust" {
                #[link_name = "ruttl_probe_no_mangle"]
                fn call_unmangled(x: i64) -> i64;
            }
            fn main() {
                let out = unsafe { call_unmangled(41) };
                println!("{}", out);
            }
        "#,
        expected_failure: Some(
            "ruttl-frontend skips unknown standard attributes including #[no_mangle] instead of preserving them",
        ),
    },
];
