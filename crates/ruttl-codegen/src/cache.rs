//! Content-addressed build artifact cache for `ruttl-codegen`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::UNIX_EPOCH;

use crate::driver::CrateType;
use crate::sha256::{sha256_hex, Sha256};

const CACHE_SCHEMA_VERSION: &str = "ruttl-artifact-cache-v1";
const RUSTC_VERSION_FILE: &str = "rustc-version.v1";

static RUSTC_VERSION_CACHE: OnceLock<String> = OnceLock::new();
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Inputs that uniquely determine a compiled `rustc` output artifact.
#[derive(Debug, Clone, Copy)]
pub struct CacheKeyInput<'a> {
    pub emitted_rust: &'a str,
    pub crate_name: &'a str,
    pub crate_type: CrateType,
    pub opt_level: u8,
    pub target_cpu: Option<&'a str>,
    pub ruttl_version: &'a str,
    pub rustc_version: &'a str,
}

/// Computes a deterministic 64-hex-character SHA-256 cache key.
pub fn compute_cache_key(input: &CacheKeyInput<'_>) -> String {
    let mut hasher = Sha256::new();
    hasher.update_len_prefixed(CACHE_SCHEMA_VERSION.as_bytes());
    hasher.update_len_prefixed(input.ruttl_version.as_bytes());
    hasher.update_len_prefixed(input.rustc_version.as_bytes());
    let ct = match input.crate_type {
        CrateType::Bin => "bin",
        CrateType::Lib => "lib",
    };
    hasher.update_len_prefixed(ct.as_bytes());
    hasher.update_len_prefixed(input.crate_name.as_bytes());
    hasher.update_len_prefixed(&[input.opt_level.min(3)]);
    let cpu = input.target_cpu.filter(|s| !s.is_empty()).unwrap_or("");
    hasher.update_len_prefixed(cpu.as_bytes());
    hasher.update_len_prefixed(input.emitted_rust.as_bytes());
    hasher.finalize_hex()
}

/// Returns the default local cache directory for compiled artifacts.
pub fn default_cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("RUTTL_CACHE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("ruttl");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home).join(".cache").join("ruttl");
        }
    }
    #[cfg(windows)]
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        if !local.is_empty() {
            return PathBuf::from(local).join("ruttl").join("cache");
        }
    }
    std::env::temp_dir().join("ruttl-cache")
}

/// Returns the cached `rustc -vV` version string for the current process.
///
/// The result is cached once per process in a `OnceLock` so repeated in-process
/// compilations do not spawn additional `rustc` probes. When `cache_dir` is
/// provided, the probe result is also memoized on disk keyed by a fingerprint
/// of the active `rustc` executable and rustup/toolchain configuration so warm
/// CLI invocations avoid spawning `rustc -vV` while invalidating immediately if
/// the toolchain changes.
pub fn rustc_version_string(cache_dir: Option<&Path>) -> Result<String, String> {
    if let Some(cached) = RUSTC_VERSION_CACHE.get() {
        return Ok(cached.clone());
    }

    let fingerprint = compute_toolchain_fingerprint();
    if let Some(dir) = cache_dir {
        if let Some(version) = read_cached_rustc_version(dir, &fingerprint) {
            let _ = RUSTC_VERSION_CACHE.set(version.clone());
            return Ok(version);
        }
    }

    let version = probe_rustc_version()?;
    if let Some(dir) = cache_dir {
        let _ = write_cached_rustc_version(dir, &fingerprint, &version);
    }
    let _ = RUSTC_VERSION_CACHE.set(version.clone());
    Ok(version)
}

fn probe_rustc_version() -> Result<String, String> {
    let output = Command::new("rustc")
        .arg("-vV")
        .output()
        .map_err(|e| format!("failed to spawn `rustc -vV`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("`rustc -vV` failed:\n{stderr}"));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn compute_toolchain_fingerprint() -> String {
    let mut hasher = Sha256::new();
    hasher.update_len_prefixed(b"rustc-toolchain-fp-v1");

    let path_env = std::env::var_os("PATH").unwrap_or_default();
    hasher.update_len_prefixed(path_env.to_string_lossy().as_bytes());

    let rustup_toolchain = std::env::var_os("RUSTUP_TOOLCHAIN").unwrap_or_default();
    hasher.update_len_prefixed(rustup_toolchain.to_string_lossy().as_bytes());

    let rustup_home = std::env::var_os("RUSTUP_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".rustup"))
        });

    if let Some(rustc_path) = find_executable_in_path("rustc", &path_env) {
        hash_path_metadata(&mut hasher, &rustc_path);
        if let Ok(canon) = fs::canonicalize(&rustc_path) {
            hash_path_metadata(&mut hasher, &canon);
        }
    }

    if let Some(ref rh) = rustup_home {
        let settings_path = rh.join("settings.toml");
        hash_path_metadata(&mut hasher, &settings_path);

        let active_tc = if !rustup_toolchain.is_empty() {
            Some(rustup_toolchain.to_string_lossy().into_owned())
        } else {
            parse_default_toolchain(&settings_path)
        };
        if let Some(tc) = active_tc {
            hasher.update_len_prefixed(tc.as_bytes());
            let tc_rustc = rh
                .join("toolchains")
                .join(&tc)
                .join("bin")
                .join(rustc_bin_name());
            hash_path_metadata(&mut hasher, &tc_rustc);
        }
    }

    if let Ok(mut dir) = std::env::current_dir() {
        loop {
            for name in ["rust-toolchain", "rust-toolchain.toml"] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    hash_path_metadata(&mut hasher, &candidate);
                }
            }
            if !dir.pop() {
                break;
            }
        }
    }

    hasher.finalize_hex()
}

fn rustc_bin_name() -> &'static str {
    if cfg!(windows) {
        "rustc.exe"
    } else {
        "rustc"
    }
}

fn find_executable_in_path(name: &str, path_env: &std::ffi::OsStr) -> Option<PathBuf> {
    let bin = if cfg!(windows) && !name.ends_with(".exe") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    for dir in std::env::split_paths(path_env) {
        let candidate = dir.join(&bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn parse_default_toolchain(settings_path: &Path) -> Option<String> {
    let content = fs::read_to_string(settings_path).ok()?;
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("default_toolchain") {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('=') {
                let val = rest.trim().trim_matches('"');
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

fn hash_path_metadata(hasher: &mut Sha256, path: &Path) {
    hasher.update_len_prefixed(path.to_string_lossy().as_bytes());
    if let Ok(meta) = fs::metadata(path) {
        hasher.update_len_prefixed(&meta.len().to_le_bytes());
        if let Ok(modified) = meta.modified() {
            if let Ok(dur) = modified.duration_since(UNIX_EPOCH) {
                hasher.update_len_prefixed(&dur.as_secs().to_le_bytes());
                hasher.update_len_prefixed(&dur.subsec_nanos().to_le_bytes());
            }
        }
    }
}

fn read_cached_rustc_version(cache_dir: &Path, expected_fp: &str) -> Option<String> {
    let path = cache_dir.join(RUSTC_VERSION_FILE);
    let content = fs::read_to_string(&path).ok()?;
    let (first_line, rest) = content.split_once('\n')?;
    let fp = first_line.strip_prefix("fp=")?;
    if fp != expected_fp {
        return None;
    }
    let version = rest.trim();
    if version.is_empty() {
        return None;
    }
    Some(version.to_string())
}

fn write_cached_rustc_version(cache_dir: &Path, fp: &str, version: &str) -> Result<(), String> {
    fs::create_dir_all(cache_dir)
        .map_err(|e| format!("failed to create cache dir '{}': {e}", cache_dir.display()))?;
    let target = cache_dir.join(RUSTC_VERSION_FILE);
    let payload = format!("fp={fp}\n{version}\n");
    write_atomic(&target, payload.as_bytes(), false)
}

/// Content-addressed artifact cache backed by a local directory.
#[derive(Debug, Clone)]
pub struct ArtifactCache {
    root: PathBuf,
}

impl ArtifactCache {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the paths `(artifact_path, meta_path)` for a cache key.
    pub fn entry_paths(&self, key: &str) -> (PathBuf, PathBuf) {
        let prefix = if key.len() >= 2 { &key[..2] } else { "00" };
        let bucket = self.root.join("v1").join(prefix);
        (
            bucket.join(format!("{key}.artifact")),
            bucket.join(format!("{key}.meta")),
        )
    }

    /// Attempts to restore a verified cached artifact to `output_path`.
    ///
    /// Returns `Ok(true)` on a verified cache hit, or `Ok(false)` on a cache
    /// miss or corrupted entry (removing corrupted files so the caller can
    /// rebuild cleanly).
    pub fn lookup_and_restore(
        &self,
        key: &str,
        output_path: &Path,
        crate_type: CrateType,
    ) -> Result<bool, String> {
        let (artifact_path, meta_path) = self.entry_paths(key);
        let Ok(meta_text) = fs::read_to_string(&meta_path) else {
            // If an orphan artifact exists without metadata, remove it.
            let _ = fs::remove_file(&artifact_path);
            return Ok(false);
        };

        let Some((expected_size, expected_sha256)) = parse_meta(&meta_text) else {
            self.remove_entry(&artifact_path, &meta_path);
            return Ok(false);
        };

        let Ok(bytes) = fs::read(&artifact_path) else {
            self.remove_entry(&artifact_path, &meta_path);
            return Ok(false);
        };

        if bytes.is_empty()
            || bytes.len() as u64 != expected_size
            || sha256_hex(&bytes) != expected_sha256
        {
            self.remove_entry(&artifact_path, &meta_path);
            return Ok(false);
        }

        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create output dir: {e}"))?;
            }
        }

        let executable = crate_type == CrateType::Bin;
        write_atomic(output_path, &bytes, executable)?;
        Ok(true)
    }

    /// Stores a freshly compiled artifact into the cache atomically.
    pub fn store(&self, key: &str, artifact_file: &Path) -> Result<(), String> {
        let bytes = fs::read(artifact_file)
            .map_err(|e| format!("failed to read compiled artifact for caching: {e}"))?;
        let digest = sha256_hex(&bytes);
        let (artifact_path, meta_path) = self.entry_paths(key);

        if let Some(bucket) = artifact_path.parent() {
            fs::create_dir_all(bucket).map_err(|e| {
                format!("failed to create cache bucket '{}': {e}", bucket.display())
            })?;
        }

        write_atomic(&artifact_path, &bytes, false)?;
        let meta = format!("size={}\nsha256={}\n", bytes.len(), digest);
        write_atomic(&meta_path, meta.as_bytes(), false)?;
        Ok(())
    }

    fn remove_entry(&self, artifact_path: &Path, meta_path: &Path) {
        let _ = fs::remove_file(artifact_path);
        let _ = fs::remove_file(meta_path);
    }
}

fn parse_meta(text: &str) -> Option<(u64, &str)> {
    let mut size: Option<u64> = None;
    let mut sha: Option<&str> = None;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("size=") {
            size = v.trim().parse::<u64>().ok();
        } else if let Some(v) = line.strip_prefix("sha256=") {
            let trimmed = v.trim();
            if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
                sha = Some(trimmed);
            }
        }
    }
    Some((size?, sha?))
}

/// Writes `bytes` to a unique temp file in `target`'s directory and atomically
/// renames it into place.
pub(crate) fn write_atomic(target: &Path, bytes: &[u8], executable: bool) -> Result<(), String> {
    let tmp_path = unique_sibling_path(target, "ruttl_tmp");
    if let Err(e) = fs::write(&tmp_path, bytes) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to write temporary file '{}': {e}",
            tmp_path.display()
        ));
    }

    if executable {
        set_executable_permissions(&tmp_path)?;
    }

    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to rename '{}' to '{}': {e}",
            tmp_path.display(),
            target.display()
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn set_executable_permissions(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = fs::metadata(path)
        .map_err(|e| format!("failed to read permissions for '{}': {e}", path.display()))?
        .permissions();
    perms.set_mode(perms.mode() | 0o755);
    fs::set_permissions(path, perms).map_err(|e| {
        format!(
            "failed to set executable permissions on '{}': {e}",
            path.display()
        )
    })
}

#[cfg(not(unix))]
fn set_executable_permissions(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Generates a process- and thread-unique sibling path in the same directory as `base`.
pub(crate) fn unique_sibling_path(base: &Path, tag: &str) -> PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = base
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    base.with_file_name(format!(".{file_name}.{tag}.{pid}.{seq}"))
}
