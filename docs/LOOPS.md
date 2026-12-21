# Stitch Loops Playbook for Ruttl

Ruttl is structured so **5 independent Stitch Loops** can continuously improve correctness, runtime performance, reliability, ecosystem compatibility, and compile speed against concrete crates, tests, and structured JSON metrics.

---

## Loop 1: Hypothesis & Mathematical Correctness

- **Objective**: Strengthen formal verification, contract expressiveness, interval/relational abstract domains, termination (`#[total]`) proofs, and optimization soundness checking so zero unsound optimizations can pass.
- **Target Crates & Files**:
  - `crates/ruttl-verifier/src/domain.rs` (abstract interpretation & relational constraints)
  - `crates/ruttl-verifier/src/checker.rs` (contract & soundness verifier)
  - `crates/ruttl-mir/src/ir.rs` (formal MIR semantics)
  - `tests/verifier_soundness.rs`
- **Verification Commands**:
  ```bash
  cargo test -p ruttl-verifier
  cargo test --test verifier_soundness
  cargo run -p ruttl-cli -- verify benchmarks/kernels/dot_product.ruttl --json
  ```
- **Key Metrics**:
  - `verified_unchecked_accesses` (maximize valid proofs)
  - Soundness test pass rate (must stay 100%; all unsound MIR mutations rejected)
  - `verify_us` (keep verification latency sub-millisecond)

---

## Loop 2: Code Optimization

- **Objective**: Drive geometric mean runtime speedup toward **10.0x** over baseline Rust (`rustc -O`) via stronger MIR optimizations (BCE, LICM, loop fusion, SIMD lowering) and faster runtime primitives (AVX2/AVX-512 intrinsics, mimalloc-style slab allocator).
- **Target Crates & Files**:
  - `crates/ruttl-mir/src/optimize.rs`
  - `crates/ruttl-runtime/src/simd.rs`
  - `crates/ruttl-runtime/src/allocator.rs`
  - `crates/ruttl-codegen/src/rust_emit.rs`
  - `benchmarks/src/lib.rs`
- **Verification Commands**:
  ```bash
  cargo test -p ruttl-mir -p ruttl-runtime
  cargo run --release -p ruttl-cli -- bench --iterations 500 --json
  ./benchmarks/run_benchmarks.sh
  ```
- **Key Metrics**:
  - `geometric_mean_speedup` from `ruttl bench --json` (target: `>= 10.0x`)
  - Per-benchmark `speedup` (`stencil_3pt_f64`, `dot_product_f64`, `axpy_f64`, `xor_fold_bytes`, `arena_alloc_64x32`)
  - `verified_equal == true` on every benchmark (no semantic regressions)

---

## Loop 3: Reliability & Stability

- **Objective**: Guarantee panic-freedom on malformed/adversarial inputs, memory safety under allocator stress, and exact numerical/edge-case behavior across all slice lengths and AST shapes.
- **Target Crates & Files**:
  - `tests/reliability_fuzz.rs`
  - `crates/ruttl-frontend/src/lexer.rs` & `parser.rs`
  - `crates/ruttl-runtime/src/allocator.rs`, `vec.rs`, & `simd.rs`
  - `.github/workflows/ci.yml` & `.github/workflows/nightly-safety.yml`
- **Verification Commands**:
  ```bash
  # PR-gating checks (.github/workflows/ci.yml)
  cargo test --test reliability_fuzz
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  cargo test --workspace --release
  cargo +nightly-2026-12-01 miri test -p ruttl-runtime

  # Nightly sanitizer checks (.github/workflows/nightly-safety.yml, run separately)
  RUSTFLAGS="-Z sanitizer=address" RUSTDOCFLAGS="-Z sanitizer=address" ASAN_OPTIONS="detect_leaks=0" \
    cargo +nightly-2026-12-01 test --workspace --target x86_64-unknown-linux-gnu
  RUSTFLAGS="-Z sanitizer=leak" RUSTDOCFLAGS="-Z sanitizer=leak" \
    cargo +nightly-2026-12-01 test --workspace --target x86_64-unknown-linux-gnu
  RUSTFLAGS="-Z sanitizer=thread" RUSTDOCFLAGS="-Z sanitizer=thread" \
    cargo +nightly-2026-12-01 test --workspace -Z build-std --target x86_64-unknown-linux-gnu

  # Nightly time-bounded seeded fuzzing (.github/workflows/nightly-safety.yml)
  RUTTL_FUZZ_SEED=0x5eedcafe RUTTL_FUZZ_SECONDS=30 \
    cargo test --release --test reliability_fuzz -- --ignored --nocapture
  ```
- **Key Metrics**:
  - Zero panics across fuzzing corpus (`fuzz_parser_never_panics_on_malformed_inputs` and nightly seeded targets)
  - Zero clippy warnings with `-D warnings` and `#![deny(unsafe_op_in_unsafe_fn)]`
  - Zero undefined behavior under Miri (`ruttl-runtime`) and zero ASan/LSan/TSan findings
  - 100% pass rate on debug, release (`[profile.release]`), property, and allocator stress tests

---

## Loop 4: Ecosystem Compatibility

- **Objective**: Expand Rust syntax/semantic coverage (generics, structs, traits, slices, iterators, standard attributes) and verify 100% behavioral equivalence against upstream `rust-lang/rust`.
- **Target Crates & Files**:
  - `crates/ruttl-frontend/src/`
  - `crates/ruttl-codegen/src/rust_emit.rs`
  - `tests/differential_compat.rs`
  - `upstream/rust-upstream.toml` & `scripts/sync-upstream.sh`
- **Verification Commands**:
  ```bash
  ./scripts/sync-upstream.sh --check
  cargo test --test differential_compat
  cargo run -p ruttl-cli -- compat --json
  ```
- **Key Metrics**:
  - `passed / total` from `ruttl compat --json` (must remain 100% while growing `total`)
  - Upstream `rust-lang/rust` version tracking status

---

## Loop 5: Compile Speed & Tooling

- **Objective**: Achieve **10x faster debug/check builds** and **<100ms incremental edits**, while improving `ruttl` CLI ergonomics, diagnostics, and incremental caching.
- **Target Crates & Files**:
  - `crates/ruttl-cli/src/main.rs`
  - `crates/ruttl-codegen/src/driver.rs`
  - `crates/ruttl-frontend/src/diagnostics.rs`
  - `benchmarks/src/lib.rs` (`compile_benchmarks`)
- **Verification Commands**:
  ```bash
  cargo run --release -p ruttl-cli -- bench --iterations 100 --json
  cargo run -p ruttl-cli -- build benchmarks/kernels/dot_product.ruttl --opt-level 3
  ```
- **Key Metrics**:
  - `compile_benchmarks[*].total_us` (target: <1,000 us for kernel frontend+MIR+verify+emit)
  - `parse_us`, `lower_us`, `optimize_us`, `verify_us`, `emit_us`
  - Full workspace incremental `cargo check --workspace` latency
