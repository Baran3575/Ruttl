# Ruttl

**Ruttl** is a Rust-compatible language fork, formally verified optimizing compiler, and high-performance runtime workspace targeting **10x runtime performance** over standard idiomatic Rust (`rustc -O`), inspired by [`anthropics/rattle`](https://github.com/anthropics/rattle) (Apache-2.0) and tracking [`rust-lang/rust`](https://github.com/rust-lang/rust).

## Vision

Ruttl combines Rust's memory safety and syntax compatibility with **verification-driven zero-cost abstractions**:

- **Contract-Backed Safety**: Rust-compatible contract attributes (`#[requires(...)]`, `#[ensures(...)]`, `#[total]`) allow callers to prove preconditions statically so the compiler eliminates runtime bounds checks and panic branches.
- **Formalized MIR & Verified Optimizations**: Every optimization pass (bounds-check elimination, algebraic simplification, SIMD vectorization planning, dead code elimination) operates on a formal MIR and is independently re-verified for soundness by `ruttl-verifier`.
- **High-Performance Runtime**: Mimalloc-inspired cache-line-aligned slab/bump arenas (`BumpArena`, `SlabPool`), verified unchecked collections (`RuttlVec` + `VerifiedIndex`), and bounds-free SIMD-friendly numeric/buffer kernels.
- **Fast Incremental Tooling**: Zero-external-dependency compiler crates engineered for sub-millisecond frontend/verification latency and <100ms incremental edit cycles.

## Workspace Architecture

```text
Ruttl/
├── crates/
│   ├── ruttl-frontend/   # Rust-compatible lexer, parser, diagnostics, and #[requires]/#[ensures]/#[total] AST
│   ├── ruttl-mir/        # Formalized MIR, AST lowering, BCE, algebraic simplification, SIMD planning, DCE
│   ├── ruttl-verifier/   # Static abstract-interpretation verifier & optimization soundness checker
│   ├── ruttl-runtime/    # BumpArena, SlabPool, RuttlVec/VerifiedIndex, and SIMD numeric/buffer kernels
│   ├── ruttl-codegen/    # Verified Rust code emitter & rustc backend driver with per-phase timings
│   └── ruttl-cli/        # `ruttl` CLI (`check`, `verify`, `build`, `bench`, `compat`)
├── benchmarks/           # Baseline Rust vs Ruttl runtime & compile-speed benchmark harness + .ruttl kernels
├── tests/                # Differential Rust compatibility, verifier soundness, and property/fuzz test suites
├── upstream/             # Pinned upstream rust-lang/rust target version metadata (no multi-GB vendor tree)
├── scripts/              # Upstream sync & verification scripts (`sync-upstream.sh`)
└── docs/
    ├── ARCHITECTURE.md   # Technical roadmap to 10x runtime performance
    └── LOOPS.md          # Entrypoints, target crates, commands, and metrics for the 5 Stitch Loops
```

## Quickstart

### Build & Test

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### CLI Usage

```bash
# Parse and lower a Ruttl kernel to MIR
cargo run -p ruttl-cli -- check benchmarks/kernels/dot_product.ruttl

# Verify contracts and optimization soundness (text or JSON)
cargo run -p ruttl-cli -- verify benchmarks/kernels/dot_product.ruttl
cargo run -p ruttl-cli -- verify benchmarks/kernels/dot_product.ruttl --json

# Build and inspect emitted MIR or verified Rust
cargo run -p ruttl-cli -- build benchmarks/kernels/dot_product.ruttl --emit-mir
cargo run -p ruttl-cli -- build benchmarks/kernels/dot_product.ruttl --emit-rust

# Run differential compatibility checks against standard rustc
cargo run -p ruttl-cli -- compat

# Run baseline Rust vs Ruttl-optimized benchmarks
cargo run --release -p ruttl-cli -- bench --iterations 500
cargo run --release -p ruttl-cli -- bench --iterations 500 --json
```

### Upstream Rust Tracking

```bash
./scripts/sync-upstream.sh --status
./scripts/sync-upstream.sh --check
```

## Documentation & Attribution

- Technical Roadmap: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- 5-Loop Engineering Playbook: [`docs/LOOPS.md`](docs/LOOPS.md)
- License & Attribution: [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)
