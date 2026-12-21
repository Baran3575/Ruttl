# Ruttl Architecture & Roadmap to 10x Runtime Performance

This document outlines Ruttl's compiler/runtime architecture and the phased technical roadmap toward **10x runtime performance** over idiomatic baseline Rust while preserving memory safety and Rust ecosystem compatibility.

## 1. End-to-End Compilation Pipeline

```text
  .ruttl / .rs source
          │
          ▼
  ┌───────────────────┐
  │  ruttl-frontend   │  Lexer, Pratt/recursive-descent parser, #[requires]/#[ensures]/#[total]
  └─────────┬─────────┘
            ▼
  ┌───────────────────┐
  │    ruttl-mir      │  Formal MIR lowering (explicit BoundsCheck ops)
  │                   │  Passes: Algebraic Simplification -> Contract BCE -> SIMD Planning -> DCE
  └─────────┬─────────┘
            ▼
  ┌───────────────────┐
  │  ruttl-verifier   │  Independent abstract-interpretation & relational soundness check
  │                   │  Verifies: every eliminated BoundsCheck & unchecked access is proven safe
  └─────────┬─────────┘
            ▼
  ┌───────────────────┐
  │   ruttl-codegen   │  Verified Rust emitter (get_unchecked only where proven) + rustc backend
  └─────────┬─────────┘
            ▼
     Native binary / rlib  +  ruttl-runtime (BumpArena, SlabPool, SIMD kernels)
```

## 2. Where the 10x Runtime Speedup Comes From

Closing the gap to 10x over idiomatic Rust requires attacking **four orthogonal bottlenecks** simultaneously:

1. **Contract-Proven Bounds-Check Elimination (1.3x–3x on slice/stencil kernels)**
   - Standard Rust inserts panic branches on `slice[i]` whenever LLVM cannot prove `i < slice.len()` across function boundaries or multi-slice loops.
   - Ruttl's `#[requires(a.len() == b.len())]` and `#[requires(idx < buf.len())]` contracts give the MIR optimizer relational length proofs that eliminate all inner-loop panic branches.
   - Eliminating panic branches also unlocks auto-vectorization and instruction scheduling that panic edges otherwise block.

2. **Verified SIMD / Vectorization & Loop Transformations (2x–6x on numeric & buffer kernels)**
   - `ruttl-mir`'s `SimdPlan` pass identifies countable, bounds-check-free reduction and map loops (`DotProduct`, `SumReduction`, `XorFold`, `ElementwiseMap`).
   - `ruttl-runtime::simd` provides 4-way/8-way unrolled, bounds-free kernels (`dot_product_f64`, `axpy_f64`, `sum_i64`, `xor_fold_bytes`, `stencil_3pt_f64`) that break dependency chains and exploit AVX2/AVX-512/NEON execution ports.
   - Future Loop 2 work: explicit `std::arch` AVX2/AVX-512 intrinsics, loop tiling/fusion, and direct MIR-to-SIMD lowering in `ruttl-codegen`.

3. **Data-Oriented Memory & Mimalloc-Inspired Allocation (3x–15x on allocation-heavy workloads)**
   - Idiomatic Rust frequently allocates short-lived `Vec`s and `Box`es through the global allocator.
   - `ruttl-runtime::allocator` provides cache-line-aligned (64B) `BumpArena` (O(1) pointer-bump allocation and O(1) `reset()` without OS syscalls) and `SlabPool<T>` (O(1) free-list reuse).
   - Future Loop 2 work: thread-local segmented mimalloc-style small-object slabs and escape-analysis-driven arena promotion in `ruttl-mir`.

4. **Compile-Speed & Zero-Overhead Incremental Feedback (<100ms incremental edits)**
   - All Ruttl compiler crates are zero-external-dependency Rust with flat, data-oriented AST/MIR representations.
   - `ruttl-codegen` tracks microsecond-resolution phase timings (`parse_us`, `lower_us`, `optimize_us`, `verify_us`, `emit_us`, `rustc_us`) so Loop 5 can continuously drive down compile latency.

## 3. Formal Soundness Guarantee (Trusted Computing Base)

Inspired by `anthropics/rattle`, Ruttl separates **optimization** (`ruttl-mir`) from **verification** (`ruttl-verifier`):

- `ruttl-mir` is an untrusted optimizer: it proposes bounds-check eliminations and SIMD plans.
- `ruttl-verifier` independently reconstructs the relational and interval constraint environment from function contracts and loop headers and checks every `eliminated` `BoundsCheck` and every `checked == false` access.
- If a bug in `ruttl-mir` produces an unsound elimination, `ruttl-verifier` rejects the program before `ruttl-codegen` emits any `unsafe` `get_unchecked` code.

## 4. Upstream Rust Compatibility Strategy

Rather than vendoring the multi-GB `rust-lang/rust` repository, Ruttl pins its target upstream Rust version in `upstream/rust-upstream.toml` and validates semantic equivalence via:
- `scripts/sync-upstream.sh --check`
- `ruttl compat` (differential testing comparing standard `rustc` safe execution against Ruttl-optimized execution)
- `tests/differential_compat.rs`
