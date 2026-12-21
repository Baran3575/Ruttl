use std::hint::black_box;
use std::time::Instant;

use ruttl_codegen::{compile_source, CompileOptions};
use ruttl_runtime::{axpy_f64, dot_product_f64, stencil_3pt_f64, xor_fold_bytes, BumpArena};

#[derive(Debug, Clone)]
pub struct RuntimeBenchResult {
    pub name: String,
    pub category: String,
    pub baseline_ns_per_iter: f64,
    pub ruttl_ns_per_iter: f64,
    pub speedup: f64,
    pub verified_equal: bool,
}

#[derive(Debug, Clone)]
pub struct CompileBenchResult {
    pub name: String,
    pub parse_us: u128,
    pub lower_us: u128,
    pub optimize_us: u128,
    pub verify_us: u128,
    pub emit_us: u128,
    pub total_us: u128,
    pub bounds_checks_eliminated: usize,
}

#[derive(Debug, Clone)]
pub struct BenchSuiteReport {
    pub iterations: usize,
    pub runtime_benchmarks: Vec<RuntimeBenchResult>,
    pub compile_benchmarks: Vec<CompileBenchResult>,
    pub geometric_mean_speedup: f64,
}

impl BenchSuiteReport {
    pub fn to_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Ruttl Benchmark Suite (iterations = {})\n",
            self.iterations
        ));
        out.push_str("========================================================================================\n");
        out.push_str(&format!(
            "{:<22} {:<16} {:>14} {:>14} {:>10} {:>8}\n",
            "Benchmark", "Category", "Baseline (ns)", "Ruttl (ns)", "Speedup", "Match"
        ));
        out.push_str("----------------------------------------------------------------------------------------\n");
        for r in &self.runtime_benchmarks {
            out.push_str(&format!(
                "{:<22} {:<16} {:>14.1} {:>14.1} {:>9.2}x {:>8}\n",
                r.name,
                r.category,
                r.baseline_ns_per_iter,
                r.ruttl_ns_per_iter,
                r.speedup,
                if r.verified_equal { "ok" } else { "DIFF" }
            ));
        }
        out.push_str("----------------------------------------------------------------------------------------\n");
        out.push_str(&format!(
            "Geometric mean runtime speedup: {:.2}x (target: 10.00x)\n\n",
            self.geometric_mean_speedup
        ));

        out.push_str("Compile-Speed Benchmarks (Frontend + MIR + BCE + Verifier + Emit)\n");
        out.push_str("----------------------------------------------------------------------------------------\n");
        out.push_str(&format!(
            "{:<22} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10} {:>6}\n",
            "Kernel", "Parse", "Lower", "Opt", "Verify", "Emit", "Total(us)", "BCE"
        ));
        for c in &self.compile_benchmarks {
            out.push_str(&format!(
                "{:<22} {:>9} {:>9} {:>9} {:>9} {:>9} {:>10} {:>6}\n",
                c.name,
                c.parse_us,
                c.lower_us,
                c.optimize_us,
                c.verify_us,
                c.emit_us,
                c.total_us,
                c.bounds_checks_eliminated
            ));
        }
        out
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"iterations\": {},\n", self.iterations));
        out.push_str(&format!(
            "  \"geometric_mean_speedup\": {:.4},\n",
            self.geometric_mean_speedup
        ));
        out.push_str("  \"runtime_benchmarks\": [\n");
        for (idx, r) in self.runtime_benchmarks.iter().enumerate() {
            let comma = if idx + 1 < self.runtime_benchmarks.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "    {{\"name\": \"{}\", \"category\": \"{}\", \"baseline_ns\": {:.2}, \"ruttl_ns\": {:.2}, \"speedup\": {:.4}, \"verified_equal\": {}}}{comma}\n",
                r.name,
                r.category,
                r.baseline_ns_per_iter,
                r.ruttl_ns_per_iter,
                r.speedup,
                r.verified_equal
            ));
        }
        out.push_str("  ],\n");
        out.push_str("  \"compile_benchmarks\": [\n");
        for (idx, c) in self.compile_benchmarks.iter().enumerate() {
            let comma = if idx + 1 < self.compile_benchmarks.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "    {{\"name\": \"{}\", \"parse_us\": {}, \"lower_us\": {}, \"optimize_us\": {}, \"verify_us\": {}, \"emit_us\": {}, \"total_us\": {}, \"bounds_checks_eliminated\": {}}}{comma}\n",
                c.name,
                c.parse_us,
                c.lower_us,
                c.optimize_us,
                c.verify_us,
                c.emit_us,
                c.total_us,
                c.bounds_checks_eliminated
            ));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }
}

/// Runs the complete runtime and compile-speed benchmark suite.
pub fn run_suite(iterations: usize) -> BenchSuiteReport {
    let iters = iterations.max(1);
    let runtime_benchmarks = vec![
        bench_stencil_3pt(iters),
        bench_dot_product(iters),
        bench_axpy(iters),
        bench_xor_fold(iters),
        bench_arena_allocation(iters),
    ];

    let log_sum: f64 = runtime_benchmarks
        .iter()
        .map(|r| r.speedup.max(1e-6).ln())
        .sum();
    let geometric_mean_speedup = (log_sum / runtime_benchmarks.len() as f64).exp();

    let compile_benchmarks = vec![
        bench_compile_kernel("dot_product", SAMPLE_DOT_KERNEL),
        bench_compile_kernel("stencil_3pt", SAMPLE_STENCIL_KERNEL),
    ];

    BenchSuiteReport {
        iterations: iters,
        runtime_benchmarks,
        compile_benchmarks,
        geometric_mean_speedup,
    }
}

fn bench_stencil_3pt(iterations: usize) -> RuntimeBenchResult {
    let n = 4096usize;
    let input: Vec<f64> = (0..n).map(|i| (i as f64 * 0.125).sin()).collect();
    let mut out_base = vec![0.0f64; n];
    let mut out_ruttl = vec![0.0f64; n];

    let t0 = Instant::now();
    for _ in 0..iterations {
        let inp = black_box(&input);
        let out = black_box(&mut out_base);
        for i in 1..inp.len() - 1 {
            out[i] = 0.25 * inp[i - 1] + 0.5 * inp[i] + 0.25 * inp[i + 1];
        }
    }
    let base_ns = t0.elapsed().as_nanos() as f64 / iterations as f64;

    let t1 = Instant::now();
    for _ in 0..iterations {
        stencil_3pt_f64(black_box(&input), black_box(&mut out_ruttl));
    }
    let ruttl_ns = t1.elapsed().as_nanos() as f64 / iterations as f64;

    let verified_equal = out_base
        .iter()
        .zip(&out_ruttl)
        .all(|(a, b)| (a - b).abs() < 1e-12);

    RuntimeBenchResult {
        name: "stencil_3pt_f64".to_string(),
        category: "bounds-check".to_string(),
        baseline_ns_per_iter: base_ns,
        ruttl_ns_per_iter: ruttl_ns,
        speedup: base_ns / ruttl_ns.max(1.0),
        verified_equal,
    }
}

fn bench_dot_product(iterations: usize) -> RuntimeBenchResult {
    let n = 4096usize;
    let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01 + 1.0).collect();
    let b: Vec<f64> = (0..n).map(|i| ((n - i) as f64) * 0.01 + 0.5).collect();

    let mut acc_base = 0.0f64;
    let t0 = Instant::now();
    for _ in 0..iterations {
        let sa = black_box(&a);
        let sb = black_box(&b);
        let mut s = 0.0f64;
        for i in 0..sa.len() {
            s += sa[i] * sb[i];
        }
        acc_base = black_box(s);
    }
    let base_ns = t0.elapsed().as_nanos() as f64 / iterations as f64;

    let mut acc_ruttl = 0.0f64;
    let t1 = Instant::now();
    for _ in 0..iterations {
        acc_ruttl = black_box(dot_product_f64(black_box(&a), black_box(&b)));
    }
    let ruttl_ns = t1.elapsed().as_nanos() as f64 / iterations as f64;

    let verified_equal = (acc_base - acc_ruttl).abs() <= 1e-6 * acc_base.abs().max(1.0);

    RuntimeBenchResult {
        name: "dot_product_f64".to_string(),
        category: "numeric-simd".to_string(),
        baseline_ns_per_iter: base_ns,
        ruttl_ns_per_iter: ruttl_ns,
        speedup: base_ns / ruttl_ns.max(1.0),
        verified_equal,
    }
}

fn bench_axpy(iterations: usize) -> RuntimeBenchResult {
    let n = 4096usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.001).collect();
    let mut y_base = vec![1.0f64; n];
    let mut y_ruttl = vec![1.0f64; n];
    let alpha = 2.5f64;

    let t0 = Instant::now();
    for _ in 0..iterations {
        let sx = black_box(&x);
        let sy = black_box(&mut y_base);
        for i in 0..sx.len() {
            sy[i] += alpha * sx[i];
        }
    }
    let base_ns = t0.elapsed().as_nanos() as f64 / iterations as f64;

    let t1 = Instant::now();
    for _ in 0..iterations {
        axpy_f64(black_box(alpha), black_box(&x), black_box(&mut y_ruttl));
    }
    let ruttl_ns = t1.elapsed().as_nanos() as f64 / iterations as f64;

    let verified_equal = y_base
        .iter()
        .zip(&y_ruttl)
        .all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.0));

    RuntimeBenchResult {
        name: "axpy_f64".to_string(),
        category: "numeric-simd".to_string(),
        baseline_ns_per_iter: base_ns,
        ruttl_ns_per_iter: ruttl_ns,
        speedup: base_ns / ruttl_ns.max(1.0),
        verified_equal,
    }
}

#[allow(clippy::needless_range_loop)]
fn bench_xor_fold(iterations: usize) -> RuntimeBenchResult {
    let n = 16 * 1024usize;
    let buf: Vec<u8> = (0..n).map(|i| ((i * 31 + 17) & 0xff) as u8).collect();

    let mut base_out = 0u64;
    let t0 = Instant::now();
    for _ in 0..iterations {
        let b = black_box(&buf);
        let mut acc = 0u64;
        for i in 0..b.len() {
            acc ^= (b[i] as u64) << ((i & 7) * 8);
        }
        base_out = black_box(acc);
    }
    let base_ns = t0.elapsed().as_nanos() as f64 / iterations as f64;

    let mut ruttl_out = 0u64;
    let t1 = Instant::now();
    for _ in 0..iterations {
        ruttl_out = black_box(xor_fold_bytes(black_box(&buf)));
    }
    let ruttl_ns = t1.elapsed().as_nanos() as f64 / iterations as f64;

    RuntimeBenchResult {
        name: "xor_fold_bytes".to_string(),
        category: "buffer-scan".to_string(),
        baseline_ns_per_iter: base_ns,
        ruttl_ns_per_iter: ruttl_ns,
        speedup: base_ns / ruttl_ns.max(1.0),
        verified_equal: base_out == ruttl_out,
    }
}

fn bench_arena_allocation(iterations: usize) -> RuntimeBenchResult {
    let allocs_per_iter = 64usize;
    let elem_count = 32usize;

    let mut base_sum = 0u64;
    let t0 = Instant::now();
    for _ in 0..iterations {
        let mut s = 0u64;
        for k in 0..allocs_per_iter {
            let v = vec![k as u64; elem_count];
            s = s.wrapping_add(black_box(&v)[0]);
        }
        base_sum = black_box(s);
    }
    let base_ns = t0.elapsed().as_nanos() as f64 / iterations as f64;

    let mut arena = BumpArena::with_page_size(64 * 1024);
    let mut ruttl_sum = 0u64;
    let t1 = Instant::now();
    for _ in 0..iterations {
        arena.reset();
        let mut s = 0u64;
        for k in 0..allocs_per_iter {
            let slice = arena.alloc_slice_fill(elem_count, k as u64);
            s = s.wrapping_add(black_box(slice)[0]);
        }
        ruttl_sum = black_box(s);
    }
    let ruttl_ns = t1.elapsed().as_nanos() as f64 / iterations as f64;

    RuntimeBenchResult {
        name: "arena_alloc_64x32".to_string(),
        category: "allocator".to_string(),
        baseline_ns_per_iter: base_ns,
        ruttl_ns_per_iter: ruttl_ns,
        speedup: base_ns / ruttl_ns.max(1.0),
        verified_equal: base_sum == ruttl_sum,
    }
}

fn bench_compile_kernel(name: &str, src: &str) -> CompileBenchResult {
    let opts = CompileOptions {
        opt_level: 3,
        verify: true,
        output_path: None,
        use_unchecked: true,
        ..CompileOptions::default()
    };
    let artifact = compile_source(src, &opts).expect("benchmark kernel must compile cleanly");
    CompileBenchResult {
        name: name.to_string(),
        parse_us: artifact.timings.parse_us,
        lower_us: artifact.timings.lower_us,
        optimize_us: artifact.timings.optimize_us,
        verify_us: artifact.timings.verify_us,
        emit_us: artifact.timings.emit_us,
        total_us: artifact.timings.total_us,
        bounds_checks_eliminated: artifact.opt_stats.bounds_checks_eliminated,
    }
}

const SAMPLE_DOT_KERNEL: &str = r#"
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

const SAMPLE_STENCIL_KERNEL: &str = r#"
#[requires(input.len() == output.len())]
#[total]
pub fn scale_copy(input: &[i64], output: &mut [i64], factor: i64) {
    for i in 0..input.len() {
        output[i] = input[i] * factor;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_benchmark_suite_verifies_all_outputs() {
        let report = run_suite(5);
        assert_eq!(report.runtime_benchmarks.len(), 5);
        for b in &report.runtime_benchmarks {
            assert!(b.verified_equal, "benchmark {} mismatched baseline", b.name);
        }
        assert!(report.to_json().contains("geometric_mean_speedup"));
    }
}
