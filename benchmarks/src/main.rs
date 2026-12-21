use ruttl_benchmarks::run_suite;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut json = false;
    let mut iterations = 200usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--iterations" => {
                if let Some(val) = args.get(i + 1) {
                    iterations = val.parse().unwrap_or(200);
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
}
