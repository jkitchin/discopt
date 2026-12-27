//! Bit-exact replay of discopt's `HFactor` port against HiGHS 1.15.1, and its build
//! time. Usage: `hfactor_replay <reps> <basis.txt> <highs.dump> [<basis> <dump> ...]`
//! (dumps from the C++ harness, `lp/hfactor/replay.rs` documents both formats). One
//! line per pair: values compared, mismatches (the first per array), build median/min
//! ms over `reps` fresh builds. Exits non-zero on any mismatch or if nothing was
//! compared (CLAUDE.md section 6).

use discopt_core::clock::Instant;
use discopt_core::lp::hfactor::replay::{compare, factor, parse_basis, parse_dump};
use discopt_core::lp::hfactor::{HFactor, DEFAULT_PIVOT_THRESHOLD, DEFAULT_PIVOT_TOLERANCE};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 || !(args.len() - 2).is_multiple_of(2) {
        eprintln!("usage: hfactor_replay <reps> <basis> <dump> [<basis> <dump> ...]");
        return ExitCode::from(2);
    }
    let reps: usize = args[1].parse().expect("reps");
    let (mut compared, mut bad) = (0usize, 0usize);
    println!("basis\tm\tcompared\tmismatches\tbuild_med_ms\tbuild_min_ms");
    for pair in args[2..].chunks(2) {
        let a = parse_basis(&std::fs::read_to_string(&pair[0]).expect("basis"));
        let dump = parse_dump(&std::fs::read_to_string(&pair[1]).expect("dump"));
        let (f, basic, def) = factor(&a);
        let c = compare(&f, &basic, def, &dump);
        // Time `build` the way the HiGHS bench does: one setup, `reps` builds.
        let mut f2 = HFactor::setup(
            &a,
            a.num_row,
            DEFAULT_PIVOT_THRESHOLD,
            DEFAULT_PIVOT_TOLERANCE,
        );
        let mut t = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut b: Vec<i32> = (0..a.num_row).collect();
            let s = Instant::now();
            f2.build(&a, &mut b);
            t.push(s.elapsed().as_secs_f64() * 1e3);
        }
        t.sort_by(f64::total_cmp);
        let name = pair[0].rsplit('/').next().unwrap_or(&pair[0]);
        println!(
            "{name}\t{}\t{}\t{}\t{:.3}\t{:.3}",
            a.num_row,
            c.compared,
            c.mismatches.len(),
            t[t.len() / 2],
            t[0]
        );
        for mm in &c.mismatches {
            println!("  MISMATCH {mm}");
        }
        compared += c.compared;
        bad += c.mismatches.len();
    }
    eprintln!("values compared: {compared}; mismatches: {bad}");
    if compared == 0 || bad > 0 {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
