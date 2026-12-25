//! Bit-exact replay of the `HFactor` port's FTRAN/BTRAN against HiGHS 1.15.1.
//! Usage: `hfactor_solve_replay <basis> <spec> <highs-output> [<basis> <spec> <out> ...]`
//! (formats in `lp/hfactor/replay.rs`). Per basis: cases compared, cases that differ
//! (count, index list, every nonzero's bits, synthetic tick). Exits non-zero on any
//! difference or if nothing was compared (CLAUDE.md section 6).

use discopt_core::lp::hfactor::replay::{
    factor, parse_basis, parse_solve_output, parse_spec, run_spec,
};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 || !(args.len() - 1).is_multiple_of(3) {
        eprintln!("usage: hfactor_solve_replay <basis> <spec> <out> [...]");
        return ExitCode::from(2);
    }
    let (mut cases, mut bad) = (0usize, 0usize);
    for t in args[1..].chunks(3) {
        let a = parse_basis(&std::fs::read_to_string(&t[0]).expect("basis"));
        let (f, _, def) = factor(&a);
        assert_eq!(def, 0, "{}: rank deficient", t[0]);
        let spec = parse_spec(&std::fs::read_to_string(&t[1]).expect("spec"));
        let theirs = parse_solve_output(&std::fs::read_to_string(&t[2]).expect("output"));
        let ours = run_spec(&f, &spec);
        assert_eq!(ours.len(), theirs.len(), "{}: case count", t[0]);
        let mut here = 0;
        for (k, (o, h)) in ours.iter().zip(&theirs).enumerate() {
            if o != h {
                here += 1;
                if here <= 3 {
                    let what = if o.count != h.count {
                        format!("count {} vs {}", o.count, h.count)
                    } else if o.index != h.index {
                        "index list".to_string()
                    } else if o.nonzeros != h.nonzeros {
                        "values".to_string()
                    } else {
                        "tick".to_string()
                    };
                    println!("  DIFF {} case {k} ({:?}): {what}", t[0], spec[k].ftran);
                }
            }
        }
        cases += ours.len();
        bad += here;
    }
    eprintln!("cases compared: {cases}; differing: {bad}");
    if cases == 0 || bad > 0 {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
