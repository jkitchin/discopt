//! Bit-exact replay of the `HFactor` port's Forrest-Tomlin update against HiGHS 1.15.1.
//! Usage: `hfactor_update_replay <basis> <update-spec> <highs-output> [...]` (formats in
//! `lp/hfactor/replay.rs`). Per basis: the pivot rows chosen, every check solve after
//! every update, and the U/UR/eta arrays after the last update, compared bit for bit.
//! Exits non-zero on any difference or if nothing was compared (CLAUDE.md section 6).

use discopt_core::lp::hfactor::replay::{
    compare_after_updates, factor, parse_basis, parse_update_output, parse_update_spec,
    run_update_spec,
};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 || !(args.len() - 1).is_multiple_of(3) {
        eprintln!("usage: hfactor_update_replay <basis> <spec> <out> [...]");
        return ExitCode::from(2);
    }
    let (mut steps, mut checks, mut values, mut bad) = (0usize, 0usize, 0usize, 0usize);
    for t in args[1..].chunks(3) {
        let a = parse_basis(&std::fs::read_to_string(&t[0]).expect("basis"));
        let (mut f, _, def) = factor(&a);
        assert_eq!(def, 0, "{}: rank deficient", t[0]);
        let spec = parse_update_spec(&std::fs::read_to_string(&t[1]).expect("spec"));
        let (theirs, dump) = parse_update_output(&std::fs::read_to_string(&t[2]).expect("out"));
        let ours = run_update_spec(&mut f, &spec);
        let mut here = 0;
        if ours.rows != theirs.rows {
            let k = ours.rows.iter().zip(&theirs.rows).position(|(a, b)| a != b);
            println!("  DIFF {}: pivot rows first differ at step {k:?}", t[0]);
            here += 1;
        }
        for (k, (o, h)) in ours.checks.iter().zip(&theirs.checks).enumerate() {
            if o != h {
                if here < 3 {
                    println!("  DIFF {}: check {k} (step {})", t[0], k / 12);
                }
                here += 1;
            }
        }
        let c = compare_after_updates(&f, &dump);
        for mm in &c.mismatches {
            println!("  DIFF {}: {mm}", t[0]);
        }
        here += c.mismatches.len();
        steps += ours.rows.len();
        checks += ours.checks.len().min(theirs.checks.len());
        values += c.compared;
        bad += here;
    }
    eprintln!(
        "updates: {steps}; check solves: {checks}; arrays values: {values}; differing: {bad}"
    );
    if steps == 0 || values == 0 || bad > 0 {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
