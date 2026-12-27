//! Measurement driver for `lp::simplex::lp_presolve`: the LP relaxation of an MPS
//! file solved cold by the dual (the pure-LP route's first attempt) and through
//! presolve (reduced solve, basis postsolve, warm solve of the original). Prints
//! sizes, pivots, times and both objectives. `SKIP_COLD=1` skips the cold solve.
//!
//! cargo run --release -p discopt-core --example lp_presolve_cleanup -- in.mps
use discopt_core::clock::Instant;
use discopt_core::lp::simplex::lp_presolve::{equality_form, solve_presolved, RowLp};
use discopt_core::lp::simplex::scaled_problem::cold_dual_csc;
use discopt_core::lp::simplex::SimplexOptions;
use discopt_core::mps::read_mps_str;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("read");
    let mm = read_mps_str(&text).expect("parse");
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); mm.num_row];
    for j in 0..mm.num_col {
        for k in mm.a_start[j]..mm.a_start[j + 1] {
            rows[mm.a_index[k]].push((j, mm.a_value[k]));
        }
    }
    let sign = if mm.maximize { -1.0 } else { 1.0 };
    let lp = RowLp {
        n: mm.num_col,
        rows,
        lo: mm.row_lower.clone(),
        up: mm.row_upper.clone(),
        c: mm.col_cost.iter().map(|c| sign * c).collect(),
        l: mm.col_lower.clone(),
        u: mm.col_upper.clone(),
    };
    let name = args[1].rsplit('/').next().unwrap();
    if std::env::var("PRESOLVE_ONLY").is_ok() {
        let t = Instant::now();
        let p = discopt_core::lp::simplex::lp_presolve::presolve(&lp, 1e-9, 100);
        match p {
            Some(p) => println!(
                "{name} | {}x{} -> {}x{} | pre {:.3}s | {:?}",
                lp.rows.len(),
                lp.n,
                p.lp.rows.len(),
                p.lp.n,
                t.elapsed().as_secs_f64(),
                p.stats
            ),
            None => println!(
                "{name} | presolve gave up {:.3}s",
                t.elapsed().as_secs_f64()
            ),
        }
        return;
    }
    let mut opts = SimplexOptions::default();
    discopt_core::lp::simplex::dual::milp_lp_members(&mut opts);
    discopt_core::profile::init_from_env();
    let cold = if std::env::var("SKIP_COLD").is_ok() {
        String::from("skipped")
    } else {
        let (sp, m, n, c, l, u, b) = equality_form(&lp);
        let t = Instant::now();
        match cold_dual_csc(&sp, m, n, &c, &l, &u, &b, &opts) {
            Some(s) => format!(
                "{:?} obj {:.12e} it {} {:.2}s",
                s.status,
                s.obj,
                s.iters,
                t.elapsed().as_secs_f64()
            ),
            None => format!("None {:.2}s", t.elapsed().as_secs_f64()),
        }
    };
    let t = Instant::now();
    let pre = match solve_presolved(&lp, &opts) {
        Some((s, r)) => format!(
            "{}x{} -> {}x{} | {:?} obj {:.12e} | red it {} cleanup it {} basics {} off_bound {} | pre {:.2} red {:.2} post {:.2} clean {:.2} total {:.2}s | {:?}",
            lp.rows.len(),
            lp.n,
            r.reduced.0,
            r.reduced.1,
            s.status,
            s.obj,
            r.reduced_iters,
            r.cleanup_iters,
            r.basics,
            r.off_bound,
            r.secs[0],
            r.secs[1],
            r.secs[2],
            r.secs[3],
            t.elapsed().as_secs_f64(),
            r.stats
        ),
        None => format!("None {:.2}s", t.elapsed().as_secs_f64()),
    };
    if std::env::var("DISCOPT_PROFILE").is_ok() {
        for (k, v) in discopt_core::profile::counter_snapshot() {
            if v > 0 && (k.contains("Prep") || k.contains("DualInf") || k.contains("Entry")) {
                eprintln!("  ctr {k} = {v}");
            }
        }
    }
    println!("{name} | cold {cold} | presolved {pre}");
}
