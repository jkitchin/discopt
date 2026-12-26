//! `lp_presolve::solve_equality_presolved` on the pure-LP binding's input layout
//! (`[A | I] z = b`, a slack per row: `[0, inf)` for one-sided rows, `[0, up - lo]`
//! for ranges, `[0, 0]` for equations), from an MPS file, against the binding's
//! cold dual. Env: `RED_TOL` sets the reduced solve's tolerance.
use discopt_core::clock::Instant;
use discopt_core::lp::simplex::lp_presolve::solve_equality_presolved;
use discopt_core::lp::simplex::scaled_problem::cold_dual_csc;
use discopt_core::lp::simplex::{SimplexOptions, SparseCols};
use discopt_core::mps::read_mps_str;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mm = read_mps_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let (m, n0) = (mm.num_row, mm.num_col);
    let sign = if mm.maximize { -1.0 } else { 1.0 };
    let mut cols: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut flip = vec![1.0; m];
    let (mut b, mut sl, mut su) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    for i in 0..m {
        let (lo, up) = (mm.row_lower[i], mm.row_upper[i]);
        let (lf, uf) = (lo > -1e20, up < 1e20);
        if lf && uf && lo == up {
            b[i] = up;
        } else if uf {
            b[i] = up;
            su[i] = if lf { up - lo } else { f64::INFINITY };
        } else {
            flip[i] = -1.0;
            b[i] = -lo;
            su[i] = f64::INFINITY;
        }
    }
    for j in 0..n0 {
        let mut col = Vec::new();
        for k in mm.a_start[j]..mm.a_start[j + 1] {
            let i = mm.a_index[k];
            col.push((i, flip[i] * mm.a_value[k]));
        }
        col.sort_by_key(|e| e.0);
        cols.push(col);
    }
    for i in 0..m {
        cols.push(vec![(i, 1.0)]);
    }
    let n = n0 + m;
    let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
    for col in &cols {
        for &(i, a) in col {
            idx.push(i);
            val.push(a);
        }
        ptr.push(idx.len());
    }
    let sp = SparseCols::from_csc(ptr, idx, val);
    let clamp = |v: f64| v.clamp(-1e20, 1e20);
    let mut c: Vec<f64> = mm.col_cost.iter().map(|v| sign * v).collect();
    c.resize(n, 0.0);
    let mut l: Vec<f64> = mm.col_lower.iter().map(|&v| clamp(v)).collect();
    let mut u: Vec<f64> = mm.col_upper.iter().map(|&v| clamp(v)).collect();
    l.extend(sl.iter().map(|&v| clamp(v)));
    u.extend(su.iter().map(|&v| clamp(v)));
    sl.clear();
    let base = SimplexOptions::default();
    let mut red = base.clone();
    discopt_core::lp::simplex::dual::milp_lp_members(&mut red);
    if let Ok(t) = std::env::var("RED_TOL") {
        red.tol = t.parse().unwrap();
    }
    discopt_core::profile::init_from_env();
    let name = args[1].rsplit('/').next().unwrap();
    if std::env::var("SKIP_COLD").is_err() {
        let t = Instant::now();
        let s = cold_dual_csc(&sp, m, n, &c, &l, &u, &b, &red);
        println!(
            "{name} cold: {:?} {:.2}s",
            s.as_ref().map(|s| (s.status, s.obj, s.iters)),
            t.elapsed().as_secs_f64()
        );
    }
    discopt_core::profile::reset();
    let t = Instant::now();
    let clean = if std::env::var("CLEAN_RED").is_ok() {
        red.clone()
    } else {
        base.clone()
    };
    let r = solve_equality_presolved(&sp, m, n, &c, &l, &u, &b, &red, &clean);
    match r {
        Some((s, run)) => println!(
            "{name} presolved: {:?} obj {:.12e} red it {} cleanup it {} | pre {:.2} red {:.2} clean {:.2} total {:.2}s",
            s.status, s.obj, run.reduced_iters, run.cleanup_iters, run.secs[0], run.secs[1], run.secs[3],
            t.elapsed().as_secs_f64()
        ),
        None => println!("{name} presolved: declined"),
    }
    for (k, v) in discopt_core::profile::counter_snapshot() {
        if v > 0 && (k.contains("Subtol") || k.contains("Phase2") || k.contains("DualPrep")) {
            println!("  ctr {k} = {v}");
        }
    }
}
