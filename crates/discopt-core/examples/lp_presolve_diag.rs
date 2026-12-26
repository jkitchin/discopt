//! Diagnostics for `lp_presolve`'s postsolve: solve the reduced LP, postsolve, and
//! report the dual infeasibilities of the postsolved basis on the original LP
//! (`z = c - A^T y` from the postsolved `y`), by the kind of the last reduction
//! that touched each column or row.
use discopt_core::lp::basis::{AT_LOWER, AT_UPPER, BASIC};
use discopt_core::lp::simplex::lp_presolve::{equality_form, presolve, RowLp};
use discopt_core::lp::simplex::scaled_problem::cold_dual_csc;
use discopt_core::lp::simplex::SimplexOptions;
use discopt_core::mps::read_mps_str;
use std::collections::BTreeMap;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mm = read_mps_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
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
    let mut opts = SimplexOptions::default();
    discopt_core::lp::simplex::dual::milp_lp_members(&mut opts);
    let p = presolve(&lp, 1e-9, 100).expect("presolve");
    let (sp, m, n, c, l, u, b) = equality_form(&p.lp);
    let red = cold_dual_csc(&sp, m, n, &c, &l, &u, &b, &opts).expect("reduced");
    // Reduced dual infeasibility first.
    let mut zr = p.lp.c.clone();
    for (i, row) in p.lp.rows.iter().enumerate() {
        for &(k, a) in row {
            zr[k] -= a * red.dual[i];
        }
    }
    let mut bad_red = 0;
    for k in 0..p.lp.n {
        let st = red.basis.col_status[k];
        if (st == AT_LOWER && zr[k] < -1e-7)
            || (st == AT_UPPER && zr[k] > 1e-7)
            || (st == BASIC && zr[k].abs() > 1e-7)
        {
            bad_red += 1;
        }
    }
    println!(
        "reduced: {:?} it {} dual-infeasible cols {bad_red}",
        red.status, red.iters
    );
    let (basis, x, y) = p.postsolve(&lp, &red.x[..p.lp.n], &red.dual, &red.basis);
    let mut last_col: Vec<char> = vec!['K'; lp.n];
    let mut last_row: Vec<char> = vec!['K'; lp.rows.len()];
    for (kind, j, r) in p.op_kinds() {
        if let Some(j) = j {
            last_col[j] = kind;
        }
        if let Some(r) = r {
            last_row[r] = kind;
        }
    }
    let mut z = lp.c.clone();
    for (i, row) in lp.rows.iter().enumerate() {
        for &(j, a) in row {
            z[j] -= a * y[i];
        }
    }
    let mut hist: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut put = |k: String, v: f64| {
        let e = hist.entry(k).or_insert((0, 0.0));
        e.0 += 1;
        e.1 = e.1.max(v);
    };
    let tol: f64 = std::env::var("DTOL")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1e-7);
    for j in 0..lp.n {
        let st = basis.col_status[j];
        let v = match st {
            BASIC => z[j].abs(),
            AT_LOWER => (-z[j]).max(0.0),
            _ => z[j].max(0.0),
        };
        // A fixed column takes either sign.
        let fixed = lp.l[j] == lp.u[j];
        if st != BASIC {
            let side = if st == AT_LOWER { lp.l[j] } else { lp.u[j] };
            let d = (x[j] - side).abs();
            if d.is_nan() || d > 1e-9 * (1.0 + side.abs()) {
                put(format!("colside {} st{}", last_col[j], st), d);
            }
        }
        if v > tol && !fixed {
            put(format!("col {} st{}", last_col[j], st), v);
        }
        let (lj, uj) = (lp.l[j].max(-1e20), lp.u[j].min(1e20));
        if x[j] < lj - tol * (1.0 + lj.abs()) || x[j] > uj + tol * (1.0 + uj.abs()) {
            put(
                format!("xbound {}", last_col[j]),
                (lj - x[j]).max(x[j] - uj),
            );
        }
    }
    for i in 0..lp.rows.len() {
        let st = basis.col_status[lp.n + i];
        // Logical r = a x, z_r = y.
        let v = match st {
            BASIC => y[i].abs(),
            AT_LOWER => (-y[i]).max(0.0),
            _ => y[i].max(0.0),
        };
        if v > tol && lp.lo[i] != lp.up[i] {
            put(format!("row {} st{}", last_row[i], st), v);
        }
        let act: f64 = lp.rows[i].iter().map(|&(j, a)| a * x[j]).sum();
        if st != BASIC {
            let side = if st == AT_LOWER { lp.lo[i] } else { lp.up[i] };
            let d = (act - side).abs();
            if d.is_nan() || d > 1e-9 * (1.0 + side.abs()) {
                put(format!("rowside {} st{}", last_row[i], st), d);
            }
        }
        let (lo, up) = (lp.lo[i].max(-1e20), lp.up[i].min(1e20));
        if act < lo - tol * (1.0 + lo.abs()) || act > up + tol * (1.0 + up.abs()) {
            put(format!("act {}", last_row[i]), (lo - act).max(act - up));
        }
    }
    println!("basics {} of {}", basis.basic_vars.len(), lp.rows.len());
    discopt_core::profile::init_from_env();
    discopt_core::profile::reset();
    let (osp, om, on, oc, ol, ou, ob) = equality_form(&lp);
    let mut clean = opts.clone();
    clean.dual_phase1 = std::env::var("PHASE1").is_ok();
    if std::env::var("NOPF").is_ok() {
        clean.dual_perturb_first = false;
    }
    if std::env::var("NOPERT").is_ok() {
        clean.dual_cost_perturb = 0.0;
    }
    if std::env::var("PLAIN").is_ok() {
        clean = SimplexOptions::default();
    }
    let t = discopt_core::clock::Instant::now();
    if std::env::var("NOCLEAN").is_ok() {
        for (k, (cnt, mx)) in hist {
            println!("  {k:16} count {cnt:6} max {mx:.3e}");
        }
        return;
    }
    let sol = discopt_core::lp::simplex::solve_lp_warm_csc(
        osp,
        om,
        on,
        &oc,
        &ol,
        &ou,
        &ob,
        Some(&basis),
        &clean,
    );
    println!(
        "cleanup {:?} obj {:.12e} it {} {:.2}s",
        sol.status,
        sol.obj,
        sol.iters,
        t.elapsed().as_secs_f64()
    );
    for (k, v) in discopt_core::profile::counter_snapshot() {
        if v > 0 {
            println!("  ctr {k} = {v}");
        }
    }
    for (k, (cnt, mx)) in hist {
        println!("  {k:16} count {cnt:6} max {mx:.3e}");
    }
}
