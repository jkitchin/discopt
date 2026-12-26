//! Entry measurement for an LP presolve on the pure-LP route: read an MPS file, drop
//! integrality (the LP relaxation), run the MILP presolve (`milp_presolve`), and write
//! the reduced LP as free MPS so it can be solved through the same route as the
//! original. Prints the sizes and the presolve time.
//!
//! cargo run --release -p discopt-core --example lp_presolve_entry -- in.mps out.mps
use discopt_core::bnb::milp_presolve::{presolve, to_free_mps, RowForm};
use discopt_core::mps::read_mps_str;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("read");
    let m = read_mps_str(&text).expect("parse");
    assert!(!m.has_hessian, "LP only");
    let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); m.num_row];
    for j in 0..m.num_col {
        for k in m.a_start[j]..m.a_start[j + 1] {
            rows[m.a_index[k]].0.push(j);
            rows[m.a_index[k]].1.push(m.a_value[k]);
        }
    }
    let sign = if m.maximize { -1.0 } else { 1.0 };
    let f = RowForm {
        n: m.num_col,
        rows,
        lo: m.row_lower.clone(),
        up: m.row_upper.clone(),
        c: m.col_cost.iter().map(|c| sign * c).collect(),
        l: m.col_lower.clone(),
        u: m.col_upper.clone(),
        is_int: vec![false; m.num_col],
    };
    let nnz: usize = f.rows.iter().map(|r| r.0.len()).sum();
    let t = discopt_core::clock::Instant::now();
    let p = presolve(&f, 1e-9, 100);
    let dt = t.elapsed().as_secs_f64();
    let nnz2: usize = p.form.rows.iter().map(|r| r.0.len()).sum();
    println!(
        "{}x{} nnz {} -> {}x{} nnz {} infeasible {} presolve {:.3} s offset {:e}",
        m.num_row,
        m.num_col,
        nnz,
        p.form.rows.len(),
        p.form.n,
        nnz2,
        p.infeasible,
        dt,
        p.offset
    );
    println!("{:?}", p.stats);
    std::fs::write(&args[2], to_free_mps(&p.form)).expect("write");
}
