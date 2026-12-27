//! Root MILP presolve size on an (uncompressed) MPS file, for A/B of presolve rules
//! without the Python extension: `cargo run --release --example milp_presolve_size --
//! file.mps [reduced.mps]`. The rule flags are read from the environment, as in a solve; a
//! second path receives the reduced problem as free MPS.
use discopt_core::bnb::milp_presolve::{presolve_until, to_free_mps, RowForm};
use discopt_core::mps::read_mps_str;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: milp_presolve_size FILE.mps");
    let mm = read_mps_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let fin = |v: f64| {
        if v >= 1e20 {
            f64::INFINITY
        } else if v <= -1e20 {
            f64::NEG_INFINITY
        } else {
            v
        }
    };
    let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); mm.num_row];
    for j in 0..mm.num_col {
        for k in mm.a_start[j]..mm.a_start[j + 1] {
            if mm.a_value[k] != 0.0 {
                rows[mm.a_index[k]].0.push(j);
                rows[mm.a_index[k]].1.push(mm.a_value[k]);
            }
        }
    }
    let sign = if mm.maximize { -1.0 } else { 1.0 };
    let is_int: Vec<bool> = (0..mm.num_col)
        .map(|j| mm.integrality.get(j).is_some_and(|&t| t == 1))
        .collect();
    let rf = RowForm {
        n: mm.num_col,
        rows,
        lo: mm.row_lower.iter().map(|&v| fin(v)).collect(),
        up: mm.row_upper.iter().map(|&v| fin(v)).collect(),
        c: mm.col_cost.iter().map(|c| sign * c).collect(),
        l: mm.col_lower.iter().map(|&v| fin(v)).collect(),
        u: mm.col_upper.iter().map(|&v| fin(v)).collect(),
        is_int,
    };
    let t = discopt_core::clock::Instant::now();
    let p = presolve_until(&rf, 1e-9, 20, true, true, None);
    println!(
        "{} {}x{} -> {}x{} {:.2}s infeasible={} {:?}",
        path,
        mm.num_row,
        mm.num_col,
        p.form.rows.len(),
        p.keep_cols.len(),
        t.elapsed().as_secs_f64(),
        p.infeasible,
        p.stats
    );
    if let Some(out) = std::env::args().nth(2) {
        std::fs::write(&out, to_free_mps(&p.form)).unwrap();
    }
}
