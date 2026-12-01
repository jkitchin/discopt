//! Bit-exact replay of [`HFactor::build`](super::HFactor::build) against HiGHS.
//!
//! Inputs: a basis file as `DISCOPT_LU_DUMP_DIR` writes it (`lp/simplex/linsolve.rs`,
//! `maybe_dump_basis`: a line `m`, then per column its entry count and `row value`
//! pairs) and the arrays HiGHS 1.15.1's `HFactor::build` produced on the same file
//! (`name count` headers, one value per line, doubles printed `%.17g`), written by the
//! C++ harness the LU-speed work uses. The basis is factored as HiGHS's harness does:
//! `num_col = num_row = m`, the file's columns as the structural matrix, and
//! `basic_index = 0..m`.

use super::{ColMatrix, HFactor, DEFAULT_PIVOT_THRESHOLD, DEFAULT_PIVOT_TOLERANCE};
use std::collections::HashMap;

/// A basis file's columns as a [`ColMatrix`] (all structural, `num_col = m`).
pub fn parse_basis(text: &str) -> ColMatrix {
    let mut tok = text.split_ascii_whitespace();
    let mut next = || tok.next().expect("basis file ended early");
    let m: i32 = next().parse().expect("m");
    let mut start = vec![0i32];
    let (mut index, mut value) = (Vec::new(), Vec::new());
    for _ in 0..m {
        let len: usize = next().parse().expect("column length");
        for _ in 0..len {
            index.push(next().parse::<i32>().expect("row"));
            value.push(next().parse::<f64>().expect("value"));
        }
        start.push(index.len() as i32);
    }
    ColMatrix {
        num_col: m,
        num_row: m,
        start,
        index,
        value,
    }
}

/// A HiGHS dump: array name to its values as text.
pub fn parse_dump(text: &str) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    let mut lines = text.lines();
    while let Some(h) = lines.next() {
        let mut it = h.split_ascii_whitespace();
        let name = it.next().expect("section name").to_string();
        let n: usize = it.next().expect("section length").parse().expect("length");
        let vals: Vec<String> = (0..n)
            .map(|_| {
                lines
                    .next()
                    .expect("section ended early")
                    .trim()
                    .to_string()
            })
            .collect();
        out.insert(name, vals);
    }
    out
}

/// Factor `a` as HiGHS's harness does; returns the factor and the permuted `basic_index`.
pub fn factor(a: &ColMatrix) -> (HFactor, Vec<i32>, i32) {
    let mut f = HFactor::setup(
        a,
        a.num_row,
        DEFAULT_PIVOT_THRESHOLD,
        DEFAULT_PIVOT_TOLERANCE,
    );
    let mut basic: Vec<i32> = (0..a.num_row).collect();
    let def = f.build(a, &mut basic);
    (f, basic, def)
}

/// The outcome of one comparison: how many values were compared and every mismatch
/// (array name and first differing position), so a caller can assert both that the
/// check ran and that it found nothing.
#[derive(Debug, Default)]
pub struct Comparison {
    /// Values compared.
    pub compared: usize,
    /// The first mismatch of each array that differed.
    pub mismatches: Vec<String>,
}

impl Comparison {
    fn ints(&mut self, dump: &HashMap<String, Vec<String>>, name: &str, ours: &[i64]) {
        let Some(theirs) = dump.get(name) else {
            self.mismatches
                .push(format!("{name}: missing from the HiGHS dump"));
            return;
        };
        if theirs.len() != ours.len() {
            self.mismatches.push(format!(
                "{name}: length {} vs HiGHS {}",
                ours.len(),
                theirs.len()
            ));
            return;
        }
        for (k, (o, t)) in ours.iter().zip(theirs).enumerate() {
            self.compared += 1;
            let t: i64 = t.parse().expect("integer");
            if *o != t {
                self.mismatches
                    .push(format!("{name}[{k}]: {o} vs HiGHS {t}"));
                return;
            }
        }
    }

    fn reals(&mut self, dump: &HashMap<String, Vec<String>>, name: &str, ours: &[f64]) {
        let Some(theirs) = dump.get(name) else {
            self.mismatches
                .push(format!("{name}: missing from the HiGHS dump"));
            return;
        };
        if theirs.len() != ours.len() {
            self.mismatches.push(format!(
                "{name}: length {} vs HiGHS {}",
                ours.len(),
                theirs.len()
            ));
            return;
        }
        for (k, (o, t)) in ours.iter().zip(theirs).enumerate() {
            self.compared += 1;
            let t: f64 = t.parse().expect("real");
            if o.to_bits() != t.to_bits() {
                self.mismatches
                    .push(format!("{name}[{k}]: {o:e} vs HiGHS {t:e}"));
                return;
            }
        }
    }
}

fn i64s(v: &[i32]) -> Vec<i64> {
    v.iter().map(|&x| x as i64).collect()
}

/// Compare every array HiGHS's dump holds with the port's, bit for bit.
pub fn compare(
    f: &HFactor,
    basic: &[i32],
    def: i32,
    dump: &HashMap<String, Vec<String>>,
) -> Comparison {
    let mut c = Comparison::default();
    c.ints(dump, "rank_deficiency", &[def as i64]);
    c.ints(dump, "kernel_dim", &[f.kernel_dim as i64]);
    c.ints(dump, "kernel_num_el", &[f.kernel_num_el as i64]);
    c.ints(dump, "basis_matrix_num_el", &[f.basis_matrix_num_el as i64]);
    c.ints(dump, "invert_num_el", &[f.invert_num_el as i64]);
    c.ints(dump, "u_merit_x", &[f.u_merit_x as i64]);
    c.ints(dump, "u_total_x", &[f.u_total_x as i64]);
    c.reals(dump, "build_synthetic_tick", &[f.build_synthetic_tick]);
    c.ints(dump, "basic_index", &i64s(basic));
    c.ints(dump, "permute", &i64s(&f.permute));
    c.ints(dump, "l_start", &i64s(&f.l_start));
    c.ints(dump, "l_index", &i64s(&f.l_index));
    c.reals(dump, "l_value", &f.l_value);
    c.ints(dump, "l_pivot_index", &i64s(&f.l_pivot_index));
    c.ints(dump, "l_pivot_lookup", &i64s(&f.l_pivot_lookup));
    c.ints(dump, "lr_start", &i64s(&f.lr_start));
    c.ints(dump, "lr_index", &i64s(&f.lr_index));
    c.reals(dump, "lr_value", &f.lr_value);
    c.ints(dump, "u_pivot_index", &i64s(&f.u_pivot_index));
    c.reals(dump, "u_pivot_value", &f.u_pivot_value);
    c.ints(dump, "u_pivot_lookup", &i64s(&f.u_pivot_lookup));
    c.ints(dump, "u_start", &i64s(&f.u_start));
    c.ints(dump, "u_last_p", &i64s(&f.u_last_p));
    c.ints(dump, "u_index", &i64s(&f.u_index));
    c.reals(dump, "u_value", &f.u_value);
    c.ints(dump, "ur_start", &i64s(&f.ur_start));
    c.ints(dump, "ur_lastp", &i64s(&f.ur_lastp));
    c.ints(dump, "ur_space", &i64s(&f.ur_space));
    let (mut ui, mut uv) = (Vec::new(), Vec::new());
    for i in 0..f.num_row as usize {
        for k in f.ur_start[i]..f.ur_lastp[i] {
            ui.push(f.ur_index[k as usize] as i64);
            uv.push(f.ur_value[k as usize]);
        }
    }
    c.ints(dump, "ur_index_used", &ui);
    c.reals(dump, "ur_value_used", &uv);
    c.ints(dump, "pivot_row", &i64s(&f.refactor_info.pivot_row));
    c.ints(dump, "pivot_var", &i64s(&f.refactor_info.pivot_var));
    let codes: Vec<i64> = f
        .refactor_info
        .pivot_type
        .iter()
        .map(|t| t.code() as i64)
        .collect();
    c.ints(dump, "pivot_type", &codes);
    c
}
