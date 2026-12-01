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

/// One solve case of a replay spec: `op density mode nnz (idx val)*` with `op` `F`
/// (FTRAN) or `B` (BTRAN) and `mode` `I` (the index list is given) or `N` (`count = -1`).
#[derive(Clone, Debug)]
pub struct SolveCase {
    /// `true` for FTRAN, `false` for BTRAN.
    pub ftran: bool,
    /// The expected result density handed to the solve.
    pub density: f64,
    /// Whether the right-hand side carries its index list.
    pub indexed: bool,
    /// The right-hand side's entries.
    pub entries: Vec<(i32, f64)>,
}

/// Parse a solve spec (first token: the number of cases).
pub fn parse_spec(text: &str) -> Vec<SolveCase> {
    let mut tok = text.split_ascii_whitespace();
    let mut next = || tok.next().expect("spec ended early");
    let n: usize = next().parse().expect("case count");
    (0..n)
        .map(|_| {
            let ftran = next() == "F";
            let density: f64 = next().parse().expect("density");
            let indexed = next() == "I";
            let nnz: usize = next().parse().expect("nnz");
            let entries = (0..nnz)
                .map(|_| {
                    let i: i32 = next().parse().expect("index");
                    let v: f64 = next().parse().expect("value");
                    (i, v)
                })
                .collect();
            SolveCase {
                ftran,
                density,
                indexed,
                entries,
            }
        })
        .collect()
}

/// A solve's result as the harness writes it: the count, the index list, the nonzeros
/// of the array in index order, and the synthetic tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveResult {
    /// `HVector::count` after the solve.
    pub count: i32,
    /// The index list (`count` entries when `count >= 0`).
    pub index: Vec<i32>,
    /// Every nonzero of the array, as `(index, value bits)`.
    pub nonzeros: Vec<(i32, u64)>,
    /// The synthetic tick, as bits.
    pub tick: u64,
}

/// Run every case of `spec` on the factor, the way the C++ harness does (one vector,
/// cleared between cases).
pub fn run_spec(f: &HFactor, spec: &[SolveCase]) -> Vec<SolveResult> {
    let mut v = super::solve::HVector::new(f.num_row);
    let mut out = Vec::with_capacity(spec.len());
    for case in spec {
        v.clear();
        for (k, &(i, x)) in case.entries.iter().enumerate() {
            v.array[i as usize] = x;
            v.index[k] = i;
        }
        v.count = if case.indexed {
            case.entries.len() as i32
        } else {
            -1
        };
        if case.ftran {
            f.ftran_call(&mut v, case.density);
        } else {
            f.btran_call(&mut v, case.density);
        }
        let index = if v.count >= 0 {
            v.index[..v.count as usize].to_vec()
        } else {
            Vec::new()
        };
        let nonzeros = v
            .array
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.0)
            .map(|(i, x)| (i as i32, x.to_bits()))
            .collect();
        out.push(SolveResult {
            count: v.count,
            index,
            nonzeros,
            tick: v.synthetic_tick.to_bits(),
        });
        v.count = -1;
        v.clear();
    }
    out
}

/// Parse the C++ harness's solve output.
pub fn parse_solve_output(text: &str) -> Vec<SolveResult> {
    let mut tok = text.split_ascii_whitespace().peekable();
    let mut out = Vec::new();
    while tok.peek().is_some() {
        assert_eq!(tok.next(), Some("count"));
        let count: i32 = tok.next().unwrap().parse().unwrap();
        assert_eq!(tok.next(), Some("tick"));
        let tick: f64 = tok.next().unwrap().parse().unwrap();
        let index = (0..count.max(0))
            .map(|_| tok.next().unwrap().parse::<i32>().unwrap())
            .collect();
        assert_eq!(tok.next(), Some("nz"));
        let nz: usize = tok.next().unwrap().parse().unwrap();
        let nonzeros = (0..nz)
            .map(|_| {
                let i: i32 = tok.next().unwrap().parse().unwrap();
                let x: f64 = tok.next().unwrap().parse().unwrap();
                (i, x.to_bits())
            })
            .collect();
        out.push(SolveResult {
            count,
            index,
            nonzeros,
            tick: tick.to_bits(),
        });
    }
    out
}

/// One step of an update replay: the entering column, the expected density of its
/// solves, and the seed of the pivot-row choice.
#[derive(Clone, Debug)]
pub struct UpdateStep {
    /// Expected result density handed to the step's solves.
    pub density: f64,
    /// Picks the pivot row among the acceptable ones.
    pub seed: u64,
    /// The entering column's entries.
    pub column: Vec<(i32, f64)>,
}

/// Parse an update spec (first token: the number of steps).
pub fn parse_update_spec(text: &str) -> Vec<UpdateStep> {
    let mut tok = text.split_ascii_whitespace();
    let mut next = || tok.next().expect("update spec ended early");
    let k: usize = next().parse().expect("step count");
    (0..k)
        .map(|_| {
            let density: f64 = next().parse().expect("density");
            let seed: u64 = next().parse().expect("seed");
            let nnz: usize = next().parse().expect("nnz");
            let column = (0..nnz)
                .map(|_| {
                    let i: i32 = next().parse().expect("index");
                    let v: f64 = next().parse().expect("value");
                    (i, v)
                })
                .collect();
            UpdateStep {
                density,
                seed,
                column,
            }
        })
        .collect()
}

/// The pivot rows chosen and the check-solve results of an update replay.
#[derive(Clone, Debug, PartialEq)]
pub struct UpdateRun {
    /// The row each step pivoted on.
    pub rows: Vec<i32>,
    /// The 12 check solves after each step, in order.
    pub checks: Vec<SolveResult>,
}

fn solve_result(v: &super::solve::HVector) -> SolveResult {
    let index = if v.count >= 0 {
        v.index[..v.count as usize].to_vec()
    } else {
        Vec::new()
    };
    SolveResult {
        count: v.count,
        index,
        nonzeros: v
            .array
            .iter()
            .enumerate()
            .filter(|(_, x)| **x != 0.0)
            .map(|(i, x)| (i as i32, x.to_bits()))
            .collect(),
        tick: v.synthetic_tick.to_bits(),
    }
}

/// Run an update spec on `f` as the C++ harness does (see its header in the LU-speed
/// work's harness, mirrored here): per step FTRAN the column with `pack_flag`, choose the
/// row, BTRAN `e_r` with `pack_flag`, `update_ft`, then the 12 check solves.
pub fn run_update_spec(f: &mut HFactor, steps: &[UpdateStep]) -> UpdateRun {
    use super::solve::HVector;
    let m = f.num_row;
    let (mut aq, mut ep, mut v) = (HVector::new(m), HVector::new(m), HVector::new(m));
    let mut run = UpdateRun {
        rows: Vec::new(),
        checks: Vec::new(),
    };
    for (step, s) in steps.iter().enumerate() {
        aq.clear();
        for (k, &(i, x)) in s.column.iter().enumerate() {
            aq.array[i as usize] = x;
            aq.index[k] = i;
        }
        aq.count = s.column.len() as i32;
        aq.pack_flag = true;
        f.ftran_call(&mut aq, s.density);
        let mx = aq.array.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let cand: Vec<i32> = (0..m)
            .filter(|&i| mx > 0.0 && aq.array[i as usize].abs() >= 0.1 * mx)
            .collect();
        assert!(
            !cand.is_empty(),
            "step {step}: the entering column solved to zero"
        );
        let r = cand[(s.seed % cand.len() as u64) as usize];
        ep.clear();
        ep.array[r as usize] = 1.0;
        ep.index[0] = r;
        ep.count = 1;
        ep.pack_flag = true;
        f.btran_call(&mut ep, s.density);
        f.update_ft(&aq, &ep, r);
        run.rows.push(r);
        let checks = [r, (r + 1) % m, ((7919i64 * step as i64) % m as i64) as i32];
        for &c in &checks {
            for ftran in [true, false] {
                for d in [0.0, 1.0] {
                    v.clear();
                    v.array[c as usize] = 1.0;
                    v.index[0] = c;
                    v.count = 1;
                    if ftran {
                        f.ftran_call(&mut v, d);
                    } else {
                        f.btran_call(&mut v, d);
                    }
                    run.checks.push(solve_result(&v));
                    v.count = -1;
                    v.clear();
                }
            }
        }
    }
    run
}

/// Parse the C++ update harness's output: the run, and the arrays dumped at the end.
pub fn parse_update_output(text: &str) -> (UpdateRun, HashMap<String, Vec<String>>) {
    let mut run = UpdateRun {
        rows: Vec::new(),
        checks: Vec::new(),
    };
    let mut lines = text.lines().peekable();
    while let Some(l) = lines.peek() {
        if !l.starts_with("step ") {
            break;
        }
        let l = lines.next().unwrap();
        let t: Vec<&str> = l.split_ascii_whitespace().collect();
        run.rows.push(t[3].parse().unwrap());
        // Check blocks may be stripped (the committed fixture keeps only the rows and
        // the final arrays); read whatever follows.
        while lines.peek().is_some_and(|l| l.starts_with("count ")) {
            let h: Vec<&str> = lines.next().unwrap().split_ascii_whitespace().collect();
            let count: i32 = h[1].parse().unwrap();
            let tick: f64 = h[3].parse().unwrap();
            let index = (0..count.max(0))
                .map(|_| lines.next().unwrap().trim().parse::<i32>().unwrap())
                .collect();
            let nzl: Vec<&str> = lines.next().unwrap().split_ascii_whitespace().collect();
            let nz: usize = nzl[1].parse().unwrap();
            let nonzeros = (0..nz)
                .map(|_| {
                    let p: Vec<&str> = lines.next().unwrap().split_ascii_whitespace().collect();
                    (
                        p[0].parse::<i32>().unwrap(),
                        p[1].parse::<f64>().unwrap().to_bits(),
                    )
                })
                .collect();
            run.checks.push(SolveResult {
                count,
                index,
                nonzeros,
                tick: tick.to_bits(),
            });
        }
    }
    let rest: Vec<&str> = lines.collect();
    (run, parse_dump(&rest.join("\n")))
}

/// Compare the U, UR and row-eta arrays after an update replay with HiGHS's.
pub fn compare_after_updates(f: &HFactor, dump: &HashMap<String, Vec<String>>) -> Comparison {
    let mut c = Comparison::default();
    c.ints(dump, "u_total_x", &[f.u_total_x as i64]);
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
    for i in 0..f.ur_start.len() {
        for k in f.ur_start[i]..f.ur_lastp[i] {
            ui.push(f.ur_index[k as usize] as i64);
            uv.push(f.ur_value[k as usize]);
        }
    }
    c.ints(dump, "ur_index_used", &ui);
    c.reals(dump, "ur_value_used", &uv);
    c.ints(dump, "pf_pivot_index", &i64s(&f.pf_pivot_index));
    c.ints(dump, "pf_start", &i64s(&f.pf_start));
    c.ints(dump, "pf_index", &i64s(&f.pf_index));
    c.reals(dump, "pf_value", &f.pf_value);
    c
}
