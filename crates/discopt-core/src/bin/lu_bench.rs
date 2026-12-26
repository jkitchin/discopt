//! Factorization benchmark on bases a solve dumped with `DISCOPT_LU_DUMP_DIR`
//! (`lp/simplex/linsolve.rs`, `maybe_dump_basis`): the LU-speed work against HiGHS's
//! `HFactor` (highs-mip-replacement-plan section 8.7).
//!
//! Per basis file it reports the structure that sets a simplex factorization's cost --
//! how much of the basis peels away as row and column singletons (the triangular part
//! HiGHS's INVERT handles without Markowitz) and the size of what is left (the kernel)
//! -- and the time of discopt's factorization path, `FeralLU::factorize_sparse` (the
//! call the dual simplex makes): a fresh factor, and the in-place refactor that a solver
//! already holding a factor takes. Medians and minima over `reps`.
//!
//! Usage: `lu_bench <reps> <basis files...>`; one TSV line per file, a header first.
//! Exits non-zero if no file was timed (CLAUDE.md section 6).

use discopt_core::clock::Instant;
use std::env;
use std::fs;
use std::process::ExitCode;

use discopt_core::lp::simplex::linsolve::{FeralLU, LinearSolver};

fn read_basis(path: &str) -> (usize, Vec<Vec<(usize, f64)>>) {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text.lines();
    let m: usize = lines.next().expect("empty file").trim().parse().expect("m");
    let mut cols = Vec::with_capacity(m);
    for line in lines {
        let mut it = line.split_ascii_whitespace();
        let len: usize = it.next().expect("len").parse().expect("len");
        let mut col = Vec::with_capacity(len);
        for _ in 0..len {
            let r: usize = it.next().expect("row").parse().expect("row");
            let v: f64 = it.next().expect("value").parse().expect("value");
            col.push((r, v));
        }
        cols.push(col);
    }
    assert_eq!(cols.len(), m, "{path}: {} columns for m = {m}", cols.len());
    (m, cols)
}

/// Iterated singleton peeling, as an INVERT's triangular pass: repeatedly remove a
/// column with one active entry (its row goes too) or a row with one active entry
/// (its column goes too). Returns (columns peeled, kernel dimension, kernel nnz).
fn peel(m: usize, cols: &[Vec<(usize, f64)>]) -> (usize, usize, usize) {
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (j, c) in cols.iter().enumerate() {
        for &(r, v) in c {
            if v != 0.0 {
                rows[r].push(j);
            }
        }
    }
    let mut col_alive = vec![true; m];
    let mut row_alive = vec![true; m];
    let mut col_cnt: Vec<usize> = cols
        .iter()
        .map(|c| c.iter().filter(|e| e.1 != 0.0).count())
        .collect();
    let mut row_cnt: Vec<usize> = rows.iter().map(|r| r.len()).collect();
    let mut stack: Vec<(bool, usize)> = Vec::new();
    stack.extend((0..m).filter(|&j| col_cnt[j] == 1).map(|j| (true, j)));
    stack.extend((0..m).filter(|&i| row_cnt[i] == 1).map(|i| (false, i)));
    let mut peeled = 0;
    while let Some((is_col, k)) = stack.pop() {
        let (j, i) = if is_col {
            if !col_alive[k] || col_cnt[k] != 1 {
                continue;
            }
            let i = cols[k]
                .iter()
                .find(|e| e.1 != 0.0 && row_alive[e.0])
                .unwrap()
                .0;
            (k, i)
        } else {
            if !row_alive[k] || row_cnt[k] != 1 {
                continue;
            }
            let j = *rows[k].iter().find(|&&j| col_alive[j]).unwrap();
            (j, k)
        };
        col_alive[j] = false;
        row_alive[i] = false;
        peeled += 1;
        // Removing column j lowers the counts of its rows; removing row i lowers the
        // counts of its columns.
        for &(r, v) in &cols[j] {
            if v != 0.0 && row_alive[r] {
                row_cnt[r] -= 1;
                if row_cnt[r] == 1 {
                    stack.push((false, r));
                }
            }
        }
        for &c in &rows[i] {
            if col_alive[c] {
                col_cnt[c] -= 1;
                if col_cnt[c] == 1 {
                    stack.push((true, c));
                }
            }
        }
    }
    let kdim = col_alive.iter().filter(|&&a| a).count();
    let knnz: usize = (0..m)
        .filter(|&j| col_alive[j])
        .map(|j| {
            cols[j]
                .iter()
                .filter(|e| e.1 != 0.0 && row_alive[e.0])
                .count()
        })
        .sum();
    (peeled, kdim, knnz)
}

fn stats(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0])
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: lu_bench <reps> <basis files...>");
        return ExitCode::from(2);
    }
    let reps: usize = args[1].parse().expect("reps");
    println!("file\tm\tnnz\tpeeled\tkernel\tkernel_nnz\tfactor_nnz\tfresh_med_ms\tfresh_min_ms\trefactor_med_ms\trefactor_min_ms");
    let mut timed = 0usize;
    for path in &args[2..] {
        let (m, cols) = read_basis(path);
        let nnz: usize = cols.iter().map(|c| c.len()).sum();
        let (peeled, kdim, knnz) = peel(m, &cols);
        let mut fresh = Vec::with_capacity(reps);
        let mut factor_nnz = 0;
        for _ in 0..reps {
            let mut lu = FeralLU::new();
            let t = Instant::now();
            lu.factorize_sparse(m, &cols).expect("factorize");
            fresh.push(t.elapsed().as_secs_f64() * 1e3);
            factor_nnz = lu.factor_nnz();
        }
        let mut lu = FeralLU::new();
        lu.factorize_sparse(m, &cols).expect("factorize");
        let mut refac = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t = Instant::now();
            lu.factorize_sparse(m, &cols).expect("refactorize");
            refac.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let (fm, fmin) = stats(fresh);
        let (rm, rmin) = stats(refac);
        let name = path.rsplit('/').next().unwrap_or(path);
        println!(
            "{name}\t{m}\t{nnz}\t{peeled}\t{kdim}\t{knnz}\t{factor_nnz}\t{fm:.3}\t{fmin:.3}\t{rm:.3}\t{rmin:.3}"
        );
        timed += 1;
    }
    eprintln!("bases timed: {timed}");
    if timed == 0 {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
