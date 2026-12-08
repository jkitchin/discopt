//! A-priori cost of the first KKT factorization an interior-point NLP solve
//! will run (#2476).
//!
//! POUNCE checks `max_wall_time` between factorizations, and its predictive
//! guard (pounce#254, `predict_factor_overshoot`) only engages once one
//! factorization has been *observed*. The first factorization of a solve is
//! therefore unbounded: FERAL's numeric phase cannot be interrupted, and no
//! estimate exists before it runs. Measured on MINLPLib `telecomsp_metro`
//! (a fixed-integer polish NLP of 4284 columns, 500 equality and 4578
//! inequality rows): one factorization of 3.8e10 flops took 9.4 s, and a
//! sub-NLP capped at `max_wall_time = 1` returned `TIME_LIMIT` at iteration 0
//! after 9.9 s.
//!
//! This module builds the sparsity pattern of the full-space augmented system
//! POUNCE factors (Ipopt's `StdAugSystemSolver` layout, the
//! `PdFullSpaceSolver` path) and runs FERAL's symbolic analysis on it with the
//! ordering and preprocessing POUNCE uses by default (`OrderingMethod::Auto`,
//! `OrderingPreprocess::Auto`). The result, FERAL's [`WorkEstimate`], is the
//! number POUNCE itself reports afterwards as `last_factor_flops`. The caller
//! turns it into seconds and declines a solve whose first factorization alone
//! cannot fit its budget. No numeric work is done here.
//!
//! The layout, in the order the blocks are numbered here (the ordering FERAL
//! picks makes the numbering irrelevant to the estimate):
//!
//! ```text
//!   [ W + D_x     0       J_c^T   J_d^T ]   x  (free columns)
//!   [ 0           D_s     0       -I    ]   s  (one slack per inequality)
//!   [ J_c         0       -D_c    0     ]   y_c (equality rows)
//!   [ J_d        -I       0       -D_d  ]   y_d (inequality rows)
//! ```
//!
//! Every diagonal is stored, as POUNCE stores it. Fixed columns (`lb == ub`)
//! are dropped, matching POUNCE's default `fixed_variable_treatment =
//! make_parameter`, except where POUNCE itself falls back to `relax_bounds`
//! (see [`ipm_kkt_work`]).

use feral::symbolic::{symbolic_factorize_with_method, OrderingMethod, SupernodeParams};
use feral::CscMatrix;

/// FERAL's a-priori estimate for one KKT pattern, plus the pattern's size.
#[derive(Debug, Clone, PartialEq)]
pub struct KktWork {
    /// Order of the augmented matrix.
    pub dim: usize,
    /// Stored (lower-triangle) nonzeros of the augmented matrix.
    pub nnz: usize,
    /// FERAL's `WorkEstimate::factor_flops` (`sum ncol * nrow^2` over supernodes).
    pub factor_flops: f64,
    /// True nonzeros of `L`.
    pub factor_nnz: usize,
    /// FERAL's predicted peak bytes (factor plus contribution blocks).
    pub peak_bytes: usize,
    /// Rows of the largest frontal matrix.
    pub max_front_rows: usize,
}

/// Errors from [`ipm_kkt_work`]: a malformed structure, reported rather than
/// guessed around.
#[derive(Debug, Clone, PartialEq)]
pub enum KktWorkError {
    /// The inputs are inconsistent (lengths, an index out of range).
    InvalidInput(String),
    /// FERAL's symbolic analysis failed on the pattern.
    Analysis(String),
}

impl std::fmt::Display for KktWorkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KktWorkError::InvalidInput(s) => write!(f, "invalid KKT structure: {s}"),
            KktWorkError::Analysis(s) => write!(f, "FERAL symbolic analysis failed: {s}"),
        }
    }
}

impl std::error::Error for KktWorkError {}

/// Estimate the first full-space KKT factorization of an NLP.
///
/// * `fixed[j]` -- column `j` is fixed (`lb == ub`) and removed.
/// * `is_eq[i]` -- row `i` is an equality (`cl == cu`); otherwise it gets a slack.
/// * `jac_rows`, `jac_cols` -- the constraint Jacobian's structure (row, column).
/// * `hess_rows`, `hess_cols` -- the Lagrangian Hessian's structure, either
///   triangle; entries are folded into the lower one.
///
/// Duplicate entries are allowed and merged.
pub fn ipm_kkt_work(
    fixed: &[bool],
    is_eq: &[bool],
    jac_rows: &[usize],
    jac_cols: &[usize],
    hess_rows: &[usize],
    hess_cols: &[usize],
) -> Result<KktWork, KktWorkError> {
    let n = fixed.len();
    let m = is_eq.len();
    if jac_rows.len() != jac_cols.len() {
        return Err(KktWorkError::InvalidInput(format!(
            "{} Jacobian rows but {} columns",
            jac_rows.len(),
            jac_cols.len()
        )));
    }
    if hess_rows.len() != hess_cols.len() {
        return Err(KktWorkError::InvalidInput(format!(
            "{} Hessian rows but {} columns",
            hess_rows.len(),
            hess_cols.len()
        )));
    }
    let m_eq = is_eq.iter().filter(|&&e| e).count();
    // POUNCE drops fixed columns (`make_parameter`) unless that leaves fewer
    // free columns than equality rows; then it keeps them all with tight
    // bounds (`relax_bounds`), as Ipopt's `IpTNLPAdapter` does. Measured on
    // telecomsp_metro's polish NLP: 4200 of 4284 columns fixed, 500 equality
    // rows, and POUNCE factors all 4284.
    let n_fixed = fixed.iter().filter(|&&f| f).count();
    let n_var = n - n_fixed;
    let drop_fixed = !(n_fixed > 0 && n_var > 0 && n_var < m_eq);
    // Free-column map.
    let mut xmap = vec![usize::MAX; n];
    let mut n_free = 0usize;
    for (j, &f) in fixed.iter().enumerate() {
        if !(f && drop_fixed) {
            xmap[j] = n_free;
            n_free += 1;
        }
    }
    // Row maps: equalities and inequalities are numbered separately.
    let m_in = m - m_eq;
    let off_s = n_free;
    let off_yc = off_s + m_in;
    let off_yd = off_yc + m_eq;
    let dim = off_yd + m_in;
    let mut rmap = vec![0usize; m];
    let mut smap = vec![usize::MAX; m];
    let (mut ce, mut ci) = (0usize, 0usize);
    for (i, &e) in is_eq.iter().enumerate() {
        if e {
            rmap[i] = off_yc + ce;
            ce += 1;
        } else {
            rmap[i] = off_yd + ci;
            smap[i] = off_s + ci;
            ci += 1;
        }
    }

    let cap = dim + hess_rows.len() + jac_rows.len() + m_in;
    let mut rows: Vec<usize> = Vec::with_capacity(cap);
    let mut cols: Vec<usize> = Vec::with_capacity(cap);
    let push = |a: usize, b: usize, rows: &mut Vec<usize>, cols: &mut Vec<usize>| {
        let (r, c) = if a >= b { (a, b) } else { (b, a) };
        rows.push(r);
        cols.push(c);
    };
    for k in 0..dim {
        push(k, k, &mut rows, &mut cols);
    }
    for (&i, &j) in hess_rows.iter().zip(hess_cols) {
        if i >= n || j >= n {
            return Err(KktWorkError::InvalidInput(format!(
                "Hessian entry ({i}, {j}) outside {n} columns"
            )));
        }
        let (a, b) = (xmap[i], xmap[j]);
        if a != usize::MAX && b != usize::MAX {
            push(a, b, &mut rows, &mut cols);
        }
    }
    for (&i, &j) in jac_rows.iter().zip(jac_cols) {
        if i >= m || j >= n {
            return Err(KktWorkError::InvalidInput(format!(
                "Jacobian entry ({i}, {j}) outside {m} rows x {n} columns"
            )));
        }
        let b = xmap[j];
        if b != usize::MAX {
            push(rmap[i], b, &mut rows, &mut cols);
        }
    }
    for i in 0..m {
        if smap[i] != usize::MAX {
            push(rmap[i], smap[i], &mut rows, &mut cols);
        }
    }
    // Merge duplicates before handing the pattern over: `from_triplets` sums
    // them, which is harmless for values but would overstate `nnz`.
    let mut pairs: Vec<(usize, usize)> = cols.into_iter().zip(rows).collect();
    pairs.sort_unstable();
    pairs.dedup();
    let (cols, rows): (Vec<usize>, Vec<usize>) = pairs.into_iter().unzip();
    let vals = vec![1.0f64; rows.len()];
    let nnz = rows.len();
    let matrix = CscMatrix::from_triplets(dim, &rows, &cols, &vals)
        .map_err(|e| KktWorkError::Analysis(e.to_string()))?;
    let sym =
        symbolic_factorize_with_method(&matrix, &SupernodeParams::default(), OrderingMethod::Auto)
            .map_err(|e| KktWorkError::Analysis(e.to_string()))?;
    let w = sym.work_estimate();
    Ok(KktWork {
        dim,
        nnz,
        factor_flops: w.factor_flops,
        factor_nnz: w.factor_nnz,
        peak_bytes: w.peak_bytes,
        max_front_rows: w.max_front_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_counts_every_block() {
        // 3 columns (col 2 fixed), rows: 0 equality, 1 inequality.
        // Jacobian: (0,0), (0,2), (1,1); Hessian: (0,0), (1,0) and its mirror (0,1).
        let w = ipm_kkt_work(
            &[false, false, true],
            &[true, false],
            &[0, 0, 1],
            &[0, 2, 1],
            &[0, 1, 0],
            &[0, 0, 1],
        )
        .unwrap();
        // dim = 2 free + 1 slack + 1 y_c + 1 y_d.
        assert_eq!(w.dim, 5);
        // 5 diagonals + H(1,0) + J(0,0) + J(1,1) + slack (y_d, s); the fixed
        // column's Jacobian entry and the mirrored Hessian entry merge away.
        assert_eq!(w.nnz, 9);
        assert!(w.factor_flops > 0.0);
        assert!(w.factor_nnz >= w.dim);
    }

    #[test]
    fn dense_rows_cost_more_than_sparse_ones() {
        // 40 columns, 40 inequality rows. Sparse: row i touches column i.
        // Dense: every row touches every column, so L fills in completely.
        let n = 40;
        let fixed = vec![false; n];
        let is_eq = vec![false; n];
        let (sr, sc): (Vec<usize>, Vec<usize>) = (0..n).map(|i| (i, i)).unzip();
        let mut dr = Vec::new();
        let mut dc = Vec::new();
        for i in 0..n {
            for j in 0..n {
                dr.push(i);
                dc.push(j);
            }
        }
        let sparse = ipm_kkt_work(&fixed, &is_eq, &sr, &sc, &[], &[]).unwrap();
        let dense = ipm_kkt_work(&fixed, &is_eq, &dr, &dc, &[], &[]).unwrap();
        assert!(dense.factor_flops > 100.0 * sparse.factor_flops);
    }

    #[test]
    fn fixed_columns_kept_when_too_few_remain() {
        // 3 columns, 2 fixed; 2 equality rows. Dropping the fixed columns would
        // leave 1 free column for 2 equalities, so POUNCE keeps all 3.
        let kept = ipm_kkt_work(
            &[true, true, false],
            &[true, true],
            &[0, 1],
            &[0, 1],
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(kept.dim, 3 + 2);
        // One fixed column, 1 equality row: 2 free columns remain, so it drops.
        let dropped = ipm_kkt_work(&[true, false, false], &[true], &[0], &[1], &[], &[]).unwrap();
        assert_eq!(dropped.dim, 2 + 1);
    }

    #[test]
    fn out_of_range_is_refused() {
        let e = ipm_kkt_work(&[false], &[false], &[0], &[3], &[], &[]).unwrap_err();
        assert!(matches!(e, KktWorkError::InvalidInput(_)));
        let e = ipm_kkt_work(&[false], &[false], &[0], &[0], &[2], &[0]).unwrap_err();
        assert!(matches!(e, KktWorkError::InvalidInput(_)));
    }
}
