//! Linear-shift repair of a rejected point (#2441 item 1).
//!
//! Provenance. The idea is SCIP's `proposeFeasibleSolution` in
//! `src/scip/cons_nonlinear.c` (SCIP Optimization Suite 10.0.2, Copyright (c)
//! 2002-2026 Zuse Institute Berlin (ZIB), Apache License 2.0; see
//! `THIRD_PARTY_NOTICES.md`): when a point violates a nonlinear row, shift a
//! variable that enters that row linearly by exactly the amount that closes the
//! violation, provided the shift cannot harm any other row. This file is an
//! independent implementation of that idea, written from its description (no SCIP
//! source was translated). Differences from SCIP: the "cannot harm" test is read
//! from the rows themselves (a column may move up only if every other row it
//! enters linearly has no finite bound on the side the move pushes towards, and
//! symmetrically for down) instead of from SCIP's variable locks, and a row with
//! no usable column is left violated rather than abandoning the whole point, so
//! the caller can still offer the partly repaired point as a sub-NLP start.
//!
//! Soundness: nothing here is trusted. The kernel only moves a point; the caller
//! re-evaluates every row and re-verifies the point (`verify_point`) before it can
//! become an incumbent.

/// The input of [`linear_shift_repair`]: a point, its row activities, and the
/// columns of its Jacobian.
///
/// `col_ptr`/`row_idx`/`val` hold the Jacobian at the point column by column
/// (CSC, `n + 1` pointers). `eligible[j]` says column `j` enters EVERY row
/// affinely (its Jacobian column is then constant, so the activities after a
/// shift are exact); only eligible columns move. Row `i` must satisfy
/// `lo[i] <= g[i] <= up[i]`, with `|bound| >= 1e20` meaning no bound.
pub struct ShiftProblem<'a> {
    /// CSC column offsets of the Jacobian (`n + 1`).
    pub col_ptr: &'a [usize],
    /// Row index of each Jacobian entry.
    pub row_idx: &'a [usize],
    /// Value of each Jacobian entry at the point.
    pub val: &'a [f64],
    /// Column enters every row affinely and may move.
    pub eligible: &'a [bool],
    /// Column is integer: a shift is a whole number.
    pub is_int: &'a [bool],
    /// Column lower bounds.
    pub lb: &'a [f64],
    /// Column upper bounds.
    pub ub: &'a [f64],
    /// Objective gradient at the point (minimisation sense): picks the cheapest
    /// of several usable columns.
    pub obj_grad: &'a [f64],
    /// Row lower bounds (`<= -1e20`: none).
    pub lo: &'a [f64],
    /// Row upper bounds (`>= 1e20`: none).
    pub up: &'a [f64],
    /// Row `i` counts as satisfied within `feastol * max(1, |bound|)`.
    pub feastol: f64,
}

/// What [`linear_shift_repair`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct ShiftOutcome {
    /// The shifted point.
    pub x: Vec<f64>,
    /// Row activities at the shifted point, updated linearly.
    pub g: Vec<f64>,
    /// Rows violated at the input point.
    pub rows_violated: usize,
    /// Of those, rows the shifts closed.
    pub rows_repaired: usize,
    /// Columns moved (one per repaired row at most).
    pub shifts: usize,
    /// Maximum row violation (absolute, beyond the bound) at the input point.
    pub max_violation_before: f64,
    /// Maximum row violation at the shifted point.
    pub max_violation_after: f64,
}

const INF: f64 = 1e20;

fn has_lo(v: f64) -> bool {
    v > -INF
}

fn has_up(v: f64) -> bool {
    v < INF
}

/// Absolute violation of `g` against `[lo, up]` (0 inside).
fn violation(g: f64, lo: f64, up: f64) -> f64 {
    if has_lo(lo) && g < lo {
        lo - g
    } else if has_up(up) && g > up {
        g - up
    } else {
        0.0
    }
}

fn within(g: f64, lo: f64, up: f64, feastol: f64) -> bool {
    let lo_ok = !has_lo(lo) || g >= lo - feastol * lo.abs().max(1.0);
    let up_ok = !has_up(up) || g <= up + feastol * up.abs().max(1.0);
    lo_ok && up_ok
}

/// Shift columns that enter violated rows linearly so those rows are satisfied.
///
/// Rows are visited once, in index order (deterministic). For a violated row the
/// required activity change is `target - g[i]`, `target` the violated bound. Each
/// eligible column `j` of the row with coefficient `a != 0` gives the shift
/// `d = need / a`; an integer column rounds `|d|` up (an equality row then needs
/// the rounded shift to be exact), the shifted value must stay inside the
/// column's box, the row must end within its bounds, and every OTHER row the
/// column enters must have no finite bound on the side the shift pushes it
/// towards. Of the usable columns the one with the smallest objective change
/// `obj_grad[j] * d` is moved (ties: smaller `|d|`, then lower index), and every
/// activity it enters is updated. A row with no usable column is left as is.
pub fn linear_shift_repair(p: &ShiftProblem, x: &[f64], g: &[f64]) -> ShiftOutcome {
    let n = x.len();
    let m = g.len();
    assert_eq!(p.col_ptr.len(), n + 1, "col_ptr must have n + 1 entries");
    assert_eq!(p.row_idx.len(), p.val.len(), "row_idx and val must match");
    for (name, len) in [
        ("eligible", p.eligible.len()),
        ("is_int", p.is_int.len()),
        ("lb", p.lb.len()),
        ("ub", p.ub.len()),
        ("obj_grad", p.obj_grad.len()),
    ] {
        assert_eq!(len, n, "{name} must have one entry per column");
    }
    assert_eq!(p.lo.len(), m, "lo must have one entry per row");
    assert_eq!(p.up.len(), m, "up must have one entry per row");

    // Row-wise view of the eligible columns' entries.
    let mut row_ptr = vec![0usize; m + 1];
    for j in 0..n {
        if !p.eligible[j] {
            continue;
        }
        for k in p.col_ptr[j]..p.col_ptr[j + 1] {
            row_ptr[p.row_idx[k] + 1] += 1;
        }
    }
    for i in 0..m {
        row_ptr[i + 1] += row_ptr[i];
    }
    let mut fill = row_ptr.clone();
    let mut row_cols = vec![(0usize, 0.0f64); row_ptr[m]];
    for j in 0..n {
        if !p.eligible[j] {
            continue;
        }
        for k in p.col_ptr[j]..p.col_ptr[j + 1] {
            let i = p.row_idx[k];
            row_cols[fill[i]] = (j, p.val[k]);
            fill[i] += 1;
        }
    }

    let mut x = x.to_vec();
    let mut g = g.to_vec();
    let max_violation_before = (0..m)
        .map(|i| violation(g[i], p.lo[i], p.up[i]))
        .fold(0.0, f64::max);
    let mut rows_violated = 0;
    let mut rows_repaired = 0;
    let mut shifts = 0;
    let violated: Vec<usize> = (0..m)
        .filter(|&i| !within(g[i], p.lo[i], p.up[i], p.feastol))
        .collect();
    rows_violated += violated.len();

    for &i in &violated {
        if within(g[i], p.lo[i], p.up[i], p.feastol) {
            // An earlier shift (on a column this row shares, in its harmless
            // direction) already closed it.
            rows_repaired += 1;
            continue;
        }
        if !g[i].is_finite() {
            continue;
        }
        let target = if has_lo(p.lo[i]) && g[i] < p.lo[i] {
            p.lo[i]
        } else {
            p.up[i]
        };
        let need = target - g[i];
        let is_eq = p.lo[i] == p.up[i];
        // (objective change, |d|, column, d)
        let mut best: Option<(f64, f64, usize, f64)> = None;
        for &(j, a) in &row_cols[row_ptr[i]..row_ptr[i + 1]] {
            if a == 0.0 || !a.is_finite() {
                continue;
            }
            let mut d = need / a;
            if !d.is_finite() || d == 0.0 {
                continue;
            }
            if p.is_int[j] {
                let r = d.abs().ceil() * d.signum();
                if is_eq && (r - d).abs() > 1e-9 * d.abs().max(1.0) {
                    continue;
                }
                d = r;
            }
            let nx = x[j] + d;
            if !(nx >= p.lb[j] && nx <= p.ub[j]) {
                continue;
            }
            if !within(g[i] + a * d, p.lo[i], p.up[i], p.feastol) {
                continue;
            }
            let harmless = (p.col_ptr[j]..p.col_ptr[j + 1]).all(|k| {
                let r = p.row_idx[k];
                if r == i {
                    return true;
                }
                let delta = p.val[k] * d;
                if delta > 0.0 {
                    !has_up(p.up[r])
                } else if delta < 0.0 {
                    !has_lo(p.lo[r])
                } else {
                    true
                }
            });
            if !harmless {
                continue;
            }
            let cost = p.obj_grad[j] * d;
            let cand = (cost, d.abs(), j, d);
            let better = match best {
                None => true,
                Some(b) => (cand.0, cand.1, cand.2) < (b.0, b.1, b.2),
            };
            if better {
                best = Some(cand);
            }
        }
        if let Some((_, _, j, d)) = best {
            x[j] += d;
            for k in p.col_ptr[j]..p.col_ptr[j + 1] {
                g[p.row_idx[k]] += p.val[k] * d;
            }
            shifts += 1;
            rows_repaired += 1;
        }
    }
    let max_violation_after = (0..m)
        .map(|i| violation(g[i], p.lo[i], p.up[i]))
        .fold(0.0, f64::max);
    ShiftOutcome {
        x,
        g,
        rows_violated,
        rows_repaired,
        shifts,
        max_violation_before,
        max_violation_after,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two rows over three columns, given as dense column lists.
    fn csc(cols: &[&[(usize, f64)]]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut ptr = vec![0];
        let (mut ri, mut v) = (vec![], vec![]);
        for c in cols {
            for &(r, a) in *c {
                ri.push(r);
                v.push(a);
            }
            ptr.push(ri.len());
        }
        (ptr, ri, v)
    }

    #[test]
    fn closes_a_violated_row_with_its_linear_slack_column() {
        // Row 0: x0^2 + 2 x1 >= 5 (x0 nonlinear, x1 linear and in no other row).
        // At x = (1, 0): g = 1, needs +4 -> x1 = 2.
        let (cp, ri, v) = csc(&[&[(0, 2.0)], &[(0, 2.0)]]);
        let p = ShiftProblem {
            col_ptr: &cp,
            row_idx: &ri,
            val: &v,
            eligible: &[false, true],
            is_int: &[false, false],
            lb: &[0.0, 0.0],
            ub: &[10.0, 10.0],
            obj_grad: &[0.0, 1.0],
            lo: &[5.0],
            up: &[INF],
            feastol: 1e-9,
        };
        let out = linear_shift_repair(&p, &[1.0, 0.0], &[1.0]);
        assert_eq!(out.x, vec![1.0, 2.0]);
        assert_eq!(out.g, vec![5.0]);
        assert_eq!(
            (out.rows_violated, out.rows_repaired, out.shifts),
            (1, 1, 1)
        );
        assert_eq!(out.max_violation_after, 0.0);
    }

    #[test]
    fn never_moves_a_column_that_is_not_affine_everywhere() {
        // The only column of the violated row is ineligible: nothing moves.
        let (cp, ri, v) = csc(&[&[(0, 1.0)]]);
        let p = ShiftProblem {
            col_ptr: &cp,
            row_idx: &ri,
            val: &v,
            eligible: &[false],
            is_int: &[false],
            lb: &[0.0],
            ub: &[10.0],
            obj_grad: &[0.0],
            lo: &[5.0],
            up: &[INF],
            feastol: 1e-9,
        };
        let out = linear_shift_repair(&p, &[1.0], &[1.0]);
        assert_eq!(out.x, vec![1.0]);
        assert_eq!(out.rows_repaired, 0);
    }

    #[test]
    fn refuses_a_shift_that_pushes_another_row_towards_a_finite_bound() {
        // Row 0 needs x0 up by 1; x0 also enters row 1 (x0 <= 3, coefficient +1),
        // which an increase pushes towards its upper bound -> refused, even though
        // the move would keep row 1 feasible here: the test is the lock rule, as
        // SCIP's, not a look-ahead.
        let (cp, ri, v) = csc(&[&[(0, 1.0), (1, 1.0)]]);
        let p = ShiftProblem {
            col_ptr: &cp,
            row_idx: &ri,
            val: &v,
            eligible: &[true],
            is_int: &[false],
            lb: &[0.0],
            ub: &[10.0],
            obj_grad: &[0.0],
            lo: &[2.0, -INF],
            up: &[INF, 3.0],
            feastol: 1e-9,
        };
        let out = linear_shift_repair(&p, &[1.0], &[1.0, 1.0]);
        assert_eq!(out.x, vec![1.0]);
        assert_eq!(out.rows_repaired, 0);
        // A row bounded only below accepts the increase.
        let lo = [2.0, 0.0];
        let up = [INF, INF];
        let p2 = ShiftProblem {
            lo: &lo,
            up: &up,
            ..p
        };
        let out = linear_shift_repair(&p2, &[1.0], &[1.0, 1.0]);
        assert_eq!(out.x, vec![2.0]);
        assert_eq!(out.g, vec![2.0, 2.0]);
    }

    #[test]
    fn integer_column_rounds_outward_and_equality_needs_an_exact_shift() {
        // Row: 2 y >= 3 at y = 0 -> y = 2 (ceil of 1.5).
        let (cp, ri, v) = csc(&[&[(0, 2.0)]]);
        let base = ShiftProblem {
            col_ptr: &cp,
            row_idx: &ri,
            val: &v,
            eligible: &[true],
            is_int: &[true],
            lb: &[0.0],
            ub: &[5.0],
            obj_grad: &[0.0],
            lo: &[3.0],
            up: &[INF],
            feastol: 1e-9,
        };
        let out = linear_shift_repair(&base, &[0.0], &[0.0]);
        assert_eq!(out.x, vec![2.0]);
        // As an equality 2 y == 3 no integer shift closes it.
        let up = [3.0];
        let eq = ShiftProblem { up: &up, ..base };
        let out = linear_shift_repair(&eq, &[0.0], &[0.0]);
        assert_eq!(out.x, vec![0.0]);
        assert_eq!(out.rows_repaired, 0);
    }

    #[test]
    fn respects_the_column_box_and_prefers_the_cheaper_column() {
        // Row: x0 + x1 >= 4 at (0, 0); x0 <= 1 cannot close it, x1 can.
        let (cp, ri, v) = csc(&[&[(0, 1.0)], &[(0, 1.0)]]);
        let p = ShiftProblem {
            col_ptr: &cp,
            row_idx: &ri,
            val: &v,
            eligible: &[true, true],
            is_int: &[false, false],
            lb: &[0.0, 0.0],
            ub: &[1.0, 10.0],
            obj_grad: &[0.0, 5.0],
            lo: &[4.0],
            up: &[INF],
            feastol: 1e-9,
        };
        let out = linear_shift_repair(&p, &[0.0, 0.0], &[0.0]);
        assert_eq!(out.x, vec![0.0, 4.0]);
        // With both boxes wide, the cheaper column (x0, gradient 0) moves.
        let ub = [10.0, 10.0];
        let p2 = ShiftProblem { ub: &ub, ..p };
        let out = linear_shift_repair(&p2, &[0.0, 0.0], &[0.0]);
        assert_eq!(out.x, vec![4.0, 0.0]);
    }
}
