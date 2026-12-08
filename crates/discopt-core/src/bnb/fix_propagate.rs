//! Fix-and-propagate primal dives over linear rows (#2471): clique fixing and a
//! violation-driven shift-and-propagate.
//!
//! Provenance. Written for discopt from the published descriptions of SCIP's
//! `clique` heuristic (fix binaries along a clique cover, propagating after each
//! fixing) and `shiftandpropagate` (Berthold & Hendel, "Shift-and-propagate",
//! J. Heuristics 21, 2015: fix integer columns one at a time to the value that
//! most reduces the violation of the rows at the current point, propagating each
//! fixing). No SCIP source was translated. The bound propagation is the
//! HiGHS-derived [`Domain`] port already in this crate (MIT, see
//! `THIRD_PARTY_NOTICES.md` and `lp/highs_cutgen/domain.rs`).
//!
//! Why: on the 233 MINLPLib instances where discopt found no point in 30 s and
//! SCIP did (#2471), SCIP's first point came from `clique` on 29 and
//! `shiftandpropagate` on 10, at the root, in milliseconds.
//!
//! Soundness: nothing here is trusted. The rows are only the model's LINEAR rows;
//! nonlinear rows are not seen at all. A returned point is a candidate: the caller
//! polishes its continuous part and verifies every row, bound and integrality on the
//! declared model before it may become an incumbent.

use crate::lp::highs_cutgen::domain::{BoundType, Domain, DomainChange, DomainModel, Reason};
use std::sync::Arc;
use std::time::Instant;

/// Which dive [`fix_and_propagate_rows`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiveMode {
    /// Fix one binary to 1 per set-packing/partitioning row (best objective first),
    /// then finish the remaining integer columns as [`DiveMode::Shift`] does.
    Clique,
    /// Shift-and-propagate over every integer column.
    Shift,
}

/// What a dive did: the candidate (if it completed) and its effort counters.
#[derive(Clone, Debug, Default)]
pub struct DiveOutcome {
    /// The point, every integer column fixed; `None` when the dive gave up.
    pub x: Option<Vec<f64>>,
    /// Set-packing rows used as cliques.
    pub cliques: usize,
    /// Columns fixed by the dive (not by propagation).
    pub fixings: usize,
    /// Fixings undone after propagation proved them infeasible.
    pub backtracks: usize,
    /// Why the dive stopped early, if it did.
    pub stopped: Option<&'static str>,
}

const FEASTOL: f64 = 1e-6;

fn viol(act: f64, lo: f64, up: f64) -> f64 {
    if act < lo - FEASTOL {
        lo - act
    } else if act > up + FEASTOL {
        act - up
    } else {
        0.0
    }
}

struct Csr<'a> {
    ptr: &'a [usize],
    idx: &'a [usize],
    val: &'a [f64],
}

/// The dive's state: the domain plus a point kept inside it and its row activities.
struct Dive<'a> {
    d: Domain,
    rows: Csr<'a>,
    col_ptr: Vec<usize>,
    col_row: Vec<usize>,
    col_val: Vec<f64>,
    lo: &'a [f64],
    up: &'a [f64],
    c: &'a [f64],
    is_int: &'a [bool],
    x: Vec<f64>,
    act: Vec<f64>,
    deadline: Option<Instant>,
    out: DiveOutcome,
}

fn clamp(v: f64, lb: f64, ub: f64) -> f64 {
    let v = if v < lb { lb } else { v };
    if v > ub {
        ub
    } else {
        v
    }
}

impl<'a> Dive<'a> {
    fn expired(&self) -> bool {
        self.deadline.is_some_and(|t| Instant::now() >= t)
    }

    fn set_x(&mut self, j: usize, v: f64) {
        let dv = v - self.x[j];
        if dv != 0.0 {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                self.act[self.col_row[k]] += self.col_val[k] * dv;
            }
            self.x[j] = v;
        }
    }

    /// Re-clamp the point into the (propagated) domain.
    fn sync(&mut self) {
        for j in 0..self.x.len() {
            let (lb, ub) = (self.d.col_lower[j], self.d.col_upper[j]);
            let xj = self.x[j];
            if xj < lb || xj > ub {
                let mut v = clamp(xj, lb, ub);
                if self.is_int[j] && v.is_finite() {
                    v = clamp(v.round(), lb.ceil(), ub.floor());
                }
                if v.is_finite() {
                    self.set_x(j, v);
                }
            }
        }
    }

    /// Fix column `j` to `v` and propagate. On infeasibility the fixing is undone
    /// and `false` returned.
    fn fix(&mut self, j: usize, v: f64) -> bool {
        self.out.fixings += 1;
        self.d.change_bound(
            DomainChange {
                boundval: v,
                column: j,
                boundtype: BoundType::Lower,
            },
            Reason::Branching,
        );
        if !self.d.infeasible() {
            self.d.change_bound(
                DomainChange {
                    boundval: v,
                    column: j,
                    boundtype: BoundType::Upper,
                },
                Reason::Unspecified,
            );
        }
        if !self.d.infeasible() {
            self.d.propagate();
        }
        if self.d.infeasible() {
            self.d.backtrack();
            self.d.propagate();
            self.out.backtracks += 1;
            return false;
        }
        self.sync();
        self.set_x(j, v);
        true
    }

    /// The violation change of moving column `j` to `v` at the current point.
    fn score(&self, j: usize, v: f64) -> f64 {
        let dv = v - self.x[j];
        let mut s = 0.0;
        for k in self.col_ptr[j]..self.col_ptr[j + 1] {
            let r = self.col_row[k];
            let a = self.act[r];
            s += viol(a + self.col_val[k] * dv, self.lo[r], self.up[r])
                - viol(a, self.lo[r], self.up[r]);
        }
        s
    }

    /// Candidate values for integer column `j`, best (lowest violation, then
    /// objective) first.
    fn candidates(&self, j: usize) -> Vec<f64> {
        let (lb, ub) = (self.d.col_lower[j], self.d.col_upper[j]);
        let (lbi, ubi) = (lb.ceil(), ub.floor());
        let mut vals: Vec<f64> = Vec::with_capacity(8);
        let mut push = |v: f64| {
            if v.is_finite() && v >= lbi && v <= ubi && !vals.contains(&v) {
                vals.push(v);
            }
        };
        push(clamp(self.x[j].round(), lbi, ubi));
        push(lbi);
        push(ubi);
        // The value that would just repair each violated row this column enters.
        for k in self.col_ptr[j]..self.col_ptr[j + 1] {
            let r = self.col_row[k];
            let a = self.act[r];
            let cv = self.col_val[k];
            let need = if a < self.lo[r] - FEASTOL {
                self.lo[r] - a
            } else if a > self.up[r] + FEASTOL {
                self.up[r] - a
            } else {
                continue;
            };
            let t = self.x[j] + need / cv;
            if t.is_finite() {
                push(clamp(t.round(), lbi, ubi));
                push(clamp(
                    if need / cv > 0.0 { t.ceil() } else { t.floor() },
                    lbi,
                    ubi,
                ));
            }
        }
        let mut scored: Vec<(f64, f64, f64)> = vals
            .into_iter()
            .map(|v| (self.score(j, v), self.c[j] * v, v))
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        scored.into_iter().map(|t| t.2).collect()
    }

    /// Fix every unfixed integer column, most-constrained first.
    fn shift(&mut self) -> bool {
        let n = self.x.len();
        let mut order: Vec<usize> = (0..n).filter(|&j| self.is_int[j]).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(self.col_ptr[j + 1] - self.col_ptr[j]));
        for j in order {
            if self.expired() {
                self.out.stopped = Some("deadline");
                return false;
            }
            let (lb, ub) = (self.d.col_lower[j], self.d.col_upper[j]);
            if lb.ceil() > ub.floor() {
                self.out.stopped = Some("empty integer domain");
                return false;
            }
            if lb == ub {
                self.set_x(j, lb);
                continue;
            }
            let cands = self.candidates(j);
            let mut done = false;
            for v in cands.into_iter().take(3) {
                if self.fix(j, v) {
                    done = true;
                    break;
                }
            }
            if !done {
                self.out.stopped = Some("every candidate value propagated infeasible");
                return false;
            }
        }
        true
    }

    /// Set-packing / partitioning rows over binaries: `sum x <= 1` (or `== 1`) after
    /// dividing by the common coefficient. Returns `(row, partitioning)`.
    fn cliques(&self) -> Vec<(usize, bool)> {
        let mut out = Vec::new();
        for r in 0..self.lo.len() {
            let (s, e) = (self.rows.ptr[r], self.rows.ptr[r + 1]);
            if e - s < 2 {
                continue;
            }
            let a0 = self.rows.val[s];
            if a0 == 0.0 {
                continue;
            }
            let binary = |j: usize| {
                self.is_int[j] && self.d.col_lower[j] >= 0.0 && self.d.col_upper[j] <= 1.0
            };
            if !(s..e).all(|k| self.rows.val[k] == a0 && binary(self.rows.idx[k])) {
                continue;
            }
            // In units of the common coefficient: lo/a0 <= sum x <= up/a0 (flipped
            // when a0 < 0).
            let (l, u) = if a0 > 0.0 {
                (self.lo[r] / a0, self.up[r] / a0)
            } else {
                (self.up[r] / a0, self.lo[r] / a0)
            };
            if (u - 1.0).abs() <= 1e-9 {
                out.push((r, (l - 1.0).abs() <= 1e-9));
            }
        }
        // Partitioning rows first (they must get a one), then longer rows.
        out.sort_by_key(|&(r, p)| {
            (
                !p,
                std::cmp::Reverse(self.rows.ptr[r + 1] - self.rows.ptr[r]),
            )
        });
        out
    }

    fn clique_pass(&mut self) -> bool {
        let cl = self.cliques();
        self.out.cliques = cl.len();
        for (r, _) in cl {
            if self.expired() {
                self.out.stopped = Some("deadline");
                return false;
            }
            let (s, e) = (self.rows.ptr[r], self.rows.ptr[r + 1]);
            if (s..e).any(|k| self.d.col_lower[self.rows.idx[k]] >= 1.0) {
                continue;
            }
            let mut free: Vec<usize> = (s..e)
                .map(|k| self.rows.idx[k])
                .filter(|&j| self.d.col_upper[j] >= 1.0)
                .collect();
            free.sort_by(|&a, &b| self.c[a].total_cmp(&self.c[b]));
            for &j in free.iter().take(3) {
                if self.fix(j, 1.0) {
                    break;
                }
            }
        }
        true
    }
}

/// Run one dive over `lo <= A x <= up`, `l <= x <= u` (CSR `A`, `f64` infinities;
/// `c` the minimisation objective's linear part, used only to break ties). The
/// point starts at `start` (else the bound nearest zero). Continuous columns are
/// only moved into their propagated domain; a caller completes them.
#[allow(clippy::too_many_arguments)]
pub fn fix_and_propagate_rows(
    row_ptr: &[usize],
    row_idx: &[usize],
    row_val: &[f64],
    lo: &[f64],
    up: &[f64],
    l: &[f64],
    u: &[f64],
    c: &[f64],
    is_int: &[bool],
    start: Option<&[f64]>,
    mode: DiveMode,
    deadline: Option<Instant>,
) -> DiveOutcome {
    let n = l.len();
    let m = lo.len();
    assert_eq!(
        row_ptr.len(),
        m + 1,
        "row_ptr has {} entries, expected {}",
        row_ptr.len(),
        m + 1
    );
    assert!(
        u.len() == n && c.len() == n && is_int.len() == n,
        "column arrays disagree"
    );
    assert!(up.len() == m, "row arrays disagree");
    assert!(row_idx.iter().all(|&j| j < n), "row index out of range");
    let rows_vec: Vec<(Vec<usize>, Vec<f64>)> = (0..m)
        .map(|r| {
            let (s, e) = (row_ptr[r], row_ptr[r + 1]);
            (row_idx[s..e].to_vec(), row_val[s..e].to_vec())
        })
        .collect();
    let model = DomainModel::from_rows(n, &rows_vec, lo.to_vec(), up.to_vec(), is_int.to_vec());
    let col_ptr = model.a_start.clone();
    let col_row = model.a_index.clone();
    let col_val = model.a_value.clone();
    let mut d = Domain::new(Arc::new(model), l, u, FEASTOL, 1e-9);
    d.propagate();
    let mut out = DiveOutcome::default();
    if d.infeasible() {
        out.stopped = Some("root propagation infeasible");
        return out;
    }
    let mut x = vec![0.0; n];
    for j in 0..n {
        let (lb, ub) = (d.col_lower[j], d.col_upper[j]);
        let s = start.map_or(0.0, |s| s[j]);
        let mut v = clamp(if s.is_finite() { s } else { 0.0 }, lb, ub);
        if is_int[j] && v.is_finite() {
            v = clamp(v.round(), lb.ceil(), ub.floor());
        }
        x[j] = if v.is_finite() { v } else { 0.0 };
    }
    let mut act = vec![0.0; m];
    for r in 0..m {
        for k in row_ptr[r]..row_ptr[r + 1] {
            act[r] += row_val[k] * x[row_idx[k]];
        }
    }
    let mut dive = Dive {
        d,
        rows: Csr {
            ptr: row_ptr,
            idx: row_idx,
            val: row_val,
        },
        col_ptr,
        col_row,
        col_val,
        lo,
        up,
        c,
        is_int,
        x,
        act,
        deadline,
        out,
    };
    let ok = (mode != DiveMode::Clique || dive.clique_pass()) && dive.shift();
    dive.sync();
    let mut out = dive.out;
    if ok {
        out.x = Some(dive.x);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr(rows: &[Vec<(usize, f64)>]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut p = vec![0];
        let (mut i, mut v) = (vec![], vec![]);
        for r in rows {
            for &(j, a) in r {
                i.push(j);
                v.push(a);
            }
            p.push(i.len());
        }
        (p, i, v)
    }

    fn feasible(rows: &[Vec<(usize, f64)>], lo: &[f64], up: &[f64], x: &[f64]) -> bool {
        rows.iter().enumerate().all(|(r, row)| {
            let a: f64 = row.iter().map(|&(j, v)| v * x[j]).sum();
            a >= lo[r] - 1e-9 && a <= up[r] + 1e-9
        })
    }

    #[test]
    fn clique_dive_satisfies_partitioning_and_cover_rows() {
        // Three assignment rows (each picks exactly one of a pair), and a cover row
        // that forbids picking all the "first" columns.
        let rows = vec![
            vec![(0, 1.0), (1, 1.0)],
            vec![(2, 1.0), (3, 1.0)],
            vec![(4, 1.0), (5, 1.0)],
            vec![(0, 1.0), (2, 1.0), (4, 1.0)],
        ];
        let lo = [1.0, 1.0, 1.0, f64::NEG_INFINITY];
        let up = [1.0, 1.0, 1.0, 2.0];
        let (p, i, v) = csr(&rows);
        let l = [0.0; 6];
        let u = [1.0; 6];
        let c = [-1.0, 0.0, -1.0, 0.0, -1.0, 0.0];
        let ii = [true; 6];
        for mode in [DiveMode::Clique, DiveMode::Shift] {
            let out =
                fix_and_propagate_rows(&p, &i, &v, &lo, &up, &l, &u, &c, &ii, None, mode, None);
            let x = out.x.expect("dive completes");
            assert!(feasible(&rows, &lo, &up, &x), "{mode:?}: {x:?}");
            assert!(x.iter().all(|&t| t == 0.0 || t == 1.0));
        }
    }

    #[test]
    fn shift_dive_repairs_a_knapsack_equality() {
        // 3 x0 + 5 x1 + 7 x2 == 22 over 0..5 integers (e.g. 3*5+7*1 = 22).
        let rows = vec![vec![(0, 3.0), (1, 5.0), (2, 7.0)]];
        let (p, i, v) = csr(&rows);
        let out = fix_and_propagate_rows(
            &p,
            &i,
            &v,
            &[22.0],
            &[22.0],
            &[0.0; 3],
            &[5.0; 3],
            &[0.0; 3],
            &[true; 3],
            None,
            DiveMode::Shift,
            None,
        );
        let x = out.x.expect("dive completes");
        assert!(feasible(&rows, &[22.0], &[22.0], &x), "{x:?}");
    }

    #[test]
    fn infeasible_rows_give_no_point() {
        // x0 + x1 >= 3 over binaries.
        let rows = vec![vec![(0, 1.0), (1, 1.0)]];
        let (p, i, v) = csr(&rows);
        let out = fix_and_propagate_rows(
            &p,
            &i,
            &v,
            &[3.0],
            &[f64::INFINITY],
            &[0.0; 2],
            &[1.0; 2],
            &[0.0; 2],
            &[true; 2],
            None,
            DiveMode::Shift,
            None,
        );
        assert!(out.x.is_none());
        assert!(out.stopped.is_some());
    }
}
