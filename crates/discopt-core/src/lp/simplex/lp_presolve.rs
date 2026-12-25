//! LP presolve with a primal, dual and basis postsolve, for the pure-LP route.
//!
//! The MILP presolve (`bnb::milp_presolve`) postsolves the primal point only, so a
//! pure LP solved through it has to be re-solved from scratch on the original
//! problem to get a basis and duals: measured on neos-799711, a basis rebuilt from
//! the postsolved point is dual infeasible and the re-solve takes the full cold
//! 34,904 pivots. This module keeps the rules whose dual and basis postsolve is
//! known (HiGHS `HPresolve` / `HighsPostsolveStack`, Galabova and Hall), records
//! enough at each reduction to undo it for `x`, the row duals `y`, the reduced
//! costs `z` and the basis statuses, and hands the original LP a start basis that
//! is optimal up to round-off.
//!
//! Rules (in HiGHS terms): fixed column, empty row, empty column (dual fixing of a
//! column with no rows), row singleton (turned into a column bound), doubleton
//! equation, and free column substitution (an implied-free column eliminated from an
//! equation). On neos-799711 these five carry 27 of the 33 s the full MILP rule
//! set saves (engine 43.6 s unpresolved, 16.8 s with these, 10.5 s with all).
//!
//! Soundness does not rest on this module: [`solve_presolved`] solves the reduced
//! LP only to get a START basis for the ORIGINAL LP, and the answer is the warm
//! solve of the original from that basis. A wrong reduction or postsolve costs
//! pivots (or a cold fallback inside the warm solve), never a wrong answer.
//!
//! Undoing the reductions in reverse order keeps `z` exact incrementally: undoing
//! the substitution of `x_s` through row `r` with `x_s` basic sets
//! `y_r = z'_s / a_rs` (`z'_s` the reduced cost of `x_s` over the rows already
//! restored) and leaves every other column's `z` unchanged; the doubleton case
//! where `x_t` becomes basic instead moves only `z_s` and `z_t`. So each undo needs
//! the column of the removed variable and its cost as they were when it was
//! removed, which the stack stores.
//!
//! Provenance: the rules, their accept tests and their postsolve follow HiGHS's
//! presolve (`highs/presolve/HPresolve.cpp`, `HighsPostsolveStack`), and
//! `Work::dependent_equations` is a Rust translation of HiGHS 1.16's
//! `removeDependentEquations` (`highs/presolve/HPresolveDependent.cpp`), all from
//! HiGHS (https://github.com/ERGO-Code/HiGHS), Copyright (c) HiGHS, MIT License,
//! modified for discopt. See `THIRD_PARTY_NOTICES.md` at the repository root for the
//! license text, and `lp/highs_cutgen/mod.rs` for why HiGHS is ported rather than
//! linked.

use crate::lp::basis::{Basis, AT_LOWER, AT_UPPER, BASIC};
use crate::lp::simplex::scaled_problem::cold_dual_csc;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::{solve_lp_warm_csc, LpSolve, LpStatus, SimplexOptions};

/// The LP engine's infinity sentinel.
const INF: f64 = 1e20;
/// Coefficients at most this (absolute) are never divided by.
const TINY: f64 = 1e-9;
/// ... nor ones at most this fraction of their row's largest.
const NOISE_REL: f64 = 1e-7;
/// HiGHS `presolve_pivot_threshold`.
const PIVOT_THRESHOLD: f64 = 0.01;
/// HiGHS `presolve_substitution_maxfillin`.
const MAX_FILLIN: i64 = 10;

/// An LP in row form: `lo <= A x <= up`, `l <= x <= u`, minimize `c x`. Infinite
/// sides are `f64::INFINITY` (or anything at or beyond the `1e20` sentinel).
#[derive(Debug, Clone)]
pub struct RowLp {
    /// Columns.
    pub n: usize,
    /// Rows as `(column, coefficient)` lists.
    pub rows: Vec<Vec<(usize, f64)>>,
    /// Row lower sides.
    pub lo: Vec<f64>,
    /// Row upper sides.
    pub up: Vec<f64>,
    /// Costs.
    pub c: Vec<f64>,
    /// Column lower bounds.
    pub l: Vec<f64>,
    /// Column upper bounds.
    pub u: Vec<f64>,
}

/// Counts of the reductions applied.
#[derive(Debug, Clone, Default)]
pub struct LpPresolveStats {
    /// Fixed columns removed.
    pub fixed_cols: usize,
    /// Empty columns fixed at their cost-preferred bound.
    pub empty_cols: usize,
    /// Empty rows removed.
    pub empty_rows: usize,
    /// Singleton rows turned into bounds.
    pub singleton_rows: usize,
    /// Doubleton equations substituted out.
    pub doubleton_eqs: usize,
    /// Implied-free columns substituted out of equations.
    pub free_substitutions: usize,
    /// Equations removed as linearly dependent ([`Work::dependent_equations`]).
    pub dependent_eqs: usize,
    /// Passes run.
    pub passes: usize,
}

#[derive(Debug, Clone)]
enum Op {
    /// Column `j` fixed at `v`; `col` its entries and `c` its cost at the time.
    Fix {
        j: usize,
        v: f64,
        c: f64,
        col: Vec<(usize, f64)>,
    },
    /// Row `r` emptied.
    EmptyRow { r: usize },
    /// Equation `r` removed as a linear combination of the alive equations.
    Dependent { r: usize },
    /// Row `r`, `lo <= a x_j <= up`, moved into `x_j`'s bounds `(ol, ou)` -> `(nl, nu)`.
    Singleton {
        r: usize,
        j: usize,
        a: f64,
        ol: f64,
        ou: f64,
        nl: f64,
        nu: f64,
    },
    /// `a x_s + b x_t = rhs` (row `r`): `x_s` substituted out, `x_t`'s bounds
    /// `(ol, ou)` before the transfer of `x_s`'s.
    Doubleton {
        r: usize,
        s: usize,
        t: usize,
        a: f64,
        b: f64,
        rhs: f64,
        ol: f64,
        ou: f64,
        c: f64,
        col: Vec<(usize, f64)>,
    },
    /// `a x_s + sum terms = rhs` (row `r`): implied-free `x_s` substituted out.
    Free {
        r: usize,
        s: usize,
        a: f64,
        rhs: f64,
        terms: Vec<(usize, f64)>,
        c: f64,
        col: Vec<(usize, f64)>,
    },
}

/// A presolved LP and the stack that undoes it.
#[derive(Debug, Clone)]
pub struct LpPresolved {
    /// The reduced LP.
    pub lp: RowLp,
    /// Original index of each reduced column.
    pub keep_cols: Vec<usize>,
    /// Original index of each reduced row.
    pub keep_rows: Vec<usize>,
    /// Objective constant of the reduced LP.
    pub offset: f64,
    /// Counts.
    pub stats: LpPresolveStats,
    ops: Vec<Op>,
    n_orig: usize,
    m_orig: usize,
}

// Test-only: bypass the `implied_free` cache, and count its hits, so a test can pin
// that cached and uncached presolves are identical.
#[cfg(test)]
thread_local! {
    static IMPLIED_FREE_CACHE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static IMPLIED_FREE_CACHE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FROZEN_COEF_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FROZEN_COEF_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static FROZEN_COEF_STALE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn frozen_coef_off_for_test() -> bool {
    FROZEN_COEF_OFF.with(|c| c.get())
}
#[cfg(not(test))]
#[inline(always)]
fn frozen_coef_off_for_test() -> bool {
    false
}
#[cfg(test)]
fn implied_free_cache_off_for_test() -> bool {
    IMPLIED_FREE_CACHE_OFF.with(|c| c.get())
}
#[cfg(not(test))]
#[inline(always)]
fn implied_free_cache_off_for_test() -> bool {
    false
}

fn inf_lo(v: f64) -> f64 {
    if v <= -INF {
        f64::NEG_INFINITY
    } else {
        v
    }
}
fn inf_up(v: f64) -> f64 {
    if v >= INF {
        f64::INFINITY
    } else {
        v
    }
}

struct Work {
    n: usize,
    rows: Vec<Vec<(usize, f64)>>,
    lo: Vec<f64>,
    up: Vec<f64>,
    row_alive: Vec<bool>,
    col_rows: Vec<Vec<usize>>,
    col_alive: Vec<bool>,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    offset: f64,
    ops: Vec<Op>,
    stats: LpPresolveStats,
    /// Proven infeasible or unbounded: the caller solves the original instead.
    give_up: bool,
    tol: f64,
    /// Scratch marker over columns (all false between uses).
    in_r: Vec<bool>,
    /// Entries of each column in alive rows.
    col_count: Vec<usize>,
    /// Cached activity range of each row, `(min, #inf, max, #inf)`, valid while
    /// `act_ok`: cleared when the row's entries or one of its columns' bounds change.
    act: Vec<(f64, usize, f64, usize)>,
    act_ok: Vec<bool>,
    /// [`Work::implied_free`] per column, with the `ops.len()` it was computed at.
    /// Every reduction records an op, so an entry is current while no op has been
    /// pushed since, and the cached answer is exactly the one a fresh test returns.
    implied_free_at: Vec<(usize, bool)>,
    /// `col_coef[j][i]`: the coefficient of column `j` in row `col_rows[j][i]` (its
    /// first entry there) when the pass started, for `i < col_coef[j].len()`. Within a
    /// pass `col_rows[j]` only grows at the end, so that prefix still names the same
    /// rows; [`Work::coef_in_row`] uses it while the row is not `row_dirty`.
    col_coef: Vec<Vec<f64>>,
    /// Row `q`'s entries changed since the pass started (`remove_entry`,
    /// `cancel_entry`, `substitute`).
    row_dirty: Vec<bool>,
}

impl Work {
    fn new(lp: &RowLp, tol: f64) -> Work {
        let mut col_rows = vec![Vec::new(); lp.n];
        let mut col_count = vec![0usize; lp.n];
        let mut rows = Vec::with_capacity(lp.rows.len());
        for (r, row) in lp.rows.iter().enumerate() {
            let mut kept: Vec<(usize, f64)> = Vec::with_capacity(row.len());
            for &(j, a) in row {
                if a != 0.0 {
                    kept.push((j, a));
                    col_rows[j].push(r);
                    col_count[j] += 1;
                }
            }
            rows.push(kept);
        }
        let m = rows.len();
        Work {
            n: lp.n,
            rows,
            lo: lp.lo.iter().map(|&v| inf_lo(v)).collect(),
            up: lp.up.iter().map(|&v| inf_up(v)).collect(),
            row_alive: vec![true; lp.rows.len()],
            col_rows,
            col_alive: vec![true; lp.n],
            c: lp.c.clone(),
            l: lp.l.iter().map(|&v| inf_lo(v)).collect(),
            u: lp.u.iter().map(|&v| inf_up(v)).collect(),
            offset: 0.0,
            ops: Vec::new(),
            stats: LpPresolveStats::default(),
            give_up: false,
            tol,
            in_r: vec![false; lp.n],
            col_count,
            act: vec![(0.0, 0, 0.0, 0); m],
            act_ok: vec![false; m],
            implied_free_at: vec![(usize::MAX, false); lp.n],
            col_coef: vec![Vec::new(); lp.n],
            row_dirty: vec![true; m],
        }
    }

    /// The coefficient of column `s` in row `q = col_rows[s][i]`: the first entry of
    /// `s` in `rows[q]`, exactly what `rows[q].iter().find(|e| e.0 == s)` returns. Read
    /// from `col_coef` while row `q` is unchanged since the pass started, else found by
    /// a scan of the row. The scan alone made `implied_free` quadratic on long equality
    /// rows: on OR-Library `sppnw05` (71 rows of ~28,000 entries, 288,507 columns) one
    /// pass scanned ~7 rows of 28,000 for each column, 54 of the route's 55 s, while
    /// the simplex took 0.34 s.
    fn coef_in_row(&self, s: usize, i: usize, q: usize) -> Option<f64> {
        if !self.row_dirty[q] && i < self.col_coef[s].len() && !frozen_coef_off_for_test() {
            #[cfg(test)]
            FROZEN_COEF_HITS.with(|c| c.set(c.get() + 1));
            let a = self.col_coef[s][i];
            // A row without an entry for `s` is recorded as NaN (never a coefficient).
            let frozen = if a.is_nan() { None } else { Some(a) };
            // Every frozen read in a test build is checked against the scan it replaces.
            #[cfg(test)]
            {
                let scan = self.rows[q].iter().find(|e| e.0 == s).map(|e| e.1);
                assert_eq!(
                    frozen.map(f64::to_bits),
                    scan.map(f64::to_bits),
                    "col {s} row {q}"
                );
            }
            return frozen;
        }
        let scan = self.rows[q].iter().find(|e| e.0 == s).map(|e| e.1);
        // Count the reads where the frozen value would have been wrong: the dirty mark
        // is what kept it out (the test asserts such reads happen).
        #[cfg(test)]
        if self.row_dirty[q] && i < self.col_coef[s].len() {
            let a = self.col_coef[s][i];
            let frozen = if a.is_nan() { None } else { Some(a) };
            if frozen.map(f64::to_bits) != scan.map(f64::to_bits) {
                FROZEN_COEF_STALE.with(|c| c.set(c.get() + 1));
            }
        }
        scan
    }

    /// Record `col_coef` for the pass that starts now (after `col_rows` was cleaned:
    /// alive rows only, sorted, no repeats). Rows are walked in index order, so each
    /// column's coefficients arrive in `col_rows` order; a listed row with no entry for
    /// the column (cancelled earlier) is recorded as NaN.
    fn freeze_coefficients(&mut self) {
        for j in 0..self.n {
            self.col_coef[j].clear();
        }
        for q in 0..self.rows.len() {
            if !self.row_alive[q] {
                continue;
            }
            for &(k, a) in &self.rows[q] {
                if !self.col_alive[k] {
                    continue;
                }
                let (list, coef) = (&self.col_rows[k], &mut self.col_coef[k]);
                // A repeat of `k` within row `q`: the first entry was recorded.
                if coef.last().is_some() && list[coef.len() - 1] == q {
                    continue;
                }
                while coef.len() < list.len() && list[coef.len()] < q {
                    coef.push(f64::NAN);
                }
                if coef.len() < list.len() && list[coef.len()] == q {
                    coef.push(a);
                }
            }
        }
        for j in 0..self.n {
            let want = self.col_rows[j].len();
            if self.col_alive[j] {
                self.col_coef[j].resize(want, f64::NAN);
            }
        }
        for d in self.row_dirty.iter_mut() {
            *d = false;
        }
    }

    /// Row `r` leaves the problem.
    fn kill_row(&mut self, r: usize) {
        self.row_alive[r] = false;
        for &(k, _) in &self.rows[r] {
            self.col_count[k] -= 1;
        }
    }

    /// Column `j`'s bounds changed: its rows' cached activities are stale.
    fn bounds_changed(&mut self, j: usize) {
        for &q in &self.col_rows[j] {
            self.act_ok[q] = false;
        }
    }

    fn feas(&self, v: f64) -> f64 {
        if v.is_finite() {
            self.tol * (1.0 + v.abs())
        } else {
            self.tol
        }
    }

    /// Entries of column `j` in alive rows other than `skip`.
    fn column(&self, j: usize, skip: usize) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        // `col_rows` can list a row twice (an entry cancelled, then filled in again).
        let mut qs = self.col_rows[j].clone();
        qs.sort_unstable();
        qs.dedup();
        for q in qs {
            if q == skip || !self.row_alive[q] {
                continue;
            }
            if let Some(&(_, a)) = self.rows[q].iter().find(|e| e.0 == j) {
                out.push((q, a));
            }
        }
        out
    }

    fn remove_entry(&mut self, q: usize, j: usize) -> Option<f64> {
        let p = self.rows[q].iter().position(|e| e.0 == j)?;
        self.row_dirty[q] = true;
        self.col_count[j] -= 1;
        self.act_ok[q] = false;
        Some(self.rows[q].swap_remove(p).1)
    }

    fn fix_col(&mut self, j: usize, v: f64) {
        let col = self.column(j, usize::MAX);
        self.ops.push(Op::Fix {
            j,
            v,
            c: self.c[j],
            col: col.clone(),
        });
        self.col_alive[j] = false;
        self.offset += self.c[j] * v;
        for (q, a) in col {
            self.remove_entry(q, j);
            if self.lo[q].is_finite() {
                self.lo[q] -= a * v;
            }
            if self.up[q].is_finite() {
                self.up[q] -= a * v;
            }
        }
    }

    /// Entry `pos` of row `q` has just been updated by a substitution and may have
    /// cancelled to round-off. An exact zero is removed. A nonzero `|v| <= 1e-12` on a
    /// column with a finite box is removed too, with the row's sides relaxed by the
    /// term's reach `|v| max(|l_k|, |u_k|)` (an equation becomes that narrow range), so
    /// the reduced LP is a relaxation of the row; on an unbounded column it is kept.
    /// The MILP presolve's `cancel_entry` rule, which keeps equations exact for its
    /// rebuild; this LP has no such constraint.
    ///
    /// Leaving the residue in was a bug: a substitution left `-3.3e-16 x_3 = -4.4e-16`
    /// as the only row of a reduced LP, the solve took it at face value
    /// (`x_3 = 4/3`), and the reduced optimum was -32.33 against the original's -32.5
    /// (`dependent_equations_keep_the_lp_answer`'s instance). The route re-solves the
    /// original warm, which hid it.
    fn cancel_entry(&mut self, q: usize, pos: usize) {
        let (k, v) = self.rows[q][pos];
        if v != 0.0 {
            if v.abs() > 1e-12 {
                return;
            }
            let reach = self.l[k].abs().max(self.u[k].abs());
            if !reach.is_finite() {
                return;
            }
            let slack = v.abs() * reach * (1.0 + 1e-12) + f64::MIN_POSITIVE;
            if self.lo[q].is_finite() {
                self.lo[q] -= slack;
            }
            if self.up[q].is_finite() {
                self.up[q] += slack;
            }
        }
        self.rows[q].swap_remove(pos);
        self.row_dirty[q] = true;
        self.col_count[k] -= 1;
        self.act_ok[q] = false;
    }

    fn is_noise(&self, r: usize, a: f64) -> bool {
        let mx = self.rows[r].iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
        a.abs() <= TINY || a.abs() <= NOISE_REL * mx
    }

    /// `a x_k`'s range over `x_k`'s bounds.
    fn contribution(&self, k: usize, a: f64) -> (f64, f64) {
        if a > 0.0 {
            (a * self.l[k], a * self.u[k])
        } else {
            (a * self.u[k], a * self.l[k])
        }
    }

    /// Activity range of row `q`, `(min, #inf, max, #inf)`, cached.
    fn activity(&mut self, q: usize) -> (f64, usize, f64, usize) {
        if !self.act_ok[q] {
            let (mut mn, mut nmn, mut mx, mut nmx) = (0.0, 0usize, 0.0, 0usize);
            for &(k, a) in &self.rows[q] {
                let (lo_c, hi_c) = self.contribution(k, a);
                if lo_c.is_finite() {
                    mn += lo_c;
                } else {
                    nmn += 1;
                }
                if hi_c.is_finite() {
                    mx += hi_c;
                } else {
                    nmx += 1;
                }
            }
            self.act[q] = (mn, nmn, mx, nmx);
            self.act_ok[q] = true;
        }
        self.act[q]
    }

    /// Activity range of row `q` without column `s` (coefficient `a`).
    fn residual(&mut self, q: usize, s: usize, a: f64) -> (f64, usize, f64, usize) {
        let (mut mn, mut nmn, mut mx, mut nmx) = self.activity(q);
        let (lo_c, hi_c) = self.contribution(s, a);
        if lo_c.is_finite() {
            mn -= lo_c;
        } else {
            nmn -= 1;
        }
        if hi_c.is_finite() {
            mx -= hi_c;
        } else {
            nmx -= 1;
        }
        (mn, nmn, mx, nmx)
    }

    /// Whether the alive rows of `x_s` imply its bounds (HiGHS `isImpliedFree`, one
    /// row per side, no chaining). Exact comparisons: an implied bound only within
    /// tolerance of the real one is not taken.
    fn implied_free(&mut self, s: usize) -> bool {
        // The test reads only column `s`'s alive rows, their entries, bounds and
        // activities, all unchanged until the next reduction. The same column is
        // proposed by every equation row it is in, and each test scans its rows for
        // the coefficient: re-testing it was most of a pass on piperout-d27 (133M row
        // entries per pass, 0.1 s), where caching gives a bit-identical presolve.
        let gen = self.ops.len();
        let (at, ok) = self.implied_free_at[s];
        if at == gen && !implied_free_cache_off_for_test() {
            #[cfg(test)]
            IMPLIED_FREE_CACHE_HITS.with(|c| c.set(c.get() + 1));
            return ok;
        }
        let ok = self.implied_free_uncached(s);
        self.implied_free_at[s] = (gen, ok);
        ok
    }

    fn implied_free_uncached(&mut self, s: usize) -> bool {
        let (mut lo_ok, mut up_ok) = (!self.l[s].is_finite(), !self.u[s].is_finite());
        for i in 0..self.col_rows[s].len() {
            let q = self.col_rows[s][i];
            if lo_ok && up_ok {
                break;
            }
            if !self.row_alive[q] {
                continue;
            }
            let Some(a) = self.coef_in_row(s, i, q) else {
                continue;
            };
            let (mn, nmn, mx, nmx) = self.residual(q, s, a);
            // lo_q - max <= a x_s <= up_q - min.
            let below = if self.lo[q].is_finite() && nmx == 0 {
                self.lo[q] - mx
            } else {
                f64::NEG_INFINITY
            };
            let above = if self.up[q].is_finite() && nmn == 0 {
                self.up[q] - mn
            } else {
                f64::INFINITY
            };
            let (il, iu) = if a > 0.0 {
                (below / a, above / a)
            } else {
                (above / a, below / a)
            };
            if il >= self.l[s] {
                lo_ok = true;
            }
            if iu <= self.u[s] {
                up_ok = true;
            }
        }
        lo_ok && up_ok
    }

    /// Replace `x_s` in every alive row but `r` by `c0 + sum_k f_k x_k`.
    fn substitute(&mut self, s: usize, r: usize, c0: f64, f: &[(usize, f64)]) {
        let srows: Vec<usize> = self.col_rows[s].clone();
        for q in srows {
            if q == r || !self.row_alive[q] {
                continue;
            }
            let Some(coef) = self.remove_entry(q, s) else {
                continue;
            };
            if self.lo[q].is_finite() {
                self.lo[q] -= coef * c0;
            }
            if self.up[q].is_finite() {
                self.up[q] -= coef * c0;
            }
            self.row_dirty[q] = true;
            for &(k, fk) in f {
                let add = coef * fk;
                if let Some(p) = self.rows[q].iter().position(|e| e.0 == k) {
                    self.rows[q][p].1 += add;
                    self.cancel_entry(q, p);
                } else if add != 0.0 {
                    self.rows[q].push((k, add));
                    self.col_rows[k].push(q);
                    self.col_count[k] += 1;
                }
            }
        }
    }

    fn singleton(&mut self, r: usize) {
        let (j, a) = self.rows[r][0];
        let (blo, bup) = if a > 0.0 {
            (self.lo[r] / a, self.up[r] / a)
        } else {
            (self.up[r] / a, self.lo[r] / a)
        };
        let (ol, ou) = (self.l[j], self.u[j]);
        let (mut nl, mut nu) = (ol.max(blo), ou.min(bup));
        if nl > nu + self.feas(nu) {
            self.give_up = true;
            return;
        }
        if nl > nu {
            let v = 0.5 * (nl + nu);
            nl = v;
            nu = v;
        }
        self.l[j] = nl;
        self.u[j] = nu;
        self.bounds_changed(j);
        self.ops.push(Op::Singleton {
            r,
            j,
            a,
            ol,
            ou,
            nl,
            nu,
        });
        self.kill_row(r);
        self.stats.singleton_rows += 1;
    }

    fn doubleton(&mut self, r: usize) -> bool {
        let ((j1, a1), (j2, a2)) = (self.rows[r][0], self.rows[r][1]);
        if self.is_noise(r, a1) || self.is_noise(r, a2) {
            return false;
        }
        let (s, a, t, b) = if a1.abs() >= a2.abs() {
            (j1, a1, j2, a2)
        } else {
            (j2, a2, j1, a1)
        };
        let rhs = self.up[r];
        // l_s <= (rhs - b x_t) / a <= u_s as bounds on x_t.
        let img = |v: f64| {
            if v.is_finite() {
                (rhs - a * v) / b
            } else if (a / b > 0.0) == (v > 0.0) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        };
        let (p, q) = (img(self.l[s]), img(self.u[s]));
        let (tlo, tup) = if p <= q { (p, q) } else { (q, p) };
        let (ol, ou) = (self.l[t], self.u[t]);
        let (mut nl, mut nu) = (ol.max(tlo), ou.min(tup));
        if nl > nu + self.feas(nu) {
            self.give_up = true;
            return false;
        }
        if nl > nu {
            let v = 0.5 * (nl + nu);
            nl = v;
            nu = v;
        }
        let col = self.column(s, r);
        self.ops.push(Op::Doubleton {
            r,
            s,
            t,
            a,
            b,
            rhs,
            ol,
            ou,
            c: self.c[s],
            col,
        });
        self.l[t] = nl;
        self.u[t] = nu;
        self.bounds_changed(t);
        self.col_alive[s] = false;
        self.kill_row(r);
        let (c0, f) = (rhs / a, -b / a);
        self.offset += self.c[s] * c0;
        self.c[t] += self.c[s] * f;
        self.substitute(s, r, c0, &[(t, f)]);
        self.stats.doubleton_eqs += 1;
        true
    }

    /// HiGHS's fill-in estimate for substituting `x_s` out through row `r` (`len`
    /// entries): the entries the substitution adds to the other rows of `x_s`, less
    /// the row and column it removes. Counted with `in_r` marking row `r`'s columns,
    /// so a long row costs its length once, not once per row of `x_s`.
    fn fill_in(&self, r: usize, s: usize, len: usize) -> i64 {
        // As in `fill_lower_bound`, a duplicate in `col_rows` only raises the count.
        let mut fill: i64 = -((len + self.col_count[s]) as i64 - 1);
        for &q in &self.col_rows[s] {
            if q == r || !self.row_alive[q] {
                continue;
            }
            // Entries of row r other than s that row q lacks.
            let common = self.rows[q]
                .iter()
                .filter(|e| e.0 != s && self.in_r[e.0])
                .count();
            fill += (len - 1 - common) as i64;
            if fill > MAX_FILLIN {
                break;
            }
        }
        fill
    }

    /// A lower bound on [`Self::fill_in`] from row lengths alone: row `q` gains at
    /// least `len - |q|` entries. Rejects most candidates of a long row in `O(rows of
    /// x_s)` before the implied-free test.
    fn fill_lower_bound(&self, r: usize, s: usize, len: usize) -> i64 {
        // A row listed twice in `col_rows` counts twice: the estimate only grows, so
        // the test only rejects more (it never admits a substitution it should not).
        let mut fill: i64 = -((len + self.col_count[s]) as i64 - 1);
        for &q in &self.col_rows[s] {
            if q != r && self.row_alive[q] {
                fill += (len as i64 - self.rows[q].len() as i64).max(0);
            }
        }
        fill
    }

    fn free_substitution(&mut self, r: usize) -> bool {
        for &(k, _) in &self.rows[r] {
            self.in_r[k] = true;
        }
        let done = self.free_substitution_marked(r);
        for &(k, _) in &self.rows[r] {
            self.in_r[k] = false;
        }
        done
    }

    fn free_substitution_marked(&mut self, r: usize) -> bool {
        let row = self.rows[r].clone();
        let rhs = self.up[r];
        let row_max = row.iter().fold(0.0f64, |m, e| m.max(e.1.abs()));
        let mut cand: Vec<usize> = (0..row.len()).collect();
        cand.sort_by_key(|&p| self.col_rows[row[p].0].len());
        for p in cand {
            let (s, a) = row[p];
            if a.abs() <= TINY || a.abs() <= NOISE_REL * row_max {
                continue;
            }
            if a.abs() < PIVOT_THRESHOLD * row_max {
                continue;
            }
            if self.fill_lower_bound(r, s, row.len()) > MAX_FILLIN {
                continue;
            }
            if !self.implied_free(s) {
                continue;
            }
            if self.fill_in(r, s, row.len()) > MAX_FILLIN {
                continue;
            }
            let terms: Vec<(usize, f64)> = row.iter().filter(|e| e.0 != s).copied().collect();
            let col = self.column(s, r);
            self.ops.push(Op::Free {
                r,
                s,
                a,
                rhs,
                terms: terms.clone(),
                c: self.c[s],
                col,
            });
            self.col_alive[s] = false;
            self.kill_row(r);
            let c0 = rhs / a;
            self.offset += self.c[s] * c0;
            let f: Vec<(usize, f64)> = terms.iter().map(|&(k, v)| (k, -v / a)).collect();
            for &(k, fk) in &f {
                self.c[k] += self.c[s] * fk;
            }
            self.substitute(s, r, c0, &f);
            self.stats.free_substitutions += 1;
            return true;
        }
        false
    }

    /// HiGHS 1.16 `removeDependentEquations` (`HPresolveDependent.cpp`), which its LP
    /// presolve runs once when the reduction loop stalls: factor the alive equations as
    /// the columns of a matrix whose rows are the columns plus one artificial row
    /// holding each equation's right-hand side, and drop every equation
    /// `HFactor::build` leaves without a pivot. With the right-hand side as a row, an
    /// equation goes only when it is a combination of the others *including* the
    /// right-hand side, so the solution set is kept (an inconsistent equation is
    /// independent and stays; the solve proves the infeasibility). Equations are taken
    /// in HiGHS's `equations` set order, (row length, row index). As in the MILP
    /// presolve's port, there is no factorization time limit.
    fn dependent_equations(&mut self) -> bool {
        use crate::lp::hfactor::{
            ColMatrix, HFactor, DEFAULT_PIVOT_THRESHOLD, DEFAULT_PIVOT_TOLERANCE,
        };
        let mut eqs: Vec<(usize, usize)> = (0..self.rows.len())
            .filter(|&r| self.row_alive[r] && self.lo[r] == self.up[r])
            .map(|r| (self.rows[r].len(), r))
            .collect();
        if eqs.is_empty() {
            return false;
        }
        eqs.sort_unstable();
        let mut start = vec![0i32];
        let (mut index, mut value) = (Vec::new(), Vec::new());
        for &(_, r) in &eqs {
            for &(j, a) in &self.rows[r] {
                index.push(j as i32);
                value.push(a);
            }
            if self.lo[r] != 0.0 {
                index.push(self.n as i32);
                value.push(self.lo[r]);
            }
            start.push(index.len() as i32);
        }
        let neq = eqs.len();
        let a = ColMatrix {
            num_col: neq as i32,
            num_row: self.n as i32 + 1,
            start,
            index,
            value,
        };
        let mut f = HFactor::setup(
            &a,
            neq as i32,
            DEFAULT_PIVOT_THRESHOLD,
            DEFAULT_PIVOT_TOLERANCE,
        );
        let mut basic: Vec<i32> = (0..neq as i32).collect();
        let rank_deficiency = f.build(&a, &mut basic);
        let mut changed = false;
        for &v in f
            .var_with_no_pivot
            .iter()
            .take(rank_deficiency.max(0) as usize)
        {
            if v >= 0 {
                let r = eqs[v as usize].1;
                self.ops.push(Op::Dependent { r });
                self.kill_row(r);
                self.stats.dependent_eqs += 1;
                changed = true;
            }
        }
        changed
    }

    fn pass(&mut self) -> bool {
        // Drop dead and repeated rows from the column lists once per pass.
        for j in 0..self.n {
            if !self.col_alive[j] {
                continue;
            }
            let alive = &self.row_alive;
            let list = &mut self.col_rows[j];
            list.retain(|&q| alive[q]);
            list.sort_unstable();
            list.dedup();
        }
        self.freeze_coefficients();
        let mut changed = false;
        for j in 0..self.n {
            if self.col_alive[j] && self.l[j] == self.u[j] {
                let v = self.l[j];
                self.fix_col(j, v);
                self.stats.fixed_cols += 1;
                changed = true;
            }
        }
        for r in 0..self.rows.len() {
            if !self.row_alive[r] || self.give_up {
                continue;
            }
            match self.rows[r].len() {
                0 => {
                    if self.lo[r] > self.feas(self.lo[r]) || self.up[r] < -self.feas(self.up[r]) {
                        self.give_up = true;
                        return false;
                    }
                    self.ops.push(Op::EmptyRow { r });
                    self.kill_row(r);
                    self.stats.empty_rows += 1;
                    changed = true;
                }
                1 => {
                    let a = self.rows[r][0].1;
                    if a.abs() > TINY {
                        self.singleton(r);
                        changed = true;
                    }
                }
                2 if self.lo[r] == self.up[r] => changed |= self.doubleton(r),
                len if len >= 3 && self.lo[r] == self.up[r] => changed |= self.free_substitution(r),
                _ => {}
            }
        }
        if self.give_up {
            return false;
        }
        for j in 0..self.n {
            if !self.col_alive[j] || self.l[j] == self.u[j] {
                continue;
            }
            if self.col_count[j] != 0 {
                continue;
            }
            let cj = self.c[j];
            let v = if cj > 0.0 {
                self.l[j]
            } else if cj < 0.0 {
                self.u[j]
            } else if self.l[j].is_finite() {
                self.l[j]
            } else if self.u[j].is_finite() {
                self.u[j]
            } else {
                0.0
            };
            if !v.is_finite() {
                self.give_up = true; // unbounded: the original solve reports it
                return false;
            }
            self.fix_col(j, v);
            self.stats.empty_cols += 1;
            changed = true;
        }
        changed
    }
}

/// Presolve `lp`. `None` when presolve found the LP infeasible or unbounded (the
/// caller solves the original, whose solve proves it).
pub fn presolve(lp: &RowLp, tol: f64, max_passes: usize) -> Option<LpPresolved> {
    let mut w = Work::new(lp, tol);
    let dependent_eq = DEPENDENT_EQ_TEST
        .with(|t| t.get())
        .unwrap_or_else(lp_presolve_dependent_eq_enabled);
    // HiGHS `dependentEquationsCalled`: once, when the passes first stall.
    let mut dependent_eq_called = !dependent_eq;
    while w.stats.passes < max_passes {
        w.stats.passes += 1;
        let mut changed = w.pass();
        if w.give_up {
            return None;
        }
        if !changed && !dependent_eq_called {
            dependent_eq_called = true;
            changed = w.dependent_equations();
        }
        if !changed {
            break;
        }
    }
    let keep_cols: Vec<usize> = (0..lp.n).filter(|&j| w.col_alive[j]).collect();
    let mut newidx = vec![usize::MAX; lp.n];
    for (k, &j) in keep_cols.iter().enumerate() {
        newidx[j] = k;
    }
    let keep_rows: Vec<usize> = (0..lp.rows.len()).filter(|&r| w.row_alive[r]).collect();
    let rows = keep_rows
        .iter()
        .map(|&r| w.rows[r].iter().map(|&(j, a)| (newidx[j], a)).collect())
        .collect();
    let pick = |v: &[f64]| keep_cols.iter().map(|&j| v[j]).collect::<Vec<f64>>();
    Some(LpPresolved {
        lp: RowLp {
            n: keep_cols.len(),
            rows,
            lo: keep_rows.iter().map(|&r| w.lo[r]).collect(),
            up: keep_rows.iter().map(|&r| w.up[r]).collect(),
            c: pick(&w.c),
            l: pick(&w.l),
            u: pick(&w.u),
        },
        keep_cols,
        keep_rows,
        offset: w.offset,
        stats: w.stats,
        ops: w.ops,
        n_orig: lp.n,
        m_orig: lp.rows.len(),
    })
}

thread_local! {
    /// Test override of `DISCOPT_LP_PRESOLVE_DEPENDENT_EQ`.
    static DEPENDENT_EQ_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `DISCOPT_LP_PRESOLVE_DEPENDENT_EQ` (default OFF, pending a panel): HiGHS 1.16's
/// `removeDependentEquations` ([`Work::dependent_equations`]) in the pure-LP presolve,
/// once, when the passes stall. A faithful HiGHS LP default
/// (`dependentEquationsCalled = mipsolver != nullptr` leaves it on for an LP).
fn lp_presolve_dependent_eq_enabled() -> bool {
    match std::env::var("DISCOPT_LP_PRESOLVE_DEPENDENT_EQ") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_LP_PRESOLVE_DEPENDENT_EQ={other:?}: expected 0 or 1"),
        },
    }
}

/// [`equality_form`]'s output: `(columns, m, n_total, c, l, u, b)`.
pub type EqualityForm = (
    SparseCols,
    usize,
    usize,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
);

/// `lp` as the engine's equality form `[A | -I] (x, s) = 0`, `s` in `[lo, up]`,
/// with infinite sides as the `1e20` sentinel: `(cols, m, n_total, c, l, u, b)`.
pub fn equality_form(lp: &RowLp) -> EqualityForm {
    let (m, n) = (lp.rows.len(), lp.n);
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (i, row) in lp.rows.iter().enumerate() {
        for &(j, a) in row {
            cols[j].push((i, a));
        }
    }
    let mut ptr = Vec::with_capacity(n + m + 1);
    ptr.push(0usize);
    let (mut idx, mut val) = (Vec::new(), Vec::new());
    for col in &mut cols {
        col.sort_by_key(|e| e.0);
        for &(i, a) in col.iter() {
            idx.push(i);
            val.push(a);
        }
        ptr.push(idx.len());
    }
    for i in 0..m {
        idx.push(i);
        val.push(-1.0);
        ptr.push(idx.len());
    }
    let clamp = |v: f64| v.clamp(-INF, INF);
    let mut c = lp.c.clone();
    c.extend(std::iter::repeat_n(0.0, m));
    let mut l: Vec<f64> = lp.l.iter().map(|&v| clamp(v)).collect();
    let mut u: Vec<f64> = lp.u.iter().map(|&v| clamp(v)).collect();
    l.extend(lp.lo.iter().map(|&v| clamp(v)));
    u.extend(lp.up.iter().map(|&v| clamp(v)));
    (
        SparseCols::from_csc(ptr, idx, val),
        m,
        n + m,
        c,
        l,
        u,
        vec![0.0; m],
    )
}

/// Reduced costs within this of zero take either sign in the postsolve's
/// decisions. Exact zeros come back as round-off (measured on neos-799711: 160 of its
/// singleton rows were made active on a `z_j` of about 1e-16, at the wrong side).
const DUAL_TOL: f64 = 1e-9;

fn near(x: f64, b: f64) -> bool {
    b.is_finite() && b.abs() < INF && (x - b).abs() <= 1e-9 * (1.0 + b.abs())
}

impl LpPresolved {
    /// For diagnostics: each reduction's kind and the column it removed or bounded
    /// (`F` fix, `E` empty row (no column), `S` singleton row, `D` doubleton, `A`
    /// free substitution), in the order applied.
    pub fn op_kinds(&self) -> Vec<(char, Option<usize>, Option<usize>)> {
        self.ops
            .iter()
            .map(|op| match op {
                Op::Fix { j, .. } => ('F', Some(*j), None),
                Op::EmptyRow { r } => ('E', None, Some(*r)),
                Op::Dependent { r } => ('Q', None, Some(*r)),
                Op::Singleton { r, j, .. } => ('S', Some(*j), Some(*r)),
                Op::Doubleton { r, s, .. } => ('D', Some(*s), Some(*r)),
                Op::Free { r, s, .. } => ('A', Some(*s), Some(*r)),
            })
            .collect()
    }

    /// Undo the reductions on a reduced solution: `x_red` (reduced columns), `y_red`
    /// (reduced row duals, `z = c - A^T y`) and `basis_red`, a basis of
    /// [`equality_form`] of the reduced LP. Returns a basis of [`equality_form`] of
    /// `orig` (statuses of the `n` columns, then of the `m` row logicals) and the
    /// postsolved `(x, y)`.
    pub fn postsolve(
        &self,
        orig: &RowLp,
        x_red: &[f64],
        y_red: &[f64],
        basis_red: &Basis,
    ) -> (Basis, Vec<f64>, Vec<f64>) {
        let (n, m) = (self.n_orig, self.m_orig);
        let (nr, mr) = (self.lp.n, self.lp.rows.len());
        let mut x = vec![0.0; n];
        let mut z = vec![0.0; n];
        let mut y = vec![0.0; m];
        let mut cs = vec![AT_LOWER; n];
        let mut rs = vec![BASIC; m];
        // Reduced reduced costs, z = c - A^T y.
        let mut zr = self.lp.c.clone();
        for (i, row) in self.lp.rows.iter().enumerate() {
            for &(k, a) in row {
                zr[k] -= a * y_red[i];
            }
        }
        for (k, &j) in self.keep_cols.iter().enumerate() {
            x[j] = x_red[k];
            z[j] = zr[k];
            cs[j] = basis_red.col_status[k];
        }
        for (i, &r) in self.keep_rows.iter().enumerate() {
            y[r] = y_red[i];
            rs[r] = basis_red.col_status[nr + i];
        }
        debug_assert_eq!(basis_red.col_status.len(), nr + mr);
        let zcol = |c: f64, col: &[(usize, f64)], y: &[f64]| {
            c - col.iter().map(|&(q, a)| a * y[q]).sum::<f64>()
        };
        for op in self.ops.iter().rev() {
            match op {
                // A dependent equation holds at every point of the others: its logical
                // is basic with a zero dual (the basis stays square and nonsingular).
                Op::EmptyRow { r } | Op::Dependent { r } => {
                    y[*r] = 0.0;
                    rs[*r] = BASIC;
                }
                Op::Fix { j, v, c, col } => {
                    x[*j] = *v;
                    z[*j] = zcol(*c, col, &y);
                    cs[*j] = if z[*j] < -DUAL_TOL {
                        AT_UPPER
                    } else {
                        AT_LOWER
                    };
                }
                Op::Singleton {
                    r,
                    j,
                    a,
                    ol,
                    ou,
                    nl,
                    nu,
                } => {
                    let (j, a) = (*j, *a);
                    let xj = x[j];
                    let keep = cs[j] == BASIC
                        || (z[j] >= -DUAL_TOL && near(xj, *ol))
                        || (z[j] <= DUAL_TOL && near(xj, *ou));
                    if keep {
                        if cs[j] != BASIC {
                            cs[j] = if z[j] >= -DUAL_TOL && near(xj, *ol) {
                                AT_LOWER
                            } else {
                                AT_UPPER
                            };
                        }
                        y[*r] = 0.0;
                        rs[*r] = BASIC;
                    } else {
                        // x_j sits on a bound this row made: the row is active.
                        let at_new_lower = if z[j] > DUAL_TOL {
                            true
                        } else if z[j] < -DUAL_TOL {
                            false
                        } else {
                            (xj - nl).abs() <= (xj - nu).abs()
                        };
                        // The row's lower side gives x_j's lower bound when a > 0.
                        rs[*r] = if at_new_lower == (a > 0.0) {
                            AT_LOWER
                        } else {
                            AT_UPPER
                        };
                        y[*r] = z[j] / a;
                        z[j] = 0.0;
                        cs[j] = BASIC;
                    }
                }
                Op::Doubleton {
                    r,
                    s,
                    t,
                    a,
                    b,
                    rhs,
                    ol,
                    ou,
                    c,
                    col,
                } => {
                    let (s, t, a, b) = (*s, *t, *a, *b);
                    x[s] = (rhs - b * x[t]) / a;
                    let zs = zcol(*c, col, &y);
                    let t_own = cs[t] == BASIC
                        || (z[t] >= -DUAL_TOL && near(x[t], *ol))
                        || (z[t] <= DUAL_TOL && near(x[t], *ou));
                    rs[*r] = AT_LOWER;
                    if t_own {
                        if cs[t] != BASIC {
                            cs[t] = if z[t] >= -DUAL_TOL && near(x[t], *ol) {
                                AT_LOWER
                            } else {
                                AT_UPPER
                            };
                        }
                        y[*r] = zs / a;
                        z[s] = 0.0;
                        cs[s] = BASIC;
                    } else {
                        // x_t sits on a bound transferred from x_s: x_s is at its own.
                        let yr = (z[t] + (b / a) * zs) / b;
                        y[*r] = yr;
                        z[s] = zs - a * yr;
                        z[t] = 0.0;
                        cs[t] = BASIC;
                        cs[s] = if (x[s] - orig.l[s]).abs() <= (x[s] - orig.u[s]).abs() {
                            AT_LOWER
                        } else {
                            AT_UPPER
                        };
                    }
                }
                Op::Free {
                    r,
                    s,
                    a,
                    rhs,
                    terms,
                    c,
                    col,
                } => {
                    let s = *s;
                    x[s] = (rhs - terms.iter().map(|&(k, v)| v * x[k]).sum::<f64>()) / a;
                    let zs = zcol(*c, col, &y);
                    y[*r] = zs / a;
                    z[s] = 0.0;
                    cs[s] = BASIC;
                    rs[*r] = AT_LOWER;
                }
            }
        }
        // Nonbasic statuses on the ORIGINAL bounds.
        for j in 0..n {
            if cs[j] == BASIC {
                continue;
            }
            let (l, u) = (orig.l[j], orig.u[j]);
            cs[j] = if near(x[j], l) && (!near(x[j], u) || z[j] >= -DUAL_TOL) {
                AT_LOWER
            } else if near(x[j], u) || (z[j] < -DUAL_TOL && u.is_finite() && u < INF) {
                AT_UPPER
            } else {
                AT_LOWER
            };
        }
        for i in 0..m {
            if rs[i] == BASIC {
                continue;
            }
            let (lo, up) = (orig.lo[i], orig.up[i]);
            let lo_fin = lo.is_finite() && lo > -INF;
            let up_fin = up.is_finite() && up < INF;
            if rs[i] == AT_LOWER && !lo_fin && up_fin {
                rs[i] = AT_UPPER;
            } else if rs[i] == AT_UPPER && !up_fin && lo_fin {
                rs[i] = AT_LOWER;
            }
        }
        let mut col_status = cs;
        col_status.extend_from_slice(&rs);
        let basic_vars: Vec<usize> = (0..n + m).filter(|&k| col_status[k] == BASIC).collect();
        (
            Basis {
                dse: None,
                col_status,
                basic_vars,
            },
            x,
            y,
        )
    }
}

/// How close `y` is to a Farkas certificate for `q` in floating point:
/// `(open, margin, scale)`, where `margin = min_{r in [lo, up]} y^T r - max_{x in [l, u]}
/// (A^T y)^T x` over the finite sides, `open` counts the terms that select an infinite
/// side, and `scale` sums the absolute finite terms. A float ray's reduced cost on an open
/// column is round-off where the exact value is zero (which is what the exact Farkas rung
/// corrects), so an open term whose coefficient is at most `1e-9` of the largest is not
/// counted. A heuristic for what is worth an exact attempt, never a test of validity.
fn ray_score(q: &RowLp, y: &[f64]) -> (usize, f64, f64) {
    const NOISE: f64 = 1e-9;
    let fin = |v: f64| v.is_finite() && v.abs() < INF;
    let mut w = vec![0.0; q.n];
    for (i, row) in q.rows.iter().enumerate() {
        for &(k, a) in row {
            w[k] += a * y[i];
        }
    }
    let wmax = w.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let ymax = y.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let (mut open, mut g, mut scale) = (0usize, 0.0f64, 0.0f64);
    for (i, &yi) in y.iter().enumerate().take(q.rows.len()) {
        if yi == 0.0 {
            continue;
        }
        let side = if yi > 0.0 { q.lo[i] } else { q.up[i] };
        if fin(side) {
            g += yi * side;
            scale += (yi * side).abs();
        } else if yi.abs() > NOISE * ymax {
            open += 1;
        }
    }
    for (k, &wk) in w.iter().enumerate() {
        if wk == 0.0 {
            continue;
        }
        let side = if wk > 0.0 { q.u[k] } else { q.l[k] };
        if fin(side) {
            g -= wk * side;
            scale += (wk * side).abs();
        } else if wk.abs() > NOISE * wmax {
            open += 1;
        }
    }
    (open, g, scale)
}

impl LpPresolved {
    /// #2722: carry a Farkas ray of the reduced LP back to the rows of the LP that was
    /// presolved. Returns `y` over the original rows (the reduced rows' values, plus a
    /// value for each removed row), oriented so that, if the reductions were applied
    /// exactly, `min_{r in [lo, up]} y^T r - max_{x in [l, u]} (A^T y)^T x` is the
    /// reduced certificate's own margin. `None` when `y_red` has the wrong length.
    ///
    /// **Not a proof.** The caller must verify the result on the original LP (the
    /// exact Farkas test, `farkas_ray_certifies_cols`); a reduction applied with a
    /// tolerance (a singleton or doubleton whose bounds crossed by less than the
    /// feasibility tolerance and were set to their midpoint) can leave a mapped ray
    /// that does not certify, which costs only the fallback solve.
    ///
    /// **The rules** (the dual postsolve of [`Self::postsolve`] with every cost zero;
    /// `w = A^T y` over the rows alive when a column was removed). A ray uses, for a
    /// column with `w_j > 0`, its upper bound and for `w_j < 0` its lower bound, so each
    /// reduction that tightened a bound is undone by asking whether the side the ray uses
    /// is the tightened one:
    ///
    /// * fixed column, empty or dependent row: `y_r = 0`; a fixed column's term moved
    ///   into the row sides and moves back unchanged.
    /// * row singleton `lo <= a x_j <= up` turned into `x_j`'s bounds: when the side
    ///   the ray uses came from the row, `y_r = -w_j / a` and `w_j = 0` (the term
    ///   `w_j x_j` at the row's bound becomes the row's term at the same value);
    ///   otherwise `y_r = 0`.
    /// * doubleton equation `a x_s + b x_t = rhs`, `x_s` substituted: when `x_t`'s side
    ///   is its own, `y_r = -w_s / a` (so `w_s = 0` and `w_t` is the reduced value);
    ///   when it came from `x_s`'s bound, `y_r = -(w_t + (b / a) w_s) / b`, which zeroes
    ///   `w_t` and leaves `w_s + a y_r` on `x_s`'s own bound.
    /// * implied-free column `x_s` substituted through equation `r`: `y_r = -w_s / a`.
    ///
    /// A noise entry the presolve cancelled (`cancel_entry`) widened its row's sides
    /// by the most that entry can contribute, so the reduced LP is a relaxation there:
    /// the mapped ray only gains margin, and no undo is needed.
    pub fn postsolve_farkas(&self, y_red: &[f64]) -> Option<Vec<f64>> {
        let (n, m) = (self.n_orig, self.m_orig);
        let (nr, mr) = (self.lp.n, self.lp.rows.len());
        if y_red.len() != mr {
            return None;
        }
        // Which sign of `y_red` to map: the one whose reduced certificate is closer to
        // valid ([`ray_score`]): the fewer open terms, then the larger finite margin. Only
        // a choice of what to try: the caller's exact test decides.
        let neg: Vec<f64> = y_red.iter().map(|v| -v).collect();
        let (sp, sm) = (ray_score(&self.lp, y_red), ray_score(&self.lp, &neg));
        let sign = if sm.0 < sp.0 || (sm.0 == sp.0 && sm.1 > sp.1) {
            -1.0
        } else {
            1.0
        };
        let mut y = vec![0.0; m];
        let mut w = vec![0.0; n];
        let mut cl = vec![f64::NEG_INFINITY; n];
        let mut cu = vec![f64::INFINITY; n];
        let mut wr = vec![0.0; nr];
        for (i, row) in self.lp.rows.iter().enumerate() {
            for &(k, a) in row {
                wr[k] += a * sign * y_red[i];
            }
        }
        for (k, &j) in self.keep_cols.iter().enumerate() {
            w[j] = wr[k];
            cl[j] = self.lp.l[k];
            cu[j] = self.lp.u[k];
        }
        for (i, &r) in self.keep_rows.iter().enumerate() {
            y[r] = sign * y_red[i];
        }
        let wcol =
            |col: &[(usize, f64)], y: &[f64]| col.iter().map(|&(q, a)| a * y[q]).sum::<f64>();
        // The side the ray uses was tightened from `(ol, ou)` to the current bounds.
        let tightened = |wj: f64, l: f64, u: f64, ol: f64, ou: f64| {
            (wj > 0.0 && u < ou) || (wj < 0.0 && l > ol)
        };
        for op in self.ops.iter().rev() {
            match op {
                Op::EmptyRow { r } | Op::Dependent { r } => y[*r] = 0.0,
                Op::Fix { j, v, col, .. } => {
                    w[*j] = wcol(col, &y);
                    cl[*j] = *v;
                    cu[*j] = *v;
                }
                Op::Singleton {
                    r, j, a, ol, ou, ..
                } => {
                    let j = *j;
                    if tightened(w[j], cl[j], cu[j], *ol, *ou) {
                        y[*r] = -w[j] / a;
                        w[j] = 0.0;
                    } else {
                        y[*r] = 0.0;
                    }
                    cl[j] = *ol;
                    cu[j] = *ou;
                }
                Op::Doubleton {
                    r,
                    s,
                    t,
                    a,
                    b,
                    ol,
                    ou,
                    col,
                    ..
                } => {
                    let (s, t, a, b) = (*s, *t, *a, *b);
                    let ws = wcol(col, &y);
                    if tightened(w[t], cl[t], cu[t], *ol, *ou) {
                        let yr = -(w[t] + (b / a) * ws) / b;
                        y[*r] = yr;
                        w[s] = ws + a * yr;
                        w[t] = 0.0;
                    } else {
                        y[*r] = -ws / a;
                        w[s] = 0.0;
                    }
                    cl[t] = *ol;
                    cu[t] = *ou;
                }
                Op::Free { r, s, a, col, .. } => {
                    let ws = wcol(col, &y);
                    y[*r] = -ws / a;
                    w[*s] = 0.0;
                }
            }
        }
        Some(y)
    }
}

/// What [`solve_presolved`] did, for measurement.
#[derive(Debug, Clone, Default)]
pub struct PresolveRun {
    /// Reduced size `(m, n)`.
    pub reduced: (usize, usize),
    /// Presolve counts.
    pub stats: LpPresolveStats,
    /// Pivots of the reduced solve.
    pub reduced_iters: usize,
    /// Pivots of the warm solve of the original.
    pub cleanup_iters: usize,
    /// Basics in the postsolved basis (must be `m` for the warm start to be taken).
    pub basics: usize,
    /// Nonbasic columns the postsolved point leaves off their bounds.
    pub off_bound: usize,
    /// Seconds in presolve, reduced solve, postsolve, cleanup.
    pub secs: [f64; 4],
}

/// Solve `lp` through presolve: presolve, solve the reduced LP cold by the dual,
/// postsolve its basis, and solve the ORIGINAL LP ([`equality_form`] of `lp`) warm
/// from it. The returned solution is that of the original; `None` when presolve or
/// the reduced solve gave nothing to start from (the caller solves cold).
pub fn solve_presolved(lp: &RowLp, opts: &SimplexOptions) -> Option<(LpSolve, PresolveRun)> {
    let mut run = PresolveRun::default();
    let t = std::time::Instant::now();
    let p = presolve(lp, 1e-9, 100)?;
    run.secs[0] = t.elapsed().as_secs_f64();
    run.stats = p.stats.clone();
    run.reduced = (p.lp.rows.len(), p.lp.n);
    let t = std::time::Instant::now();
    let (sp, m, n, c, l, u, b) = equality_form(&p.lp);
    let red = cold_dual_csc(&sp, m, n, &c, &l, &u, &b, opts)?;
    run.secs[1] = t.elapsed().as_secs_f64();
    run.reduced_iters = red.iters;
    if red.status != LpStatus::Optimal || red.basis.col_status.len() != n {
        return None;
    }
    let t = std::time::Instant::now();
    let (start, _x, _y) = p.postsolve(lp, &red.x[..p.lp.n], &red.dual, &red.basis);
    run.basics = start.basic_vars.len();
    run.off_bound = (0..lp.n)
        .filter(|&j| start.col_status[j] != BASIC && !near(_x[j], lp.l[j]) && !near(_x[j], lp.u[j]))
        .count();
    run.secs[2] = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let (sp, m, n, c, l, u, b) = equality_form(lp);
    let sol = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, Some(&start), opts);
    run.secs[3] = t.elapsed().as_secs_f64();
    run.cleanup_iters = sol.iters;
    Some((sol, run))
}

/// `DISCOPT_LP_PRESOLVE`: route the pure-LP binding's cold solve through
/// [`solve_equality_presolved`]. Default **on** (graduated 2026-12-03); `0` solves
/// the given LP directly; anything else is refused. Only the pure-LP route reaches it
/// (`solve_lp(cold_dual=True)` from `solver._solve_lp_simplex`, with no start basis).
///
/// Graduation panel (50 MIPLIB LP relaxations, Python route, Rust engine, ON/OFF
/// interleaved, 300 s; `highs-mip-replacement-plan.md` §8.25): certified 50 vs 50,
/// objectives equal on 50, taken on 21, engine 138.5 s vs 146.9 s (neos-799711 27.2
/// vs 36.8 s). mzzv11's 6.2 vs 3.2 s is input-order variance: over 10 row/column
/// orders presolve takes fewer pivots on 7 (median 11,759 vs 13,827). Graduated as
/// HiGHS's default presolve rules with dual postsolve (bar 2's clause for a faithful
/// reference-solver component). Read once per process.
pub fn lp_presolve_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRESOLVE").unwrap_or_default();
        parse_lp_presolve(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_lp_presolve(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "0" => Ok(false),
        "" | "1" => Ok(true),
        other => Err(format!(
            "DISCOPT_LP_PRESOLVE={other:?} is not recognized; use 1 / unset (presolve) \
             or 0 (solve the given LP directly)"
        )),
    }
}

/// `DISCOPT_LP_PRESOLVE_FARKAS` (#2722): when the reduced LP of
/// [`solve_equality_presolved`] is proved infeasible, map its Farkas ray back to the
/// given LP ([`LpPresolved::postsolve_farkas`]) and, when the mapped ray certifies there
/// (`farkas_ray_certifies_cols`, the exact test every infeasible verdict passes), return
/// that verdict instead of solving the given LP from scratch. A ray that does not
/// certify falls back to the from-scratch solve, as before. **Default ON**; `=0` restores
/// the legacy route (the reduced LP's infeasible verdict is discarded unproved, under
/// `ExactFarkasNotNeeded`). Read once per process; garbage panics.
///
/// Entry measurement (#2722, Rust engine, warm process): vol1 and refinery are
/// numerically hard as given (HiGHS without presolve returns `Unknown` on vol1, and our
/// dual hits refactorization failures there), while the reduced LPs (182x448 and
/// 181x446) are proved infeasible in 392 and 388 pivots. HiGHS answers from its reduced
/// LP the same way.
pub fn lp_presolve_farkas_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DISCOPT_LP_PRESOLVE_FARKAS") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!(
                "DISCOPT_LP_PRESOLVE_FARKAS={other:?} is not recognized; use 1 / unset (map \
                 the reduced LP's Farkas ray back) or 0 (discard the reduced verdict)"
            ),
        },
    })
}

/// A presolve that removes less than this fraction of `m + n` is not used: the
/// reduced solve is then the original solve plus a cleanup.
const MIN_REDUCTION: f64 = 0.01;

/// #2722: map the reduced LP's Farkas candidate `y_red` back to the given LP
/// (`sp`, `b`, `l`, `u`, whose rows are `lp`'s) and certify it there. `Some(y)` only when
/// `farkas_ray_certifies_cols` proves the given LP empty with it (the exported exact ray
/// when the exact rung certified). The exact rung is tried only on a mapped ray that is
/// nearly a certificate in floating point ([`ray_score`]: no open side beyond round-off,
/// a margin not below `-1e-9` of its scale): a ray far from one does not certify, and its
/// exact attempt cost 0.12 s on vol1's given LP.
///
/// The verdict rests only on that test on the given data, so a wrong postsolve can lose a
/// certificate but never forge one. That holds outside a `TrustFloatInfeasible` scope
/// (#2720): inside one (a heuristic sub-MIP) `farkas_ray_certifies_cols` takes the float
/// verdict without the exact test. The pure-LP route that calls this is not run inside
/// such a scope; a caller that reaches it from one gets a heuristic verdict, not a proof.
#[allow(clippy::too_many_arguments)]
fn certify_mapped(
    deadline: Option<std::time::Instant>,
    p: &LpPresolved,
    lp: &RowLp,
    y_red: &[f64],
    sp: &SparseCols,
    n: usize,
    m: usize,
    b: &[f64],
    l: &[f64],
    u: &[f64],
) -> Option<Vec<f64>> {
    let mut y = p.postsolve_farkas(y_red)?;
    let (open, margin, scale) = ray_score(lp, &y);
    if open > 0 || margin < -1e-9 * scale {
        crate::profile::incr(crate::profile::Ctr::LpPresolveFarkasFar);
        return None;
    }
    if !super::primal::farkas_ray_certifies_cols(deadline, &y, sp, n, m, b, l, u) {
        return None;
    }
    super::primal::adopt_certified_ray(&mut y);
    crate::profile::incr(crate::profile::Ctr::LpPresolveFarkasCertified);
    Some(y)
}

/// `DISCOPT_LP_PRESOLVE_UNAUDITED_START` (#2894): whether a reduced optimum that misses
/// its own audit still gives the given LP its starting basis. Read once. Default OFF: it
/// is discarded and the caller solves the LP its usual way. `=1` uses it. Any other
/// value is refused.
///
/// It decided node LPs of `crudeoil_lee*` that took the cold primal up to 13 s. The
/// answer is sound either way, but another vertex moves the tree: on #2892's plunging
/// test the search held no point after 1,200 nodes, against one by 600 without it. A
/// panel at or better than OFF would turn it on.
fn unaudited_start() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::UNAUDITED_START_FORCED.with(|c| c.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("DISCOPT_LP_PRESOLVE_UNAUDITED_START").unwrap_or_default();
        parse_unaudited_start(&raw).unwrap_or_else(|e| panic!("{e}"))
    })
}

fn parse_unaudited_start(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "" | "0" => Ok(false),
        "1" => Ok(true),
        t => Err(format!(
            "DISCOPT_LP_PRESOLVE_UNAUDITED_START={t:?} is not recognized; use 1 or 0"
        )),
    }
}

/// [`solve_presolved`] for an LP in the engine's equality form `A z = b`,
/// `l <= z <= u` (the pure-LP binding's input): one zero-cost column singleton per
/// row, if there is one, is read as that row's slack, so the row becomes a range
/// row over the other columns; a row without one is an equation. The reduced LP is
/// solved with `reduce_opts`; the cleanup is a warm solve of exactly the given LP
/// with `clean_opts`, from the postsolved basis. Give the cleanup the options of the
/// solve it replaces: its #1595 sub-tolerance check sees rounding-level reduced
/// costs (1e-14..8e-13) on open slacks at a postsolved vertex, and without the
/// implied-slack-bound rung (`subtol_ladder`) that settles them, mzzv11's cleanup
/// ran 3,715 primal pivots instead of 0. `None` when presolve reduces too
/// little, proves nothing usable, or the reduced solve is not `Optimal`: the caller
/// solves the LP its usual way.
#[allow(clippy::too_many_arguments)]
pub fn solve_equality_presolved(
    sp: &SparseCols,
    m: usize,
    n: usize,
    c: &[f64],
    l: &[f64],
    u: &[f64],
    b: &[f64],
    reduce_opts: &SimplexOptions,
    clean_opts: &SimplexOptions,
) -> Option<(LpSolve, PresolveRun)> {
    let mut run = PresolveRun::default();
    let t = std::time::Instant::now();
    // One slack per row: a zero-cost column with a single entry.
    let mut slack_of = vec![usize::MAX; m];
    let mut is_slack = vec![false; n];
    for j in 0..n {
        let (ri, rv) = sp.col(j);
        if ri.len() == 1 && c[j] == 0.0 && rv[0] != 0.0 && slack_of[ri[0]] == usize::MAX {
            slack_of[ri[0]] = j;
            is_slack[j] = true;
        }
    }
    let structural: Vec<usize> = (0..n).filter(|&j| !is_slack[j]).collect();
    let mut pos = vec![usize::MAX; n];
    for (k, &j) in structural.iter().enumerate() {
        pos[j] = k;
    }
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    for &j in &structural {
        let (ri, rv) = sp.col(j);
        for (&i, &a) in ri.iter().zip(rv) {
            rows[i].push((pos[j], a));
        }
    }
    let (mut lo, mut up) = (vec![0.0; m], vec![0.0; m]);
    for i in 0..m {
        let j = slack_of[i];
        if j == usize::MAX {
            lo[i] = b[i];
            up[i] = b[i];
            continue;
        }
        // a x = b - a_s s, s in [l_s, u_s].
        let a = sp.col(j).1[0];
        let (sl, su) = (inf_lo(l[j]), inf_up(u[j]));
        let (p, q) = (b[i] - a * su, b[i] - a * sl);
        let (p, q) = if p <= q { (p, q) } else { (q, p) };
        lo[i] = if p.is_nan() { f64::NEG_INFINITY } else { p };
        up[i] = if q.is_nan() { f64::INFINITY } else { q };
    }
    let lp = RowLp {
        n: structural.len(),
        rows,
        lo,
        up,
        c: structural.iter().map(|&j| c[j]).collect(),
        l: structural.iter().map(|&j| l[j]).collect(),
        u: structural.iter().map(|&j| u[j]).collect(),
    };
    let p = presolve(&lp, 1e-9, 100)?;
    run.secs[0] = t.elapsed().as_secs_f64();
    run.stats = p.stats.clone();
    run.reduced = (p.lp.rows.len(), p.lp.n);
    let before = (m + lp.n) as f64;
    let after = (p.lp.rows.len() + p.lp.n) as f64;
    if after > (1.0 - MIN_REDUCTION) * before {
        return None;
    }
    let t = std::time::Instant::now();
    let (rsp, rm, rn, rc, rl, ru, rb) = equality_form(&p.lp);
    // #2722: anything but `Optimal` is declined just below and the given LP is solved
    // from scratch, so an infeasible verdict on the reduced LP is never used: it gets
    // no exact certificate and no rescue of an uncertified one (`ExactFarkasNotNeeded`).
    // With `DISCOPT_LP_PRESOLVE_FARKAS=0`, anything but `Optimal` is declined just
    // below and the given LP is solved from scratch, so an infeasible verdict on the
    // reduced LP is never used: it gets no exact certificate and no rescue of an
    // uncertified one (`ExactFarkasNotNeeded`). By default its ray is mapped back.
    // The reduced LP's own infeasible verdict is never the answer either way, so its
    // solve skips the exact certificate (`ExactFarkasNotNeeded`): by default its Farkas
    // candidate (certified or not on the reduced LP) is mapped back and decided once,
    // exactly, on the given LP below.
    let farkas_back = lp_presolve_farkas_enabled();
    let (first, broke_down) = {
        let _discarded = super::farkas_exact::ExactFarkasNotNeeded::enter();
        // A breakdown of this cheap attempt is re-solved below; its cold fallback would
        // be paid twice (`NoColdFallback`).
        let no_cold = farkas_back.then(super::dual::NoColdFallback::enter);
        let r = super::scaled_problem::cold_dual_csc_unchecked(
            &rsp,
            rm,
            rn,
            &rc,
            &rl,
            &ru,
            &rb,
            reduce_opts,
        );
        (r, no_cold.is_some_and(|s| s.skipped()))
    };
    let (red, red_accepted) = {
        let (sol, accepted) = first;
        if broke_down {
            // The reduced LP as solved before the scope existed: exact rung and cold
            // fallback on. Its verdict is still only a proposal below.
            crate::profile::incr(crate::profile::Ctr::LpPresolveReducedResolved);
            #[cfg(test)]
            tests::REDUCED_RESOLVED.with(|c| c.set(c.get() + 1));
            let (sol2, accepted2) = super::scaled_problem::cold_dual_csc_unchecked(
                &rsp,
                rm,
                rn,
                &rc,
                &rl,
                &ru,
                &rb,
                reduce_opts,
            );
            (
                LpSolve {
                    iters: sol.iters + sol2.iters,
                    ..sol2
                },
                accepted2,
            )
        } else {
            (sol, accepted)
        }
    };
    run.secs[1] = t.elapsed().as_secs_f64();
    run.reduced_iters = red.iters;
    let candidate = red.status == LpStatus::Infeasible
        || (red.status == LpStatus::Numerical && red.dual.len() == rm);
    if farkas_back && candidate {
        // The verdict on the given LP rests only on `farkas_ray_certifies_cols` on the
        // given data (`certify_mapped`): the reduced solves and the postsolve only
        // propose `y`.
        let infeasible = |dual: Vec<f64>, iters: usize| LpSolve {
            status: LpStatus::Infeasible,
            x: vec![0.0; n],
            obj: f64::INFINITY,
            basis: Basis {
                col_status: Vec::new(),
                basic_vars: Vec::new(),
                dse: None,
            },
            iters,
            dual,
            ray: Vec::new(),
            obj_bound_exit: false,
        };
        let mut iters = red.iters;
        if let Some(y) = certify_mapped(reduce_opts.deadline, &p, &lp, &red.dual, sp, n, m, b, l, u)
        {
            return Some((infeasible(y, iters), run));
        }
        // The scoped solve's candidate was not near a certificate. Its exit had no exact
        // rung, which is what turns a dual simplex exit ray into a certificate (from the
        // basis, `BasisHint`) on an LP such as vol1's reduced one (182x448), where the
        // candidate itself is far from valid (margin -9.7e6 on a scale of 2.1e7) and no
        // exact correction of it certifies on either LP. One re-solve of the reduced LP
        // with the exact rung on: measured on vol1, 0.15 s against 0.26 s for the
        // from-scratch solve of the given LP.
        if red.status != LpStatus::Infeasible {
            if let Some(red2) = cold_dual_csc(&rsp, rm, rn, &rc, &rl, &ru, &rb, reduce_opts) {
                iters += red2.iters;
                if red2.status == LpStatus::Infeasible {
                    if let Some(y) =
                        certify_mapped(reduce_opts.deadline, &p, &lp, &red2.dual, sp, n, m, b, l, u)
                    {
                        return Some((infeasible(y, iters), run));
                    }
                }
            }
        }
        crate::profile::incr(crate::profile::Ctr::LpPresolveFarkasRefused);
        return None;
    }
    if red.status != LpStatus::Optimal || red.basis.col_status.len() != rn {
        return None;
    }
    if !red_accepted && !unaudited_start() {
        return None;
    }
    // #2894: a reduced optimum that misses its own audit still gives a start. Only its
    // basis is used, and the solve of the given LP below audits its own answer. The miss is
    // typically under 10 times the tolerance, from undoing the scaling; declining left
    // slow node LPs to the cold primal, up to 13 s each, where the solve below needs a few
    // dozen pivots.
    if !red_accepted {
        crate::profile::incr(crate::profile::Ctr::LpPresolveUnauditedStart);
        #[cfg(test)]
        tests::UNAUDITED_STARTS.with(|c| c.set(c.get() + 1));
    }
    let t = std::time::Instant::now();
    let (post, _x, _y) = p.postsolve(&lp, &red.x[..p.lp.n], &red.dual, &red.basis);
    // Back to the given LP's columns.
    let ns = lp.n;
    let mut col_status = vec![AT_LOWER; n];
    for (k, &j) in structural.iter().enumerate() {
        col_status[j] = post.col_status[k];
    }
    for i in 0..m {
        let st = post.col_status[ns + i];
        let j = slack_of[i];
        if j == usize::MAX {
            if st == BASIC {
                return None; // an equation's logical has no column here
            }
            continue;
        }
        // r = b - a s: r at its lower side is s at its upper side when a > 0.
        let a = sp.col(j).1[0];
        col_status[j] = match st {
            BASIC => BASIC,
            AT_LOWER if a > 0.0 => AT_UPPER,
            AT_LOWER => AT_LOWER,
            _ if a > 0.0 => AT_LOWER,
            _ => AT_UPPER,
        };
    }
    let basic_vars: Vec<usize> = (0..n).filter(|&j| col_status[j] == BASIC).collect();
    run.basics = basic_vars.len();
    run.off_bound = 0;
    run.secs[2] = t.elapsed().as_secs_f64();
    if basic_vars.len() != m {
        return None;
    }
    let start = Basis {
        dse: None,
        col_status,
        basic_vars,
    };
    let t = std::time::Instant::now();
    let mut sol = solve_lp_warm_csc(sp.clone(), m, n, c, l, u, b, Some(&start), clean_opts);
    run.secs[3] = t.elapsed().as_secs_f64();
    run.cleanup_iters = sol.iters;
    crate::profile::incr_by(
        crate::profile::Ctr::LpPresolveCleanupPivots,
        sol.iters as u64,
    );
    // #2898: the answer took the reduced solve's pivots too, and the cleanup's alone is
    // usually 0.
    sol.iters += run.reduced_iters;
    // A start taken without an audited reduced optimum answers only with an optimum;
    // otherwise the caller solves the LP its usual way, as it did before #2894.
    if !red_accepted && sol.status != LpStatus::Optimal {
        return None;
    }
    Some((sol, run))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> SimplexOptions {
        SimplexOptions::default()
    }

    /// Cold solve of `lp`'s equality form: `(status, objective)`.
    fn cold(lp: &RowLp) -> (LpStatus, f64) {
        let (sp, m, n, c, l, u, b) = equality_form(lp);
        let s = solve_lp_warm_csc(sp, m, n, &c, &l, &u, &b, None, &opts());
        (s.status, s.obj)
    }

    fn lp(
        n: usize,
        rows: Vec<Vec<(usize, f64)>>,
        lo: Vec<f64>,
        up: Vec<f64>,
        c: Vec<f64>,
        l: Vec<f64>,
        u: Vec<f64>,
    ) -> RowLp {
        RowLp {
            n,
            rows,
            lo,
            up,
            c,
            l,
            u,
        }
    }

    const INFV: f64 = f64::INFINITY;

    thread_local! {
        /// Reduced optima that missed their audit and were used as a start (#2894).
        pub(super) static UNAUDITED_STARTS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
        /// Test override of `DISCOPT_LP_PRESOLVE_UNAUDITED_START`.
        pub(super) static UNAUDITED_START_FORCED: std::cell::Cell<Option<bool>> =
            const { std::cell::Cell::new(None) };
    }

    /// `DISCOPT_LP_PRESOLVE_UNAUDITED_START`: default OFF, `=1` opts in, else refused.
    #[test]
    fn unaudited_start_parse_table() {
        assert_eq!(super::parse_unaudited_start(""), Ok(false));
        assert_eq!(super::parse_unaudited_start(" 1 "), Ok(true));
        assert_eq!(super::parse_unaudited_start("0"), Ok(false));
        assert!(super::parse_unaudited_start("off").is_err());
    }

    /// #2894: a reduced optimum that misses its own audit is a start for the given LP, and
    /// what comes back is that LP's own audited optimum.
    #[test]
    fn a_reduced_optimum_that_misses_its_audit_still_starts_the_given_lp_2894() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        UNAUDITED_START_FORCED.set(Some(true));
        UNAUDITED_STARTS.with(|c| c.set(0));
        let (mut used, mut tried) = (0usize, 0usize);
        for _ in 0..3000 {
            let (n, m) = (12, 9);
            // Badly scaled rows and columns, so undoing the scaling magnifies a miss.
            let rs: Vec<f64> = (0..m).map(|_| 10f64.powf(8.0 * rnd() - 4.0)).collect();
            let cs: Vec<f64> = (0..n).map(|_| 10f64.powf(8.0 * rnd() - 4.0)).collect();
            let x0: Vec<f64> = (0..n).map(|j| rnd() / cs[j]).collect();
            let (mut rows, mut lo, mut up) = (vec![], vec![], vec![]);
            for r in rs.iter().take(m) {
                let mut row = vec![];
                for (j, cj) in cs.iter().enumerate() {
                    if rnd() < 0.4 {
                        row.push((j, (2.0 * rnd() - 1.0) * r * cj));
                    }
                }
                let act: f64 = row.iter().map(|&(j, a)| a * x0[j]).sum();
                lo.push(-INFV);
                up.push(act + 0.1 * rnd() * r);
                rows.push(row);
            }
            // A singleton row, so presolve has something to remove.
            rows.push(vec![(0, cs[0])]);
            lo.push(-INFV);
            up.push(0.9f64.max(x0[0] * cs[0]));
            let c = (0..n).map(|j| (2.0 * rnd() - 1.0) * cs[j]).collect();
            let u = (0..n).map(|j| 1.0 / cs[j]).collect();
            let given = lp(n, rows, lo, up, c, vec![0.0; n], u);
            let (sp, m, n, c, l, u, b) = equality_form(&given);
            let before = UNAUDITED_STARTS.with(|c| c.get());
            let o = opts();
            // A loose reduced solve misses the audit, which keeps its own tolerance.
            let loose = SimplexOptions {
                tol: 1e-3,
                ..opts()
            };
            let got = solve_equality_presolved(&sp, m, n, &c, &l, &u, &b, &loose, &o);
            tried += 1;
            if UNAUDITED_STARTS.with(|c| c.get()) == before {
                continue;
            }
            let Some((sol, _)) = got else { continue };
            if sol.status != LpStatus::Optimal {
                continue;
            }
            assert!(super::super::primal::point_passes_original_audit(
                &sol.x, &sp, m, n, &b, &l, &u
            ));
            let (status, obj) = cold(&given);
            assert_eq!(status, LpStatus::Optimal);
            assert!(
                (sol.obj - obj).abs() <= 1e-6 * (1.0 + obj.abs()),
                "{} vs {obj}",
                sol.obj
            );
            used += 1;
        }
        eprintln!("used {used} of {tried}");
        assert!(
            used >= 1,
            "no reduced optimum missed its audit in {tried} LPs"
        );
    }

    /// Each rule on an LP built so the rule fires and its undo has a decision to
    /// make: the postsolved basis must be a start the original LP accepts as optimal
    /// (0 cleanup pivots) with the cold objective.
    #[test]
    fn each_rule_postsolves_to_an_optimal_start() {
        type Case = (&'static str, RowLp, fn(&LpPresolveStats) -> usize);
        let cases: Vec<Case> = vec![
            (
                // min -x0 - x1, x0 + x1 <= 4, row 1: x0 <= 3 (singleton, active).
                "singleton row, active",
                lp(
                    2,
                    vec![vec![(0, 1.0), (1, 1.0)], vec![(0, 1.0)]],
                    vec![-INFV, -INFV],
                    vec![4.0, 3.0],
                    vec![-2.0, -1.0],
                    vec![0.0, 0.0],
                    vec![10.0, 10.0],
                ),
                |s| s.singleton_rows,
            ),
            (
                // x0 + 2 x1 = 4 (doubleton); x0 in [0, 1] limits x1 >= 1.5; min x1 + x2,
                // x1 + x2 >= 2: the optimum sits on the bound x1 gets from x0's.
                "doubleton, transferred bound active",
                lp(
                    3,
                    vec![vec![(0, 2.0), (1, 1.0)], vec![(1, 1.0), (2, 1.0)]],
                    vec![4.0, 2.0],
                    vec![4.0, INFV],
                    vec![0.0, 1.0, 3.0],
                    vec![0.0, 0.0, 0.0],
                    vec![1.5, 10.0, 10.0],
                ),
                |s| s.doubleton_eqs,
            ),
            (
                // x0 = x1 + x2 + 1 with x0 in [-100, 100] (implied free by the row);
                // min x0 + x1 - x2, x1 + x2 <= 3, x1 - x2 >= -1.
                "free column substitution",
                lp(
                    3,
                    vec![
                        vec![(0, 1.0), (1, -1.0), (2, -1.0)],
                        vec![(1, 1.0), (2, 1.0)],
                        vec![(1, 1.0), (2, -1.0)],
                    ],
                    vec![1.0, -INFV, -1.0],
                    vec![1.0, 3.0, INFV],
                    vec![1.0, 1.0, -1.0],
                    vec![-100.0, 0.0, 0.0],
                    vec![100.0, 5.0, 5.0],
                ),
                |s| s.free_substitutions,
            ),
            (
                // x2 fixed at 2; x3 in no row (empty column, cost -1, ub 7).
                "fixed and empty columns",
                lp(
                    4,
                    vec![
                        vec![(0, 1.0), (1, 1.0), (2, 1.0)],
                        vec![(0, 1.0), (1, -1.0), (2, 1.0)],
                    ],
                    vec![-INFV, 0.0],
                    vec![6.0, INFV],
                    vec![-1.0, -1.0, 1.0, -1.0],
                    vec![0.0, 0.0, 2.0, 0.0],
                    vec![5.0, 5.0, 2.0, 7.0],
                ),
                |s| s.fixed_cols + s.empty_cols,
            ),
        ];
        let mut checked = 0;
        for (name, lp, fired) in cases {
            let (cs, co) = cold(&lp);
            assert_eq!(cs, LpStatus::Optimal, "{name}: cold");
            let p = presolve(&lp, 1e-9, 100).expect("presolve");
            assert!(
                fired(&p.stats) > 0,
                "{name}: rule did not fire: {:?}",
                p.stats
            );
            let (sol, run) = solve_presolved(&lp, &opts()).expect(name);
            assert_eq!(sol.status, LpStatus::Optimal, "{name}");
            assert!(
                (sol.obj - co).abs() <= 1e-9 * (1.0 + co.abs()),
                "{name}: {} vs {co}",
                sol.obj
            );
            assert_eq!(run.basics, lp.rows.len(), "{name}");
            assert_eq!(run.cleanup_iters, 0, "{name}: postsolved start not optimal");
            checked += 1;
        }
        assert_eq!(checked, 4);
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, k: u64) -> usize {
            (self.next() % k) as usize
        }
    }

    /// A random bounded LP with a known feasible point: short rows (singletons,
    /// doubletons, equations, ranges) so every rule gets material, and some wide boxes
    /// so rows can imply them.
    fn random_lp(r: &mut Lcg) -> RowLp {
        let n = 3 + r.below(8);
        let m = 2 + r.below(8);
        let x0: Vec<f64> = (0..n).map(|_| r.below(7) as f64 - 3.0).collect();
        let mut l = Vec::new();
        let mut u = Vec::new();
        for &v in &x0 {
            match r.below(4) {
                0 => {
                    l.push(v - 100.0);
                    u.push(v + 100.0);
                }
                1 => {
                    l.push(v);
                    u.push(v);
                }
                _ => {
                    l.push(v - r.below(4) as f64);
                    u.push(v + r.below(4) as f64);
                }
            }
        }
        let mut rows = Vec::new();
        let (mut lo, mut up) = (Vec::new(), Vec::new());
        for _ in 0..m {
            let len = 1 + r.below(4);
            let mut row: Vec<(usize, f64)> = Vec::new();
            for _ in 0..len {
                let j = r.below(n as u64);
                if row.iter().any(|e| e.0 == j) {
                    continue;
                }
                let a = (r.below(7) as f64 - 3.0).max(-3.0);
                if a != 0.0 {
                    row.push((j, a));
                }
            }
            let act: f64 = row.iter().map(|&(j, a)| a * x0[j]).sum();
            match r.below(3) {
                0 => {
                    lo.push(act);
                    up.push(act);
                }
                1 => {
                    lo.push(-INFV);
                    up.push(act + r.below(3) as f64);
                }
                _ => {
                    lo.push(act - r.below(3) as f64);
                    up.push(act + r.below(3) as f64);
                }
            }
            rows.push(row);
        }
        let c: Vec<f64> = (0..n).map(|_| r.below(7) as f64 - 3.0).collect();
        RowLp {
            n,
            rows,
            lo,
            up,
            c,
            l,
            u,
        }
    }

    /// Differential: on random LPs, the presolved route's answer (a warm solve of the
    /// ORIGINAL from the postsolved basis) matches the cold solve, and the postsolved
    /// start is optimal as given on nearly all of them.
    /// The `implied_free` cache is bound-neutral: every presolved LP, its stats and
    /// its op stack are identical with the cache bypassed.
    #[test]
    fn implied_free_cache_leaves_presolve_identical() {
        let mut r = Lcg(0x1f2e_3d4c);
        let (mut compared, mut hits) = (0, 0);
        for _ in 0..600 {
            let lp = random_lp(&mut r);
            IMPLIED_FREE_CACHE_HITS.with(|c| c.set(0));
            let on = presolve(&lp, 1e-9, 100);
            hits += IMPLIED_FREE_CACHE_HITS.with(|c| c.get());
            IMPLIED_FREE_CACHE_OFF.with(|c| c.set(true));
            let off = presolve(&lp, 1e-9, 100);
            IMPLIED_FREE_CACHE_OFF.with(|c| c.set(false));
            let fmt = |p: &Option<LpPresolved>| {
                p.as_ref().map(|p| {
                    format!(
                        "{:?} {:?} {:?} {:?} {:?} {}",
                        p.lp,
                        p.stats,
                        p.ops,
                        p.keep_cols,
                        p.keep_rows,
                        p.offset.to_bits()
                    )
                })
            };
            assert_eq!(fmt(&on), fmt(&off), "{lp:?}");
            compared += 1;
        }
        assert_eq!(compared, 600);
        assert!(hits > 0, "the cache was never consulted");
    }

    /// `coef_in_row` reading the pass-start coefficients is bound-neutral: every
    /// presolve output is identical with the frozen lookup on and off.
    #[test]
    fn frozen_coefficients_leave_presolve_identical() {
        let mut r = Lcg(0x7a6b_5c4d);
        let (mut compared, mut hits) = (0, 0);
        for _ in 0..600 {
            let lp = random_lp(&mut r);
            FROZEN_COEF_HITS.with(|c| c.set(0));
            let on = presolve(&lp, 1e-9, 100);
            hits += FROZEN_COEF_HITS.with(|c| c.get());
            FROZEN_COEF_OFF.with(|c| c.set(true));
            let off = presolve(&lp, 1e-9, 100);
            FROZEN_COEF_OFF.with(|c| c.set(false));
            let fmt = |p: &Option<LpPresolved>| {
                p.as_ref().map(|p| {
                    format!(
                        "{:?} {:?} {:?} {:?} {:?} {}",
                        p.lp,
                        p.stats,
                        p.ops,
                        p.keep_cols,
                        p.keep_rows,
                        p.offset.to_bits()
                    )
                })
            };
            assert_eq!(fmt(&on), fmt(&off), "{lp:?}");
            compared += 1;
        }
        assert_eq!(compared, 600);
        assert!(hits > 0, "the frozen coefficients were never read");
    }

    /// LPs shaped to reach the case `row_dirty` exists for: long equality rows over
    /// mostly free columns, so a substitution changes a column's coefficient in a row
    /// and `implied_free` asks for that column later in the same pass.
    fn random_free_eq_lp(r: &mut Lcg) -> RowLp {
        let n = 6 + r.below(12);
        let m = 3 + r.below(10);
        let x0: Vec<f64> = (0..n).map(|_| r.below(7) as f64 - 3.0).collect();
        let (mut l, mut u) = (Vec::new(), Vec::new());
        for &v in &x0 {
            if r.below(4) == 0 {
                l.push(v - r.below(3) as f64);
                u.push(v + r.below(3) as f64);
            } else {
                l.push(f64::NEG_INFINITY);
                u.push(f64::INFINITY);
            }
        }
        let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..m {
            let len = 2 + r.below(5);
            let mut row: Vec<(usize, f64)> = Vec::new();
            for _ in 0..len {
                let j = r.below(n as u64);
                let a = r.below(7) as f64 - 3.0;
                if a != 0.0 && !row.iter().any(|e| e.0 == j) {
                    row.push((j, a));
                }
            }
            let act: f64 = row.iter().map(|&(j, a)| a * x0[j]).sum();
            if r.below(5) == 0 {
                lo.push(act - 1.0);
                up.push(act + 1.0);
            } else {
                lo.push(act);
                up.push(act);
            }
            rows.push(row);
        }
        let c: Vec<f64> = (0..n).map(|_| r.below(5) as f64 - 2.0).collect();
        RowLp {
            n,
            c,
            l,
            u,
            rows,
            lo,
            up,
        }
    }

    /// Every frozen read is checked against the row scan inside `coef_in_row` (test
    /// builds), and the dirty-row fallback is shown to have kept stale values out.
    #[test]
    fn frozen_coefficients_are_exact_where_rows_change_mid_pass() {
        let mut r = Lcg(0x3c2b_1a09);
        let (mut runs, mut hits, mut stale) = (0, 0, 0);
        for _ in 0..3000 {
            let lp = random_free_eq_lp(&mut r);
            FROZEN_COEF_HITS.with(|c| c.set(0));
            FROZEN_COEF_STALE.with(|c| c.set(0));
            let on = presolve(&lp, 1e-9, 100);
            hits += FROZEN_COEF_HITS.with(|c| c.get());
            stale += FROZEN_COEF_STALE.with(|c| c.get());
            FROZEN_COEF_OFF.with(|c| c.set(true));
            let off = presolve(&lp, 1e-9, 100);
            FROZEN_COEF_OFF.with(|c| c.set(false));
            let fmt = |p: &Option<LpPresolved>| {
                p.as_ref().map(|p| {
                    format!(
                        "{:?} {:?} {:?} {}",
                        p.lp,
                        p.ops,
                        p.keep_cols,
                        p.offset.to_bits()
                    )
                })
            };
            assert_eq!(fmt(&on), fmt(&off), "{lp:?}");
            runs += 1;
        }
        eprintln!("frozen reads {hits}, dirty-row reads that would have been stale {stale}");
        assert_eq!(runs, 3000);
        assert!(hits > 0, "the frozen coefficients were never read");
        assert!(
            stale > 0,
            "no read reached a row changed mid-pass: the test proves nothing"
        );
    }

    #[test]
    fn presolved_route_matches_the_cold_solve_on_random_lps() {
        let mut r = Lcg(0x5eed_1234);
        let (mut compared, mut zero_cleanup, mut taken) = (0, 0, 0);
        let mut fired = LpPresolveStats::default();
        for _ in 0..600 {
            let lp = random_lp(&mut r);
            let (cs, co) = cold(&lp);
            // The reduced LP alone keeps the answer (the route re-solves the original,
            // which would hide a wrong reduction).
            if let Some(p) = presolve(&lp, 1e-9, 100) {
                let (rs, ro) = cold(&p.lp);
                assert_eq!(rs, cs, "reduced status: {lp:?}");
                if cs == LpStatus::Optimal {
                    assert!(
                        (ro + p.offset - co).abs() <= 1e-7 * (1.0 + co.abs()),
                        "reduced objective {} vs cold {co}: {lp:?}",
                        ro + p.offset
                    );
                }
            }
            let Some((sol, run)) = solve_presolved(&lp, &opts()) else {
                continue;
            };
            taken += 1;
            assert_eq!(sol.status, cs, "status: {lp:?}");
            if cs == LpStatus::Optimal {
                assert!(
                    (sol.obj - co).abs() <= 1e-7 * (1.0 + co.abs()),
                    "objective {} vs cold {co}: {lp:?}",
                    sol.obj
                );
                compared += 1;
                if run.cleanup_iters == 0 {
                    zero_cleanup += 1;
                }
            }
            fired.singleton_rows += run.stats.singleton_rows;
            fired.doubleton_eqs += run.stats.doubleton_eqs;
            fired.free_substitutions += run.stats.free_substitutions;
            fired.fixed_cols += run.stats.fixed_cols;
            fired.empty_cols += run.stats.empty_cols;
            fired.empty_rows += run.stats.empty_rows;
        }
        eprintln!("random LPs: taken {taken}, compared {compared}, zero cleanup {zero_cleanup}, {fired:?}");
        // The probe fired: enough comparisons, and every rule exercised.
        assert!(compared >= 300, "only {compared} of {taken} compared");
        assert!(
            fired.singleton_rows > 0
                && fired.doubleton_eqs > 0
                && fired.free_substitutions > 0
                && fired.fixed_cols > 0
                && fired.empty_cols > 0
                && fired.empty_rows > 0,
            "{fired:?}"
        );
        // The basis postsolve is the point of the module: the start must be optimal
        // as given almost always.
        assert!(
            zero_cleanup * 100 >= compared * 95,
            "{zero_cleanup} of {compared}"
        );
    }

    /// Random LPs with planted dependent equations (combinations of two or three of
    /// their equations, right-hand side combined) and sometimes an inconsistent copy
    /// (right-hand side off by one). With [`Work::dependent_equations`] on, the
    /// presolved route must give the cold status and objective, the postsolved start
    /// must be optimal as given on nearly all, and the rule must fire. Removing an
    /// equation together with an inconsistent one would turn an infeasible LP feasible,
    /// so the status check covers that.
    #[test]
    fn dependent_equations_keep_the_lp_answer() {
        let mut r = Lcg(0xdeb1_7e55);
        let (mut compared, mut zero_cleanup, mut removed, mut infeasible) = (0, 0, 0, 0);
        for it in 0..1500 {
            // Half the models are `random_lp`; half have equations of three to five
            // entries over narrow boxes, which the other rules leave alone.
            let mut lp = if it % 2 == 0 {
                random_lp(&mut r)
            } else {
                let n = 5 + r.below(5) as usize;
                let x0: Vec<f64> = (0..n).map(|_| r.below(7) as f64 - 3.0).collect();
                let l: Vec<f64> = x0.iter().map(|&v| v - 1.0 - r.below(2) as f64).collect();
                let u: Vec<f64> = x0.iter().map(|&v| v + 1.0 + r.below(2) as f64).collect();
                let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
                for q in 0..3 + r.below(3) {
                    let mut row: Vec<(usize, f64)> = Vec::new();
                    for _ in 0..3 + r.below(3) {
                        let j = r.below(n as u64) as usize;
                        let a = r.below(7) as f64 - 3.0;
                        if a != 0.0 && !row.iter().any(|e| e.0 == j) {
                            row.push((j, a));
                        }
                    }
                    let act: f64 = row.iter().map(|&(j, a)| a * x0[j]).sum();
                    lo.push(if q % 3 == 2 { act - 1.0 } else { act });
                    up.push(act);
                    rows.push(row);
                }
                let c = (0..n).map(|_| r.below(7) as f64 - 3.0).collect();
                RowLp {
                    n,
                    rows,
                    lo,
                    up,
                    c,
                    l,
                    u,
                }
            };
            let eqs: Vec<usize> = (0..lp.rows.len())
                .filter(|&q| lp.lo[q] == lp.up[q])
                .collect();
            if eqs.len() < 2 {
                continue;
            }
            for _ in 0..1 + r.below(2) {
                let k = 2 + r.below(2) as usize;
                let mut row: Vec<(usize, f64)> = Vec::new();
                let mut rhs = 0.0;
                for _ in 0..k {
                    let q = eqs[r.below(eqs.len() as u64) as usize];
                    let m = r.below(5) as f64 - 2.0;
                    if m == 0.0 {
                        continue;
                    }
                    rhs += m * lp.lo[q];
                    for &(j, a) in &lp.rows[q] {
                        match row.iter_mut().find(|e| e.0 == j) {
                            Some(e) => e.1 += m * a,
                            None => row.push((j, m * a)),
                        }
                    }
                }
                row.retain(|e| e.1 != 0.0);
                if row.is_empty() {
                    continue;
                }
                let off = if r.below(6) == 0 { 1.0 } else { 0.0 };
                lp.rows.push(row);
                lp.lo.push(rhs + off);
                lp.up.push(rhs + off);
            }
            let (cs, co) = cold(&lp);
            DEPENDENT_EQ_TEST.with(|t| t.set(Some(true)));
            let p = presolve(&lp, 1e-9, 100);
            let run = solve_presolved(&lp, &opts());
            DEPENDENT_EQ_TEST.with(|t| t.set(None));
            if let Some(p) = &p {
                removed += p.stats.dependent_eqs;
                // The reduced LP alone must keep the answer (the route below re-solves
                // the original, which would hide a wrong reduction).
                let (rs, ro) = cold(&p.lp);
                assert_eq!(rs, cs, "reduced status: {lp:?}");
                if cs == LpStatus::Optimal {
                    assert!(
                        (ro + p.offset - co).abs() <= 1e-7 * (1.0 + co.abs()),
                        "reduced objective {} vs cold {co}: {lp:?}",
                        ro + p.offset
                    );
                }
            }
            let Some((sol, run)) = run else {
                if cs != LpStatus::Optimal {
                    infeasible += 1;
                }
                continue;
            };
            assert_eq!(sol.status, cs, "status: {lp:?}");
            if cs == LpStatus::Optimal {
                assert!(
                    (sol.obj - co).abs() <= 1e-7 * (1.0 + co.abs()),
                    "objective {} vs cold {co}: {lp:?}",
                    sol.obj
                );
                compared += 1;
                if run.cleanup_iters == 0 {
                    zero_cleanup += 1;
                }
            }
        }
        eprintln!(
            "dependent equations: compared {compared}, zero cleanup {zero_cleanup}, removed \
             {removed}, infeasible {infeasible}"
        );
        assert!(compared >= 400, "only {compared} compared");
        assert!(removed >= 200, "the rule fired too rarely: {removed}");
        assert!(infeasible >= 20, "too few inconsistent LPs: {infeasible}");
        assert!(
            zero_cleanup * 100 >= compared * 95,
            "{zero_cleanup} of {compared}"
        );
    }

    /// The equality-form entry (the binding's input: slack columns, equations without
    /// one) gives the cold answer, maps the basis back, and declines a presolve that
    /// removes nothing.
    #[test]
    fn equality_form_entry_matches_and_declines_no_reduction() {
        // Rows: x0 + x1 + s0 = 4 (s0 >= 0), x0 = 3 + ... via singleton x0 + s1 = 3,
        // x1 - x2 = 0 (no slack), structurals x0..x2.
        // Columns: x0, x1, x2, s0, s1.
        let cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 1.0), (1, 1.0)],
            vec![(0, 1.0), (2, 1.0)],
            vec![(2, -1.0)],
            vec![(0, 1.0)],
            vec![(1, 1.0)],
        ];
        let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
        for col in &cols {
            for &(i, a) in col {
                idx.push(i);
                val.push(a);
            }
            ptr.push(idx.len());
        }
        let sp = SparseCols::from_csc(ptr, idx, val);
        let c = [-2.0, -1.0, 0.5, 0.0, 0.0];
        let l = [0.0, 0.0, 0.0, 0.0, 0.0];
        let u = [10.0, 10.0, 10.0, INF, INF];
        let b = [4.0, 3.0, 0.0];
        let base = solve_lp_warm_csc(sp.clone(), 3, 5, &c, &l, &u, &b, None, &opts());
        assert_eq!(base.status, LpStatus::Optimal);
        let (sol, run) = solve_equality_presolved(&sp, 3, 5, &c, &l, &u, &b, &opts(), &opts())
            .expect("presolve reduces this LP");
        assert_eq!(sol.status, LpStatus::Optimal);
        assert!(
            (sol.obj - base.obj).abs() <= 1e-9,
            "{} vs {}",
            sol.obj,
            base.obj
        );
        assert_eq!(run.basics, 3);
        assert_eq!(run.cleanup_iters, 0);
        // #2898: the reported count is the whole solve's, not the cleanup's.
        assert!(run.reduced_iters > 0);
        assert_eq!(sol.iters, run.reduced_iters);

        // A dense LP with nothing to remove is declined.
        let cols: Vec<Vec<(usize, f64)>> = vec![
            vec![(0, 1.0), (1, 2.0)],
            vec![(0, 3.0), (1, 1.0)],
            vec![(0, 1.0)],
            vec![(1, 1.0)],
        ];
        let (mut ptr, mut idx, mut val) = (vec![0usize], Vec::new(), Vec::new());
        for col in &cols {
            for &(i, a) in col {
                idx.push(i);
                val.push(a);
            }
            ptr.push(idx.len());
        }
        let sp = SparseCols::from_csc(ptr, idx, val);
        let c = [-1.0, -1.0, 0.0, 0.0];
        let l = [0.0; 4];
        let u = [INF; 4];
        assert!(
            solve_equality_presolved(&sp, 2, 4, &c, &l, &u, &[4.0, 5.0], &opts(), &opts())
                .is_none()
        );
    }

    /// #2722: random LPs, about half made infeasible by moving one row's sides away from
    /// the point the generator built them around, through the equality-form entry. The
    /// route says `Infeasible` only where the cold solve of the row-form LP does, every
    /// such verdict's ray certifies on the given LP, and the mapped-ray route decides a
    /// real share of the infeasible ones (rather than declining them all to the
    /// from-scratch solve). Counts are asserted so the probe cannot pass by doing nothing.
    #[test]
    fn presolve_maps_the_reduced_farkas_ray_back_2722() {
        let mut r = Lcg(0x2722_f00d);
        let (mut infeasible, mut feasible, mut via_map, mut checked) = (0, 0, 0, 0);
        // Infeasible LPs the presolve reduces (most are declined by the presolve itself,
        // whose bounds cross: the from-scratch solve decides those, as before).
        let mut reduced_infeasible = 0;
        for k in 0..2000 {
            let mut lp = random_lp(&mut r);
            if k % 2 == 0 {
                let i = r.below(lp.rows.len() as u64);
                let shift = 1.0 + r.below(400) as f64 * 5.0;
                if lp.lo[i].is_finite() {
                    lp.lo[i] += shift;
                }
                lp.up[i] = if lp.up[i].is_finite() {
                    lp.up[i] + shift
                } else {
                    lp.up[i]
                };
                if lp.lo[i] > lp.up[i] {
                    lp.up[i] = lp.lo[i];
                }
            }
            let (cs, _) = cold(&lp);
            if cs == LpStatus::Infeasible && presolve(&lp, 1e-9, 100).is_some() {
                reduced_infeasible += 1;
            }
            match cs {
                LpStatus::Infeasible => infeasible += 1,
                LpStatus::Optimal => feasible += 1,
                _ => continue,
            }
            let (sp, m, nt, c, l, u, b) = equality_form(&lp);
            let Some((sol, _)) =
                solve_equality_presolved(&sp, m, nt, &c, &l, &u, &b, &opts(), &opts())
            else {
                continue;
            };
            checked += 1;
            if sol.status == LpStatus::Infeasible {
                assert_eq!(
                    cs,
                    LpStatus::Infeasible,
                    "infeasible verdict on a feasible LP: {lp:?}"
                );
                assert!(
                    super::super::primal::farkas_ray_certifies_cols(
                        None, &sol.dual, &sp, nt, m, &b, &l, &u
                    ),
                    "the returned ray does not certify on the given LP: {lp:?}"
                );
                via_map += 1;
            } else {
                assert_ne!(
                    cs,
                    LpStatus::Infeasible,
                    "{:?} on an infeasible LP: {lp:?}",
                    sol.status
                );
            }
        }
        eprintln!(
            "#2722 random LPs: infeasible {infeasible} ({reduced_infeasible} reduced), feasible \
             {feasible}, taken {checked}, infeasible via the mapped ray {via_map}"
        );
        assert!(
            infeasible >= 300 && feasible >= 300,
            "{infeasible} / {feasible}"
        );
        assert!(checked >= 300, "only {checked} taken");
        assert!(
            reduced_infeasible >= 50,
            "only {reduced_infeasible} reduced infeasible LPs"
        );
        assert!(
            via_map * 10 >= reduced_infeasible * 9,
            "only {via_map} of {reduced_infeasible} via the mapped ray"
        );
    }

    thread_local! {
        /// The scoped reduced attempts that broke down and were re-solved (#2722).
        pub(super) static REDUCED_RESOLVED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// #2722 `NoColdFallback`: when the scoped first attempt at the reduced LP breaks
    /// down, the reduced LP is re-solved as before the scope and the route's answer is
    /// the same as without the breakdown. On random LPs (about half infeasible); every
    /// verdict must match the cold solve
    /// of the row form (infeasible rays certify on the given LP, optimal objectives
    /// agree) and the re-solve branch must have run. Every dual loop inside the scope
    /// breaks down (`FORCE_BREAKDOWN_IN_SCOPE`); the re-solve runs outside it.
    #[test]
    fn a_broken_down_reduced_attempt_is_re_solved_2722() {
        let mut r = Lcg(0x2722_b4ea);
        let (mut forced, mut infeasible, mut optimal) = (0, 0, 0);
        REDUCED_RESOLVED.with(|c| c.set(0));
        for k in 0..1500 {
            let mut lp = random_lp(&mut r);
            if k % 2 == 0 {
                let i = r.below(lp.rows.len() as u64);
                let shift = 1.0 + r.below(400) as f64 * 5.0;
                if lp.lo[i].is_finite() {
                    lp.lo[i] += shift;
                }
                if lp.up[i].is_finite() {
                    lp.up[i] += shift;
                }
                if lp.lo[i] > lp.up[i] {
                    lp.up[i] = lp.lo[i];
                }
            }
            let (cs, cobj) = cold(&lp);
            if !matches!(cs, LpStatus::Infeasible | LpStatus::Optimal) {
                continue;
            }
            let (sp, m, nt, c, l, u, b) = equality_form(&lp);
            let before = REDUCED_RESOLVED.with(|c| c.get());
            super::super::dual::FORCE_BREAKDOWN_IN_SCOPE.with(|f| f.set(true));
            let got = solve_equality_presolved(&sp, m, nt, &c, &l, &u, &b, &opts(), &opts());
            super::super::dual::FORCE_BREAKDOWN_IN_SCOPE.with(|f| f.set(false));
            if REDUCED_RESOLVED.with(|c| c.get()) > before {
                forced += 1;
            }
            let Some((sol, _)) = got else { continue };
            match sol.status {
                LpStatus::Infeasible => {
                    assert_eq!(
                        cs,
                        LpStatus::Infeasible,
                        "infeasible on a feasible LP: {lp:?}"
                    );
                    assert!(
                        super::super::primal::farkas_ray_certifies_cols(
                            None, &sol.dual, &sp, nt, m, &b, &l, &u
                        ),
                        "the ray does not certify on the given LP: {lp:?}"
                    );
                    infeasible += 1;
                }
                LpStatus::Optimal => {
                    assert_eq!(cs, LpStatus::Optimal, "optimal on an infeasible LP: {lp:?}");
                    assert!(
                        (sol.obj - cobj).abs() <= 1e-6 * (1.0 + cobj.abs()),
                        "objective {} vs cold {cobj}: {lp:?}",
                        sol.obj
                    );
                    optimal += 1;
                }
                other => panic!("{other:?} from the route: {lp:?}"),
            }
        }
        eprintln!(
            "#2722 forced breakdowns: re-solved {forced}, infeasible {infeasible}, optimal \
             {optimal}"
        );
        assert!(forced >= 300, "only {forced} re-solves ran");
        assert!(
            infeasible >= 30 && optimal >= 300,
            "{infeasible} / {optimal}"
        );
    }

    /// #2722: the Farkas postsolve undoes each rule exactly. A doubleton equation whose
    /// eliminated column's bound is what makes the LP infeasible, and a singleton row
    /// whose bound is: the reduced LP's ray, mapped back, certifies on the original.
    #[test]
    fn postsolve_farkas_undoes_singletons_and_doubletons_2722() {
        // x0 + x1 = 10 (doubleton; x0 in [0, 2] bounds x1 to [8, 10]),
        // x1 + x2 <= 5 with x2 >= 0, and 2 x2 >= 0 as a singleton row: infeasible only
        // through the bound x1 takes from x0.
        let lp = RowLp {
            n: 3,
            rows: vec![
                vec![(0, 1.0), (1, 1.0)],
                vec![(1, 1.0), (2, 1.0)],
                vec![(2, 2.0)],
            ],
            lo: vec![10.0, INFV.copysign(-1.0), 0.0],
            up: vec![10.0, 5.0, INFV],
            c: vec![0.0; 3],
            l: vec![0.0, -INFV, -INFV],
            u: vec![2.0, INFV, INFV],
        };
        assert_eq!(cold(&lp).0, LpStatus::Infeasible);
        let p = presolve(&lp, 1e-9, 100).expect("presolve reduces it");
        assert!(
            p.stats.doubleton_eqs + p.stats.singleton_rows >= 2,
            "{:?}",
            p.stats
        );
        let (sp, m, nt, c, l, u, b) = equality_form(&lp);
        let (sol, _) = solve_equality_presolved(&sp, m, nt, &c, &l, &u, &b, &opts(), &opts())
            .expect("the mapped ray decides it");
        assert_eq!(sol.status, LpStatus::Infeasible);
        assert!(super::super::primal::farkas_ray_certifies_cols(
            None, &sol.dual, &sp, nt, m, &b, &l, &u
        ));
        // The same LP with room (x1 + x2 <= 9): feasible, never called infeasible.
        let mut ok = lp.clone();
        ok.up[1] = 9.0;
        assert_eq!(cold(&ok).0, LpStatus::Optimal);
        let (sp, m, nt, c, l, u, b) = equality_form(&ok);
        if let Some((sol, _)) =
            solve_equality_presolved(&sp, m, nt, &c, &l, &u, &b, &opts(), &opts())
        {
            assert_ne!(sol.status, LpStatus::Infeasible);
        }
    }

    #[test]
    fn lp_presolve_flag_parses_or_refuses() {
        assert_eq!(parse_lp_presolve(""), Ok(true));
        assert_eq!(parse_lp_presolve("0"), Ok(false));
        assert_eq!(parse_lp_presolve(" 1 "), Ok(true));
        assert!(parse_lp_presolve("on").is_err());
        assert!(parse_lp_presolve("yes please").is_err());
    }
}
