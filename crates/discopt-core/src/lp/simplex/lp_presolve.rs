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
                col_status,
                basic_vars,
            },
            x,
            y,
        )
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

/// A presolve that removes less than this fraction of `m + n` is not used: the
/// reduced solve is then the original solve plus a cleanup.
const MIN_REDUCTION: f64 = 0.01;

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
    let red = cold_dual_csc(&rsp, rm, rn, &rc, &rl, &ru, &rb, reduce_opts)?;
    run.secs[1] = t.elapsed().as_secs_f64();
    run.reduced_iters = red.iters;
    if red.status != LpStatus::Optimal || red.basis.col_status.len() != rn {
        return None;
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
        col_status,
        basic_vars,
    };
    let t = std::time::Instant::now();
    let sol = solve_lp_warm_csc(sp.clone(), m, n, c, l, u, b, Some(&start), clean_opts);
    run.secs[3] = t.elapsed().as_secs_f64();
    run.cleanup_iters = sol.iters;
    crate::profile::incr_by(
        crate::profile::Ctr::LpPresolveCleanupPivots,
        sol.iters as u64,
    );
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

    #[test]
    fn lp_presolve_flag_parses_or_refuses() {
        assert_eq!(parse_lp_presolve(""), Ok(true));
        assert_eq!(parse_lp_presolve("0"), Ok(false));
        assert_eq!(parse_lp_presolve(" 1 "), Ok(true));
        assert!(parse_lp_presolve("on").is_err());
        assert!(parse_lp_presolve("yes please").is_err());
    }
}
