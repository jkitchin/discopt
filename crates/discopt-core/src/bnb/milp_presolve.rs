//! MILP presolve on the row form `lo <= A x <= up`, `l <= x <= u` (gap plan §12.34).
//!
//! Provenance: the reductions follow HiGHS's presolve (`HPresolve`, MIT License,
//! <https://github.com/ERGO-Code/HiGHS>, Copyright (c) HiGHS): its rule set and its
//! accept tests guide this implementation, which is written for discopt's row form and
//! postsolve. See `THIRD_PARTY_NOTICES.md` at the repository root, and
//! `lp/highs_cutgen/mod.rs` for why discopt carries such code in Rust rather than
//! linking a native solver.
//!
//! Phase 1 (this module): reductions whose only primal postsolve is "this column was
//! fixed at this value" --
//! - fixed columns (`l == u`) are substituted out;
//! - empty rows are checked and dropped; singleton rows become column bounds;
//! - redundant rows (activity range inside the row range) are dropped;
//! - forcing rows (activity range touching the row range at one end) fix their columns;
//! - empty columns are fixed at their best bound by cost;
//! - dual fixing: a column whose cost and every row push the same way is fixed at that
//!   bound (keeps at least one optimal solution);
//! - parallel rows (found by hashing the normalized row, not pairwise) are merged;
//! - doubleton equations `a x_s + b x_t = rhs` substitute `x_s` out (HiGHS
//!   `doubletonEq`: a continuous `x_s` preferred; two integers only when `b/a` and
//!   `rhs/a` are integral), `x_s`'s bounds becoming implied bounds on `x_t`.
//! - the aggregator (HiGHS `aggregator`): an implied-free column of an equality row
//!   (the row alone keeps it within its bounds) is substituted out, subject to
//!   HiGHS's pivot threshold (0.01 of the row's largest coefficient) and fill-in limit
//!   (10); an integer column only when every other column of the row is integer and
//!   every ratio and the right-hand side divided by its coefficient are integral.
//!
//! - bound propagation: integer bounds tightened from row activities; continuous
//!   columns keep implied bounds that feed only the aggregator's implied-free test;
//! - dominated columns (HiGHS `detectDominatedCol`): the reduced cost is bounded over a
//!   box of row duals (row signs, tightened one step by the dual constraints of continuous
//!   columns with an infinite bound) and a (weakly) dominated column is fixed; see
//!   `Work::dominated_cols` for why this is valid for a MILP.
//!
//! - dominated column pairs (Achterberg et al. 2020 §6.4; Gamrath et al. 2015 Thm. 3;
//!   HiGHS `dominatedColumns`): fixings and integer bound tightenings; see
//!   `Work::dominated_pairs`.
//!
//! - parallel columns with proportional costs merged (`PostOp::Split` undoes it).
//!
//! - sparsify (HiGHS `sparsify`, opt-in via `presolve_opts(.., implied_int, sparsify = true)`):
//!   multiples of equality rows added to other rows to cancel nonzeros; see
//!   `Work::sparsify`.
//!
//! Postsolve replays a stack of fixings and substitutions in reverse.
//!
//! Every step is exact up to `feastol` on the row activity, and the caller re-verifies
//! the postsolved point on the original rows before it may count toward a certificate.
//! That re-verification protects the incumbent, not the dual bound, so one rule is
//! stricter (#2539): a step that fixes or tightens a column while the row or bound
//! limiting it STAYS must hold exactly (compensated sums where it sums). Within the
//! tolerance it leaves an optimum that violates the kept row, the search's exact cuts
//! and Farkas proofs remove it, and the bound is false. A step that drops the row
//! relaxes the problem and may use the tolerance. Measured by a presolve differential
//! fuzz (12000 small MILPs, presolve on vs off, dual bound against an exactly feasible
//! point): 18 false bounds from forcing rows, column stuffing and the implied-bound
//! domination fixing before, 0 after; cases in `python/tests/test_presolve_exact_fixings.py`.

use std::collections::{HashMap, HashSet};

const INF: f64 = f64::INFINITY;

/// Exact rounding error of `v = fl(a + b)` (Knuth's two-sum), as a magnitude.
fn two_sum_err(a: f64, b: f64, v: f64) -> f64 {
    let bb = v - a;
    ((a - (v - bb)) + (b - bb)).abs()
}

/// `*v -= a * x`, carrying what the rounding loses into the next such update (#2788).
///
/// Presolve folds a fixed column into its rows' sides one column at a time. On 200 columns
/// with `a x = 1e8` each fold rounds at 1e-8 or worse, and the errors stay after the large
/// terms have cancelled: `3.00001 - 2.97` came out below 0.03, the singleton row
/// `0.03 z <= side` fixed the binary `z` at 0, and the search certified 1 for a maximum
/// of 2. `carry` is `(value, rest)`, the exact running side being `value + rest`; it is
/// used only while the stored value is still the one it belongs to, so any other rule that
/// rewrites `v` simply starts a new carry. A fold that rounds nothing gives the plain
/// result, bit for bit.
fn sub_product(v: &mut f64, carry: &mut (f64, f64), a: f64, x: f64) {
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        (s, (a - (s - bb)) + (b - bb))
    }
    let rest = if carry.0 == *v { carry.1 } else { 0.0 };
    let p = a * x;
    let (s, e) = two_sum(*v, -p);
    let low = (e - a.mul_add(x, -p)) + rest;
    if !low.is_finite() {
        *v = s;
        *carry = (s, 0.0);
        return;
    }
    *carry = two_sum(s, low);
    *v = carry.0;
}

/// A coefficient at most this fraction of its row's largest is noise to the presolve
/// rules ([`Work::is_noise`]); and a singleton row's lone coefficient at most this in
/// absolute value is left alone.
const NOISE_REL: f64 = 1e-9;

/// HiGHS's `small_matrix_value` default (`HighsOptions.h:787`): HiGHS keeps a matrix
/// entry only when `|a| > small_matrix_value` (`HighsMatrixUtils.cpp:257`), so none of its
/// presolve rules ever sees one at most this. [`Work::is_noise`] applies it as an absolute
/// floor under the relative `NOISE_REL` (#2362 sweep).
const SMALL_MATRIX_VALUE: f64 = 1e-9;

/// The integrality slack of the pairwise domination tightening
/// ([`Work::dominated_pairs_loop`]).
const DOM_INT_SLACK: f64 = 1e-6;
/// Row entries that one [`Work::dominated_pairs`] pass goes over for the pairs that only the
/// rounding of a scan decides ([`Work::worst_move_bound`]); after that they are left alone,
/// which gives up a tightening and is sound. About 0.3 s; the pairs of one row of 200 columns
/// stay below it. Lower in tests, above what a small random model needs.
const DOM_TOSS_UPS: usize = if cfg!(test) { 1_000_000 } else { 25_000_000 };
/// How far all dominations together may move a side of a row out, relative to `1 + |side|`: a
/// tenth of the driver's row acceptance tolerance (`ROW_VERIFY_TOL`).
const DOM_RELAX_BUDGET: f64 = 5e-7;

/// The most row-side relaxation [`Work::cancel_entry`] accepts to remove a cancellation
/// leftover above 1e-12 (and at most [`SMALL_MATRIX_VALUE`]): the term's activity over
/// its column's box, `|v| max(|l|, |u|)`. Far below the feasibility tolerance, so the
/// rows the search sees move by less than any point is judged on.
const CANCEL_MAX_RELAX: f64 = 1e-9;

/// The most the rounding of substitutions may move a bound derived from an equation, in
/// units of the bounded column (the rounding over the row's smallest coefficient), for
/// the equation to stay one: a thousandth of the 1e-6 a bound on an integer column is
/// rounded with. Past it the equation becomes a range as wide as the rounding (#2756).
const EQ_ERR_MAX_REACH: f64 = 1e-9;

/// The largest relative rounding error of a coefficient that a doubleton substitution may
/// leave ([`cancels_badly`]).
const SUBST_MAX_REL_ERR: f64 = 1e-9;

/// The tolerance a presolve infeasibility verdict needs: HiGHS 1.16's
/// `HPresolve::primal_feastol`, which is `mip_feasibility_tolerance` (1e-6) for a MIP
/// (`HPresolve::setInput`) and is what `emptyRow`, `rowPresolve`'s
/// `checkRowPrimalInfeasible` and `checkFixedColumn` compare against. The reductions
/// here run at a 1e-9 relative tolerance; declaring infeasibility at that one called a
/// problem infeasible that the search, at 1e-6, solves (#2225, measured on a 500 x 626
/// IIS probe of MIPcc27 `dell`: an empty row left with `lo = 4.4e-9`, while presolve-off
/// found a point violating no row by more than 4.4e-9).
const VERDICT_FEASTOL: f64 = 1e-6;

/// Whether [`Work::cancel_entry`] removes a nonzero leftover `v` on a column whose box
/// reaches `reach = max(|l|, |u|)`: `|v| <= 1e-12` on a bounded column, or `|v| <=`
/// [`SMALL_MATRIX_VALUE`] with `|v| reach <=` [`CANCEL_MAX_RELAX`].
fn cancel_removable(v: f64, reach: f64) -> bool {
    let a = v.abs();
    reach.is_finite()
        && reach < INF
        && (a <= 1e-12 || (a <= SMALL_MATRIX_VALUE && a * reach <= CANCEL_MAX_RELAX))
}

/// Whether the coefficient `ct - cs b / a` that a substitution with pivot `a` writes is
/// mostly rounding: the products cancel so far that their rounding exceeds
/// [`SUBST_MAX_REL_ERR`] of what is left. `59994 x + 0.5 y - 349964.9999961853 z = d` with
/// `6 x - 35 z = e` leaves `6.5e-7 x + 0.5 y = d'`, whose rounding moved `x` 1e-4 past its
/// bound and certified 764587 for an optimum of 2.75. An exact cancellation (parallel
/// entries) leaves nothing, and a leftover [`Work::cancel_entry`] removes is relaxed for
/// there; `reach` is that of the column.
fn cancels_badly(ct: f64, a: f64, cs: f64, b: f64, reach: f64) -> bool {
    let (p1, p2) = (ct * a, cs * b);
    let left = (p1 - p2).abs();
    let size = p1.abs().max(p2.abs()) * f64::EPSILON;
    if left * SUBST_MAX_REL_ERR >= size {
        return false;
    }
    // Close: decide with the products' exact errors.
    let (e1, e2) = (ct.mul_add(a, -p1), cs.mul_add(b, -p2));
    let left = ((p1 - p2) + (e1 - e2)).abs();
    left != 0.0 && !cancel_removable(ct - cs * b / a, reach)
}

/// A MILP in row form.
#[derive(Clone, Debug)]
pub struct RowForm {
    /// Columns.
    pub n: usize,
    /// Rows as `(columns, values)`.
    pub rows: Vec<(Vec<usize>, Vec<f64>)>,
    /// Row lower sides (`-inf` when absent).
    pub lo: Vec<f64>,
    /// Row upper sides (`+inf` when absent).
    pub up: Vec<f64>,
    /// Objective (minimize).
    pub c: Vec<f64>,
    /// Column lower bounds.
    pub l: Vec<f64>,
    /// Column upper bounds.
    pub u: Vec<f64>,
    /// Integrality.
    pub is_int: Vec<bool>,
}

/// Reduction counts.
#[derive(Clone, Debug, Default)]
pub struct PresolveStats {
    /// Fixed columns removed.
    pub fixed_cols: usize,
    /// Empty rows removed.
    pub empty_rows: usize,
    /// Singleton rows turned into bounds.
    pub singleton_rows: usize,
    /// Redundant rows removed.
    pub redundant_rows: usize,
    /// Rows redundant only over implied bounds of continuous columns.
    pub redundant_rows_implied: usize,
    /// Forcing rows (their columns fixed).
    pub forcing_rows: usize,
    /// Empty columns fixed.
    pub empty_cols: usize,
    /// Columns fixed by dual arguments.
    pub dual_fixed: usize,
    /// Parallel rows merged.
    pub parallel_rows: usize,
    /// Near-parallel rows (parallel but for singleton columns) where an equation was
    /// added to the other row (HiGHS `equalityRowAddition` in `detectParallelRowsAndCols`).
    pub parallel_eq_added: usize,
    /// Rows `scaleMIP` scaled.
    pub scaled_rows: usize,
    /// Dominated columns fixed because the dominating column's bound is implied by the
    /// rows (HiGHS `isUpperImplied` / `isLowerImplied` in `dominatedColumns`).
    pub dominated_fixed_implied: usize,
    /// Dominated columns fixed through a common clique (HiGHS `haveCommonClique` in
    /// `dominatedColumns`).
    pub dominated_fixed_clique: usize,
    /// Equations removed by simple probing (Achterberg et al. 2020, section 3.6): a
    /// unit-range integer column fixes all the others at a bound, which are then
    /// substituted by it.
    pub eq_probed_rows: usize,
    /// Columns substituted by simple probing on an equation.
    pub eq_probed_cols: usize,
    /// All-integer rows replaced by an integral-coefficient row with rounded sides.
    pub int_scaled_rows: usize,
    /// One-sided all-integer rows replaced by a Chvatal-Gomory rounding (section 3.4).
    pub cg_rows: usize,
    /// Continuous columns `scaleMIP` scaled.
    pub scaled_cols: usize,
    /// Integer columns of an all-integer equation substituted by `x = d z + b`
    /// ([`Work::eq_gcd`]).
    pub eq_gcd_cols: usize,
    /// Integer columns of an all-integer equation fixed because `x = d z + b` leaves
    /// one value of `z` in their bounds.
    pub eq_gcd_fixed: usize,
    /// Continuous columns of an otherwise integral equation scaled into an implied
    /// integer (`x = s z`), still alive at the end of presolve.
    pub eq_implied_int: usize,
    /// Doubleton equations substituted out.
    pub doubleton_eqs: usize,
    /// Implied-free columns aggregated out of equality rows.
    pub aggregated: usize,
    /// Integer bound tightenings by row-activity propagation.
    pub propagated: usize,
    /// Columns fixed as (weakly) dominated by row-dual bounds.
    pub dominated_cols: usize,
    /// Of those, fixings that needed a row-dual bound derived from a column.
    pub dominated_by_derived: usize,
    /// Dominated column pairs that fixed or tightened a column.
    pub dominated_pairs: usize,
    /// Of those, dominations admitted by relaxing a row (`Work::dom_row_ok`).
    pub dominated_pairs_relaxed: usize,
    /// Aggregations refused because a column the implied-free test reads has crossed
    /// effective bounds (`Work::crossed_eff_bounds`).
    pub agg_crossed_refused: usize,
    /// Parallel columns merged.
    pub parallel_cols: usize,
    /// Continuous columns marked integral because an equality row implies it
    /// (HiGHS `isImpliedInteger`, primal detection).
    pub implied_int_primal: usize,
    /// Continuous columns marked integral because some optimum has them integral
    /// (HiGHS `isImpliedInteger`, dual detection).
    pub implied_int_dual: usize,
    /// Sparsify (`DISCOPT_MILP_SPARSIFY`): row additions `row += lambda * eq` made.
    pub sparsified_rows: usize,
    /// Sparsify: net nonzeros removed by those additions (cancelled minus fill-in;
    /// the singleton / doubleton clean-up after them is counted under its own rule).
    pub sparsify_nz_removed: usize,
    /// Sparsify: additions HiGHS would make that were refused because they leave a
    /// round-off entry that cannot be removed soundly (see `Work::sparsify`).
    pub sparsify_refused_roundoff: usize,
    /// Presolve probing (`Work::probing`): set-packing rows removed as subsumed by
    /// merged cliques.
    pub probing_rows: usize,
    /// Singleton columns fixed by `Work::col_stuffing`.
    pub col_stuffed: usize,
    /// Columns eliminated by Fourier-Motzkin ([`Work::fourier_motzkin`]).
    pub fm_cols: usize,
    /// Rows Fourier-Motzkin added.
    pub fm_rows_added: usize,
    /// Variable-bound rows [`Work::aggregate_var_bounds`] merged away.
    pub vb_rows_removed: usize,
    /// Aggregated variable-bound rows it wrote.
    pub vb_rows_written: usize,
    /// Rows lifting for probing lifted ([`Work::lifting_for_probing_apply`]).
    pub lift_rows_modified: usize,
    /// Rows [`Work::normalise_clique_rows`] rewrote as set packing / partitioning.
    pub clique_rows_normalised: usize,
    /// Columns it fixed (a coefficient past the right-hand side).
    pub clique_rows_fixed: usize,
    /// Rows `Prober::presolve_enumeration` enumerated.
    pub enum_rows: usize,
    /// Cliques it added.
    pub enum_cliques: usize,
    /// Bounds it tightened.
    pub enum_bounds: usize,
    /// Coefficients changed by `Work::strengthen_inequalities`.
    pub strengthened_coefs: usize,
    /// Rows `Work::strengthen_inequalities` stopped on a degenerate cover: every cover
    /// coefficient rounded to 0, HiGHS's `slackupper >= 0` assert (#2225).
    pub strengthen_degenerate_covers: usize,
    /// Zero-cost singleton columns projected out of their ranged row.
    pub zero_cost_singletons: usize,
    /// Probing calls (more than one with `DISCOPT_MILP_PRESOLVE_PROBING_REPEAT`).
    pub probing_calls: usize,
    /// Presolve probing: clique-extension entries added to rows.
    pub probing_lifted: usize,
    /// Presolve probing: columns fixed.
    pub probing_fixed: usize,
    /// Presolve probing: bounds tightened (columns left unfixed).
    pub probing_bounds: usize,
    /// Presolve probing: columns substituted out.
    pub probing_substituted: usize,
    /// Dual-fix probing: dual fixings made inside probes.
    pub probing_dual_fixed: usize,
    /// Dual-fix probing: global fixings and clique pairs both probes concluded.
    pub probing_dual_concluded: usize,
    /// Forcing columns removed with their rows ([`Work::forcing_cols`]).
    pub forcing_cols: usize,
    /// Rows removed by forcing columns.
    pub forcing_col_rows: usize,
    /// Inequality rows turned into equations by their implied row-dual sign
    /// ([`Work::dual_implied_equations`]).
    pub dual_implied_eqs: usize,
    /// Passes over the rule set.
    pub passes: usize,
    /// Aggregator implied-free tests answered from [`Work::implied_free_rejected`]
    /// (a column already rejected with nothing changed since).
    pub implied_free_cached: usize,
    /// Aggregator implied-integral tests answered from `Work::implied_integral_seen`.
    pub implied_integral_cached: usize,
    /// Aggregator implied-free tests decided by `Work::implied_free_screen` without
    /// the exact recomputation.
    pub implied_free_screened: usize,
    /// Row aggregates built for the implied-free screen (`Work::row_agg_at_epoch`): the
    /// screen's work, as it reads each row it builds in full.
    pub row_agg_builds: usize,
    /// The caller's deadline stopped presolve before its fixpoint (`presolve_until`).
    /// Every reduction applied up to then is complete, so the result is a valid, less
    /// reduced problem.
    pub deadline_stopped: bool,
    /// Costs within their rounding error of 0, but not 0, that a substitution put on a column
    /// without a bound on the side where they get better: the reduced problem may be unbounded
    /// where the original is not.
    pub noise_costs: usize,
    /// The lists of the columns' rows did not hold any more (`Work::lists_hold`), and the
    /// problem is returned as it came.
    pub lists_broken: bool,
}

/// One postsolve step.
#[derive(Clone, Debug)]
pub enum PostOp {
    /// Column `j` fixed at `v`.
    Fix(usize, f64),
    /// `x_s = (rhs - b x_t) / a` (original indices).
    Subst {
        /// Substituted column.
        s: usize,
        /// Staying column.
        t: usize,
        /// Coefficient of `x_s`.
        a: f64,
        /// Coefficient of `x_t`.
        b: f64,
        /// Right-hand side.
        rhs: f64,
    },
    /// `x_s = (rhs - sum_k a_k x_k) / a` (original indices).
    Agg {
        /// Substituted column.
        s: usize,
        /// Its coefficient.
        a: f64,
        /// Right-hand side.
        rhs: f64,
        /// The row's other entries.
        terms: Vec<(usize, f64)>,
    },
    /// Forcing column (HiGHS `forcingColumn`): `x_j`, with zero cost and unbounded in
    /// direction `dir` (`-1` down, `+1` up), was removed with all its rows, each of
    /// which moving `x_j` that way only relaxes. Postsolve moves `x_j` from its finite
    /// bound (or 0) just far enough to satisfy every row, rounded outward when integral.
    Forcing {
        /// The column.
        j: usize,
        /// Direction it is unbounded in.
        dir: f64,
        /// Its finite bound on the other side (`dir = -1`: upper), or infinite.
        bound: f64,
        /// Integrality of `x_j`.
        int: bool,
        /// The removed rows as `(entries, finite side)`, entries including `x_j`.
        rows: Vec<(Vec<(usize, f64)>, f64)>,
    },
    /// Column `j` (no cost, bounds `[l, u]`) eliminated by Fourier-Motzkin from
    /// `rows` (entries in original indices, sides): undone by picking `x_j` in the
    /// interval those rows leave it.
    Fm {
        /// Eliminated column.
        j: usize,
        /// Its lower bound.
        l: f64,
        /// Its upper bound.
        u: f64,
        /// The rows it was eliminated from, as they were then.
        #[allow(clippy::type_complexity)]
        rows: Vec<(Vec<(usize, f64)>, f64, f64)>,
    },
    /// Zero-cost singleton (HiGHS `zeroCostSingleton`): continuous `x_j`, zero cost,
    /// was the only column of row `lo <= a x_j + terms <= up` outside `terms` and was
    /// projected out into the row's sides. Postsolve puts `x_j` in `[l, u]` where the
    /// row holds, nearest 0.
    Slack {
        /// The column.
        j: usize,
        /// Its coefficient.
        a: f64,
        /// The row's sides before the projection.
        lo: f64,
        /// Upper side.
        up: f64,
        /// The column's bounds.
        l: f64,
        /// Upper bound.
        u: f64,
        /// The row's other entries.
        terms: Vec<(usize, f64)>,
    },
    /// Column `j` transformed (HiGHS `transformColumn`, [`Work::transform_col`]): the
    /// reduced problem holds `x'` with `x_j = s x' + b`.
    Affine {
        /// The column.
        j: usize,
        /// Its scale.
        s: f64,
        /// Its constant.
        b: f64,
    },
    /// Continuous column `j` scaled (HiGHS `scaleMIP`): the reduced problem holds
    /// `x' = x_j / s`, so `x_j = s x'`. Made after every other reduction (HiGHS scales on
    /// its way out of presolve), so it is undone first.
    Scale {
        /// The column.
        j: usize,
        /// Its scale (a power of 2).
        s: f64,
    },
    /// Parallel columns merged: column `j` carried `x' = x_j + s x_k`; split it back
    /// within the original bounds (`x_k` integral when `k_int`, `x_j` when `j_int`).
    Split {
        /// Kept column (holds `x'`).
        j: usize,
        /// Removed column.
        k: usize,
        /// Scale: column `k` = `s` times column `j`.
        s: f64,
        /// Bounds of `x_j` before the merge.
        lj: f64,
        /// Upper bound of `x_j` before the merge.
        uj: f64,
        /// Bounds of `x_k`.
        lk: f64,
        /// Upper bound of `x_k`.
        uk: f64,
        /// Integrality of `x_j`.
        j_int: bool,
        /// Integrality of `x_k`.
        k_int: bool,
    },
}

/// Split `x'` into `(x_j, x_k)` with `x_j + s x_k = x'` inside the bounds (see
/// `PostOp::Split`); the merge conditions make such a split exist.
#[allow(clippy::too_many_arguments)]
fn split_parallel(
    xp: f64,
    s: f64,
    lj: f64,
    uj: f64,
    lk: f64,
    uk: f64,
    j_int: bool,
    k_int: bool,
) -> (f64, f64) {
    // x_k in [(x' - u_j)/s, (x' - l_j)/s] (ordered by the sign of s), within [l_k, u_k].
    let (a, b) = ((xp - uj) / s, (xp - lj) / s);
    let (mut lo, mut hi) = if s > 0.0 { (a, b) } else { (b, a) };
    lo = if lo.is_nan() { -INF } else { lo.max(lk) };
    hi = if hi.is_nan() { INF } else { hi.min(uk) };
    if k_int {
        lo = (lo - 1e-9).ceil();
        hi = (hi + 1e-9).floor();
    }
    let xk = if lo.is_finite() {
        lo
    } else if hi.is_finite() {
        hi
    } else {
        0.0f64.max(lk).min(uk)
    };
    let mut xj = xp - s * xk;
    if j_int {
        xj = xj.round();
    }
    (xj, xk)
}

/// The presolved problem and how to map its solutions back.
#[derive(Clone, Debug)]
pub struct Presolved {
    /// The reduced problem (columns renumbered `0..keep_cols.len()`).
    pub form: RowForm,
    /// Original index of each reduced column.
    pub keep_cols: Vec<usize>,
    /// Original index of each reduced row.
    pub keep_rows: Vec<usize>,
    /// Per reduced row, the constant moved out of its activity (fixed columns,
    /// substitutions): reduced `lo/up` = original `lo/up` minus this, unless a merge or
    /// tightening also changed the range.
    pub row_shift: Vec<f64>,
    /// Per reduced row: the row no longer equals the original row minus its shift
    /// (`row_shift`), because a rule rewrote its coefficients or sides in a way the
    /// shift does not carry: a zero-cost singleton projected out of it (sides widened),
    /// coefficient strengthening, a clique extension, a near-miss domination's
    /// relaxation (`dominated_pairs`), or a near-parallel column merge's widening
    /// (`parallel_cols`). Its range must then be taken
    /// as is: intersecting it with the original row's range (as the driver's rebuild
    /// does with the original slack's bounds) imposes the original sides on different
    /// coefficients, which can cut feasible points off (measured 2026-12-05: false
    /// certificates on neos-1067731 and supportcase25 with zero-cost singletons on).
    pub row_rewritten: Vec<bool>,
    /// Per reduced row, the factor `scaleMIP` multiplied it by (a power of 2, negative
    /// for a `>=` row it turned into a `<=` row; 1 when unscaled): the reduced row is
    /// `row_scale` times (the original row minus `row_shift`), sides included.
    pub row_scale: Vec<f64>,
    /// Per reduced column, its `scaleMIP` scale (`PostOp::Scale`; 1 when unscaled): a
    /// value `x_j` of the original column is `(x_j - col_offset) / col_scale` in the
    /// reduced problem. Also carries the scale of [`PostOp::Affine`] transforms.
    pub col_scale: Vec<f64>,
    /// Per reduced column, the constant of its [`PostOp::Affine`] transforms (0 when
    /// none): see `col_scale`.
    pub col_offset: Vec<f64>,
    /// Postsolve steps, in the order they were made.
    pub ops: Vec<PostOp>,
    /// Objective constant of the removed columns.
    pub offset: f64,
    /// Presolve proved the problem infeasible.
    pub infeasible: bool,
    /// Counts.
    pub stats: PresolveStats,
    /// Reduced-column indices of the columns that were continuous in the input and that
    /// [`Work::detect_implied_integers`] marked integral (primal and dual rules), in
    /// increasing order. They are integer in `form.is_int` (branching, cuts, propagation
    /// may use their integrality) but not integer in the original problem: HiGHS keeps
    /// these columns out of `integer_cols` (the heuristics' set) and in `integral_cols`
    /// (`HighsMipSolverData.cpp:1013-1050`). The reduced problem still needs them
    /// integral: a later step can have taken out an integer column that is integral only
    /// where they are, so a point with one of them fractional may map back to one that
    /// the original problem does not have.
    pub implied_int_cols: Vec<usize>,
}

impl Presolved {
    /// Every original column as `scale * reduced + offset`, exact for the columns in
    /// `locked` ([`presolve_locked`] fixes or keeps them, never substitutes them); the
    /// entries of other removed columns are meaningless.
    pub fn column_map(&self, locked: &[bool]) -> Vec<crate::bnb::convex_terms::ColMap> {
        use crate::bnb::convex_terms::{ColMap, NONE};
        let n = locked.len();
        let fixed = self.postsolve(&vec![0.0; self.keep_cols.len()], n);
        let mut map: Vec<ColMap> = fixed
            .iter()
            .map(|&v| ColMap {
                col: NONE,
                scale: 0.0,
                off: v,
            })
            .collect();
        for (k, &j) in self.keep_cols.iter().enumerate() {
            map[j] = ColMap {
                col: k,
                scale: self.col_scale[k],
                off: self.col_offset[k],
            };
        }
        for op in &self.ops {
            let gone: &[usize] = match op {
                PostOp::Subst { s, .. } | PostOp::Agg { s, .. } => &[*s],
                PostOp::Forcing { j, .. } | PostOp::Fm { j, .. } | PostOp::Slack { j, .. } => &[*j],
                PostOp::Split { j, k, .. } => &[*j, *k],
                PostOp::Fix(..) | PostOp::Scale { .. } | PostOp::Affine { .. } => &[],
            };
            assert!(
                gone.iter().all(|&j| !locked[j]),
                "presolve eliminated a locked column: {op:?}"
            );
        }
        map
    }

    /// The `n` original columns as [`Self::column_map`] gives them, those that were taken out
    /// included: the constant part of one that depends on others is NaN.
    pub fn kept_columns(&self, n: usize) -> Vec<crate::bnb::convex_terms::ColMap> {
        let mut map = vec![crate::debug::gone(); n];
        for op in &self.ops {
            if let PostOp::Fix(j, v) = *op {
                map[j].off = v;
            }
        }
        for (k, &j) in self.keep_cols.iter().enumerate() {
            map[j] = crate::bnb::convex_terms::ColMap {
                col: k,
                scale: self.col_scale[k],
                off: self.col_offset[k],
            };
        }
        map
    }

    /// Original-space point from a reduced-space point.
    pub fn postsolve(&self, x_red: &[f64], n_orig: usize) -> Vec<f64> {
        let mut x = vec![0.0; n_orig];
        for (k, &j) in self.keep_cols.iter().enumerate() {
            x[j] = x_red[k];
        }
        for op in self.ops.iter().rev() {
            match *op {
                PostOp::Fix(j, v) => x[j] = v,
                PostOp::Subst { s, t, a, b, rhs } => x[s] = (rhs - b * x[t]) / a,
                PostOp::Agg {
                    s,
                    a,
                    rhs,
                    ref terms,
                } => {
                    x[s] = (rhs - terms.iter().map(|&(k, v)| v * x[k]).sum::<f64>()) / a;
                }
                PostOp::Forcing {
                    j,
                    dir,
                    bound,
                    int,
                    ref rows,
                } => {
                    // Start at the finite bound (or 0) and move by `dir` while a row
                    // needs it: every row is `a x_j + rest <= side` read in the
                    // direction that relaxes it.
                    let mut v = if bound.is_finite() { bound } else { 0.0 };
                    for (terms, side) in rows {
                        let (mut a, mut rest) = (0.0, 0.0);
                        for &(k, c) in terms {
                            if k == j {
                                a += c;
                            } else {
                                rest += c * x[k];
                            }
                        }
                        // The row's value at `x_j` must lie on the side's good half:
                        // `t = (side - rest) / a`, and `v` moves past it in `dir`.
                        let t = (side - rest) / a;
                        if dir < 0.0 {
                            v = v.min(t);
                        } else {
                            v = v.max(t);
                        }
                    }
                    if int {
                        v = if dir < 0.0 {
                            (v + 1e-9).floor()
                        } else {
                            (v - 1e-9).ceil()
                        };
                    }
                    x[j] = v;
                }
                PostOp::Fm { j, l, u, ref rows } => {
                    // Every stored row bounds `x_j` given the columns restored so far;
                    // Fourier-Motzkin kept their projection, so the interval is
                    // nonempty up to rounding. `x_j` has no cost: any point of it is
                    // optimal.
                    let (mut tlo, mut tup) = (l, u);
                    for (terms, lo, up) in rows {
                        let mut a = 0.0;
                        let mut rest = 0.0;
                        for &(k, v) in terms {
                            if k == j {
                                a += v;
                            } else {
                                rest += v * x[k];
                            }
                        }
                        if a == 0.0 {
                            continue;
                        }
                        let (t1, t2) = ((lo - rest) / a, (up - rest) / a);
                        let (r1, r2) = if a > 0.0 { (t1, t2) } else { (t2, t1) };
                        tlo = tlo.max(r1);
                        tup = tup.min(r2);
                    }
                    x[j] = if tlo <= tup {
                        0.0f64.max(tlo).min(tup)
                    } else {
                        0.5 * (tlo + tup)
                    };
                }
                PostOp::Slack {
                    j,
                    a,
                    lo,
                    up,
                    l,
                    u,
                    ref terms,
                } => {
                    let rest: f64 = terms.iter().map(|&(k, v)| v * x[k]).sum();
                    let (t1, t2) = ((lo - rest) / a, (up - rest) / a);
                    let (tlo, tup) = if a > 0.0 { (t1, t2) } else { (t2, t1) };
                    x[j] = 0.0f64.max(tlo.max(l)).min(tup.min(u)).max(l).min(u);
                }
                PostOp::Scale { j, s } => x[j] *= s,
                PostOp::Affine { j, s, b } => x[j] = s * x[j] + b,
                PostOp::Split {
                    j,
                    k,
                    s,
                    lj,
                    uj,
                    lk,
                    uk,
                    j_int,
                    k_int,
                } => {
                    let (xj, xk) = split_parallel(x[j], s, lj, uj, lk, uk, j_int, k_int);
                    x[j] = xj;
                    x[k] = xk;
                }
            }
        }
        x
    }
}

/// HiGHS's indexed max-heap of Fourier-Motzkin candidates (`fourierMotzkin`'s `Heap`),
/// ordered by nonzero reduction, then row reduction.
struct FmHeap {
    entries: Vec<(usize, i64, i64)>,
    pos: Vec<usize>,
}

impl FmHeap {
    const NONE: usize = usize::MAX;
    fn new(n: usize) -> Self {
        FmHeap {
            entries: Vec::new(),
            pos: vec![Self::NONE; n],
        }
    }
    fn len(&self) -> usize {
        self.entries.len()
    }
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    fn contains(&self, c: usize) -> bool {
        self.pos[c] != Self::NONE
    }
    fn push(&mut self, c: usize, ne: i64, mr: i64) {
        self.pos[c] = self.entries.len();
        self.entries.push((c, ne, mr));
    }
    fn insert(&mut self, c: usize, ne: i64, mr: i64) {
        self.push(c, ne, mr);
        self.sift_up(self.pos[c]);
    }
    /// HiGHS `top()` then `remove(top)`.
    fn pop(&mut self) -> Option<usize> {
        let c = self.entries.first()?.0;
        self.remove(c);
        Some(c)
    }
    fn remove(&mut self, c: usize) {
        let p = self.pos[c];
        if p == Self::NONE {
            return;
        }
        let last = self.entries.len() - 1;
        self.swap(p, last);
        self.pos[c] = Self::NONE;
        self.entries.pop();
        self.sift_up(p);
        self.sift_down(p);
    }
    fn update(&mut self, c: usize, ne: i64, mr: i64) {
        let p = self.pos[c];
        if p == Self::NONE {
            return;
        }
        self.entries[p].1 = ne;
        self.entries[p].2 = mr;
        self.sift_up(p);
        self.sift_down(p);
    }
    fn heapify(&mut self) {
        for i in (0..self.entries.len() / 2).rev() {
            self.sift_down(i);
        }
    }
    fn better(&self, i: usize, j: usize) -> bool {
        let (a, b) = (self.entries[i], self.entries[j]);
        if a.1 != b.1 {
            a.1 > b.1
        } else {
            a.2 > b.2
        }
    }
    fn swap(&mut self, i: usize, j: usize) {
        if i == j {
            return;
        }
        self.entries.swap(i, j);
        self.pos[self.entries[i].0] = i;
        self.pos[self.entries[j].0] = j;
    }
    fn sift_up(&mut self, mut i: usize) {
        if i >= self.entries.len() {
            return;
        }
        while i > 0 {
            let parent = (i - 1) / 2;
            if !self.better(i, parent) {
                break;
            }
            self.swap(i, parent);
            i = parent;
        }
    }
    fn sift_down(&mut self, mut i: usize) {
        let n = self.entries.len();
        if i >= n {
            return;
        }
        loop {
            let mut best = i;
            let (l, r) = (2 * i + 1, 2 * i + 2);
            if l < n && self.better(l, best) {
                best = l;
            }
            if r < n && self.better(r, best) {
                best = r;
            }
            if best == i {
                break;
            }
            self.swap(i, best);
            i = best;
        }
    }
}

/// Column-major snapshot of the alive rows for [`Work::dominated_pairs`], with
/// hashed-row sign signatures (HiGHS `dominatedColumns`' idea, re-derived for this
/// rule's test). The rule only tightens bounds, so the rows do not change while it
/// runs and the snapshot stays exact.
///
/// Per column `c`, bit `h(r)` (`h` maps a row to 0..32) of:
/// `[0]` rows with `a_cr > 0`, `[1]` rows with `a_cr < 0`, `[2]` finite-upper rows
/// with `a_cr > EPS`, `[3]` finite-upper rows with `a_cr < -EPS`, `[4]` finite-lower
/// rows with `a_cr > EPS`, `[5]` finite-lower rows with `a_cr < -EPS`.
/// See [`DomIndex::may_dominate`] for why a failed subset test is a proof that the
/// pair fails [`Work::dominates`].
struct DomIndex {
    colvals: Vec<Vec<(usize, f64)>>,
    sig: Vec<[u32; 6]>,
    /// Dense row-indexed coefficients of one column at a time (all `0.0` between uses).
    scratch: Vec<f64>,
}

impl DomIndex {
    const EPS: f64 = 1e-9;

    fn bit(r: usize) -> u32 {
        1u32 << ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 59)
    }

    fn new(w: &Work) -> Self {
        let mut colvals: Vec<Vec<(usize, f64)>> = vec![Vec::new(); w.n];
        let mut sig = vec![[0u32; 6]; w.n];
        for (r, (cols, vals)) in w.rows.iter().enumerate() {
            if !w.row_alive[r] {
                continue;
            }
            let b = Self::bit(r);
            let (upf, lof) = (w.up[r].is_finite(), w.lo[r].is_finite());
            for (&c, &a) in cols.iter().zip(vals) {
                // `entry` (`dominates`) reads a column's FIRST entry in a row.
                if colvals[c].last().is_some_and(|&(rr, _)| rr == r) {
                    continue;
                }
                colvals[c].push((r, a));
                let sg = &mut sig[c];
                if a > 0.0 {
                    sg[0] |= b;
                } else if a < 0.0 {
                    sg[1] |= b;
                }
                if upf && a > Self::EPS {
                    sg[2] |= b;
                }
                if upf && a < -Self::EPS {
                    sg[3] |= b;
                }
                if lof && a > Self::EPS {
                    sg[4] |= b;
                }
                if lof && a < -Self::EPS {
                    sg[5] |= b;
                }
            }
        }
        let m = w.rows.len();
        DomIndex {
            colvals,
            sig,
            scratch: vec![0.0; m],
        }
    }

    /// The coefficient of column `c` in row `r`, its first if there are more.
    fn at(&self, r: usize, c: usize) -> Option<f64> {
        let col = &self.colvals[c];
        let p = col.binary_search_by_key(&r, |&(q, _)| q).ok()?;
        Some(col[p].1)
    }

    /// The signatures of `s x_c`: `(pos, neg, up_pos, up_neg, lo_pos, lo_neg)`.
    fn signed(&self, c: usize, s: f64) -> [u32; 6] {
        let g = self.sig[c];
        if s > 0.0 {
            g
        } else {
            [g[1], g[0], g[3], g[2], g[5], g[4]]
        }
    }

    /// `false` only when `sj x_j` provably does not dominate `sk x_k`. With
    /// `alpha = sj a_jr`, `beta = sk a_kr`, [`Work::dominates`] needs
    /// `alpha <= beta + EPS` on finite-upper rows and `alpha >= beta - EPS` on
    /// finite-lower rows. So a finite-upper row with `alpha > EPS` needs `beta > 0`,
    /// and one with `beta < -EPS` needs `alpha < 0`. A finite-lower row with
    /// `alpha < -EPS` needs `beta < 0`, and one with `beta > EPS` needs `alpha > 0`.
    /// Each is a subset relation between row sets, and hashing rows to bits keeps a
    /// true subset a subset.
    fn may_dominate(&self, j: usize, sj: f64, k: usize, sk: f64) -> bool {
        let gj = self.signed(j, sj);
        let gk = self.signed(k, sk);
        (gj[2] & !gk[0]) == 0
            && (gk[3] & !gj[1]) == 0
            && (gj[5] & !gk[1]) == 0
            && (gk[4] & !gj[0]) == 0
    }
}

/// Row activity sums for the pre-check of the pairwise domination tightening
/// (#2700), [`Work::dom_tighten_possible`].
///
/// The tightening reads `col_range` with the partner column substituted, four times
/// per accepted domination, and each call rescans every row of the column at full
/// length (`residual`). Measured on h50x2450 (rows ~470 long): 3.8M such calls, 3.6e9
/// entries scanned, 12.7 s of a 15 s presolve, for at most 7 kept reductions; with the
/// pass off the instance certifies in 13.6 s instead of 32.7 s, with the same 99 nodes
/// and bound. HiGHS reads the same residual in O(1) from its row activity sums
/// (`HighsLinearSumBounds`, `HPresolve::computeColBounds`). Here the sums only gate:
/// they bound the tightening from above with a rounding-error radius, and the exact
/// `col_range` computation still decides every reduction, so the presolved problem is
/// bit-identical to the one without the pre-check.
struct DomAct {
    /// Finite parts of each row's minimum and maximum activity.
    mn: Vec<f64>,
    mx: Vec<f64>,
    /// Terms with an infinite minimum (maximum) contribution.
    mn_inf: Vec<u32>,
    mx_inf: Vec<u32>,
    /// Sum of `max(|cmin|, |cmax|)` over the finite terms: the error radius's scale.
    abs: Vec<f64>,
    /// The row's largest `|a|`, as `Work::is_noise` reads it.
    amax: Vec<f64>,
    /// The most that fixing one column at a finite bound moves the finite part of an
    /// activity: the largest `cmax - cmin` over the finite terms.
    swing: Vec<f64>,
    /// Sum of `max(|cmin|, |cmax|)` over all terms and the largest of them, infinite with an
    /// infinite term: the magnitudes [`Work::worst_move_safe`] takes its margin from.
    mag: Vec<f64>,
    top: Vec<f64>,
    /// Every term is a whole number and so is every partial sum: what is read off the sums is
    /// then what a scan of the row gives, bit for bit.
    whole: Vec<bool>,
    /// Whether a domination can relax the row ([`DomAct::relaxable`]), once asked for.
    near: Vec<std::cell::Cell<Option<bool>>>,
    /// Row entries counted toward [`DOM_TOSS_UPS`].
    toss_ups: std::cell::Cell<usize>,
    /// A column repeated in the row: the residual's skip-every-entry rule then differs
    /// from one subtraction, so the pre-check declines.
    dup: Vec<bool>,
    /// Row-indexed coefficients of the substituted column (NaN between uses).
    fcoef: Vec<f64>,
    /// Per-row stamp for the duplicate check.
    stamp: Vec<usize>,
}

impl DomAct {
    /// Sums of whole numbers below this are exact, with a factor of four to spare.
    const EXACT: f64 = (1u64 << 51) as f64;

    fn new(w: &Work) -> Self {
        let m = w.rows.len();
        let mut a = DomAct {
            mn: vec![0.0; m],
            mx: vec![0.0; m],
            mn_inf: vec![0; m],
            mx_inf: vec![0; m],
            abs: vec![0.0; m],
            amax: vec![0.0; m],
            swing: vec![0.0; m],
            mag: vec![0.0; m],
            top: vec![0.0; m],
            whole: vec![false; m],
            near: vec![std::cell::Cell::new(None); m],
            toss_ups: std::cell::Cell::new(0),
            dup: vec![false; m],
            fcoef: vec![f64::NAN; m],
            stamp: vec![usize::MAX; w.n],
        };
        for r in 0..m {
            if w.row_alive[r] {
                a.row(w, r);
            }
        }
        a
    }

    /// `(cmin, cmax)` of `a x` over `[l, u]`, as `Work::residual` computes them.
    fn contrib(a: f64, l: f64, u: f64) -> (f64, f64) {
        if a > 0.0 {
            (a * l, a * u)
        } else {
            (a * u, a * l)
        }
    }

    fn row(&mut self, w: &Work, r: usize) {
        let (mut mn, mut mx, mut ab) = (0.0f64, 0.0f64, 0.0f64);
        let (mut mni, mut mxi) = (0u32, 0u32);
        let mut dup = false;
        let mut swing = 0.0f64;
        let (mut mag, mut top, mut whole) = (0.0f64, 0.0f64, true);
        for (&k, &a) in w.rows[r].0.iter().zip(&w.rows[r].1) {
            if self.stamp[k] == r {
                dup = true;
            }
            self.stamp[k] = r;
            let (cmin, cmax) = Self::contrib(a, w.l[k], w.u[k]);
            if cmin.is_finite() {
                mn += cmin;
                ab += cmin.abs();
            } else {
                mni += 1;
            }
            if cmax.is_finite() {
                mx += cmax;
                ab += cmax.abs();
            } else {
                mxi += 1;
            }
            if cmin.is_finite() && cmax.is_finite() {
                swing = swing.max(cmax - cmin);
            }
            let t = cmin.abs().max(cmax.abs());
            mag += t;
            top = top.max(t);
            // The fractional part of an infinite term is NaN.
            whole &= (cmin.fract() == 0.0 || !cmin.is_finite())
                && (cmax.fract() == 0.0 || !cmax.is_finite());
        }
        // `stamp` is keyed by row: clear it so a later rebuild of the same row sees no
        // stale mark.
        for &k in &w.rows[r].0 {
            self.stamp[k] = usize::MAX;
        }
        self.mn[r] = mn;
        self.mx[r] = mx;
        self.mn_inf[r] = mni;
        self.mx_inf[r] = mxi;
        self.abs[r] = ab;
        self.amax[r] = w.rows[r].1.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        self.dup[r] = dup;
        self.swing[r] = swing;
        self.mag[r] = mag;
        self.top[r] = top;
        // Three times the sum bounds every value on the way: a column's term taken out and
        // another's put in at a bound.
        self.whole[r] = whole && ab < Self::EXACT;
    }

    /// Whether a domination could relax row `r`: two of its coefficients, or one and the zero
    /// of a column outside it, differ in size by no more than the tolerance and are not equal
    /// ([`Work::dom_row_ok`]). The pass changes no coefficient, so it is found once.
    fn relaxable(&self, w: &Work, r: usize) -> bool {
        self.near[r].get().unwrap_or_else(|| {
            let vals = &w.rows[r].1;
            let near = if vals.iter().all(|a| a.abs() == vals[0].abs()) {
                vals.first().is_some_and(|a| a.abs() <= DomIndex::EPS)
            } else {
                let mut a: Vec<f64> = vals.iter().map(|a| a.abs()).collect();
                a.sort_unstable_by(f64::total_cmp);
                // Twice the tolerance, for the rounding of the difference.
                a[0] <= DomIndex::EPS
                    || (a.windows(2)).any(|p| p[0] != p[1] && p[1] - p[0] <= 2.0 * DomIndex::EPS)
            };
            self.near[r].set(Some(near));
            near
        })
    }

    /// Rebuild the rows of column `c` after its bounds changed.
    fn refresh_col(&mut self, w: &Work, c: usize) {
        for &r in &w.col_rows[c] {
            if w.row_alive[r] {
                self.row(w, r);
            }
        }
    }
}

/// Which columns a domination can tighten at all, whatever the other column of the pair is
/// ([`Work::dom_movable`]).
///
/// The pass tests every pair of columns in a row. Between like columns each pair is a
/// domination, and each was found to tighten nothing by [`Work::dom_tighten_possible`], about
/// 100 ns a pair: `min sum x` over `sum x >= 3` with 8000 columns in `[0, 1]` took more than
/// 10 s, and 0.3 s without the pass. A pair whose columns both have nothing to gain is left
/// out here before it is looked at, so the reductions stay the same, bit for bit
/// (`the_domination_pre_check_changes_no_reduction`).
struct DomMoves {
    /// Raised with every reduction kept: what was found before holds no longer.
    epoch: u32,
    /// By column, the epoch of `up_down` and whether its lower bound can rise and its upper
    /// one fall.
    of: Vec<(u32, [bool; 2])>,
    /// By row, the epoch of the list and the positions of its columns that can move.
    rows: Vec<(u32, Vec<usize>)>,
}

impl DomMoves {
    fn new(w: &Work) -> Self {
        DomMoves {
            epoch: 1,
            of: vec![(0, [false; 2]); w.n],
            rows: vec![(0, Vec::new()); w.rows.len()],
        }
    }

    /// Whether column `c` can move: its lower bound up, its upper bound down.
    fn of(&mut self, w: &Work, act: &DomAct, idx: &DomIndex, c: usize) -> [bool; 2] {
        if self.of[c].0 != self.epoch {
            self.of[c] = (self.epoch, w.dom_movable(act, idx, c));
        }
        self.of[c].1
    }

    /// The first position of row `r` from `from` on whose column can move, or its length.
    fn next(&mut self, w: &Work, act: &DomAct, idx: &DomIndex, r: usize, from: usize) -> usize {
        if self.rows[r].0 != self.epoch {
            let cols = &w.rows[r].0;
            let mut at = std::mem::take(&mut self.rows[r].1);
            at.clear();
            at.extend((0..cols.len()).filter(|&p| self.of(w, act, idx, cols[p]) != [false; 2]));
            self.rows[r] = (self.epoch, at);
        }
        let at = &self.rows[r].1;
        let k = at.partition_point(|&p| p < from);
        at.get(k).copied().unwrap_or(w.rows[r].0.len())
    }
}

/// A domination's exchange span (see [`Work::dom_row_ok`]), computed at most once per
/// pair and only when needed: on the first near-miss row, or, when every row matched,
/// once at the end for the finite-span requirement. Charged at the larger of the
/// directional exchange span (the sound bound) and the symmetric `dom_range`: only more
/// conservative, and it keeps the scale at which 60dfaccbd accepted pairs. Measured
/// 2026-11-15 on test_1263's portfol_roundlot OA solve: charged at the directional span
/// alone, a near-duplicate pair (columns 9/14 of the n=17 master) was admitted in the
/// opposite direction via a relaxation, and the OA run lost its certificate under 4 of
/// 5 flag configurations (feasible at 60 s). Charged this way, all 5 certify in
/// 10.4-33.8 s, as at 60dfaccbd.
///
/// Deferred because the span reads `col_range`, which sums whole rows: computed on the
/// first row past the signature screen, as it was until 2026-12-03, it was the pass's
/// whole cost. Measured on nsrand-ipx (735 x 6,621) and blp-ic98 (717 x 13,640): 1.03e9
/// and 4.4e8 row entries summed for it, against 1.3e7 and 1.2e7 for the pair tests
/// themselves, and 4.1 s / 2.7 s of presolve. Same verdict and same relaxations as
/// computing it at the first row: a pair whose span is infinite is still refused.
#[derive(Default)]
struct DomSpan {
    val: Option<f64>,
    /// A row past the screen has been accepted without reading the span.
    needed: bool,
}

impl DomSpan {
    /// Computes the span if not yet known; whether it is finite.
    #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN must read as finite; see below
    fn finite(&mut self, w: &Work, (j, sj, k, sk): (usize, f64, usize, f64)) -> bool {
        let v = *self
            .val
            .get_or_insert_with(|| w.dom_exchange_span(j, sj, k, sk).max(w.dom_range(j, k)));
        // Not `v < INF`: a NaN span was never refused here, and must not start to be.
        !(v >= INF)
    }

    /// The pair's final check: false when a matched row needs a span that is infinite.
    fn settle(&mut self, w: &Work, pair: (usize, f64, usize, f64)) -> bool {
        !self.needed || self.finite(w, pair)
    }
}

/// One row's activity aggregates for the aggregator's implied-free test, with the
/// effective bounds that test uses (a column's implied bound unless this row is its
/// source). See [`Work::implied_free_screen`].
#[derive(Clone)]
struct RowAgg {
    epoch: u64,
    /// Largest |coefficient| (`is_noise`).
    maxabs: f64,
    /// Sum of the finite lower / upper contributions, the number of infinite ones, and
    /// the sum of |finite contributions| (for the rounding-error bound).
    smin: f64,
    nmin: usize,
    smax: f64,
    nmax: usize,
    abs: f64,
    /// Column -> position in the row (first occurrence).
    pos: std::collections::HashMap<usize, usize>,
}

struct Work {
    n: usize,
    rows: Vec<(Vec<usize>, Vec<f64>)>,
    lo: Vec<f64>,
    up: Vec<f64>,
    shift: Vec<f64>,
    row_alive: Vec<bool>,
    c: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    is_int: Vec<bool>,
    /// Original-index columns marked integral by `detect_implied_integers`.
    implied_int: Vec<usize>,
    /// Which stat counted each `implied_int` entry, so a marked column a later rule
    /// removes comes off the right count.
    implied_int_src: Vec<ImplIntSrc>,
    /// `implicit_int[j]`: `is_int[j]` came from an implied-integer mark, not from the
    /// model (HiGHS `kImplicitInteger` as against `kInteger`).
    implicit_int: Vec<bool>,
    /// Rules that HiGHS gates on `kInteger` alone also take marked columns
    /// ([`Work::zero_cost_singletons`]). Set with
    /// `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT`, under which marks exist while the passes
    /// still run.
    implicit_int_as_highs: bool,
    col_alive: Vec<bool>,
    /// Implied lower/upper bounds of continuous columns with the row implying them
    /// (HiGHS `implColLower/Upper` + source). Never written into `l/u`: they only feed
    /// the aggregator's implied-free test, whose bound drops make the reduced problem a
    /// relaxation the postsolve check guards.
    impl_l: Vec<(f64, usize)>,
    impl_u: Vec<(f64, usize)>,
    /// How far `dominated_pairs` has relaxed each row's finite sides in total (see
    /// [`Self::dom_row_ok`]); bounded by `DOM_RELAX_BUDGET * (1 + |side|)`.
    row_relax: Vec<f64>,
    /// `col_range(c, None, false)` per column, filled lazily by
    /// [`Self::dom_exchange_span`] during one [`Self::dominated_pairs`] pass and empty
    /// outside it. The pass mutates the problem only after `dominates_indexed` accepts a
    /// pair, and clears this before its next test, so every read equals a fresh scan.
    /// Without it each candidate pair rescanned every row of both columns twice
    /// (`col_range` finds the coefficient and the residual by scanning the row):
    /// measured 2026-12-03 on nsrand-ipx, blp-ic98 and n2seq36q, the pass took the
    /// whole 20 s solve budget and no LP was ever solved.
    dom_range_cache: std::cell::RefCell<Vec<Option<(f64, f64)>>>,
    /// Rows each column appears in, each once: rules sum over a column's rows. May include
    /// dead rows and rows the column has left ([`Self::left`]). Entries are listed by
    /// [`Self::list_entry`], and [`Self::rows_listed_once`] is the check.
    col_rows: Vec<Vec<usize>>,
    /// `(row, column)` of the entries that cancelled out of a row while their column stayed:
    /// the column's list still names the row, so an entry put back there is not listed anew.
    left: HashSet<(usize, usize)>,
    ops: Vec<PostOp>,
    offset: f64,
    infeasible: bool,
    feastol: f64,
    /// The absolute feasibility tolerance of the HiGHS-ported rules (integer rounding,
    /// implied-bound tests, the probing domain); see [`presolve_mip_feastol`]. `feastol`
    /// is the base of the relative reduction tolerance [`Self::tol`].
    mip_feastol: f64,
    stats: PresolveStats,
    /// Bumped by every change the row rules make (and at the start of the row loop,
    /// after the column rules and propagation). The aggregator's implied-free test of a
    /// column reads only the problem's state, never the row being aggregated, so a
    /// rejection recorded at the current epoch still holds.
    epoch: u64,
    /// `(epoch, answer)` of the last [`Work::some_col_crossed`] scan.
    crossed_seen: (u64, bool),
    /// Per column: the epoch at which its implied-free test last failed (`u64::MAX`:
    /// never). Without it a column in hundreds of equality rows was re-tested from each
    /// of them, scanning all its rows every time: 54 of 58 s of presolve on
    /// neos-4971100-bodrog (615k tests on columns of > 50 rows, 6 of them accepted).
    implied_free_rejected: Vec<u64>,
    /// Scratch for `aggregate`, `usize::MAX` between calls: a column's position in the
    /// row being rewritten, so each lookup is O(1) instead of a scan of the row.
    agg_pos: Vec<usize>,
    /// Stop between rows / passes once this passes (`presolve_until`).
    deadline: Option<crate::clock::Instant>,
    /// Answer repeat implied-free tests from `implied_free_rejected` (always, outside
    /// the test that checks the cache against the uncached rule).
    cache_implied_free: bool,
    /// Presolve probing also runs HiGHS 1.16's dual-fix probing
    /// (`DISCOPT_MILP_PRESOLVE_DUAL_FIX_PROBING`).
    probing_dual_fix: bool,
    /// Run [`Work::forcing_cols`] in every pass.
    forcing_cols_on: bool,
    /// Run [`Work::zero_cost_singletons`] in every pass.
    zero_cost_singletons_on: bool,
    /// Run [`Work::strengthen_inequalities`] in every pass.
    strengthen_ineq_on: bool,
    /// Run HiGHS's enumeration before each probing call.
    enumeration_on: bool,
    /// Run [`Work::col_stuffing`] in every pass.
    col_stuffing_on: bool,
    /// Run [`Work::fourier_motzkin`] once, after the first pass.
    fm_on: bool,
    /// Run [`Work::aggregate_var_bounds`] at the end of each probing call.
    var_bound_agg_on: bool,
    /// HiGHS `mip_lifting_for_probing`: -1 off, 0 lifting without fill-in, 1 with.
    lifting_for_probing: i8,
    /// Run [`Work::normalise_clique_rows`] at the first probing call.
    normalise_clique_rows_on: bool,
    parallel_eq_add_on: bool,
    scale_mip_on: bool,
    domcol_fix_on: bool,
    int_rows_on: bool,
    /// Run [`Work::eq_gcd`] ([`presolve_eq_gcd_enabled`]).
    eq_gcd_on: bool,
    /// Per row: [`Work::eq_gcd`] has transformed a column of it (each row once).
    eq_gcd_done: Vec<bool>,
    /// Per column: the composed [`PostOp::Affine`] map `(s, b)`, original `= s x + b`.
    col_aff: Vec<(f64, f64)>,
    /// The clique table of the last probing call, with `stats.dominated_pairs_relaxed`
    /// when it was built: valid while no domination has relaxed a row since.
    probe_cliques: Option<(crate::lp::highs_cutgen::clique::CliqueTable, usize)>,
    /// HiGHS `cliquesExtracted`: a probing call has run.
    probing_called: bool,
    /// HiGHS's `runProbing` state carried between probing calls (contingent, probe
    /// counts, the last call's early abort). Columns keep their original indices.
    probe_carry: crate::lp::highs_cutgen::probing::ProbingCarry,
    /// Run [`Work::dual_implied_equations`] when the fast rules stall, and let
    /// [`Work::dominated_cols`] take dual constraints from implied column bounds.
    dual_implied_eq: bool,
    /// Per column: `(epoch, answer)` of the aggregator's last [`Work::implied_integral`]
    /// call. Valid while `epoch` is unchanged, by the same argument as
    /// `implied_free_rejected`: no row, row side or integrality changes between two
    /// aggregator calls at the same epoch. Measured 2026-11-15 on blp-ic98: the
    /// uncached test was 12.2 s of a 17.8 s presolve (each call rescans every
    /// equality row of the column), inside a 20 s budget.
    implied_integral_seen: Vec<(u64, bool)>,
    /// Per row: aggregates for the implied-free screen ([`Work::implied_free_screen`]),
    /// valid at the epoch they were built (`None` before first use).
    row_agg: Vec<Option<RowAgg>>,
    /// Per row: rewritten past its shift ([`Presolved::row_rewritten`]).
    row_rewritten: Vec<bool>,
    /// Per row: rounding a substitution left in an equation without relaxing it
    /// ([`EQ_ERR_MAX_REACH`]), summed over the substitutions.
    eq_err: Vec<f64>,
    /// Per row: what rounding has left out of `lo`, `up` and `shift` ([`sub_product`]).
    carry: Vec<[(f64, f64); 3]>,
    /// Run the aggregator after the pass's row sweep instead of inside it
    /// ([`doubletons_first_enabled`]).
    doubletons_first: bool,
    /// Whether nobody checks the point that is mapped back ([`presolve_exact`]):
    /// [`Self::propagate`] then records no implied bounds, which can rest on each other,
    /// and [`Self::move_cost`] leaves no cost that is only rounding.
    exact: bool,
    /// Whether the relaxation is proven to have a finite optimum: [`Self::move_cost`] then
    /// leaves no cost that is only rounding where the column has no bound to stop it.
    bounded: bool,
    /// Per column, the most that its cost can be off by rounding.
    cost_err: Vec<f64>,
    /// Per column: held by constraints the rows do not show ([`presolve_locked`]). Such a
    /// column is never eliminated by a substitution, and no rule whose argument moves it
    /// (or lets it re-optimize) uses it; what holds at every feasible point of the rows
    /// (propagation, forcing rows, probing) still applies.
    locked: Vec<bool>,
}

#[cfg(test)]
thread_local! {
    /// Cache hits in [`Work::col_range_cached`], so a test can show its check fired.
    static DOM_CACHE_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Turns [`Work::dom_tighten_possible`] off, so a test can compare the pass with and
    /// without it.
    static DOM_GATE_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Domination tightenings the pre-check skipped, and ones it let through to the
    /// exact computation, so a test can show both arms ran.
    static DOM_GATE_COUNTS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// Pairs left out by [`DomMoves`] one by one, not counting those of a whole row.
    static DOM_MOVE_SKIPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Columns [`Work::within_rows`] settled without scanning their rows.
    static WITHIN_ROWS_BY_SUM: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether a test turned the domination pre-check off.
#[cfg(test)]
fn dom_gate_off() -> bool {
    DOM_GATE_OFF.with(std::cell::Cell::get)
}

#[cfg(not(test))]
fn dom_gate_off() -> bool {
    false
}

impl Work {
    fn new(f: &RowForm, feastol: f64) -> Work {
        let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); f.n];
        let mut rows = f.rows.clone();
        for (r, (ri, rv)) in rows.iter_mut().enumerate() {
            let mut k = 0;
            while k < ri.len() {
                let j = ri[k];
                if col_rows[j].last() == Some(&r) {
                    // A second entry of the column in this row: one entry, the sum.
                    let first = ri.iter().position(|&q| q == j).expect("listed");
                    rv[first] += rv[k];
                    ri.remove(k);
                    rv.remove(k);
                } else {
                    col_rows[j].push(r);
                    k += 1;
                }
            }
        }
        Work {
            n: f.n,
            rows,
            lo: f.lo.clone(),
            up: f.up.clone(),
            shift: vec![0.0; f.rows.len()],
            row_alive: vec![true; f.rows.len()],
            c: f.c.clone(),
            l: f.l.clone(),
            u: f.u.clone(),
            is_int: f.is_int.clone(),
            implied_int: Vec::new(),
            implied_int_src: Vec::new(),
            implicit_int: vec![false; f.n],
            implicit_int_as_highs: false,
            col_alive: vec![true; f.n],
            impl_l: vec![(-INF, usize::MAX); f.n],
            impl_u: vec![(INF, usize::MAX); f.n],
            row_relax: vec![0.0; f.rows.len()],
            dom_range_cache: std::cell::RefCell::new(Vec::new()),
            col_rows,
            left: HashSet::new(),
            ops: Vec::new(),
            offset: 0.0,
            infeasible: false,
            feastol,
            mip_feastol: presolve_mip_feastol(),
            stats: PresolveStats::default(),
            epoch: 0,
            crossed_seen: (u64::MAX, false),
            implied_free_rejected: vec![u64::MAX; f.n],
            agg_pos: vec![usize::MAX; f.n],
            deadline: None,
            cache_implied_free: true,
            probing_dual_fix: false,
            dual_implied_eq: false,
            exact: false,
            bounded: false,
            cost_err: vec![0.0; f.n],
            forcing_cols_on: false,
            zero_cost_singletons_on: false,
            strengthen_ineq_on: false,
            enumeration_on: false,
            col_stuffing_on: false,
            fm_on: false,
            var_bound_agg_on: false,
            lifting_for_probing: -1,
            normalise_clique_rows_on: false,
            parallel_eq_add_on: false,
            scale_mip_on: false,
            domcol_fix_on: false,
            int_rows_on: false,
            eq_gcd_on: false,
            eq_gcd_done: Vec::new(),
            col_aff: vec![(1.0, 0.0); f.n],
            probe_cliques: None,
            probing_called: false,
            probe_carry: crate::lp::highs_cutgen::probing::ProbingCarry::new(f.n),
            implied_integral_seen: vec![(u64::MAX, false); f.n],
            row_agg: vec![None; f.rows.len()],
            row_rewritten: vec![false; f.rows.len()],
            eq_err: vec![0.0; f.rows.len()],
            carry: vec![[(0.0, 0.0); 3]; f.rows.len()],
            doubletons_first: doubletons_first_enabled(),
            locked: vec![false; f.n],
        }
    }

    /// Whether the deadline has passed; records it in the stats when it has.
    fn out_of_time(&mut self) -> bool {
        if self.stats.deadline_stopped {
            return true;
        }
        if crate::clock::over(self.deadline) {
            self.stats.deadline_stopped = true;
        }
        self.stats.deadline_stopped
    }

    /// Row `r`'s activity at its max (`max`) or min end over the column bounds,
    /// summed in compensated arithmetic, for tests that must hold exactly. Callers
    /// check finiteness with [`Self::activity`] first.
    fn exact_end_activity(&self, r: usize, max: bool) -> crate::lp::highs_cutgen::cdouble::CDouble {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        let (ri, rv) = &self.rows[r];
        let mut act = CDouble::new(0.0);
        for (&j, &a) in ri.iter().zip(rv) {
            let at_upper = (a > 0.0) == max;
            act += CDouble::new(a) * if at_upper { self.u[j] } else { self.l[j] };
        }
        act
    }

    fn activity(&self, r: usize) -> (f64, usize, f64, usize) {
        let (ri, rv) = &self.rows[r];
        let (mut mn, mut nmn, mut mx, mut nmx) = (0.0, 0usize, 0.0, 0usize);
        for (&j, &a) in ri.iter().zip(rv) {
            let (lj, uj) = (self.l[j], self.u[j]);
            let (lo_c, hi_c) = if a > 0.0 {
                (a * lj, a * uj)
            } else {
                (a * uj, a * lj)
            };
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
        (mn, nmn, mx, nmx)
    }

    /// Relative tolerance at `v`. An infinite `v` gets the absolute `feastol`: a
    /// tolerance of `inf` turns every comparison against it into `-inf < -inf`, which
    /// once let the aggregator take an unbounded implied range for an implied-free one.
    fn tol(&self, v: f64) -> f64 {
        if v.is_finite() {
            self.feastol * (1.0 + v.abs())
        } else {
            self.feastol
        }
    }

    /// The excess at `v` past which presolve declares the problem infeasible:
    /// [`VERDICT_FEASTOL`], or [`Self::tol`] where that is larger. Reductions keep
    /// [`Self::tol`]; only the verdict is widened (#2225).
    fn verdict_tol(&self, v: f64) -> f64 {
        self.tol(v).max(VERDICT_FEASTOL)
    }

    /// Move the constant `a * v` of row `r` out of its activity: off both finite sides and
    /// onto its shift, without accumulating rounding ([`sub_product`], #2788).
    fn fold_constant(&mut self, r: usize, a: f64, v: f64) {
        let [clo, cup, csh] = &mut self.carry[r];
        if self.lo[r].is_finite() {
            sub_product(&mut self.lo[r], clo, a, v);
        }
        if self.up[r].is_finite() {
            sub_product(&mut self.up[r], cup, a, v);
        }
        sub_product(&mut self.shift[r], csh, -a, v);
    }

    fn fix_col(&mut self, j: usize, v: f64) {
        if !self.col_alive[j] {
            return;
        }
        let v = if self.is_int[j] { v.round() } else { v };
        self.col_alive[j] = false;
        self.ops.push(PostOp::Fix(j, v));
        self.offset += self.c[j] * v;
        for i in 0..self.col_rows[j].len() {
            let r = self.col_rows[j][i];
            if !self.row_alive[r] {
                continue;
            }
            let (ri, rv) = &mut self.rows[r];
            if let Some(p) = ri.iter().position(|&q| q == j) {
                let a = rv[p];
                ri.swap_remove(p);
                rv.swap_remove(p);
                self.fold_constant(r, a, v);
            }
        }
    }

    /// Remove singleton row `r` (`a x_j` within `[lo_r, up_r]`, `|a| > NOISE_REL`),
    /// moving what it says onto `x_j`'s bounds. HiGHS `computeSingletonRowBounds`
    /// (`HPresolveUtils.cpp`, HiGHS 1.16, MIT; see `THIRD_PARTY_NOTICES.md`) first asks
    /// whether the row already holds at both column bounds to within the feasibility
    /// tolerance *in row units* and, if so, only drops it. Without that test a
    /// coefficient left tiny by cancellation turned a row violated by 3.6e-9 at the
    /// optimum into `y <= 0` on a binary and returned a false optimum (#2498: a
    /// probing substitution `eta = c0 + f y` cancelled a GBD master cut to
    /// `3.59e-9 y <= 0`). For an integer column with `|a| < 1`, the rounding
    /// tolerance is that row tolerance in column units, `mip_feastol / |a|`, where
    /// HiGHS uses `mip_feastol`: the bound then cuts off no point the row admits within
    /// tolerance (a departure that only keeps points).
    fn singleton_row(&mut self, r: usize) {
        let (j, a) = (self.rows[r].0[0], self.rows[r].1[0]);
        let ft = self.mip_feastol;
        let (l, u, rlo, rup) = (self.l[j], self.u[j], self.lo[r], self.up[r]);
        let redundant = if a > 0.0 {
            u * a <= rup + ft && l * a >= rlo - ft
        } else {
            l * a <= rup + ft && u * a >= rlo - ft
        };
        if !redundant {
            let (lo, up) = (rlo / a, rup / a);
            let (blo, bup) = if a > 0.0 { (lo, up) } else { (up, lo) };
            let widen = if self.is_int[j] && a.abs() < 1.0 {
                ft / a.abs() - ft
            } else {
                0.0
            };
            self.tighten(j, blo - widen, bup + widen);
        }
        self.row_alive[r] = false;
        self.stats.singleton_rows += 1;
    }

    fn tighten(&mut self, j: usize, lo: f64, up: f64) {
        let ft = self.mip_feastol;
        let (mut lo, mut up) = (lo, up);
        if self.is_int[j] {
            if lo.is_finite() {
                lo = (lo - ft).ceil();
            }
            if up.is_finite() {
                up = (up + ft).floor();
            }
        }
        if lo > self.l[j] {
            self.l[j] = lo;
        }
        if up < self.u[j] {
            self.u[j] = up;
        }
        if self.l[j] > self.u[j] + self.verdict_tol(self.u[j]) {
            self.infeasible = true;
        } else if self.l[j] > self.u[j] {
            // Within tolerance: collapse to one value.
            let v = if self.is_int[j] {
                self.l[j].round()
            } else {
                0.5 * (self.l[j] + self.u[j])
            };
            self.l[j] = v;
            self.u[j] = v;
        }
    }

    /// Whether coefficient `a` of row `r` is noise no rule may divide by, pivot on or
    /// derive a bound through: at most `NOISE_REL` of the row's largest coefficient.
    ///
    /// discopt certifies under tolerance semantics (a point satisfying the rows within
    /// the feasibility tolerance is feasible, as for the oracle solvers), but a rule
    /// dividing by such a coefficient reasons in exact arithmetic: a substitution
    /// `x_s = (rhs - b x_t) / 4.4e-16` or a bound derived through it amplifies the
    /// tolerance (and every rounding in the other terms) by `1 / |a|`, and cut off
    /// tolerance-feasible points. Measured (`presolve_never_divides_by_a_noise_coefficient`):
    /// with one 1e-16-scale entry on an equality row, the reduced optimum came out 0
    /// against a true -1 -- a bound above the optimum -- and feasible problems were
    /// declared infeasible. Cancellation leaves exactly such entries on equality rows,
    /// where `cancel_entry` must keep them (an equality has no slack to relax), so the
    /// rules themselves refuse them. Refusing a reduction is always sound.
    fn is_noise(&self, r: usize, a: f64) -> bool {
        a.abs() <= SMALL_MATRIX_VALUE || a.abs() <= self.noise_floor(r)
    }

    /// The largest coefficient of row `r` that [`Self::is_noise`] takes for noise. It
    /// reads the whole row: a rule that asks for each entry of a row takes it once.
    fn noise_floor(&self, r: usize) -> f64 {
        let mx = self.rows[r].1.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        SMALL_MATRIX_VALUE.max(NOISE_REL * mx)
    }

    /// Entry `pos` of row `q` has just been updated by a substitution and may have
    /// cancelled to round-off. An exact zero is removed. A nonzero `|v| <= 1e-12` on a
    /// bounded column is removed, the row's sides relaxed by the term's reach `|v|
    /// max(|l_k|, |u_k|)` over the column's box (an equality becomes a range that
    /// narrow, and is marked rewritten so the driver's rebuild may take its range as
    /// is); on an unbounded column it is kept. Up to [`SMALL_MATRIX_VALUE`] (HiGHS drops
    /// every entry at most that, unrelaxed) it is removed the same way while the reach
    /// is at most [`CANCEL_MAX_RELAX`]: the presolve rules already refuse such an entry
    /// ([`Work::is_noise`]), but left in the reduced problem it reaches the search's
    /// root FBBT, which divides by it. Measured 2026-12-07 on p0548 (restart model at
    /// nest 3): `1.7e-10 x_24 + s = 304.0000000001871`, `s >= 304.0000000001871`, read
    /// exactly, fixed binary `x_24 = 0`, which the true optimum (8691) has at 1; the
    /// solve certified 8763.
    ///
    /// Keeping it on an equality is not safe downstream: the reduced problem goes to a
    /// search whose propagation divides by it. Measured 2026-12-06
    /// (`eq_gcd_keeps_the_driver_optimum`): a row left as `5.6e-17 x_0 = 0` (an exact 0
    /// coefficient in real arithmetic) fixed `x_0 = 0` in the search, and the driver
    /// certified 4.0 against a true optimum of 3.333.
    ///
    /// Removing it outright is not a relaxation: on the captured portfol_roundlot OA
    /// master (`x_j = n_j / a_j` aggregated, integers `n_j` up to 1e5) the leftovers of
    /// the cancellation in `aggregate` carried 4.6e-8 of activity, the reduced problem
    /// cut off a point verified feasible on the original rows, and the solve certified
    /// a bound 4.6e-8 above it (0.0282902567 vs 0.0282902109).
    fn cancel_entry(&mut self, q: usize, pos: usize) {
        let v = self.rows[q].1[pos];
        if v != 0.0 {
            let k = self.rows[q].0[pos];
            let reach = self.l[k].abs().max(self.u[k].abs());
            if !cancel_removable(v, reach) {
                return;
            }
            let slack = v.abs() * reach * (1.0 + 1e-12) + f64::MIN_POSITIVE;
            if self.lo[q].is_finite() {
                self.lo[q] -= slack;
            }
            if self.up[q].is_finite() {
                self.up[q] += slack;
            }
            self.row_rewritten[q] = true;
        }
        self.left.insert((q, self.rows[q].0[pos]));
        self.rows[q].0.swap_remove(pos);
        self.rows[q].1.swap_remove(pos);
    }

    /// List row `q` for column `j`, whose entry was just put into it. A row the column was in
    /// before is still listed. Listed again, it counted twice in every sum over the column:
    /// after sparsify had cancelled a column out of a row and the aggregator had filled it in
    /// again, its reduced cost got the wrong sign, `dominated_cols` fixed the column at the
    /// wrong bound, and the solver certified 8.398 for an optimum of 7.804
    /// (`an_entry_that_comes_back_counts_once`).
    fn list_entry(&mut self, q: usize, j: usize) {
        if !self.left.remove(&(q, j)) || RELIST_TEST.with(|t| t.get()) {
            self.col_rows[j].push(q);
        }
    }

    /// Whether [`Self::rows_listed_once`] holds `after` a stage. If not, a rule may have
    /// counted a row twice or missed one, and nothing that presolve found can be trusted: the
    /// caller stops and returns the problem as it came. That is a defect of a rule, so a build
    /// with debug assertions panics.
    fn lists_hold(&mut self, after: &str) -> bool {
        if self.rows_listed_once() {
            return true;
        }
        self.stats.lists_broken = true;
        let wanted = RELIST_TEST.with(|t| t.get());
        debug_assert!(wanted, "a row listed twice or not at all after {after}");
        false
    }

    /// Whether every entry of a live row is listed once for its column, and no row twice.
    /// Lists only grow, so a row that is listed twice stays so, also for a column that is gone:
    /// the rule that counted it twice may be the one that removed it. Linear in the entries.
    fn rows_listed_once(&self) -> bool {
        let live = || (0..self.rows.len()).filter(|&q| self.row_alive[q]);
        // The rows of column `j` by the rows' own entries: `at[from[j]..from[j + 1]]`.
        let mut from = vec![0usize; self.n + 1];
        for &j in live().flat_map(|q| &self.rows[q].0) {
            from[j + 1] += 1;
        }
        for j in 0..self.n {
            from[j + 1] += from[j];
        }
        let (mut next, mut at) = (from.clone(), vec![0usize; from[self.n]]);
        for q in live() {
            for &j in &self.rows[q].0 {
                at[next[j]] = q;
                next[j] += 1;
            }
        }
        let mut last = vec![usize::MAX; self.rows.len()];
        (0..self.n).all(|j| {
            let own = &at[from[j]..from[j + 1]];
            let once = |&q: &usize| std::mem::replace(&mut last[q], j) != j;
            self.col_rows[j].iter().all(once)
                && (!self.col_alive[j]
                    || own.iter().all(|&q| last[q] == j) && own.windows(2).all(|w| w[0] != w[1]))
        })
    }

    /// `doubletonEq` on equality row `r` with exactly two entries. Returns whether it
    /// substituted.
    fn doubleton_eq(&mut self, r: usize) -> bool {
        let (ri, rv) = self.rows[r].clone();
        let rhs0 = self.up[r];
        let ((j1, a1), (j2, a2)) = ((ri[0], rv[0]), (ri[1], rv[1]));
        if self.is_noise(r, a1) || self.is_noise(r, a2) {
            return false;
        }
        // Which column to substitute out: continuous first; among two continuous the
        // larger |coefficient| (better conditioned); two integers: the smaller |coef|.
        let (i1, i2) = (self.is_int[j1], self.is_int[j2]);
        let first = match (i1, i2) {
            (false, true) => true,
            (true, false) => false,
            (false, false) => a1.abs() >= a2.abs(),
            (true, true) => a1.abs() <= a2.abs(),
        };
        let (s, a, t, mut b) = if first {
            (j1, a1, j2, a2)
        } else {
            (j2, a2, j1, a1)
        };
        if self.locked[s] {
            return false;
        }
        let mut rhs = rhs0;
        if self.is_int[s] {
            // Both integer: x_s = rhs/a - (b/a) x_t must be integral for integral x_t.
            let q = (b / a).round();
            if (q * a - b).abs() > 1e-12 * b.abs().max(1.0) {
                return false;
            }
            b = q * a;
            let qr = (rhs / a).round();
            if (qr * a - rhs).abs() > self.tol(rhs) {
                self.infeasible = true;
                return false;
            }
            rhs = qr * a;
        }
        // x_s's bounds as implied bounds on x_t: l_s <= (rhs - b x_t)/a <= u_s.
        let (ls, us) = (self.l[s], self.u[s]);
        let at_l = if ls.is_finite() {
            (rhs - a * ls) / b
        } else if (a / b) > 0.0 {
            INF
        } else {
            -INF
        };
        let at_u = if us.is_finite() {
            (rhs - a * us) / b
        } else if (a / b) > 0.0 {
            -INF
        } else {
            INF
        };
        let (tlo, tup) = if at_l <= at_u {
            (at_l, at_u)
        } else {
            (at_u, at_l)
        };
        self.tighten(t, tlo, tup);
        if self.infeasible {
            return false;
        }
        if self.subst_cancels_unboundedly(r, s, a, t, b) {
            return false;
        }
        self.ops.push(PostOp::Subst { s, t, a, b, rhs });
        self.row_alive[r] = false;
        // x_s = rhs/a + f x_t, f = -b/a.
        // x_s = rhs/a + f x_t, f = -b/a, both rounded: their exact errors (one fma
        // residual each) go to `substitute_col`, which relaxes the rows it rewrites by
        // what the rounding can move them (#2756).
        let (c0, f) = (rhs / a, -b / a);
        let ec0 = (c0.mul_add(a, -rhs) / a).abs();
        let ef = (f.mul_add(a, b) / a).abs();
        self.substitute_col_err(s, t, c0, f, ec0, ef);
        self.stats.doubleton_eqs += 1;
        true
    }

    /// Whether substituting `x_s = (rhs - b x_t) / a` (row `r`) would leave some row with a
    /// coefficient on an *unbounded* `x_t` that is mostly rounding ([`cancels_badly`]). On
    /// a bounded `x_t` [`Self::substitute_col_err`] relaxes the row by that rounding's
    /// reach; here no finite relaxation covers it.
    fn subst_cancels_unboundedly(&self, r: usize, s: usize, a: f64, t: usize, b: f64) -> bool {
        if self.l[t].is_finite() && self.u[t].is_finite() {
            return false;
        }
        self.col_rows[s].iter().any(|&q| {
            if q == r || !self.row_alive[q] {
                return false;
            }
            let (ri, rv) = &self.rows[q];
            let at = |k: usize| ri.iter().position(|&i| i == k).map(|p| rv[p]);
            matches!((at(s), at(t)), (Some(cs), Some(ct)) if cancels_badly(ct, a, cs, b, INF))
        })
    }

    /// The same test for [`Self::aggregate`], which substitutes `x_s` out of row `r`
    /// (pivot `a`) into every other row of `x_s` and relaxes none of them for rounding:
    /// any column of `r`, bounded or not. `agg_pos` is all `usize::MAX` on entry and exit.
    fn aggregation_cancels_badly(&mut self, r: usize, s: usize, a: f64) -> bool {
        for (p, &k) in self.rows[r].0.iter().enumerate() {
            self.agg_pos[k] = p;
        }
        let mut bad = false;
        'rows: for &q in &self.col_rows[s] {
            if q == r || !self.row_alive[q] {
                continue;
            }
            let (ri, rv) = &self.rows[q];
            let Some(cs) = ri.iter().position(|&k| k == s).map(|p| rv[p]) else {
                continue;
            };
            for (&k, &ck) in ri.iter().zip(rv) {
                let p = self.agg_pos[k];
                if k == s || p == usize::MAX {
                    continue;
                }
                let reach = self.l[k].abs().max(self.u[k].abs());
                if cancels_badly(ck, a, cs, self.rows[r].1[p], reach) {
                    bad = true;
                    break 'rows;
                }
            }
        }
        for &k in &self.rows[r].0 {
            self.agg_pos[k] = usize::MAX;
        }
        bad
    }

    /// Add `by`, which is `share` times the cost of the substituted column `s`, to the
    /// cost of `x_k`. Costs that cancel leave a rest of about `1e-16`, and one on a column
    /// without a bound makes the reduced problem unbounded, or endless where the column was
    /// found to be integral: `min -0.2 a + b - 6 d`, `0.1 a + 3 d + e = 10.05` was split at
    /// `a = 0, -1, -2, ...`, each better than the last by `1e-15`. Such a cost cannot be told
    /// from a true one that is as small, which makes the problem unbounded. So it is dropped
    /// only where the caller has proven that it is not ([`Self::bounded`]), and else counted
    /// for a caller that can. For one of [`presolve_exact`] every such cost is zero.
    fn move_cost(&mut self, s: usize, k: usize, by: f64, share: f64) {
        let old = self.c[k];
        self.c[k] += by;
        self.cost_err[k] += 4.0 * f64::EPSILON * (old.abs() + by.abs());
        self.cost_err[k] += self.cost_err[s] * share.abs();
        if self.c[k] == 0.0 || self.c[k].abs() > self.cost_err[k] {
            return;
        }
        let open = match self.c[k] < 0.0 {
            true => self.u[k] == INF,
            false => self.l[k] == -INF,
        };
        self.stats.noise_costs += usize::from(open);
        if self.exact || (self.bounded && open) {
            self.c[k] = 0.0;
        }
    }

    /// Replace column `s` by `c0 + f x_t` in every alive row and the objective, and
    /// mark `s` removed. The caller records the postsolve step and has made `x_t`'s
    /// bounds imply `x_s`'s.
    fn substitute_col(&mut self, s: usize, t: usize, c0: f64, f: f64) {
        self.substitute_col_err(s, t, c0, f, 0.0, 0.0);
    }

    /// [`Self::substitute_col`] with `c0` and `f` known only to within `ec0` and `ef`
    /// (absolute). Every rewritten row is relaxed by the most the rounding of the
    /// substitution can move its activity over `x_t`'s box: the errors of `c0` and `f`
    /// and the exact rounding errors (fma / two-sum) of the products and sums written.
    /// An exact substitution relaxes nothing. Without it, `583000 * (9/11)` rounded one
    /// ulp above 477000 left `(e + 2^-34) t + z <= e` (`e = 2^-16`), which cuts the
    /// optimum `t = 1` once propagation or probing rounds `t <= 0.99999619` (#2756).
    /// With `x_t` unbounded only the side's rounding is relaxed for; see
    /// [`Self::subst_cancels_unboundedly`] for the coefficient's. An equation is relaxed, to a range, only once its rounding matters
    /// ([`EQ_ERR_MAX_REACH`]; see the comment at the relaxation).
    fn substitute_col_err(&mut self, s: usize, t: usize, c0: f64, f: f64, ec0: f64, ef: f64) {
        let tmax = self.l[t].abs().max(self.u[t].abs());
        self.col_alive[s] = false;
        self.offset += self.c[s] * c0;
        self.move_cost(s, t, self.c[s] * f, f);
        let srows = self.col_rows[s].clone();
        for q in srows {
            if !self.row_alive[q] {
                continue;
            }
            let Some(p) = self.rows[q].0.iter().position(|&k| k == s) else {
                continue;
            };
            let coef = self.rows[q].1[p];
            self.rows[q].0.swap_remove(p);
            self.rows[q].1.swap_remove(p);
            let sh = coef * c0;
            // Error of the side shift: `c0`'s own, the product's, each side's sum.
            let mut side_err = coef.abs() * ec0 + coef.mul_add(c0, -sh).abs();
            let (mut e_lo, mut e_up) = (0.0f64, 0.0f64);
            if self.lo[q].is_finite() {
                let v = self.lo[q] - sh;
                e_lo = two_sum_err(self.lo[q], -sh, v);
                self.lo[q] = v;
            }
            if self.up[q].is_finite() {
                let v = self.up[q] - sh;
                e_up = two_sum_err(self.up[q], -sh, v);
                self.up[q] = v;
            }
            side_err += e_lo.max(e_up);
            self.shift[q] += sh;
            let add = coef * f;
            // Error of the coefficient written on x_t: `f`'s own, the product's, the sum.
            let mut coef_err = coef.abs() * ef + coef.mul_add(f, -add).abs();
            if let Some(pt) = self.rows[q].0.iter().position(|&k| k == t) {
                let old = self.rows[q].1[pt];
                let v = old + add;
                coef_err += two_sum_err(old, add, v);
                self.rows[q].1[pt] = v;
                self.cancel_entry(q, pt);
            } else if add != 0.0 {
                self.rows[q].0.push(t);
                self.rows[q].1.push(add);
                self.list_entry(q, t);
            }
            // With `x_t` unbounded a coefficient error has no finite reach to relax by.
            // `doubleton_eq` refuses the substitution when that error is not negligible
            // next to the coefficient (`subst_cancels_unboundedly`).
            let slack = if coef_err == 0.0 {
                side_err
            } else if tmax.is_finite() {
                side_err + coef_err * tmax
            } else {
                side_err
            };
            // An equation is left as HiGHS leaves it while its rounding is negligible: a
            // range of width 1e-15 would cost every equation-only rule downstream
            // (doubleton substitution, equation probing) on any substitution with a
            // non-dyadic ratio. It is not negligible when the substitution cancelled a
            // coefficient: `(e + 2^-34) t + z = e` (`e = 2^-16`) for `e t + z = e` bounds
            // `t <= 0.9999962` and cuts the optimum `t = 1` (#2756).
            let mut slack = slack;
            if slack > 0.0 && slack.is_finite() && self.lo[q] == self.up[q] {
                slack += self.eq_err[q];
                let amin = self.rows[q]
                    .1
                    .iter()
                    .map(|a| a.abs())
                    .filter(|&a| a > SMALL_MATRIX_VALUE)
                    .fold(f64::INFINITY, f64::min);
                if slack <= EQ_ERR_MAX_REACH * amin {
                    self.eq_err[q] = slack;
                    continue;
                }
                self.eq_err[q] = 0.0;
            }
            if slack > 0.0 && slack.is_finite() {
                // Outward, with a few ulps of margin for the relaxation's own rounding.
                let slack = slack * (1.0 + 8.0 * f64::EPSILON);
                if self.lo[q].is_finite() {
                    self.lo[q] -= slack + f64::EPSILON * self.lo[q].abs();
                }
                if self.up[q].is_finite() {
                    self.up[q] += slack + f64::EPSILON * self.up[q].abs();
                }
                self.row_rewritten[q] = true;
            }
        }
    }

    /// Alive entries of column `k`: `(row, coefficient)`, each row once.
    fn col_entries_alive(&self, k: usize) -> Vec<(usize, f64)> {
        let mut e: Vec<(usize, f64)> = Vec::new();
        for &q in &self.col_rows[k] {
            if !self.row_alive[q] || e.iter().any(|&(r, _)| r == q) {
                continue;
            }
            if let Some(p) = self.rows[q].0.iter().position(|&t| t == k) {
                e.push((q, self.rows[q].1[p]));
            }
        }
        e
    }

    /// HiGHS 1.16 `transformColumn`: replace column `j` by `x_j = s x' + b` (`s != 0`)
    /// in every alive row (coefficients times `s`, sides less `a b`, carried in the
    /// row's shift, so the row stays the original row minus its shift), the objective
    /// (cost times `s`, `c b` to the offset) and its bounds; records [`PostOp::Affine`].
    /// The feasible set is unchanged up to the map, so other columns' implied bounds stay
    /// valid; the column's own are dropped.
    fn transform_col(&mut self, j: usize, s: f64, b: f64) {
        self.ops.push(PostOp::Affine { j, s, b });
        let (s0, b0) = self.col_aff[j];
        self.col_aff[j] = (s0 * s, s0 * b + b0);
        self.offset += self.c[j] * b;
        self.c[j] *= s;
        self.cost_err[j] *= s.abs();
        for i in 0..self.col_rows[j].len() {
            let q = self.col_rows[j][i];
            if !self.row_alive[q] {
                continue;
            }
            let Some(p) = self.rows[q].0.iter().position(|&k| k == j) else {
                continue;
            };
            let a = self.rows[q].1[p];
            if b != 0.0 {
                self.fold_constant(q, a, b);
            }
            self.rows[q].1[p] = a * s;
        }
        let (l, u) = ((self.l[j] - b) / s, (self.u[j] - b) / s);
        (self.l[j], self.u[j]) = if s > 0.0 { (l, u) } else { (u, l) };
        self.impl_l[j] = (-INF, usize::MAX);
        self.impl_u[j] = (INF, usize::MAX);
        self.probe_cliques = None;
        self.epoch += 1;
    }

    /// HiGHS 1.16 `rowPresolve`'s column transforms on an equation whose columns are
    /// all integer but at most one (`HPresolve.cpp`, the `rowsizeInteger +
    /// rowsizeImplInt >= rowsize - 1` block):
    ///
    /// * one continuous column `x_c`: when the integer coefficients and the right-hand
    ///   side have an integral scale `t <= 1e3` (`integralScale`, tolerance `1e-9`),
    ///   `t a_c x_c` is an integer at every feasible point, so `x_c = z / |t a_c|` with
    ///   `z` integral; the column is transformed and marked implied integer (when the
    ///   scale is not 1, as HiGHS does);
    /// * all integer: with integral scale `t <= 1e3` (a fractional `t rhs` proves the
    ///   row infeasible), if exactly one column `x_1` makes the running gcd of the scaled
    ///   coefficients 1, the others' gcd `d` divides `t a_1 x_1 - t rhs`, so
    ///   `x_1 = d z + b` with `z` integral and `b = (t a_1)^-1 t rhs mod d` (0 when `d`
    ///   divides `t rhs`). When the rounded bounds of `z` coincide `x_1` is fixed instead.
    ///
    /// Departures, recorded: HiGHS then scales the stored row by `t / d` (an exact
    /// multiple of the row; numerics only) and is not done here; HiGHS re-presolves a
    /// changed row, here each row is transformed at most once; the fixing check also
    /// runs when `b = 0` (HiGHS transforms, after which the integer bounds round to the
    /// same point).
    fn eq_gcd(&mut self) -> bool {
        use crate::lp::highs_cutgen::integers::{gcd, integral_scale};
        const SMALL: f64 = 1e-9;
        const EPS: f64 = 1e-9; // HiGHS `mipdata_->epsilon`
        let ft = self.mip_feastol;
        let fmod = |x: f64, m: f64| x - m * (x / m).floor();
        let mut changed = false;
        let nrows = self.rows.len();
        if self.eq_gcd_done.len() < nrows {
            self.eq_gcd_done.resize(nrows, false);
        }
        for r in 0..nrows {
            if r % 256 == 0 && self.out_of_time() {
                break;
            }
            if self.infeasible {
                return false;
            }
            if !self.row_alive[r] || self.eq_gcd_done[r] {
                continue;
            }
            let (lo, up) = (self.lo[r], self.up[r]);
            if lo != up || !up.is_finite() {
                continue;
            }
            let (ri, rv) = (self.rows[r].0.clone(), self.rows[r].1.clone());
            if ri.len() < 2 {
                continue;
            }
            let conts: Vec<usize> = (0..ri.len()).filter(|&p| !self.is_int[ri[p]]).collect();
            if conts.len() > 1 {
                continue;
            }
            if let [pc] = conts[..] {
                let (jc, cc) = (ri[pc], rv[pc]);
                let mut vals: Vec<f64> =
                    (0..ri.len()).filter(|&p| p != pc).map(|p| rv[p]).collect();
                vals.push(up);
                let t = integral_scale(&vals, SMALL, SMALL);
                if t == 0.0 || !t.is_finite() || t > 1e3 {
                    continue;
                }
                let scale = 1.0 / (cc * t).abs();
                if scale == 1.0 || !scale.is_finite() {
                    continue;
                }
                self.transform_col(jc, scale, 0.0);
                // HiGHS `convertImpliedInteger`: integral bounds.
                let (l, u) = ((self.l[jc] - ft).ceil(), (self.u[jc] + ft).floor());
                if l > u {
                    self.infeasible = true;
                    return false;
                }
                (self.l[jc], self.u[jc]) = (l, u);
                self.is_int[jc] = true;
                self.implied_int.push(jc);
                self.implied_int_src.push(ImplIntSrc::EqGcd);
                self.implicit_int[jc] = true;
                self.stats.eq_implied_int += 1;
                self.eq_gcd_done[r] = true;
                changed = true;
                continue;
            }
            let t = integral_scale(&rv, SMALL, SMALL);
            if t == 0.0 || !t.is_finite() || t > 1e3 {
                continue;
            }
            let rhs = up * t;
            if (rhs - rhs.round()).abs() > ft {
                self.infeasible = true;
                return false;
            }
            let rhs = rhs.round();
            let ic: Vec<f64> = rv.iter().map(|&a| (t * a).round()).collect();
            if ic.iter().any(|&c| c.abs() > 1e15) || rhs.abs() > 1e15 {
                continue;
            }
            let (mut cand, mut d) = (None, 0i64);
            for (p, &c) in ic.iter().enumerate() {
                let c = c.abs() as i64;
                let g = if d == 0 { c } else { gcd(c, d) };
                if g == 1 {
                    if cand.is_some() {
                        cand = None;
                        break;
                    }
                    cand = Some(p);
                } else {
                    d = g;
                }
            }
            let Some(p1) = cand else {
                continue;
            };
            if d < 2 {
                continue;
            }
            let (x1, df) = (ri[p1], d as f64);
            let r2 = rhs / df;
            let b = if (r2 - r2.round()).abs() <= EPS {
                0.0
            } else {
                // b = a1^-1 rhs (mod d), a1^-1 by the extended Euclidean algorithm.
                let a1 = (ic[p1] as i64).rem_euclid(d);
                let (mut r0, mut r1, mut s0, mut s1) = (d, a1, 0i64, 1i64);
                while r1 != 0 {
                    let q = r0 / r1;
                    (r0, r1) = (r1, r0 - q * r1);
                    (s0, s1) = (s1, s0 - q * s1);
                }
                if r0 != 1 {
                    continue;
                }
                let inv = s0.rem_euclid(d);
                debug_assert_eq!((inv as i128 * a1 as i128).rem_euclid(d as i128), 1);
                fmod(fmod(rhs, df) * inv as f64, df)
            };
            let zl = ((self.l[x1] - b) / df - ft).ceil();
            let zu = ((self.u[x1] - b) / df + ft).floor();
            if zl > zu {
                self.infeasible = true;
                return false;
            }
            if zl == zu {
                self.fix_col(x1, zl * df + b);
                self.stats.eq_gcd_fixed += 1;
            } else {
                self.transform_col(x1, df, b);
                (self.l[x1], self.u[x1]) = (zl, zu);
                self.stats.eq_gcd_cols += 1;
            }
            self.eq_gcd_done[r] = true;
            changed = true;
        }
        changed
    }

    /// Append row `lo <= terms <= up` (a new row, no shift) and return its index.
    fn push_row(&mut self, ri: Vec<usize>, rv: Vec<f64>, lo: f64, up: f64) -> usize {
        let r = self.rows.len();
        for &j in &ri {
            self.col_rows[j].push(r);
        }
        self.rows.push((ri, rv));
        self.lo.push(lo);
        self.up.push(up);
        self.shift.push(0.0);
        self.row_alive.push(true);
        self.row_relax.push(0.0);
        self.row_agg.push(None);
        self.row_rewritten.push(false);
        self.eq_err.push(0.0);
        self.carry.push([(0.0, 0.0); 3]);
        r
    }

    /// HiGHS 1.16 `fourierMotzkin` (`HPresolveFourierMotzkin.cpp`), with its default
    /// `presolve_fm_obj_reformulation = false`: eliminate continuous zero-cost columns
    /// that appear in no equation and only with coefficients in `[1e-3, 1e3]` by
    /// combining each row bounding them from above (`I+`, finite upper bound counted as a
    /// singleton row) with each row bounding them from below (`I-`), as long as the
    /// elimination does not add nonzeros (`neRed > 0`, or `= 0` with fewer rows). The
    /// candidates are scored and taken from HiGHS's indexed max-heap; new rows are scaled
    /// as HiGHS does (`s = |a+||a-| / (|a+| + |a-|)`), summed in `CDouble`, cleared of
    /// entries `<= 1e-9`, dropped when redundant on the column bounds and dropped by
    /// Cernikov's rule (a row combining more than `k + 2` original rows after `k`
    /// eliminations is implied by the others). The projection keeps the feasible set of
    /// the other columns, and the column has no cost, so the optimum is unchanged;
    /// postsolve picks the column in the interval its stored rows leave it.
    ///
    /// Departures: HiGHS sorts the candidates with `pdqsort` by column size (unstable);
    /// here ties keep column order. Implied bounds sourced by a removed row are forgotten
    /// (conservative; the implied-free test then loses them).
    fn fourier_motzkin(&mut self) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        use std::collections::{BTreeSet, HashMap};
        const MAX_COEF: f64 = 1e3;
        const MAX_NUM_FAILS: usize = 100;
        const MAX_HEAP_SIZE: usize = 10000;
        const SMALL: f64 = 1e-9;
        // Sentinels for the bound rows.
        const UB_ROW: usize = usize::MAX - 1;
        const LB_ROW: usize = usize::MAX - 2;
        let feastol = self.mip_feastol;
        let accept = |v: f64| v == 0.0 || (v.abs() >= 1.0 / MAX_COEF && v.abs() <= MAX_COEF);
        let is_candidate = |w: &Work, col: usize| -> bool {
            if !w.col_alive[col] || w.is_int[col] || w.c[col] != 0.0 || w.locked[col] {
                return false;
            }
            // The first entry of `col` in each of its live rows (`col_entries_alive`),
            // stopping at the first that rules it out.
            let mut any = false;
            for &q in &w.col_rows[col] {
                if !w.row_alive[q] {
                    continue;
                }
                if let Some(p) = w.rows[q].0.iter().position(|&t| t == col) {
                    if w.lo[q] == w.up[q] || !accept(w.rows[q].1[p]) {
                        return false;
                    }
                    any = true;
                }
            }
            any
        };
        // HiGHS `checkRows` + `checkNonZeros`: (I+, I-, neRed, mrRed), or None.
        let check = |w: &Work,
                     col: usize,
                     pp: &mut Vec<i64>,
                     pm: &mut Vec<i64>|
         -> Option<(Vec<usize>, Vec<usize>, i64, i64)> {
            let (mut ip, mut im) = (Vec::new(), Vec::new());
            let (mut ne_p, mut ne_m) = (0i64, 0i64);
            for (q, a) in w.col_entries_alive(col) {
                let sz = w.rows[q].0.len() as i64;
                if w.lo[q] != -INF && w.up[q] != INF {
                    ip.push(q);
                    ne_p += sz;
                    im.push(q);
                    ne_m += sz;
                } else {
                    let dir = if w.up[q] != INF { 1.0 } else { -1.0 };
                    if dir * a > 0.0 {
                        ip.push(q);
                        ne_p += sz;
                    } else {
                        im.push(q);
                        ne_m += sz;
                    }
                }
            }
            if w.u[col] != INF {
                ip.push(UB_ROW);
                ne_p += 1;
            }
            if w.l[col] != -INF {
                im.push(LB_ROW);
                ne_m += 1;
            }
            if ip.is_empty() || im.is_empty() {
                return None;
            }
            // HiGHS `collectAffectedCols`, on I+ then I-.
            let mut affected = Vec::new();
            for (set, plus) in [(&ip, true), (&im, false)] {
                for &q in set {
                    if q >= w.rows.len() {
                        continue;
                    }
                    for &k in &w.rows[q].0 {
                        if k == col {
                            continue;
                        }
                        let (mk, ok) = if plus { (pp[k], pm[k]) } else { (pm[k], pp[k]) };
                        if mk == 0 && ok == 0 {
                            affected.push(k);
                        }
                        if plus {
                            pp[k] += 1;
                        } else {
                            pm[k] += 1;
                        }
                    }
                }
            }
            let mut correction = 0i64;
            for &k in &affected {
                correction += pp[k] * pm[k];
                pp[k] = 0;
                pm[k] = 0;
            }
            let (mp, mm) = (ip.len() as i64, im.len() as i64);
            let ne_old = ne_p + ne_m;
            let ne_new = mp * (ne_m - mm) + mm * (ne_p - mp) - correction;
            Some((ip, im, ne_old - ne_new, mp + mm - mp * mm))
        };
        let is_reduction = |ne: i64, mr: i64| ne > 0 || (ne == 0 && mr > 0);
        let n = self.n;
        let mut pp = vec![0i64; n];
        let mut pm = vec![0i64; n];
        // Candidates, by column size.
        let mut cands: Vec<usize> = (0..n).filter(|&c| is_candidate(self, c)).collect();
        if cands.is_empty() {
            return false;
        }
        cands.sort_by_key(|&c| self.col_entries_alive(c).len());
        let mut heap = FmHeap::new(n);
        let mut fails = 0usize;
        for &col in &cands {
            match check(self, col, &mut pp, &mut pm) {
                Some((_, _, ne, mr)) if is_reduction(ne, mr) => {
                    fails = 0;
                    heap.push(col, ne, mr);
                    if heap.len() >= MAX_HEAP_SIZE {
                        break;
                    }
                }
                _ => {
                    fails += 1;
                    if fails > MAX_NUM_FAILS {
                        break;
                    }
                }
            }
        }
        if heap.is_empty() {
            return false;
        }
        heap.heapify();
        // Cernikov: distinct original rows behind each derived row. Bound rows of
        // column `c` are `-(2c+1)` (upper) and `-(2c+2)` (lower).
        let mut originals: HashMap<usize, BTreeSet<i64>> = HashMap::new();
        let insert_orig =
            |set: &mut BTreeSet<i64>, o: &HashMap<usize, BTreeSet<i64>>, row: usize, col: usize| {
                if row == UB_ROW {
                    set.insert(-(2 * col as i64 + 1));
                } else if row == LB_ROW {
                    set.insert(-(2 * col as i64 + 2));
                } else if let Some(s) = o.get(&row) {
                    set.extend(s.iter().copied());
                } else {
                    set.insert(row as i64);
                }
            };
        let mut num_elim = 0usize;
        let mut changed = false;
        while let Some(col) = heap.pop() {
            if self.out_of_time() {
                break;
            }
            let Some((ip, im, _, _)) = check(self, col, &mut pp, &mut pm) else {
                continue;
            };
            // HiGHS `getRowData`: (|a|, direction, bound) of `direction * row <= bound`.
            let row_data = |w: &Work, row: usize, mult: f64| -> (f64, f64, f64) {
                if row >= w.rows.len() {
                    (1.0, 1.0, if mult > 0.0 { w.u[col] } else { -w.l[col] })
                } else {
                    let p = w.rows[row].0.iter().position(|&t| t == col).unwrap();
                    let a = w.rows[row].1[p];
                    let dir = if mult * a > 0.0 { 1.0 } else { -1.0 };
                    (a.abs(), dir, if dir > 0.0 { w.up[row] } else { -w.lo[row] })
                }
            };
            #[allow(clippy::type_complexity)]
            let mut new_rows: Vec<(Vec<(usize, CDouble)>, f64, usize, usize)> = Vec::new();
            let mut mark = vec![usize::MAX; n];
            for &pr in &ip {
                let (pa, pd, pb) = row_data(self, pr, 1.0);
                for &mr in &im {
                    let (ma, md, mb) = row_data(self, mr, -1.0);
                    // A side at infinity bounds nothing, so neither does the pair. Both
                    // sides of a row can be infinite (`zero_cost_singletons` absorbs a
                    // free column into the sides), and `CDouble` turns the infinite sum
                    // into NaN, which `upper.max(lower)` below read as `lower`: the row
                    // then held its columns at its least activity.
                    if pb == INF || mb == INF {
                        continue;
                    }
                    let sc = (pa * ma) / (pa + ma);
                    let (ps, ms) = (sc / pa, sc / ma);
                    let mut ent: Vec<(usize, CDouble)> = Vec::new();
                    for (row, scale) in [(pr, pd * ps), (mr, md * ms)] {
                        if row >= self.rows.len() {
                            continue;
                        }
                        let (ri, rv) = &self.rows[row];
                        for (&k, &a) in ri.iter().zip(rv) {
                            if k == col {
                                continue;
                            }
                            let v = scale * a;
                            if mark[k] == usize::MAX {
                                mark[k] = ent.len();
                                ent.push((k, CDouble::from(v)));
                            } else {
                                ent[mark[k]].1 += v;
                            }
                        }
                    }
                    for &(k, _) in &ent {
                        mark[k] = usize::MAX;
                    }
                    ent.retain(|(_, v)| v.abs() > SMALL);
                    let upper = (CDouble::from(ps) * pb + CDouble::from(ms) * mb).to_f64();
                    new_rows.push((ent, upper, pr, mr));
                }
            }
            // Filter, then add.
            #[allow(clippy::type_complexity)]
            let mut kept: Vec<(Vec<usize>, Vec<f64>, f64, BTreeSet<i64>)> = Vec::new();
            for (ent, mut upper, pr, mr) in new_rows {
                // HiGHS `checkNewRow`.
                let (mut ilo, mut iup) = (CDouble::from(0.0), CDouble::from(0.0));
                let (mut lof, mut upf) = (true, true);
                for &(k, v) in &ent {
                    let (lb, ub) = (self.l[k], self.u[k]);
                    if v > 0.0 {
                        lof = lof && lb != -INF;
                        if lof {
                            ilo += v * lb;
                        }
                        upf = upf && ub != INF;
                        if upf {
                            iup += v * ub;
                        }
                    } else {
                        lof = lof && ub != INF;
                        if lof {
                            ilo += v * ub;
                        }
                        upf = upf && lb != -INF;
                        if upf {
                            iup += v * lb;
                        }
                    }
                    if !lof && !upf {
                        break;
                    }
                }
                if lof || upf {
                    let lower = if lof { ilo.to_f64() } else { -INF };
                    let up_act = if upf { iup.to_f64() } else { INF };
                    if lower > upper + feastol.max(VERDICT_FEASTOL) {
                        self.infeasible = true;
                        return true;
                    }
                    // Inside the verdict tolerance the derived row is met at its least
                    // activity; it is implied, so relaxing it to that is valid (#2225).
                    upper = upper.max(lower);
                    if up_act <= upper + feastol {
                        continue;
                    }
                }
                let mut merged = BTreeSet::new();
                insert_orig(&mut merged, &originals, pr, col);
                insert_orig(&mut merged, &originals, mr, col);
                if merged.len() > num_elim + 2 {
                    continue;
                }
                let (ri, rv): (Vec<usize>, Vec<f64>) =
                    ent.into_iter().map(|(k, v)| (k, v.to_f64())).unzip();
                kept.push((ri, rv, upper, merged));
            }
            // Postsolve data: the rows of `col` as they are now.
            let mut stored = Vec::new();
            for &q in ip.iter().chain(&im) {
                if q >= self.rows.len() || stored.iter().any(|&(r, _, _, _)| r == q) {
                    continue;
                }
                let (ri, rv) = &self.rows[q];
                let terms: Vec<(usize, f64)> = ri.iter().copied().zip(rv.iter().copied()).collect();
                stored.push((q, terms, self.lo[q], self.up[q]));
            }
            self.ops.push(PostOp::Fm {
                j: col,
                l: self.l[col],
                u: self.u[col],
                rows: stored
                    .into_iter()
                    .map(|(_, t, lo, up)| (t, lo, up))
                    .collect(),
            });
            for (ri, rv, upper, merged) in kept {
                let r = self.push_row(ri, rv, -INF, upper);
                originals.insert(r, merged);
                self.stats.fm_rows_added += 1;
            }
            self.col_alive[col] = false;
            num_elim += 1;
            self.stats.fm_cols += 1;
            changed = true;
            let mut affected: Vec<usize> = Vec::new();
            // `mark` is all `usize::MAX` again here; it now flags the listed columns.
            for &q in ip.iter().chain(&im) {
                if q >= self.rows.len() || !self.row_alive[q] {
                    continue;
                }
                originals.remove(&q);
                self.row_alive[q] = false;
                for &k in &self.rows[q].0 {
                    if k != col && mark[k] == usize::MAX {
                        mark[k] = 0;
                        affected.push(k);
                    }
                }
            }
            // HiGHS: re-score the affected candidates.
            for k in affected {
                let cand = is_candidate(self, k);
                if !heap.contains(k) && !cand {
                    continue;
                }
                let score = if cand {
                    check(self, k, &mut pp, &mut pm)
                } else {
                    None
                };
                match score {
                    Some((_, _, ne, mr)) if is_reduction(ne, mr) => {
                        if heap.contains(k) {
                            heap.update(k, ne, mr);
                        } else {
                            heap.insert(k, ne, mr);
                        }
                    }
                    _ => heap.remove(k),
                }
            }
        }
        if changed {
            for k in 0..self.n {
                if self.impl_l[k].1 != usize::MAX && !self.row_alive[self.impl_l[k].1] {
                    self.impl_l[k] = (-INF, usize::MAX);
                }
                if self.impl_u[k].1 != usize::MAX && !self.row_alive[self.impl_u[k].1] {
                    self.impl_u[k] = (INF, usize::MAX);
                }
            }
            self.epoch += 1;
        }
        changed
    }

    /// Inequality rows whose row-dual sign is implied become equations (HiGHS's
    /// `isDualImpliedLeq` / `isDualImpliedGeq`, which let its aggregator substitute
    /// through such a row, and `isImpliedEquationAtLower` / `AtUpper`).
    ///
    /// Why this keeps the optimum of the MILP. Fix the integer columns at any values;
    /// what is left is an LP `P` over the continuous columns. Take one continuous column
    /// `k` whose upper (lower) bound is infinite or implied by a single row and the
    /// declared bounds of its other columns ([`Self::col_range`]). Dropping that bound
    /// leaves the feasible set of `P` as it is, and the LP without it has the dual
    /// constraint `a_k^T y <= c_k` (`>= c_k`). With the sign bounds of the other rows of
    /// `k` that constraint bounds `y_q`; when that bound already implies `y_q`'s own sign
    /// (`y_q <= 0` for a `<=` row, `>= 0` for a `>=` row), dropping the sign leaves the
    /// dual region as it is, and the dual of `P` with `q` as an equation has the same
    /// optimum. `P` with `q` an equation is a subset of `P` on which the dropped bound
    /// of `k` still holds, so its optimum equals `P`'s. That holds for every integer
    /// point, hence for the MILP. A ranged row needs the derived bound strictly past `0`
    /// (complementary slackness then keeps it tight at that side at every optimum).
    ///
    /// Only one column's dual constraint enters each derivation (no chain), and the
    /// derivation reads the other rows' sign bounds. Turning `q` into an equation drops
    /// its sign bound, so every column of `q` is then barred from deriving another
    /// conversion in this sweep (`tainted`); the next sweep reads `q` as free.
    fn dual_implied_equations(&mut self) -> bool {
        let mut tainted = vec![false; self.n];
        let mut changed = false;
        // The sweep changes sides only: no entry and no bound of a column.
        let sums = self.row_sums();
        for k in 0..self.n {
            if k % 64 == 0 && self.out_of_time() {
                break;
            }
            if !self.col_alive[k] || self.is_int[k] || tainted[k] || self.locked[k] {
                continue;
            }
            let mut ek: Vec<(usize, f64)> = Vec::new();
            for &q in &self.col_rows[k] {
                if !self.row_alive[q] {
                    continue;
                }
                let at = match &sums {
                    Some((_, idx)) => idx.at(q, k),
                    None => {
                        let p = self.rows[q].0.iter().position(|&t| t == k);
                        p.map(|p| self.rows[q].1[p])
                    }
                };
                if let Some(a) = at {
                    ek.push((q, a));
                }
            }
            if ek.is_empty() || !ek.iter().any(|&(q, _)| self.lo[q] != self.up[q]) {
                continue;
            }
            let implied = if self.u[k] == INF && self.l[k] == -INF {
                (true, true)
            } else {
                self.within_rows(&sums, k)
            };
            'sense: for sense in [1.0f64, -1.0] {
                // sense = +1: upper bound dropped, `a^T y <= c`; -1: lower, `a^T y >= c`.
                if (sense > 0.0 && !implied.1) || (sense < 0.0 && !implied.0) {
                    continue;
                }
                let mins: Vec<f64> = ek
                    .iter()
                    .map(|&(q, a)| {
                        let (lo, up) = self.sign_dual_bounds(q);
                        let s = sense * a;
                        let v = if s > 0.0 { s * lo } else { s * up };
                        if v.is_nan() {
                            0.0
                        } else {
                            v
                        }
                    })
                    .collect();
                let ninf = mins.iter().filter(|v| v.is_infinite()).count();
                if ninf > 1 || (ninf == 0 && ek.len() > 64) {
                    continue;
                }
                let rhs = sense * self.c[k];
                for (p, &(q, a)) in ek.iter().enumerate() {
                    if self.lo[q] == self.up[q] || (ninf == 1 && mins[p].is_finite()) {
                        continue;
                    }
                    // The others' minimum, summed directly (no cancellation).
                    let rest: f64 = mins
                        .iter()
                        .enumerate()
                        .filter(|&(t, _)| t != p)
                        .map(|(_, v)| *v)
                        .sum();
                    // `s y_q <= rhs - rest`: with `s > 0` an upper bound on `y_q`, with
                    // `s < 0` a lower one; either way it is past `0` toward the row's
                    // own sign when `rhs - rest <= 0`.
                    let s = sense * a;
                    let d = rhs - rest;
                    let (lo_fin, up_fin) = (self.lo[q] > -INF, self.up[q] < INF);
                    let side = if lo_fin && up_fin {
                        let margin = 1e-9 * (1.0 + rhs.abs() + rest.abs());
                        (d < -margin).then(|| if s > 0.0 { self.up[q] } else { self.lo[q] })
                    } else if up_fin && s > 0.0 {
                        (d <= 0.0).then_some(self.up[q])
                    } else if lo_fin && s < 0.0 {
                        (d <= 0.0).then_some(self.lo[q])
                    } else {
                        None
                    };
                    let Some(v) = side else { continue };
                    self.lo[q] = v;
                    self.up[q] = v;
                    self.stats.dual_implied_eqs += 1;
                    self.epoch += 1;
                    changed = true;
                    for &j in &self.rows[q].0 {
                        tainted[j] = true;
                    }
                    // `k` is in `q`: no more derivations from it in this sweep.
                    break 'sense;
                }
            }
        }
        changed
    }

    /// HiGHS `HPresolve::runProbing` with `finaliseProbing`'s edits of the problem
    /// (`DISCOPT_MILP_PRESOLVE_PROBING`, default ON): build the domain and clique table over the
    /// alive rows (`prepareProbing`: propagate, `extractCliques`), probe every binary
    /// on HiGHS's schedule ([`Prober::presolve_probing`], which ends with
    /// `cleanupFixed` and `runCliqueMerging`), then apply what it found, in
    /// `finaliseProbing`'s order:
    ///
    /// 1. rows whose clique merging subsumed (`getDeletedRows`) are removed: each is a
    ///    set-packing row implied by a merged clique that is itself a row after step 2;
    /// 2. clique extensions (`getCliqueExtensions`) are added to their rows: literal
    ///    `x` as `+x`, literal `1 - x` as `-x` with both sides lowered by 1;
    /// 3. the domain's bounds are applied, fixed columns removed;
    /// 4. substitutions (`applyConflictGraphSubstitutions`): probing's
    ///    `substcol = offset + scale * staycol`, then the clique table's `x_s = x_r` /
    ///    `x_s = 1 - x_r`, each skipped when either column is gone already.
    ///
    /// Every conclusion holds at every feasible point of the problem as it stands (no
    /// objective cutoff is used), so the result has the same feasible set projected on
    /// the kept columns. Not ported yet: `liftingForProbing`, `dualFixProbing`.
    /// Returns whether anything changed.
    fn probing(&mut self) -> bool {
        use crate::lp::highs_cutgen::clique::{CliqueRows, CliqueTable, GlobalDomainView};
        use crate::lp::highs_cutgen::domain::{Domain, DomainModel};
        use crate::lp::highs_cutgen::probing::{Implications, Prober};
        use std::sync::Arc;
        // HiGHS `prepareProbing`: normalise clique rows on the first call.
        let mut normalised = false;
        if !self.probing_called {
            self.probing_called = true;
            if self.normalise_clique_rows_on {
                normalised = self.normalise_clique_rows();
                if self.infeasible {
                    return false;
                }
            }
        }
        let alive_rows: Vec<usize> = (0..self.rows.len())
            .filter(|&r| self.row_alive[r])
            .collect();
        let n = self.n;
        if !(0..n)
            .any(|j| self.col_alive[j] && self.is_int[j] && self.l[j] == 0.0 && self.u[j] == 1.0)
        {
            return false;
        }
        let rows: Vec<(Vec<usize>, Vec<f64>)> =
            alive_rows.iter().map(|&r| self.rows[r].clone()).collect();
        let lo: Vec<f64> = alive_rows.iter().map(|&r| self.lo[r]).collect();
        let up: Vec<f64> = alive_rows.iter().map(|&r| self.up[r]).collect();
        // Removed columns appear in no alive row; pinning them keeps probing off them.
        let lb: Vec<f64> = (0..n)
            .map(|j| if self.col_alive[j] { self.l[j] } else { 0.0 })
            .collect();
        let ub: Vec<f64> = (0..n)
            .map(|j| if self.col_alive[j] { self.u[j] } else { 0.0 })
            .collect();
        let model = Arc::new(DomainModel::from_rows(
            n,
            &rows,
            lo.clone(),
            up.clone(),
            self.is_int.clone(),
        ));
        let nnz: usize = rows.iter().map(|r| r.0.len()).sum();
        let mut dom = Domain::new(Arc::clone(&model), &lb, &ub, self.mip_feastol, 1e-9);
        dom.propagate();
        if dom.infeasible() {
            self.infeasible = true;
            return false;
        }
        if !dom.domain_change_stack().is_empty() {
            dom.commit_as_global();
        }
        let mut table = CliqueTable::new(n);
        table.set_max_entries(nnz as i32);
        {
            let cr = CliqueRows {
                ar_start: &model.ar_start,
                ar_index: &model.ar_index,
                ar_value: &model.ar_value,
                row_lower: &lo,
                row_upper: &up,
                num_orig_rows: lo.len(),
                feastol: self.mip_feastol,
                epsilon: 1e-9,
            };
            let mut v = GlobalDomainView {
                dom: &mut dom,
                is_int: &self.is_int,
                feastol: self.mip_feastol,
                num_model_nonzeros: nnz,
            };
            table.extract_cliques(&mut v, &cr, None, true);
        }
        if dom.infeasible() {
            self.infeasible = true;
            return false;
        }
        if !dom.domain_change_stack().is_empty() {
            dom.commit_as_global();
        }
        if self.probing_dual_fix {
            // HiGHS 1.16 dual-fix probing: locks over the alive rows, costs as they
            // stand (removed columns carry none and appear in no row).
            let cost: Vec<f64> = (0..n)
                .map(|j| if self.col_alive[j] { self.c[j] } else { 0.0 })
                .collect();
            dom.dfp_recompute_locks(&cost);
        }
        let mut implics = Implications::new(n);
        // HiGHS records lifting opportunities only when at least 2% of the columns are
        // continuous, up to `max(100000, 10 * rows)` of them.
        if self.lifting_for_probing != -1 {
            let alive_cols = (0..n).filter(|&j| self.col_alive[j]).count();
            let cont = (0..n)
                .filter(|&j| self.col_alive[j] && !self.is_int[j])
                .count();
            if 100 * cont >= 2 * alive_cols {
                let max = 100_000usize.max(10 * alive_rows.len());
                implics.lifting = Some((std::collections::BTreeMap::new(), max));
            }
        }
        let st = {
            let mut p = Prober::new(&mut dom, &mut table, &mut implics);
            p.set_deadline(self.deadline);
            if self.enumeration_on {
                // HiGHS enumerates before it probes (`HPresolve::presolve`).
                let es = p.presolve_enumeration(0, &self.probe_carry.num_probes);
                self.stats.enum_rows += es.rows;
                self.stats.enum_cliques += es.cliques;
                self.stats.enum_bounds += es.bounds;
            }
            p.presolve_probing_carry(
                false,
                0,
                alive_rows.len(),
                nnz as i64,
                &mut self.probe_carry,
            )
        };
        self.stats.probing_dual_fixed += dom.dfp_fixings();
        crate::profile::incr_by(
            crate::profile::Ctr::MilpPresolveDualFixings,
            dom.dfp_fixings() as u64,
        );
        crate::profile::incr_by(
            crate::profile::Ctr::MilpPresolveDualConcluded,
            implics.dfp_conclusions as u64,
        );
        self.stats.probing_dual_concluded += implics.dfp_conclusions;
        dom.dfp_clear();
        crate::profile::incr_by(crate::profile::Ctr::MilpPresolveProbed, st.probed as u64);
        if dom.infeasible() {
            self.infeasible = true;
            return false;
        }
        let mut changed = normalised;
        let lifted_before = self.stats.probing_lifted;
        let deleted: Vec<usize> = table
            .deleted_rows()
            .iter()
            .map(|&d| alive_rows[d as usize])
            .collect();
        // 1. Clique extensions (HiGHS deletes subsumed rows first; here deletion is
        // verified on the final rows, step 4).
        for &(row, v) in table.clique_extensions() {
            let r = alive_rows[row as usize];
            if !self.row_alive[r] {
                continue;
            }
            let (j, a) = (v.c(), if v.val == 1 { 1.0 } else { -1.0 });
            if a < 0.0 {
                if self.lo[r].is_finite() {
                    self.lo[r] -= 1.0;
                }
                if self.up[r].is_finite() {
                    self.up[r] -= 1.0;
                }
            }
            self.row_rewritten[r] = true;
            if let Some(p) = self.rows[r].0.iter().position(|&k| k == j) {
                self.rows[r].1[p] += a;
                self.cancel_entry(r, p);
            } else {
                self.rows[r].0.push(j);
                self.rows[r].1.push(a);
                self.list_entry(r, j);
            }
            self.stats.probing_lifted += 1;
            changed = true;
        }
        // 2. Bounds and fixings.
        for j in 0..n {
            if !self.col_alive[j] {
                continue;
            }
            let (dl, du) = (dom.col_lower[j], dom.col_upper[j]);
            if dl > self.l[j] || du < self.u[j] {
                self.tighten(j, dl, du);
                if self.infeasible {
                    return false;
                }
                changed = true;
                if self.l[j] == self.u[j] {
                    let v = self.l[j];
                    self.fix_col(j, v);
                    self.stats.probing_fixed += 1;
                } else {
                    self.stats.probing_bounds += 1;
                }
            }
        }
        // 3. Substitutions.
        let mut subs: Vec<(usize, usize, f64, f64)> = implics
            .substitutions
            .iter()
            .map(|s| (s.substcol, s.staycol, s.offset, s.scale))
            .collect();
        for s in table.substitutions() {
            let (off, sc) = if s.replace.val == 0 {
                (1.0, -1.0)
            } else {
                (0.0, 1.0)
            };
            subs.push((s.substcol, s.replace.c(), off, sc));
        }
        for (sc, t, c0, f) in subs {
            if sc == t || !self.col_alive[sc] || !self.col_alive[t] || self.locked[sc] {
                continue;
            }
            // x_t's range from x_s's bounds: l_s <= c0 + f x_t <= u_s.
            let (a1, a2) = ((self.l[sc] - c0) / f, (self.u[sc] - c0) / f);
            let (tlo, tup) = if f > 0.0 { (a1, a2) } else { (a2, a1) };
            self.tighten(
                t,
                if tlo.is_nan() { -INF } else { tlo },
                if tup.is_nan() { INF } else { tup },
            );
            if self.infeasible {
                return false;
            }
            self.ops.push(PostOp::Subst {
                s: sc,
                t,
                a: 1.0,
                b: -f,
                rhs: c0,
            });
            self.substitute_col(sc, t, c0, f);
            self.stats.probing_substituted += 1;
            changed = true;
        }
        // 4. Rows clique merging found subsumed. The table's verdict can rest on cliques
        // that are no row (probing's), which the search, rebuilding its table from the
        // reduced rows, would not have: a row goes only when another alive row's clique
        // contains all its literals and its lower side is redundant.
        for r in deleted {
            if self.row_alive[r] && self.clique_row_subsumed(r) {
                self.row_alive[r] = false;
                self.stats.probing_rows += 1;
                changed = true;
            }
        }
        // 5. HiGHS lifts for probing only when nothing has been deleted so far and
        // `finaliseProbing` lifted no nonzeros.
        if let Some((opps, _)) = implics.lifting.take() {
            let nothing_deleted = self.row_alive.iter().all(|&a| a)
                && self.col_alive.iter().all(|&a| a)
                && self.stats.probing_lifted == lifted_before;
            if nothing_deleted && !self.infeasible {
                #[allow(clippy::type_complexity)]
                let opps: Vec<(usize, Vec<((usize, u8), f64)>)> = opps
                    .into_iter()
                    .map(|(row, m)| (alive_rows[row], m.into_iter().collect()))
                    .collect();
                if self.lifting_for_probing_apply(&mut table, opps) {
                    changed = true;
                }
            }
        }
        // 6. HiGHS aggregates variable bounds at the end of probing (`finaliseProbing`).
        if self.var_bound_agg_on && !self.infeasible && self.aggregate_var_bounds(&mut table) {
            changed = true;
        }
        if changed {
            self.epoch += 1;
        }
        if self.domcol_fix_on {
            self.probe_cliques = Some((table, self.stats.dominated_pairs_relaxed));
        }
        changed
    }

    /// HiGHS 1.16 `normaliseCliqueRows` (`HPresolveProbingUtil.cpp`): an all-binary
    /// row whose coefficients become integral under a scale of at most 1e3 (dynamism at
    /// most 1e5) and has one non-redundant side (or is an equation) is complemented to
    /// positive coefficients `w_j` on literals with right-hand side `b` (rounded down;
    /// a `>=` side is negated first). A literal with `w_j > b` must be 0 and is fixed.
    /// When the two smallest remaining weights exceed `b` together, no two literals can
    /// be 1, and every single one can (`w_j <= b`, `b >= 0`), so the row is exactly the
    /// set packing row `sum l_j <= 1` on binary points; an equation qualifies only when
    /// every weight equals `b` (then `sum l_j = 1`). Rows already of that form are left.
    /// Clique extraction and merging then see the row as the clique it is.
    ///
    /// Departure: the rewritten row is added as a new row with the original removed
    /// (fresh driver slack), as in [`Self::aggregate_var_bounds`].
    fn normalise_clique_rows(&mut self) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        use crate::lp::highs_cutgen::integers::integral_scale;
        const MAX_DYNAMISM: f64 = 1e5;
        const SMALL_MATRIX_VALUE: f64 = 1e-9;
        let ft = self.mip_feastol;
        let mut changed = false;
        let nrows = self.rows.len();
        for row in 0..nrows {
            if !self.row_alive[row] || self.infeasible {
                continue;
            }
            let (ri, rv) = self.rows[row].clone();
            if ri.len() <= 1 || !ri.iter().all(|&j| self.is_int[j]) {
                continue;
            }
            let (amin, nmin, amax, nmax) = self.activity(row);
            let (lo, up) = (self.lo[row], self.up[row]);
            let lo_red = lo == -INF || (nmin == 0 && amin >= lo - ft);
            let up_red = up == INF || (nmax == 0 && amax <= up + ft);
            if lo_red && up_red {
                continue;
            }
            if !ri
                .iter()
                .all(|&j| self.col_alive[j] && self.l[j] == 0.0 && self.u[j] == 1.0)
            {
                continue;
            }
            let ncomp = rv.iter().filter(|&&a| a < 0.0).count();
            let setppc = rv.iter().all(|&a| a.abs() == 1.0);
            if setppc && up == 1.0 - ncomp as f64 {
                continue;
            }
            let (mx, mn) = rv.iter().fold((0.0f64, INF), |(mx, mn), &a| {
                (mx.max(a.abs()), mn.min(a.abs()))
            });
            if mx / mn > MAX_DYNAMISM {
                continue;
            }
            let int_scale = integral_scale(&rv, SMALL_MATRIX_VALUE, SMALL_MATRIX_VALUE);
            if int_scale == 0.0 || int_scale > 1e3 {
                continue;
            }
            // Sides kept only when not redundant (HiGHS's implied row bounds).
            let mut lhs = if amin < lo - ft || nmin > 0 { lo } else { -INF };
            let mut rhs = if amax > up + ft || nmax > 0 { up } else { INF };
            if lo == -INF {
                lhs = -INF;
            }
            if up == INF {
                rhs = INF;
            }
            let direction = if rhs < INF { 1.0 } else { -1.0 };
            let scale = direction * int_scale;
            // (col, weight, complementation)
            let mut nzs: Vec<(usize, f64, i8)> = Vec::with_capacity(ri.len());
            let mut update = CDouble::from(0.0);
            for (&j, &a) in ri.iter().zip(&rv) {
                let val = scale * a;
                if val < 0.0 {
                    nzs.push((j, -val, -1));
                    update += val * self.u[j];
                } else {
                    nzs.push((j, val, 1));
                    update += val * self.l[j];
                }
            }
            lhs *= scale;
            rhs *= scale;
            if direction < 0.0 {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            if lhs > -INF {
                lhs = (CDouble::from(lhs) - update - ft).ceil().to_f64();
            }
            if rhs < INF {
                rhs = (CDouble::from(rhs) - update + ft).floor().to_f64();
            }
            let equation = rhs == lhs;
            if lhs > -INF && rhs < INF && !equation {
                continue;
            }
            let nb = nzs.len();
            let mut perm: Vec<usize> = (0..nb).collect();
            // HiGHS sorts with `pdqsort` by descending weight; ties keep row order here.
            perm.sort_by(|&a, &b| {
                nzs[b]
                    .1
                    .partial_cmp(&nzs[a].1)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut start = 0;
            for &pj in &perm {
                if nzs[pj].1 <= rhs + ft {
                    break;
                }
                let (j, _, comp) = nzs[pj];
                // The literal must be 0: `x_j = 1` when complemented, else `x_j = 0`.
                let v = if comp == -1 { 1.0 } else { 0.0 };
                self.tighten(j, v, v);
                if self.infeasible {
                    return changed;
                }
                self.fix_col(j, v);
                self.stats.clique_rows_fixed += 1;
                changed = true;
                start += 1;
            }
            if nb - start < 2 || nzs[perm[nb - 2]].1 + nzs[perm[nb - 1]].1 <= rhs + ft {
                continue;
            }
            if equation && (nzs[perm[start]].1 != nzs[perm[nb - 1]].1 || nzs[perm[start]].1 != rhs)
            {
                continue;
            }
            let mut nri = Vec::with_capacity(nb - start);
            let mut nrv = Vec::with_capacity(nb - start);
            let mut num_comp = 0usize;
            for &pj in &perm[start..] {
                let (j, _, comp) = nzs[pj];
                nri.push(j);
                nrv.push(f64::from(comp));
                if comp == -1 {
                    num_comp += 1;
                }
            }
            let b = 1.0 - num_comp as f64;
            if !self.row_alive[row] {
                continue;
            }
            self.row_alive[row] = false;
            self.push_row(nri, nrv, if equation { b } else { -INF }, b);
            self.stats.clique_rows_normalised += 1;
            changed = true;
        }
        if changed {
            for k in 0..self.n {
                if self.impl_l[k].1 != usize::MAX && !self.row_alive[self.impl_l[k].1] {
                    self.impl_l[k] = (-INF, usize::MAX);
                }
                if self.impl_u[k].1 != usize::MAX && !self.row_alive[self.impl_u[k].1] {
                    self.impl_u[k] = (INF, usize::MAX);
                }
            }
            self.epoch += 1;
        }
        changed
    }

    /// HiGHS 1.16 `HPresolve::liftingForProbing` (Achterberg et al. 2019, "Presolve
    /// Reductions in Mixed Integer Programming", lifting for probing), on the
    /// opportunities probing recorded: a probe `l = 1` (`l` the literal `x` or `1 - x`)
    /// that leaves a one-sided row redundant with surplus `d` (activity bound minus side)
    /// lets the row take `l` with coefficient `-d` on a `>=` side (`+|d|` on `<=`): at
    /// `l = 0` the row is unchanged, at `l = 1` it states what the probe proved. Several
    /// literals in one clique of the clique table go in together (at most one is 1).
    /// Per row the clique of largest total coefficient change is kept
    /// (`computeMaximalCliques` over the candidates), rows are ranked by HiGHS's score
    /// (half that change relative to the best, half the share of entries that are not
    /// fill-in), and rows are lifted in that order up to `max(10 rows, nnz / 100)`
    /// fill-in. With `lifting_for_probing = 0` only existing entries change. The feasible
    /// set is kept: the lifted row is implied by the rows and the probes, and implies
    /// the row it replaces.
    ///
    /// Departures, recorded: HiGHS also removes a row both of whose probes on one column
    /// left it redundant, which is unsound (see the loop); here such a row is lifted.
    /// HiGHS iterates its opportunities in hash-map order and the
    /// candidates of a row in `(col, val)` order; here rows go in index order (the ranking
    /// decides the lifting order either way, ties by row index as in HiGHS). The lifted
    /// row is added as a new row with the original removed, as in
    /// [`Self::aggregate_var_bounds`], so the driver gives it a fresh slack.
    #[allow(clippy::type_complexity)]
    fn lifting_for_probing_apply(
        &mut self,
        table: &mut crate::lp::highs_cutgen::clique::CliqueTable,
        opps: Vec<(usize, Vec<((usize, u8), f64)>)>,
    ) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        use crate::lp::highs_cutgen::clique::CliqueVar;
        use std::collections::BTreeMap;
        let fill_allowed = self.lifting_for_probing > 0;
        let alive_cols = (0..self.n).filter(|&j| self.col_alive[j]).count();
        let mut changed = false;
        // (row, clique with coefficients, score, fill-in)
        #[allow(clippy::type_complexity)]
        let mut table_rows: Vec<(usize, Vec<(CliqueVar, f64)>, f64, usize)> = Vec::new();
        let mut best_total = -INF;
        for (row, entries) in opps {
            if !self.row_alive[row] {
                continue;
            }
            let dense = self.rows[row].0.len() > 1000usize.max(alive_cols / 20);
            // HiGHS removes the row here when both probes of one column left it
            // redundant. Not ported: a probe can leave a row redundant through the
            // row's own propagation, so both probes doing so does not make it implied.
            // `x0 + x1 >= 1` (as `-4 x0 - 4 x1 <= -2`) is redundant under `x0 = 1`, and
            // under `x0 = 0` after it fixed `x1 = 1` itself; removing it admits
            // `x0 = x1 = 0` (`lifting_for_probing_keeps_the_feasible_set` found it). The
            // row is lifted like any other instead, which is sound: the lifted row
            // still implies it.
            // (literal) -> (coefficient, position in the row)
            let mut coefs: BTreeMap<(usize, u8), (f64, Option<usize>)> = BTreeMap::new();
            for &((c, v), coef) in &entries {
                let pos = self.rows[row].0.iter().position(|&k| k == c);
                if !dense
                    && (fill_allowed || pos.is_some())
                    && self.col_alive[c]
                    && self.l[c] != self.u[c]
                {
                    coefs.insert((c, v), (coef, pos));
                }
            }
            if coefs.is_empty() {
                continue;
            }
            let diff = |w: &Work, nv: f64, pos: Option<usize>| {
                (nv - pos.map_or(0.0, |p| w.rows[row].1[p])).abs()
            };
            let mut best: Vec<(CliqueVar, f64)> = Vec::new();
            let mut best_score = -INF;
            let mut best_fill = 0usize;
            let mut cands: Vec<CliqueVar> = Vec::with_capacity(coefs.len());
            for (&(c, v), &(coef, pos)) in &coefs {
                cands.push(CliqueVar::new(c, v));
                let sc = diff(self, coef, pos);
                if sc > best_score {
                    best_score = sc;
                    best_fill = usize::from(pos.is_none());
                    best = vec![(CliqueVar::new(c, v), coef)];
                }
            }
            if cands.len() > 1 {
                for clique in table.compute_maximal_cliques(&cands, self.mip_feastol) {
                    let mut sc = CDouble::from(0.0);
                    let mut nfill = 0usize;
                    for cv in &clique {
                        let (coef, pos) = coefs[&(cv.c(), cv.val)];
                        sc += diff(self, coef, pos);
                        nfill += usize::from(pos.is_none());
                    }
                    let sc = sc.to_f64();
                    if sc > best_score {
                        best_score = sc;
                        best_fill = nfill;
                        best = clique
                            .iter()
                            .map(|cv| (*cv, coefs[&(cv.c(), cv.val)].0))
                            .collect();
                    }
                }
            }
            best_total = best_total.max(best_score);
            table_rows.push((row, best, best_score, best_fill));
        }
        let overall = |score: f64, nelms: usize, nfill: usize| {
            0.5 * (score / best_total) + 0.5 * (nelms - nfill) as f64 / nelms as f64
        };
        table_rows.sort_by(|a, b| {
            let (s1, s2) = (overall(a.2, a.1.len(), a.3), overall(b.2, b.1.len(), b.3));
            if s1 == s2 {
                a.0.cmp(&b.0)
            } else {
                s2.partial_cmp(&s1).unwrap_or(std::cmp::Ordering::Equal)
            }
        });
        let nnz: usize = (0..self.rows.len())
            .filter(|&r| self.row_alive[r])
            .map(|r| self.rows[r].0.len())
            .sum();
        let max_fill = (10 * table_rows.len()).max(nnz / 100);
        let mut nfill = 0usize;
        for (row, clique, _, fill) in table_rows {
            if nfill + fill > max_fill {
                break;
            }
            nfill += fill;
            let (mut ri, mut rv) = self.rows[row].clone();
            let mut update = CDouble::from(0.0);
            for (cv, coef) in clique {
                let c = cv.c();
                match ri.iter().position(|&k| k == c) {
                    Some(p) => rv[p] += coef,
                    None => {
                        ri.push(c);
                        rv.push(coef);
                    }
                }
                if cv.val == 0 {
                    update += coef;
                }
            }
            let keep: Vec<usize> = (0..ri.len()).filter(|&k| rv[k] != 0.0).collect();
            let ri: Vec<usize> = keep.iter().map(|&k| ri[k]).collect();
            let rv: Vec<f64> = keep.iter().map(|&k| rv[k]).collect();
            let u = update.to_f64();
            let (lo, up) = (self.lo[row] + u, self.up[row] + u);
            self.row_alive[row] = false;
            self.push_row(ri, rv, lo, up);
            self.stats.lift_rows_modified += 1;
            changed = true;
        }
        if changed {
            for k in 0..self.n {
                if self.impl_l[k].1 != usize::MAX && !self.row_alive[self.impl_l[k].1] {
                    self.impl_l[k] = (-INF, usize::MAX);
                }
                if self.impl_u[k].1 != usize::MAX && !self.row_alive[self.impl_u[k].1] {
                    self.impl_u[k] = (INF, usize::MAX);
                }
            }
        }
        changed
    }

    /// HiGHS 1.16 `HPresolve::extractVarBounds` + `aggregateVarBounds`
    /// (`HPresolveVarBndAggregation.cpp`). A row holding exactly one unfixed binary `x`
    /// gives each of its other columns `y` a variable bound `y >= coef x + constant`
    /// (VLB, from a finite lower side) or `y <= coef x + constant` (VUB), with the rest
    /// of the row at its activity bound and `x` at 0; integer `y` get HiGHS's MIR
    /// strengthening, and per `(y, x)` the tighter bound is kept. A bound remembers its
    /// row (`origin`) only when the row has two entries and one finite side.
    ///
    /// Then, per non-binary column `y`: `lb` is raised to the largest `minValue` of its
    /// VLBs (`ub` likewise), each VLB is tightened to `y >= lb + a l` with `a > 0` and the
    /// literal `l` (`x` or `1 - x`) that activates it, and a clique cover of those
    /// literals is taken from the clique table. At most one literal of a clique is 1, so
    /// `y >= lb + sum a_i l_i` is valid; it implies each member's VLB, so it replaces the
    /// members' origin rows (the first unconsumed one is rewritten, the others removed).
    /// VUBs give `y <= ub - sum a_i l_i`. The feasible set is unchanged: the new row
    /// holds at every feasible point (the cliques and bounds are implied by the model),
    /// and the rows it replaces are implied by it.
    ///
    /// Departures, recorded: the bounds are extracted here from the rows as they stand
    /// (HiGHS extracts them during row presolve, and probing adds bounds with no row)
    /// and use the column bounds, not HiGHS's implied column bounds; the literal order
    /// is extraction order, not HiGHS's hash-tree order; and the aggregated row is added
    /// as a new row with the origin rows removed (HiGHS reuses one of them in place),
    /// because a reused row would keep its original slack's bounds in the driver.
    fn aggregate_var_bounds(
        &mut self,
        table: &mut crate::lp::highs_cutgen::clique::CliqueTable,
    ) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        use crate::lp::highs_cutgen::clique::CliqueVar;
        use crate::lp::highs_cutgen::transformed_lp::VarBound;
        use crate::lp::highs_cutgen::vbound::strengthen;
        type Vb = (usize, VarBound, Option<usize>);
        let n = self.n;
        let feastol = self.mip_feastol;
        let is_bin =
            |w: &Work, j: usize| w.col_alive[j] && w.is_int[j] && w.l[j] == 0.0 && w.u[j] == 1.0;
        let mut vlbs: Vec<Vec<Vb>> = vec![Vec::new(); n];
        let mut vubs: Vec<Vec<Vb>> = vec![Vec::new(); n];
        // `addVLB` / `addVUB` with origin.
        let add = |list: &mut Vec<Vb>,
                   bin: usize,
                   mut vb: VarBound,
                   origin: Option<usize>,
                   colbound: f64,
                   integral: bool,
                   upper: bool| {
            if integral {
                strengthen(&mut vb, if upper { 1.0 } else { -1.0 });
                if vb.coef == 0.0 {
                    return;
                }
            }
            if upper {
                if vb.min_value() >= colbound - feastol {
                    return;
                }
            } else if vb.max_value() <= colbound + feastol {
                return;
            }
            match list.iter_mut().find(|e| e.0 == bin) {
                Some(cur) => {
                    let better = if upper {
                        vb.min_value() < cur.1.min_value() - feastol
                    } else {
                        vb.max_value() > cur.1.max_value() + feastol
                    };
                    if better {
                        *cur = (bin, vb, origin);
                    }
                }
                None => list.push((bin, vb, origin)),
            }
        };
        // `extractVarBounds` on every alive row.
        for r in 0..self.rows.len() {
            if !self.row_alive[r] {
                continue;
            }
            let (ri, rv) = &self.rows[r];
            if ri.len() <= 1 || !ri.iter().any(|&j| self.is_int[j]) {
                continue;
            }
            // Activity bounds: finite parts and infinite counts.
            let contrib = |j: usize, a: f64| {
                if a > 0.0 {
                    (a * self.l[j], a * self.u[j])
                } else {
                    (a * self.u[j], a * self.l[j])
                }
            };
            let (mut smin, mut smax) = (CDouble::from(0.0), CDouble::from(0.0));
            let (mut ninf_lo, mut ninf_up) = (0usize, 0usize);
            for (&j, &a) in ri.iter().zip(rv) {
                let (cl, cu) = contrib(j, a);
                if cl.is_finite() {
                    smin += cl;
                } else {
                    ninf_lo += 1;
                }
                if cu.is_finite() {
                    smax += cu;
                } else {
                    ninf_up += 1;
                }
            }
            let (lo, up) = (self.lo[r], self.up[r]);
            let mut use_lhs = lo.is_finite() && ninf_up <= 1;
            let mut use_rhs = up.is_finite() && ninf_lo <= 1;
            if !use_lhs && !use_rhs {
                continue;
            }
            let mut bin: Option<(usize, f64)> = None;
            let mut several = false;
            for (&j, &a) in ri.iter().zip(rv) {
                if self.l[j] == self.u[j] {
                    continue;
                }
                if self.is_int[j] && self.l[j] == 0.0 && self.u[j] == 1.0 {
                    if bin.is_some() {
                        several = true;
                        break;
                    }
                    bin = Some((j, a));
                }
            }
            let Some((bc, ba)) = bin else { continue };
            if several {
                continue;
            }
            let origin = if ri.len() == 2 && !(lo.is_finite() && up.is_finite()) {
                Some(r)
            } else {
                None
            };
            let (bin_lo, bin_up) = (ba.min(0.0), ba.max(0.0));
            for (&j, &a) in ri.iter().zip(rv) {
                if self.l[j] == self.u[j] || j == bc {
                    continue;
                }
                let (cl, cu) = contrib(j, a);
                let mut vlb_c = -INF;
                if use_lhs {
                    let ninf = ninf_up - usize::from(!cu.is_finite());
                    if ninf == 0 {
                        let mut res = smax - bin_up;
                        if cu.is_finite() {
                            res -= cu;
                        }
                        vlb_c = ((CDouble::from(lo) - res) / a.abs()).to_f64();
                        use_lhs = ninf_up == 0;
                    }
                }
                let mut vub_c = INF;
                if use_rhs {
                    let ninf = ninf_lo - usize::from(!cl.is_finite());
                    if ninf == 0 {
                        let mut res = smin - bin_lo;
                        if cl.is_finite() {
                            res -= cl;
                        }
                        vub_c = ((CDouble::from(up) - res) / a.abs()).to_f64();
                        use_rhs = ninf_lo == 0;
                    }
                }
                if a < 0.0 {
                    let (x1, x2) = (-vlb_c, -vub_c);
                    vlb_c = x2;
                    vub_c = x1;
                }
                let coef = -ba / a;
                let integral = self.is_int[j];
                if vlb_c != -INF {
                    let vb = VarBound {
                        coef,
                        constant: vlb_c,
                    };
                    add(&mut vlbs[j], bc, vb, origin, self.l[j], integral, false);
                }
                if vub_c != INF {
                    let vb = VarBound {
                        coef,
                        constant: vub_c,
                    };
                    add(&mut vubs[j], bc, vb, origin, self.u[j], integral, true);
                }
                if !use_lhs && !use_rhs {
                    break;
                }
            }
        }
        // `aggregateVarBounds`.
        let mut consumed = vec![false; self.rows.len()];
        let mut changed = false;
        for col in 0..n {
            if !self.col_alive[col] || is_bin(self, col) {
                continue;
            }
            if vlbs[col].is_empty() && vubs[col].is_empty() {
                continue;
            }
            let (mut lb, mut ub) = (self.l[col], self.u[col]);
            for e in &vlbs[col] {
                lb = lb.max(e.1.min_value());
            }
            for e in &vubs[col] {
                ub = ub.min(e.1.max_value());
            }
            if self.is_int[col] {
                lb = (lb - feastol).ceil();
                ub = (ub + feastol).floor();
            }
            if lb == -INF && ub == INF {
                continue;
            }
            if lb >= ub {
                continue;
            }
            let range = if lb > -INF && ub < INF {
                (CDouble::from(ub) - lb).to_f64()
            } else {
                INF
            };
            // (binary, tightened bound, standardized coefficient, origin)
            let mut vl: Vec<(usize, VarBound, f64, Option<usize>)> = Vec::new();
            let mut vu: Vec<(usize, VarBound, f64, Option<usize>)> = Vec::new();
            if lb > -INF {
                for &(b, vb, o) in &vlbs[col] {
                    if vb.max_value() <= lb + feastol {
                        continue;
                    }
                    let mut v = vb;
                    // `tightenVlb`
                    if v.min_value() < lb - 1e-9 {
                        let nc = (CDouble::from(lb) - v.max_value()).to_f64();
                        if v.coef < 0.0 {
                            v.coef = nc;
                        } else {
                            v.constant = lb;
                            v.coef = -nc;
                        }
                    }
                    let mut a = CDouble::from(v.constant) - lb;
                    if v.coef > 0.0 {
                        a += v.coef;
                    }
                    let a = a.to_f64();
                    if a > range + feastol {
                        continue;
                    }
                    vl.push((b, v, a, o));
                }
            }
            if ub < INF {
                for &(b, vb, o) in &vubs[col] {
                    if vb.min_value() >= ub - feastol {
                        continue;
                    }
                    let mut v = vb;
                    // `tightenVub`
                    if v.max_value() > ub + 1e-9 {
                        let nc = (CDouble::from(ub) - v.min_value()).to_f64();
                        if v.coef > 0.0 {
                            v.coef = nc;
                        } else {
                            v.constant = ub;
                            v.coef = -nc;
                        }
                    }
                    let mut a = CDouble::from(ub) - v.constant;
                    if v.coef < 0.0 {
                        a -= v.coef;
                    }
                    let a = a.to_f64();
                    if a > range + feastol {
                        continue;
                    }
                    vu.push((b, v, a, o));
                }
            }
            let nvl = vl.iter().filter(|e| e.3.is_some()).count();
            let nvu = vu.iter().filter(|e| e.3.is_some()).count();
            if nvl == 0 && nvu == 0 {
                continue;
            }
            for (side, dir) in [(&vl, 1.0f64), (&vu, -1.0f64)] {
                let norig = if dir > 0.0 { nvl } else { nvu };
                if norig == 0 {
                    continue;
                }
                let base = if dir > 0.0 { lb } else { ub };
                // The literal that activates the bound: `x` when the bound rises with it.
                let mut lits: Vec<CliqueVar> = side
                    .iter()
                    .map(|e| {
                        let rises = if dir > 0.0 {
                            e.1.coef > 0.0
                        } else {
                            e.1.coef < 0.0
                        };
                        CliqueVar::new(e.0, u8::from(rises))
                    })
                    .collect();
                let cover = table.clique_cover(&mut lits);
                for clique in cover {
                    if clique.len() < 2 {
                        continue;
                    }
                    let find = |c: usize| side.iter().find(|e| e.0 == c).unwrap();
                    let mut first: Option<usize> = None;
                    for v in &clique {
                        let Some(o) = find(v.c()).3 else { continue };
                        if consumed[o] {
                            continue;
                        }
                        consumed[o] = true;
                        if first.is_none() {
                            first = Some(o);
                        } else {
                            self.row_alive[o] = false;
                            self.stats.vb_rows_removed += 1;
                        }
                    }
                    let Some(o) = first else { continue };
                    self.row_alive[o] = false;
                    self.stats.vb_rows_removed += 1;
                    let mut ri = vec![col];
                    let mut rv = vec![1.0];
                    let mut bound = CDouble::from(base);
                    for v in &clique {
                        let a = find(v.c()).2;
                        ri.push(v.c());
                        if v.val == 1 {
                            rv.push(-dir * a);
                        } else {
                            rv.push(dir * a);
                            bound += dir * a;
                        }
                    }
                    let bound = bound.to_f64();
                    let (rlo, rup) = if dir > 0.0 {
                        (bound, INF)
                    } else {
                        (-INF, bound)
                    };
                    self.push_row(ri, rv, rlo, rup);
                    self.stats.vb_rows_written += 1;
                    changed = true;
                }
            }
        }
        if changed {
            for k in 0..self.n {
                if self.impl_l[k].1 != usize::MAX && !self.row_alive[self.impl_l[k].1] {
                    self.impl_l[k] = (-INF, usize::MAX);
                }
                if self.impl_u[k].1 != usize::MAX && !self.row_alive[self.impl_u[k].1] {
                    self.impl_u[k] = (INF, usize::MAX);
                }
            }
        }
        changed
    }

    /// Row `r` as a clique `sum of literals <= 1`: every entry exactly `+-1` on an
    /// alive binary (`+1`: `x`, `-1`: `1 - x`) and `up - #negatives == 1`. Returns the
    /// literals sorted, and whether the lower side is redundant (at most the minimum
    /// activity `-#negatives`).
    fn clique_literals(&self, r: usize) -> Option<(Vec<(usize, u8)>, bool)> {
        let (ri, rv) = &self.rows[r];
        if ri.is_empty() || !self.up[r].is_finite() {
            return None;
        }
        let mut lits = Vec::with_capacity(ri.len());
        let mut neg = 0.0;
        for (&j, &a) in ri.iter().zip(rv) {
            if !(self.col_alive[j] && self.is_int[j] && self.l[j] == 0.0 && self.u[j] == 1.0) {
                return None;
            }
            if a == 1.0 {
                lits.push((j, 1u8));
            } else if a == -1.0 {
                lits.push((j, 0u8));
                neg += 1.0;
            } else {
                return None;
            }
        }
        if self.up[r] - neg != 1.0 {
            return None;
        }
        lits.sort_unstable();
        Some((lits, self.lo[r] <= -neg))
    }

    /// Whether clique row `r` is implied by another alive clique row whose literals
    /// contain all of `r`'s, with `r`'s lower side redundant.
    fn clique_row_subsumed(&self, r: usize) -> bool {
        let Some((lits, lo_free)) = self.clique_literals(r) else {
            return false;
        };
        if !lo_free {
            return false;
        }
        let j0 = lits[0].0;
        self.col_rows[j0].iter().any(|&q| {
            q != r
                && self.row_alive[q]
                && self
                    .clique_literals(q)
                    .is_some_and(|(big, _)| lits.iter().all(|l| big.binary_search(l).is_ok()))
        })
    }

    /// HiGHS `aggregator` on equality row `r`: substitute out an implied-free column.
    fn aggregate(&mut self, r: usize) -> bool {
        // HiGHS `presolve_pivot_threshold` and `presolve_substitution_maxfillin`.
        const PIVOT_THRESHOLD: f64 = 0.01;
        const MAX_FILLIN: i64 = 10;
        let (ri, rv) = self.rows[r].clone();
        if ri.len() < 3 {
            return false;
        }
        let rhs = self.up[r];
        let row_max = rv.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        // Candidate order: continuous columns first, then by column length.
        let mut cand: Vec<usize> = (0..ri.len()).collect();
        cand.sort_by_key(|&p| (self.is_int[ri[p]], self.col_rows[ri[p]].len()));
        for p in cand {
            let (s, a) = (ri[p], rv[p]);
            if self.locked[s] {
                continue;
            }
            // `is_noise(r, a)`, with the row maximum it would recompute (same values,
            // same order) taken from `row_max`.
            if a.abs() <= SMALL_MATRIX_VALUE || a.abs() <= NOISE_REL * row_max {
                continue;
            }
            // Pivot: large enough against the row's or the column's largest entry.
            if a.abs() < PIVOT_THRESHOLD * row_max {
                let col_max = self.col_rows[s]
                    .iter()
                    .filter(|&&q| self.row_alive[q])
                    .filter_map(|&q| {
                        let rq = &self.rows[q];
                        rq.0.iter().position(|&k| k == s).map(|pq| rq.1[pq].abs())
                    })
                    .fold(0.0f64, f64::max);
                if a.abs() < PIVOT_THRESHOLD * col_max {
                    continue;
                }
            }
            if self.is_int[s] && !self.implied_integral_at_epoch(s) {
                continue;
            }
            if self.cache_implied_free && self.implied_free_rejected[s] == self.epoch {
                // Rejected already, with nothing changed since: the same answer.
                self.stats.implied_free_cached += 1;
                #[cfg(test)]
                assert!(
                    self.implied_free_rejects_exact(s),
                    "stale implied-free cache: {s}"
                );
                continue;
            }
            // Implied free (HiGHS `isImpliedFree`): the rows containing x_s, with the
            // other columns' bounds (and their implied bounds from other rows), keep x_s
            // within [l_s, u_s]. Implications can chain (as in HiGHS), so a wrong "implied"
            // is possible in principle; it only drops x_s's bounds, which makes the reduced
            // problem a relaxation: its infeasibility and (verified) optimum carry over, and
            // `solve_presolved` re-checks the postsolved point on the original rows and
            // bounds and falls back to the original problem when it fails or when the
            // reduced problem is unbounded. A caller that does not check it uses
            // `presolve_exact`, which has no implied bounds of other columns to chain.
            match self
                .cache_implied_free
                .then(|| self.implied_free_screen(s))
                .flatten()
            {
                Some(true) => {
                    self.stats.implied_free_screened += 1;
                    self.implied_free_rejected[s] = self.epoch;
                    continue;
                }
                Some(false) => {
                    self.stats.implied_free_screened += 1;
                }
                None => {
                    if self.implied_free_rejects_exact(s) {
                        self.implied_free_rejected[s] = self.epoch;
                        continue;
                    }
                }
            }
            // The implied-free verdict reads the other columns' bounds tightened by their
            // implied bounds. A column whose implied bound crosses its own bound (an
            // implied `x_k <= 0` from one row, then a forcing row fixing `x_k = 1`) proves
            // the problem infeasible, and the verdict read off its empty range means
            // nothing: measured (#2674), it let a fixed column be substituted out, its
            // bound lost, and an infeasible MILP presolved to a feasible empty problem
            // (`crossed_implied_bounds_block_aggregation`). Refuse the substitution.
            if self.some_col_crossed() && self.crossed_eff_bounds(s) {
                self.stats.agg_crossed_refused += 1;
                continue;
            }
            // Fill-in: new entries in the other rows of x_s, i.e. the columns of row r
            // other than x_s missing from row q (HiGHS `countFillin`). Counted against a
            // mark of row r's columns, so a row costs its length, not the product of the
            // two lengths, and stopped once over the limit, as in HiGHS: the count only
            // grows, so the decision is the same.
            let mut fill: i64 = -((ri.len() + self.col_rows[s].len()) as i64 - 1);
            for &k in &ri {
                self.agg_pos[k] = 0;
            }
            let others = ri.len() as i64 - 1;
            for &q in &self.col_rows[s] {
                if q == r || !self.row_alive[q] {
                    continue;
                }
                let shared = self.rows[q]
                    .0
                    .iter()
                    .filter(|&&k| k != s && self.agg_pos[k] == 0)
                    .count() as i64;
                fill += others - shared;
                if fill > MAX_FILLIN {
                    break;
                }
            }
            for &k in &ri {
                self.agg_pos[k] = usize::MAX;
            }
            if fill > MAX_FILLIN {
                continue;
            }
            if self.aggregation_cancels_badly(r, s, a) {
                continue;
            }
            // Substitute x_s = rhs/a - sum_k (a_k/a) x_k.
            let terms: Vec<(usize, f64)> = ri
                .iter()
                .zip(&rv)
                .filter(|(&k, _)| k != s)
                .map(|(&k, &v)| (k, v))
                .collect();
            self.ops.push(PostOp::Agg {
                s,
                a,
                rhs,
                terms: terms.clone(),
            });
            self.col_alive[s] = false;
            self.row_alive[r] = false;
            let c0 = rhs / a;
            self.offset += self.c[s] * c0;
            for &(k, v) in &terms {
                self.move_cost(s, k, -(self.c[s] * v / a), v / a);
            }
            let srows = self.col_rows[s].clone();
            for q in srows {
                if !self.row_alive[q] {
                    continue;
                }
                let Some(pq) = self.rows[q].0.iter().position(|&k| k == s) else {
                    continue;
                };
                let coef = self.rows[q].1[pq];
                self.rows[q].0.swap_remove(pq);
                self.rows[q].1.swap_remove(pq);
                // Positions of row q's columns, kept current through every swap-remove
                // and push below, so the row ends in the same order as with a scan.
                // Filled from the back so a repeated column maps to its first entry,
                // as `position` would.
                for (i, &k) in self.rows[q].0.iter().enumerate().rev() {
                    self.agg_pos[k] = i;
                }
                self.fold_constant(q, coef, c0);
                for &(k, v) in &terms {
                    let add = -coef * v / a;
                    let pk = self.agg_pos[k];
                    if pk != usize::MAX {
                        self.rows[q].1[pk] += add;
                        let len = self.rows[q].0.len();
                        self.cancel_entry(q, pk);
                        if self.rows[q].0.len() < len {
                            // Swap-removed: the last entry moved into `pk`.
                            self.agg_pos[k] = usize::MAX;
                            if pk < len - 1 {
                                self.agg_pos[self.rows[q].0[pk]] = pk;
                            }
                        }
                    } else if add != 0.0 {
                        self.agg_pos[k] = self.rows[q].0.len();
                        self.rows[q].0.push(k);
                        self.rows[q].1.push(add);
                        self.list_entry(q, k);
                    }
                }
                for i in 0..self.rows[q].0.len() {
                    let k = self.rows[q].0[i];
                    self.agg_pos[k] = usize::MAX;
                    self.forget_col_caches(k);
                }
                self.row_agg[q] = None;
            }
            for &k in &ri {
                self.forget_col_caches(k);
            }
            self.row_agg[r] = None;
            self.stats.aggregated += 1;
            return true;
        }
        false
    }

    /// Drops column `k`'s implied-free and implied-integral answers cached at the
    /// current epoch. `aggregate` calls it on every column of row `r` and of each row it
    /// rewrote, and drops those rows' [`RowAgg`]s: the only state an aggregation
    /// changes that the caches read (it writes no column bound or implied bound), so
    /// the aggregator loop can keep the epoch across a success.
    fn forget_col_caches(&mut self, k: usize) {
        self.implied_free_rejected[k] = u64::MAX;
        self.implied_integral_seen[k] = (u64::MAX, false);
    }

    /// HiGHS `detectImpliedIntegers` (`HPresolve.cpp:7261-7265`, with `isImpliedInteger`
    /// `:358-418`): mark continuous columns integral when integrality costs nothing.
    ///
    /// * Primal: an alive equality row has every other column integer with `a_k / a_s`
    ///   and `rhs / a_s` integral ([`Self::implied_integral`]), so `x_s` is integral at
    ///   every point where the integer columns are. Repeated to a fixpoint, as each
    ///   marked column can complete another's row.
    /// * Dual: every alive row of `x_s` has at least one other column, all of them
    ///   integer, with `a_k / a_s` and each finite side `/ a_s` integral, and `x_s`'s
    ///   bounds are integral. With the integer columns fixed, `x_s` then ranges over an
    ///   interval with integral ends and touches no other row, so an optimal value of
    ///   `x_s` is integral: some optimal solution has `x_s` integral.
    ///
    /// Two departures from HiGHS, both for soundness by construction. The dual test
    /// counts as integer only original and primal-detected columns, never another
    /// dual-detected one (HiGHS counts all), so no two dual-detected columns share a
    /// row and each interval argument stands alone. And integrality is tested at
    /// `1e-12` relative, not HiGHS's feasibility tolerance.
    ///
    /// It runs after the last pass and, under `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT`, also
    /// before every pass, as HiGHS converts implied integers in `colPresolve` well before
    /// `dominatedColumns`. Earlier and repeated calls stay sound: a mark replaces the
    /// problem `P` with `P` restricted to `x_s` integral, whose optimal value is `P`'s at
    /// that moment (the argument above, on the current rows), and every later reduction
    /// is a valid reduction of the restricted problem. A later call argues on that
    /// problem, where the earlier marks are integer columns, so it may count them (the
    /// one-call rule above concerns marks made together, not in sequence).
    fn detect_implied_integers(&mut self) {
        let integral = |v: f64| (v - v.round()).abs() <= 1e-12 * v.abs().max(1.0);
        // By row, how many of its columns are continuous, and by continuous column the rows
        // that hold it. A row says nothing of a continuous column beside another one, and
        // finding the column in a row of 100,000 first, for each of them, took 7 s.
        let mut open = vec![0usize; self.rows.len()];
        let mut held: Vec<Vec<usize>> = vec![Vec::new(); self.n];
        for (q, (cols, _)) in self.rows.iter().enumerate() {
            if !self.row_alive[q] {
                continue;
            }
            for &k in cols {
                if !self.is_int[k] && held[k].last() != Some(&q) {
                    held[k].push(q);
                    open[q] += 1;
                }
            }
        }
        loop {
            let mut changed = false;
            for s in 0..self.n {
                if !self.col_alive[s]
                    || self.is_int[s]
                    || !self.implied_integral_by(s, |q| open[q] <= 1)
                {
                    continue;
                }
                // Integral at every feasible point: the bounds round inward.
                let lo = if self.l[s].is_finite() {
                    (self.l[s] - 1e-9).ceil()
                } else {
                    self.l[s]
                };
                let up = if self.u[s].is_finite() {
                    (self.u[s] + 1e-9).floor()
                } else {
                    self.u[s]
                };
                if lo > up {
                    // A real infeasibility; left to the solve rather than claimed here.
                    continue;
                }
                self.l[s] = lo;
                self.u[s] = up;
                self.is_int[s] = true;
                self.implied_int.push(s);
                self.implied_int_src.push(ImplIntSrc::Primal);
                self.implicit_int[s] = true;
                self.stats.implied_int_primal += 1;
                for &q in &held[s] {
                    open[q] -= 1;
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }
        let base = self.is_int.clone();
        for s in 0..self.n {
            if !self.col_alive[s] || base[s] || self.locked[s] {
                continue;
            }
            let bound_ok = |v: f64| !v.is_finite() || integral(v);
            if !bound_ok(self.l[s]) || !bound_ok(self.u[s]) {
                continue;
            }
            if held[s].iter().any(|&q| open[q] > 1) {
                continue;
            }
            let ok = self.col_rows[s].iter().all(|&q| {
                if !self.row_alive[q] {
                    return true;
                }
                let (qi, qv) = &self.rows[q];
                let Some(pq) = qi.iter().position(|&k| k == s) else {
                    return true;
                };
                let a = qv[pq];
                // Not through a noise coefficient (`is_noise`): `v / a` and `rhs / a` are
                // then huge and pass the integrality test vacuously (#2362 sweep).
                qi.len() >= 2
                    && a != 0.0
                    && !self.is_noise(q, a)
                    && (!self.lo[q].is_finite() || integral(self.lo[q] / a))
                    && (!self.up[q].is_finite() || integral(self.up[q] / a))
                    && qi
                        .iter()
                        .zip(qv)
                        .all(|(&k, &v)| k == s || (base[k] && integral(v / a)))
            });
            if ok {
                self.l[s] = self.l[s].round();
                self.u[s] = self.u[s].round();
                self.is_int[s] = true;
                self.implied_int.push(s);
                self.implied_int_src.push(ImplIntSrc::Dual);
                self.implicit_int[s] = true;
                self.stats.implied_int_dual += 1;
            }
        }
    }

    /// HiGHS `isImpliedIntegral`: some alive equality row of `x_s` has every other
    /// column integer with `a_k / a_s` and `rhs / a_s` integral, so `x_s` is integral
    /// whenever that row holds. Substituting `x_s` out through any row then drops a
    /// constraint the kept row still enforces (and the postsolve check re-verifies
    /// integrality on the original problem).
    /// The aggregator's implied-free test of `x_s`, computed from the rows: `true` when
    /// the rows do NOT keep `x_s` within `[l_s, u_s]` (the column is rejected).
    fn implied_free_rejects_exact(&self, s: usize) -> bool {
        let (mut il, mut iu) = (f64::NEG_INFINITY, f64::INFINITY);
        for &q in &self.col_rows[s] {
            if !self.row_alive[q] {
                continue;
            }
            let Some(pq) = self.rows[q].0.iter().position(|&k| k == s) else {
                continue;
            };
            let aq = self.rows[q].1[pq];
            if self.is_noise(q, aq) {
                // Row q cannot bound x_s through a noise coefficient: it implies
                // nothing here, so x_s is not shown implied free by it.
                continue;
            }
            let (mut rmin, mut rmax) = (0.0f64, 0.0f64);
            let (mut nmin, mut nmax) = (0usize, 0usize);
            for (&k, &v) in self.rows[q].0.iter().zip(&self.rows[q].1) {
                if k == s {
                    continue;
                }
                // Other columns' implied bounds, except those this row implies.
                let lk = if self.impl_l[k].1 != q {
                    self.l[k].max(self.impl_l[k].0)
                } else {
                    self.l[k]
                };
                let uk = if self.impl_u[k].1 != q {
                    self.u[k].min(self.impl_u[k].0)
                } else {
                    self.u[k]
                };
                let (lo_c, hi_c) = if v > 0.0 {
                    (v * lk, v * uk)
                } else {
                    (v * uk, v * lk)
                };
                if lo_c.is_finite() {
                    rmin += lo_c
                } else {
                    nmin += 1
                }
                if hi_c.is_finite() {
                    rmax += hi_c
                } else {
                    nmax += 1
                }
            }
            // aq x_s in [lo_q - rest_max, up_q - rest_min].
            let low = if self.lo[q].is_finite() && nmax == 0 {
                self.lo[q] - rmax
            } else {
                f64::NEG_INFINITY
            };
            let high = if self.up[q].is_finite() && nmin == 0 {
                self.up[q] - rmin
            } else {
                f64::INFINITY
            };
            let (b1, b2) = if aq > 0.0 {
                (low / aq, high / aq)
            } else {
                (high / aq, low / aq)
            };
            if b1.is_finite() || b1 == f64::INFINITY {
                il = il.max(b1);
            }
            if b2.is_finite() || b2 == f64::NEG_INFINITY {
                iu = iu.min(b2);
            }
        }
        // Tolerances at the column's own bounds, never at the implied ones (which may
        // be infinite).
        let tl = self.tol(self.l[s]);
        let tu = self.tol(self.u[s]);
        (self.l[s].is_finite() && (il < self.l[s] - tl || il.is_nan()))
            || (self.u[s].is_finite() && (iu > self.u[s] + tu || iu.is_nan()))
    }

    /// Whether some column sharing an alive row with `x_s` has effective bounds (its
    /// own, tightened by its implied bounds from other rows, as the implied-free test
    /// reads them) that cross: the problem is then infeasible.
    fn crossed_eff_bounds(&self, s: usize) -> bool {
        self.col_rows[s].iter().any(|&q| {
            self.row_alive[q]
                && self.rows[q].0.iter().any(|&k| {
                    if k == s {
                        return false;
                    }
                    let (lk, uk) = self.eff_bounds(q, k);
                    lk > uk + self.tol(uk)
                })
        })
    }

    /// Whether some live column's bounds cross once every implied bound is applied to
    /// them, scanned once per epoch (an aggregation, which keeps the epoch, writes no
    /// bound). `false` proves [`Self::crossed_eff_bounds`] false for every column:
    /// `eff_bounds` only leaves some of those implied bounds out, so it is no tighter.
    /// Without it the full row scan ran per aggregation candidate, 17 % of presolve on
    /// `karun` IIS probes (#2720).
    fn some_col_crossed(&mut self) -> bool {
        if self.crossed_seen.0 != self.epoch {
            let any = (0..self.n).any(|k| {
                let (lk, uk) = (
                    self.l[k].max(self.impl_l[k].0),
                    self.u[k].min(self.impl_u[k].0),
                );
                self.col_alive[k] && lk > uk + self.tol(uk)
            });
            self.crossed_seen = (self.epoch, any);
        }
        #[cfg(test)]
        if !self.crossed_seen.1 {
            assert!(
                (0..self.n).all(|s| !self.col_alive[s] || !self.crossed_eff_bounds(s)),
                "stale crossed-bounds scan"
            );
        }
        self.crossed_seen.1
    }

    /// The effective bounds the implied-free test uses for column `k` in row `q`.
    fn eff_bounds(&self, q: usize, k: usize) -> (f64, f64) {
        let lk = if self.impl_l[k].1 != q {
            self.l[k].max(self.impl_l[k].0)
        } else {
            self.l[k]
        };
        let uk = if self.impl_u[k].1 != q {
            self.u[k].min(self.impl_u[k].0)
        } else {
            self.u[k]
        };
        (lk, uk)
    }

    /// Makes row `q`'s [`RowAgg`] current (built at this epoch).
    fn row_agg_at_epoch(&mut self, q: usize) {
        let fresh = self.row_agg[q]
            .as_ref()
            .is_some_and(|a| a.epoch == self.epoch);
        if !fresh {
            self.stats.row_agg_builds += 1;
            self.row_agg[q] = Some(self.build_row_agg(q));
        } else {
            #[cfg(test)]
            {
                // A kept aggregate is the one a rebuild would give, bit for bit.
                let (a, b) = (
                    self.row_agg[q].as_ref().expect("fresh"),
                    self.build_row_agg(q),
                );
                let bits = |x: &RowAgg| {
                    (
                        x.maxabs.to_bits(),
                        x.smin.to_bits(),
                        x.nmin,
                        x.smax.to_bits(),
                        x.nmax,
                        x.abs.to_bits(),
                    )
                };
                assert!(
                    bits(a) == bits(&b) && a.pos == b.pos,
                    "stale row aggregate: {q}"
                );
            }
        }
    }

    /// Row `q`'s [`RowAgg`] at the current epoch, from scratch.
    fn build_row_agg(&self, q: usize) -> RowAgg {
        let mut agg = RowAgg {
            epoch: self.epoch,
            maxabs: 0.0,
            smin: 0.0,
            nmin: 0,
            smax: 0.0,
            nmax: 0,
            abs: 0.0,
            pos: std::collections::HashMap::with_capacity(self.rows[q].0.len()),
        };
        for (p, (&k, &v)) in self.rows[q].0.iter().zip(&self.rows[q].1).enumerate() {
            agg.maxabs = agg.maxabs.max(v.abs());
            agg.pos.entry(k).or_insert(p);
            let (lk, uk) = self.eff_bounds(q, k);
            let (lo_c, hi_c) = if v > 0.0 {
                (v * lk, v * uk)
            } else {
                (v * uk, v * lk)
            };
            if lo_c.is_finite() {
                agg.smin += lo_c;
                agg.abs += lo_c.abs();
            } else {
                agg.nmin += 1;
            }
            if hi_c.is_finite() {
                agg.smax += hi_c;
                agg.abs += hi_c.abs();
            } else {
                agg.nmax += 1;
            }
        }
        agg
    }

    /// A screen for [`Self::implied_free_rejects_exact`]: `Some(answer)` when that
    /// answer is certain, `None` when the exact test must decide.
    ///
    /// Each row's residual activity (without `x_s`) is the row's aggregate minus `x_s`'s
    /// own contribution, instead of a fresh sum over the row. The two differ by
    /// rounding only. With `n` terms and `S` the sum of their magnitudes, each differs
    /// from the exact sum by at most `(n + 2) eps S`. The implied bound then carries
    /// that error over `|a_qs|`, plus the division's. Every implied bound is kept as
    /// an interval. The screen answers only when the decision holds at both ends of
    /// every interval, so the exact test, had it run, would have given the same
    /// answer. Any NaN, a duplicate column in a row, or a row where `x_s`'s entry is
    /// missing defers to the exact test.
    fn implied_free_screen(&mut self, s: usize) -> Option<bool> {
        let eps = f64::EPSILON;
        let (mut il_lo, mut il_hi) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let (mut iu_lo, mut iu_hi) = (f64::INFINITY, f64::INFINITY);
        let rows: Vec<usize> = self.col_rows[s].clone();
        for q in rows {
            if !self.row_alive[q] {
                continue;
            }
            let (lo_q, up_q) = (self.lo[q], self.up[q]);
            let (lks, uks) = self.eff_bounds(q, s);
            self.row_agg_at_epoch(q);
            let agg = self.row_agg[q].as_ref().expect("built above");
            let len = self.rows[q].0.len();
            if agg.pos.len() != len {
                return None; // a duplicate column: the exact test reads first entries
            }
            let Some(&pq) = agg.pos.get(&s) else {
                continue;
            };
            let aq = self.rows[q].1[pq];
            if aq.abs() <= SMALL_MATRIX_VALUE || aq.abs() <= NOISE_REL * agg.maxabs {
                continue;
            }
            let (lo_s, hi_s) = if aq > 0.0 {
                (aq * lks, aq * uks)
            } else {
                (aq * uks, aq * lks)
            };
            let (mut rmin, mut nmin) = (agg.smin, agg.nmin);
            if lo_s.is_finite() {
                rmin -= lo_s;
            } else {
                nmin -= 1;
            }
            let (mut rmax, mut nmax) = (agg.smax, agg.nmax);
            if hi_s.is_finite() {
                rmax -= hi_s;
            } else {
                nmax -= 1;
            }
            let err = (len as f64 + 2.0) * eps * (agg.abs + rmin.abs() + rmax.abs());
            if !(rmin.is_finite() && rmax.is_finite() && err.is_finite()) {
                return None;
            }
            // Implied interval of aq x_s: [lo_q - rmax, up_q - rmin], each end +- err
            // (plus its own subtraction's rounding).
            let low = (lo_q.is_finite() && nmax == 0).then_some(lo_q - rmax);
            let high = (up_q.is_finite() && nmin == 0).then_some(up_q - rmin);
            let widen = |v: f64| err + 2.0 * eps * v.abs();
            let div = |v: f64, e: f64| -> (f64, f64) {
                let (a, b) = ((v - e) / aq, (v + e) / aq);
                let (a, b) = if a <= b { (a, b) } else { (b, a) };
                let slack = 2.0 * eps * a.abs().max(b.abs());
                (a - slack, b + slack)
            };
            // b1 (lower bound of x_s) and b2 (upper), as intervals; None = infinite.
            let (b1, b2) = if aq > 0.0 {
                (
                    low.map(|v| div(v, widen(v))),
                    high.map(|v| div(v, widen(v))),
                )
            } else {
                (
                    high.map(|v| div(v, widen(v))),
                    low.map(|v| div(v, widen(v))),
                )
            };
            if let Some((a, b)) = b1 {
                if a.is_nan() || b.is_nan() {
                    return None;
                }
                il_lo = il_lo.max(a);
                il_hi = il_hi.max(b);
            }
            if let Some((a, b)) = b2 {
                if a.is_nan() || b.is_nan() {
                    return None;
                }
                iu_lo = iu_lo.min(a);
                iu_hi = iu_hi.min(b);
            }
        }
        let tl = self.tol(self.l[s]);
        let tu = self.tol(self.u[s]);
        // Rejected: il < l - tl (lower side) or iu > u + tu (upper side).
        let low_side = if self.l[s].is_finite() {
            let t = self.l[s] - tl;
            if il_hi < t {
                Some(true)
            } else if il_lo >= t {
                Some(false)
            } else {
                None
            }
        } else {
            Some(false)
        };
        let up_side = if self.u[s].is_finite() {
            let t = self.u[s] + tu;
            if iu_lo > t {
                Some(true)
            } else if iu_hi <= t {
                Some(false)
            } else {
                None
            }
        } else {
            Some(false)
        };
        match (low_side, up_side) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        }
    }

    /// [`Self::implied_integral`] for the aggregator, answered from
    /// `implied_integral_seen` when nothing changed since it was computed (and
    /// `cache_implied_free` is on; the cache test runs presolve with it off).
    fn implied_integral_at_epoch(&mut self, s: usize) -> bool {
        if self.cache_implied_free {
            let (e, v) = self.implied_integral_seen[s];
            if e == self.epoch {
                self.stats.implied_integral_cached += 1;
                #[cfg(test)]
                assert_eq!(
                    v,
                    self.implied_integral(s),
                    "stale implied-integral cache: {s}"
                );
                return v;
            }
        }
        let v = self.implied_integral(s);
        self.implied_integral_seen[s] = (self.epoch, v);
        v
    }

    fn implied_integral(&self, s: usize) -> bool {
        self.implied_integral_by(s, |_| true)
    }

    /// The same, by the rows that `may` hold.
    fn implied_integral_by(&self, s: usize, may: impl Fn(usize) -> bool) -> bool {
        let integral = |v: f64| (v - v.round()).abs() <= 1e-12 * v.abs().max(1.0);
        self.col_rows[s].iter().any(|&q| {
            if !self.row_alive[q] || self.lo[q] != self.up[q] || !may(q) {
                return false;
            }
            let (qi, qv) = &self.rows[q];
            let Some(pq) = qi.iter().position(|&k| k == s) else {
                return false;
            };
            let a = qv[pq];
            // A noise coefficient (`is_noise`) makes `rhs / a` and every `v / a` huge, and
            // every float above 2^53 is "integral": the row `1e-17 x_s + y = 1` would mark
            // a continuous `x_s` integer and round its bounds (#2362 sweep).
            // Cheapest first, same conjunction: `is_noise` sums the whole row, while the
            // integrality scan usually stops at the row's first continuous column. On
            // blp-ic98 the aggregator asked this ~41k times over ~1,900-entry equality
            // rows, 1.3 s of 2.2 s of presolve (measured 2026-12-03).
            integral(self.up[q] / a)
                && qi
                    .iter()
                    .zip(qv)
                    .all(|(&k, &v)| k == s || (self.is_int[k] && integral(v / a)))
                && !self.is_noise(q, a)
        })
    }

    /// Bound propagation over the rows (HiGHS presolve's activity-based bound
    /// tightening): integer columns get their bounds tightened (rounded with HiGHS's
    /// `1e-6` integrality slack, so only points violating a row are removed); continuous
    /// columns record implied bounds in `impl_l/impl_u` and keep their bounds (but see
    /// [`Self::exact`]).
    fn propagate(&mut self) -> bool {
        const INT_SLACK: f64 = 1e-6;
        let mut changed = false;
        for j in 0..self.n {
            self.impl_l[j] = (-INF, usize::MAX);
            self.impl_u[j] = (INF, usize::MAX);
        }
        for r in 0..self.rows.len() {
            // Between rows: each bound found so far holds without the rest.
            if r % 64 == 0 && self.out_of_time() {
                break;
            }
            if !self.row_alive[r] || self.rows[r].0.len() < 2 {
                continue;
            }
            let (mn, nmn, mx, nmx) = self.activity(r);
            if nmn > 1 && nmx > 1 {
                continue;
            }
            let noise = self.noise_floor(r);
            let (lo, up) = (self.lo[r], self.up[r]);
            let (ri, rv) = self.rows[r].clone();
            // Round-off of the activity sums and of the residual subtraction (#2754):
            // `65536 (-2^38) - 1` sums to `-2^54`, the residual of `-u` then reads 0
            // instead of -1 and `t <= 65535/65536` rounded the optimum `t = 1` away.
            // Each finite sum is within `g * sum |terms|` of its exact value; the
            // implied bounds below are widened outward by that before any rounding.
            let (mut smn, mut smx) = (0.0f64, 0.0f64);
            for (&k, &b) in ri.iter().zip(&rv) {
                let (p, q) = ((b * self.l[k]).abs(), (b * self.u[k]).abs());
                if p.is_finite() {
                    smn += p;
                    smx += p;
                }
                if q.is_finite() {
                    smn += q;
                    smx += q;
                }
            }
            let g = 4.0 * f64::EPSILON * (ri.len() as f64 + 4.0);
            for (&j, &a) in ri.iter().zip(&rv) {
                if a.abs() < 1e-9 || a.abs() <= noise || !self.col_alive[j] {
                    continue;
                }
                let (lj, uj) = (self.l[j], self.u[j]);
                let (cmin, cmax) = if a > 0.0 {
                    (a * lj, a * uj)
                } else {
                    (a * uj, a * lj)
                };
                // Residual activity ranges without column j.
                let rmin = if cmin.is_finite() {
                    if nmn == 0 {
                        Some(mn - cmin)
                    } else {
                        None
                    }
                } else if nmn == 1 {
                    Some(mn)
                } else {
                    None
                };
                let rmax = if cmax.is_finite() {
                    if nmx == 0 {
                        Some(mx - cmax)
                    } else {
                        None
                    }
                } else if nmx == 1 {
                    Some(mx)
                } else {
                    None
                };
                // a x_j <= up - rmin and a x_j >= lo - rmax.
                let hi_ax = match rmin {
                    Some(v) if up.is_finite() => up - v,
                    _ => INF,
                };
                let lo_ax = match rmax {
                    Some(v) if lo.is_finite() => lo - v,
                    _ => -INF,
                };
                // Outward error of `hi_ax` / `lo_ax` (sums, subtraction) in row units.
                let e_hi = g * (smn + up.abs()) + f64::EPSILON * hi_ax.abs();
                let e_lo = g * (smx + lo.abs()) + f64::EPSILON * lo_ax.abs();
                let (hi_ax, lo_ax) = (hi_ax + e_hi, lo_ax - e_lo);
                let (bl, bu) = if a > 0.0 {
                    (lo_ax / a, hi_ax / a)
                } else {
                    (hi_ax / a, lo_ax / a)
                };
                let bl = if bl.is_nan() {
                    -INF
                } else {
                    bl - 2.0 * f64::EPSILON * bl.abs()
                };
                let bu = if bu.is_nan() {
                    INF
                } else {
                    bu + 2.0 * f64::EPSILON * bu.abs()
                };
                // An integer column through `|a| < 1`: the row tolerance in column
                // units, as `singleton_row` does (#2498). Without it a coefficient left
                // at `e + 2^-34` by a doubleton substitution (`e = 2^-16`) made
                // `e t + z <= e` read `t <= 0.99999619` and floored the optimum `t = 1`
                // away (#2756); the point violates the substituted row by `6e-11`.
                let (bl, bu) = if self.is_int[j] && a.abs() < 1.0 {
                    let w = self.mip_feastol / a.abs() - self.mip_feastol;
                    (bl - w, bu + w)
                } else {
                    (bl, bu)
                };
                if self.is_int[j] {
                    let nl = if bl.is_finite() {
                        (bl - INT_SLACK * (1.0 + bl.abs())).ceil()
                    } else {
                        -INF
                    };
                    let nu = if bu.is_finite() {
                        (bu + INT_SLACK * (1.0 + bu.abs())).floor()
                    } else {
                        INF
                    };
                    // Integral steps only; huge implied values are left alone.
                    let tl = nl > self.l[j] && nl.abs() < 1e9;
                    let tu = nu < self.u[j] && nu.abs() < 1e9;
                    if tl || tu {
                        self.tighten(
                            j,
                            if tl { nl } else { self.l[j] },
                            if tu { nu } else { self.u[j] },
                        );
                        self.stats.propagated += 1;
                        changed = true;
                        if self.infeasible {
                            return false;
                        }
                    }
                } else if !self.exact {
                    if bl > self.impl_l[j].0 {
                        self.impl_l[j] = (bl, r);
                    }
                    if bu < self.impl_u[j].0 {
                        self.impl_u[j] = (bu, r);
                    }
                }
            }
        }
        changed
    }

    /// Residual activity range of row `r` without column `col`, with column `fixed.0`
    /// (if present in the row) counted at the value `fixed.1`. `None` for an infinite
    /// side.
    fn residual(
        &self,
        r: usize,
        col: usize,
        fixed: Option<(usize, f64)>,
    ) -> (Option<f64>, Option<f64>) {
        let (mut mn, mut mx) = (Some(0.0f64), Some(0.0f64));
        for (&k, &a) in self.rows[r].0.iter().zip(&self.rows[r].1) {
            if k == col {
                continue;
            }
            let (lk, uk) = match fixed {
                Some((f, v)) if f == k => (v, v),
                _ => (self.l[k], self.u[k]),
            };
            let (cmin, cmax) = if a > 0.0 {
                (a * lk, a * uk)
            } else {
                (a * uk, a * lk)
            };
            mn = mn.and_then(|s| {
                if cmin.is_finite() {
                    Some(s + cmin)
                } else {
                    None
                }
            });
            mx = mx.and_then(|s| {
                if cmax.is_finite() {
                    Some(s + cmax)
                } else {
                    None
                }
            });
        }
        (mn, mx)
    }

    /// Whether `x_col = v` satisfies every alive row of `col` (with `fixed` substituted)
    /// whatever the other columns are: the residual taken at its least favourable end,
    /// with a margin bounding the floating-point error of the sums, so a `true` is a
    /// proof and not a rounding artifact. (#2758)
    ///
    /// Every alive row is checked, noise coefficients included, although
    /// [`Self::col_range`] skips those when it computes `w`: a noise coefficient is
    /// small relative to its row, not in effect, and the move it multiplies can be
    /// large (`1e-10` times a raise of `1e9` moves the row by 0.1). The worst a noise
    /// row can do here is refuse the tightening (PR #2765 review).
    fn worst_move_safe(&self, col: usize, v: f64, fixed: Option<(usize, f64)>) -> bool {
        if !v.is_finite() {
            return false;
        }
        for &r in &self.col_rows[col] {
            if !self.row_alive[r] {
                continue;
            }
            let Some(p) = self.rows[r].0.iter().position(|&k| k == col) else {
                continue;
            };
            let a = self.rows[r].1[p];
            let (rmin, rmax) = self.residual(r, col, fixed);
            // Magnitude of every term entering the sums, for the round-off margin.
            let mut mag = (a * v).abs();
            for (&k, &b) in self.rows[r].0.iter().zip(&self.rows[r].1) {
                if k == col {
                    continue;
                }
                let (lk, uk) = match fixed {
                    Some((f, x)) if f == k => (x, x),
                    _ => (self.l[k], self.u[k]),
                };
                mag += (b * lk).abs().max((b * uk).abs());
            }
            let n = self.rows[r].0.len() as f64 + 2.0;
            let eps = 4.0 * f64::EPSILON * n;
            if self.up[r].is_finite() {
                let Some(mx) = rmax else { return false };
                let act = a * v + mx;
                if act + eps * (mag + self.up[r].abs()) > self.up[r] {
                    return false;
                }
            }
            if self.lo[r].is_finite() {
                let Some(mn) = rmin else { return false };
                let act = a * v + mn;
                if act - eps * (mag + self.lo[r].abs()) < self.lo[r] {
                    return false;
                }
            }
        }
        true
    }

    /// Bounds on `x_col` from its rows with `fixed` substituted. `worst = false`: the
    /// implied range (every feasible point lies in it). `worst = true`: the range in
    /// which every row holds whatever the other columns are (residual taken at its
    /// least favourable end).
    fn col_range(&self, col: usize, fixed: Option<(usize, f64)>, worst: bool) -> (f64, f64) {
        let (mut lo, mut hi) = (-INF, INF);
        for &r in &self.col_rows[col] {
            if !self.row_alive[r] {
                continue;
            }
            let Some(p) = self.rows[r].0.iter().position(|&k| k == col) else {
                continue;
            };
            let a = self.rows[r].1[p];
            if !worst && self.is_noise(r, a) {
                // No bound through a noise coefficient (`is_noise`). The worst-case range
                // keeps the row: without it the move looks unlimited, an infinite range
                // skips `worst_move_safe`, and the optimum is fixed away
                // (`-1.9x + 8y - 7z`, `4000000002x - 4000000003y + 4z <= 2`: `z` went to
                // 1 and 1.0 was certified, the optimum is 0; found by #2793's fuzzing).
                continue;
            }
            let (rmin, rmax) = self.residual(r, col, fixed);
            // a x <= up - (rmin | rmax), a x >= lo - (rmax | rmin).
            let (ru, rl) = if worst { (rmax, rmin) } else { (rmin, rmax) };
            let ax_hi = match ru {
                Some(v) if self.up[r].is_finite() => self.up[r] - v,
                _ if self.up[r].is_finite() && worst => -INF,
                _ => INF,
            };
            let ax_lo = match rl {
                Some(v) if self.lo[r].is_finite() => self.lo[r] - v,
                _ if self.lo[r].is_finite() && worst => INF,
                _ => -INF,
            };
            let (bl, bu) = if a > 0.0 {
                (ax_lo / a, ax_hi / a)
            } else {
                (ax_hi / a, ax_lo / a)
            };
            if !bl.is_nan() {
                lo = lo.max(bl);
            }
            if !bu.is_nan() {
                hi = hi.min(bu);
            }
        }
        (lo, hi)
    }

    /// The row sums and column entries for [`Self::within_rows`], or `None` when no row is
    /// long enough for a scan of it to matter.
    fn row_sums(&self) -> Option<(DomAct, DomIndex)> {
        // Lower in tests, where every answer of `within_rows` is held against the scan.
        const LONG: usize = if cfg!(test) { 3 } else { 100 };
        let long = |r: usize| self.row_alive[r] && self.rows[r].0.len() > LONG;
        ((0..self.rows.len()).any(long)).then(|| (DomAct::new(self), DomIndex::new(self)))
    }

    /// Whether the rows alone keep `x_k` above its lower bound and below its upper one, as
    /// `col_range(k, None, false)` tells; an infinite bound is kept.
    ///
    /// `col_range` scans the rows of `k`, which for every column of a row of 30,000 took 3.5 s
    /// of a presolve. The row sums, taken when the pass began and good while it changes no
    /// bound of a column, settle all but the cases within their rounding error.
    fn within_rows(&self, sums: &Option<(DomAct, DomIndex)>, k: usize) -> (bool, bool) {
        let (l, u) = (self.l[k], self.u[k]);
        let exact = || {
            let (il, iu) = self.col_range(k, None, false);
            (l == -INF || il >= l, u == INF || iu <= u)
        };
        let Some((act, idx)) = sums else {
            return exact();
        };
        // `fcoef` is NaN between uses: no column is taken as fixed.
        let Some(((il, iu), _, e)) = self.col_range_approx_rows(act, idx, k, k, 0.0) else {
            return exact();
        };
        let (kept_l, kept_u) = (l == -INF || il - e >= l, u == INF || iu + e <= u);
        if (kept_l || il + e < l) && (kept_u || iu - e > u) {
            debug_assert_eq!((kept_l, kept_u), exact(), "column {k} in its rows");
            #[cfg(test)]
            WITHIN_ROWS_BY_SUM.with(|c| c.set(c.get() + 1));
            return (kept_l, kept_u);
        }
        exact()
    }

    /// `col_range(c, None, false)`, read from `dom_range_cache` when a
    /// [`Self::dominated_pairs`] pass has it armed (non-empty), computed otherwise.
    fn col_range_cached(&self, c: usize) -> (f64, f64) {
        if let Some(Some(r)) = self.dom_range_cache.borrow().get(c) {
            // Debug builds (every `cargo test`) check the invalidation: a hit must equal
            // a fresh scan, bit for bit.
            debug_assert!({
                let f = self.col_range(c, None, false);
                f.0.to_bits() == r.0.to_bits() && f.1.to_bits() == r.1.to_bits()
            });
            #[cfg(test)]
            DOM_CACHE_HITS.with(|h| h.set(h.get() + 1));
            return *r;
        }
        let r = self.col_range(c, None, false);
        if let Some(slot) = self.dom_range_cache.borrow_mut().get_mut(c) {
            *slot = Some(r);
        }
        r
    }

    /// The range a domination between `j` and `k` can move weight over: the larger
    /// span of the two, each read from its declared bounds tightened by its row-implied
    /// bounds (valid for every feasible point; later reductions only shrink the set).
    /// Infinite when either column can move without bound.
    fn dom_range(&self, j: usize, k: usize) -> f64 {
        let span = |c: usize| self.u[c].min(self.impl_u[c].0) - self.l[c].max(self.impl_l[c].0);
        span(j).max(span(k))
    }

    /// The cost tolerance of a domination between `j` and `k`. Moving `delta` from `k`
    /// to `j` on a wrongly accepted domination costs up to the tolerance times `delta`,
    /// which [`Self::dom_range`] bounds, so the absolute `DomIndex::EPS` is divided by
    /// it: the loss stays within `EPS`, and an unbounded column gets an exact test.
    /// Unscaled, `min 1e-9 x_j` over `x_j + x_k >= 1e9` (both in `[0, inf)`) read
    /// `1e-9 <= 0 + 1e-9` as a domination, fixed `x_k` at 0 and lost 1 of objective
    /// (review of #2220; `a_tiny_cost_difference_on_wide_columns_is_not_a_domination`).
    fn dom_cost_tol(range: f64) -> f64 {
        if range.is_finite() {
            DomIndex::EPS / range.max(1.0)
        } else {
            0.0
        }
    }

    /// `col_range(col, Some((f, v)), false)` and `(.., true)` from the row activity
    /// sums, with a radius `err` such that each exact value lies within `err` of the
    /// returned one: `((il, iu), (wl, wu), err)`. `None` when no such radius is
    /// available (a repeated column, a non-finite sum or radius), and the caller then
    /// defers to the exact computation.
    ///
    /// The exact residual is a left-to-right sum of the row's other terms; this one is
    /// the row's sum less `col`'s term and `f`'s, plus `f`'s at `v`. Both are within
    /// `gamma_(len+3) S` of the true value (`S`: the sum of the terms' magnitudes), the
    /// side subtraction adds one rounding of at most `u (|side| + S)` to each, and the
    /// division one relative rounding. `4 (len + 8) u (S + |lo| + |up|) / |a|` bounds
    /// the difference with a factor of two to spare.
    #[allow(clippy::type_complexity)]
    fn col_range_approx(
        &self,
        act: &mut DomAct,
        idx: &DomIndex,
        col: usize,
        f: usize,
        v: f64,
    ) -> Option<((f64, f64), (f64, f64), f64)> {
        for &(r, a) in &idx.colvals[f] {
            act.fcoef[r] = a;
        }
        let out = self.col_range_approx_rows(act, idx, col, f, v);
        for &(r, _) in &idx.colvals[f] {
            act.fcoef[r] = f64::NAN;
        }
        out
    }

    #[allow(clippy::type_complexity)]
    fn col_range_approx_rows(
        &self,
        act: &DomAct,
        idx: &DomIndex,
        col: usize,
        f: usize,
        v: f64,
    ) -> Option<((f64, f64), (f64, f64), f64)> {
        let (mut il, mut iu, mut wl, mut wu) = (-INF, INF, -INF, INF);
        let mut err = 0.0f64;
        for &(r, a) in &idx.colvals[col] {
            if !self.row_alive[r] {
                continue;
            }
            if act.dup[r] {
                return None;
            }
            // `Work::is_noise`, on the row maximum cached at the pass start (the pass
            // changes no coefficient).
            if a.abs() <= SMALL_MATRIX_VALUE || a.abs() <= NOISE_REL * act.amax[r] {
                continue;
            }
            let (mut smn, mut smx) = (act.mn[r], act.mx[r]);
            let (mut nmn, mut nmx) = (i64::from(act.mn_inf[r]), i64::from(act.mx_inf[r]));
            let mut scale = act.abs[r];
            let mut take = |cmin: f64, cmax: f64, sign: f64| {
                if cmin.is_finite() {
                    smn += sign * cmin;
                } else {
                    nmn += sign as i64;
                }
                if cmax.is_finite() {
                    smx += sign * cmax;
                } else {
                    nmx += sign as i64;
                }
            };
            let (cmin, cmax) = DomAct::contrib(a, self.l[col], self.u[col]);
            take(cmin, cmax, -1.0);
            let af = act.fcoef[r];
            if !af.is_nan() {
                let (cmin, cmax) = DomAct::contrib(af, self.l[f], self.u[f]);
                take(cmin, cmax, -1.0);
                // `residual` substitutes `(v, v)`: both contributions are `af v`.
                let t = af * v;
                take(t, t, 1.0);
                scale += t.abs();
            }
            let rmin = if nmn == 0 { Some(smn) } else { None };
            let rmax = if nmx == 0 { Some(smx) } else { None };
            let (lo_r, up_r) = (self.lo[r], self.up[r]);
            let side = (if lo_r.is_finite() { lo_r.abs() } else { 0.0 })
                + (if up_r.is_finite() { up_r.abs() } else { 0.0 });
            let len = self.rows[r].0.len() as f64;
            let e = if act.whole[r] {
                0.0
            } else {
                4.0 * (len + 8.0) * f64::EPSILON * (scale + side) / a.abs()
            };
            if !(smn.is_finite() && smx.is_finite() && e.is_finite()) {
                return None;
            }
            err = err.max(e);
            // The per-row step of `col_range`, for `worst = false` then `true`.
            for (worst, lo, hi) in [(false, &mut il, &mut iu), (true, &mut wl, &mut wu)] {
                let (ru, rl) = if worst { (rmax, rmin) } else { (rmin, rmax) };
                let ax_hi = match ru {
                    Some(v) if up_r.is_finite() => up_r - v,
                    _ if up_r.is_finite() && worst => -INF,
                    _ => INF,
                };
                let ax_lo = match rl {
                    Some(v) if lo_r.is_finite() => lo_r - v,
                    _ if lo_r.is_finite() && worst => INF,
                    _ => -INF,
                };
                let (bl, bu) = if a > 0.0 {
                    (ax_lo / a, ax_hi / a)
                } else {
                    (ax_hi / a, ax_lo / a)
                };
                if !bl.is_nan() {
                    *lo = lo.max(bl);
                }
                if !bu.is_nan() {
                    *hi = hi.min(bu);
                }
            }
        }
        Some(((il, iu), (wl, wu), err))
    }

    /// Whether [`Self::worst_move_safe`] is sure to refuse to move `x_col` to `v`. With
    /// `f = Some(x)` the other column is fixed at `x`, its coefficients in `act.fcoef`; with
    /// `None` the answer holds for every other column, fixed at any finite bound, and for
    /// rows that its domination has relaxed. `false` when unsure.
    ///
    /// That test keeps a margin of `4 (len + 2) eps` times the magnitude of the row for the
    /// error of its sums, so a move that a row allows with nothing to spare (`x_k` to 0 in
    /// `sum x >= 1` with `x_j = 1`) is refused, after a scan of the row. In a long row that
    /// was the outcome of every pair: `min sum x` over `sum x >= 1` with 1,001 binaries spent
    /// any time limit here (#2610). The sums differ from the scan's by at most `(len + 4) eps`
    /// times the magnitude; twice that is allowed here, which the margin still covers.
    fn worst_move_refused(
        &self,
        act: &DomAct,
        idx: &DomIndex,
        col: usize,
        v: f64,
        f: Option<(usize, f64)>,
    ) -> bool {
        idx.colvals[col].iter().any(|&(r, a)| {
            if !self.row_alive[r] || act.dup[r] || !act.mag[r].is_finite() {
                return false;
            }
            let term = |a: f64, c: usize| {
                let (cmin, cmax) = DomAct::contrib(a, self.l[c], self.u[c]);
                (cmin, cmax, cmin.abs().max(cmax.abs()))
            };
            let av = a * v;
            let (cmin, cmax, own) = term(a, col);
            // The ends of the activity of the others nearest to allowing the move, the least
            // magnitude they can have, and the most that entered a sum.
            let (mut mn, mut mx) = (act.mn[r] - cmin, act.mx[r] - cmax);
            let mut mag = act.mag[r] - own;
            let mut most = act.mag[r] + av.abs();
            match f {
                Some((f, x)) => {
                    let af = act.fcoef[r];
                    if !af.is_nan() {
                        let (cmin, cmax, m) = term(af, f);
                        let t = af * x;
                        mn += t - cmin;
                        mx += t - cmax;
                        mag += t.abs() - m;
                        most += t.abs();
                    }
                }
                None => {
                    mn += act.swing[r];
                    mx -= act.swing[r];
                    mag -= act.top[r];
                    most += 2.0 * act.top[r];
                }
            }
            let len = self.rows[r].0.len() as f64;
            let err = 2.0 * (len + 8.0) * f64::EPSILON * most;
            let mag = av.abs() + (mag - err).max(0.0);
            let refused = |act_v: f64, side: f64| {
                let margin = 4.0 * f64::EPSILON * (len + 2.0) * (mag + side.abs());
                let out = if f.is_none() && self.lo[r] != self.up[r] && act.relaxable(self, r) {
                    2.0 * DOM_RELAX_BUDGET * (1.0 + side.abs())
                } else {
                    0.0
                };
                act_v + margin - err > side + out
            };
            (self.up[r].is_finite() && refused(av + mx, self.up[r]))
                || (self.lo[r].is_finite() && refused(-(av + mn), -self.lo[r]))
        })
    }

    /// The bound that [`Self::worst_move_safe`] can still let through when the worst case
    /// gives at most `w`, for an integer column `col` moved to its `s`-upper side: `w` rounded
    /// down (with a slack, toward applying), or less when that move is sure to be refused.
    /// `least` is a lower bound on what the scan finds for `w`.
    fn worst_move_bound(
        &self,
        act: &DomAct,
        idx: &DomIndex,
        (col, s): (usize, f64),
        (w, least): (f64, f64),
        f: Option<(usize, f64)>,
    ) -> f64 {
        if !self.is_int[col] || !w.is_finite() {
            return w;
        }
        let v = (w + DOM_INT_SLACK * (1.0 + w.abs())).floor();
        let refused = self.worst_move_refused(act, idx, col, s * v, f);
        debug_assert!(!(refused && f.is_some() && self.worst_move_safe(col, s * v, f)));
        if !refused {
            return v;
        }
        if least.floor() >= v {
            // The scan finds `v` and no other value.
            return -INF;
        }
        // The rounding of the scan decides between `v` and less.
        if f.is_some() {
            let seen = act.toss_ups.get();
            if seen > DOM_TOSS_UPS {
                return -INF;
            }
            let entries = idx.colvals[col].iter().map(|&(r, _)| self.rows[r].0.len());
            act.toss_ups.set(seen + entries.sum::<usize>());
        }
        v - 1.0
    }

    /// [`Self::worst_move_bound`] with column `f` fixed at `x`, for a worst case `w` within `e`
    /// of what the scan finds.
    fn worst_move_bound_with(
        &self,
        act: &mut DomAct,
        idx: &DomIndex,
        (col, s): (usize, f64),
        (w, e): (f64, f64),
        (f, x): (usize, f64),
    ) -> f64 {
        // `col_range_approx_rows` leaves out the rows where the coefficient is noise, and the
        // scan does not: it can then find less.
        let noise = |&(r, a): &(usize, f64)| {
            a.abs() <= SMALL_MATRIX_VALUE || a.abs() <= NOISE_REL * act.amax[r]
        };
        let least = if idx.colvals[col].iter().any(noise) {
            -INF
        } else {
            w - e
        };
        for &(r, a) in &idx.colvals[f] {
            act.fcoef[r] = a;
        }
        let out = self.worst_move_bound(act, idx, (col, s), (w + e, least), Some((f, x)));
        for &(r, _) in &idx.colvals[f] {
            act.fcoef[r] = f64::NAN;
        }
        out
    }

    /// Whether a domination by `sj x_j` can do no more than tighten a bound: its `sj`-upper
    /// bound is finite, not implied by the rows and in no clique, so it fixes no other column.
    /// `false` when unsure.
    ///
    /// Read from the row sums, with the radius of [`Self::col_range_approx`] taken toward
    /// implied: `col_range` would scan the rows of every column of a long row.
    fn dom_only_tightens(&self, act: &DomAct, idx: &DomIndex, j: usize, sj: f64) -> bool {
        let end = if sj > 0.0 { self.u[j] } else { self.l[j] };
        if !end.is_finite() {
            return false;
        }
        if !self.domcol_fix_on {
            return true;
        }
        // No column is fixed: `fcoef` is NaN throughout between uses, so `f` is not read.
        let Some(((il, iu), _, e)) = self.col_range_approx_rows(act, idx, j, j, 0.0) else {
            return false;
        };
        let implied = if sj > 0.0 {
            iu - e <= end
        } else {
            il + e >= end
        };
        let lit = crate::lp::highs_cutgen::clique::CliqueVar::new(j, u8::from(sj > 0.0));
        let binary = self.is_int[j] && self.l[j] == 0.0 && self.u[j] == 1.0;
        let cliques = self.probe_cliques.as_ref();
        !implied && !(binary && cliques.is_some_and(|(t, _)| t.num_cliques_of(lit) > 0))
    }

    /// Whether a domination can raise the lower bound of column `c`, and lower its upper
    /// one, for some other column of the pair. `false` means that
    /// [`Self::dom_tighten_possible`] is `false` on that side for all of them.
    ///
    /// The other column is fixed at a finite bound, which moves the ends of a row's
    /// activity by at most its [`DomAct::swing`], and the row's sides may have moved out by
    /// what [`DOM_RELAX_BUDGET`] leaves. Both, and the rounding error, are taken toward
    /// applying. Where the other column could be the only infinite term of a row the answer
    /// is `true`.
    fn dom_movable(&self, act: &DomAct, idx: &DomIndex, c: usize) -> [bool; 2] {
        let (mut il, mut iu, mut wl, mut wu) = (-INF, INF, -INF, INF);
        let mut out = 0.0f64;
        // By direction (down, up): whether the worst case is a whole number in every row that
        // limits it, whatever the other column is. The row that decides is then met with
        // nothing to spare, and `worst_move_safe` refuses.
        let mut fits = [self.is_int[c]; 2];
        for &(r, a) in &idx.colvals[c] {
            if !self.row_alive[r] {
                continue;
            }
            if act.dup[r] {
                return [true; 2];
            }
            // The magnitude without `c` and another column, which the margin is taken from.
            let own = self.l[c].abs().max(self.u[c].abs());
            let some = act.mag[r] > act.top[r] + own;
            for (down, side) in [(a > 0.0, self.lo[r]), (a < 0.0, self.up[r])] {
                if side.is_finite() {
                    fits[usize::from(!down)] &= a.abs() == 1.0
                        && act.whole[r]
                        && side.fract() == 0.0
                        && side.abs() < DomAct::EXACT
                        && (side != 0.0 || some)
                        && (self.lo[r] == self.up[r] || !act.relaxable(self, r));
                }
            }
            // As in `col_range_approx_rows`.
            if a.abs() <= SMALL_MATRIX_VALUE || a.abs() <= NOISE_REL * act.amax[r] {
                continue;
            }
            let (mut mn, mut mx) = (act.mn[r], act.mx[r]);
            let (mut nmn, mut nmx) = (act.mn_inf[r], act.mx_inf[r]);
            let (cmin, cmax) = DomAct::contrib(a, self.l[c], self.u[c]);
            if cmin.is_finite() {
                mn -= cmin;
            } else {
                nmn -= 1;
            }
            if cmax.is_finite() {
                mx -= cmax;
            } else {
                nmx -= 1;
            }
            if nmn == 1 || nmx == 1 {
                return [true; 2];
            }
            let (lo_r, up_r) = (self.lo[r], self.up[r]);
            let side = (if lo_r.is_finite() { lo_r.abs() } else { 0.0 })
                + (if up_r.is_finite() { up_r.abs() } else { 0.0 });
            let len = self.rows[r].0.len() as f64;
            // Twice the radius there, whose scale has one term more.
            let e = 8.0 * (len + 8.0) * f64::EPSILON * (2.0 * act.abs[r] + act.swing[r] + side);
            let moved = act.swing[r] + 2.0 * DOM_RELAX_BUDGET * (1.0 + side);
            let e = (e + moved) / a.abs();
            if !(mn.is_finite() && mx.is_finite() && e.is_finite()) {
                return [true; 2];
            }
            out = out.max(e);
            for (worst, lo, hi) in [(false, &mut il, &mut iu), (true, &mut wl, &mut wu)] {
                let ((ru, nu), (rl, nl)) = if worst {
                    ((mx, nmx), (mn, nmn))
                } else {
                    ((mn, nmn), (mx, nmx))
                };
                let open = if worst { -INF } else { INF };
                let ax_hi = match up_r.is_finite() {
                    true if nu == 0 => up_r - ru,
                    true => open,
                    false => INF,
                };
                let ax_lo = match lo_r.is_finite() {
                    true if nl == 0 => lo_r - rl,
                    true => -open,
                    false => -INF,
                };
                let (bl, bu) = if a > 0.0 {
                    (ax_lo / a, ax_hi / a)
                } else {
                    (ax_hi / a, ax_lo / a)
                };
                *lo = lo.max(bl);
                *hi = hi.min(bu);
            }
        }
        // The value the bound is taken to, as for `j` in `dom_tighten_possible`.
        let can = |s: f64, implied: f64, worst: f64, end: f64| {
            let mut nb = implied + out;
            if s * self.c[c] <= 0.0 && !(worst.is_finite() && fits[usize::from(s > 0.0)]) {
                let w = (worst + out, -INF);
                nb = nb.max(self.worst_move_bound(act, idx, (c, s), w, None));
            }
            self.side_bound(c, s, nb.min(end), DOM_INT_SLACK).is_some()
        };
        [can(1.0, il, wu, self.u[c]), can(-1.0, -iu, -wl, -self.l[c])]
    }

    /// Whether the domination tightening of `(j, sj)` over `(k, sk)` in
    /// `dominated_pairs_loop` can apply anything. Evaluated on the approximate ranges
    /// moved by `err` toward applying: the implied range shrunk, the worst-case range
    /// widened. Every step from a range to `side_bound` is monotone in that direction,
    /// so `false` means the exact computation applies nothing. `true` when unsure.
    fn dom_tighten_possible(
        &self,
        act: &mut DomAct,
        idx: &DomIndex,
        (j, sj, jstar): (usize, f64, f64),
        (k, sk, kstar): (usize, f64, f64),
    ) -> bool {
        const INT_SLACK: f64 = DOM_INT_SLACK;
        let possible = (|| {
            // Tighten j away from J.
            let ((il, iu), (wl, wu), e) = self.col_range_approx(act, idx, j, k, kstar)?;
            let mut nb = if sj > 0.0 { il + e } else { e - iu };
            if sj * self.c[j] <= 0.0 {
                let w = if sj > 0.0 { wu } else { -wl };
                let w = self.worst_move_bound_with(act, idx, (j, sj), (w, e), (k, kstar));
                if w > nb {
                    nb = w;
                }
            }
            let nb = nb.min(sj * jstar);
            if self.side_bound(j, sj, nb, INT_SLACK).is_some() {
                return None;
            }
            // Tighten k away from K. The exact step runs after j's, which changes only
            // `j`'s bounds: `k`'s range substitutes `j`, so it reads none of them.
            let ((il, iu), (wl, wu), e) = self.col_range_approx(act, idx, k, j, jstar)?;
            let mut nb = if sk > 0.0 { iu - e } else { -il - e };
            if sk * self.c[k] >= 0.0 {
                // Its `-sk`-upper side, as for `j`.
                let w = if sk > 0.0 { -wl } else { wu };
                let w = -self.worst_move_bound_with(act, idx, (k, -sk), (w, e), (j, jstar));
                if w < nb {
                    nb = w;
                }
            }
            let nb = nb.max(sk * kstar);
            if self.side_bound(k, -sk, -nb, INT_SLACK).is_some() {
                return None;
            }
            Some(())
        })()
        .is_none();
        // Debug builds (every `cargo test`) check the claim: a `false` must match the
        // exact computation applying nothing on either side.
        debug_assert!(
            possible || act.toss_ups.get() > DOM_TOSS_UPS || {
                let applies = |c: usize, s: f64, end: f64, other: (usize, f64)| {
                    let nb = self.dom_new_bound(c, s, end, other);
                    self.side_bound(c, s, nb, INT_SLACK).is_some()
                };
                !applies(j, sj, jstar, (k, kstar)) && !applies(k, -sk, kstar, (j, jstar))
            }
        );
        possible
    }

    /// A bound on the `delta` a domination's exchange moves: `delta` takes `x_j` to its
    /// `sj`-upper bound `J` or `x_k` to its `sk`-lower bound `K`, so it is at most
    /// `J` minus the least `sj x_j` and at most the largest `sk x_k` minus `K`. "Least"
    /// and "largest" read the declared bounds tightened by the bounds the *current* rows
    /// imply (`col_range`), never the cached `impl_l/impl_u`: a relaxation applied by an
    /// earlier domination can move a point outside a cached implied bound by
    /// `relax / |a|`, which is unbounded for a noise coefficient `a`. Widened by a
    /// relative 1e-9 for the round-off of `col_range`. Infinite when unbounded.
    fn dom_exchange_span(&self, j: usize, sj: f64, k: usize, sk: f64) -> f64 {
        let (jl, ju) = self.col_range_cached(j);
        let (kl, ku) = self.col_range_cached(k);
        let span_j = if sj > 0.0 {
            self.u[j] - self.l[j].max(jl)
        } else {
            self.u[j].min(ju) - self.l[j]
        };
        let span_k = if sk > 0.0 {
            self.u[k].min(ku) - self.l[k]
        } else {
            self.u[k] - self.l[k].max(kl)
        };
        let span = span_j.min(span_k).max(0.0);
        if span.is_nan() || span >= INF {
            return INF;
        }
        span * (1.0 + 1e-9) + 1e-12
    }

    /// Whether row `r` admits a domination with coefficients `alpha` (of `sj x_j`) and
    /// `beta` (of `sk x_k`); a near-miss is admitted by
    /// relaxing the row, which is pushed onto `relax` as `(r, up_add, lo_sub)`.
    ///
    /// Exact (`alpha <= beta` on a finite upper side, `alpha >= beta` on a finite lower
    /// one) needs no relaxation. A miss by `d` is the case that cannot be accepted as
    /// is: the exchange moves the row by up to `d * span`, which keeps the moved point
    /// within the driver's row acceptance tolerance but costs the objective the row's
    /// dual times `d * span`, and nothing bounds that dual. 60dfaccbd accepted such a
    /// miss outright and `min 1e-11 x_k - 2e6 z - b - w` over `x_j + x_k >= 1000`,
    /// `(1 + 5e-10) x_j + x_k + z <= 1000 + 5e-7`, `b + w <= 1.5` fixed `x_k = 0` and
    /// certified -1.5 against a true optimum of -2.49999999 (re-review of #2220;
    /// `a_near_miss_domination_relaxes_the_row_instead_of_cutting_the_optimum`).
    ///
    /// Here the side is moved out by `d * span` instead: every point of the problem
    /// before the step exchanges into a point of the relaxed problem with `x_j = J` or
    /// `x_k = K` and no larger objective, so the reduced problem is a relaxation of the
    /// one before and its bound stays valid. Admitted only when `d <= DomIndex::EPS`
    /// (the signature screen's tolerance), the span is finite, the row is not an
    /// equality (the rebuild keeps equalities exact), and the row's total relaxation
    /// stays within `DOM_RELAX_BUDGET * (1 + |side|)`, a tenth of the driver's
    /// `ROW_VERIFY_TOL`, so an incumbent of the reduced problem is still accepted on the
    /// original rows. Measured 2026-11-15: the exact test alone cost portfol_roundlot's
    /// OA masters their certificate (an equality row whose candidate pairs miss by one
    /// ulp; test_1263 optimal -> feasible at its limit), hence the round-off exemption
    /// and the relaxation below.
    #[allow(clippy::too_many_arguments)]
    fn dom_row_ok(
        &self,
        r: usize,
        alpha: f64,
        beta: f64,
        (j, sj, k, sk): (usize, f64, usize, f64),
        span: &mut DomSpan,
        relax: &mut Vec<(usize, f64, f64)>,
    ) -> bool {
        /// Coefficient differences up to this many ulps are round-off (see below).
        const DOM_ROUNDOFF_ULPS: f64 = 4.0;
        let d_up = if self.up[r].is_finite() {
            alpha - beta
        } else {
            0.0
        };
        let d_lo = if self.lo[r].is_finite() {
            beta - alpha
        } else {
            0.0
        };
        if d_up > DomIndex::EPS || d_lo > DomIndex::EPS {
            return false;
        }
        // A miss of a few ulps over a finite exchange is the coefficients' own round-off:
        // the row moves by at most a few ulps of the exchanged activity `|alpha| * span`,
        // the error its floating-point evaluation already makes. Taken as exact on every
        // row, equalities included (they cannot be relaxed). Measured 2026-11-15:
        // portfol_roundlot's OA masters carry an equality row (side 7.8e4) whose
        // candidate pairs miss by 2.2e-16 (1 ulp); refusing them left test_1263's OA
        // solve uncertified at 60 s (12 s before the re-review fix). The re-review
        // repro misses by 5e-10, relative, and is not round-off.
        let ulps = DOM_ROUNDOFF_ULPS * f64::EPSILON * alpha.abs().max(beta.abs());
        if d_up <= ulps && d_lo <= ulps {
            // Its finite-span requirement is checked once, when the pair is otherwise
            // accepted (`DomSpan::finite`).
            span.needed = true;
            return true;
        }
        if !span.finite(self, (j, sj, k, sk)) {
            return false;
        }
        let span = span.val.expect("computed by `finite`");
        if self.lo[r] == self.up[r] {
            return false;
        }
        let need = |d: f64| {
            if d > 0.0 {
                d * span * (1.0 + 1e-12) + f64::MIN_POSITIVE
            } else {
                0.0
            }
        };
        let (add_up, sub_lo) = (need(d_up), need(d_lo));
        let side = if add_up > 0.0 { self.up[r] } else { self.lo[r] };
        if self.row_relax[r] + add_up.max(sub_lo) > DOM_RELAX_BUDGET * (1.0 + side.abs()) {
            return false;
        }
        relax.push((r, add_up, sub_lo));
        true
    }

    /// Whether `sj x_j` dominates `sk x_k` (`sj, sk` in `{1, -1}`): no larger cost, and
    /// in every row a coefficient that moves each finite side no worse (equal on rows
    /// with both sides finite). Then some optimal solution has `x_j` at its `sj`-upper
    /// bound or `x_k` at its `sk`-lower bound: moving `delta` from `sk x_k` to `sj x_j`
    /// changes each row by `delta (alpha - beta)` on the safe side and the objective by
    /// `delta (sj c_j - sk c_k) <= 0`, and keeps integrality since both have the same
    /// type.
    /// [`Self::dominates`] on the [`DomIndex`] snapshot: the signature screen, then
    /// the same test over the alive rows holding `j` or `k`, with each coefficient
    /// read in O(1). Same answer for every pair (`dominates_index_matches_reference`).
    /// On `true`, `relax` holds the row relaxations the domination needs (see
    /// [`Self::dom_row_ok`]); the caller applies them before acting on it.
    fn dominates_indexed(
        &self,
        idx: &mut DomIndex,
        j: usize,
        sj: f64,
        k: usize,
        sk: f64,
        relax: &mut Vec<(usize, f64, f64)>,
    ) -> bool {
        relax.clear();
        // The signature test first: it is a few word operations and rejects most pairs.
        if !idx.may_dominate(j, sj, k, sk) {
            return false;
        }
        let range = self.dom_range(j, k);
        let mut span = DomSpan::default();
        if sj * self.c[j] > sk * self.c[k] + Self::dom_cost_tol(range) {
            return false;
        }
        // k's coefficients by row in the scratch, cleared on every exit.
        for &(r, a) in &idx.colvals[k] {
            idx.scratch[r] = a;
        }
        let mut ok = true;
        // Rows of j (every alive row holding j, with k's coefficient or 0).
        for &(r, aj) in &idx.colvals[j] {
            let alpha = sj * aj;
            let beta = sk * idx.scratch[r];
            if !self.dom_row_ok(r, alpha, beta, (j, sj, k, sk), &mut span, relax) {
                ok = false;
                break;
            }
        }
        for &(r, _) in &idx.colvals[k] {
            idx.scratch[r] = 0.0;
        }
        if !ok {
            return false;
        }
        // Rows of k without j: alpha = 0. Mark j's rows to skip them.
        for &(r, _) in &idx.colvals[j] {
            idx.scratch[r] = 1.0;
        }
        for &(r, ak) in &idx.colvals[k] {
            if idx.scratch[r] != 0.0 {
                continue;
            }
            let beta = sk * ak;
            if !self.dom_row_ok(r, 0.0, beta, (j, sj, k, sk), &mut span, relax) {
                ok = false;
                break;
            }
        }
        for &(r, _) in &idx.colvals[j] {
            idx.scratch[r] = 0.0;
        }
        ok && span.settle(self, (j, sj, k, sk))
    }

    /// The row-scanning test [`Self::dominates_indexed`] replaced, kept as its oracle.
    #[cfg(test)]
    fn dominates(
        &self,
        j: usize,
        sj: f64,
        k: usize,
        sk: f64,
        relax: &mut Vec<(usize, f64, f64)>,
    ) -> bool {
        relax.clear();
        let range = self.dom_range(j, k);
        let mut span = DomSpan::default();
        if sj * self.c[j] > sk * self.c[k] + Self::dom_cost_tol(range) {
            return false;
        }
        let entry = |c: usize, r: usize| -> f64 {
            self.rows[r]
                .0
                .iter()
                .position(|&q| q == c)
                .map_or(0.0, |p| self.rows[r].1[p])
        };
        for &(c, s) in &[(j, true), (k, false)] {
            for &r in &self.col_rows[c] {
                if !self.row_alive[r] {
                    continue;
                }
                // Rows holding both are checked once, from j's side.
                if !s && self.rows[r].0.contains(&j) {
                    continue;
                }
                let alpha = sj * entry(j, r);
                let beta = sk * entry(k, r);
                if !self.dom_row_ok(r, alpha, beta, (j, sj, k, sk), &mut span, relax) {
                    return false;
                }
            }
        }
        span.settle(self, (j, sj, k, sk))
    }

    /// Dominated columns, pairwise (Achterberg et al. 2020, section 6.4; Gamrath et
    /// al. 2015, Theorem 3, "predictive bound analysis"; HiGHS `dominatedColumns`).
    /// For `sj x_j` dominating `sk x_k`, with `J` the `sj`-upper bound of `x_j` and `K`
    /// the `sk`-lower bound of `x_k`, some optimal solution has `x_j = J` or `x_k = K`
    /// (see `dominates`). Hence, for every such solution:
    /// - `J` infinite: `x_k = K` (fixed);
    /// - `sj x_j >= min(sj J, implied lower of sj x_j given x_k = K)`;
    /// - `sk x_k <= max(sk K, implied upper of sk x_k given x_j = J)`;
    ///
    /// and one of them can be modified, keeping it optimal and of that form, to also have
    /// - if `sj c_j <= 0`: `sj x_j >= min(sj J, worst-case upper of sj x_j given x_k = K)`
    ///   (raising it there keeps every row whatever the others are);
    /// - if `sk c_k >= 0`: `sk x_k <= max(sk K, worst-case lower of sk x_k given x_j = J)`.
    ///
    /// Each step is argued on the current (already tightened) problem. As in HiGHS,
    /// bounds change only on integer columns (or when a column becomes fixed).
    /// Candidates `k` are drawn from `j`'s shortest row, as HiGHS does.
    fn dominated_pairs(&mut self) -> bool {
        // Column-major snapshot + signatures (see `DomIndex`). Measured 2026-11-15 on
        // neos-913984 (1,076 rows x 76,000 columns, rows up to 76k long): the
        // row-scanning test took 15.9 s of a 20 s budget and reduced nothing, which
        // left the root LP no time.
        let mut idx = DomIndex::new(self);
        let mut in_j: Vec<bool> = vec![false; self.rows.len()];
        let mut relax: Vec<(usize, f64, f64)> = Vec::new();
        // Armed for this pass; `dirty` marks a mutation since the last clear.
        *self.dom_range_cache.borrow_mut() = vec![None; self.n];
        let mut dirty = false;
        let changed = self.dominated_pairs_loop(&mut idx, &mut in_j, &mut relax, &mut dirty);
        self.dom_range_cache.borrow_mut().clear();
        changed
    }

    fn dominated_pairs_loop(
        &mut self,
        idx: &mut DomIndex,
        in_j: &mut [bool],
        relax: &mut Vec<(usize, f64, f64)>,
        dirty: &mut bool,
    ) -> bool {
        const INT_SLACK: f64 = DOM_INT_SLACK;
        let mut act = DomAct::new(self);
        let act = &mut act;
        let mut moves = DomMoves::new(self);
        let mut last = (0usize, 0usize);
        let mut changed = false;
        // Pairs looked at and row entries scanned for them since the clock was last read.
        const CLOCK_WORK: usize = 1 << 16;
        let mut work = 0usize;
        for j in 0..self.n {
            // Between columns every applied tightening is complete. This rule is the
            // one measured past a deadline: 28 s of one pass on n2seq36q (each column's
            // shortest row is long, and every column in it is tested).
            if j % 64 == 0 && self.out_of_time() {
                return changed;
            }
            if !self.col_alive[j] || self.l[j] == self.u[j] || self.locked[j] {
                continue;
            }
            // Shortest alive row of j, scanned in `col_rows` order as before; row
            // membership read off the snapshot instead of scanning the row.
            for &(r, _) in &idx.colvals[j] {
                in_j[r] = true;
            }
            let mut best: Option<usize> = None;
            for &r in &self.col_rows[j] {
                if self.row_alive[r]
                    && in_j[r]
                    && best.is_none_or(|b| self.rows[r].0.len() < self.rows[b].0.len())
                {
                    best = Some(r);
                }
            }
            for &(r, _) in &idx.colvals[j] {
                in_j[r] = false;
            }
            let Some(br) = best else { continue };
            // The pass changes no row's columns.
            let len = self.rows[br].0.len();
            // By the sign of `x_j`, whether only its own tightening or that of `x_k` can come
            // of a domination, and not one of the fixings below; `None` before the first look
            // and after a reduction.
            let mut quiet: Option<[bool; 2]> = None;
            let mut at = 0;
            while at < len {
                // Between pairs, too, every applied tightening is complete.
                if work > CLOCK_WORK {
                    work = 0;
                    if self.out_of_time() {
                        return changed;
                    }
                }
                work += 1;
                if *dirty {
                    // The previous kept reduction changed the bounds of its pair: no cached
                    // range survives it, and the activities of their rows are rebuilt.
                    self.dom_range_cache.borrow_mut().fill(None);
                    act.refresh_col(self, last.0);
                    act.refresh_col(self, last.1);
                    moves.epoch += 1;
                    quiet = None;
                    *dirty = false;
                }
                if !self.col_alive[j] || self.l[j] == self.u[j] {
                    break;
                }
                let still = *quiet.get_or_insert_with(|| {
                    [1.0, -1.0].map(|sj| {
                        !dom_gate_off()
                            && !moves.of(self, act, idx, j)[usize::from(sj < 0.0)]
                            && self.dom_only_tightens(act, idx, j, sj)
                    })
                });
                if still == [true; 2] {
                    at = moves.next(self, act, idx, br, at);
                    if at == len {
                        break;
                    }
                }
                let k = self.rows[br].0[at];
                at += 1;
                if k == j || !self.col_alive[k] || self.locked[k] {
                    continue;
                }
                // HiGHS `varsHaveSameType`: mixed pairs only for the fixing routes below.
                let mixed = self.is_int[j] != self.is_int[k];
                // HiGHS `checkDomination` rules out an integer column dominating a
                // continuous one: moving `x_k` to `K` is compensated by moving `x_j` the
                // same amount, which an integer `x_j` cannot do for a fractional move.
                // (Measured without it: `x0` integer with an implied upper bound fixed a
                // continuous `x5` at 0.5 and lost the optimum, -2 -> -1.)
                if mixed && (!self.domcol_fix_on || self.is_int[j]) {
                    continue;
                }
                for &(sj, sk) in &[(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    if *dirty {
                        // As above; what is left of this pair is looked at in full, and `j`
                        // anew at the next one.
                        self.dom_range_cache.borrow_mut().fill(None);
                        act.refresh_col(self, last.0);
                        act.refresh_col(self, last.1);
                        moves.epoch += 1;
                        quiet = None;
                        *dirty = false;
                    } else if quiet.is_some_and(|q| q[usize::from(sj < 0.0)])
                        && !moves.of(self, act, idx, k)[usize::from(sk > 0.0)]
                    {
                        #[cfg(test)]
                        DOM_MOVE_SKIPS.with(|c| c.set(c.get() + 1));
                        continue;
                    }
                    if !self.col_alive[k] || self.l[k] == self.u[k] || self.l[j] == self.u[j] {
                        break;
                    }
                    // HiGHS's filter `!boundImplied && !hasCliques && !sameVarType`.
                    let lit = |c: usize, up: bool| {
                        crate::lp::highs_cutgen::clique::CliqueVar::new(c, u8::from(up))
                    };
                    let binary = |w: &Self, c: usize| w.is_int[c] && w.l[c] == 0.0 && w.u[c] == 1.0;
                    let cliques_usable = self.domcol_fix_on
                        && binary(self, j)
                        && binary(self, k)
                        && self.probe_cliques.as_ref().is_some_and(|(t, rel)| {
                            *rel == self.stats.dominated_pairs_relaxed
                                && t.num_cliques_of(lit(j, sj > 0.0)) > 0
                                && t.num_cliques_of(lit(k, sk > 0.0)) > 0
                        });
                    let implied_pre = |w: &Self| {
                        w.domcol_fix_on && {
                            // Exact, where HiGHS allows `mip_feastol` (#2539 class): the
                            // fixing of `x_k` below assumes `x_j` may move past `J` freely,
                            // but `J` stays. Within the tolerance the move needs `x_j` up to
                            // 1e-6 past `J`, the optimum is lost, and the measured cost was
                            // 0.0 against an exactly feasible -0.005
                            // (`test_presolve_exact_fixings.py`, `domcol_implied_fix_fuzz_1663`).
                            let (il, iu) = w.col_range_cached(j);
                            if sj > 0.0 {
                                w.u[j].is_finite() && iu <= w.u[j]
                            } else {
                                w.l[j].is_finite() && il >= w.l[j]
                            }
                        }
                    };
                    if mixed && !cliques_usable && !implied_pre(self) {
                        continue;
                    }
                    if !self.dominates_indexed(idx, j, sj, k, sk, relax) {
                        continue;
                    }
                    let implied_pre = implied_pre(self);
                    // `dirty` is set where a reduction is kept, not here: every exit
                    // that keeps nothing runs `undo`, which restores the row sides
                    // exactly, so the cached ranges (and `act`) still hold.
                    // Relax first: every reduction below holds for the relaxed problem.
                    // Undone when nothing is reduced, so a domination left unused costs
                    // no slack.
                    // A relaxed row is rewritten past its shift
                    // (`Presolved::row_rewritten`): the reductions below hold for the
                    // relaxed side only, so the driver's rebuild keeps that side rather
                    // than intersect it with the original slack's bound. The relaxation
                    // is at most `DOM_RELAX_BUDGET` (a tenth of the driver's row
                    // tolerance), so the original side cut at most a tolerance-sized
                    // sliver; marking the row makes the rebuilt problem the one the
                    // reduction was proved on. Restored by `undo`.
                    #[allow(clippy::type_complexity)]
                    let saved: Vec<(usize, f64, f64, f64, bool)> = relax
                        .iter()
                        .map(|&(r, _, _)| {
                            (
                                r,
                                self.lo[r],
                                self.up[r],
                                self.row_relax[r],
                                self.row_rewritten[r],
                            )
                        })
                        .collect();
                    for &(r, add_up, sub_lo) in relax.iter() {
                        self.up[r] += add_up;
                        self.lo[r] -= sub_lo;
                        self.row_relax[r] += add_up.max(sub_lo);
                        self.row_rewritten[r] = true;
                    }
                    let undo = |w: &mut Self| {
                        for &(r, lo, up, rr, rw) in saved.iter().rev() {
                            w.lo[r] = lo;
                            w.up[r] = up;
                            w.row_relax[r] = rr;
                            w.row_rewritten[r] = rw;
                        }
                    };
                    let jstar = if sj > 0.0 { self.u[j] } else { self.l[j] };
                    let kstar = if sk > 0.0 { self.l[k] } else { self.u[k] };
                    if !jstar.is_finite() {
                        if kstar.is_finite() {
                            self.l[k] = kstar;
                            self.u[k] = kstar;
                            self.stats.dominated_pairs += 1;
                            changed = true;
                            *dirty = true;
                            last = (j, k);
                        } else {
                            undo(self);
                        }
                        continue;
                    }
                    if !kstar.is_finite() {
                        undo(self);
                        continue;
                    }
                    // HiGHS `checkCols`'s fixing case with a finite `J`: `J` implied by the
                    // rows (it can be dropped, the infinite case above) or `x_j = J` and
                    // `x_k != K` in a common clique (so `x_j = J` forces `x_k = K` too).
                    // Implied: read fresh, on the rows as relaxed for this pair. Clique:
                    // the table holds for the problem probing saw, so only while no row
                    // has been relaxed since (`probe_cliques`), this pair included.
                    if self.domcol_fix_on {
                        let implied = implied_pre && {
                            let (il, iu) = self.col_range(j, None, false);
                            if sj > 0.0 {
                                iu <= self.u[j]
                            } else {
                                il >= self.l[j]
                            }
                        };
                        let clique = !implied
                            && cliques_usable
                            && relax.is_empty()
                            && self.probe_cliques.as_mut().is_some_and(|(t, _)| {
                                t.have_common_clique(lit(j, sj > 0.0), lit(k, sk > 0.0))
                            });
                        if implied || clique {
                            self.l[k] = kstar;
                            self.u[k] = kstar;
                            self.stats.dominated_pairs += 1;
                            if implied {
                                self.stats.dominated_fixed_implied += 1;
                            } else {
                                self.stats.dominated_fixed_clique += 1;
                            }
                            changed = true;
                            *dirty = true;
                            last = (j, k);
                            continue;
                        }
                    }
                    if mixed {
                        undo(self);
                        continue;
                    }
                    // The pre-check (`DomAct`): when neither side can tighten, the
                    // exact computation below would apply nothing and `undo`; skip it.
                    if !dom_gate_off() {
                        let possible =
                            self.dom_tighten_possible(act, idx, (j, sj, jstar), (k, sk, kstar));
                        #[cfg(test)]
                        DOM_GATE_COUNTS.with(|g| {
                            let (s, p) = g.get();
                            g.set(if possible { (s, p + 1) } else { (s + 1, p) });
                        });
                        if !possible {
                            undo(self);
                            continue;
                        }
                    }
                    work += idx.colvals[j].len().max(1) * len;
                    // Tighten j away from J (its sj-lower side).
                    let nb = self.dom_new_bound(j, sj, jstar, (k, kstar));
                    let jfix = self.set_side_bound(j, sj, nb, INT_SLACK);
                    // Tighten k away from K (its sk-upper side).
                    let nb = self.dom_new_bound(k, -sk, kstar, (j, jstar));
                    let kfix = self.set_side_bound(k, -sk, nb, INT_SLACK);
                    if jfix || kfix {
                        self.stats.dominated_pairs += 1;
                        if !relax.is_empty() {
                            self.stats.dominated_pairs_relaxed += 1;
                        }
                        changed = true;
                        *dirty = true;
                        last = (j, k);
                    } else {
                        undo(self);
                    }
                    if self.infeasible {
                        return false;
                    }
                }
            }
        }
        changed
    }

    /// The value that `s x_c` (`s` in `{1, -1}`) can be raised to, at most `s end`, in the step
    /// of a domination that takes `x_c` away from the bound opposite to `end`, with the other
    /// column fixed at a bound: `other = (column, value)`.
    fn dom_new_bound(&self, c: usize, s: f64, end: f64, other: (usize, f64)) -> f64 {
        let (il, iu) = self.col_range(c, Some(other), false);
        let mut nb = if s > 0.0 { il } else { -iu };
        if s * self.c[c] <= 0.0 {
            let (wl, wu) = self.col_range(c, Some(other), true);
            let w = if s > 0.0 { wu } else { -wl };
            // For an integer column the integer at or below it, with no slack (#2758:
            // `floor(w + 1e-6 (1 + |w|))` took `w = 1 - 2^-19` to 1, a value the row forbids,
            // and fixed away the optimum), and only if every row is proven to hold there under
            // its worst residual, so round-off in `w` cannot claim a value the rows forbid.
            let w = if self.is_int[c] && w.is_finite() {
                let v = w.floor();
                if self.worst_move_safe(c, s * v, Some(other)) {
                    v
                } else {
                    -INF
                }
            } else {
                w
            };
            nb = nb.max(w);
        }
        nb.min(s * end)
    }

    /// `s x_j >= nb` (`s` in `{1, -1}`): applied to an integer column (rounded with the
    /// integrality slack), or to any column when it fixes it. Returns whether it applied.
    fn set_side_bound(&mut self, j: usize, s: f64, nb: f64, slack: f64) -> bool {
        match self.side_bound(j, s, nb, slack) {
            Some((lo, up)) => {
                self.tighten(j, lo, up);
                true
            }
            None => false,
        }
    }

    /// The bounds `set_side_bound` would pass to `tighten`, or `None` when it applies
    /// nothing. Monotone in `nb`: a larger `nb` applies whenever a smaller one does
    /// (`dom_tighten_possible` relies on it).
    fn side_bound(&self, j: usize, s: f64, nb: f64, slack: f64) -> Option<(f64, f64)> {
        if !nb.is_finite() {
            return None;
        }
        // In x space: s = 1 -> x >= nb; s = -1 -> x <= -nb.
        let (mut lo, mut up) = (self.l[j], self.u[j]);
        if s > 0.0 {
            let v = if self.is_int[j] {
                (nb - slack * (1.0 + nb.abs())).ceil()
            } else {
                nb
            };
            if v <= lo || !(self.is_int[j] || v >= up) {
                return None;
            }
            lo = v.min(up);
        } else {
            let v = if self.is_int[j] {
                (-nb + slack * (1.0 + nb.abs())).floor()
            } else {
                -nb
            };
            if v >= up || !(self.is_int[j] || v <= lo) {
                return None;
            }
            up = v.max(lo);
        }
        Some((lo, up))
    }

    /// Parallel columns (HiGHS `detectParallelRowsAndCols`, column part): when column
    /// `k` is `s` times column `j` and `c_k = s c_j`, only `x' = x_j + s x_k` matters, so
    /// `k` is removed and `j` carries `x'` with the summed bounds. Postsolve must split
    /// `x'` back inside the bounds, which is always possible when: both are continuous;
    /// `j` is continuous and `u_j - l_j >= |s|` (an interval of `x_k` of length `>= 1`);
    /// both are integer, `s` integral and `u_j - l_j >= |s| - 1`. The roles are swapped
    /// when that admits the pair. Unequal costs are a domination, left to
    /// `dominated_pairs`.
    #[allow(clippy::needless_range_loop)]
    fn parallel_cols(&mut self) -> bool {
        let mut groups: HashMap<Vec<(usize, i64)>, Vec<usize>> = HashMap::new();
        let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.n];
        for (r, (ri, rv)) in self.rows.iter().enumerate() {
            if !self.row_alive[r] {
                continue;
            }
            for (&j, &a) in ri.iter().zip(rv) {
                entries[j].push((r, a));
            }
        }
        for j in 0..self.n {
            if !self.col_alive[j] || entries[j].is_empty() || self.locked[j] {
                continue;
            }
            entries[j].sort_by_key(|e| e.0);
            let s0 = entries[j][0].1;
            let key: Vec<(usize, i64)> = entries[j]
                .iter()
                .map(|&(r, a)| (r, ((a / s0) * 1e9).round() as i64))
                .collect();
            groups.entry(key).or_default().push(j);
        }
        let mut changed = false;
        let mut keys: Vec<_> = groups.into_iter().filter(|g| g.1.len() > 1).collect();
        keys.sort_by_key(|g| g.1[0]);
        for (_, cols) in keys {
            let j0 = cols[0];
            for &k0 in &cols[1..] {
                if !self.col_alive[j0] || !self.col_alive[k0] {
                    continue;
                }
                let lam = entries[k0][0].1 / entries[j0][0].1;
                let exact = entries[j0].len() == entries[k0].len()
                    && entries[j0]
                        .iter()
                        .zip(&entries[k0])
                        .all(|(&(r0, a0), &(r1, a1))| {
                            r0 == r1 && (a1 - lam * a0).abs() <= 1e-12 * a1.abs().max(1.0)
                        });
                if !exact
                    || (self.c[k0] - lam * self.c[j0]).abs() > 1e-12 * self.c[k0].abs().max(1.0)
                {
                    continue;
                }
                // Choose which column carries x' (j) and which is split off (k).
                let admits = |w: &Work, j: usize, k: usize, s: f64| -> bool {
                    let width = w.u[j] - w.l[j];
                    match (w.is_int[j], w.is_int[k]) {
                        (false, false) => true,
                        (false, true) => width >= s.abs(),
                        (true, true) => (s - s.round()).abs() <= 1e-12 && width >= s.abs() - 1.0,
                        (true, false) => false,
                    }
                };
                let (j, k, s) = if admits(self, j0, k0, lam) {
                    (j0, k0, lam)
                } else if admits(self, k0, j0, 1.0 / lam) {
                    (k0, j0, 1.0 / lam)
                } else {
                    continue;
                };
                // The columns are only CLOSE to parallel (the test above has an absolute
                // floor, `max(|a1|, 1)`): merging drops `d_r = a_kr - s a_jr` from each row
                // and `d_c = c_k - s c_j` from the objective. The objective term would move
                // the reduced problem's bound (its objective is reported as is), so `d_c`
                // must be exactly zero. A row term is absorbed by widening an inequality by
                // its reach `|d_r| max(|l_k|, |u_k|)`; on an equality, or with no finite
                // reach, the columns are not merged. (Same class as `cancel_entry`.)
                if self.c[k] - s * self.c[j] != 0.0 {
                    continue;
                }
                let reach_k = self.l[k].abs().max(self.u[k].abs());
                let mut widen: Vec<(usize, f64)> = Vec::new();
                let mut refuse = false;
                for (&(r, aj), &(_, ak)) in entries[j].iter().zip(&entries[k]) {
                    let d = (ak - s * aj).abs();
                    if d == 0.0 {
                        continue;
                    }
                    if self.lo[r] == self.up[r] || !reach_k.is_finite() || reach_k >= INF {
                        refuse = true;
                        break;
                    }
                    widen.push((r, d * reach_k * (1.0 + 1e-12) + f64::MIN_POSITIVE));
                }
                if refuse {
                    continue;
                }
                // A widened row is rewritten past its shift (`Presolved::row_rewritten`):
                // its dropped term `d_r x_k` lives in the widening, which the driver's
                // rebuild must keep rather than intersect away with the original side.
                for (r, w) in widen {
                    if self.lo[r].is_finite() {
                        self.lo[r] -= w;
                    }
                    if self.up[r].is_finite() {
                        self.up[r] += w;
                    }
                    self.row_rewritten[r] = true;
                }
                self.ops.push(PostOp::Split {
                    j,
                    k,
                    s,
                    lj: self.l[j],
                    uj: self.u[j],
                    lk: self.l[k],
                    uk: self.u[k],
                    j_int: self.is_int[j],
                    k_int: self.is_int[k],
                });
                let (lo_k, up_k) = if s > 0.0 {
                    (s * self.l[k], s * self.u[k])
                } else {
                    (s * self.u[k], s * self.l[k])
                };
                let nl = self.l[j] + lo_k;
                let nu = self.u[j] + up_k;
                self.l[j] = if nl.is_nan() { -INF } else { nl };
                self.u[j] = if nu.is_nan() { INF } else { nu };
                // x' is integral only when both are.
                self.is_int[j] = self.is_int[j] && self.is_int[k];
                self.col_alive[k] = false;
                for &r in &self.col_rows[k] {
                    let (ri, rv) = &mut self.rows[r];
                    if let Some(p) = ri.iter().position(|&q| q == k) {
                        ri.swap_remove(p);
                        rv.swap_remove(p);
                    }
                }
                self.stats.parallel_cols += 1;
                changed = true;
            }
        }
        changed
    }

    /// Whether row `r` is redundant over the columns' bounds tightened by the implied
    /// bounds of continuous columns from *other* rows (HiGHS's row activity bounds over
    /// `implColLower/Upper` with source exclusion). A wrong drop could only relax the
    /// problem, which the postsolve check guards; `drop_sourced_by` keeps a dropped row
    /// from supporting any later decision.
    fn redundant_by_implied(&self, r: usize) -> bool {
        let (lo, up) = (self.lo[r], self.up[r]);
        let (mut mn, mut mx) = (0.0f64, 0.0f64);
        let mut used = false;
        for (&k, &a) in self.rows[r].0.iter().zip(&self.rows[r].1) {
            let lk = if self.impl_l[k].1 != r && self.impl_l[k].0 > self.l[k] {
                used = true;
                self.impl_l[k].0
            } else {
                self.l[k]
            };
            let uk = if self.impl_u[k].1 != r && self.impl_u[k].0 < self.u[k] {
                used = true;
                self.impl_u[k].0
            } else {
                self.u[k]
            };
            let (cmin, cmax) = if a > 0.0 {
                (a * lk, a * uk)
            } else {
                (a * uk, a * lk)
            };
            mn += cmin;
            mx += cmax;
        }
        if !used || mn.is_nan() || mx.is_nan() {
            return false;
        }
        let lo_ok = !lo.is_finite() || mn >= lo - self.tol(lo) * 1e-3;
        let up_ok = !up.is_finite() || mx <= up + self.tol(up) * 1e-3;
        lo_ok && up_ok
    }

    /// Forget the implied bounds row `r` was the source of (it is gone).
    fn drop_sourced_by(&mut self, r: usize) {
        for k in 0..self.n {
            if self.impl_l[k].1 == r {
                self.impl_l[k] = (-INF, usize::MAX);
            }
            if self.impl_u[k].1 == r {
                self.impl_u[k] = (INF, usize::MAX);
            }
        }
    }

    /// Row-dual bounds from the row sense alone (minimization, reduced cost
    /// `z = c - A^T y`): a `>=` row has `y >= 0`, a `<=` row `y <= 0`, a ranged or
    /// equality row a free `y`.
    fn sign_dual_bounds(&self, r: usize) -> (f64, f64) {
        match (self.lo[r].is_finite(), self.up[r].is_finite()) {
            (true, false) => (0.0, INF),
            (false, true) => (-INF, 0.0),
            _ => (-INF, INF),
        }
    }

    /// Dominated columns (HiGHS `detectDominatedCol`, strong and weak): bound the
    /// reduced cost `z_j = c_j - a_j^T y` over a box of row duals and fix `x_j` at the
    /// bound the sign of `z_j` points to.
    ///
    /// Why this is valid for a MILP. Take an optimal `x*`, fix the integer columns other
    /// than `j` at their `x*` values and move `x_j` by `delta` toward `l_j`; the remaining
    /// LP over the continuous columns has value function `v`, and LP duality gives
    /// `v(b - delta a_j) <= v(b) - delta min_{y in D} a_j^T y` over its dual region `D`
    /// (bounded in that direction means primal feasible). So the objective changes by at
    /// most `-delta (c_j - max_{y in D} a_j^T y)`, which is `<= 0` when the lower bound
    /// on `z_j` over a box containing `D` is `>= 0`. The box must therefore contain the
    /// dual region of the LP *without* column `j`:
    /// - row signs bound every `y`;
    /// - a continuous column `k != j` whose upper (lower) bound is infinite adds the dual
    ///   constraint `a_k^T y <= c_k` (`>= c_k`), from which a bound on one `y_i` follows
    ///   using only the sign bounds of the other rows (one step, so no derived bound
    ///   rests on a constraint of `j`);
    /// - integer columns contribute nothing (their duals are not constraints of the LP).
    ///
    /// Each derived bound records its source column; for `j` it falls back to the sign
    /// bound when the source is `j`, and fixing `j` drops the bounds it sourced.
    fn dominated_cols(&mut self) -> bool {
        let m = self.rows.len();
        // Best derived bound per row side, with its source column.
        let mut ylo = vec![(-INF, usize::MAX); m];
        let mut yup = vec![(INF, usize::MAX); m];
        for r in 0..m {
            if self.row_alive[r] {
                let (a, b) = self.sign_dual_bounds(r);
                ylo[r].0 = a;
                yup[r].0 = b;
            }
        }
        // Column entries over alive rows: for each row of `col_rows[k]`, the coefficient
        // of k's first entry in it. Read off a column-major snapshot of the rows
        // (sorted by row) instead of scanning each row, which cost a row's length per
        // entry: measured on a VRPDDP MILP (161k rows), 2.9 s of a pass. The snapshot
        // stays exact through the fixes below: `fix_col` only removes the fixed
        // column's entries, so every other entry keeps its value, and the first entry
        // of a column moves only in a row holding that column twice, which is read
        // live instead.
        let mut snap: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.n];
        let mut dup_row = vec![false; m];
        let mut seen = vec![usize::MAX; self.n];
        for (q, (cols, vals)) in self.rows.iter().enumerate() {
            if !self.row_alive[q] {
                continue;
            }
            for (&k, &a) in cols.iter().zip(vals) {
                if seen[k] == q {
                    dup_row[q] = true;
                } else {
                    seen[k] = q;
                    snap[k].push((q, a));
                }
            }
        }
        drop(seen);
        let col_entries = |w: &Work, k: usize| -> Vec<(usize, f64)> {
            let mut e = Vec::new();
            for &q in &w.col_rows[k] {
                if !w.row_alive[q] {
                    continue;
                }
                let a = if dup_row[q] {
                    w.rows[q]
                        .0
                        .iter()
                        .position(|&t| t == k)
                        .map(|p| w.rows[q].1[p])
                } else {
                    snap[k]
                        .binary_search_by_key(&q, |&(r, _)| r)
                        .ok()
                        .map(|i| snap[k][i].1)
                };
                if let Some(a) = a {
                    e.push((q, a));
                }
            }
            #[cfg(test)]
            {
                // The scan the snapshot replaces.
                let mut scan = Vec::new();
                for &q in &w.col_rows[k] {
                    if w.row_alive[q] {
                        if let Some(p) = w.rows[q].0.iter().position(|&t| t == k) {
                            scan.push((q, w.rows[q].1[p]));
                        }
                    }
                }
                assert_eq!(e, scan, "dominated_cols snapshot diverged at column {k}");
            }
            e
        };
        let sums = self.dual_implied_eq.then(|| self.row_sums()).flatten();
        for k in 0..self.n {
            // Bounds derived only, nothing applied yet.
            if k % 64 == 0 && self.out_of_time() {
                return false;
            }
            if !self.col_alive[k] || self.is_int[k] || self.locked[k] {
                continue;
            }
            let ek = col_entries(self, k);
            if ek.is_empty() {
                continue;
            }
            // Dual constraints: `sense = +1` for `a^T y <= c` (upper bound infinite),
            // `-1` for `a^T y >= c` (lower bound infinite), i.e. `sense a^T y <= sense c`.
            // A bound implied by one row and the declared bounds of its other columns
            // (HiGHS `isStrictlyImpliedForDual`) is never needed: dropping it leaves
            // every LP in the argument above with the same feasible set, for any value
            // of `x_j` within its bounds, so `k` still adds its dual constraint.
            let implied = if !self.dual_implied_eq {
                (self.l[k] == -INF, self.u[k] == INF)
            } else if self.l[k] == -INF && self.u[k] == INF {
                (true, true)
            } else {
                self.within_rows(&sums, k)
            };
            for sense in [1.0f64, -1.0] {
                let unbounded = if sense > 0.0 { implied.1 } else { implied.0 };
                if !unbounded {
                    continue;
                }
                // Minimum of each term sense*a_i*y_i over the sign box.
                let term_min = |q: usize, a: f64| -> f64 {
                    let (lo, up) = self.sign_dual_bounds(q);
                    let s = sense * a;
                    let v = if s > 0.0 { s * lo } else { s * up };
                    if v.is_nan() {
                        0.0
                    } else {
                        v
                    }
                };
                let mins: Vec<f64> = ek.iter().map(|&(q, a)| term_min(q, a)).collect();
                let ninf = mins.iter().filter(|v| v.is_infinite()).count();
                if ninf > 1 {
                    continue;
                }
                let finite_sum: f64 = mins.iter().filter(|v| v.is_finite()).sum();
                let rhs = sense * self.c[k];
                for (p, &(q, a)) in ek.iter().enumerate() {
                    // sense*a*y_q <= rhs - sum_{others} min.
                    let rest = if mins[p].is_infinite() {
                        finite_sum
                    } else if ninf == 0 {
                        finite_sum - mins[p]
                    } else {
                        continue;
                    };
                    let s = sense * a;
                    let bound = (rhs - rest) / s;
                    // Slack against rounding: loosen by a relative 1e-9.
                    let slack = 1e-9 * (1.0 + bound.abs());
                    if s > 0.0 {
                        let b = bound + slack;
                        if b < yup[q].0 {
                            yup[q] = (b, k);
                        }
                    } else {
                        let b = bound - slack;
                        if b > ylo[q].0 {
                            ylo[q] = (b, k);
                        }
                    }
                }
            }
        }
        let mut changed = false;
        for j in 0..self.n {
            if j % 64 == 0 && self.out_of_time() {
                return changed;
            }
            if !self.col_alive[j] || self.locked[j] {
                continue;
            }
            let ej = col_entries(self, j);
            if ej.is_empty() {
                continue;
            }
            // z_j lower = c_j - max a^T y; upper = c_j - min a^T y.
            let (mut amax, mut amin) = (0.0f64, 0.0f64);
            // The same sums over the sign box alone (to count what the derived bounds add).
            let (mut smax, mut smin) = (0.0f64, 0.0f64);
            for &(q, a) in &ej {
                let (sl, su) = self.sign_dual_bounds(q);
                let (mx, mn) = if a > 0.0 {
                    (a * su, a * sl)
                } else {
                    (a * sl, a * su)
                };
                smax += mx;
                smin += mn;
                let lo = if ylo[q].1 == j { sl } else { ylo[q].0 };
                let up = if yup[q].1 == j { su } else { yup[q].0 };
                let (mx, mn) = if a > 0.0 {
                    (a * up, a * lo)
                } else {
                    (a * lo, a * up)
                };
                amax += if mx.is_nan() { 0.0 } else { mx };
                amin += if mn.is_nan() { 0.0 } else { mn };
            }
            let zlo = self.c[j] - amax;
            let zup = self.c[j] - amin;
            const TOL: f64 = 1e-9;
            // Fixing on the wrong side of a reduced cost `z` costs up to `|z| (u - l)`
            // of objective, so the sign tolerance is scaled by the column's range: the
            // loss stays within `TOL (1 + |c|)`, and an unbounded column gets an exact
            // test. Unscaled, a 1e-12 cost on `y in [0, 1e9]` read as "<= 0" fixed `y` at
            // 1e9 and lost 1e-3 of objective, which the reduced problem then certified
            // (test_issue_1603_native_milp_cuts::test_tiny_coefficient_cover_all_routes).
            let tol = TOL * (1.0 + self.c[j].abs()) / (self.u[j] - self.l[j]).max(1.0);
            let target = if zlo >= -tol && self.l[j].is_finite() {
                Some(self.l[j])
            } else if zup <= tol && self.u[j].is_finite() {
                Some(self.u[j])
            } else {
                None
            };
            if let Some(v) = target {
                if !(self.c[j] - smax >= -tol || self.c[j] - smin <= tol) {
                    self.stats.dominated_by_derived += 1;
                }
                self.fix_col(j, v);
                self.stats.dominated_cols += 1;
                changed = true;
                // Bounds sourced by j no longer hold for the problem without j.
                for q in 0..m {
                    if ylo[q].1 == j {
                        ylo[q] = (self.sign_dual_bounds(q).0, usize::MAX);
                    }
                    if yup[q].1 == j {
                        yup[q] = (self.sign_dual_bounds(q).1, usize::MAX);
                    }
                }
            }
        }
        changed
    }

    /// Forcing columns (HiGHS `detectDominatedCol`'s forcing-column branch, after
    /// Andersen and Andersen 1995): a column with zero cost whose lower (upper) bound
    /// is infinite, where every row it is in is one-sided and moving the column down
    /// (up) only relaxes that row (`a > 0` in a `<=` row or `a < 0` in a `>=` row for
    /// down). Whatever the other columns are, the column can then satisfy all its rows
    /// at no cost, so it is removed with them; postsolve picks its value
    /// ([`PostOp::Forcing`]). HiGHS reads the same condition off the column dual's bound
    /// from the rows' sign bounds being zero. Integrality is kept: the column is
    /// unbounded in that direction, so an integral value past every row exists.
    /// HiGHS 1.16 `zeroCostSingleton` (`HPresolveZeroCostSingleton.cpp`): a continuous
    /// column with zero cost and a single row whose sides are both finite is projected
    /// out. With `a x_j` ranging over `[m, M]` on `[l_j, u_j]`, the row
    /// `lo <= a x_j + rest <= up` holds for some `x_j` exactly when
    /// `lo - M <= rest <= up - m`, so the reduced problem has the original feasible set
    /// projected off `x_j`, and the objective does not see `x_j`. `PostOp::Slack` picks
    /// `x_j`. A noise coefficient is refused (`is_noise`). Returns whether it removed
    /// anything.
    ///
    /// HiGHS refuses only `kInteger`: an implied-integer column (`kImplicitInteger`) is
    /// continuous in the model, so projecting it out is exact for the model's feasible
    /// set, and `PostOp::Slack` may give it any value in range. Under
    /// `implicit_int_as_highs` the marked columns are taken too; without it, early
    /// implied-integer marking blocked 480 of edgecross10-050's 2,835 slacks
    /// (reduced model 2,835 x 1,355 against HiGHS's 2,835 x 875, #2674).
    fn zero_cost_singletons(&mut self) -> bool {
        let mut changed = false;
        for j in 0..self.n {
            let declared_int =
                self.is_int[j] && !(self.implicit_int_as_highs && self.implicit_int[j]);
            if !self.col_alive[j] || declared_int || self.c[j] != 0.0 || self.locked[j] {
                continue;
            }
            let mut it = self.col_rows[j]
                .iter()
                .copied()
                .filter(|&r| self.row_alive[r] && self.rows[r].0.contains(&j));
            let (Some(r), None) = (it.next(), it.next()) else {
                continue;
            };
            let (lo, up) = (self.lo[r], self.up[r]);
            if !lo.is_finite() || !up.is_finite() {
                continue;
            }
            let p = self.rows[r].0.iter().position(|&k| k == j).unwrap();
            let a = self.rows[r].1[p];
            if self.is_noise(r, a) || self.rows[r].0.iter().filter(|&&k| k == j).count() > 1 {
                continue;
            }
            let (l, u) = (self.l[j], self.u[j]);
            let (m, mm) = if a > 0.0 {
                (a * l, a * u)
            } else {
                (a * u, a * l)
            };
            let terms: Vec<(usize, f64)> = self.rows[r]
                .0
                .iter()
                .zip(&self.rows[r].1)
                .filter(|&(&k, _)| k != j)
                .map(|(&k, &v)| (k, v))
                .collect();
            self.ops.push(PostOp::Slack {
                j,
                a,
                lo,
                up,
                l,
                u,
                terms,
            });
            self.lo[r] = lo - mm;
            self.up[r] = up - m;
            self.row_rewritten[r] = true;
            self.rows[r].0.swap_remove(p);
            self.rows[r].1.swap_remove(p);
            self.col_alive[j] = false;
            self.stats.zero_cost_singletons += 1;
            changed = true;
        }
        if changed {
            self.epoch += 1;
        }
        changed
    }

    /// HiGHS 1.16 `strengthenInequalities` (`HPresolveStrengthenIneq.cpp`), ported
    /// line by line with `CDouble` for `HighsCDouble`: on each one-sided row whose columns
    /// all have finite bounds, the row is decomposed into covers over its integer
    /// columns (complemented to `[0, u - l]`), and the coefficients whose reduced weight
    /// exceeds the remaining maximum violation are reduced to it, with the side moved
    /// to match. The strengthened row has the same integer-feasible points in the box
    /// (Achterberg et al.'s coefficient strengthening), so no postsolve is needed.
    /// Departure: a row HiGHS would hand to `rowPresolve` as redundant is left to this
    /// pass's own redundancy test. Returns whether a coefficient changed.
    fn strengthen_inequalities(&mut self) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        let feastol = self.mip_feastol;
        let cmax = |a: CDouble, b: CDouble| if a < b { b } else { a };
        let cmin = |a: CDouble, b: CDouble| if b < a { b } else { a };
        let alive_cols = self.col_alive.iter().filter(|&&a| a).count();
        let size_limit = 1000usize.max(alive_cols / 20);
        let mut changed = false;
        for row in 0..self.rows.len() {
            // HiGHS checks its time limit every `check_time_frequency` rows; a row
            // left unvisited is only a row not strengthened.
            if row % 64 == 0 && self.out_of_time() {
                break;
            }
            if !self.row_alive[row] || self.rows[row].0.len() <= 1 {
                continue;
            }
            let (rlo, rup) = (self.lo[row], self.up[row]);
            if rlo.is_finite() && rup.is_finite() {
                continue;
            }
            if !rlo.is_finite() && !rup.is_finite() {
                continue;
            }
            if self.rows[row].0.len() > size_limit {
                continue;
            }
            let (mut maxviolation, scale) = if rlo.is_finite() {
                (CDouble::new(rlo), -1.0)
            } else {
                (CDouble::new(-rup), 1.0)
            };
            let mut continuous = CDouble::new(0.0);
            let mut small = CDouble::new(0.0);
            let mut complementation: Vec<i8> = Vec::new();
            let mut reducedcost: Vec<CDouble> = Vec::new();
            let mut upper: Vec<CDouble> = Vec::new();
            let mut indices: Vec<usize> = Vec::new();
            let mut positions: Vec<usize> = Vec::new();
            let mut skiprow = false;
            for pos in 0..self.rows[row].0.len() {
                let col = self.rows[row].0[pos];
                if !self.l[col].is_finite() || !self.u[col].is_finite() {
                    skiprow = true;
                    break;
                }
                let mut weight = self.rows[row].1[pos] * scale;
                let ub = CDouble::new(self.u[col]) - CDouble::new(self.l[col]);
                let comp: i8;
                if weight > 0.0 {
                    comp = 1;
                    maxviolation += CDouble::new(self.u[col]) * weight;
                } else {
                    comp = -1;
                    maxviolation += CDouble::new(self.l[col]) * weight;
                    weight = -weight;
                }
                if !self.is_int[col] {
                    continuous += ub * weight;
                    continue;
                }
                if ub * weight <= feastol {
                    small += ub * weight;
                    continue;
                }
                indices.push(reducedcost.len());
                positions.push(pos);
                reducedcost.push(CDouble::new(weight));
                complementation.push(comp);
                upper.push(ub);
            }
            if skiprow || maxviolation <= feastol {
                continue;
            }
            let small_val = (100.0 * feastol).max(feastol * maxviolation.to_f64());
            loop {
                if maxviolation - continuous - small <= small_val || indices.is_empty() {
                    break;
                }
                // Descending by (reduced cost, index).
                indices.sort_by(|&i1, &i2| {
                    (reducedcost[i2], i2)
                        .partial_cmp(&(reducedcost[i1], i1))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut lambda = maxviolation - continuous - small;
                let mut cover: Vec<usize> = Vec::new();
                for k in (0..indices.len()).rev() {
                    let index = indices[k];
                    let delta = upper[index] * reducedcost[index];
                    if upper[index] <= 1000.0
                        && reducedcost[index] > small_val
                        && lambda - delta <= small_val
                    {
                        cover.push(index);
                    } else {
                        lambda -= delta;
                    }
                }
                if cover.is_empty() || lambda <= small_val {
                    break;
                }
                // `std::min_element` with HiGHS's comparator.
                let less = |i1: usize, i2: usize| {
                    if reducedcost[i1] <= 1e-3 || reducedcost[i2] <= 1e-3 {
                        reducedcost[i1] > reducedcost[i2]
                    } else {
                        reducedcost[i1] < reducedcost[i2]
                    }
                };
                let mut alpos = cover[0];
                for &c in &cover[1..] {
                    if less(c, alpos) {
                        alpos = c;
                    }
                }
                let al = reducedcost[alpos];
                let coverrhs = cmax((lambda / al - feastol).ceil(), CDouble::new(1.0));
                let mut slackupper = -coverrhs;
                let mut step = CDouble::new(f64::INFINITY);
                let mut coefs = vec![0.0f64; cover.len()];
                for (k, &c) in cover.iter().enumerate() {
                    coefs[k] = (cmin(reducedcost[c], lambda) / al - SMALL_MATRIX_VALUE)
                        .ceil()
                        .to_f64();
                    slackupper += upper[c] * coefs[k];
                    step = cmin(step, reducedcost[c] / coefs[k]);
                }
                // HiGHS asserts `slackupper >= 0` here. It fails when `lambda` is below
                // `al * SMALL_MATRIX_VALUE`, so every cover coefficient rounds to 0
                // (#2225, MIPcc27 neos-5115982-kedron: `x - 8e6 y >= -7999999.037`,
                // `x` in [0, 0.9625], gives lambda 5e-4). Past it, `small` turns
                // negative, `maxviolation` reaches 0 and `step` with it, and the loop
                // never exits (HiGHS's release build has the same loop). The cover is
                // degenerate: stop on this row before any state changes, as the
                // `cover.is_empty()` exit above does. It can only strengthen less.
                if slackupper < 0.0 {
                    self.stats.strengthen_degenerate_covers += 1;
                    break;
                }
                step = cmin(step, maxviolation / coverrhs);
                maxviolation -= step * coverrhs;
                for (k, &c) in cover.iter().enumerate() {
                    reducedcost[c] -= step * coefs[k];
                    if reducedcost[c] * upper[c] <= feastol {
                        if reducedcost[c] > 0.0 {
                            small += reducedcost[c] * upper[c];
                        }
                        reducedcost[c] = CDouble::new(0.0);
                    }
                }
                indices.retain(|&i| reducedcost[i] > 0.0);
                if step * slackupper <= feastol {
                    small += step * slackupper;
                } else {
                    indices.push(reducedcost.len());
                    reducedcost.push(step);
                    upper.push(slackupper);
                }
            }
            let threshold = (maxviolation + feastol).to_f64();
            indices.retain(|&i| i < positions.len() && reducedcost[i].abs() > threshold);
            if indices.is_empty() {
                continue;
            }
            let direction = if scale < 0.0 { -1.0 } else { 1.0 };
            let mut side = CDouble::new(if scale < 0.0 { rlo } else { rup });
            let mut rounding = Vec::new();
            for &i in &indices {
                let coefdelta = (reducedcost[i] - maxviolation) * direction;
                let pos = positions[i];
                let col = self.rows[row].0[pos];
                let old = self.rows[row].1[pos];
                if complementation[i] == -1 {
                    side += coefdelta * self.l[col];
                    self.rows[row].1[pos] += coefdelta.to_f64();
                } else {
                    side -= coefdelta * self.u[col];
                    self.rows[row].1[pos] -= coefdelta.to_f64();
                }
                if self.rows[row].1[pos].abs() <= 1e-12 * old.abs() {
                    rounding.push(col);
                }
            }
            if scale < 0.0 {
                self.lo[row] = side.to_f64();
            } else {
                self.up[row] = side.to_f64();
            }
            self.row_rewritten[row] = true;
            // Exact zeros leave the row (HiGHS `addToMatrix` drops them).
            let (ri, rv) = &mut self.rows[row];
            let mut k = 0;
            while k < ri.len() {
                if rv[k] == 0.0 {
                    self.left.insert((row, ri.swap_remove(k)));
                    rv.swap_remove(k);
                } else {
                    k += 1;
                }
            }
            // A rest of rounding is one too. From `-y + 1.4e-16 x >= -2` column stuffing
            // fixed the integer `x` at the bound that costs more, and the solve certified
            // -9.04 for an optimum of -9.875 (`strengthening_leaves_no_rounding`).
            for col in rounding {
                if let Some(k) = self.rows[row].0.iter().position(|&k| k == col) {
                    self.cancel_entry(row, k);
                }
            }
            self.stats.strengthened_coefs += indices.len();
            changed = true;
        }
        if changed {
            self.epoch += 1;
        }
        changed
    }

    /// HiGHS 1.16 `singletonColStuffing` (`HPresolveColStuffing.cpp`; Gamrath, Koch,
    /// Martin et al. 2015): in a one-sided row, singleton columns whose cost pushes them
    /// against the row are "stuffed" in order of cost per unit of row activity; a
    /// candidate is fixed at its favourable bound when its whole range fits in the
    /// row's remaining slack, or at its other bound when the row cannot be met without
    /// it. Integer candidates take part only when all candidates are integer with one
    /// weight; otherwise they are left out. An optimality argument: an optimum
    /// survives, and the postsolved point is optimal. Departures: HiGHS first removes the
    /// column from its presolve clique table (#3628), which discopt's presolve does not
    /// keep; and both fits are tested exactly, where HiGHS allows `feastol` (the row is
    /// kept; see the module docs, #2539). Returns whether a column was fixed.
    fn col_stuffing(&mut self) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        #[derive(Clone, Copy)]
        struct Cand {
            col: usize,
            val: f64,
            mult: f64,
        }
        let mut changed = false;
        let alive_count = |w: &Work, j: usize| -> (usize, usize) {
            let mut cnt = 0;
            let mut row = usize::MAX;
            for &r in &w.col_rows[j] {
                if w.row_alive[r] && w.rows[r].0.contains(&j) && r != row {
                    cnt += 1;
                    row = r;
                }
            }
            (cnt, row)
        };
        let is_singleton = |w: &Work, j: usize| -> bool {
            w.col_alive[j] && !w.locked[j] && w.l[j] != w.u[j] && alive_count(w, j).0 == 1
        };
        // computeCandidates.
        #[allow(clippy::type_complexity)]
        let compute =
            |w: &Work,
             row: usize,
             dir: f64,
             allow_int: bool|
             -> Option<(Vec<Cand>, CDouble, CDouble, bool, bool, usize, f64, f64)> {
                let mut cands = Vec::new();
                let (mut sl, mut su) = (CDouble::new(0.0), CDouble::new(0.0));
                let (mut slf, mut suf) = (true, true);
                let (mut nint, mut minw, mut maxw) = (0usize, INF, -INF);
                for (&j, &v) in w.rows[row].0.iter().zip(&w.rows[row].1) {
                    let aj = dir * v;
                    let cj = w.c[j];
                    let (mut lb, mut ub) = (w.l[j], w.u[j]);
                    let is_cand = allow_int || !w.is_int[j];
                    if is_singleton(w, j) {
                        let mut add = |m: f64| {
                            if w.is_int[j] {
                                nint += 1;
                            }
                            minw = minw.min(m * aj);
                            maxw = maxw.max(m * aj);
                            cands.push(Cand {
                                col: j,
                                val: aj,
                                mult: m,
                            });
                        };
                        if aj > 0.0 {
                            if cj >= 0.0 {
                                ub = lb;
                            } else if is_cand {
                                ub = lb;
                                add(1.0);
                            }
                        } else if cj <= 0.0 {
                            lb = ub;
                        } else if is_cand {
                            lb = ub;
                            add(-1.0);
                        }
                    }
                    if aj < 0.0 {
                        std::mem::swap(&mut lb, &mut ub);
                    }
                    slf = slf && lb.abs() != INF;
                    suf = suf && ub.abs() != INF;
                    if slf {
                        sl += CDouble::new(lb) * aj;
                    }
                    if suf {
                        su += CDouble::new(ub) * aj;
                    }
                    if !slf && !suf {
                        return None;
                    }
                }
                Some((cands, sl, su, slf, suf, nint, minw, maxw))
            };
        for col in 0..self.n {
            if self.out_of_time() {
                break;
            }
            if !is_singleton(self, col) {
                continue;
            }
            let row = alive_count(self, col).1;
            let len = self.rows[row].0.len();
            if len <= 1 || len > 1000 || (self.lo[row].is_finite() && self.up[row].is_finite()) {
                continue;
            }
            for dir in [1.0f64, -1.0] {
                if !self.row_alive[row] {
                    break;
                }
                let rhs = if dir > 0.0 {
                    self.up[row]
                } else {
                    self.lo[row]
                };
                if dir * rhs == INF {
                    continue;
                }
                // checkCandidates.
                let mut got = None;
                let first = compute(self, row, dir, true);
                let mut nint = 0;
                if let Some(t) = first {
                    nint = t.5;
                    if t.5 == 0 || (t.5 == t.0.len() && t.6 == t.7) {
                        got = Some(t);
                    } else if t.5 == t.0.len() {
                        continue;
                    }
                }
                if got.is_none() && nint > 0 {
                    got = compute(self, row, dir, false);
                }
                let Some((mut cands, mut sl, mut su, slf, suf, _, _, _)) = got else {
                    continue;
                };
                cands.sort_by(|a, b| {
                    (self.c[a.col] / a.val)
                        .partial_cmp(&(self.c[b.col] / b.val))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                for t in cands {
                    if !self.l[t.col].is_finite() || !self.u[t.col].is_finite() {
                        break;
                    }
                    let delta = (CDouble::new(self.u[t.col]) - CDouble::new(self.l[t.col]))
                        * (t.mult * t.val);
                    // Exact, where HiGHS allows `feastol` (#2539 class): the row is
                    // kept, so a fixing justified only within the tolerance leaves an
                    // optimum that violates it, and the search's exact cuts then
                    // remove that optimum. Measured by the presolve differential fuzz:
                    // 13 of the 18 false dual bounds in 12000 instances, e.g. -20000
                    // against an exactly feasible -30000
                    // (`test_presolve_exact_fixings.py`, `col_stuffing_fuzz_*`).
                    let fix = if suf && delta - (CDouble::new(dir * rhs) - su) <= 0.0 {
                        Some(t.mult)
                    } else if slf && delta - (sl - dir * rhs) <= 0.0 {
                        Some(-t.mult)
                    } else {
                        None
                    };
                    if let Some(m) = fix {
                        let v = if m < 0.0 {
                            self.l[t.col]
                        } else {
                            self.u[t.col]
                        };
                        self.fix_col(t.col, v);
                        self.stats.col_stuffed += 1;
                        changed = true;
                    }
                    if slf {
                        sl += delta;
                    }
                    if suf {
                        su += delta;
                    }
                }
            }
        }
        if changed {
            self.epoch += 1;
        }
        changed
    }

    fn forcing_cols(&mut self) -> bool {
        let mut changed = false;
        for j in 0..self.n {
            if j % 256 == 0 && self.out_of_time() {
                break;
            }
            if !self.col_alive[j] || self.c[j] != 0.0 || self.locked[j] {
                continue;
            }
            for dir in [-1.0f64, 1.0] {
                let unbounded = if dir < 0.0 {
                    self.l[j] == -INF
                } else {
                    self.u[j] == INF
                };
                if !unbounded {
                    continue;
                }
                let rows = self.rows_of(j);
                if rows.is_empty() {
                    break;
                }
                let mut ok = true;
                for &q in &rows {
                    let p = self.rows[q].0.iter().position(|&k| k == j).unwrap();
                    let a = self.rows[q].1[p];
                    // Moving x_j by dir changes the activity by dir * a: it must move
                    // toward the row's infinite side, and that side must be infinite.
                    let toward_down = dir * a < 0.0;
                    let good = if toward_down {
                        self.lo[q] == -INF && self.up[q] < INF
                    } else {
                        self.up[q] == INF && self.lo[q] > -INF
                    };
                    if !good || a == 0.0 || self.is_noise(q, a) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                // Each removed row as `a' x <= side'` in its relaxing orientation.
                let mut saved = Vec::with_capacity(rows.len());
                for &q in &rows {
                    let (ri, rv) = &self.rows[q];
                    let terms: Vec<(usize, f64)> =
                        ri.iter().copied().zip(rv.iter().copied()).collect();
                    if self.up[q] < INF {
                        saved.push((terms, self.up[q]));
                    } else {
                        let neg: Vec<(usize, f64)> = terms.iter().map(|&(k, v)| (k, -v)).collect();
                        saved.push((neg, -self.lo[q]));
                    }
                    self.row_alive[q] = false;
                }
                self.stats.forcing_col_rows += rows.len();
                self.ops.push(PostOp::Forcing {
                    j,
                    dir,
                    bound: if dir < 0.0 { self.u[j] } else { self.l[j] },
                    int: self.is_int[j],
                    rows: saved,
                });
                self.col_alive[j] = false;
                self.stats.forcing_cols += 1;
                self.epoch += 1;
                changed = true;
                break;
            }
        }
        changed
    }

    /// Alive nonzeros per column (HiGHS `colsize`).
    fn col_sizes(&self) -> Vec<usize> {
        let mut cs = vec![0usize; self.n];
        for (r, (ri, _)) in self.rows.iter().enumerate() {
            if self.row_alive[r] {
                for &j in ri {
                    cs[j] += 1;
                }
            }
        }
        cs
    }

    /// Alive rows holding column `j`, in order (`col_rows` may list dead rows and rows the
    /// column has left).
    fn rows_of(&self, j: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self.col_rows[j]
            .iter()
            .copied()
            .filter(|&q| self.row_alive[q] && self.rows[q].0.contains(&j))
            .collect();
        out.sort_unstable();
        out
    }

    /// Sparsify: a port of HiGHS's `HPresolve::sparsify`
    /// (`highs/presolve/HPresolve.cpp`, HiGHS 1.15.1, MIT License, Copyright (c)
    /// HiGHS; license text in `THIRD_PARTY_NOTICES.md` at the repository root).
    ///
    /// For each equality row `eq` (`a_eq x = r`, in HiGHS's order: by row length, then
    /// index, as of the start of the rule), every other row `q` holding `eq`'s sparsest
    /// column is a candidate for `q += lambda * eq` (sides `+= lambda r`). The
    /// multipliers on offer are `lambda = -a_qj / a_eqj` over `eq`'s columns `j` (those
    /// with `|lambda| > 1e3` skipped); a multiplier's count is the entries it cancels,
    /// a near-identical one (within `sqrt(feastol) / |a_eqj|`) adding to it only when
    /// its residual is at most `small_matrix_value` and otherwise marking it unusable.
    /// The row is changed when the best count (ties: smaller `|lambda|`) exceeds the
    /// fill-in `misses` (columns of `eq` absent from `q`), at most one fill-in, none
    /// when `eq` has no integer column and `q` has one, and never a fill-in of a general
    /// integer (an integer column whose box is wider than 1.5). After each equality's
    /// additions the touched rows that became singletons or doubleton equations are
    /// removed, as HiGHS does (`removeRowSingletons`, `removeDoubletonEquations`).
    ///
    /// Why it is exact for a MILP: on every point with `a_eq x = r`, `q + lambda eq`
    /// takes the value `a_q x + lambda r`, so the feasible set (integrality included)
    /// is unchanged and the primal postsolve is the identity; nothing in HiGHS's rule
    /// restricts `lambda` by integrality, and none is needed. The row's constant moves
    /// with it (`shift -= lambda r`), so the driver's rebuild `b - row_shift` with the
    /// row's own slack keeps the slack's value `(b - a_q x) / sigma`.
    ///
    /// Departures from HiGHS, each only ever less aggressive:
    /// - HiGHS drops a combined entry with `|v| <= small_matrix_value` outright. Here
    ///   every touched entry goes through `cancel_entry` (an exact zero is removed, a
    ///   leftover [`cancel_removable`] only from an inequality that is relaxed by its
    ///   reach),
    ///   the soundness rule of this module, and an addition that would leave a nonzero
    ///   `|v| <= small_matrix_value` that `cancel_entry` cannot remove is not made
    ///   (`stats.sparsify_refused_roundoff`). With exact data and multipliers (integer
    ///   rows, `lambda = +-1, +-2`) every cancellation is an exact zero and nothing
    ///   differs from HiGHS.
    /// - HiGHS's second scan (rows holding the second-sparsest column but not the
    ///   sparsest) is not ported: in 1.15.1 it sets `skip` for every stored-row column
    ///   missing from the candidate except the second-sparsest one, and the sparsest
    ///   column is missing from every row it scans by construction, so it never adds a
    ///   row. Porting it would be dead code.
    /// - The singleton / doubleton clean-up looks at the touched rows only; the next
    ///   pass handles anything else.
    ///
    /// Returns whether any row was changed.
    fn sparsify(&mut self) -> bool {
        // HiGHS defaults: `small_matrix_value` (the module `SMALL_MATRIX_VALUE`) and
        // `primal_feasibility_tolerance` (whose square root is the scale-clustering width `minNonzeroVal`).
        const PRIMAL_FEASTOL: f64 = 1e-7;
        const MAX_SCALE: f64 = 1e3;
        let min_nonzero_val = PRIMAL_FEASTOL.sqrt();
        // Entries the additions removed and created (net = the nonzeros saved).
        let (mut nz_removed, mut nz_filled) = (0usize, 0usize);
        let mut eqs: Vec<usize> = (0..self.rows.len())
            .filter(|&r| self.row_alive[r] && self.lo[r] == self.up[r] && self.lo[r].is_finite())
            .collect();
        eqs.sort_by_key(|&r| (self.rows[r].0.len(), r));
        let mut colsize = self.col_sizes();
        // Position of each column in the stored equality row (usize::MAX: absent).
        let mut eqpos = vec![usize::MAX; self.n];
        let mut changed = false;
        let n_int = |w: &Work, q: usize| w.rows[q].0.iter().filter(|&&k| w.is_int[k]).count();
        for eq in eqs {
            if self.infeasible {
                return changed;
            }
            if !self.row_alive[eq] || self.lo[eq] != self.up[eq] || self.rows[eq].0.len() < 2 {
                continue;
            }
            // HiGHS `storeRow`: the row in column order.
            let mut stored: Vec<(usize, f64)> = self.rows[eq]
                .0
                .iter()
                .copied()
                .zip(self.rows[eq].1.iter().copied())
                .collect();
            stored.sort_by_key(|e| e.0);
            let mut sparsest = usize::MAX;
            let mut sparsest_len = usize::MAX;
            for &(j, _) in &stored {
                if colsize[j] < sparsest_len {
                    sparsest = j;
                    sparsest_len = colsize[j];
                }
            }
            for (p, &(j, _)) in stored.iter().enumerate() {
                eqpos[j] = p;
            }
            let eq_int = n_int(self, eq);
            let mut adds: Vec<(usize, f64)> = Vec::new();
            // Candidate's value per stored-row position.
            let mut cand_val: Vec<Option<f64>> = vec![None; stored.len()];
            // (scale, count); count -1 marks a numerically bad scale.
            let mut scales: Vec<(f64, i64)> = Vec::new();
            for q in self.rows_of(sparsest) {
                if q == eq {
                    continue;
                }
                cand_val.iter_mut().for_each(|v| *v = None);
                for (&k, &v) in self.rows[q].0.iter().zip(&self.rows[q].1) {
                    if eqpos[k] != usize::MAX {
                        cand_val[eqpos[k]] = Some(v);
                    }
                }
                scales.clear();
                let mut misses: i64 = 0;
                // No fill-in when a continuous equality cancels in a row with integers
                // (HiGHS: "a huge deterioration of cut performance").
                let mut max_misses: i64 = 1;
                if eq_int == 0 && n_int(self, q) != 0 {
                    max_misses -= 1;
                }
                for (p, &(j, a_eq)) in stored.iter().enumerate() {
                    let Some(cv) = cand_val[p] else {
                        if self.is_int[j] && self.u[j] - self.l[j] > 1.5 {
                            // No fill-in of general integers.
                            misses = 2;
                            break;
                        }
                        misses += 1;
                        if misses > max_misses {
                            break;
                        }
                        continue;
                    };
                    let scale = -cv / a_eq;
                    if scale.abs() > MAX_SCALE {
                        continue;
                    }
                    let tol = min_nonzero_val / a_eq.abs();
                    // `std::map::lower_bound(scale - tol)`.
                    let it = scales.partition_point(|e| e.0 < scale - tol);
                    if it < scales.len() && (scales[it].0 - scale).abs() <= tol {
                        if scales[it].1 == -1 {
                            continue;
                        }
                        if (scales[it].0 * a_eq + cv).abs() <= SMALL_MATRIX_VALUE {
                            scales[it].1 += 1;
                        } else {
                            scales[it].1 = -1;
                        }
                    } else {
                        let at = scales.partition_point(|e| e.0 < scale);
                        scales.insert(at, (scale, 1));
                    }
                }
                if misses > max_misses || scales.is_empty() {
                    continue;
                }
                let (mut num_cancel, mut scale) = (0i64, 0.0f64);
                for &(s, cnt) in &scales {
                    if cnt <= misses {
                        continue;
                    }
                    if cnt > num_cancel || (cnt == num_cancel && s.abs() < scale.abs()) {
                        scale = s;
                        num_cancel = cnt;
                    }
                }
                if num_cancel > misses {
                    adds.push((q, scale));
                }
            }
            for &(j, _) in &stored {
                eqpos[j] = usize::MAX;
            }
            if adds.is_empty() {
                continue;
            }
            let rhs = self.lo[eq];
            // HiGHS drops a combined entry with `|v| <= small_matrix_value` without
            // compensating the row. Here such a round-off leftover must be removable by
            // `cancel_entry` (an inequality, [`cancel_removable`]); otherwise the
            // row is not changed at all. Keeping it is not an option either: measured on a
            // random integer program, multipliers -1/6 and -4/3 left `1.1e-16 x2` in an
            // equality, which the doubleton rule then divided by (coefficients of 1.5e16)
            // and turned a feasible problem infeasible.
            let leftover_ok = |w: &Work, q: usize, scale: f64| -> bool {
                stored.iter().all(|&(j, a_eq)| {
                    let Some(p) = w.rows[q].0.iter().position(|&k| k == j) else {
                        return true;
                    };
                    let v = w.rows[q].1[p] + scale * a_eq;
                    if v == 0.0 || v.abs() > SMALL_MATRIX_VALUE {
                        return true;
                    }
                    let reach = w.l[j].abs().max(w.u[j].abs());
                    w.lo[q] != w.up[q] && cancel_removable(v, reach)
                })
            };
            let n_adds = adds.len();
            adds.retain(|&(q, scale)| leftover_ok(self, q, scale));
            self.stats.sparsify_refused_roundoff += n_adds - adds.len();
            for &(q, scale) in &adds {
                if self.lo[q].is_finite() {
                    self.lo[q] += scale * rhs;
                }
                if self.up[q].is_finite() {
                    self.up[q] += scale * rhs;
                }
                // The constant moved out of the row's activity changes by the opposite
                // amount (see `Presolved::row_shift`).
                self.shift[q] -= scale * rhs;
                for &(j, a_eq) in &stored {
                    let add = scale * a_eq;
                    if let Some(p) = self.rows[q].0.iter().position(|&k| k == j) {
                        self.rows[q].1[p] += add;
                        let before = self.rows[q].0.len();
                        self.cancel_entry(q, p);
                        if self.rows[q].0.len() < before {
                            colsize[j] -= 1;
                            nz_removed += 1;
                        }
                    } else if add != 0.0 {
                        self.rows[q].0.push(j);
                        self.rows[q].1.push(add);
                        self.list_entry(q, j);
                        colsize[j] += 1;
                        nz_filled += 1;
                    }
                }
                self.stats.sparsified_rows += 1;
                changed = true;
            }
            // HiGHS `removeRowSingletons` / `removeDoubletonEquations` on what changed.
            let mut cleaned = false;
            for &(q, _) in &adds {
                if !self.row_alive[q] || self.infeasible {
                    continue;
                }
                match self.rows[q].0.len() {
                    // A lone noise coefficient bounds nothing (as in `pass`): the row stays.
                    1 if self.rows[q].1[0].abs() > NOISE_REL => {
                        self.singleton_row(q);
                        cleaned = true;
                    }
                    2 if self.lo[q] == self.up[q] && self.doubleton_eq(q) => cleaned = true,
                    _ => {}
                }
            }
            if cleaned {
                colsize = self.col_sizes();
            }
        }
        self.stats.sparsify_nz_removed += nz_removed.saturating_sub(nz_filled);
        changed
    }

    fn pass(&mut self) -> bool {
        let mut changed = false;
        // Fixed columns.
        for j in 0..self.n {
            if self.col_alive[j] && self.l[j] == self.u[j] {
                let v = self.l[j];
                self.fix_col(j, v);
                self.stats.fixed_cols += 1;
                changed = true;
                self.epoch += 1;
            }
        }
        if self.propagate() {
            changed = true;
            self.epoch += 1;
        }
        if self.infeasible {
            return false;
        }
        // Rows: empty, singleton, redundant, forcing.
        // The column rules and propagation above may have changed what the
        // aggregator's implied-free test reads.
        self.epoch += 1;
        for r in 0..self.rows.len() {
            // Between rows every applied reduction is complete: stopping here leaves a
            // valid, less reduced problem.
            if self.out_of_time() {
                return changed;
            }
            if !self.row_alive[r] || self.infeasible {
                continue;
            }
            let len = self.rows[r].0.len();
            if len == 0 {
                if 0.0 < self.lo[r] - self.verdict_tol(self.lo[r])
                    || 0.0 > self.up[r] + self.verdict_tol(self.up[r])
                {
                    self.infeasible = true;
                    return false;
                }
                self.row_alive[r] = false;
                self.stats.empty_rows += 1;
                changed = true;
                self.epoch += 1;
                continue;
            }
            if len == 1 {
                if self.rows[r].1[0].abs() <= NOISE_REL {
                    // A lone noise coefficient bounds nothing it can be trusted for
                    // (`is_noise`): the row stays as it is.
                    continue;
                }
                self.singleton_row(r);
                changed = true;
                self.epoch += 1;
                continue;
            }
            if len == 2 && self.lo[r] == self.up[r] && self.doubleton_eq(r) {
                changed = true;
                self.epoch += 1;
                continue;
            }
            if len >= 3 && self.lo[r] == self.up[r] && !self.doubletons_first && self.aggregate(r) {
                changed = true;
                self.epoch += 1;
                continue;
            }
            if self.infeasible {
                return false;
            }
            let (mn, nmn, mx, nmx) = self.activity(r);
            let (lo, up) = (self.lo[r], self.up[r]);
            if (nmn == 0 && up.is_finite() && mn > up + self.verdict_tol(up))
                || (nmx == 0 && lo.is_finite() && mx < lo - self.verdict_tol(lo))
            {
                self.infeasible = true;
                return false;
            }
            let lo_ok = !lo.is_finite() || (nmn == 0 && mn >= lo - self.tol(lo) * 1e-3);
            let up_ok = !up.is_finite() || (nmx == 0 && mx <= up + self.tol(up) * 1e-3);
            if lo_ok && up_ok {
                self.row_alive[r] = false;
                self.stats.redundant_rows += 1;
                changed = true;
                self.epoch += 1;
                continue;
            }
            if self.redundant_by_implied(r) {
                self.row_alive[r] = false;
                self.drop_sourced_by(r);
                self.stats.redundant_rows_implied += 1;
                changed = true;
                self.epoch += 1;
                continue;
            }
            // Forcing: the row can only be met at one end of its activity range.
            // The tolerance screens; the fixing needs the row to be met at the end
            // EXACTLY. Inside the tolerance a column `j` can still move by
            // `slack / |a_j|` (1e-3 for a 2e-9 coefficient), and fixing it at the end
            // cut off exactly feasible points: measured, a forced `y` cost 10.0 on a
            // problem whose optimum is 0.0 (`test_presolve_exact_fixings.py`, `forcing_row_*`).
            let force_max = nmx == 0
                && lo.is_finite()
                && mx <= lo + self.tol(lo) * 1e-3
                && self.exact_end_activity(r, true) <= lo;
            let force_min = nmn == 0
                && up.is_finite()
                && mn >= up - self.tol(up) * 1e-3
                && self.exact_end_activity(r, false) >= up;
            if force_max || force_min {
                let (ri, rv) = self.rows[r].clone();
                let noise = self.noise_floor(r);
                for (&j, &a) in ri.iter().zip(&rv) {
                    if a.abs() <= noise {
                        // A noise column is not forced (`is_noise`): it stays free, so
                        // removing the row relaxes rather than cuts.
                        continue;
                    }
                    let at_upper = (a > 0.0) == force_max;
                    let v = if at_upper { self.u[j] } else { self.l[j] };
                    self.l[j] = v;
                    self.u[j] = v;
                }
                self.row_alive[r] = false;
                self.stats.forcing_rows += 1;
                changed = true;
                self.epoch += 1;
            }
        }
        if self.infeasible {
            return false;
        }
        // The aggregator, after every doubleton equation of the sweep above (HiGHS
        // order: `fastPresolveLoop`, which runs `removeDoubletonEquations`, then
        // `aggregator`; `HPresolve.cpp` `presolve`). See [`doubletons_first_enabled`].
        if self.doubletons_first {
            self.epoch += 1;
            for r in 0..self.rows.len() {
                if self.out_of_time() {
                    return changed;
                }
                if !self.row_alive[r] {
                    continue;
                }
                if self.rows[r].0.len() >= 3 && self.lo[r] == self.up[r] && self.aggregate(r) {
                    // No epoch bump: `aggregate` dropped exactly the cache entries its
                    // rewrite affected ([`Work::forget_col_caches`]).
                    changed = true;
                }
                if self.infeasible {
                    return false;
                }
            }
        }
        // Columns: empty, dual fixing.
        if self.out_of_time() {
            return changed;
        }
        for j in 0..self.n {
            if j % 64 == 0 && self.out_of_time() {
                return changed;
            }
            if !self.col_alive[j] || self.locked[j] {
                continue;
            }
            // Directions in which the rows allow x_j to move freely.
            let (mut down_ok, mut up_ok, mut empty) = (true, true, true);
            for &r in &self.col_rows[j] {
                if !self.row_alive[r] {
                    continue;
                }
                let Some(p) = self.rows[r].0.iter().position(|&q| q == j) else {
                    continue;
                };
                empty = false;
                let a = self.rows[r].1[p];
                let (lo_f, up_f) = (self.lo[r].is_finite(), self.up[r].is_finite());
                // Decreasing x_j lowers a x when a > 0: safe iff the row has no lower side.
                if (a > 0.0 && lo_f) || (a < 0.0 && up_f) {
                    down_ok = false;
                }
                if (a > 0.0 && up_f) || (a < 0.0 && lo_f) {
                    up_ok = false;
                }
            }
            let cj = self.c[j];
            let target = if empty {
                if cj > 0.0 {
                    Some(self.l[j])
                } else if cj < 0.0 {
                    Some(self.u[j])
                } else if self.l[j].is_finite() {
                    Some(self.l[j])
                } else if self.u[j].is_finite() {
                    Some(self.u[j])
                } else {
                    Some(0.0)
                }
            } else if cj >= 0.0 && down_ok {
                Some(self.l[j])
            } else if cj <= 0.0 && up_ok {
                Some(self.u[j])
            } else {
                None
            };
            if let Some(v) = target {
                // An infinite target means the objective is unbounded in that direction
                // (or the column is free and unused): leave it to the search.
                if v.is_finite() {
                    if empty {
                        self.stats.empty_cols += 1;
                    } else {
                        self.stats.dual_fixed += 1;
                    }
                    self.fix_col(j, v);
                    changed = true;
                }
            }
        }
        if self.out_of_time() {
            return changed;
        }
        if self.dominated_cols() {
            changed = true;
        }
        if self.forcing_cols_on && self.forcing_cols() {
            changed = true;
        }
        if self.zero_cost_singletons_on && self.zero_cost_singletons() {
            changed = true;
        }
        if self.strengthen_ineq_on && !self.out_of_time() && self.strengthen_inequalities() {
            changed = true;
        }
        if self.col_stuffing_on && !self.out_of_time() && self.col_stuffing() {
            changed = true;
        }
        if self.int_rows_on && !self.out_of_time() && self.int_rows() {
            changed = true;
        }
        if self.eq_gcd_on && !self.out_of_time() && self.eq_gcd() {
            changed = true;
        }
        if self.infeasible {
            return false;
        }
        if self.out_of_time() {
            return changed;
        }
        if self.dominated_pairs() {
            changed = true;
        }
        if self.out_of_time() {
            return changed;
        }
        if self.parallel_cols() {
            changed = true;
        }
        if self.infeasible {
            return false;
        }
        if self.out_of_time() {
            return changed;
        }
        // Parallel rows: hash the row normalized by its first coefficient.
        let mut seen: HashMap<Vec<(usize, i64)>, usize> = HashMap::new();
        for r in 0..self.rows.len() {
            if !self.row_alive[r] || self.rows[r].0.len() < 2 {
                continue;
            }
            let mut ent: Vec<(usize, f64)> = self.rows[r]
                .0
                .iter()
                .copied()
                .zip(self.rows[r].1.iter().copied())
                .collect();
            ent.sort_by_key(|e| e.0);
            let s = ent[0].1;
            let key: Vec<(usize, i64)> = ent
                .iter()
                .map(|&(j, a)| (j, ((a / s) * 1e9).round() as i64))
                .collect();
            if let Some(&r0) = seen.get(&key) {
                // r = lambda r0 exactly (checked entrywise, not just by hash).
                let mut e0: Vec<(usize, f64)> = self.rows[r0]
                    .0
                    .iter()
                    .copied()
                    .zip(self.rows[r0].1.iter().copied())
                    .collect();
                e0.sort_by_key(|e| e.0);
                let lam = s / e0[0].1;
                let close = e0.len() == ent.len()
                    && e0.iter().zip(&ent).all(|(&(j0, a0), &(j1, a1))| {
                        j0 == j1 && (a1 - lam * a0).abs() <= 1e-12 * a1.abs().max(1.0)
                    });
                if !close {
                    continue;
                }
                // `r` is `lam r0 + d` with `d = a1 - lam a0` only CLOSE to zero, so its
                // range moves to `r0` widened by `|d x|`'s reach over the box: `delta =
                // sum |d_j| max(|l_j|, |u_j|)`. Taking the stricter side as if `d` were 0
                // is not a relaxation: the closeness test above has an absolute floor
                // (`max(|a1|, 1)`), so on small coefficients over large columns (OA cuts
                // after aggregation: ~1e-6 on integers up to 1e5) a difference it accepts
                // is worth ~1e-7 of activity. A nonzero `d_j` on an unbounded column has
                // no finite reach: the rows are not merged. (The same class as
                // `cancel_entry`; on the captured portfol_roundlot master the measured
                // false bound came from there, not from this rule.)
                let mut delta = 0.0f64;
                let mut unbounded = false;
                for (&(_, a0), &(j, a1)) in e0.iter().zip(&ent) {
                    let d = (a1 - lam * a0).abs();
                    if d == 0.0 {
                        continue;
                    }
                    let reach = self.l[j].abs().max(self.u[j].abs());
                    if !reach.is_finite() || reach >= INF {
                        unbounded = true;
                        break;
                    }
                    delta += d * reach;
                }
                if unbounded {
                    continue;
                }
                // Outward for the rounding of the sum; exactly parallel rows (every
                // `d_j` zero) merge as before, so an equality stays an equality.
                let delta = if delta > 0.0 {
                    delta * (1.0 + 1e-12) + f64::MIN_POSITIVE
                } else {
                    0.0
                };
                // lo_r - delta <= lam a0 x <= up_r + delta  =>  a0 x in that / lam.
                let (a, b) = ((self.lo[r] - delta) / lam, (self.up[r] + delta) / lam);
                let (nlo, nup) = if lam > 0.0 { (a, b) } else { (b, a) };
                let nlo = if nlo.is_nan() { -INF } else { nlo };
                let nup = if nup.is_nan() { INF } else { nup };
                self.lo[r0] = self.lo[r0].max(nlo);
                self.up[r0] = self.up[r0].min(nup);
                if self.lo[r0] > self.up[r0] + self.verdict_tol(self.up[r0]) {
                    self.infeasible = true;
                    return false;
                } else if self.lo[r0] > self.up[r0] {
                    // Within the verdict tolerance: one side, as `tighten` collapses a
                    // column's bounds.
                    let v = 0.5 * (self.lo[r0] + self.up[r0]);
                    self.lo[r0] = v;
                    self.up[r0] = v;
                }
                self.row_alive[r] = false;
                self.stats.parallel_rows += 1;
                changed = true;
            } else {
                seen.insert(key, r);
            }
        }
        if self.parallel_eq_add_on && !self.out_of_time() && self.near_parallel_eq_addition() {
            changed = true;
        }
        changed
    }

    /// HiGHS 1.16 `rowPresolve`'s single-row MIP steps (`HPresolve.cpp`, after the
    /// doubleton equation case), on every alive row with an integer column:
    ///
    /// - **Simple probing on an equation** (Achterberg et al. 2020, section 3.6): an
    ///   equation of at least three columns with finite activity bounds `[m, M]`,
    ///   `m + M = 2 rhs`, and an integer column `x_b` of unit range whose coefficient
    ///   is `(M - m) / 2`: `x_b` at one bound puts every other column at the bound
    ///   that gives the minimal activity, at the other at the maximal one, so each
    ///   other column is an affine function of `x_b` and is substituted by it; the
    ///   row is then implied and removed.
    /// - **Integral scaling** of a row whose columns are all integer, not an equation:
    ///   `integral_scale` makes the coefficients integral, and the sides are rounded.
    ///   The row is replaced when the rounding tightens its finite side (both, for a
    ///   ranged row), scaled back by `1 / scale` when HiGHS would not keep the
    ///   integral values (`max |a| > 1000` and scale `> 100`).
    /// - **Chvatal-Gomory strengthening** (section 3.4) of a one-sided all-integer row
    ///   with no integral scale: bounds shifted or complemented to 0, for the scalars
    ///   `t / max|a|`, `t / min|a|`, `(2t - 1) / (2 min|a|)` (`t = 1..5`, when the
    ///   dynamism is at most 1e5) and 1, the first rounding `sum ceil(s a_j) y_j >=
    ///   ceil(s rhs)` whose coefficients relative to its side are nowhere larger and
    ///   somewhere smaller replaces the row.
    ///
    /// Departures, recorded: HiGHS reads activity bounds that include implied column
    /// bounds; here the column bounds only (fewer equations qualify). HiGHS rounds
    /// coefficients within `1e-9` of an integer and widens a side by `u_j` times the
    /// difference (or asks the rounding to exceed it); here every coefficient
    /// difference `d_j` widens the sides by `d_j`'s range over the box (a nonzero
    /// difference on an unbounded column refuses the row), and the rounded row
    /// replaces the original only when it implies it, checked with those same ranges.
    /// The new rows are added and the originals removed.
    fn int_rows(&mut self) -> bool {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        use crate::lp::highs_cutgen::integers::integral_scale;
        const SMALL: f64 = 1e-9;
        let ft = self.mip_feastol;
        // A side is taken as exact to `SMALL` (a restart's cuts are rows here, and those are
        // computed): multiplied by `s`, that is what a rounding must leave it.
        let margin = |s: f64| ft.max(SMALL * s);
        let mut changed = false;
        let nrows = self.rows.len();
        for r in 0..nrows {
            if r % 256 == 0 && self.out_of_time() {
                break;
            }
            if !self.row_alive[r] || self.infeasible {
                continue;
            }
            let (ri, rv) = (self.rows[r].0.clone(), self.rows[r].1.clone());
            let len = ri.len();
            if len < 2 || !ri.iter().any(|&j| self.is_int[j]) {
                continue;
            }
            let (lo, up) = (self.lo[r], self.up[r]);
            if lo == up {
                if len < 3 || !lo.is_finite() {
                    continue;
                }
                // Simple probing on the equation.
                let (mut mn, mut mx, mut mag) = (0.0f64, 0.0f64, 0.0f64);
                let mut finite = true;
                for (&j, &a) in ri.iter().zip(&rv) {
                    let (l, u) = (self.l[j], self.u[j]);
                    // A free column whose reach `|a| (u - l)` is round-off is not pushed
                    // to a bound by the equation, but the substitution below would pin
                    // it to one: measured, a 4.4e-16 entry made presolve report -8
                    // against a true -11 (`presolve_never_divides_by_a_noise_coefficient`).
                    // Such a row is left alone.
                    if !l.is_finite() || !u.is_finite() || (l != u && (a * (u - l)).abs() <= SMALL)
                    {
                        finite = false;
                        break;
                    }
                    mn += (a * l).min(a * u);
                    mx += (a * l).max(a * u);
                    mag += (a * l).abs().max((a * u).abs());
                }
                // The equation forces every other column to a bound only if both tests
                // hold exactly: a residual leaves the others that much play, which in
                // column units is `residual / |a_j|`. An absolute `1e-9` let
                // `h b + h y + h z = h` (`h = 2^-16`, `y <= 0.5 + h`) through on a
                // residual `h^2`, pinned `y + z = 1 + h` at `b = 0` and cut the optimum
                // (#2755). Accept only what the sums' own round-off can explain, never
                // more than the old `SMALL`.
                let tol = SMALL.min(4.0 * f64::EPSILON * (len as f64 + 4.0) * (mag + up.abs()));
                if !finite || (mn + mx - 2.0 * up).abs() > 2.0 * tol {
                    continue;
                }
                let half = mx - up;
                let Some(pb) = (0..len).find(|&p| {
                    let j = ri[p];
                    self.is_int[j]
                        && (self.u[j] - self.l[j] - 1.0).abs() <= ft
                        && (rv[p].abs() - half).abs() <= tol
                }) else {
                    continue;
                };
                if (0..len).any(|p| p != pb && self.locked[ri[p]]) {
                    continue;
                }
                let (b, ab, lb) = (ri[pb], rv[pb], self.l[ri[pb]]);
                // x_i = c0 + f x_b for every other column, from the bounds as they are.
                let subs: Vec<(usize, f64, f64)> = (0..len)
                    .filter(|&p| p != pb && self.l[ri[p]] != self.u[ri[p]])
                    .map(|p| {
                        let (j, a) = (ri[p], rv[p]);
                        let (l, u) = (self.l[j], self.u[j]);
                        // Same sign as a_b: x_b at its upper bound puts x_j where it
                        // lowers the activity's distance the same way (HiGHS
                        // `remDoubletonEq`, direction 1: x_j = u + (l - u)(x_b - l_b)).
                        let f = if (a > 0.0) == (ab > 0.0) {
                            l - u
                        } else {
                            u - l
                        };
                        let bound = if (a > 0.0) == (ab > 0.0) { u } else { l };
                        (j, bound - f * lb, f)
                    })
                    .collect();
                self.row_alive[r] = false;
                for (j, c0, f) in subs {
                    if !self.col_alive[j] {
                        continue;
                    }
                    self.ops.push(PostOp::Subst {
                        s: j,
                        t: b,
                        a: 1.0,
                        b: -f,
                        rhs: c0,
                    });
                    self.substitute_col(j, b, c0, f);
                    self.stats.eq_probed_cols += 1;
                }
                self.stats.eq_probed_rows += 1;
                changed = true;
                continue;
            }
            if !ri.iter().all(|&j| self.is_int[j]) {
                continue;
            }
            let s = integral_scale(
                &rv,
                if lo == -INF { ft } else { SMALL },
                if up == INF { ft } else { SMALL },
            );
            if s != 0.0 && s.is_finite() {
                // sum ic x = sum s a x + sum d x, d = ic - s a: sum d x in [dlo, dhi].
                let mut ic = Vec::with_capacity(len);
                let (mut dlo, mut dhi, mut maxv) = (0.0f64, 0.0f64, 0.0f64);
                let mut ok = true;
                for (&j, &a) in ri.iter().zip(&rv) {
                    let sa = s * a;
                    let c = sa.round();
                    let d = c - sa;
                    if d != 0.0 {
                        let (l, u) = (self.l[j], self.u[j]);
                        if !l.is_finite() || !u.is_finite() {
                            ok = false;
                            break;
                        }
                        dlo += (d * l).min(d * u);
                        dhi += (d * l).max(d * u);
                    }
                    maxv = maxv.max(c.abs());
                    ic.push(c);
                }
                if !ok || ic.contains(&0.0) {
                    continue;
                }
                // Valid: lo s + dlo <= sum ic x <= up s + dhi, rounded inward.
                let rup = if up < INF {
                    (up * s + dhi + margin(s)).floor()
                } else {
                    INF
                };
                let rlo = if lo > -INF {
                    (lo * s + dlo - margin(s)).ceil()
                } else {
                    -INF
                };
                if rlo > rup + 0.5 {
                    self.infeasible = true;
                    return false;
                }
                // It implies the original when s a x = ic x - d x stays in [lo s, up s]:
                // rup - dlo <= up s and rlo - dhi >= lo s (each side must also have moved).
                let up_t = up < INF && rup - dlo <= up * s - SMALL * (1.0 + (up * s).abs());
                let lo_t = lo > -INF && rlo - dhi >= lo * s + SMALL * (1.0 + (lo * s).abs());
                let up_ok = up == INF || rup - dlo <= up * s;
                let lo_ok = lo == -INF || rlo - dhi >= lo * s;
                let accept = up_ok
                    && lo_ok
                    && if lo > -INF && up < INF {
                        up_t && lo_t
                    } else {
                        up_t || lo_t
                    };
                if !accept {
                    continue;
                }
                let back = if maxv > 1000.0 && s > 100.0 {
                    1.0 / s
                } else {
                    1.0
                };
                let nrv: Vec<f64> = ic.iter().map(|&c| c * back).collect();
                self.row_alive[r] = false;
                self.push_row(ri, nrv, rlo * back, rup * back);
                self.stats.int_scaled_rows += 1;
                changed = true;
                continue;
            }
            if lo > -INF && up < INF {
                continue; // ranged: HiGHS's `!isRanged(row)`
            }
            // Chvatal-Gomory: as `dir * row >= rhs`, columns shifted / complemented so
            // that `y_j >= 0`, coefficients `|a_j|`.
            // The shifts are summed exactly: a bound of `1e9` rounds an `f64` side by more
            // than the margin below once the scalar has multiplied it.
            let dir = if up < INF { -1.0 } else { 1.0 };
            let mut shifted = CDouble::new(if dir < 0.0 { -up } else { lo });
            let (mut mn, mut mx) = (INF, 0.0f64);
            let mut ok = true;
            let mut ymax = Vec::with_capacity(len);
            for (&j, &a) in ri.iter().zip(&rv) {
                let v = dir * a;
                mn = mn.min(v.abs());
                mx = mx.max(v.abs());
                let (l, u) = (self.l[j], self.u[j]);
                if v < 0.0 && u.is_finite() {
                    shifted -= CDouble::new(v) * u;
                } else if v > 0.0 && l.is_finite() {
                    shifted -= CDouble::new(v) * l;
                } else {
                    ok = false;
                    break;
                }
                ymax.push(u - l);
            }
            if !ok {
                continue;
            }
            let rhs = shifted.to_f64();
            let mut scalars = vec![1.0f64];
            if mx / mn <= 1e5 {
                for t in 1..=5 {
                    let t = t as f64;
                    scalars.extend([t / mx, t / mn, (2.0 * t - 1.0) / (2.0 * mn)]);
                }
            }
            scalars.sort_by(|a, b| a.partial_cmp(b).unwrap());
            scalars.dedup();
            let mut found: Option<(Vec<f64>, f64)> = None;
            for &sc in &scalars {
                let rr = (shifted * sc - margin(sc)).to_f64().ceil();
                if rr <= ft {
                    continue;
                }
                let ratio = rhs / rr;
                let (mut better, mut worse) = (false, false);
                let mut deficit = 0.0f64;
                let mut cs = Vec::with_capacity(len);
                for (p, &a) in rv.iter().enumerate() {
                    let v = CDouble::new(a.abs()) * sc;
                    let c = (v - 1e-14).to_f64().ceil();
                    let short = (v - c).to_f64();
                    if short > 0.0 {
                        // A coefficient rounded down by noise: its shortfall over y's
                        // range must stay negligible (HiGHS's kHighsTiny).
                        deficit += short * ymax[p];
                    }
                    let th = c * ratio;
                    if a.abs() < th - SMALL {
                        worse = true;
                        break;
                    }
                    if a.abs() > th + SMALL {
                        better = true;
                    }
                    cs.push(c);
                }
                if worse || !better || !deficit.is_finite() || deficit > SMALL {
                    continue;
                }
                found = Some((cs, rr));
                break;
            }
            let Some((cs, rr)) = found else { continue };
            // Undo: complemented y = u - x has coefficient -c on x and moves c u off the
            // side, shifted y = x - l moves c l onto it; then back to the row's sense.
            let mut side = rr;
            let mut exact = rr.abs();
            let mut nrv = Vec::with_capacity(len);
            for (p, (&j, &a)) in ri.iter().zip(&rv).enumerate() {
                let v = dir * a;
                let mut c = cs[p];
                if v < 0.0 {
                    c = -c;
                    side += c * self.u[j];
                } else {
                    side += c * self.l[j];
                }
                nrv.push(dir * c);
                exact = exact.max(side.abs());
            }
            if exact >= (1u64 << 53) as f64 {
                continue; // the integers above no longer add exactly
            }
            let side = dir * side;
            self.row_alive[r] = false;
            if dir < 0.0 {
                self.push_row(ri, nrv, -INF, side);
            } else {
                self.push_row(ri, nrv, side, INF);
            }
            self.stats.cg_rows += 1;
            changed = true;
        }
        if changed {
            for k in 0..self.n {
                if self.impl_l[k].1 != usize::MAX && !self.row_alive[self.impl_l[k].1] {
                    self.impl_l[k] = (-INF, usize::MAX);
                }
                if self.impl_u[k].1 != usize::MAX && !self.row_alive[self.impl_u[k].1] {
                    self.impl_u[k] = (INF, usize::MAX);
                }
            }
            self.epoch += 1;
        }
        changed
    }

    /// HiGHS 1.16 `detectParallelRowsAndCols`'s nearly-parallel case
    /// (`HPresolveParallelRowsAndCols.cpp`, `equalityRowAddition`): two rows parallel on
    /// their columns that are not singletons, one of them an equation and at least one
    /// holding singleton columns. The equation, times the ratio, is subtracted from the
    /// other row, which keeps only the singletons (its own and the equation's), so it
    /// becomes a singleton row, a doubleton equation or a row of singletons for the rules
    /// that follow. HiGHS's conditions: if either row has more than one singleton, the
    /// row with none must be an equation; else, if their singleton counts differ, one
    /// must be an equation; two inequalities with one singleton each are left (HiGHS's
    /// own `todo`). The row of `i` (the later row) is the one added when it is an
    /// equation, as in HiGHS. Adding a multiple of an equation keeps the feasible set.
    ///
    /// Departures, recorded: HiGHS accepts a common coefficient within `1e-9`
    /// (absolute) of parallel and drops the difference; here the test is the
    /// parallel-rows one (`1e-12`, relative with a floor of 1) and a nonzero difference
    /// `d_j` either widens the sides by its reach `|d_j| max(|l_j|, |u_j|)` (bounded
    /// column) or stays as an entry (unbounded), so nothing is lost. Each row takes
    /// part in at most one addition per call (singleton counts are taken at the start;
    /// the next pass sees the new rows). The rewritten row is a new row with the old
    /// one removed.
    fn near_parallel_eq_addition(&mut self) -> bool {
        let nrows = self.rows.len();
        let mut cnt = vec![0usize; self.n];
        for r in 0..nrows {
            if self.row_alive[r] {
                for &j in &self.rows[r].0 {
                    cnt[j] += 1;
                }
            }
        }
        let single = |w: &Work, j: usize| cnt[j] == 1 && w.col_alive[j] && w.l[j] != w.u[j];
        let mut used = vec![false; nrows];
        let mut seen: HashMap<Vec<(usize, i64)>, Vec<usize>> = HashMap::new();
        let mut changed = false;
        for i in 0..nrows {
            if !self.row_alive[i] || self.rows[i].0.len() < 2 {
                continue;
            }
            let mut core: Vec<(usize, f64)> = Vec::new();
            let mut ns_i = 0usize;
            for (&j, &a) in self.rows[i].0.iter().zip(&self.rows[i].1) {
                if single(self, j) {
                    ns_i += 1;
                } else {
                    core.push((j, a));
                }
            }
            if core.is_empty() {
                continue;
            }
            core.sort_by_key(|e| e.0);
            let s0 = core[0].1;
            let key: Vec<(usize, i64)> = core
                .iter()
                .map(|&(j, a)| (j, ((a / s0) * 1e9).round() as i64))
                .collect();
            let eq = |w: &Work, r: usize| w.lo[r] == w.up[r] && w.lo[r].abs() < INF;
            let cands = seen.get(&key).cloned().unwrap_or_default();
            let mut done = false;
            for c in cands {
                if used[c] || !self.row_alive[c] {
                    continue;
                }
                let mut core_c: Vec<(usize, f64)> = Vec::new();
                let mut ns_c = 0usize;
                for (&j, &a) in self.rows[c].0.iter().zip(&self.rows[c].1) {
                    if single(self, j) {
                        ns_c += 1;
                    } else {
                        core_c.push((j, a));
                    }
                }
                if ns_i == 0 && ns_c == 0 {
                    continue; // exactly parallel: the parallel-rows rule's case
                }
                if ns_i > 1 || ns_c > 1 {
                    if !((ns_i == 0 && eq(self, i)) || (ns_c == 0 && eq(self, c))) {
                        continue;
                    }
                } else if ns_i != ns_c {
                    if !eq(self, i) && !eq(self, c) {
                        continue;
                    }
                } else {
                    continue; // one singleton each: HiGHS's `todo`
                }
                core_c.sort_by_key(|e| e.0);
                if core_c.len() != core.len() {
                    continue;
                }
                // a_c = lam a_i on the core.
                let lam = core_c[0].1 / core[0].1;
                let close = core.iter().zip(&core_c).all(|(&(j0, a0), &(j1, a1))| {
                    j0 == j1 && (a1 - lam * a0).abs() <= 1e-12 * a1.abs().max(1.0)
                });
                if !close {
                    continue;
                }
                // stay: the equation added; rem: the row it is added to, as rem - s stay.
                let (stay, rem, s) = if eq(self, i) {
                    (i, c, lam)
                } else {
                    (c, i, 1.0 / lam)
                };
                let rhs = self.lo[stay];
                let stay_core: HashMap<usize, f64> = if stay == i {
                    core.iter().copied().collect()
                } else {
                    core_c.iter().copied().collect()
                };
                let (mut nri, mut nrv) = (Vec::new(), Vec::new());
                let mut delta = 0.0f64;
                for (&j, &a) in self.rows[rem].0.iter().zip(&self.rows[rem].1) {
                    match stay_core.get(&j) {
                        None => {
                            nri.push(j);
                            nrv.push(a);
                        }
                        Some(&b) => {
                            let d = a - s * b;
                            if d == 0.0 {
                                continue;
                            }
                            let reach = self.l[j].abs().max(self.u[j].abs());
                            if reach.is_finite() && reach < INF {
                                delta += d.abs() * reach;
                            } else {
                                nri.push(j);
                                nrv.push(d);
                            }
                        }
                    }
                }
                for (&j, &b) in self.rows[stay].0.iter().zip(&self.rows[stay].1) {
                    if !stay_core.contains_key(&j) {
                        nri.push(j);
                        nrv.push(-s * b);
                    }
                }
                let delta = if delta > 0.0 {
                    delta * (1.0 + 1e-12) + f64::MIN_POSITIVE
                } else {
                    0.0
                };
                let nlo = if self.lo[rem] > -INF {
                    self.lo[rem] - s * rhs - delta
                } else {
                    -INF
                };
                let nup = if self.up[rem] < INF {
                    self.up[rem] - s * rhs + delta
                } else {
                    INF
                };
                self.row_alive[rem] = false;
                self.push_row(nri, nrv, nlo, nup);
                used[stay] = true;
                used[rem] = true;
                self.stats.parallel_eq_added += 1;
                changed = true;
                done = true;
                break;
            }
            if !done {
                seen.entry(key).or_default().push(i);
            }
        }
        if changed {
            for k in 0..self.n {
                if self.impl_l[k].1 != usize::MAX && !self.row_alive[self.impl_l[k].1] {
                    self.impl_l[k] = (-INF, usize::MAX);
                }
                if self.impl_u[k].1 != usize::MAX && !self.row_alive[self.impl_u[k].1] {
                    self.impl_u[k] = (INF, usize::MAX);
                }
            }
            self.epoch += 1;
        }
        changed
    }
}

/// `DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST` (#2433): each pass runs the aggregator over
/// the equality rows after its row sweep, so every doubleton equation of the sweep is
/// substituted first, in HiGHS's order (`HPresolve::presolve` runs `fastPresolveLoop`,
/// whose `removeDoubletonEquations` substitutes the doubletons, before `aggregator`).
/// `=0` restores the aggregator inside the row sweep, where an equality row of three or
/// more entries is aggregated as soon as the sweep reaches it.
///
/// The order decides which column a row is used to eliminate, and so the scale of what
/// is left. Measured on the `portfol_roundlot` OA masters (#2433): `sum_i x_i = 1` with
/// round lots `z_i = L_i x_i` (`L_i` up to 1e5). The sweep reached the sum row first and
/// eliminated `x_0` through it, then each lot row in turn, and the last lot row came out
/// as `z_7 + sum_i (78000 / L_i) z_i = 78000`: all integer, 78,000 times the scale of
/// the sum row. A node LP meets that row within its slack's 5e-7, which holds `sum x`
/// to about 6e-12 where the original rows accept 2e-6, so only exact lattice points
/// were reachable: RENS proved its neighbourhoods empty and one master ran 239,407
/// nodes. With the doubletons first each `x_i = z_i / L_i` is substituted and the sum
/// row keeps its own scale, as in HiGHS's presolve. Garbage is refused.
///
/// Panels (#2434): OA route, 59 instances at 30 s, certified 15 -> 16 and total wall
/// 254 -> 218 s; MIPLIB-38 at 20 s on the in-house driver, certified 29 = 29. The one
/// incumbent that moved the wrong way there is `neos-2624317-amur`: 10.88 -> 25.00 at
/// 20 s (2 of 2 runs), 11.17 at 60 s, uncertified in both arms (oracle 3.52, bound 0).
/// It is a trajectory change, not a lost certificate; do not rediscover it as one.
///
/// Retiring `=0` needs a new fixture for `test_2354_presolve_repair.py`: under this
/// order its captured master no longer reaches the postsolve repair path, so that
/// test's "repair" arm pins `=0` and would lose its only route to the repair.
fn doubletons_first_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST") {
        Err(_) => true,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            other => panic!(
                "DISCOPT_MILP_PRESOLVE_DOUBLETONS_FIRST={other:?} is not recognized \
                 (expected 1 or 0). Refusing rather than silently picking an arm."
            ),
        },
    }
}

/// Presolve `f` with feasibility tolerance `feastol`, running the rule set to a
/// fixpoint (at most `max_passes` passes).
pub fn presolve(f: &RowForm, feastol: f64, max_passes: usize) -> Presolved {
    presolve_opts(f, feastol, max_passes, false, false)
}

/// `presolve` with the opt-in rules: `implied_int` runs HiGHS's implied-integer
/// detection after the last pass ([`Work::detect_implied_integers`]); `sparsify` runs
/// HiGHS's sparsify (`Work::sparsify`) once, at the first pass that removes at most
/// 0.05 % of the rows and of the columns (HiGHS runs it when its reduction since the last
/// size checkpoint is at most 0.05 %), and the passes continue after it when it changed a
/// row.
pub fn presolve_opts(
    f: &RowForm,
    feastol: f64,
    max_passes: usize,
    implied_int: bool,
    sparsify: bool,
) -> Presolved {
    presolve_until(f, feastol, max_passes, implied_int, sparsify, None)
}

/// `presolve_opts` that stops at `deadline`: between rows and between passes, so every
/// reduction applied is complete and the result is a valid, less reduced problem
/// (`stats.deadline_stopped`). Sparsify and implied-integer detection are skipped once
/// it has passed.
pub fn presolve_until(
    f: &RowForm,
    feastol: f64,
    max_passes: usize,
    implied_int: bool,
    sparsify: bool,
    deadline: Option<crate::clock::Instant>,
) -> Presolved {
    presolve_locked(
        f,
        feastol,
        max_passes,
        implied_int,
        sparsify,
        deadline,
        None,
        false,
    )
}

/// [`presolve_until`] for a caller that solves the reduced problem and does not check the
/// answer on the original one: every solution of the reduced problem is one of the
/// original, to the tolerances, and costs that cancel leave nothing. That is so only with
/// all of `form.is_int` integral, [`Presolved::implied_int_cols`] too.
///
/// The others take a column out by substitution, bounds and all, when the rows imply its
/// bounds, and read the other columns' bounds in those rows as the rows imply them. Two
/// such bounds can each rest on the other: from `x - z + b = 4`, `y + z <= -6` and
/// `y + 3.5 z - b = 8` with `x >= -1`, `z <= 1` and a binary `b`, `z <= 1` gives a bound on
/// `y` which gives `z <= 1`. The reduced problem is then a relaxation (here it has a
/// solution, `z = 6`, and the original has none). This one reads only the bounds that the
/// columns have, so it can leave more of the problem.
pub fn presolve_exact(
    f: &RowForm,
    feastol: f64,
    max_passes: usize,
    implied_int: bool,
    sparsify: bool,
    deadline: Option<crate::clock::Instant>,
) -> Presolved {
    presolve_impl_locked(
        f,
        feastol,
        max_passes,
        implied_int,
        sparsify,
        deadline,
        true,
        presolve_probing_enabled(),
        presolve_dual_fix_probing_enabled(),
        presolve_dual_implied_eq_enabled(),
        None,
        None,
        (true, false),
    )
}

/// [`presolve_until`] of a model with constraints beside its rows on the `locked` columns
/// (`bnb::convex_terms`): valid for the model with them, whatever they are.
///
/// Two kinds of reduction are not valid then, and are kept off those columns. One argues
/// that some optimal solution has a property, by moving columns (dual fixing, dominated
/// and parallel columns, stuffing, forcing columns, Fourier-Motzkin, implied integers from
/// intervals, inequalities turned into equations): it may move only columns that no hidden
/// constraint holds. The other removes a column by substitution, after which a hidden
/// constraint on it could not be written on one column any more. So a locked column is
/// either kept, `x = col_scale x' + col_offset`, or fixed at a value every feasible point
/// has ([`Presolved::column_map`]). HiGHS's dual-fix probing is off: it counts row locks.
///
/// `bounded` says that the relaxation of `f` is proven to have a finite optimum. A cost that
/// is only rounding is then dropped where the column has no bound to stop it
/// ([`PresolveStats::noise_costs`]).
#[allow(clippy::too_many_arguments)]
pub fn presolve_locked(
    f: &RowForm,
    feastol: f64,
    max_passes: usize,
    implied_int: bool,
    sparsify: bool,
    deadline: Option<crate::clock::Instant>,
    locked: Option<&[bool]>,
    bounded: bool,
) -> Presolved {
    presolve_impl_locked(
        f,
        feastol,
        max_passes,
        implied_int,
        sparsify,
        deadline,
        true,
        presolve_probing_enabled(),
        presolve_dual_fix_probing_enabled() && locked.is_none(),
        presolve_dual_implied_eq_enabled(),
        None,
        locked,
        (false, bounded),
    )
}

/// `DISCOPT_MILP_PRESOLVE_PROBING`: HiGHS's presolve probing with `finaliseProbing`'s
/// problem edits ([`Work::probing`]). **Default ON** since its §5 panel
/// (highs-mip-replacement-plan 8.38: 0 problems over 224 solves, certified 19 -> 20,
/// incumbents 87 -> 89, dual gap unchanged; HiGHS runs it by default, bar 2's
/// faithful-component clause); `=0` opts out. Read per presolve, refusing garbage.
fn presolve_probing_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_PROBING") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_PROBING={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_DUAL_FIX_PROBING`: HiGHS 1.16's dual-fix probing inside
/// presolve probing (`kPresolveRuleDualFixProbing`). **Default ON** since its §5 panel
/// (highs-mip-replacement-plan 8.39: 0 problems over 224 solves, certified 19 -> 20,
/// incumbents 89 = 89, bounds better on 16 / worse on 11, wall equal; HiGHS runs it by
/// default, bar 2's faithful-component clause); `=0` opts out. Read per presolve,
/// refusing garbage.
fn presolve_dual_fix_probing_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_DUAL_FIX_PROBING") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_DUAL_FIX_PROBING={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_FORCING_COLS`: HiGHS's forcing columns
/// ([`Work::forcing_cols`]). Default ON since its §5 panel (2026-12-05); `=0` opt-out.
/// Read per presolve,
/// refusing garbage.
fn presolve_forcing_cols_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_FORCING_COLS") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_FORCING_COLS={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_MIP_FEASTOL`: the absolute feasibility tolerance of the
/// HiGHS-ported rules, default 1e-6, HiGHS's `mip_feasibility_tolerance`, which its MIP
/// presolve uses as `primal_feastol` (`HPresolve::setInput`): integer bounds rounded
/// `ceil(lo - t)` / `floor(up + t)` ([`Work::tighten`], `eq_gcd`, scaled rows),
/// implied-bound and redundancy tests, Fourier-Motzkin, and the probing domain. `=1e-9`
/// restores the earlier value. #2225: at 1e-9 a bound of `1e-8` from roundoff became
/// `1`, and presolve called sets infeasible that HiGHS, presolve on or off, at 1e-6 or
/// 1e-9, finds feasible (7 of 7 captured MIPcc27 IIS probes, `dell` and `kedron`).
/// The relative reduction tolerance ([`Work::tol`], `feastol * (1 + |v|)`) keeps 1e-9:
/// at 1e-6 it widened a row with a right-hand side of `2^40` by about 1e6 and returned a
/// point violating it (`test_sweep_rust_presolve_fbbt_rounding.py`). Read once; garbage
/// is refused.
fn presolve_mip_feastol() -> f64 {
    use std::sync::OnceLock;
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(
        || match std::env::var("DISCOPT_MILP_PRESOLVE_MIP_FEASTOL") {
            Err(_) => 1e-6,
            Ok(v) => match v.trim().parse::<f64>() {
                Ok(x) if x.is_finite() && x > 0.0 => x,
                _ => panic!("DISCOPT_MILP_PRESOLVE_MIP_FEASTOL={v:?} is not a positive number"),
            },
        },
    )
}

/// `DISCOPT_MILP_PRESOLVE_DUAL_IMPLIED_EQ`: turn inequality rows whose row-dual sign
/// is implied into equations ([`Work::dual_implied_equations`], HiGHS's
/// `isDualImpliedFree` / `isImpliedEquationAt*` feeding its aggregator). Default ON since
/// its §5 panel (2026-12-05); `=0` opt-out. Read per presolve, refusing garbage.
fn presolve_dual_implied_eq_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_DUAL_IMPLIED_EQ") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_DUAL_IMPLIED_EQ={other:?}: expected 0 or 1"),
        },
    }
}

thread_local! {
    /// In a test, list an entry that comes back into a row anew, as before
    /// [`Work::list_entry`].
    static RELIST_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_FORCING_COLS` (env vars race between
    /// parallel tests).
    static FORCING_COLS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_ZERO_COST_SINGLETON`.
    pub(crate) static ZERO_COST_SINGLETON_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_STRENGTHEN_INEQ`.
    static STRENGTHEN_INEQ_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_COL_STUFFING`.
    static COL_STUFFING_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_FOURIER_MOTZKIN`.
    pub(crate) static FM_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_INT_ROWS`.
    pub(crate) static INT_ROWS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_EQ_GCD`.
    pub(crate) static EQ_GCD_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_DOMCOL_FIX`.
    pub(crate) static DOMCOL_FIX_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_SCALE_MIP`.
    pub(crate) static SCALE_MIP_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_PARALLEL_EQ_ADD`.
    pub(crate) static PARALLEL_EQ_ADD_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_NORMALISE_CLIQUE_ROWS`.
    pub(crate) static NORMALISE_CLIQUE_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_LIFTING_FOR_PROBING`.
    pub(crate) static LIFTING_TEST: std::cell::Cell<Option<i8>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_VAR_BOUND_AGG`.
    pub(crate) static VAR_BOUND_AGG_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_ENUMERATION`.
    static ENUMERATION_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT`.
    static EARLY_IMPLINT_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test override of `DISCOPT_MILP_PRESOLVE_PROBING_REPEAT`.
    static PROBING_REPEAT_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `DISCOPT_MILP_PRESOLVE_ZERO_COST_SINGLETON` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS's
/// zero-cost singleton rule ([`Work::zero_cost_singletons`]) in every pass.
fn presolve_zero_cost_singleton_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_ZERO_COST_SINGLETON") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_ZERO_COST_SINGLETON={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_STRENGTHEN_INEQ` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS's
/// `strengthenInequalities` ([`Work::strengthen_inequalities`]) in every pass.
fn presolve_strengthen_ineq_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_STRENGTHEN_INEQ") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_STRENGTHEN_INEQ={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_COL_STUFFING` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS's
/// singleton column stuffing ([`Work::col_stuffing`]) in every pass.
fn presolve_col_stuffing_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_COL_STUFFING") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_COL_STUFFING={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_FOURIER_MOTZKIN` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS 1.16's
/// `fourierMotzkin` ([`Work::fourier_motzkin`]), once, after the first pass (HiGHS runs
/// it once per MIP presolve, after its first fast presolve loop).
fn presolve_fm_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_FOURIER_MOTZKIN") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_FOURIER_MOTZKIN={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_EQ_GCD` (default ON since its section 5 panel, 2026-12-06; `=0`
/// opt-out): HiGHS 1.16 `rowPresolve`'s column transforms on a (nearly) all-integer
/// equation ([`Work::eq_gcd`]: the gcd substitution `x = d z + b`, and a lone continuous
/// column scaled into an implied integer), which HiGHS runs on every equation it presolves.
fn presolve_eq_gcd_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_EQ_GCD") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_EQ_GCD={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_INT_ROWS` (default ON since its section 5 panel, 2026-12-06; `=0`
/// opt-out): HiGHS 1.16 `rowPresolve`'s single-row MIP steps ([`Work::int_rows`]: simple
/// probing on an equation, integral scaling with rounded sides, Chvatal-Gomory
/// strengthening), which HiGHS runs on every row it presolves.
fn presolve_int_rows_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_INT_ROWS") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_INT_ROWS={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_DOMCOL_FIX` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): the fixing cases of HiGHS 1.16's `dominatedColumns` the pairwise rule
/// lacked (a dominating bound implied by the rows, a common clique, either for columns of
/// different types) and its rerun after probing found cliques (`domcolAfterProbing`).
/// Measured cost: nu25-pr12 certifies in 31.9 s against 11.8 s without it (244 nodes
/// against 49); kept on as a HiGHS default.
fn presolve_domcol_fix_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_DOMCOL_FIX") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_DOMCOL_FIX={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_SCALE_MIP` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS 1.16's `scaleMIP` ([`scale_mip`]), which HiGHS runs on every MIP
/// presolve.
fn presolve_scale_mip_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_SCALE_MIP") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_SCALE_MIP={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_PARALLEL_EQ_ADD` (default ON since its section 5 panel,
/// 2026-12-06; `=0` opt-out): HiGHS 1.16's nearly-parallel rows case
/// ([`Work::near_parallel_eq_addition`]), which HiGHS runs by default inside
/// `detectParallelRowsAndCols`.
fn presolve_parallel_eq_add_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_PARALLEL_EQ_ADD") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => {
                panic!("DISCOPT_MILP_PRESOLVE_PARALLEL_EQ_ADD={other:?}: expected 0 or 1")
            }
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_NORMALISE_CLIQUE_ROWS` (default ON since its section 5 panel,
/// 2026-12-06; `=0` opt-out): HiGHS 1.16's `normaliseCliqueRows`
/// ([`Work::normalise_clique_rows`]) at the first probing call, as HiGHS's `prepareProbing`
/// runs it (on for a MIP).
fn presolve_normalise_clique_rows_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_NORMALISE_CLIQUE_ROWS") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => {
                panic!("DISCOPT_MILP_PRESOLVE_NORMALISE_CLIQUE_ROWS={other:?}: expected 0 or 1")
            }
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_LIFTING_FOR_PROBING` (default OFF, as in HiGHS): HiGHS 1.16's
/// lifting for probing ([`Work::lifting_for_probing_apply`]) at `mip_lifting_for_probing
/// = 1` (fill-in allowed). Level `0` (existing entries only) is `Work::lifting_for_probing
/// = 0`, reachable from code and tests. Kept as a documented opt-in: HiGHS ships it off,
/// and its section 5 panel (2026-12-06, 112 MIPLIB pairs at 20 s) showed no benefit (21
/// certified either way, mean gap 0.449 -> 0.455, incumbents +2/-9). A measured gain
/// would change that.
fn presolve_lifting_for_probing() -> i8 {
    let on = match std::env::var("DISCOPT_MILP_PRESOLVE_LIFTING_FOR_PROBING") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_LIFTING_FOR_PROBING={other:?}: expected 0 or 1"),
        },
    };
    if on {
        1
    } else {
        -1
    }
}

/// `DISCOPT_MILP_PRESOLVE_VAR_BOUND_AGG` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS 1.16's variable-bound extraction and aggregation
/// (`extractVarBounds` + `aggregateVarBounds`, [`Work::aggregate_var_bounds`]) at the end
/// of each probing call, as HiGHS runs it (on by default for a MIP).
fn presolve_var_bound_agg_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_VAR_BOUND_AGG") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_VAR_BOUND_AGG={other:?}: expected 0 or 1"),
        },
    }
}

/// The rule that marked an implied-integer column (`Work::implied_int_src`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImplIntSrc {
    EqGcd,
    Primal,
    Dual,
}

/// `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT` (#2674; default ON since 2026-12-21, graduated
/// with the #2674 bundle, performance-plan section 193; `=0` opts out): implied-integer detection (`Work::detect_implied_integers`) before every
/// presolve pass as well as after the last, as HiGHS converts implied integers in
/// `colPresolve` (initial sweep and each column's presolve), before `dominatedColumns`.
/// Without it, a continuous column that only becomes integral at the end is a
/// continuous partner to the dominated-column pairs, which skip integer/continuous
/// pairs (HiGHS `varsHaveSameType`). Entry evidence: on chimera_mis-01's reduced model
/// HiGHS fixes 1,100 columns by predictive bound analysis on binary / implied-integer
/// pairs (e.g. `y >= x0 + x4 - 1`, `c_y > 0`: `y = 0`), where ours fixes none.
fn presolve_early_implint_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" | "" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_ENUMERATION` (default ON since its section 5 panel, 2026-12-06;
/// `=0` opt-out): HiGHS's
/// `enumerateSolutions` (`Prober::presolve_enumeration`) before each presolve probing
/// call.
fn presolve_enumeration_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_ENUMERATION") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_ENUMERATION={other:?}: expected 0 or 1"),
        },
    }
}

/// `DISCOPT_MILP_PRESOLVE_PROBING_REPEAT` (default ON since its §5 panel, 2026-12-05;
/// `=0` opt-out): probe again,
/// as HiGHS 1.16 `HPresolve::presolve` does, while the last probing call shrank the
/// problem by more than 1% (rows or columns) or stopped early on its deletion limit, and
/// the probing contingent is not used up. Off: probe once.
fn presolve_probing_repeat_enabled() -> bool {
    match std::env::var("DISCOPT_MILP_PRESOLVE_PROBING_REPEAT") {
        Err(_) => true,
        Ok(v) => match v.trim() {
            "1" => true,
            "0" => false,
            other => panic!("DISCOPT_MILP_PRESOLVE_PROBING_REPEAT={other:?}: expected 0 or 1"),
        },
    }
}

/// `doubletons_first`: the aggregator order, `None` for [`doubletons_first_enabled`].
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn presolve_impl(
    f: &RowForm,
    feastol: f64,
    max_passes: usize,
    implied_int: bool,
    sparsify: bool,
    deadline: Option<crate::clock::Instant>,
    cache_implied_free: bool,
    probing: bool,
    probing_dual_fix: bool,
    dual_implied_eq: bool,
    doubletons_first: Option<bool>,
) -> Presolved {
    presolve_impl_locked(
        f,
        feastol,
        max_passes,
        implied_int,
        sparsify,
        deadline,
        cache_implied_free,
        probing,
        probing_dual_fix,
        dual_implied_eq,
        doubletons_first,
        None,
        (false, false),
    )
}

#[allow(clippy::too_many_arguments)]
fn presolve_impl_locked(
    f: &RowForm,
    feastol: f64,
    max_passes: usize,
    implied_int: bool,
    sparsify: bool,
    deadline: Option<crate::clock::Instant>,
    cache_implied_free: bool,
    probing: bool,
    probing_dual_fix: bool,
    dual_implied_eq: bool,
    doubletons_first: Option<bool>,
    locked: Option<&[bool]>,
    (exact, bounded): (bool, bool),
) -> Presolved {
    let mut w = Work::new(f, feastol);
    (w.exact, w.bounded) = (exact, bounded);
    if let Some(k) = locked {
        assert_eq!(k.len(), f.n, "locked columns of another model");
        w.locked.copy_from_slice(k);
    }
    w.dual_implied_eq = dual_implied_eq;
    w.forcing_cols_on = FORCING_COLS_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_forcing_cols_enabled);
    w.zero_cost_singletons_on = ZERO_COST_SINGLETON_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_zero_cost_singleton_enabled);
    w.strengthen_ineq_on = STRENGTHEN_INEQ_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_strengthen_ineq_enabled);
    w.col_stuffing_on = COL_STUFFING_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_col_stuffing_enabled);
    w.fm_on = FM_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_fm_enabled);
    w.int_rows_on = INT_ROWS_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_int_rows_enabled);
    w.eq_gcd_on = EQ_GCD_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_eq_gcd_enabled);
    w.domcol_fix_on = DOMCOL_FIX_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_domcol_fix_enabled);
    w.scale_mip_on = SCALE_MIP_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_scale_mip_enabled);
    w.parallel_eq_add_on = PARALLEL_EQ_ADD_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_parallel_eq_add_enabled);
    w.normalise_clique_rows_on = NORMALISE_CLIQUE_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_normalise_clique_rows_enabled);
    w.lifting_for_probing = LIFTING_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_lifting_for_probing);
    w.var_bound_agg_on = VAR_BOUND_AGG_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_var_bound_agg_enabled);
    w.enumeration_on = ENUMERATION_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_enumeration_enabled);
    w.deadline = deadline;
    w.cache_implied_free = cache_implied_free;
    w.probing_dual_fix = probing_dual_fix;
    if let Some(d) = doubletons_first {
        w.doubletons_first = d;
    }
    // Integer bounds rounded inward first.
    for j in 0..f.n {
        if w.is_int[j] {
            w.tighten(j, w.l[j], w.u[j]);
        }
    }
    let alive = |w: &Work| {
        (
            w.row_alive.iter().filter(|&&a| a).count(),
            w.col_alive.iter().filter(|&&a| a).count(),
        )
    };
    let mut try_sparsify = sparsify;
    let probing_repeat = PROBING_REPEAT_TEST
        .with(|t| t.get())
        .unwrap_or_else(presolve_probing_repeat_enabled);
    // HiGHS `tryProbing`.
    let mut try_probing = probing;
    // HiGHS `dependentEquationsCalled`.
    let mut domcol_after_probing = false;
    let early_implint = implied_int
        && EARLY_IMPLINT_TEST
            .with(|t| t.get())
            .unwrap_or_else(presolve_early_implint_enabled);
    // Taking such a column as continuous again drops what keeps an integer column that was
    // removed since integral: only for a caller that checks the point.
    w.implicit_int_as_highs = early_implint && !exact;
    while !w.infeasible && w.stats.passes < max_passes && !w.out_of_time() {
        w.stats.passes += 1;
        let (r0, c0) = alive(&w);
        if early_implint {
            w.detect_implied_integers();
        }
        let mut changed = w.pass();
        if !w.lists_hold("a pass") {
            break;
        }
        // HiGHS: Fourier-Motzkin once, after the first fast presolve loop.
        if w.fm_on
            && w.stats.passes == 1
            && !w.infeasible
            && !w.out_of_time()
            && w.fourier_motzkin()
        {
            changed = true;
            if !w.lists_hold("Fourier-Motzkin") {
                break;
            }
        }
        if try_sparsify && !w.infeasible && !w.out_of_time() {
            // HiGHS `problemSizeReduction`: the larger of the row and column reductions,
            // in percent, negative when rows grew (Fourier-Motzkin can add more than it
            // removes; an unsigned difference underflowed there).
            let (r1, c1) = alive(&w);
            let pct = |a: usize, b: usize| {
                if a == 0 {
                    0.0
                } else {
                    100.0 * (a as f64 - b as f64) / a as f64
                }
            };
            if pct(r0, r1).max(pct(c0, c1)) <= 0.05 {
                try_sparsify = false;
                let sparser = w.sparsify();
                if !w.lists_hold("sparsify") {
                    break;
                }
                if sparser {
                    changed = true;
                }
            }
        }
        if !changed && w.dual_implied_eq && !w.infeasible && !w.out_of_time() {
            // New equations feed the doubleton and aggregator rules: resume the passes.
            changed = w.dual_implied_equations();
        }
        if !changed {
            // HiGHS probes once the fast rules stall (`HPresolve::presolve`), then
            // resumes them on what probing left.
            if try_probing && !w.infeasible && !w.out_of_time() {
                let (r0, c0) = alive(&w);
                let changed = w.probing();
                if !w.lists_hold("probing") {
                    break;
                }
                w.stats.probing_calls += 1;
                // HiGHS: `tryProbing = probingContingent > numProbed &&
                // (problemSizeReduction() > 1.0 || probingEarlyAbort)`.
                let (r1, c1) = alive(&w);
                let pct = |a: usize, b: usize| {
                    if a == 0 {
                        0.0
                    } else {
                        // Signed: probing can leave more rows alive than before
                        // (var-bound aggregation writes clique rows).
                        100.0 * (a as f64 - b as f64) / a as f64
                    }
                };
                let carry = &w.probe_carry;
                try_probing = probing_repeat
                    && carry.contingent > carry.num_probed
                    && (pct(r0, r1).max(pct(c0, c1)) > 1.0 || carry.early_abort);
                if changed || try_probing {
                    continue;
                }
            }
            // HiGHS `domcolAfterProbing`: once probing has found cliques, dominated
            // columns once more (they can now fix through a common clique).
            if w.domcol_fix_on
                && !domcol_after_probing
                && !w.infeasible
                && !w.out_of_time()
                && w.probe_cliques
                    .as_ref()
                    .is_some_and(|(t, _)| t.num_cliques() > 0)
            {
                domcol_after_probing = true;
                if w.dominated_pairs() {
                    continue;
                }
            }
            break;
        }
    }
    if w.stats.lists_broken {
        let stats = PresolveStats {
            passes: w.stats.passes,
            lists_broken: true,
            ..Default::default()
        };
        w = Work::new(f, feastol);
        w.stats = stats;
    } else if implied_int && !w.infeasible && !w.out_of_time() {
        w.detect_implied_integers();
    }
    let keep_cols: Vec<usize> = (0..f.n).filter(|&j| w.col_alive[j]).collect();
    let mut newidx = vec![usize::MAX; f.n];
    for (k, &j) in keep_cols.iter().enumerate() {
        newidx[j] = k;
    }
    let mut rows = Vec::new();
    let (mut lo, mut up) = (Vec::new(), Vec::new());
    let (mut keep_rows, mut row_shift) = (Vec::new(), Vec::new());
    let mut row_rewritten = Vec::new();
    for r in 0..w.rows.len() {
        if !w.row_alive[r] {
            continue;
        }
        keep_rows.push(r);
        row_rewritten.push(w.row_rewritten[r]);
        row_shift.push(w.shift[r]);
        let (ri, rv) = &w.rows[r];
        rows.push((ri.iter().map(|&j| newidx[j]).collect(), rv.clone()));
        lo.push(w.lo[r]);
        up.push(w.up[r]);
    }
    let pick = |v: &Vec<f64>| keep_cols.iter().map(|&j| v[j]).collect::<Vec<f64>>();
    // Detection runs after the last pass, so every marked column is still alive.
    // Detection runs after the last pass, so its columns are alive; `eq_gcd` marks
    // columns mid-presolve, and a later rule may remove them.
    debug_assert_eq!(w.implied_int.len(), w.implied_int_src.len());
    for (&j, &src) in w.implied_int.iter().zip(&w.implied_int_src) {
        if w.col_alive[j] {
            continue;
        }
        let n = match src {
            ImplIntSrc::EqGcd => &mut w.stats.eq_implied_int,
            ImplIntSrc::Primal => &mut w.stats.implied_int_primal,
            ImplIntSrc::Dual => &mut w.stats.implied_int_dual,
        };
        assert!(*n > 0, "implied-integer count out of step");
        *n -= 1;
    }
    let mut implied_int_cols: Vec<usize> = w
        .implied_int
        .iter()
        .filter(|&&j| w.col_alive[j])
        .map(|&j| newidx[j])
        .collect();
    implied_int_cols.sort_unstable();
    let mut form = RowForm {
        n: keep_cols.len(),
        rows,
        lo,
        up,
        c: pick(&w.c),
        l: pick(&w.l),
        u: pick(&w.u),
        is_int: keep_cols.iter().map(|&j| w.is_int[j]).collect(),
    };
    let mut row_scale = vec![1.0; form.rows.len()];
    let mut col_scale: Vec<f64> = keep_cols.iter().map(|&j| w.col_aff[j].0).collect();
    let col_offset: Vec<f64> = keep_cols.iter().map(|&j| w.col_aff[j].1).collect();
    let mut ops = w.ops;
    if w.scale_mip_on && !w.infeasible {
        scale_mip(
            &mut form,
            &keep_cols,
            &mut row_scale,
            &mut col_scale,
            &mut ops,
            &mut w.stats,
        );
    }
    Presolved {
        form,
        keep_cols,
        keep_rows,
        row_shift,
        row_rewritten,
        row_scale,
        col_scale,
        col_offset,
        ops,
        offset: w.offset,
        infeasible: w.infeasible,
        stats: w.stats,
        implied_int_cols,
    }
}

/// HiGHS 1.16 `HPresolve::scaleMIP`, run as HiGHS does on its way out of presolve on a
/// MIP: every row with a continuous column is multiplied by the power of 2 nearest to
/// `1 / max |a_ij|` over its continuous entries (negated for a row with no upper side,
/// so a `>=` row becomes a `<=` row; a row whose scale is 1 is left, `>=` or not); then
/// every continuous column with entries is scaled by the power of 2 nearest to `1 / max
/// |a_ij|` over its (scaled) entries, `x_j = s x'` (cost times `s`, bounds over `s`).
/// Integer columns, implied integers included, are never scaled. Powers of 2 make every
/// product exact, so the feasible set and the objective are unchanged.
fn scale_mip(
    f: &mut RowForm,
    keep_cols: &[usize],
    row_scale: &mut [f64],
    col_scale: &mut [f64],
    ops: &mut Vec<PostOp>,
    stats: &mut PresolveStats,
) {
    let p2 = |m: f64| (-m.log2()).round().exp2();
    for r in 0..f.rows.len() {
        let (ri, rv) = &f.rows[r];
        let mut maxabs = 0.0f64;
        for (&j, &a) in ri.iter().zip(rv) {
            if !f.is_int[j] {
                maxabs = maxabs.max(a.abs());
            }
        }
        if maxabs == 0.0 || !maxabs.is_finite() {
            continue;
        }
        let mut t = p2(maxabs);
        if t == 1.0 || !t.is_finite() || t == 0.0 {
            continue;
        }
        if f.up[r] == INF {
            t = -t;
        }
        for a in f.rows[r].1.iter_mut() {
            *a *= t;
        }
        let (a, b) = (f.lo[r] * t, f.up[r] * t);
        (f.lo[r], f.up[r]) = if t > 0.0 { (a, b) } else { (b, a) };
        row_scale[r] = t;
        stats.scaled_rows += 1;
    }
    let mut colmax = vec![0.0f64; f.n];
    for (ri, rv) in &f.rows {
        for (&j, &a) in ri.iter().zip(rv) {
            colmax[j] = colmax[j].max(a.abs());
        }
    }
    let mut sc = vec![1.0f64; f.n];
    for j in 0..f.n {
        if f.is_int[j] || colmax[j] == 0.0 || !colmax[j].is_finite() {
            continue;
        }
        let s = p2(colmax[j]);
        if s == 1.0 || !s.is_finite() || s == 0.0 {
            continue;
        }
        sc[j] = s;
        f.c[j] *= s;
        f.l[j] /= s;
        f.u[j] /= s;
        col_scale[j] *= s;
        ops.push(PostOp::Scale { j: keep_cols[j], s });
        stats.scaled_cols += 1;
    }
    for (ri, rv) in f.rows.iter_mut() {
        for (&j, a) in ri.iter().zip(rv.iter_mut()) {
            *a *= sc[j];
        }
    }
}

/// `f` as free-format MPS (minimization), for diagnostics.
#[allow(clippy::needless_range_loop)]
pub fn to_free_mps(f: &RowForm) -> String {
    use std::fmt::Write;
    let mut o = String::from("NAME reduced\nROWS\n N obj\n");
    for r in 0..f.rows.len() {
        let t = match (f.lo[r].is_finite(), f.up[r].is_finite()) {
            (true, true) if f.lo[r] == f.up[r] => "E",
            (true, _) => "G",
            (false, true) => "L",
            (false, false) => "N",
        };
        let _ = writeln!(o, " {t} r{r}");
    }
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); f.n];
    for (r, (ri, rv)) in f.rows.iter().enumerate() {
        for (&j, &a) in ri.iter().zip(rv) {
            cols[j].push((r, a));
        }
    }
    o.push_str("COLUMNS\n");
    let mut in_int = false;
    for j in 0..f.n {
        if f.is_int[j] != in_int {
            let m = if f.is_int[j] { "INTORG" } else { "INTEND" };
            let _ = writeln!(o, " M{j} 'MARKER' '{m}'");
            in_int = f.is_int[j];
        }
        let _ = writeln!(o, " x{j} obj {:e}", f.c[j]);
        for &(r, a) in &cols[j] {
            let _ = writeln!(o, " x{j} r{r} {a:e}");
        }
    }
    if in_int {
        o.push_str(" Mend 'MARKER' 'INTEND'\n");
    }
    o.push_str("RHS\n");
    for r in 0..f.rows.len() {
        let v = if f.lo[r].is_finite() {
            f.lo[r]
        } else {
            f.up[r]
        };
        if v.is_finite() && v != 0.0 {
            let _ = writeln!(o, " rhs r{r} {v:e}");
        }
    }
    o.push_str("RANGES\n");
    for r in 0..f.rows.len() {
        if f.lo[r].is_finite() && f.up[r].is_finite() && f.lo[r] != f.up[r] {
            let _ = writeln!(o, " rng r{r} {:e}", f.up[r] - f.lo[r]);
        }
    }
    o.push_str("BOUNDS\n");
    for j in 0..f.n {
        let (l, u) = (f.l[j], f.u[j]);
        if l == u {
            let _ = writeln!(o, " FX bnd x{j} {l:e}");
            continue;
        }
        if l.is_finite() {
            let _ = writeln!(o, " LO bnd x{j} {l:e}");
        } else {
            let _ = writeln!(o, " MI bnd x{j}");
        }
        if u.is_finite() {
            let _ = writeln!(o, " UP bnd x{j} {u:e}");
        } else {
            let _ = writeln!(o, " PL bnd x{j}");
        }
    }
    o.push_str("ENDATA\n");
    o
}

/// [`row_form_feasible`] at an absolute tolerance: every bound and row is met to
/// within `tol`, whatever its magnitude. This is HiGHS's check of a postsolved point
/// on the original model (`HighsMipSolverData::transformNewIntegerFeasibleSolution`,
/// `feasibleInOriginalSpace` against `mip_feasibility_tolerance`; HiGHS is
/// MIT-licensed, see `THIRD_PARTY_NOTICES.md`). Integrality is checked as in
/// [`row_form_feasible`].
#[allow(clippy::needless_range_loop)]
pub fn row_form_abs_feasible(f: &RowForm, x: &[f64], tol: f64) -> bool {
    for j in 0..f.n {
        if x[j] < f.l[j] - tol || x[j] > f.u[j] + tol {
            return false;
        }
        if f.is_int[j] && (x[j] - x[j].round()).abs() > 1e-5 {
            return false;
        }
    }
    for (r, (ri, rv)) in f.rows.iter().enumerate() {
        let act: f64 = ri.iter().zip(rv).map(|(&j, &a)| a * x[j]).sum();
        if act < f.lo[r] - tol || act > f.up[r] + tol {
            return false;
        }
    }
    true
}

/// Whether `x` satisfies `f`'s rows, bounds and integrality within `tol` (relative).
#[allow(clippy::needless_range_loop)]
pub fn row_form_feasible(f: &RowForm, x: &[f64], tol: f64) -> bool {
    for j in 0..f.n {
        let t = tol * (1.0 + x[j].abs());
        if x[j] < f.l[j] - t || x[j] > f.u[j] + t {
            return false;
        }
        if f.is_int[j] && (x[j] - x[j].round()).abs() > 1e-5 {
            return false;
        }
    }
    for (r, (ri, rv)) in f.rows.iter().enumerate() {
        let act: f64 = ri.iter().zip(rv).map(|(&j, &a)| a * x[j]).sum();
        let t = tol * (1.0 + act.abs());
        if act < f.lo[r] - t || act > f.up[r] + t {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2674: early implied-integer detection defaults ON (graduated with the bundle).
    #[test]
    fn early_implint_defaults_on_2674() {
        if std::env::var_os("DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT").is_none() {
            assert!(presolve_early_implint_enabled());
        }
    }

    /// Everything a presolve result carries that the driver reads, for comparisons.
    fn fingerprint(p: &Presolved) -> String {
        format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}",
            p.form,
            p.keep_cols,
            p.keep_rows,
            p.row_shift,
            p.ops,
            p.implied_int_cols,
            p.offset,
            p.infeasible
        )
    }

    /// The implied-free rejection cache answers only what the uncached rule would:
    /// cached and uncached presolve agree exactly (form, kept rows/columns, postsolve
    /// stack) on 300 random IPs and on a dense-column problem where the cache fires,
    /// with the aggregator in either order. In the doubletons-first order the caches
    /// outlive an aggregation (only what it rewrote is dropped,
    /// [`Work::forget_col_caches`]), so that arm also counts the aggregations it
    /// compared across. Counts the comparisons and the cache hits it relied on
    /// (CLAUDE.md section 6).
    #[test]
    fn implied_free_cache_is_exact() {
        let mut r = Lcg(0x5eed_cafe);
        let (mut compared, mut hits) = (0usize, 0usize);
        let mut int_hits = 0usize;
        static SCREENED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static AGGREGATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        // Returns (comparisons, cache hits, implied-integral cache hits).
        let check = |f: &RowForm| {
            let (mut n, mut h, mut hi) = (0usize, 0usize, 0usize);
            for (ii, sp, df) in [
                (false, false, true),
                (true, false, true),
                (true, true, true),
                (false, false, false),
                (true, false, false),
                (true, true, false),
            ] {
                let df = Some(df);
                let a = presolve_impl(f, 1e-9, 20, ii, sp, None, true, false, false, false, df);
                let b = presolve_impl(f, 1e-9, 20, ii, sp, None, false, false, false, false, df);
                if df == Some(true) {
                    AGGREGATED.fetch_add(a.stats.aggregated, std::sync::atomic::Ordering::Relaxed);
                }
                assert_eq!(b.stats.implied_free_cached, 0);
                assert_eq!(b.stats.implied_integral_cached, 0);
                assert_eq!(b.stats.implied_free_screened, 0);
                assert_eq!(fingerprint(&a), fingerprint(&b));
                h += a.stats.implied_free_cached;
                hi += a.stats.implied_integral_cached;
                SCREENED.fetch_add(
                    a.stats.implied_free_screened,
                    std::sync::atomic::Ordering::Relaxed,
                );
                n += 1;
            }
            (n, h, hi)
        };
        for _ in 0..300 {
            let (n, h, hi) = check(&random_ip(&mut r));
            compared += n;
            hits += h;
            int_hits += hi;
        }
        // Column 0 in 40 equality rows of three columns, bounded so no row implies its
        // bounds: rejected from every row, and the 39 repeats are the cache's.
        let k = 40;
        let mut rows = Vec::new();
        for i in 0..k {
            rows.push((vec![0, 1 + 2 * i, 2 + 2 * i], vec![1.0, 1.0, -1.0]));
        }
        let n = 1 + 2 * k;
        let mut l = vec![0.0; n];
        let mut u = vec![10.0; n];
        l[0] = 2.0;
        u[0] = 3.0;
        for j in 1..n {
            l[j] = -100.0;
            u[j] = 100.0;
        }
        let dense = RowForm {
            n,
            rows,
            lo: vec![0.0; k],
            up: vec![0.0; k],
            c: (0..n).map(|j| (j % 3) as f64 - 1.0).collect(),
            l,
            u,
            is_int: vec![true; n],
        };
        let (n, h, hi) = check(&dense);
        compared += n;
        hits += h;
        int_hits += hi;
        assert!(h > 0, "the dense column never hit the cache");
        assert_eq!(compared, 1806);
        let aggregated = AGGREGATED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(aggregated > 0, "no aggregation in the doubletons-first arm");
        assert!(hits > 0);
        assert!(int_hits > 0, "the implied-integral cache never answered");
        let screened = SCREENED.load(std::sync::atomic::Ordering::Relaxed);
        assert!(screened > 0, "the implied-free screen never decided a test");
    }

    /// An aggregation keeps the implied-free screen's row aggregates for every row it
    /// did not rewrite. The model has the shape that made each aggregator call cost
    /// ~15 ms on a VRPDDP MILP (161k rows): long equality rows whose bounded columns,
    /// each in two rows, are tested and rejected before a free column of the row is
    /// aggregated. When every aggregation invalidated every aggregate, each row's
    /// rejected candidates rebuilt all their other rows: measured here 426 builds
    /// against 79, for the same 40 aggregations and 1,070 screened tests.
    #[test]
    fn aggregation_keeps_untouched_row_aggregates() {
        let mut r = Lcg(0x2_0251_2111);
        let (m, len) = (40usize, 24usize);
        let nb = m * len / 2; // bounded columns, two rows each
        let n = nb + m; // plus one free column per row
        let mut rows: Vec<(Vec<usize>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); m];
        for j in 0..nb {
            let mut used = Vec::new();
            while used.len() < 2 {
                let q = r.below(m as u64) as usize;
                if !used.contains(&q) {
                    used.push(q);
                }
            }
            for q in used {
                rows[q].0.push(j);
                rows[q].1.push(r.int(1, 9) as f64);
            }
        }
        // The free column of row q is also in row q + 1: two rows, as many as each
        // bounded column, so the (stable) candidate order tries the bounded ones first.
        for q in 0..m {
            rows[q].0.push(nb + q);
            rows[q].1.push(1.0);
            rows[(q + 1) % m].0.push(nb + q);
            rows[(q + 1) % m].1.push(2.0);
        }
        let mut l = vec![0.0; n];
        let mut u = vec![1.0; n];
        for j in nb..n {
            l[j] = -INF;
            u[j] = INF;
        }
        let rhs: Vec<f64> = (0..m).map(|_| r.int(5, 20) as f64).collect();
        let f = RowForm {
            n,
            rows,
            lo: rhs.clone(),
            up: rhs,
            c: (0..n).map(|j| (j % 5) as f64 - 2.0).collect(),
            l,
            u,
            is_int: vec![false; n],
        };
        let p = presolve_impl(
            &f,
            1e-9,
            1,
            false,
            false,
            None,
            true,
            false,
            false,
            false,
            Some(true),
        );
        assert!(
            p.stats.aggregated >= m / 2,
            "aggregated {}",
            p.stats.aggregated
        );
        assert!(
            p.stats.implied_free_screened > 0,
            "the screen never decided a test"
        );
        assert!(
            p.stats.row_agg_builds <= 3 * m,
            "{} row aggregates built for {} aggregations over {m} rows",
            p.stats.row_agg_builds,
            p.stats.aggregated
        );
    }

    /// A deadline already past stops presolve before its first pass: no reduction, a
    /// valid problem, `deadline_stopped` recorded. With no deadline the result is
    /// `presolve_opts`'s.
    #[test]
    fn presolve_until_stops_at_the_deadline_with_a_valid_problem() {
        let mut r = Lcg(0xdead_beef);
        let mut checked = 0;
        for _ in 0..50 {
            let f = random_ip(&mut r);
            let past = crate::clock::Instant::now();
            let p = presolve_until(&f, 1e-9, 20, true, true, Some(past));
            assert!(p.stats.deadline_stopped);
            assert_eq!(p.stats.passes, 0);
            assert!(p.ops.is_empty() && !p.infeasible);
            assert_eq!(p.keep_cols.len(), f.n);
            assert_eq!(p.form.rows.len(), f.rows.len());
            let q = presolve_until(&f, 1e-9, 20, true, true, None);
            assert!(!q.stats.deadline_stopped);
            assert_eq!(
                fingerprint(&q),
                fingerprint(&presolve_opts(&f, 1e-9, 20, true, true))
            );
            checked += 1;
        }
        assert_eq!(checked, 50);
    }

    /// Propagation asked for the largest coefficient of a row at each of its entries, and
    /// did not read the clock: 1.7 s for 300 rows of 3,000 columns, and 24 s here.
    #[test]
    fn dense_rows_do_not_hold_presolve_past_its_deadline() {
        let (m, n) = (100, 20_000);
        let value = |r: usize, j: usize| 100.0 + ((r * 7 + j * 13) % 900) as f64;
        let rows: Vec<(Vec<usize>, Vec<f64>)> = (0..m)
            .map(|r| ((0..n).collect(), (0..n).map(|j| value(r, j)).collect()))
            .collect();
        let f = RowForm {
            n,
            lo: vec![-INF; m],
            up: rows
                .iter()
                .map(|(_, v)| 0.5 * v.iter().sum::<f64>())
                .collect(),
            rows,
            c: vec![-1.0; n],
            l: vec![0.0; n],
            u: vec![1.0; n],
            is_int: vec![true; n],
        };
        let begun = crate::clock::Instant::now();
        let deadline = begun + std::time::Duration::from_millis(100);
        let p = presolve_until(&f, 1e-9, 20, true, true, Some(deadline));
        let took = begun.elapsed().as_secs_f64();
        assert!(p.stats.deadline_stopped && !p.infeasible);
        assert!(took < 5.0, "{took} s");
    }

    /// A cancellation leftover between 1e-12 and `small_matrix_value` must leave the
    /// rows, relaxed by its reach, when that reach is tiny: kept, the search's root FBBT
    /// divides by it. The p0548 restart model (2026-12-07) held `1.7e-10 x_24 + s =
    /// 304.0000000001871` with `s >= 304.0000000001871` (here `x_1` for the slack); FBBT
    /// fixed binary `x_24 = 0`, cut off the optimum and certified 8763 against 8691.
    /// Over a wide column the same leftover is kept: removing it would relax the row
    /// by more than [`CANCEL_MAX_RELAX`].
    #[test]
    fn a_small_matrix_value_leftover_with_a_tiny_reach_is_removed() {
        let side = 304.000_000_000_187_1;
        let model = |u0: f64| RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![1.709_850_039_333_105e-10, 1.0])],
            lo: vec![side],
            up: vec![INF],
            c: vec![-1.0, 0.0],
            l: vec![0.0, 0.0],
            u: vec![u0, INF],
            is_int: vec![true, false],
        };
        // Binary column: the leftover goes and the side moves out by its reach, so
        // `x_0 = 1, x_1 = side - 1.7e-10` (on the original row exactly) stays feasible.
        let f = model(1.0);
        let x = [1.0, side - 1.709_850_039_333_105e-10];
        assert!(row_form_feasible(&f, &x, 1e-12));
        let mut w = Work::new(&f, 1e-9);
        w.cancel_entry(0, 0);
        assert_eq!(
            w.rows[0].0,
            vec![1],
            "the leftover was kept: {:?}",
            w.rows[0]
        );
        assert!(w.row_rewritten[0]);
        assert!(
            w.lo[0] <= x[1],
            "the relaxed side {:e} still cuts x_1 = {:e}",
            w.lo[0],
            x[1]
        );
        // Over `[0, 1e5]` the reach is 1.7e-5: kept, the row unchanged.
        let f = model(1e5);
        let mut w = Work::new(&f, 1e-9);
        w.cancel_entry(0, 0);
        assert_eq!(w.rows[0].0.len(), 2);
        assert_eq!(w.lo[0], side);
        // The helper's three cases.
        assert!(cancel_removable(5e-13, 1e5));
        assert!(cancel_removable(1.7e-10, 1.0));
        assert!(!cancel_removable(1.7e-10, 1e5));
        assert!(!cancel_removable(2e-9, 1e-3));
        assert!(!cancel_removable(5e-13, INF));
    }

    /// #2788: fixing 200 columns with `a x = +-1e8` out of a row left its side ~1e-6
    /// short after they had cancelled, and the singleton row `0.03 z <= side` that
    /// remained fixed the binary `z` at 0, so presolve removed the optimum.
    #[test]
    fn folding_large_fixed_columns_keeps_the_side_that_is_left() {
        let n = 300;
        let coef = |j: usize| {
            if (100..199).contains(&j) || j == 299 {
                0.03
            } else {
                1e4
            }
        };
        let (mut l, mut u) = (vec![1e4; n], vec![11250.0; n]);
        for j in 100..199 {
            (l[j], u[j]) = (1.0, 2.0);
        }
        for j in 199..299 {
            (l[j], u[j]) = (-1e4, -8750.0);
        }
        (l[299], u[299]) = (0.0, 1.0);
        let mut c = vec![0.0; n];
        c[299] = -1.0;
        let mut is_int = vec![false; n];
        is_int[299] = true;
        let f = RowForm {
            n,
            c,
            l,
            u,
            is_int,
            rows: vec![((0..n).collect(), (0..n).map(coef).collect())],
            lo: vec![-INF],
            up: vec![3.00001],
        };
        let p = presolve(&f, 1e-9, 10);
        assert!(!p.infeasible);
        assert_eq!(p.form.n, 0, "every column is decided by presolve");
        let x = p.postsolve(&[], n);
        assert_eq!((p.offset, x[299]), (-1.0, 1.0));
    }

    /// The folded side is the exact one to within a rounding of its own size, and an update that rounds nothing
    /// is the plain subtraction.
    #[test]
    fn sub_product_carries_what_each_step_rounds_away() {
        let (mut v, mut carry) = (0.1, (0.0, 0.0));
        for x in [1e16, 3.0, -1e16, -3.0] {
            sub_product(&mut v, &mut carry, 1.0, x);
        }
        assert!((v - 0.1).abs() <= 4.0 * f64::EPSILON, "{v}"); // plain folding gives -1
        let (mut v, mut carry) = (7.0, (0.0, 0.0));
        sub_product(&mut v, &mut carry, 2.0, 1.5);
        assert_eq!((v, carry), (4.0, (4.0, 0.0)));
        // A carry belonging to another value is not used.
        v = 1.0;
        carry = (2.0, 1e-17);
        sub_product(&mut v, &mut carry, 1.0, 0.0);
        assert_eq!((v, carry.1), (1.0, 0.0));
    }

    /// A substitution whose coefficients cancel to round-off on a large column must not
    /// drop the leftover from an inequality without relaxing it (`cancel_entry`; the
    /// class behind the portfol_roundlot OA master's false bound). Aggregating `x` out of
    /// `x - a n - b m = 0` leaves `5e-13 n` in `t - x + (a + 5e-13) n >= 0`, worth 5e-8
    /// at `n = 1e5`; the point below is feasible and must stay feasible after presolve.
    /// Dominated pairs: the same class as the row-dual rule below, raised in review of
    /// #2220. `min 1e-9 x_j + 0 x_k` over `x_j + x_k >= 1e9`, both continuous in
    /// `[0, inf)`. The optimum is 0 (all on `x_k`). An absolute 1e-9 cost tolerance reads
    /// `1e-9 <= 0 + 1e-9` as "j dominates k", fixes `x_k` at its lower bound 0, and the
    /// reduced optimum is 1 -- feasible, so no postsolve check could catch it.
    /// #2225: presolve declares infeasibility at HiGHS's `mip_feasibility_tolerance`
    /// (`VERDICT_FEASTOL`), not at its 1e-9 reduction tolerance. Two rows a point meets
    /// to 5e-9 (feasible for the search, at 1e-6) must not be called infeasible; the
    /// same rows 1e-3 short must be. Measured before the fix: both 5e-9 models came back
    /// `infeasible = true` (an IIS probe of MIPcc27 `dell` was claimed infeasible the
    /// same way, by an empty row left with `lo = 4.4e-9`).
    #[test]
    fn infeasibility_verdict_uses_the_mip_feasibility_tolerance_2225() {
        // Empty row: x fixed at 1, row x >= 1 + gap.
        let empty = |gap: f64| RowForm {
            n: 2,
            rows: vec![(vec![0], vec![1.0]), (vec![0, 1], vec![1.0, 1.0])],
            lo: vec![1.0 + gap, 0.0],
            up: vec![INF, 3.0],
            c: vec![0.0, 1.0],
            l: vec![1.0, 0.0],
            u: vec![1.0, 2.0],
            is_int: vec![false, false],
        };
        // Activity: x, y in [0.5, 1], x + y <= 1 - gap.
        let activity = |gap: f64| RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![1.0, 1.0])],
            lo: vec![-INF],
            up: vec![1.0 - gap],
            c: vec![1.0, 1.0],
            l: vec![0.5, 0.5],
            u: vec![1.0, 1.0],
            is_int: vec![false, false],
        };
        for (name, model) in [
            ("empty", &empty as &dyn Fn(f64) -> RowForm),
            ("activity", &activity),
        ] {
            let tight = presolve(&model(5e-9), 1e-9, 20);
            assert!(
                !tight.infeasible,
                "{name}: a 5e-9 gap was called infeasible"
            );
            let wide = presolve(&model(1e-3), 1e-9, 20);
            assert!(
                wide.infeasible,
                "{name}: a 1e-3 gap was not called infeasible"
            );
        }
        // Column bounds crossing by 5e-9: collapsed, not infeasible.
        let mut w = Work::new(&empty(0.0), 1e-9);
        w.tighten(1, 1.0 + 5e-9, 1.0);
        assert!(
            !w.infeasible && w.l[1] == w.u[1],
            "crossing by 5e-9: {:?}",
            (w.l[1], w.u[1])
        );
        w.tighten(1, 1.1, 1.0);
        assert!(w.infeasible, "crossing by 0.1 must be infeasible");
    }

    #[test]
    fn a_tiny_cost_difference_on_wide_columns_is_not_a_domination() {
        let f = RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![1.0, 1.0])],
            lo: vec![1e9],
            up: vec![INF],
            c: vec![1e-9, 0.0],
            l: vec![0.0, 0.0],
            u: vec![INF, INF],
            is_int: vec![false, false],
        };
        assert!(
            row_form_feasible(&f, &[0.0, 1e9], 1e-12),
            "the optimum must be feasible"
        );
        // Called directly: the whole presolve settles this model through the row-dual
        // rule first (it fixes x_j at 0, correctly), so `dominated_pairs` never sees it.
        let mut w = Work::new(&f, 1e-9);
        let changed = w.dominated_pairs();
        // x_k must still be able to reach the optimum's 1e9.
        assert!(
            w.u[1] >= 1e9 && w.l[1] <= 1e9,
            "dominated_pairs boxed x_k to [{:e}, {:e}] (changed {changed}, {:?})",
            w.l[1],
            w.u[1],
            w.stats
        );
    }

    /// #2754: `65536 t - u <= 65535`, `t` integer in `[-2^38, 2]`, `u` binary. The row
    /// admits `t = 1` (with `u = 1`). The minimum activity `-2^54 - 1` sums to `-2^54`
    /// in binary64, so `u`'s residual read 0 and propagation gave `t <= 0`.
    #[test]
    fn propagation_keeps_a_unit_lost_in_the_activity_sum() {
        for e in [36, 37, 38] {
            let f = RowForm {
                n: 2,
                rows: vec![(vec![0, 1], vec![65536.0, -1.0])],
                lo: vec![-INF],
                up: vec![65535.0],
                c: vec![-1.0, 0.0],
                l: vec![-((1u64 << e) as f64), 0.0],
                u: vec![2.0, 1.0],
                is_int: vec![true, true],
            };
            assert!(row_form_feasible(&f, &[1.0, 1.0], 0.0));
            let mut w = Work::new(&f, 1e-9);
            w.propagate();
            assert!(!w.infeasible);
            assert!(w.u[0] >= 1.0, "e = {e}: propagation gave t <= {}", w.u[0]);
            let p = presolve(&f, 1e-9, 20);
            assert!(!p.infeasible);
            if p.form.n == 0 {
                assert_eq!(p.offset, -1.0, "e = {e}: presolve settled at {}", p.offset);
            }
        }
    }

    /// #2756: the row a doubleton substitution leaves, `(e + 2^-34) t + z <= e` with
    /// `e = 2^-16`, `t` integer in `[0, 2]`, `z` in `[0, 1]`. The original model admits
    /// `t = 1, z = 0`; here it violates the row by `2^-34`, inside the row tolerance,
    /// and propagation must not floor `t <= 0.9999962` to 0.
    #[test]
    fn propagation_through_a_tiny_coefficient_keeps_the_row_tolerance() {
        let e = 2f64.powi(-16);
        let f = RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![e + 2f64.powi(-34), 1.0])],
            lo: vec![-INF],
            up: vec![e],
            c: vec![-1.0, 0.0],
            l: vec![0.0, 0.0],
            u: vec![2.0, 1.0],
            is_int: vec![true, false],
        };
        let mut w = Work::new(&f, 1e-9);
        w.propagate();
        assert!(!w.infeasible);
        assert!(w.u[0] >= 1.0, "propagation gave t <= {}", w.u[0]);
    }

    /// #2756: substituting `s` out of `11 s - 9 t = -3.5` into
    /// `583000 s - (477000 - e) t + z <= -185500 + e` (`e = 2^-16`) leaves
    /// `e t + z <= e` exactly, but `583000 * fl(9/11)` rounds one ulp off and the
    /// rewritten row read `(e + 2^-34) t + z <= e`, cutting `t = 1, z = 0`. The
    /// substitution must relax the row by its rounding so that point stays feasible.
    #[test]
    fn doubleton_substitution_relaxes_the_row_by_its_rounding() {
        let e = 2f64.powi(-16);
        // Columns: s (continuous), t (integer), z (continuous).
        let f = RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1], vec![11.0, -9.0]),
                (vec![0, 1, 2], vec![583000.0, -(477000.0 - e), 1.0]),
            ],
            lo: vec![-3.5, -INF],
            up: vec![-3.5, -185500.0 + e],
            c: vec![0.0, -1.0, 0.0],
            l: vec![-1.0, 0.0, 0.0],
            u: vec![1.0, 2.0, 1.0],
            is_int: vec![false, true, false],
        };
        assert!(row_form_feasible(&f, &[0.5, 1.0, 0.0], 0.0));
        let mut w = Work::new(&f, 1e-9);
        assert!(w.doubleton_eq(0));
        let (ri, rv) = &w.rows[1];
        let act: f64 = ri
            .iter()
            .zip(rv)
            .map(|(&k, &a)| a * [0.5, 1.0, 0.0][k])
            .sum();
        assert!(
            act <= w.up[1],
            "rewritten row {:?} <= {:e} cuts t = 1 (activity {:e})",
            rv,
            w.up[1],
            act
        );
        let p = presolve(&f, 1e-9, 20);
        assert!(!p.infeasible);
        if p.form.n == 0 {
            assert_eq!(p.offset, -1.0, "presolve settled at {}", p.offset);
        }
    }

    /// #2756, the second row an equation: `583000 s - (477000 - e) t + z = -185500 + e`.
    /// The substitution cancels `t`'s coefficient to `e + 2^-34`, so the row must become
    /// a range that keeps `t = 1, z = 0`, and presolve must not lose the optimum -1.
    #[test]
    fn doubleton_substitution_relaxes_an_equation_its_rounding_moves() {
        let e = 2f64.powi(-16);
        // Columns: s (continuous), t (integer), z (continuous).
        let f = RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1], vec![11.0, -9.0]),
                (vec![0, 1, 2], vec![583000.0, -(477000.0 - e), 1.0]),
            ],
            lo: vec![-3.5, -185500.0 + e],
            up: vec![-3.5, -185500.0 + e],
            c: vec![0.0, -1.0, 0.0],
            l: vec![-1.0, 0.0, 0.0],
            u: vec![1.0, 2.0, 1.0],
            is_int: vec![false, true, false],
        };
        assert!(row_form_feasible(&f, &[0.5, 1.0, 0.0], 0.0));
        let mut w = Work::new(&f, 1e-9);
        assert!(w.doubleton_eq(0));
        let (ri, rv) = &w.rows[1];
        let act: f64 = ri
            .iter()
            .zip(rv)
            .map(|(&k, &a)| a * [0.5, 1.0, 0.0][k])
            .sum();
        assert!(
            w.lo[1] <= act && act <= w.up[1],
            "rewritten row {:e} <= {:?} <= {:e} cuts t = 1 (activity {:e})",
            w.lo[1],
            rv,
            w.up[1],
            act
        );
        assert!(w.row_rewritten[1]);
        let p = presolve(&f, 1e-9, 20);
        assert!(!p.infeasible);
        if p.form.n == 0 {
            assert_eq!(p.offset, -1.0, "presolve settled at {}", p.offset);
        }
    }

    /// A non-dyadic ratio whose rounding moves no bound (nothing cancels) leaves the
    /// equation an equation, so the equation-only rules still apply to it.
    #[test]
    fn doubleton_substitution_keeps_an_equation_with_negligible_rounding() {
        let f = RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1], vec![11.0, -9.0]),
                (vec![0, 1, 2], vec![1.0, 1.0, 1.0]),
            ],
            lo: vec![1.0, 2.0],
            up: vec![1.0, 2.0],
            c: vec![1.0, 1.0, 1.0],
            l: vec![0.0; 3],
            u: vec![5.0; 3],
            is_int: vec![false; 3],
        };
        let mut w = Work::new(&f, 1e-9);
        assert!(w.doubleton_eq(0));
        assert_eq!(w.lo[1], w.up[1]);
        assert!(w.eq_err[1] > 0.0 && !w.row_rewritten[1]);
    }

    /// `6 x - 35 z = -36.5` and `59994 x + 0.5 y - 349964.9999961853 z = d` with `x` open
    /// below: eliminating `z` leaves `6.5e-7 x + 0.5 y`, whose rounding certified 764587
    /// for `min 0.5 y - x + 2.5`, which is 2.75 at `(-0.25, 0, 1)`. Neither the doubleton
    /// rule nor the aggregator may make that substitution.
    #[test]
    fn a_substitution_that_cancels_to_rounding_is_refused() {
        let c = 349964.9999961853;
        let f = |lx: f64| RowForm {
            n: 3,
            rows: vec![
                (vec![0, 2], vec![6.0, -35.0]),
                (vec![0, 1, 2], vec![59994.0, 0.5, -c]),
            ],
            lo: vec![-36.5, -364963.4999961853],
            up: vec![-36.5, -364963.4999961853],
            c: vec![-1.0, 0.5, 0.0],
            l: vec![lx, 0.0, -INF],
            u: vec![-0.25, 1.0, INF],
            is_int: vec![false, true, false],
        };
        for lx in [-INF, -1e9, -1e4] {
            let f = f(lx);
            assert!(row_form_feasible(&f, &[-0.25, 0.0, 1.0], 0.0));
            let mut w = Work::new(&f, 1e-9);
            if lx == -INF {
                assert!(!w.doubleton_eq(0));
            }
            let mut w2 = Work::new(&f, 1e-9);
            assert!(!w2.aggregate(1), "aggregated at lx = {lx}");
            let p = presolve(&f, 1e-9, 20);
            assert!(!p.infeasible);
            if p.form.n == 0 {
                assert!((p.offset - 0.25).abs() < 1e-9, "settled at {}", p.offset);
            }
        }
    }

    /// `cancels_badly` lets ordinary data, exact cancellations and removable leftovers by.
    #[test]
    fn cancels_badly_only_on_a_rounded_remainder() {
        assert!(!cancels_badly(3.0, 7.0, 2.0, 5.0, INF));
        assert!(!cancels_badly(21.0, 7.0, 49.0, 3.0, INF)); // 147 - 147, exact
        assert!(!cancels_badly(0.3, 1.0, 0.1, 3.0, 10.0)); // 5e-17, removed by cancel_entry
        assert!(cancels_badly(0.3, 1.0, 0.1, 3.0, INF));
        assert!(cancels_badly(59994.0, -35.0, -349964.9999961853, 6.0, 1.0));
        assert!(!cancels_badly(59994.0, -35.0, -349964.0, 6.0, 1.0));
    }

    /// A free zero-cost column absorbed into a range row leaves it with two infinite
    /// sides. Fourier-Motzkin paired that row with a bound, got a NaN side, and read it
    /// as the row's least activity: `-3.6e-5 b <= -3.6e-5`, so `b = 1`, for `min x` with
    /// `7 b - 3 x = -1.5`, whose optimum 0.5 has `b = 0`.
    #[test]
    fn fourier_motzkin_skips_a_row_without_sides() {
        // Columns: b (integer), x, s, f (free, zero cost).
        let f = RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1], vec![-3.6e-2, -1.0]),
                (vec![0, 1], vec![14.0 / 3.0, -1.0]),
                (vec![0, 2], vec![1.0, 1.0]),
            ],
            lo: vec![-INF, -3.75, 0.0],
            up: vec![INF, INF, 5.0],
            c: vec![1.0, 0.0, 1.0],
            l: vec![0.0, 2.75, 0.0],
            u: vec![1.0, 4.75, 1.0],
            is_int: vec![true, false, false],
        };
        let mut w = Work::new(&f, 1e-9);
        assert!(w.fourier_motzkin(), "column s must be eliminated");
        assert!(!w.infeasible);
        assert_eq!(w.stats.fm_rows_added, 0, "{:?} {:?}", w.rows, w.up);
        assert!(w.lo.iter().chain(&w.up).all(|v| !v.is_nan()));
    }

    /// #2755: `h b + h y + h z = h` (`h = 2^-16`), `b` binary, `y` in `[0, 0.5 + h]`,
    /// `z` in `[0, 0.5]`, `min 65536 y - 65536 z + 0.5 b`: the minimum 0 is at
    /// `(0, 0.5, 0.5)`. The equation misses the probing test by `h^2`, so `b = 0`
    /// does not force `y` and `z` to their bounds; equality probing must not fire.
    #[test]
    fn equality_probing_needs_an_exact_forcing_equation() {
        let h = 2f64.powi(-16);
        let f = RowForm {
            n: 3,
            rows: vec![(vec![0, 1, 2], vec![h, h, h])],
            lo: vec![h],
            up: vec![h],
            c: vec![0.5, 65536.0, -65536.0],
            l: vec![0.0, 0.0, 0.0],
            u: vec![1.0, 0.5 + h, 0.5],
            is_int: vec![true, false, false],
        };
        assert!(row_form_feasible(&f, &[0.0, 0.5, 0.5], 0.0));
        let mut w = Work::new(&f, 1e-9);
        w.int_rows();
        assert_eq!(w.stats.eq_probed_rows, 0, "{:?}", w.stats);
        let p = presolve(&f, 1e-9, 20);
        assert!(!p.infeasible);
        if p.form.n == 0 {
            assert_eq!(p.offset, 0.0, "presolve settled at {}", p.offset);
        }
    }

    /// The exact forcing case still fires: `b + y + z = 1`, `y, z` in `[0, 0.5]`.
    #[test]
    fn equality_probing_still_fires_on_an_exact_forcing_equation() {
        let f = RowForm {
            n: 3,
            rows: vec![(vec![0, 1, 2], vec![1.0, 1.0, 1.0])],
            lo: vec![1.0],
            up: vec![1.0],
            c: vec![0.5, 1.0, -1.0],
            l: vec![0.0, 0.0, 0.0],
            u: vec![1.0, 0.5, 0.5],
            is_int: vec![true, false, false],
        };
        let mut w = Work::new(&f, 1e-9);
        w.int_rows();
        assert_eq!(w.stats.eq_probed_rows, 1, "{:?}", w.stats);
    }

    /// #2758: `max 2j + k + 3t - 4z` over `A j + A k + t - z <= A`, all binary,
    /// `A = 2^19`; the maximum is 3 at `(0, 0, 1, 0)`. `j` dominates `k`, and with `k`
    /// at 0 the worst residual `max(t - z) = 1` caps the raise of `j` at `w = 1 - 2^-19`.
    /// The old `floor(w + 1e-6 (1 + |w|)) = 1` fixed `j = 1`, which excludes the
    /// optimum (row activity `A + 1`), and presolve then certified 2.
    #[test]
    fn dominated_pair_raise_of_an_integer_column_is_not_rounded_past_the_row() {
        let a = (1u64 << 19) as f64;
        let f = RowForm {
            n: 4,
            rows: vec![(vec![0, 1, 2, 3], vec![a, a, 1.0, -1.0])],
            lo: vec![-INF],
            up: vec![a],
            c: vec![-2.0, -1.0, -3.0, 4.0],
            l: vec![0.0; 4],
            u: vec![1.0; 4],
            is_int: vec![true; 4],
        };
        let opt = [0.0, 0.0, 1.0, 0.0];
        assert!(
            row_form_feasible(&f, &opt, 1e-12),
            "the optimum must be feasible"
        );
        let mut w = Work::new(&f, 1e-9);
        w.dominated_pairs();
        assert!(!w.infeasible);
        for (c, &x) in opt.iter().enumerate() {
            assert!(
                w.l[c] <= x && x <= w.u[c],
                "dominated_pairs cut the optimum: x{c} = {x} outside [{}, {}] ({:?})",
                w.l[c],
                w.u[c],
                w.stats
            );
        }
        // The whole presolve: whatever it reduces, the optimum -3 must stay reachable.
        let p = presolve(&f, 1e-9, 20);
        assert!(!p.infeasible);
        if p.form.n == 0 {
            assert_eq!(
                p.offset, -3.0,
                "presolve settled at {} ({:?})",
                p.offset, p.stats
            );
        }
    }

    /// The exchange span is computed lazily (`DomSpan`), but a pair whose rows all match
    /// exactly is still refused when its span is infinite, as when the span was read at
    /// the first row. `min x_j + 2 x_k` over `x_j + x_k >= 1`, both in `[0, inf)`:
    /// `x_j` dominates `x_k` with identical coefficients, and the span is unbounded.
    #[test]
    fn an_exact_domination_with_an_infinite_span_is_still_refused() {
        let f = RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![1.0, 1.0])],
            lo: vec![1.0],
            up: vec![INF],
            c: vec![1.0, 2.0],
            l: vec![0.0, 0.0],
            u: vec![INF, INF],
            is_int: vec![false, false],
        };
        let mut w = Work::new(&f, 1e-9);
        let changed = w.dominated_pairs();
        assert!(
            !changed && w.stats.dominated_pairs == 0,
            "accepted a pair with an infinite exchange span: {:?}",
            w.stats
        );
    }

    /// The dominated-columns range cache must read exactly what a fresh scan reads,
    /// across accepted dominations that change bounds mid-pass. Columns 0, 2 and 3 are
    /// identical but for cost, so their pairs are accepted; column 1 misses by 5e-10 on
    /// the equality row, which rejects its pairs only after their exchange span (and
    /// so both columns' ranges) is computed. Pair (0, 1) therefore caches column 0's
    /// range and pair (0, 2) reads it back. `col_range_cached`'s debug assertion
    /// compares every hit with a fresh scan; this test makes sure it ran, that the pass
    /// reduced something, and that the optimum `x = (6, 0, 0, 0)` survives.
    #[test]
    fn the_dominated_pairs_range_cache_matches_a_fresh_scan() {
        let f = RowForm {
            n: 4,
            rows: vec![
                (vec![0, 1, 2, 3], vec![1.0, 1.0, 1.0, 1.0]),
                (vec![0, 1, 2, 3], vec![1.0, 1.0 + 5e-10, 1.0, 1.0]),
            ],
            lo: vec![5.0, 6.0],
            up: vec![INF, 6.0],
            c: vec![1.0, 2.0, 3.0, 4.0],
            l: vec![0.0; 4],
            u: vec![10.0; 4],
            is_int: vec![false; 4],
        };
        let opt = [6.0, 0.0, 0.0, 0.0];
        assert!(
            row_form_feasible(&f, &opt, 1e-12),
            "the optimum must be feasible"
        );
        DOM_CACHE_HITS.with(|h| h.set(0));
        let mut w = Work::new(&f, 1e-9);
        let changed = w.dominated_pairs();
        let hits = DOM_CACHE_HITS.with(|h| h.get());
        assert!(changed && w.stats.dominated_pairs >= 1, "{:?}", w.stats);
        assert!(hits > 0, "no cache hit: the debug comparison never ran");
        for (c, &x) in opt.iter().enumerate() {
            assert!(
                w.l[c] <= x && w.u[c] >= x,
                "column {c}: [{}, {}]",
                w.l[c],
                w.u[c]
            );
        }
    }

    /// The domination pre-check (`DomAct`, #2700) only skips work: on random models
    /// with integer and continuous columns, fractional coefficients, infinite bounds
    /// and one-sided rows, `dominated_pairs` must leave bit-identical bounds, sides and
    /// stats with and without it. `dom_tighten_possible`'s debug assertion also checks
    /// each skip against the exact computation. Counts both arms, so the test fails if
    /// either never ran.
    #[test]
    fn the_domination_pre_check_changes_no_reduction() {
        let mut g = Lcg(0x2700);
        let (mut models, mut reduced) = (0u64, 0u64);
        DOM_GATE_COUNTS.with(|c| c.set((0, 0)));
        DOM_MOVE_SKIPS.with(|c| c.set(0));
        for _ in 0..20_000 {
            let n = g.int(2, 7) as usize;
            let m = g.int(1, 5) as usize;
            let frac = |g: &mut Lcg| g.int(-40, 40) as f64 / 8.0;
            let is_int: Vec<bool> = (0..n).map(|_| g.below(2) == 0).collect();
            let l: Vec<f64> = (0..n)
                .map(|_| {
                    if g.below(6) == 0 {
                        -INF
                    } else {
                        g.int(-3, 1) as f64
                    }
                })
                .collect();
            let u: Vec<f64> = l
                .iter()
                .map(|&v| {
                    if g.below(6) == 0 {
                        INF
                    } else {
                        v.max(-3.0) + g.int(0, 4) as f64
                    }
                })
                .collect();
            let c: Vec<f64> = (0..n).map(|_| g.int(-3, 3) as f64).collect();
            let mut rows = Vec::new();
            let (mut lo, mut up) = (Vec::new(), Vec::new());
            for _ in 0..m {
                let mut cols: Vec<usize> = (0..n).collect();
                for i in 0..n {
                    let s = g.int(i as i64, n as i64 - 1) as usize;
                    cols.swap(i, s);
                }
                let k = g.int(2, n as i64) as usize;
                let ri: Vec<usize> = cols[..k].to_vec();
                let rv: Vec<f64> = ri
                    .iter()
                    .map(|_| {
                        let v = frac(&mut g);
                        if v == 0.0 {
                            1.0
                        } else {
                            v
                        }
                    })
                    .collect();
                let mid = frac(&mut g);
                match g.below(3) {
                    0 => {
                        lo.push(mid);
                        up.push(INF);
                    }
                    1 => {
                        lo.push(-INF);
                        up.push(mid);
                    }
                    _ => {
                        lo.push(mid);
                        up.push(mid + g.int(0, 2) as f64);
                    }
                }
                rows.push((ri, rv));
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let run = |off: bool| {
                DOM_GATE_OFF.with(|o| o.set(off));
                let mut w = Work::new(&f, 1e-9);
                w.dominated_pairs();
                DOM_GATE_OFF.with(|o| o.set(false));
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                (
                    bits(&w.l),
                    bits(&w.u),
                    bits(&w.lo),
                    bits(&w.up),
                    w.stats.dominated_pairs,
                    w.infeasible,
                )
            };
            let (with, without) = (run(false), run(true));
            assert_eq!(with, without, "the pre-check changed the pass on {f:?}");
            models += 1;
            if without.4 > 0 {
                reduced += 1;
            }
        }
        let (skipped, passed) = DOM_GATE_COUNTS.with(std::cell::Cell::get);
        assert!(
            models == 20_000 && reduced > 0,
            "no model reduced: {reduced}"
        );
        assert!(
            skipped > 0 && passed > 0,
            "an arm never ran: skipped {skipped}, passed {passed}"
        );
        let left_out = DOM_MOVE_SKIPS.with(std::cell::Cell::get);
        assert!(left_out > 0, "no pair was left out for its columns alone");
        eprintln!(
            "pre-check: {models} models, {reduced} reduced, {skipped} skipped, {passed} passed"
        );
    }

    /// The same on models that have what leaves a pair out: like columns, a side far from the
    /// activities, near misses that relax a row, and columns with one infinite end, with the
    /// fixings by an implied bound on and off.
    #[test]
    fn columns_that_cannot_move_change_no_reduction() {
        let mut g = Lcg(0x2944);
        let (mut reduced, mut relaxed) = (0u64, 0u64);
        DOM_MOVE_SKIPS.with(|c| c.set(0));
        for model in 0..20_000 {
            let n = g.int(3, 12) as usize;
            let m = g.int(1, 3) as usize;
            let kinds = g.int(1, 3);
            let of: Vec<i64> = (0..n).map(|_| g.int(0, kinds - 1)).collect();
            let kind = |g: &mut Lcg| (0..kinds).map(|_| g.int(-3, 3) as f64).collect::<Vec<_>>();
            let whole = g.below(3) == 0;
            let is_int: Vec<bool> = (0..n).map(|_| whole || g.below(4) == 0).collect();
            let l: Vec<f64> = (0..n)
                .map(|_| if g.below(12) == 0 { -INF } else { 0.0 })
                .collect();
            let u: Vec<f64> = (0..n)
                .map(|_| {
                    if g.below(12) == 0 {
                        INF
                    } else {
                        g.int(1, 2) as f64
                    }
                })
                .collect();
            let cost = kind(&mut g);
            let c: Vec<f64> = of.iter().map(|&k| cost[k as usize]).collect();
            let mut rows = Vec::new();
            let (mut lo, mut up) = (Vec::new(), Vec::new());
            for _ in 0..m {
                let by_kind = kind(&mut g);
                let cols: Vec<usize> = (0..n).filter(|_| g.below(5) > 0).collect();
                let vals: Vec<f64> = (cols.iter())
                    .map(|&j| match by_kind[of[j] as usize] {
                        0.0 => 1.0,
                        v if g.below(8) == 0 => v * (1.0 + 3e-10),
                        v => v,
                    })
                    .collect();
                // The largest activity with every column at most 2, and a side somewhere in it.
                let most: f64 = vals.iter().map(|v| 2.0 * v.max(0.0)).sum();
                let least: f64 = vals.iter().map(|v| 2.0 * v.min(0.0)).sum();
                let side = least + (most - least) * g.int(0, 8) as f64 / 8.0;
                let sides = match g.below(5) {
                    0 | 1 => (side, INF),
                    2 | 3 => (-INF, side),
                    _ => (side, side + g.int(0, 1) as f64),
                };
                lo.push(sides.0);
                up.push(sides.1);
                rows.push((cols, vals));
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let run = |off: bool| {
                DOM_GATE_OFF.with(|o| o.set(off));
                let mut w = Work::new(&f, 1e-9);
                w.domcol_fix_on = model % 2 == 0;
                w.dominated_pairs();
                DOM_GATE_OFF.with(|o| o.set(false));
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                (
                    [bits(&w.l), bits(&w.u), bits(&w.lo), bits(&w.up)],
                    w.stats.dominated_pairs,
                    w.stats.dominated_pairs_relaxed,
                    w.infeasible,
                )
            };
            let (with, without) = (run(false), run(true));
            assert_eq!(with, without, "another reduction on {f:?}");
            reduced += u64::from(without.1 > 0);
            relaxed += u64::from(without.2 > 0);
        }
        let left_out = DOM_MOVE_SKIPS.with(std::cell::Cell::get);
        assert!(
            left_out > 10_000 && reduced > 1_000 && relaxed > 10,
            "{left_out} left out, {reduced} reduced, {relaxed} with a relaxed row"
        );
    }

    /// The same on rows that a move just meets, which the margin of `worst_move_safe` refuses:
    /// whole and fractional coefficients, near misses that relax the row and give the move
    /// room, a second row that leaves room, and integer columns with more than two values.
    #[test]
    fn a_move_with_nothing_to_spare_changes_no_reduction() {
        let mut g = Lcg(0x2610);
        let (mut reduced, mut relaxed, mut idle) = (0u64, 0u64, 0u64);
        DOM_GATE_COUNTS.with(|c| c.set((0, 0)));
        DOM_MOVE_SKIPS.with(|c| c.set(0));
        for model in 0..2_000 {
            let n = g.int(4, 40) as usize;
            let base = [1.0, 1.0, 3.0, 0.1, 0.3, 1.0 / 3.0, 7e5][g.below(7) as usize];
            let top = [1.0, 1.0, 1.0, 5.0][g.below(4) as usize];
            let near = g.below(4) == 0;
            let u: Vec<f64> = (0..n)
                .map(|_| if g.below(20) == 0 { INF } else { top })
                .collect();
            let is_int: Vec<bool> = (0..n).map(|_| g.below(12) > 0).collect();
            let c: Vec<f64> = (0..n).map(|_| g.int(0, 2) as f64).collect();
            let m = g.int(1, 3) as usize;
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..m {
                let sign = if g.below(4) == 0 { -1.0 } else { 1.0 };
                let cols: Vec<usize> = (0..n).filter(|_| g.below(8) > 0).collect();
                let vals: Vec<f64> = (cols.iter())
                    .map(|_| match g.below(12) {
                        0 if near => sign * (base + 5e-10),
                        1 => 2.0 * sign * base,
                        _ => sign * base,
                    })
                    .collect();
                // Met by a few columns at their upper bound, or by all but a few.
                let few = g.int(1, 3) as f64 * top * base;
                let all = vals.iter().map(|v| v.abs() * top).sum::<f64>();
                let side = sign * if g.below(2) == 0 { few } else { all - few };
                let covers = (g.below(2) == 0) == (sign > 0.0);
                lo.push(if covers { side } else { -INF });
                up.push(if covers { INF } else { side });
                rows.push((cols, vals));
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l: vec![0.0; n],
                u,
                is_int,
            };
            let run = |off: bool| {
                DOM_GATE_OFF.with(|o| o.set(off));
                let mut w = Work::new(&f, 1e-9);
                w.domcol_fix_on = model % 2 == 0;
                w.dominated_pairs();
                DOM_GATE_OFF.with(|o| o.set(false));
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                (
                    [bits(&w.l), bits(&w.u), bits(&w.lo), bits(&w.up)],
                    w.stats.dominated_pairs,
                    w.stats.dominated_pairs_relaxed,
                    w.infeasible,
                )
            };
            let (with, without) = (run(false), run(true));
            assert_eq!(with, without, "another reduction on {f:?}");
            reduced += u64::from(without.1 > 0);
            relaxed += u64::from(without.2 > 0);
            idle += u64::from(without.1 == 0);
        }
        let (skipped, passed) = DOM_GATE_COUNTS.with(std::cell::Cell::get);
        assert!(
            reduced > 500 && relaxed > 20 && idle > 20 && skipped > 1_000 && passed > 1_000,
            "{reduced} reduced, {relaxed} with a relaxed row, {idle} not, {skipped} pairs \
             settled by the sums, {passed} not"
        );
    }

    /// `min c x` over one row of `n` columns, all at most `top`.
    fn one_long_row(n: usize, a: f64, top: f64, sides: (f64, f64), cost: fn(usize) -> f64) -> Work {
        let f = RowForm {
            n,
            rows: vec![((0..n).collect(), vec![a; n])],
            lo: vec![sides.0],
            up: vec![sides.1],
            c: (0..n).map(cost).collect(),
            l: vec![0.0; n],
            u: vec![top; n],
            is_int: vec![true; n],
        };
        Work::new(&f, 1e-9)
    }

    /// `min sum x` over `sum x >= 1` with 1,001 binaries used up any time limit: each pair of
    /// columns is a domination, and that it tightens nothing took a scan of the row to see.
    /// Counted, so that the test does not depend on the machine.
    #[test]
    fn a_long_row_that_a_move_just_meets_is_not_scanned_for_every_pair() {
        const N: usize = 3_000;
        let n = N as f64;
        for (a, top, sides, cost) in [
            (1.0, 1.0, (1.0, INF), (|_| 1.0) as fn(usize) -> f64),
            (1.0, 1.0, (1.0, INF), |j| 1.0 + (j % 7) as f64),
            (1.0, 1.0, (-INF, n - 1.0), |_| -1.0),
            (1.0, 5.0, (5.0, INF), |_| 1.0),
            (0.1, 1.0, (0.1, INF), |_| 1.0),
        ] {
            let mut w = one_long_row(N, a, top, sides, cost);
            DOM_GATE_COUNTS.with(|c| c.set((0, 0)));
            w.dominated_pairs();
            // Not one pair was formed: no column can move, whatever the other one is.
            let formed = DOM_GATE_COUNTS.with(std::cell::Cell::get);
            assert_eq!(formed, (0, 0), "row {sides:?} of {a} x up to {top}");
        }
        // Here the rounding of each scan decides, and only so many are made.
        const M: usize = 250;
        let mut w = one_long_row(M, 0.1, 5.0, (0.5, INF), |_| 1.0);
        DOM_GATE_COUNTS.with(|c| c.set((0, 0)));
        w.dominated_pairs();
        let (left, scanned) = DOM_GATE_COUNTS.with(std::cell::Cell::get);
        assert!(
            left > 0 && scanned > 0,
            "{left} pairs left, {scanned} scanned"
        );
        assert!(
            scanned <= (DOM_TOSS_UPS / M) as u64 + 2,
            "{scanned} pairs scanned"
        );
    }

    /// The pass reads the clock between the pairs of one column, not only between columns: a
    /// column of a row of 200,000 is 200,000 pairs. Without the pre-check every pair is a scan
    /// of the row, so one column alone is minutes.
    #[test]
    fn the_domination_pass_reads_the_clock_within_a_column() {
        let mut w = one_long_row(200_000, 1.0, 1.0, (1.0, INF), |_| 1.0);
        let begun = crate::clock::Instant::now();
        w.deadline = Some(begun + std::time::Duration::from_millis(50));
        DOM_GATE_OFF.with(|o| o.set(true));
        w.dominated_pairs();
        DOM_GATE_OFF.with(|o| o.set(false));
        let took = begun.elapsed().as_secs_f64();
        assert!(w.stats.deadline_stopped && !w.infeasible);
        assert!(took < 10.0, "{took} s");
    }

    /// Whether the rows keep a column within its bounds is the same from the row sums as from
    /// a scan of the rows, at the bounds themselves too, and both ways are taken.
    #[test]
    fn row_sums_tell_what_a_scan_of_the_rows_does() {
        let mut g = Lcg(0x2945);
        let mut kept = [0u64; 4];
        let mut asked = 0;
        WITHIN_ROWS_BY_SUM.with(|c| c.set(0));
        for _ in 0..5_000 {
            let n = g.int(4, 12) as usize;
            // Halves, so that a bound the rows imply is often the column's own.
            let end = |g: &mut Lcg, a: i64, b: i64| match g.below(8) {
                0 => INF,
                _ => 0.5 * g.int(a, b) as f64,
            };
            let l: Vec<f64> = (0..n).map(|_| -end(&mut g, 0, 4)).collect();
            let u: Vec<f64> = (0..n).map(|_| end(&mut g, 1, 4)).collect();
            let rows: Vec<(Vec<usize>, Vec<f64>)> = (0..g.int(1, 3))
                .map(|_| {
                    let v = (0..n).map(|_| [-1.0, 0.5, 1.0, 1e-10][g.below(4) as usize]);
                    ((0..n).collect(), v.collect())
                })
                .collect();
            let m = rows.len();
            let f = RowForm {
                n,
                rows,
                lo: (0..m).map(|_| -end(&mut g, 0, 12)).collect(),
                up: (0..m).map(|_| end(&mut g, 0, 12)).collect(),
                c: vec![0.0; n],
                l,
                u,
                is_int: vec![false; n],
            };
            let w = Work::new(&f, 1e-9);
            let sums = w.row_sums();
            assert!(sums.is_some());
            for k in 0..n {
                let (a, b) = w.within_rows(&None, k);
                assert_eq!(w.within_rows(&sums, k), (a, b), "column {k} of {f:?}");
                kept[usize::from(a) + 2 * usize::from(b)] += 1;
                asked += 1;
            }
        }
        let by_sum = WITHIN_ROWS_BY_SUM.with(std::cell::Cell::get);
        assert!(
            by_sum > 10_000 && by_sum < asked && kept.iter().all(|&k| k > 100),
            "{by_sum} of {asked} by the sums, {kept:?}"
        );
    }

    /// 40,000 like columns in one row are 1.6e9 pairs, and none of them can tighten a bound.
    #[test]
    fn like_columns_in_a_long_row_are_not_taken_pair_by_pair() {
        let n = 40_000;
        let f = RowForm {
            n,
            rows: vec![((0..n).collect(), vec![1.0; n])],
            lo: vec![3.0],
            up: vec![INF],
            c: vec![1.0; n],
            l: vec![0.0; n],
            u: vec![1.0; n],
            is_int: vec![false; n],
        };
        DOM_GATE_COUNTS.with(|c| c.set((0, 0)));
        let mut w = Work::new(&f, 1e-9);
        assert!(!w.dominated_pairs());
        assert_eq!(DOM_GATE_COUNTS.with(std::cell::Cell::get), (0, 0));
    }

    /// A near-miss domination must not cut the optimum off (re-review of #2220). In
    /// `min 1e-11 x_k - 2e6 z` over `x_j + x_k >= 1000`,
    /// `(1 + 5e-10) x_j + x_k + z <= 1000 + 5e-7` (`x_j, x_k in [0, 1000]`,
    /// `z in [0, 10]`), x_j misses dominating x_k on the second row by 5e-10. 60dfaccbd
    /// accepted the miss outright, fixed `x_k = 0`, and left `z <= 0`: objective 0
    /// against the optimum -0.99999999 at `(0, 1000, 5e-7)` (end to end, with an
    /// independent `b + w <= 1.5`, a certified -1.5 against -2.49999999). Now the miss
    /// is admitted only by relaxing that row by `d * span`, so the reduced problem still
    /// holds a point at least as good as the optimum.
    #[test]
    fn a_near_miss_domination_relaxes_the_row_instead_of_cutting_the_optimum() {
        let f = RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1], vec![1.0, 1.0]),
                (vec![0, 1, 2], vec![1.0 + 5e-10, 1.0, 1.0]),
            ],
            lo: vec![1000.0, -INF],
            up: vec![INF, 1000.0 + 5e-7],
            c: vec![0.0, 1e-11, -2e6],
            l: vec![0.0, 0.0, 0.0],
            u: vec![1000.0, 1000.0, 10.0],
            is_int: vec![false, false, false],
        };
        let opt = [0.0, 1000.0, 5e-7];
        assert!(
            row_form_feasible(&f, &opt, 1e-12),
            "the optimum must be feasible"
        );
        let obj = |x: &[f64]| (0..3).map(|i| f.c[i] * x[i]).sum::<f64>();
        let mut w = Work::new(&f, 1e-9);
        let changed = w.dominated_pairs();
        // Feasible in the reduced problem (live bounds and row sides), exactly.
        let holds = |w: &Work, x: &[f64]| {
            (0..3).all(|i| w.l[i] <= x[i] && x[i] <= w.u[i])
                && (0..2).all(|r| {
                    let a: f64 = w.rows[r]
                        .0
                        .iter()
                        .zip(&w.rows[r].1)
                        .map(|(&c, &v)| v * x[c])
                        .sum();
                    w.lo[r] <= a && a <= w.up[r]
                })
        };
        // The best point with x_k at 0 the reduced rows allow.
        let zmax = (w.up[1] - (1.0 + 5e-10) * 1000.0).min(10.0);
        let alt = [1000.0, 0.0, zmax];
        let kept = holds(&w, &opt) || (holds(&w, &alt) && obj(&alt) <= obj(&opt) + 1e-12);
        assert!(
            kept,
            "dominated_pairs cut the optimum {:e} off: x_k in [{:e}, {:e}], row up {:e} \
             (changed {changed}, {:?})",
            obj(&opt),
            w.l[1],
            w.u[1],
            w.up[1],
            w.stats
        );
        // The near-miss path itself fired (else this test proves nothing about it),
        // within its budget (a tenth of the driver's 1e-6 row acceptance tolerance).
        assert_eq!(w.stats.dominated_pairs_relaxed, 1, "{:?}", w.stats);
        assert!(
            w.up[1] - f.up[1] <= 1e-7 * (1.0 + f.up[1].abs()),
            "row relaxed past budget"
        );
        // The relaxed row is rewritten past its shift, so the driver's rebuild keeps
        // the relaxed side (`Presolved::row_rewritten`) instead of intersecting it with
        // the original slack's bound; the untouched row is not.
        assert!(w.up[1] > f.up[1], "row 1 was not relaxed");
        assert!(w.row_rewritten[1], "relaxed row 1 not marked rewritten");
        assert!(!w.row_rewritten[0], "row 0 marked rewritten");
    }

    /// `parallel_cols` on columns that are only close to parallel drops `d_r x_k` from
    /// each row and widens it by the term's reach; that row is rewritten past its shift
    /// (`Presolved::row_rewritten`), so the driver's rebuild keeps the widened side.
    /// A row on which the columns are exactly parallel is not rewritten.
    #[test]
    fn a_near_parallel_merge_marks_its_widened_row_rewritten() {
        let f = RowForm {
            n: 3,
            rows: vec![
                (vec![0, 1, 2], vec![1.0, 1.0 + 1e-13, 1.0]),
                (vec![0, 1, 2], vec![2.0, 2.0, -1.0]),
            ],
            lo: vec![-INF, 0.0],
            up: vec![10.0, 8.0],
            c: vec![0.0, 0.0, -1.0],
            l: vec![0.0, 0.0, 0.0],
            u: vec![4.0, 4.0, 5.0],
            is_int: vec![false, false, false],
        };
        let mut w = Work::new(&f, 1e-9);
        assert!(w.parallel_cols(), "the near-parallel pair was not merged");
        assert_eq!(w.stats.parallel_cols, 1, "{:?}", w.stats);
        // `s = a_k0 / a_j0` from row 0, so row 0 is exactly parallel and row 1 carries
        // the drift `2 - 2 s`.
        assert!(
            w.lo[1] < f.lo[1] && w.up[1] > f.up[1],
            "row 1 was not widened"
        );
        assert!(w.row_rewritten[1], "widened row 1 not marked rewritten");
        assert_eq!((w.lo[0], w.up[0]), (f.lo[0], f.up[0]));
        assert!(
            !w.row_rewritten[0],
            "exactly parallel row 0 marked rewritten"
        );
    }

    /// Row-dual dominated columns: a tiny cost on a wide column is not "zero". The
    /// #1603 tiny-coefficient MILP, `min -b0 - b1 - b2 - b3 + 1e-12 y` over
    /// `b0 + b1 - 1e-7 y <= 1.5`, `2 b2 + 2 b3 <= 3`, `y in [0, 1e9]`: its optimum is
    /// `-3 + 5e-6` at `y = 5e6`. The unscaled 1e-9 sign tolerance read `y`'s 1e-12
    /// reduced-cost bound as `<= 0`, fixed `y` at 1e9 and presolve returned `-2.999`.
    #[test]
    fn a_tiny_cost_on_a_wide_column_is_not_fixed_at_the_wrong_bound() {
        // Columns: 0 = b0, 1 = b1, 2 = y (continuous), 3 = b2, 4 = b3.
        let f = RowForm {
            n: 5,
            rows: vec![
                (vec![0, 1, 2], vec![1.0, 1.0, -1e-7]),
                (vec![3, 4], vec![2.0, 2.0]),
            ],
            lo: vec![-INF, -INF],
            up: vec![1.5, 3.0],
            c: vec![-1.0, -1.0, 1e-12, -1.0, -1.0],
            l: vec![0.0, 0.0, 0.0, 0.0, 0.0],
            u: vec![1.0, 1.0, 1e9, 1.0, 1.0],
            is_int: vec![true, true, false, true, true],
        };
        let point = [1.0, 1.0, 5e6, 1.0, 0.0];
        assert!(
            row_form_feasible(&f, &point, 1e-12),
            "the point must be feasible"
        );
        let point_obj: f64 = f.c.iter().zip(&point).map(|(c, x)| c * x).sum();
        let p = presolve(&f, 1e-9, 20);
        assert!(!p.infeasible);
        let mut checks = 0;
        if p.keep_cols.is_empty() {
            // Solved outright: the offset is the reduced optimum and may not exceed a
            // feasible point's objective (pre-fix: -2.999 against -2.999995).
            assert!(
                p.offset <= point_obj + 1e-12,
                "presolve optimum {:e} above a feasible point's {point_obj:e} ({:?})",
                p.offset,
                p.stats
            );
            checks += 1;
        } else if let Some(k) = p.keep_cols.iter().position(|&c| c == 2) {
            // y kept: its box must still hold the optimum's y.
            assert!(p.form.l[k] <= 5e6 && 5e6 <= p.form.u[k], "{:?}", p.form);
            checks += 1;
        } else {
            // y fixed: at a value no worse than the optimum's.
            let reduced: f64 = p.offset;
            assert!(reduced.is_finite());
            checks += 1;
        }
        assert_eq!(checks, 1, "the probe must have checked something");
    }

    /// #2433: the doubleton equations of a pass are substituted before the aggregator
    /// runs (HiGHS order), so a long equality row ahead of them in the sweep is not
    /// used to eliminate their columns. The portfol_roundlot master's shape: round lots
    /// `z_i = L_i x_i` (`z_i` integer) under `sum_i x_i = 1`, the sum row first.
    ///
    /// Aggregating the sum row first eliminated `x_0` through it, then each lot row in
    /// turn, leaving `z_k + sum_i (L_k / L_i) z_i = L_k`: the sum row multiplied by
    /// `L_k`, whose node LPs hold `sum x` to `5e-7 / L_k` instead of the row's own
    /// tolerance. With the doubletons first, `x_i = z_i / L_i` is substituted and the
    /// equality left over is the sum row at its own scale (right-hand side 1).
    #[test]
    fn doubleton_equations_are_substituted_before_the_aggregator() {
        let lots = [100_000.0, 32_000.0, 78_000.0, 56_000.0];
        let k = lots.len();
        // Columns: 0..k = x (continuous), k..2k = z (integer), 2k = eta.
        let n = 2 * k + 1;
        let mut rows = vec![((0..k).collect::<Vec<_>>(), vec![1.0; k])];
        let (mut lo, mut up) = (vec![1.0], vec![1.0]);
        for (i, &l) in lots.iter().enumerate() {
            rows.push((vec![k + i, i], vec![1.0, -l]));
            lo.push(0.0);
            up.push(0.0);
        }
        // An objective row: eta >= sum_i w_i x_i, so x stays meaningful.
        rows.push((vec![2 * k, 0, 1, 2, 3], vec![-1.0, 0.03, 0.04, 0.05, 0.035]));
        lo.push(-INF);
        up.push(0.0);
        let mut c = vec![0.0; n];
        c[2 * k] = 1.0;
        let f = RowForm {
            n,
            rows,
            lo,
            up,
            c,
            l: vec![0.0; n],
            u: (0..n)
                .map(|j| {
                    if (k..2 * k).contains(&j) {
                        lots[j - k]
                    } else {
                        INF
                    }
                })
                .collect(),
            is_int: (0..n).map(|j| (k..2 * k).contains(&j)).collect(),
        };
        // The largest |right-hand side| of a kept equality row.
        let eq_scale = |p: &Presolved| {
            (0..p.form.rows.len())
                .filter(|&r| p.form.lo[r] == p.form.up[r])
                .map(|r| p.form.up[r].abs())
                .fold(0.0f64, f64::max)
        };
        let before = presolve_impl(
            &f,
            1e-9,
            20,
            false,
            false,
            None,
            true,
            false,
            false,
            false,
            Some(false),
        );
        let after = presolve_impl(
            &f,
            1e-9,
            20,
            false,
            false,
            None,
            true,
            false,
            false,
            false,
            Some(true),
        );
        // The old order is the failure this guards: the sum row scaled by a lot size.
        assert_eq!(before.stats.doubleton_eqs, 0, "{:?}", before.stats);
        assert!(eq_scale(&before) >= 1e4, "{:?}", before.form);
        // HiGHS order: every lot row is a doubleton substitution, the sum row survives
        // with its own right-hand side.
        assert_eq!(after.stats.doubleton_eqs, k, "{:?}", after.stats);
        assert_eq!(after.stats.aggregated, 0, "{:?}", after.stats);
        assert!((eq_scale(&after) - 1.0).abs() <= 1e-12, "{:?}", after.form);
        // Both are the same problem: a lattice point of the original maps to a reduced
        // point that satisfies the reduced rows, and postsolve recovers it.
        let z = [50_000.0, 16_000.0, 0.0, 0.0];
        let mut x: Vec<f64> = (0..k).map(|i| z[i] / lots[i]).collect();
        x.extend_from_slice(&z);
        x.push(0.03 * x[0] + 0.04 * x[1] + 0.05 * x[2] + 0.035 * x[3]);
        assert!(row_form_feasible(&f, &x, 1e-12));
        let red: Vec<f64> = after.keep_cols.iter().map(|&j| x[j]).collect();
        assert!(
            row_form_feasible(&after.form, &red, 1e-9),
            "{:?}",
            after.form
        );
        let back = after.postsolve(&red, n);
        assert!(row_form_feasible(&f, &back, 1e-9), "{back:?}");
    }

    #[test]
    fn a_cancelled_coefficient_is_not_dropped_without_relaxing_its_row() {
        let a = 1e-5;
        // Columns: 0 = x (continuous), 1 = n, 2 = m (integers), 3 = t (continuous).
        let f = RowForm {
            n: 4,
            rows: vec![
                (vec![0, 1, 2], vec![1.0, -a, -a]),
                (vec![3, 0, 1], vec![1.0, -1.0, a + 5e-13]),
            ],
            lo: vec![0.0, 0.0],
            up: vec![0.0, INF],
            c: vec![0.0, 0.0, 0.0, 1.0],
            l: vec![-100.0, 0.0, 0.0, -10.0],
            u: vec![100.0, 1e5, 1e5, 10.0],
            is_int: vec![false, true, true, false],
        };
        let point = [a * 1e5, 1e5, 0.0, 1.0 - (a + 5e-13) * 1e5];
        assert!(
            row_form_feasible(&f, &point, 1e-12),
            "the point must be feasible"
        );
        let p = presolve(&f, 1e-9, 20);
        // Probe (CLAUDE.md section 6): the rule under test must have fired.
        assert!(
            p.stats.aggregated + p.stats.doubleton_eqs > 0,
            "{:?}",
            p.stats
        );
        assert!(!p.infeasible);
        let point_obj: f64 = f.c.iter().zip(&point).map(|(c, x)| c * x).sum();
        if p.keep_cols.is_empty() {
            // Presolve solved it outright (measured: `t` fixed by dual fixing): the
            // reduced optimum is the offset, and it must not be above the point's
            // objective. The pre-fix rule dropped the 5e-13 term and fixed t at 0.
            assert!(
                p.offset <= point_obj + 1e-15,
                "presolve optimum {:e} above a feasible point's {point_obj:e}",
                p.offset
            );
            return;
        }
        let red: Vec<f64> = p.keep_cols.iter().map(|&j| point[j]).collect();
        let mut checked = 0;
        for (r, (ri, rv)) in p.form.rows.iter().enumerate() {
            let act: f64 = ri.iter().zip(rv).map(|(&k, &v)| v * red[k]).sum();
            assert!(
                act <= p.form.up[r] + 1e-12 && act >= p.form.lo[r] - 1e-12,
                "reduced row {r}: activity {act:e} outside [{:e}, {:e}] at a feasible point",
                p.form.lo[r],
                p.form.up[r]
            );
            checked += 1;
        }
        // Rows that collapsed to a singleton became column bounds: judge those too.
        for (k, &x) in red.iter().enumerate() {
            assert!(
                x >= p.form.l[k] - 1e-12 && x <= p.form.u[k] + 1e-12,
                "reduced column {k} (original {}): {x:e} outside [{:e}, {:e}]",
                p.keep_cols[k],
                p.form.l[k],
                p.form.u[k]
            );
            checked += 1;
        }
        assert!(checked > 0);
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
        fn int(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
        fn below(&mut self, k: u64) -> u64 {
            self.next() % k
        }
    }

    /// Minimum of `f` by enumeration over its (integer, bounded) box.
    fn brute_min(f: &RowForm) -> Option<(f64, Vec<f64>)> {
        if f.n == 0 {
            let x: Vec<f64> = Vec::new();
            return row_form_feasible(f, &x, 1e-9).then(|| (0.0, x));
        }
        let mut x: Vec<f64> = f.l.clone();
        let mut best: Option<(f64, Vec<f64>)> = None;
        loop {
            if row_form_feasible(f, &x, 1e-9) {
                let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                if best.as_ref().is_none_or(|b| v < b.0 - 1e-9) {
                    best = Some((v, x.clone()));
                }
            }
            let mut j = 0;
            while j < f.n {
                x[j] += 1.0;
                if x[j] <= f.u[j] {
                    break;
                }
                x[j] = f.l[j];
                j += 1;
            }
            if j == f.n {
                break;
            }
        }
        best
    }

    fn random_ip(r: &mut Lcg) -> RowForm {
        let n = r.int(1, 5) as usize;
        let m = r.int(0, 5) as usize;
        let l: Vec<f64> = (0..n).map(|_| r.int(-2, 1) as f64).collect();
        let u: Vec<f64> = l.iter().map(|&v| v + r.int(0, 3) as f64).collect();
        let c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64).collect();
        let mut rows = Vec::new();
        let (mut lo, mut up) = (Vec::new(), Vec::new());
        for _ in 0..m {
            let k = r.int(1, n as i64) as usize;
            let mut cols: Vec<usize> = (0..n).collect();
            for i in 0..n {
                let s = r.int(i as i64, n as i64 - 1) as usize;
                cols.swap(i, s);
            }
            let ri: Vec<usize> = cols[..k].to_vec();
            let rv: Vec<f64> = ri
                .iter()
                .map(|_| {
                    let v = r.int(-3, 3);
                    if v == 0 {
                        1.0
                    } else {
                        v as f64
                    }
                })
                .collect();
            let mid = r.int(-4, 4) as f64;
            match r.int(0, 3) {
                0 => {
                    lo.push(-INF);
                    up.push(mid);
                }
                1 => {
                    lo.push(mid);
                    up.push(INF);
                }
                2 => {
                    lo.push(mid);
                    up.push(mid);
                }
                _ => {
                    lo.push(mid);
                    up.push(mid + r.int(0, 3) as f64);
                }
            }
            rows.push((ri.clone(), rv.clone()));
            if r.int(0, 4) == 0 {
                // A parallel copy, scaled.
                let s = [2.0, -1.0, 0.5, -3.0][r.int(0, 3) as usize];
                rows.push((ri, rv.iter().map(|v| v * s).collect()));
                let (a, b) = (lo[lo.len() - 1] * s, up[up.len() - 1] * s);
                if s > 0.0 {
                    lo.push(a);
                    up.push(b);
                } else {
                    lo.push(b);
                    up.push(a);
                }
            }
        }
        let mut f = RowForm {
            n,
            rows,
            lo,
            up,
            c,
            l,
            u,
            is_int: vec![true; n],
        };
        if n >= 3 && r.int(0, 2) == 0 {
            // An aggregation row: x_s = rhs - sum of unit terms, x_s's box wide enough for
            // the row alone to imply it (an implied-free, implied-integral column).
            let s = r.int(0, n as i64 - 1) as usize;
            let others: Vec<usize> = (0..n).filter(|&k| k != s).collect();
            let rv: Vec<f64> = others
                .iter()
                .map(|_| if r.int(0, 1) == 0 { 1.0 } else { -1.0 })
                .collect();
            let rhs = r.int(-2, 2) as f64;
            f.l[s] = -20.0;
            f.u[s] = 20.0;
            let mut ri = others.clone();
            ri.push(s);
            let mut vals = rv.clone();
            vals.push(1.0);
            f.rows.push((ri, vals));
            f.lo.push(rhs);
            f.up.push(rhs);
        }
        if r.int(0, 2) == 0 {
            // A parallel column: s times an existing column, with s times its cost (and
            // sometimes an unrelated cost, a domination instead).
            let j = r.int(0, f.n as i64 - 1) as usize;
            let sc = [1.0, 2.0, -1.0, -2.0][r.int(0, 3) as usize];
            let k = f.n;
            f.n += 1;
            for (ri, rv) in f.rows.iter_mut() {
                if let Some(p) = ri.iter().position(|&q| q == j) {
                    let v = rv[p] * sc;
                    ri.push(k);
                    rv.push(v);
                }
            }
            let ck = if r.int(0, 3) == 0 {
                r.int(-4, 4) as f64
            } else {
                sc * f.c[j]
            };
            f.c.push(ck);
            let lk = r.int(-2, 1) as f64;
            f.l.push(lk);
            f.u.push(lk + r.int(0, 3) as f64);
            f.is_int.push(true);
        }
        f
    }

    #[test]
    fn presolve_preserves_the_optimum_and_postsolve_is_feasible() {
        // `XSEED=<u64>` reruns the 3,000 cases from another seed (test-only).
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2024));
        let (mut cases, mut reduced, mut infeasible, mut feasible) =
            (0usize, 0usize, 0usize, 0usize);
        let mut doubletons = 0usize;
        let mut aggregated = 0usize;
        let mut propagated = 0usize;
        let mut pairs = 0usize;
        let mut par_cols = 0usize;
        for _ in 0..3000 {
            let f = random_ip(&mut r);
            let want = brute_min(&f);
            let p = presolve(&f, 1e-9, 20);
            cases += 1;
            doubletons += p.stats.doubleton_eqs;
            aggregated += p.stats.aggregated;
            propagated += p.stats.propagated;
            pairs += p.stats.dominated_pairs;
            par_cols += p.stats.parallel_cols;
            if p.keep_cols.len() < f.n || p.form.rows.len() < f.rows.len() {
                reduced += 1;
            }
            if p.infeasible {
                infeasible += 1;
                assert!(
                    want.is_none(),
                    "presolve declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let got = brute_min(&p.form);
            match (&want, &got) {
                (None, None) => {}
                (Some((wv, _)), Some((gv, gx))) => {
                    feasible += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved point infeasible: {x:?} for {f:?}"
                    );
                    let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    assert!((v - wv).abs() <= 1e-9);
                }
                _ => panic!("feasibility changed: original {want:?} reduced {got:?} for {f:?}"),
            }
        }
        assert!(
            cases == 3000
                && reduced > 1000
                && infeasible > 50
                && feasible > 500
                && doubletons > 50
                && aggregated > 20
                && propagated > 100
                && pairs > 100
                && par_cols > 20,
            "probe fired too little: reduced {reduced} infeasible {infeasible} feasible {feasible} doubletons {doubletons} aggregated {aggregated} propagated {propagated} dominated pairs {pairs} parallel cols {par_cols}"
        );
    }

    /// Random pure-binary program with clique structure, for presolve probing: a few
    /// set-packing rows (some equalities, some overlapping so clique merging extends
    /// and subsumes them), knapsack rows, and couplings `x_a - x_b <= 0` /
    /// `x_a + x_b >= 1` that make probing find equal and complementary columns.
    fn random_clique_ip(r: &mut Lcg) -> RowForm {
        let n = 4 + r.below(6) as usize;
        let mut rows = Vec::new();
        let (mut lo, mut up) = (Vec::new(), Vec::new());
        for _ in 0..(1 + r.below(4)) {
            let k = 2 + r.below(3) as usize;
            let mut cols: Vec<usize> = (0..n).collect();
            for i in 0..k.min(n) {
                let j = i + r.below((n - i) as u64) as usize;
                cols.swap(i, j);
            }
            cols.truncate(k.min(n));
            let mut vals = vec![1.0; cols.len()];
            let mut rhs = 1.0;
            // Complement one literal now and then: -x with the side lowered by 1.
            if r.below(4) == 0 {
                vals[0] = -1.0;
                rhs -= 1.0;
            }
            rows.push((cols, vals));
            lo.push(if r.below(5) == 0 { rhs } else { -INF });
            up.push(rhs);
        }
        for _ in 0..r.below(3) {
            let a = r.below(n as u64) as usize;
            let mut b = r.below(n as u64) as usize;
            if b == a {
                b = (a + 1) % n;
            }
            if r.below(2) == 0 {
                rows.push((vec![a, b], vec![1.0, -1.0]));
                lo.push(-INF);
                up.push(0.0);
            } else {
                rows.push((vec![a, b], vec![1.0, 1.0]));
                lo.push(1.0);
                up.push(INF);
            }
        }
        for _ in 0..r.below(2) {
            let cols: Vec<usize> = (0..n).filter(|_| r.below(2) == 0).collect();
            if cols.is_empty() {
                continue;
            }
            let vals: Vec<f64> = cols.iter().map(|_| 1.0 + r.below(5) as f64).collect();
            let tot: f64 = vals.iter().sum();
            rows.push((cols, vals));
            lo.push(-INF);
            up.push((tot * 0.5).floor());
        }
        let c = (0..n).map(|_| r.below(11) as f64 - 5.0).collect();
        RowForm {
            n,
            rows,
            lo,
            up,
            c,
            l: vec![0.0; n],
            u: vec![1.0; n],
            is_int: vec![true; n],
        }
    }

    /// `DISCOPT_MILP_PRESOLVE_PROBING` ([`Work::probing`]) keeps the optimum and every
    /// postsolved optimum feasible, over 4,000 random clique programs checked by
    /// enumeration against the original; and each of its reductions fires (CLAUDE.md
    /// §6). The arm without probing runs alongside as the control.
    #[test]
    fn presolve_probing_preserves_the_optimum() {
        // One probing call (the repeated arm is its own test).
        PROBING_REPEAT_TEST.with(|t| t.set(Some(false)));
        let repeats =
            std::panic::catch_unwind(|| presolve_probing_preserves_the_optimum_with(false));
        PROBING_REPEAT_TEST.with(|t| t.set(None));
        assert_eq!(repeats.unwrap(), 0);
    }

    /// The same with HiGHS 1.16's dual-fix probing on: its conclusions hold for some
    /// optimum only, so the optimum value must survive (it does not promise the
    /// feasible set).
    #[test]
    fn presolve_dual_fix_probing_preserves_the_optimum() {
        // One probing call (the repeated arm is its own test).
        PROBING_REPEAT_TEST.with(|t| t.set(Some(false)));
        let repeats =
            std::panic::catch_unwind(|| presolve_probing_preserves_the_optimum_with(true));
        PROBING_REPEAT_TEST.with(|t| t.set(None));
        assert_eq!(repeats.unwrap(), 0);
    }

    /// #2498: the GBD master on which dual-fix probing substitutes `eta = c0 + f y2`
    /// (exact to 3.6e-9) and cancellation leaves row 0 as `3.59e-9 y2 <= 0`. The
    /// singleton rule turned that into `y2 <= 0` and presolve fixed the binary at the
    /// wrong value: offset -87.5085 with nothing left, against the optimum -125.2714
    /// at `y = (0, 1, 1)` (highspy 1.16 agrees). Each arm of the probing flags must
    /// keep the optimum.
    #[test]
    fn issue_2498_singleton_after_dual_fix_substitution_keeps_the_optimum() {
        let a = [
            [
                62.477711346409244,
                -87.50850299359075,
                -37.76290922359075,
                -1.0,
            ],
            [
                62.477711337333226,
                62.477711337333226,
                62.477711337333226,
                -1.0,
            ],
        ];
        let mut rows: Vec<(Vec<usize>, Vec<f64>)> =
            a.iter().map(|r| ((0..4).collect(), r.to_vec())).collect();
        rows.push((vec![3], vec![-1.0]));
        let f = RowForm {
            n: 4,
            rows,
            lo: vec![-INF; 3],
            up: vec![3.423281214054441e-09, 250.2268348861952, 125.27141222419601],
            c: vec![0.0, 0.0, 0.0, 1.0],
            l: vec![0.0, 0.0, 0.0, -1e12],
            u: vec![1.0, 1.0, 1.0, INF],
            is_int: vec![true, true, true, false],
        };
        let want = -125.27141222419601;
        let mut checked = 0usize;
        for dfp in [false, true] {
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, dfp, false, None,
            );
            assert!(!p.infeasible, "dfp={dfp}: declared infeasible");
            match p.keep_cols.iter().position(|&j| j == 2) {
                // y2 survives: its domain must still contain 1.
                Some(k) => assert!(p.form.u[k] >= 1.0, "dfp={dfp}: y2 <= {}", p.form.u[k]),
                // Everything went: the postsolved point is the optimum.
                None => {
                    assert!(p.form.n == 0 && p.form.rows.is_empty(), "dfp={dfp}");
                    let x = p.postsolve(&[], f.n);
                    assert_eq!(x[2], 1.0, "dfp={dfp}: y2 fixed at {}", x[2]);
                    assert!((p.offset - want).abs() <= 1e-6, "dfp={dfp}: {}", p.offset);
                    assert!(row_form_feasible(&f, &x, 1e-6), "dfp={dfp}: {x:?}");
                }
            }
            if dfp {
                // Dual-fix probing must still act on this master. Before #2539 it
                // substituted `eta` (the trap above); since its redundancy test is
                // exact it dual-fixes a column instead, and the substitution no
                // longer fires here. The singleton rule #2498 fixed keeps direct
                // coverage in `singleton_row_respects_the_row_tolerance`.
                // At least one: since #2754 propagation widens implied bounds by the
                // activity sums' round-off (here from `eta >= -1e12`), and probing then
                // dual-fixes 4 columns where it fixed 1; the optimum checks above hold.
                assert!(
                    p.stats.probing_substituted + p.stats.probing_dual_fixed >= 1,
                    "dfp arm: {:?}",
                    p.stats
                );
            }
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    /// The singleton-row rule on its own (#2498): a row already met to within the
    /// feasibility tolerance at the column's bounds is only dropped (HiGHS
    /// `computeSingletonRowBounds`), an integer column with `|a| < 1` rounds with the
    /// tolerance in row units, and a real violation still tightens.
    #[test]
    fn singleton_row_respects_the_row_tolerance() {
        // (coefficient, row upper side, column upper bound, expected column upper).
        let cases = [
            (3.5912250950786984e-9, 0.0, 1.0, 1.0), // redundant within 1e-6
            (1e-3, 1e-3 - 5e-7, 2.0, 1.0),          // y = 1 violates by 5e-7 only
            (1e-3, 1e-3 - 1e-5, 2.0, 0.0),          // y = 1 violates by 1e-5: cut
            (1.0, 0.5, 3.0, 0.0),                   // ordinary rounding unchanged
            (4.0, 4.0 + 4e-7, 3.0, 1.0),            // floor(1 + 1e-7) = 1
        ];
        let mut checked = 0usize;
        for &(a, up, u, want_u) in &cases {
            // min -y over a y <= up, plus an unrelated row so the problem is not empty.
            let f = RowForm {
                n: 2,
                rows: vec![(vec![0], vec![a]), (vec![0, 1], vec![1.0, 1.0])],
                lo: vec![-INF, -INF],
                up: vec![up, 10.0],
                c: vec![-1.0, -1.0],
                l: vec![0.0, 0.0],
                u: vec![u, 1.0],
                is_int: vec![true, true],
            };
            let mut w = Work::new(&f, 1e-9);
            w.singleton_row(0);
            assert!(!w.infeasible, "a={a}");
            assert!(!w.row_alive[0]);
            assert_eq!(w.u[0], want_u, "a={a} up={up}");
            checked += 1;
        }
        assert_eq!(checked, cases.len());
    }

    /// The same with HiGHS's repeated probing (`DISCOPT_MILP_PRESOLVE_PROBING_REPEAT`):
    /// later calls run on what earlier ones left, with the carried contingent and probe
    /// counts, and must keep the optimum and the postsolve too.
    #[test]
    fn presolve_repeated_probing_preserves_the_optimum() {
        PROBING_REPEAT_TEST.with(|t| t.set(Some(true)));
        let repeats =
            std::panic::catch_unwind(|| presolve_probing_preserves_the_optimum_with(true));
        PROBING_REPEAT_TEST.with(|t| t.set(None));
        let repeats = repeats.unwrap();
        assert!(
            repeats > 300,
            "repeated probing fired on only {repeats} programs"
        );
    }

    /// The same with HiGHS's enumeration before probing
    /// (`DISCOPT_MILP_PRESOLVE_ENUMERATION`): its cliques and bounds hold at every
    /// feasible point, so the feasible set survives; it must fire.
    #[test]
    fn presolve_enumeration_preserves_the_optimum() {
        ENUMERATION_TEST.with(|t| t.set(Some(true)));
        PROBING_REPEAT_TEST.with(|t| t.set(Some(false)));
        let res = std::panic::catch_unwind(|| {
            let mut r = Lcg(77);
            let (mut checked, mut rows, mut cliques, mut bounds, mut infeas) =
                (0usize, 0usize, 0usize, 0usize, 0usize);
            for _ in 0..4000 {
                let f = random_clique_ip(&mut r);
                let want = brute_min(&f);
                let p = presolve_impl(
                    &f, 1e-9, 20, false, false, None, true, true, false, false, None,
                );
                rows += p.stats.enum_rows;
                cliques += p.stats.enum_cliques;
                bounds += p.stats.enum_bounds;
                if p.infeasible {
                    assert!(
                        want.is_none(),
                        "declared a feasible problem infeasible: {f:?}"
                    );
                    infeas += 1;
                    continue;
                }
                match (&want, &brute_min(&p.form)) {
                    (None, None) => {}
                    (Some((wv, _)), Some((gv, gx))) => {
                        checked += 1;
                        assert!(
                            (wv - (gv + p.offset)).abs() <= 1e-9,
                            "optimum changed: {wv} vs {} for {f:?}",
                            gv + p.offset
                        );
                        let x = p.postsolve(gx, f.n);
                        assert!(
                            row_form_feasible(&f, &x, 1e-9),
                            "postsolved {x:?} infeasible for {f:?}"
                        );
                    }
                    (w, g) => panic!("feasibility changed: {w:?} vs {g:?} for {f:?}"),
                }
            }
            eprintln!("enumeration: checked {checked} infeasible {infeas} rows {rows} cliques {cliques} bounds {bounds}");
            assert!(
                checked > 1500 && rows > 800 && cliques > 500 && bounds > 50,
                "fired too little: rows {rows} cliques {cliques} bounds {bounds}"
            );
        });
        ENUMERATION_TEST.with(|t| t.set(None));
        PROBING_REPEAT_TEST.with(|t| t.set(None));
        res.unwrap();
    }

    /// Returns the number of programs probed more than once.
    fn presolve_probing_preserves_the_optimum_with(dual_fix: bool) -> usize {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(77));
        let (mut checked, mut infeasible) = (0usize, 0usize);
        let (mut rows_del, mut lifted, mut fixed, mut subst) = (0usize, 0usize, 0usize, 0usize);
        let mut smaller = 0usize;
        let (mut dual_fixed, mut dual_concluded) = (0usize, 0usize);
        let mut repeats = 0usize;
        for _ in 0..4000 {
            let f = random_clique_ip(&mut r);
            let want = brute_min(&f);
            let base = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, false, None,
            );
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, dual_fix, false, None,
            );
            rows_del += p.stats.probing_rows;
            lifted += p.stats.probing_lifted;
            fixed += p.stats.probing_fixed;
            subst += p.stats.probing_substituted;
            dual_fixed += p.stats.probing_dual_fixed;
            dual_concluded += p.stats.probing_dual_concluded;
            if p.stats.probing_calls > 1 {
                repeats += 1;
            }
            if p.form.rows.len() + p.keep_cols.len() < base.form.rows.len() + base.keep_cols.len() {
                smaller += 1;
            }
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "probing declared a feasible problem infeasible: {f:?}"
                );
                infeasible += 1;
                continue;
            }
            let got = brute_min(&p.form);
            match (&want, &got) {
                (None, None) => {}
                (Some((wv, _)), Some((gv, gx))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                    let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    assert!((v - wv).abs() <= 1e-9);
                }
                _ => panic!("feasibility changed: {want:?} vs {got:?} for {f:?}"),
            }
        }
        assert!(
            checked > 1500 && infeasible > 20 && rows_del > 20 && lifted > 5 && fixed > 50 && subst > 50 && smaller > 200,
            "probe fired too little: checked {checked} infeasible {infeasible} rows {rows_del} lifted {lifted} fixed {fixed} substituted {subst} smaller {smaller}"
        );
        assert!(
            !dual_fix || (dual_fixed > 50 && dual_concluded > 20),
            "dual-fix probing fired too little: dual fixings {dual_fixed} conclusions {dual_concluded}"
        );
        assert!(dual_fix || dual_fixed + dual_concluded == 0);
        eprintln!("dual_fix={dual_fix}: dual fixings {dual_fixed} conclusions {dual_concluded} fixed {fixed} subst {subst} repeats {repeats}");
        repeats
    }

    /// Exact optimum of a problem whose last column (`h`) is continuous and all others
    /// integer with finite bounds: per integer point, `h` ranges over an interval.
    fn exact_min_one_continuous(f: &RowForm) -> Option<f64> {
        let h = f.n - 1;
        let mut x: Vec<f64> = f.l[..h].to_vec();
        let mut best: Option<f64> = None;
        loop {
            let (mut lo_h, mut up_h) = (f.l[h], f.u[h]);
            let mut ok = true;
            for (r, (ri, rv)) in f.rows.iter().enumerate() {
                let (mut s, mut a_h) = (0.0, 0.0);
                for (&j, &v) in ri.iter().zip(rv) {
                    if j == h {
                        a_h += v;
                    } else {
                        s += v * x[j];
                    }
                }
                if a_h == 0.0 {
                    ok &= s >= f.lo[r] - 1e-9 && s <= f.up[r] + 1e-9;
                } else {
                    let (p, q) = ((f.lo[r] - s) / a_h, (f.up[r] - s) / a_h);
                    lo_h = lo_h.max(p.min(q));
                    up_h = up_h.min(p.max(q));
                }
            }
            if ok && lo_h <= up_h + 1e-9 {
                let ch = f.c[h];
                let vh = if ch > 0.0 {
                    ch * lo_h
                } else if ch < 0.0 {
                    ch * up_h
                } else {
                    0.0
                };
                let v: f64 = f.c[..h].iter().zip(&x).map(|(c, x)| c * x).sum::<f64>() + vh;
                if best.is_none_or(|b| v < b - 1e-9) {
                    best = Some(v);
                }
            }
            let mut j = 0;
            while j < h {
                x[j] += 1.0;
                if x[j] <= f.u[j] {
                    break;
                }
                x[j] = f.l[j];
                j += 1;
            }
            if j == h {
                break;
            }
        }
        best
    }

    /// HiGHS's implied-integer rule (`presolve_opts(.., true, false)`) never changes the
    /// optimum: on random problems with one continuous column `h` (integer, half-
    /// integral and fractional data mixed so the rule both fires and refuses), whenever
    /// presolve marks `h` integral the all-integer reduced problem has the exact
    /// optimum of the original (computed with `h` continuous), and its postsolved
    /// optimum is feasible for the original.
    #[test]
    fn a_noise_coefficient_never_implies_integrality() {
        // #2362 sweep. `x0 + x1 + a xs = 1` with integers x0, x1 and continuous
        // xs in [0, 0.5]: for a noise `a`, `rhs / a` and `1 / a` are above 2^53 and pass
        // the integrality test vacuously, so xs was marked integer and its bounds rounded
        // to [0, 0], cutting off the optimum xs = 0.5 of `min -xs` (a false bound).
        let mut checked = 0;
        for a in [1e-17, -2.2e-16, 5.55e-17, 1e-12] {
            for (lo, up) in [(1.0, 1.0), (-INF, 1.0), (1.0, INF)] {
                let f = RowForm {
                    n: 3,
                    rows: vec![(vec![0, 1, 2], vec![1.0, 1.0, a])],
                    lo: vec![lo],
                    up: vec![up],
                    c: vec![0.0, 0.0, -1.0],
                    l: vec![0.0, 0.0, 0.0],
                    u: vec![1.0, 1.0, 0.5],
                    is_int: vec![true, true, false],
                };
                let p = presolve_opts(&f, 1e-9, 20, true, false);
                assert!(!p.infeasible, "a={a} lo={lo} up={up}");
                assert_eq!(
                    p.stats.implied_int_primal + p.stats.implied_int_dual,
                    0,
                    "a={a} lo={lo} up={up}: marked through a noise coefficient"
                );
                if let Some(q) = p.keep_cols.iter().position(|&j| j == 2) {
                    assert!(!p.form.is_int[q] && p.form.u[q] >= 0.5, "a={a}");
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 12);
    }

    /// [`Work::dual_implied_equations`] keeps the optimum: small integer programs plus
    /// one continuous column `h` (last), whose bounds are often infinite or implied,
    /// with mostly inequality rows; exact optimum per integer point
    /// ([`exact_min_one_continuous`]) against the reduced problem's, with the rule off
    /// as the size control. `XSEED` reseeds.
    #[test]
    fn dual_implied_equations_preserve_the_optimum() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(77));
        let pick = |r: &mut Lcg| -> f64 {
            match r.int(0, 9) {
                0 => 0.5,
                1 => -1.5,
                _ => r.int(-3, 3) as f64,
            }
        };
        let (mut checked, mut converted, mut fired, mut smaller) = (0usize, 0usize, 0usize, 0usize);
        let (mut dom_on, mut dom_off) = (0usize, 0usize);
        for _ in 0..20000 {
            let ni = r.int(1, 3) as usize;
            let n = ni + 1;
            let mut l: Vec<f64> = (0..ni).map(|_| r.int(-2, 1) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + r.int(0, 3) as f64).collect();
            let (lh, uh) = match r.int(0, 3) {
                0 => (-INF, INF),
                1 => (r.int(-4, 0) as f64, INF),
                2 => (-INF, r.int(0, 4) as f64),
                _ => {
                    let a = r.int(-6, 0) as f64;
                    (a, a + r.int(0, 12) as f64)
                }
            };
            l.push(lh);
            u.push(uh);
            let c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64).collect();
            let m = r.int(1, 4) as usize;
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..m {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                let with_h = r.int(0, 2) > 0;
                for j in 0..n {
                    let take = if j == ni { with_h } else { r.int(0, 2) > 0 };
                    if take {
                        let v = if j == ni {
                            [1.0, -1.0, 2.0, 0.5][r.int(0, 3) as usize]
                        } else {
                            pick(&mut r)
                        };
                        if v != 0.0 {
                            ri.push(j);
                            rv.push(v);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                let base = r.int(-4, 4) as f64 + if r.int(0, 5) == 0 { 0.5 } else { 0.0 };
                match r.int(0, 6) {
                    0 => {
                        lo.push(base);
                        up.push(base);
                    }
                    1 => {
                        lo.push(base);
                        up.push(base + r.int(1, 4) as f64);
                    }
                    2 | 3 => {
                        lo.push(-INF);
                        up.push(base);
                    }
                    _ => {
                        lo.push(base);
                        up.push(INF);
                    }
                }
                rows.push((ri, rv));
            }
            let mut is_int = vec![true; n];
            is_int[ni] = false;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let want = exact_min_one_continuous(&f);
            if want.is_some_and(|v| !v.is_finite()) {
                continue; // unbounded
            }
            let base = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, false, None,
            );
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, true, None,
            );
            converted += p.stats.dual_implied_eqs;
            dom_on += p.stats.dominated_cols;
            dom_off += base.stats.dominated_cols;
            if p.stats.dual_implied_eqs > 0 {
                fired += 1;
            }
            if p.form.rows.len() + p.keep_cols.len() < base.form.rows.len() + base.keep_cols.len() {
                smaller += 1;
            }
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let cont = p.form.is_int.iter().filter(|&&b| !b).count();
            assert!(cont <= 1 && (cont == 0 || !p.form.is_int[p.form.n - 1]));
            if cont == 1 {
                let got = exact_min_one_continuous(&p.form);
                match (want, got) {
                    (None, None) => {}
                    (Some(wv), Some(gv)) => {
                        checked += 1;
                        assert!(
                            (wv - (gv + p.offset)).abs() <= 1e-9,
                            "optimum changed: {wv} vs {} for {f:?}",
                            gv + p.offset
                        );
                    }
                    _ => panic!("feasibility changed: {want:?} vs {got:?} for {f:?}"),
                }
                continue;
            }
            let got = brute_min(&p.form);
            match (want, &got) {
                (None, None) => {}
                (Some(wv), Some((gv, gx))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                    assert!(x
                        .iter()
                        .zip(&f.l)
                        .zip(&f.u)
                        .all(|((x, l), u)| *x >= l - 1e-9 && *x <= u + 1e-9));
                }
                _ => panic!("feasibility changed: {want:?} vs {got:?} for {f:?}"),
            }
        }
        eprintln!("dual implied eqs: checked {checked} converted {converted} fired {fired} smaller {smaller} dominated {dom_off} -> {dom_on}");
        assert!(
            checked > 5000 && converted > 300 && fired > 300 && smaller > 50 && dom_on > dom_off + 200,
            "dual implied equations fired too little: checked {checked} converted {converted} fired {fired} smaller {smaller}"
        );
    }

    /// [`Work::forcing_cols`] keeps the optimum and postsolves feasibly: small integer
    /// programs plus a zero-cost column `z` (last) unbounded in one direction, placed in
    /// rows that mostly relax in that direction. Oracle: the same problem with `z`
    /// infinite bound replaced by `-1e6` / `1e6`, solved exactly
    /// ([`exact_min_one_continuous`]) when `z` is continuous, enumerated over `[-60, 60]`
    /// when it is integral; every row end lies well inside, so the replaced bound
    /// changes nothing. `XSEED`
    /// reseeds.
    #[test]
    fn forcing_columns_preserve_the_optimum() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(77));
        let (mut checked, mut forced, mut rows_removed, mut smaller) =
            (0usize, 0usize, 0usize, 0usize);
        for _ in 0..20000 {
            let ni = r.int(1, 3) as usize;
            let n = ni + 1;
            let mut l: Vec<f64> = (0..ni).map(|_| r.int(-2, 1) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + r.int(0, 3) as f64).collect();
            let down = r.int(0, 1) == 0;
            let other = if r.int(0, 2) == 0 {
                INF
            } else {
                r.int(-3, 3) as f64
            };
            let (lz, uz) = if down {
                (-INF, other)
            } else {
                (if other.is_finite() { other } else { -INF }, INF)
            };
            l.push(lz);
            u.push(uz);
            let mut c: Vec<f64> = (0..ni).map(|_| r.int(-4, 4) as f64).collect();
            c.push(if r.int(0, 5) == 0 { 1.0 } else { 0.0 });
            let m = r.int(1, 4) as usize;
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..m {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..ni {
                    if r.int(0, 2) > 0 {
                        let v = r.int(-3, 3) as f64;
                        if v != 0.0 {
                            ri.push(j);
                            rv.push(v);
                        }
                    }
                }
                let with_z = r.int(0, 3) > 0;
                let leq = r.int(0, 1) == 0;
                let base = r.int(-4, 4) as f64;
                if with_z {
                    // Relaxing orientation, sometimes broken on purpose.
                    let mag = [1.0, 2.0, 0.5][r.int(0, 2) as usize];
                    let relax = r.int(0, 7) > 0;
                    // down & leq: a > 0 relaxes; flip per orientation.
                    let mut a = if down == leq { mag } else { -mag };
                    if !relax {
                        a = -a;
                    }
                    ri.push(ni);
                    rv.push(a);
                }
                if ri.is_empty() {
                    continue;
                }
                match (r.int(0, 9), leq) {
                    (0, _) => {
                        lo.push(base);
                        up.push(base);
                    }
                    (_, true) => {
                        lo.push(-INF);
                        up.push(base);
                    }
                    (_, false) => {
                        lo.push(base);
                        up.push(INF);
                    }
                }
                rows.push((ri, rv));
            }
            let mut is_int = vec![true; n];
            is_int[ni] = r.int(0, 1) == 0;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let mut oracle = f.clone();
            let want = if f.is_int[ni] {
                // Enumerate z over a box wide enough for every row end (|t| <= ~40).
                oracle.l[ni] = oracle.l[ni].max(-60.0);
                oracle.u[ni] = oracle.u[ni].min(60.0);
                brute_min(&oracle).map(|(v, _)| v)
            } else {
                oracle.l[ni] = oracle.l[ni].max(-1e6);
                oracle.u[ni] = oracle.u[ni].min(1e6);
                exact_min_one_continuous(&oracle)
            };
            if want.is_some_and(|v| v.abs() > 1e5) || (f.is_int[ni] && f.c[ni] != 0.0) {
                continue; // z's cost drives it to the replaced bound: unbounded
            }
            let run = |on: bool| {
                FORCING_COLS_TEST.with(|t| t.set(Some(on)));
                let p = presolve_impl(
                    &f, 1e-9, 20, false, false, None, true, false, false, false, None,
                );
                FORCING_COLS_TEST.with(|t| t.set(None));
                p
            };
            let base = run(false);
            let p = run(true);
            forced += p.stats.forcing_cols;
            rows_removed += p.stats.forcing_col_rows;
            if p.form.rows.len() + p.keep_cols.len() < base.form.rows.len() + base.keep_cols.len() {
                smaller += 1;
            }
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            if p.form.l.iter().chain(&p.form.u).any(|v| !v.is_finite())
                || p.form.is_int.iter().any(|&b| !b)
            {
                continue; // z survived (another rule or refused): not enumerable
            }
            let got = brute_min(&p.form);
            match (want, &got) {
                (None, None) => {}
                (Some(wv), Some((gv, gx))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                    assert!(x
                        .iter()
                        .zip(&f.l)
                        .zip(&f.u)
                        .all(|((x, l), u)| *x >= l - 1e-9 && *x <= u + 1e-9));
                    assert!(
                        !f.is_int[ni] || x[ni] == x[ni].round(),
                        "integral z postsolved fractional: {x:?}"
                    );
                    let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    assert!(
                        (v - wv).abs() <= 1e-9,
                        "postsolved value {v} vs {wv} for {f:?}"
                    );
                }
                _ => panic!("feasibility changed: {want:?} vs {got:?} for {f:?}"),
            }
        }
        eprintln!(
            "forcing cols: checked {checked} forced {forced} rows {rows_removed} smaller {smaller}"
        );
        assert!(
            checked > 3000 && forced > 1000 && rows_removed > 1500 && smaller > 500,
            "forcing columns fired too little: checked {checked} forced {forced} rows {rows_removed} smaller {smaller}"
        );
    }

    /// Pin the rules graduated on 2026-12-06 OFF (`zc`: zero-cost singletons too) for a
    /// probe that measures how often an older rule fires: with them on they take some of
    /// its cases first. `None` restores the defaults.
    fn pin_graduated_2026_12_06(v: Option<bool>, zc: bool) {
        STRENGTHEN_INEQ_TEST.with(|t| t.set(v));
        COL_STUFFING_TEST.with(|t| t.set(v));
        FM_TEST.with(|t| t.set(v));
        ENUMERATION_TEST.with(|t| t.set(v));
        if zc {
            ZERO_COST_SINGLETON_TEST.with(|t| t.set(v));
        }
    }

    /// `DISCOPT_MILP_PRESOLVE_ZERO_COST_SINGLETON` ([`Work::zero_cost_singletons`]) keeps
    /// the optimum and the postsolve feasible: 20,000 programs with integer columns and
    /// one continuous `z` (cost usually 0, sometimes not; usually in one row, sometimes
    /// two; ranged, equation or one-sided rows; finite or infinite bounds), checked
    /// against the exact optimum (`exact_min_one_continuous`). `XSEED` reseeds.
    #[test]
    fn zero_cost_singletons_preserve_the_optimum() {
        pin_graduated_2026_12_06(Some(false), false);
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(77));
        let (mut checked, mut fired, mut smaller) = (0usize, 0usize, 0usize);
        for _ in 0..20000 {
            let ni = r.int(1, 3) as usize;
            let n = ni + 1;
            let mut l: Vec<f64> = (0..ni).map(|_| r.int(-2, 1) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + r.int(0, 3) as f64).collect();
            let lz = if r.int(0, 3) == 0 {
                -INF
            } else {
                r.int(-3, 1) as f64
            };
            let uz = if r.int(0, 3) == 0 {
                INF
            } else {
                lz.max(-3.0) + r.int(0, 3) as f64
            };
            l.push(lz);
            u.push(uz);
            let mut c: Vec<f64> = (0..ni).map(|_| r.int(-4, 4) as f64).collect();
            c.push(if r.int(0, 7) == 0 { 1.0 } else { 0.0 });
            let m = r.int(1, 3) as usize;
            let z_rows = if r.int(0, 5) == 0 { 2 } else { 1 };
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for k in 0..m {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..ni {
                    if r.int(0, 2) > 0 {
                        let v = r.int(-3, 3) as f64;
                        if v != 0.0 {
                            ri.push(j);
                            rv.push(v);
                        }
                    }
                }
                if k < z_rows {
                    ri.push(ni);
                    rv.push([1.0, -2.0, 0.5, -1.0][r.int(0, 3) as usize]);
                }
                if ri.is_empty() {
                    continue;
                }
                let base = r.int(-4, 4) as f64;
                match r.int(0, 5) {
                    0 => {
                        lo.push(base);
                        up.push(base);
                    }
                    1 => {
                        lo.push(-INF);
                        up.push(base);
                    }
                    2 => {
                        lo.push(base);
                        up.push(INF);
                    }
                    _ => {
                        lo.push(base);
                        up.push(base + r.int(1, 4) as f64);
                    }
                }
                rows.push((ri, rv));
            }
            let mut is_int = vec![true; n];
            is_int[ni] = false;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let mut oracle = f.clone();
            oracle.l[ni] = oracle.l[ni].max(-1e6);
            oracle.u[ni] = oracle.u[ni].min(1e6);
            let want = exact_min_one_continuous(&oracle);
            if want.is_some_and(|v| v.abs() > 1e5) {
                continue; // z's cost drives it to the replaced bound: unbounded
            }
            let run = |on: bool| {
                ZERO_COST_SINGLETON_TEST.with(|t| t.set(Some(on)));
                let p = presolve_impl(
                    &f, 1e-9, 20, false, false, None, true, false, false, false, None,
                );
                ZERO_COST_SINGLETON_TEST.with(|t| t.set(None));
                p
            };
            let base = run(false);
            let p = run(true);
            fired += p.stats.zero_cost_singletons;
            if p.form.rows.len() + p.keep_cols.len() < base.form.rows.len() + base.keep_cols.len() {
                smaller += 1;
            }
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            if p.form.l.iter().chain(&p.form.u).any(|v| !v.is_finite())
                || p.form.is_int.iter().any(|&b| !b)
            {
                continue; // z survived: not enumerable
            }
            let got = brute_min(&p.form);
            match (want, &got) {
                (None, None) => {}
                (Some(wv), Some((gv, gx))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                    assert!(x
                        .iter()
                        .zip(&f.l)
                        .zip(&f.u)
                        .all(|((x, l), u)| *x >= l - 1e-9 && *x <= u + 1e-9));
                    let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    assert!(
                        (v - wv).abs() <= 1e-9,
                        "postsolved value {v} vs {wv} for {f:?}"
                    );
                }
                _ => panic!("feasibility changed: {want:?} vs {got:?} for {f:?}"),
            }
        }
        eprintln!("zero-cost singletons: checked {checked} fired {fired} smaller {smaller}");
        assert!(
            checked > 5000 && fired > 2000 && smaller > 500,
            "zero-cost singletons fired too little: checked {checked} fired {fired} smaller {smaller}"
        );
        pin_graduated_2026_12_06(None, false);
    }

    /// `DISCOPT_MILP_PRESOLVE_STRENGTHEN_INEQ` ([`Work::strengthen_inequalities`]):
    /// (1) on 20,000 random one-sided rows over integer columns with small boxes (some
    /// with negative bounds, some with a fractional side), every integer point of the
    /// box satisfies the strengthened row exactly when it satisfies the original (to
    /// 1e-9); (2) on 4,000 random programs the full presolve keeps the optimum and the
    /// postsolve feasible. Each part must fire (CLAUDE.md §6). `XSEED` reseeds.
    #[test]
    fn strengthened_inequalities_keep_the_integer_points() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(77));
        let (mut rows_checked, mut points, mut strengthened) = (0usize, 0usize, 0usize);
        for _ in 0..20000 {
            let n = r.int(2, 4) as usize;
            let l: Vec<f64> = (0..n).map(|_| r.int(-1, 0) as f64).collect();
            let u: Vec<f64> = l.iter().map(|&v| v + r.int(1, 3) as f64).collect();
            let vals: Vec<f64> = (0..n)
                .map(|_| {
                    let v = r.int(1, 9) as f64 * if r.int(0, 3) == 0 { -1.0 } else { 1.0 };
                    if r.int(0, 4) == 0 {
                        v * 0.5
                    } else {
                        v
                    }
                })
                .collect();
            let base = r.int(-3, 12) as f64 + if r.int(0, 3) == 0 { 0.5 } else { 0.0 };
            let leq = r.int(0, 1) == 0;
            let (lo, up) = if leq { (-INF, base) } else { (base, INF) };
            let f = RowForm {
                n,
                rows: vec![((0..n).collect(), vals.clone())],
                lo: vec![lo],
                up: vec![up],
                c: vec![0.0; n],
                l: l.clone(),
                u: u.clone(),
                is_int: vec![true; n],
            };
            let mut w = Work::new(&f, 1e-9);
            if !w.strengthen_inequalities() {
                continue;
            }
            strengthened += w.stats.strengthened_coefs;
            rows_checked += 1;
            let (ri, rv) = &w.rows[0];
            let mut x = l.clone();
            loop {
                let orig: f64 = vals.iter().zip(&x).map(|(a, x)| a * x).sum();
                let new: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                let ok0 = orig >= lo - 1e-9 && orig <= up + 1e-9;
                let ok1 = new >= w.lo[0] - 1e-9 && new <= w.up[0] + 1e-9;
                assert_eq!(
                    ok0, ok1,
                    "point {x:?}: original {vals:?} [{lo}, {up}] vs {ri:?} {rv:?} [{}, {}]",
                    w.lo[0], w.up[0]
                );
                points += 1;
                let mut k = 0;
                while k < n && x[k] == u[k] {
                    x[k] = l[k];
                    k += 1;
                }
                if k == n {
                    break;
                }
                x[k] += 1.0;
            }
        }
        eprintln!(
            "strengthen ineq: rows {rows_checked} points {points} coefficients {strengthened}"
        );
        assert!(
            rows_checked > 2000 && strengthened > 2000,
            "fired too little: rows {rows_checked} coefficients {strengthened}"
        );
        // (2) Through the whole presolve.
        let (mut checked, mut fired) = (0usize, 0usize);
        for _ in 0..4000 {
            let f = random_ip(&mut r);
            let want = brute_min(&f);
            STRENGTHEN_INEQ_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, false, None,
            );
            STRENGTHEN_INEQ_TEST.with(|t| t.set(None));
            fired += p.stats.strengthened_coefs;
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            match (&want, &brute_min(&p.form)) {
                (None, None) => {}
                (Some((wv, _)), Some((gv, gx))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                }
                (w, g) => panic!("feasibility changed: {w:?} vs {g:?} for {f:?}"),
            }
        }
        eprintln!("strengthen ineq presolve: checked {checked} fired {fired}");
        assert!(
            checked > 1000 && fired > 50,
            "presolve arm fired too little: checked {checked} fired {fired}"
        );
    }

    /// The strengthened row was `-y + 1.4e-16 x >= -2`. By it column stuffing fixed `x`, the
    /// only integer with a cost, at the bound that costs more: that point is feasible, so no
    /// check objected, and the solve certified -9.04 for an optimum of -9.875.
    #[test]
    fn strengthening_leaves_no_rounding() {
        let f = RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![-1.0, 0.08333333333333333])],
            lo: vec![-2.1666666666666665],
            up: vec![INF],
            c: vec![-2.0, 0.8333333333333334],
            l: vec![2.0, -2.0],
            u: vec![4.0, -1.0],
            is_int: vec![true; 2],
        };
        let mut w = Work::new(&f, 1e-9);
        assert!(w.strengthen_inequalities());
        assert_eq!(w.rows[0], (vec![0], vec![-1.0]));
        // The points are the same: y = 2, and x is free.
        assert!((w.lo[0] + 2.0).abs() < 1e-12, "{}", w.lo[0]);
        let p = presolve_until(&f, 1e-9, 20, true, true, None);
        let x = p.postsolve(&vec![0.0; p.form.n], 2);
        assert_eq!((p.form.n, x), (0, vec![2.0, -2.0]));
    }

    /// See [`presolve_exact`]: the bound of `z` rests on a bound of `y` that rests on it.
    #[test]
    fn exact_presolve_rests_no_bound_on_itself() {
        // x, y, z, b: x - z + b = 4, y + z <= side, y + 3.5 z - b = 8.
        let form = |side: f64, c: [f64; 4]| RowForm {
            n: 4,
            rows: vec![
                (vec![0, 2, 3], vec![1.0, -1.0, 1.0]),
                (vec![1, 2], vec![1.0, 1.0]),
                (vec![1, 2, 3], vec![1.0, 3.5, -1.0]),
            ],
            lo: vec![4.0, f64::NEG_INFINITY, 8.0],
            up: vec![4.0, side, 8.0],
            c: c.to_vec(),
            l: vec![-1.0, f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0],
            u: vec![INF, INF, 1.0, 1.0],
            is_int: vec![false, false, false, true],
        };
        let exact = |f: &RowForm| presolve_exact(f, 1e-9, 20, true, true, None);
        assert!(exact(&form(-6.0, [0.0; 4])).infeasible);
        for c in [[0.0; 4], [0.0, 0.0, -1.0, 0.0], [-1.0, 0.0, 0.0, 0.0]] {
            let p = exact(&form(5.5, c));
            assert_eq!((p.infeasible, p.form.n), (false, 0), "{:?}", p.form);
            let x = p.postsolve(&[], 4);
            for (x, only) in x.iter().zip([5.0, 4.5, 1.0, 0.0]) {
                assert!((x - only).abs() < 1e-9, "{x} {only} {c:?}");
            }
        }
    }

    /// `DISCOPT_MILP_PRESOLVE_COL_STUFFING` ([`Work::col_stuffing`]) keeps the optimum
    /// value and postsolves to an optimal point: 20,000 programs of integer columns plus
    /// an optional continuous last column, with one-sided rows holding several singleton
    /// columns of mixed cost signs; exact optimum by enumeration
    /// (`exact_min_one_continuous` with a continuous column). `XSEED` reseeds.
    /// Programs with integer columns and one continuous zero-cost column (the last)
    /// that appears only in inequality and ranged rows, sometimes with an infinite
    /// bound. [`Work::fourier_motzkin`] alone must keep, for every integer point of the
    /// box, "some value of the continuous column is feasible" exactly as the
    /// eliminated system says (the projection); the whole presolve with the rule on must
    /// keep the optimum (`exact_min_one_continuous`) and return a feasible postsolved
    /// point. `XSEED` reseeds.
    /// #2225: a cover whose coefficients all round to 0 (`lambda < al *
    /// SMALL_MATRIX_VALUE`, HiGHS's `slackupper >= 0` assert) stops the row instead of
    /// spinning. The row is MIPcc27 neos-5115982-kedron's row 2334 as presolve held
    /// it: `x - 8e6 y >= -7999999.037`, `x` in [0, 0.9625], `y` binary. Before the fix
    /// `strengthen_inequalities` never returned on it.
    #[test]
    fn strengthen_inequalities_stops_on_a_degenerate_cover() {
        let (lo, a, b) = (-7_999_999.037, 1.0, -8.0e6);
        let f = RowForm {
            n: 2,
            rows: vec![(vec![0, 1], vec![a, b])],
            lo: vec![lo],
            up: vec![INF],
            c: vec![0.0; 2],
            l: vec![0.0, 0.0],
            u: vec![0.9625, 1.0],
            is_int: vec![false, true],
        };
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut w = Work::new(&f, 1e-9);
            w.strengthen_inequalities();
            let _ = tx.send(w);
        });
        let w = rx
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("strengthen_inequalities did not return on a degenerate cover");
        assert_eq!(
            w.stats.strengthen_degenerate_covers, 1,
            "the guard did not fire"
        );
        // The row still accepts exactly the points the original does: y = 1 needs
        // x >= 0.963 > 0.9625 (infeasible); y = 0 accepts every x in [0, 0.9625].
        let (ri, rv) = &w.rows[0];
        let mut checked = 0;
        for y in [0.0, 1.0] {
            for k in 0..=100 {
                let x = 0.9625 * k as f64 / 100.0;
                let pt = [x, y];
                let orig = a * x + b * y >= lo - 1e-9;
                let act: f64 = ri.iter().zip(rv).map(|(&j, c)| c * pt[j]).sum();
                let new = act >= w.lo[0] - 1e-9 && act <= w.up[0] + 1e-9;
                assert_eq!(orig, new, "point ({x}, {y})");
                checked += 1;
            }
        }
        assert_eq!(checked, 202);
    }

    #[test]
    fn fourier_motzkin_keeps_the_projection() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(53));
        let (mut points, mut elim, mut checked) = (0usize, 0usize, 0usize);
        for _ in 0..6000 {
            let ni = r.int(2, 4) as usize;
            let n = ni + 1;
            let h = ni;
            let mut l: Vec<f64> = (0..n).map(|_| r.int(-1, 0) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + r.int(1, 2) as f64).collect();
            l[h] = if r.int(0, 3) == 0 {
                -INF
            } else {
                r.int(-2, 0) as f64
            };
            u[h] = if r.int(0, 3) == 0 {
                INF
            } else {
                r.int(1, 3) as f64
            };
            let mut c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64).collect();
            c[h] = 0.0;
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(2, 4) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..ni {
                    if r.int(0, 2) > 0 {
                        ri.push(j);
                        rv.push(r.int(-3, 3) as f64);
                    }
                }
                ri.push(h);
                let a = r.int(1, 3) as f64 * if r.int(0, 1) == 0 { -1.0 } else { 1.0 };
                rv.push(if r.int(0, 4) == 0 { a * 0.5 } else { a });
                let keep: Vec<usize> = (0..ri.len()).filter(|&k| rv[k] != 0.0).collect();
                let (ri, rv): (Vec<usize>, Vec<f64>) = keep.iter().map(|&k| (ri[k], rv[k])).unzip();
                let base = r.int(-3, 4) as f64;
                match r.int(0, 4) {
                    0 => {
                        lo.push(base - r.int(1, 3) as f64);
                        up.push(base);
                    }
                    1 | 2 => {
                        lo.push(-INF);
                        up.push(base);
                    }
                    _ => {
                        lo.push(base);
                        up.push(INF);
                    }
                }
                rows.push((ri, rv));
            }
            // A row of integer columns only, so not every row holds `h`.
            if r.int(0, 1) == 0 {
                rows.push((vec![0, 1], vec![1.0, 1.0]));
                lo.push(-INF);
                up.push(r.int(0, 3) as f64);
            }
            let mut is_int = vec![true; n];
            is_int[h] = false;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            // The rule alone.
            let mut w = Work::new(&f, 1e-9);
            w.fourier_motzkin();
            if w.infeasible {
                assert!(
                    exact_min_one_continuous(&f).is_none(),
                    "declared infeasible: {f:?}"
                );
                continue;
            }
            elim += w.stats.fm_cols;
            if w.stats.fm_cols > 0 {
                let mut x = f.l[..h].to_vec();
                x.push(0.0);
                loop {
                    points += 1;
                    // Original: some x_h in [l_h, u_h] satisfies every row.
                    let (mut hl, mut hu) = (f.l[h], f.u[h]);
                    let mut ok = true;
                    for (k, (ri, rv)) in f.rows.iter().enumerate() {
                        let (mut a, mut rest) = (0.0, 0.0);
                        for (&j, &v) in ri.iter().zip(rv) {
                            if j == h {
                                a += v;
                            } else {
                                rest += v * x[j];
                            }
                        }
                        if a == 0.0 {
                            ok &= rest >= f.lo[k] - 1e-9 && rest <= f.up[k] + 1e-9;
                        } else {
                            let (t1, t2) = ((f.lo[k] - rest) / a, (f.up[k] - rest) / a);
                            let (q1, q2) = if a > 0.0 { (t1, t2) } else { (t2, t1) };
                            hl = hl.max(q1);
                            hu = hu.min(q2);
                        }
                    }
                    let orig = ok && hl <= hu + 1e-9;
                    // Eliminated system: the alive rows, which no longer hold `h`.
                    let elim_ok = (0..w.rows.len()).filter(|&k| w.row_alive[k]).all(|k| {
                        let (ri, rv) = &w.rows[k];
                        assert!(!ri.contains(&h), "an alive row still holds the column");
                        let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                        v >= w.lo[k] - 1e-7 && v <= w.up[k] + 1e-7
                    });
                    assert_eq!(orig, elim_ok, "projection differs at {x:?} for {f:?}");
                    let mut j = 0;
                    while j < h && x[j] >= f.u[j] {
                        x[j] = f.l[j];
                        j += 1;
                    }
                    if j == h {
                        break;
                    }
                    x[j] += 1.0;
                }
            }
            // The whole presolve with the rule on.
            let want = exact_min_one_continuous(&f);
            FM_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, false, None,
            );
            FM_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            if p.form.is_int.iter().any(|&b| !b) {
                continue; // the continuous column survived: no exact reduced oracle
            }
            match (
                want,
                brute_min(&p.form).map(|(v, x)| (v, p.postsolve(&x, f.n))),
            ) {
                (None, None) => {}
                (Some(wv), Some((gv, x))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-7,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    assert!(
                        row_form_feasible(&f, &x, 1e-7),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                }
                (w, g) => panic!("feasibility changed: {w:?} vs {g:?} for {f:?}"),
            }
        }
        eprintln!("fourier-motzkin: points {points} eliminations {elim} checked {checked}");
        assert!(elim > 500, "the rule fired too rarely: {elim}");
        assert!(points > 5000, "too few points checked: {points}");
        assert!(checked > 500, "too few presolve optima checked: {checked}");
    }

    /// Random all-binary rows (coefficients in halves, either sign, one or both sides,
    /// some equations, some planted near-cliques) and an integer column in other rows.
    /// [`Work::normalise_clique_rows`] alone must keep the set of integer points of the
    /// box exactly (enumerated), and the whole presolve with it on must keep the optimum
    /// and return a feasible postsolved point. `XSEED` reseeds.
    /// `scale_mip` (HiGHS `scaleMIP`) on its own: at random points (integers on their
    /// grid, continuous columns anywhere in their box), the original rows hold exactly
    /// when the scaled rows hold at `x' = x / col_scale`, the objective is unchanged,
    /// integer columns are never scaled, every scale is a power of 2, and postsolve's
    /// `PostOp::Scale` maps `x'` back to `x`.
    #[test]
    fn scale_mip_keeps_rows_objective_and_postsolve() {
        let mut r = Lcg(5);
        let (mut rows_scaled, mut cols_scaled, mut flipped, mut checked) = (0usize, 0, 0, 0);
        for _ in 0..3000 {
            let n = r.int(2, 6) as usize;
            let is_int: Vec<bool> = (0..n).map(|_| r.int(0, 2) == 0).collect();
            let l: Vec<f64> = (0..n).map(|_| r.int(-3, 0) as f64).collect();
            let u: Vec<f64> = l.iter().map(|&v| v + r.int(1, 4) as f64).collect();
            let c: Vec<f64> = (0..n).map(|_| r.int(-5, 5) as f64 * 0.37).collect();
            let mags = [0.011, 0.3, 1.0, 9.0, 130.0];
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(1, 5) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..n {
                    if r.int(0, 1) == 0 {
                        let v = r.int(-3, 3);
                        if v != 0 {
                            ri.push(j);
                            rv.push(v as f64 * mags[r.int(0, 4) as usize]);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                let b = r.int(-4, 4) as f64 * 0.9;
                let (a, z) = match r.int(0, 3) {
                    0 => (b, b),
                    1 => (b, INF),
                    2 => (-INF, b),
                    _ => (b - 2.5, b),
                };
                rows.push((ri, rv));
                lo.push(a);
                up.push(z);
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int: is_int.clone(),
            };
            let mut g = f.clone();
            let keep: Vec<usize> = (0..n).collect();
            let mut row_scale = vec![1.0; g.rows.len()];
            let mut col_scale = vec![1.0; n];
            let mut ops = Vec::new();
            let mut stats = PresolveStats::default();
            scale_mip(
                &mut g,
                &keep,
                &mut row_scale,
                &mut col_scale,
                &mut ops,
                &mut stats,
            );
            rows_scaled += stats.scaled_rows;
            cols_scaled += stats.scaled_cols;
            flipped += row_scale.iter().filter(|&&t| t < 0.0).count();
            for (j, &s) in col_scale.iter().enumerate() {
                assert!(
                    s > 0.0 && s.log2().fract() == 0.0,
                    "scale {s} not a power of 2"
                );
                assert!(s == 1.0 || !is_int[j], "integer column {j} scaled");
            }
            for &t in &row_scale {
                assert!(
                    t.abs().log2().fract() == 0.0,
                    "row scale {t} not a power of 2"
                );
            }
            let p = Presolved {
                form: g.clone(),
                keep_cols: keep.clone(),
                keep_rows: (0..g.rows.len()).collect(),
                row_shift: vec![0.0; g.rows.len()],
                row_rewritten: vec![false; g.rows.len()],
                row_scale: row_scale.clone(),
                col_scale: col_scale.clone(),
                col_offset: vec![0.0; n],
                ops,
                offset: 0.0,
                infeasible: false,
                stats,
                implied_int_cols: Vec::new(),
            };
            for _ in 0..40 {
                let x: Vec<f64> = (0..n)
                    .map(|j| {
                        if is_int[j] {
                            r.int(f.l[j] as i64, f.u[j] as i64) as f64
                        } else {
                            f.l[j] + (f.u[j] - f.l[j]) * r.int(0, 1000) as f64 / 1000.0
                        }
                    })
                    .collect();
                let xs: Vec<f64> = (0..n).map(|j| x[j] / col_scale[j]).collect();
                let back = p.postsolve(&xs, n);
                for j in 0..n {
                    assert!(
                        (back[j] - x[j]).abs() <= 1e-12 * (1.0 + x[j].abs()),
                        "postsolve"
                    );
                    assert!(xs[j] >= g.l[j] - 1e-12 && xs[j] <= g.u[j] + 1e-12, "box");
                }
                let o1: f64 = (0..n).map(|j| f.c[j] * x[j]).sum();
                let o2: f64 = (0..n).map(|j| g.c[j] * xs[j]).sum();
                assert!((o1 - o2).abs() <= 1e-9 * (1.0 + o1.abs()), "objective");
                for k in 0..f.rows.len() {
                    let act = |h: &RowForm, y: &[f64]| -> f64 {
                        h.rows[k]
                            .0
                            .iter()
                            .zip(&h.rows[k].1)
                            .map(|(&j, a)| a * y[j])
                            .sum()
                    };
                    let (a1, a2) = (act(&f, &x), act(&g, &xs));
                    let t = row_scale[k];
                    // Activity scales by `t` (powers of 2: exactly, up to summation order).
                    assert!((a2 - t * a1).abs() <= 1e-9 * (1.0 + a2.abs()), "activity");
                    let (lo1, up1) = (f.lo[k] * t, f.up[k] * t);
                    let (wl, wu) = if t > 0.0 { (lo1, up1) } else { (up1, lo1) };
                    assert_eq!((g.lo[k], g.up[k]), (wl, wu), "sides");
                    checked += 1;
                }
            }
        }
        eprintln!(
            "scale mip: rows scaled {rows_scaled} cols scaled {cols_scaled} flipped {flipped} \
             row checks {checked}"
        );
        assert!(rows_scaled > 1000 && cols_scaled > 300 && flipped > 200 && checked > 100_000);
    }

    /// `DISCOPT_MILP_PRESOLVE_DOMCOL_FIX`: the pairwise dominated-column rule's fixing
    /// routes (dominating bound implied by the rows, common clique after probing, mixed
    /// column types) keep the optimum. Planted: a column `k` copied from `j` with a cost
    /// and `<=`-row coefficients no better, sometimes a clique row holding both,
    /// sometimes a row `x_j - x_m <= 0` (with `u_m <= u_j`) implying `x_j`'s upper bound;
    /// the last column is continuous in half the models (exact optimum over it).
    /// `DISCOPT_MILP_PRESOLVE_INT_ROWS` ([`Work::int_rows`]): on all-integer models
    /// every grid point keeps its status (an original point satisfies the reduced rows
    /// with the substituted columns equal to their formulas; a reduced point postsolves
    /// to an original one), and through the whole presolve the optimum is kept, with
    /// one continuous column in a third of the models. Planted: equations for simple
    /// probing (a unit-range integer column whose coefficient is half the activity
    /// range), rows with fractional coefficients of a small common denominator
    /// (integral scaling), and rows with irrational coefficients (Chvatal-Gomory).
    #[test]
    fn int_rows_keep_the_solution_set() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(61));
        let (mut points, mut probed, mut scaled, mut cg, mut checked) = (0usize, 0, 0, 0, 0);
        let irr = [
            0.7071067811865476,
            1.4142135623730951,
            2.718281828459045,
            0.5772156649015329,
        ];
        for _ in 0..5000 {
            let n = r.int(3, 5) as usize;
            let cont = r.int(0, 2) == 0;
            let mut is_int = vec![true; n];
            if cont {
                is_int[n - 1] = false;
            }
            let mut l = vec![0.0; n];
            let mut u = vec![1.0; n];
            for j in 0..n {
                if r.int(0, 2) == 0 {
                    l[j] = r.int(-1, 0) as f64;
                    u[j] = l[j] + r.int(1, 3) as f64;
                }
            }
            let c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(1, 3) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                let kind = r.int(0, 2);
                for j in 0..n {
                    if r.int(0, 2) > 0 {
                        let sg = if r.int(0, 1) == 0 { 1.0 } else { -1.0 };
                        let a = match kind {
                            0 => r.int(1, 4) as f64 * 0.5,
                            1 => r.int(1, 5) as f64 / 3.0,
                            _ => irr[r.int(0, 3) as usize] * r.int(1, 2) as f64,
                        };
                        ri.push(j);
                        rv.push(sg * a);
                    }
                }
                if ri.len() < 2 {
                    continue;
                }
                let b = r.int(-3, 5) as f64 * 0.37;
                match r.int(0, 2) {
                    0 => {
                        lo.push(-INF);
                        up.push(b);
                    }
                    1 => {
                        lo.push(b);
                        up.push(INF);
                    }
                    _ => {
                        lo.push(b - r.int(1, 4) as f64 * 0.6);
                        up.push(b);
                    }
                }
                rows.push((ri, rv));
            }
            if r.int(0, 1) == 0 {
                // A probing equation: x_b (unit range) with |a_b| = sum |a_i| (u_i - l_i).
                let bcol = r.int(0, n as i64 - 1) as usize;
                if is_int[bcol] && u[bcol] - l[bcol] == 1.0 {
                    let (mut ri, mut rv) = (Vec::new(), Vec::new());
                    let mut tot = 0.0;
                    for j in 0..n {
                        if j != bcol && r.int(0, 2) > 0 {
                            let a = r.int(1, 3) as f64 * if r.int(0, 1) == 0 { 1.0 } else { -1.0 };
                            tot += a.abs() * (u[j] - l[j]);
                            ri.push(j);
                            rv.push(a);
                        }
                    }
                    if ri.len() >= 2 {
                        let ab = if r.int(0, 1) == 0 { tot } else { -tot };
                        ri.push(bcol);
                        rv.push(ab);
                        let (mut mn, mut mx) = (0.0, 0.0);
                        for (&j, &a) in ri.iter().zip(&rv) {
                            let (p, q): (f64, f64) = (a * l[j], a * u[j]);
                            mn += p.min(q);
                            mx += p.max(q);
                        }
                        let rhs = 0.5 * (mn + mx);
                        rows.push((ri, rv));
                        lo.push(rhs);
                        up.push(rhs);
                    }
                }
            }
            if rows.is_empty() {
                continue;
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int: is_int.clone(),
            };
            if !cont {
                let mut w = Work::new(&f, 1e-9);
                w.int_rows();
                probed += w.stats.eq_probed_rows;
                scaled += w.stats.int_scaled_rows;
                cg += w.stats.cg_rows;
                let p = Presolved {
                    form: f.clone(),
                    keep_cols: (0..n).collect(),
                    keep_rows: Vec::new(),
                    row_shift: Vec::new(),
                    row_rewritten: Vec::new(),
                    row_scale: Vec::new(),
                    col_scale: vec![1.0; n],
                    col_offset: vec![0.0; n],
                    ops: w.ops.clone(),
                    offset: 0.0,
                    infeasible: w.infeasible,
                    stats: PresolveStats::default(),
                    implied_int_cols: Vec::new(),
                };
                let red = |x: &[f64]| -> bool {
                    (0..n).all(|j| {
                        !w.col_alive[j] || (x[j] >= w.l[j] - 1e-9 && x[j] <= w.u[j] + 1e-9)
                    }) && (0..w.rows.len()).filter(|&q| w.row_alive[q]).all(|q| {
                        let (ri, rv) = &w.rows[q];
                        let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                        v >= w.lo[q] - 1e-9 && v <= w.up[q] + 1e-9
                    })
                };
                let mut x = f.l.clone();
                loop {
                    points += 1;
                    let o = row_form_feasible(&f, &x, 1e-9);
                    if o {
                        assert!(
                            !w.infeasible,
                            "declared infeasible with {x:?} feasible: {f:?}"
                        );
                        assert!(red(&x), "feasible {x:?} cut off: {f:?}");
                        let y = p.postsolve(&x, n);
                        assert!(
                            (0..n).all(|j| (y[j] - x[j]).abs() <= 1e-9),
                            "substituted columns of feasible {x:?} differ: {y:?} for {f:?}"
                        );
                    }
                    if !w.infeasible && red(&x) {
                        let y = p.postsolve(&x, n);
                        assert!(
                            row_form_feasible(&f, &y, 1e-9),
                            "reduced point {x:?} postsolves to infeasible {y:?} for {f:?}"
                        );
                    }
                    let mut j = 0;
                    while j < n && x[j] >= f.u[j] {
                        x[j] = f.l[j];
                        j += 1;
                    }
                    if j == n {
                        break;
                    }
                    x[j] += 1.0;
                }
            }
            let want = if cont {
                exact_min_one_continuous(&f)
            } else {
                brute_min(&f).map(|(v, _)| v)
            };
            INT_ROWS_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, false, false, None,
            );
            INT_ROWS_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let got = if p.form.is_int.iter().any(|&b| !b) {
                assert!(p.form.is_int[..p.form.n - 1].iter().all(|&b| b));
                exact_min_one_continuous(&p.form)
            } else {
                brute_min(&p.form).map(|(v, _)| v)
            };
            match (want, got) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    checked += 1;
                    assert!(
                        (a - (b + p.offset)).abs() <= 1e-7,
                        "optimum changed: {a} vs {} for {f:?}",
                        b + p.offset
                    );
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!(
            "int rows: points {points} probed eqs {probed} scaled {scaled} cg {cg} \
             optima checked {checked}"
        );
        assert!(probed > 200 && scaled > 500 && cg > 200, "fired too little");
        assert!(points > 100_000 && checked > 2500, "too few checks");
    }

    /// The rounding rules of [`Work::int_rows`] on rows that are (nearly) tight at a small
    /// integer point while some columns have bounds up to `1e10`. The Chvatal-Gomory rule shifts
    /// every column by its bound first; summed in `f64` that shift alone moved the side by
    /// more than the rounding's margin, and the rounded row cut the point off.
    #[test]
    fn int_rows_with_large_bounds_keep_a_tight_point() {
        use crate::lp::highs_cutgen::cdouble::CDouble;
        let mut r = Lcg(77);
        let (mut cg, mut scaled) = (0usize, 0usize);
        for k in 0..40_000 {
            let n = r.int(2, 5) as usize;
            let unit = if r.int(0, 1) == 0 {
                1.0 / r.int(2, 9) as f64
            } else {
                r.int(1_000, 20_000_000) as f64 / 9_999_991.0
            };
            let noise = [0.0, 1e-13, 1e-10, 1e-7][r.int(0, 3) as usize];
            let rv: Vec<f64> = (0..n)
                .map(|_| {
                    let c = r.int(1, 30) * if r.int(0, 1) == 0 { 1 } else { -1 };
                    c as f64 * unit * (1.0 + noise * r.int(-99, 99) as f64 / 99.0)
                })
                .collect();
            let p: Vec<f64> = (0..n).map(|_| r.int(0, 9) as f64).collect();
            let mut bound = |q: f64, sign: f64| {
                q + sign
                    * if r.int(0, 1) == 0 {
                        r.int(0, 3) as f64
                    } else {
                        r.int(100, 10_000_000_000) as f64
                    }
            };
            let l: Vec<f64> = p.iter().map(|&q| bound(q, -1.0)).collect();
            let u: Vec<f64> = p.iter().map(|&q| bound(q, 1.0)).collect();
            // How far the point is above `side`, exactly.
            let above = |row: &(Vec<usize>, Vec<f64>), side: f64| {
                let mut s = CDouble::new(-side);
                for (&j, &a) in row.0.iter().zip(&row.1) {
                    s += CDouble::new(a) * p[j];
                }
                s.to_f64()
            };
            let row = ((0..n).collect::<Vec<_>>(), rv);
            // Tight, or short of it by a part of a unit (which the scaling rule needs).
            let gap = unit * [0, 0, r.int(1, 9)][r.int(0, 2) as usize] as f64 / 10.0;
            let side = (above(&row, 0.0) - gap).next_down();
            let f = RowForm {
                n,
                rows: vec![row],
                lo: vec![side],
                up: vec![INF],
                c: vec![1.0; n],
                l,
                u,
                is_int: vec![true; n],
            };
            let mut w = Work::new(&f, 1e-9);
            w.int_rows();
            assert!(!w.infeasible, "model {k}");
            cg += w.stats.cg_rows;
            scaled += w.stats.int_scaled_rows;
            for q in (0..w.rows.len()).filter(|&q| w.row_alive[q]) {
                let e = above(&w.rows[q], w.lo[q]);
                assert!(
                    e >= -1e-6,
                    "model {k}: {p:?} is cut off by {e}: {:?} >= {} from {:?} >= {side}",
                    w.rows[q],
                    w.lo[q],
                    f.rows[0]
                );
            }
        }
        eprintln!("rounded: {cg} Chvatal-Gomory, {scaled} scaled");
        assert!(cg > 300 && scaled > 300, "{cg} {scaled}");
    }

    /// `DISCOPT_MILP_PRESOLVE_EQ_GCD` ([`Work::eq_gcd`]). On models with planted
    /// equations whose other coefficients share a gcd `d >= 2` and one coefficient
    /// coprime to it (some with fractional coefficients of a small denominator, so the
    /// integral scale is not 1), the rule alone: every feasible grid point maps through
    /// the composed column transforms to a point that is integral where the reduced
    /// problem says integer and satisfies the reduced rows and bounds, and every reduced
    /// grid point postsolves to a feasible original point. With one continuous column in
    /// a third of the models (an equation integral in the others, scaled into an
    /// implied integer), the whole presolve keeps the optimum.
    #[test]
    fn eq_gcd_keeps_the_solution_set() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(67));
        let (mut points, mut gcd_cols, mut fixed, mut implied, mut checked) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for _ in 0..6000 {
            let n = r.int(3, 5) as usize;
            let cont = r.int(0, 2) == 0;
            let mut is_int = vec![true; n];
            if cont {
                is_int[n - 1] = false;
            }
            let mut l = vec![0.0; n];
            let mut u = vec![0.0; n];
            for j in 0..n {
                l[j] = r.int(-3, 0) as f64;
                u[j] = l[j] + r.int(1, 7) as f64;
            }
            let c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let den = [1.0, 2.0, 3.0][r.int(0, 2) as usize];
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(1, 2) {
                // Planted: d * (k_j) on the others, one coefficient coprime to d.
                let d = r.int(2, 4);
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                let x1 = r.int(0, n as i64 - 1) as usize;
                for j in 0..n {
                    if cont && j == n - 1 {
                        continue;
                    }
                    let a = if j == x1 {
                        let mut a1 = r.int(1, 7);
                        while a1 % d == 0 {
                            a1 += 1;
                        }
                        a1
                    } else if r.int(0, 2) > 0 {
                        d * r.int(1, 2)
                    } else {
                        continue;
                    };
                    let sg = if r.int(0, 1) == 0 { 1.0 } else { -1.0 };
                    ri.push(j);
                    rv.push(sg * a as f64 / den);
                }
                if ri.len() < 2 {
                    continue;
                }
                let rhs = r.int(-6, 6) as f64 / den;
                rows.push((ri, rv));
                lo.push(rhs);
                up.push(rhs);
            }
            if cont {
                // An equation over the integers and the continuous column.
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..n - 1 {
                    if r.int(0, 1) == 0 {
                        ri.push(j);
                        rv.push(r.int(-3, 3) as f64 / den);
                    }
                }
                ri.push(n - 1);
                rv.push([0.3, 0.7, 1.5, 2.0, -0.25][r.int(0, 4) as usize]);
                let rhs = r.int(-4, 4) as f64 / den;
                rows.push((ri, rv));
                lo.push(rhs);
                up.push(rhs);
            }
            // A random inequality.
            let (mut ri, mut rv) = (Vec::new(), Vec::new());
            for j in 0..n {
                if r.int(0, 1) == 0 {
                    ri.push(j);
                    rv.push(r.int(-3, 3) as f64);
                }
            }
            if !ri.is_empty() {
                rows.push((ri, rv));
                lo.push(-INF);
                up.push(r.int(-2, 6) as f64);
            }
            if rows.is_empty() {
                continue;
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int: is_int.clone(),
            };
            if cont {
                let mut w = Work::new(&f, 1e-9);
                w.eq_gcd();
                implied += w.stats.eq_implied_int;
            } else {
                let mut w = Work::new(&f, 1e-9);
                w.eq_gcd();
                gcd_cols += w.stats.eq_gcd_cols;
                fixed += w.stats.eq_gcd_fixed;
                let p = Presolved {
                    form: f.clone(),
                    keep_cols: (0..n).collect(),
                    keep_rows: Vec::new(),
                    row_shift: Vec::new(),
                    row_rewritten: Vec::new(),
                    row_scale: Vec::new(),
                    col_scale: vec![1.0; n],
                    col_offset: vec![0.0; n],
                    ops: w.ops.clone(),
                    offset: 0.0,
                    infeasible: w.infeasible,
                    stats: PresolveStats::default(),
                    implied_int_cols: Vec::new(),
                };
                let red = |y: &[f64]| -> bool {
                    (0..n).all(|j| {
                        !w.col_alive[j]
                            || (y[j] >= w.l[j] - 1e-9
                                && y[j] <= w.u[j] + 1e-9
                                && (!w.is_int[j] || (y[j] - y[j].round()).abs() <= 1e-9))
                    }) && (0..w.rows.len()).filter(|&q| w.row_alive[q]).all(|q| {
                        let (ri, rv) = &w.rows[q];
                        let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * y[j]).sum();
                        v >= w.lo[q] - 1e-9 && v <= w.up[q] + 1e-9
                    })
                };
                // Original grid: feasible points map into the reduced problem.
                let mut x = f.l.clone();
                loop {
                    points += 1;
                    if row_form_feasible(&f, &x, 1e-9) {
                        assert!(!w.infeasible, "declared infeasible with {x:?}: {f:?}");
                        let y: Vec<f64> = (0..n)
                            .map(|j| (x[j] - w.col_aff[j].1) / w.col_aff[j].0)
                            .collect();
                        assert!(red(&y), "feasible {x:?} (as {y:?}) cut off: {f:?}");
                        let z = p.postsolve(&y, n);
                        assert!(
                            (0..n).all(|j| (z[j] - x[j]).abs() <= 1e-9),
                            "{x:?} does not round-trip: {z:?} for {f:?}"
                        );
                    }
                    let mut j = 0;
                    while j < n && x[j] >= f.u[j] {
                        x[j] = f.l[j];
                        j += 1;
                    }
                    if j == n {
                        break;
                    }
                    x[j] += 1.0;
                }
                // Reduced grid: feasible reduced points postsolve to feasible points.
                if !w.infeasible {
                    let mut y: Vec<f64> = (0..n)
                        .map(|j| if w.col_alive[j] { w.l[j] } else { 0.0 })
                        .collect();
                    loop {
                        if red(&y) {
                            let z = p.postsolve(&y, n);
                            assert!(
                                row_form_feasible(&f, &z, 1e-9)
                                    && (0..n).all(|j| (z[j] - z[j].round()).abs() <= 1e-9),
                                "reduced {y:?} postsolves to infeasible {z:?} for {f:?}"
                            );
                        }
                        let mut j = 0;
                        while j < n && (!w.col_alive[j] || y[j] >= w.u[j]) {
                            if w.col_alive[j] {
                                y[j] = w.l[j];
                            }
                            j += 1;
                        }
                        if j == n {
                            break;
                        }
                        y[j] += 1.0;
                    }
                }
            }
            let want = if cont {
                exact_min_one_continuous(&f)
            } else {
                brute_min(&f).map(|(v, _)| v)
            };
            EQ_GCD_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, false, false, None,
            );
            EQ_GCD_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let got = if p.form.is_int.iter().any(|&b| !b) {
                let h = p.form.n - 1;
                assert!(p.form.is_int[..h].iter().all(|&b| b));
                exact_min_one_continuous(&p.form)
            } else {
                brute_min(&p.form).map(|(v, x)| {
                    let y = p.postsolve(&x, n);
                    assert!(
                        row_form_feasible(&f, &y, 1e-7),
                        "reduced optimum {x:?} postsolves to infeasible {y:?} for {f:?}"
                    );
                    v
                })
            };
            match (want, got) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    checked += 1;
                    assert!(
                        (a - (b + p.offset)).abs() <= 1e-7,
                        "optimum changed: {a} vs {} for {f:?}",
                        b + p.offset
                    );
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!(
            "eq gcd: points {points} transformed {gcd_cols} fixed {fixed} implied ints \
             {implied} optima checked {checked}"
        );
        assert!(
            gcd_cols > 300 && fixed > 100 && implied > 100,
            "fired too little"
        );
        assert!(points > 100_000 && checked > 2000, "too few checks");
    }

    /// The clique route of `DISCOPT_MILP_PRESOLVE_DOMCOL_FIX` on its own (whole-presolve
    /// runs on small models settle these pairs by probing or dual fixing first): a
    /// planted gadget makes `{x_j = 1, x_k = 1}` infeasible through three rows, no one
    /// of which bounds `x_k` given `x_j = 1`; the clique is put in the table from an
    /// auxiliary row `x_j + x_k <= 1` that is not in the model, and `dominated_pairs`
    /// then runs on the model. The optimum over the remaining problem must not move.
    #[test]
    fn dominated_column_clique_route_keeps_the_optimum() {
        use crate::lp::highs_cutgen::clique::{CliqueRows, CliqueTable, GlobalDomainView};
        use crate::lp::highs_cutgen::domain::{Domain, DomainModel};
        use std::sync::Arc;
        let mut r = Lcg(41);
        let (mut fired, mut checked) = (0usize, 0usize);
        for _ in 0..3000 {
            let n = r.int(4, 6) as usize;
            let (j, k, m, t) = (0usize, 1usize, 2usize, 3usize);
            let l = vec![0.0; n];
            let u = vec![1.0; n];
            let mut c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            c[k] = c[j] + r.int(0, 1) as f64;
            let mut rows = vec![
                (vec![j, k, m, t], vec![1.0, 1.0, -1.0, -1.0]),
                (vec![m, k], vec![1.0, 1.0]),
                (vec![t, k], vec![1.0, 1.0]),
            ];
            let mut up = vec![0.0, 1.0, 1.0];
            // Random rows over the other columns, with k at least as large as j (`<=`).
            for _ in 0..r.int(0, 2) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for q in 2..n {
                    if r.int(0, 1) == 0 {
                        ri.push(q);
                        rv.push(r.int(-2, 2) as f64);
                    }
                }
                let aj = r.int(-1, 2) as f64;
                let ak = aj + r.int(0, 1) as f64;
                if aj != 0.0 {
                    ri.push(j);
                    rv.push(aj);
                }
                if ak != 0.0 {
                    ri.push(k);
                    rv.push(ak);
                }
                if ri.is_empty() {
                    continue;
                }
                rows.push((ri, rv));
                up.push(r.int(0, 3) as f64);
            }
            let f = RowForm {
                n,
                lo: vec![-INF; rows.len()],
                rows,
                up,
                c,
                l: l.clone(),
                u: u.clone(),
                is_int: vec![true; n],
            };
            // The clique table, from the auxiliary row alone.
            let aux = vec![(vec![j, k], vec![1.0, 1.0])];
            let (alo, aup) = (vec![-INF], vec![1.0]);
            let model = Arc::new(DomainModel::from_rows(
                n,
                &aux,
                alo.clone(),
                aup.clone(),
                vec![true; n],
            ));
            let mut dom = Domain::new(Arc::clone(&model), &l, &u, 1e-9, 1e-9);
            let mut table = CliqueTable::new(n);
            table.set_max_entries(100);
            {
                let cr = CliqueRows {
                    ar_start: &model.ar_start,
                    ar_index: &model.ar_index,
                    ar_value: &model.ar_value,
                    row_lower: &alo,
                    row_upper: &aup,
                    num_orig_rows: 1,
                    feastol: 1e-9,
                    epsilon: 1e-9,
                };
                let is_int = vec![true; n];
                let mut v = GlobalDomainView {
                    dom: &mut dom,
                    is_int: &is_int,
                    feastol: 1e-9,
                    num_model_nonzeros: 2,
                };
                table.extract_cliques(&mut v, &cr, None, true);
            }
            assert!(table.num_cliques() > 0);
            let mut w = Work::new(&f, 1e-9);
            w.domcol_fix_on = true;
            w.probe_cliques = Some((table, 0));
            w.dominated_pairs();
            fired += w.stats.dominated_fixed_clique;
            // The optimum over what is left: the alive rows and the current bounds.
            let g = RowForm {
                n,
                rows: (0..w.rows.len())
                    .filter(|&q| w.row_alive[q])
                    .map(|q| w.rows[q].clone())
                    .collect(),
                lo: (0..w.rows.len())
                    .filter(|&q| w.row_alive[q])
                    .map(|q| w.lo[q])
                    .collect(),
                up: (0..w.rows.len())
                    .filter(|&q| w.row_alive[q])
                    .map(|q| w.up[q])
                    .collect(),
                c: f.c.clone(),
                l: w.l.clone(),
                u: w.u.clone(),
                is_int: vec![true; n],
            };
            let want = brute_min(&f).map(|(v, _)| v);
            let got = if w.infeasible {
                None
            } else {
                brute_min(&g).map(|(v, _)| v)
            };
            match (want, got) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    checked += 1;
                    assert!(
                        (a - b).abs() <= 1e-9,
                        "optimum changed: {a} vs {b} for {f:?}"
                    );
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!("domcol clique route: fired {fired} optima checked {checked}");
        assert!(fired > 300, "the clique route fired too rarely: {fired}");
        assert!(checked > 2000, "too few optima: {checked}");
    }

    #[test]
    fn dominated_column_fixing_routes_keep_the_optimum() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(29));
        let (mut implied, mut clique, mut checked, mut cont) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..4000 {
            let n = r.int(4, 6) as usize;
            let last_cont = r.int(0, 1) == 0;
            let mut is_int = vec![true; n];
            if last_cont {
                is_int[n - 1] = false;
            }
            let mut l = vec![0.0; n];
            let mut u = vec![1.0; n];
            for j in 0..n {
                if r.int(0, 3) == 0 || !is_int[j] {
                    l[j] = r.int(-1, 0) as f64;
                    u[j] = l[j] + r.int(1, 3) as f64;
                }
            }
            let mut c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(1, 3) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..n {
                    if r.int(0, 2) > 0 {
                        let v = r.int(-3, 3);
                        if v != 0 {
                            ri.push(j);
                            rv.push(v as f64);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                rows.push((ri, rv));
                lo.push(-INF);
                up.push(r.int(-1, 4) as f64);
            }
            // Plant k dominated by j (both among the first n-1 or any).
            let j = r.int(0, n as i64 - 1) as usize;
            let mut k = r.int(0, n as i64 - 1) as usize;
            if k == j {
                k = (j + 1) % n;
            }
            if r.int(0, 2) > 0 {
                // Same type usually; mixed types when one of them is the continuous one.
                l[k] = l[j];
                u[k] = u[j];
            }
            c[k] = c[j] + r.int(0, 1) as f64;
            for (ri, rv) in rows.iter_mut() {
                let pj = ri.iter().position(|&q| q == j);
                let pk = ri.iter().position(|&q| q == k);
                let aj = pj.map_or(0.0, |p| rv[p]);
                let ak = aj + r.int(0, 1) as f64;
                match pk {
                    Some(p) => rv[p] = ak,
                    None if ak != 0.0 => {
                        ri.push(k);
                        rv.push(ak);
                    }
                    None => {}
                }
            }
            let m = (j + 2) % n;
            let binary = |q: usize| is_int[q] && l[q] == 0.0 && u[q] == 1.0;
            let t = (j + 3) % n;
            if r.int(0, 1) == 0
                && [j, k, m, t].iter().all(|&q| binary(q))
                && m != k
                && t != k
                && t != j
            {
                // A clique {x_j, x_k} no single row gives: `x_j + x_k - x_m - x_t <= 0`,
                // `x_m + x_k <= 1`, `x_t + x_k <= 1`. Probing `x_k = 1` forces `x_m = x_t
                // = 0` and then `x_j = 0`; with `x_j = 1` alone no row bounds `x_k` below
                // 1, and `x_j`'s upper bound is not implied (2).
                rows.push((vec![j, k, m, t], vec![1.0, 1.0, -1.0, -1.0]));
                lo.push(-INF);
                up.push(0.0);
                for q in [m, t] {
                    rows.push((vec![q, k], vec![1.0, 1.0]));
                    lo.push(-INF);
                    up.push(1.0);
                }
            } else if r.int(0, 1) == 0 && is_int[j] && is_int[k] && u[j] == 1.0 && u[k] == 1.0 {
                // A clique row holding both (and maybe a third binary).
                let (mut ri, mut rv) = (vec![j, k], vec![1.0, 1.0]);
                let t = (k + 1) % n;
                if t != j && is_int[t] && l[t] == 0.0 && u[t] == 1.0 && r.int(0, 1) == 0 {
                    ri.push(t);
                    rv.push(1.0);
                }
                rows.push((ri, rv));
                lo.push(-INF);
                up.push(1.0);
            }
            if r.int(0, 1) == 0 {
                if m != j && m != k && u[m] <= u[j] && l[m] >= l[j] {
                    rows.push((vec![j, m], vec![1.0, -1.0]));
                    lo.push(-INF);
                    up.push(0.0);
                }
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let want = if last_cont {
                exact_min_one_continuous(&f)
            } else {
                brute_min(&f).map(|(v, _)| v)
            };
            DOMCOL_FIX_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, false, false, None,
            );
            DOMCOL_FIX_TEST.with(|t| t.set(None));
            implied += p.stats.dominated_fixed_implied;
            clique += p.stats.dominated_fixed_clique;
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let got = if last_cont && p.form.is_int.iter().any(|&b| !b) {
                // The continuous column survived: it is the reduced problem's last one.
                assert!(p.form.is_int[..p.form.n - 1].iter().all(|&b| b));
                exact_min_one_continuous(&p.form).map(|v| (v, None))
            } else {
                brute_min(&p.form).map(|(v, x)| (v, Some(p.postsolve(&x, f.n))))
            };
            match (want, got) {
                (None, None) => {}
                (Some(wv), Some((gv, x))) => {
                    checked += 1;
                    if last_cont {
                        cont += 1;
                    }
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-7,
                        "optimum changed: {wv} vs {} for {f:?} ({:?})",
                        gv + p.offset,
                        p.stats
                    );
                    if let Some(x) = x {
                        if !last_cont {
                            assert!(
                                row_form_feasible(&f, &x, 1e-7),
                                "postsolved {x:?} infeasible"
                            );
                        }
                    }
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!(
            "domcol fixing: implied {implied} clique {clique} optima checked {checked} \
             (with a continuous column {cont})"
        );
        assert!(implied > 50, "implied route fired too rarely: {implied}");
        assert!(
            checked > 2500 && cont > 800,
            "too few optima: {checked} / {cont}"
        );
    }

    #[test]
    fn near_parallel_eq_addition_keeps_the_solution_set() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(91));
        let (mut points, mut added, mut checked, mut perturbed) = (0usize, 0, 0, 0);
        for _ in 0..5000 {
            let k = r.int(2, 3) as usize;
            let (si, sc) = (r.int(0, 3) as usize, r.int(0, 2) as usize);
            let n = k + si + sc;
            let mut l = vec![0.0; n];
            let mut u = vec![0.0; n];
            for j in 0..n {
                l[j] = r.int(-1, 0) as f64;
                u[j] = l[j] + r.int(1, 2) as f64;
            }
            let c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let a: Vec<f64> = (0..k)
                .map(|_| {
                    let v = r.int(1, 4) as f64 * 0.5;
                    if r.int(0, 2) == 0 {
                        -v
                    } else {
                        v
                    }
                })
                .collect();
            let lam = [2.0, -1.0, 1.5, -0.5, 1.0][r.int(0, 4) as usize];
            let (mut ri0, mut rv0): (Vec<usize>, Vec<f64>) = ((0..k).collect(), a.clone());
            for t in 0..si {
                ri0.push(k + t);
                rv0.push(r.int(1, 3) as f64 * if r.int(0, 1) == 0 { 1.0 } else { -1.0 });
            }
            let (mut ri1, mut rv1): (Vec<usize>, Vec<f64>) =
                ((0..k).collect(), a.iter().map(|&v| lam * v).collect());
            if r.int(0, 4) == 0 {
                rv1[0] += 4e-13;
                perturbed += 1;
            }
            for t in 0..sc {
                ri1.push(k + si + t);
                rv1.push(r.int(1, 3) as f64 * if r.int(0, 1) == 0 { 1.0 } else { -1.0 });
            }
            let side = |r: &mut Lcg, eq: bool| -> (f64, f64) {
                let b = r.int(-2, 2) as f64 * 0.5;
                if eq {
                    (b, b)
                } else {
                    match r.int(0, 2) {
                        0 => (-INF, b),
                        1 => (b, INF),
                        _ => (b - r.int(1, 3) as f64 * 0.5, b),
                    }
                }
            };
            let which = r.int(0, 2);
            let (lo0, up0) = side(&mut r, which != 1);
            let (lo1, up1) = side(&mut r, which != 0);
            let mut rows = vec![(ri0, rv0), (ri1, rv1)];
            let (mut lo, mut up) = (vec![lo0, lo1], vec![up0, up1]);
            if r.int(0, 1) == 0 {
                rows.swap(0, 1);
                lo.swap(0, 1);
                up.swap(0, 1);
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int: vec![true; n],
            };
            let mut w = Work::new(&f, 1e-9);
            w.near_parallel_eq_addition();
            added += w.stats.parallel_eq_added;
            let mut x = f.l.clone();
            loop {
                points += 1;
                let orig = row_form_feasible(&f, &x, 1e-9);
                let red = (0..w.rows.len()).filter(|&q| w.row_alive[q]).all(|q| {
                    let (ri, rv) = &w.rows[q];
                    let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                    v >= w.lo[q] - 1e-9 && v <= w.up[q] + 1e-9
                });
                assert_eq!(orig, red, "solution set differs at {x:?} for {f:?}");
                let mut j = 0;
                while j < n && x[j] >= f.u[j] {
                    x[j] = f.l[j];
                    j += 1;
                }
                if j == n {
                    break;
                }
                x[j] += 1.0;
            }
            let want = brute_min(&f);
            PARALLEL_EQ_ADD_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, false, None,
            );
            PARALLEL_EQ_ADD_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            match (
                want,
                brute_min(&p.form).map(|(v, x)| (v, p.postsolve(&x, f.n))),
            ) {
                (None, None) => {}
                (Some((wv, _)), Some((gv, x))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-7,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    assert!(
                        row_form_feasible(&f, &x, 1e-7),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!(
            "near-parallel eq addition: points {points} added {added} perturbed {perturbed} \
             optima checked {checked}"
        );
        assert!(added > 1500, "the rule fired too rarely: {added}");
        assert!(points > 100_000, "too few points checked: {points}");
        assert!(checked > 1500, "too few presolve optima checked: {checked}");
    }

    #[test]
    fn normalise_clique_rows_keeps_the_solution_set() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(73));
        let (mut points, mut normalised, mut fixed, mut checked) = (0usize, 0, 0, 0);
        for _ in 0..6000 {
            let nb = r.int(3, 5) as usize;
            let n = nb + 1;
            let g = nb;
            let mut l = vec![0.0; n];
            let mut u = vec![1.0; n];
            l[g] = r.int(-1, 0) as f64;
            u[g] = l[g] + r.int(1, 3) as f64;
            let c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(1, 4) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                let planted = r.int(0, 1) == 0;
                for j in 0..nb {
                    if r.int(0, 2) > 0 {
                        ri.push(j);
                        let w = if planted {
                            r.int(3, 5) as f64 * 0.5
                        } else {
                            r.int(1, 6) as f64 * 0.5
                        };
                        rv.push(if r.int(0, 3) == 0 { -w } else { w });
                    }
                }
                if ri.len() < 2 {
                    continue;
                }
                let neg: f64 = rv.iter().filter(|&&a| a < 0.0).sum();
                let b = neg
                    + if planted {
                        r.int(2, 4) as f64 * 0.5
                    } else {
                        r.int(0, 6) as f64 * 0.5
                    };
                match r.int(0, 5) {
                    0 => {
                        lo.push(b);
                        up.push(b);
                    }
                    1 => {
                        lo.push(b - r.int(1, 4) as f64 * 0.5);
                        up.push(b);
                    }
                    2 => {
                        // a `>=` row: the negation of a `<=` one
                        for a in rv.iter_mut() {
                            *a = -*a;
                        }
                        lo.push(-b);
                        up.push(INF);
                    }
                    _ => {
                        lo.push(-INF);
                        up.push(b);
                    }
                }
                rows.push((ri, rv));
            }
            rows.push((vec![g, 0], vec![1.0, r.int(-2, 2) as f64]));
            lo.push(-INF);
            up.push(r.int(0, 3) as f64);
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int: vec![true; n],
            };
            let mut w = Work::new(&f, 1e-9);
            w.normalise_clique_rows();
            normalised += w.stats.clique_rows_normalised;
            fixed += w.stats.clique_rows_fixed;
            if !w.infeasible {
                let mut x = f.l.clone();
                loop {
                    points += 1;
                    let orig = row_form_feasible(&f, &x, 1e-9);
                    let in_box = (0..n).all(|j| x[j] >= w.l[j] - 1e-9 && x[j] <= w.u[j] + 1e-9);
                    let red = in_box
                        && (0..w.rows.len()).filter(|&k| w.row_alive[k]).all(|k| {
                            let (ri, rv) = &w.rows[k];
                            let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                            v >= w.lo[k] - 1e-9 && v <= w.up[k] + 1e-9
                        });
                    assert_eq!(orig, red, "solution set differs at {x:?} for {f:?}");
                    let mut j = 0;
                    while j < n && x[j] >= f.u[j] {
                        x[j] = f.l[j];
                        j += 1;
                    }
                    if j == n {
                        break;
                    }
                    x[j] += 1.0;
                }
            } else {
                assert!(brute_min(&f).is_none(), "declared infeasible: {f:?}");
            }
            let want = brute_min(&f);
            NORMALISE_CLIQUE_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, false, false, None,
            );
            NORMALISE_CLIQUE_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            match (
                want,
                brute_min(&p.form).map(|(v, x)| (v, p.postsolve(&x, f.n))),
            ) {
                (None, None) => {}
                (Some((wv, _)), Some((gv, x))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-7,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    assert!(
                        row_form_feasible(&f, &x, 1e-7),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!(
            "normalise clique rows: points {points} normalised {normalised} fixed {fixed} \
             optima checked {checked}"
        );
        assert!(normalised > 1000, "the rule fired too rarely: {normalised}");
        assert!(fixed > 100, "too few fixings: {fixed}");
        assert!(points > 100_000, "too few points checked: {points}");
        assert!(checked > 3000, "too few presolve optima checked: {checked}");
    }

    /// Random models of three or four binaries and one continuous column `y` (last):
    /// one-sided rows over `y` and one to three binaries (which probing can leave
    /// redundant) and clique rows. Probing with lifting for probing on (with fill-in)
    /// must keep the feasible set exactly, checked at every binary point and every `y`
    /// on a quarter grid; the whole presolve with it on must keep the optimum (exact,
    /// per binary point an interval of `y`). `XSEED` reseeds.
    #[test]
    fn lifting_for_probing_keeps_the_feasible_set() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(71));
        let (mut points, mut lifted, mut checked) = (0usize, 0, 0);
        for _ in 0..6000 {
            let nb = r.int(3, 4) as usize;
            let n = nb + 1;
            let h = nb;
            let mut l = vec![0.0; n];
            let mut u = vec![1.0; n];
            l[h] = r.int(-2, 0) as f64;
            u[h] = l[h] + r.int(2, 5) as f64;
            let c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(2, 5) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                if r.int(0, 3) > 0 {
                    ri.push(h);
                    rv.push([1.0, -1.0, 2.0, -2.0][r.int(0, 3) as usize]);
                }
                for j in 0..nb {
                    if ri.len() < 4 && r.int(0, 2) == 0 {
                        ri.push(j);
                        rv.push(r.int(1, 4) as f64 * if r.int(0, 1) == 0 { -1.0 } else { 1.0 });
                    }
                }
                if ri.len() < 2 {
                    continue;
                }
                let rhs = r.int(-3, 3) as f64;
                if r.int(0, 1) == 0 {
                    lo.push(rhs);
                    up.push(INF);
                } else {
                    lo.push(-INF);
                    up.push(rhs);
                }
                rows.push((ri, rv));
            }
            if r.int(0, 1) == 0 {
                let (a, b) = (
                    r.int(0, nb as i64 - 1) as usize,
                    r.int(0, nb as i64 - 1) as usize,
                );
                if a != b {
                    rows.push((vec![a, b], vec![1.0, 1.0]));
                    lo.push(-INF);
                    up.push(1.0);
                }
            }
            let mut is_int = vec![true; n];
            is_int[h] = false;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let feasible = |rows: &[(Vec<usize>, Vec<f64>)],
                            lo: &[f64],
                            up: &[f64],
                            alive: &dyn Fn(usize) -> bool,
                            x: &[f64]| {
                rows.iter()
                    .enumerate()
                    .filter(|&(k, _)| alive(k))
                    .all(|(k, (ri, rv))| {
                        let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                        v >= lo[k] - 1e-7 && v <= up[k] + 1e-7
                    })
            };
            let mut w = Work::new(&f, 1e-9);
            w.lifting_for_probing = 1;
            w.probing();
            if !w.infeasible && w.stats.probing_substituted == 0 {
                lifted += w.stats.lift_rows_modified;
                let mut x = vec![0.0; n];
                for bits in 0..(1u32 << nb) {
                    for j in 0..nb {
                        x[j] = f64::from((bits >> j) & 1);
                    }
                    let steps = ((f.u[h] - f.l[h]) * 4.0) as i64;
                    for st in 0..=steps {
                        x[h] = f.l[h] + 0.25 * st as f64;
                        points += 1;
                        let orig = feasible(&f.rows, &f.lo, &f.up, &|_| true, &x);
                        let in_box = (0..n).all(|j| x[j] >= w.l[j] - 1e-9 && x[j] <= w.u[j] + 1e-9);
                        let red =
                            in_box && feasible(&w.rows, &w.lo, &w.up, &|k| w.row_alive[k], &x);
                        assert_eq!(orig, red, "feasible set differs at {x:?} for {f:?}");
                    }
                }
            }
            // The whole presolve with it on.
            let want = exact_min_one_continuous(&f);
            LIFTING_TEST.with(|t| t.set(Some(1)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, false, false, None,
            );
            LIFTING_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let ncont = p.form.is_int.iter().filter(|&&b| !b).count();
            let got = if ncont == 0 {
                brute_min(&p.form).map(|(v, x)| {
                    let x = p.postsolve(&x, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-7),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                    v
                })
            } else if ncont == 1 && !p.form.is_int[p.form.n - 1] {
                exact_min_one_continuous(&p.form)
            } else {
                continue;
            };
            match (want, got) {
                (None, None) => {}
                (Some(wv), Some(gv)) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-7,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                }
                (a, b) => panic!("feasibility changed: {a:?} vs {b:?} for {f:?}"),
            }
        }
        eprintln!(
            "lifting for probing: points {points} rows lifted {lifted} optima checked {checked}"
        );
        assert!(lifted > 300, "the rule fired too rarely: {lifted}");
        assert!(points > 200_000, "too few points checked: {points}");
        assert!(checked > 2000, "too few presolve optima checked: {checked}");
    }

    /// Random models of one non-binary column `y` (integer or continuous) and three or
    /// four binaries: two-entry rows bounding `y` by one binary each (either side,
    /// either sign), clique rows over the binaries, and sometimes a wider row. Probing
    /// with [`Work::aggregate_var_bounds`] on must keep the feasible set exactly:
    /// checked at every binary point and every `y` on a quarter grid (the rows'
    /// breakpoints lie on it). The whole presolve with the rule on must keep the optimum
    /// of the all-integer models and return a feasible postsolved point. `XSEED` reseeds.
    #[test]
    fn var_bound_aggregation_keeps_the_feasible_set() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(67));
        let (mut points, mut written, mut removed, mut checked) = (0usize, 0, 0, 0);
        for _ in 0..12000 {
            let nb = r.int(3, 4) as usize;
            let n = nb + 1;
            let y_int = r.int(0, 2) > 0;
            let mut l = vec![0.0; n];
            let mut u = vec![1.0; n];
            l[0] = r.int(-2, 0) as f64;
            u[0] = l[0] + r.int(4, 7) as f64;
            let c: Vec<f64> = (0..n).map(|_| r.int(-3, 3) as f64).collect();
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(3, 6) {
                let x = r.int(1, nb as i64) as usize;
                // `y >= base + k l` (VLB) or `y <= base - k l` (VUB) for a literal `l`,
                // `k` within or just past y's range (sometimes fractional), written as a
                // two-entry row scaled by `s` (sides swapped when `s < 0`); one in four
                // rows is a random one instead.
                let (ay, ax, mut rlo, mut rup) = if r.int(0, 5) == 0 {
                    let ay = [1.0, -1.0, 2.0, -2.0, 4.0][r.int(0, 4) as usize];
                    let ax = r.int(1, 4) as f64 * if r.int(0, 1) == 0 { -1.0 } else { 1.0 };
                    let rhs = r.int(-3, 3) as f64;
                    if r.int(0, 1) == 0 {
                        (ay, ax, rhs, INF)
                    } else {
                        (ay, ax, -INF, rhs)
                    }
                } else {
                    let span = u[0] - l[0];
                    let k = r.int(1, (span / 2.0) as i64 + 1) as f64
                        - if r.int(0, 3) == 0 { 0.5 } else { 0.0 };
                    let pos = r.int(0, 1) == 0;
                    if r.int(0, 1) == 0 {
                        let base = l[0];
                        // y - k x >= base, or y + k x >= base + k (literal 1 - x).
                        if pos {
                            (1.0, -k, base, INF)
                        } else {
                            (1.0, k, base + k, INF)
                        }
                    } else {
                        let base = u[0];
                        // y + k x <= base, or y - k x <= base - k.
                        if pos {
                            (1.0, k, -INF, base)
                        } else {
                            (1.0, -k, -INF, base - k)
                        }
                    }
                };
                let sc = [1.0, -1.0, 2.0, -0.5][r.int(0, 3) as usize];
                let (a0, a1) = (ay * sc, ax * sc);
                let (l1, u1) = (rlo * sc, rup * sc);
                if sc > 0.0 {
                    rlo = l1;
                    rup = u1;
                } else {
                    rlo = u1;
                    rup = l1;
                }
                rows.push((vec![0, x], vec![a0, a1]));
                lo.push(if rlo.is_nan() { -INF } else { rlo });
                up.push(if rup.is_nan() { INF } else { rup });
            }
            for _ in 0..2 {
                // A clique of two or three literals: sum of literals <= 1.
                let k = r.int(2, nb.min(3) as i64) as usize;
                let mut cols: Vec<usize> = (1..=nb).collect();
                for i in 0..cols.len() {
                    let j = r.int(i as i64, cols.len() as i64 - 1) as usize;
                    cols.swap(i, j);
                }
                let (mut ri, mut rv, mut neg) = (Vec::new(), Vec::new(), 0.0);
                for &j in &cols[..k] {
                    ri.push(j);
                    if r.int(0, 1) == 0 {
                        rv.push(-1.0);
                        neg += 1.0;
                    } else {
                        rv.push(1.0);
                    }
                }
                rows.push((ri, rv));
                lo.push(-INF);
                up.push(1.0 - neg);
            }
            if r.int(0, 2) == 0 {
                rows.push((vec![0, 1, 2], vec![1.0, r.int(-2, 2) as f64, 1.0]));
                lo.push(-INF);
                up.push(r.int(1, 5) as f64);
            }
            let mut is_int = vec![true; n];
            is_int[0] = y_int;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let feasible = |rows: &[(Vec<usize>, Vec<f64>)],
                            lo: &[f64],
                            up: &[f64],
                            alive: &dyn Fn(usize) -> bool,
                            x: &[f64]| {
                rows.iter()
                    .enumerate()
                    .filter(|&(k, _)| alive(k))
                    .all(|(k, (ri, rv))| {
                        let v: f64 = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                        v >= lo[k] - 1e-7 && v <= up[k] + 1e-7
                    })
            };
            // Probing with the rule on.
            let mut w = Work::new(&f, 1e-9);
            w.var_bound_agg_on = true;
            w.probing();
            if !w.infeasible && w.stats.probing_substituted == 0 {
                written += w.stats.vb_rows_written;
                removed += w.stats.vb_rows_removed;
                let mut x = vec![0.0; n];
                for bits in 0..(1u32 << nb) {
                    for j in 0..nb {
                        x[j + 1] = f64::from((bits >> j) & 1);
                    }
                    let steps = ((f.u[0] - f.l[0]) * 4.0) as i64;
                    for s in 0..=steps {
                        x[0] = f.l[0] + 0.25 * s as f64;
                        if y_int && x[0].fract() != 0.0 {
                            continue;
                        }
                        points += 1;
                        let orig = feasible(&f.rows, &f.lo, &f.up, &|_| true, &x);
                        let in_box = (0..n).all(|j| x[j] >= w.l[j] - 1e-9 && x[j] <= w.u[j] + 1e-9);
                        let red =
                            in_box && feasible(&w.rows, &w.lo, &w.up, &|k| w.row_alive[k], &x);
                        assert_eq!(orig, red, "feasible set differs at {x:?} for {f:?}");
                    }
                }
            } else if w.infeasible {
                assert!(
                    brute_min(&f).is_none() || !y_int,
                    "declared infeasible: {f:?}"
                );
            }
            if !y_int {
                continue;
            }
            // The whole presolve with the rule on.
            let want = brute_min(&f);
            VAR_BOUND_AGG_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, true, false, false, None,
            );
            VAR_BOUND_AGG_TEST.with(|t| t.set(None));
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            match (
                want.map(|w| w.0),
                brute_min(&p.form).map(|(v, x)| (v, p.postsolve(&x, f.n))),
            ) {
                (None, None) => {}
                (Some(wv), Some((gv, x))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-7,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    assert!(
                        row_form_feasible(&f, &x, 1e-7),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                }
                (w, g) => panic!("feasibility changed: {w:?} vs {g:?} for {f:?}"),
            }
        }
        eprintln!(
            "var-bound aggregation: points {points} rows written {written} removed {removed} \
             optima checked {checked}"
        );
        assert!(written > 500, "the rule fired too rarely: {written}");
        assert!(points > 200_000, "too few points checked: {points}");
        assert!(checked > 3000, "too few presolve optima checked: {checked}");
    }

    #[test]
    fn col_stuffing_preserves_the_optimum() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(77));
        let (mut checked, mut fired) = (0usize, 0usize);
        for _ in 0..20000 {
            let cont = r.int(0, 1) == 0;
            let ni = r.int(2, 4) as usize;
            let n = ni + usize::from(cont);
            let mut l: Vec<f64> = (0..n).map(|_| r.int(-1, 0) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + r.int(1, 3) as f64).collect();
            if cont {
                l[ni] = 0.0;
                u[ni] = [1.5, 2.0, 3.0][r.int(0, 2) as usize];
            }
            let c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64).collect();
            let m = r.int(1, 3) as usize;
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            // Row 0 holds every column; the others hold a few non-candidates, so many
            // columns are singletons of row 0.
            for k in 0..m {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for j in 0..n {
                    if k == 0 || (j < ni && r.int(0, 3) == 0) {
                        let v = r.int(1, 4) as f64 * if r.int(0, 2) == 0 { -1.0 } else { 1.0 };
                        ri.push(j);
                        rv.push(if r.int(0, 3) == 0 { v * 0.5 } else { v });
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                let base = r.int(-4, 6) as f64;
                if r.int(0, 1) == 0 {
                    lo.push(-INF);
                    up.push(base);
                } else {
                    lo.push(base);
                    up.push(INF);
                }
                rows.push((ri, rv));
            }
            let mut is_int = vec![true; n];
            if cont {
                is_int[ni] = false;
            }
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let want = if cont {
                exact_min_one_continuous(&f)
            } else {
                brute_min(&f).map(|(v, _)| v)
            };
            COL_STUFFING_TEST.with(|t| t.set(Some(true)));
            let p = presolve_impl(
                &f, 1e-9, 20, false, false, None, true, false, false, false, None,
            );
            COL_STUFFING_TEST.with(|t| t.set(None));
            fired += p.stats.col_stuffed;
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let red_cont = p.form.is_int.iter().filter(|&&b| !b).count();
            let got = if red_cont == 0 {
                brute_min(&p.form).map(|(v, x)| (v, p.postsolve(&x, f.n)))
            } else {
                continue; // the continuous column survived: no exact reduced oracle
            };
            match (want, got) {
                (None, None) => {}
                (Some(wv), Some((gv, x))) => {
                    checked += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved {x:?} infeasible for {f:?}"
                    );
                    let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    assert!(
                        (v - wv).abs() <= 1e-9,
                        "postsolved value {v} vs {wv} for {f:?}"
                    );
                }
                (w, g) => panic!("feasibility changed: {w:?} vs {g:?} for {f:?}"),
            }
        }
        eprintln!("col stuffing: checked {checked} fixed {fired}");
        assert!(
            checked > 5000 && fired > 1000,
            "fired too little: checked {checked} fixed {fired}"
        );
    }

    #[test]
    fn implied_integer_marking_preserves_the_optimum() {
        implied_integer_marking_case(false, 200, 200);
    }

    /// The same exact-optimum check with `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT` on: the
    /// marking runs before every pass, so the rules after it see the column as an
    /// integer (#2674). More cases are then solved outright by those rules, hence the
    /// lower floor on the cases checked against a reduced problem.
    #[test]
    fn early_implied_integer_marking_preserves_the_optimum() {
        // Early marking lets more columns fold away before they could be listed.
        implied_integer_marking_case(true, 100, 100);
    }

    /// Exact minimum of a row form with at most two continuous columns, all of them
    /// with finite bounds: every integer assignment, then the continuous LP by its
    /// vertices (each pair of the lines `a h = side` and `h_i = bound`, solved and
    /// kept when feasible; a bounded nonempty polygon attains its minimum at one).
    fn exact_min_mixed(f: &RowForm) -> Option<f64> {
        let cont: Vec<usize> = (0..f.n).filter(|&j| !f.is_int[j]).collect();
        assert!(
            cont.len() <= 2
                && cont
                    .iter()
                    .all(|&h| f.l[h].is_finite() && f.u[h].is_finite())
        );
        let ints: Vec<usize> = (0..f.n).filter(|&j| f.is_int[j]).collect();
        let mut x: Vec<f64> = f.l.clone();
        let mut best: Option<f64> = None;
        loop {
            // Lines over the continuous columns: (coefficients, value).
            let mut lines: Vec<(Vec<f64>, f64)> = Vec::new();
            let mut cons: Vec<(Vec<f64>, f64, f64)> = Vec::new();
            let mut ok = true;
            for (r, (ri, rv)) in f.rows.iter().enumerate() {
                let mut a = vec![0.0; cont.len()];
                let mut sint = 0.0;
                for (&j, &v) in ri.iter().zip(rv) {
                    match cont.iter().position(|&h| h == j) {
                        Some(p) => a[p] += v,
                        None => sint += v * x[j],
                    }
                }
                let (lo, up) = (f.lo[r] - sint, f.up[r] - sint);
                if a.iter().all(|&v| v == 0.0) {
                    ok &= 0.0 >= lo - 1e-9 && 0.0 <= up + 1e-9;
                    continue;
                }
                for side in [lo, up] {
                    if side.is_finite() {
                        lines.push((a.clone(), side));
                    }
                }
                cons.push((a, lo, up));
            }
            if ok {
                for (p, &h) in cont.iter().enumerate() {
                    for b in [f.l[h], f.u[h]] {
                        let mut a = vec![0.0; cont.len()];
                        a[p] = 1.0;
                        lines.push((a, b));
                    }
                }
                let feasible = |y: &[f64]| {
                    cont.iter()
                        .enumerate()
                        .all(|(p, &h)| y[p] >= f.l[h] - 1e-9 && y[p] <= f.u[h] + 1e-9)
                        && cons.iter().all(|(a, lo, up)| {
                            let v: f64 = a.iter().zip(y).map(|(a, y)| a * y).sum();
                            v >= lo - 1e-9 && v <= up + 1e-9
                        })
                };
                let mut cands: Vec<Vec<f64>> = Vec::new();
                match cont.len() {
                    0 => cands.push(Vec::new()),
                    1 => cands.extend(lines.iter().map(|(a, b)| vec![b / a[0]])),
                    _ => {
                        for i in 0..lines.len() {
                            for k in i + 1..lines.len() {
                                let ((a, b), (c, d)) = (&lines[i], &lines[k]);
                                let det = a[0] * c[1] - a[1] * c[0];
                                if det.abs() < 1e-12 {
                                    continue;
                                }
                                cands.push(vec![
                                    (b * c[1] - a[1] * d) / det,
                                    (a[0] * d - b * c[0]) / det,
                                ]);
                            }
                        }
                    }
                }
                for y in cands.iter().filter(|y| feasible(y)) {
                    let v: f64 = ints.iter().map(|&j| f.c[j] * x[j]).sum::<f64>()
                        + cont.iter().zip(y).map(|(&h, y)| f.c[h] * y).sum::<f64>();
                    if best.is_none_or(|b| v < b - 1e-9) {
                        best = Some(v);
                    }
                }
            }
            let mut k = 0;
            while k < ints.len() {
                let j = ints[k];
                x[j] += 1.0;
                if x[j] <= f.u[j] {
                    break;
                }
                x[j] = f.l[j];
                k += 1;
            }
            if k == ints.len() {
                break;
            }
        }
        best
    }

    /// Random programs with two continuous columns that share rows (so a later pass's
    /// dual marking can count an earlier mark as an integer) and AND rows
    /// `h >= x_a + x_b - 1` over binaries (the chimera structure whose binary /
    /// implied-integer dominated pairs `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT` opens), each
    /// reduced problem against the exact optimum (`exact_min_mixed`). Returns
    /// `(checked, marked, dominated pairs, violations)`; a violation is `(case index,
    /// tightens, description)` for a reduced problem whose optimum or feasibility differs
    /// from the original's. `tightens` is a reduced problem that cuts the optimum off
    /// (declared infeasible, or a higher optimum); otherwise it is a relaxation.
    fn two_continuous_census(
        early: bool,
        seed: u64,
        cases: usize,
    ) -> (usize, usize, usize, Vec<(usize, bool, String)>) {
        EARLY_IMPLINT_TEST.with(|t| t.set(Some(early)));
        let mut r = Lcg(seed);
        let (mut checked, mut marked, mut dom) = (0usize, 0usize, 0usize);
        let mut bad: Vec<(usize, bool, String)> = Vec::new();
        for case in 0..cases {
            let ni = r.int(2, 4) as usize;
            let n = ni + 2;
            let mut l: Vec<f64> = vec![0.0; n];
            let mut u: Vec<f64> = vec![1.0; n];
            for j in 0..ni {
                if r.int(0, 3) == 0 {
                    l[j] = r.int(-1, 0) as f64;
                    u[j] = l[j] + r.int(1, 2) as f64;
                }
            }
            for h in ni..n {
                l[h] = r.int(-1, 0) as f64;
                u[h] = l[h] + r.int(1, 3) as f64 + if r.int(0, 5) == 0 { 0.5 } else { 0.0 };
            }
            let c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64 * 0.2).collect();
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..r.int(1, 4) {
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                if r.int(0, 1) == 0 {
                    // AND row: h - x_a - x_b >= -1.
                    let h = ni + r.int(0, 1) as usize;
                    let a = r.int(0, ni as i64 - 1) as usize;
                    let b = (a + 1 + r.int(0, ni as i64 - 2) as usize) % ni;
                    ri.extend([h, a, b]);
                    rv.extend([1.0, -1.0, -1.0]);
                    if r.int(0, 2) == 0 {
                        // Sometimes the other continuous column too.
                        ri.push(2 * ni + 1 - h);
                        rv.push([1.0, -1.0, 2.0][r.int(0, 2) as usize]);
                    }
                    rows.push((ri, rv));
                    lo.push(-1.0);
                    up.push(INF);
                    continue;
                }
                for j in 0..n {
                    if r.int(0, 2) > 0 {
                        let v = [1.0, -1.0, 2.0, -2.0, 0.5][r.int(0, 4) as usize];
                        ri.push(j);
                        rv.push(v);
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                let base = r.int(-3, 3) as f64 + if r.int(0, 5) == 0 { 0.5 } else { 0.0 };
                let (a, b) = match r.int(0, 2) {
                    0 => (base, base),
                    1 => (-INF, base),
                    _ => (base, INF),
                };
                rows.push((ri, rv));
                lo.push(a);
                up.push(b);
            }
            let mut is_int = vec![true; n];
            is_int[ni] = false;
            is_int[ni + 1] = false;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let want = exact_min_mixed(&f);
            let p = presolve_opts(&f, 1e-9, 20, true, false);
            if p.infeasible {
                if want.is_some() {
                    bad.push((case, true, format!("feasible declared infeasible: {f:?}")));
                }
                continue;
            }
            marked += p.stats.implied_int_primal + p.stats.implied_int_dual;
            dom += p.stats.dominated_pairs;
            if p.form.is_int.iter().filter(|&&b| !b).count() > 2
                || (0..p.form.n).any(|j| {
                    !p.form.is_int[j] && !(p.form.l[j].is_finite() && p.form.u[j].is_finite())
                })
            {
                continue;
            }
            checked += 1;
            match (want, exact_min_mixed(&p.form)) {
                (None, None) => {}
                (Some(wv), Some(gv)) if (wv - (gv + p.offset)).abs() <= 1e-7 => {}
                (w, g) => {
                    let g = g.map(|g| g + p.offset);
                    let tightens = match (w, g) {
                        (Some(_), None) => true,
                        (Some(wv), Some(gv)) => gv > wv,
                        _ => false,
                    };
                    bad.push((
                        case,
                        tightens,
                        format!("original {w:?} reduced {g:?} for {f:?}"),
                    ));
                }
            }
        }
        EARLY_IMPLINT_TEST.with(|t| t.set(None));
        (checked, marked, dom, bad)
    }

    /// Under `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT` (#2674) a zero-cost slack that the
    /// early marking makes an implied integer is still projected out, as HiGHS's
    /// `zeroCostSingleton` refuses only `kInteger`: the reduced model matches the
    /// default's. The edgecross rows `h - x_a - x_b in [-1, 1]` with `h` in `[0, 2]`.
    #[test]
    fn early_implied_integers_keep_zero_cost_slacks_removable() {
        let k = 6;
        let mut rows = Vec::new();
        let (mut lo, mut up) = (Vec::new(), Vec::new());
        for a in 0..k {
            let b = (a + 1) % k;
            rows.push((vec![k + a, a, b], vec![1.0, -1.0, -1.0]));
            lo.push(-1.0);
            up.push(1.0);
        }
        // A knapsack keeps the binaries from being fixed outright.
        rows.push(((0..k).collect(), vec![1.0; k]));
        lo.push(-INF);
        up.push(3.0);
        let mut c = vec![-1.0; k];
        c.extend(vec![0.0; k]);
        let f = RowForm {
            n: 2 * k,
            rows,
            lo,
            up,
            c,
            l: vec![0.0; 2 * k],
            u: [vec![1.0; k], vec![2.0; k]].concat(),
            is_int: [vec![true; k], vec![false; k]].concat(),
        };
        let run = |early: bool| {
            EARLY_IMPLINT_TEST.with(|t| t.set(Some(early)));
            ZERO_COST_SINGLETON_TEST.with(|t| t.set(Some(true)));
            let p = presolve_opts(&f, 1e-9, 20, true, false);
            EARLY_IMPLINT_TEST.with(|t| t.set(None));
            ZERO_COST_SINGLETON_TEST.with(|t| t.set(None));
            p
        };
        let (off, on) = (run(false), run(true));
        assert_eq!(off.stats.zero_cost_singletons, k, "{:?}", off.stats);
        assert_eq!(on.stats.zero_cost_singletons, k, "{:?}", on.stats);
        assert_eq!(
            (on.form.n, on.form.rows.len()),
            (off.form.n, off.form.rows.len())
        );
    }

    /// `DISCOPT_MILP_PRESOLVE_EARLY_IMPLINT` (#2674) on the two-continuous census: neither
    /// arm ever cuts the optimum off, and the flag adds no relaxation the default presolve
    /// does not already make on the same case. The default's relaxations (6 of 4,514
    /// checked at seed 2674, all an aggregation that loses a column bound) are within the
    /// aggregator's documented contract: `solve_presolved` re-verifies the postsolved
    /// point and falls back to the original problem. `XSEED` reseeds.
    #[test]
    fn early_implied_integers_with_two_continuous_columns_preserve_the_optimum() {
        let seed = std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2674);
        let (c0, m0, d0, bad0) = two_continuous_census(false, seed, 6000);
        let (c1, m1, d1, bad1) = two_continuous_census(true, seed, 6000);
        eprintln!(
            "two-continuous census: off checked {c0} marked {m0} dominated {d0} bad {}; \
             on checked {c1} marked {m1} dominated {d1} bad {}",
            bad0.len(),
            bad1.len()
        );
        // Fire floor only (the soundness checks follow). Measured at seed 2674: on
        // checked 4,514, marked 44, dominated 893 since main's #2754-#2758 presolve
        // fixes (1,000+ before them).
        assert!(c1 > 3000 && m1 > 10 && d1 > 500, "probe fired too little");
        for (_, tightens, msg) in bad0.iter().chain(&bad1) {
            assert!(!tightens, "presolve cut the optimum off: {msg}");
        }
        let off: std::collections::HashSet<usize> = bad0.iter().map(|b| b.0).collect();
        for (case, _, msg) in &bad1 {
            assert!(off.contains(case), "the flag adds a relaxation: {msg}");
        }
    }

    fn implied_integer_marking_case(early: bool, checked_floor: usize, listed_floor: usize) {
        EARLY_IMPLINT_TEST.with(|t| t.set(Some(early)));
        pin_graduated_2026_12_06(Some(false), true);
        // The equation transforms mark implied integers of their own (and the
        // single-row steps remove rows first); off here, this test counts the
        // primal/dual marking.
        EQ_GCD_TEST.with(|t| t.set(Some(false)));
        INT_ROWS_TEST.with(|t| t.set(Some(false)));
        let mut r = Lcg(77);
        let pick = |r: &mut Lcg| -> f64 {
            match r.int(0, 9) {
                0 => 0.5,
                1 => -1.5,
                _ => r.int(-3, 3) as f64,
            }
        };
        let (mut cases, mut primal, mut dual, mut refused, mut checked) = (0, 0, 0, 0, 0);
        let mut listed = 0usize;
        for _ in 0..20000 {
            let ni = r.int(1, 3) as usize;
            let n = ni + 1;
            let mut l: Vec<f64> = (0..ni).map(|_| r.int(-2, 1) as f64).collect();
            let mut u: Vec<f64> = l.iter().map(|&v| v + r.int(0, 3) as f64).collect();
            let lh = r.int(-4, 0) as f64;
            let uh = lh + r.int(0, 6) as f64 + if r.int(0, 4) == 0 { 0.5 } else { 0.0 };
            l.push(lh);
            u.push(uh);
            let c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64).collect();
            let m = r.int(1, 3) as usize;
            let (mut rows, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..m {
                let mut ri = Vec::new();
                let mut rv = Vec::new();
                for j in 0..n {
                    if j == ni || r.int(0, 2) > 0 {
                        let v = if j == ni {
                            [1.0, -1.0, 2.0, 0.5][r.int(0, 3) as usize]
                        } else {
                            pick(&mut r)
                        };
                        if v != 0.0 {
                            ri.push(j);
                            rv.push(v);
                        }
                    }
                }
                if ri.is_empty() {
                    continue;
                }
                let base = r.int(-4, 4) as f64 + if r.int(0, 5) == 0 { 0.5 } else { 0.0 };
                match r.int(0, 2) {
                    0 => {
                        lo.push(base);
                        up.push(base);
                    }
                    1 => {
                        lo.push(-INF);
                        up.push(base);
                    }
                    _ => {
                        lo.push(base);
                        up.push(INF);
                    }
                }
                rows.push((ri, rv));
            }
            let mut is_int = vec![true; n];
            is_int[ni] = false;
            let f = RowForm {
                n,
                rows,
                lo,
                up,
                c,
                l,
                u,
                is_int,
            };
            let want = exact_min_one_continuous(&f);
            let p = presolve_opts(&f, 1e-9, 20, true, false);
            cases += 1;
            primal += p.stats.implied_int_primal;
            dual += p.stats.implied_int_dual;
            // `implied_int_cols` is exactly the marked columns: integer in the reduced
            // problem, continuous in the input, one per counted marking.
            if !p.infeasible {
                assert_eq!(
                    p.implied_int_cols.len(),
                    p.stats.implied_int_primal + p.stats.implied_int_dual + p.stats.eq_implied_int,
                    "implied_int_cols out of step with the stats for {f:?}"
                );
                for &q in &p.implied_int_cols {
                    assert!(p.form.is_int[q] && !f.is_int[p.keep_cols[q]]);
                    listed += 1;
                }
            }
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "presolve declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            if p.form.is_int.iter().any(|&b| !b) {
                refused += 1;
                continue;
            }
            if p.stats.implied_int_primal + p.stats.implied_int_dual == 0 {
                continue; // h was removed by another rule, not marked
            }
            checked += 1;
            let got = brute_min(&p.form);
            match (want, &got) {
                (None, None) => {}
                (Some(wv), Some((gv, gx))) => {
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-9,
                        "optimum changed: {wv} vs {} for {f:?} (stats {:?})",
                        gv + p.offset,
                        p.stats
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-9),
                        "postsolved point infeasible: {x:?} for {f:?}"
                    );
                }
                _ => panic!("feasibility changed: original {want:?} reduced {got:?} for {f:?}"),
            }
        }
        eprintln!(
            "implied-int: cases {cases} primal {primal} dual {dual} refused {refused} checked {checked} \
             listed {listed}"
        );
        assert!(
            cases == 20000
                && primal > 100
                && dual > 100
                && refused > 300
                // 237 since forcing columns, dual-implied equations and repeated probing
                // became default (2026-12-05): they solve more cases outright.
                && checked > checked_floor
                && listed > listed_floor,
            "probe fired too little: primal {primal} dual {dual} refused {refused} checked {checked}"
        );
        pin_graduated_2026_12_06(None, true);
        EARLY_IMPLINT_TEST.with(|t| t.set(None));
    }

    /// Presolve on integer programs with FRACTIONAL row coefficients (thirds): the
    /// optimum must be preserved and the postsolved optimum feasible, as for integer
    /// data. Cancellation in such rows leaves round-off entries (~4e-16) that the
    /// doubleton/singleton rules must never divide by (found by the sparsify port's
    /// census; reproduced here with sparsify absent). `XSEED` reruns other seeds.
    #[test]
    fn presolve_with_fractional_coefficients_preserves_the_optimum() {
        let base: u64 = std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4242);
        let mut r = Lcg(base);
        let fr = [
            -5.0 / 3.0,
            -4.0 / 3.0,
            -2.0 / 3.0,
            -1.0 / 3.0,
            1.0 / 3.0,
            2.0 / 3.0,
            4.0 / 3.0,
            5.0 / 3.0,
            -3.0,
            -2.0,
            -1.0,
            1.0,
            2.0,
            3.0,
        ];
        let (mut cases, mut feasible, mut reduced) = (0usize, 0usize, 0usize);
        for _ in 0..3000 {
            let mut f = random_ip(&mut r);
            for (_, rv) in f.rows.iter_mut() {
                for v in rv.iter_mut() {
                    *v = fr[r.int(0, fr.len() as i64 - 1) as usize];
                }
            }
            let want = brute_min(&f);
            let p = presolve(&f, 1e-9, 20);
            cases += 1;
            if p.keep_cols.len() < f.n || p.form.rows.len() < f.rows.len() {
                reduced += 1;
            }
            if p.infeasible {
                assert!(
                    want.is_none(),
                    "presolve declared a feasible problem infeasible: {f:?}"
                );
                continue;
            }
            let got = brute_min(&p.form);
            match (&want, &got) {
                (None, None) => {}
                (Some((wv, _)), Some((gv, gx))) => {
                    feasible += 1;
                    assert!(
                        (wv - (gv + p.offset)).abs() <= 1e-6,
                        "optimum changed: {wv} vs {} for {f:?}",
                        gv + p.offset
                    );
                    let x = p.postsolve(gx, f.n);
                    assert!(
                        row_form_feasible(&f, &x, 1e-6),
                        "postsolved point infeasible: {x:?} for {f:?}"
                    );
                }
                _ => panic!("feasibility changed: original {want:?} reduced {got:?} for {f:?}"),
            }
        }
        assert!(
            cases == 3000 && feasible > 300 && reduced > 1000,
            "probe fired too little: feasible {feasible} reduced {reduced}"
        );
    }

    /// `Work::transform_col` on a column the aggregator listed twice in `col_rows`
    /// (found by `sparsify_presolve_keeps_the_driver_contract` when the equation
    /// transforms graduated): after two aggregations `x_3 + 2 x_0 = 5` gives `x_3 =
    /// 2 z + 1`, and the row `-x_0 - 3 x_4 + x_3 = -1`, listed twice for `x_3`, was
    /// transformed twice (`4 z`, side `-4`), so presolve called this feasible program
    /// (optimum -16) infeasible.
    #[test]
    fn transform_col_touches_each_row_once() {
        EQ_GCD_TEST.with(|t| t.set(Some(true)));
        let f = RowForm {
            n: 5,
            rows: vec![
                (vec![1, 3, 4], vec![1.0, 1.0, -2.0]),
                (vec![1, 3, 4, 0, 2], vec![4.0, 4.0, -8.0, 1.0, -1.0]),
                (vec![1, 3, 4, 2], vec![-1.0, -1.0, 2.0, -2.0]),
                (vec![1, 3, 4, 0, 2], vec![-2.0, -2.0, 4.0, -1.0, -1.0]),
                (vec![2, 4, 1], vec![2.0, -2.0, -2.0]),
                (vec![2, 4, 1, 3, 0], vec![8.0, -8.0, -8.0, 1.0, 2.0]),
                (vec![2, 0, 4, 3], vec![-2.0, -2.0, 1.0, -2.0]),
                (vec![4, 2, 3, 1], vec![1.0, 1.0, 2.0, -1.0]),
            ],
            lo: vec![0.0, -INF, -INF, -1.0, 0.0, 5.0, -INF, -INF],
            up: vec![0.0, 3.0, 2.0, -1.0, 0.0, 5.0, -3.0, 2.0],
            c: vec![-3.0, 3.0, 4.0, -3.0, 0.0],
            l: vec![0.0, -1.0, -1.0, -1.0, -1.0],
            u: vec![2.0, 1.0, 1.0, 1.0, 0.0],
            is_int: vec![true; 5],
        };
        let (want, _) = brute_min(&f).expect("feasible");
        assert_eq!(want, -16.0);
        let p = presolve(&f, 1e-9, 20);
        assert!(
            p.stats.eq_gcd_cols + p.stats.eq_gcd_fixed > 0,
            "no transform: {:?}",
            p.stats
        );
        assert!(
            !p.infeasible,
            "presolve called a feasible program infeasible"
        );
        let (gv, gx) = brute_min(&p.form).expect("reduced problem feasible");
        assert!(
            (gv + p.offset - want).abs() < 1e-9,
            "reduced optimum {}",
            gv + p.offset
        );
        assert!(row_form_feasible(&f, &p.postsolve(&gx, f.n), 1e-9));
    }

    /// Presolve never divides by a noise coefficient (`Work::is_noise`). Random
    /// integer programs get one 1e-16-scale entry (the round-off cancellation leaves)
    /// on an equality row; the reduced problem must keep the optimum (brute force over
    /// both, at the feasibility tolerance the solver certifies under) and the
    /// postsolved optimum must be feasible, and presolve may not call a feasible
    /// problem infeasible. Before the fix: reduced optima above the true one (0 vs -1),
    /// wrong optima, and false infeasibility, on the default presolve.
    #[test]
    fn presolve_never_divides_by_a_noise_coefficient() {
        let nz = |st: &PresolveStats| {
            format!("{st:?}")
                .split(", ")
                .filter(|t| !t.ends_with(": 0") && !t.contains("passes"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let mut r = Lcg(5);
        let (mut bad, mut cases, mut exact, mut tolerated) = (0, 0, 0, 0);
        for _ in 0..20000 {
            let mut f = random_ip(&mut r);
            if f.rows.is_empty() {
                continue;
            }
            // Put a round-off coefficient on one entry of an equality row.
            let k = r.int(0, f.rows.len() as i64 - 1) as usize;
            if f.rows[k].0.len() < 2 {
                continue;
            }
            f.lo[k] = f.up[k].min(f.lo[k].max(-4.0));
            f.up[k] = f.lo[k];
            if !f.lo[k].is_finite() {
                continue;
            }
            let e = r.int(0, f.rows[k].1.len() as i64 - 1) as usize;
            f.rows[k].1[e] = [4.4e-16, -4.4e-16, 1e-13, -2.2e-16][r.int(0, 3) as usize];
            cases += 1;
            let want = brute_min(&f);
            let p = presolve(&f, 1e-9, 20);
            // The driver's contract (`solve_presolved`): an infeasibility verdict is never
            // trusted, a reduced problem that is infeasible or whose postsolved point
            // fails the original rows (at 1e-6) sends the solve back to the original.
            // What nothing downstream catches -- and is therefore unsafe -- is a reduced
            // optimum above the true one (a false bound), or a postsolved point that
            // passes the check while its objective is not the reduced one.
            if p.infeasible {
                // Right on an infeasible problem; untrusted (so tolerated) on a feasible one.
                if want.is_some() {
                    tolerated += 1;
                } else {
                    exact += 1;
                }
                continue;
            }
            let got = brute_min(&p.form);
            match (&want, &got) {
                (Some((wv, _)), Some((gv, gx))) => {
                    let rv = gv + p.offset;
                    let x = p.postsolve(gx, f.n);
                    let passes = row_form_feasible(&f, &x, 1e-6);
                    let xv: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    if rv > wv + 1e-6 {
                        bad += 1;
                        eprintln!("FALSE BOUND want {wv} reduced {rv} {}", nz(&p.stats));
                    } else if passes && (xv - rv).abs() > 1e-6 {
                        bad += 1;
                        eprintln!("MISREPORT x worth {xv} reported {rv} {}", nz(&p.stats));
                    } else if (rv - wv).abs() <= 1e-6 && passes {
                        exact += 1;
                    } else {
                        tolerated += 1;
                    }
                }
                (None, Some((_, gx))) => {
                    if row_form_feasible(&f, &p.postsolve(gx, f.n), 1e-6) {
                        bad += 1;
                        eprintln!("INFEASIBLE MADE FEASIBLE {}", nz(&p.stats));
                    } else {
                        tolerated += 1;
                    }
                }
                (Some(_), None) => tolerated += 1,
                (None, None) => exact += 1,
            }
        }
        eprintln!(
            "noise-coefficient probe: cases {cases} exact {exact} tolerated {tolerated} unsafe {bad}"
        );
        assert!(
            cases > 10_000 && exact > 10_000,
            "probe fired too little: {cases} cases, {exact} exact"
        );
        assert_eq!(
            bad, 0,
            "presolve produced an unsafe reduction on {bad} cases"
        );
    }
    /// Random integer programs with the structure sparsify cancels: one or two equality
    /// rows, rows holding a multiple of one of them (sometimes with one of its columns
    /// missing) plus other terms, and unrelated rows. Sides are drawn around the activity
    /// of a reference point in the box, sometimes past it, so most cases are feasible
    /// and some are not.
    fn random_ip_sparsify(r: &mut Lcg) -> RowForm {
        let n = r.int(4, 6) as usize;
        let l: Vec<f64> = (0..n).map(|_| r.int(-1, 0) as f64).collect();
        let u: Vec<f64> = l.iter().map(|&v| v + r.int(1, 2) as f64).collect();
        let c: Vec<f64> = (0..n).map(|_| r.int(-4, 4) as f64).collect();
        let xr: Vec<f64> = (0..n)
            .map(|j| r.int(l[j] as i64, u[j] as i64) as f64)
            .collect();
        let mut f = RowForm {
            n,
            rows: Vec::new(),
            lo: Vec::new(),
            up: Vec::new(),
            c,
            l,
            u,
            is_int: vec![true; n],
        };
        // Dyadic coefficients and multipliers only (see the test below for why).
        let coef = |r: &mut Lcg| [1.0, -1.0, 2.0, 1.0, -2.0][r.int(0, 4) as usize];
        let push_row = |f: &mut RowForm, r: &mut Lcg, ri: Vec<usize>, rv: Vec<f64>, eq| {
            let act: f64 = ri.iter().zip(&rv).map(|(&j, &a)| a * xr[j]).sum();
            let off = r.int(-1, 2) as f64;
            let (lo, up) = match (eq, r.int(0, 2)) {
                (true, _) | (_, 2) => (act, act),
                (_, 0) => (-INF, act + off),
                _ => (act - off, INF),
            };
            f.rows.push((ri, rv));
            f.lo.push(lo);
            f.up.push(up);
        };
        let shuffled = |r: &mut Lcg| {
            let mut cols: Vec<usize> = (0..n).collect();
            for i in 0..n {
                let s = r.int(i as i64, n as i64 - 1) as usize;
                cols.swap(i, s);
            }
            cols
        };
        for _ in 0..r.int(1, 2) {
            let cols = shuffled(r);
            let k = r.int(3, (n as i64 - 1).min(4)) as usize;
            let eqc: Vec<usize> = cols[..k].to_vec();
            let eqv: Vec<f64> = eqc.iter().map(|_| coef(r)).collect();
            push_row(&mut f, r, eqc.clone(), eqv.clone(), true);
            for _ in 0..r.int(1, 3) {
                let lam = [1.0, -1.0, 2.0, -2.0, 0.5, 4.0][r.int(0, 5) as usize];
                let drop = if r.int(0, 2) == 0 {
                    Some(r.int(0, k as i64 - 1) as usize)
                } else {
                    None
                };
                let (mut ri, mut rv) = (Vec::new(), Vec::new());
                for (p, (&j, &a)) in eqc.iter().zip(&eqv).enumerate() {
                    if Some(p) != drop {
                        ri.push(j);
                        rv.push(lam * a);
                    }
                }
                // At least one other column (else the row is parallel to the equality
                // and merged before sparsify's turn).
                let first = r.int(k as i64, n as i64 - 1) as usize;
                for (p, &j) in cols.iter().enumerate().skip(k) {
                    if p == first || r.int(0, 1) == 0 {
                        ri.push(j);
                        rv.push(coef(r));
                    }
                }
                push_row(&mut f, r, ri, rv, false);
            }
        }
        for _ in 0..r.int(0, 2) {
            let cols = shuffled(r);
            let k = r.int(2, n as i64) as usize;
            let ri: Vec<usize> = cols[..k].to_vec();
            let rv: Vec<f64> = ri.iter().map(|_| coef(r)).collect();
            push_row(&mut f, r, ri, rv, false);
        }
        f
    }

    /// The live problem of `w` (alive rows and columns) and its objective constant.
    fn snapshot(w: &Work) -> (RowForm, f64) {
        let keep: Vec<usize> = (0..w.n).filter(|&j| w.col_alive[j]).collect();
        let mut idx = vec![usize::MAX; w.n];
        for (k, &j) in keep.iter().enumerate() {
            idx[j] = k;
        }
        let pick = |v: &Vec<f64>| keep.iter().map(|&j| v[j]).collect::<Vec<f64>>();
        let mut f = RowForm {
            n: keep.len(),
            rows: Vec::new(),
            lo: Vec::new(),
            up: Vec::new(),
            c: pick(&w.c),
            l: pick(&w.l),
            u: pick(&w.u),
            is_int: keep.iter().map(|&j| w.is_int[j]).collect(),
        };
        for r in 0..w.rows.len() {
            if w.row_alive[r] {
                f.rows.push((
                    w.rows[r].0.iter().map(|&j| idx[j]).collect(),
                    w.rows[r].1.clone(),
                ));
                f.lo.push(w.lo[r]);
                f.up.push(w.up[r]);
            }
        }
        (f, w.offset)
    }

    /// `dominates_indexed` (snapshot + signature screen) answers exactly as the
    /// row-scanning `dominates` for every pair and sign, including after passes have
    /// killed rows and left stale `col_rows` entries. Counts prove both answers occur.
    #[test]
    fn dominates_index_matches_reference() {
        let mut r = Lcg(11);
        let (mut compared, mut dominated, mut screened) = (0usize, 0usize, 0usize);
        for t in 0..400 {
            let f = random_ip_sparsify(&mut r);
            let mut w = Work::new(&f, 1e-9);
            for _ in 0..(t % 3) {
                if w.infeasible || !w.pass() {
                    break;
                }
            }
            if w.infeasible {
                continue;
            }
            let mut idx = DomIndex::new(&w);
            let (mut rw, mut rg) = (Vec::new(), Vec::new());
            for j in 0..w.n {
                for k in 0..w.n {
                    if j == k {
                        continue;
                    }
                    for &(sj, sk) in &[(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                        let want = w.dominates(j, sj, k, sk, &mut rw);
                        let got = w.dominates_indexed(&mut idx, j, sj, k, sk, &mut rg);
                        assert_eq!(got, want, "trial {t} pair ({j},{sj}) ({k},{sk})");
                        if want {
                            let key = |v: &mut Vec<(usize, f64, f64)>| {
                                v.sort_by(|a, b| a.0.cmp(&b.0));
                                v.clone()
                            };
                            assert_eq!(key(&mut rg), key(&mut rw), "relaxations differ");
                        }
                        compared += 1;
                        dominated += want as usize;
                        screened += (!idx.may_dominate(j, sj, k, sk)) as usize;
                        assert!(idx.scratch.iter().all(|&v| v == 0.0), "scratch left dirty");
                    }
                }
            }
        }
        assert!(
            compared > 10_000 && dominated > 100 && screened > 100,
            "{compared} compared, {dominated} dominated, {screened} screened"
        );
    }

    /// The sparsify step alone is exact: on random integer programs, run the other
    /// rules to a fixpoint, then compare the live problem's optimum (plus the objective
    /// constant) before and after `Work::sparsify`, by enumeration. Counts prove the
    /// rule fired (CLAUDE.md section 6).
    #[test]
    fn sparsify_step_keeps_the_live_problem_exact() {
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(7));
        let (mut fired, mut compared, mut both_infeasible) = (0usize, 0usize, 0usize);
        let mut sparsified = 0usize;
        for _ in 0..3000 {
            let f = random_ip_sparsify(&mut r);
            let mut w = Work::new(&f, 1e-9);
            for j in 0..f.n {
                if w.is_int[j] {
                    w.tighten(j, w.l[j], w.u[j]);
                }
            }
            for _ in 0..20 {
                if w.infeasible || !w.pass() {
                    break;
                }
            }
            if w.infeasible {
                continue;
            }
            let (g0, o0) = snapshot(&w);
            let before = brute_min(&g0);
            let rows_before = w.stats.sparsified_rows;
            if !w.sparsify() {
                continue;
            }
            fired += 1;
            sparsified += w.stats.sparsified_rows - rows_before;
            if w.infeasible {
                assert!(before.is_none(), "sparsify declared infeasible: {g0:?}");
                continue;
            }
            let (g1, o1) = snapshot(&w);
            let after = brute_min(&g1);
            match (&before, &after) {
                (None, None) => both_infeasible += 1,
                (Some((v0, _)), Some((v1, _))) => {
                    compared += 1;
                    assert!(
                        ((v0 + o0) - (v1 + o1)).abs() <= 1e-9,
                        "sparsify changed the optimum: {} -> {} on {g0:?} -> {g1:?}",
                        v0 + o0,
                        v1 + o1
                    );
                }
                _ => panic!(
                    "sparsify changed feasibility: {before:?} -> {after:?} on {g0:?} -> {g1:?}"
                ),
            }
        }
        eprintln!(
            "sparsify step probe: fired in {fired} cases ({sparsified} rows), optimum compared \
             {compared}, both infeasible {both_infeasible}"
        );
        assert!(
            fired > 400 && sparsified > 1000 && compared > 300,
            "probe fired too little: fired {fired} rows {sparsified} compared {compared}"
        );
    }

    /// `solve_presolved`'s contract on one presolve result: presolve never calls a
    /// feasible problem infeasible; the reduced optimum (plus offset) is never above the
    /// true optimum; at the true optimum the postsolved point is feasible with that
    /// value; below it (a relaxation) the postsolved point fails the check on the
    /// original rows, so the driver solves the original instead. Returns whether the
    /// result was exact (`false`: a relaxation the check catches).
    fn driver_contract(f: &RowForm, p: &Presolved, want: &Option<(f64, Vec<f64>)>) -> bool {
        if p.infeasible {
            assert!(
                want.is_none(),
                "presolve declared a feasible problem infeasible: {f:?}"
            );
            return true;
        }
        let got = brute_min(&p.form);
        match (want, &got) {
            (_, None) => {
                assert!(
                    want.is_none(),
                    "reduced problem infeasible, original {want:?}: {f:?}"
                );
                true
            }
            (None, Some((_, gx))) => {
                // A relaxation of an infeasible problem: the check must reject it.
                let x = p.postsolve(gx, f.n);
                assert!(!row_form_feasible(f, &x, 1e-9), "{x:?} feasible for {f:?}");
                false
            }
            (Some((wv, _)), Some((gv, gx))) => {
                let red = gv + p.offset;
                assert!(
                    red <= wv + 1e-9,
                    "reduced optimum {red} above {wv} for {f:?}"
                );
                let x = p.postsolve(gx, f.n);
                if (red - wv).abs() <= 1e-9 {
                    assert!(
                        row_form_feasible(f, &x, 1e-9),
                        "postsolved point infeasible: {x:?} for {f:?}"
                    );
                    let v: f64 = f.c.iter().zip(&x).map(|(c, x)| c * x).sum();
                    assert!((v - wv).abs() <= 1e-9);
                    true
                } else {
                    assert!(
                        !row_form_feasible(f, &x, 1e-9),
                        "relaxed optimum {red} < {wv} with a feasible postsolved point \
                         {x:?} for {f:?}"
                    );
                    false
                }
            }
        }
    }

    /// The whole presolve with sparsify on random integer programs, held to the
    /// contract `solve_presolved` relies on (`driver_contract`). The probe counts rows
    /// actually sparsified (CLAUDE.md section 6).
    ///
    /// The defect this test first exposed (a cancellation leaving a ~4e-16 entry on an
    /// equality row that `doubleton_eq` / the singleton rule then divided by: 12
    /// contract violations in 180,000 cases over seeds 200-259 with sparsify, 3
    /// without) was in presolve itself, not in sparsify, and is fixed by
    /// `Work::is_noise` (`presolve_never_divides_by_a_noise_coefficient`); the same
    /// 60-seed census is now clean (`XSEED` reruns any seed).
    #[test]
    fn sparsify_presolve_keeps_the_driver_contract() {
        // The equation transforms rewrite the equations this generator plants before
        // sparsify sees them (sparsified rows 1,522 -> 805); this test counts sparsify.
        EQ_GCD_TEST.with(|t| t.set(Some(false)));
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(7));
        let (mut cases, mut feasible, mut infeasible) = (0usize, 0usize, 0usize);
        let (mut sparsified, mut fired_cases, mut nz_removed) = (0usize, 0usize, 0usize);
        let (mut fired_exact, mut relaxed, mut relaxed_off) = (0usize, 0usize, 0usize);
        for _ in 0..3000 {
            let f = random_ip_sparsify(&mut r);
            let want = brute_min(&f);
            cases += 1;
            if want.is_some() {
                feasible += 1;
            } else {
                infeasible += 1;
            }
            let p = presolve_opts(&f, 1e-9, 20, false, true);
            sparsified += p.stats.sparsified_rows;
            nz_removed += p.stats.sparsify_nz_removed;
            let fired = p.stats.sparsified_rows > 0;
            fired_cases += usize::from(fired);
            if !driver_contract(&f, &p, &want) {
                relaxed += 1;
            } else if fired && want.is_some() {
                fired_exact += 1;
            }
            if !driver_contract(&f, &presolve_opts(&f, 1e-9, 20, false, false), &want) {
                relaxed_off += 1;
            }
        }
        eprintln!(
            "sparsify probe: cases {cases} feasible {feasible} infeasible {infeasible} \
             sparsified rows {sparsified} in {fired_cases} cases, net nonzeros removed \
             {nz_removed}; exact with sparsify on feasible cases {fired_exact}; relaxed \
             (caught by the postsolve check) {relaxed} on vs {relaxed_off} off"
        );
        assert!(
            cases == 3000
                && feasible > 1000
                && infeasible > 100
                && sparsified > 1000
                && fired_cases > 400
                && fired_exact > 250
                && nz_removed > 2000,
            "probe fired too little: cases {cases} feasible {feasible} sparsified {sparsified} \
             fired cases {fired_cases} exact {fired_exact} nz removed {nz_removed}"
        );
    }

    /// The least cost of a continuous `f` in a bounded box and where, by its vertices; `None`
    /// when no point is feasible.
    fn vertex_min(f: &RowForm) -> Option<(f64, Vec<f64>)> {
        let n = f.n;
        let mut planes: Vec<(Vec<f64>, f64)> = Vec::new();
        for ((ri, rv), (&lo, &up)) in f.rows.iter().zip(f.lo.iter().zip(&f.up)) {
            let mut a = vec![0.0; n];
            for (&j, &v) in ri.iter().zip(rv) {
                a[j] += v;
            }
            planes.extend(lo.is_finite().then(|| (a.clone(), lo)));
            planes.extend((up.is_finite() && up != lo).then(|| (a.clone(), up)));
        }
        for j in 0..n {
            let mut a = vec![0.0; n];
            a[j] = 1.0;
            planes.push((a.clone(), f.l[j]));
            planes.extend((f.u[j] != f.l[j]).then_some((a, f.u[j])));
        }
        let cost = |x: &[f64]| f.c.iter().zip(x).map(|(c, x)| c * x).sum::<f64>();
        let holds = |x: &[f64]| {
            let near = |v: f64, lo: f64, up: f64| {
                let t = 1e-8 * (1.0 + v.abs());
                v >= lo - t && v <= up + t
            };
            (0..n).all(|j| near(x[j], f.l[j], f.u[j]))
                && f.rows.iter().enumerate().all(|(r, (ri, rv))| {
                    let v = ri.iter().zip(rv).map(|(&j, a)| a * x[j]).sum();
                    near(v, f.lo[r], f.up[r])
                })
        };
        let mut best: Option<(f64, Vec<f64>)> = None;
        let mut pick: Vec<usize> = (0..n).collect();
        loop {
            // Gauss-Jordan on the picked planes.
            let mut t: Vec<Vec<f64>> = pick
                .iter()
                .map(|&p| [&planes[p].0[..], &[planes[p].1]].concat())
                .collect();
            let regular = (0..n).all(|k| {
                let p = (k..n)
                    .max_by(|&a, &b| t[a][k].abs().total_cmp(&t[b][k].abs()))
                    .expect("k < n");
                t.swap(k, p);
                let pivot = t[k].clone();
                if pivot[k].abs() < 1e-9 {
                    return false;
                }
                for (_, row) in t.iter_mut().enumerate().filter(|(i, _)| *i != k) {
                    let m = row[k] / pivot[k];
                    row.iter_mut().zip(&pivot).for_each(|(v, p)| *v -= m * p);
                }
                true
            });
            if regular {
                let x: Vec<f64> = (0..n).map(|k| t[k][n] / t[k][k]).collect();
                if holds(&x) && best.as_ref().is_none_or(|b| cost(&x) < b.0) {
                    best = Some((cost(&x), x));
                }
            }
            // The next `n` planes, in lexicographic order.
            let Some(i) = (0..n).rev().find(|&i| pick[i] < planes.len() - n + i) else {
                return best;
            };
            pick[i] += 1;
            for k in i + 1..n {
                pick[k] = pick[k - 1] + 1;
            }
        }
    }

    /// `min -0.2 a + b - 6 d` with `0.1 a + 3 d + e = 10.05`: the cost of `a` or `d` is the row
    /// times -2, and substituting the other leaves 8.9e-16 of it. It goes only where the caller
    /// has a proof that nothing goes down for ever by it, and a true cost stays in any case.
    #[test]
    fn a_cost_of_rounding_goes_where_the_relaxation_is_bounded() {
        let form = |c_a: f64| RowForm {
            n: 4,
            rows: vec![(vec![0, 2, 3], vec![0.1, 3.0, 1.0])],
            lo: vec![10.05],
            up: vec![10.05],
            c: vec![c_a, 1.0, -6.0, 0.0],
            l: vec![-INF, 0.0, -INF, -2.0],
            u: vec![INF, 1.0, INF, INF],
            is_int: vec![false, true, false, false],
        };
        let presolved =
            |f: &RowForm, bounded| presolve_locked(f, 1e-6, 20, true, true, None, None, bounded);
        let least = |p: &Presolved| {
            let sizes = p.form.c.iter().map(|c| c.abs()).filter(|c| *c > 0.0);
            sizes.fold(INF, f64::min)
        };
        let tied = form(-0.2);
        let p = presolved(&tied, false);
        assert!(p.stats.noise_costs > 0 && least(&p) < 1e-14, "{:?}", p.form);
        let p = presolved(&tied, true);
        assert!(p.stats.noise_costs > 0 && least(&p) > 1e-3, "{:?}", p.form);
        // A cost that is not rounding, however small it is.
        let p = presolved(&form(-0.2 + 1e-12), true);
        assert!(
            p.stats.noise_costs == 0 && least(&p) < 1e-10,
            "{:?}",
            p.form
        );
    }

    /// The fuzzer's model (`discopt_benchmarks/scripts/oximo_fuzz`, `wide` 12175) in which an
    /// entry comes back into a row. Its optimum is 7.804.
    fn comes_back() -> RowForm {
        RowForm {
            n: 5,
            rows: vec![
                (vec![0, 1, 2, 4], vec![1.0, 1.0, 17.0, 10.0]),
                (vec![1, 2, 3, 4], vec![-7.0, -10.0, 1.0, 14.0]),
                (vec![2, 3, 4], vec![4.0, -11.0, -11.0]),
            ],
            lo: vec![200.65823540439024, -70.0, -23.0],
            up: vec![200.65823540439024, -56.6, -23.0],
            c: vec![0.0, 0.0, 1.0, 0.0, 0.0],
            l: vec![0.0, -1.0, 1.0, 0.0, 0.0],
            u: vec![10.0, 87.0, 11.0, 1.0, 5.0],
            is_int: vec![false; 5],
        }
    }

    /// With that entry listed twice, as it was once, the presolve notices and returns the
    /// problem as it came.
    #[test]
    fn broken_lists_end_the_presolve() {
        let f = comes_back();
        let run = |relist: bool| {
            RELIST_TEST.with(|t| t.set(relist));
            let p = presolve_opts(&f, 1e-6, 20, true, true);
            RELIST_TEST.with(|t| t.set(false));
            p
        };
        let good = run(false);
        assert!(!good.stats.lists_broken && good.stats.sparsified_rows > 0);
        assert!(good.form.n < f.n || good.form.rows.len() < f.rows.len());
        let p = run(true);
        assert!(p.stats.lists_broken && !p.infeasible && p.ops.is_empty());
        assert_eq!(
            (&p.form.rows, &p.form.lo, &p.form.up),
            (&f.rows, &f.lo, &f.up)
        );
        assert_eq!((&p.form.l, &p.form.u, &p.form.c), (&f.l, &f.u, &f.c));
        let (best, _) = vertex_min(&p.form).expect("feasible");
        assert!((p.offset + best - 7.803703013770716).abs() < 1e-9, "{best}");
    }

    /// Sparsify cancels a column out of a row, and the aggregator fills it in again
    /// ([`Work::list_entry`]). 8.398 was certified for the optimum of the first model.
    /// `XSEED` reseeds the others.
    #[test]
    fn an_entry_that_comes_back_counts_once() {
        let found = comes_back();
        let mut r = Lcg(std::env::var("XSEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5));
        let (mut sparser, mut checked, mut relaxed) = (0usize, 0usize, 0usize);
        for case in 0..700 {
            let f = if case == 0 {
                found.clone()
            } else {
                // Two equations and an inequality around a planted point.
                let n = 5;
                let l: Vec<f64> = (0..n).map(|_| r.int(-1, 1) as f64).collect();
                let u: Vec<f64> = l
                    .iter()
                    .map(|l| l + [1.0, 5.0, 10.0, 88.0][r.int(0, 3) as usize])
                    .collect();
                let x: Vec<f64> = (0..n)
                    .map(|j| l[j] + (u[j] - l[j]) * r.int(0, 8) as f64 / 8.0)
                    .collect();
                let mut rows: Vec<(Vec<usize>, Vec<f64>)> = Vec::new();
                let (mut lo, mut up) = (Vec::new(), Vec::new());
                for q in 0..3 {
                    let ri: Vec<usize> = (0..n).filter(|_| r.int(0, 3) > 0).collect();
                    let rv: Vec<f64> = ri
                        .iter()
                        .map(|_| (r.int(1, 17) * (2 * r.int(0, 1) - 1)) as f64)
                        .collect();
                    let v: f64 = ri.iter().zip(&rv).map(|(&j, a)| a * x[j]).sum();
                    rows.push((ri, rv));
                    lo.push(if q == 1 { v - r.int(0, 15) as f64 } else { v });
                    up.push(if q == 1 { v + r.int(0, 15) as f64 } else { v });
                }
                let c = (0..n).map(|_| r.int(-1, 1) as f64).collect();
                let is_int = vec![false; n];
                RowForm {
                    n,
                    rows,
                    lo,
                    up,
                    c,
                    l,
                    u,
                    is_int,
                }
            };
            let (want, _) = vertex_min(&f).expect("the planted point is feasible");
            if case == 0 {
                assert!((want - 7.803703013770716).abs() < 1e-9, "{want}");
            }
            let p = presolve_opts(&f, 1e-6, 20, true, true);
            sparser += usize::from(p.stats.sparsified_rows > 0);
            assert!(!p.infeasible, "case {case}: {f:?}");
            let (kept, x) = if p.form.n == 0 {
                (0.0, Vec::new())
            } else {
                vertex_min(&p.form).unwrap_or_else(|| panic!("case {case}: {f:?}"))
            };
            // The contract of `driver_contract`: never above the optimum, and a point that
            // looks better than it does not hold in the rows and bounds of `f`.
            let (got, tol) = (p.offset + kept, 1e-6 * (1.0 + want.abs()));
            assert!(got <= want + tol, "case {case}: {got} for {want}\n{f:?}");
            if got < want - tol {
                let x = p.postsolve(&x, f.n);
                assert!(
                    !row_form_feasible(&f, &x, 1e-9),
                    "case {case}: {x:?}\n{f:?}"
                );
                relaxed += 1;
            }
            checked += 1;
        }
        eprintln!("checked {checked}, sparsified {sparser}, relaxed {relaxed}");
        assert!(
            checked == 700 && sparser > 100 && relaxed < 10,
            "checked {checked}, sparsified {sparser}, relaxed {relaxed}"
        );
    }

    /// Sparsify by hand, on the rule alone (no other presolve pass first).
    /// `x0 + x1 + x2 = 1` (binaries) cancels all three of its entries in
    /// `x0 + x1 + x2 + x3 <= 2` (`x3` integer in [0, 3]; the row becomes the singleton
    /// `x3 <= 1`, a bound), and two in `2 x0 + 2 x2 + x4 >= 1` at the price of one
    /// fill-in (`-2 x1 + x4 >= -1`). A continuous equality may not fill in a row with
    /// integers, and no row may receive a general-integer fill-in.
    #[test]
    fn sparsify_cancels_entries_by_hand() {
        let f = RowForm {
            n: 6,
            rows: vec![
                (vec![0, 1, 2], vec![1.0, 1.0, 1.0]),
                (vec![0, 1, 2, 3], vec![1.0, 1.0, 1.0, 1.0]),
                (vec![0, 2, 4], vec![2.0, 2.0, 1.0]),
                (vec![1, 5], vec![1.0, -1.0]),
            ],
            lo: vec![1.0, -INF, 1.0, -1.0],
            up: vec![1.0, 2.0, INF, INF],
            c: vec![1.0, 2.0, 3.0, -1.0, 1.0, 1.0],
            l: vec![0.0; 6],
            u: vec![1.0, 1.0, 1.0, 3.0, 4.0, 1.0],
            is_int: vec![true; 6],
        };
        let mut w = Work::new(&f, 1e-9);
        assert!(w.sparsify());
        assert_eq!(w.stats.sparsified_rows, 2, "{:?}", w.stats);
        // Row 1: three cancelled, no fill-in; row 2: two cancelled, one fill-in.
        assert_eq!(w.stats.sparsify_nz_removed, 4, "{:?}", w.stats);
        // Row 1 became `x3 <= 1` and was turned into a bound.
        assert!(!w.row_alive[1]);
        assert_eq!(w.u[3], 1.0);
        assert_eq!(w.stats.singleton_rows, 1);
        // Row 2: -2 x1 + x4 >= -1; its constant moved by +2 (`shift -= lambda r`).
        let mut e: Vec<(usize, f64)> = w.rows[2]
            .0
            .iter()
            .copied()
            .zip(w.rows[2].1.iter().copied())
            .collect();
        e.sort_by_key(|t| t.0);
        assert_eq!(e, vec![(1, -2.0), (4, 1.0)]);
        assert_eq!((w.lo[2], w.up[2], w.shift[2]), (-1.0, INF, 2.0));
        // The equality and the unrelated row are untouched.
        assert_eq!(w.rows[0], f.rows[0]);
        assert_eq!(w.rows[3], f.rows[3]);
        // The whole presolve with sparsify keeps the optimum.
        let (want, _) = brute_min(&f).expect("feasible");
        // (Measured: here the other rules solve the problem before sparsify's turn; the
        // randomized test above is the end-to-end probe.)
        let p = presolve_opts(&f, 1e-9, 20, false, true);
        assert!(!p.infeasible);
        let (gv, gx) = brute_min(&p.form).expect("reduced feasible");
        assert!((want - (gv + p.offset)).abs() <= 1e-9);
        assert!(row_form_feasible(&f, &p.postsolve(&gx, f.n), 1e-9));

        // A continuous equality may not fill in a row with an integer column. (Row 2
        // only gives z2 a second entry, so that z0 -- not z2 -- is the sparsest column:
        // candidates must hold the sparsest column.)
        let g = RowForm {
            n: 4,
            rows: vec![
                (vec![0, 1, 2], vec![1.0, 1.0, 1.0]),
                (vec![0, 1, 3], vec![1.0, 1.0, 1.0]),
                (vec![2, 3], vec![1.0, -1.0]),
            ],
            lo: vec![1.0, 0.0, -INF],
            up: vec![1.0, INF, 1.0],
            c: vec![0.0; 4],
            l: vec![0.0; 4],
            u: vec![1.0; 4],
            is_int: vec![false, false, false, true],
        };
        let mut w = Work::new(&g, 1e-9);
        assert!(!w.sparsify(), "{:?}", w.rows);
        // ... but it may when the row has no integer column: z0 + z1 + z3 -> -z2 + z3.
        let mut g2 = g.clone();
        g2.is_int[3] = false;
        let mut w = Work::new(&g2, 1e-9);
        assert!(w.sparsify());
        assert_eq!(w.stats.sparsified_rows, 1);
        assert_eq!((w.lo[1], w.shift[1]), (-1.0, 1.0));
        // No fill-in of a general integer: z2 integer in [0, 5] is missing from row 1.
        let mut g3 = g.clone();
        g3.is_int = vec![true; 4];
        g3.u[2] = 5.0;
        let mut w = Work::new(&g3, 1e-9);
        assert!(!w.sparsify(), "{:?}", w.rows);
        // A binary z2 may be filled in.
        g3.u[2] = 1.0;
        let mut w = Work::new(&g3, 1e-9);
        assert!(w.sparsify());
    }
}
