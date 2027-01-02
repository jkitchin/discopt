//! Provenance: a Rust translation of HiGHS source (https://github.com/ERGO-Code/HiGHS,
//! Copyright (c) HiGHS, MIT License), modified for discopt. See `THIRD_PARTY_NOTICES.md`
//! at the repository root for the license text, and `mod.rs` for why HiGHS is ported
//! rather than linked.
//!
//! Faithful port of `mip/HighsTransformedLp.cpp` (bound substitution for single-row
//! cut generation) and of the variable-bound choice it relies on,
//! `HighsImplications::getBestVub`/`getBestVlb`/`cleanupVub`/`cleanupVlb`.
//!
//! A `TransformedLp` is built once per separation round from the LP solution and
//! then transforms/untransforms many rows. It keeps state between calls (each
//! column's last bound type, and variable bounds tightened in place), so replay
//! tests drive whole call sequences, not single calls.
//!
//! Transformed column space: structural columns `0..num_cols`, then one slack per
//! LP row at `num_cols + row`.

use super::cdouble::{is_wide, CDouble, ROUNDING_DROPPED};
use super::integers::nearest_integer;
use super::sparse_vec::SparseVectorSum;

const INF: f64 = f64::INFINITY;

/// `HighsImplications::VarBound`: `x <= coef * y + constant` (VUB) or
/// `x >= coef * y + constant` (VLB) with `y` binary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VarBound {
    /// Coefficient of the binary column.
    pub coef: f64,
    /// Constant term.
    pub constant: f64,
}

impl VarBound {
    /// `minValue()`: the bound's value at its smaller end.
    pub fn min_value(&self) -> f64 {
        (CDouble::new(self.constant) + self.coef.min(0.0)).to_f64()
    }
    /// `maxValue()`: the bound's value at its larger end.
    pub fn max_value(&self) -> f64 {
        (CDouble::new(self.constant) + self.coef.max(0.0)).to_f64()
    }
}

/// One stored variable bound of a column, in the store's iteration order, with
/// the node-queue counts `getBestVub/Vlb` use as a tiebreak.
#[derive(Clone, Copy, Debug)]
pub struct VbEntry {
    /// The binary column `y`.
    pub col: i32,
    /// The bound.
    pub vb: VarBound,
    /// `nodequeue.numNodesDown(col)`.
    pub nodes_down: i64,
    /// `nodequeue.numNodesUp(col)`.
    pub nodes_up: i64,
}

/// What a `TransformedLp` reads from the LP relaxation and the global domain.
/// Bounds are read through it at every call because the global domain can
/// tighten between calls.
pub trait TlContext {
    /// Number of LP columns (also the slack offset).
    fn num_cols(&self) -> usize;
    /// Number of LP rows.
    fn num_rows(&self) -> usize;
    /// `mipdata_->feastol`.
    fn feastol(&self) -> f64;
    /// `options_mip_->small_matrix_value`.
    fn small_matrix_value(&self) -> f64;
    /// Global lower bound of a structural column.
    fn col_lower(&self, col: i32) -> f64;
    /// Global upper bound of a structural column.
    fn col_upper(&self, col: i32) -> f64;
    /// `lprelaxation.slackLower(row, globaldom)`.
    fn slack_lower(&self, row: i32) -> f64;
    /// `lprelaxation.slackUpper(row, globaldom)`.
    fn slack_upper(&self, row: i32) -> f64;
    /// `lprelaxation.isColIntegral(col)` on the transformed column space.
    fn is_col_integral(&self, col: i32) -> bool;
    /// `lprelaxation.getRow(row)`.
    fn row(&self, row: i32) -> (&[i32], &[f64]);
    /// Called at the start of every `transform`/`untransform`. A no-op by default;
    /// the replay tests use it to load the global bounds HiGHS read at that call,
    /// since the cut pool can tighten the global domain between calls.
    fn begin_call(&self) {}
}

/// LP-solution data and variable-bound lists read only by the constructor.
pub struct TlSetup<'a> {
    /// LP primal values of the structural columns.
    pub col_value: &'a [f64],
    /// LP reduced costs (`col_dual`) of the structural columns.
    pub col_dual: &'a [f64],
    /// LP row activities.
    pub row_value: &'a [f64],
    /// `mipdata_->continuous_cols`.
    pub continuous_cols: &'a [i32],
    /// `mipdata_->integral_cols`.
    pub integral_cols: &'a [i32],
    /// The VUBs of a column after `cleanupVarbounds`, in iteration order.
    pub vubs: &'a dyn Fn(i32) -> Vec<VbEntry>,
    /// The VLBs of a column after `cleanupVarbounds`, in iteration order.
    pub vlbs: &'a dyn Fn(i32) -> Vec<VbEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum BoundType {
    // C++ value-initialises the enum to its first enumerator.
    #[default]
    SimpleUb,
    SimpleLb,
    VariableUb,
    VariableLb,
}

/// `HighsTransformedLp`.
pub struct TransformedLp {
    best_vub: Vec<(i32, VarBound)>,
    best_vlb: Vec<(i32, VarBound)>,
    simple_lb_dist: Vec<f64>,
    simple_ub_dist: Vec<f64>,
    lb_dist: Vec<f64>,
    ub_dist: Vec<f64>,
    bound_dist: Vec<f64>,
    bound_types: Vec<BoundType>,
    vectorsum: SparseVectorSum,
    /// The constructor stopped early because the global domain was infeasible.
    pub aborted: bool,
}

/// Relax `rhs` of a `≤` row for dropping the term `val·x_col`, by the column's bound on
/// the side that keeps the row valid (`val > 0`: `x ≥ lb`; `val < 0`: `x ≤ ub`).
/// Returns `false`, leaving `rhs` untouched, when that bound is infinite: the term must
/// then be kept. Shared by every drop of a small coefficient in the separators.
///
/// **Deliberate deviation from HiGHS.** `HighsLpAggregator::getCurrentAggregation`, and
/// the small-value cleanups in `HighsTransformedLp::transform`/`untransform`, drop an
/// entry with `|val| <= small_matrix_value` and leave the right-hand side alone. That
/// is a relaxation only if `|val·x|` is negligible, which fails on a large or unbounded
/// column: on the captured fac2 OA master (`python/tests/test_1236_gmi_drops_no_term.py`)
/// a 6e-11 coefficient on the epigraph column (value 3.3e8, no upper bound) carried
/// 0.02 of activity per cut; 8 of 17 root cuts cut off a verified feasible point and
/// the solve certified 376262250 against a feasible 331837498. HiGHS's own
/// `postprocessCut` already relaxes by the bound for its drops; this applies the same
/// rule to the three that did not. Under `cfg(test)`, [`HIGHS_DROPS`] restores HiGHS's
/// behaviour so the bit-identical replays of HiGHS dumps keep checking everything else.
///
/// `rest` is what `val` leaves out of the coefficient.
pub(crate) fn drop_with_bound(
    ctx: &dyn TlContext,
    col: i32,
    val: f64,
    rest: f64,
    rhs: &mut CDouble,
) -> bool {
    #[cfg(test)]
    if HIGHS_DROPS.with(|c| c.get()) {
        return true;
    }
    let (lb, ub) = bounds_of(ctx, col);
    let bound = if val > 0.0 { lb } else { ub };
    // Infinite in either convention (`f64::INFINITY` or the engine's 1e20 sentinel).
    if !bound.is_finite() || bound.abs() >= 1e20 {
        return false;
    }
    *rhs -= CDouble::prod(val, bound);
    relax_for_rest(rest, bound, rhs);
    true
}

/// Relax `rhs` of a `≤` row for the part `rest` of `col`'s coefficient that the row's `f64`
/// leaves out, as [`drop_with_bound`] does for a dropped term, where that comes to more than
/// [`ROUNDING_DROPPED`]. A large bound makes the last bit of a coefficient matter, and so does
/// a big-M coefficient on a switch. Where the bound on its side is infinite the coefficient has
/// to be another one ([`rounded_for`]).
fn relax_for_rest(rest: f64, bound: f64, rhs: &mut CDouble) {
    if (rest * bound).abs() > ROUNDING_DROPPED && !highs_drops() {
        *rhs -= rest * bound;
    }
}

/// The bounds of `col`, a structural column or a slack.
fn bounds_of(ctx: &dyn TlContext, col: i32) -> (f64, f64) {
    let so = ctx.num_cols() as i32;
    if col < so {
        (ctx.col_lower(col), ctx.col_upper(col))
    } else {
        (ctx.slack_lower(col - so), ctx.slack_upper(col - so))
    }
}

/// The `f64` that stands for the coefficient `val + rest` of a column between `lb` and `ub` in a
/// `≤` row, `val` being the nearest one.
///
/// What it is off by is paid for by `rhs`, by the bound on its side. Where that is infinite the
/// next number on the other side stands there: `0.3 x` for `(0.3 - 1e-17) x` is too much for all
/// `x` from some point on, and one rounding less is not. `None` for a column without bounds, on
/// which either is too much somewhere (#3054; HiGHS takes `val` in all of these cases).
fn rounded_for((lb, ub): (f64, f64), val: f64, rest: f64, rhs: &mut CDouble) -> Option<f64> {
    if rest == 0.0 || highs_drops() {
        return Some(val);
    }
    let finite = |b: f64| b.abs() < 1e20;
    let side = |rest: f64| if rest > 0.0 { lb } else { ub };
    if finite(side(rest)) {
        relax_for_rest(rest, side(rest), rhs);
        return Some(val);
    }
    let next = if rest > 0.0 {
        val.next_up()
    } else {
        val.next_down()
    };
    let over = (val - next) + rest;
    if over * rest > 0.0 || !finite(side(-rest)) {
        return None;
    }
    relax_for_rest(over, side(-rest), rhs);
    Some(next)
}

/// [`rounded_for`] with the bounds of `col`.
pub(crate) fn rounded_on(
    ctx: &dyn TlContext,
    col: i32,
    val: f64,
    rest: f64,
    rhs: &mut CDouble,
) -> Option<f64> {
    rounded_for(bounds_of(ctx, col), val, rest, rhs)
}

#[cfg(test)]
thread_local! {
    /// Test-only: drop small entries the way HiGHS does (no right-hand-side change), for
    /// the replays that compare against dumps of HiGHS. See [`drop_with_bound`].
    pub(crate) static HIGHS_DROPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether HiGHS's own small-value semantics are in force: only ever under `cfg(test)`,
/// for the replays against HiGHS dumps ([`HIGHS_DROPS`]).
#[inline(always)]
pub(super) fn highs_drops() -> bool {
    #[cfg(test)]
    if HIGHS_DROPS.with(|c| c.get()) {
        return true;
    }
    false
}

fn is_fixed(ctx: &dyn TlContext, col: i32) -> bool {
    ctx.col_lower(col) == ctx.col_upper(col)
}

/// `HighsImplications::getBestVub`.
fn get_best_vub(
    ctx: &dyn TlContext,
    setup: &TlSetup,
    col: i32,
    list: &[VbEntry],
    best_ub: &mut f64,
) -> (i32, VarBound) {
    let feastol = ctx.feastol();
    let colval = setup.col_value;
    let dual = setup.col_dual;
    let mut best = (
        -1i32,
        VarBound {
            coef: 0.0,
            constant: INF,
        },
    );
    let mut minbest_ub = *best_ub;
    let mut best_ub_dist = INF;
    let mut bestvubnodes: i64 = 0;
    let mut scale = ctx.col_upper(col) - ctx.col_lower(col);
    scale = if scale == INF { 1.0 } else { 1.0 / scale };
    for e in list {
        let (vub_col, vub) = (e.col, e.vb);
        if vub.coef == INF || is_fixed(ctx, vub_col) {
            continue;
        }
        let vubval = colval[vub_col as usize] * vub.coef + vub.constant;
        let mut ub_dist = 0.0f64.max(vubval - colval[col as usize]);
        let y_dist = feastol
            + if vub.coef > 0.0 {
                1.0 - colval[vub_col as usize]
            } else {
                colval[vub_col as usize]
            };
        let norm2 = 1.0 + vub.coef * vub.coef;
        if ub_dist * ub_dist > y_dist * y_dist * norm2 {
            continue;
        }
        ub_dist *= scale;
        if ub_dist <= best_ub_dist + feastol {
            let minvubval = vub.min_value();
            let vubnodes = if vub.coef > 0.0 {
                e.nodes_down
            } else {
                e.nodes_up
            };
            let better = if ub_dist < best_ub_dist - feastol {
                true
            } else if vubnodes > bestvubnodes {
                true
            } else if vubnodes < bestvubnodes {
                false
            } else if minvubval < minbest_ub - feastol {
                true
            } else if minvubval > minbest_ub + feastol {
                false
            } else {
                // HiGHS indexes col_dual[-1] here when no bound is held yet; that
                // branch is unreachable because a finite distance wins above.
                best.0 >= 0
                    && dual[vub_col as usize] / vub.coef - dual[best.0 as usize] / best.1.coef
                        > feastol
            };
            if better {
                *best_ub = vubval;
                minbest_ub = minvubval;
                best = (vub_col, vub);
                bestvubnodes = vubnodes;
                best_ub_dist = ub_dist;
            }
        }
    }
    best
}

/// `HighsImplications::getBestVlb`.
fn get_best_vlb(
    ctx: &dyn TlContext,
    setup: &TlSetup,
    col: i32,
    list: &[VbEntry],
    best_lb: &mut f64,
) -> (i32, VarBound) {
    let feastol = ctx.feastol();
    let colval = setup.col_value;
    let dual = setup.col_dual;
    let mut best = (
        -1i32,
        VarBound {
            coef: 0.0,
            constant: -INF,
        },
    );
    let mut maxbest_lb = *best_lb;
    let mut best_lb_dist = INF;
    let mut bestvlbnodes: i64 = 0;
    let mut scale = ctx.col_upper(col) - ctx.col_lower(col);
    scale = if scale == INF { 1.0 } else { 1.0 / scale };
    for e in list {
        let (vlb_col, vlb) = (e.col, e.vb);
        if vlb.coef == -INF || is_fixed(ctx, vlb_col) {
            continue;
        }
        let vlbval = colval[vlb_col as usize] * vlb.coef + vlb.constant;
        let mut lb_dist = 0.0f64.max(colval[col as usize] - vlbval);
        let y_dist = feastol
            + if vlb.coef > 0.0 {
                colval[vlb_col as usize]
            } else {
                1.0 - colval[vlb_col as usize]
            };
        let norm2 = 1.0 + vlb.coef * vlb.coef;
        if lb_dist * lb_dist > y_dist * y_dist * norm2 {
            continue;
        }
        lb_dist *= scale;
        if lb_dist <= best_lb_dist + feastol {
            let maxvlbval = vlb.max_value();
            let vlbnodes = if vlb.coef > 0.0 {
                e.nodes_up
            } else {
                e.nodes_down
            };
            let better = if lb_dist < best_lb_dist - feastol {
                true
            } else if vlbnodes > bestvlbnodes {
                true
            } else if vlbnodes < bestvlbnodes {
                false
            } else if maxvlbval > maxbest_lb + feastol {
                true
            } else if maxvlbval < maxbest_lb - feastol {
                false
            } else {
                best.0 >= 0
                    && dual[vlb_col as usize] / vlb.coef - dual[best.0 as usize] / best.1.coef
                        < -feastol
            };
            if better {
                *best_lb = vlbval;
                maxbest_lb = maxvlbval;
                best = (vlb_col, vlb);
                bestvlbnodes = vlbnodes;
                best_lb_dist = lb_dist;
            }
        }
    }
    best
}

/// `HighsImplications::cleanupVub` with `allowBoundChanges = false`.
fn cleanup_vub(vub_col: i32, vub: &mut VarBound, ub: f64, feastol: f64, epsilon: f64) -> bool {
    if vub_col == -1 {
        return false;
    }
    let maxub = CDouble::new(vub.max_value());
    let minub = CDouble::new(vub.min_value());
    if minub >= ub - feastol {
        return true; // redundant
    } else if maxub > ub + epsilon {
        let newcoef = (ub - minub).to_f64();
        if vub.coef > 0.0 {
            vub.coef = newcoef;
        } else {
            vub.constant = ub;
            vub.coef = -newcoef;
        }
    }
    false
}

/// `HighsImplications::cleanupVlb` with `allowBoundChanges = false`.
fn cleanup_vlb(vlb_col: i32, vlb: &mut VarBound, lb: f64, feastol: f64, epsilon: f64) -> bool {
    if vlb_col == -1 {
        return false;
    }
    let maxlb = CDouble::new(vlb.max_value());
    let minlb = CDouble::new(vlb.min_value());
    if maxlb <= lb + feastol {
        return true;
    } else if minlb < lb - epsilon {
        let newcoef = (lb - maxlb).to_f64();
        if vlb.coef < 0.0 {
            vlb.coef = newcoef;
        } else {
            vlb.constant = lb;
            vlb.coef = -newcoef;
        }
    }
    false
}

/// A transformed row, as `transform` returns it.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformedRow {
    /// Transformed column per position.
    pub inds: Vec<i32>,
    /// Coefficient per position.
    pub vals: Vec<f64>,
    /// Upper bound of each shifted/complemented variable (`ub - lb`).
    pub upper: Vec<f64>,
    /// LP value of each shifted/complemented variable.
    pub solval: Vec<f64>,
    /// Right-hand side, with the part an `f64` cannot hold where that matters.
    pub rhs: CDouble,
    /// Every integral column ended with a positive coefficient.
    pub integers_positive: bool,
}

impl TransformedLp {
    /// The `HighsTransformedLp` constructor. `epsilon` is `mipdata_->epsilon`
    /// (used later by the in-place variable-bound tightening in `transform`).
    pub fn new(ctx: &dyn TlContext, setup: &TlSetup) -> Self {
        let n = ctx.num_cols() + ctx.num_rows();
        let mut t = TransformedLp {
            best_vub: vec![
                (
                    -1,
                    VarBound {
                        coef: 0.0,
                        constant: 0.0
                    }
                );
                n
            ],
            best_vlb: vec![
                (
                    -1,
                    VarBound {
                        coef: 0.0,
                        constant: 0.0
                    }
                );
                n
            ],
            simple_lb_dist: vec![0.0; n],
            simple_ub_dist: vec![0.0; n],
            lb_dist: vec![0.0; n],
            ub_dist: vec![0.0; n],
            bound_dist: vec![0.0; n],
            bound_types: vec![BoundType::default(); n],
            vectorsum: SparseVectorSum::new(n),
            aborted: false,
        };
        let feastol = ctx.feastol();
        let colval = setup.col_value;
        for &col in setup.continuous_cols {
            let c = col as usize;
            if is_fixed(ctx, col) {
                continue;
            }
            let mut bestub = ctx.col_upper(col);
            t.simple_ub_dist[c] = bestub - colval[c];
            if t.simple_ub_dist[c] <= feastol {
                t.simple_ub_dist[c] = 0.0;
            }
            t.best_vub[c] = get_best_vub(ctx, setup, col, &(setup.vubs)(col), &mut bestub);
            let mut bestlb = ctx.col_lower(col);
            t.simple_lb_dist[c] = colval[c] - bestlb;
            if t.simple_lb_dist[c] <= feastol {
                t.simple_lb_dist[c] = 0.0;
            }
            t.best_vlb[c] = get_best_vlb(ctx, setup, col, &(setup.vlbs)(col), &mut bestlb);
            t.lb_dist[c] = colval[c] - bestlb;
            if t.lb_dist[c] <= feastol {
                t.lb_dist[c] = 0.0;
            }
            t.ub_dist[c] = bestub - colval[c];
            if t.ub_dist[c] <= feastol {
                t.ub_dist[c] = 0.0;
            }
            t.bound_dist[c] = t.lb_dist[c].min(t.ub_dist[c]);
        }
        for &col in setup.integral_cols {
            let c = col as usize;
            let mut bestub = ctx.col_upper(col);
            let mut bestlb = ctx.col_lower(col);
            t.simple_ub_dist[c] = bestub - colval[c];
            if t.simple_ub_dist[c] <= feastol {
                t.simple_ub_dist[c] = 0.0;
            }
            t.simple_lb_dist[c] = colval[c] - bestlb;
            if t.simple_lb_dist[c] <= feastol {
                t.simple_lb_dist[c] = 0.0;
            }
            let simple_bnd_dist = t.simple_lb_dist[c].min(t.simple_ub_dist[c]);
            if simple_bnd_dist > 0.0
                && (nearest_integer(colval[c]) as f64 - colval[c]).abs() < feastol
            {
                t.best_vub[c] = get_best_vub(ctx, setup, col, &(setup.vubs)(col), &mut bestub);
                t.best_vlb[c] = get_best_vlb(ctx, setup, col, &(setup.vlbs)(col), &mut bestlb);
                t.lb_dist[c] = colval[c] - bestlb;
                if t.lb_dist[c] <= feastol {
                    t.lb_dist[c] = 0.0;
                }
                t.ub_dist[c] = bestub - colval[c];
                if t.ub_dist[c] <= feastol {
                    t.ub_dist[c] = 0.0;
                }
                t.bound_dist[c] = t.lb_dist[c].min(t.ub_dist[c]);
                if t.bound_dist[c] > simple_bnd_dist + feastol {
                    t.lb_dist[c] = t.simple_lb_dist[c];
                    t.ub_dist[c] = t.simple_ub_dist[c];
                    t.bound_dist[c] = simple_bnd_dist;
                    t.best_vub[c].0 = -1;
                    t.best_vlb[c].0 = -1;
                }
            } else {
                t.lb_dist[c] = t.simple_lb_dist[c];
                t.ub_dist[c] = t.simple_ub_dist[c];
                t.bound_dist[c] = simple_bnd_dist;
            }
        }
        let offset = ctx.num_cols();
        for row in 0..ctx.num_rows() {
            let s = offset + row;
            let bestub = ctx.slack_upper(row as i32);
            let bestlb = ctx.slack_lower(row as i32);
            if bestlb == bestub {
                continue;
            }
            t.lb_dist[s] = setup.row_value[row] - bestlb;
            if t.lb_dist[s] <= feastol {
                t.lb_dist[s] = 0.0;
            }
            t.simple_lb_dist[s] = t.lb_dist[s];
            t.ub_dist[s] = bestub - setup.row_value[row];
            if t.ub_dist[s] <= feastol {
                t.ub_dist[s] = 0.0;
            }
            t.simple_ub_dist[s] = t.ub_dist[s];
            t.bound_dist[s] = t.lb_dist[s].min(t.ub_dist[s]);
        }
        t
    }

    /// `boundDistance(col)`.
    pub fn bound_distance(&self, col: i32) -> f64 {
        self.bound_dist[col as usize]
    }

    /// Constructor outputs, for the replay tests: per transformed column
    /// (lbDist, ubDist, simpleLbDist, simpleUbDist, boundDist, bestVlb, bestVub).
    #[allow(clippy::type_complexity)]
    pub fn debug_state(
        &self,
    ) -> (
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &[(i32, VarBound)],
        &[(i32, VarBound)],
    ) {
        (
            &self.lb_dist,
            &self.ub_dist,
            &self.simple_lb_dist,
            &self.simple_ub_dist,
            &self.bound_dist,
            &self.best_vlb,
            &self.best_vub,
        )
    }

    /// The largest finite bound of `col` in magnitude: how far a simple bound shifts it.
    pub(super) fn reach(&self, ctx: &dyn TlContext, col: i32) -> f64 {
        let so = ctx.num_cols() as i32;
        let (lb, ub) = if col < so {
            (ctx.col_lower(col), ctx.col_upper(col))
        } else {
            (ctx.slack_lower(col - so), ctx.slack_upper(col - so))
        };
        [lb, ub]
            .into_iter()
            .map(f64::abs)
            .filter(|b| *b < 1e20)
            .fold(0.0, f64::max)
    }

    /// `HighsTransformedLp::transform`. `None` where HiGHS returns `false`.
    pub fn transform(
        &mut self,
        ctx: &dyn TlContext,
        epsilon: f64,
        mut inds: Vec<i32>,
        mut vals: Vec<f64>,
        rhs: f64,
        mut integers_positive: bool,
        prefer_vbds: bool,
    ) -> Option<TransformedRow> {
        ctx.begin_call();
        let feastol = ctx.feastol();
        let smv = ctx.small_matrix_value();
        let slack_offset = ctx.num_cols() as i32;
        let get_lb = |col: i32| {
            if col < slack_offset {
                ctx.col_lower(col)
            } else {
                ctx.slack_lower(col - slack_offset)
            }
        };
        let get_ub = |col: i32| {
            if col < slack_offset {
                ctx.col_upper(col)
            } else {
                ctx.slack_upper(col - slack_offset)
            }
        };

        let mut tmp_rhs = CDouble::new(rhs);
        let mut num_nz = inds.len();
        let remove = |inds: &mut Vec<i32>, vals: &mut Vec<f64>, num_nz: &mut usize, pos: usize| {
            *num_nz -= 1;
            inds[pos] = inds[*num_nz];
            vals[pos] = vals[*num_nz];
            inds[*num_nz] = 0;
            vals[*num_nz] = 0.0;
        };

        let mut i = 0usize;
        while i < num_nz {
            let col = inds[i];
            let c = col as usize;
            let lb = get_lb(col);
            let ub = get_ub(col);
            if ub - lb < smv {
                // **Deliberate deviation from HiGHS** (`HighsTransformedLp.cpp:174-175`
                // substitutes `min(lb, ub)` whatever the sign). Removing `vals[i]·x` from
                // a `≤` row is a relaxation only at the bound that minimises the term:
                // `lb` for a positive coefficient, `ub` for a negative one. Both bounds
                // are finite here (`ub - lb < smv`). A large coefficient on a narrow
                // column makes the difference real: on #2156's ReLU model (coefficient
                // -1003, width 1.3e-10) HiGHS's substitution let the path separator cut
                // verified-feasible points, and the root went certified `infeasible`.
                // Under `cfg(test)`, `HIGHS_DROPS` restores HiGHS's choice for the
                // bit-identical replays of HiGHS dumps (see `drop_with_bound`).
                let bound = if highs_drops() {
                    lb.min(ub)
                } else if vals[i] > 0.0 {
                    lb
                } else {
                    if ub != lb {
                        // Where this differs from HiGHS's choice (CLAUDE.md §6).
                        crate::profile::incr(crate::profile::Ctr::TlNarrowColUpperSubst);
                    }
                    ub
                };
                tmp_rhs -= CDouble::prod(bound, vals[i]);
                remove(&mut inds, &mut vals, &mut num_nz, i);
                continue;
            }
            if lb == -INF && ub == INF {
                self.vectorsum.clear();
                return None;
            }
            if self.best_vub[c].0 != -1 && self.best_vub[c].1.max_value() > ub + feastol {
                let (vc, mut vb) = self.best_vub[c];
                cleanup_vub(vc, &mut vb, ub, feastol, epsilon);
                self.best_vub[c].1 = vb;
            }
            if self.best_vlb[c].0 != -1 && self.best_vlb[c].1.min_value() < lb - feastol {
                let (vc, mut vb) = self.best_vlb[c];
                cleanup_vlb(vc, &mut vb, lb, feastol, epsilon);
                self.best_vlb[c].1 = vb;
            }
            let old_bound_type = self.bound_types[c];

            if ctx.is_col_integral(col) {
                if ub - lb <= 1.5
                    || self.bound_dist[c] != 0.0
                    || self.simple_lb_dist[c] == 0.0
                    || self.simple_ub_dist[c] == 0.0
                {
                    self.bound_types[c] =
                        if self.simple_lb_dist[c] < self.simple_ub_dist[c] - feastol {
                            BoundType::SimpleLb
                        } else if self.simple_ub_dist[c] < self.simple_lb_dist[c] - feastol {
                            BoundType::SimpleUb
                        } else if vals[i] > 0.0 {
                            BoundType::SimpleLb
                        } else {
                            BoundType::SimpleUb
                        };
                    i += 1;
                    continue;
                }
                self.bound_types[c] = if self.best_vlb[c].0 == -1
                    || self.ub_dist[c] < self.lb_dist[c] - feastol
                {
                    BoundType::VariableUb
                } else if self.best_vub[c].0 == -1 || self.lb_dist[c] < self.ub_dist[c] - feastol {
                    BoundType::VariableLb
                } else if vals[i] > 0.0 {
                    BoundType::VariableUb
                } else {
                    BoundType::VariableLb
                };
            } else {
                let (vlb, vub) = (self.best_vlb[c].0 != -1, self.best_vub[c].0 != -1);
                self.bound_types[c] = if self.lb_dist[c] < self.ub_dist[c] - feastol {
                    if !vlb {
                        BoundType::SimpleLb
                    } else if prefer_vbds
                        || vals[i] > 0.0
                        || self.simple_lb_dist[c] > self.lb_dist[c] + feastol
                    {
                        BoundType::VariableLb
                    } else {
                        BoundType::SimpleLb
                    }
                } else if self.ub_dist[c] < self.lb_dist[c] - feastol {
                    if !vub {
                        BoundType::SimpleUb
                    } else if prefer_vbds
                        || vals[i] < 0.0
                        || self.simple_ub_dist[c] > self.ub_dist[c] + feastol
                    {
                        BoundType::VariableUb
                    } else {
                        BoundType::SimpleUb
                    }
                } else if vals[i] > 0.0 {
                    if vlb {
                        BoundType::VariableLb
                    } else if prefer_vbds && vub {
                        BoundType::VariableUb
                    } else {
                        BoundType::SimpleLb
                    }
                } else if vub {
                    BoundType::VariableUb
                } else if prefer_vbds && vlb {
                    BoundType::VariableLb
                } else {
                    BoundType::SimpleUb
                };
            }

            match self.bound_types[c] {
                BoundType::SimpleLb => {
                    if vals[i] > 0.0 {
                        tmp_rhs -= CDouble::prod(lb, vals[i]);
                        self.bound_types[c] = old_bound_type;
                        remove(&mut inds, &mut vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::SimpleUb => {
                    if vals[i] < 0.0 {
                        tmp_rhs -= CDouble::prod(ub, vals[i]);
                        self.bound_types[c] = old_bound_type;
                        remove(&mut inds, &mut vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::VariableLb => {
                    let (vc, vb) = self.best_vlb[c];
                    tmp_rhs -= CDouble::prod(vb.constant, vals[i]);
                    self.vectorsum.add_prod(vc, vals[i], vb.coef);
                    if vals[i] > 0.0 {
                        self.bound_types[c] = old_bound_type;
                        remove(&mut inds, &mut vals, &mut num_nz, i);
                        continue;
                    }
                }
                BoundType::VariableUb => {
                    let (vc, vb) = self.best_vub[c];
                    tmp_rhs -= CDouble::prod(vb.constant, vals[i]);
                    self.vectorsum.add_prod(vc, vals[i], vb.coef);
                    vals[i] = -vals[i];
                    if vals[i] > 0.0 {
                        self.bound_types[c] = old_bound_type;
                        remove(&mut inds, &mut vals, &mut num_nz, i);
                        continue;
                    }
                }
            }
            i += 1;
        }

        if !self.vectorsum.nonzeros().is_empty() {
            for k in 0..num_nz {
                if vals[k] != 0.0 {
                    self.vectorsum.add(inds[k], vals[k]);
                }
            }
            // HiGHS drops these with no change to the right-hand side; relax it by the
            // column's bound instead (see `drop_with_bound`). A term that cannot be
            // dropped (infinite bound on its side) abandons the row: it may belong to a
            // variable-bound partner this pass gave no bound type, so it cannot simply
            // be kept.
            let mut undroppable = false;
            self.vectorsum.cleanup_rest(|col, v, rest| {
                if v.abs() > smv {
                    return false;
                }
                if drop_with_bound(ctx, col, v, rest, &mut tmp_rhs) {
                    return true;
                }
                undroppable = true;
                false
            });
            if undroppable {
                self.vectorsum.clear();
                return None;
            }
            inds = self.vectorsum.nonzeros().to_vec();
            num_nz = inds.len();
            let rounded: Option<Vec<f64>> = inds
                .iter()
                .map(|&k| {
                    let (lb, ub) = (get_lb(k), get_ub(k));
                    // A column over its variable bound stands there as the distance from it.
                    let ends = match self.bound_types[k as usize] {
                        BoundType::SimpleLb | BoundType::SimpleUb => (lb, ub),
                        BoundType::VariableLb | BoundType::VariableUb => (0.0, ub - lb),
                    };
                    let (val, rest) = (self.vectorsum.value(k), self.vectorsum.rest(k));
                    rounded_for(ends, val, rest, &mut tmp_rhs)
                })
                .collect();
            self.vectorsum.clear();
            vals = rounded?;
        } else {
            vals.truncate(num_nz);
            inds.truncate(num_nz);
        }

        for j in 0..num_nz {
            let col = inds[j];
            let c = col as usize;
            let lb = get_lb(col);
            let ub = get_ub(col);
            if !ctx.is_col_integral(col) {
                continue;
            }
            if matches!(
                self.bound_types[c],
                BoundType::VariableLb | BoundType::VariableUb
            ) {
                continue;
            }
            self.bound_types[c] = if integers_positive {
                if (lb != -INF && vals[j] > 0.0) || ub == INF {
                    BoundType::SimpleLb
                } else {
                    BoundType::SimpleUb
                }
            } else if self.lb_dist[c] < self.ub_dist[c] {
                BoundType::SimpleLb
            } else {
                BoundType::SimpleUb
            };
        }

        let mut upper = vec![0.0; num_nz];
        let mut solval = vec![0.0; num_nz];
        for j in 0..num_nz {
            let col = inds[j];
            let c = col as usize;
            let lb = get_lb(col);
            let ub = get_ub(col);
            upper[j] = ub - lb;
            match self.bound_types[c] {
                BoundType::SimpleLb => {
                    tmp_rhs -= CDouble::prod(lb, vals[j]);
                    solval[j] = self.lb_dist[c];
                }
                BoundType::SimpleUb => {
                    tmp_rhs -= CDouble::prod(ub, vals[j]);
                    vals[j] = -vals[j];
                    solval[j] = self.ub_dist[c];
                }
                BoundType::VariableLb => solval[j] = self.lb_dist[c],
                BoundType::VariableUb => solval[j] = self.ub_dist[c],
            }
            if ctx.is_col_integral(col) {
                integers_positive = integers_positive && vals[j] > 0.0;
            }
        }
        let rhs = tmp_rhs.handed_on();
        if num_nz == 0 && rhs.to_f64() >= -feastol {
            return None;
        }
        Some(TransformedRow {
            inds,
            vals,
            upper,
            solval,
            rhs,
            integers_positive,
        })
    }

    /// `HighsTransformedLp::untransform`. `None` where HiGHS returns `false`.
    ///
    /// `coef_err` bounds the relative error of `vals_in` (0 when they are exact). Shifting a
    /// column back by `s` turns it into an error `coef_err |val s|` of the right-hand side,
    /// which is relaxed by it where it can matter ([`ROUNDING_DROPPED`]; HiGHS leaves it).
    /// On a column with a wide range ([`is_wide`]) the coefficient is taken to be less by it.
    /// There `wide_err` bounds the error, and it is 0 where each is rounded to that side already.
    #[allow(clippy::too_many_arguments)]
    pub fn untransform(
        &mut self,
        ctx: &dyn TlContext,
        inds: &[i32],
        vals_in: &[f64],
        rhs: CDouble,
        integral: bool,
        coef_err: f64,
        wide_err: f64,
    ) -> Option<(Vec<i32>, Vec<f64>, CDouble)> {
        ctx.begin_call();
        let mut tmp_rhs = rhs;
        // Sum of |val| times how far its column was shifted.
        let mut shifted = 0.0f64;
        let slack_offset = ctx.num_cols() as i32;
        let mut vals = vals_in.to_vec();
        for i in 0..inds.len() {
            if vals[i] == 0.0 {
                continue;
            }
            let col = inds[i];
            let c = col as usize;
            if wide_err > 0.0 {
                let (lb, ub) = bounds_of(ctx, col);
                if is_wide(ub - lb) {
                    vals[i] = (vals[i] - 2.0 * wide_err * vals[i].abs()).next_down();
                }
            }
            match self.bound_types[c] {
                BoundType::VariableLb => {
                    let (vc, vb) = self.best_vlb[c];
                    shifted += (vals[i] * vb.constant).abs();
                    shifted += (vals[i] * vb.coef).abs() * self.reach(ctx, vc);
                    tmp_rhs += CDouble::prod(vb.constant, vals[i]);
                    self.vectorsum.add_prod(vc, -vals[i], vb.coef);
                    self.vectorsum.add(col, vals[i]);
                }
                BoundType::VariableUb => {
                    let (vc, vb) = self.best_vub[c];
                    shifted += (vals[i] * vb.constant).abs();
                    shifted += (vals[i] * vb.coef).abs() * self.reach(ctx, vc);
                    tmp_rhs -= CDouble::prod(vb.constant, vals[i]);
                    self.vectorsum.add_prod(vc, vals[i], vb.coef);
                    self.vectorsum.add(col, -vals[i]);
                }
                BoundType::SimpleLb => {
                    if col < slack_offset {
                        let shift = CDouble::prod(vals[i], ctx.col_lower(col));
                        shifted += shift.hi.abs();
                        tmp_rhs += shift;
                        self.vectorsum.add(col, vals[i]);
                    } else {
                        let row = col - slack_offset;
                        let shift = CDouble::prod(vals[i], ctx.slack_lower(row));
                        shifted += shift.hi.abs();
                        tmp_rhs += shift;
                        let (ri, rv) = ctx.row(row);
                        for j in 0..ri.len() {
                            self.vectorsum.add_prod(ri[j], vals[i], rv[j]);
                        }
                    }
                }
                BoundType::SimpleUb => {
                    if col < slack_offset {
                        let shift = CDouble::prod(vals[i], ctx.col_upper(col));
                        shifted += shift.hi.abs();
                        tmp_rhs -= shift;
                        self.vectorsum.add(col, -vals[i]);
                    } else {
                        let row = col - slack_offset;
                        let shift = CDouble::prod(vals[i], ctx.slack_upper(row));
                        shifted += shift.hi.abs();
                        tmp_rhs -= shift;
                        vals[i] = -vals[i];
                        let (ri, rv) = ctx.row(row);
                        for j in 0..ri.len() {
                            self.vectorsum.add_prod(ri[j], vals[i], rv[j]);
                        }
                    }
                }
            }
        }
        if coef_err * shifted > ROUNDING_DROPPED && !highs_drops() {
            tmp_rhs += coef_err * shifted;
        }
        if integral {
            self.vectorsum.cleanup(|_, v| v.abs() < 0.5);
            tmp_rhs = CDouble::new(tmp_rhs.to_f64().round());
        } else {
            let smv = ctx.small_matrix_value();
            let feastol = ctx.feastol();
            let mut abort = false;
            self.vectorsum.cleanup_rest(|col, val, rest| {
                let absval = val.abs();
                if absval <= smv {
                    // HiGHS drops these with no change to the right-hand side, which is
                    // only sound for a column of moderate size: on the captured fac2 OA
                    // master a 6e-11 coefficient on the epigraph column (3.3e8, no upper
                    // bound) carried 0.02 of activity and the cut cut off a verified
                    // feasible point. Relax by the bound like the band below, and keep
                    // the term when that bound is infinite.
                    return drop_with_bound(ctx, col, val, rest, &mut tmp_rhs);
                }
                if absval <= feastol {
                    if val > 0.0 {
                        let l = ctx.col_lower(col);
                        if l == -INF {
                            abort = true;
                        } else {
                            tmp_rhs -= CDouble::prod(val, l);
                            relax_for_rest(rest, l, &mut tmp_rhs);
                        }
                    } else {
                        let u = ctx.col_upper(col);
                        if u == INF {
                            abort = true;
                        } else {
                            tmp_rhs -= CDouble::prod(val, u);
                            relax_for_rest(rest, u, &mut tmp_rhs);
                        }
                    }
                    return true;
                }
                false
            });
            if abort {
                self.vectorsum.clear();
                return None;
            }
        }
        let out_inds = self.vectorsum.nonzeros().to_vec();
        let out_vals: Option<Vec<f64>> = if integral {
            out_inds
                .iter()
                .map(|&k| Some(self.vectorsum.value(k).round()))
                .collect()
        } else {
            out_inds
                .iter()
                .map(|&k| {
                    let (val, rest) = (self.vectorsum.value(k), self.vectorsum.rest(k));
                    rounded_on(ctx, k, val, rest, &mut tmp_rhs)
                })
                .collect()
        };
        self.vectorsum.clear();
        Some((out_inds, out_vals?, tmp_rhs.handed_on()))
    }
}

/// Small coefficients on a large, one-sided column (the fac2 OA master's epigraph:
/// a 6e-11 coefficient, value 3.3e8, no upper bound). HiGHS's uncompensated drops cut
/// such a point off; `drop_with_bound` must not. Each test first runs HiGHS's semantics
/// and asserts the violation, so a probe that measures nothing fails (CLAUDE.md §6).
#[cfg(test)]
mod drop_soundness {
    use super::super::separators::LpAggregator;
    use super::*;

    /// Columns: 0 = eta in [-3.8e8, +inf) (continuous), 1 = y in [0, 1000]
    /// (continuous). One row `-6e-11 eta - y`, slack in [-1, 10].
    struct Mock {
        rows: Vec<(Vec<i32>, Vec<f64>)>,
    }
    const LB: [f64; 2] = [-3.8e8, 0.0];
    const UB: [f64; 2] = [f64::INFINITY, 1000.0];
    const TINY: f64 = -6e-11;
    /// A point every row here is valid for: eta = 3.3e8, y = 0.
    const POINT: [f64; 2] = [3.3e8, 0.0];

    impl TlContext for Mock {
        fn num_cols(&self) -> usize {
            2
        }
        fn num_rows(&self) -> usize {
            self.rows.len()
        }
        fn feastol(&self) -> f64 {
            1e-6
        }
        fn small_matrix_value(&self) -> f64 {
            1e-9
        }
        fn col_lower(&self, col: i32) -> f64 {
            LB[col as usize]
        }
        fn col_upper(&self, col: i32) -> f64 {
            UB[col as usize]
        }
        fn slack_lower(&self, _row: i32) -> f64 {
            -1.0
        }
        fn slack_upper(&self, _row: i32) -> f64 {
            10.0
        }
        fn is_col_integral(&self, _col: i32) -> bool {
            false
        }
        fn row(&self, row: i32) -> (&[i32], &[f64]) {
            let (i, v) = &self.rows[row as usize];
            (i, v)
        }
    }

    fn mock() -> Mock {
        Mock {
            rows: vec![(vec![0, 1], vec![TINY, -1.0])],
        }
    }

    /// `Σ vals·x` at `POINT`, slacks valued at their row's activity.
    fn activity(m: &Mock, inds: &[i32], vals: &[f64]) -> f64 {
        inds.iter()
            .zip(vals)
            .map(|(&j, &v)| {
                let x = if (j as usize) < 2 {
                    POINT[j as usize]
                } else {
                    let (ri, rv) = m.row(j - 2);
                    ri.iter()
                        .zip(rv)
                        .map(|(&c, &w)| w * POINT[c as usize])
                        .sum()
                };
                v * x
            })
            .sum()
    }

    fn with_highs_drops<T>(on: bool, f: impl FnOnce() -> T) -> T {
        HIGHS_DROPS.with(|c| c.set(on));
        let r = f();
        HIGHS_DROPS.with(|c| c.set(false));
        r
    }

    /// The aggregation `-6e-11 eta - y - s = 0` read as `≤`, in both directions.
    fn aggregate(negate: bool) -> (f64, f64) {
        let m = mock();
        let mut agg = LpAggregator::new(&m);
        agg.add_row(&m, 0, 1.0);
        // Read the un-negated row first, as the tableau separator does, so the negated
        // read sees a sum already cleaned.
        let first = agg.current_aggregation(&m, false);
        let (inds, vals, rhs) = if negate {
            agg.current_aggregation(&m, true)
        } else {
            first
        };
        (activity(&m, &inds, &vals), rhs)
    }

    #[test]
    fn aggregation_keeps_a_point_highs_cuts_off() {
        // HiGHS: eta's entry is dropped with rhs 0, and the row then says `-y - s <= 0`,
        // i.e. `-s <= 0` at y = 0, while s = -0.0198 there.
        let (act, rhs) = with_highs_drops(true, || aggregate(false));
        assert!(
            act > rhs + 1e-3,
            "probe: HiGHS's drop must cut the point ({act} <= {rhs})"
        );
        let mut checked = 0;
        for negate in [false, true] {
            let (act, rhs) = aggregate(negate);
            assert!(act <= rhs + 1e-12, "negate={negate}: {act} > {rhs}");
            checked += 1;
        }
        assert_eq!(checked, 2);
    }

    /// `transform` then `untransform` of `-6e-11 eta - y <= -0.01` (valid at `POINT`:
    /// -0.0198 <= -0.01) is the identity in exact arithmetic.
    fn round_trip() -> (f64, f64) {
        let m = mock();
        let empty = |_: i32| Vec::new();
        let setup = TlSetup {
            col_value: &POINT,
            col_dual: &[0.0, 0.0],
            row_value: &[0.0],
            continuous_cols: &[0, 1],
            integral_cols: &[],
            vubs: &empty,
            vlbs: &empty,
        };
        let mut tl = TransformedLp::new(&m, &setup);
        let row = tl
            .transform(&m, 1e-9, vec![0, 1], vec![TINY, -1.0], -0.01, false, false)
            .expect("the row transforms");
        let (inds, vals, rhs) = tl
            .untransform(&m, &row.inds, &row.vals, row.rhs, false, 0.0, 0.0)
            .expect("the row untransforms");
        (activity(&m, &inds, &vals), rhs.to_f64())
    }

    #[test]
    fn untransform_keeps_a_point_highs_cuts_off() {
        // HiGHS: the round trip drops eta and returns `-y <= -0.01`, i.e. y >= 0.01.
        let (act, rhs) = with_highs_drops(true, round_trip);
        assert!(
            act > rhs + 1e-3,
            "probe: HiGHS's drop must cut the point ({act} <= {rhs})"
        );
        let (act, rhs) = round_trip();
        assert!(act <= rhs + 1e-12, "{act} > {rhs}");
    }
}

/// A continuous column whose box is narrower than `small_matrix_value` is substituted
/// by a bound and removed (`HighsTransformedLp::transform`). HiGHS substitutes
/// `min(lb, ub)` whatever the sign of the coefficient, which tightens the row when the
/// coefficient is negative: on #2156's ReLU model (coefficient -1003 on a column of
/// width 1.3e-10) the path separator then emitted `b_718 <= b_553` and twelve similar
/// cuts that removed verified-feasible points, and the root went certified
/// `infeasible`. Each test first runs HiGHS's semantics and asserts the violation, so a
/// probe that measures nothing fails (CLAUDE.md §6).
#[cfg(test)]
mod narrow_column_soundness {
    use super::*;

    /// Columns: 0 = c in [0, 1.3e-10] (continuous, narrower than 1e-9), 1 = y in
    /// [0, 10] (integer, so the transform keeps it). No model rows are needed.
    struct Mock;
    const LB: [f64; 2] = [0.0, 0.0];
    const UB: [f64; 2] = [1.3e-10, 10.0];
    /// Valid for `-1e5 c + 1e-5 y <= 0`: activity -1.3e-5 + 1e-5 = -3e-6. (The
    /// coefficient on `y` stays above feastol, which `untransform` would drop.)
    const POINT: [f64; 2] = [1.3e-10, 1.0];
    const Y_COEF: f64 = 1e-5;

    impl TlContext for Mock {
        fn num_cols(&self) -> usize {
            2
        }
        fn num_rows(&self) -> usize {
            0
        }
        fn feastol(&self) -> f64 {
            1e-6
        }
        fn small_matrix_value(&self) -> f64 {
            1e-9
        }
        fn col_lower(&self, col: i32) -> f64 {
            LB[col as usize]
        }
        fn col_upper(&self, col: i32) -> f64 {
            UB[col as usize]
        }
        fn slack_lower(&self, _row: i32) -> f64 {
            unreachable!()
        }
        fn slack_upper(&self, _row: i32) -> f64 {
            unreachable!()
        }
        fn is_col_integral(&self, col: i32) -> bool {
            col == 1
        }
        fn row(&self, _row: i32) -> (&[i32], &[f64]) {
            unreachable!()
        }
    }

    /// `transform` then `untransform` of `coef·c + 1e-5·y <= rhs`; returns the round-tripped
    /// row's slack at `POINT` (`rhs - activity`, negative = the point is cut off).
    fn slack_at_point(coef: f64, rhs: f64, highs: bool) -> f64 {
        HIGHS_DROPS.with(|c| c.set(highs));
        let m = Mock;
        let empty = |_: i32| Vec::new();
        let setup = TlSetup {
            col_value: &POINT,
            col_dual: &[0.0, 0.0],
            row_value: &[],
            continuous_cols: &[0],
            integral_cols: &[1],
            vubs: &empty,
            vlbs: &empty,
        };
        let mut tl = TransformedLp::new(&m, &setup);
        let row = tl
            .transform(&m, 1e-9, vec![0, 1], vec![coef, Y_COEF], rhs, false, false)
            .expect("the row transforms");
        let (inds, vals, rhs) = tl
            .untransform(&m, &row.inds, &row.vals, row.rhs, false, 0.0, 0.0)
            .expect("the row untransforms");
        HIGHS_DROPS.with(|c| c.set(false));
        assert!(!inds.contains(&0), "the narrow column is substituted out");
        let act: f64 = inds
            .iter()
            .zip(&vals)
            .map(|(&j, &v)| v * POINT[j as usize])
            .sum();
        rhs.to_f64() - act
    }

    #[test]
    fn narrow_column_with_negative_coefficient_keeps_a_feasible_point() {
        // HiGHS: c -> lb = 0 leaves `1e-5 y <= 0`, cutting off y = 1.
        let highs = slack_at_point(-1e5, 0.0, true);
        assert!(
            highs < -1e-8,
            "probe: HiGHS's substitution must cut the point ({highs})"
        );
        // Substituting c's upper bound keeps the row a relaxation: `1e-5 y <= 1.3e-5`.
        let ours = slack_at_point(-1e5, 0.0, false);
        assert!(ours >= -1e-15, "the point is cut off: slack {ours}");
    }

    #[test]
    fn narrow_column_with_positive_coefficient_is_unchanged() {
        // `1e5 c + 1e-5 y <= 3e-5` (activity 2.3e-5 at the point): at its lower bound
        // c contributes 0, a relaxation; HiGHS and this port agree here.
        let rhs = 3e-5;
        let (highs, ours) = (
            slack_at_point(1e5, rhs, true),
            slack_at_point(1e5, rhs, false),
        );
        assert_eq!(highs, ours);
        assert!(ours >= -1e-15, "{ours}");
    }
}
