//! Shrink a model to the one worth solving (#2892).
//!
//! discopt's root presolve finds what a reference solver's presolve finds one kernel at
//! a time, but nothing made the kernels feed each other on the *model*: bound
//! propagation fixed columns that the substitution pass did not see, so rows that had
//! become two-column equalities still looked longer, and rows the box implies stayed.
//! On MINLPLib gastrans582_cold17 (2186 columns, 250 integers, 3732 rows) the
//! substitution pass alone leaves 1300 columns and 2969 rows; SCIP's presolve leaves
//! 614 and 1036, and discopt finds a point on that model in seconds
//! (`docs/dev/performance-plan.md` section 236.2).
//!
//! One round:
//!
//! 1. **State** what a row says of one column as its bound, **propagate** the box to a
//!    fixed point (the probing worklist, whose refutations are confirmed against
//!    tolerance-relaxed rows) and store it in the model.
//! 2. **Drop** linear rows the stored box implies.
//! 3. **Merge** parallel linear rows: a dominated one goes, an opposite pair with one
//!    right-hand side becomes an equality.
//! 4. **Substitute** fixed columns and two-column equalities out
//!    ([`super::substitute`]), to a fixed point.
//! 5. When nothing above changes the model, **probe** the integer columns whose two
//!    values are consecutive: a refuted value fixes the column, and a column that is a
//!    point under either value is an affine image of the probed one, which goes in as an
//!    equality for step 4.
//!
//! Steps 2 to 4 and the equalities of step 5 read scalar columns only, as
//! [`super::substitute`] does; array blocks are propagated and left in place.
//!
//! ## Exactness
//!
//! Every step keeps the feasible set up to round-off. Propagation, the union of two
//! probes and the equalities of step 5 are implied by the rows and the box. Only after
//! the box is *stored* is a row that it implies dropped, so what the row said is still
//! in the model. A propagated bound of a continuous column is stored [`bound_margin`]
//! looser than found, and an implied row may be violated by [`ROW_MARGIN`] at a corner
//! of the box: both enlarge the feasible set, so a dual bound of the result is a
//! bound of the input. The bound that a row of one column states has no round-off of
//! propagation in it and is not loosened ([`state_bound_rows`]). Only the substitutions change the columns; they are the
//! postsolve chain, and a bound or row change needs no entry in it.
//!
//! An infeasible verdict stops the pass and is reported in [`ShrinkStats::infeasible`];
//! the caller decides what to do with it.
//!
//! ## Determinism
//!
//! Work limits are counts, except `deadline`. Rows and columns are visited in index
//! order.

use crate::clock::Instant;

use super::fbbt::{seed_block_interval, snap_integral_interval, Interval, FEAS_TOL};
use super::polynomial::try_polynomial;
use super::probe_worklist::{PropEnd, WorklistCtx};
use super::redundancy::detect_row_redundancy_with;
use super::substitute::{
    linear_row, multiaggregate_singletons, scalar_leaf_maps, substitute_to_fixpoint_with,
    SubstOptions, SubstitutionStats,
};
use crate::bnb::convex_solve::is_convex;
use crate::expr::{BinOp, ConstraintRepr, ConstraintSense, ExprId, ExprNode, ModelRepr, VarType};

/// Largest violation at a corner of the box with which a row still counts as implied.
/// Below the absolute feasibility tolerance (1e-6) whatever the row's scale.
const ROW_MARGIN: f64 = 1e-7;
/// A propagated bound beyond this stays out of the model. An open side gives no
/// McCormick row, a finite huge one gives a row with that number as a coefficient:
/// with 2147483897 stored on MINLPLib wager's products, bound tightening took 7.9 s
/// for the LPs it otherwise solves in 0.6 s, and the point was lost. Every value
/// tried from 1e4 to 1e9 avoided that.
const MAX_STORED_BOUND: f64 = 1e7;
/// Bounds at least this large are infinite (the LP layer's `INF` is 1e20).
const INF_BOUND: f64 = 1e19;
/// Re-queue threshold of the propagation, as in root probing.
const PROP_TOL: f64 = 1e-8;
/// Row visits per propagation of the whole model and per probe, in rows.
const BASE_VISITS_PER_ROW: usize = 10;
const PROBE_VISITS_PER_ROW: usize = 5;

/// Limits of [`shrink_model`].
#[derive(Clone, Copy, Debug)]
pub struct ShrinkOptions {
    /// Rounds of steps 1 to 4 (a probing round included).
    pub max_rounds: usize,
    /// Probing rounds; 0 turns step 5 off.
    pub max_probe_rounds: usize,
    /// Row visits all probes together may take, in rows of the input model.
    pub probe_visits_per_row: usize,
    /// Probing ends for good after this many probes in a row that fix nothing and
    /// find no image (SCIP's `propagating/probing/maxuseless`). On the 114 corpus
    /// models probing helps or slows down, 300 loses no reduction against no limit
    /// and 100 loses 720 columns.
    pub max_useless_probes: usize,
    /// No step starts after it, and propagation stops at it.
    pub deadline: Option<Instant>,
}

impl Default for ShrinkOptions {
    fn default() -> Self {
        Self {
            max_rounds: 20,
            max_probe_rounds: 5,
            probe_visits_per_row: 2000,
            max_useless_probes: 300,
            deadline: None,
        }
    }
}

/// What [`shrink_model`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShrinkStats {
    /// Rounds run.
    pub rounds: usize,
    /// Linear rows dropped because the box implies them.
    pub rows_implied: usize,
    /// Rows dropped for a parallel row.
    pub rows_parallel: usize,
    /// Opposite inequalities merged into an equality.
    pub equalities_merged: usize,
    /// Integer columns probed.
    pub probed: usize,
    /// Columns fixed by a refuted probe.
    pub probe_fixed: usize,
    /// Columns found to be an affine image of a probed one.
    pub probe_equivalences: usize,
    /// The rows and the box are contradictory.
    pub infeasible: bool,
}

/// `(history, chain, stats)`: the chain as in
/// [`super::substitute::substitute_to_fixpoint_with`], whose last model is the result.
pub fn shrink_model(
    model: &ModelRepr,
    opts: ShrinkOptions,
) -> (Vec<ModelRepr>, Vec<SubstitutionStats>, ShrinkStats) {
    let mut subst = SubstOptions {
        nonlinear_disjoint: true,
        bound_fixed: true,
        objective_range: true,
        ..SubstOptions::default()
    };
    let expired = || opts.deadline.is_some_and(|d| Instant::now() >= d);
    let mut stats = ShrinkStats::default();
    let mut history: Vec<ModelRepr> = Vec::new();
    let mut chain: Vec<SubstitutionStats> = Vec::new();
    let mut cur = model.clone();
    let mut probe_rounds = 0;
    let mut left = ProbeBudget {
        visits: opts.probe_visits_per_row * model.constraints.len().max(1),
        useless: opts.max_useless_probes,
    };
    while stats.rounds < opts.max_rounds && !expired() {
        stats.rounds += 1;
        state_bound_rows(&mut cur);
        let Some(boxed) = propagated_box(&cur, opts.deadline) else {
            stats.infeasible = true;
            break;
        };
        store_box(&mut cur, &boxed);
        let implied = drop_implied_rows(&mut cur);
        stats.rows_implied += implied;
        if expired() {
            break;
        }
        let (merged, red) = detect_row_redundancy_with(&cur, true);
        if red.constraints_removed > 0 {
            cur = merged;
            stats.rows_parallel += red.constraints_removed;
            stats.equalities_merged += red.equalities_merged;
        }
        let (mut models, sweeps) = substitute_to_fixpoint_with(&cur, 8, opts.deadline, subst);
        let changed = !sweeps.is_empty();
        if changed {
            cur = models.pop().expect("one model more than sweeps");
            history.append(&mut models);
            chain.extend(sweeps);
        }
        if changed || red.equalities_merged > 0 {
            continue;
        }
        if probe_rounds < opts.max_probe_rounds && !left.spent() && !expired() {
            probe_rounds += 1;
            match probe(&mut cur, &mut left, &opts, &mut stats) {
                Probed::Nothing => {}
                Probed::Changed => continue,
                Probed::Infeasible => {
                    stats.infeasible = true;
                    break;
                }
            }
        }
        // Nothing is left to do but what the end of the objective forbids, for which only a
        // search over boxes has a use.
        if !subst.objective_range || expired() || !box_is_no_help(&cur, opts.deadline) {
            break;
        }
        subst.objective_range = false;
    }
    // Postsolve reads the variable tables only.
    debug_assert_eq!(history.len(), chain.len());
    history.push(cur);
    (history, chain, stats)
}

/// Whether [`SubstOptions::objective_range`] keeps a column of `model` for nothing: its
/// relaxation is the same on every box, since it is linear or proven convex. On 55 runs of the
/// process models `rsyn*` and `syn*` of MINLPLib the kept columns took 16.4 nodes and not 13.2
/// (#3006).
fn box_is_no_help(model: &ModelRepr, deadline: Option<Instant>) -> bool {
    // First what costs least: is a column kept at all?
    if multiaggregate_singletons(model).1.variables_eliminated == 0 {
        return false;
    }
    let line = |body| try_polynomial(&model.arena, body).is_some_and(|p| p.max_total_degree() <= 1);
    let mut bodies = model.constraints.iter().map(|c| c.body);
    line(model.objective) && bodies.all(line) || is_convex(model, deadline)
}

/// How far a propagated bound `x` of a continuous column is loosened before it is
/// stored: well above the round-off of the propagation.
fn bound_margin(x: f64) -> f64 {
    1e-9 * (1.0 + x.abs())
}

/// Whether a continuous column's interval is one value: exactly, with no tolerance. Fixing
/// a column restricts the model, so no width is safe. At 1e9 a range of 16 units of
/// round-off is 3e-6 wide, and under an objective of slope 1e6 its midpoint was certified
/// 1.43 above the optimum.
fn is_point(iv: &Interval) -> bool {
    iv.lo == iv.hi
}

fn box_of(model: &ModelRepr) -> Vec<Interval> {
    model.variables.iter().map(seed_block_interval).collect()
}

/// The model's box propagated through its rows, or `None` when it is empty.
fn propagated_box(model: &ModelRepr, deadline: Option<Instant>) -> Option<Vec<Interval>> {
    let start = box_of(model);
    let mut out = start.clone();
    let mut ctx = WorklistCtx::new(model, 0, PROP_TOL);
    ctx.max_visits = BASE_VISITS_PER_ROW * ctx.n_rows() + 1024;
    let end = ctx.propagate_all_confirmed(&start, &mut out, deadline);
    let empty = end == PropEnd::Infeasible || out.iter().any(|b| b.is_empty_beyond(FEAS_TOL));
    (!empty).then_some(out)
}

/// The bound `(rhs - constant) / a` of a column, rounded up (`up`) or down where it is no
/// floating-point number.
fn stated_bound(rhs: f64, constant: f64, a: f64, up: bool) -> f64 {
    let d = rhs - constant;
    // The error of the difference (Knuth's TwoSum), and the remainder of the division.
    let part = d - rhs;
    let lost = (rhs - (d - part)) + (-constant - part);
    let v = d / a;
    if lost == 0.0 && (-v).mul_add(a, d) == 0.0 {
        v
    } else if up {
        v.next_up()
    } else {
        v.next_down()
    }
}

/// Take what an inequality in one continuous column says as the declared bound of that
/// column, exactly.
///
/// [`store_box`] would loosen it, and past a bound the model can have a pole: with
/// `1 / (c - x)` in it, `x <= c` keeps the term on one side of the pole, where it is convex,
/// and `x <= c + 1e-9` leaves it without an envelope. All 331 such columns of MINLPLib
/// routingdelay_bigm lost theirs (#3006).
fn state_bound_rows(model: &mut ModelRepr) {
    let (leaf_to_block, _, _) = scalar_leaf_maps(model);
    let mut found: Vec<(usize, bool, f64)> = Vec::new();
    for c in &model.constraints {
        let Some(row) = linear_row(model, c, &leaf_to_block) else {
            continue;
        };
        let (&[(j, a)], true) = (&row.terms[..], c.sense != ConstraintSense::Eq) else {
            continue;
        };
        let upper = (c.sense == ConstraintSense::Le) == (a > 0.0);
        let v = stated_bound(c.rhs, row.constant, a, upper);
        // As in `store_box`: a huge one is left to its row.
        if v.abs() <= MAX_STORED_BOUND {
            found.push((j, upper, v));
        }
    }
    for (j, upper, v) in found {
        let var = &mut model.variables[j];
        if var.var_type != VarType::Continuous || var.size != 1 {
            continue;
        }
        let (lo, hi) = match upper {
            true => (var.lb[0], var.ub[0].min(v)),
            false => (var.lb[0].max(v), var.ub[0]),
        };
        // Bounds that cross are for propagation to judge, with its tolerance.
        if lo <= hi {
            (var.lb[0], var.ub[0]) = (lo, hi);
        }
    }
}

/// Intersect the declared bounds with `boxed` (one interval per block).
fn store_box(model: &mut ModelRepr, boxed: &[Interval]) {
    for (v, b) in model.variables.iter_mut().zip(boxed) {
        let integer = v.var_type != VarType::Continuous;
        let mut iv = *b;
        if integer {
            iv = snap_integral_interval(iv);
        } else if !is_point(&iv) {
            // A point is stored as found: a margin would open it again.
            iv = Interval::new(iv.lo - bound_margin(iv.lo), iv.hi + bound_margin(iv.hi));
        }
        if iv.lo < iv.hi {
            if iv.lo.abs() > MAX_STORED_BOUND {
                iv.lo = f64::NEG_INFINITY;
            }
            if iv.hi.abs() > MAX_STORED_BOUND {
                iv.hi = f64::INFINITY;
            }
        }
        if iv.lo.is_nan() || iv.hi.is_nan() {
            continue;
        }
        for k in 0..v.lb.len().min(v.ub.len()) {
            // `+ 0.0` turns the `-0.0` of a rounded `-1e-9` into `0.0`.
            let lo = v.lb[k].max(iv.lo) + 0.0;
            let hi = v.ub[k].min(iv.hi) + 0.0;
            // Round-off can cross a point and a declared bound; keep the declared
            // side, and an empty box is for propagation to prove.
            if lo <= hi {
                v.lb[k] = lo;
                v.ub[k] = hi;
            }
        }
    }
}

/// Drop every linear row the declared box satisfies. Returns how many went.
fn drop_implied_rows(model: &mut ModelRepr) -> usize {
    let (leaf_to_block, _, _) = scalar_leaf_maps(model);
    let keep: Vec<bool> = model
        .constraints
        .iter()
        .map(|c| {
            let Some(row) = linear_row(model, c, &leaf_to_block) else {
                return true;
            };
            let (mut lo, mut hi) = (row.constant, row.constant);
            // What storing the bounds loosened added to the row's activity.
            let mut margin = 1e-9;
            for &(b, a) in &row.terms {
                let v = &model.variables[b];
                let (Some(&l), Some(&u)) = (v.lb.first(), v.ub.first()) else {
                    return true;
                };
                // Test the bound, never the product (CLAUDE.md, the 1e20 sentinel).
                let end = |x: f64| {
                    if x >= INF_BOUND {
                        f64::INFINITY
                    } else if x <= -INF_BOUND {
                        f64::NEG_INFINITY
                    } else {
                        x
                    }
                };
                let (l, u) = (end(l), end(u));
                // A range no wider than the margins storing it added: the row is what holds
                // the column in place, and the stored bounds are the looser statement.
                if l < u && u - l <= 4.0 * bound_margin(l.abs().max(u.abs())) {
                    return true;
                }
                lo += a * if a > 0.0 { l } else { u };
                hi += a * if a > 0.0 { u } else { l };
                margin += a.abs() * bound_margin(l.abs().max(u.abs()));
            }
            // An open side makes the margin infinite and the activity too.
            let tol = margin.min(ROW_MARGIN);
            let le = hi <= c.rhs + tol;
            let ge = lo >= c.rhs - tol;
            // A NaN activity compares false, so the row stays.
            !match c.sense {
                ConstraintSense::Le => le,
                ConstraintSense::Ge => ge,
                ConstraintSense::Eq => le && ge,
            }
        })
        .collect();
    let before = model.constraints.len();
    let mut it = keep.iter();
    model
        .constraints
        .retain(|_| *it.next().expect("one per row"));
    before - model.constraints.len()
}

/// What probing may still spend, over all rounds.
struct ProbeBudget {
    visits: usize,
    /// Useless probes in a row left.
    useless: usize,
}

impl ProbeBudget {
    fn spent(&self) -> bool {
        self.visits == 0 || self.useless == 0
    }
}

enum Probed {
    Nothing,
    Changed,
    Infeasible,
}

/// Probe every integer column whose box holds two consecutive values (step 5).
fn probe(
    model: &mut ModelRepr,
    left: &mut ProbeBudget,
    opts: &ShrinkOptions,
    stats: &mut ShrinkStats,
) -> Probed {
    let deadline = opts.deadline;
    let (_, block_to_leaf, aliased) = scalar_leaf_maps(model);
    let n = model.variables.len();
    let scalar: Vec<bool> = (0..n)
        .map(|i| {
            model.variables[i].size == 1 && block_to_leaf.contains_key(&i) && !aliased.contains(&i)
        })
        .collect();
    // The rows of the images read the variables themselves.
    let plain: Vec<bool> = (model.variables.iter().zip(&scalar))
        .map(|(v, &s)| s && v.shape.is_empty())
        .collect();
    let integer: Vec<bool> = model
        .variables
        .iter()
        .map(|v| v.var_type != VarType::Continuous)
        .collect();
    let base = box_of(model);
    let mut best = base.clone();
    // `(image, slope, value at the lower probe, probed column, its lower value)`
    let mut images: Vec<(usize, f64, f64, usize, f64)> = Vec::new();
    let mut is_image = vec![false; n];
    let mut fixed = 0usize;
    let mut ctx = WorklistCtx::new(model, 0, PROP_TOL);
    let cap = PROBE_VISITS_PER_ROW * ctx.n_rows() + 64;
    for j in 0..n {
        if !integer[j] || !scalar[j] || best[j].hi - best[j].lo != 1.0 {
            continue;
        }
        if left.spent() || deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        let (v0, v1) = (best[j].lo, best[j].hi);
        let mut sides: [Option<Vec<Interval>>; 2] = [None, None];
        for (side, value) in sides.iter_mut().zip([v0, v1]) {
            let mut start = best.clone();
            start[j] = Interval::point(value);
            let mut out = start.clone();
            ctx.max_visits = cap.min(left.visits);
            let seen = ctx.visits;
            let end = ctx.propagate_from_var_confirmed(&start, &mut out, j, deadline);
            left.visits = left.visits.saturating_sub((ctx.visits - seen) as usize);
            let empty =
                end == PropEnd::Infeasible || out.iter().any(|b| b.is_empty_beyond(FEAS_TOL));
            if !empty {
                *side = Some(out);
            }
        }
        stats.probed += 1;
        let found = fixed + images.len();
        match (&sides[0], &sides[1]) {
            (None, None) => return Probed::Infeasible,
            (Some(b), None) | (None, Some(b)) => {
                best.clone_from(b);
                fixed += 1;
            }
            (Some(b0), Some(b1)) => {
                for i in 0..n {
                    if i == j {
                        continue;
                    }
                    let point = |b: &Interval| {
                        if integer[i] {
                            let s = snap_integral_interval(*b);
                            (s.lo == s.hi).then_some(s.lo)
                        } else {
                            is_point(b).then_some(b.lo)
                        }
                    };
                    let open = !is_image[i] && !is_image[j] && best[i].hi > best[i].lo;
                    if plain[i] && plain[j] && open {
                        if let (Some(p0), Some(p1)) = (point(&b0[i]), point(&b1[i])) {
                            if p0 != p1 && p0.is_finite() && p1.is_finite() {
                                is_image[i] = true;
                                images.push((i, p1 - p0, p0, j, v0));
                            }
                        }
                    }
                    let union = Interval::new(b0[i].lo.min(b1[i].lo), b0[i].hi.max(b1[i].hi));
                    best[i] = best[i].intersect(&union);
                }
            }
        }
        left.useless = if fixed + images.len() > found {
            opts.max_useless_probes
        } else {
            left.useless - 1
        };
    }
    drop(ctx);
    let tightened = best.iter().zip(&base).any(|(a, b)| {
        a.lo > b.lo + PROP_TOL * (1.0 + b.lo.abs()) || a.hi < b.hi - PROP_TOL * (1.0 + b.hi.abs())
    });
    store_box(model, &best);
    for &(i, slope, p0, j, v0) in &images {
        add_image_row(
            model,
            &block_to_leaf[&i],
            &block_to_leaf[&j],
            slope,
            p0 - slope * v0,
        );
    }
    stats.probe_fixed += fixed;
    stats.probe_equivalences += images.len();
    if fixed > 0 || !images.is_empty() || tightened {
        Probed::Changed
    } else {
        Probed::Nothing
    }
}

/// Append the row `x_i - slope * x_j == offset`.
fn add_image_row(model: &mut ModelRepr, xi: &ExprId, xj: &ExprId, slope: f64, offset: f64) {
    let k = model.arena.add(ExprNode::Constant(slope));
    let scaled = model.arena.add(ExprNode::BinaryOp {
        op: BinOp::Mul,
        left: k,
        right: *xj,
    });
    let body = model.arena.add(ExprNode::BinaryOp {
        op: BinOp::Sub,
        left: *xi,
        right: scaled,
    });
    model.constraints.push(ConstraintRepr {
        body,
        sense: ConstraintSense::Eq,
        rhs: offset,
        name: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ExprArena, ObjectiveSense, VarInfo};
    use crate::presolve::postsolve_chain;

    struct Build {
        arena: ExprArena,
        vars: Vec<VarInfo>,
        leaves: Vec<ExprId>,
        rows: Vec<ConstraintRepr>,
    }

    impl Build {
        fn new() -> Self {
            Self {
                arena: ExprArena::new(),
                vars: Vec::new(),
                leaves: Vec::new(),
                rows: Vec::new(),
            }
        }
        fn var(&mut self, lb: f64, ub: f64, ty: VarType) -> usize {
            let i = self.vars.len();
            let name = format!("x{i}");
            self.leaves.push(self.arena.add(ExprNode::Variable {
                name: name.clone(),
                index: i,
                size: 1,
                shape: vec![],
            }));
            self.vars.push(VarInfo {
                name,
                var_type: ty,
                offset: i,
                size: 1,
                shape: vec![],
                lb: vec![lb],
                ub: vec![ub],
            });
            i
        }
        fn op(&mut self, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
            self.arena.add(ExprNode::BinaryOp { op, left, right })
        }
        /// `sum a_i x_i + sum b x_p x_q`
        fn expr(&mut self, lin: &[(usize, f64)], quad: &[(usize, usize, f64)]) -> ExprId {
            let mut acc = self.arena.add(ExprNode::Constant(0.0));
            for &(i, a) in lin {
                let k = self.arena.add(ExprNode::Constant(a));
                let t = self.op(BinOp::Mul, k, self.leaves[i]);
                acc = self.op(BinOp::Add, acc, t);
            }
            for &(p, q, b) in quad {
                let k = self.arena.add(ExprNode::Constant(b));
                let pq = self.op(BinOp::Mul, self.leaves[p], self.leaves[q]);
                let t = self.op(BinOp::Mul, k, pq);
                acc = self.op(BinOp::Add, acc, t);
            }
            acc
        }
        fn row(
            &mut self,
            lin: &[(usize, f64)],
            quad: &[(usize, usize, f64)],
            sense: ConstraintSense,
            rhs: f64,
        ) {
            let body = self.expr(lin, quad);
            self.rows.push(ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            });
        }
        fn done(mut self, lin: &[(usize, f64)], quad: &[(usize, usize, f64)]) -> ModelRepr {
            let objective = self.expr(lin, quad);
            ModelRepr {
                arena: self.arena,
                objective,
                objective_sense: ObjectiveSense::Minimize,
                constraints: self.rows,
                n_vars: self.vars.len(),
                variables: self.vars,
            }
        }
    }

    use ConstraintSense::{Eq, Ge, Le};

    fn bin(b: &mut Build) -> usize {
        b.var(0.0, 1.0, VarType::Binary)
    }

    fn feasible(m: &ModelRepr, x: &[f64]) -> bool {
        m.constraints.iter().all(|c| {
            let v = m.evaluate_expr(c.body, x);
            match c.sense {
                Le => v <= c.rhs + 1e-6,
                Ge => v >= c.rhs - 1e-6,
                Eq => (v - c.rhs).abs() <= 1e-6,
            }
        })
    }

    /// Every integer point of the box of `m` that its rows allow.
    fn points(m: &ModelRepr) -> Vec<Vec<f64>> {
        let mut out = vec![vec![]];
        for v in &m.variables {
            assert_ne!(v.var_type, VarType::Continuous);
            let mut next = Vec::new();
            for p in &out {
                let mut k = v.lb[0].ceil();
                while k <= v.ub[0] {
                    let mut q: Vec<f64> = p.clone();
                    q.push(k);
                    next.push(q);
                    k += 1.0;
                }
            }
            out = next;
        }
        out.retain(|x| feasible(m, x));
        out
    }

    fn sorted(mut v: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v
    }

    #[test]
    fn rows_the_box_implies_go_and_others_stay() {
        let mut b = Build::new();
        let x = b.var(0.0, 4.0, VarType::Continuous);
        let y = b.var(0.0, 4.0, VarType::Continuous);
        b.row(&[(x, 1.0), (y, 1.0)], &[], Le, 8.0); // implied
        b.row(&[(x, 1.0), (y, 1.0)], &[(x, y, 1.0)], Le, 7.0); // nonlinear: kept
        b.row(&[(x, 1.0), (y, 2.0)], &[], Le, 9.0); // cuts the corner
        let m = b.done(&[(x, -1.0)], &[]);
        let (models, chain, st) = shrink_model(&m, ShrinkOptions::default());
        assert!(chain.is_empty());
        assert_eq!(st.rows_implied, 1);
        assert_eq!(models.last().unwrap().constraints.len(), 2);
    }

    /// A row in one column states its bound without the margin of a propagated one. With the
    /// margin, `x <= 4` reached past the pole of a term `1 / (4 - x)` (#3006).
    #[test]
    fn a_bound_that_a_row_states_is_stored_as_stated_3006() {
        let mut b = Build::new();
        let free = |b: &mut Build| b.var(f64::NEG_INFINITY, f64::INFINITY, VarType::Continuous);
        let (x, y, z) = (free(&mut b), free(&mut b), free(&mut b));
        b.row(&[(x, 2.0)], &[], Le, 8.0);
        b.row(&[(x, -1.0)], &[], Le, -1.0);
        b.row(&[(y, -3.0)], &[], Ge, -1.0); // y <= 1/3, which is no floating-point number
        b.row(&[(y, 1.0)], &[], Ge, 0.1);
        b.row(&[(x, 1.0), (z, 1.0)], &[], Le, 7.0); // z <= 6, by propagation
        b.row(&[(z, 1.0)], &[], Ge, 0.0);
        b.row(&[(x, 1.0)], &[(x, y, 1.0), (y, z, 1.0)], Le, 9.0);
        let m = b.done(&[(x, -1.0), (z, -1.0)], &[(x, z, 1.0)]);
        let (models, chain, st) = shrink_model(&m, ShrinkOptions::default());
        assert!(chain.is_empty() && !st.infeasible);
        let v = &models.last().unwrap().variables;
        assert_eq!((v[x].lb[0], v[x].ub[0]), (1.0, 4.0));
        assert_eq!((v[y].lb[0], v[z].lb[0]), (0.1, 0.0));
        // The least number that is not below 1/3: `3 y <= 1` holds at the one before it.
        let third = v[y].ub[0];
        assert!(third * 3.0 - 1.0 >= 0.0 && third.next_down().mul_add(3.0, -1.0) < 0.0);
        assert!(
            v[z].ub[0] > 6.0 && v[z].ub[0] < 6.0 + 1e-7,
            "{}",
            v[z].ub[0]
        );
        assert_eq!(st.rows_implied, 5);
    }

    #[test]
    fn a_stated_bound_is_rounded_outward_only_where_it_must_be() {
        assert_eq!(stated_bound(0.0, -1443.0, 1.0, true), 1443.0);
        assert_eq!(stated_bound(8.0, 2.0, -2.0, false), -3.0);
        let (down, up) = (
            stated_bound(1.0, 0.0, 3.0, false),
            stated_bound(1.0, 0.0, 3.0, true),
        );
        assert!(down.mul_add(3.0, -1.0) < 0.0 && up.mul_add(3.0, -1.0) > 0.0);
        // `9e15 - 1` keeps the 1, `1e17 - 1` loses it.
        assert_eq!(stated_bound(9e15, 1.0, 1.0, true), 8_999_999_999_999_999.0);
        assert!(stated_bound(1e17, 1.0, 1.0, false) < 1e17);
        // The bound of `a x + k <= b` cuts off no number that satisfies the row, and the end
        // of the row is no further than two numbers away. A fused `v a - d` has the sign of
        // the exact one.
        let mut state = 3006_u64;
        let mut whole = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n) as f64
        };
        let mut exact = 0;
        for _ in 0..2000 {
            let (a, k, b) = (1.0 + whole(12), whole(999) - 500.0, whole(999) - 500.0);
            let (up, down) = (stated_bound(b, k, a, true), stated_bound(b, k, a, false));
            assert!(up.mul_add(a, k - b) >= 0.0 && down.mul_add(a, k - b) <= 0.0);
            let near = |v: f64| {
                v.next_down().next_down() < (b - k) / a && (b - k) / a < v.next_up().next_up()
            };
            assert!(near(up) && near(down), "{a} x + {k} <= {b}");
            assert_eq!(
                up == down,
                (b - k) % a == 0.0 || up.mul_add(a, k - b) == 0.0
            );
            exact += usize::from(up == down);
        }
        assert!((400..1600).contains(&exact), "{exact}");
    }

    #[test]
    fn a_row_on_an_unbounded_column_is_not_implied() {
        let mut b = Build::new();
        let x = b.var(0.0, 1e20, VarType::Continuous);
        let y = b.var(0.0, 1.0, VarType::Continuous);
        // The product 1e-19 * 1e20 is an ordinary 10: only the bound says infinite.
        b.row(&[(x, 1e-19), (y, 1.0)], &[(x, y, 1.0)], Le, 50.0);
        b.row(&[(x, 1e-19), (y, 1.0)], &[], Le, 50.0);
        let mut m = b.done(&[(x, -1.0)], &[]);
        assert_eq!(drop_implied_rows(&mut m), 0);
    }

    #[test]
    fn opposite_inequalities_make_an_equality_that_aggregates() {
        let mut b = Build::new();
        let (p, q, r) = (bin(&mut b), bin(&mut b), bin(&mut b));
        b.row(&[(p, 1.0), (q, -1.0)], &[], Le, 0.0);
        b.row(&[(p, 1.0), (q, -1.0)], &[], Ge, 0.0);
        b.row(&[(p, 1.0), (q, 1.0), (r, 1.0)], &[], Le, 2.0);
        let m = b.done(&[(p, -1.0), (q, -1.0), (r, -1.5)], &[]);
        let opts = ShrinkOptions {
            max_probe_rounds: 0,
            ..ShrinkOptions::default()
        };
        let (models, chain, st) = shrink_model(&m, opts);
        assert_eq!(st.equalities_merged, 1);
        assert_eq!(models.last().unwrap().n_vars, 2);
        assert_eq!(chain.len(), models.len() - 1);
    }

    #[test]
    fn probing_finds_a_complement_no_single_row_states() {
        // p + q + s <= 1 <= p + q - s: s = 1 is refuted, which leaves q = 1 - p.
        let mut b = Build::new();
        let (p, q, s) = (bin(&mut b), bin(&mut b), bin(&mut b));
        b.row(&[(p, 1.0), (q, 1.0), (s, 1.0)], &[], Le, 1.0);
        b.row(&[(p, 1.0), (q, 1.0), (s, -1.0)], &[], Ge, 1.0);
        let m = b.done(&[(p, 1.0), (q, 2.0)], &[]);
        let (models, chain, st) = shrink_model(&m, ShrinkOptions::default());
        assert!(st.probe_fixed + st.probe_equivalences > 0, "{st:?}");
        let last = models.last().unwrap();
        assert_eq!(last.n_vars, 1);
        let lifted: Vec<Vec<f64>> = points(last)
            .iter()
            .map(|x| postsolve_chain(&models, &chain, x).unwrap())
            .collect();
        assert_eq!(sorted(lifted), sorted(points(&m)));
    }

    #[test]
    fn useless_probes_end_the_probing() {
        let mut b = Build::new();
        let x: Vec<usize> = (0..12).map(|_| bin(&mut b)).collect();
        for w in x.windows(3) {
            b.row(&[(w[0], 1.0), (w[1], 1.0), (w[2], 1.0)], &[], Le, 2.0);
        }
        let m = b.done(&[(x[0], -1.0)], &[]);
        let run = |max_useless_probes| {
            let opts = ShrinkOptions {
                max_useless_probes,
                ..ShrinkOptions::default()
            };
            shrink_model(&m, opts).2.probed
        };
        assert_eq!(run(5), 5);
        assert_eq!(run(300), 12);
    }

    /// `x = m n` with `x` nonlinear is applied only for a moderate `m`.
    #[test]
    fn a_nonlinear_column_is_not_rescaled_by_much() {
        for (m, gone) in [(0.5, true), (1e-5, false), (1e5, false)] {
            let mut b = Build::new();
            let x = b.var(0.0, 4.0, VarType::Continuous);
            let w = b.var(0.0, 3.0, VarType::Continuous);
            let n = b.var(0.0, 4.0 / m, VarType::Continuous);
            b.row(&[(x, 1.0), (n, -m)], &[], Eq, 0.0);
            b.row(&[(w, 1.0)], &[(x, w, 1.0)], Le, 5.0);
            b.row(&[(n, 1.0)], &[(n, w, 1.0)], Le, 5.0 / m);
            let model = b.done(&[(w, -1.0), (x, -1.0)], &[]);
            let (_, chain, _) = shrink_model(&model, ShrinkOptions::default());
            assert_eq!(!chain.is_empty(), gone, "factor {m}");
        }
    }

    /// `0.1 x >= 0.3` puts `x` within round-off of its upper bound, which is not a point.
    /// The stored bounds are 1e-9 looser than the row, so the row stays.
    #[test]
    fn a_row_that_holds_a_column_in_a_tiny_range_stays() {
        let mut b = Build::new();
        let x = b.var(0.0, 3.0 * (1.0 + 4.0 * f64::EPSILON), VarType::Continuous);
        let w = b.var(0.0, 1.0, VarType::Continuous);
        b.row(&[(x, 0.1)], &[], Ge, 0.3);
        b.row(&[(w, 1.0)], &[], Le, 2.0);
        let m = b.done(&[(x, 1.0), (w, 1.0)], &[(x, w, 1.0)]);
        let (models, chain, st) = shrink_model(&m, ShrinkOptions::default());
        assert!(chain.is_empty());
        let last = models.last().unwrap();
        assert!(last.variables[0].lb[0] > 2.9 && last.variables[0].lb[0] < last.variables[0].ub[0]);
        assert_eq!((st.rows_implied, last.constraints.len()), (1, 1));
    }

    /// Neither a wide range at a large value nor a tiny range at zero is a point.
    #[test]
    fn a_narrow_range_is_not_a_fixed_column() {
        for (lo, hi) in [
            (1.03885e12, 1.03885e12 + 1.0),
            (1e9, 1e9 + 3e-6),
            (1.0, 1.0 + f64::EPSILON),
            (0.0, 1e-300),
            (5.0, 5.0 + 1e-12),
        ] {
            let mut b = Build::new();
            let x = b.var(lo, hi, VarType::Continuous);
            let w = b.var(0.0, 1.0, VarType::Continuous);
            b.row(&[(w, 1.0)], &[(x, w, 1e-14)], Le, 0.9);
            let m = b.done(&[(x, 1.0)], &[]);
            let (models, chain, _) = shrink_model(&m, ShrinkOptions::default());
            let v = &models.last().unwrap().variables[0];
            assert!(chain.is_empty(), "[{lo}, {hi}] was fixed");
            assert_eq!((v.lb[0], v.ub[0]), (lo, hi));
        }
    }

    /// A row violated by more than the feasibility tolerance stays, however large its
    /// right-hand side.
    #[test]
    fn a_large_right_hand_side_does_not_excuse_a_violation() {
        let mut b = Build::new();
        let x = b.var(0.0, 1e9 + 1.0, VarType::Continuous);
        b.row(&[(x, 1.0)], &[], Le, 1e9);
        let mut m = b.done(&[(x, -1.0)], &[]);
        assert_eq!(drop_implied_rows(&mut m), 0);
    }

    #[test]
    fn a_contradiction_is_reported() {
        let mut b = Build::new();
        let (p, q) = (bin(&mut b), bin(&mut b));
        b.row(&[(p, 1.0), (q, 1.0)], &[], Ge, 1.0);
        b.row(&[(p, 1.0), (q, 1.0)], &[(p, q, -2.0)], Le, 0.5);
        b.row(&[(p, 1.0), (q, -1.0)], &[], Eq, 0.0);
        b.row(&[(p, 1.0), (q, 1.0)], &[], Le, 1.0);
        let m = b.done(&[(p, 1.0)], &[]);
        assert!(points(&m).is_empty());
        let (_, _, st) = shrink_model(&m, ShrinkOptions::default());
        assert!(st.infeasible);
    }

    #[test]
    fn a_passed_deadline_returns_the_input() {
        let mut b = Build::new();
        let (p, q) = (bin(&mut b), bin(&mut b));
        b.row(&[(p, 1.0), (q, -1.0)], &[], Eq, 0.0);
        let m = b.done(&[(p, 1.0)], &[]);
        let opts = ShrinkOptions {
            deadline: Some(Instant::now()),
            ..ShrinkOptions::default()
        };
        let (models, chain, st) = shrink_model(&m, opts);
        assert!(chain.is_empty() && st == ShrinkStats::default());
        assert_eq!(models[0].constraints.len(), 1);
    }

    /// A column inside a nonlinear term is mapped onto another only where the two
    /// share no row.
    #[test]
    fn a_nonlinear_column_is_aggregated_only_onto_a_column_it_never_meets() {
        for (meets, left) in [(false, 2), (true, 3)] {
            let mut b = Build::new();
            let x = b.var(-3.0, 3.0, VarType::Continuous);
            let y = b.var(-9.0, 9.0, VarType::Continuous);
            let z = b.var(-3.0, 3.0, VarType::Continuous);
            b.row(&[(x, 1.0), (y, -0.5)], &[], Eq, 0.25);
            // x*x holds x nonlinearly; y joins that row or a separate one.
            let other = if meets { y } else { z };
            b.row(&[(other, 1.0)], &[(x, x, 1.0)], Le, 4.0);
            b.row(&[(y, 1.0), (z, 1.0)], &[(y, y, 1.0)], Le, 5.0);
            let m = b.done(&[(z, 1.0)], &[(x, z, 1.0)]);
            let (models, _, _) = shrink_model(&m, ShrinkOptions::default());
            assert_eq!(models.last().unwrap().n_vars, left, "meets = {meets}");
        }
    }

    #[test]
    fn a_huge_propagated_bound_is_not_stored_and_its_row_stays() {
        let mut b = Build::new();
        let x = b.var(0.0, 2147483647.0, VarType::Integer);
        let y = b.var(0.0, 1e20, VarType::Integer);
        let z = b.var(0.0, 1e20, VarType::Integer);
        let big = 2147483647.0;
        b.row(&[(y, 1.0), (x, -1.0)], &[(x, x, 0.0)], Le, 0.0);
        b.row(&[(y, 1.0), (x, -1.0)], &[], Le, 50.0); // y <= 2147483697
        b.row(&[(z, 1.0), (x, 1.0)], &[], Le, 90.0); // z <= 90, x <= 90
        let mut m = b.done(&[(y, -1.0)], &[]);
        let boxed = [
            Interval::new(0.0, big),
            Interval::new(0.0, big + 50.0),
            Interval::new(0.0, 90.0),
        ];
        store_box(&mut m, &boxed);
        assert_eq!(m.variables[x].ub[0], big, "a declared bound is kept");
        assert_eq!(m.variables[y].ub[0], 1e20);
        assert_eq!(m.variables[z].ub[0], 90.0);
        assert_eq!(drop_implied_rows(&mut m), 0);
    }

    /// Of a pair, the column that is linear everywhere goes, whichever comes first.
    #[test]
    fn a_linear_column_goes_before_a_nonlinear_one() {
        for flip in [false, true] {
            let mut b = Build::new();
            let p = b.var(0.0, 500.0, VarType::Integer);
            let q = b.var(0.0, 500.0, VarType::Integer);
            let w = bin(&mut b);
            let (z, x) = if flip { (q, p) } else { (p, q) };
            b.row(&[(z, 1.0), (x, -1.0)], &[], Eq, 150.0);
            b.row(&[(x, 1.0)], &[(z, w, 1.0)], Le, 400.0);
            let m = b.done(&[(z, 1.0), (w, -9.0)], &[]);
            let (models, _, _) = shrink_model(&m, ShrinkOptions::default());
            let names: Vec<_> = models
                .last()
                .unwrap()
                .variables
                .iter()
                .map(|v| &v.name)
                .collect();
            assert_eq!(names, [&m.variables[z].name, &m.variables[w].name]);
        }
    }

    /// On random integer models the shrunk model has exactly the input's feasible
    /// points, under the lift, with the same objective.
    #[test]
    fn random_models_keep_exactly_their_feasible_points() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (mut shrunk, mut probed, mut feasible_models, mut refuted) = (0, 0, 0, 0);
        for _ in 0..600 {
            let mut b = Build::new();
            let n = 6;
            for _ in 0..n {
                if next(4) == 0 {
                    let lo = next(3) as f64 - 1.0;
                    b.var(lo, lo + 1.0 + next(2) as f64, VarType::Integer);
                } else {
                    bin(&mut b);
                }
            }
            for _ in 0..3 + next(5) {
                let mut lin: Vec<(usize, f64)> = Vec::new();
                for i in 0..n {
                    if next(5) < 2 {
                        lin.push((i, [-2.0, -1.0, 1.0, 1.0, 2.0][next(5) as usize]));
                    }
                }
                if lin.is_empty() {
                    continue;
                }
                let quad = if next(4) == 0 {
                    vec![(next(n as u64) as usize, next(n as u64) as usize, 1.0)]
                } else {
                    vec![]
                };
                let sense = [Le, Le, Ge, Eq][next(4) as usize];
                b.row(
                    &lin,
                    &quad,
                    sense,
                    if sense == Ge {
                        next(3) as f64 - 1.0
                    } else {
                        next(4) as f64
                    },
                );
            }
            let obj: Vec<(usize, f64)> = (0..n).map(|i| (i, next(7) as f64 - 3.0)).collect();
            let m = b.done(&obj, &[(0, 1, 1.0)]);
            let want = points(&m);
            let (models, chain, st) = shrink_model(&m, ShrinkOptions::default());
            if st.infeasible {
                assert!(want.is_empty(), "refuted a feasible model");
                refuted += 1;
                continue;
            }
            let last = models.last().unwrap();
            let mut got = Vec::new();
            for x in points(last) {
                let y = postsolve_chain(&models, &chain, &x).unwrap();
                assert!((last.evaluate_objective(&x) - m.evaluate_objective(&y)).abs() < 1e-9);
                got.push(y);
            }
            assert_eq!(sorted(got), sorted(want.clone()));
            shrunk += usize::from(last.n_vars < m.n_vars);
            probed += usize::from(st.probe_fixed + st.probe_equivalences > 0);
            feasible_models += usize::from(!want.is_empty());
        }
        // The generator must exercise what the test is about.
        assert!(
            shrunk > 200 && probed > 30 && feasible_models > 200 && refuted > 10,
            "shrunk {shrunk}, probed {probed}, feasible {feasible_models}, refuted {refuted}"
        );
    }
}
