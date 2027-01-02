//! Solve a convex MINLP with a MILP and tangent cuts (#2610).
//!
//! The method is single-tree LP/NLP branch and bound (Quesada & Grossmann 1992), the
//! `lp_nlp_bb` route of `Model.solve()`. A model [`ConvexModel`] proves convex becomes a
//! MILP over its linear rows and tangents of its nonlinear terms. Where the MILP finds an
//! integer point that the model rejects, the point is cut off, and the NLP with those
//! integers fixed gives a feasible point and the tangents that settle the assignment.
//! Fractional nodes are cut too.
//!
//! Every tangent holds on the whole box, so the MILP's bound is a bound for the model
//! whatever the NLP solver returns, and every point is judged by [`PointCheck`].

use crate::bnb::convex_finish::Standing;
use crate::bnb::convex_model::{ConvexModel, LinearRow, Proof, Scratch, Tangent};
use crate::bnb::hull_cuts::{HullRow, Hulls};
use crate::bnb::milp_driver::{
    solve_milp_node_hooked, HookedNode, MilpDebugControl, MilpDebugHook, MilpDebugState,
    MilpDecert, MilpLazyHook, MilpLazyVerdict, MilpNodeHook, MilpNodeVerdict, MilpOptions,
    MilpStatus,
};
use crate::bnb::mode_cuts::Modes;
use crate::bnb::point_check::PointCheck;
use crate::bnb::spatial_build::{BuildRefusal, RefusalKind};
use crate::bnb::spatial_solve::{
    box_centre, check_nesting, root_box, Extra, Judged, LocalSearch, LocalSolver, Monitor, Points,
    Solution, SolveMethod, SolveOptions, SolveStatus,
};
use crate::bnb::support_cuts::supports;
use crate::caller_cuts::{self, Asking};
use crate::clock::Instant;
use crate::debug::{self, within};
use crate::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprNode, ModelRepr, ObjectiveSense, VarType,
};
use crate::lp::gomory::GomoryCut;
use crate::lp::simplex::sparse::SparseCols;
use crate::lp::simplex::SimplexOptions;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// "No bound" in the LP layer.
pub(super) const INF: f64 = 1e20;
/// Tangent rounds on the LP relaxation before the tree, and their share of the time.
const ROOT_ROUNDS: usize = 50;
const ROOT_SHARE: f64 = 0.1;
/// The share of the time that is left for the tangents of [`supports`].
const SUPPORT_SHARE: f64 = 0.05;
/// Rows of the hulls end after this many rounds of them that raised the relaxation's value
/// by less than this (relative): the model implies them already (§261).
const HULL_IDLE: usize = 2;
const HULL_GAIN: f64 = 1e-3;
/// Tangent rounds per fractional node, and their cap for the whole tree (#1141).
const NODE_ROUNDS: usize = 2;
const NODE_CUTS: usize = 500;
const NODE_CUTS_PER_ATOM: usize = 8;
/// A term may exceed its column by this much (relative) at an integer point before it is
/// cut, and at a fractional one. The second is relative to the term's own size: one of
/// 0.03 needs tangents finer than 1e-4 (portfol_roundlot's bound stood 5e-6 below its
/// optimum for 80,000 nodes).
pub(super) const VIOLATION: f64 = 1e-7;
const NODE_VIOLATION: f64 = 1e-4;
const NODE_LEAST: f64 = 1e-6;
/// The first search for a point starts after `HUNT_AFTER`: a model solved by then needs
/// none. Each takes as long as the search has run, at least `HUNT_LEAST` and at most
/// `HUNT_SHARE` of the time that is left, and the next waits half as long.
const HUNT_AFTER: Duration = Duration::from_millis(500);
const HUNT_LEAST: Duration = Duration::from_secs(2);
const HUNT_SHARE: f64 = 0.4;
/// Tangents that describe a term of one variable in such a search.
const OUTLINE: usize = 8;
/// Share of the time for searches near the best point, which each one that finds nothing
/// better halves, and the nodes of one. On 12 models open after 10 s, run once each, 0.3
/// gave the better point on 6 and 0.1 on 1 (slay08h).
const NEAR_SHARE: f64 = 0.3;
const NEAR_NODES: usize = 500;
const STACK: usize = 64 << 20;
/// Wall-clock cap of one NLP.
const NLP_MAX: Duration = Duration::from_secs(10);
/// Where a term has no finite slope, the tangent is taken this far towards a point
/// where it has one.
const INWARD: [f64; 5] = [1e-6, 1e-4, 1e-2, 0.1, 0.5];

/// Whether [`solve_convex`] takes `model`, without and with the methods of `extra`.
pub fn is_convex(model: &ModelRepr, deadline: Option<Instant>) -> bool {
    is_convex_with(model, Extra::default(), deadline)
}

/// See [`is_convex`].
pub fn is_convex_with(model: &ModelRepr, extra: Extra, deadline: Option<Instant>) -> bool {
    matches!(prove_convex_with(model, extra, deadline), Ok(Some(_)))
}

/// Whether the proof of convexity reads `model` and does not find it convex.
pub fn is_open(model: &ModelRepr, extra: Extra, deadline: Option<Instant>) -> bool {
    matches!(prove_convex_with(model, extra, deadline), Ok(None))
}

/// Whether bound propagation alone proves that `model` has no point.
pub fn is_empty(model: &ModelRepr, deadline: Option<Instant>) -> bool {
    root_box(model, deadline).is_none()
}

/// Solve `model` if it is proven convex; `Ok(None)` if it is not, or if it is linear.
///
/// The statuses mean what they mean for [`crate::bnb::spatial_solve::solve_spatial_with`];
/// `Unresolved` leaves the model to another method, with a valid bound.
pub fn solve_convex<'a>(
    model: &'a ModelRepr,
    opts: &SolveOptions,
    local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
) -> Result<Option<Solution>, BuildRefusal> {
    let deadline = opts.time_limit.and_then(|t| Instant::now().checked_add(t));
    match prove_convex_with(model, opts.extra, deadline)? {
        Some(proven) => proven.solve(opts, local, deadline).map(Some),
        None => Ok(None),
    }
}

/// The objective of a model, proven convex in its sense on a box (its negative, where it is
/// maximised).
pub struct ConvexBody(ConvexModel);

/// `weight * (constant + slopes x)`, by column.
pub type Slope = (f64, Vec<(usize, f64)>, f64);

impl ConvexBody {
    /// `None` when it is not proven convex over `lo..hi`, or when it is linear.
    pub fn prove(
        model: &ModelRepr,
        lo: &[f64],
        hi: &[f64],
        deadline: Option<Instant>,
    ) -> Result<Option<Self>, BuildRefusal> {
        Ok(ConvexModel::prove(model, lo, hi, Proof::default(), deadline)?.map(ConvexBody))
    }

    /// Parts whose sum is an affine function that nowhere on the box exceeds the body and
    /// touches it at `x`. `None` where that has no finite slope.
    pub fn below(&self, x: &[f64]) -> Option<Vec<Slope>> {
        let m = &self.0;
        let mut w = Scratch::default();
        let mut out = vec![(1.0, Vec::new(), m.offset)];
        for &(j, c) in &m.cost {
            if j < m.n_vars {
                out[0].1.push((j, c));
            } else {
                let t = m.tangent(j - m.n_vars, x, &mut w)?;
                out.push((c, t.slopes, t.constant));
            }
        }
        Some(out)
    }
}

/// How far past its value, relative, the objective of a point is allowed when only better
/// points matter: more than the evaluation of either rounds off.
const CUTOFF_SLACK: f64 = 1e-9;

/// A multiplier this small beside the largest is taken for that of a slack row.
const MULTIPLIER_NOISE: f64 = 1e-9;

/// How far from a point [`level_box`] looks for a side of an open column, relative to its value
/// there. `exp` is 0 or infinite a thousand away, and `log(exp(x) + exp(y))` has no range then.
const LEVEL_WIDTHS: [f64; 5] = [10.0, 100.0, 1e3, 1e6, 1e9];
/// Tries at each: one that finds no side for some columns is repeated without those.
const LEVEL_TRIES: usize = 4;
/// More than the evaluation of a row is off, relative.
const LEVEL_SLACK: f64 = 1e-7;

/// A nonlinear model proven convex on its root box.
pub struct ProvenConvex<'a> {
    model: &'a ModelRepr,
    how: Proof,
    lo: Vec<f64>,
    hi: Vec<f64>,
    convex: ConvexModel,
}

/// `DISCOPT_LEVEL_BOX` (default ON, `=0` opts out): the search of a convex model with a free
/// column in an atom gets the box that [`level_box`] finds. Without it such a model has no
/// tangent with a rounded slope. Measured in `docs/dev/performance-plan.md`, section 279.
fn level_box_enabled() -> bool {
    match std::env::var("DISCOPT_LEVEL_BOX") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

/// `model` with a row for the points that are no worse than `value`.
fn no_worse(model: &ModelRepr, value: f64) -> ModelRepr {
    let slack = CUTOFF_SLACK * value.abs().max(1.0);
    let (sense, rhs) = match model.objective_sense {
        ObjectiveSense::Minimize => (ConstraintSense::Le, value + slack),
        ObjectiveSense::Maximize => (ConstraintSense::Ge, value - slack),
    };
    let mut out = model.clone();
    out.constraints.push(ConstraintRepr {
        body: model.objective,
        sense,
        rhs,
        name: None,
    });
    out
}

/// A box of the points of `model` that are no worse than `value`, with fewer open sides than
/// `lo..hi`, on which it is proven convex [`ConvexModel::as_given`]. `p` is one of its points.
/// `None` where no side is found.
///
/// Propagation bounds a column by what it has for the others, and by what it has for the
/// column itself: `0.3 (x - y)^2 - 0.5 x <= 1` says something of `x` only where `x` has a side
/// to begin with. So sides are put up around `p`. The points no worse than `p` that miss no row
/// by more than it does are a convex set, and `p` is one of them. If propagation leaves none of
/// them on the sides put up, then there is none beyond: the segment from there to `p` is in the
/// set and crosses one of the sides.
///
/// A column that has no side costs more than a wide box. A tangent over it holds only if its
/// slope is exact, and one that is rounded is no cut at all.
fn level_box(
    model: &ModelRepr,
    (lo, hi): (&[f64], &[f64]),
    p: &[f64],
    value: f64,
    deadline: Option<Instant>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let sides = |lo: &[f64], hi: &[f64]| -> Vec<(usize, bool)> {
        (0..lo.len())
            .flat_map(|j| [(lo[j] <= -INF, (j, true)), (hi[j] >= INF, (j, false))])
            .filter_map(|(open, side)| open.then_some(side))
            .collect()
    };
    let open = sides(lo, hi).len();
    if open == 0 || p.len() != lo.len() {
        return None;
    }
    let boxed: Vec<f64> = (p.iter().zip(lo.iter().zip(hi)))
        .map(|(v, (&l, &u))| v.max(l).min(u))
        .collect();
    let p = PointCheck::new(model).ok()?.check(&boxed).ok()?;
    if (p.x.iter().zip(lo.iter().zip(hi))).any(|(v, (l, u))| v < l || v > u) {
        return None;
    }
    let value = match model.objective_sense {
        ObjectiveSense::Minimize => value.max(p.objective),
        ObjectiveSense::Maximize => value.min(p.objective),
    };
    let mut near = no_worse(model, value);
    let mut below = Vec::new();
    for c in &mut near.constraints {
        let miss = 2.0 * p.excess + LEVEL_SLACK * c.rhs.abs().max(1.0);
        if c.sense == ConstraintSense::Eq {
            below.push(ConstraintRepr {
                sense: ConstraintSense::Ge,
                rhs: c.rhs - miss,
                ..c.clone()
            });
            c.sense = ConstraintSense::Le;
        }
        c.rhs += match c.sense {
            ConstraintSense::Ge => -miss,
            _ => miss,
        };
    }
    near.constraints.extend(below);
    // The integers alone are no convex set.
    let mut whole = vec![false; lo.len()];
    for v in &mut near.variables {
        whole[v.offset..v.offset + v.size].fill(v.var_type != VarType::Continuous);
        v.var_type = VarType::Continuous;
    }
    let (mut lo, mut hi) = (lo.to_vec(), hi.to_vec());
    for width in LEVEL_WIDTHS {
        let far = |j: usize| width * p.x[j].abs().max(1.0);
        let mut put = sides(&lo, &hi);
        for _ in 0..LEVEL_TRIES {
            if put.is_empty() {
                break;
            }
            let (mut l, mut u) = (lo.clone(), hi.clone());
            for &(j, lower) in &put {
                match lower {
                    true => l[j] = p.x[j] - far(j),
                    false => u[j] = p.x[j] + far(j),
                }
            }
            for v in &mut near.variables {
                v.lb.copy_from_slice(&l[v.offset..v.offset + v.size]);
                v.ub.copy_from_slice(&u[v.offset..v.offset + v.size]);
            }
            let (l, u) = root_box(&near, deadline)?;
            let tried = put.len();
            put.retain(|&(j, lower)| match lower {
                true => l[j] > p.x[j] - 0.99 * far(j),
                false => u[j] < p.x[j] + 0.99 * far(j),
            });
            if put.len() == tried {
                (lo, hi) = (l, u);
                break;
            }
        }
    }
    if sides(&lo, &hi).len() == open {
        return None;
    }
    for j in (0..lo.len()).filter(|&j| whole[j]) {
        (lo[j], hi[j]) = ((lo[j] - LEVEL_SLACK).ceil(), (hi[j] + LEVEL_SLACK).floor());
    }
    Some((lo, hi))
}

/// Prove `model` convex by `deadline`. `Ok(None)` if it is not proven so, if it is linear,
/// or if the root box is empty (the caller's own method proves it infeasible).
pub fn prove_convex(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> Result<Option<ProvenConvex<'_>>, BuildRefusal> {
    prove_convex_with(model, Extra::default(), deadline)
}

/// [`prove_convex`] with the methods of `extra`.
pub fn prove_convex_with(
    model: &ModelRepr,
    extra: Extra,
    deadline: Option<Instant>,
) -> Result<Option<ProvenConvex<'_>>, BuildRefusal> {
    check_nesting(model)?;
    let Some((lo, hi)) = root_box(model, deadline) else {
        return Ok(None);
    };
    let how = Proof {
        more: extra.curvature,
        split: extra.split,
        rows: false,
        ..Proof::default()
    };
    let convex = ConvexModel::prove(model, &lo, &hi, how, deadline)?;
    Ok(convex.map(|convex| ProvenConvex {
        model,
        how,
        lo,
        hi,
        convex,
    }))
}

/// The convex part of a model: its objective and, of each row, the sides that are proven convex.
/// An equation that is not linear has one such side at most, and a row may have none.
///
/// Its least value is a bound for the model. Where the objective only ever pushes `y` up in
/// `y = f(x)` with a concave `f`, it is the model's own: the side left out holds at the optimum
/// by itself. Then a local solver finds it in the part, which is convex, and with the multipliers
/// from there the bound takes no search ([`NearPart::bound_from`]).
pub struct ConvexPart<'a> {
    whole: &'a ModelRepr,
    /// `whole` with an inequality for each equation that has one convex side. Rows without one
    /// are left out.
    part: ModelRepr,
    kept: Vec<[bool; 2]>,
    how: Proof,
}

impl<'a> ConvexPart<'a> {
    /// `None` where the objective is not proven convex or nothing nonlinear is left. The proof
    /// has every method there is, as with [`Extra::curvature`].
    pub fn of(
        model: &'a ModelRepr,
        deadline: Option<Instant>,
    ) -> Result<Option<Self>, BuildRefusal> {
        check_nesting(model)?;
        let Some((lo, hi)) = root_box(model, deadline) else {
            return Ok(None);
        };
        let how = Proof {
            more: true,
            ..Proof::default()
        };
        let sides = Proof { rows: true, ..how };
        let Some(convex) = ConvexModel::prove(model, &lo, &hi, sides, deadline)? else {
            return Ok(None);
        };
        let mut kept = vec![[false; 2]; model.constraints.len()];
        for &(i, side) in convex.from.iter().flatten() {
            kept[i][usize::from(side < 0.0)] = true;
        }
        let mut part = model.clone();
        let mut sides = kept.iter();
        part.constraints.retain_mut(|c| {
            c.sense = match sides.next() {
                Some([true, true]) => c.sense,
                Some([true, false]) => ConstraintSense::Le,
                Some([false, true]) => ConstraintSense::Ge,
                _ => return false,
            };
            true
        });
        Ok(Some(ConvexPart {
            whole: model,
            part,
            kept,
            how,
        }))
    }

    /// The sides of each row that the part has: `body <= rhs`, `body >= rhs`.
    pub fn kept(&self) -> &[[bool; 2]] {
        &self.kept
    }

    /// The part as a model. Its rows are those of [`Self::kept`] that have a side, in order.
    pub fn model(&self) -> &ModelRepr {
        &self.part
    }

    /// [`Self::model`] with `t x_j` for each `(j, t)` of `tilt` added to its objective as it is
    /// minimised. The variables are scalars.
    pub fn tilted(&self, tilt: &[(usize, f64)]) -> ModelRepr {
        let mut out = self.part.clone();
        let sign = match out.objective_sense {
            ObjectiveSense::Minimize => 1.0,
            ObjectiveSense::Maximize => -1.0,
        };
        let mut terms = vec![out.objective];
        for &(j, t) in tilt {
            let left = out.arena.add(ExprNode::Constant(sign * t));
            let right = out.arena.add(ExprNode::Variable {
                name: out.variables[j].name.clone(),
                index: j,
                size: 1,
                shape: Vec::new(),
            });
            let op = BinOp::Mul;
            terms.push(out.arena.add(ExprNode::BinaryOp { op, left, right }));
        }
        out.objective = out.arena.add(ExprNode::SumOver { terms });
        out
    }

    /// The part over a box of the points that are no worse than `value`, the objective of a
    /// point, and that meet both sides of every row. No other point is better. `x` is a point of
    /// the part near its optimum.
    pub fn near(&self, x: &[f64], value: f64, deadline: Option<Instant>) -> Option<NearPart> {
        let (mut lo, mut hi) = root_box(&no_worse(self.whole, value), deadline)?;
        let open = |lo: &[f64], hi: &[f64]| lo.iter().chain(hi).any(|v| v.abs() >= INF);
        if open(&lo, &hi) && level_box_enabled() {
            let plain = Proof::default();
            let proof = ConvexModel::prove(&self.part, &lo, &hi, plain, deadline);
            if proof.ok().flatten().is_some_and(|c| c.as_given) {
                let closed = level_box(&self.part, (&lo, &hi), x, value, deadline);
                (lo, hi) = closed.unwrap_or((lo, hi));
            }
        }
        let proof = ConvexModel::prove(&self.part, &lo, &hi, self.how, deadline);
        let convex = proof.ok().flatten()?;
        Some(NearPart { convex, value })
    }
}

/// `weight` without the traces that an interior point method leaves on rows that are slack: a
/// variable without a bound takes no slope at all.
fn clean(weight: &[f64]) -> Vec<f64> {
    let least = MULTIPLIER_NOISE * weight.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let own = |&v: &f64| if v.abs() > least { v } else { 0.0 };
    weight.iter().map(own).collect()
}

/// What [`ConvexPart::near`] gives.
pub struct NearPart {
    convex: ConvexModel,
    value: f64,
}

impl NearPart {
    /// The variables without an upper (`true`) or without a lower side that have a slope with the
    /// multipliers `weight` and the tangents at `x`, without the traces among the first. One
    /// that can move for nothing has none.
    pub fn open(&self, weight: &[f64], x: &[f64]) -> Vec<(usize, bool)> {
        let n = self.convex.n_vars;
        if x.len() != n {
            return Vec::new();
        }
        let mut w = Scratch::default();
        let (_, on) = self.convex.reduced(&clean(weight), x, None, &mut w);
        let sides = |j: usize| (self.convex.lo[j] <= -INF, self.convex.hi[j] >= INF);
        (0..n)
            .filter(|&j| on[j] != (0.0, 0.0) && (sides(j).0 != sides(j).1))
            .map(|j| (j, sides(j).1))
            .collect()
    }

    /// A bound on the objective, in the model's sense, from the multipliers `weight` of the rows of
    /// [`ConvexPart::model`] (positive where the upper side holds the objective up) and the
    /// tangents at `x`. It is valid whatever those are.
    pub fn bound_from(&self, weight: &[f64], x: &[f64]) -> Option<f64> {
        if x.len() != self.convex.n_vars {
            return None;
        }
        let mut w = Scratch::default();
        let bound = [weight, &clean(weight)]
            .into_iter()
            .map(|by| self.convex.dual_bound(by, x, None, &mut w))
            .filter(|b| b.is_finite())
            .max_by(f64::total_cmp)?;
        let sign = self.convex.sign;
        Some(sign * bound.min(sign * self.value))
    }
}

/// `sum coefficient * variable <= rhs`
pub type TangentRow = (Vec<(usize, f64)>, f64);

impl<'a> ProvenConvex<'a> {
    /// The model as linear rows and convex terms.
    pub(super) fn parts(&self) -> &ConvexModel {
        &self.convex
    }

    /// The box of the proof.
    pub fn bounds(&self) -> (&[f64], &[f64]) {
        (&self.lo, &self.hi)
    }

    /// The nonlinear rows at `x` as linear ones that hold for every feasible point, and the
    /// objective: `sign * objective >= terms + constant`, `sign` -1 for one to maximise.
    ///
    /// At the optimum of the continuous relaxation the linear rows of the model and these
    /// have an LP of the same value.
    pub fn tangents(&self, x: &[f64]) -> (Vec<TangentRow>, Option<TangentRow>) {
        let mut w = Scratch::default();
        let rows = (0..self.convex.rows.len())
            .filter_map(|i| self.convex.row_cut(i, x, &mut w))
            .map(|(_, terms, rhs)| (terms, rhs))
            .collect();
        let goal = self.convex.goal_cut(x, &mut w);
        (rows, goal.map(|t| (t.slopes, t.constant)))
    }

    /// A bound on the objective, in the model's sense, from the multipliers `weight` of its
    /// constraints, for `minimise f + weight * body` with `f` the objective as it is
    /// minimised, and the tangents at `x`. It holds whatever the two are, and is the optimal
    /// value at the exact solution and its multipliers. `None` where there is none.
    ///
    /// `value` is the objective of a feasible point. A variable without a bound gives none by
    /// itself: rounding leaves some of the slope that its multipliers should cancel. But only
    /// points better than `value` matter, and the rows bound the variables of those.
    pub fn bound_from(
        &self,
        weight: &[f64],
        x: &[f64],
        value: f64,
        deadline: Option<Instant>,
    ) -> Option<f64> {
        if weight.len() != self.model.constraints.len() || x.len() != self.convex.n_vars {
            return None;
        }
        let mut w = Scratch::default();
        let sign = self.convex.sign;
        let bound = self.convex.dual_bound(weight, x, None, &mut w);
        // A bound may be that of an atom that lost its tangent to a column without a side.
        let open = (self.lo.iter().chain(&self.hi)).any(|v| v.abs() >= INF);
        let least = sign * value;
        if bound.is_finite() && (!open || least - bound <= LEVEL_SLACK * least.abs().max(1.0)) {
            return Some(sign * bound);
        }
        self.bound_nearby(weight, x, value, deadline)
            .into_iter()
            .chain(bound.is_finite().then_some(bound))
            .max_by(f64::total_cmp)
            .map(|b| sign * b)
    }

    /// [`Self::bound_from`] over a box of the points no worse than `value`, of the objective as
    /// it is minimised.
    fn bound_nearby(
        &self,
        weight: &[f64],
        x: &[f64],
        value: f64,
        deadline: Option<Instant>,
    ) -> Option<f64> {
        let closed = (self.convex.as_given && level_box_enabled())
            .then(|| level_box(self.model, self.bounds(), x, value, deadline))
            .flatten();
        let (lo, hi) = closed.or_else(|| root_box(&no_worse(self.model, value), deadline))?;
        // Over a column without a side an atom has no tangent with a rounded slope. In the
        // smaller box it has.
        let smaller = ConvexModel::prove(self.model, &lo, &hi, self.how, deadline);
        let smaller = smaller.ok().flatten();
        let convex = smaller.as_ref().unwrap_or(&self.convex);
        let within = Some((lo.as_slice(), hi.as_slice()));
        let mut w = Scratch::default();
        let mut bound = convex.dual_bound(weight, x, within, &mut w);
        if !bound.is_finite() {
            // An interior point method leaves a trace of a multiplier on each slack row, and
            // one is enough where a variable has no bound and no cost.
            bound = convex.dual_bound(&clean(weight), x, within, &mut w);
        }
        // No other point is better than `value`.
        (bound.is_finite()).then(|| bound.min(self.convex.sign * value))
    }

    /// The convex method; it ends by `deadline`, whatever `opts.time_limit` says.
    pub fn solve(
        self,
        opts: &SolveOptions,
        local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
        deadline: Option<Instant>,
    ) -> Result<Solution, BuildRefusal> {
        let told = debug::search("convex", self.model, true);
        told.values(self.convex.sign, 0.0);
        told.columns(self.model, |names| self.convex.lifted(names));
        let answer = self.with_master(opts, local, deadline, true, |master| master.run(opts));
        told.answers(&answer);
        answer
    }

    /// Set the search up, look for a first point, and hand it to `run`. With `level` only
    /// points at least as good as that one are in the box of the search, where an atom reads a
    /// column without a side ([`level_box`]): not for a caller that may refuse the point.
    pub(super) fn with_master(
        self,
        opts: &SolveOptions,
        local: Option<&'a mut (dyn LocalSolver + Send + 'a)>,
        deadline: Option<Instant>,
        level: bool,
        run: impl FnOnce(&Master<'_, 'a>) -> Solution,
    ) -> Result<Solution, BuildRefusal> {
        let ProvenConvex {
            model,
            how,
            mut lo,
            mut hi,
            mut convex,
        } = self;
        let refusal = |kind, detail| BuildRefusal { kind, detail };
        let check =
            PointCheck::new(model).map_err(|detail| refusal(RefusalKind::Function, detail))?;
        let mut check = (check.switched(opts.switched))
            .on_the_way(opts.on_the_way)
            .together(opts.together);
        let mut start = opts.start.as_deref();
        if start.is_some_and(|s| s.len() != model.n_vars) {
            let detail = "the start has not one value per variable".into();
            return Err(refusal(RefusalKind::BadBox, detail));
        }
        let given = start.and_then(|s| check.check(s).ok());
        if given.is_some() {
            start = None;
        }
        let mut points = Points {
            check,
            count: usize::from(given.is_some()),
            best: given,
            tidy: None,
            sign: convex.sign,
            offset: 0.0,
            judge: opts.judge.clone().map(Judged::new),
            first: opts.first_point.clone(),
            gap: (opts.rel_gap, opts.abs_gap),
        };
        points.note();
        let mut centre = None;
        let part = within("first points");
        let search = local.map(|solver| {
            let mut search = LocalSearch::new(model, solver, (lo.clone(), hi.clone()), deadline);
            search.limit = crate::clock::limit();
            search.open(start, None, &mut points);
            centre = search.relaxed.clone();
            search
        });
        drop(part);
        let centre = centre.or_else(|| points.best.as_ref().map(|b| b.x.clone()));
        let level = level && convex.as_given && convex.reads_free_column() && level_box_enabled();
        if let Some(best) = points.best.as_ref().filter(|_| level) {
            let closed = level_box(model, (&lo, &hi), &best.x, best.objective, deadline);
            if let Some((l, u)) = closed {
                if let Ok(Some(smaller)) = ConvexModel::prove(model, &l, &u, how, deadline) {
                    if let Some(log) = &opts.log {
                        let open = |lo: &[f64], hi: &[f64]| {
                            lo.iter().chain(hi).filter(|v| v.abs() >= INF).count()
                        };
                        let (before, after) = (open(&lo, &hi), open(&l, &u));
                        log.line(&format!(
                            "{} of {before} open sides closed for the points as good as the first",
                            before - after
                        ));
                    }
                    (lo, hi, convex) = (l, u, smaller);
                }
            }
        }
        let master = Master {
            convex: &convex,
            opts: opts.clone(),
            close: (opts.abs_gap, opts.rel_gap),
            deadline,
            monitor: Arc::new(Mutex::new(Monitor::new(opts))),
            interrupted: AtomicBool::new(
                (opts.interrupt.as_ref()).is_some_and(|f| f.load(Ordering::Relaxed)),
            ),
            started: Instant::now(),
            root_rounds: AtomicUsize::new(0),
            hulls: Hulls::find(&convex.rows, &convex.lo, &convex.hi, &convex.integer),
            modes: Modes::find(&convex),
            asking: Asking::of(model).map(|a| a.valued(convex.sign, 0.0)),
            state: Mutex::new(State {
                points,
                search,
                work: Scratch::default(),
                offer: None,
                solved: HashSet::new(),
                hunt_at: None,
                interior: centre.unwrap_or_else(|| box_centre(&lo, &hi)),
                cuts: Vec::new(),
                hull_rows: Vec::new(),
                mode_rows: Vec::new(),
                starters: None,
                hull_last: None,
                hull_idle: 0,
                caller: (0, None, 0),
                known: HashMap::new(),
                at_nodes: Vec::new(),
                standing: Standing::default(),
                rejected: 0,
            }),
        };
        Ok(run(&master))
    }
}

/// A cut's atom, columns and rounded slopes.
type CutKey = (usize, Vec<(usize, i64)>);

/// A bound that holds before any branching, in the MILP's units, and when it was known.
pub(super) type Root = Option<(f64, Instant)>;

pub(super) struct State<'a> {
    /// Judges every point on the model and keeps the best, in the MILP's units.
    pub(super) points: Points<'a>,
    pub(super) search: Option<LocalSearch<'a, dyn LocalSolver + Send + 'a>>,
    pub(super) work: Scratch,
    /// The best point over the MILP's columns, once.
    offer: Option<Vec<f64>>,
    /// Assignments whose NLP was solved.
    pub(super) solved: HashSet<Vec<i64>>,
    /// When the next search for a first point may start.
    /// When to hunt again, in the time of [`Master::spent`].
    hunt_at: Option<Duration>,
    /// A point where the terms are smooth, for [`INWARD`].
    pub(super) interior: Vec<f64>,
    /// Every cut found, by atom; and what identifies it.
    pub(super) cuts: Vec<(usize, Tangent)>,
    /// Rows of the hulls of the "pick one" blocks.
    pub(super) hull_rows: Vec<HullRow>,
    /// Rows of the [`Modes`] while the relaxation is cut; they join the others after it.
    mode_rows: Vec<HullRow>,
    /// How many of them there were from the start.
    starters: Option<usize>,
    /// The relaxation's value before the last round of them, and how many rounds in a row
    /// did not raise it.
    hull_last: Option<f64>,
    hull_idle: usize,
    /// The rounds of the caller's rows on the relaxation, its value before the last one and
    /// how many in a row did not raise it.
    caller: (usize, Option<f64>, usize),
    pub(super) known: HashMap<CutKey, Vec<f64>>,
    /// Which of [`Self::cuts`] a fractional node of the search asked for, ascending.
    pub(super) at_nodes: Vec<usize>,
    pub(super) standing: Standing,
    pub(super) rejected: usize,
}

/// What a run of the MILP is for.
enum Tree<'b> {
    /// The LP relaxation, to cut it.
    Relaxation,
    Search,
    /// The first point of the MILP alone, by an instant. Both of these leave out the cuts
    /// before the given one of the terms that [`ConvexModel::outline`] describes: with 570
    /// rows where 130 say as much, the first point of fo8 took ten times as long.
    Hunt(Instant, usize),
    /// A better point inside a box, by an instant.
    Near(&'b [f64], &'b [f64], Instant, usize),
}

pub(super) struct Master<'c, 'a> {
    pub(super) convex: &'c ConvexModel,
    opts: SolveOptions,
    close: (f64, f64),
    pub(super) deadline: Option<Instant>,
    pub(super) monitor: Arc<Mutex<Monitor>>,
    pub(super) interrupted: AtomicBool,
    pub(super) started: Instant,
    /// Rounds left in the LP relaxation; 0 in the tree.
    root_rounds: AtomicUsize,
    hulls: Hulls,
    modes: Modes,
    /// Whom the relaxation and the tree ask for rows.
    pub(super) asking: Option<Asking>,
    state: Mutex<State<'a>>,
}

impl State<'_> {
    /// Keep a tangent for the next tree unless an equal one is there.
    pub(super) fn keep(&mut self, k: usize, cut: &Tangent) -> bool {
        let size = cut.slopes.iter().fold(1e-3, |m: f64, s| m.max(s.1.abs()));
        let near = |v: f64| (v / size * 1e7).round() as i64;
        let key = (k, cut.slopes.iter().map(|&(j, c)| (j, near(c))).collect());
        let seen = self.known.entry(key).or_default();
        let tol = 1e-8 * cut.constant.abs().max(1.0);
        if seen.iter().any(|&c| (c - cut.constant).abs() <= tol) {
            return false;
        }
        seen.push(cut.constant);
        self.cuts.push((k, cut.clone()));
        true
    }
}

impl<'a> Master<'_, 'a> {
    pub(super) fn lock(&self) -> MutexGuard<'_, State<'a>> {
        self.state.lock().expect("a tangent separator panicked")
    }

    /// The time since the search began; under [`crate::clock::determine`] the work of the
    /// local search instead, which a slower clock does not change.
    fn spent<S: LocalSolver + ?Sized>(&self, search: &LocalSearch<'_, S>) -> Duration {
        match crate::clock::is_deterministic() {
            true => search.elapsed(),
            false => self.started.elapsed(),
        }
    }

    pub(super) fn left(&self) -> Duration {
        self.deadline.map_or(Duration::MAX, |d| {
            d.saturating_duration_since(Instant::now())
        })
    }

    /// `t - slopes x >= constant`.
    fn row(&self, k: usize, cut: &Tangent) -> GomoryCut {
        let mut coeffs = vec![0.0; self.convex.lo.len()];
        for &(j, c) in &cut.slopes {
            coeffs[j] = -c;
        }
        coeffs[self.convex.n_vars + k] = 1.0;
        GomoryCut {
            coeffs,
            rhs: cut.constant,
        }
    }

    fn keep_rows(&self, st: &mut State, cuts: &[(usize, Tangent)]) -> Vec<GomoryCut> {
        cuts.iter()
            .map(|(k, cut)| {
                st.keep(*k, cut);
                self.row(*k, cut)
            })
            .collect()
    }

    /// Tangents that cut `x`, one for every term above its column by more than `need` of
    /// the term's value.
    /// The flag says that a term stays violated, or undefined, with no cut.
    pub(super) fn separate_at(
        &self,
        st: &mut State,
        x: &[f64],
        need: impl Fn(f64) -> f64,
    ) -> (Vec<(usize, Tangent)>, bool) {
        let n = self.convex.n_vars;
        let x = &x[..self.convex.lo.len()];
        let mut out = Vec::new();
        let mut stuck = false;
        for k in 0..self.convex.n_atoms() {
            let t = x[n + k];
            let short = |cut: &Tangent| {
                cut.constant + cut.slopes.iter().map(|&(j, c)| c * x[j]).sum::<f64>() - t
            };
            let value = self.convex.height(k, x, &mut st.work);
            let need = need(value.unwrap_or(t));
            if value.is_some_and(|v| v - t <= need) {
                continue;
            }
            let mut cuts = self.convex.cuts(k, x, &mut st.work);
            if cuts.iter().all(|c| short(c) <= 0.5 * need) {
                let mut best = 0.5 * need;
                cuts.clear();
                for step in INWARD {
                    let y: Vec<f64> = (x.iter().zip(&st.interior))
                        .map(|(&a, &b)| a + step * (b - a))
                        .collect();
                    for c in self.convex.cuts(k, &y, &mut st.work) {
                        if short(&c) > best {
                            best = short(&c);
                            cuts = vec![c];
                        }
                    }
                }
            }
            stuck |= cuts.is_empty();
            out.extend(cuts.into_iter().map(|c| (k, c)));
        }
        (out, stuck)
    }

    /// Tangents of every term at `x` that are not known yet.
    pub(super) fn tangents(&self, st: &mut State, x: &[f64]) -> Vec<(usize, Tangent)> {
        let mut out = Vec::new();
        for k in 0..self.convex.n_atoms() {
            for cut in self.convex.cuts(k, x, &mut st.work) {
                if st.keep(k, &cut) {
                    out.push((k, cut));
                }
            }
        }
        out
    }

    /// `x` with every term's column at its value.
    fn lifted(&self, st: &mut State, x: &[f64]) -> Option<Vec<f64>> {
        let mut out = x.to_vec();
        for k in 0..self.convex.n_atoms() {
            let v = self.convex.value(k, x, &mut st.work)?;
            let at = self.convex.n_vars + k;
            out.push(v.clamp(self.convex.lo[at], self.convex.hi[at]));
        }
        Some(out)
    }

    /// Judge a point; keep and offer it when it is the best one. Returns its value.
    pub(super) fn offer(&self, st: &mut State, x: &[f64]) -> Option<f64> {
        let before = st.points.value();
        let value = st.points.offer(x)?;
        if st.points.value() != before {
            st.offer = self.lifted_best(st);
        }
        Some(value)
    }

    pub(super) fn lifted_best(&self, st: &mut State) -> Option<Vec<f64>> {
        let best = st.points.best.as_ref()?.x.clone();
        self.lifted(st, &best)
    }

    /// Solve the NLP with the integers fixed at `x`.
    pub(super) fn fixed_nlp(&self, st: &mut State, x: &[f64]) -> Option<Vec<f64>> {
        let n = self.convex.n_vars;
        let time = self.left().min(NLP_MAX);
        if time.is_zero() {
            return None;
        }
        // Under `determine` the solver's iterations are the call's work.
        let time = crate::clock::budget(time);
        let (mut lo, mut hi) = (self.convex.lo[..n].to_vec(), self.convex.hi[..n].to_vec());
        let mut x0 = x[..n].to_vec();
        for &j in &self.convex.integer {
            let v = x[j].round().clamp(lo[j], hi[j]);
            (lo[j], hi[j], x0[j]) = (v, v, v);
        }
        let search = st.search.as_mut()?;
        search.calls += 1;
        let y = search.solver.solve(&x0, &lo, &hi, time.into());
        y.filter(|y| y.iter().all(|v| v.is_finite()))
    }

    /// Solve the NLP with the integers of the best point fixed, from that point, if no NLP of
    /// that choice of integers has been solved. A point of the MILP is kept as it is when it
    /// keeps every term to the check's tolerance, and the search may then end with it: its
    /// value is within the gap, but it stands where the tangents meet, not at the optimum of
    /// its integers. The tutorial's `min sum (x_i - i)^2 + sum z_i` ended at 3.0000028 with
    /// `x = (0, 1.9985, 2.9993)`; the NLP of its integers is at 3.
    ///
    /// The NLP's point is judged like every other, and kept only if it is better, so this
    /// changes neither the bound nor which points are feasible.
    pub(super) fn polish(&self, st: &mut State) {
        if self.interrupted.load(Ordering::Relaxed) || crate::clock::raised() {
            return;
        }
        let Some(x) = st.points.best.as_ref().map(|b| b.x.clone()) else {
            return;
        };
        let at = self.convex.integer.iter();
        let at: Vec<i64> = at.map(|&j| x[j].round() as i64).collect();
        if !st.solved.insert(at) {
            return;
        }
        if let Some(y) = self.fixed_nlp(st, &x) {
            let before = st.points.value();
            self.offer(st, &y);
            if st.points.value() != before {
                st.search.iter_mut().for_each(|s| s.improvements += 1);
            }
        }
    }

    /// Is `value` within the gap of `bound`?
    pub(super) fn closed(&self, value: f64, bound: f64) -> bool {
        value - bound <= self.tolerance(value)
    }

    /// The gap at which `value` is as good as the best.
    pub(super) fn tolerance(&self, value: f64) -> f64 {
        self.close.0.max(self.close.1 * value.abs())
    }

    /// Look for a point with a short run of the MILP inside a node of the search: for a
    /// first one [`Self::hunt`], for a better one near the best. Those runs prove nothing,
    /// but their tangents are the model's.
    fn look_for_point(&self, x: &[f64]) {
        let n = self.convex.n_vars;
        let mut st = self.lock();
        let before = st.points.value();
        let from = st.cuts.len();
        let now = Instant::now();
        let st_ref = &mut *st;
        let Some(search) = &mut st_ref.search else {
            return;
        };
        if let Some(best) = &st_ref.points.best {
            // In the units of `near_turn`: under `determine`, the work done.
            let mark = search.mark_at(now);
            let Some(end) = search.near_turn(NEAR_SHARE) else {
                return;
            };
            let found = search.near_box(&x[..n], &best.x, end);
            drop(st);
            if let Some((lo, hi)) = &found {
                self.hunt(&Tree::Near(lo, hi, end, from), end);
            }
            st = self.lock();
            let better = st.points.value() < before;
            let search = st.search.as_mut().expect("it was there");
            let took = search.since(mark);
            search.near_done(took, better);
        } else {
            let elapsed = self.spent(search);
            match st_ref.hunt_at {
                None if elapsed < HUNT_AFTER => return,
                Some(at) if elapsed < at => return,
                _ => {}
            }
            let first = st_ref.hunt_at.is_none();
            let end = crate::clock::stage_end(
                now + elapsed.max(HUNT_LEAST).min(self.left().mul_f64(HUNT_SHARE)),
            );
            drop(st);
            self.hunt(&Tree::Hunt(end, from), end);
            st = self.lock();
            let st = &mut *st;
            if first && st.points.best.is_none() {
                st.search.iter_mut().for_each(|s| {
                    s.hunt(&mut st.points);
                });
            }
            let spent = st.search.as_ref().map_or(elapsed, |s| self.spent(s));
            st.hunt_at = Some(spent + spent / 2);
        }
        // What another thread found is told of here.
        st.points.note();
        // The run took the offers that were waiting.
        st.offer = self.lifted_best(&mut st);
    }

    /// Points of the MILP with the shape of every term in it, by its own heuristics, which
    /// a run that calls back does not have, and the NLP at each. Ends at the first point.
    fn hunt(&self, tree: &Tree, end: Instant) {
        let before = self.lock().points.value().unwrap_or(INF);
        while !crate::clock::past(end) {
            let res = self.alone(tree);
            let n = self.convex.n_vars;
            if res.x.len() < n || res.obj.is_nan() || res.obj >= before - 1e-9 * before.abs() {
                return;
            }
            let x = &res.x[..self.convex.lo.len()];
            let st = &mut *self.lock();
            let found = self.offer(st, &x[..n]).is_some();
            let (cuts, _) = self.separate_at(st, x, |v| VIOLATION * v.abs().max(1.0));
            let mut new = false;
            for (k, cut) in &cuts {
                new |= st.keep(*k, cut);
            }
            if let Some(y) = self.fixed_nlp(st, x) {
                if self.offer(st, &y).is_some() {
                    return;
                }
                new |= !self.tangents(st, &y).is_empty();
            }
            if found || !new {
                return; // without a new cut it would find the same point
            }
        }
    }

    /// Run `tree` from inside a node of the search. On a thread of its own, as the MILP
    /// engine keeps on the thread that it is inside another search and then leaves out the
    /// heuristics of a whole solve: with them fo8 has a point in 3 s, without them none in
    /// 10.
    fn alone(&self, tree: &Tree) -> crate::bnb::milp_driver::MilpResult {
        let flag = crate::clock::watched();
        std::thread::scope(|scope| {
            let run = || {
                let _flag = flag.watch();
                self.tree(&self.opts, tree)
            };
            let thread = std::thread::Builder::new().stack_size(STACK);
            match thread.spawn_scoped(scope, run) {
                Ok(thread) => thread
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                Err(_) => self.tree(&self.opts, tree), // a target without threads
            }
        })
    }

    fn run(&self, opts: &SolveOptions) -> Solution {
        // The bound of one NLP ends most models without integers.
        let first = self.multiplier_bound().map(|b| (b, Instant::now()));
        let mut bound = first.map_or(f64::NEG_INFINITY, |(b, _)| b);
        if self.settled(bound) {
            let mut st = self.lock();
            return self.answer(&mut st, SolveStatus::Optimal, Some(bound), first, 0);
        }
        if opts.max_nodes == 0 && self.convex.integer.is_empty() {
            // The caller has another method for what this one does not close.
            let mut st = self.lock();
            return self.answer(
                &mut st,
                SolveStatus::NodeLimit,
                first.map(|(b, _)| b),
                first,
                0,
            );
        }
        self.root(opts);
        let mut root = None;
        let (mut nodes, mut infeasible) = (0, false);
        let search = |bound: &mut f64, root: &mut Root, nodes: &mut usize| {
            let mut opts = opts.clone();
            opts.max_nodes = opts.max_nodes.saturating_sub(*nodes);
            let _tree = debug::tree();
            let res = self.tree(&opts, &Tree::Search);
            *nodes += res.nodes;
            if res.status == MilpStatus::Infeasible {
                return true;
            }
            if let (Some(MilpDecert::UnscalableEntry), Some(log)) = (res.decert, &self.opts.log) {
                log.line(
                    "WARNING: a factor in a row is too small beside the others for the linear \
                     programs, and its term is not too small to matter; the search proves no bound \
                     (#1296)",
                );
            }
            if res.bound.is_finite() {
                *bound = bound.max(res.bound);
                *root = root.or_else(|| res.proved_root());
            }
            false
        };
        let mut done = false;
        if let Some(end) = self.begin(opts) {
            (bound, nodes, root) = (bound.max(end.bound), end.nodes, end.root);
            infeasible = end.infeasible;
            done = infeasible || self.settled(bound);
        }
        if !done {
            self.lock().standing.asked = true;
            infeasible = search(&mut bound, &mut root, &mut nodes);
        }
        let open = |infeasible: bool, bound: f64, nodes: usize| {
            !(infeasible || self.settled(bound) || self.over() || nodes >= opts.max_nodes)
        };
        let gone = std::mem::take(&mut self.lock().standing).gone;
        // A tree may also end by itself with the gap open: its points have to miss a term by
        // more than the plain solves let pass.
        if open(infeasible, bound, nodes) {
            let end = self.finish(opts, bound, nodes);
            (bound, nodes) = (bound.max(end.bound), nodes + end.nodes);
            root = root.or(end.root);
            infeasible = end.infeasible;
            if gone && open(infeasible, bound, nodes) {
                // Nothing new came of the plain solves. The tree can cut off a choice of the
                // integers where they cannot.
                infeasible = search(&mut bound, &mut root, &mut nodes);
            }
        }
        // Why the search stopped, if not at a closed gap, is decided before the polish: its
        // solve takes time, and running out of it there is not why the search ended.
        let stopped = if self.interrupted.load(Ordering::Relaxed) {
            SolveStatus::Interrupted
        } else if self.left().is_zero() {
            SolveStatus::TimeLimit
        } else if nodes >= opts.max_nodes {
            SolveStatus::NodeLimit
        } else {
            SolveStatus::Unresolved
        };
        let mut st = self.lock();
        if !infeasible {
            self.polish(&mut st);
        }
        // #1296: a checked point below the bound by more than the tolerances proves the bound
        // wrong. The search proves nothing then.
        let contradicted = !infeasible
            && bound.is_finite()
            && (st.points.value()).is_some_and(|v| bound - v > self.tolerance(v) + VIOLATION);
        if contradicted {
            if let Some(log) = &self.opts.log {
                log.line(
                    "WARNING: a point of the model lies below a bound the search proved for it; \
                     the search proves nothing (#1296)",
                );
            }
        }
        if bound.is_finite() && !infeasible && !contradicted {
            st.points.settle(|v| self.closed(v, bound));
        }
        let value = st.points.value();
        let status = if contradicted {
            stopped // no better than a point's
        } else if value.is_some_and(|v| bound.is_finite() && self.closed(v, bound)) {
            SolveStatus::Optimal
        } else if infeasible && value.is_none() {
            SolveStatus::Infeasible
        } else {
            stopped
        };
        let known = !infeasible && bound.is_finite() && !contradicted;
        let root = root.filter(|_| known);
        let mut answer = self.answer(&mut st, status, known.then_some(bound), root, nodes);
        answer.bound_contradicted = contradicted;
        answer
    }

    /// A bound from the multipliers of the first local solve ([`ConvexModel::dual_bound`]),
    /// where that was one of the whole model: without integers. In the MILP's units.
    fn multiplier_bound(&self) -> Option<f64> {
        if !self.convex.integer.is_empty() {
            return None;
        }
        let st = &mut *self.lock();
        let weight = st.search.as_mut()?.solver.multipliers()?;
        let x = &st.points.best.as_ref()?.x;
        let bound = self.convex.dual_bound(&weight, x, None, &mut st.work);
        if let Some(log) = &self.opts.log {
            log.line(&format!(
                "bound from the multipliers: {:.9e}",
                self.convex.sign * bound
            ));
        }
        bound.is_finite().then_some(bound)
    }

    /// Is the best point within the gap of `bound`?
    fn settled(&self, bound: f64) -> bool {
        let value = self.lock().points.value();
        value.is_some_and(|v| bound.is_finite() && self.closed(v, bound))
    }

    /// Whether the time is over or the caller has asked to stop.
    pub(super) fn over(&self) -> bool {
        self.left().is_zero() || self.interrupted.load(Ordering::Relaxed) || crate::clock::raised()
    }

    /// Report between two solves, in the MILP's units. Whether to stop.
    pub(super) fn told(&self, nodes: usize, bound: f64) -> bool {
        let own = |v: f64| self.convex.sign * v;
        let best = self.lock().points.value();
        let mut monitor = self.monitor.lock().expect("the log callback panicked");
        let stop = monitor.step(nodes, 0, own(bound), best.map(own));
        if stop {
            self.interrupted.store(true, Ordering::Relaxed);
        }
        stop
    }

    /// The best point and the counts, with a bound and one of the root in the MILP's units.
    pub(super) fn answer(
        &self,
        st: &mut State,
        status: SolveStatus,
        bound: Option<f64>,
        root: Root,
        nodes: usize,
    ) -> Solution {
        let value = st.points.value();
        let best = st.points.best.take();
        // Within the tolerances of the check a point can beat the bound.
        let own = |b: f64| self.convex.sign * value.map_or(b, |v| v.min(b));
        Solution {
            method: SolveMethod::Convex,
            status,
            objective: best.as_ref().map(|b| b.objective),
            x: best.map(|b| b.x),
            bound: bound.map(own),
            nodes,
            rejected_points: st.rejected,
            local_calls: st.search.as_ref().map_or(0, |s| s.calls),
            local_improvements: st.search.as_ref().map_or(0, |s| s.improvements),
            local_iterations: st.search.as_ref().map_or(0, |s| s.solver.iterations()),
            solutions: st.points.count,
            root_bound: root.map(|(b, _)| own(b)),
            root_at: root.map(|(_, at)| at),
            infeasible_how: None,
            refuted: None,
            bound_contradicted: false,
            warning: None,
        }
    }

    /// Cut the LP relaxation until its point satisfies every term, and keep the cuts
    /// that hold its bound up.
    pub(super) fn root(&self, opts: &SolveOptions) {
        {
            let mut st = self.lock();
            let best = st.points.best.as_ref().map(|b| b.x.clone());
            for x in [Some(st.interior.clone()), best].into_iter().flatten() {
                self.tangents(&mut st, &x);
            }
        }
        let _part = within("root relaxation");
        self.root_rounds.store(ROOT_ROUNDS, Ordering::Relaxed);
        let res = self.tree(opts, &Tree::Relaxation);
        self.root_rounds.store(0, Ordering::Relaxed);
        if !(res.obj.is_finite() && res.x.len() >= self.convex.lo.len()) {
            return;
        }
        let mut st = self.lock();
        let n = self.convex.n_vars;
        let binds = |(k, cut): &(usize, Tangent)| {
            let slack = res.x[n + k] - cut.constant;
            let slack = slack - cut.slopes.iter().map(|&(j, c)| c * res.x[j]).sum::<f64>();
            slack <= 1e-6 * res.x[n + k].abs().max(1.0)
        };
        let cuts: Vec<_> = std::mem::take(&mut st.cuts)
            .into_iter()
            .filter(binds)
            .collect();
        // Rows of the hulls that did not raise the bound stay too if they bind: with them
        // batchs121208m has five times the nodes per second and ends in 14 s, not at 30.
        let binds = |row: &HullRow| {
            let size = (row.terms.iter()).fold(1.0f64, |m, &(j, a)| m.max((a * res.x[j]).abs()));
            let slack = row.rhs - row.terms.iter().map(|&(j, a)| a * res.x[j]).sum::<f64>();
            slack <= 1e-6 * size
        };
        st.hull_rows.retain(binds);
        // The first ones hold everywhere in the tree, not only at this point.
        let modes = std::mem::take(&mut st.mode_rows);
        let first = st.starters.unwrap_or(0);
        let kept = modes.into_iter().enumerate();
        let kept = kept.filter(|(i, row)| *i < first || binds(row));
        st.hull_rows.extend(kept.map(|(_, row)| row));
        let time = (self.deadline)
            .map(|_| crate::clock::stage_end(Instant::now() + self.left().mul_f64(SUPPORT_SHARE)));
        let base = st.interior.clone();
        st.hull_rows.extend(supports(self.convex, &base, time));
        st.known.clear();
        for (k, cut) in &cuts {
            st.keep(*k, cut);
        }
    }

    /// The model's linear rows, then the cuts, then the hulls.
    pub(super) fn rows(&self, cuts: &[(usize, Tangent)], hulls: &[HullRow]) -> Vec<LinearRow> {
        let cut = |(k, cut): &(usize, Tangent)| {
            let mut terms = cut.slopes.clone();
            terms.push((self.convex.n_vars + k, -1.0));
            let (rhs, eq) = (-cut.constant, false);
            LinearRow { terms, rhs, eq }
        };
        let hull = |row: &HullRow| LinearRow {
            terms: row.terms.clone(),
            rhs: row.rhs,
            eq: false,
        };
        let given = self.convex.rows.iter().cloned();
        given
            .chain(cuts.iter().map(cut))
            .chain(hulls.iter().map(hull))
            .collect()
    }

    /// The box of the model's columns; the others, up to `n`, are nonnegative.
    pub(super) fn box_of(&self, n: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut l, mut u) = (vec![0.0; n], vec![INF; n]);
        for (j, (lo, hi)) in self.convex.lo.iter().zip(&self.convex.hi).enumerate() {
            (l[j], u[j]) = (lo.max(-INF), hi.min(INF));
        }
        (l, u)
    }

    /// The MILP over the linear rows and every cut found so far.
    fn tree(&self, opts: &SolveOptions, tree: &Tree) -> crate::bnb::milp_driver::MilpResult {
        let c = self.convex;
        let relaxation = matches!(tree, Tree::Relaxation);
        let plain = matches!(tree, Tree::Hunt(..) | Tree::Near(..));
        let n_struct = c.lo.len();
        let (cuts, hulls, seed) = {
            let mut st = self.lock();
            let seed = self.lifted_best(&mut st).filter(|_| !relaxation);
            st.offer = None;
            let mut cuts = st.cuts.clone();
            if let Tree::Hunt(_, from) | Tree::Near(.., from) = tree {
                // Without the shape of the terms every point it finds is one the model
                // rejects.
                let new = cuts.split_off(*from);
                let shapes: Vec<_> = (0..c.n_atoms())
                    .map(|k| c.outline(k, OUTLINE, &mut st.work))
                    .collect();
                cuts.retain(|(k, _)| shapes[*k].is_empty());
                for (k, shape) in shapes.into_iter().enumerate() {
                    cuts.extend(shape.into_iter().map(|cut| (k, cut)));
                }
                cuts.extend(new);
            }
            (cuts, st.hull_rows.clone(), seed)
        };
        let rows = self.rows(&cuts, &hulls);
        let (matrix, b, n) = working_form(&rows, n_struct);
        let m = rows.len();
        let mut cost = vec![0.0; n];
        for &(j, a) in &c.cost {
            cost[j] += a;
        }
        let (mut l, mut u) = self.box_of(n);
        if let Tree::Near(lo, hi, ..) = tree {
            for j in 0..c.n_vars {
                (l[j], u[j]) = (l[j].max(lo[j]), u[j].min(hi[j]));
            }
        }
        let until = |end: &Instant| {
            let left = end.saturating_duration_since(Instant::now());
            Some(left.as_secs_f64())
        };
        let time = match tree {
            Tree::Relaxation => self
                .deadline
                .map(|_| match crate::clock::is_deterministic() {
                    true => crate::clock::budget(self.left()).as_secs_f64(),
                    false => ROOT_SHARE * self.left().as_secs_f64(),
                }),
            Tree::Search => self.deadline.map(|_| self.left().as_secs_f64()),
            Tree::Hunt(end, _) | Tree::Near(_, _, end, _) => until(end),
        };
        let cut_rows = (0..m).map(|i| i >= c.rows.len()).collect();
        let mut options = milp_options(n_struct, opts, time, seed, cut_rows);
        if relaxation {
            options.heuristics = false;
        } else {
            options.integer_cols = c.integer.clone();
            options.node_hook_rounds = NODE_ROUNDS;
            options.node_hook_cut_cap = NODE_CUTS.max(NODE_CUTS_PER_ATOM * c.n_atoms());
        }
        match tree {
            Tree::Hunt(..) => {
                // The first point ends it.
                options.max_improving_sols = 1;
            }
            Tree::Near(..) => {
                options.max_nodes = NEAR_NODES;
            }
            Tree::Relaxation | Tree::Search => {}
        }
        if plain {
            // For points, not for a bound: no time for cuts at the root.
            (options.root_cuts, options.cut_rounds) = (16, 1);
            options.cut_select = false;
            // Every point is checked on the model.
            options.caller_rechecks_points = true;
        }
        let watched = !self
            .monitor
            .lock()
            .expect("the log callback panicked")
            .is_idle();
        let watched = watched || self.lock().standing.asked;
        let watch = (watched && matches!(tree, Tree::Search)).then_some(self as &dyn MilpDebugHook);
        solve_milp_node_hooked(
            matrix,
            m,
            n,
            &cost,
            &l,
            &u,
            &b,
            c.offset,
            &options,
            watch,
            (!plain).then_some(self as &dyn MilpLazyHook),
            (!relaxation && !plain).then_some(self as &dyn MilpNodeHook),
        )
        .tallied(&options)
    }
}

/// `row` over `n` columns, for the MILP engine.
fn as_cut(row: &HullRow, n: usize) -> GomoryCut {
    let mut coeffs = vec![0.0; n];
    row.terms.iter().for_each(|&(j, a)| coeffs[j] = -a);
    GomoryCut {
        coeffs,
        rhs: -row.rhs,
    }
}

impl MilpDebugHook for Master<'_, '_> {
    fn checkpoint(&self, s: &MilpDebugState<'_>) -> MilpDebugControl {
        let own = |v: f64| self.convex.sign * v;
        let mut monitor = self.monitor.lock().expect("the log callback panicked");
        if monitor.step(
            s.total_nodes,
            s.open_nodes,
            own(s.bound),
            s.incumbent.map(own),
        ) {
            self.interrupted.store(true, Ordering::Relaxed);
            return MilpDebugControl::Stop;
        }
        drop(monitor);
        if self.gives_away(s.total_nodes, s.bound) {
            return MilpDebugControl::Stop;
        }
        MilpDebugControl::Continue
    }
}

impl MilpLazyHook for Master<'_, '_> {
    fn separate(&self, x: &[f64]) -> MilpLazyVerdict {
        let c = self.convex;
        let st = &mut *self.lock();
        let rounds = self.root_rounds.load(Ordering::Relaxed);
        if rounds > 0 {
            let (cuts, _) = self.separate_at(st, x, at_node);
            if rounds == 1 {
                return MilpLazyVerdict::Accept;
            }
            self.root_rounds.store(rounds - 1, Ordering::Relaxed);
            let mut rows = self.keep_rows(st, &cuts);
            // While the tangents still move the point its place in a block says little.
            let value = c.cost.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
            if let Some(last) = st.hull_last.take() {
                let gain = value - last > HULL_GAIN * value.abs().max(1.0);
                st.hull_idle = if gain { 0 } else { st.hull_idle + 1 };
            }
            if cuts.len() * 4 <= c.n_atoms() && st.hull_idle < HULL_IDLE {
                let before = st.hull_rows.len();
                for row in self.hulls.separate(x, self.deadline) {
                    rows.push(as_cut(&row, c.lo.len()));
                    st.hull_rows.push(row);
                }
                if st.hull_rows.len() > before {
                    st.hull_last = Some(value);
                }
            }
            if cuts.len() * 4 <= c.n_atoms() {
                let more = match st.starters {
                    None => self.modes.starters(c, x, &mut st.work),
                    Some(_) => self.modes.separate(c, x, &mut st.work),
                };
                st.starters.get_or_insert(more.len());
                rows.extend(more.iter().map(|row| as_cut(row, c.lo.len())));
                st.mode_rows.extend(more);
            }
            // The caller sees the point that the terms leave.
            if rows.is_empty() {
                rows = self.caller_rows(st, x, c.offset + value);
            }
            if rows.is_empty() {
                return MilpLazyVerdict::Accept;
            }
            return MilpLazyVerdict::Reject(rows);
        }
        let claimed = c.offset + c.cost.iter().map(|&(j, a)| a * x[j]).sum::<f64>();
        if let Some(value) = self.offer(st, &x[..c.n_vars]) {
            if value - claimed <= 0.1 * self.close.0.max(self.close.1 * value.abs()) {
                return MilpLazyVerdict::Accept;
            }
        } else {
            st.rejected += 1;
        }
        let (mut cuts, stuck) = self.separate_at(st, x, |v| VIOLATION * v.abs().max(1.0));
        for (k, cut) in &cuts {
            st.keep(*k, cut);
        }
        let at: Vec<i64> = c.integer.iter().map(|&j| x[j].round() as i64).collect();
        if st.solved.insert(at) {
            if let Some(y) = self.fixed_nlp(st, x) {
                let before = st.points.value();
                self.offer(st, &y);
                if st.points.value() != before {
                    st.search.iter_mut().for_each(|s| s.improvements += 1);
                }
                let more = self.tangents(st, &y);
                // Rows that do not cut `x` ride along with one that does.
                if !cuts.is_empty() {
                    cuts.extend(more);
                }
            }
        }
        if cuts.is_empty() {
            // No term is above its column: the rest is rounding, and accepting the point
            // only stops the search below its value. An undefined term is not that.
            // That holds for a point the check refused as well: it is never reported, and
            // the bound stays valid because the master is a relaxation.
            return if stuck {
                MilpLazyVerdict::Failed
            } else {
                MilpLazyVerdict::Accept
            };
        }
        MilpLazyVerdict::Reject(cuts.iter().map(|(k, cut)| self.row(*k, cut)).collect())
    }

    fn incumbent_candidate(&self) -> Option<Vec<f64>> {
        self.lock().offer.take()
    }
}

impl Master<'_, '_> {
    /// The caller's rows at the point `x` of the relaxation, of the value `value`. They stay for
    /// the tree.
    fn caller_rows(&self, st: &mut State, x: &[f64], value: f64) -> Vec<GomoryCut> {
        let Some(asking) = &self.asking else {
            return Vec::new();
        };
        let (rounds, last, idle) = &mut st.caller;
        let pays = last.is_none_or(|last| caller_cuts::pays(last, value, idle));
        if *rounds >= caller_cuts::ROOT_ROUNDS || !pays || self.over() {
            return Vec::new();
        }
        (*rounds, *last) = (*rounds + 1, Some(value));
        let n = self.convex.lo.len();
        let (lo, hi) = self.box_of(n);
        let new = asking.rows(x, (&lo, &hi), value, 0);
        let new = new.into_iter().map(|row| HullRow {
            terms: row.cols.into_iter().zip(row.coeffs).collect(),
            rhs: row.rhs,
        });
        // One that is there and still broken by a little.
        let new: Vec<HullRow> = new.filter(|row| !st.hull_rows.contains(row)).collect();
        let rows = new.iter().map(|row| as_cut(row, n)).collect();
        st.hull_rows.extend(new);
        rows
    }
}

impl MilpNodeHook for Master<'_, '_> {
    fn separate_node(&self, x: &[f64]) -> MilpNodeVerdict {
        let st = &mut *self.lock();
        let (cuts, _) = self.separate_at(st, x, at_node);
        let from = st.cuts.len();
        let mut rows = self.keep_rows(st, &cuts);
        st.at_nodes.extend(from..st.cuts.len());
        let modes = self.modes.separate(self.convex, x, &mut st.work);
        let n = self.convex.lo.len();
        rows.extend(modes.iter().map(|row| as_cut(row, n)));
        match rows.is_empty() {
            true => MilpNodeVerdict::None,
            false => MilpNodeVerdict::Cuts(rows),
        }
    }

    fn visit(&self, x: &[f64]) {
        self.look_for_point(x);
    }

    fn more_rows(&self, x: &[f64], at: &HookedNode<'_>) -> Vec<GomoryCut> {
        (self.asking.as_ref()).map_or_else(Vec::new, |asking| asking.at_milp_node(x, at))
    }
}

/// The columns and sides of `A z = b` and the number of columns: `n_struct`, then a slack
/// per inequality.
pub(super) fn working_form(rows: &[LinearRow], n_struct: usize) -> (SparseCols, Vec<f64>, usize) {
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_struct];
    for (i, row) in rows.iter().enumerate() {
        for &(j, a) in &row.terms {
            cols[j].push((i, a));
        }
    }
    let open = rows.iter().enumerate().filter(|(_, row)| !row.eq);
    cols.extend(open.map(|(i, _)| vec![(i, 1.0)]));
    let mut col_ptr = vec![0];
    let (mut row_idx, mut vals) = (Vec::new(), Vec::new());
    for col in &cols {
        for &(i, a) in col {
            row_idx.push(i);
            vals.push(a);
        }
        col_ptr.push(row_idx.len());
    }
    let sides = rows.iter().map(|r| r.rhs).collect();
    let matrix = SparseCols::from_csc(col_ptr, row_idx, vals);
    (matrix, sides, cols.len())
}

/// The violation of a term of value `v` that is cut at a fractional point.
fn at_node(v: f64) -> f64 {
    (NODE_VIOLATION * v.abs()).max(NODE_LEAST)
}

/// The options `solve_milp_with_lazy_cuts` gives the outer-approximation master.
pub(super) fn milp_options(
    n_struct: usize,
    opts: &SolveOptions,
    time_limit_s: Option<f64>,
    initial_incumbent: Option<Vec<f64>>,
    cut_rows: Vec<bool>,
) -> MilpOptions {
    MilpOptions {
        n_struct,
        integer_cols: Vec::new(),
        implied_int_cols: Vec::new(),
        max_stall_nodes: 0,
        max_leaves: 0,
        max_improving_sols: 0,
        incumbent_pool: 0,
        max_work: None,
        max_nodes: opts.max_nodes,
        max_open_nodes: None,
        time_limit_s,
        stall_time_s: None,
        selection: crate::bnb::pool::SelectionStrategy::BestFirst,
        branch_rule: crate::bnb::branching::BranchRule::Reliability,
        rel_gap_max_abs: true, // relative to the value, however small, as `closed`
        gap_obj_offset: 0.0,
        bound_hook: None,
        bound_hook_every: 1,
        orbitopes: None,
        symmetry: None,
        extend_no_incumbent_s: None,
        // The model's value may lie a little above the MILP's at the same point.
        gap_tol: 0.8 * opts.rel_gap,
        abs_gap_tol: Some(0.8 * opts.abs_gap),
        root_cuts: 500,
        cut_rounds: 50,
        restart_rounds: None,
        gmi_cuts: true,
        cmir_cuts: true,
        cut_select: true,
        node_cuts: false,
        max_pool_cuts: 128,
        heuristics: true,
        presolve: true,
        strong_branch: true,
        node_propagation: true,
        reduced_cost_fixing: true,
        sb_max_cands: 6,
        sb_node_budget: 48,
        initial_incumbent,
        objective_cutoff: None,
        node_hook_rounds: 0,
        node_hook_cut_cap: 0,
        // A share of the time (role 2): a deterministic root ends on its round counts.
        root_cut_time_s: (!crate::clock::is_deterministic())
            .then(|| time_limit_s.map_or(15.0, |t| (0.25 * t).clamp(0.5, 15.0))),
        root_cut_noinc_time_s: None,
        convex_terms: None,
        root_cut_prune: true,
        relaxable_rows: Some(cut_rows),
        caller_rechecks_points: false,
        presolve_infeasible_claim: false,
        batched_search: false,
        tree_threads: 1,
        simplex: SimplexOptions {
            tol: 1e-9,
            warm_stall_guard: true,
            // The equations of a model have no slack to stand in for an artificial. rsyn0840m03m
            // lacked 157 of 2674 basic columns, and every strong branch began from nothing.
            expel_zero_artificials: true,
            // Devex: the vertices steepest edge ends at cost more NLPs (#2415).
            dual_dse: false,
            ..SimplexOptions::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintSense, ObjectiveSense};
    use crate::nl_parser::parse_nl_file;

    fn load(name: &str) -> ModelRepr {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../python/tests/data/minlplib_nl"
        );
        parse_nl_file(&format!("{dir}/{name}.nl")).unwrap()
    }

    fn solve(m: &ModelRepr) -> Solution {
        let opts = SolveOptions {
            max_nodes: 100_000,
            ..SolveOptions::default()
        };
        solve_convex(m, &opts, None).unwrap().expect("convex")
    }

    /// Whatever the multipliers and the point are, the bound holds.
    #[test]
    fn a_bound_from_any_multipliers_holds() {
        let mut state = 0x51u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2001) as f64 / 1000.0 - 1.0
        };
        let mut finite = 0;
        for (name, optimum) in [
            ("syn05hfsg", 837.7324009),
            ("flay02m", 37.94733192),
            ("gbd", 2.2),
            ("st_miqp2", 2.0),
            ("st_testgr3", -20.59),
        ] {
            let m = load(name);
            let proven = prove_convex(&m, None).unwrap().expect("convex");
            let convex = proven.parts();
            let mut w = Scratch::default();
            for case in 0..400 {
                let size = 10f64.powi(case % 5 - 2);
                let weight: Vec<f64> = m.constraints.iter().map(|_| size * draw()).collect();
                let (lo, hi) = proven.bounds();
                let x: Vec<f64> = (lo.iter().zip(hi))
                    .map(|(&l, &h)| {
                        let (l, h) = (l.max(-100.0), h.min(100.0));
                        l + 0.5 * (draw() + 1.0) * (h - l)
                    })
                    .collect();
                let bound = convex.dual_bound(&weight, &x, None, &mut w);
                finite += usize::from(bound.is_finite());
                let most = convex.sign * optimum;
                assert!(bound <= most + 1e-6 * most.abs(), "{name} {bound} {most}");
            }
        }
        assert!(finite > 500, "{finite}");
    }

    /// `minlplib.solu` optima, from tangents alone: there is no NLP solver here.
    #[test]
    fn known_optima_are_certified_without_an_nlp_solver() {
        for (name, optimum) in [
            ("syn05hfsg", 837.7324009),
            ("m3", 37.8),
            ("flay02m", 37.94733192),
            ("gbd", 2.2),
            ("st_miqp2", 2.0),
            ("st_testgr3", -20.59),
        ] {
            let m = load(name);
            let s = solve(&m);
            assert_eq!(s.status, SolveStatus::Optimal, "{name} {s:?}");
            assert_eq!(s.method, SolveMethod::Convex);
            let tol = 2e-4 * f64::max(1.0, f64::abs(optimum));
            for v in [s.objective, s.bound] {
                assert!((v.unwrap() - optimum).abs() <= tol, "{name} {s:?}");
            }
            let x = s.x.unwrap();
            assert_eq!(PointCheck::new(&m).unwrap().check(&x).unwrap().x, x);
        }
    }

    #[test]
    fn an_infeasible_model_is_proven_so() {
        // Its cost, held below the optimum.
        let mut m = load("flay02m");
        m.constraints.push(crate::expr::ConstraintRepr {
            body: m.objective,
            sense: ConstraintSense::Le,
            rhs: 37.9,
            name: None,
        });
        let s = solve(&m);
        assert_eq!(s.status, SolveStatus::Infeasible, "{s:?}");
        assert!(s.x.is_none() && s.bound.is_none());
    }

    #[test]
    fn a_nonconvex_or_linear_model_is_left_alone() {
        let opts = SolveOptions::default();
        assert!(solve_convex(&load("nvs13"), &opts, None).unwrap().is_none());
        // Turned round, a strictly convex objective is concave.
        let mut m = load("st_miqp2");
        m.objective_sense = match m.objective_sense {
            ObjectiveSense::Minimize => ObjectiveSense::Maximize,
            ObjectiveSense::Maximize => ObjectiveSense::Minimize,
        };
        assert!(solve_convex(&m, &opts, None).unwrap().is_none());
    }

    #[test]
    fn a_stopped_solve_still_reports_a_valid_bound() {
        let m = load("clay0303hfsg");
        let opts = SolveOptions {
            max_nodes: 3,
            ..SolveOptions::default()
        };
        let s = solve_convex(&m, &opts, None).unwrap().unwrap();
        assert_eq!(s.status, SolveStatus::NodeLimit, "{s:?}");
        assert!(s.bound.unwrap() <= 26669.1095700 * (1.0 + 1e-9));
    }

    #[test]
    fn a_start_is_the_first_point_and_a_flag_stops_the_solve() {
        let m = load("flay02m");
        let best = solve(&m).x.unwrap();
        let run = |opts: SolveOptions| solve_convex(&m, &opts, None);
        let s = run(SolveOptions {
            start: Some(best.clone()),
            max_nodes: 0,
            ..SolveOptions::default()
        });
        assert_eq!(s.unwrap().unwrap().x, Some(best));
        assert!(run(SolveOptions {
            start: Some(vec![0.0]),
            ..SolveOptions::default()
        })
        .is_err());
        let s = run(SolveOptions {
            interrupt: Some(std::sync::Arc::new(AtomicBool::new(true))),
            ..SolveOptions::default()
        });
        let s = s.unwrap().unwrap();
        assert_eq!(s.status, SolveStatus::Interrupted, "{s:?}");
        assert!(s.bound.is_none_or(|b| b <= 37.9474));
    }

    /// Points no worse than the given one, far out in every direction, are in its box; where
    /// they go on without an end it has no side.
    #[test]
    fn a_level_box_holds_every_point_that_is_no_worse() {
        use crate::expr::{BinOp, ExprArena, ExprId, ExprNode, MathFunc, VarInfo};
        let mut state = 0x2933u64;
        let mut draw = move |lo: i32, hi: i32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            f64::from(lo) + ((state >> 9) % (hi - lo + 1) as u64) as f64
        };
        let (mut closed, mut open, mut points, mut far) = (0, 0, 0, 0);
        for case in 0..300 {
            let mut a = ExprArena::new();
            let x: Vec<ExprId> = (0..3)
                .map(|index| {
                    a.add(ExprNode::Variable {
                        name: format!("x{index}"),
                        index,
                        size: 1,
                        shape: vec![],
                    })
                })
                .collect();
            let sum = |a: &mut ExprArena, terms: &[(f64, ExprId)]| {
                let mut all = a.add(ExprNode::Constant(0.0));
                for &(c, right) in terms {
                    let left = a.add(ExprNode::Constant(c));
                    let op = BinOp::Mul;
                    let right = a.add(ExprNode::BinaryOp { op, left, right });
                    let (op, left) = (BinOp::Add, all);
                    all = a.add(ExprNode::BinaryOp { op, left, right });
                }
                all
            };
            let mut terms = Vec::new();
            for _ in 0..1 + case % 3 {
                let form: Vec<(f64, ExprId)> = x.iter().map(|&x| (draw(-2, 2), x)).collect();
                let left = sum(&mut a, &form);
                let right = a.add(ExprNode::Constant(2.0));
                let op = BinOp::Pow;
                let square = a.add(ExprNode::BinaryOp { op, left, right });
                terms.push((0.1 * draw(1, 9), square));
            }
            if case % 4 == 0 {
                let args = vec![sum(&mut a, &[(0.1 * draw(-9, 9), x[case / 4 % 2])])];
                let func = MathFunc::Exp;
                terms.push((1.0, a.add(ExprNode::FunctionCall { func, args })));
            }
            let maximize = case % 5 == 0;
            let sign = if maximize { -1.0 } else { 1.0 };
            terms.extend(x.iter().map(|&x| (0.1 * draw(-9, 9), x)));
            terms.iter_mut().for_each(|t| t.0 *= sign);
            let objective = sum(&mut a, &terms);
            let row: Vec<(f64, ExprId)> = x.iter().map(|&x| (draw(-1, 1), x)).collect();
            let body = sum(&mut a, &row);
            let sense = [
                ConstraintSense::Le,
                ConstraintSense::Ge,
                ConstraintSense::Eq,
            ][case % 3];
            let whole = case % 2 == 0;
            let end = if whole { 1.0 } else { f64::INFINITY };
            let p: Vec<f64> = (0..3)
                .map(|j| {
                    if j == 2 {
                        draw(0, 1)
                    } else {
                        0.5 * draw(-6, 6)
                    }
                })
                .collect();
            let kind = |j| match (whole, j) {
                (true, 2) => VarType::Binary,
                _ => VarType::Continuous,
            };
            let mut m = ModelRepr {
                objective,
                objective_sense: match maximize {
                    true => ObjectiveSense::Maximize,
                    false => ObjectiveSense::Minimize,
                },
                constraints: vec![ConstraintRepr {
                    body,
                    sense,
                    rhs: a.evaluate(body, &p),
                    name: None,
                }],
                variables: (0..3)
                    .map(|j| VarInfo {
                        name: format!("x{j}"),
                        var_type: kind(j),
                        offset: j,
                        size: 1,
                        shape: vec![],
                        lb: vec![if j == 2 { 0.0 } else { f64::NEG_INFINITY }],
                        ub: vec![if j == 2 { end } else { f64::INFINITY }],
                    })
                    .collect(),
                arena: a,
                n_vars: 3,
            };
            m.constraints.truncate(case % 7);
            let Some(proven) = prove_convex(&m, None).unwrap() else {
                continue; // a square may have no variable
            };
            assert!(proven.parts().as_given);
            let value = m.evaluate_objective(&p);
            let Some((lo, hi)) = level_box(&m, proven.bounds(), &p, value, None) else {
                open += 1;
                continue;
            };
            closed += 1;
            let inside = |x: &[f64]| {
                let row = m.constraints.iter().all(|c| {
                    let v = m.evaluate_expr(c.body, x) - c.rhs;
                    match c.sense {
                        ConstraintSense::Le => v <= 0.0,
                        ConstraintSense::Ge => v >= 0.0,
                        ConstraintSense::Eq => v.abs() <= 1e-9,
                    }
                });
                row && sign * m.evaluate_objective(x) <= sign * value && x[2] >= 0.0 && x[2] <= end
            };
            for _ in 0..200 {
                let mut d: Vec<f64> = (0..3).map(|_| draw(-9, 9)).collect();
                if whole {
                    d[2] = 0.0;
                }
                let at =
                    |t: f64| -> Vec<f64> { p.iter().zip(&d).map(|(p, d)| p + t * d).collect() };
                // The last point of the ray that is no worse, or one far out.
                let (mut near, mut out) = (0.0, 1e8);
                if inside(&at(out)) {
                    near = out;
                    far += 1;
                }
                for _ in 0..100 {
                    let mid = 0.5 * near + 0.5 * out;
                    if inside(&at(mid)) {
                        near = mid;
                    } else {
                        out = mid;
                    }
                }
                for (j, v) in at(near).into_iter().enumerate() {
                    let tol = 1e-6 * v.abs().max(1.0);
                    assert!(
                        lo[j] - tol <= v && v <= hi[j] + tol,
                        "{case} {j} {v} {lo:?} {hi:?}"
                    );
                }
                points += usize::from(near > 0.0);
            }
        }
        assert!(closed > 50 && open > 20, "{closed} {open}");
        assert!(points > 5000 && far > 50, "{points} {far}");
    }
}
