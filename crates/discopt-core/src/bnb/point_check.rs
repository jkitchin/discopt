//! Is a point feasible for the model as declared, and what is it worth there (#2610)?
//!
//! The spatial kernel works on a lifted relaxation, and its acceptance test lets
//! every lifted term miss by a tolerance; those misses compose. A caller with no
//! Python therefore needs its own judge of the kernel's points: [`PointCheck`]
//! evaluates the model's own expressions, not the lift.
//!
//! The test follows `discopt.validation.feasibility.verify_point` and is never
//! looser. Integer columns must be within `1e-5` of an integer and are **rounded
//! before the rows are judged** (a binary at `1e-6` must not buy slack on a big-M
//! row). A row may be violated by at most
//!
//! ```text
//! min( 1e-6 * max(1, |rhs|, max_j |J_ij x_j|),              the row's scale
//!      1e-4 * g + min(1e-12, 1e-4 * max_j |J_ij|) )         the distance to repair it
//! ```
//!
//! where `g` is the violation a move of at most `1e-4` per variable, inside the
//! declared bounds and with integers fixed, can remove per unit moved. The second
//! line rejects a point whose small residual sits on a nearly flat row and is
//! really far from feasible (#1254). Python additionally forgives floating-point
//! cancellation after re-judging the row in exact arithmetic; that is not done
//! here, so such a point is rejected.
//!
//! A point is in the model only where every function and quotient in it has a value, as the
//! search and AMPL take it. Floating point goes on past `1 / 0` and `log 0`, to a finite
//! `max(1 / x, -5)` at `x = 0` that is also another number for `x = -0`.

use crate::bnb::spatial_build::{var_leaf, Func};
use crate::expr::{BinOp, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, UnOp, VarType};
use crate::presolve::fbbt::{forward_propagate_counted, reduce_count_table, FwdScratch, Interval};

/// The LP layer's infinity.
const LP_INF: f64 = 1e20;
/// Absolute residual tolerance on a unit-scale row.
const ABS_TOL: f64 = 1e-6;
/// Integrality tolerance.
const INT_TOL: f64 = 1e-5;
/// Relative slack on a continuous variable's bound.
const BOUND_REL_TOL: f64 = 1e-4;
/// How far, per variable, a point may sit from satisfying a row.
const DISTANCE_TOL: f64 = 1e-4;
/// Residual that arithmetic on a unit-scale row cannot resolve.
const ROW_FLOOR: f64 = 1e-12;

/// A point that passed, with its integers rounded.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedPoint {
    /// The point, one value per scalar variable.
    pub x: Vec<f64>,
    /// The model's own objective at `x`.
    pub objective: f64,
}

/// Judges points of one model. Holds the scratch space, so checking many points
/// allocates only the answers.
pub struct PointCheck<'m> {
    model: &'m ModelRepr,
    lb: Vec<f64>,
    ub: Vec<f64>,
    is_int: Vec<bool>,
    /// Arena ids each root reads, ascending: the arena stores operands before
    /// their operators, so this is an evaluation order. Entry 0 is the objective.
    order: Vec<Vec<usize>>,
    /// The column a node reads, for the nodes that are a scalar variable.
    column: Vec<Option<usize>>,
    val: Vec<f64>,
    adj: Vec<f64>,
    grad: Vec<f64>,
    /// The roots that hold a node without a value for some operands.
    partial: Vec<usize>,
    /// For [`PointCheck::enclosures`].
    counts: Option<Vec<Option<usize>>>,
    boxes: Vec<Interval>,
    scratch: FwdScratch,
}

/// What a box holds, by [`PointCheck::region`].
#[derive(Debug, PartialEq)]
pub(super) enum Region {
    /// No point of the model.
    Empty,
    /// This point and no other.
    Point(CheckedPoint),
    /// Not known.
    Open,
}

/// The operands of a node that is not a scalar variable, or what cannot be
/// evaluated.
pub fn operands(node: &ExprNode) -> Result<Vec<ExprId>, String> {
    match node {
        ExprNode::Constant(_) => Ok(vec![]),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            Ok(vec![])
        }
        ExprNode::BinaryOp { left, right, .. } => Ok(vec![*left, *right]),
        ExprNode::UnaryOp { operand, .. } => Ok(vec![*operand]),
        ExprNode::SumOver { terms } => Ok(terms.clone()),
        ExprNode::FunctionCall { func, args } if Func::of(*func).is_some() && args.len() == 1 => {
            Ok(args.clone())
        }
        ExprNode::FunctionCall { func, args } if takes_several(*func, args.len()) => {
            Ok(args.clone())
        }
        ExprNode::FunctionCall { func, .. } => Err(format!("the function {func:?}")),
        _ => Err("an array-valued expression".into()),
    }
}

/// Whether `func` is a covered function of `n` arguments.
pub fn takes_several(func: MathFunc, n: usize) -> bool {
    match func {
        MathFunc::Min | MathFunc::Max => n > 0,
        MathFunc::Centropy => n == 2,
        _ => false,
    }
}

/// Whether `func` has a pole at `t`.
pub fn pole(func: MathFunc, t: f64) -> bool {
    match func {
        MathFunc::Log | MathFunc::Log2 | MathFunc::Log10 => t == 0.0,
        MathFunc::Log1p => t == -1.0,
        MathFunc::Atanh => t.abs() == 1.0,
        _ => false,
    }
}

/// Whether the node has no value for any operands in `of`: the logarithm of what is never
/// positive, a quotient by 0.
fn never_defined(node: &ExprNode, of: impl Fn(ExprId) -> Interval) -> bool {
    use MathFunc::*;
    let zero = |t: Interval| t.lo == 0.0 && t.hi == 0.0;
    match node {
        ExprNode::BinaryOp { op, left, right } => match op {
            BinOp::Div => zero(of(*right)),
            BinOp::Pow => {
                let (t, p) = (of(*left), of(*right));
                let below = p.hi < 0.0;
                let whole = p.lo != p.hi || p.lo.fract() == 0.0;
                (below && zero(t)) || (!whole && (t.hi < 0.0 || (below && t.hi <= 0.0)))
            }
            _ => false,
        },
        ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
            (Log | Log2 | Log10, [t]) => of(*t).hi <= 0.0,
            (Sqrt | Entropy, [t]) => of(*t).hi < 0.0,
            (Log1p, [t]) => of(*t).hi <= -1.0,
            (Atanh, [t]) => of(*t).hi <= -1.0 || of(*t).lo >= 1.0,
            (Asin | Acos, [t]) => of(*t).hi < -1.0 || of(*t).lo > 1.0,
            (Acosh, [t]) => of(*t).hi < 1.0,
            _ => false,
        },
        _ => false,
    }
}

/// Whether the node has a value for some operands only.
fn is_partial(node: &ExprNode) -> bool {
    use MathFunc::*;
    match node {
        ExprNode::BinaryOp { op, .. } => matches!(op, BinOp::Div | BinOp::Pow),
        ExprNode::FunctionCall { func, .. } => matches!(
            func,
            Log | Log2 | Log10 | Sqrt | Entropy | Log1p | Atanh | Asin | Acos | Acosh
        ),
        _ => false,
    }
}

/// Which argument of a `Min` or `Max` node gives its value, the first of equals.
fn extreme(func: MathFunc, args: &[ExprId], val: &[f64]) -> ExprId {
    let better = |a: f64, b: f64| match func {
        MathFunc::Max => a > b,
        _ => a < b,
    };
    // A NaN is the answer, never passed over.
    (args.iter().copied())
        .reduce(|m, t| {
            let (best, v) = (val[m.0], val[t.0]);
            if !best.is_nan() && (v.is_nan() || better(v, best)) {
                t
            } else {
                m
            }
        })
        .expect("checked by `operands`")
}

impl<'m> PointCheck<'m> {
    /// Prepare to check points of `model`. `Err` names an expression this check
    /// cannot evaluate; it never skips one.
    pub fn new(model: &'m ModelRepr) -> Result<Self, String> {
        let n = model.n_vars;
        let (mut lb, mut ub, mut is_int) = (vec![0.0; n], vec![0.0; n], vec![false; n]);
        for v in &model.variables {
            for k in 0..v.size {
                let j = v.offset + k;
                (lb[j], ub[j]) = declared_bounds(v, k);
                is_int[j] = v.var_type != VarType::Continuous;
            }
        }
        let n_nodes = model.arena.len();
        // The last root that visited each node, so one pass needs no clearing.
        let mut seen = vec![usize::MAX; n_nodes];
        let mut column = vec![None; n_nodes];
        let mut order = Vec::with_capacity(model.constraints.len() + 1);
        let roots =
            std::iter::once(model.objective).chain(model.constraints.iter().map(|c| c.body));
        for (r, root) in roots.enumerate() {
            let mut ids = Vec::new();
            let mut stack = vec![root];
            while let Some(id) = stack.pop() {
                if std::mem::replace(&mut seen[id.0], r) == r {
                    continue;
                }
                ids.push(id.0);
                let node = model.arena.get(id);
                column[id.0] = var_leaf(model, node);
                if column[id.0].is_some() {
                    continue;
                }
                for ch in operands(node)? {
                    if ch.0 >= id.0 {
                        return Err("an expression that precedes its operands".into());
                    }
                    stack.push(ch);
                }
            }
            ids.sort_unstable();
            order.push(ids);
        }
        let is = |k: &usize| is_partial(model.arena.get(ExprId(*k)));
        let partial = (0..order.len()).filter(|&r| order[r].iter().any(is));
        let partial = partial.collect();
        Ok(PointCheck {
            model,
            lb,
            ub,
            is_int,
            order,
            column,
            val: vec![0.0; n_nodes],
            adj: vec![0.0; n_nodes],
            grad: vec![0.0; n],
            partial,
            counts: None,
            boxes: Vec::new(),
            scratch: FwdScratch::new(),
        })
    }

    /// What the box `lo..hi`, one end per scalar variable, holds, where that can be said
    /// without a search.
    pub(super) fn region(&mut self, lo: &[f64], hi: &[f64]) -> Region {
        let ends = self.ends(lo, hi);
        self.set_box(&ends);
        if self.defined_nowhere() {
            return Region::Empty;
        }
        if ends.iter().any(|e| e.0 != e.1) {
            return Region::Open;
        }
        let x: Vec<f64> = ends.iter().map(|e| e.0).collect();
        match self.check(&x) {
            Ok(p) => Region::Point(p),
            Err(_) if self.far_outside(&x) => Region::Empty,
            Err(_) => Region::Open,
        }
    }

    /// Whether the model has a value nowhere in its own box: then it has no point, but for
    /// one a tolerance outside that box.
    pub fn without_value(&mut self) -> bool {
        let ends = self.ends(&self.lb, &self.ub);
        self.set_box(&ends);
        self.defined_nowhere()
    }

    /// The box `lo..hi` with the integers' ends whole.
    fn ends(&self, lo: &[f64], hi: &[f64]) -> Vec<(f64, f64)> {
        // An integer's own box may stop short of it by a rounding.
        let ends = |j: usize| match self.is_int[j] {
            true => ((lo[j] - INT_TOL).ceil(), (hi[j] + INT_TOL).floor()),
            false => (lo[j], hi[j]),
        };
        (0..self.model.n_vars).map(ends).collect()
    }

    /// Take `ends` as the box of [`Self::enclosures`].
    fn set_box(&mut self, ends: &[(f64, f64)]) {
        let end = |v: f64| match v.abs() >= LP_INF {
            true => v * f64::INFINITY,
            false => v,
        };
        // One interval per variable, around those of its elements.
        self.boxes.clear();
        self.boxes.extend(self.model.variables.iter().map(|v| {
            let hull = |h: (f64, f64), e: &(f64, f64)| (h.0.min(end(e.0)), h.1.max(end(e.1)));
            let open = (f64::INFINITY, f64::NEG_INFINITY);
            let (l, u) = ends[v.offset..v.offset + v.size].iter().fold(open, hull);
            Interval::new(l, u)
        }));
    }

    /// The enclosures of root `r` and of what it reads, over the box last set.
    fn enclosures(&mut self, r: usize) -> &[Interval] {
        let model = self.model;
        let counts = (self.counts).get_or_insert_with(|| reduce_count_table(&model.arena));
        let root = match r {
            0 => model.objective,
            _ => model.constraints[r - 1].body,
        };
        forward_propagate_counted(&model.arena, root, &self.boxes, &mut self.scratch, counts)
    }

    /// Whether some function or quotient of the model has a value nowhere in the box last
    /// set: then [`Self::check`] accepts none of its points.
    fn defined_nowhere(&mut self) -> bool {
        let arena = &self.model.arena;
        for at in 0..self.partial.len() {
            let r = self.partial[at];
            self.enclosures(r);
            let of = |t: ExprId| self.scratch.bounds()[t.0];
            let never = |&k: &usize| never_defined(arena.get(ExprId(k)), of);
            if self.order[r].iter().any(never) {
                return true;
            }
        }
        false
    }

    /// Whether `x`, all there is of the box last set, misses a row by more than the `1e-6`
    /// of the row's scale that a point may miss it by, in outward rounding.
    fn far_outside(&mut self, x: &[f64]) -> bool {
        (0..self.model.constraints.len()).any(|i| {
            let (body, sense, rhs) = {
                let c = &self.model.constraints[i];
                (c.body, c.sense, c.rhs)
            };
            let at = self.enclosures(i + 1)[body.0];
            let (over, under) = (at.lo - rhs, rhs - at.hi);
            let missed = match sense {
                ConstraintSense::Le => over,
                ConstraintSense::Ge => under,
                ConstraintSense::Eq => over.max(under),
            };
            if missed <= ABS_TOL {
                return false;
            }
            self.value(i + 1, x);
            let columns = self.gradient(i + 1);
            let terms = columns.into_iter().map(|j| (self.grad[j] * x[j]).abs());
            let scale = terms.fold(rhs.abs().max(1.0), |m, t| if t <= m { m } else { t });
            missed > ABS_TOL * scale
        })
    }

    /// Value of root `r` at `x`, NaN where a function or a quotient in it has none.
    fn value(&mut self, r: usize, x: &[f64]) -> f64 {
        let val = &mut self.val;
        for &k in &self.order[r] {
            if let Some(j) = self.column[k] {
                val[k] = x[j];
                continue;
            }
            val[k] = match self.model.arena.get(ExprId(k)) {
                ExprNode::Constant(v) => *v,
                ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } => v[0],
                ExprNode::BinaryOp { op, left, right } => {
                    let (a, b) = (val[left.0], val[right.0]);
                    match op {
                        BinOp::Add => a + b,
                        BinOp::Sub => a - b,
                        BinOp::Mul => a * b,
                        BinOp::Div if b == 0.0 => f64::NAN,
                        BinOp::Div => a / b,
                        BinOp::Pow if a.is_nan() || b.is_nan() => f64::NAN,
                        BinOp::Pow if a == 0.0 && b < 0.0 => f64::NAN,
                        BinOp::Pow => a.powf(b),
                    }
                }
                ExprNode::UnaryOp { op, operand } => match op {
                    UnOp::Neg => -val[operand.0],
                    UnOp::Abs => val[operand.0].abs(),
                },
                ExprNode::SumOver { terms } => terms.iter().map(|t| val[t.0]).sum(),
                ExprNode::FunctionCall { func, args } => match (func, &args[..]) {
                    (MathFunc::Min | MathFunc::Max, _) => val[extreme(*func, args, val).0],
                    (MathFunc::Centropy, [a, b]) => crate::expr::centropy(val[a.0], val[b.0]),
                    (_, [t]) if pole(*func, val[t.0]) => f64::NAN,
                    _ => {
                        let f = Func::of(*func).expect("checked by `operands`");
                        f.atom().f(val[args[0].0])
                    }
                },
                _ => unreachable!("rejected by `operands`"),
            };
        }
        self.order[r].last().map_or(0.0, |&k| val[k])
    }

    /// Reverse sweep of root `r` after [`Self::value`]: returns the columns it
    /// reads, with the partials left in `self.grad`.
    fn gradient(&mut self, r: usize) -> Vec<usize> {
        let (val, adj, grad) = (&self.val, &mut self.adj, &mut self.grad);
        let order = &self.order[r];
        for &k in order {
            adj[k] = 0.0;
        }
        if let Some(&k) = order.last() {
            adj[k] = 1.0;
        }
        // A variable may own several nodes, so its entry is zeroed before the sweep.
        let mut cols: Vec<usize> = order.iter().filter_map(|&k| self.column[k]).collect();
        cols.sort_unstable();
        cols.dedup();
        for &j in &cols {
            grad[j] = 0.0;
        }
        for &k in order.iter().rev() {
            let w = adj[k];
            if let Some(j) = self.column[k] {
                grad[j] += w;
                continue;
            }
            match self.model.arena.get(ExprId(k)) {
                ExprNode::BinaryOp { op, left, right } => {
                    let (a, b) = (val[left.0], val[right.0]);
                    let (da, db) = match op {
                        BinOp::Add => (1.0, 1.0),
                        BinOp::Sub => (1.0, -1.0),
                        BinOp::Mul => (b, a),
                        BinOp::Div => (1.0 / b, -a / (b * b)),
                        BinOp::Pow => (
                            if b == 0.0 { 0.0 } else { b * a.powf(b - 1.0) },
                            // Zero for a constant exponent; its adjoint is unread.
                            if a > 0.0 { a.powf(b) * a.ln() } else { 0.0 },
                        ),
                    };
                    adj[left.0] += w * da;
                    adj[right.0] += w * db;
                }
                ExprNode::UnaryOp { op, operand } => {
                    adj[operand.0] += match op {
                        UnOp::Neg => -w,
                        UnOp::Abs => w * val[operand.0].signum(),
                    }
                }
                ExprNode::SumOver { terms } => {
                    for t in terms {
                        adj[t.0] += w;
                    }
                }
                ExprNode::FunctionCall { func, args }
                    if matches!(func, MathFunc::Min | MathFunc::Max) =>
                {
                    adj[extreme(*func, args, val).0] += w;
                }
                ExprNode::FunctionCall {
                    func: MathFunc::Centropy,
                    args,
                } => {
                    let (a, b) = (val[args[0].0], val[args[1].0]);
                    adj[args[0].0] += w * ((a / b).ln() + 1.0);
                    adj[args[1].0] -= w * (a / b);
                }
                ExprNode::FunctionCall { func, args } => {
                    let f = Func::of(*func).expect("checked by `operands`");
                    adj[args[0].0] += w * f.atom().fp(val[args[0].0]);
                }
                _ => {}
            }
        }
        cols
    }

    /// The value and the gradient at `x` of the objective (`row` is `None`) or of the body of
    /// a row.
    pub fn linearize(&mut self, row: Option<usize>, x: &[f64]) -> (f64, Vec<(usize, f64)>) {
        let r = row.map_or(0, |r| r + 1);
        let value = self.value(r, x);
        let columns = self.gradient(r);
        let slopes = columns.into_iter().map(|j| (j, self.grad[j])).collect();
        (value, slopes)
    }

    /// Largest violation row `r` may carry at `x`, given that its body must move in
    /// direction `-dir`.
    fn allowance(&mut self, r: usize, x: &[f64], rhs: f64, dir: f64) -> f64 {
        let anchor = ABS_TOL * rhs.abs().max(1.0);
        let cols = self.gradient(r);
        let (mut scale, mut plain, mut room_sum) = (0.0f64, 0.0f64, 0.0f64);
        for j in cols {
            let g = self.grad[j];
            if !g.is_finite() {
                return 0.0;
            }
            plain = plain.max(g.abs());
            scale = scale.max((g * x[j]).abs());
            if g != 0.0 && !self.is_int[j] {
                let room = if g * dir > 0.0 {
                    x[j] - self.lb[j]
                } else {
                    self.ub[j] - x[j]
                };
                room_sum += g.abs() * (room.max(0.0) / DISTANCE_TOL).min(1.0);
            }
        }
        let floor = if plain > 0.0 {
            ROW_FLOOR.min(DISTANCE_TOL * plain)
        } else {
            ROW_FLOOR
        };
        anchor
            .max(ABS_TOL * scale)
            .min(DISTANCE_TOL * room_sum.min(plain) + floor)
    }

    /// Judge `x` (at least one value per scalar variable; the rest is ignored).
    /// `Err` says what fails.
    ///
    /// A value just outside its bounds is moved onto them where the rows allow it: near a
    /// pole the value there is another (`atanh` at `-1 + 6e-15` for a bound of `-1 + 1e-13`:
    /// -16.7 against -15.3).
    pub fn check(&mut self, x: &[f64]) -> Result<CheckedPoint, String> {
        let boxed: Vec<f64> = (x.iter().zip(self.lb.iter().zip(&self.ub)))
            .map(|(&v, (&l, &u))| v.max(l).min(u))
            .collect();
        if boxed[..] != x[..boxed.len()] && x.iter().all(|v| v.is_finite()) {
            // The value as given must be near enough to be moved.
            let near = (0..boxed.len())
                .all(|j| (boxed[j] - x[j]).abs() <= ABS_TOL + BOUND_REL_TOL * boxed[j].abs());
            if near {
                if let Ok(p) = self.judge(&boxed) {
                    return Ok(p);
                }
            }
        }
        self.judge(x)
    }

    /// [`Self::check`] of `x` as it is.
    fn judge(&mut self, x: &[f64]) -> Result<CheckedPoint, String> {
        let n = self.model.n_vars;
        if x.len() < n {
            return Err(format!("the point has {} of {n} values", x.len()));
        }
        let mut x = x[..n].to_vec();
        for (j, v) in x.iter_mut().enumerate() {
            let (l, u) = (self.lb[j], self.ub[j]);
            if !v.is_finite() {
                return Err(format!("variable {j} is not finite"));
            }
            if self.is_int[j] {
                if (*v - v.round()).abs() > INT_TOL {
                    return Err(format!("variable {j} is not integral"));
                }
                *v = v.round();
                if *v < (l - INT_TOL).ceil() || *v > (u + INT_TOL).floor() {
                    return Err(format!("variable {j} is out of bounds"));
                }
            } else if *v < l - (ABS_TOL + BOUND_REL_TOL * l.abs())
                || *v > u + (ABS_TOL + BOUND_REL_TOL * u.abs())
            {
                return Err(format!("variable {j} is out of bounds"));
            }
        }
        for i in 0..self.model.constraints.len() {
            let (sense, rhs) = {
                let c = &self.model.constraints[i];
                (c.sense, c.rhs)
            };
            let residual = self.value(i + 1, &x) - rhs;
            if !residual.is_finite() {
                return Err(format!("constraint {i} has no finite value"));
            }
            let violation = match sense {
                ConstraintSense::Le => residual,
                ConstraintSense::Ge => -residual,
                ConstraintSense::Eq => residual.abs(),
            };
            if violation > 0.0 {
                let allowed = self.allowance(i + 1, &x, rhs, residual.signum());
                if violation > allowed {
                    return Err(format!(
                        "constraint {i} is violated by {violation:.3e} (allowed {allowed:.3e})"
                    ));
                }
            }
        }
        let objective = self.value(0, &x);
        if !objective.is_finite() {
            return Err("the objective has no finite value".into());
        }
        Ok(CheckedPoint { x, objective })
    }
}

/// Bounds of element `k` of a variable; a binary is held to `[0, 1]`.
pub(crate) fn declared_bounds(v: &crate::expr::VarInfo, k: usize) -> (f64, f64) {
    let (l, u) = (v.lb[k], v.ub[k]);
    if v.var_type == VarType::Binary {
        (l.max(0.0), u.min(1.0))
    } else {
        (l, u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{ConstraintRepr, ExprArena, ObjectiveSense, VarInfo};

    /// `min x*y  s.t.  body(x, y) <sense> rhs` with `x` continuous, `y` as given.
    fn model(
        y_type: VarType,
        bounds: [(f64, f64); 2],
        sense: ConstraintSense,
        rhs: f64,
        body: impl Fn(&mut ExprArena, ExprId, ExprId) -> ExprId,
    ) -> ModelRepr {
        let mut arena = ExprArena::new();
        let var = |arena: &mut ExprArena, i: usize| {
            arena.add(ExprNode::Variable {
                name: format!("v{i}"),
                index: i,
                size: 1,
                shape: vec![],
            })
        };
        let (x, y) = (var(&mut arena, 0), var(&mut arena, 1));
        let objective = bin(&mut arena, BinOp::Mul, x, y);
        let body = body(&mut arena, x, y);
        let info = |i: usize, t: VarType| VarInfo {
            name: format!("v{i}"),
            var_type: t,
            offset: i,
            size: 1,
            shape: vec![],
            lb: vec![bounds[i].0],
            ub: vec![bounds[i].1],
        };
        ModelRepr {
            arena,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            constraints: vec![ConstraintRepr {
                body,
                sense,
                rhs,
                name: None,
            }],
            variables: vec![info(0, VarType::Continuous), info(1, y_type)],
            n_vars: 2,
        }
    }

    fn bin(a: &mut ExprArena, op: BinOp, left: ExprId, right: ExprId) -> ExprId {
        a.add(ExprNode::BinaryOp { op, left, right })
    }

    /// Onto its bound where the row allows it, and as given where only that keeps the row.
    #[test]
    fn a_value_just_outside_its_bound_is_moved_onto_it() {
        let sum = |a: &mut ExprArena, x, y| bin(a, BinOp::Add, x, y);
        let outside = 1.0 - 9e-7;
        for (rhs, want) in [(9.0, 1.0), (2.0 * outside, outside)] {
            let bounds = [(1.0, 5.0), (1.0, 5.0)];
            let m = model(VarType::Continuous, bounds, ConstraintSense::Le, rhs, sum);
            let p = PointCheck::new(&m).unwrap().check(&[outside; 2]).unwrap();
            assert_eq!(p.x, [want; 2]);
        }
    }

    #[test]
    fn integers_are_rounded_before_the_rows_are_judged() {
        // x - 1000 z <= 0 with z = 1e-6: the fraction would buy 1e-3 of slack.
        let m = model(
            VarType::Binary,
            [(0.0, 10.0), (0.0, 1.0)],
            ConstraintSense::Le,
            0.0,
            |a, x, y| {
                let k = a.add(ExprNode::Constant(1000.0));
                let ky = bin(a, BinOp::Mul, k, y);
                bin(a, BinOp::Sub, x, ky)
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        assert!(c.check(&[9e-4, 1e-6]).unwrap_err().contains("constraint 0"));
        assert!(c.check(&[0.5, 0.5]).unwrap_err().contains("integral"));
        assert!(c.check(&[0.5, 2.0]).unwrap_err().contains("bounds"));
        let ok = c.check(&[3.0, 1.0 - 1e-6]).unwrap();
        assert_eq!(ok.x, vec![3.0, 1.0]);
        assert_eq!(ok.objective, 3.0);
    }

    #[test]
    fn a_flat_row_does_not_vouch_for_a_distant_point() {
        // 1e-7 * x >= 1e-7 needs x = 1; at x = 0 the residual is only 1e-7.
        let m = model(
            VarType::Continuous,
            [(0.0, 10.0), (0.0, 1.0)],
            ConstraintSense::Ge,
            1e-7,
            |a, x, _| {
                let k = a.add(ExprNode::Constant(1e-7));
                bin(a, BinOp::Mul, k, x)
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        assert!(c.check(&[0.0, 0.0]).is_err());
        assert!(c.check(&[1.0, 0.0]).is_ok());
    }

    #[test]
    fn the_gradient_is_right_for_every_operator() {
        // (x*y - 3)^3 / 2 + x - (-y)
        let m = model(
            VarType::Continuous,
            [(-5.0, 5.0), (-5.0, 5.0)],
            ConstraintSense::Le,
            0.0,
            |a, x, y| {
                let three = a.add(ExprNode::Constant(3.0));
                let two = a.add(ExprNode::Constant(2.0));
                let xy = bin(a, BinOp::Mul, x, y);
                let d = bin(a, BinOp::Sub, xy, three);
                let p = bin(a, BinOp::Pow, d, three);
                let h = bin(a, BinOp::Div, p, two);
                let n = a.add(ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand: y,
                });
                let s = a.add(ExprNode::SumOver { terms: vec![h, x] });
                bin(a, BinOp::Sub, s, n)
            },
        );
        let mut c = PointCheck::new(&m).unwrap();
        let (x, y) = (1.25, -0.75);
        let v = c.value(1, &[x, y]);
        let d: f64 = x * y - 3.0;
        assert!((v - (d.powi(3) / 2.0 + x + y)).abs() < 1e-12);
        let mut cols = c.gradient(1);
        cols.sort_unstable();
        assert_eq!(cols, vec![0, 1]);
        assert!((c.grad[0] - (1.5 * d * d * y + 1.0)).abs() < 1e-12);
        assert!((c.grad[1] - (1.5 * d * d * x + 1.0)).abs() < 1e-12);
    }

    #[test]
    fn an_unknown_function_is_refused_not_skipped() {
        let m = model(
            VarType::Continuous,
            [(0.0, 1.0), (0.0, 1.0)],
            ConstraintSense::Le,
            0.0,
            |a, x, _| call(a, MathFunc::Norm1, x),
        );
        assert!(PointCheck::new(&m).err().unwrap().contains("Norm1"));
    }

    fn call(a: &mut ExprArena, func: MathFunc, arg: ExprId) -> ExprId {
        let args = vec![arg];
        a.add(ExprNode::FunctionCall { func, args })
    }

    const FUNCTIONS: [MathFunc; 12] = [
        MathFunc::Exp,
        MathFunc::Expm1,
        MathFunc::Log,
        MathFunc::Log2,
        MathFunc::Log10,
        MathFunc::Sqrt,
        MathFunc::Sin,
        MathFunc::Cos,
        MathFunc::Tanh,
        MathFunc::Erf,
        MathFunc::Abs,
        MathFunc::Entropy,
    ];

    /// Values against the model's own evaluator, slopes against a difference quotient.
    #[test]
    fn every_function_has_its_value_and_slope() {
        for func in FUNCTIONS {
            // f(x / y)
            let m = model(
                VarType::Continuous,
                [(0.0, 9.0), (0.0, 9.0)],
                ConstraintSense::Le,
                0.0,
                |a, x, y| {
                    let q = bin(a, BinOp::Div, x, y);
                    call(a, func, q)
                },
            );
            let mut c = PointCheck::new(&m).unwrap();
            let body = m.constraints[0].body;
            for p in [[1.3, 2.1], [4.0, 0.7]] {
                assert_eq!(c.value(1, &p), m.evaluate_expr(body, &p), "{func:?}");
                c.gradient(1);
                for j in 0..2 {
                    let (mut up, mut down) = (p, p);
                    up[j] += 1e-6;
                    down[j] -= 1e-6;
                    let d = (m.evaluate_expr(body, &up) - m.evaluate_expr(body, &down)) / 2e-6;
                    assert!((c.grad[j] - d).abs() <= 1e-6 * (1.0 + d.abs()), "{func:?}");
                }
            }
        }
    }

    /// `min`, `max` and `sign` of what has no value have none, here and in the model's own
    /// evaluator, whichever argument it is.
    #[test]
    fn a_missing_value_is_never_passed_over() {
        for func in [MathFunc::Min, MathFunc::Max, MathFunc::Sign] {
            for turned in [false, true] {
                let m = model(
                    VarType::Continuous,
                    [(-9.0, 9.0), (-9.0, 9.0)],
                    ConstraintSense::Le,
                    0.0,
                    |a, x, y| {
                        let log = call(a, MathFunc::Log, x);
                        let args = match (func, turned) {
                            (MathFunc::Sign, _) => return call(a, func, log),
                            (_, false) => vec![log, y],
                            (_, true) => vec![y, log],
                        };
                        a.add(ExprNode::FunctionCall { func, args })
                    },
                );
                let body = m.constraints[0].body;
                let mut c = PointCheck::new(&m).unwrap();
                for x in [[-1.0, 2.0], [-1.0, -2.0]] {
                    assert!(c.value(1, &x).is_nan(), "{func:?} {turned}");
                    assert!(m.evaluate_expr(body, &x).is_nan(), "{func:?} {turned}");
                    assert!(m.arena.evaluate(body, &x).is_nan(), "{func:?} {turned}");
                }
                let x = [0.5, 0.25];
                assert_eq!(c.value(1, &x), m.evaluate_expr(body, &x));
            }
        }
    }

    #[test]
    fn a_point_outside_a_functions_domain_is_rejected() {
        type Body = fn(&mut ExprArena, ExprId) -> ExprId;
        let bodies: [Body; 5] = [
            |a, x| call(a, MathFunc::Log, x),
            |a, x| call(a, MathFunc::Sqrt, x),
            |a, x| call(a, MathFunc::Entropy, x),
            |a, x| {
                let p = a.add(ExprNode::Constant(1.5));
                bin(a, BinOp::Pow, x, p)
            },
            |a, x| {
                let one = a.add(ExprNode::Constant(1.0));
                let x1 = bin(a, BinOp::Add, x, one);
                bin(a, BinOp::Div, one, x1)
            },
        ];
        for body in bodies {
            let m = model(
                VarType::Continuous,
                [(-2.0, 1.0), (0.0, 1.0)],
                ConstraintSense::Le,
                9.0,
                |a, x, _| body(a, x),
            );
            let mut c = PointCheck::new(&m).unwrap();
            assert!(c.check(&[-1.0, 0.0]).unwrap_err().contains("finite"));
            assert!(c.check(&[0.5, 0.0]).is_ok());
        }
    }

    /// Floating point goes on from a pole to a finite value; the model has none there. A
    /// value that only overflows on the way is one.
    #[test]
    fn a_point_at_a_pole_is_rejected() {
        type Body = fn(&mut ExprArena, ExprId) -> ExprId;
        fn power(a: &mut ExprArena, x: ExprId, p: f64) -> ExprId {
            let p = a.add(ExprNode::Constant(p));
            bin(a, BinOp::Pow, x, p)
        }
        let poles: [(Body, &[f64]); 8] = [
            (|a, x| bin(a, BinOp::Div, x, x), &[0.0, -0.0]),
            (|a, x| power(a, x, -1.0), &[0.0, -0.0]),
            (|a, x| power(a, x, -0.5), &[0.0, -0.0]),
            (|a, x| call(a, MathFunc::Log, x), &[0.0, -0.0]),
            (|a, x| call(a, MathFunc::Log2, x), &[0.0]),
            (|a, x| call(a, MathFunc::Log10, x), &[0.0]),
            (|a, x| call(a, MathFunc::Log1p, x), &[-1.0]),
            (|a, x| call(a, MathFunc::Atanh, x), &[-1.0, 1.0]),
        ];
        let round: [Body; 4] = [
            |a, f| {
                let low = a.add(ExprNode::Constant(-5.0));
                let (func, args) = (MathFunc::Max, vec![f, low]);
                a.add(ExprNode::FunctionCall { func, args })
            },
            |a, f| call(a, MathFunc::Tanh, f),
            |a, f| {
                let one = a.add(ExprNode::Constant(1.0));
                bin(a, BinOp::Div, one, f)
            },
            |a, f| power(a, f, 0.0),
        ];
        let of = |body: &dyn Fn(&mut ExprArena, ExprId) -> ExprId| {
            let ends = [(-2.0, 2.0), (0.0, 1.0)];
            let build = |a: &mut ExprArena, x, _| body(a, x);
            model(VarType::Continuous, ends, ConstraintSense::Le, 9.0, build)
        };
        for (f, at) in poles {
            for g in round {
                let m = of(&|a, x| {
                    let inner = f(a, x);
                    g(a, inner)
                });
                let mut c = PointCheck::new(&m).unwrap();
                for &x in at {
                    let why = c.check(&[x, 0.0]).unwrap_err();
                    assert!(why.contains("no finite value"), "{x}: {why}");
                    assert_eq!(c.region(&[x, 0.0], &[x, 1.0]), Region::Empty);
                }
                assert!(c.check(&[0.5, 0.0]).is_ok());
                assert_eq!(c.region(&[-2.0, 0.0], &[2.0, 1.0]), Region::Open);
            }
        }
        let logistic = of(&|a, x| {
            let steep = a.add(ExprNode::Constant(800.0));
            let t = bin(a, BinOp::Mul, steep, x);
            let grown = call(a, MathFunc::Exp, t);
            let one = a.add(ExprNode::Constant(1.0));
            let below = bin(a, BinOp::Add, one, grown);
            bin(a, BinOp::Div, one, below)
        });
        let mut c = PointCheck::new(&logistic).unwrap();
        assert!(c.check(&[2.0, 0.0]).is_ok());
    }

    /// One point left: it is judged, and refused for good only where it misses a row by more
    /// than any point may.
    #[test]
    fn a_box_of_one_point_is_judged() {
        let ends = [(0.0, 4.0), (0.0, 4.0)];
        let of = |rhs| {
            let m = model(
                VarType::Integer,
                ends,
                ConstraintSense::Le,
                rhs,
                |a, x, y| bin(a, BinOp::Add, x, y),
            );
            PointCheck::new(&m)
                .unwrap()
                .region(&[2.0, 3.0], &[2.0, 3.0])
        };
        let Region::Point(p) = of(5.0) else {
            panic!("2 + 3 <= 5")
        };
        assert_eq!((p.objective, p.x), (6.0, vec![2.0, 3.0]));
        assert!(matches!(of(5.0 - 1e-9), Region::Point(_)));
        assert_eq!(of(4.9), Region::Empty);
        // An integer's box is the integers in it.
        let m = model(
            VarType::Integer,
            ends,
            ConstraintSense::Le,
            9.0,
            |a, x, y| bin(a, BinOp::Mul, x, y),
        );
        let mut c = PointCheck::new(&m).unwrap();
        let of = |r| match r {
            Region::Point(p) => p.x[1],
            r => panic!("{r:?}"),
        };
        assert_eq!(of(c.region(&[2.0, 2.4], &[2.0, 3.6])), 3.0);
        assert_eq!(c.region(&[2.0, 2.4], &[2.0, 4.0]), Region::Open);
        assert_eq!(c.region(&[2.0, 3.0], &[2.5, 3.0]), Region::Open);
    }

    /// Where a box is said to hold no value, no point tried has one, over random models.
    #[test]
    fn a_box_without_a_value_is_a_proof() {
        use MathFunc::*;
        let funcs = [
            Log, Log2, Log10, Sqrt, Entropy, Log1p, Atanh, Asin, Acos, Acosh, Abs, Exp, Atan, Sign,
            Min,
        ];
        let state = std::cell::Cell::new(7u64);
        let draw = |n: usize| {
            let mut s = state.get();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            state.set(s);
            (s >> 20) as usize % n
        };
        let (mut said, mut held) = (0, 0);
        for _ in 0..6000 {
            let build = |a: &mut ExprArena, x: ExprId, y: ExprId| {
                let mut ids = vec![x, y];
                for _ in 0..1 + draw(5) {
                    let constant = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0][draw(8)];
                    let c = a.add(ExprNode::Constant(constant));
                    let (left, other) = (ids[draw(ids.len())], ids[draw(ids.len())]);
                    let id = match draw(10) {
                        0 => a.add(ExprNode::SumOver {
                            terms: vec![left, other, c],
                        }),
                        k @ 1..=5 => {
                            let ops = [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div, BinOp::Pow];
                            let right = if k == 5 || draw(3) == 0 { c } else { other };
                            bin(a, ops[k - 1], left, right)
                        }
                        _ => {
                            let func = funcs[draw(funcs.len())];
                            let args = match func {
                                Min => vec![left, other],
                                _ => vec![left],
                            };
                            a.add(ExprNode::FunctionCall { func, args })
                        }
                    };
                    ids.push(id);
                }
                ids[ids.len() - 1]
            };
            let end = || draw(9) as f64 * 0.5 - 2.0;
            let sides = || {
                let (u, v) = (end(), end());
                (u.min(v), u.max(v))
            };
            let boxed = [sides(), sides()];
            let m = model(VarType::Continuous, boxed, ConstraintSense::Le, 0.0, build);
            let mut c = PointCheck::new(&m).unwrap();
            c.set_box(&boxed);
            let said_none = c.defined_nowhere();
            said += usize::from(said_none);
            for k in 0..81 {
                let at = |b: (f64, f64), k: usize| b.0 + (b.1 - b.0) * k as f64 / 8.0;
                let x = [at(boxed[0], k / 9), at(boxed[1], k % 9)];
                let v = c.value(1, &x);
                if said_none {
                    assert!(v.is_nan(), "{v} at {x:?}: {:?}", m.arena);
                } else {
                    held += usize::from(v.is_finite());
                }
            }
        }
        assert!(said > 500 && held > 100_000, "{said} {held}");
    }
}
