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

use crate::bnb::spatial_build::{var_leaf, Func};
use crate::expr::{BinOp, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, UnOp, VarType};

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

/// [`PointCheck::cleaned`]: most rows it solves for at once (a dense system), and steps.
const CLEAN_ROWS: usize = 400;
const CLEAN_STEPS: usize = 8;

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
        })
    }

    /// Value of root `r` at `x`.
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
                        BinOp::Div => a / b,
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

    /// The most by which `x`, moved into its bounds and its integers rounded, misses a row,
    /// relative to `max(1, |body|)`; infinite where a row has no value there.
    pub fn miss(&mut self, x: &[f64]) -> f64 {
        let x: Vec<f64> = (0..self.model.n_vars)
            .map(|j| {
                let v = x[j].max(self.lb[j]).min(self.ub[j]);
                if self.is_int[j] {
                    v.round()
                } else {
                    v
                }
            })
            .collect();
        let mut most = 0.0f64;
        for i in 0..self.model.constraints.len() {
            let body = self.value(i + 1, &x);
            let c = &self.model.constraints[i];
            let out = match c.sense {
                ConstraintSense::Le => body - c.rhs,
                ConstraintSense::Ge => c.rhs - body,
                ConstraintSense::Eq => (body - c.rhs).abs(),
            };
            if !out.is_finite() {
                return f64::INFINITY;
            }
            most = most.max(out / body.abs().max(1.0));
        }
        most
    }

    /// `p` moved onto the rows it misses, or `None` where that is not reached (#2925).
    ///
    /// A row may be missed by a tolerance, and a point of the relaxation uses it: its
    /// objective is then better than that of any point which keeps the rows, by the tolerance
    /// times the row's multiplier. A search that takes that value for its incumbent stops too
    /// early for the point it can report, and `Model.solve()`, which repairs the point
    /// it publishes, had to withdraw proofs for it (`ex8_5_6`: 2.4e-7 of a row, 5.9e-7
    /// of the objective, a gap of 1e-6 to close).
    ///
    /// The steps are those of `discopt.validation.feasibility.repair_point`: Newton's on the
    /// rows that are missed by more than rounding and on every equality, each the shortest one,
    /// with the integers fixed and the continuous variables in their bounds. The result
    /// misses no row by more than rounding.
    pub fn cleaned(&mut self, p: &CheckedPoint) -> Option<CheckedPoint> {
        let rows = self.model.constraints.len();
        let mut x: Vec<f64> = (p.x.iter().zip(self.lb.iter().zip(&self.ub)))
            .map(|(&v, (&l, &u))| v.max(l).min(u))
            .collect();
        let mut free: Vec<bool> = (0..x.len())
            .map(|j| !self.is_int[j] && self.lb[j] < self.ub[j])
            .collect();
        let mut active: Vec<bool> = (self.model.constraints.iter())
            .map(|c| c.sense == ConstraintSense::Eq)
            .collect();
        for step in 0..=CLEAN_STEPS {
            // The rows to solve for: what their body must change by, and their slopes.
            let mut system: Vec<(f64, Vec<(usize, f64)>)> = Vec::new();
            let mut missed = false;
            for (i, active) in active.iter_mut().enumerate().take(rows) {
                let (sense, rhs) = {
                    let c = &self.model.constraints[i];
                    (c.sense, c.rhs)
                };
                let body = self.value(i + 1, &x);
                let residual = body - rhs;
                if !residual.is_finite() {
                    return None;
                }
                let out = match sense {
                    ConstraintSense::Le => residual,
                    ConstraintSense::Ge => -residual,
                    ConstraintSense::Eq => residual.abs(),
                };
                if out <= 0.0 && !*active {
                    continue;
                }
                let cols = self.gradient(i + 1);
                let slopes: Vec<(usize, f64)> =
                    cols.into_iter().map(|j| (j, self.grad[j])).collect();
                let size: f64 = slopes.iter().map(|&(j, g)| (g * x[j]).abs()).sum();
                let noise = 16.0 * f64::EPSILON * (size + body.abs() + rhs.abs());
                if !noise.is_finite() {
                    return None;
                }
                missed |= out > noise;
                *active |= out > noise;
                if *active {
                    let slopes = slopes.into_iter().filter(|e| free[e.0] && e.1 != 0.0);
                    system.push((-residual, slopes.collect()));
                }
            }
            if !missed {
                // Nothing to do at the first look: the point is clean as it is.
                return (step > 0).then(|| self.judge(&x).ok()).flatten();
            }
            if step == CLEAN_STEPS || system.len() > CLEAN_ROWS {
                return None;
            }
            for (j, d) in shortest_step(system, x.len()) {
                let v = x[j] + d;
                x[j] = v.max(self.lb[j]).min(self.ub[j]);
                // A variable that would leave its box stays at its bound.
                free[j] &= x[j] == v;
            }
        }
        None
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

/// The shortest `d` with `sum_j a_j d_j = r` for each row `(r, a)`, as column and value: `A' y`
/// with `A A' y = r` by a Cholesky factorisation that leaves out rows which depend on the
/// ones before.
fn shortest_step(rows: Vec<(f64, Vec<(usize, f64)>)>, n: usize) -> Vec<(usize, f64)> {
    const DEPENDENT: f64 = 1e-12; // the share of a row of length 1 that is new
    let unit = |(r, a): (f64, Vec<(usize, f64)>)| {
        let length = a.iter().map(|e| e.1 * e.1).sum::<f64>().sqrt();
        let scaled = a.into_iter().map(|(j, v)| (j, v / length)).collect();
        (length > 0.0 && length.is_finite()).then_some((r / length, scaled))
    };
    let rows: Vec<(f64, Vec<(usize, f64)>)> = rows.into_iter().filter_map(unit).collect();
    let k = rows.len();
    let mut dense = vec![0.0; n];
    // Row `i` of the factor, up to its diagonal; empty for a row that was left out.
    let mut factor: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut y = vec![0.0; k];
    for (i, (r, a)) in rows.iter().enumerate() {
        a.iter().for_each(|&(j, v)| dense[j] = v);
        let mut own = vec![0.0; i + 1];
        for (h, (_, other)) in rows.iter().enumerate().take(i + 1) {
            if h < i && factor[h].is_empty() {
                continue;
            }
            let mut v: f64 = other.iter().map(|&(j, w)| w * dense[j]).sum();
            let above: &[f64] = if h < i { &factor[h] } else { &own };
            v -= (0..h).map(|g| own[g] * above[g]).sum::<f64>();
            own[h] = if h < i { v / factor[h][h] } else { v };
        }
        a.iter().for_each(|&(j, _)| dense[j] = 0.0);
        if own[i] > DEPENDENT {
            own[i] = own[i].sqrt();
            y[i] = (r - (0..i).map(|g| own[g] * y[g]).sum::<f64>()) / own[i];
            factor.push(own);
        } else {
            factor.push(Vec::new());
        }
    }
    for i in (0..k).rev() {
        if factor[i].is_empty() {
            continue;
        }
        y[i] /= factor[i][i];
        for g in 0..i {
            y[g] -= factor[i][g] * y[i];
        }
    }
    let mut moved = vec![false; n];
    for ((_, a), &y) in rows.iter().zip(&y) {
        for &(j, v) in a {
            dense[j] += v * y;
            moved[j] = true;
        }
    }
    (0..n)
        .filter(|&j| moved[j])
        .map(|j| (j, dense[j]))
        .collect()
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

    /// The largest miss of the one row `x*y >= 2` at `p`, and the objective there.
    fn miss(p: &CheckedPoint) -> f64 {
        2.0 - p.x[0] * p.x[1]
    }

    #[test]
    fn a_point_that_uses_the_tolerance_is_moved_onto_its_row() {
        // min x*y s.t. x*y >= 2: the row's tolerance is worth as much of the objective.
        let m = model(
            VarType::Continuous,
            [(0.0, 4.0), (0.0, 4.0)],
            ConstraintSense::Ge,
            2.0,
            |a, x, y| bin(a, BinOp::Mul, x, y),
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0, 2.0 - 5e-7]).unwrap();
        assert!(miss(&p) > 4e-7);
        let clean = c.cleaned(&p).unwrap();
        assert!(miss(&clean) <= 1e-14, "{}", miss(&clean));
        assert!(clean.objective >= 2.0 - 1e-14);
        // The shortest way there: along the row's gradient (2, 1).
        let (dx, dy) = (clean.x[0] - 1.0, clean.x[1] - (2.0 - 5e-7));
        assert!((dx - 2e-7).abs() < 1e-12 && (dy - 1e-7).abs() < 1e-12);
        // It has nothing left to do for the result, nor for a point inside the row.
        assert!(c.cleaned(&clean).is_none());
        let inside = c.check(&[2.0, 2.0]).unwrap();
        assert!(c.cleaned(&inside).is_none());
    }

    #[test]
    fn integers_and_bounds_hold_while_a_point_is_moved() {
        let product = |a: &mut ExprArena, x, y| bin(a, BinOp::Mul, x, y);
        let bounds = [(0.0, 1.0), (0.0, 4.0)];
        // y is an integer, so x moves alone.
        let m = model(
            VarType::Integer,
            [(0.0, 4.0), (0.0, 4.0)],
            ConstraintSense::Ge,
            2.0,
            product,
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0 - 2e-7, 2.0]).unwrap();
        let clean = c.cleaned(&p).unwrap();
        assert_eq!(clean.x[1], 2.0);
        assert!((clean.x[0] - 1.0).abs() < 1e-14);
        // x stands on its upper bound, so y moves alone after the first step.
        let m = model(
            VarType::Continuous,
            bounds,
            ConstraintSense::Ge,
            2.0,
            product,
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = c.check(&[1.0, 2.0 - 5e-7]).unwrap();
        let clean = c.cleaned(&p).unwrap();
        assert_eq!(clean.x[0], 1.0);
        assert!((clean.x[1] - 2.0).abs() < 1e-14);
        // Where no point keeps the row, there is none to give: x*y < 2 on this box.
        let tight = [(0.0, 1.0), (0.0, 2.0 - 5e-7)];
        let m = model(
            VarType::Continuous,
            tight,
            ConstraintSense::Ge,
            2.0,
            product,
        );
        let mut c = PointCheck::new(&m).unwrap();
        let p = CheckedPoint {
            x: vec![1.0, 2.0 - 5e-7],
            objective: 2.0 - 5e-7,
        };
        assert!(c.cleaned(&p).is_none());
    }

    #[test]
    fn the_shortest_step_solves_dependent_rows_together() {
        // x + y = 3 twice (once scaled) and x - z = 1.
        let rows = vec![
            (3.0, vec![(0, 1.0), (1, 1.0)]),
            (30.0, vec![(0, 10.0), (1, 10.0)]),
            (1.0, vec![(0, 1.0), (2, -1.0)]),
        ];
        let mut d = [0.0; 4];
        for (j, v) in shortest_step(rows, 4) {
            d[j] = v;
        }
        assert!((d[0] + d[1] - 3.0).abs() < 1e-12 && (d[0] - d[2] - 1.0).abs() < 1e-12);
        // The minimum-norm solution of the two rows, by hand.
        let want = [4.0 / 3.0, 5.0 / 3.0, 1.0 / 3.0, 0.0];
        assert!(
            d.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12),
            "{d:?}"
        );
        assert!(shortest_step(vec![(1.0, vec![])], 2).is_empty());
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
}
