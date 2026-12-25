//! Geometric programs in the logarithms of their variables (#2610).
//!
//! A monomial `c x^a y^b` with `c > 0` and positive variables is `exp(ln c + a u + b v)`
//! for `u = ln x` and `v = ln y`. So a sum of them, a posynomial, is convex in `u` and `v`,
//! and `posynomial <= monomial` is `sum exp(..) <= 1` after division. A model whose rows
//! are such, or `monomial = monomial`, and that minimizes a posynomial is convex in the
//! logarithms (Duffin, Peterson and Zener 1967; Boyd et al. 2007). The variables only have
//! to be positive at every feasible point, which the rows may imply.
//!
//! After `discopt/gp` (#2589). Continuous models only.

use crate::linear::gap_closed;
use crate::logic::implied_bounds;
use crate::poly::exact;
use crate::PounceLocal;
use discopt_core::bnb::convex_solve::solve_convex;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_solve::{first_point, Solution, SolveOptions, SolveStatus};
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr,
    ObjectiveSense, UnOp, VarInfo, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

type Q = BigRational;
/// The exponents of a monomial by column.
type Powers = BTreeMap<usize, Q>;

/// Most terms of a body.
const MAX_TERMS: usize = 2000;
/// Largest whole power of a sum that is written out.
const MAX_POWER: usize = 16;
/// Rows are this much looser than given: more than the rounding of a logarithm.
const ROOM: f64 = 1e-12;
/// The solver's infinity.
const INF: f64 = 1e20;

/// `sum c x^a`
#[derive(Clone, Default)]
struct Signomial(BTreeMap<Powers, Q>);

impl Signomial {
    fn term(powers: Powers, c: Q) -> Self {
        let mut out = Signomial::default();
        out.add(powers, c);
        out
    }

    fn add(&mut self, powers: Powers, c: Q) {
        let own = self.0.entry(powers.clone()).or_insert_with(Q::zero);
        *own += c;
        if own.is_zero() {
            self.0.remove(&powers);
        }
    }

    fn plus(mut self, other: &Signomial, by: &Q) -> Option<Self> {
        for (m, c) in &other.0 {
            self.add(m.clone(), c * by);
        }
        (self.0.len() <= MAX_TERMS).then_some(self)
    }

    fn times(&self, other: &Signomial) -> Option<Self> {
        if self.0.len() * other.0.len() > MAX_TERMS {
            return None;
        }
        let mut out = Signomial::default();
        for (a, x) in &self.0 {
            for (b, y) in &other.0 {
                let mut powers = a.clone();
                for (&j, p) in b {
                    let own = powers.entry(j).or_insert_with(Q::zero);
                    *own += p;
                    if own.is_zero() {
                        powers.remove(&j);
                    }
                }
                out.add(powers, x * y);
            }
        }
        Some(out)
    }

    /// The one term this is, if that is positive.
    fn monomial(&self) -> Option<(&Powers, &Q)> {
        let mut all = self.0.iter();
        all.next()
            .filter(|(_, c)| c.is_positive() && self.0.len() == 1)
    }

    /// Of a positive monomial any power, of a sum a small whole one.
    fn power(&self, p: &Q) -> Option<Self> {
        if let Some((powers, c)) = self.monomial() {
            let c = match c.is_one() {
                true => Q::one(),
                false => exact(c.to_f64()?.powf(p.to_f64()?)).filter(|c| c.is_positive())?,
            };
            let powers = powers.iter().map(|(&j, a)| (j, a * p));
            return Some(Self::term(powers.filter(|t| !t.1.is_zero()).collect(), c));
        }
        let whole = p.is_integer().then(|| p.to_usize()).flatten();
        let mut out = Self::term(Powers::new(), Q::one());
        for _ in 0..whole.filter(|&k| k <= MAX_POWER)? {
            out = out.times(self)?;
        }
        Some(out)
    }

    /// The body `root`, read for positive variables.
    fn of(model: &ModelRepr, root: ExprId) -> Option<Self> {
        let arena = &model.arena;
        let mut done: HashMap<usize, Signomial> = HashMap::new();
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if done.contains_key(&id.0) {
                continue;
            }
            let node = arena.get(id);
            if !ready {
                stack.push((id, true));
                match node {
                    ExprNode::Constant(_) | ExprNode::Variable { size: 1, .. } => {}
                    ExprNode::BinaryOp { left, right, .. } => {
                        stack.extend([(*left, false), (*right, false)]);
                    }
                    ExprNode::UnaryOp { operand, .. } => stack.push((*operand, false)),
                    ExprNode::SumOver { terms } => stack.extend(terms.iter().map(|&t| (t, false))),
                    ExprNode::FunctionCall {
                        func: MathFunc::Sqrt,
                        args,
                    } => stack.extend(args.iter().map(|&t| (t, false))),
                    _ => return None,
                }
                continue;
            }
            let of = |id: &ExprId| &done[&id.0];
            let one = Q::one();
            let own = match node {
                ExprNode::Constant(v) => Self::default().plus(&number(exact(*v)?), &one)?,
                ExprNode::Variable { index, .. } => {
                    Self::term(Powers::from([(*index, Q::one())]), Q::one())
                }
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => Self::default().plus(of(operand), &-one)?,
                ExprNode::SumOver { terms } => {
                    let mut sum = Self::default();
                    for t in terms {
                        sum = sum.plus(of(t), &one)?;
                    }
                    sum
                }
                ExprNode::BinaryOp { op, left, right } => match op {
                    BinOp::Add => of(left).clone().plus(of(right), &one)?,
                    BinOp::Sub => of(left).clone().plus(of(right), &-one)?,
                    BinOp::Mul => of(left).times(of(right))?,
                    BinOp::Div => of(left).times(&of(right).power(&-one)?)?,
                    BinOp::Pow => match arena.get(*right) {
                        ExprNode::Constant(p) => of(left).power(&exact(*p)?)?,
                        _ => return None,
                    },
                },
                ExprNode::FunctionCall { args, .. } => {
                    of(args.first()?).power(&Q::new(1.into(), 2.into()))?
                }
                _ => return None,
            };
            done.insert(id.0, own);
        }
        done.remove(&root.0)
    }

    /// `positive - negative` by the signs of the coefficients.
    fn split(self) -> (Self, Self) {
        let (above, below): (BTreeMap<_, _>, BTreeMap<_, _>) =
            self.0.into_iter().partition(|(_, c)| c.is_positive());
        let below = below.into_iter().map(|(m, c)| (m, -c)).collect();
        (Signomial(above), Signomial(below))
    }
}

fn number(c: Q) -> Signomial {
    Signomial::term(Powers::new(), c)
}

/// `model` in the logarithms of its variables, if it is a geometric program.
pub(crate) fn in_logarithms(model: &ModelRepr, deadline: Option<Instant>) -> Option<ModelRepr> {
    let scalar = |v: &VarInfo| v.size == 1 && v.var_type == VarType::Continuous;
    if !model.variables.iter().all(scalar) || model.objective_sense != ObjectiveSense::Minimize {
        return None;
    }
    let (goal, below) = Signomial::of(model, model.objective)?.split();
    if below.0.keys().any(|m| !m.is_empty()) || goal.0.keys().all(|m| m.is_empty()) {
        return None;
    }
    // `sum <= 1` or, for a single term, `sum = 1`
    let mut rows: Vec<(Signomial, bool)> = Vec::new();
    for c in &model.constraints {
        let body = Signomial::of(model, c.body)?.plus(&number(exact(c.rhs)?), &-Q::one())?;
        let (above, below) = body.split();
        let (left, right) = match c.sense {
            ConstraintSense::Ge => (below, above),
            _ => (above, below),
        };
        if left.0.is_empty() && c.sense != ConstraintSense::Eq {
            continue; // `0 <= posynomial`
        }
        right.monomial()?;
        let equation = c.sense == ConstraintSense::Eq;
        if equation {
            left.monomial()?;
        }
        rows.push((left.times(&right.power(&-Q::one())?)?, equation));
    }
    let bounds = implied_bounds(model, deadline);
    if bounds.iter().any(|b| b.0 <= 0.0) {
        return None;
    }

    let mut out = model.clone();
    out.arena = ExprArena::new();
    out.constraints.clear();
    for (v, (l, u)) in out.variables.iter_mut().zip(bounds) {
        v.lb = vec![l.ln() - ROOM * l.ln().abs().max(1.0)];
        v.ub = vec![match u >= INF {
            true => f64::INFINITY,
            false => u.ln() + ROOM * u.ln().abs().max(1.0),
        }];
    }
    let columns: Vec<ExprId> = (out.variables.iter().enumerate())
        .map(|(index, v)| {
            out.arena.add(ExprNode::Variable {
                name: v.name.clone(),
                index,
                size: 1,
                shape: vec![],
            })
        })
        .collect();
    out.objective = sum(&mut out.arena, &columns, &goal.plus(&below, &-Q::one())?)?;
    for (row, equation) in &rows {
        let single = row.monomial().filter(|_| *equation || row.0.len() == 1);
        // `ln (c x^a)` is linear, with 0 on the other side.
        let (body, rhs) = match single {
            Some((m, c)) => (logarithm(&mut out.arena, &columns, m, c)?, 0.0),
            None => (sum(&mut out.arena, &columns, row)?, 1.0),
        };
        let sense = if *equation {
            ConstraintSense::Eq
        } else {
            ConstraintSense::Le
        };
        out.constraints.push(ConstraintRepr {
            body,
            sense,
            rhs: if *equation { rhs } else { rhs + ROOM },
            name: None,
        });
    }
    Some(out)
}

/// `ln (c x^a)`
fn logarithm(arena: &mut ExprArena, columns: &[ExprId], m: &Powers, c: &Q) -> Option<ExprId> {
    let mut terms = Vec::new();
    for (&j, a) in m {
        terms.push(crate::model::scaled(arena, a.to_f64()?, columns[j]));
    }
    let c = c.to_f64().filter(|c| *c > 0.0 && c.is_finite())?.ln();
    if c != 0.0 || terms.is_empty() {
        terms.push(arena.add(ExprNode::Constant(c)));
    }
    Some(crate::model::sum_of(arena, terms))
}

fn sum(arena: &mut ExprArena, columns: &[ExprId], s: &Signomial) -> Option<ExprId> {
    let mut terms = Vec::new();
    for (m, c) in &s.0 {
        terms.push(if m.is_empty() {
            arena.add(ExprNode::Constant(c.to_f64()?))
        } else {
            let args = vec![logarithm(arena, columns, m, c)?];
            let func = MathFunc::Exp;
            arena.add(ExprNode::FunctionCall { func, args })
        });
    }
    Some(crate::model::sum_of(arena, terms))
}

/// The answer to `model` by its logarithmic form, if it has one that the convex method
/// takes. [`SolveStatus::Unresolved`] where the point found there does not close the gap
/// in `model` itself.
pub(crate) fn solve(
    model: &ModelRepr,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Option<Solution> {
    let started = Instant::now();
    let deadline = opts.time_limit.map(|t| started + t);
    let form = in_logarithms(model, deadline)?;
    let mut own = (PounceLocal::new(&form).ok()?)
        .with_options(&opts.local_options)
        .ok()?;
    let mut rest = crate::remaining(opts, started);
    let logarithms = |x: Vec<f64>| -> Vec<f64> { x.into_iter().map(f64::ln).collect() };
    rest.start = (rest.start.take().map(logarithms)).filter(|x| x.iter().all(|v| v.is_finite()));
    let mut found = solve_convex(&form, &rest, Some(&mut own)).ok()??;
    let mut check = PointCheck::new(model).ok()?;
    let point = found.x.take().and_then(|u| {
        let x: Vec<f64> = (u.iter().zip(&model.variables))
            .map(|(u, v)| u.exp().clamp(v.lb[0], v.ub[0]))
            .collect();
        check.check(&x).ok().or_else(|| {
            // Rounding, or a tolerance that is less in the logarithm.
            let mut near = crate::remaining(opts, started);
            near.start = Some(x);
            let s = first_point(model, &near, local).ok()?;
            check.check(&s.x?).ok()
        })
    });
    let closed = (point.as_ref().zip(found.bound))
        .is_some_and(|(p, b)| p.objective <= b || gap_closed(p.objective, b, opts));
    if found.status == SolveStatus::Optimal && !closed {
        found.status = SolveStatus::Unresolved;
    }
    if let Some(p) = &point {
        found.bound = found.bound.map(|b| b.min(p.objective));
    }
    found.objective = point.as_ref().map(|p| p.objective);
    found.x = point.map(|p| p.x);
    Some(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, SolveMethod, Var};

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    fn variables(m: &mut Model, n: usize, low: f64, high: f64) -> Vec<Var> {
        (0..n)
            .map(|_| m.add_var(VarType::Continuous, low, high).unwrap())
            .collect()
    }

    /// The largest box with bounded wall and floor area (Boyd et al. 2007, section 2.4),
    /// as the least `1 / volume`. With the box as wide as it is deep and no bound on the
    /// ratio that holds, `2 h w * 2 + w^2` is all wall and floor.
    #[test]
    fn a_box_of_most_volume() {
        let mut m = Model::new();
        let x = variables(&mut m, 3, 0.1, f64::INFINITY);
        let (h, w, d) = (x[0], x[1], x[2]);
        m.set_objective(ObjectiveSense::Minimize, 1.0 / (h * w * d))
            .unwrap();
        m.add_constraint(f64::NEG_INFINITY, 2.0 * (h * w + h * d), 200.0)
            .unwrap();
        m.add_constraint(f64::NEG_INFINITY, w * d - 60.0, 0.0)
            .unwrap();
        m.add_constraint(1.0, (w + 0.0).pow(1.5) * (d + 0.0).pow(-1.5), 1.0)
            .unwrap();
        let s = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        assert_eq!(s.method, SolveMethod::Convex);
        // Floor and walls both full: `w = d = sqrt 60`, `h = 50 / w`.
        let volume = 60.0 * 50.0 / 60f64.sqrt();
        assert!((s.objective.unwrap() * volume - 1.0).abs() < 1e-3, "{s:?}");
    }

    /// Lower bounds of 0 and a free epigraph variable, positive by the rows only.
    #[test]
    fn the_rows_may_say_what_is_positive() {
        let mut m = Model::new();
        let x = variables(&mut m, 2, 0.0, 50.0);
        let t = m
            .add_var(VarType::Continuous, f64::NEG_INFINITY, f64::INFINITY)
            .unwrap();
        m.add_constraint(2.0, x[0], f64::INFINITY).unwrap();
        m.add_constraint(0.0, x[1] - 3.0 / x[0], f64::INFINITY)
            .unwrap();
        let cost: Expr = x[0] * x[1] * x[1] + 4.0 * (x[0] + 0.0).sqrt() + 5.0 / x[1];
        m.add_constraint(0.0, t - cost, f64::INFINITY).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 1.0 * t).unwrap();
        let base = repr(&m);
        assert!(in_logarithms(&base, None).is_some());
        let s = crate::solve(&base, &SolveOptions::default()).unwrap();
        let mut best = f64::INFINITY;
        for a in (0..=2000).map(|k| 2.0 + 0.01 * f64::from(k)) {
            for b in (0..=2000).map(|k| 3.0 / a + 0.002 * f64::from(k)) {
                best = best.min(a * b * b + 4.0 * a.sqrt() + 5.0 / b);
            }
        }
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!(
            (s.objective.unwrap() - best).abs() < 1e-3 * best,
            "{s:?} {best}"
        );
    }

    #[test]
    fn what_is_no_geometric_program_stays() {
        let form = |m: &Model| in_logarithms(&repr(m), None);
        // A posynomial above another, and an equation of two terms.
        let ends = [
            (1.0, 99.0, true),
            (2.0, f64::INFINITY, false),
            (5.0, 5.0, false),
        ];
        for (low, high, taken) in ends {
            for minus in [0.0, 1.0] {
                let mut m = Model::new();
                let x = variables(&mut m, 2, 1.0, 9.0);
                let row = x[0] * x[1] + if low == 1.0 { 0.0 } else { 1.0 } * x[0];
                m.add_constraint(low, row, high).unwrap();
                let goal = x[0] / x[1] - minus * x[1];
                m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
                assert_eq!(form(&m).is_some(), taken && minus == 0.0, "{low} {minus}");
            }
        }
        // Not positive.
        let mut n = Model::new();
        let x = variables(&mut n, 2, 0.0, 9.0);
        n.set_objective(ObjectiveSense::Minimize, x[0] * x[1] + x[0])
            .unwrap();
        assert!(form(&n).is_none());
    }
}
