//! `abs`, `max` and `min` without their kink.
//!
//! `t >= a, t >= -a` says `t >= |a|`, and where a solution wants `t` as small as the rows
//! allow, `t` is `|a|` there. The same holds for `max`, and for `min` with a `t` that is
//! wanted large. Which way a node is wanted follows from the sense of the objective and of
//! the rows, down through functions that are monotone ([`pulls`]). What is wanted neither
//! way, or both, stays as it is.
//!
//! **For the local solver**, all of them. A solution lies on the kink as a rule (an entry of
//! the lasso that is 0), where Newton's method on `|a|` itself does not converge: POUNCE ran
//! to its limit of 3,000 iterations. A mistake here would cost a point and not a proof, as
//! every point found is judged on the model as it was given.
//!
//! **For the search** ([`as_columns`], a rule of [`crate::rewrite`]), a `max` or `min` with a
//! nonlinear piece or with more than two. The relaxations read `max(a, b)` as
//! `(a + b + |a - b|) / 2`, which is no more than that for two lines, but of two convex
//! functions it is not seen to be convex, and is bounded by a relaxation of each of its
//! three parts. As a column it has a row per piece. For this the functions above a node have
//! a value everywhere, so that `t` can be moved to the node's own value: a point of either
//! model is one of the other, with the same objective or a better one.
//!
//! `DISCOPT_KINK_EPIGRAPH=0` leaves all of them as they are ([`enabled`]).

use crate::logic::{implied_bounds, ROOM};
use crate::model::{add_column, VarData};
use crate::pounce_local::operands;
use crate::rewrite::moved;
use discopt_core::bnb::elementary::Elementary;
use discopt_core::bnb::spatial_build::Func;
use discopt_core::clock::Instant;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr,
    ObjectiveSense, UnOp, VarType,
};
use discopt_core::presolve::fbbt::{forward_propagate, Interval};
use std::ops::Range;

/// One of them as a column.
pub(crate) struct Kink {
    pub(crate) t: usize,
    /// The rows `piece - t`, one per piece.
    pub(crate) rows: Range<usize>,
    /// The largest of the pieces, or the smallest.
    pub(crate) most: bool,
    /// As [`crate::lifted::Use::depth`].
    pub(crate) depth: usize,
}

impl Kink {
    /// Its value from those of its rows at `t = 0`.
    pub(crate) fn value(&self, rows: &[f64]) -> f64 {
        let own = rows[self.rows.clone()].iter().copied();
        match self.most {
            true => own.fold(f64::NEG_INFINITY, f64::max),
            false => own.fold(f64::INFINITY, f64::min),
        }
    }
}

/// Which way a node is wanted: a set of the two below.
pub(crate) type Pull = u8;
/// Smaller is better for the objective, or for a row.
const DOWN: Pull = 1;
/// Larger is.
const UP: Pull = 2;

fn turned(p: Pull) -> Pull {
    match p {
        DOWN => UP,
        UP => DOWN,
        both => both,
    }
}

pub(crate) fn is_abs(node: &ExprNode) -> bool {
    matches!(
        node,
        ExprNode::UnaryOp { op: UnOp::Abs, .. }
            | ExprNode::FunctionCall {
                func: MathFunc::Abs,
                ..
            }
    )
}

/// The sense of the rows `piece - t` that stand for `node` where it is wanted as `pull`
/// says; `None` if it has no kink or that is not the side it can rest on.
pub(crate) fn lifted(node: &ExprNode, pull: Pull) -> Option<ConstraintSense> {
    let several = |wanted: MathFunc| match node {
        ExprNode::FunctionCall { func, args } => *func == wanted && args.len() > 1,
        _ => false,
    };
    match pull {
        DOWN if is_abs(node) || several(MathFunc::Max) => Some(ConstraintSense::Le),
        UP if several(MathFunc::Min) => Some(ConstraintSense::Ge),
        _ => None,
    }
}

/// `model` with columns for the nodes the module's text names, which come after its own in
/// the order their pieces need, and those nodes in `model`; their rows come after its rows.
/// `None` where there are none.
pub(crate) fn as_columns(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> Option<(ModelRepr, Vec<ExprId>)> {
    let old = &model.arena;
    let several = |k: usize| match old.get(ExprId(k)) {
        ExprNode::FunctionCall {
            func: MathFunc::Max | MathFunc::Min,
            args,
        } => args.len() > 2 || (args.len() == 2 && args.iter().any(|&a| !old.is_linear(a))),
        _ => false,
    };
    if !(0..old.len()).any(several) {
        return None;
    }
    let pull = pulls(model, true);
    let sense = |k: usize| lifted(old.get(ExprId(k)), pull[k]).filter(|_| several(k));
    let nodes: Vec<ExprId> = (0..old.len())
        .filter(|&k| sense(k).is_some())
        .map(ExprId)
        .collect();
    if nodes.is_empty() {
        return None;
    }
    let at: Vec<Interval> = (implied_bounds(model, deadline).iter())
        .map(|b| Interval::new(b.0, b.1))
        .collect();
    let mut out = model.clone();
    let mut arena = ExprArena::new();
    let mut place: Vec<ExprId> = Vec::with_capacity(old.len());
    for k in 0..old.len() {
        let node = old.get(ExprId(k)).clone();
        let Some(sense) = sense(k) else {
            place.push(arena.add(moved(node, &place)));
            continue;
        };
        // The value of the node is in here, wherever it is wanted.
        let range = forward_propagate(old, ExprId(k), &at)[k];
        let room = |v: f64| ROOM * v.abs().max(1.0);
        let (lower, upper) = match range.lo <= range.hi {
            true => (range.lo - room(range.lo), range.hi + room(range.hi)),
            false => (f64::NEG_INFINITY, f64::INFINITY),
        };
        let name = format!("kink_{}", out.variables.len());
        let kind = VarType::Continuous;
        let v = VarData { kind, lower, upper };
        let t = add_column(&mut arena, &mut out.variables, name.clone(), v);
        out.n_vars += 1;
        for piece in operands(&node).expect("its pieces are its operands") {
            let less = arena.add(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand: t,
            });
            let terms = vec![place[piece.0], less];
            out.constraints.push(ConstraintRepr {
                body: arena.add(ExprNode::SumOver { terms }),
                sense,
                rhs: 0.0,
                name: Some(name.clone()),
            });
        }
        place.push(t);
    }
    out.objective = place[out.objective.0];
    for c in &mut out.constraints[..model.constraints.len()] {
        c.body = place[c.body.0];
    }
    out.arena = arena;
    Some((out, nodes))
}

/// The switch of the Python side for the same form, default on. Its measurement is in
/// `docs/dev/performance-plan.md`, section 275.
fn enabled() -> bool {
    is_on("DISCOPT_KINK_EPIGRAPH")
}

/// Whether the variable `name` of the environment leaves a method on that is on without it.
pub(crate) fn is_on(name: &str) -> bool {
    match std::env::var(name) {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

/// How each node of `model` is wanted. A node nothing reads is wanted neither way. With
/// `everywhere`, only through functions that have a value for every number, or for those
/// their argument can be. All of them neither way when the form is switched off.
pub(crate) fn pulls(model: &ModelRepr, everywhere: bool) -> Vec<Pull> {
    let arena = &model.arena;
    let mut pull: Vec<Pull> = vec![0; arena.len()];
    if !enabled() {
        return pull;
    }
    pull[model.objective.0] |= match model.objective_sense {
        ObjectiveSense::Minimize => DOWN,
        ObjectiveSense::Maximize => UP,
    };
    for c in &model.constraints {
        pull[c.body.0] |= match c.sense {
            ConstraintSense::Le => DOWN,
            ConstraintSense::Ge => UP,
            ConstraintSense::Eq => DOWN | UP,
        };
    }
    let positive = nonnegative(model);
    // Operands come before their operators.
    for k in (0..arena.len()).rev() {
        let p = pull[k];
        if p == 0 {
            continue;
        }
        let node = arena.get(ExprId(k));
        // One that gets no rule is wanted both ways, as far as is known.
        let mut give = |id: ExprId, how: Option<bool>| {
            pull[id.0] |= match how {
                Some(true) => p,
                Some(false) => turned(p),
                None => DOWN | UP,
            }
        };
        match node {
            ExprNode::BinaryOp { op, left, right } => {
                let (l, r) = (*left, *right);
                // Whether a factor keeps the order.
                let keeps = |id: ExprId| match number(model, id) {
                    Some(v) => Some(v >= 0.0),
                    None => positive[id.0].then_some(true),
                };
                match op {
                    BinOp::Add => [l, r].into_iter().for_each(|id| give(id, Some(true))),
                    BinOp::Sub => {
                        give(l, Some(true));
                        give(r, Some(false));
                    }
                    BinOp::Mul => {
                        give(l, keeps(r));
                        give(r, keeps(l));
                    }
                    BinOp::Div => {
                        give(l, keeps(r));
                        // `l / r` falls in a positive `r` where `l` is.
                        let falls = positive[r.0] && positive[l.0] && !everywhere;
                        give(r, falls.then_some(false));
                    }
                    BinOp::Pow => {
                        let power = number(model, r).filter(|v| *v > 0.0 || !everywhere);
                        let rises = power.and_then(|v| match v {
                            _ if v % 2.0 == 1.0 => Some(true),
                            _ if positive[l.0] => Some(v >= 0.0),
                            _ => None,
                        });
                        give(l, rises);
                        give(r, None);
                    }
                }
            }
            ExprNode::UnaryOp { op, operand } => match op {
                UnOp::Neg => give(*operand, Some(false)),
                UnOp::Abs => give(*operand, positive[operand.0].then_some(true)),
            },
            ExprNode::SumOver { terms } => terms.iter().for_each(|&t| give(t, Some(true))),
            ExprNode::FunctionCall { func, args } => {
                let positive = args.iter().all(|a| positive[a.0]);
                let how = rises(*func, positive).filter(|_| !everywhere || total(*func, positive));
                args.iter().for_each(|&a| give(a, how));
            }
            // Leaves, and what this solver does not take.
            _ => (operands(node).into_iter().flatten()).for_each(|a| give(a, None)),
        }
    }
    pull
}

/// Whether `func` rises or falls in each argument, all of them nonnegative if `positive`.
fn rises(func: MathFunc, positive: bool) -> Option<bool> {
    match func {
        MathFunc::Max | MathFunc::Min => return Some(true),
        _ => {}
    }
    match Func::of(func)? {
        Func::Exp
        | Func::Expm1
        | Func::Log
        | Func::Log2
        | Func::Log10
        | Func::Sqrt
        | Func::Tanh
        | Func::Erf
        | Func::SignedPower(_) => Some(true),
        Func::Abs => positive.then_some(true),
        Func::Sin | Func::Cos | Func::Entropy | Func::Custom(_) => None,
        Func::Elementary(e) => match e {
            Elementary::Atan
            | Elementary::Sinh
            | Elementary::Asin
            | Elementary::Asinh
            | Elementary::Acosh
            | Elementary::Atanh
            | Elementary::Log1p
            | Elementary::Sigmoid
            | Elementary::Softplus
            | Elementary::NormCdf
            | Elementary::LogNormCdf
            | Elementary::Sign => Some(true),
            Elementary::Acos => Some(false),
            Elementary::Cosh => positive.then_some(true),
            Elementary::Tan => None,
        },
    }
}

/// Whether `func` has a value for every number, or for every nonnegative one if `positive`.
fn total(func: MathFunc, positive: bool) -> bool {
    match func {
        MathFunc::Log | MathFunc::Log2 | MathFunc::Log10 => false,
        MathFunc::Asin | MathFunc::Acos | MathFunc::Acosh | MathFunc::Atanh => false,
        MathFunc::Sqrt | MathFunc::Log1p => positive,
        _ => true,
    }
}

/// The number `id` is, if it is one.
fn number(model: &ModelRepr, id: ExprId) -> Option<f64> {
    match model.arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::ConstantArray(v, _) | ExprNode::Parameter { value: v, .. } if v.len() == 1 => {
            Some(v[0])
        }
        _ => None,
    }
}

/// The nodes that are at least 0 wherever they have a value, as far as their form tells.
fn nonnegative(model: &ModelRepr) -> Vec<bool> {
    let arena = &model.arena;
    let mut is = vec![false; arena.len()];
    for k in 0..arena.len() {
        let id = ExprId(k);
        is[k] = match arena.get(id) {
            ExprNode::Variable { index, .. } => {
                model.variables[*index].lb.iter().all(|&l| l >= 0.0)
            }
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add | BinOp::Mul | BinOp::Div => is[left.0] && is[right.0],
                BinOp::Sub => false,
                BinOp::Pow => is[left.0] || number(model, *right).is_some_and(|v| v % 2.0 == 0.0),
            },
            ExprNode::UnaryOp { op, operand } => match op {
                UnOp::Abs => true,
                UnOp::Neg => number(model, *operand).is_some_and(|v| v <= 0.0),
            },
            ExprNode::SumOver { terms } => terms.iter().all(|t| is[t.0]),
            ExprNode::FunctionCall { func, args } => match func {
                MathFunc::Max => args.iter().any(|a| is[a.0]),
                MathFunc::Abs | MathFunc::Exp | MathFunc::Sqrt | MathFunc::Cosh => true,
                MathFunc::Sigmoid | MathFunc::Softplus | MathFunc::Acosh => true,
                MathFunc::NormCdf => true,
                MathFunc::Min
                | MathFunc::Expm1
                | MathFunc::Log1p
                | MathFunc::Tanh
                | MathFunc::Erf
                | MathFunc::Atan
                | MathFunc::Sinh
                | MathFunc::Asinh
                | MathFunc::SignedPower(_) => args.iter().all(|a| is[a.0]),
                _ => false,
            },
            _ => number(model, id).is_some_and(|v| v >= 0.0),
        };
    }
    is
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pounce_local::PounceLocal;
    use crate::{Expr, Model, ObjectiveSense::Minimize, VarType::Continuous};
    use discopt_core::bnb::point_check::PointCheck;
    use discopt_core::bnb::spatial_solve::LocalSolver;
    use std::time::Duration;

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    /// The kinks of a model of `x, y` in `[-3, 3]` with the objective `f`, to be minimised,
    /// and the row `g <= 1`, that become columns.
    fn columns(f: impl Fn(Expr, Expr) -> Expr, g: impl Fn(Expr, Expr) -> Expr) -> usize {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
        let y = m.add_var(Continuous, -3.0, 3.0).unwrap();
        m.set_objective(Minimize, f(x.into(), y.into())).unwrap();
        m.add_constraint(f64::NEG_INFINITY, g(x.into(), y.into()), 1.0)
            .unwrap();
        let m = repr(&m);
        let pull = pulls(&m, false);
        (0..m.arena.len())
            .filter(|&k| lifted(m.arena.get(ExprId(k)), pull[k]).is_some())
            .count()
    }

    #[test]
    fn only_the_side_a_solution_rests_on_is_lifted() {
        let none = |_: Expr, _: Expr| Expr::from(0.0);
        // Wanted small.
        assert_eq!(columns(|x, _| x.abs(), none), 1);
        assert_eq!(columns(|x, y| 2.0 * x.abs() - (-y.abs()), none), 2);
        assert_eq!(columns(|x, y| x.abs().pow(2.0) + y.max(1.0).exp(), none), 2);
        assert_eq!(columns(|x, y| (x.abs() + y.abs()).sqrt(), none), 2);
        assert_eq!(columns(|x, y| (x.abs() + 1.0) * y.abs(), none), 2);
        assert_eq!(columns(none, |x, y| x.clone().max(y.clone()) - x.min(y)), 2);
        assert_eq!(columns(|x, y| 1.0 / (2.0 + x.min(y)), none), 0); // of unknown sign
        assert_eq!(columns(|x, y| 1.0 / (2.0 + x.min(y).exp()), none), 1);
        // One inside the other.
        assert_eq!(columns(|x, y| (x.max(0.5) + y).max(1.0), none), 2);
        // Wanted large, both ways or no one knows.
        assert_eq!(columns(|x, _| -x.abs(), none), 0);
        assert_eq!(columns(|x, y| x.min(y), |x, y| -x.max(y)), 0);
        assert_eq!(columns(|x, y| x.abs() * y, none), 0);
        assert_eq!(columns(|x, _| x.abs().sin(), none), 0);
        assert_eq!(columns(|x, _| x.clone().abs().pow(2.0) - x.abs(), none), 1);
        assert_eq!(columns(|x, y| x.abs().pow(-1.0) + y, none), 0);
    }

    /// `max(f, g)` as a column: the same points and values, for the search and by hand.
    #[test]
    fn as_columns_the_model_is_the_same() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -3.0, 3.0).unwrap();
        let y = m.add_var(Continuous, -3.0, 2.0).unwrap();
        let (a, b) = (|| Expr::from(x), || Expr::from(y));
        // Lines alone stay, as does what is wanted large or under a logarithm.
        let inner = a().abs().max(b()).max(a().max(b()));
        let body = inner.exp() - b().pow(2.0).min(a()) - (a().pow(2.0).max(b()) + 9.0).log();
        m.set_objective(Minimize, body).unwrap();
        let given = repr(&m);
        let (own, nodes) = as_columns(&given, None).unwrap();
        assert_eq!((own.n_vars, nodes.len()), (5, 3));
        assert_eq!(own.constraints.len(), 6);
        for (p, q) in [(-3.0, 1.5), (0.5, -2.0), (3.0, 2.0), (0.0, 0.0)] {
            let mut at = vec![p, q];
            for &id in &nodes {
                at.push(given.evaluate_expr(id, &at[..2]));
            }
            for (v, x) in own.variables.iter().zip(&at) {
                assert!(v.lb[0] <= *x && *x <= v.ub[0], "{} {x}", v.name);
            }
            let same = own.evaluate_objective(&at) - given.evaluate_objective(&at[..2]);
            assert!(same.abs() < 1e-12);
            for c in &own.constraints {
                let v = own.evaluate_expr(c.body, &at);
                assert!(if c.sense == ConstraintSense::Le {
                    v <= 0.0
                } else {
                    v >= 0.0
                });
            }
        }
    }

    /// `min sum (x_j - c_j)^2 + 2 |x_j|` is solved by `x_j = 0` for `|c_j| <= 1`, on the kink.
    /// Its curvature there is that of the squares.
    #[test]
    fn a_solution_on_a_kink_is_found_in_few_iterations() {
        let c = [0.4, -0.9, 2.5, -3.0, 0.0];
        let mut m = Model::new();
        let x: Vec<_> = (c.iter())
            .map(|_| m.add_var(Continuous, -9.0, 9.0).unwrap())
            .collect();
        let terms = x.iter().zip(c).map(|(&x, c)| {
            let off: Expr = x - c;
            off.pow(2.0) + 2.0 * Expr::from(x).abs()
        });
        m.set_objective(Minimize, terms.fold(Expr::from(0.0), |a, b| a + b))
            .unwrap();
        // The terms alone would give 1.5 and -2.
        let row = Expr::from(x[2]).max(-1.0 * x[3]).max(0.5);
        m.add_constraint(f64::NEG_INFINITY, row, 1.75).unwrap();
        let m = repr(&m);
        let mut local = PounceLocal::new(&m).unwrap();
        let time = Duration::from_secs(20);
        let p = local.solve(&[1.0; 5], &[-9.0; 5], &[9.0; 5], time.into());
        let p = p.unwrap();
        for (p, want) in p.iter().zip([0.0, 0.0, 1.5, -1.75, 0.0]) {
            assert!((p - want).abs() < 1e-4, "{p} {want}");
        }
        assert!(PointCheck::new(&m).unwrap().check(&p).is_ok());
        assert!(local.iterations() < 60, "{}", local.iterations());
        // `2 (x3 + 3) - 2 - 0.5 = 0` at -1.75, for the one row the model has.
        let rows = LocalSolver::multipliers(&mut local).unwrap();
        assert_eq!(rows.len(), 1);
        assert!((rows[0] - 0.5).abs() < 1e-4, "{rows:?}");
        let mut curvature = local.curvature().unwrap();
        curvature.retain(|e| e.2 != 0.0);
        assert_eq!(curvature.len(), 5);
        assert!(curvature
            .iter()
            .all(|&(i, j, v)| i == j && (v - 2.0).abs() < 1e-9));
        assert_eq!(local.reduced_costs().unwrap().len(), 5);
    }

    /// The start has each new column at its value, one inside the other included.
    #[test]
    fn the_start_is_on_the_graph() {
        let mut m = Model::new();
        let x = m.add_var(Continuous, -9.0, 9.0).unwrap();
        let y = m.add_var(Continuous, -9.0, 9.0).unwrap();
        let inner = (Expr::from(x) - 1.0).abs() + Expr::from(y).max(x + 1.0);
        m.set_objective(Minimize, inner.max(2.0 * y).exp()).unwrap();
        let mut local = PounceLocal::new(&repr(&m)).unwrap();
        // |-3 - 1| + max(1, -2) = 5
        assert_eq!(local.completed(&[-3.0, 1.0]), [-3.0, 1.0, 4.0, 1.0, 5.0]);
    }
}
