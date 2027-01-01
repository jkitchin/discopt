//! Functions in the form that suits the range of their argument.
//!
//! - A signed power of something with a known sign is a power, for which there is more to know:
//!   `t^p`, or `-(-t)^p`.
//! - A power of the normal distribution function `F(t)` is `e^(p ln F(t))`, whose logarithm is
//!   concave and of a size that lines can follow. `1 / F(t)` is written so always, and is then
//!   convex; a root only where `t` goes into the tail, as it is concave on the other side.
//!
//! The values are those of the model as it was given, and so are its variables and rows.

use crate::rewrite::moved;
use discopt_core::expr::{BinOp, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp};
use discopt_core::presolve::fbbt::{forward_propagate_into, FwdScratch, Interval};

/// From here down the distribution function is below 3e-7. In a root of it, a difference too small
/// for the rows of a linear program is not small any more.
const TAIL: f64 = -5.0;

/// `model` with the functions in such a form, or `None` where each has the one it should have.
pub(crate) fn by_range(model: &ModelRepr) -> Option<ModelRepr> {
    let old = &model.arena;
    let n = old.len();
    if !(0..n).any(|k| suspect(old, old.get(ExprId(k)))) {
        return None;
    }
    let box_: Vec<Interval> = (model.variables.iter())
        .flat_map(|v| (v.lb.iter().zip(&v.ub)).map(|(&l, &u)| Interval::new(l, u)))
        .collect();
    let mut scratch = FwdScratch::new();
    for id in (model.constraints.iter().map(|c| c.body)).chain([model.objective]) {
        forward_propagate_into(old, id, &box_, &mut scratch);
    }
    // What one root does not read keeps the range it has from another, and the box is the same.
    let ranges = scratch.bounds();
    let mut arena = ExprArena::new();
    let mut at: Vec<ExprId> = Vec::with_capacity(n);
    let mut changed = false;
    for k in 0..n {
        let node = old.get(ExprId(k));
        let new = match fitting(old, node, ranges) {
            Some(form) => {
                changed = true;
                form.write(&mut arena, &at)
            }
            None => arena.add(moved(node.clone(), &at)),
        };
        at.push(new);
    }
    if !changed {
        return None;
    }
    let mut constraints = model.constraints.clone();
    for c in &mut constraints {
        c.body = at[c.body.0];
    }
    Some(ModelRepr {
        arena,
        objective: at[model.objective.0],
        objective_sense: model.objective_sense,
        constraints,
        variables: model.variables.clone(),
        n_vars: model.n_vars,
    })
}

/// Another form of a node.
enum Form {
    /// `t^p`, where `t` is not negative.
    Power(ExprId, f64),
    /// `-(-t)^p`, where `t` is not positive.
    Mirrored(ExprId, f64),
    /// `factor * e^(p ln F(t))`
    Share {
        factor: Option<ExprId>,
        t: ExprId,
        p: f64,
    },
}

/// The argument of the normal distribution function, if `id` is one.
fn share_of(arena: &ExprArena, id: ExprId) -> Option<ExprId> {
    match arena.get(id) {
        ExprNode::FunctionCall {
            func: MathFunc::NormCdf,
            args,
        } => args.first().copied(),
        _ => None,
    }
}

/// Whether `node` may have another form.
fn suspect(arena: &ExprArena, node: &ExprNode) -> bool {
    match node {
        ExprNode::FunctionCall { func, args } => match func {
            MathFunc::SignedPower(_) => true,
            MathFunc::Sqrt => args.iter().any(|&a| share_of(arena, a).is_some()),
            _ => false,
        },
        ExprNode::BinaryOp { op, left, right } => match op {
            BinOp::Div => share_of(arena, *right).is_some(),
            BinOp::Pow => share_of(arena, *left).is_some(),
            _ => false,
        },
        _ => false,
    }
}

/// The other form of `node`, where it is the better one for an argument in its range.
fn fitting(arena: &ExprArena, node: &ExprNode, ranges: &[Interval]) -> Option<Form> {
    if !suspect(arena, node) {
        return None;
    }
    let power = |base: ExprId, p: f64| {
        let t = share_of(arena, base)?;
        let in_logs = p < 0.0 || (p.fract() != 0.0 && ranges[t.0].lo < TAIL);
        in_logs.then_some(Form::Share { factor: None, t, p })
    };
    match node {
        ExprNode::FunctionCall {
            func: MathFunc::SignedPower(f),
            args,
        } => {
            let (t, p) = (*args.first()?, f.exponent());
            match ranges[t.0] {
                Interval { lo, .. } if lo >= 0.0 => Some(Form::Power(t, p)),
                Interval { hi, .. } if hi <= 0.0 => Some(Form::Mirrored(t, p)),
                _ => None,
            }
        }
        ExprNode::FunctionCall {
            func: MathFunc::Sqrt,
            args,
        } => power(*args.first()?, 0.5),
        ExprNode::BinaryOp { op, left, right } => match (op, arena.get(*right)) {
            (BinOp::Div, _) => Some(Form::Share {
                factor: Some(*left),
                t: share_of(arena, *right)?,
                p: -1.0,
            }),
            (BinOp::Pow, ExprNode::Constant(p)) => power(*left, *p),
            _ => None,
        },
        _ => None,
    }
}

impl Form {
    /// The node, whose operands are at their new places.
    fn write(self, arena: &mut ExprArena, at: &[ExprId]) -> ExprId {
        let bin =
            |a: &mut ExprArena, op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        let neg = |a: &mut ExprArena, operand| {
            a.add(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            })
        };
        let of = |a: &mut ExprArena, func, t| {
            a.add(ExprNode::FunctionCall {
                func,
                args: vec![t],
            })
        };
        match self {
            Form::Power(t, p) => {
                let p = arena.add(ExprNode::Constant(p));
                bin(arena, BinOp::Pow, at[t.0], p)
            }
            Form::Mirrored(t, p) => {
                let t = neg(arena, at[t.0]);
                let p = arena.add(ExprNode::Constant(p));
                let power = bin(arena, BinOp::Pow, t, p);
                neg(arena, power)
            }
            Form::Share { factor, t, p } => {
                let log = of(arena, MathFunc::LogNormCdf, at[t.0]);
                let p = arena.add(ExprNode::Constant(p));
                let exponent = bin(arena, BinOp::Mul, p, log);
                let power = of(arena, MathFunc::Exp, exponent);
                match factor {
                    Some(a) => bin(arena, BinOp::Mul, at[a.0], power),
                    None => power,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, ObjectiveSense::Minimize, VarType::Continuous};

    /// The objective `f(x)` over `[lo, hi]` before and after.
    fn forms(f: impl Fn(Expr) -> Expr, lo: f64, hi: f64) -> (ModelRepr, Option<ModelRepr>) {
        let mut m = Model::new();
        let x = m.add_var(Continuous, lo, hi).unwrap();
        m.set_objective(Minimize, f(x.into())).unwrap();
        let before = crate::kept::Kept::of(&m, None).split().0;
        let after = by_range(&before);
        (before, after)
    }

    fn has(model: &ModelRepr, func: impl Fn(&MathFunc) -> bool) -> bool {
        (0..model.arena.len()).any(|k| {
            matches!(model.arena.get(ExprId(k)), ExprNode::FunctionCall { func: f, .. } if func(f))
        })
    }

    #[test]
    fn a_form_has_the_same_values() {
        type F = fn(Expr) -> Expr;
        let cases: [(F, f64, f64); 9] = [
            (|x| x.signed_pow(1.852), 0.0, 3.0),
            (|x| (x - 4.0).signed_pow(1.852), 0.0, 3.0),
            (|x| (x - 4.0).cbrt() * 2.0, 0.0, 3.0),
            (|x| 1.0 / x.norm_cdf(), -9.0, 3.0),
            (|x| x.clone() / x.norm_cdf(), -1.0, 3.0),
            (|x| x.norm_cdf().pow(-0.5), -1.0, 3.0),
            (|x| x.norm_cdf().pow(-2.0), -1.0, 3.0),
            (|x| x.norm_cdf().sqrt(), -20.0, 3.0),
            (|x| x.norm_cdf().pow(1.5), -20.0, 3.0),
        ];
        let mut compared = 0;
        for (i, (f, lo, hi)) in cases.into_iter().enumerate() {
            let (before, after) = forms(f, lo, hi);
            let after = after.unwrap_or_else(|| panic!("case {i} has a form"));
            assert!(
                !has(&after, |f| matches!(f, MathFunc::SignedPower(_))),
                "case {i}"
            );
            for k in 0..=100 {
                let x = [lo + (hi - lo) * f64::from(k) / 100.0];
                let (a, b) = (before.evaluate_objective(&x), after.evaluate_objective(&x));
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs(),
                    "case {i} at {x:?}: {a} {b}"
                );
                compared += 1;
            }
            assert!(by_range(&after).is_none(), "case {i} has its form");
        }
        assert_eq!(compared, 9 * 101);
    }

    #[test]
    fn what_has_its_form_stays() {
        type F = fn(Expr) -> Expr;
        let cases: [(F, f64, f64); 6] = [
            (|x| x.signed_pow(1.852), -1.0, 3.0),
            (|x| x.norm_cdf().sqrt(), -4.0, 3.0),
            (|x| x.norm_cdf().pow(3.0), -20.0, 3.0),
            (|x| x.norm_cdf().log(), -20.0, 3.0),
            (|x| x.norm_cdf() / 3.0, -20.0, 3.0),
            (|x| x.sin(), -20.0, 3.0),
        ];
        for (i, (f, lo, hi)) in cases.into_iter().enumerate() {
            assert!(forms(f, lo, hi).1.is_none(), "case {i}");
        }
    }
}
