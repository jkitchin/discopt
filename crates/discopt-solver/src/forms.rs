//! Functions in the form that suits the range of their argument.
//!
//! - A signed power of something with a known sign is a power, for which there is more to know:
//!   `t^p`, or `-(-t)^p`.
//! - A power of the normal distribution function `F(t)` is `e^(p ln F(t))`, whose logarithm is
//!   concave and of a size that lines can follow. `1 / F(t)` is written so always, and is then
//!   convex; a root only where `t` goes into the tail, as it is concave on the other side.
//! - An angle `atan2(y, x)` is `atan(y / x)` where `x > 0`, and `+-pi/2 - atan(x / y)` where `y`
//!   has a sign. A box on the cut between `pi` and `-pi` is refused: cut into parts, one of them
//!   still has both, so no bound would ever close.
//!
//! The values are those of the model as it was given, and so are its variables and rows. Only an
//! angle has another one just outside the box, by the cut: [`has_angle`] says where a point needs
//! a second look.

use crate::products::{expanded, linearized};
use crate::rewrite::moved;
use crate::shares::reached;
use discopt_core::bnb::spatial_build::{build_spatial_spec, BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::root_box;
use discopt_core::expr::{atan2, BinOp, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp};
use discopt_core::presolve::fbbt::{forward_propagate_into, FwdScratch, Interval};

/// From here down the distribution function is below 3e-7. In a root of it, a difference too small
/// for the rows of a linear program is not small any more.
const TAIL: f64 = -5.0;

/// `model` with the functions in such a form, or `None` where each has the one it should have.
/// `Err` for an angle that may be on the cut. Where the bounds and rows prove that there is no
/// point, no angle has a form and the model stays as it is.
pub(crate) fn by_range(model: &ModelRepr) -> Result<Option<ModelRepr>, BuildRefusal> {
    let old = &model.arena;
    let n = old.len();
    if !(0..n).any(|k| suspect(old, old.get(ExprId(k)))) {
        return Ok(None);
    }
    let declared: Vec<Interval> = (model.variables.iter())
        .flat_map(|v| (v.lb.iter().zip(&v.ub)).map(|(&l, &u)| Interval::new(l, u)))
        .collect();
    let mut scratch = ranges_over(model, &declared);
    if on_the_cut(model, scratch.bounds()).is_some() {
        // The rows may say more than the bounds do.
        let Some((lo, hi)) = root_box(model, None) else {
            return Ok(None);
        };
        let tight: Vec<_> = (lo.into_iter().zip(hi))
            .map(|(l, u)| Interval::new(l, u))
            .collect();
        scratch = ranges_over(model, &tight);
    }
    let ranges = scratch.bounds();
    if let Some((y, x)) = on_the_cut(model, ranges) {
        let shown = |t: ExprId| format!("[{}, {}]", ranges[t.0].lo, ranges[t.0].hi);
        return Err(BuildRefusal {
            kind: RefusalKind::Function,
            detail: format!(
                "atan2(y, x) jumps where y = 0 and x < 0, and the bounds and rows prove neither \
                 x > 0 nor a sign of y: y is in {}, x is in {}",
                shown(y),
                shown(x)
            ),
        });
    }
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
        return Ok(None);
    }
    let mut constraints = model.constraints.clone();
    for c in &mut constraints {
        c.body = at[c.body.0];
    }
    Ok(Some(ModelRepr {
        arena,
        objective: at[model.objective.0],
        objective_sense: model.objective_sense,
        constraints,
        variables: model.variables.clone(),
        n_vars: model.n_vars,
    }))
}

/// Why [`solve`](crate::solve) has no method for an angle of `model` or for a power with a
/// variable exponent, as far as the bounds and rows decide that.
pub(crate) fn refusal(model: &ModelRepr) -> Option<BuildRefusal> {
    let fitted = match by_range(model) {
        Err(why) => return Some(why),
        Ok(fitted) => fitted,
    };
    let model = fitted.as_ref().unwrap_or(model);
    let arena = &model.arena;
    let open = |node: &ExprNode| match node {
        ExprNode::BinaryOp {
            op: BinOp::Pow,
            right,
            ..
        } => !matches!(arena.get(*right), ExprNode::Constant(_)),
        _ => false,
    };
    if !(0..arena.len()).any(|k| open(arena.get(ExprId(k)))) {
        return None;
    }
    // With few values to take, a power of integers is a table, and no method asks for its range.
    if linearized(model, None)
        .or_else(|| expanded(model, None))
        .is_some()
    {
        return None;
    }
    let (lo, hi) = root_box(model, None)?;
    let refused = build_spatial_spec(model, &lo, &hi, None).err()?;
    (refused.kind == RefusalKind::Exponent).then_some(refused)
}

/// The ranges of the expressions that `model` reads. What one root does not read keeps the range
/// it has from another, and the box is the same.
fn ranges_over(model: &ModelRepr, box_: &[Interval]) -> FwdScratch {
    let mut scratch = FwdScratch::new();
    for id in (model.constraints.iter().map(|c| c.body)).chain([model.objective]) {
        forward_propagate_into(&model.arena, id, box_, &mut scratch);
    }
    scratch
}

/// The arguments of an angle that `model` reads and that has no form for its range.
fn on_the_cut(model: &ModelRepr, ranges: &[Interval]) -> Option<(ExprId, ExprId)> {
    (angles(model).into_iter()).find(|&(y, x)| angle(ranges[y.0], ranges[x.0]).is_none())
}

/// Whether `model` reads an angle.
pub(crate) fn has_angle(model: &ModelRepr) -> bool {
    !angles(model).is_empty()
}

/// The arguments of the angles that `model` reads.
fn angles(model: &ModelRepr) -> Vec<(ExprId, ExprId)> {
    let angle = |k: usize| angle_of(model.arena.get(ExprId(k)));
    let mut all: Vec<usize> = (0..model.arena.len())
        .filter(|&k| angle(k).is_some())
        .collect();
    if !all.is_empty() {
        let read = reached(model);
        all.retain(|&k| read[k]);
    }
    all.into_iter().filter_map(angle).collect()
}

/// The arguments `(y, x)`, if `node` is an angle.
fn angle_of(node: &ExprNode) -> Option<(ExprId, ExprId)> {
    match node {
        ExprNode::FunctionCall {
            func: MathFunc::Atan2,
            args,
        } => Some((*args.first()?, *args.get(1)?)),
        _ => None,
    }
}

/// How an angle is written.
enum Angle {
    /// The same everywhere.
    Number(f64),
    /// `atan(y / x)`
    Right,
    /// `turn - atan(x / y)`
    Turned(f64),
}

/// The way for these ranges, if they are off the cut: with the divisor that is a number, or
/// else the one that stays farther away from 0.
fn angle(y: Interval, x: Interval) -> Option<Angle> {
    use std::f64::consts::FRAC_PI_2;
    let fixed = |t: Interval| t.lo == t.hi;
    if fixed(y) && fixed(x) {
        return Some(Angle::Number(atan2(y.lo, x.lo)));
    }
    let ways = [
        (fixed(x), x.lo, Angle::Right),
        (fixed(y), y.lo, Angle::Turned(FRAC_PI_2)),
        (fixed(y), -y.hi, Angle::Turned(-FRAC_PI_2)),
    ];
    let mut best: Option<(bool, f64, Angle)> = None;
    for way in ways.into_iter().filter(|w| w.1 > 0.0) {
        if best.as_ref().is_none_or(|b| (way.0, way.1) > (b.0, b.1)) {
            best = Some(way);
        }
    }
    best.map(|b| b.2)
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
    /// The angle of the point `(x, y)`.
    Angle { y: ExprId, x: ExprId, way: Angle },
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
            MathFunc::SignedPower(_) | MathFunc::Atan2 => true,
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
    if let Some((y, x)) = angle_of(node) {
        // What no root reads has no range, and may stay.
        let way = angle(*ranges.get(y.0)?, *ranges.get(x.0)?)?;
        return Some(Form::Angle { y, x, way });
    }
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
            Form::Angle { y, x, way } => match way {
                Angle::Number(v) => arena.add(ExprNode::Constant(v)),
                Angle::Right => {
                    let ratio = bin(arena, BinOp::Div, at[y.0], at[x.0]);
                    of(arena, MathFunc::Atan, ratio)
                }
                Angle::Turned(by) => {
                    let ratio = bin(arena, BinOp::Div, at[x.0], at[y.0]);
                    let rest = of(arena, MathFunc::Atan, ratio);
                    let by = arena.add(ExprNode::Constant(by));
                    bin(arena, BinOp::Sub, by, rest)
                }
            },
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
        let after = by_range(&before).unwrap();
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
            assert!(by_range(&after).unwrap().is_none(), "case {i} has its form");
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
