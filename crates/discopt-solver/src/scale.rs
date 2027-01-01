//! A model without a scale of its own, by the faces of its box.
//!
//! Let `f(t x) = t^d f(x)` for every `t > 0`, with `d > 0`, and let every row that holds at `x`
//! hold at `x / t` for `t <= 1`. If the box has the origin on or beyond the near end of every
//! variable, then each of its points but the origin is `t z` with `0 < t <= 1` and `z` in the box,
//! on one of the faces that `x / t` reaches first as `t` falls: a variable at the end that is
//! farther from 0. So
//!
//! ```text
//! min over the box  >=  min(0, least value on those faces)
//! ```
//!
//! and equal where the right side is negative. A face has a variable less, and above all it has
//! one point of each ray. Where the least value is 0 and is taken at some `x`, it is taken along
//! all of `t x`, and a search of the box has to split the ray to the end: three variables of a
//! Gibbs energy (`ex6_2_13` of MINLPLib with its balances priced) keep a gap over 76,000 nodes, and
//! the three faces take 979 together (`docs/dev/performance-plan.md`, section 311).
//!
//! A sum `x ln x + y ln y - (x + y) ln (x + y)` has degree 1 although no term of it has: each
//! grows by `t ln t` times something linear, and these cancel. [`Grade`] keeps that part. What is
//! left of it by rounding goes into the bound, as `-1/e <= t ln t <= 0`.
//!
//! The energy of a mixture that splits into phases is made of such functions, and that its
//! tangent plane lies below them is the test for equilibrium (Michelsen 1982). They come out of
//! [`crate::linked`] one by one.

use discopt_core::bnb::point_check::{operands, CheckedPoint, PointCheck};
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{Solution, SolveMethod, SolveOptions, SolveStatus};
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp, VarType,
};
use std::collections::{BTreeMap, BTreeSet};

/// Most faces, each a search of its own.
const FACES: usize = 8;
/// Most nodes for a face, so that one that stalls ends without a time limit as well.
const NODES: usize = 50_000;
/// Of the time, where the faces are to be done with an equal part each, and where those are that did
/// not get done in it and are searched again.
const TIME: [f64; 2] = [0.5, 0.85];
/// Of the absolute gap, the most that rounding in the factors may take.
const ROUNDING: f64 = 0.1;

/// A sum of factors, and by how much rounding can have moved it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Factor {
    value: f64,
    off: f64,
}

impl Factor {
    fn of(value: f64) -> Factor {
        Factor { value, off: 0.0 }
    }

    /// `value` as computed by one operation from numbers that are off by `off` together.
    fn rounded(value: f64, off: f64) -> Factor {
        let off = off + value.abs() * f64::EPSILON;
        Factor {
            value,
            off: if off > 0.0 { off.next_up() } else { 0.0 },
        }
    }

    fn plus(self, other: Factor) -> Factor {
        Factor::rounded(self.value + other.value, self.off + other.off)
    }

    fn times(self, other: Factor) -> Factor {
        let off = self.value.abs() * other.off + other.value.abs() * self.off;
        Factor::rounded(self.value * other.value, off + self.off * other.off)
    }
}

/// `sum_j c_j x_j`.
type Linear = BTreeMap<usize, Factor>;

fn scaled(sum: &Linear, by: Factor) -> Linear {
    sum.iter().map(|(&j, c)| (j, c.times(by))).collect()
}

fn added(mut a: Linear, b: &Linear) -> Linear {
    for (&j, &c) in b {
        let at = a.entry(j).or_insert(Factor::of(0.0));
        *at = at.plus(c);
    }
    a
}

/// What an expression is, as far as it matters here.
#[derive(Clone, Debug, PartialEq)]
enum Form {
    Number(Factor),
    Linear(Linear),
    Other,
}

/// The `g` of a [`Grade`].
#[derive(Clone, Debug, PartialEq)]
enum Drift {
    None,
    Number(Factor),
    Linear(Linear),
}

/// `e(t x) = t^degree (e(x) + ln(t) g(x))` for every `t > 0`.
#[derive(Clone, Debug, PartialEq)]
struct Grade {
    degree: f64,
    drift: Drift,
    form: Form,
}

impl Grade {
    fn plain(degree: f64) -> Grade {
        Grade {
            degree,
            drift: Drift::None,
            form: Form::Other,
        }
    }

    fn number(value: Factor) -> Grade {
        Grade {
            form: Form::Number(value),
            ..Grade::plain(0.0)
        }
    }

    /// 0 has every degree.
    fn is_zero(&self) -> bool {
        self.form == Form::Number(Factor::of(0.0))
    }

    fn steady(&self) -> bool {
        self.drift == Drift::None
    }

    fn negative(self) -> Grade {
        self.times(&Grade::number(Factor::of(-1.0)))
            .expect("a number has no drift")
    }

    fn plus(self, other: &Grade) -> Option<Grade> {
        if other.is_zero() {
            return Some(self);
        }
        if self.is_zero() {
            return Some(other.clone());
        }
        if self.degree != other.degree {
            return None;
        }
        let drift = match (self.drift, &other.drift) {
            (Drift::None, d) => d.clone(),
            (d, Drift::None) => d,
            (Drift::Number(a), Drift::Number(b)) => Drift::Number(a.plus(*b)),
            (Drift::Linear(a), Drift::Linear(b)) => Drift::Linear(added(a, b)),
            _ => return None,
        };
        let form = match (self.form, &other.form) {
            (Form::Number(a), Form::Number(b)) => Form::Number(a.plus(*b)),
            (Form::Linear(a), Form::Linear(b)) => Form::Linear(added(a, b)),
            _ => Form::Other,
        };
        Some(Grade {
            degree: self.degree,
            drift,
            form,
        })
    }

    fn times(&self, other: &Grade) -> Option<Grade> {
        if self.is_zero() || other.is_zero() {
            return Some(Grade::number(Factor::of(0.0)));
        }
        let form = match (&self.form, &other.form) {
            (Form::Number(a), Form::Number(b)) => Form::Number(a.times(*b)),
            (Form::Number(a), Form::Linear(b)) | (Form::Linear(b), Form::Number(a)) => {
                Form::Linear(scaled(b, *a))
            }
            _ => Form::Other,
        };
        // (a + ln(t) g) b = a b + ln(t) g b, and two of them would give a square of ln(t).
        let (steady, moving) = match (self.steady(), other.steady()) {
            (_, true) => (other, self),
            (true, false) => (self, other),
            (false, false) => return None,
        };
        let drift = match (&moving.drift, &steady.form) {
            (Drift::None, _) => Drift::None,
            (Drift::Number(g), Form::Number(b)) => Drift::Number(g.times(*b)),
            (Drift::Number(g), Form::Linear(b)) => Drift::Linear(scaled(b, *g)),
            (Drift::Linear(g), Form::Number(b)) => Drift::Linear(scaled(g, *b)),
            _ => return None,
        };
        Some(Grade {
            degree: sum(self.degree, other.degree)?,
            drift,
            form,
        })
    }

    fn over(&self, other: &Grade) -> Option<Grade> {
        if let Form::Number(b) = other.form {
            // Of the divisor only what was rounded away before this is off.
            let inverse = 1.0 / b.value;
            if b.off > 0.5 * b.value.abs() || !inverse.is_finite() {
                return None;
            }
            let off = 2.0 * b.off * inverse * inverse;
            return self.times(&Grade::number(Factor::rounded(inverse, off)));
        }
        if self.is_zero() {
            return Some(self.clone());
        }
        (self.steady() && other.steady())
            .then(|| sum(self.degree, -other.degree).map(Grade::plain))?
    }

    fn to_the(&self, power: f64) -> Option<Grade> {
        (self.steady() && !self.is_zero()).then(|| product(self.degree, power).map(Grade::plain))?
    }

    /// `ln x`, times `unit`.
    fn log(&self, unit: Factor) -> Option<Grade> {
        if !self.steady() {
            return None;
        }
        let drift = match self.degree {
            0.0 => Drift::None,
            d => Drift::Number(Factor::of(d).times(unit)),
        };
        Some(Grade {
            drift,
            ..Grade::plain(0.0)
        })
    }
}

/// `a + b`, where it is not rounded.
fn sum(a: f64, b: f64) -> Option<f64> {
    let s = a + b;
    let part = s - a;
    ((a - (s - part)) + (b - part) == 0.0 && s.is_finite()).then_some(s)
}

/// `a * b`, where it is not rounded.
fn product(a: f64, b: f64) -> Option<f64> {
    let p = a * b;
    (a.mul_add(b, -p) == 0.0 && p.is_finite()).then_some(p)
}

/// `f`, whose arguments are `args`.
fn call(f: &MathFunc, args: &[&Grade]) -> Option<Grade> {
    let one = Factor::of(1.0);
    let same = || {
        let d = args.first()?.degree;
        (args.iter())
            .all(|a| a.steady() && a.degree == d && !a.is_zero())
            .then_some(d)
    };
    Some(match (f, args) {
        (MathFunc::Log, [a]) => a.log(one)?,
        (MathFunc::Log2, [a]) => a.log(Factor::rounded(std::f64::consts::LOG2_E, 1e-15))?,
        (MathFunc::Log10, [a]) => a.log(Factor::rounded(std::f64::consts::LOG10_E, 1e-15))?,
        (MathFunc::Entropy, [a]) => a.times(&a.log(one)?)?,
        (MathFunc::Centropy, [a, b]) => a.times(&a.over(b)?.log(one)?)?,
        (MathFunc::Sqrt, [a]) => a.to_the(0.5)?,
        (MathFunc::Abs, [a]) => a.to_the(1.0)?,
        (MathFunc::SignedPower(f), [a]) => a.to_the(f.exponent())?,
        (MathFunc::Sign, [a]) if a.steady() => Grade::plain(0.0),
        (
            MathFunc::Min
            | MathFunc::Max
            | MathFunc::Norm1
            | MathFunc::Norm2
            | MathFunc::NormInf
            | MathFunc::NormP(_),
            _,
        ) => Grade::plain(same()?),
        (MathFunc::Prod, [first, rest @ ..]) => {
            (rest.iter()).try_fold((*first).clone(), |a, b| a.times(b))?
        }
        // Of something that has no scale.
        _ if args.iter().all(|a| a.steady() && a.degree == 0.0) => Grade::plain(0.0),
        _ => return None,
    })
}

/// The grades of a model's expressions, by their place in the arena; `None` where there is none.
/// A variable that is fixed is a number, and one that is an integer keeps its value.
fn grades(model: &ModelRepr, roots: &[ExprId]) -> Vec<Option<Grade>> {
    let arena = &model.arena;
    let reads = reached(arena, roots);
    let mut out: Vec<Option<Grade>> = vec![None; arena.len()];
    // Operands stand before their operators.
    for k in (0..arena.len()).filter(|k| reads.contains(k)) {
        let at = |id: &ExprId| out[id.0].as_ref();
        let grade = match arena.get(ExprId(k)) {
            ExprNode::Constant(v) => Some(Grade::number(Factor::of(*v))),
            ExprNode::Parameter { value, .. } if value.len() == 1 => {
                Some(Grade::number(Factor::of(value[0])))
            }
            ExprNode::Variable { index, size: 1, .. } => {
                let v = &model.variables[*index];
                Some(if v.lb[0] == v.ub[0] {
                    Grade::number(Factor::of(v.lb[0]))
                } else if v.var_type != VarType::Continuous {
                    Grade::plain(0.0)
                } else {
                    Grade {
                        form: Form::Linear(Linear::from([(*index, Factor::of(1.0))])),
                        ..Grade::plain(1.0)
                    }
                })
            }
            ExprNode::BinaryOp { op, left, right } => {
                at(left).zip(at(right)).and_then(|(a, b)| match op {
                    BinOp::Add => a.clone().plus(b),
                    BinOp::Sub => a.clone().plus(&b.clone().negative()),
                    BinOp::Mul => a.times(b),
                    BinOp::Div => a.over(b),
                    BinOp::Pow => match b.form {
                        Form::Number(p) if p.off == 0.0 => a.to_the(p.value),
                        _ => call(&MathFunc::Exp, &[a, b]),
                    },
                })
            }
            ExprNode::UnaryOp { op, operand } => at(operand).and_then(|a| match op {
                UnOp::Neg => Some(a.clone().negative()),
                UnOp::Abs => call(&MathFunc::Abs, &[a]),
            }),
            ExprNode::SumOver { terms } => {
                (terms.iter()).try_fold(Grade::number(Factor::of(0.0)), |sum, t| sum.plus(at(t)?))
            }
            ExprNode::FunctionCall { func, args } => (args.iter().map(at))
                .collect::<Option<Vec<_>>>()
                .and_then(|args| call(func, &args)),
            _ => None,
        };
        out[k] = grade;
    }
    out
}

/// The places of the nodes under `roots`.
fn reached(arena: &ExprArena, roots: &[ExprId]) -> BTreeSet<usize> {
    let (mut seen, mut stack) = (BTreeSet::new(), roots.to_vec());
    while let Some(id) = stack.pop() {
        if seen.insert(id.0) {
            stack.extend(operands(arena.get(id)).unwrap_or_default());
        }
    }
    seen
}

/// A model that has no scale.
#[derive(Debug, PartialEq)]
struct Scaleless {
    /// The variables that a scale is taken off, each with the end that is farther from 0, or both
    /// where 0 lies between them.
    faces: Vec<(usize, f64)>,
    /// `d`.
    degree: f64,
    /// The bound is lower than the faces say by this.
    off: f64,
    /// The least part of the way from the origin to the faces that a point of the box has gone.
    nearest: f64,
}

impl Scaleless {
    fn of(model: &ModelRepr) -> Option<Scaleless> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        // The variables first: that costs nothing on a large model.
        let roots: Vec<ExprId> = (model.constraints.iter().map(|c| c.body))
            .chain([model.objective])
            .collect();
        let read: Vec<usize> = (model.variables.iter().enumerate())
            .filter(|(_, v)| v.var_type == VarType::Continuous && v.lb[0] != v.ub[0])
            .map(|(j, _)| j)
            .collect();
        if read.is_empty() || read.len() > FACES {
            return None;
        }
        let (mut faces, mut nearest) = (Vec::new(), 0.0f64);
        for &j in &read {
            let (l, u) = (model.variables[j].lb[0], model.variables[j].ub[0]);
            if !(l > -INF && u < INF) {
                return None;
            }
            faces.extend((u > 0.0).then_some((j, u)));
            faces.extend((l < 0.0).then_some((j, l)));
            // The near end over the far one, where the variable keeps its sign.
            nearest = nearest.max(if l > 0.0 {
                l / u
            } else if u < 0.0 {
                u / l
            } else {
                0.0
            });
        }
        if faces.len() > FACES {
            return None;
        }
        let grades = grades(model, &roots);
        for c in &model.constraints {
            let g = grades[c.body.0].as_ref().filter(|g| g.steady())?;
            // What the row holds is multiplied by at least 1 on the way out, or by at most 1.
            let grows = if g.is_zero() { 0.0 } else { g.degree };
            let kept = match c.sense {
                _ if grows == 0.0 || c.rhs == 0.0 => true,
                ConstraintSense::Le => c.rhs * grows < 0.0,
                ConstraintSense::Ge => c.rhs * grows > 0.0,
                ConstraintSense::Eq => false,
            };
            if !kept {
                return None;
            }
        }
        let goal = grades[model.objective.0].as_ref()?;
        if goal.is_zero() || goal.degree <= 0.0 {
            return None;
        }
        let off = match &goal.drift {
            Drift::None => 0.0,
            Drift::Linear(g) if goal.degree == 1.0 => {
                // The most that the sum is worth in the box, in either sense of the objective.
                let far = |j: usize| {
                    let v = &model.variables[j];
                    v.lb[0].abs().max(v.ub[0].abs())
                };
                let most: f64 = (g.iter())
                    .map(|(&j, c)| (c.value.abs() + c.off) * far(j))
                    .sum();
                most / std::f64::consts::E * (1.0 + 1e-9)
            }
            _ => return None,
        };
        Some(Scaleless {
            faces,
            degree: goal.degree,
            off,
            nearest,
        })
    }
}

/// The LP layer's infinity.
const INF: f64 = 1e20;

/// Whether [`by_faces`] solves `model`.
pub(crate) fn has_none(model: &ModelRepr, opts: &SolveOptions) -> bool {
    Scaleless::of(model).is_some_and(|own| own.off <= ROUNDING * opts.abs_gap)
}

/// `model` by the faces of its box, each solved by `solve`; `None` where it has a scale, or
/// where nothing was found out. The status is `Unresolved` where a gap is left.
pub(crate) fn by_faces(
    model: &ModelRepr,
    opts: &SolveOptions,
    solve: impl Fn(&ModelRepr, &SolveOptions) -> Result<Solution, BuildRefusal>,
) -> Option<Solution> {
    let hooked = opts.judge.is_some() || opts.completion.is_some() || opts.switched;
    if !opts.extra.faces || hooked {
        return None;
    }
    let own = Scaleless::of(model)?;
    if own.off > ROUNDING * opts.abs_gap {
        return None;
    }
    let started = Instant::now();
    let sign = crate::benders::sign(model);
    let mut check = PointCheck::new(model).ok()?;
    let mut best: Option<CheckedPoint> = None;
    let mut keep = |x: &[f64], best: &mut Option<CheckedPoint>| {
        if let Ok(p) = check.check(x) {
            if best
                .as_ref()
                .is_none_or(|b| sign * p.objective < sign * b.objective)
            {
                *best = Some(p);
            }
        }
    };
    let (mut nodes, mut local) = (0, [0; 3]);
    // A face is a part of the box, also one that has a single point and needs no search.
    let mut parts = 0;
    let count = own.faces.len();
    // What each gives at least, and whether only its time was short.
    let mut lows = vec![f64::NEG_INFINITY; count];
    let mut open: Vec<usize> = (0..count).collect();
    for part in TIME {
        // The rest of the time is for a search of the box.
        let end = opts.time_limit.map(|t| clock::budget(t.mul_f64(part)));
        let now = std::mem::take(&mut open);
        for (i, &k) in now.iter().enumerate() {
            let (j, side) = own.faces[k];
            let rest = now.len() - i;
            let left = end.map(|t| t.saturating_sub(started.elapsed()));
            let mut face = model.clone();
            (face.variables[j].lb[0], face.variables[j].ub[0]) = (side, side);
            let mut inner = SolveOptions {
                time_limit: left.map(|t| t / rest as u32),
                max_nodes: (opts.max_nodes.saturating_sub(nodes))
                    .div_ceil(rest)
                    .min(NODES),
                start: None,
                log: None,
                first_point: None,
                finder: None,
                memory: None,
                ..opts.clone()
            };
            inner.extra.faces = false;
            let part = discopt_core::debug::within("a face of the box");
            let s = solve(&face, &inner);
            drop(part);
            let s = match s {
                Ok(s) => s,
                Err(r) if r.kind == RefusalKind::Deadline => {
                    open.push(k);
                    continue;
                }
                Err(_) => return None,
            };
            nodes += s.nodes;
            parts += s.nodes.max(1);
            let more = [s.local_calls, s.local_improvements, s.local_iterations];
            (local.iter_mut().zip(more)).for_each(|(sum, n)| *sum += n);
            if s.bound_contradicted {
                return None;
            }
            lows[k] = lows[k].max(match (s.status, s.bound) {
                (SolveStatus::Infeasible, _) => f64::INFINITY,
                (_, Some(b)) => sign * b,
                (_, None) => f64::NEG_INFINITY,
            });
            if s.status == SolveStatus::TimeLimit {
                open.push(k);
            }
            if let Some(x) = &s.x {
                keep(x, &mut best);
                keep(&towards_the_origin(model, &own, x), &mut best);
            }
        }
        if open.is_empty() {
            break;
        }
    }
    let least = lows.iter().copied().fold(f64::INFINITY, f64::min);
    if least == f64::NEG_INFINITY {
        return None;
    }
    if least == f64::INFINITY {
        return None; // the origin is all that is left, if that
    }
    if least > 0.0 {
        // Nothing lies below the origin, so the least value is near the corner next to it.
        let corner = (model.variables.iter()).map(|v| 0.0f64.max(v.lb[0]).min(v.ub[0]));
        keep(&corner.collect::<Vec<f64>>(), &mut best);
    }
    // A point is `t z`, with `t` from `nearest` to 1.
    let bound = match least > 0.0 {
        true => least * own.nearest.powf(own.degree) * (1.0 - 1e-12),
        false => least,
    };
    let bound = (bound - own.off).next_down();
    let value = best.as_ref().map(|p| sign * p.objective);
    let closed = value.is_some_and(|v| crate::benders::near(v, bound.min(v), opts));
    if let Some(log) = &opts.log {
        let faces = own.faces.len();
        log.line(&format!(
            "bound by {faces} faces of the box: {:.9e}",
            sign * bound
        ));
    }
    Some(Solution {
        method: SolveMethod::Spatial,
        status: match closed {
            true => SolveStatus::Optimal,
            false => SolveStatus::Unresolved,
        },
        objective: best.as_ref().map(|p| p.objective),
        bound: Some(sign * value.map_or(bound, |v| v.min(bound))),
        solutions: usize::from(best.is_some()),
        x: best.map(|p| p.x),
        nodes: parts,
        rejected_points: 0,
        local_calls: local[0],
        local_improvements: local[1],
        local_iterations: local[2],
        root_bound: None,
        root_at: None,
        infeasible_how: None,
        refuted: None,
        bound_contradicted: value.is_some_and(|v| bound > v + 1e-6 * v.abs().max(1.0)),
        warning: None,
    })
}

/// `x` as near to the origin as the box lets it.
fn towards_the_origin(model: &ModelRepr, own: &Scaleless, x: &[f64]) -> Vec<f64> {
    let read: BTreeSet<usize> = own.faces.iter().map(|f| f.0).collect();
    let least = |&j: &usize| {
        let v = &model.variables[j];
        match (v.lb[0], v.ub[0]) {
            (l, _) if l > 0.0 => l / x[j],
            (_, u) if u < 0.0 => u / x[j],
            _ => 0.0,
        }
    };
    let t = read.iter().map(least).fold(0.0, f64::max).min(1.0);
    let ends = |j: usize| (model.variables[j].lb[0], model.variables[j].ub[0]);
    (x.iter().enumerate())
        .map(|(j, &v)| match read.contains(&j) {
            true => (t * v).max(ends(j).0).min(ends(j).1),
            false => v,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes_tests::whole;
    use crate::{Expr, Model, Var};
    use discopt_core::bnb::spatial_solve::Extra;
    use discopt_core::expr::ObjectiveSense::{Maximize, Minimize};

    /// `n` variables in `[lo, hi]`.
    fn over(n: usize, lo: f64, hi: f64) -> (Model, Vec<Var>) {
        let mut m = Model::new();
        let vars = (0..n).map(|_| m.add_var(VarType::Continuous, lo, hi).unwrap());
        let vars = vars.collect();
        (m, vars)
    }

    struct Random(u64);

    impl Random {
        fn within(&mut self, lo: f64, hi: f64) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + (hi - lo) * (self.0 >> 12) as f64 / (1u64 << 52) as f64
        }
    }

    fn exact() -> SolveOptions {
        SolveOptions {
            rel_gap: 1e-7,
            abs_gap: 1e-7,
            ..SolveOptions::default()
        }
    }

    /// The faces with a search of the box alone for each.
    fn faces(m: &ModelRepr, opts: &SolveOptions) -> Option<Solution> {
        by_faces(m, opts, crate::solve)
    }

    fn without(opts: &SolveOptions) -> SolveOptions {
        let extra = Extra {
            faces: false,
            ..opts.extra
        };
        SolveOptions {
            extra,
            ..opts.clone()
        }
    }

    /// The energy of mixing with one interaction, `a x y / (x + y)`.
    fn mixture(x: Var, y: Var, a: f64) -> Expr {
        let all = || x + y;
        x * (x / all()).log() + y * (y / all()).log() + a * x * y / all()
    }

    #[test]
    fn a_grade_says_how_a_function_grows() {
        let (mut m, v) = over(3, 0.1, 2.0);
        let (x, y, z) = (v[0], v[1], v[2]);
        let known: Vec<(Expr, f64)> = vec![
            (3.0 * x - y, 1.0),
            (x * y - z.pow(2.0), 2.0),
            (x * y / z, 1.0),
            ((x / y).exp() * z, 1.0),
            ((x * y + z.pow(2.0)).sqrt(), 1.0),
            ((x - y).abs() + z.max(x), 1.0),
            (x.pow(1.5) / y.pow(0.5), 1.0),
            (x.powf(2.0) * (y / z).log(), 2.0),
            (mixture(x, y, 2.5), 1.0),
            // No term of these has a degree.
            (x * x.log() + y * y.log() - (x + y) * (x + y).log(), 1.0),
            (x * (2.0 * x).log() - x * (y + z).log(), 1.0),
            (x * x.log2() - x * z.log2(), 1.0),
            (x * (x / (x + y)).log10() * 2.0, 1.0),
            ((x.pow(2.0) / y).log() - z.log(), 0.0),
            // And this one keeps its logarithm.
            (x * x.log() + y, 1.0),
        ];
        let mut random = Random(7);
        let mut checks = 0;
        for (e, degree) in known {
            m.set_objective(Minimize, e).unwrap();
            let r = whole(&m);
            let all = grades(&r, &[r.objective]);
            let g = all[r.objective.0].as_ref().expect("a grade");
            assert_eq!(g.degree, degree);
            for _ in 0..20 {
                let at: Vec<f64> = (0..3).map(|_| random.within(0.1, 2.0)).collect();
                let t = random.within(0.01, 3.0);
                let out: Vec<f64> = at.iter().map(|v| t * v).collect();
                let drift = match &g.drift {
                    Drift::None => 0.0,
                    Drift::Number(c) => c.value,
                    Drift::Linear(c) => c.iter().map(|(&j, c)| c.value * at[j]).sum(),
                };
                let value = |x: &[f64]| r.arena.evaluate(r.objective, x);
                let said = t.powf(degree) * (value(&at) + t.ln() * drift);
                assert!(
                    (value(&out) - said).abs() < 1e-9,
                    "{said} for {}",
                    value(&out)
                );
                checks += 1;
            }
        }
        assert_eq!(checks, 300);
        let none: Vec<Expr> = vec![
            x + x * y,
            x + 1.0,
            x.exp(),
            x.sin() * y,
            x.max(y * z),
            (x + 1.0).log() * y,
            x.pow(0.1) * y.pow(0.2) + z.pow(0.3), // 0.1 + 0.2 is not 0.3
        ];
        for e in none {
            m.set_objective(Minimize, e).unwrap();
            let r = whole(&m);
            assert_eq!(grades(&r, &[r.objective])[r.objective.0], None);
        }
    }

    #[test]
    fn rows_have_to_hold_further_out() {
        let inf = f64::INFINITY;
        // Rows of `(x, y)` in a box from 0, and whether they are kept.
        for (lower, degree, upper, kept) in [
            (0.0, 1, 0.0, true),
            (-inf, 1, 0.0, true),
            (0.0, 2, inf, true),
            (0.5, 1, inf, true),
            (-inf, 1, -0.5, true),
            (-inf, 1, 0.5, false),
            (-0.5, 2, inf, false),
            (0.5, 1, 0.5, false),
            (0.5, 0, 0.5, true),
            (-inf, 0, 0.7, true),
        ] {
            let (mut m, v) = over(2, 0.0, 2.0);
            let (x, y) = (v[0], v[1]);
            m.set_objective(Minimize, x * y - y.pow(2.0)).unwrap();
            let body = match degree {
                0 => x / (x + y),
                1 => 2.0 * x - y,
                _ => x * y - x.pow(2.0),
            };
            m.add_constraint(lower, body, upper).unwrap();
            let own = Scaleless::of(&whole(&m));
            assert_eq!(own.is_some(), kept, "{lower} {degree} {upper}");
        }
    }

    /// A budget that is too small for one face leaves something for the others, so that there is a
    /// bound.
    #[test]
    fn every_face_gets_some_nodes() {
        let (mut m, v) = over(3, 1e-6, 1.0);
        let goal = mixture(v[0], v[1], 2.9) + mixture(v[1], v[2], 2.7) - 0.1 * v[2];
        m.set_objective(Minimize, goal).unwrap();
        let m = whole(&m);
        let all = faces(&m, &exact()).unwrap();
        assert_eq!(all.status, SolveStatus::Optimal);
        let mut checks = 0;
        for nodes in [6, 12, 30] {
            let few = SolveOptions {
                max_nodes: nodes,
                ..exact()
            };
            let s = faces(&m, &few).unwrap();
            assert!(s.nodes <= nodes + 3, "{} of {nodes}", s.nodes);
            let bound = s.bound.expect("a bound");
            assert!(bound <= all.objective.unwrap() + 1e-9, "{nodes}: {bound}");
            checks += 1;
        }
        assert_eq!(checks, 3);
    }

    /// `least` over the faces is the whole answer only where it is negative.
    #[test]
    fn a_box_away_from_the_origin_has_the_power_of_the_nearest_point() {
        for (ends, sign) in [
            ([(1.0, 2.0), (1.0, 3.0)], 1.0),
            ([(-2.0, -1.0), (-3.0, -1.0)], -1.0),
        ] {
            let mut m = Model::new();
            let v = ends.map(|(l, u)| m.add_var(VarType::Continuous, l, u).unwrap());
            m.set_objective(Minimize, v[0] * v[0] + v[1] * v[1])
                .unwrap();
            let r = whole(&m);
            let own = Scaleless::of(&r).unwrap();
            assert_eq!(own.nearest, 0.5);
            assert_eq!(own.faces, [(0, 2.0 * sign), (1, 3.0 * sign)]);
            let s = faces(&r, &exact()).unwrap();
            // The faces have 5 and 10, and (1, 1) is half as far out as (2, 2).
            assert!((s.bound.unwrap() - 1.25).abs() < 1e-5, "{:?}", s.bound);
            assert!(s.objective.unwrap() >= 2.0 - 1e-9);
            assert_eq!(s.status, SolveStatus::Unresolved);
            assert!(!s.bound_contradicted);
        }
    }

    #[test]
    fn faces_agree_with_the_search_of_the_box() {
        let mut random = Random(3);
        let (mut closed, mut negative) = (0, 0);
        for k in 0..60 {
            let (mut m, mut v) = (Model::new(), Vec::new());
            for _ in 0..2 + k % 3 {
                let hi = random.within(0.3, 2.0);
                let lo = match k % 4 {
                    0 => -random.within(0.0, 1.0),
                    1 => 1e-6,
                    _ => 0.0,
                };
                v.push(m.add_var(VarType::Continuous, lo, hi).unwrap());
            }
            let mut goal = Expr::from(0.0);
            for i in 0..v.len() {
                for j in 0..=i {
                    let c = random.within(-2.0, 3.0);
                    goal += match k % 4 {
                        1 if i != j => mixture(v[i], v[j], 2.0 + c),
                        1 => 0.2 * c * v[i],
                        _ => c * v[i] * v[j],
                    };
                }
            }
            let sense = [Minimize, Maximize][k / 4 % 2];
            m.set_objective(sense, goal).unwrap();
            if k % 3 == 0 {
                let c = random.within(-1.0, 1.0);
                m.add_constraint(0.0, v[0] - c * v[1], f64::INFINITY)
                    .unwrap();
            }
            let r = whole(&m);
            let own = faces(&r, &exact()).expect("a model without a scale");
            let opts = SolveOptions {
                max_nodes: 200,
                ..without(&exact())
            };
            let s = crate::solve(&r, &opts).unwrap();
            let sign = crate::benders::sign(&r);
            let (a, b) = (sign * own.objective.unwrap(), sign * s.objective.unwrap());
            assert!(
                sign * own.bound.unwrap() <= b + 1e-9,
                "model {k}: a bound above a point"
            );
            assert!(
                sign * s.bound.unwrap() <= a + 1e-9,
                "model {k}: a point below the bound"
            );
            closed += usize::from(own.status == SolveStatus::Optimal);
            negative += usize::from(a < -1e-3);
        }
        assert!(
            closed >= 50 && negative >= 20,
            "{closed} closed, {negative} negative"
        );
    }

    /// `-x^2` over `[-1, 1]` has two faces, a point each: the box was split, and says so.
    #[test]
    fn a_face_with_one_point_counts_as_a_node() {
        let mut m = Model::new();
        let x = m.add_var(VarType::Continuous, -1.0, 1.0).unwrap();
        m.set_objective(Minimize, -1.0 * x * x).unwrap();
        let mut opts = SolveOptions::default();
        opts.extra.pairs = false; // which needs no node for it
        let s = crate::solve(&whole(&m), &opts).unwrap();
        assert_eq!((s.status, s.nodes), (SolveStatus::Optimal, 2));
        assert_eq!(s.objective, Some(-1.0));
    }

    /// Without the faces the tree splits the ray on which the least value 0 is taken.
    #[test]
    fn a_tangent_plane_is_closed_in_a_few_nodes() {
        let (mut m, v) = over(2, 1e-7, 0.5);
        let (x, y) = (v[0], v[1]);
        // Two phases, at the ends of the tangent: both have the energy `u (x + y)`.
        let a = 2.5;
        let at = |s: f64| s * s.ln() + (1.0 - s) * (1.0 - s).ln() + a * s * (1.0 - s);
        let (mut l, mut h) = (0.01f64, 0.4);
        for _ in 0..100 {
            let s = 0.5 * (l + h);
            let slope = (s / (1.0 - s)).ln() + a * (1.0 - 2.0 * s);
            (l, h) = if slope > 0.0 { (l, s) } else { (s, h) };
        }
        m.set_objective(Minimize, mixture(x, y, a) - at(l) * (x + y))
            .unwrap();
        let r = whole(&m);
        let opts = SolveOptions {
            abs_gap: 1e-7,
            max_nodes: 2_000,
            ..SolveOptions::default()
        };
        let s = crate::solve(&r, &opts).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal, "{:?} {}", s.bound, s.nodes);
        assert!(s.bound.unwrap() <= 1e-12 && s.bound.unwrap() > -1.1e-7);
        let s = crate::solve(&r, &without(&opts)).unwrap();
        assert_ne!(
            s.status,
            SolveStatus::Optimal,
            "no test: the tree does it by itself"
        );
    }
}
