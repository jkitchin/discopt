//! Expressions of an oximo arena as postfix lists, and those as [`discopt_solver::Expr`].
//!
//! A list can be compared with the one of an earlier solve, which an [`Expr`] cannot. It holds
//! numbers where the arena has parameters.

use discopt_solver::{Expr, Var};
use oximo_expr::{evaluate, EvalContext, EvalError, WithParameters, CENTROPY_Z};
use oximo_expr::{
    BinaryOp, ExprArena, ExprId, ExprNode, ParamId, ParameterSnapshot, UnaryOp, VarId,
};
use std::collections::HashMap;

/// Most steps of one expression once its shared parts are written out. An arena is a graph and
/// the solver takes a tree, so nested sharing grows exponentially.
const MOST_STEPS: u64 = 1 << 24;

/// A finite number at which the solver sees infinity.
pub(crate) const INFINITE: f64 = 1e20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Step {
    Number(f64),
    /// A variable, by its index.
    Variable(usize),
    Negate,
    Add,
    Multiply,
    Divide,
    /// To a constant power.
    Power(f64),
    /// To a power that varies.
    PowerOf,
    /// `sign(t) |t|^p`
    SignedPower(f64),
    Least,
    Greatest,
    /// `a ln(a / b)`
    RelativeEntropy,
    /// `atan2(a, b)`
    Angle,
    Of(UnaryOp),
}

pub(crate) type Body = Vec<Step>;

/// Reads expressions of one arena over `variables` variables.
pub(crate) struct Reader<'a> {
    arena: &'a ExprArena,
    parameters: ParameterSnapshot,
    variables: usize,
    /// The steps that the nodes seen so far take.
    steps: HashMap<ExprId, u64>,
}

/// No variable has a value, so only constant expressions do.
struct Constants;

impl EvalContext for Constants {
    fn var(&self, _: VarId) -> Option<f64> {
        None
    }
    fn param(&self, _: ParamId) -> Option<f64> {
        None // `WithParameters` has them
    }
}

enum Work {
    Read(ExprId),
    Write(Step),
}

impl<'a> Reader<'a> {
    pub(crate) fn new(arena: &'a ExprArena, variables: usize) -> Self {
        Reader {
            arena,
            parameters: arena.parameter_snapshot(),
            variables,
            steps: HashMap::new(),
        }
    }

    /// The expression at `root`, or why the solver cannot have it.
    pub(crate) fn read(&mut self, root: ExprId) -> Result<Body, String> {
        let steps = self.count(root);
        if steps > MOST_STEPS {
            return Err(format!(
                "an expression of {steps} steps once shared parts are written out, more than \
                 {MOST_STEPS}; name the shared part with a variable and an equation"
            ));
        }
        let mut out = Vec::with_capacity(steps as usize);
        let mut work = vec![Work::Read(root)];
        let mut next = Vec::new();
        while let Some(item) = work.pop() {
            match item {
                Work::Write(step) => out.push(step),
                Work::Read(id) => {
                    self.expand(id, &mut next)?;
                    work.extend(next.drain(..).rev());
                }
            }
        }
        Ok(out)
    }

    /// What to do for the node `id`, in order.
    fn expand(&mut self, id: ExprId, out: &mut Vec<Work>) -> Result<(), String> {
        use Work::{Read, Write};
        let arena = self.arena;
        match arena.get(id) {
            ExprNode::Const(v) => out.push(Write(number(*v)?)),
            ExprNode::Param(p) => out.push(Write(number(arena.param_value(*p))?)),
            ExprNode::Var(v) => out.push(Write(self.variable(*v)?)),
            ExprNode::Add(parts) => fold(out, parts.iter().map(|&p| vec![Read(p)]), Step::Add, 0.0),
            ExprNode::Mul(parts) => {
                // A repeated factor becomes a power, which is convex where a product is not.
                let mut factors: Vec<(ExprId, u32)> = Vec::with_capacity(parts.len());
                for &part in parts {
                    match factors.iter_mut().find(|f| self.same(f.0, part)) {
                        Some(f) => f.1 += 1,
                        None => factors.push((part, 1)),
                    }
                }
                let factors = factors.iter().map(|&(id, times)| match times {
                    1 => vec![Read(id)],
                    _ => vec![Read(id), Write(Step::Power(f64::from(times)))],
                });
                fold(out, factors, Step::Multiply, 1.0);
            }
            ExprNode::Min(parts) if !parts.is_empty() => {
                fold(out, parts.iter().map(|&p| vec![Read(p)]), Step::Least, 0.0)
            }
            ExprNode::Max(parts) if !parts.is_empty() => fold(
                out,
                parts.iter().map(|&p| vec![Read(p)]),
                Step::Greatest,
                0.0,
            ),
            ExprNode::Min(_) | ExprNode::Max(_) => {
                return Err("a minimum or maximum of nothing".into())
            }
            ExprNode::Linear { coeffs, constant } => {
                let mut terms = self.terms(coeffs)?;
                if *constant != 0.0 || terms.is_empty() {
                    terms.push(vec![Write(number(*constant)?)]);
                }
                fold(out, terms.into_iter(), Step::Add, 0.0);
            }
            ExprNode::Quadratic(q) => {
                let mut terms = self.terms(q.linear())?;
                for &(a, b, c) in q.quadratic() {
                    let (x, y) = (self.variable(a)?, self.variable(b)?);
                    let product = match a == b {
                        true => vec![Write(x), Write(Step::Power(2.0))],
                        false => vec![Write(x), Write(y), Write(Step::Multiply)],
                    };
                    terms.push(scaled(c, product)?);
                }
                if q.constant() != 0.0 || terms.is_empty() {
                    terms.push(vec![Write(number(q.constant())?)]);
                }
                fold(out, terms.into_iter(), Step::Add, 0.0);
            }
            ExprNode::Div(a, b) => out.extend([Read(*a), Read(*b), Write(Step::Divide)]),
            ExprNode::Pow(base, power) => match self.constant(*power) {
                Some(p) => {
                    number(p)?;
                    out.extend([Read(*base), Write(Step::Power(p))]);
                }
                None => out.extend([Read(*base), Read(*power), Write(Step::PowerOf)]),
            },
            ExprNode::Atan2(y, x) => out.extend([Read(*y), Read(*x), Write(Step::Angle)]),
            ExprNode::Unary(UnaryOp::Neg, t) => out.extend([Read(*t), Write(Step::Negate)]),
            ExprNode::Unary(
                op @ (UnaryOp::Floor
                | UnaryOp::Ceil
                | UnaryOp::Trunc
                | UnaryOp::Round
                | UnaryOp::Fract),
                _,
            ) => return Err(discontinuous(op.name())),
            ExprNode::Unary(op, t) => out.extend([Read(*t), Write(Step::Of(*op))]),
            ExprNode::Binary(BinaryOp::SignPow, t, p) => match self.constant(*p) {
                Some(p) if p > 0.0 && p.is_finite() => {
                    out.extend([Read(*t), Write(Step::SignedPower(p))]);
                }
                _ => return Err("a signed power needs a constant positive exponent".into()),
            },
            ExprNode::Binary(BinaryOp::CEntropy, a, b) => {
                let offset = || [Write(Step::Number(CENTROPY_Z)), Write(Step::Add)];
                out.push(Read(*a));
                out.extend(offset());
                out.push(Read(*b));
                out.extend(offset());
                out.push(Write(Step::RelativeEntropy));
            }
            ExprNode::Binary(op @ BinaryOp::Rem, ..) => return Err(discontinuous(op.name())),
        }
        Ok(())
    }

    fn variable(&self, v: VarId) -> Result<Step, String> {
        match v.index() < self.variables {
            true => Ok(Step::Variable(v.index())),
            false => Err(format!("an unknown variable {}", v.index())),
        }
    }

    fn terms(&self, all: &[(VarId, f64)]) -> Result<Vec<Vec<Work>>, String> {
        let term = |&(v, c): &(VarId, f64)| scaled(c, vec![Work::Write(self.variable(v)?)]);
        all.iter().map(term).collect()
    }

    fn same(&self, a: ExprId, b: ExprId) -> bool {
        let of = |id| match self.arena.get(id) {
            ExprNode::Var(v) => Some(*v),
            _ => None,
        };
        a == b || of(a).is_some_and(|v| of(b) == Some(v))
    }

    /// The value of an expression without variables.
    fn constant(&self, id: ExprId) -> Option<f64> {
        let context = WithParameters::new(&Constants, &self.parameters);
        evaluate(self.arena, id, &context).ok()
    }

    /// The steps the expression at `root` takes, or a little more.
    fn count(&mut self, root: ExprId) -> u64 {
        for id in order(self.arena, root, |id| self.steps.contains_key(id)) {
            let node = self.arena.get(id);
            let own = match node {
                ExprNode::Linear { coeffs, .. } => 4 * coeffs.len() as u64 + 2,
                ExprNode::Quadratic(q) => {
                    4 * q.linear().len() as u64 + 6 * q.quadratic().len() as u64 + 2
                }
                _ => 8,
            };
            let total = (children(node).iter())
                .map(|c| self.steps[c].saturating_add(1))
                .fold(own, u64::saturating_add);
            self.steps.insert(id, total);
        }
        self.steps[&root]
    }
}

/// All of `parts`, joined by `step`; `empty` without any.
fn fold(out: &mut Vec<Work>, parts: impl Iterator<Item = Vec<Work>>, step: Step, empty: f64) {
    let start = out.len();
    for part in parts {
        let first = out.len() == start;
        out.extend(part);
        if !first {
            out.push(Work::Write(step));
        }
    }
    if out.len() == start {
        out.push(Work::Write(Step::Number(empty)));
    }
}

fn scaled(c: f64, mut term: Vec<Work>) -> Result<Vec<Work>, String> {
    if c != 1.0 {
        term.insert(0, Work::Write(number(c)?));
        term.push(Work::Write(Step::Multiply));
    }
    Ok(term)
}

fn number(v: f64) -> Result<Step, String> {
    if v.abs() < INFINITE {
        Ok(Step::Number(v))
    } else {
        Err(format!(
            "the number {v}; the solver takes those below 1e20 in size"
        ))
    }
}

fn discontinuous(name: &str) -> String {
    format!("{name}, which is not continuous")
}

fn children(node: &ExprNode) -> Vec<ExprId> {
    match node {
        ExprNode::Const(_)
        | ExprNode::Var(_)
        | ExprNode::Param(_)
        | ExprNode::Linear { .. }
        | ExprNode::Quadratic(_) => Vec::new(),
        ExprNode::Add(c) | ExprNode::Mul(c) | ExprNode::Min(c) | ExprNode::Max(c) => c.to_vec(),
        ExprNode::Unary(_, a) => vec![*a],
        ExprNode::Pow(a, b)
        | ExprNode::Div(a, b)
        | ExprNode::Atan2(a, b)
        | ExprNode::Binary(_, a, b) => vec![*a, *b],
    }
}

/// The nodes under `root` that `known` does not have, each after its children.
fn order(arena: &ExprArena, root: ExprId, known: impl Fn(&ExprId) -> bool) -> Vec<ExprId> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut work = vec![(root, false)];
    while let Some((id, ready)) = work.pop() {
        if ready {
            out.push(id);
        } else if !known(&id) && seen.insert(id) {
            work.push((id, true));
            work.extend(children(arena.get(id)).into_iter().map(|c| (c, false)));
        }
    }
    out
}

/// How far the value of the expression at `root` can be off because every number on the way to
/// it, the variables' values included, is off by a few last digits. In `log(log(1 + t^2))` for a
/// small `t` that is much, and where some function has no value a digit further it is infinite.
pub(crate) fn rounding(
    arena: &ExprArena,
    root: ExprId,
    context: &impl EvalContext,
) -> Result<f64, EvalError> {
    const DIGITS: f64 = 4.0 * f64::EPSILON;
    // The value of each node and what it is off by.
    let mut known: HashMap<ExprId, (f64, f64)> = HashMap::new();
    for id in order(arena, root, |_| false) {
        let node = arena.get(id);
        let size = |v: VarId| context.var(v).map(f64::abs).ok_or(EvalError::UnboundVar(v));
        let linear = |terms: &[(VarId, f64)], constant: f64| {
            let mut sum = constant.abs();
            for &(v, c) in terms {
                sum += c.abs() * size(v)?;
            }
            Ok(sum)
        };
        let found = match node {
            ExprNode::Const(_) | ExprNode::Param(_) => (evaluate(arena, id, context)?, 0.0),
            ExprNode::Var(v) => (evaluate(arena, id, context)?, DIGITS * size(*v)?),
            ExprNode::Linear { coeffs, constant } => {
                let sum = linear(coeffs, *constant)?;
                (evaluate(arena, id, context)?, 2.0 * DIGITS * sum)
            }
            ExprNode::Quadratic(q) => {
                let mut sum = linear(q.linear(), q.constant())?;
                for &(a, b, c) in q.quadratic() {
                    sum += c.abs() * size(a)? * size(b)?;
                }
                (evaluate(arena, id, context)?, 3.0 * DIGITS * sum)
            }
            ExprNode::Add(parts) => {
                let parts = parts.iter().map(|p| known[p]);
                parts.fold((0.0, 0.0), |(sum, off), (v, by)| {
                    (sum + v, off + by + DIGITS * v.abs())
                })
            }
            _ => {
                let parts = children(node);
                let mut at: Vec<f64> = parts.iter().map(|p| known[p].0).collect();
                let value = apply(node, &at);
                let mut off = DIGITS * value.abs();
                for (k, part) in parts.iter().enumerate() {
                    let (v, by) = known[part];
                    if let Some(most) = between(node, k, &at, by) {
                        off += most;
                        continue;
                    }
                    let moved = [v - by, v + by].map(|v| {
                        at[k] = v;
                        (apply(node, &at) - value).abs()
                    });
                    at[k] = v;
                    off += match moved.iter().any(|m| m.is_nan()) {
                        true => f64::INFINITY,
                        false => moved[0].max(moved[1]),
                    };
                }
                (value, off)
            }
        };
        known.insert(id, found);
    }
    let off = known[&root].1;
    Ok(if off.is_nan() { f64::INFINITY } else { off })
}

/// What a node can be off by where child `k` is off by `by` and the values at the ends of that
/// range do not tell: a sine turns in it, or there is a pole inside.
fn between(node: &ExprNode, k: usize, at: &[f64], by: f64) -> Option<f64> {
    let v = at[k];
    let zero_inside = by > 0.0 && v.abs() <= by;
    let pole = match node {
        ExprNode::Unary(UnaryOp::Sin | UnaryOp::Cos, _) => return (by >= 1.0).then_some(2.0),
        // The next pole is no nearer than `|cos v|`.
        ExprNode::Unary(UnaryOp::Tan, _) => by > 0.0 && v.cos().abs() <= by,
        ExprNode::Div(..) => k == 1 && zero_inside,
        ExprNode::Pow(..) | ExprNode::Binary(BinaryOp::SignPow, ..) => {
            k == 0 && at[1] < 0.0 && zero_inside
        }
        _ => false,
    };
    pole.then_some(f64::INFINITY)
}

/// The value of a node that has `children` at the values `at` of those.
fn apply(node: &ExprNode, at: &[f64]) -> f64 {
    match node {
        ExprNode::Mul(_) => at.iter().product(),
        ExprNode::Min(_) => at.iter().copied().fold(f64::INFINITY, f64::min),
        ExprNode::Max(_) => at.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ExprNode::Div(..) => at[0] / at[1],
        ExprNode::Pow(..) => at[0].powf(at[1]),
        ExprNode::Atan2(..) => at[0].atan2(at[1]),
        ExprNode::Unary(op, _) => op.apply(at[0]),
        ExprNode::Binary(op, ..) => op.apply(at[0], at[1]),
        ExprNode::Add(_)
        | ExprNode::Const(_)
        | ExprNode::Param(_)
        | ExprNode::Var(_)
        | ExprNode::Linear { .. }
        | ExprNode::Quadratic(_) => unreachable!("the caller has these"),
    }
}

/// `body` over the variables `vars`.
pub(crate) fn expression(body: &[Step], vars: &[Var]) -> Expr {
    let mut stack: Vec<Expr> = Vec::new();
    for step in body {
        let mut pop = || stack.pop().expect("a well-formed expression");
        let value = match *step {
            Step::Number(v) => v.into(),
            Step::Variable(k) => vars[k].into(),
            Step::Negate => -pop(),
            Step::Power(p) => pop().pow(p),
            Step::SignedPower(p) => pop().signed_pow(p),
            Step::Of(op) => called(op, pop()),
            Step::Add
            | Step::Multiply
            | Step::Divide
            | Step::PowerOf
            | Step::Least
            | Step::Greatest
            | Step::Angle
            | Step::RelativeEntropy => {
                let (b, a) = (pop(), pop());
                match step {
                    Step::Add => a + b,
                    Step::Multiply => a * b,
                    Step::Divide => a / b,
                    Step::PowerOf => a.powf(b),
                    Step::Least => a.min(b),
                    Step::Greatest => a.max(b),
                    Step::Angle => a.atan2(b),
                    _ => a.centropy(b),
                }
            }
        };
        stack.push(value);
    }
    stack.pop().expect("a well-formed expression")
}

fn called(op: UnaryOp, t: Expr) -> Expr {
    match op {
        UnaryOp::Abs => t.abs(),
        UnaryOp::Sqrt => t.sqrt(),
        UnaryOp::Exp => t.exp(),
        UnaryOp::Exp2 => t.exp2(),
        UnaryOp::Expm1 => t.expm1(),
        UnaryOp::Log => t.log(),
        UnaryOp::Log2 => t.log2(),
        UnaryOp::Log10 => t.log10(),
        UnaryOp::Log1p => t.log1p(),
        UnaryOp::Sin => t.sin(),
        UnaryOp::Cos => t.cos(),
        UnaryOp::Tan => t.tan(),
        UnaryOp::Asin => t.asin(),
        UnaryOp::Acos => t.acos(),
        UnaryOp::Atan => t.atan(),
        UnaryOp::Sinh => t.sinh(),
        UnaryOp::Cosh => t.cosh(),
        UnaryOp::Tanh => t.tanh(),
        UnaryOp::Asinh => t.asinh(),
        UnaryOp::Acosh => t.acosh(),
        UnaryOp::Atanh => t.atanh(),
        UnaryOp::Cbrt => t.cbrt(),
        UnaryOp::Entropy => t.entropy(),
        UnaryOp::NormCdf => t.norm_cdf(),
        _ => unreachable!("the reader writes {op} in another step, or refuses it"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oximo_core::prelude::*;
    use oximo_solver::SolutionValues;

    /// Large next to a pole and small elsewhere, so that a wrong translation still shows.
    #[test]
    fn rounding_is_small_but_next_to_a_pole() {
        let m = Model::untyped("m");
        variable!(m, x);
        variable!(m, y);
        let off = |e: ExprId, x: f64, y: f64| {
            let at = SolutionValues::<VarId>::from_dense(vec![x, y]);
            let snapshot = m.arena().parameter_snapshot();
            rounding(&m.arena(), e, &WithParameters::new(&at, &snapshot)).unwrap()
        };
        let all = [
            (x * y + 3.0 * x.sin() - (x / (y + 4.0)).exp()).id(),
            (x.powi(3) + y.powi(2) * x + 2.0 * y - 7.0).id(),
            ((x + 5.0).ln() * (y - 2.0).abs() + (x - y).atan()).id(),
            ((x + 3.0).pow(y) + x.atan2(y + 9.0)).id(),
        ];
        for e in all {
            for (x, y) in [(0.0, 0.0), (1.5, -2.0), (-2.75, 3.25), (4.0, 1e-9)] {
                let off = off(e, x, y);
                assert!(off < 1e-11, "{e:?} at {x}, {y}: {off}");
            }
        }
        let steep = (x.powi(2) + 1.0).ln().ln().id();
        assert!(off(steep, 1.0, 0.0) < 1e-14);
        assert!(off(steep, 1e-7, 0.0) > 0.01);
        assert_eq!(off(steep, 1e-8, 0.0), f64::INFINITY);
    }

    /// Two values of a sine at the ends of a long range can be next to each other, and so can
    /// those of a quotient on both sides of its pole.
    #[test]
    fn rounding_sees_what_is_between_the_ends() {
        let m = Model::untyped("m");
        variable!(m, x);
        variable!(m, y);
        let off = |e: ExprId, x: f64, y: f64| {
            let at = SolutionValues::<VarId>::from_dense(vec![x, y]);
            let snapshot = m.arena().parameter_snapshot();
            rounding(&m.arena(), e, &WithParameters::new(&at, &snapshot)).unwrap()
        };
        let turns = [x.sin().id(), x.cos().id()];
        for e in turns {
            for k in 0..200 {
                let x = 1e30 * (1.0 + f64::from(k) / 7.0);
                assert!(off(e, x, 0.0) >= 2.0, "{x}");
            }
            assert!(off(e, 1e3, 0.0) < 1e-11);
        }
        let poles = [
            (x.tan().id(), std::f64::consts::FRAC_PI_2, 0.0),
            (x.tan().id(), 1e30, 0.0),
            ((1.0 / (x - y)).id(), 0.3, 0.1 + 0.2),
            ((x - y).powi(-2).id(), 0.3, 0.1 + 0.2),
        ];
        for (e, x, y) in poles {
            assert_eq!(off(e, x, y), f64::INFINITY, "{e:?}");
            assert!(off(e, 1.25, 0.5) < 1e-12, "{e:?}");
        }
    }
}
