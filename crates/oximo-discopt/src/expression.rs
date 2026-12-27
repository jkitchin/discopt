//! Expressions of an oximo arena as postfix lists, and those as [`discopt_solver::Expr`].
//!
//! A list can be compared with the one of an earlier solve, which an [`Expr`] cannot. It holds
//! numbers where the arena has parameters.

use crate::normal_cdf::LogNormalCdf;
use crate::signed_power::SignedPower;
use discopt_solver::{Expr, Function, Var};
use oximo_expr::{evaluate, EvalContext, EvalError, WithParameters, CENTROPY_Z};
use oximo_expr::{
    BinaryOp, ExprArena, ExprId, ExprNode, ParamId, ParameterSnapshot, UnaryOp, VarId,
};
use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, LN_10, LN_2};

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
    /// To a power that varies, of a base that is not negative.
    PowerOf,
    /// `sign(t) |t|^p`
    SignedPower(f64),
    Least,
    Greatest,
    /// `a ln(a / b)`
    RelativeEntropy,
    /// `t ln(t)`
    TimesLog,
    Erf,
    /// The logarithm of the normal distribution's function.
    LogNormalCdf,
    Of(UnaryOp),
}

pub(crate) type Body = Vec<Step>;

/// Reads expressions of one arena over variables with the ranges `ranges`.
pub(crate) struct Reader<'a> {
    arena: &'a ExprArena,
    parameters: ParameterSnapshot,
    ranges: &'a [(f64, f64)],
    /// What is known of the nodes seen so far: the steps they take, and their range where
    /// something asked for it.
    steps: HashMap<ExprId, u64>,
    found: HashMap<ExprId, (f64, f64)>,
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
    /// The same for a part of which only sums, multiples and products are taken: an error of it
    /// is at most this many times as large in the whole expression.
    Part(ExprId, f64),
    Write(Step),
}

/// From here down `(1 + erf) / 2` has few digits of its own, or none. Its error is 1e-16.
const TAIL: f64 = -5.0;
/// The most that error may grow by.
const GROWTH: f64 = 1e6;

impl<'a> Reader<'a> {
    pub(crate) fn new(arena: &'a ExprArena, ranges: &'a [(f64, f64)]) -> Self {
        Reader {
            arena,
            parameters: arena.parameter_snapshot(),
            ranges,
            steps: HashMap::new(),
            found: HashMap::new(),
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
        let mut work = vec![Work::Part(root, 1.0)];
        let mut next = Vec::new();
        while let Some(item) = work.pop() {
            let (id, growth) = match item {
                Work::Write(step) => {
                    out.push(step);
                    continue;
                }
                Work::Read(id) => (id, f64::INFINITY),
                Work::Part(id, growth) => (id, growth),
            };
            self.expand(id, growth, &mut next)?;
            work.extend(next.drain(..).rev());
        }
        Ok(out)
    }

    /// What to do for the node `id`, in order; `growth` is that of [`Work::Part`].
    fn expand(&mut self, id: ExprId, growth: f64, out: &mut Vec<Work>) -> Result<(), String> {
        use Work::{Read, Write};
        let arena = self.arena;
        let part = |id| Work::Part(id, growth);
        match arena.get(id) {
            ExprNode::Const(v) => out.push(Write(number(*v)?)),
            ExprNode::Param(p) => out.push(Write(number(arena.param_value(*p))?)),
            ExprNode::Var(v) => out.push(Write(self.variable(*v)?)),
            ExprNode::Add(parts) => fold(out, parts.iter().map(|&p| vec![part(p)]), Step::Add, 0.0),
            ExprNode::Mul(parts) => {
                // A repeated factor becomes a power, which is convex where a product is not.
                let mut factors: Vec<(ExprId, u32)> = Vec::with_capacity(parts.len());
                for &part in parts {
                    match factors.iter_mut().find(|f| self.same(f.0, part)) {
                        Some(f) => f.1 += 1,
                        None => factors.push((part, 1)),
                    }
                }
                let sizes: Vec<f64> = factors.iter().map(|f| self.size(f.0)).collect();
                let others = |k: usize| {
                    let sizes = sizes.iter().enumerate().filter(|(i, _)| *i != k);
                    sizes.map(|(_, size)| size).product::<f64>()
                };
                let factors = factors
                    .iter()
                    .enumerate()
                    .map(|(k, &(id, times))| match times {
                        1 => vec![Work::Part(id, growth * others(k))],
                        _ => vec![Read(id), Write(Step::Power(f64::from(times)))],
                    });
                fold(out, factors, Step::Multiply, 1.0);
            }
            ExprNode::Min(parts) if !parts.is_empty() => {
                fold(out, parts.iter().map(|&p| vec![part(p)]), Step::Least, 0.0)
            }
            ExprNode::Max(parts) if !parts.is_empty() => fold(
                out,
                parts.iter().map(|&p| vec![part(p)]),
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
            ExprNode::Div(a, b) => match self.tail_of(*b) {
                Some(t) => {
                    out.push(Read(*a));
                    out.extend(tail_to(t, -1.0));
                    out.push(Write(Step::Multiply));
                }
                None => out.extend([Read(*a), Read(*b), Write(Step::Divide)]),
            },
            ExprNode::Pow(base, power) => match self.constant(*power) {
                Some(p) => {
                    number(p)?;
                    match self.tail_of(*base) {
                        Some(t) => out.extend(tail_to(t, p)),
                        None => out.extend([Read(*base), Write(Step::Power(p))]),
                    }
                }
                None if self.range(*base).0 >= 0.0 => {
                    out.extend([Read(*base), Read(*power), Write(Step::PowerOf)]);
                }
                None => {
                    return Err(format!(
                        "a power with a variable exponent whose base can be negative by the \
                         variables' bounds: {}",
                        self.shown(*base)
                    ))
                }
            },
            ExprNode::Atan2(y, x) => self.angle(id, *y, *x, out)?,
            ExprNode::Unary(UnaryOp::Neg, t) => out.extend([part(*t), Write(Step::Negate)]),
            ExprNode::Unary(UnaryOp::NormCdf, t) => match self.tail_of(id) {
                Some(t) if growth > GROWTH || growth.is_nan() => out.extend(tail_to(t, 1.0)),
                _ => self.unary(UnaryOp::NormCdf, *t, out)?,
            },
            ExprNode::Unary(op, t) => {
                let logarithm = |t| [Read(t), Write(Step::LogNormalCdf)];
                let over = |v| [Write(Step::Number(v)), Write(Step::Divide)];
                match (op, self.tail_of(*t)) {
                    (UnaryOp::Log, Some(t)) => out.extend(logarithm(t)),
                    (UnaryOp::Log2, Some(t)) => {
                        out.extend(logarithm(t).into_iter().chain(over(LN_2)))
                    }
                    (UnaryOp::Log10, Some(t)) => {
                        out.extend(logarithm(t).into_iter().chain(over(LN_10)))
                    }
                    (UnaryOp::Sqrt, Some(t)) => out.extend(tail_to(t, 0.5)),
                    _ => self.unary(*op, *t, out)?,
                }
            }
            ExprNode::Binary(BinaryOp::SignPow, t, p) => match self.constant(*p) {
                Some(p) if p > 0.0 && p.is_finite() => self.signed_power(*t, p, out),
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

    fn unary(&mut self, op: UnaryOp, t: ExprId, out: &mut Vec<Work>) -> Result<(), String> {
        use Work::{Read, Write};
        let number = |v| Write(Step::Number(v));
        match op {
            UnaryOp::Cbrt => self.signed_power(t, 1.0 / 3.0, out),
            UnaryOp::Exp2 => out.extend([
                number(LN_2),
                Read(t),
                Write(Step::Multiply),
                Write(Step::Of(UnaryOp::Exp)),
            ]),
            UnaryOp::Entropy => {
                out.extend([Read(t), Write(Step::TimesLog), Write(Step::Negate)]);
            }
            // (1 + erf(t / sqrt(2))) / 2
            UnaryOp::NormCdf => out.extend([
                number(FRAC_1_SQRT_2),
                Read(t),
                Write(Step::Multiply),
                Write(Step::Erf),
                number(1.0),
                Write(Step::Add),
                number(0.5),
                Write(Step::Multiply),
            ]),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Trunc | UnaryOp::Round | UnaryOp::Fract => {
                return Err(discontinuous(op.name()))
            }
            _ => out.extend([Read(t), Write(Step::Of(op))]),
        }
        Ok(())
    }

    /// `t` where `id` is `normcdf(t)` and that reaches into the tail.
    fn tail_of(&mut self, id: ExprId) -> Option<ExprId> {
        match self.arena.get(id) {
            ExprNode::Unary(UnaryOp::NormCdf, t) if self.range(*t).0 < TAIL => Some(*t),
            _ => None,
        }
    }

    /// The largest absolute value of an expression, by [`Self::range`].
    fn size(&mut self, id: ExprId) -> f64 {
        let (low, high) = self.range(id);
        low.abs().max(high.abs())
    }

    /// `sign(t) |t|^p`, as a power where the sign of `t` is known.
    fn signed_power(&mut self, t: ExprId, p: f64, out: &mut Vec<Work>) {
        use Work::{Read, Write};
        let (low, high) = self.range(t);
        out.push(Read(t));
        if p == 1.0 {
            return;
        }
        let odd = p < 1e9 && p.rem_euclid(2.0) == 1.0;
        out.extend(if odd || low >= 0.0 {
            vec![Write(Step::Power(p))]
        } else if high <= 0.0 {
            vec![
                Write(Step::Negate),
                Write(Step::Power(p)),
                Write(Step::Negate),
            ]
        } else {
            vec![Write(Step::SignedPower(p))]
        });
    }

    /// The angle of the point `(x, y)`, on a half plane that does not hold the cut.
    fn angle(
        &mut self,
        id: ExprId,
        y: ExprId,
        x: ExprId,
        out: &mut Vec<Work>,
    ) -> Result<(), String> {
        use Work::{Read, Write};
        if let Some(v) = self.constant(id) {
            out.push(Write(number(v)?));
            return Ok(());
        }
        let ratio = |a, b| {
            [
                Read(a),
                Read(b),
                Write(Step::Divide),
                Write(Step::Of(UnaryOp::Atan)),
            ]
        };
        let ((below, above), right) = (self.range(y), self.range(x).0);
        if right > 0.0 {
            out.extend(ratio(y, x));
            return Ok(());
        }
        let turn = match (below > 0.0, above < 0.0) {
            (true, _) => FRAC_PI_2,
            (_, true) => -FRAC_PI_2,
            _ => {
                return Err(format!(
                    "atan2(y, x) jumps where y = 0 and x < 0, and the variables' bounds prove \
                     neither x > 0 nor a sign of y: y is {}, x is {}",
                    self.shown(y),
                    self.shown(x)
                ))
            }
        };
        out.extend(ratio(x, y));
        out.extend([
            Write(Step::Negate),
            Write(Step::Number(turn)),
            Write(Step::Add),
        ]);
        Ok(())
    }

    fn shown(&mut self, id: ExprId) -> String {
        let (low, high) = self.range(id);
        format!("in [{low}, {high}]")
    }

    fn variable(&self, v: VarId) -> Result<Step, String> {
        match v.index() < self.ranges.len() {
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

    /// An interval that holds every value of the expression at `root`, by the bounds of the
    /// variables. It is for choosing a form, so functions that no choice rests on are given
    /// the range of all reals.
    fn range(&mut self, root: ExprId) -> (f64, f64) {
        for id in order(self.arena, root, |id| self.found.contains_key(id)) {
            let range = self.range_of(self.arena.get(id));
            let known = !range.0.is_nan() && !range.1.is_nan();
            self.found.insert(id, if known { range } else { ALL });
        }
        self.found[&root]
    }

    fn range_of(&self, node: &ExprNode) -> (f64, f64) {
        let at = |id: &ExprId| self.found[id];
        let variable = |v: &VarId| self.ranges.get(v.index()).copied().unwrap_or(ALL);
        let point = |v: f64| (v, v);
        let term = |v: &VarId, c: f64| times(variable(v), point(c));
        match node {
            ExprNode::Const(v) => point(*v),
            ExprNode::Param(p) => point(self.arena.param_value(*p)),
            ExprNode::Var(v) => variable(v),
            ExprNode::Add(parts) => sum(parts.iter().map(at)),
            ExprNode::Mul(parts) => {
                let mut factors: Vec<(ExprId, i32)> = Vec::new();
                for &part in parts {
                    match factors.iter_mut().find(|f| self.same(f.0, part)) {
                        Some(f) => f.1 += 1,
                        None => factors.push((part, 1)),
                    }
                }
                let factors = factors.iter().map(|(p, n)| whole_power(at(p), *n));
                factors.fold(point(1.0), times)
            }
            ExprNode::Linear { coeffs, constant } => {
                let terms = coeffs.iter().map(|(v, c)| term(v, *c));
                sum(terms.chain([point(*constant)]))
            }
            ExprNode::Quadratic(q) => {
                let products = q.quadratic().iter().map(|(a, b, c)| {
                    let product = match a == b {
                        true => whole_power(variable(a), 2),
                        false => times(variable(a), variable(b)),
                    };
                    times(product, point(*c))
                });
                let linear = q.linear().iter().map(|(v, c)| term(v, *c));
                sum(products.chain(linear).chain([point(q.constant())]))
            }
            ExprNode::Min(parts) | ExprNode::Max(parts) => {
                let all = parts.iter().map(at);
                let all = all.reduce(|a, b| match node {
                    ExprNode::Min(_) => (a.0.min(b.0), a.1.min(b.1)),
                    _ => (a.0.max(b.0), a.1.max(b.1)),
                });
                all.unwrap_or(ALL)
            }
            ExprNode::Div(a, b) => {
                let (low, high) = at(b);
                match low > 0.0 || high < 0.0 {
                    true => times(at(a), (1.0 / high, 1.0 / low)),
                    false => ALL,
                }
            }
            ExprNode::Pow(base, power) => match self.constant(*power) {
                Some(p) if p.fract() == 0.0 && (0.0..100.0).contains(&p) => {
                    whole_power(at(base), p as i32)
                }
                // Defined for a base that is not negative, or else a whole negative power.
                Some(p) if p.fract() != 0.0 || p.rem_euclid(2.0) == 0.0 => (0.0, f64::INFINITY),
                Some(_) => ALL,
                None if at(base).0 >= 0.0 => (0.0, f64::INFINITY),
                None => ALL,
            },
            ExprNode::Atan2(..) => (-4.0, 4.0),
            ExprNode::Unary(op, t) => unary_range(*op, at(t)),
            ExprNode::Binary(BinaryOp::SignPow, t, p) => {
                let raised = |v: f64| match self.constant(*p) {
                    Some(p) => v.signum() * v.abs().powf(p),
                    None => f64::NAN,
                };
                loose((raised(at(t).0), raised(at(t).1)))
            }
            ExprNode::Binary(..) => ALL,
        }
    }
}

const ALL: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

fn unary_range(op: UnaryOp, (low, high): (f64, f64)) -> (f64, f64) {
    // The function is increasing, and has these values at the ends of its domain.
    let rising = |low: f64, high: f64| loose((op.apply(low), op.apply(high)));
    match op {
        UnaryOp::Neg => (-high, -low),
        UnaryOp::Abs if low >= 0.0 => (low, high),
        UnaryOp::Abs if high <= 0.0 => (-high, -low),
        UnaryOp::Abs => (0.0, high.max(-low)),
        UnaryOp::Sqrt if high >= 0.0 => rising(low.max(0.0), high),
        UnaryOp::Exp | UnaryOp::Exp2 | UnaryOp::NormCdf => {
            let (low, high) = rising(low, high);
            (low.max(0.0), high)
        }
        UnaryOp::Log | UnaryOp::Log2 | UnaryOp::Log10 if high > 0.0 => rising(low.max(0.0), high),
        UnaryOp::Log1p if high > -1.0 => rising(low.max(-1.0), high),
        UnaryOp::Cbrt
        | UnaryOp::Expm1
        | UnaryOp::Atan
        | UnaryOp::Sinh
        | UnaryOp::Tanh
        | UnaryOp::Asinh => rising(low, high),
        UnaryOp::Acosh => (0.0, f64::INFINITY),
        UnaryOp::Cosh => (1.0, f64::INFINITY),
        UnaryOp::Sin | UnaryOp::Cos => (-1.0, 1.0),
        UnaryOp::Asin => (-2.0, 2.0),
        UnaryOp::Acos => (0.0, 4.0),
        _ => ALL,
    }
}

/// Room for rounding, with an end at 0 left alone.
fn loose((low, high): (f64, f64)) -> (f64, f64) {
    (low - 1e-12 * low.abs(), high + 1e-12 * high.abs())
}

fn sum(parts: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    // Each end is off by what its own terms are: a sum of parts that are not negative is not
    // either, however large they can get.
    let (mut low, mut high, mut sizes) = (0.0, 0.0, (0.0, 0.0));
    let size = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
    for (l, h) in parts {
        low += l;
        high += h;
        sizes = (sizes.0 + size(l), sizes.1 + size(h));
    }
    (low - 1e-12 * sizes.0, high + 1e-12 * sizes.1)
}

fn times(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let product = |x: f64, y: f64| if x == 0.0 || y == 0.0 { 0.0 } else { x * y };
    let all = [
        product(a.0, b.0),
        product(a.0, b.1),
        product(a.1, b.0),
        product(a.1, b.1),
    ];
    loose((
        all.into_iter().fold(f64::INFINITY, f64::min),
        all.into_iter().fold(f64::NEG_INFINITY, f64::max),
    ))
}

fn whole_power((low, high): (f64, f64), n: i32) -> (f64, f64) {
    let (a, b) = (low.powi(n), high.powi(n));
    if n == 0 {
        (1.0, 1.0)
    } else if n % 2 == 1 || low >= 0.0 {
        loose((a, b))
    } else if high <= 0.0 {
        loose((b, a))
    } else {
        loose((0.0, a.max(b)))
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

/// `normcdf(t)^p`
fn tail_to(t: ExprId, p: f64) -> [Work; 5] {
    [
        Work::Read(t),
        Work::Write(Step::LogNormalCdf),
        Work::Write(Step::Number(p)),
        Work::Write(Step::Multiply),
        Work::Write(Step::Of(UnaryOp::Exp)),
    ]
}

/// The functions of a model that the solver does not have.
#[derive(Default)]
pub(crate) struct Functions {
    /// Signed powers, by exponent.
    powers: HashMap<u64, Function>,
    log_normal: Option<Function>,
}

impl Functions {
    /// `body` over the variables `vars`.
    pub(crate) fn expression(&mut self, body: &[Step], vars: &[Var]) -> Expr {
        let mut stack: Vec<Expr> = Vec::new();
        for step in body {
            let mut pop = || stack.pop().expect("a well-formed expression");
            let value = match *step {
                Step::Number(v) => v.into(),
                Step::Variable(k) => vars[k].into(),
                Step::Negate => -pop(),
                Step::Power(p) => pop().pow(p),
                Step::SignedPower(p) => {
                    let argument = pop();
                    let known = self.powers.entry(p.to_bits());
                    let function = known.or_insert_with(|| Function::new(SignedPower::new(p)));
                    function.of(argument)
                }
                Step::LogNormalCdf => {
                    let log = &mut self.log_normal;
                    let log = log.get_or_insert_with(|| Function::new(LogNormalCdf));
                    log.of(pop())
                }
                Step::TimesLog => pop().xlogx(),
                Step::Erf => pop().erf(),
                Step::Of(op) => called(op, pop()),
                Step::Add
                | Step::Multiply
                | Step::Divide
                | Step::PowerOf
                | Step::Least
                | Step::Greatest
                | Step::RelativeEntropy => {
                    let (b, a) = (pop(), pop());
                    match step {
                        Step::Add => a + b,
                        Step::Multiply => a * b,
                        Step::Divide => a / b,
                        Step::PowerOf => a.powf(b),
                        Step::Least => a.min(b),
                        Step::Greatest => a.max(b),
                        _ => a.centropy(b),
                    }
                }
            };
            stack.push(value);
        }
        stack.pop().expect("a well-formed expression")
    }
}

fn called(op: UnaryOp, t: Expr) -> Expr {
    match op {
        UnaryOp::Abs => t.abs(),
        UnaryOp::Sqrt => t.sqrt(),
        UnaryOp::Exp => t.exp(),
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
        _ => unreachable!("the reader writes {op} in other steps"),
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
