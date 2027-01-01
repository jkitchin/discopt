//! Products of a term of a sum with a negative power of that sum, over shares.
//!
//! With `t = k_1 x_1 + ... + k_n x_n`, every `k_i > 0` and every `x_i >= 0`, a product
//! `x_i t^-q` has a pole at `t = 0`, and no relaxation of `t^-q` over a box that holds the pole
//! has a bound. The product itself is tame: `x_i <= t / k_i`. With the shares `r_i = x_i / t` as
//! columns,
//!
//! ```text
//! x_i t^-q = r_i t^(1-q),     r_i t = x_i,     k_1 r_1 + ... + k_n r_n = 1,     0 <= r_i <= 1 / k_i
//! ```
//!
//! and one power of the pole is gone. For `q = 1` nothing nonlinear is left of the term. The
//! same step makes the pq-formulation of a pooling problem of its p-formulation (Tawarmalani and
//! Sahinidis 2002). Demand `p(t) = a t^-e` of a market has this form, with the
//! revenue `x_i p(t)` and its derivative, and so has a mole fraction `n_i / (n_1 + ... + n_m)`.
//!
//! `t` is a sum written out, or a variable with a row that makes it one. Where the pole is
//! outside the box the terms stay: they have a relaxation as they are. So does `x_i^2 / t`, which
//! is convex. At `t = 0` the model as given has no value, so each of its points has shares.
//!
//! Any other divisor that is linear, 0 in the box and never below (or never above) has shares
//! where linear rows go through its pole with what stands over it, and these rows hold for the
//! shares too ([`crate::through`]). So do those of a sum. A sum of logarithms whose factors add up
//! to 0, `ln z - ln t`, is one of shares likewise. The relative entropy `z ln(z / t)` stays: it is
//! convex.
//!
//! `DISCOPT_SHARE_COLUMNS=0` leaves all of them as they are ([`enabled`]).

use crate::logic::implied_bounds;
use crate::model::{add_column, scaled, sum_of, VarData};
use crate::poly::exact;
use crate::rewrite::moved;
use crate::through::{plain, Line, Rows, Shares};
use discopt_core::bnb::point_check::operands;
use discopt_core::clock::{self, Instant};
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprId, ExprNode, MathFunc, ModelRepr, UnOp, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::collections::{HashMap, HashSet};

/// Most columns added to a model.
const MOST: usize = 200;
/// Most factors of a product that is looked at.
const FACTORS: usize = 64;
/// Two powers this many roundings apart are one, as decimal data mean them. What that changes
/// is less than `t^p` in floating point does.
const ULPS: f64 = 4.0;

/// The switch, default on. Its measurement is in `docs/dev/performance-plan.md`, section 288.
pub(crate) fn enabled() -> bool {
    match std::env::var("DISCOPT_SHARE_COLUMNS") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
    }
}

/// A sum with a pole at 0 in the box, or another divisor with one.
#[derive(Clone, Debug, Default)]
struct Total {
    /// The variables of the sum with their coefficients.
    terms: Vec<(usize, f64)>,
    /// What the coefficients add up to times the shares: 1, or for a variable with a row
    /// `sum k_i x_i = k t` that `k`.
    whole: f64,
    /// The variable that is the sum, where the model has one.
    column: Option<usize>,
    /// The divisor, where it is not such a sum.
    line: Option<Line>,
    /// Whether `line` is minus what the model divides by.
    minus: bool,
    /// Its shares by the rows through the pole. Those of a sum have the terms first.
    through: Shares,
}

impl Total {
    fn same(&self, o: &Total) -> bool {
        (&self.terms, self.whole, self.column) == (&o.terms, o.whole, o.column)
            && (&self.line, self.minus) == (&o.line, o.minus)
    }

    /// The columns that it adds to a model.
    fn added(&self) -> usize {
        let shares = self.through.at.len().max(self.terms.len());
        shares + usize::from(self.column.is_none())
    }
}

/// `sum c_i ln(e_i)` in the objective (`root` 0) or a row, with `c_i` that add up to 0.
struct Ratio {
    root: usize,
    /// What else is added up there.
    rest: Vec<(f64, ExprId)>,
    func: MathFunc,
    /// `c_i` and `e_i`, but for the one that is the divisor.
    parts: Vec<(f64, ExprId)>,
    total: usize,
}

/// What [`as_shares`] makes of a model.
pub(crate) struct Shared {
    pub(crate) model: ModelRepr,
    /// What each column after the given ones stands for, a node of the new arena, whose first
    /// nodes are those of the given model.
    pub(crate) stands: Vec<ExprId>,
    /// By [`discopt_core::bnb::point_check::Completion::with_zeros`].
    pub(crate) zeros: Vec<ShareZero>,
    /// By [`discopt_core::bnb::point_check::Completion::with_loose`]: the shares without a row
    /// `r t = x - c`.
    pub(crate) loose: Vec<usize>,
}

type ShareZero = discopt_core::bnb::point_check::Zero;

/// One factor of a product: a node, and whether it is divided by.
type Factor = (ExprId, bool);

/// The columns of a [`Total`] in the new model.
struct Columns {
    /// The node of the sum.
    total: ExprId,
    /// The node of each share, by variable.
    share: HashMap<usize, ExprId>,
}

/// `model` with the shares that it has a use for. `None` where nothing changes.
pub(crate) fn as_shares(model: &ModelRepr, deadline: Option<Instant>) -> Option<Shared> {
    if !enabled() || model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let live = reached(model);
    let poles: Vec<(ExprId, bool)> = (0..model.arena.len())
        .filter(|&k| live[k])
        .filter_map(|k| pole(model, ExprId(k)))
        .collect();
    let logs = roots(model).any(|id| !logarithms(model, id).1.is_empty());
    if poles.is_empty() && !logs {
        return None;
    }
    let bounds = implied_bounds(model, deadline);
    let rows = Rows::of(model, &bounds);
    // The rows through a pole can bring in more columns than there may be.
    let late = || clock::over(deadline);
    let look = Look::of(model, &live, &poles, &bounds, Some(&rows), &late);
    look.or_else(|| Look::of(model, &live, &poles, &bounds, None, &late))
        .map(|l| l.shared(&live, &bounds))
}

fn roots(model: &ModelRepr) -> impl Iterator<Item = ExprId> + '_ {
    std::iter::once(model.objective).chain(model.constraints.iter().map(|c| c.body))
}

/// The nodes that the objective and the rows read.
pub(crate) fn reached(model: &ModelRepr) -> Vec<bool> {
    let mut live = vec![false; model.arena.len()];
    for id in (model.constraints.iter().map(|c| c.body)).chain([model.objective]) {
        live[id.0] = true;
    }
    for k in (0..live.len()).rev().filter(|&k| k < model.arena.len()) {
        if live[k] {
            for id in operands(model.arena.get(ExprId(k))).unwrap_or_default() {
                live[id.0] = true;
            }
        }
    }
    live
}

fn number(model: &ModelRepr, id: ExprId) -> Option<f64> {
    match model.arena.get(id) {
        ExprNode::Constant(v) => Some(*v),
        ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand,
        } => number(model, *operand).map(|v| -v),
        _ => None,
    }
}

/// `base` and `power` of a node `base^power`.
fn power(model: &ModelRepr, id: ExprId) -> Option<(ExprId, f64)> {
    match model.arena.get(id) {
        ExprNode::BinaryOp {
            op: BinOp::Pow,
            left,
            right,
        } => Some((*left, number(model, *right)?)),
        _ => None,
    }
}

/// What the node `id` divides by, without its power, and whether that has a value for no
/// number below 0.
fn pole(model: &ModelRepr, id: ExprId) -> Option<(ExprId, bool)> {
    let above = |p: f64| p.fract() != 0.0;
    if let ExprNode::BinaryOp {
        op: BinOp::Div,
        right,
        ..
    } = model.arena.get(id)
    {
        return Some(match power(model, *right) {
            Some((base, p)) if p > 0.0 => (base, above(p)),
            _ => (*right, false),
        });
    }
    let (base, p) = power(model, id).filter(|(_, p)| *p < 0.0)?;
    Some((base, above(p)))
}

/// The variables and coefficients of the linear `id`, and its constant.
fn linear(model: &ModelRepr, id: ExprId) -> Option<(Vec<(usize, BigRational)>, BigRational)> {
    Line::of(model, id).map(|l| (l.terms, l.constant))
}

/// What `id` adds up, with its factors.
fn addends(model: &ModelRepr, id: ExprId) -> Vec<(BigRational, ExprId)> {
    let mut out = Vec::new();
    let mut stack = vec![(BigRational::one(), id)];
    while let Some((k, id)) = stack.pop() {
        match model.arena.get(id) {
            ExprNode::BinaryOp { op, left, right } => {
                let by = |id: &ExprId| number(model, *id).and_then(exact);
                match (op, by(left), by(right)) {
                    (BinOp::Add, ..) => stack.extend([(k.clone(), *right), (k, *left)]),
                    (BinOp::Sub, ..) => stack.extend([(-k.clone(), *right), (k, *left)]),
                    (BinOp::Mul, Some(c), _) => stack.push((k * c, *right)),
                    (BinOp::Mul, _, Some(c)) => stack.push((k * c, *left)),
                    _ => out.push((k, id)),
                }
            }
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((-k, *operand)),
            ExprNode::SumOver { terms } => {
                stack.extend(terms.iter().rev().map(|&t| (k.clone(), t)));
            }
            _ => out.push((k, id)),
        }
    }
    out
}

/// What `id` adds up, and the logarithms in it by their places there, where they are two or
/// more with linear arguments.
type Logarithm = (usize, MathFunc, ExprId);
fn logarithms(model: &ModelRepr, id: ExprId) -> (Vec<(BigRational, ExprId)>, Vec<Logarithm>) {
    let all = addends(model, id);
    let mut logs = Vec::new();
    for (place, (_, id)) in all.iter().enumerate() {
        if let ExprNode::FunctionCall { func, args } = model.arena.get(*id) {
            let log = matches!(func, MathFunc::Log | MathFunc::Log2 | MathFunc::Log10);
            if log && args.len() == 1 && model.arena.is_linear(args[0]) {
                logs.push((place, *func, args[0]));
            }
        }
    }
    if logs.len() < 2 {
        logs.clear();
    }
    (all, logs)
}

/// The sum that `id` is, if it has two terms or more, none of them negative and all 0 somewhere
/// in the box, and no row keeps it above 0.
fn total(model: &ModelRepr, id: ExprId, bounds: &[(f64, f64)]) -> Option<Total> {
    let fits = |terms: &[(usize, BigRational)]| {
        let all = |(j, k): &(usize, BigRational)| k.is_positive() && bounds[*j].0 == 0.0;
        terms.len() > 1 && terms.iter().all(all)
    };
    let written = |terms: &[(usize, BigRational)]| -> Option<Vec<(usize, f64)>> {
        terms.iter().map(|(j, k)| Some((*j, plain(k)?))).collect()
    };
    if let ExprNode::Variable { index, .. } = model.arena.get(id) {
        let t = *index;
        if bounds[t].0 > 0.0 {
            return None;
        }
        let rows = model.constraints.iter();
        let rows = rows.filter(|c| c.sense == ConstraintSense::Eq && c.rhs == 0.0);
        return rows
            .filter_map(|c| linear(model, c.body))
            .find_map(|(row, c)| {
                let own = row.iter().find(|(j, _)| *j == t)?.1.clone();
                let sign = if own.is_negative() { 1 } else { -1 };
                let sign = BigRational::from_integer(sign.into());
                let rest = row.into_iter().filter(|(j, _)| *j != t);
                let rest: Vec<_> = rest.map(|(j, k)| (j, k * &sign)).collect();
                if !c.is_zero() || !fits(&rest) {
                    return None;
                }
                Some(Total {
                    terms: written(&rest)?,
                    whole: plain(&own.abs())?,
                    column: Some(t),
                    ..Total::default()
                })
            });
    }
    let (terms, constant) = linear(model, id)?;
    if !constant.is_zero() || !fits(&terms) || kept_above(model, &terms) {
        return None;
    }
    Some(Total {
        terms: written(&terms)?,
        whole: 1.0,
        ..Total::default()
    })
}

/// The divisor `id` that is no sum as of [`total`]. `above`: it has a value for no number below 0.
fn divisor(model: &ModelRepr, id: ExprId, above: bool, rows: &Rows<'_>) -> Option<Total> {
    let own = Line::of(model, id).filter(|l| !l.terms.is_empty())?;
    for minus in [false, true] {
        let line = match minus {
            true => own.times(&-BigRational::one()),
            false => own.clone(),
        };
        match rows.least(&line) {
            Some(v) if v.is_positive() => return None,
            Some(v) if v.is_zero() => {}
            _ if above && !minus => {}
            _ => continue,
        }
        plain(&line.constant)?;
        let alone = line.constant.is_zero() && line.terms.len() == 1 && line.terms[0].1.is_one();
        return Some(Total {
            whole: 1.0,
            column: alone.then(|| line.terms[0].0),
            line: Some(line),
            minus,
            ..Total::default()
        });
    }
    None
}

/// Whether a row is `terms >= r` or `terms == r` with `r > 0`, or a multiple of it.
fn kept_above(model: &ModelRepr, terms: &[(usize, BigRational)]) -> bool {
    model.constraints.iter().any(|c| {
        let Some((row, constant)) = linear(model, c.body) else {
            return false;
        };
        let same = |(a, b): (&(usize, BigRational), &(usize, BigRational))| a.0 == b.0;
        if row.len() != terms.len() || !row.iter().zip(terms).all(same) {
            return false;
        }
        let by = &row[0].1 / &terms[0].1;
        if (row.iter().zip(terms)).any(|(a, b)| a.1 != &b.1 * &by) {
            return false;
        }
        let Some(side) = exact(c.rhs).map(|r| (r - constant) / &by) else {
            return false;
        };
        let lower = match c.sense {
            ConstraintSense::Eq => true,
            ConstraintSense::Ge => by.is_positive(),
            ConstraintSense::Le => by.is_negative(),
        };
        lower && side.is_positive()
    })
}

/// The factors of the product `id`, and whether it has a minus in front.
/// `None` for what is no product and for one that is too long.
fn factors(model: &ModelRepr, id: ExprId) -> Option<(bool, Vec<Factor>)> {
    let (mut minus, mut out) = (false, Vec::new());
    let mut stack = vec![(id, false)];
    while let Some((id, under)) = stack.pop() {
        match model.arena.get(id) {
            ExprNode::BinaryOp { op, left, right } if matches!(op, BinOp::Mul | BinOp::Div) => {
                stack.extend([(*right, under != (*op == BinOp::Div)), (*left, under)]);
            }
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => {
                minus = !minus;
                stack.push((*operand, under));
            }
            _ => out.push((id, under)),
        }
        if out.len() + stack.len() > FACTORS {
            return None;
        }
    }
    (out.len() > 1).then_some((minus, out))
}

/// The model with its sums.
struct Look<'a> {
    model: &'a ModelRepr,
    totals: Vec<Total>,
    /// The sum that a node is.
    of: HashMap<usize, usize>,
    /// The powers of each sum that the model has.
    powers: Vec<Vec<f64>>,
    /// The `z / t` of a `z ln(z / t)`.
    entropies: HashSet<usize>,
    ratios: Vec<Ratio>,
    used: Vec<bool>,
}

impl<'a> Look<'a> {
    /// The sums of `model`, and with its `rows` the other divisors. `None` without any, with
    /// too many columns, or once it is `late`.
    fn of(
        model: &'a ModelRepr,
        live: &[bool],
        poles: &[(ExprId, bool)],
        bounds: &[(f64, f64)],
        rows: Option<&Rows<'_>>,
        late: &dyn Fn() -> bool,
    ) -> Option<Look<'a>> {
        // Each different sum once, and which of them a node is.
        let mut totals: Vec<Total> = Vec::new();
        let mut of: HashMap<usize, usize> = HashMap::new();
        let mut poles = poles.to_vec();
        poles.sort_by_key(|(id, above)| (id.0, !above));
        poles.dedup_by_key(|(id, _)| *id);
        for (id, above) in poles {
            if late() {
                return None;
            }
            let other = || divisor(model, id, above, rows?);
            let Some(t) = total(model, id, bounds).or_else(other) else {
                continue;
            };
            of.insert(id.0, known(&mut totals, t));
        }
        let mut look = Look {
            model,
            totals,
            of,
            powers: Vec::new(),
            entropies: HashSet::new(),
            ratios: Vec::new(),
            used: Vec::new(),
        };
        if let Some(rows) = rows {
            look.with_rows(live, rows, late)?;
        }
        look.powers = vec![Vec::new(); look.totals.len()];
        look.used = vec![false; look.totals.len()];
        let nodes = || (0..model.arena.len()).filter(|&k| live[k]).map(ExprId);
        for id in nodes() {
            if let Some((base, p)) = power(model, id) {
                if let Some(&t) = look.of.get(&base.0) {
                    look.powers[t].push(p);
                }
            }
        }
        for id in nodes() {
            for (t, _) in look.steps(id).unwrap_or_default() {
                look.used[t] = true;
            }
        }
        for r in &look.ratios {
            look.used[r.total] = true;
        }
        let used = look.totals.iter().zip(&look.used).filter(|(_, &u)| u);
        let more = used.map(|(t, _)| t.added()).sum::<usize>();
        (look.used.contains(&true) && more <= MOST).then_some(look)
    }

    /// Find the shares that the rows through each pole speak of. `None` once it is `late`.
    fn with_rows(&mut self, live: &[bool], rows: &Rows<'_>, late: &dyn Fn() -> bool) -> Option<()> {
        let model = self.model;
        // What stands over each divisor.
        let mut above: Vec<Vec<Line>> = vec![Vec::new(); self.totals.len()];
        for id in (0..model.arena.len()).filter(|&k| live[k]).map(ExprId) {
            let Some((_, parts)) = factors(model, id) else {
                continue;
            };
            self.find_entropy(&parts);
            let mut left: HashMap<usize, f64> = HashMap::new();
            for (t, p) in parts.iter().filter_map(|&f| self.power(f)) {
                *left.entry(t).or_default() += p;
            }
            for (t, _) in left
                .into_iter()
                .filter(|(t, p)| *p < 0.0 && self.is_other(*t))
            {
                let over = |f: &&Factor| !f.1 && self.of.get(&f.0 .0) != Some(&t);
                let lines = parts
                    .iter()
                    .filter(over)
                    .filter_map(|f| Line::of(model, f.0));
                above[t].extend(lines.filter(|l| !l.terms.is_empty()));
            }
        }
        for (root, id) in roots(model).enumerate() {
            if late() {
                return None;
            }
            if let Some((ratio, t, lines)) = ratio(model, root, id, rows, late) {
                let total = known(&mut self.totals, t);
                above.resize(self.totals.len(), Vec::new());
                above[total].extend(lines);
                self.ratios.push(Ratio { total, ..ratio });
            }
        }
        for (t, above) in self.totals.iter_mut().zip(above) {
            if late() {
                return None;
            }
            let placed: Vec<usize> = t.terms.iter().map(|(j, _)| *j).collect();
            let line = t.line.as_ref().filter(|_| t.column.is_none());
            t.through = rows
                .shares(t.column, line, &above, &placed)
                .unwrap_or_default();
        }
        let totals = &self.totals;
        self.ratios.retain(|r| {
            let holds = |e: &ExprId| {
                let through = &totals[r.total].through;
                Line::of(model, *e).is_some_and(|l| through.holds(&l))
            };
            r.parts.iter().all(|(_, e)| holds(e))
        });
        Some(())
    }

    /// Whether `t` is no sum of nonnegative terms.
    fn is_other(&self, t: usize) -> bool {
        self.totals[t].line.is_some()
    }

    /// Keep the quotient of a relative entropy among `parts`, the factors of a product.
    fn find_entropy(&mut self, parts: &[Factor]) {
        for (id, _) in parts.iter().filter(|f| !f.1) {
            let ExprNode::FunctionCall { func, args } = self.model.arena.get(*id) else {
                continue;
            };
            let log = matches!(func, MathFunc::Log | MathFunc::Log2 | MathFunc::Log10);
            let Some((_, inner)) = args.first().and_then(|a| factors(self.model, *a)) else {
                continue;
            };
            let line = |f: &Factor| Line::of(self.model, f.0).filter(|l| !l.terms.is_empty());
            let over: Vec<Line> = inner.iter().filter(|f| !f.1).filter_map(line).collect();
            let both = parts.iter().filter(|f| !f.1).filter_map(line);
            if log && both.into_iter().any(|l| over.contains(&l)) {
                self.entropies.insert(args[0].0);
            }
        }
    }

    /// The model over the shares.
    fn shared(&self, live: &[bool], bounds: &[(f64, f64)]) -> Shared {
        let model = self.model;
        let mut out = Shared {
            model: model.clone(),
            stands: Vec::new(),
            zeros: Vec::new(),
            loose: Vec::new(),
        };
        let columns: Vec<Option<Columns>> = (self.totals.iter().zip(&self.used))
            .map(|(t, &u)| u.then(|| add(&mut out, t, bounds)))
            .collect();
        let new = &mut out.model;
        let mut at: Vec<ExprId> = (0..model.arena.len()).map(ExprId).collect();
        for k in (0..model.arena.len()).filter(|&k| live[k]) {
            if let Some(other) = self.written(ExprId(k), &columns, &at, new) {
                at[k] = other;
                continue;
            }
            let node = model.arena.get(ExprId(k));
            let moves = |id: &ExprId| at[id.0] != *id;
            if operands(node).unwrap_or_default().iter().any(moves) {
                at[k] = new.arena.add(moved(node.clone(), &at));
            }
        }
        new.objective = at[model.objective.0];
        for (new, old) in new.constraints.iter_mut().zip(&model.constraints) {
            new.body = at[old.body.0];
        }
        for r in &self.ratios {
            let shares = columns[r.total].as_ref().expect("in use");
            let mut terms = Vec::new();
            for &(k, id) in &r.rest {
                terms.push(scaled(&mut new.arena, k, at[id.0]));
            }
            for &(k, id) in &r.parts {
                let args = vec![self.share(id, shares, new).expect("it holds")];
                let func = r.func;
                let log = new.arena.add(ExprNode::FunctionCall { func, args });
                terms.push(scaled(&mut new.arena, k, log));
            }
            let body = sum_of(&mut new.arena, terms);
            match r.root {
                0 => new.objective = body,
                k => new.constraints[k - 1].body = body,
            }
        }
        out
    }

    /// `p`, or the power of the sum `t` that the model has and that is `p` but for rounding:
    /// `-1.9090909090909092 + 1` is not its -0.9090909090909091, and each power has a column
    /// and a relaxation of its own.
    fn known(&self, t: usize, p: f64) -> f64 {
        let same = |q: &&f64| (**q - p).abs() <= ULPS * f64::EPSILON * p.abs().max(1.0);
        self.powers[t].iter().find(same).copied().unwrap_or(p)
    }

    /// The sum that `factor` is a power of, and the power.
    fn power(&self, (id, under): Factor) -> Option<(usize, f64)> {
        let (base, p) = power(self.model, id).unwrap_or((id, 1.0));
        Some((*self.of.get(&base.0)?, if under { -p } else { p }))
    }

    /// The factors of the product `id` that become shares, with their sums.
    fn steps(&self, id: ExprId) -> Option<Vec<(usize, Factor)>> {
        let (_, parts) = factors(self.model, id)?;
        let mut out: Vec<(usize, Factor)> = Vec::new();
        for t in 0..self.totals.len() {
            if self.is_other(t) && self.entropies.contains(&id.0) {
                continue;
            }
            let powers = parts.iter().filter_map(|&f| self.power(f));
            let powers = powers.filter(|(own, _)| *own == t);
            let whole = powers.clone().all(|(_, p)| p.fract() == 0.0);
            if self.totals[t].minus && !whole {
                continue;
            }
            let mut left = powers.fold(0.0, |s, (_, p)| s + p);
            for &f in &parts {
                if left >= 0.0 {
                    break;
                }
                if !self.is_part(t, f) || out.iter().any(|(_, g)| *g == f) {
                    continue;
                }
                // `x^2 / t` stays.
                if parts.iter().filter(|g| **g == f).count() > 1 {
                    return None;
                }
                out.push((t, f));
                left += 1.0;
            }
        }
        Some(out)
    }

    /// Whether `factor` is a sum over variables of the sum `t`, one of them at least.
    fn is_part(&self, t: usize, (id, under): Factor) -> bool {
        let own = |j: usize| self.totals[t].terms.iter().any(|(i, _)| *i == j);
        if under || self.of.get(&id.0) == Some(&t) {
            return false;
        }
        if self.is_other(t) {
            let through = &self.totals[t].through;
            return Line::of(self.model, id).is_some_and(|l| through.holds(&l));
        }
        match self.model.arena.get(id) {
            ExprNode::Variable { index, .. } => own(*index),
            ExprNode::Constant(_) => false,
            _ => linear(self.model, id).is_some_and(|(terms, c)| {
                let fits = |(j, k): &(usize, BigRational)| own(*j) && plain(k).is_some();
                c.is_zero() && !terms.is_empty() && terms.iter().all(fits)
            }),
        }
    }

    /// The node `id` over the new `columns`, with the other nodes at their places `at`; `None`
    /// where it stays as it is but for those.
    fn written(
        &self,
        id: ExprId,
        columns: &[Option<Columns>],
        at: &[ExprId],
        out: &mut ModelRepr,
    ) -> Option<ExprId> {
        let own = |id: ExprId| {
            let &t = self.of.get(&id.0)?;
            columns[t].as_ref().filter(|_| !self.totals[t].minus)
        };
        // A power of a sum, or a division by one, without a term of it.
        if let Some((base, _)) = power(self.model, id) {
            let left = own(base)?.total;
            let ExprNode::BinaryOp { op, right, .. } = *self.model.arena.get(id) else {
                return None;
            };
            return Some(out.arena.add(ExprNode::BinaryOp { op, left, right }));
        }
        let steps = self.steps(id).unwrap_or_default();
        if steps.is_empty() {
            let ExprNode::BinaryOp {
                op: BinOp::Div,
                left,
                right,
            } = *self.model.arena.get(id)
            else {
                return None;
            };
            let (op, left, right) = (BinOp::Div, at[left.0], own(right)?.total);
            return Some(out.arena.add(ExprNode::BinaryOp { op, left, right }));
        }
        let (mut minus, parts) = factors(self.model, id)?;
        // The power that is left of each sum that gives a share.
        let mut left: Vec<Option<f64>> = vec![None; self.totals.len()];
        for (t, _) in &steps {
            *left[*t].get_or_insert(0.0) += 1.0;
        }
        let (mut above, mut below) = (Vec::new(), Vec::new());
        for &f in &parts {
            if let Some((t, _)) = steps.iter().find(|(_, g)| *g == f) {
                above.push(self.share(f.0, columns[*t].as_ref()?, out)?);
            } else if let Some((t, p)) = self.power(f).filter(|(t, _)| left[*t].is_some()) {
                left[t] = Some(left[t]? + p);
                minus ^= self.totals[t].minus && p % 2.0 != 0.0;
            } else if f.1 {
                below.push(at[f.0 .0]);
            } else {
                above.push(at[f.0 .0]);
            }
        }
        for (t, (p, c)) in left.into_iter().zip(columns).enumerate() {
            let (Some(p), Some(c)) = (p, c) else {
                continue;
            };
            let p = self.known(t, p);
            if p == 1.0 {
                above.push(c.total);
            } else if p.abs() > ULPS * f64::EPSILON {
                let right = out.arena.add(ExprNode::Constant(p));
                let (op, left) = (BinOp::Pow, c.total);
                above.push(out.arena.add(ExprNode::BinaryOp { op, left, right }));
            }
        }
        let mut chain = |op: BinOp, whole: ExprId, parts: Vec<ExprId>| {
            parts.into_iter().fold(whole, |left, right| {
                out.arena.add(ExprNode::BinaryOp { op, left, right })
            })
        };
        let first = above.remove(0);
        let product = chain(BinOp::Mul, first, above);
        let product = chain(BinOp::Div, product, below);
        Some(match minus {
            true => {
                let (op, operand) = (UnOp::Neg, product);
                out.arena.add(ExprNode::UnaryOp { op, operand })
            }
            false => product,
        })
    }

    /// The sum `id` divided by the total.
    fn share(&self, id: ExprId, columns: &Columns, out: &mut ModelRepr) -> Option<ExprId> {
        let (terms, _) = linear(self.model, id)?;
        let terms: Option<Vec<ExprId>> = (terms.iter())
            .map(|(j, k)| Some(scaled(&mut out.arena, plain(k)?, *columns.share.get(j)?)))
            .collect();
        Some(sum_of(&mut out.arena, terms?))
    }
}

/// The place of `t` in `totals`, where it is put if it is not there.
fn known(totals: &mut Vec<Total>, t: Total) -> usize {
    totals.iter().position(|o| o.same(&t)).unwrap_or_else(|| {
        totals.push(t);
        totals.len() - 1
    })
}

/// The logarithms of `root`, whose body is `id`, that are some of shares, with their divisor
/// and what stands over it.
fn ratio(
    model: &ModelRepr,
    root: usize,
    id: ExprId,
    rows: &Rows<'_>,
    late: &dyn Fn() -> bool,
) -> Option<(Ratio, Total, Vec<Line>)> {
    let (all, logs) = logarithms(model, id);
    // Each different factor, and the one that cancels it, by number: with 3,186 logarithms
    // (MINLPLib arki0021) the sums of all the pairs took 15 s.
    let mut number: HashMap<BigRational, usize> = HashMap::new();
    let mut signs: Vec<(usize, usize)> = Vec::with_capacity(logs.len());
    for l in &logs {
        let mut of = |k: BigRational| {
            let next = number.len();
            *number.entry(k).or_insert(next)
        };
        let k = &all[l.0].0;
        signs.push((of(k.clone()), of(-k)));
    }
    let groups = logs.iter().enumerate().flat_map(|(k, a)| {
        let whole = || {
            let own: Vec<Logarithm> = logs[k..].iter().filter(|b| b.1 == a.1).copied().collect();
            let sum: BigRational = own.iter().map(|l| &all[l.0].0).sum();
            sum.is_zero().then_some(own)
        };
        let first = logs[..k].iter().all(|b| b.1 != a.1);
        let (logs, signs) = (&logs, &signs);
        let pairs = (k + 1..logs.len())
            .filter(move |&i| logs[i].1 == a.1 && signs[i].0 == signs[k].1)
            .map(move |i| vec![*a, logs[i]]);
        first.then(whole).flatten().into_iter().chain(pairs)
    });
    for group in groups {
        if late() {
            return None;
        }
        for (at, &(_, func, base)) in group.iter().enumerate() {
            let Some(t) = divisor(model, base, true, rows) else {
                continue;
            };
            let others = || {
                group
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != at)
                    .map(|(_, l)| l)
            };
            let above: Option<Vec<Line>> = others().map(|l| Line::of(model, l.2)).collect();
            let above = above?;
            let line = t.line.as_ref().filter(|_| t.column.is_none());
            let Some(through) = rows.shares(t.column, line, &above, &[]) else {
                continue;
            };
            if !above.iter().all(|l| through.holds(l)) {
                continue;
            }
            let own = |place: usize| group.iter().any(|l| l.0 == place);
            let rest = (all.iter().enumerate()).filter(|(k, _)| !own(*k));
            let rest: Option<Vec<_>> = rest.map(|(_, (k, id))| Some((plain(k)?, *id))).collect();
            let parts: Option<Vec<_>> =
                others().map(|l| Some((plain(&all[l.0].0)?, l.2))).collect();
            let ratio = Ratio {
                root,
                rest: rest?,
                func,
                parts: parts?,
                total: 0,
            };
            return Some((ratio, t, above));
        }
    }
    None
}

/// The columns and rows of `t`.
fn add(shared: &mut Shared, t: &Total, bounds: &[(f64, f64)]) -> Columns {
    let Shared {
        model: out,
        stands,
        zeros,
        loose,
    } = shared;
    let node = |out: &mut ModelRepr, index: usize| {
        let (name, size, shape) = (out.variables[index].name.clone(), 1, vec![]);
        out.arena.add(ExprNode::Variable {
            name,
            index,
            size,
            shape,
        })
    };
    let column = |out: &mut ModelRepr, name: &str, (lower, upper): (f64, f64)| {
        let v = VarData {
            kind: VarType::Continuous,
            lower,
            upper,
        };
        let name = format!("{name}_{}", out.variables.len());
        out.n_vars += 1;
        add_column(&mut out.arena, &mut out.variables, name, v)
    };
    let row = |out: &mut ModelRepr, terms: Vec<ExprId>, sense, rhs: f64, name: &str| {
        let body = sum_of(&mut out.arena, terms);
        out.constraints.push(ConstraintRepr {
            body,
            sense,
            rhs,
            name: Some(name.into()),
        });
    };
    let eq = ConstraintSense::Eq;
    // The terms of a sum, or of another divisor.
    let (base, constant): (Vec<(usize, f64)>, f64) = match &t.line {
        None => (t.terms.clone(), 0.0),
        Some(l) => {
            let number = |v: &BigRational| plain(v).expect("by `divisor` and `Rows::shares`");
            let terms = l.terms.iter().map(|(j, k)| (*j, number(k)));
            (terms.collect(), number(&l.constant))
        }
    };
    let weighed = |out: &mut ModelRepr, of: &[ExprId], by: &[(usize, f64)]| -> Vec<ExprId> {
        let each = of.iter().zip(by);
        each.map(|(&id, &(_, k))| scaled(&mut out.arena, k, id))
            .collect()
    };
    let total = match t.column {
        Some(j) => node(out, j),
        None => {
            let parts: Vec<ExprId> = base.iter().map(|&(j, _)| node(out, j)).collect();
            let mut terms = weighed(out, &parts, &base);
            let mut whole = terms.clone();
            if constant != 0.0 {
                whole.push(out.arena.add(ExprNode::Constant(constant)));
            }
            stands.push(sum_of(&mut out.arena, whole));
            let total = column(out, "total", (0.0, f64::INFINITY));
            terms.push(scaled(&mut out.arena, -1.0, total));
            row(out, terms, eq, -constant, "total");
            total
        }
    };
    let mut shares = Vec::new();
    // A row `r t = x - c` for those that the model divides, and the rows below for all.
    let mut place = |out: &mut ModelRepr, j: usize, c: f64, range: (f64, f64), linked: bool| {
        let x = node(out, j);
        let left = match c {
            0.0 => x,
            _ => {
                let less = out.arena.add(ExprNode::Constant(-c));
                sum_of(&mut out.arena, vec![x, less])
            }
        };
        let (op, right) = (BinOp::Div, total);
        stands.push(out.arena.add(ExprNode::BinaryOp { op, left, right }));
        zeros.push((j, c, out.variables.len()));
        let share = column(out, "share", range);
        if linked {
            let (op, left) = (BinOp::Mul, share);
            let product = out.arena.add(ExprNode::BinaryOp { op, left, right });
            let minus = scaled(&mut out.arena, -1.0, x);
            row(out, vec![product, minus], eq, -c, "share");
        } else {
            loose.push(out.variables.len() - 1);
        }
        shares.push(share);
    };
    for &(j, k) in &t.terms {
        place(out, j, 0.0, (0.0, (t.whole / k).next_up()), true);
    }
    let through = &t.through;
    for (s, &(j, c)) in through.at.iter().enumerate().skip(t.terms.len()) {
        place(out, j, c, through.range(s, bounds), s < through.linked);
    }
    if !t.terms.is_empty() {
        let terms = weighed(out, &shares, &t.terms);
        row(out, terms, eq, t.whole, "shares");
    }
    for (terms, sense, side) in &through.rows {
        // The row that makes the column the sum is there.
        let all = terms.len() == t.terms.len() && terms.iter().all(|(s, _)| *s < t.terms.len());
        if all && t.column.is_some() && *sense == eq && *side != 0.0 {
            continue;
        }
        let of: Vec<ExprId> = terms.iter().map(|(s, _)| shares[*s]).collect();
        let terms = weighed(out, &of, terms);
        row(out, terms, *sense, *side, "shares");
    }
    let by = match through.at.is_empty() {
        true => t.terms.iter().map(|(j, _)| *j).collect(),
        false => through.at[..through.linked]
            .iter()
            .map(|(j, _)| *j)
            .collect::<Vec<_>>(),
    };
    let mut share = HashMap::new();
    for (j, s) in by.into_iter().zip(shares) {
        share.entry(j).or_insert(s);
    }
    Columns { total, share }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VarType::Continuous;
    use crate::{Expr, Model, ObjectiveSense::Minimize, Var};

    const INF: f64 = f64::INFINITY;

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    fn dice(state: &mut u64, n: u64) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state % n) as usize
    }

    /// `n` variables from 0 to `upper`, and `more`'s objective and row over them.
    fn model(n: usize, upper: f64, more: impl Fn(&mut Model, &[Var]) -> Expr) -> ModelRepr {
        let mut m = Model::new();
        let x: Vec<Var> = (0..n)
            .map(|_| m.add_var(Continuous, 0.0, upper).unwrap())
            .collect();
        let objective = more(&mut m, &x);
        m.set_objective(Minimize, objective).unwrap();
        repr(&m)
    }

    /// Each point of `before` with its shares is a point of `after`, with the same values.
    fn keeps_points(before: &ModelRepr, state: &mut u64) -> ModelRepr {
        let Shared {
            model: after,
            stands,
            ..
        } = as_shares(before, None).expect("shares");
        assert_eq!(after.n_vars, before.n_vars + stands.len());
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
        for _ in 0..200 {
            let any = |v: &discopt_core::expr::VarInfo, state: &mut u64| {
                v.ub[0].min(9.0) * (1 + dice(state, 1000)) as f64 / 1000.0
            };
            let mut x: Vec<f64> = before.variables.iter().map(|v| any(v, state)).collect();
            // A variable that is a sum has the value its row gives.
            for c in before.constraints.iter().filter(|c| c.rhs == 0.0) {
                if c.sense == ConstraintSense::Eq {
                    let t = before.n_vars - 1;
                    x[t] = 0.0;
                    x[t] = before.evaluate_expr(c.body, &x);
                }
            }
            for &id in &stands {
                x.push(after.evaluate_expr(id, &x));
            }
            for (v, &x) in after.variables.iter().zip(&x).skip(before.n_vars) {
                assert!(v.lb[0] <= x && x <= v.ub[0] * (1.0 + 1e-12), "{v:?} {x}");
            }
            let (a, b) = (before.evaluate_objective(&x), after.evaluate_objective(&x));
            assert!(near(a, b), "{a} {b} at {x:?}");
            for (k, new) in after.constraints.iter().enumerate() {
                let value = after.evaluate_expr(new.body, &x);
                match before.constraints.get(k) {
                    Some(old) => assert!(near(before.evaluate_expr(old.body, &x), value)),
                    None => assert!(near(value, new.rhs), "{new:?} is {value}"),
                }
            }
        }
        after
    }

    /// Whether the model divides by a sum of variables or has a negative power of one.
    fn has_sum_below(m: &ModelRepr) -> bool {
        let live = reached(m);
        (0..live.len())
            .filter(|&k| live[k])
            .filter_map(|k| linear(m, pole(m, ExprId(k))?.0))
            .any(|(terms, constant)| terms.len() > 1 && constant.is_zero())
    }

    #[test]
    fn a_point_keeps_its_values() {
        let mut state = 20261229;
        type Body = fn(&mut Model, &[Var]) -> Expr;
        let bodies: [Body; 8] = [
            |_, x| 3.0 * x[0] / (x[0] + x[1] + x[2]),
            |_, x| x[1] - 2.0 * x[0] * (x[0] + 2.0 * x[1]).pow(-1.0),
            |_, x| -(x[0] * (5.0 * (x[0] + x[1]).pow(-0.7))) + (x[0] + x[1]).pow(-1.7) * x[1],
            |_, x| (x[0] / (x[0] + x[1])).pow(2.0) + 1.0 / (x[0] + x[1]),
            |_, x| x[0] * x[1] / (x[0] + x[1]).pow(2.0) * x[2],
            |_, x| (2.0 * x[0] + 3.0 * x[1] - x[2]) / (x[0] + x[1] + x[2]),
            |_, x| x[2] / (x[0] / (x[0] + x[1]) + 1.0) - (x[0] / (x[0] + x[1])).exp(),
            |m, x| {
                let share = x[1] / (x[1] + 4.0 * x[2]);
                m.add_constraint(0.25, share + x[0], INF).unwrap();
                x[0] + x[2] / (x[1] + x[2])
            },
        ];
        for body in bodies {
            let after = keeps_points(&model(3, 9.0, body), &mut state);
            assert!(!has_sum_below(&after), "{after:?}");
        }
        // Without an upper end.
        keeps_points(&model(3, INF, bodies[0]), &mut state);
    }

    /// Random linear rows, integers and divisors: every point of a grid that is one of the
    /// model, by arithmetic without rounding, keeps all rows and ranges over the shares and has
    /// the same value.
    #[test]
    fn no_point_is_lost_to_a_row_through_the_pole() {
        let mut state = 292;
        let (mut with_rows, mut switched, mut logs, mut compared) = (0, 0, 0, 0u64);
        for round in 0..400 {
            let number = |state: &mut u64| [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0][dice(state, 7)];
            let mut m = Model::new();
            let mut ends = Vec::new();
            for j in 0..4 {
                let whole = j == 3 && dice(&mut state, 2) == 0;
                let lo = match whole {
                    true => -(dice(&mut state, 2) as f64),
                    false => [0.0, 0.0, 0.5, -1.0][dice(&mut state, 4)],
                };
                let hi = lo + if whole { 1.0 } else { 2.0 };
                let kind = if whole { VarType::Integer } else { Continuous };
                ends.push((m.add_var(kind, lo, hi).unwrap(), lo, hi, whole));
            }
            let x: Vec<Var> = ends.iter().map(|e| e.0).collect();
            let line = |by: &[f64]| {
                (by.iter().zip(&x)).fold(Expr::from(0.0), |s, (&k, &x)| match k {
                    0.0 => s,
                    _ => s + k * x,
                })
            };
            let at = |by: &[f64], p: &[f64]| by.iter().zip(p).map(|(k, x)| k * x).sum::<f64>();
            // The pole is where the first column, or a sum, is at its least.
            let corner: Vec<f64> = (ends.iter())
                .map(|&(_, lo, hi, _)| if dice(&mut state, 3) == 0 { hi } else { lo })
                .collect();
            let mut base = vec![1.0, 0.0, 0.0, 0.0];
            if dice(&mut state, 3) == 0 {
                base[1] = number(&mut state);
            }
            let least: f64 = (base.iter().zip(&ends))
                .map(|(k, e)| (k * e.1).min(k * e.2))
                .sum();
            let t = || line(&base) - least;
            for _ in 0..1 + dice(&mut state, 3) {
                let by: Vec<f64> = (0..4).map(|_| number(&mut state)).collect();
                // Most of them go through a corner.
                let mut side = at(&by, &corner);
                side += [0.0, 0.0, 0.0, 0.5, -0.5][dice(&mut state, 5)];
                let (lo, hi) = [(-INF, side), (side, INF), (side, side)][dice(&mut state, 3)];
                m.add_constraint(lo, line(&by), hi).unwrap();
            }
            let mut over = vec![0.0, 0.0, 1.0, 0.0];
            over[1 + 2 * dice(&mut state, 2)] = number(&mut state);
            let shift = -at(&over, &corner);
            let by_log = round % 3 == 0;
            let body = match by_log {
                true => (line(&over) + shift).log() - t().log() + x[1],
                false => (line(&over) + shift) * t().pow(-1.0) + x[1],
            };
            m.set_objective(Minimize, body).unwrap();
            let before = repr(&m);
            let Some(Shared {
                model: after,
                stands,
                ..
            }) = as_shares(&before, None)
            else {
                continue;
            };
            with_rows += 1;
            logs += usize::from(by_log);
            switched += usize::from(ends[3].3 && stands.len() > 2);
            let steps = |j: usize| if ends[j].3 { 2 } else { 9 };
            let size = |j: usize| if ends[j].3 { 1.0 } else { 0.25 };
            for k in 0..(0..4).map(steps).product::<usize>() {
                let (mut k, mut p) = (k, Vec::new());
                for j in 0..4 {
                    p.push(ends[j].1 + size(j) * (k % steps(j)) as f64);
                    k /= steps(j);
                }
                let value = before.evaluate_objective(&p);
                let kept = |c: &ConstraintRepr| {
                    let v = before.evaluate_expr(c.body, &p);
                    match c.sense {
                        ConstraintSense::Le => v <= c.rhs,
                        ConstraintSense::Ge => v >= c.rhs,
                        ConstraintSense::Eq => v == c.rhs,
                    }
                };
                if !value.is_finite() || !before.constraints.iter().all(kept) {
                    continue;
                }
                for &id in &stands {
                    p.push(after.evaluate_expr(id, &p));
                }
                let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(1.0);
                let other = after.evaluate_objective(&p);
                assert!(near(value, other), "{value} {other} at {p:?}: {before:?}");
                for (v, &x) in after.variables.iter().zip(&p) {
                    assert!(v.lb[0] <= x && x <= v.ub[0], "{x} of {v:?} at {p:?}");
                }
                for c in &after.constraints {
                    let v = after.evaluate_expr(c.body, &p);
                    let fine = match c.sense {
                        ConstraintSense::Le => v <= c.rhs + 1e-9,
                        ConstraintSense::Ge => v >= c.rhs - 1e-9,
                        ConstraintSense::Eq => near(v, c.rhs),
                    };
                    assert!(fine, "{c:?} is {v} at {p:?}: {before:?}");
                    compared += 1;
                }
            }
        }
        println!("{with_rows} models, {switched} switched, {logs} logs, {compared} rows");
        assert!(with_rows > 60 && switched > 10 && logs > 10 && compared > 100_000);
    }

    /// A variable that a row makes the sum gives its own column.
    #[test]
    fn a_sum_may_have_a_variable() {
        let mut state = 7;
        for sign in [1.0, -1.0] {
            let mut m = Model::new();
            let x: Vec<Var> = (0..2)
                .map(|_| m.add_var(Continuous, 0.0, 9.0).unwrap())
                .collect();
            let t = m.add_var(Continuous, 0.0, INF).unwrap();
            // `sign (x + 2 y - t) = 0`; the points above take the value of the row as it is.
            let row = sign * (x[0] + 2.0 * x[1] - t);
            m.add_constraint(0.0, row, 0.0).unwrap();
            m.set_objective(Minimize, x[0] / t + 3.0 * x[1] * t.pow(-1.5))
                .unwrap();
            let before = repr(&m);
            let Shared {
                model: after,
                stands,
                ..
            } = as_shares(&before, None).expect("shares");
            assert_eq!(stands.len(), 2, "no column for the sum");
            assert_eq!(after.constraints.len(), before.constraints.len() + 3);
            if sign > 0.0 {
                keeps_points(&before, &mut state);
            }
        }
    }

    /// `-1.9090909090909092 + 1` is the model's own -0.9090909090909091.
    #[test]
    fn a_power_that_is_there_is_used_again() {
        let p = 10.0 / 11.0;
        let m = model(2, 9.0, |_, x| {
            let t = || x[0] + x[1];
            t().pow(-p) - x[0] * t().pow(-p - 1.0)
        });
        assert_ne!(-p - 1.0 + 1.0, -p);
        let after = as_shares(&m, None).expect("shares").model;
        let live = reached(&after);
        let powers = (0..live.len()).filter(|&k| live[k]);
        let powers: Vec<f64> = powers
            .filter_map(|k| Some(power(&after, ExprId(k))?.1))
            .collect();
        assert_eq!(powers, vec![-p; 2]);
    }

    #[test]
    fn what_has_no_use_for_shares_stays() {
        let stays = |m: &ModelRepr| assert!(as_shares(m, None).is_none(), "{m:?}");
        // Convex as it is.
        stays(&model(2, 9.0, |_, x| x[0] * x[0] / (x[0] + x[1])));
        stays(&model(2, 9.0, |_, x| 1.0 / (x[0] + x[1])));
        // No pole in the box.
        stays(&model(2, 9.0, |_, x| x[0] / (x[0] + x[1] + 1.0)));
        for (lower, upper) in [(1.0, 1.0), (0.5, INF)] {
            stays(&model(2, 9.0, |m, x| {
                let sum = 2.0 * x[0] + 2.0 * x[1];
                m.add_constraint(lower, sum, upper).unwrap();
                x[0] / (x[0] + x[1])
            }));
        }
        // A term with the other sign: the quotient has no end.
        stays(&model(2, 9.0, |_, x| x[0] / (x[0] - x[1])));
        // Nothing of the sum above.
        stays(&model(3, 9.0, |_, x| x[2] / (x[0] + x[1])));
        // A row that says `sum <= 1` does not keep it above 0.
        let m = model(2, 9.0, |m, x| {
            m.add_constraint(-INF, x[0] + x[1], 1.0).unwrap();
            x[0] / (x[0] + x[1])
        });
        assert!(as_shares(&m, None).is_some());
    }

    /// Each step asks for the time, and the answer is then none: the look at MINLPLib arki0021
    /// took 60 s of a limit of 10.
    #[test]
    fn the_look_ends_when_it_is_late() {
        let m = model(6, 9.0, |m, x| {
            m.add_constraint(0.0, x[0] + x[1] - x[2], 0.0).unwrap();
            let share = x[0] / x[2] + x[3] / (x[3] + x[4]);
            share + (x[0] + 0.0).log() - (x[2] + 0.0).log() + x[5]
        });
        let live = reached(&m);
        let poles: Vec<_> = (0..m.arena.len())
            .filter(|&k| live[k])
            .filter_map(|k| pole(&m, ExprId(k)))
            .collect();
        let bounds = implied_bounds(&m, None);
        let rows = Rows::of(&m, &bounds);
        let asked = std::cell::Cell::new(0);
        let look = |most: usize| {
            asked.set(0);
            let late = || {
                asked.set(asked.get() + 1);
                asked.get() > most
            };
            Look::of(&m, &live, &poles, &bounds, Some(&rows), &late).is_some()
        };
        assert!(look(usize::MAX));
        let all = asked.get();
        assert!(all > 6, "{all}"); // the last one is the pair of logarithms
        for most in 0..all {
            assert!(!look(most), "{most} of {all}");
            // The body whose logarithms it stops in is left, and the next one asks again.
            assert!(asked.get() <= most + 2);
        }
    }
}
