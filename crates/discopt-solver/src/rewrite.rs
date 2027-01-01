//! Exact rewrites of a nonconvex model into terms with better estimators (#2610).
//!
//! - `(a + b e^u) / (c + c e^u)`, which is `a/c + (b - a)/c sigmoid(u)`.
//! - `(a t + b) / (c t + d)`, which is `a/c + (b - a d/c) / (c t + d)`: convex or concave on
//!   either side of its pole. `t` may be any affine expression.
//! - A product of two different affine expressions, written out and added up with the
//!   others, so that a product of two variables is there once (`ex5_2_5`).
//! - `affine * log(affine)` terms, added up by the argument `t` of the logarithm, with
//!   as much of each as `t log t` as leaves the fewest columns beside it: the
//!   Gibbs energies of `ex6_2_*` (`_relax/log_collection.py`, #2893).
//! - A free variable that carries the objective through one equation: the side that does
//!   not bind is dropped, which can leave a convex model.
//! - A second-order cone in squared form, `q(x) <= k t^2` or `q(x) <= k y z` with `t`, `y`
//!   and `z` nonnegative, as a norm: `sqrt(q) <= sqrt(k) t` or, for the second (Lobo et al.
//!   1998), `sqrt(4 q / k + (y - z)^2) <= y + z`. The set is the same and the function is
//!   convex. Other quadratic rows with one negative eigenvalue ([`crate::cones`]) only
//!   where that makes the whole model convex: the spatial search does better without.
//! - A `max` or `min` with a nonlinear piece, as a column with a row per piece
//!   ([`crate::kinks`]).
//! - Complementarity, `min(f, g) = 0` and its form for a variable with two ends, over a column
//!   per side ([`crate::complementarity`]).
//! - A product `x_i t^-q` of a term of the sum `t` with a pole at `t = 0`, over the share
//!   `x_i / t` ([`crate::shares`]).
//! - A term that an equation of two terms makes shorter ([`crate::twins`]).
//!
//! The arithmetic is exact but for two things in the terms with logarithms: `log k` of a
//! number is a floating-point value, and what decimal data leave where they should cancel
//! is dropped ([`DUST`]). What both can change over the box is added up, and the
//! objective's bound and the sides of the rows are moved out by it; an equation that
//! would need this stays as it was given.
//!
//! Each coefficient is rounded once, to the nearest number, when it is written. That is
//! as a caller's own decimal data are rounded, and the bound does not account for it.
//! The points found are judged on the model as it was given.

use crate::complementarity::as_pairs;
use crate::cones::{self, Known};
use crate::kinks::as_columns;
use crate::logic::{implied_bounds, Lowered};
use crate::poly::{exact, Monomial, Poly};
use crate::shares::as_shares;
use discopt_core::bnb::point_check::{operands, Completion, Zero};
use discopt_core::bnb::spatial_solve::{Solution, SolveOptions};
use discopt_core::clock;
use discopt_core::clock::Instant;
use discopt_core::debug::{self, Columns, PointOf, Stands};
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, ObjectiveSense, UnOp,
    VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero as _};
use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

/// The most a body may change by coefficients left out because decimal data did not
/// cancel exactly, as in `8.9 + 1.5 - 10.4`.
const DUST: f64 = 1e-12;
/// The solver's infinity.
const INF: f64 = 1e20;

type Q = BigRational;

/// `constant + sum coefficient * column`
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Affine {
    pub(crate) terms: BTreeMap<usize, Q>,
    pub(crate) constant: Q,
}

impl Affine {
    pub(crate) fn new(constant: Q) -> Self {
        Affine {
            terms: BTreeMap::new(),
            constant,
        }
    }

    fn of(p: &Poly) -> Option<Affine> {
        let mut out = Affine::new(Q::zero());
        for (m, c) in &p.0 {
            match m.as_slice() {
                [] => out.constant = c.clone(),
                [(j, 1)] => {
                    out.terms.insert(*j, c.clone());
                }
                _ => return None,
            }
        }
        Some(out)
    }

    fn add(&mut self, other: &Affine, times: &Q) {
        self.constant += &other.constant * times;
        for (&j, c) in &other.terms {
            let v = self.terms.entry(j).or_insert_with(Q::zero);
            *v += c * times;
            if v.is_zero() {
                self.terms.remove(&j);
            }
        }
    }

    fn times(&self, by: &Q) -> Affine {
        let mut out = Affine::new(Q::zero());
        if !by.is_zero() {
            out.add(self, by);
        }
        out
    }

    /// How many products with a logarithm this is.
    fn len(&self) -> usize {
        self.terms.len() + usize::from(!self.constant.is_zero())
    }

    /// The exact range over the box, if that is finite.
    fn range(&self, bounds: &[(f64, f64)]) -> Option<(Q, Q)> {
        let (mut low, mut high) = (self.constant.clone(), self.constant.clone());
        for (&j, c) in &self.terms {
            let (l, u) = bounds[j];
            if l <= -INF || u >= INF {
                return None;
            }
            let (l, u) = (exact(l)?, exact(u)?);
            let (a, b) = if c.is_positive() { (l, u) } else { (u, l) };
            low += c * a;
            high += c * b;
        }
        Some((low, high))
    }
}

/// `model` rewritten, and how to read its points.
pub(crate) struct Rewritten {
    lowered: Lowered,
    /// The variables that carry parts of the objective and their rows, which lost a side.
    carriers: Vec<(usize, usize)>,
    /// How far the objective as written may be from the given one.
    off: f64,
    /// What each of the columns after the given ones stands for, over the columns before it,
    /// and a model with these nodes.
    more: Vec<ExprId>,
    whole: Arc<ModelRepr>,
    /// Which of [`Self::more`] are shares and their sums ([`crate::shares`]).
    shares: Range<usize>,
    /// Where a share is 0.
    zeros: Vec<Zero>,
    /// The shares that no row defines.
    loose: Vec<usize>,
    /// Rows are written shorter by others.
    shorter: bool,
    /// The same without that, if neither has columns or rows of its own.
    plain: Option<ModelRepr>,
}

impl Rewritten {
    /// `None` when nothing changes, and when `deadline` passes first.
    pub(crate) fn of(model: &ModelRepr, deadline: Option<Instant>) -> Option<Rewritten> {
        Self::written(model, deadline, false)
    }

    /// With every row that is a cone as a norm. `None` when [`Self::of`] has them all.
    pub(crate) fn with_cones(model: &ModelRepr, deadline: Option<Instant>) -> Option<Rewritten> {
        Self::written(model, deadline, true)
    }

    fn written(model: &ModelRepr, deadline: Option<Instant>, all: bool) -> Option<Rewritten> {
        let less = crate::twins::shorter(model);
        let plain = Self::with_rows(model, None, deadline, all);
        if less.is_none() {
            return plain;
        }
        let mut out = Self::with_rows(model, less, deadline, all)?;
        out.shorter = true;
        let plain = plain.map_or_else(|| model.clone(), |p| p.model().clone());
        // Columns of their own may stand for other things in the two, if they are as many or not.
        let same = |m: &ModelRepr| {
            m.n_vars == model.n_vars && m.constraints.len() == model.constraints.len()
        };
        out.plain = (same(&plain) && same(out.model())).then_some(plain);
        Some(out)
    }

    /// `model` with the rules of this module, its rows written shorter as in `less` first.
    fn with_rows(
        model: &ModelRepr,
        less: Option<ModelRepr>,
        deadline: Option<Instant>,
        all: bool,
    ) -> Option<Rewritten> {
        if model.variables.iter().any(|v| v.size != 1) {
            return None;
        }
        let shorter = less.is_some();
        let own = less.as_ref().unwrap_or(model);
        let (mut whole, mut more) = as_pairs(own).unwrap_or_else(|| (own.clone(), Vec::new()));
        let mut paired = shorter || whole.arena.len() > own.arena.len();
        let sides = more.len();
        let (mut zeros, mut loose) = (Vec::new(), Vec::new());
        if let Some(shared) = as_shares(&whole, deadline) {
            (whole, paired) = (shared.model, true);
            (zeros, loose) = (shared.zeros, shared.loose);
            more.extend(shared.stands);
        }
        let shares = sides..more.len();
        let (mut out, kinks) =
            as_columns(&whole, deadline).unwrap_or_else(|| (whole.clone(), Vec::new()));
        let mut changed = quotients(&mut out) || paired || !kinks.is_empty();
        more.extend(kinks);
        let bounds = implied_bounds(&out, deadline);
        let roots: Vec<ExprId> = std::iter::once(out.objective)
            .chain(out.constraints.iter().map(|c| c.body))
            .collect();
        let late = || clock::over(deadline);
        let shared = products(&out, &roots, &late)?;
        // How far each body as written may be from the given one.
        let mut off = vec![0.0; roots.len()];
        let mut plans = Vec::new();
        let mut given = Vec::new();
        for (k, root) in roots.into_iter().enumerate() {
            if out.arena.is_linear(root) {
                continue;
            }
            let mut sum = Collector::new(&out, &bounds, &shared);
            sum.body(root, deadline)?;
            if !sum.useful {
                continue;
            }
            let Some(plan) = sum.plan() else { continue };
            off[k] = plan.off;
            plans.push((k, root, plan));
        }
        for (k, root, plan) in plans {
            let id = plan.write(&mut out);
            match k {
                0 => out.objective = id,
                _ => out.constraints[k - 1].body = id,
            }
            given.push((k, root));
        }
        for k in 0..out.constraints.len() {
            if late() {
                return None;
            }
            if off[k + 1] > 0.0 {
                continue;
            }
            if let Some(body) = cone(&mut out, k, &bounds) {
                let row = &mut out.constraints[k];
                (row.body, row.sense, row.rhs) = (body, ConstraintSense::Le, 0.0);
                changed = true;
            }
        }
        if all {
            // Cut short it may have found some of the cones only.
            if !general_cones(&mut out, &bounds, &off, &late) || late() {
                return None;
            }
            changed = true;
        }
        let carriers = one_sided(&mut out, deadline);
        for (k, root) in given {
            if k > 0 && off[k] > 0.0 {
                let row = &mut out.constraints[k - 1];
                match row.sense {
                    ConstraintSense::Le => row.rhs = (row.rhs + off[k]).next_up(),
                    ConstraintSense::Ge => row.rhs = (row.rhs - off[k]).next_down(),
                    ConstraintSense::Eq => {
                        row.body = root;
                        continue;
                    }
                }
            }
            changed = true;
        }
        (changed || !carriers.is_empty()).then(|| Rewritten {
            lowered: Lowered::rewritten(model.clone(), out),
            carriers,
            off: off[0],
            more,
            whole: Arc::new(whole),
            shares,
            zeros,
            loose,
            shorter: false,
            plain: None,
        })
    }

    pub(crate) fn model(&self) -> &ModelRepr {
        self.lowered.model()
    }

    /// Whether equations of two terms made others shorter ([`crate::twins`]).
    pub(crate) fn is_shorter(&self) -> bool {
        self.shorter
    }

    /// What the local solver is to read for [`Self::model`]. Rows that others make shorter are for
    /// the bound: it may converge on those as they were and not on these (`gancns`).
    pub(crate) fn for_local(&self) -> Option<&ModelRepr> {
        self.plain.as_ref()
    }

    /// `opts` for [`Self::model`]: the caller's points with the columns it does not have.
    pub(crate) fn with_points(&self, opts: SolveOptions) -> SolveOptions {
        if self.more.is_empty() {
            return opts;
        }
        let (whole, more) = (Arc::clone(&self.whole), self.more.clone());
        let completion = (!self.shares.is_empty()).then(|| {
            let (whole, own) = (
                Arc::clone(&self.whole),
                self.more[self.shares.clone()].to_vec(),
            );
            let first = self.lowered.base().n_vars + self.shares.start;
            Completion::new(move |x: &[f64]| {
                let mut x = x.to_vec();
                for (k, &id) in own.iter().enumerate() {
                    x[first + k] = whole.evaluate_expr(id, &x);
                }
                x
            })
            .with_zeros(self.zeros.clone())
            .with_loose(self.loose.clone())
        });
        let to = move |x: &[f64]| {
            let mut x = x.to_vec();
            for &id in &more {
                x.push(whole.evaluate_expr(id, &x));
            }
            x
        };
        SolveOptions {
            start: opts.start.map(|x| to(&x)),
            finder: opts.finder.map(|f| f.then(to)),
            completion,
            ..opts
        }
    }

    /// How far below `b`, or above it for a maximum, a bound `b` of the model as given is one
    /// of [`Self::model`], and the other way round.
    pub(crate) fn shift(&self, b: f64) -> f64 {
        crate::weaker(self.off, self.model().objective_sense)(b)
    }

    /// Say to who listens that this stands for `model`, the one it was written from.
    pub(crate) fn stands_for<'m>(&'m self, model: &'m ModelRepr) -> Stands<'m> {
        let bound = crate::weaker(self.off, model.objective_sense);
        let carried = debug::is_heard() && !self.carriers.is_empty();
        let carried = carried.then(|| (self.lowered.base().clone(), self.carriers.clone()));
        let first = debug::first(model.n_vars);
        let point = move |x, of| {
            let mut x = first(x, of);
            if let (Some((base, carriers)), PointOf::Form) = (&carried, of) {
                carry(base, carriers, &mut x);
            }
            x
        };
        debug::stands_for(self.model(), model, Columns::First, point, bound)
    }

    /// [`Lowered::judge`], with each carrier at the value its equation gives it.
    pub(crate) fn judge(
        &self,
        mut found: Solution,
        opts: &SolveOptions,
        deadline: Option<Instant>,
    ) -> Solution {
        if let Some(x) = &mut found.x {
            carry(self.lowered.base(), &self.carriers, x);
        }
        found.bound = found.bound.map(|b| self.shift(b));
        found.root_bound = found.root_bound.map(|b| self.shift(b));
        self.lowered.judge(found, opts, deadline)
    }
}

/// Write the quotients of `model` in the forms of the module's text, wherever they are.
fn quotients(model: &mut ModelRepr) -> bool {
    let n = model.arena.len();
    let div = |e: &ExprNode| matches!(e, ExprNode::BinaryOp { op: BinOp::Div, .. });
    if !(0..n).any(|k| div(model.arena.get(ExprId(k)))) {
        return false;
    }
    let mut arena = ExprArena::new();
    let mut at: Vec<ExprId> = Vec::with_capacity(n);
    let mut changed = false;
    for k in 0..n {
        let node = model.arena.get(ExprId(k)).clone();
        let mut new = None;
        if let ExprNode::BinaryOp {
            op: BinOp::Div,
            left,
            right,
        } = &node
        {
            if let Some((constant, factor, u)) = as_logistic(&model.arena, *left, *right) {
                let args = vec![at[u.0]];
                let func = MathFunc::Sigmoid;
                let s = arena.add(ExprNode::FunctionCall { func, args });
                new = Some((constant, scaled(&mut arena, factor, s)));
            } else if let Some((constant, rest)) = as_reciprocal(&model.arena, *left, *right) {
                let left = arena.add(ExprNode::Constant(rest));
                let (op, right) = (BinOp::Div, at[right.0]);
                new = Some((constant, arena.add(ExprNode::BinaryOp { op, left, right })));
            }
        }
        at.push(match new {
            Some((constant, term)) => {
                changed = true;
                plus(&mut arena, vec![term], constant)
            }
            None => arena.add(moved(node, &at)),
        });
    }
    if changed {
        model.objective = at[model.objective.0];
        for c in &mut model.constraints {
            c.body = at[c.body.0];
        }
        model.arena = arena;
    }
    changed
}

/// `model`, whose arrays are written out, with every chain of `+` and `-` as one sum.
/// Operands stand before what uses them in an arena, so one pass forward is enough. Such a
/// chain is as deep as it has terms, and nesting is refused past a limit
/// ([`discopt_core::bnb::spatial_solve::check_nesting`]).
pub(crate) fn chains_as_sums(model: &ModelRepr) -> ModelRepr {
    let old = &model.arena;
    let n = old.len();
    let links = |k: usize| match old.get(ExprId(k)) {
        ExprNode::BinaryOp { op, left, right } => match op {
            BinOp::Add => vec![(*left, false), (*right, false)],
            BinOp::Sub => vec![(*left, false), (*right, true)],
            _ => Vec::new(),
        },
        ExprNode::UnaryOp {
            op: UnOp::Neg,
            operand,
        } => vec![(*operand, true)],
        _ => Vec::new(),
    };
    // What stands in two places stays a term, or a sum could grow without end.
    let mut uses = vec![0usize; n];
    let mut inside = vec![false; n];
    for id in (model.constraints.iter().map(|c| c.body)).chain([model.objective]) {
        uses[id.0] += 2;
    }
    for k in 0..n {
        for id in operands(old.get(ExprId(k))).unwrap_or_default() {
            uses[id.0] += 1;
        }
    }
    for k in 0..n {
        for (id, _) in links(k) {
            inside[id.0] = uses[id.0] == 1 && !links(id.0).is_empty();
        }
    }
    let mut arena = ExprArena::new();
    let mut at = vec![ExprId(usize::MAX); n];
    for k in (0..n).filter(|&k| !inside[k]) {
        if links(k).iter().all(|(id, _)| !inside[id.0]) {
            at[k] = arena.add(moved(old.get(ExprId(k)).clone(), &at));
            continue;
        }
        let mut terms = Vec::new();
        let mut open = vec![(ExprId(k), false)];
        while let Some((id, minus)) = open.pop() {
            if id.0 == k || inside[id.0] {
                // The first operand ends on top, so the terms keep their order.
                open.extend(links(id.0).iter().rev().map(|&(i, m)| (i, m != minus)));
            } else if minus {
                let (op, operand) = (UnOp::Neg, at[id.0]);
                terms.push(arena.add(ExprNode::UnaryOp { op, operand }));
            } else {
                terms.push(at[id.0]);
            }
        }
        at[k] = arena.add(ExprNode::SumOver { terms });
    }
    let mut constraints = model.constraints.clone();
    for c in &mut constraints {
        c.body = at[c.body.0];
    }
    ModelRepr {
        arena,
        objective: at[model.objective.0],
        objective_sense: model.objective_sense,
        constraints,
        variables: model.variables.clone(),
        n_vars: model.n_vars,
    }
}

/// `node` with its operands at their new places.
pub(crate) fn moved(mut node: ExprNode, at: &[ExprId]) -> ExprNode {
    match &mut node {
        ExprNode::BinaryOp { left, right, .. } | ExprNode::MatMul { left, right } => {
            (*left, *right) = (at[left.0], at[right.0]);
        }
        ExprNode::UnaryOp { operand, .. } | ExprNode::Sum { operand, .. } => {
            *operand = at[operand.0];
        }
        ExprNode::FunctionCall { args: list, .. } | ExprNode::SumOver { terms: list } => {
            list.iter_mut().for_each(|id| *id = at[id.0]);
        }
        ExprNode::Index { base, .. } => *base = at[base.0],
        ExprNode::Constant(_)
        | ExprNode::ConstantArray(..)
        | ExprNode::Variable { .. }
        | ExprNode::Parameter { .. } => {}
    }
    node
}

/// `left / right` as `(p, q, u)` for `p + q sigmoid(u)`.
fn as_logistic(arena: &ExprArena, left: ExprId, right: ExprId) -> Option<(f64, f64, ExprId)> {
    let mut u = None;
    let (c, d) = in_exp(arena, right, &mut u)?;
    let (a, b) = in_exp(arena, left, &mut u)?;
    if c != d || c.is_zero() {
        return None;
    }
    let (p, q) = (&a / &c, (b - a) / &c);
    Some((written(&p)?, written(&q)?, u?))
}

/// `left / right` as `(p, r)` for `p + r / right`, where both are affine and the variable
/// parts are multiples of each other.
fn as_reciprocal(arena: &ExprArena, left: ExprId, right: ExprId) -> Option<(f64, f64)> {
    let affine = |root: ExprId| {
        let mut out = Affine::default();
        for (s, id) in summands(arena, root) {
            let mut one = Affine::default();
            match arena.get(id) {
                ExprNode::Constant(v) => one.constant = exact(*v)?,
                ExprNode::Variable { index, size: 1, .. } => {
                    one.terms.insert(*index, Q::one());
                }
                _ => return None,
            }
            out.add(&one, &s);
        }
        Some(out)
    };
    let (n, d) = (affine(left)?, affine(right)?);
    let (j, c) = d.terms.iter().next()?;
    let by = n.terms.get(j)? / c;
    let mut rest = n;
    rest.add(&d, &-&by);
    // A quotient that is a number has a hole where the divisor is 0.
    if !rest.terms.is_empty() || rest.constant.is_zero() {
        return None;
    }
    Some((written(&by)?, written(&rest.constant)?))
}

/// `root` as `a + b e^u` for one `u` of the whole quotient.
fn in_exp(arena: &ExprArena, root: ExprId, u: &mut Option<ExprId>) -> Option<(Q, Q)> {
    let mut sum = (Q::zero(), Q::zero());
    for (s, id) in summands(arena, root) {
        match arena.get(id) {
            ExprNode::Constant(v) => sum.0 += s * exact(*v)?,
            ExprNode::FunctionCall {
                func: MathFunc::Exp,
                args,
            } => {
                if u.is_some_and(|u| !same(arena, u, args[0])) {
                    return None;
                }
                *u = Some(args[0]);
                sum.1 += s;
            }
            _ => return None,
        }
    }
    Some(sum)
}

/// Whether two small expressions are written alike.
fn same(arena: &ExprArena, a: ExprId, b: ExprId) -> bool {
    let mut stack = vec![(a, b)];
    let mut left = 200;
    while let Some((a, b)) = stack.pop() {
        if a == b {
            continue;
        }
        left -= 1;
        if left == 0 {
            return false;
        }
        use ExprNode as N;
        match (arena.get(a), arena.get(b)) {
            (N::Constant(x), N::Constant(y)) if x == y => {}
            (N::Variable { index: x, .. }, N::Variable { index: y, .. }) if x == y => {}
            (N::UnaryOp { op: p, operand: x }, N::UnaryOp { op: q, operand: y }) if p == q => {
                stack.push((*x, *y));
            }
            (
                N::BinaryOp { op: p, left, right },
                N::BinaryOp {
                    op: q,
                    left: l,
                    right: r,
                },
            ) if p == q => stack.extend([(*left, *l), (*right, *r)]),
            (N::SumOver { terms: x }, N::SumOver { terms: y }) if x.len() == y.len() => {
                stack.extend(x.iter().copied().zip(y.iter().copied()));
            }
            (N::FunctionCall { func: p, args: x }, N::FunctionCall { func: q, args: y })
                if p == q && x.len() == y.len() =>
            {
                stack.extend(x.iter().copied().zip(y.iter().copied()));
            }
            _ => return false,
        }
    }
    true
}

/// The terms of the sum `root` is, each with an exact factor.
pub(crate) fn summands(arena: &ExprArena, root: ExprId) -> Vec<(Q, ExprId)> {
    let mut out = Vec::new();
    let mut stack = vec![(Q::one(), root)];
    let number = |id: ExprId| match arena.get(id) {
        ExprNode::Constant(v) => exact(*v),
        _ => None,
    };
    while let Some((s, id)) = stack.pop() {
        match arena.get(id) {
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => stack.push((-s, *operand)),
            ExprNode::SumOver { terms } => {
                stack.extend(terms.iter().rev().map(|&t| (s.clone(), t)));
            }
            ExprNode::BinaryOp { op, left, right } => match op {
                BinOp::Add => stack.extend([(s.clone(), *right), (s, *left)]),
                BinOp::Sub => stack.extend([(-s.clone(), *right), (s, *left)]),
                BinOp::Mul if number(*left).is_some() => {
                    stack.push((s * number(*left).expect("checked"), *right));
                }
                BinOp::Mul if number(*right).is_some() => {
                    stack.push((s * number(*right).expect("checked"), *left));
                }
                BinOp::Div if number(*right).is_some_and(|c| !c.is_zero()) => {
                    stack.push((s / number(*right).expect("checked"), *left));
                }
                _ => out.push((s, id)),
            },
            _ => out.push((s, id)),
        }
    }
    out
}

/// The factors of the product `root` is, and a number.
fn factors(arena: &ExprArena, root: ExprId) -> (Q, Vec<ExprId>) {
    let (mut scale, mut out) = (Q::one(), Vec::new());
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        match arena.get(id) {
            ExprNode::BinaryOp {
                op: BinOp::Mul,
                left,
                right,
            } => stack.extend([*right, *left]),
            ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            } => {
                scale = -scale;
                stack.push(*operand);
            }
            _ => out.push(id),
        }
    }
    (scale, out)
}

/// `q` as a number, if it has one that is not zero for a `q` that is not.
pub(crate) fn written(q: &Q) -> Option<f64> {
    let v = q.to_f64()?;
    (v.is_finite() && (v != 0.0 || q.is_zero())).then_some(v)
}

pub(crate) fn scaled(arena: &mut ExprArena, by: f64, id: ExprId) -> ExprId {
    crate::model::scaled(arena, by, id)
}

fn plus(arena: &mut ExprArena, mut terms: Vec<ExprId>, constant: f64) -> ExprId {
    if constant != 0.0 || terms.is_empty() {
        terms.push(arena.add(ExprNode::Constant(constant)));
    }
    crate::model::sum_of(arena, terms)
}

/// The products of two variables among the terms of `roots`.
/// `None` when it is `late`.
fn products(
    model: &ModelRepr,
    roots: &[ExprId],
    late: &dyn Fn() -> bool,
) -> Option<HashSet<(usize, usize)>> {
    let mut out = HashSet::new();
    for &root in roots {
        if late() {
            return None;
        }
        for (_, term) in summands(&model.arena, root) {
            let mut read = Vec::new();
            for part in factors(&model.arena, term).1 {
                match model.arena.get(part) {
                    ExprNode::Constant(_) => {}
                    ExprNode::Variable { index, .. } => read.push(*index),
                    _ => read.push(usize::MAX),
                }
            }
            if let [i, j] = read[..] {
                out.insert((i.min(j), i.max(j)));
            }
        }
    }
    Some(out)
}

/// Adds up a body.
struct Collector<'a> {
    model: &'a ModelRepr,
    bounds: &'a [(f64, f64)],
    /// The products of two variables the model has as it is.
    shared: &'a HashSet<(usize, usize)>,
    /// The part of degree two at most.
    poly: Poly,
    /// `multiplier * log(argument)`, by argument.
    logs: Vec<(Affine, Affine)>,
    /// What stays as it is.
    rest: Vec<(Q, ExprId)>,
    /// Whether a product was written out, or a logarithm taken apart or met again.
    useful: bool,
    /// What the logarithms of numbers, taken in floating point, can be worth over the box.
    off: f64,
}

impl<'a> Collector<'a> {
    fn new(
        model: &'a ModelRepr,
        bounds: &'a [(f64, f64)],
        shared: &'a HashSet<(usize, usize)>,
    ) -> Self {
        Collector {
            model,
            bounds,
            shared,
            poly: Poly::default(),
            logs: Vec::new(),
            rest: Vec::new(),
            useful: false,
            off: 0.0,
        }
    }

    /// `None` when `deadline` passed.
    fn body(&mut self, root: ExprId, deadline: Option<Instant>) -> Option<()> {
        for (s, id) in summands(&self.model.arena, root) {
            if clock::over(deadline) {
                return None;
            }
            if !self.term(&s, id) {
                self.rest.push((s, id));
            }
        }
        Some(())
    }

    fn poly_of(&self, id: ExprId) -> Option<Poly> {
        let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
        Poly::of(self.model, id, &plain)
    }

    fn affine(&self, id: ExprId) -> Option<Affine> {
        Affine::of(&self.poly_of(id)?)
    }

    /// Take in `s * id`; `false` leaves everything as it was.
    fn term(&mut self, s: &Q, id: ExprId) -> bool {
        let (sign, parts) = factors(&self.model.arena, id);
        let s = s * sign;
        // One factor may hold logarithms; of the others two may vary.
        let mut affine: Vec<Affine> = Vec::new();
        let mut scale = s;
        let mut logs: Option<(Affine, Vec<(Q, Affine)>)> = None;
        for part in parts {
            if let Some(a) = self.affine(part) {
                match a.terms.is_empty() {
                    true => scale *= a.constant,
                    false => affine.push(a),
                }
                continue;
            }
            if logs.is_some() {
                return false;
            }
            match self.with_logs(part) {
                Some((own, found)) => {
                    affine.extend(own);
                    logs = Some(found);
                }
                None => return false,
            }
        }
        if let Some((free, found)) = logs {
            if affine.len() > 1 {
                return false;
            }
            let multiplier = affine.pop().unwrap_or_else(|| Affine::new(Q::one()));
            if !free.terms.is_empty() && !multiplier.terms.is_empty() {
                return false;
            }
            let free = match free.terms.is_empty() {
                true => multiplier.times(&free.constant),
                false => free.times(&multiplier.constant),
            };
            self.linear(&free, &scale);
            for (c, argument) in found {
                self.log(multiplier.times(&(c * &scale)), argument);
            }
            return true;
        }
        match affine.as_slice() {
            [] => self.poly.add(Vec::new(), scale),
            [a] => self.linear(&a.clone(), &scale),
            // Squares keep their form, which is convex.
            [a, b] if !proportional(a, b) && self.pays(a, b) => {
                let (a, b) = (poly(a), poly(b));
                let mut work = 0;
                let Some(p) = a.times(&b, &mut work) else {
                    return false;
                };
                self.useful |= a.0.len() > 1 || b.0.len() > 1;
                let sum = std::mem::take(&mut self.poly);
                self.poly = sum.plus(p, &scale);
            }
            _ => return false,
        }
        true
    }

    /// Whether to write a product out. It pays only where a product of two variables it
    /// gives is there already (`performance-plan.md` §83), and in a box declared open `x (y - z)`
    /// itself is what bounds `x`.
    fn pays(&self, a: &Affine, b: &Affine) -> bool {
        let single = |a: &Affine| a.terms.len() == 1 && a.constant.is_zero();
        if single(a) && single(b) {
            return true;
        }
        let closed = |&j: &usize| {
            let v = &self.model.variables[j];
            v.lb[0] > -INF && v.ub[0] < INF
        };
        let mut pairs = (a.terms.keys()).flat_map(|&i| b.terms.keys().map(move |&j| (i, j)));
        a.terms.keys().chain(b.terms.keys()).all(closed)
            && pairs.any(|(i, j)| self.shared.contains(&(i.min(j), i.max(j))))
    }

    fn linear(&mut self, a: &Affine, times: &Q) {
        let sum = std::mem::take(&mut self.poly);
        self.poly = sum.plus(poly(a), times);
    }

    fn is_positive(&self, a: &Affine) -> bool {
        a.range(self.bounds).is_some_and(|r| r.0.is_positive())
    }

    /// A factor with logarithms: an affine factor of its own, if it has one, and
    /// `affine + sum c log(argument)`.
    #[allow(clippy::type_complexity)]
    fn with_logs(&mut self, id: ExprId) -> Option<(Option<Affine>, (Affine, Vec<(Q, Affine)>))> {
        let mut found = Vec::new();
        let arena = &self.model.arena;
        if let ExprNode::FunctionCall { func, args } = arena.get(id) {
            if matches!(func, MathFunc::Entropy | MathFunc::Centropy) {
                let x = self.affine(args[0])?;
                self.parts(args[0], Q::one(), &mut found)?;
                if *func == MathFunc::Centropy {
                    self.parts(args[1], -Q::one(), &mut found)?;
                    self.useful = true;
                }
                return Some((Some(x), (Affine::new(Q::zero()), found)));
            }
        }
        let mut free = Affine::new(Q::zero());
        for (s, t) in summands(arena, id) {
            match arena.get(t) {
                ExprNode::FunctionCall {
                    func: MathFunc::Log,
                    args,
                } => self.parts(args[0], s, &mut found)?,
                _ => free.add(&self.affine(t)?, &s),
            }
        }
        Some((None, (free, found)))
    }

    /// `s * log(id)` as logarithms of positive affine arguments.
    fn parts(&mut self, id: ExprId, s: Q, out: &mut Vec<(Q, Affine)>) -> Option<()> {
        if let Some(a) = self.affine(id) {
            if !self.is_positive(&a) {
                return None;
            }
            out.push((s, a));
            return Some(());
        }
        let ExprNode::BinaryOp { op, left, right } = self.model.arena.get(id) else {
            return None;
        };
        let other = match op {
            BinOp::Mul => s.clone(),
            BinOp::Div => -s.clone(),
            _ => return None,
        };
        self.parts(*left, s, out)?;
        self.parts(*right, other, out)?;
        self.useful = true;
        Some(())
    }

    fn log(&mut self, multiplier: Affine, argument: Affine) {
        let Some(lead) = argument.terms.values().next().map(|c| c.abs()) else {
            // The logarithm of a number.
            match log_of(&argument.constant) {
                Some((v, off)) => {
                    self.linear(&multiplier, &v);
                    self.off += off * self.reach(&multiplier);
                }
                None => self.off = f64::INFINITY,
            }
            return;
        };
        // `log(k a) = log k + log a`: the first coefficient becomes 1 or -1.
        let mut argument = argument;
        if !lead.is_one() {
            let reach = self.reach(&multiplier);
            if let Some((v, off)) = log_of(&lead).filter(|_| reach.is_finite()) {
                self.linear(&multiplier, &v);
                self.off += off * reach;
                argument = argument.times(&(Q::one() / lead));
            }
        }
        match self.logs.iter_mut().find(|l| l.0 == argument) {
            Some((_, sum)) => {
                sum.add(&multiplier, &Q::one());
                self.useful = true;
            }
            None => self.logs.push((argument, multiplier)),
        }
    }

    /// The largest size of `a` over the box, a little too large if anything.
    fn reach(&self, a: &Affine) -> f64 {
        a.range(self.bounds).map_or(f64::INFINITY, |(low, high)| {
            let size = |q: Q| q.abs().to_f64().unwrap_or(f64::INFINITY);
            size(low).max(size(high)) * (1.0 + 1e-9)
        })
    }

    /// What to write, or `None` when a number of it cannot be.
    fn plan(self) -> Option<Plan> {
        if !self.off.is_finite() {
            return None;
        }
        let mut plan = Plan::default();
        let mut poly: Vec<_> = self.poly.0.iter().collect();
        poly.sort_by(|a, b| a.0.cmp(b.0));
        for (m, c) in poly {
            let c = written(c)?;
            match m.as_slice() {
                [] => plan.constant = c,
                m => plan.products.push((c, m.to_vec())),
            }
        }
        for (s, id) in &self.rest {
            plan.rest.push((written(s)?, *id));
        }
        let mut dust = DUST;
        for (argument, multiplier) in &self.logs {
            // `multiplier = r * argument + left` for the `r` with the shortest `left`.
            let mut ratios: Vec<Q> = (argument.terms.iter())
                .map(|(j, c)| multiplier.terms.get(j).map_or_else(Q::zero, |m| m / c))
                .collect();
            if !argument.constant.is_zero() {
                ratios.push(&multiplier.constant / &argument.constant);
            }
            let mut best = (multiplier.clone(), Q::zero(), 0.0);
            for r in ratios {
                let mut left = multiplier.clone();
                left.add(argument, &-r.clone());
                let used = self.sweep(&mut left, argument, dust);
                if left.len() < best.0.len() {
                    best = (left, r, used);
                }
            }
            let (left, r, used) = best;
            dust -= used;
            plan.logs.push(PlannedLog {
                argument: line(argument)?,
                entropy: written(&r)?,
                left: line(&left)?,
            });
        }
        // The sums above are of positive numbers: far fewer than 1e6 roundings.
        plan.off = (self.off + (DUST - dust)) * (1.0 + 1e-9);
        Some(plan)
    }

    /// Leave out of `left * log(argument)` what changes it by `most` at most over the
    /// whole box, and return by how much.
    fn sweep(&self, left: &mut Affine, argument: &Affine, most: f64) -> f64 {
        let Some((low, high)) = argument.range(self.bounds) else {
            return 0.0;
        };
        let size = |q: &Q| q.to_f64().map_or(f64::INFINITY, |v| v.ln().abs());
        let size = size(&low).max(size(&high)) * (1.0 + 1e-9);
        let mut costs: Vec<(f64, Option<usize>)> = Vec::new();
        let big = |a: &Q| a.to_f64().map_or(f64::INFINITY, f64::abs);
        if !left.constant.is_zero() {
            costs.push((big(&left.constant) * size, None));
        }
        for (&j, c) in &left.terms {
            let reach = self.bounds[j].0.abs().max(self.bounds[j].1.abs());
            costs.push((big(c) * reach * size, Some(j)));
        }
        costs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = 0.0;
        for (cost, j) in costs {
            if cost.is_nan() || used + cost > most {
                break;
            }
            used += cost;
            match j {
                Some(j) => {
                    left.terms.remove(&j);
                }
                None => left.constant = Q::zero(),
            }
        }
        used
    }
}

/// The logarithm of a positive number and how far off it may be: `q` is rounded to a
/// number, and the library's `ln` is allowed four units in the last place.
fn log_of(q: &Q) -> Option<(Q, f64)> {
    let v = q.to_f64().filter(|v| v.is_normal() && *v > 0.0)?.ln();
    Some((exact(v)?, f64::EPSILON * (1.0 + 4.0 * v.abs())))
}

fn poly(a: &Affine) -> Poly {
    let mut p = Poly::constant(a.constant.clone());
    for (&j, c) in &a.terms {
        p.add(vec![(j, 1)], c.clone());
    }
    p
}

/// Whether `b` is a multiple of `a`, both not constant.
fn proportional(a: &Affine, b: &Affine) -> bool {
    let (Some((j, c)), true) = (a.terms.iter().next(), a.terms.len() == b.terms.len()) else {
        return false;
    };
    let Some(d) = b.terms.get(j) else {
        return false;
    };
    a.times(&(d / c)) == *b
}

type Line = (Vec<(usize, f64)>, f64);

fn line(a: &Affine) -> Option<Line> {
    let terms: Option<Vec<_>> = (a.terms.iter())
        .map(|(&j, c)| Some((j, written(c)?)))
        .collect();
    Some((terms?, written(&a.constant)?))
}

struct PlannedLog {
    argument: Line,
    entropy: f64,
    left: Line,
}

#[derive(Default)]
struct Plan {
    products: Vec<(f64, Vec<(usize, u32)>)>,
    constant: f64,
    rest: Vec<(f64, ExprId)>,
    logs: Vec<PlannedLog>,
    /// How far the body as written may be from the given one.
    off: f64,
}

impl Plan {
    fn write(self, model: &mut ModelRepr) -> ExprId {
        let names: Vec<String> = model.variables.iter().map(|v| v.name.clone()).collect();
        let arena = &mut model.arena;
        let var = |arena: &mut ExprArena, index: usize| {
            arena.add(ExprNode::Variable {
                name: names[index].clone(),
                index,
                size: 1,
                shape: vec![],
            })
        };
        let mul = |arena: &mut ExprArena, left, right| {
            let op = BinOp::Mul;
            arena.add(ExprNode::BinaryOp { op, left, right })
        };
        let mut terms = Vec::new();
        for (c, m) in self.products {
            let mut product: Option<ExprId> = None;
            for (j, p) in m {
                let mut x = var(arena, j);
                if p > 1 {
                    let (op, left) = (BinOp::Pow, x);
                    let right = arena.add(ExprNode::Constant(f64::from(p)));
                    x = arena.add(ExprNode::BinaryOp { op, left, right });
                }
                product = Some(product.map_or(x, |p| mul(arena, p, x)));
            }
            let product = product.expect("a constant is no product");
            terms.push(scaled(arena, c, product));
        }
        for (c, id) in self.rest {
            terms.push(scaled(arena, c, id));
        }
        for log in self.logs {
            let parts = (log.argument.0.iter())
                .map(|&(j, c)| {
                    let x = var(arena, j);
                    scaled(arena, c, x)
                })
                .collect();
            let args = vec![plus(arena, parts, log.argument.1)];
            if log.entropy != 0.0 {
                let func = MathFunc::Entropy;
                let e = arena.add(ExprNode::FunctionCall {
                    func,
                    args: args.clone(),
                });
                terms.push(scaled(arena, log.entropy, e));
            }
            if log.left.0.is_empty() && log.left.1 == 0.0 {
                continue;
            }
            let func = MathFunc::Log;
            let e = arena.add(ExprNode::FunctionCall { func, args });
            for (j, c) in log.left.0 {
                let x = var(arena, j);
                let product = mul(arena, x, e);
                terms.push(scaled(arena, c, product));
            }
            if log.left.1 != 0.0 {
                terms.push(scaled(arena, log.left.1, e));
            }
        }
        plus(arena, terms, self.constant)
    }
}

/// Most variables of a cone.
const MAX_CONE: usize = 60;

/// Row `k` as `norm - affine`, if it is a second-order cone in squared form.
fn cone(model: &mut ModelRepr, k: usize, bounds: &[(f64, f64)]) -> Option<ExprId> {
    let row = &model.constraints[k];
    if model.arena.is_linear(row.body) {
        return None;
    }
    // `p <= 0`
    let sign = match row.sense {
        ConstraintSense::Le => Q::one(),
        ConstraintSense::Ge => -Q::one(),
        ConstraintSense::Eq => return None,
    };
    let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
    let mut p = Poly::of(model, row.body, &plain)?;
    p.add(Vec::new(), -exact(row.rhs)?);
    let mut p = Poly::default().plus(p, &sign);
    if p.0.keys().any(|m| m.iter().map(|t| t.1).sum::<u32>() > 2) {
        return None;
    }
    // The one negative term: `t^2`, or a product of two variables without squares.
    let square = |j: usize| p.0.get(&vec![(j, 2)]).cloned().unwrap_or_else(Q::zero);
    let mut vars: Vec<usize> = p.0.keys().flatten().map(|t| t.0).collect();
    vars.sort_unstable();
    vars.dedup();
    if vars.len() > MAX_CONE {
        return None;
    }
    let below: Vec<usize> = vars
        .iter()
        .copied()
        .filter(|&j| square(j).is_negative())
        .collect();
    let head: Monomial = match below.as_slice() {
        [t] => vec![(*t, 2)],
        [] => {
            let flat = |m: &&Monomial| matches!(m.as_slice(), [(y, 1), (z, 1)] if square(*y).is_zero() && square(*z).is_zero());
            let mut found = p.0.keys().filter(flat);
            let one = found.next()?.clone();
            if found.next().is_some() {
                return None;
            }
            one
        }
        _ => return None,
    };
    let k = -p.0.remove(&head)?;
    let own = |j: usize| head.iter().any(|t| t.0 == j);
    if !k.is_positive()
        || head.iter().any(|t| bounds[t.0].0 < 0.0)
        || p.0.keys().flatten().any(|t| own(t.0))
    {
        return None;
    }
    vars.retain(|&j| !own(j));
    let mut squares = squares(&p, &vars)?;
    let bound = match head.as_slice() {
        [(t, _)] => {
            squares.iter_mut().for_each(|s| s.0 = &s.0 / &k);
            vec![(*t, 1.0)]
        }
        head => {
            let (y, z) = (head[0].0, head[1].0);
            let by = Q::from_integer(4.into()) / &k;
            squares.iter_mut().for_each(|s| s.0 = &s.0 * &by);
            let mut apart = Affine::new(Q::zero());
            apart.terms.insert(y, Q::one());
            apart.terms.insert(z, -Q::one());
            squares.push((Q::one(), apart));
            vec![(y, 1.0), (z, 1.0)]
        }
    };
    norm_row(model, &squares, (bound, 0.0))
}

/// Write every other row that [`cones::cone`] knows for a cone as a norm. Whether any was.
///
/// Where the linear rows do not say which half of the cone holds the points, the rows of
/// [`lowered_rows`] may, once they are equations.
fn general_cones(
    model: &mut ModelRepr,
    bounds: &[(f64, f64)],
    off: &[f64],
    late: &dyn Fn() -> bool,
) -> bool {
    let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
    // `p <= 0`, and the rows that are equations or no polynomials.
    let mut quadratic = Vec::new();
    let mut linear = Vec::new();
    let mut others = Vec::new();
    let mut known = Vec::new();
    for (k, row) in model.constraints.iter().enumerate() {
        if late() {
            return false;
        }
        let equation = row.sense == ConstraintSense::Eq;
        let is_linear = model.arena.is_linear(row.body);
        let p = match (Poly::of(model, row.body, &plain), exact(row.rhs)) {
            (Some(mut p), Some(rhs)) if off[k + 1] == 0.0 && (is_linear || !equation) => {
                p.add(Vec::new(), -rhs);
                p
            }
            _ => {
                others.push(row.body);
                continue;
            }
        };
        let minus = Poly::default().plus(p.clone(), &-Q::one());
        let up = row.sense == ConstraintSense::Le;
        if !is_linear {
            quadratic.push((k, if up { p } else { minus }));
            continue;
        }
        let (Some(p), Some(minus)) = (Affine::of(&p), Affine::of(&minus)) else {
            others.push(row.body);
            continue;
        };
        match equation {
            true => known.extend([p, minus]),
            false => known.push(if up { minus } else { p }),
        }
        linear.push((k, equation, known.len() - 1));
    }
    if quadratic.is_empty() {
        return false;
    }
    let mut left = quadratic.clone();
    let mut found = Vec::new();
    let mut find = |known: &Known, bounds: &[(f64, f64)]| {
        left.retain(|(k, p)| match cones::cone(p, known, bounds, late) {
            Some(c) => {
                found.push((*k, c));
                false
            }
            None => true,
        });
        // A row that is convex as it is does not need this.
        left.iter().any(|(_, p)| !late() && !cones::is_convex(p))
    };
    if find(&Known::new(known.clone()), bounds) {
        let rows = lowered_rows(model, bounds, &quadratic, &linear, &others, &known);
        if !rows.is_empty() {
            let mut wider = bounds.to_vec();
            for &(_, at, j) in &rows {
                let minus = known[at].times(&-Q::one());
                known.push(minus);
                wider[j] = declared(model, j);
            }
            find(&Known::new(known), &wider);
            for (k, ..) in rows {
                model.constraints[k].sense = ConstraintSense::Eq;
            }
        }
    }
    let mut any = false;
    for (k, c) in found {
        let Some(bound) = line(&c.bound) else {
            continue;
        };
        if let Some(body) = norm_row(model, &c.squares, bound) {
            let row = &mut model.constraints[k];
            (row.body, row.sense, row.rhs) = (body, ConstraintSense::Le, 0.0);
            any = true;
        }
    }
    any
}

fn declared(model: &ModelRepr, j: usize) -> (f64, f64) {
    let v = &model.variables[j];
    (v.lb[0], v.ub[0])
}

/// The linear inequalities that some best point satisfies as equations, with their places
/// in `known` and their variable: a continuous variable that costs nothing, that this row alone keeps from
/// going down, and that the quadratic rows would rather have lower. All of them hold at
/// once, since none reads the variable of another. A dual reduction (Gamrath et al. 2015)
/// with quadratic rows that are monotone on the box. The variable may leave its implied
/// bounds on the way, not its declared ones.
fn lowered_rows(
    model: &ModelRepr,
    bounds: &[(f64, f64)],
    quadratic: &[(usize, Poly)],
    linear: &[(usize, bool, usize)],
    others: &[ExprId],
    known: &[Affine],
) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    let mut lowered: Vec<usize> = Vec::new();
    let mut of_linear: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, (_, _, at)) in linear.iter().enumerate() {
        for &j in known[*at].terms.keys() {
            of_linear.entry(j).or_default().push(i);
        }
    }
    let mut of_quadratic: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, (_, p)) in quadratic.iter().enumerate() {
        let read: HashSet<usize> = p.0.keys().flatten().map(|t| t.0).collect();
        read.into_iter()
            .for_each(|j| of_quadratic.entry(j).or_default().push(i));
    }
    for (&j, rows) in &of_quadratic {
        let v = &model.variables[j];
        let (Some([i]), VarType::Continuous) = (of_linear.get(&j).map(Vec::as_slice), v.var_type)
        else {
            continue;
        };
        let (k, equation, at) = linear[*i];
        let row = &known[at];
        let slope = &row.terms[&j];
        if equation || !slope.is_positive() || out.iter().any(|o| o.0 == k) {
            continue;
        }
        let elsewhere = |l: usize| l != j && lowered.contains(&l);
        if row.terms.keys().any(|&l| elsewhere(l))
            || out.iter().any(|o| known[o.1].terms.contains_key(&j))
            || std::iter::once(&model.objective)
                .chain(others)
                .any(|&root| reads(&model.arena, root, j))
        {
            continue;
        }
        // `slope x + rest = 0` has to leave `x` above its own bound.
        if v.lb[0] > -INF {
            let Some(low) = exact(v.lb[0]) else { continue };
            let mut rest = row.clone();
            rest.terms.remove(&j);
            rest.constant += slope * low;
            if !rest
                .range(bounds)
                .is_some_and(|(_, most)| !most.is_positive())
            {
                continue;
            }
        }
        let mut own = bounds.to_vec();
        for &l in lowered.iter().chain([&j]) {
            own[l] = declared(model, l);
        }
        let rises = |p: &Poly| {
            let mut slope = Affine::default();
            for (m, c) in &p.0 {
                match m.as_slice() {
                    [(a, 1)] if *a == j => slope.constant += c,
                    [(a, 2)] if *a == j => {
                        slope.terms.insert(j, c * Q::from_integer(2.into()));
                    }
                    [(a, 1), (b, 1)] if *a == j || *b == j => {
                        slope.terms.insert(a + b - j, c.clone());
                    }
                    _ if m.iter().any(|t| t.0 == j) => return false,
                    _ => {}
                }
            }
            (slope.range(&own)).is_some_and(|(least, _)| !least.is_negative())
        };
        if rows.iter().all(|&i| rises(&quadratic[i].1)) {
            out.push((k, at, j));
            lowered.push(j);
        }
    }
    out
}

/// `sqrt(sum weight * line^2) - bound`
fn norm_row(model: &mut ModelRepr, squares: &[(Q, Affine)], bound: Line) -> Option<ExprId> {
    let squares: Option<Vec<(f64, Line)>> = (squares.iter())
        .map(|(w, a)| Some((written(w)?, line(a)?)))
        .collect();
    let squares = squares?;
    let names: Vec<String> = model.variables.iter().map(|v| v.name.clone()).collect();
    let arena = &mut model.arena;
    let affine = |arena: &mut ExprArena, (terms, constant): &Line| {
        let parts = (terms.iter())
            .map(|&(index, c)| {
                let x = arena.add(ExprNode::Variable {
                    name: names[index].clone(),
                    index,
                    size: 1,
                    shape: vec![],
                });
                scaled(arena, c, x)
            })
            .collect();
        plus(arena, parts, *constant)
    };
    let mut terms = Vec::new();
    for (w, a) in &squares {
        if a.0.is_empty() {
            terms.push(arena.add(ExprNode::Constant(w * a.1 * a.1)));
            continue;
        }
        let (op, left) = (BinOp::Pow, affine(arena, a));
        let right = arena.add(ExprNode::Constant(2.0));
        let s = arena.add(ExprNode::BinaryOp { op, left, right });
        terms.push(scaled(arena, *w, s));
    }
    let args = vec![plus(arena, terms, 0.0)];
    let func = MathFunc::Sqrt;
    let norm = arena.add(ExprNode::FunctionCall { func, args });
    let bound = affine(arena, &bound);
    let bound = scaled(arena, -1.0, bound);
    Some(plus(arena, vec![norm, bound], 0.0))
}

/// `p`, of degree two over `vars`, as `sum w a^2` with every `w` positive: a Cholesky
/// factorisation without roots of its matrix over `(vars, 1)`, in exact arithmetic.
fn squares(p: &Poly, vars: &[usize]) -> Option<Vec<(Q, Affine)>> {
    let n = vars.len();
    let mut a = vec![vec![Q::zero(); n + 1]; n + 1];
    let at = |j: usize| vars.binary_search(&j).ok();
    let half = Q::new(1.into(), 2.into());
    for (m, c) in &p.0 {
        let (i, j, whole) = match m.as_slice() {
            [] => (n, n, true),
            [(j, 1)] => (at(*j)?, n, false),
            [(j, 2)] => (at(*j)?, at(*j)?, true),
            [(i, 1), (j, 1)] => (at(*i)?, at(*j)?, false),
            _ => return None,
        };
        let c = if whole { c.clone() } else { c * &half };
        a[i][j] = c.clone();
        a[j][i] = c;
    }
    let mut out = Vec::new();
    for i in 0..=n {
        let pivot = a[i][i].clone();
        if pivot.is_negative() {
            return None;
        }
        if pivot.is_zero() {
            if a[i][i + 1..].iter().any(|v| !v.is_zero()) {
                return None;
            }
            continue;
        }
        let row: Vec<Q> = a[i].iter().map(|v| v / &pivot).collect();
        for below in &mut a[i + 1..] {
            let by = below[i].clone();
            if by.is_zero() {
                continue;
            }
            for (v, up) in below.iter_mut().zip(&row).skip(i + 1) {
                *v -= up * &by;
            }
        }
        let mut line = Affine::new(row[n].clone());
        for j in (i..n).filter(|&j| !row[j].is_zero()) {
            line.terms.insert(vars[j], row[j].clone());
        }
        out.push((pivot, line));
    }
    Some(out)
}

/// How far past a bound, relative, the value of an equation still counts as within it.
const BOUND_ROOM: f64 = 1e-8;

/// Where a linear objective has a variable `t` that one equation defines and nothing else
/// reads, drop the side of the equation that the objective never pushes `t` against. Returns
/// each such `t` and its row.
///
/// The end of `t` it is pushed to must be open: against a bound the dropped side counts. So is
/// one with a bound that follows from the rows, as a presolve writes on `t`: the value that
/// the equation gives never passes it.
pub(crate) fn one_sided(model: &mut ModelRepr, deadline: Option<Instant>) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    // First, as a long polynomial takes a second to write out.
    if !model.arena.is_linear(model.objective) {
        return out;
    }
    let plain = |j: usize| Poly::line(j, Q::one(), Q::zero());
    let objective = Poly::of(model, model.objective, &plain).and_then(|p| Affine::of(&p));
    let Some(objective) = objective else {
        return out;
    };
    // The variables that may be one, by the way they are pushed.
    let minimize = model.objective_sense == ObjectiveSense::Minimize;
    let mut down = vec![None; model.n_vars];
    let mut closed = Vec::new();
    for (&t, factor) in objective.terms.iter().filter(|(_, f)| !f.is_zero()) {
        let v = &model.variables[t];
        let falls = factor.is_positive() == minimize;
        let open = if falls {
            v.lb[0] <= -INF
        } else {
            v.ub[0] >= INF
        };
        if v.var_type == VarType::Continuous {
            down[t] = Some(falls);
            if !open {
                closed.push((t, falls));
            }
        }
    }
    if down.iter().all(Option::is_none) {
        return out;
    }
    // The only row that reads each of them.
    let mut rows: Vec<Option<usize>> = vec![None; model.n_vars];
    for (k, c) in model.constraints.iter().enumerate() {
        let Some(read) = variables_of(&model.arena, c.body) else {
            return out;
        };
        for t in read {
            if rows[t].replace(k).is_some() {
                down[t] = None;
            }
        }
    }
    // Not worth a look for one that no nonlinear equation defines.
    closed.retain(|&(t, _)| {
        let Some(c) = rows[t].map(|k| &model.constraints[k]) else {
            return false;
        };
        c.sense == ConstraintSense::Eq && !model.arena.is_linear(c.body)
    });
    if !closed.is_empty() {
        let mut opened = model.clone();
        for &(t, falls) in &closed {
            let v = &mut opened.variables[t];
            match falls {
                true => v.lb[0] = f64::NEG_INFINITY,
                false => v.ub[0] = f64::INFINITY,
            }
        }
        let implied = implied_bounds(&opened, deadline);
        for (t, falls) in closed {
            let v = &model.variables[t];
            // Up to rounding: a side dropped too many only relaxes the model, and the point
            // is judged by the model as given.
            let room = |b: f64| BOUND_ROOM * b.abs().max(1.0);
            let follows = match falls {
                true => implied[t].0 >= v.lb[0] - room(v.lb[0]),
                false => implied[t].1 <= v.ub[0] + room(v.ub[0]),
            };
            if !follows {
                down[t] = None;
            }
        }
    }
    let mut taken = vec![false; model.constraints.len()];
    for t in 0..model.n_vars {
        let (Some(down), Some(row)) = (down[t], rows[t]) else {
            continue;
        };
        let c = &model.constraints[row];
        if taken[row] || c.sense != ConstraintSense::Eq || model.arena.is_linear(c.body) {
            continue;
        }
        let mut slope = Q::zero();
        let mut alone = true;
        for (s, id) in summands(&model.arena, c.body) {
            match model.arena.get(id) {
                ExprNode::Variable { index, .. } if *index == t => slope += s,
                ExprNode::Variable { .. } | ExprNode::Constant(_) => {}
                _ => alone &= variables_of(&model.arena, id).is_some_and(|r| !r.contains(&t)),
            }
        }
        if !alone || slope.is_zero() {
            continue;
        }
        // `t` pushed down is held by `slope t + g >= rhs` for a positive slope.
        model.constraints[row].sense = match slope.is_positive() == down {
            true => ConstraintSense::Ge,
            false => ConstraintSense::Le,
        };
        taken[row] = true;
        out.push((t, row));
    }
    out
}

/// Give each of [`one_sided`]'s variables the value its equation in `model` has for it.
pub(crate) fn carry(model: &ModelRepr, carriers: &[(usize, usize)], x: &mut [f64]) {
    for &(t, row) in carriers {
        let row = &model.constraints[row];
        let last = x[t];
        x[t] = 0.0;
        let rest = model.evaluate_expr(row.body, x);
        x[t] = 1.0;
        let slope = model.evaluate_expr(row.body, x) - rest;
        let value = (row.rhs - rest) / slope;
        x[t] = if value.is_finite() { value } else { last };
    }
}

fn reads(arena: &ExprArena, root: ExprId, t: usize) -> bool {
    // Not an expression of scalars: say yes, which changes nothing.
    variables_of(arena, root).is_none_or(|r| r.contains(&t))
}

/// The variables that `root` reads, or `None` if it is not an expression of scalars.
fn variables_of(arena: &ExprArena, root: ExprId) -> Option<HashSet<usize>> {
    let (mut seen, mut out) = (HashSet::new(), HashSet::new());
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = arena.get(id);
        if let ExprNode::Variable { index, .. } = node {
            out.insert(*index);
            continue;
        }
        stack.extend(discopt_core::bnb::point_check::operands(node).ok()?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, PounceLocal, SolveOptions, SolveStatus, Var};
    use discopt_core::bnb::spatial_solve::{check_nesting, solve_spatial_with};

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    /// `max -t` with `t == (x - 1)^2 - 1` and `x` up to 3, or `t == 1 - ...` to be raised: a
    /// bound that the values of the equation pass holds `t`, one that they do not is none.
    #[test]
    fn a_carrier_with_a_bound() {
        let c = crate::VarType::Continuous;
        for (bound, held) in [(-1.0, false), (-1.0 + 1e-10, false), (-0.5, true)] {
            for sign in [1.0, -1.0] {
                let mut m = Model::new();
                let x = m.add_var(c, -1.0, 3.0).unwrap();
                let (lo, hi) = if sign > 0.0 {
                    (bound, 9.0)
                } else {
                    (-9.0, -bound)
                };
                let t = m.add_var(c, lo, hi).unwrap();
                m.add_constraint(-sign, t - sign * (x - 1.0).pow(2.0), -sign)
                    .unwrap();
                m.set_objective(ObjectiveSense::Minimize, sign * t).unwrap();
                let found = one_sided(&mut repr(&m), None);
                assert_eq!(found.is_empty(), held, "{bound} {sign}");
                let s = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
                let value = s.objective.unwrap();
                assert!((value - bound.max(-1.0)).abs() < 1e-5, "{bound} {value}");
                assert!(s.bound.unwrap() <= bound.max(-1.0) + 1e-9);
            }
        }
    }

    /// Three variables of the objective, each with an equation of its own, one of them with a
    /// bound that its equation keeps; a fourth that another row reads too keeps its equation.
    #[test]
    fn every_carrier_of_the_objective() {
        let mut m = Model::new();
        let c = crate::VarType::Continuous;
        let (open, none) = (f64::NEG_INFINITY, f64::INFINITY);
        let x = m.add_var(c, -2.0, 2.0).unwrap();
        let t: Vec<Var> = (0..4)
            .map(|k| {
                m.add_var(c, if k == 3 { -1.0 } else { open }, none)
                    .unwrap()
            })
            .collect();
        m.add_constraint(1.0, t[0] - (x - 1.0).pow(2.0), 1.0)
            .unwrap();
        m.add_constraint(0.0, 2.0 * t[1] + x * x, 0.0).unwrap();
        m.add_constraint(0.0, t[2] - x.exp(), 0.0).unwrap();
        m.add_constraint(0.0, t[3] - x.pow(4.0), 0.0).unwrap();
        m.add_constraint(-9.0, t[2] + x, none).unwrap();
        let cost = t[0] - 3.0 * t[1] + t[2] + t[3];
        m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
        let mut model = repr(&m);
        let all = vec![(1, 0), (2, 1), (4, 3)];
        assert_eq!(one_sided(&mut model, None), all);
        let senses: Vec<_> = model.constraints.iter().map(|c| c.sense).take(4).collect();
        use ConstraintSense::{Eq, Ge, Le};
        assert_eq!(senses, [Ge, Le, Eq, Ge]);
        let s = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        // The slope of `1 + (x-1)^2 + 1.5 x^2 + e^x + x^4` is 0 here.
        let (mut l, mut h) = (-2.0f64, 2.0f64);
        for _ in 0..80 {
            let v = 0.5 * (l + h);
            let up = 2.0 * (v - 1.0) + 3.0 * v + v.exp() + 4.0 * v.powi(3) > 0.0;
            (l, h) = if up { (l, v) } else { (v, h) };
        }
        let best = 1.0 + (l - 1.0).powi(2) + 1.5 * l * l + l.exp() + l.powi(4);
        assert!((s.objective.unwrap() - best).abs() < 1e-5);
    }

    /// Each term one level deeper, as Python writes `total = total + term`.
    fn chain(levels: usize) -> ModelRepr {
        let mut m = Model::new();
        for _ in 0..3 {
            m.add_var(crate::VarType::Continuous, -1.0, 2.0).unwrap();
        }
        let x0 = m.add_var(crate::VarType::Continuous, 0.0, 1.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, x0 * x0).unwrap();
        let mut model = repr(&m);
        let leaf = |a: &mut ExprArena, index: usize| {
            let v = &model.variables[index];
            a.add(ExprNode::Variable {
                name: v.name.clone(),
                index,
                size: 1,
                shape: vec![],
            })
        };
        let mut a = ExprArena::new();
        let x: Vec<ExprId> = (0..4).map(|j| leaf(&mut a, j)).collect();
        let two =
            |a: &mut ExprArena, op, left, right| a.add(ExprNode::BinaryOp { op, left, right });
        // Used twice at every level: folded blindly it would have 2^12 terms.
        let mut doubled = two(&mut a, BinOp::Add, x[0], x[1]);
        for _ in 0..11 {
            doubled = two(&mut a, BinOp::Sub, doubled, doubled);
        }
        let mut e = doubled;
        for k in 0..levels {
            let t = two(&mut a, BinOp::Mul, x[k % 4], x[(k + k / 7) % 4]);
            e = match k % 3 {
                0 => two(&mut a, BinOp::Add, e, t),
                1 => two(&mut a, BinOp::Sub, e, t),
                _ => {
                    let minus = a.add(ExprNode::UnaryOp {
                        op: UnOp::Neg,
                        operand: e,
                    });
                    two(&mut a, BinOp::Sub, t, minus)
                }
            };
        }
        (model.arena, model.objective) = (a, e);
        model
    }

    #[test]
    fn a_chain_of_additions_is_one_sum() {
        let model = chain(600);
        let folded = chains_as_sums(&model);
        assert!(check_nesting(&model).is_err());
        check_nesting(&folded).unwrap();
        let ExprNode::SumOver { terms } = folded.arena.get(folded.objective) else {
            panic!("not one sum");
        };
        assert_eq!(terms.len(), 602);
        for x in [[0.5, -1.0, 2.0, 0.25], [1.5, 0.75, -0.5, 1.0]] {
            let (u, v) = (
                model.arena.evaluate(model.objective, &x),
                folded.arena.evaluate(folded.objective, &x),
            );
            assert!((u - v).abs() <= 1e-9 * u.abs().max(1.0), "{u} {v}");
        }
        let opts = SolveOptions {
            rel_gap: 1e-4,
            ..SolveOptions::default()
        };
        for levels in [600, 5_000] {
            let s = crate::solve(&chain(levels), &opts).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal, "{levels}");
        }
    }

    /// The objectives of `m` as it is and rewritten agree over its box.
    fn agree(m: &Model, bounds: &[(f64, f64)]) -> ModelRepr {
        let before = repr(m);
        let after = Rewritten::of(&before, None)
            .expect("a rewrite")
            .model()
            .clone();
        let mut state = 0x77u64;
        for _ in 0..200 {
            let x: Vec<f64> = (bounds.iter())
                .map(|&(l, u)| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    l + (u - l) * ((state >> 11) as f64 / (1u64 << 53) as f64)
                })
                .collect();
            let a = before.arena.evaluate(before.objective, &x);
            let b = after.arena.evaluate(after.objective, &x);
            assert!((a - b).abs() <= 1e-9 * (1.0 + a.abs()), "{a} {b} at {x:?}");
        }
        after
    }

    fn count(m: &ModelRepr, root: ExprId, func: MathFunc) -> usize {
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        let mut found = 0;
        while let Some(id) = stack.pop() {
            if seen.insert(id) {
                let node = m.arena.get(id);
                found += usize::from(
                    matches!(node, ExprNode::FunctionCall { func: f, .. } if *f == func),
                );
                stack.extend(discopt_core::bnb::point_check::operands(node).unwrap_or_default());
            }
        }
        found
    }

    fn three(low: f64, high: f64) -> (Model, Vec<Var>) {
        let mut m = Model::new();
        let x = (0..3)
            .map(|_| m.add_var(VarType::Continuous, low, high).unwrap())
            .collect();
        (m, x)
    }

    #[test]
    fn gibbs_terms_become_entropies() {
        let (mut m, x) = three(0.01, 1.0);
        let all = || 2.0 * x[0] + 3.0 * x[1] + x[2];
        let of = |j: usize, c: f64| c * x[j] * (c * x[j] / all()).log();
        let e: Expr = of(0, 2.0) + of(1, 3.0) + of(2, 1.0) + 0.5 * x[0];
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        let after = agree(&m, &[(0.01, 1.0); 3]);
        // `sum t_j log t_j - T log T`, and no product with a logarithm.
        assert_eq!(count(&after, after.objective, MathFunc::Entropy), 4);
        assert_eq!(count(&after, after.objective, MathFunc::Log), 0);
    }

    /// What the rewrite is off by goes to the side that keeps the bound and the points.
    #[test]
    fn what_is_dropped_widens_the_model() {
        let (mut m, x) = three(0.5, 2.0);
        // 8.9 + 1.5 - 10.4 is not 0, and `log 2` is not a number the machine has.
        let e = || -> Expr {
            let log = || (2.0 * x[0] + x[1]).log();
            8.9 * x[2] * log() + 1.5 * x[2] * log() - 10.4 * x[2] * log() + x[1] * log()
        };
        m.set_objective(ObjectiveSense::Minimize, e()).unwrap();
        let s = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        // At x0 = x1 = 0.5 and x2 anywhere: `0.5 log 1.5`.
        let want = 0.5 * 1.5f64.ln();
        assert!((s.objective.unwrap() - want).abs() < 1e-4);
        assert!(s.bound.unwrap() <= want + 1e-15);
        m.add_constraint(-f64::INFINITY, e(), 3.0).unwrap();
        m.add_constraint(0.25, e(), f64::INFINITY).unwrap();
        m.add_constraint(1.0, e(), 1.0).unwrap();
        let base = repr(&m);
        let other = Rewritten::of(&base, None).expect("a rewrite");
        assert!(other.off > 0.0 && other.off < 1e-11, "{}", other.off);
        let rows = &other.model().constraints;
        assert!(rows[0].rhs > 3.0 && rows[0].rhs < 3.0 + 1e-11);
        assert!(rows[1].rhs < 0.25 && rows[1].rhs > 0.25 - 1e-11);
        assert_ne!(rows[0].body, base.constraints[0].body);
        // An equation cannot give way.
        assert_eq!(rows[2].rhs, 1.0);
        assert_eq!(rows[2].body, base.constraints[2].body);
    }

    /// `x log(x / y)` written as `centropy(x, y)` is taken apart like the quotient.
    #[test]
    fn a_relative_entropy_is_taken_apart() {
        let (mut m, x) = three(0.1, 1.0);
        let all = || x[0] + x[1] + x[2];
        m.set_objective(ObjectiveSense::Minimize, 0.5 * x[0])
            .unwrap();
        let mut model = repr(&m);
        let quotient: Expr = (0..3).map(|j| x[j] * (x[j] / all()).log()).sum();
        m.set_objective(ObjectiveSense::Minimize, quotient).unwrap();
        let written = repr(&m);
        // The model API has no `centropy`; a caller's model may.
        let a = &mut model.arena;
        let v: Vec<ExprId> = (0..3)
            .map(|index| {
                a.add(ExprNode::Variable {
                    name: format!("x{index}"),
                    index,
                    size: 1,
                    shape: vec![],
                })
            })
            .collect();
        let total = a.add(ExprNode::SumOver { terms: v.clone() });
        let terms = (v.iter())
            .map(|&x| {
                a.add(ExprNode::FunctionCall {
                    func: MathFunc::Centropy,
                    args: vec![x, total],
                })
            })
            .collect();
        model.objective = a.add(ExprNode::SumOver { terms });
        let after = Rewritten::of(&model, None).expect("a rewrite");
        let after = after.model();
        assert_eq!(count(after, after.objective, MathFunc::Centropy), 0);
        assert_eq!(count(after, after.objective, MathFunc::Entropy), 4);
        for p in [[0.2, 0.9, 0.4], [1.0, 0.1, 0.55]] {
            let want = written.arena.evaluate(written.objective, &p);
            let got = after.arena.evaluate(after.objective, &p);
            assert!((want - got).abs() < 1e-12, "{want} {got}");
        }
    }

    #[test]
    fn a_logarithm_that_may_be_undefined_stays() {
        let (mut m, x) = three(-1.0, 1.0);
        let e: Expr = x[0] * (x[1] / (x[2] + 3.0)).log();
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        assert!(Rewritten::of(&repr(&m), None).is_none());
    }

    #[test]
    fn affine_products_are_added_up() {
        let (mut m, x) = three(-2.0, 5.0);
        let e = (x[0] + 2.0 * x[1]) * (x[2] - 1.0) - (x[0] - x[1]) * (x[2] + 4.0);
        m.set_objective(ObjectiveSense::Minimize, e.clone())
            .unwrap();
        // No product of it is there already.
        assert!(Rewritten::of(&repr(&m), None).is_none());
        m.add_constraint(0.0, x[1] * x[2], 9.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        agree(&m, &[(-2.0, 5.0); 3]);
        // `x0 x2` cancels.
        let after = repr(&m);
        let shared = HashSet::from([(1, 2)]);
        let mut sum = Collector::new(&after, &[(-2.0, 5.0); 3], &shared);
        sum.body(after.objective, None);
        let products: Vec<_> = sum.poly.0.keys().filter(|m| m.len() > 1).collect();
        assert_eq!(products, [&vec![(1, 1), (2, 1)]]);
    }

    #[test]
    fn a_square_stays_one() {
        let (mut m, x) = three(-2.0, 5.0);
        let e = (x[0] + x[1]) * (x[0] + x[1]) + x[2];
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        assert!(Rewritten::of(&repr(&m), None).is_none());
    }

    #[test]
    fn logistic_quotients_become_sigmoids() {
        let (mut m, x) = three(-3.0, 3.0);
        let u = || x[0] - 2.0 * x[1];
        let tanh = (1.0 - u().exp()) / (1.0 + u().exp());
        let one = 3.0 / (1.0 + (-x[2] + 1.0).exp());
        m.set_objective(ObjectiveSense::Minimize, tanh * x[2] + one)
            .unwrap();
        let after = agree(&m, &[(-3.0, 3.0); 3]);
        assert_eq!(count(&after, after.objective, MathFunc::Sigmoid), 2);
        assert_eq!(count(&after, after.objective, MathFunc::Exp), 0);
    }

    #[test]
    fn a_ratio_of_lines_has_one_pole() {
        let (mut m, x) = three(0.0, 3.0);
        let e = (3.0 * x[0] - 2.0 * x[1] + 5.0) / (6.0 * x[0] - 4.0 * x[1] + 20.0)
            + x[2] / (1.0 + x[2]);
        m.set_objective(ObjectiveSense::Minimize, e).unwrap();
        agree(&m, &[(0.0, 3.0); 3]);
        // Not a multiple, and one that would lose the hole at 0.
        for e in [(x[0] + x[1]) / (x[0] + 1.0), 2.0 * x[0] / (4.0 * x[0])] {
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            assert!(Rewritten::of(&repr(&m), None).is_none());
        }
    }

    /// Congestion at two servers, `load <= s / (1 + s)` while it is open, as a ratio and
    /// as its perspective: convex after the rewrite, and the same answer.
    #[test]
    fn congestion_is_convex() {
        let run = |perspective: bool, opts: &SolveOptions| {
            let mut m = Model::new();
            let mut cost = Expr::from(0.0);
            let mut total = Expr::from(0.0);
            for k in 0..2 {
                let y = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
                let load = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
                let s = m.add_var(VarType::Continuous, 0.0, 50.0).unwrap();
                let row = if perspective {
                    load * s + load * y - s * y
                } else {
                    load - s / (1.0 + s)
                };
                m.add_constraint(f64::NEG_INFINITY, row, 0.0).unwrap();
                m.add_constraint(f64::NEG_INFINITY, load - y, 0.0).unwrap();
                cost = cost + (3.0 + k as f64) * y + s;
                total += load;
            }
            m.add_constraint(1.2, total, f64::INFINITY).unwrap();
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            crate::solve(&repr(&m), opts).unwrap()
        };
        // Both open at load 0.6: `7 + 2 * 1.5`.
        // The flow opens both, and what is left is continuous: `linked` and `one_sided` come
        // before the rewrite and solve it too.
        let mut alone = SolveOptions::default();
        alone.extra.faces = false;
        alone.extra.one_sided = false;
        for perspective in [false, true] {
            for opts in [&alone, &SolveOptions::default()] {
                let s = run(perspective, opts);
                assert_eq!(s.status, SolveStatus::Optimal);
                assert!((s.objective.unwrap() - 10.0).abs() < 1e-3, "{s:?}");
                assert!((s.bound.unwrap() - 10.0).abs() < 1e-3, "{s:?}");
                if !opts.extra.faces {
                    assert_eq!(s.method, crate::SolveMethod::Convex, "{perspective}");
                }
            }
        }
    }

    /// Delay at a server that must take a fixed flow, in the form of `ndcc*persp`: the
    /// flow `f >= d` costs nothing, and only as an equation does its row say which
    /// half of the cone the points are in.
    #[test]
    fn a_free_flow_goes_down_to_its_row() {
        for cost in [0.0, 1e-3] {
            let mut m = Model::new();
            let f = m.add_var(VarType::Continuous, 0.0, 100.0).unwrap();
            let c = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
            let r = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
            let d = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
            // `f <= r (c - f) / c`. At `c = r = d = 0` it holds for every `f`.
            m.add_constraint(f64::NEG_INFINITY, f * c + f * r - c * r, 0.0)
                .unwrap();
            m.add_constraint(0.0, f - d, f64::INFINITY).unwrap();
            m.add_constraint(0.0, c - d, f64::INFINITY).unwrap();
            m.set_objective(ObjectiveSense::Minimize, c + r - 5.0 * d + cost * f)
                .unwrap();
            let base = repr(&m);
            let other = Rewritten::with_cones(&base, None);
            let lowered = other.is_some_and(|o| {
                let row = &o.model().constraints[1];
                row.sense == ConstraintSense::Eq
            });
            assert_eq!(lowered, cost == 0.0);
            // `c = r = 2` for a demand of 1.
            let s = crate::solve(&base, &SolveOptions::default()).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!((s.objective.unwrap() - (cost - 1.0)).abs() < 1e-3, "{s:?}");
        }
    }

    /// Random delay models with flows, demands and couplings: the convex form gives the
    /// answer the spatial search gives for the model as it is.
    #[test]
    fn cones_keep_the_answer() {
        let mut state = 5u64;
        let mut draw = |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let (mut convex, mut lowered, mut infeasible) = (0, 0, 0);
        for _ in 0..30 {
            let mut m = Model::new();
            let d = m.add_var(VarType::Continuous, 0.0, 1.0).unwrap();
            let y = m.add_var(VarType::Binary, 0.0, 1.0).unwrap();
            let mut cost = -(2.0 + draw(9) as f64) * d + draw(3) as f64 * y;
            let mut last: Option<Var> = None;
            for _ in 0..2 {
                let f = m.add_var(VarType::Continuous, 0.0, 4.0).unwrap();
                let c = m.add_var(VarType::Continuous, 0.0, 9.0).unwrap();
                let r = m.add_var(VarType::Continuous, 0.0, 6.0).unwrap();
                let mut row = f * c + f * r - c * r;
                if let (Some(g), true) = (last, draw(6) == 0) {
                    row = row + (draw(3) as f64 - 1.0) * (g * f);
                }
                m.add_constraint(f64::NEG_INFINITY, row, 0.0).unwrap();
                let some = if draw(6) == 0 { 0.5 } else { 0.0 };
                let need = 1.0 * d + some * y - (draw(6) / 5) as f64 * 0.2;
                m.add_constraint(0.0, f - need, f64::INFINITY).unwrap();
                m.add_constraint(0.0, c - (1 + draw(3)) as f64 * d, f64::INFINITY)
                    .unwrap();
                if draw(8) == 0 {
                    cost = cost + 0.5 * f;
                }
                cost = cost + (1 + draw(2)) as f64 * c + (1 + draw(3)) as f64 * r;
                last = Some(f);
            }
            let floor = draw(5) as f64 * 0.4;
            m.add_constraint(floor, d + 0.5 * y, f64::INFINITY).unwrap();
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let base = repr(&m);
            let Some(other) = Rewritten::with_cones(&base, None) else {
                continue;
            };
            let mut rows = other.model().constraints.iter();
            lowered += usize::from(rows.any(|c| c.sense == ConstraintSense::Eq));
            let opts = SolveOptions {
                max_nodes: 300,
                ..SolveOptions::default()
            };
            let mut local = PounceLocal::new(&base).unwrap();
            let there = crate::solve(&base, &opts).unwrap();
            let here = solve_spatial_with(&base, &opts, Some(&mut local)).unwrap();
            convex += usize::from(there.method == crate::SolveMethod::Convex);
            let no = SolveStatus::Infeasible;
            infeasible += usize::from(there.status == no);
            assert!(there.status != no || here.objective.is_none());
            assert!(here.status != no || there.objective.is_none());
            for (a, b) in [(&there, &here), (&here, &there)] {
                if let (Some(bound), Some(value)) = (a.bound, b.objective) {
                    let near = 1e-3 * value.abs().max(1.0);
                    assert!(bound <= value + near, "{a:?} {b:?}");
                }
            }
        }
        assert!(
            convex > 6 && lowered > 5 && infeasible > 0,
            "{convex} {lowered} {infeasible}"
        );
    }

    /// `min t, t = f(x)`: the relaxed equation gives the same answer, in either sense and
    /// with either sign of `t`, and the point satisfies the equation.
    #[test]
    fn a_defined_objective_loses_a_side() {
        for (sense, sign) in [
            (ObjectiveSense::Minimize, 1.0),
            (ObjectiveSense::Minimize, -1.0),
            (ObjectiveSense::Maximize, 1.0),
            (ObjectiveSense::Maximize, -1.0),
        ] {
            let (mut m, x) = three(-2.0, 2.0);
            let free = f64::INFINITY;
            let t = m.add_var(VarType::Continuous, -free, free).unwrap();
            let up = if sense == ObjectiveSense::Minimize {
                1.0
            } else {
                -1.0
            };
            // The best value of the convex or concave side is `up * 1`.
            let f = up * ((x[0] - 1.0).pow(2.0) + (x[1] + x[0]).pow(2.0) + 1.0) + 0.0 * x[2];
            m.add_constraint(0.0, sign * t - sign * f, 0.0).unwrap();
            m.set_objective(sense, 1.0 * t).unwrap();
            let base = repr(&m);
            let other = Rewritten::of(&base, None).expect("one side is enough");
            assert_ne!(other.model().constraints[0].sense, ConstraintSense::Eq);
            let s = crate::solve(&base, &SolveOptions::default()).unwrap();
            assert_eq!(s.status, SolveStatus::Optimal);
            assert!(
                (s.objective.unwrap() - up).abs() < 1e-4,
                "{:?}",
                s.objective
            );
        }
    }

    /// Cones in both squared forms: the same points satisfy the row as before.
    #[test]
    fn squared_cones_become_norms() {
        for (rotated, constant) in [(false, 0.0), (false, 0.5), (true, 0.0), (true, 0.5)] {
            let (mut m, x) = three(-2.0, 2.0);
            let y = m.add_var(VarType::Continuous, 0.0, 6.0).unwrap();
            let z = m.add_var(VarType::Continuous, 0.0, 6.0).unwrap();
            // Expanded, with cross and linear terms: `(x0 - x1 + 1)^2 + 2 (x1 + x2)^2 + c`.
            let q = x[0].pow(2.0) + x[1].pow(2.0) + 1.0 - 2.0 * x[0] * x[1] + 2.0 * x[0]
                - 2.0 * x[1]
                + 2.0 * (x[1] + x[2]).pow(2.0)
                + constant;
            let cone = if rotated {
                3.0 * y * z
            } else {
                3.0 * y.pow(2.0)
            };
            m.add_constraint(f64::NEG_INFINITY, q - cone, 0.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, 1.0 * y + z)
                .unwrap();
            let before = repr(&m);
            let after = Rewritten::of(&before, None)
                .expect("a cone")
                .model()
                .clone();
            let (a, b) = (&before.constraints[0], &after.constraints[0]);
            assert_eq!(count(&after, b.body, MathFunc::Sqrt), 1);
            let mut state = 0x99u64;
            let mut both = [0, 0];
            for _ in 0..2000 {
                let p: Vec<f64> = (0..5)
                    .map(|j| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let u = (state >> 11) as f64 / (1u64 << 53) as f64;
                        if j < 3 {
                            4.0 * u - 2.0
                        } else {
                            6.0 * u
                        }
                    })
                    .collect();
                let old = before.arena.evaluate(a.body, &p) - a.rhs;
                let new = after.arena.evaluate(b.body, &p) - b.rhs;
                if old.abs() > 1e-9 {
                    assert_eq!(old < 0.0, new < 0.0, "{old} {new} at {p:?}");
                    both[usize::from(old < 0.0)] += 1;
                }
            }
            assert!(both[0] > 100 && both[1] > 100, "{both:?}");
        }
    }

    #[test]
    fn a_hyperbola_is_no_cone() {
        for shift in [-1.0f64, 1.0] {
            let (mut m, x) = three(-2.0, 2.0);
            let t = m.add_var(VarType::Continuous, 0.0, 2.0).unwrap();
            // A negative constant makes the set one with a hole.
            let body = x[0].pow(2.0) + x[1].pow(2.0) + shift - t.pow(2.0);
            m.add_constraint(f64::NEG_INFINITY, body, 0.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, 1.0 * x[2])
                .unwrap();
            let found = Rewritten::of(&repr(&m), None);
            assert_eq!(found.is_some(), shift > 0.0);
        }
    }

    #[test]
    fn a_defined_objective_with_a_bound_keeps_both() {
        let (mut m, x) = three(-2.0, 2.0);
        let t = m.add_var(VarType::Continuous, 3.0, f64::INFINITY).unwrap();
        m.add_constraint(0.0, t - x[0].pow(2.0), 0.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 1.0 * t).unwrap();
        assert!(Rewritten::of(&repr(&m), None).is_none());
    }
}
