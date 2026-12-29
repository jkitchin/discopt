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
//! `DISCOPT_SHARE_COLUMNS=0` leaves all of them as they are ([`enabled`]).

use crate::logic::implied_bounds;
use crate::model::{add_column, scaled, sum_of, VarData};
use crate::poly::{exact, Poly};
use crate::rewrite::moved;
use discopt_core::bnb::point_check::operands;
use discopt_core::clock::Instant;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprId, ExprNode, ModelRepr, UnOp, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::HashMap;

/// Most columns added to a model.
const MOST: usize = 200;
/// Most factors of a product that is looked at.
const FACTORS: usize = 64;
/// Two powers this many roundings apart are one, as decimal data mean them. What that changes
/// is less than `t^p` in floating point does.
const ULPS: f64 = 4.0;

/// The switch, default on. Its measurement is in `docs/dev/performance-plan.md`, section 286.
pub(crate) fn enabled() -> bool {
    match std::env::var("DISCOPT_SHARE_COLUMNS") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
    }
}

/// A sum with a pole at 0 in the box.
#[derive(Clone, Debug, PartialEq)]
struct Total {
    /// The variables of the sum with their coefficients.
    terms: Vec<(usize, f64)>,
    /// What the coefficients add up to times the shares: 1, or for a variable with a row
    /// `sum k_i x_i = k t` that `k`.
    whole: f64,
    /// The variable that is the sum, where the model has one.
    column: Option<usize>,
}

/// One factor of a product: a node, and whether it is divided by.
type Factor = (ExprId, bool);

/// The columns of a [`Total`] in the new model.
struct Columns {
    /// The node of the sum.
    total: ExprId,
    /// The node of each share, by variable.
    share: HashMap<usize, ExprId>,
}

/// `model` with the shares that it has a use for, and what each column after its own stands for,
/// a node of the new arena, whose first nodes are those of `model`. `None` where nothing changes.
pub(crate) fn as_shares(
    model: &ModelRepr,
    deadline: Option<Instant>,
) -> Option<(ModelRepr, Vec<ExprId>)> {
    if !enabled() || model.variables.iter().any(|v| v.size != 1) {
        return None;
    }
    let live = reached(model);
    let mut poles: Vec<ExprId> = (0..model.arena.len())
        .filter(|&k| live[k])
        .filter_map(|k| pole(model, ExprId(k)))
        .collect();
    poles.sort_by_key(|id| id.0);
    poles.dedup();
    if poles.is_empty() {
        return None;
    }
    let bounds = implied_bounds(model, deadline);
    // Each different sum once, and which of them a node is.
    let mut totals: Vec<Total> = Vec::new();
    let mut of: HashMap<usize, usize> = HashMap::new();
    for id in poles {
        let Some(t) = total(model, id, &bounds) else {
            continue;
        };
        let at = totals.iter().position(|o| *o == t).unwrap_or_else(|| {
            totals.push(t);
            totals.len() - 1
        });
        of.insert(id.0, at);
    }
    let mut powers = vec![Vec::new(); totals.len()];
    for k in (0..model.arena.len()).filter(|&k| live[k]) {
        if let Some((base, p)) = power(model, ExprId(k)) {
            if let Some(&t) = of.get(&base.0) {
                powers[t].push(p);
            }
        }
    }
    let look = Look {
        model,
        totals,
        of,
        powers,
    };
    let mut used = vec![false; look.totals.len()];
    for k in (0..model.arena.len()).filter(|&k| live[k]) {
        for (t, _) in look.steps(ExprId(k)).unwrap_or_default() {
            used[t] = true;
        }
    }
    let added = |t: &Total| t.terms.len() + usize::from(t.column.is_none());
    let more = (look.totals.iter().zip(&used)).filter(|(_, &u)| u);
    if !used.contains(&true) || more.map(|(t, _)| added(t)).sum::<usize>() > MOST {
        return None;
    }
    let mut out = model.clone();
    let mut stands = Vec::new();
    let columns: Vec<Option<Columns>> = (look.totals.iter().zip(&used))
        .map(|(t, &u)| u.then(|| add(&mut out, t, &mut stands)))
        .collect();
    let mut at: Vec<ExprId> = (0..model.arena.len()).map(ExprId).collect();
    for k in (0..model.arena.len()).filter(|&k| live[k]) {
        if let Some(new) = look.written(ExprId(k), &columns, &at, &mut out) {
            at[k] = new;
            continue;
        }
        let node = model.arena.get(ExprId(k));
        let moves = |id: &ExprId| at[id.0] != *id;
        if operands(node).unwrap_or_default().iter().any(moves) {
            at[k] = out.arena.add(moved(node.clone(), &at));
        }
    }
    out.objective = at[model.objective.0];
    for (new, old) in out.constraints.iter_mut().zip(&model.constraints) {
        new.body = at[old.body.0];
    }
    Some((out, stands))
}

/// The nodes that the objective and the rows read.
fn reached(model: &ModelRepr) -> Vec<bool> {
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

/// What the node `id` divides by, without its power.
fn pole(model: &ModelRepr, id: ExprId) -> Option<ExprId> {
    if let ExprNode::BinaryOp {
        op: BinOp::Div,
        right,
        ..
    } = model.arena.get(id)
    {
        return Some(match power(model, *right) {
            Some((base, p)) if p > 0.0 => base,
            _ => *right,
        });
    }
    power(model, id).filter(|(_, p)| *p < 0.0).map(|(b, _)| b)
}

/// The variables and coefficients of the linear `id`, and its constant.
fn linear(model: &ModelRepr, id: ExprId) -> Option<(Vec<(usize, BigRational)>, BigRational)> {
    if !model.arena.is_linear(id) {
        return None;
    }
    let plain = |j| Poly::line(j, BigRational::one(), BigRational::zero());
    let (mut terms, mut constant) = (Vec::new(), BigRational::zero());
    for (m, c) in Poly::of(model, id, &plain)?.0 {
        match m.as_slice() {
            [] => constant = c,
            [(j, 1)] => terms.push((*j, c)),
            _ => return None,
        }
    }
    terms.sort_by_key(|(j, _)| *j);
    Some((terms, constant))
}

/// `v` as a number, if it is one.
fn plain(v: &BigRational) -> Option<f64> {
    v.to_f64().filter(|&f| exact(f).as_ref() == Some(v))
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
        column: None,
    })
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
}

impl Look<'_> {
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
            let powers = parts.iter().filter_map(|&f| self.power(f));
            let powers = powers.filter(|(own, _)| *own == t);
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
        let own = |id: ExprId| columns[*self.of.get(&id.0)?].as_ref();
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
        let (minus, parts) = factors(self.model, id)?;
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

/// The columns and rows of `t`; `stands` gets what the columns stand for.
fn add(out: &mut ModelRepr, t: &Total, stands: &mut Vec<ExprId>) -> Columns {
    let node = |out: &mut ModelRepr, index: usize| {
        let (name, size, shape) = (out.variables[index].name.clone(), 1, vec![]);
        out.arena.add(ExprNode::Variable {
            name,
            index,
            size,
            shape,
        })
    };
    let column = |out: &mut ModelRepr, name: &str, upper: f64| {
        let v = VarData {
            kind: VarType::Continuous,
            lower: 0.0,
            upper,
        };
        let name = format!("{name}_{}", out.variables.len());
        out.n_vars += 1;
        add_column(&mut out.arena, &mut out.variables, name, v)
    };
    let row = |out: &mut ModelRepr, terms: Vec<ExprId>, rhs: f64, name: &str| {
        let body = sum_of(&mut out.arena, terms);
        out.constraints.push(ConstraintRepr {
            body,
            sense: ConstraintSense::Eq,
            rhs,
            name: Some(name.into()),
        });
    };
    let parts: Vec<ExprId> = t.terms.iter().map(|&(j, _)| node(out, j)).collect();
    let weighed = |out: &mut ModelRepr, of: &[ExprId]| -> Vec<ExprId> {
        let each = of.iter().zip(&t.terms);
        each.map(|(&id, &(_, k))| scaled(&mut out.arena, k, id))
            .collect()
    };
    let total = match t.column {
        Some(j) => node(out, j),
        None => {
            let mut terms = weighed(out, &parts);
            stands.push(sum_of(&mut out.arena, terms.clone()));
            let total = column(out, "total", f64::INFINITY);
            terms.push(scaled(&mut out.arena, -1.0, total));
            row(out, terms, 0.0, "total");
            total
        }
    };
    let mut shares = Vec::new();
    for (&x, &(_, k)) in parts.iter().zip(&t.terms) {
        let (op, left, right) = (BinOp::Div, x, total);
        stands.push(out.arena.add(ExprNode::BinaryOp { op, left, right }));
        let share = column(out, "share", (t.whole / k).next_up());
        let (op, left) = (BinOp::Mul, share);
        let product = out.arena.add(ExprNode::BinaryOp { op, left, right });
        let minus = scaled(&mut out.arena, -1.0, x);
        row(out, vec![product, minus], 0.0, "share");
        shares.push(share);
    }
    let terms = weighed(out, &shares);
    row(out, terms, t.whole, "shares");
    let share = (t.terms.iter().zip(shares)).map(|(&(j, _), s)| (j, s));
    Columns {
        total,
        share: share.collect(),
    }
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
        let (after, stands) = as_shares(before, None).expect("shares");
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
            .filter_map(|k| linear(m, pole(m, ExprId(k))?))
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
            let (after, stands) = as_shares(&before, None).expect("shares");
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
        let (after, _) = as_shares(&m, None).expect("shares");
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
}
