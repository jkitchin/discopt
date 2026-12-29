//! Geometric programs in the logarithms of their variables (#2610).
//!
//! A monomial `c x^a y^b` with `c > 0` and positive variables is `exp(ln c + a u + b v)`
//! for `u = ln x` and `v = ln y`. So a sum of them, a posynomial, is convex in `u` and `v`,
//! and `posynomial <= monomial` is `sum exp(..) <= 1` after division. A model whose rows
//! are such, or `monomial = monomial`, and that minimizes a posynomial is convex in the
//! logarithms (Duffin, Peterson and Zener 1967; Boyd et al. 2007). The variables only have
//! to be positive at every feasible point, which the rows may imply.
//!
//! The logarithm of an integer is one of a few numbers, which a binary per step from one
//! integer to the next writes exactly. Fixing one of them is a bound of the integer, so a
//! search of the convex model branches as it would on the integer itself.
//!
//! A model with terms of both signs is a signomial program. In the logarithms it is a difference
//! of sums of `exp`, not convex, but every term is a function of one affine form where it was a
//! product: the spatial search has an exact envelope for each, however many factors it had
//! (Maranas and Floudas 1997). That form is only used with [`Extra::log_space`].
//!
//! After `discopt/gp` (#2589, #116) and `_relax/convexity/signomial_global.py`.
//!
//! [`Extra::log_space`]: discopt_core::bnb::spatial_solve::Extra::log_space

use crate::linear::gap_closed;
use crate::logic::{implied_bounds, Writer};
use crate::poly::exact;
use crate::PounceLocal;
use discopt_core::bnb::convex_solve::solve_convex;
use discopt_core::bnb::in_tree_presolve::one_per_scalar;
use discopt_core::bnb::point_check::PointCheck;
use discopt_core::bnb::spatial_build::{BuildRefusal, RefusalKind};
use discopt_core::bnb::spatial_solve::{
    check_nesting, first_point, solve_spatial_with, Solution, SolveOptions, SolveStatus,
};
use discopt_core::clock::{self, Instant};
use discopt_core::debug;
use discopt_core::expr::{
    BinOp, ConstraintRepr, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr,
    ObjectiveSense, UnOp, VarInfo, VarType,
};
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, HashMap};

type Q = BigRational;
/// The exponents of a monomial by column.
type Powers = BTreeMap<usize, Q>;

/// Most terms of a body.
const MAX_TERMS: usize = 2000;
/// Most integers an integer variable may choose from, and most binaries in all.
const MAX_STEPS: f64 = 200.0;
const MAX_BINARIES: usize = 2000;
/// Largest whole power of a sum that is written out.
const MAX_POWER: usize = 16;
/// Rows are this much looser than given: more than the rounding of a logarithm.
const ROOM: f64 = 1e-12;
/// The solver's infinity.
const INF: f64 = 1e20;

/// `sum c x^a`
#[derive(Clone, Default)]
struct Signomial(BTreeMap<Powers, Q>);

/// What `node` is computed from, or `None` for a node that no signomial has.
fn operands(node: &ExprNode) -> Option<Vec<ExprId>> {
    Some(match node {
        ExprNode::Constant(_) | ExprNode::Variable { size: 1, .. } => Vec::new(),
        ExprNode::BinaryOp { left, right, .. } => vec![*left, *right],
        ExprNode::UnaryOp { operand, .. } => vec![*operand],
        ExprNode::SumOver { terms } => terms.clone(),
        ExprNode::FunctionCall {
            func: MathFunc::Sqrt,
            args,
        } => args.clone(),
        _ => return None,
    })
}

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
        // How often each node is read, so that the last reader can have its terms: a copy for
        // each `+` of a long sum took 3 s for the 2,000 terms a body may have.
        let mut reads: HashMap<usize, usize> = HashMap::from([(root.0, 1)]);
        let mut walk = vec![root];
        while let Some(id) = walk.pop() {
            for t in operands(arena.get(id))? {
                let n = reads.entry(t.0).or_insert(0);
                *n += 1;
                if *n == 1 {
                    walk.push(t);
                }
            }
        }
        let mut done: HashMap<usize, Signomial> = HashMap::new();
        let mut stack = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if done.contains_key(&id.0) {
                continue;
            }
            let node = arena.get(id);
            if !ready {
                stack.push((id, true));
                stack.extend(operands(node)?.into_iter().map(|t| (t, false)));
                continue;
            }
            let mut of = |id: &ExprId| {
                let left = reads.get_mut(&id.0)?;
                *left -= 1;
                match *left {
                    0 => done.remove(&id.0),
                    _ => done.get(&id.0).cloned(),
                }
            };
            let one = Q::one();
            let own = match node {
                ExprNode::Constant(v) => Self::default().plus(&number(exact(*v)?), &one)?,
                ExprNode::Variable { index, .. } => {
                    Self::term(Powers::from([(*index, Q::one())]), Q::one())
                }
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => Self::default().plus(&of(operand)?, &-one)?,
                ExprNode::SumOver { terms } => {
                    let mut sum = Self::default();
                    for t in terms {
                        sum = sum.plus(&of(t)?, &one)?;
                    }
                    sum
                }
                ExprNode::BinaryOp { op, left, right } => match op {
                    BinOp::Add => of(left)?.plus(&of(right)?, &one)?,
                    BinOp::Sub => of(left)?.plus(&of(right)?, &-one)?,
                    BinOp::Mul => of(left)?.times(&of(right)?)?,
                    BinOp::Div => of(left)?.times(&of(right)?.power(&-one)?)?,
                    BinOp::Pow => match arena.get(*right) {
                        ExprNode::Constant(p) => of(left)?.power(&exact(*p)?)?,
                        _ => return None,
                    },
                },
                ExprNode::FunctionCall { args, .. } => {
                    of(args.first()?)?.power(&Q::new(1.into(), 2.into()))?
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

/// `model` in the logarithms of its variables, if it is a geometric program or, with `signed`,
/// one with terms of both signs. Behind them a binary for each of the `(j, k)`: whether the
/// integer variable `j` is above `k`.
pub(crate) fn in_logarithms(
    model: &ModelRepr,
    signed: bool,
    deadline: Option<Instant>,
) -> Option<(ModelRepr, Vec<(usize, i64)>)> {
    let scalar = |v: &VarInfo| v.size == 1;
    let sense = model.objective_sense;
    if !model.variables.iter().all(scalar) {
        return None;
    }
    let largest = !signed && sense == ObjectiveSense::Maximize;
    let (goal, below) = Signomial::of(model, model.objective)?.split();
    if largest && (goal.monomial().is_none() || !below.0.is_empty()) {
        return None;
    }
    if !signed && (below.0.keys().any(|m| !m.is_empty()) || goal.0.keys().all(|m| m.is_empty())) {
        return None;
    }
    // `sum <= 1` or, for a single term, `sum = 1`
    let mut rows: Vec<(Signomial, bool)> = Vec::new();
    // `sum <= 0` or `sum = 0`, with terms of both signs or of one that cannot hold.
    let mut others: Vec<(Signomial, bool)> = Vec::new();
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
        let equation = c.sense == ConstraintSense::Eq;
        let plain = right.monomial().is_some() && (!equation || left.monomial().is_some());
        if plain {
            rows.push((left.times(&right.power(&-Q::one())?)?, equation));
        } else if signed {
            // Over one of the terms it is subtracted by, which leaves 1 of that.
            let row = match right.0.iter().next().or(left.0.iter().next()) {
                Some((m, _)) => {
                    let by = Signomial::term(m.clone(), Q::one()).power(&-Q::one())?;
                    left.plus(&right, &-Q::one())?.times(&by)?
                }
                None => left,
            };
            others.push((row, equation));
        } else {
            return None;
        }
    }
    let mut bounds = implied_bounds(model, deadline);
    let mut binaries = 0;
    for (v, b) in model.variables.iter().zip(&mut bounds) {
        if v.var_type != VarType::Continuous {
            *b = ((b.0 - 1e-6).ceil(), (b.1 + 1e-6).floor());
            let steps = b.1 - b.0;
            if !(0.0..=MAX_STEPS).contains(&steps) {
                return None;
            }
            binaries += steps as usize;
        }
        if b.0 <= 0.0 {
            return None;
        }
    }
    if binaries > MAX_BINARIES {
        return None;
    }

    let mut out = model.clone();
    out.arena = ExprArena::new();
    out.constraints.clear();
    for (v, &(l, u)) in out.variables.iter_mut().zip(&bounds) {
        v.var_type = VarType::Continuous;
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
    out.objective = match goal.monomial().filter(|_| !signed && below.0.is_empty()) {
        // [`solve`] takes the bound back.
        Some((m, c)) => logarithm(&mut out.arena, &columns, m, c)?,
        None => sum(&mut out.arena, &columns, &goal.plus(&below, &-Q::one())?)?,
    };
    for (row, equation) in &rows {
        let single = row.monomial().filter(|_| *equation || row.0.len() == 1);
        // `ln (c x^a)` is linear, with 0 on the other side. An equation gets no room: its
        // coefficients are off by a rounding, 1e-16 of what they add up, which is less than
        // any tolerance here, and two rows with room between them would leave the convex
        // method a sliver without an inside.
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
    for (row, equation) in &others {
        let body = sum(&mut out.arena, &columns, row)?;
        // The rounding of one `exp` and its coefficient, each about 1 where the row binds.
        let size: f64 = row
            .0
            .values()
            .filter_map(|c| c.to_f64())
            .map(f64::abs)
            .sum();
        let sides: &[(ConstraintSense, f64)] = match equation {
            true => &[(ConstraintSense::Le, 1.0), (ConstraintSense::Ge, -1.0)],
            false => &[(ConstraintSense::Le, 1.0)],
        };
        for &(sense, sign) in sides {
            out.constraints.push(ConstraintRepr {
                body,
                sense,
                rhs: sign * ROOM * size.max(1.0),
                name: None,
            });
        }
    }
    let mut out = Writer::new(out);
    let mut steps = Vec::new();
    for (j, v) in model.variables.iter().enumerate() {
        if v.var_type == VarType::Continuous {
            continue;
        }
        // `ln x = ln l + sum of (ln (k + 1) - ln k) on_k`, the first ones on.
        let mut terms = vec![(j, 1.0)];
        for k in bounds[j].0 as i64..bounds[j].1 as i64 {
            let name = format!("{} is above {k}", v.name);
            let on = out.column(&name, VarType::Binary, 0.0, 1.0);
            if terms.len() > 1 {
                out.row(&[(on, 1.0), (on - 1, -1.0)], f64::NEG_INFINITY, 0.0, &name);
            }
            terms.push((on, -(1.0 / k as f64).ln_1p()));
            steps.push((j, k));
        }
        let least = bounds[j].0.ln();
        out.row(&terms, least, least, &v.name);
    }
    Some((out.model, steps))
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
        } else if c.is_negative() {
            let args = vec![logarithm(arena, columns, m, &-c)?];
            let func = MathFunc::Exp;
            let operand = arena.add(ExprNode::FunctionCall { func, args });
            arena.add(ExprNode::UnaryOp {
                op: UnOp::Neg,
                operand,
            })
        } else {
            let args = vec![logarithm(arena, columns, m, c)?];
            let func = MathFunc::Exp;
            arena.add(ExprNode::FunctionCall { func, args })
        });
    }
    Some(crate::model::sum_of(arena, terms))
}

/// Whether [`in_logarithms`] has the logarithm of the objective: that of one term is linear, and
/// a difference of two values of it is a share of the term, however small that is.
fn by_its_logarithm(model: &ModelRepr) -> bool {
    let goal = Signomial::of(model, model.objective);
    goal.is_some_and(|goal| goal.monomial().is_some_and(|(_, c)| c.is_positive()))
}

/// The answer to `model` by its logarithmic form, if it has one that the convex method
/// takes, or with `signed` any. [`SolveStatus::Unresolved`] where the point found there does not close the gap
/// in `model` itself.
pub(crate) fn solve(
    model: &ModelRepr,
    signed: bool,
    opts: &SolveOptions,
    local: &mut PounceLocal,
) -> Option<Solution> {
    let started = Instant::now();
    let deadline = opts.time_limit.and_then(|t| started.checked_add(t));
    let (form, steps) = in_logarithms(model, signed, deadline)?;
    let mut own = (PounceLocal::new(&form).ok()?)
        .with_options(&opts.local_options)
        .ok()?;
    let mut rest = crate::remaining(opts, started);
    let logarithms = |x: Vec<f64>| -> Vec<f64> {
        let on = steps.iter().map(|&(j, k)| f64::from(x[j] > k as f64 + 0.5));
        x.iter().map(|v| v.ln()).chain(on).collect()
    };
    rest.start = (rest.start.take().map(logarithms)).filter(|x| x.iter().all(|v| v.is_finite()));
    let logarithm = !signed && by_its_logarithm(model);
    if logarithm {
        (rest.rel_gap, rest.abs_gap) = (0.0, (0.5 * opts.rel_gap).clamp(1e-9, 1.0));
    }
    let room = match model.objective_sense {
        ObjectiveSense::Minimize => -ROOM,
        ObjectiveSense::Maximize => ROOM,
    };
    // The objective is its logarithm there, if at all.
    let out = move |b: f64| match logarithm {
        true => (b + room * b.abs().max(1.0)).exp(),
        false => b,
    };
    let ends: Vec<(f64, f64)> = (model.variables.iter())
        .map(|v| (v.lb[0], v.ub[0]))
        .collect();
    let point = move |u: Vec<f64>, _| {
        (u.iter().zip(&ends))
            .map(|(u, &(l, h))| u.exp().clamp(l, h))
            .collect()
    };
    let part = (
        debug::within(crate::IN_LOGS),
        debug::stands_for(&form, model, debug::Columns::Curved, point, out),
    );
    let mut found = match signed {
        true => solve_spatial_with(&form, &rest, Some(&mut own)).ok()?,
        false => match solve_convex(&form, &rest, Some(&mut own)).ok()? {
            Some(found) => found,
            // Single terms alone give an LP. It is not taken for unbounded: a value that goes to
            // minus infinity here goes to 0 in the model.
            None if crate::linear::is_linear(&form) => {
                let lp = crate::linear::solve_lp(&form, &rest).ok()??.solution;
                let settled = [SolveStatus::Optimal, SolveStatus::Infeasible].contains(&lp.status);
                settled.then_some(lp)?
            }
            // It leaves an empty box to the search, whose first look proves it.
            None => {
                rest.max_nodes = 0;
                let first = solve_spatial_with(&form, &rest, None).ok()?;
                (first.status == SolveStatus::Infeasible).then_some(first)?
            }
        },
    };
    drop(part);
    if logarithm {
        found.bound = found.bound.map(out).filter(|b| b.is_finite());
        found.root_bound = found.root_bound.map(out).filter(|b| b.is_finite());
    }
    let mut check = PointCheck::new(model).ok()?;
    let point = found.x.take().and_then(|u| {
        let x: Vec<f64> = (u.iter().zip(&model.variables))
            .map(|(u, v)| {
                let x = u.exp().clamp(v.lb[0], v.ub[0]);
                if v.var_type == VarType::Continuous {
                    x
                } else {
                    x.round()
                }
            })
            .collect();
        check.check(&x).ok().or_else(|| {
            // Rounding, or a tolerance that is less in the logarithm.
            let mut near = crate::remaining(opts, started);
            near.start = Some(x);
            let s = first_point(model, &near, local).ok()?;
            check.check(&s.x?).ok()
        })
    });
    let up = match model.objective_sense {
        ObjectiveSense::Minimize => 1.0,
        ObjectiveSense::Maximize => -1.0,
    };
    let closed = (point.as_ref().zip(found.bound))
        .is_some_and(|(p, b)| up * p.objective <= up * b || gap_closed(p.objective, b, opts));
    if found.status == SolveStatus::Optimal && !closed {
        found.status = SolveStatus::Unresolved;
    }
    if let Some(p) = &point {
        found.bound = found.bound.map(|b| up * (up * b).min(up * p.objective));
    }
    found.objective = point.as_ref().map(|p| p.objective);
    found.x = point.map(|p| p.x);
    Some(found)
}

/// Solve a continuous geometric program in the logarithms of its variables, where it is convex.
///
/// `Ok(None)` for any other model: also one whose lower bounds are not positive and do not
/// follow from its rows, and a linear one. An answer that does not close the gaps of `opts` is
/// [`SolveStatus::Unresolved`], with its point.
pub fn solve_geometric(
    model: &ModelRepr,
    opts: &SolveOptions,
) -> Result<Option<Solution>, BuildRefusal> {
    let _determined = discopt_core::clock::determine(opts.deterministic, opts.time_limit);
    let started = Instant::now();
    if (model.variables.iter()).any(|v| v.var_type != VarType::Continuous) {
        return Ok(None);
    }
    let refusal = |kind| move |detail| BuildRefusal { kind, detail };
    let expanded = (one_per_scalar(model).transpose()).map_err(refusal(RefusalKind::Array))?;
    let own = expanded.as_ref().unwrap_or(model);
    if crate::linear::is_linear(own) {
        return Ok(None);
    }
    let folded = (check_nesting(own).is_err()).then(|| crate::rewrite::chains_as_sums(own));
    let own = folded.as_ref().unwrap_or(own);
    let _written_out = debug::stands_as_it_is(own, model);
    let model = own;
    check_nesting(model)?;
    let _watching = clock::watch(opts.interrupt.clone());
    let mut local = PounceLocal::new(model)
        .map_err(refusal(RefusalKind::Function))?
        .with_options(&opts.local_options)
        .map_err(refusal(RefusalKind::Option))?;
    Ok(solve(
        model,
        false,
        &crate::remaining(opts, started),
        &mut local,
    ))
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

    /// One term is maximised by its logarithm, and its bound is taken back.
    #[test]
    fn a_largest_monomial_is_found_in_the_logarithms() {
        let mut m = Model::new();
        let x = variables(&mut m, 3, 0.1, 10.0);
        let e = |k: usize| Expr::from(x[k]);
        m.set_objective(ObjectiveSense::Maximize, 2.0 * e(0) * e(1) * e(2))
            .unwrap();
        let area = e(0) * e(1) + e(1) * e(2) + e(0) * e(2);
        m.add_constraint(f64::NEG_INFINITY, area, 3.0).unwrap();
        let s = solve_geometric(&repr(&m), &SolveOptions::default());
        let s = s.unwrap().expect("a geometric program");
        assert_eq!(s.status, SolveStatus::Optimal);
        let (v, b) = (s.objective.unwrap(), s.bound.unwrap());
        assert!(
            (v - 2.0).abs() < 2e-4 && b >= 2.0 && b < 2.0 + 4e-4,
            "{v} {b}"
        );
    }

    /// The last reader of a node takes its terms, and no reader before it.
    #[test]
    fn a_node_may_be_read_more_than_once() {
        let variable = |arena: &mut ExprArena, index: usize| {
            arena.add(ExprNode::Variable {
                name: format!("x{index}"),
                index,
                size: 1,
                shape: vec![],
            })
        };
        let mut arena = ExprArena::new();
        let (x, y) = (variable(&mut arena, 0), variable(&mut arena, 1));
        let mut op = |op, left, right| arena.add(ExprNode::BinaryOp { op, left, right });
        // s = x + y, p = x y; s s + s - p p / p + s
        let (s, p) = (op(BinOp::Add, x, y), op(BinOp::Mul, x, y));
        let ss = op(BinOp::Mul, s, s);
        let pp = op(BinOp::Mul, p, p);
        let ratio = op(BinOp::Div, pp, p);
        let left = op(BinOp::Add, ss, s);
        let less = op(BinOp::Sub, left, ratio);
        let root = op(BinOp::Add, less, s);
        // A long chain of `+` over the same node.
        let mut chain = root;
        for _ in 0..500 {
            chain = op(BinOp::Add, chain, s);
        }
        let mut model = repr(&Model::new());
        model.arena = arena;
        let whole = |k: i64| Q::from_integer(k.into());
        let powers = |a: i64, b: i64| -> Powers {
            let both = [(0, whole(a)), (1, whole(b))];
            both.into_iter().filter(|(_, q)| !q.is_zero()).collect()
        };
        for (at, each) in [(root, 2), (chain, 502)] {
            let expected = [
                (powers(2, 0), whole(1)),
                (powers(0, 2), whole(1)),
                (powers(1, 1), whole(1)), // 2 x y - x y
                (powers(1, 0), whole(each)),
                (powers(0, 1), whole(each)),
            ];
            let read = Signomial::of(&model, at).expect("a signomial");
            assert_eq!(read.0, expected.into_iter().collect());
        }
    }

    /// Rows that contradict each other are linear in the logarithms.
    #[test]
    fn a_model_without_a_point_is_proven_so() {
        let mut m = Model::new();
        let x = variables(&mut m, 3, 0.01, 100.0);
        let e = |k: usize| Expr::from(x[k]);
        m.set_objective(
            ObjectiveSense::Minimize,
            e(0) / e(1) + e(1) * e(2) + e(0).pow(2.0),
        )
        .unwrap();
        m.add_constraint(f64::NEG_INFINITY, e(0) * e(1), 0.5)
            .unwrap();
        m.add_constraint(f64::NEG_INFINITY, 1.0 / (e(0) * e(1)), 1.0)
            .unwrap();
        let s = solve_geometric(&repr(&m), &SolveOptions::default());
        let s = s.unwrap().expect("a geometric program");
        assert_eq!(s.status, SolveStatus::Infeasible, "{s:?}");
    }

    /// The largest box with bounded wall and floor area (Boyd et al. 2007, section 2.4),
    /// as the least `1 / volume`. With the box as wide as it is deep and no bound on the
    /// ratio that holds, `2 h w * 2 + w^2` is all wall and floor.
    /// Single terms alone: a linear program in the logarithms.
    #[test]
    fn single_terms_are_a_linear_program() {
        // max x y, x y <= 6, x / y <= 3; with x y >= 7 also, nothing is left.
        for empty in [false, true] {
            let mut m = Model::new();
            let v = variables(&mut m, 2, 1e-3, 1e3);
            let product = || v[0] * v[1];
            m.add_constraint(f64::NEG_INFINITY, product(), 6.0).unwrap();
            m.add_constraint(f64::NEG_INFINITY, v[0] / v[1], 3.0)
                .unwrap();
            if empty {
                m.add_constraint(7.0, product(), f64::INFINITY).unwrap();
            }
            m.set_objective(ObjectiveSense::Maximize, product())
                .unwrap();
            let s = solve_geometric(&repr(&m), &SolveOptions::default());
            let s = s.unwrap().expect("a geometric program");
            if empty {
                assert_eq!((s.status, s.x), (SolveStatus::Infeasible, None));
                continue;
            }
            assert_eq!(s.status, SolveStatus::Optimal);
            let (value, bound) = (s.objective.unwrap(), s.bound.unwrap());
            assert!((value - 6.0).abs() < 1e-5, "{value}");
            assert!(bound >= 6.0 && bound < 6.0 + 1e-3, "{bound}");
        }
        // min x / y falls to 0 and has no optimum: it is not unbounded.
        let mut m = Model::new();
        let v = variables(&mut m, 2, 1.0, f64::INFINITY);
        m.set_objective(ObjectiveSense::Minimize, v[0] / v[1])
            .unwrap();
        let s = solve_geometric(&repr(&m), &SolveOptions::default()).unwrap();
        assert!(s.is_none_or(|s| s.status == SolveStatus::Unresolved));
    }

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
        assert!(in_logarithms(&base, false, None).is_some());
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

    /// Random programs with two integers and a continuous variable, against a solve for
    /// every pair of integers.
    #[test]
    fn integers_choose_their_logarithm() {
        let mut state = 3u64;
        let mut int = |lo: i64, hi: i64| {
            state = (state.wrapping_mul(6364136223846793005)).wrapping_add(1442695040888963407);
            (lo + ((state >> 33) as i64) % (hi - lo + 1)) as f64
        };
        for _ in 0..8 {
            let mut m = Model::new();
            let a = m.add_var(VarType::Integer, 1.0, 5.0).unwrap();
            let b = m.add_var(VarType::Integer, 2.0, 6.0).unwrap();
            let x = m.add_var(VarType::Continuous, 0.2, 9.0).unwrap();
            let mut term = || {
                let c = int(1, 9);
                c * (a + 0.0).pow(int(-2, 2))
                    * (b + 0.0).pow(int(-2, 2))
                    * (x + 0.0).pow(int(-2, 2))
            };
            let (goal, row) = (term() + term() + term(), term() + term());
            m.set_objective(ObjectiveSense::Minimize, goal).unwrap();
            m.add_constraint(f64::NEG_INFINITY, row, 12.0).unwrap();
            let (form, steps) = in_logarithms(&repr(&m), false, None).unwrap();
            assert!(steps.len() <= 8 && form.n_vars == 3 + steps.len());
            let s = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
            let mut best = f64::INFINITY;
            for i in 1..=5 {
                for k in 2..=6 {
                    m.set_bounds(a, f64::from(i), f64::from(i)).unwrap();
                    m.set_bounds(b, f64::from(k), f64::from(k)).unwrap();
                    let one = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
                    best = best.min(one.objective.unwrap_or(f64::INFINITY));
                }
            }
            if best < f64::INFINITY {
                assert_eq!(
                    (s.status, s.method),
                    (SolveStatus::Optimal, SolveMethod::Convex)
                );
                let off = (s.objective.unwrap() - best).abs();
                assert!(off < 2e-4 * best.max(1.0), "{s:?} {best}");
            } else {
                assert_eq!(s.status, SolveStatus::Infeasible);
            }
        }
    }

    #[test]
    fn what_is_no_geometric_program_stays() {
        let form = |m: &Model| in_logarithms(&repr(m), false, None);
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
