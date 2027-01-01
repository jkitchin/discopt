//! An equation of two terms, used to write other rows shorter.
//!
//! `a + b = 0` says that `a` is `-b` at every point of the model. If a term of another row is
//! `g a`, with both read as products of powers, it is `-g b` there, and that may have fewer
//! factors:
//!
//! ```text
//! -1 / z - cos(x) / (d z^3) = 0     and     c cos(x) / (d z^2) - s + r = 0
//! ```
//!
//! give `-c - s + r = 0`, which is linear. A relaxation of each row by itself does not see that, as
//! it takes the product of two rows, and no bound of `z` is small enough to help: on `hvycrash`
//! the objective is the sum of 50 such `s`, each of them a number, and the best of the listed
//! bounds is 1e9 times as large (`docs/dev/performance/3049-two-term-rows.md`).
//!
//! What both terms of such an equation are divided by goes too: it is not 0 where they have a value,
//! and with it a point far out would miss the equation by less than any tolerance.
//!
//! Every step uses an equation that the model has at that time, so that it could be undone, and the
//! points that have a value in the given model are the same. A factor that goes may have had no value at 0, where the new
//! row has one; points are judged on the model as it was given.
//!
//! The local solver goes on reading the rows as they were. What is shorter for a relaxation need not
//! be better for it: on `gancns`, where any point of the equations is an answer, it found one with
//! the rows as given and none with these.
//!
//! `DISCOPT_TWO_TERM_ROWS=0` leaves all rows as they are.

use crate::poly::exact;
use crate::rewrite::{scaled, summands, written};
use discopt_core::expr::{
    BinOp, ConstraintSense, ExprArena, ExprId, ExprNode, MathFunc, ModelRepr, UnOp,
};
use num_rational::BigRational;
use num_traits::Zero;
use std::collections::{BTreeMap, HashMap, HashSet};

type Q = BigRational;

/// Highest power of a factor.
const POWER: i32 = 64;
/// Most equations that are tried for one factor of a term.
const TRIED: usize = 32;
/// How many times one term may get shorter.
const ROUNDS: usize = 8;

/// A number times powers of variables and of other expressions, by their class.
#[derive(Clone)]
struct Product {
    by: Q,
    of: BTreeMap<usize, i32>,
}

/// Expressions that are written alike have one class.
struct Classes {
    of: Vec<usize>,
    /// An expression of each class, and whether it is a variable.
    first: Vec<(ExprId, bool)>,
}

impl Classes {
    fn new(arena: &ExprArena) -> Classes {
        let mut known: HashMap<(u8, u64, Option<MathFunc>, Vec<usize>), usize> = HashMap::new();
        let (mut of, mut first) = (Vec::with_capacity(arena.len()), Vec::new());
        for k in 0..arena.len() {
            let class = |id: &ExprId| of[id.0];
            let node = arena.get(ExprId(k));
            let key = match node {
                ExprNode::Constant(v) => (0, v.to_bits(), None, Vec::new()),
                ExprNode::Variable { index, size: 1, .. } => (1, *index as u64, None, Vec::new()),
                ExprNode::UnaryOp { op, operand } => (2, *op as u64, None, vec![class(operand)]),
                ExprNode::BinaryOp { op, left, right } => {
                    (3, *op as u64, None, vec![class(left), class(right)])
                }
                ExprNode::SumOver { terms } => (4, 0, None, terms.iter().map(class).collect()),
                ExprNode::FunctionCall { func, args } => {
                    (5, 0, Some(*func), args.iter().map(class).collect())
                }
                _ => (6, k as u64, None, Vec::new()),
            };
            let next = first.len();
            let own = *known.entry(key).or_insert(next);
            if own == next {
                let variable = matches!(node, ExprNode::Variable { .. });
                first.push((ExprId(k), variable));
            }
            of.push(own);
        }
        Classes { of, first }
    }

    /// `by` times the expression `id`; `None` where a number in it has no value or is 0.
    fn product(&self, arena: &ExprArena, by: Q, id: ExprId) -> Option<Product> {
        let mut out = Product {
            by,
            of: BTreeMap::new(),
        };
        let mut stack = vec![(id, 1i32)];
        while let Some((id, power)) = stack.pop() {
            let whole = |id: ExprId| match arena.get(id) {
                ExprNode::Constant(v) if v.fract() == 0.0 && v.abs() <= f64::from(POWER) => {
                    Some(*v as i32)
                }
                _ => None,
            };
            match arena.get(id) {
                ExprNode::Constant(v) => {
                    let v = exact(*v).filter(|v| !v.is_zero())?;
                    out.by *= v.pow(power);
                }
                ExprNode::UnaryOp {
                    op: UnOp::Neg,
                    operand,
                } => {
                    if power % 2 != 0 {
                        out.by = -out.by;
                    }
                    stack.push((*operand, power));
                }
                ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left,
                    right,
                } => stack.extend([(*left, power), (*right, power)]),
                ExprNode::BinaryOp {
                    op: BinOp::Div,
                    left,
                    right,
                } => stack.extend([(*left, power), (*right, -power)]),
                ExprNode::BinaryOp {
                    op: BinOp::Pow,
                    left,
                    right,
                } if whole(*right).is_some_and(|p| p != 0) => {
                    let p = power.checked_mul(whole(*right)?)?;
                    stack.push((*left, p));
                }
                _ => {
                    let own = out.of.entry(self.of[id.0]).or_insert(0);
                    *own = own.checked_add(power)?;
                }
            }
            if power.abs() > POWER {
                return None;
            }
        }
        out.of.retain(|_, p| *p != 0);
        Some(out)
    }

    /// What a product is to have little of: functions, then powers, then factors.
    fn weight(&self, p: &Product) -> (usize, i32, usize) {
        let functions = p.of.keys().filter(|&&c| !self.first[c].1).count();
        (functions, p.of.values().map(|p| p.abs()).sum(), p.of.len())
    }

    /// As an expression, its number beside it.
    fn write(&self, arena: &mut ExprArena, p: &Product) -> Option<ExprId> {
        let times = |arena: &mut ExprArena, all: Vec<ExprId>| {
            all.into_iter().reduce(|left, right| {
                arena.add(ExprNode::BinaryOp {
                    op: BinOp::Mul,
                    left,
                    right,
                })
            })
        };
        let (mut over, mut under) = (Vec::new(), Vec::new());
        for (&c, &power) in &p.of {
            let left = self.first[c].0;
            let id = match power.abs() {
                1 => left,
                n => {
                    let right = arena.add(ExprNode::Constant(f64::from(n)));
                    let op = BinOp::Pow;
                    arena.add(ExprNode::BinaryOp { op, left, right })
                }
            };
            if power > 0 { &mut over } else { &mut under }.push(id);
        }
        let by = written(&p.by)?;
        let (over, under) = (times(arena, over), times(arena, under));
        Some(match (over, under) {
            (None, None) => arena.add(ExprNode::Constant(by)),
            (Some(over), None) => scaled(arena, by, over),
            (over, Some(right)) => {
                let number = over.is_none().then_some(by);
                let left = over.unwrap_or_else(|| arena.add(ExprNode::Constant(by)));
                let op = BinOp::Div;
                let id = arena.add(ExprNode::BinaryOp { op, left, right });
                match number {
                    Some(_) => id,
                    None => scaled(arena, by, id),
                }
            }
        })
    }
}

/// The equations of two terms, `a = b` for each.
#[derive(Default)]
struct Pairs {
    rows: Vec<usize>,
    sides: Vec<(Product, Product)>,
    /// The equations that had a factor of a class as they were given.
    with: HashMap<usize, Vec<usize>>,
    /// Classes that are 0 at no point where the given model has a value.
    nonzero: HashSet<usize>,
}

impl Pairs {
    fn add(&mut self, row: usize, a: Product, b: Product) {
        for (&c, &power) in a.of.iter().chain(&b.of) {
            if power < 0 {
                self.nonzero.insert(c);
            }
            let on = self.with.entry(c).or_default();
            if on.last() != Some(&self.rows.len()) {
                on.push(self.rows.len());
            }
        }
        self.rows.push(row);
        self.sides.push((a, b));
    }

    /// `p` by the equations other than `own`, if that is shorter.
    fn shorter(&self, classes: &Classes, p: &Product, own: Option<usize>) -> Option<Product> {
        let mut now = p.clone();
        for _ in 0..ROUNDS {
            let tried = now.of.keys().filter_map(|c| self.with.get(c));
            let tried = tried.filter(|t| t.len() <= TRIED).flatten();
            let tried = tried.filter(|&&k| Some(k) != own).flat_map(|&k| {
                let (a, b) = &self.sides[k];
                [(k, a, b), (k, b, a)]
            });
            let other = tried.filter_map(|(k, a, b)| {
                // `p` has to be `a` times something that has a value: `x y = x z` does not say
                // that `y = z`.
                let has = |c: &usize| now.of.get(c).copied().unwrap_or(0);
                let under = |c: &usize| p.of.get(c).is_some_and(|&p| p < 0);
                let not_0 = |c: &usize| self.nonzero.contains(c) || under(c);
                if a.of.iter().any(|(c, &p)| has(c) < p && !not_0(c)) {
                    return None;
                }
                let mut of = now.of.clone();
                for (sign, side) in [(-1, a), (1, b)] {
                    for (&c, &p) in &side.of {
                        *of.entry(c).or_insert(0) += sign * p;
                    }
                }
                of.retain(|_, p| *p != 0);
                let small = of.values().all(|p| p.abs() <= POWER);
                let by = &now.by / &a.by * &b.by;
                let new = Product { by, of };
                small.then(|| (classes.weight(&new), k, new))
            });
            match other.min_by_key(|o| (o.0, o.1)) {
                Some((weight, _, new)) if weight < classes.weight(&now) => now = new,
                _ => break,
            }
        }
        (classes.weight(&now) < classes.weight(p)).then_some(now)
    }
}

/// The switch, on by default. `docs/dev/performance/3049-two-term-rows.md` has what it is worth.
fn enabled() -> bool {
    match std::env::var("DISCOPT_TWO_TERM_ROWS") {
        Err(_) => true,
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
    }
}

/// `model` with terms written shorter by its equations of two terms; `None` if none gets shorter.
pub(crate) fn shorter(model: &ModelRepr) -> Option<ModelRepr> {
    if !enabled() {
        return None;
    }
    // Rows that are linear say nothing about a product.
    let arena = &model.arena;
    let of_two = |k: usize| {
        let c = &model.constraints[k];
        if c.sense != ConstraintSense::Eq || arena.is_linear(c.body) {
            return None;
        }
        // A model from Python has each row as `left - right == 0`, a number on the right included.
        let (mut terms, mut rhs) = (Vec::new(), exact(c.rhs)?);
        for (s, id) in summands(arena, c.body) {
            match arena.get(id) {
                _ if s.is_zero() => {}
                ExprNode::Constant(v) => rhs -= s * exact(*v)?,
                _ => terms.push((s, id)),
            }
        }
        let fits = match terms.len() {
            1 => !rhs.is_zero(),
            2 => rhs.is_zero(),
            _ => false,
        };
        fits.then_some((terms, rhs))
    };
    let found: Vec<_> = (0..model.constraints.len())
        .filter_map(|k| Some((k, of_two(k)?)))
        .collect();
    if found.is_empty() {
        return None;
    }
    let classes = Classes::new(arena);
    let mut pairs = Pairs::default();
    for (c, &(id, _)) in classes.first.iter().enumerate() {
        if let ExprNode::Variable { index, .. } = arena.get(id) {
            let v = &model.variables[*index];
            if v.lb[0] > 0.0 || v.ub[0] < 0.0 {
                pairs.nonzero.insert(c);
            }
        }
    }
    for (k, (terms, rhs)) in found {
        let product = |t: &(Q, ExprId)| classes.product(arena, t.0.clone(), t.1);
        let all = terms.iter().map(product).collect::<Option<Vec<_>>>();
        let Some((a, b)) = all.and_then(|mut all| Some((all.pop()?, all.pop()))) else {
            continue;
        };
        let b = match b {
            Some(b) => Product { by: -b.by, ..b },
            None => Product {
                by: rhs,
                of: BTreeMap::new(),
            },
        };
        pairs.add(k, a, b);
    }
    // The equations first, one after the other: each step uses one that is in the model then, so
    // that it could be undone, and no two are written by each other.
    let mut new: BTreeMap<usize, Vec<Product>> = BTreeMap::new();
    for k in 0..pairs.rows.len() {
        let (row, (a, b)) = (pairs.rows[k], pairs.sides[k].clone());
        let less = [&a, &b].map(|p| pairs.shorter(&classes, p, Some(k)));
        let mut shorter = less.iter().any(Option::is_some);
        let [x, y] = less;
        let (mut a, mut b) = (x.unwrap_or(a), y.unwrap_or(b));
        // What both are divided by is not 0 where they have a value.
        for (c, p) in &mut a.of {
            if let Some(q) = b.of.get_mut(c).filter(|q| **q < 0 && *p < 0) {
                let both = (*p).max(*q);
                (*p, *q, shorter) = (*p - both, *q - both, true);
            }
        }
        if !shorter {
            continue;
        }
        a.of.retain(|_, p| *p != 0);
        b.of.retain(|_, p| *p != 0);
        pairs.sides[k] = (a.clone(), b.clone());
        new.insert(row, vec![a, Product { by: -b.by, ..b }]);
    }
    let mut out = model.clone();
    let mut changed = false;
    for (row, sides) in new {
        let all = sides.iter().map(|p| classes.write(&mut out.arena, p));
        let all = all.collect::<Option<Vec<_>>>()?;
        out.constraints[row].body = crate::model::sum_of(&mut out.arena, all);
        out.constraints[row].rhs = 0.0;
        changed = true;
    }
    for k in 0..=model.constraints.len() {
        let body = match k {
            0 => model.objective,
            _ if pairs.rows.binary_search(&(k - 1)).is_ok() => continue,
            _ => model.constraints[k - 1].body,
        };
        if arena.is_linear(body) {
            continue;
        }
        let terms = summands(arena, body);
        let new: Vec<Option<Product>> = (terms.iter())
            .map(|(s, id)| {
                if arena.is_linear(*id) {
                    return None;
                }
                let p = classes.product(arena, s.clone(), *id)?;
                pairs.shorter(&classes, &p, None)
            })
            .collect();
        if new.iter().all(Option::is_none) {
            continue;
        }
        let mut all = Vec::with_capacity(terms.len());
        for ((s, id), new) in terms.iter().zip(&new) {
            all.push(match new {
                Some(p) => classes.write(&mut out.arena, p)?,
                None => scaled(&mut out.arena, written(s)?, *id),
            });
        }
        let id = crate::model::sum_of(&mut out.arena, all);
        match k {
            0 => out.objective = id,
            _ => out.constraints[k - 1].body = id,
        }
        changed = true;
    }
    changed.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expr, Model, SolveOptions, SolveStatus, Var, VarType};
    use discopt_core::bnb::point_check::PointCheck;
    use discopt_core::expr::ObjectiveSense;

    fn repr(m: &Model) -> ModelRepr {
        crate::kept::Kept::of(m, None).split().0
    }

    /// Two variables with the ends `lo` and 4, for each of `n`.
    fn vars(n: usize, lo: f64) -> (Model, Vec<crate::Var>) {
        let mut m = Model::new();
        let add = |_| m.add_var(VarType::Continuous, lo, 4.0).unwrap();
        let x = (0..n).map(add).collect();
        (m, x)
    }

    /// `hvycrash` with 6 steps: the objective is a sum of numbers, which no box shows while the
    /// product of the two equations of a step is not taken.
    #[test]
    fn a_sum_of_steps_is_a_number() {
        let inf = f64::INFINITY;
        let mut m = Model::new();
        let c = VarType::Continuous;
        let mut before = Expr::from(0.0);
        for _ in 0..6 {
            let x = m.add_var(c, 0.0, 6.28).unwrap();
            let z = m.add_var(c, -inf, inf).unwrap();
            let y = m.add_var(c, -inf, inf).unwrap();
            let s = m.add_var(c, -inf, inf).unwrap();
            let d = 0.02 + 0.5 * y.pow(2.0);
            let over = Expr::from(-1.0) / z - x.cos() / (d.clone() * z.pow(3.0));
            m.add_constraint(0.0, over, 0.0).unwrap();
            let step = 0.25 * x.cos() / (d * z * z) - s + before.clone();
            m.add_constraint(0.0, step, 0.0).unwrap();
            before = Expr::from(s);
        }
        m.set_objective(ObjectiveSense::Minimize, before).unwrap();
        let less = shorter(&repr(&m)).expect("shorter");
        let linear = |c: &&discopt_core::expr::ConstraintRepr| less.arena.is_linear(c.body);
        assert_eq!(less.constraints.iter().filter(linear).count(), 6);
        let s = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
        assert_eq!(s.status, SolveStatus::Optimal);
        assert!((s.objective.unwrap() + 1.5).abs() < 1e-6);
        assert!((s.bound.unwrap() + 1.5).abs() < 1e-6);
    }

    /// The number of a row may be on its left, as in each row of a model from Python.
    #[test]
    fn a_number_on_either_side() {
        // `x0 x1 = 2` makes `x0 x1 x2` linear, and `x0 x1 = x3 x2` with a 0 makes `x3 x2^2 / x1`
        // the product `x0 x2`.
        let mut checked = 0;
        for two in [false, true] {
            let (mut m, x) = vars(4, 0.5);
            let (row, rhs, cost) = match two {
                false => (x[0] * x[1], 2.0, x[0] * x[1] * x[2]),
                true => (x[0] * x[1] - x[3] * x[2], 0.0, x[3] * x[2].pow(2.0) / x[1]),
            };
            m.add_constraint(rhs, row, rhs).unwrap();
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let right = repr(&m);
            let mut left = right.clone();
            let c = &mut left.constraints[0];
            let number = left.arena.add(ExprNode::Constant(c.rhs));
            c.body = left.arena.add(ExprNode::BinaryOp {
                op: BinOp::Sub,
                left: c.body,
                right: number,
            });
            c.rhs = 0.0;
            let p = match two {
                false => [0.8, 2.5, 1.5, 1.0],
                true => [1.5, 2.0, 2.5, 1.2],
            };
            for given in [&right, &left] {
                let less = shorter(given).expect("shorter");
                assert_eq!(less.arena.is_linear(less.objective), !two);
                let was = given.arena.evaluate(given.objective, &p);
                let now = less.arena.evaluate(less.objective, &p);
                assert!((was - now).abs() < 1e-12 * (1.0 + was.abs()), "{was} {now}");
                checked += 1;
            }
        }
        assert_eq!(checked, 4);
    }

    /// Where the equations hold, what is written shorter has the value that it had.
    #[test]
    fn the_same_values() {
        let (mut m, x) = vars(5, 0.5);
        // `x3 = x0 x1`, `x4 = exp(x1) / x0`.
        m.add_constraint(0.0, x[3] - x[0] * x[1], 0.0).unwrap();
        let second = x[4] * x[0] - x[1].exp();
        m.add_constraint(0.0, second, 0.0).unwrap();
        let row = 3.0 * x[0] * x[1] * x[2] + x[2] * x[1].exp() / x[0].pow(2.0) + x[0];
        m.add_constraint(-9.0, row, 9.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, 2.0 * x[0] * x[1] - x[2])
            .unwrap();
        let before = repr(&m);
        let after = shorter(&before).expect("shorter");
        assert!(after.arena.is_linear(after.objective));
        let mut checked = 0;
        for (a, b) in [(0.7, 0.9), (1.5, 2.5), (3.5, 0.6)] {
            for c in [0.5, 2.0] {
                let p = [a, b, c, a * b, f64::exp(b) / a];
                let both = before.constraints.iter().zip(&after.constraints);
                let both = both.map(|(k, l)| (k.body, l.body));
                for (k, l) in both.chain([(before.objective, after.objective)]) {
                    let k = before.arena.evaluate(k, &p);
                    let l = after.arena.evaluate(l, &p);
                    assert!((k - l).abs() < 1e-9 * (1.0 + k.abs()), "{k} {l}");
                    checked += 1;
                }
            }
        }
        assert!(checked >= 24);
    }

    /// `x y = x z` says nothing about `y` and `z` where `x` is 0, unless it cannot be.
    #[test]
    fn nothing_is_divided_by_what_may_be_0() {
        for (lo, holds) in [(0.0, false), (0.5, true)] {
            let (mut m, x) = vars(4, lo);
            let e = x[0] * x[1] - x[0] * x[2].pow(2.0);
            m.add_constraint(0.0, e, 0.0).unwrap();
            let e = x[2].pow(2.0) * x[3] - 2.0 * x[1];
            m.set_objective(ObjectiveSense::Minimize, e).unwrap();
            let after = shorter(&repr(&m));
            assert_eq!(after.is_some(), holds, "{lo}");
            let p = [0.0, 1.0, 3.0, 2.0];
            let own = repr(&m);
            assert_eq!(own.arena.evaluate(own.constraints[0].body, &p), 0.0);
            assert_eq!(own.arena.evaluate(own.objective, &p), 16.0);
        }
    }

    /// A term times 0 is none: `0 x0 x1 x2 - x1 x2 = 0` has one, and with `x3` beside it has two.
    #[test]
    fn a_term_times_0() {
        for more in [false, true] {
            let (mut m, x) = vars(4, 0.5);
            let row = match more {
                false => 0.0 - x[1] * x[2],
                true => x[3] - x[1] * x[2],
            };
            m.add_constraint(0.0, row, 0.0).unwrap();
            m.set_objective(ObjectiveSense::Minimize, x[0] * x[1] * x[2])
                .unwrap();
            let mut own = repr(&m);
            let first = own.arena.add(ExprNode::Constant(0.0));
            let other = own.constraints[0].body;
            let times = own.arena.add(ExprNode::BinaryOp {
                op: BinOp::Mul,
                left: first,
                right: own.objective,
            });
            own.constraints[0].body = own.arena.add(ExprNode::SumOver {
                terms: vec![times, other],
            });
            assert_eq!(shorter(&own).is_some(), more);
            let s = crate::solve(&own, &SolveOptions::default()).unwrap();
            // No product is 0 here, so that the first has no point.
            let status = match more {
                false => SolveStatus::Infeasible,
                true => SolveStatus::Optimal,
            };
            assert_eq!(s.status, status);
        }
    }

    /// The cost `a z w` is written as `b w`. Of the model as it was `a` has a column, and of the
    /// shorter one `b`: as many columns, and the ends of one are none for the other.
    #[test]
    fn columns_that_stand_for_other_things() {
        let inf = f64::INFINITY;
        let mut m = Model::new();
        let mut v = |l, u| m.add_var(VarType::Continuous, l, u).unwrap();
        let (x, y, z, w) = (v(0.0, 3.0), v(0.0, 10.0), v(0.0, 100.0), v(1.0, 2.0));
        let (s, t) = (v(-inf, inf), v(-inf, inf));
        let (p, r, q) = (v(0.0, 5.0), v(0.0, 1e3), v(0.0, 1e5));
        let (a, b) = (|| x.pow(2.0).max(1.0), || y.pow(2.0).max(25.0));
        m.add_constraint(0.0, b() * p + y.exp() - q, 0.0).unwrap();
        m.add_constraint(0.0, b() * p - r, 0.0).unwrap();
        m.add_constraint(0.0, a() * z - b(), 0.0).unwrap();
        // Only the whole row closes the sides of `s`, and that is why there is a box.
        let round = s.pow(2.0) + t.pow(2.0) - s * t;
        m.add_constraint(-inf, round, 4.0).unwrap();
        m.set_objective(ObjectiveSense::Minimize, a() * z * w + s)
            .unwrap();
        let found = crate::solve(&repr(&m), &SolveOptions::default()).unwrap();
        assert_eq!(found.status, SolveStatus::Optimal);
        let best = 25.0 - (16.0f64 / 3.0).sqrt();
        assert!((found.objective.unwrap() - best).abs() < 1e-4 * best);
        assert!(found.bound.unwrap() <= best + 1e-6);
    }

    /// Random models around a point, with functions that get columns and with open sides. Whatever
    /// is written by what, the point stays and no bound is above its value.
    #[test]
    fn a_point_stays_a_point() {
        let mut state = 7u64;
        let mut unit = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as f64 / (1u64 << 31) as f64
        };
        let inf = f64::INFINITY;
        let (mut written, mut more, mut proved) = (0, 0, 0);
        for case in 0..200 {
            let (mut m, mut at) = (Model::new(), Vec::new());
            let mut var = |m: &mut Model, lo: f64, up: f64, v: f64| {
                at.push(v);
                m.add_var(VarType::Continuous, lo, up).unwrap()
            };
            let of: Vec<(Var, f64, usize, f64)> = (0..3)
                .map(|_| {
                    let v = 3.0 * unit();
                    let (kind, c) = ((3.0 * unit()) as usize, 1.0 + 8.0 * unit());
                    (var(&mut m, 0.0, 3.0, v), v, kind, c)
                })
                .collect();
            // New nodes for each use, as from a file.
            let f = |k: usize| {
                let (x, _, kind, c) = of[k];
                match kind {
                    0 => x.pow(2.0).max(c),
                    1 => x.exp().max(c),
                    _ => x.exp(),
                }
            };
            let value = |k: usize| {
                let (_, v, kind, c) = of[k];
                match kind {
                    0 => (v * v).max(c),
                    1 => v.exp().max(c),
                    _ => v.exp(),
                }
            };
            let (s, t) = (unit() - 0.5, unit() - 0.5);
            let (a, b) = (var(&mut m, -inf, inf, s), var(&mut m, -inf, inf, t));
            let mut rows = vec![(a.pow(2.0) + b.pow(2.0) - a * b, -inf, 4.0)];
            let (mut cost, mut best) = (Expr::from(a), s);
            for _ in 0..1 + case % 2 {
                let (i, j) = ((3.0 * unit()) as usize, (3.0 * unit()) as usize);
                let v = value(j) / value(i);
                let z = var(&mut m, 0.0, 2.0 * v + 1.0, v);
                rows.push((f(i) * z - f(j), 0.0, 0.0));
                let q = 1.0 + unit();
                let w = var(&mut m, 1.0, 2.0, q);
                if unit() < 0.8 {
                    (cost, best) = (cost + f(i) * z * w, best + value(j) * q);
                }
                if unit() < 0.8 {
                    let (v, k) = (4.0 * unit(), (3.0 * unit()) as usize);
                    let p = var(&mut m, 0.0, 5.0, v);
                    let (r, e) = (value(j) * v, value(j) * v + value(k));
                    let (r, e) = (var(&mut m, 0.0, 1e3, r), var(&mut m, 0.0, 1e5, e));
                    rows.push((f(j) * p + f(k) - e, 0.0, 0.0));
                    rows.push((f(j) * p - r, 0.0, 0.0));
                }
            }
            while !rows.is_empty() {
                let (row, lo, up) = rows.swap_remove((unit() * rows.len() as f64) as usize);
                m.add_constraint(lo, row, up).unwrap();
            }
            m.set_objective(ObjectiveSense::Minimize, cost).unwrap();
            let own = repr(&m);
            let mut check = PointCheck::new(&own).unwrap();
            assert!(check.check(&at).is_ok(), "{case}");
            if shorter(&own).is_some() {
                written += 1;
                let other = crate::rewrite::Rewritten::of(&own, None).unwrap();
                more += usize::from(other.model().n_vars > own.n_vars);
            }
            let opts = SolveOptions {
                max_nodes: 1,
                ..SolveOptions::default()
            };
            let s = crate::solve(&own, &opts).unwrap();
            assert_ne!(s.status, SolveStatus::Infeasible, "{case}");
            let bound = s.bound.unwrap_or(-inf);
            assert!(bound <= best + 1e-6 * best.abs(), "{case}: {bound} {best}");
            proved += usize::from(s.status == SolveStatus::Optimal);
        }
        assert!(written > 120 && more > 40, "{written} {more}");
        assert!(proved > 60, "{proved}");
    }
}
